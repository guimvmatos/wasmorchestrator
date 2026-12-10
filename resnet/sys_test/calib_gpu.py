#!/usr/bin/env python3
"""
calib_gpu.py (08/12) — perfil de cada GPU da máquina, medido uma vez por placa.

Chamado pelo sys ao subir, antes de montar qualquer grupo (roda de dentro de
resnet/sys_test/). Para cada placa que o wgpu enxerga:
  - chave = "<id do fabricante>:<id do modelo>" (IDs PCI; os mesmos números que
    o WebGPU entrega dentro do grupo, pelo runtime);
  - se a chave já está em perfis_gpu.json, pula (a não ser com --forcar);
  - senão mede e grava.

Medidas (todas pelo wgpu do Python = mesmo wgpu/Vulkan do runtime, portável
entre Intel, NVIDIA e AMD):
  wg_concorrentes  alvo de divisão do trabalho (split-K da conv e do matmul):
                   unidades estimadas x FATOR_OCUPACAO. As unidades vêm do
                   teste de contas (wg_concorrentes_alu: com 1 workgroup por
                   unidade a placa satura; tempo constante até encher). Uma
                   unidade mantém vários workgroups de 256 threads em voo
                   enquanto esperam a memória; 3 fica abaixo do comum
                   (NVIDIA Ada: até 6; Intel/AMD: 4-8). Varredura na RTX 4050
                   (08/12): alvo baixo demais custa caro, alto demais quase
                   nada -> erra-se para cima.
  wg_1d            melhor tamanho de workgroup (64/128/256) para operadores
                   ponto a ponto -> relu, add, binop, bn, maxpool, copy...
  wg_reducao       melhor tamanho de workgroup para reduções -> gemm, gap
  banda_gbs        banda de memória medida no teste ponto a ponto
  gflops           vazão de contas em FP32 (multiplica-soma)
  unidades_clinfo  número de unidades de cálculo informado pelo OpenCL (clinfo),
                   só como informação; null quando não há clinfo/OpenCL

Uso:  python3 calib_gpu.py [--forcar] [--incluir-cpu] [--arquivo perfis_gpu.json]
Nunca falha o sys: em qualquer erro imprime um aviso e sai com código 0 (os
kernels usam então os padrões portáveis).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

ARQ_PADRAO = "perfis_gpu.json"
VERSAO = 4  # 09/12 v4: FATOR_OCUPACAO 4 -> 3 (alvo menor, R50 melhor na varredura)
FATOR_OCUPACAO = 3


def log(msg):
    print(f"[CALIB] {msg}", flush=True)


# ---------------------------------------------------------------------------
# programas de teste (WGSL)
WGSL_LAT = """
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@group(0) @binding(1) var<uniform> P: vec4<u32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    var a = f32(li) * 0.001 + f32(w.x);
    for (var i = 0u; i < P.x; i = i + 1u) { a = a * 0.9999 + 0.0001; }
    if (a == 12345.678) { o[0] = a; }
}
"""

WGSL_1D = """
override WG: u32 = 256u;
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> P: vec4<u32>;
@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = g.x + g.y * nw.x * WG;
    if (i < P.x) { y[i] = x[i] * 1.0001 + 0.5; }
}
"""

WGSL_RED = """
override WG: u32 = 256u;
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> P: vec4<u32>;   // [linhas, tamanho da linha]
var<workgroup> part: array<f32, 256>;
@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
        @builtin(local_invocation_index) t: u32) {
    let row = w.x + w.y * nw.x;
    var s = 0.0;
    if (row < P.x) {
        for (var j = t; j < P.y; j = j + WG) { s = s + x[row * P.y + j]; }
    }
    part[t] = s;
    workgroupBarrier();
    for (var h = WG / 2u; h > 0u; h = h / 2u) {
        if (t < h) { part[t] = part[t] + part[t + h]; }
        workgroupBarrier();
    }
    if (t == 0u && row < P.x) { y[row] = part[0]; }
}
"""

WGSL_FLOPS = """
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@group(0) @binding(1) var<uniform> P: vec4<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    var a = vec4<f32>(f32(g.x) * 1e-6, 0.1, 0.2, 0.3);
    var b = vec4<f32>(0.4, 0.5, 0.6, 0.7);
    let m = vec4<f32>(0.9999);
    let c = vec4<f32>(0.0001);
    for (var i = 0u; i < P.x; i = i + 1u) {
        a = a * m + c;
        b = b * m + c;
    }
    let s = a + b;
    if (s.x + s.y + s.z + s.w == 12345.678) { o[0] = s.x; }
}
"""
# por iteração: 2 vec4 multiplica-soma = 8 FMA = 16 FLOP por thread


class Banco:
    """Executa programas de teste numa placa e mede o tempo esperando a GPU."""

    def __init__(self, wgpu, adapter):
        self.wgpu = wgpu
        self.U = wgpu.BufferUsage
        lim = adapter.limits
        req = {}
        for k in ("max-storage-buffer-binding-size", "max-buffer-size"):
            if k in lim:
                req[k] = lim[k]
        self.dev = adapter.request_device_sync(required_limits=req)
        self.max_bind = int(lim.get("max-storage-buffer-binding-size", 128 << 20))
        self.sync_buf = self.dev.create_buffer(size=16, usage=self.U.STORAGE | self.U.COPY_SRC)
        self._pl = {}

    def pipeline(self, code, wg=None):
        key = (code, wg)
        if key not in self._pl:
            # 10/12: WG vira constante no texto do shader (o wgpu/naga do pip mais novo
            # não aceita override em @workgroup_size; vale em qualquer versão).
            src = code.replace("override WG: u32 = 256u;", f"const WG: u32 = {int(wg or 256)}u;")
            comp = {"module": self.dev.create_shader_module(code=src), "entry_point": "main"}
            self._pl[key] = self.dev.create_compute_pipeline(layout="auto", compute=comp)
        return self._pl[key]

    def uniform(self, vals):
        import numpy as np
        a = np.zeros(4, np.uint32)
        a[: len(vals)] = vals
        return self.dev.create_buffer_with_data(data=a, usage=self.U.UNIFORM)

    def tempo(self, pl, bufs, grid, reps=3):
        bg = self.dev.create_bind_group(layout=pl.get_bind_group_layout(0),
                                        entries=[{"binding": i, "resource": {"buffer": b}} for i, b in enumerate(bufs)])
        melhor = float("inf")
        for _ in range(reps):
            t = time.perf_counter()
            enc = self.dev.create_command_encoder()
            c = enc.begin_compute_pass()
            c.set_pipeline(pl)
            c.set_bind_group(0, bg)
            c.dispatch_workgroups(*grid)
            c.end()
            self.dev.queue.submit([enc.finish()])
            self.dev.queue.read_buffer(self.sync_buf)  # espera a GPU terminar
            melhor = min(melhor, (time.perf_counter() - t) * 1000.0)
        return melhor

    @staticmethod
    def grid(n_wg):
        gx = min(n_wg, 65535)
        return (gx, (n_wg + gx - 1) // gx, 1)

    # ---- medidas ----
    def wg_concorrentes(self):
        pl = self.pipeline(WGSL_LAT)
        o = self.dev.create_buffer(size=16, usage=self.U.STORAGE | self.U.COPY_SRC)
        iters = 1 << 14
        while True:
            u = self.uniform([iters])
            t1 = self.tempo(pl, [o, u], self.grid(1))
            if t1 >= 3.0 or iters >= (1 << 26):
                break
            iters *= 2
        lim = t1 * 1.25
        cabe = lambda w: self.tempo(pl, [o, u], self.grid(w)) <= lim
        lo, hi, w = 1, 0, 2
        while w <= 65536:
            if cabe(w):
                lo, w = w, w * 2
            else:
                hi = w
                break
        while hi and hi - lo > 1 and (hi - lo) * 50 > lo:
            mid = (lo + hi) // 2
            if cabe(mid):
                lo = mid
            else:
                hi = mid
        return max(lo, 8), t1

    def wg_1d(self):
        n = min(16 << 20, self.max_bind // 4)
        x = self.dev.create_buffer(size=n * 4, usage=self.U.STORAGE)
        y = self.dev.create_buffer(size=n * 4, usage=self.U.STORAGE)
        u = self.uniform([n])
        res = {}
        for wg in (64, 128, 256):
            ng = (n + wg - 1) // wg
            res[wg] = self.tempo(self.pipeline(WGSL_1D, wg), [x, y, u], self.grid(ng))
        best = min(res, key=res.get)
        banda = 2 * n * 4 / (res[best] / 1000.0) / 1e9
        return best, banda, res

    def wg_reducao(self):
        cols = 2048
        rows = min(8192, self.max_bind // 4 // cols)
        x = self.dev.create_buffer(size=rows * cols * 4, usage=self.U.STORAGE)
        y = self.dev.create_buffer(size=rows * 4, usage=self.U.STORAGE)
        u = self.uniform([rows, cols])
        res = {wg: self.tempo(self.pipeline(WGSL_RED, wg), [x, y, u], self.grid(rows)) for wg in (64, 128, 256)}
        return min(res, key=res.get), res

    def gflops(self, wg_conc):
        pl = self.pipeline(WGSL_FLOPS)
        o = self.dev.create_buffer(size=16, usage=self.U.STORAGE | self.U.COPY_SRC)
        n_wg = max(64, 16 * wg_conc)
        iters = 1 << 10
        while True:
            t = self.tempo(pl, [o, self.uniform([iters])], self.grid(n_wg))
            if t >= 20.0 or iters >= (1 << 22):
                break
            iters *= 2
        return n_wg * 256 * iters * 16 / (t / 1000.0) / 1e9


def unidades_clinfo(nome):
    """Unidades de cálculo pelo OpenCL (clinfo), se houver. Só informativo."""
    if not shutil.which("clinfo"):
        return None
    try:
        out = subprocess.run(["clinfo"], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return None
    atual = None
    for linha in out.splitlines():
        m = re.match(r"\s*Device Name\s+(.*)$", linha)
        if m:
            atual = m.group(1).strip()
            continue
        m = re.match(r"\s*Max compute units\s+(\d+)", linha)
        if m and atual and nome and (nome.lower() in atual.lower() or atual.lower() in nome.lower()):
            return int(m.group(1))
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--forcar", action="store_true", help="mede de novo mesmo se a placa já tem perfil")
    ap.add_argument("--incluir-cpu", action="store_true", help="mede também adaptadores de CPU (llvmpipe etc.)")
    ap.add_argument("--arquivo", default=ARQ_PADRAO)
    a = ap.parse_args()

    try:
        import wgpu  # noqa
        import numpy  # noqa
    except Exception as e:
        log(f"wgpu/numpy do Python indisponível ({e}); sem calibração: kernels usam os padrões portáveis")
        return 0

    try:
        perfis = json.load(open(a.arquivo)) if os.path.exists(a.arquivo) else {}
    except Exception:
        perfis = {}

    t_total = time.perf_counter()
    vistos = set()
    mudou = False
    adapters = wgpu.gpu.enumerate_adapters_sync()
    # Vulkan/Metal/DX12 primeiro: é o que o runtime usa; o GL só se não houver outro
    adapters.sort(key=lambda ad: 0 if ad.info.get("backend_type") in ("Vulkan", "Metal", "D3D12") else 1)
    for ad in adapters:
        info = ad.info
        tipo = info.get("adapter_type", "")
        chave = f"{info.get('vendor_id', 0)}:{info.get('device_id', 0)}"
        nome = info.get("device", "") or info.get("description", "")
        if chave in vistos:
            continue
        vistos.add(chave)
        if tipo == "CPU" and not a.incluir_cpu:
            log(f"{chave} {nome}: adaptador de CPU, ignorado")
            continue
        if chave in perfis and perfis[chave].get("versao") != VERSAO:
            log(f"{chave} {nome}: perfil de versão antiga ({perfis[chave].get('versao')}), medindo de novo")
        elif chave in perfis and not a.forcar:
            p = perfis[chave]
            log(f"{chave} {nome}: perfil já existe (wg_concorrentes={p.get('wg_concorrentes')}, "
                f"wg_1d={p.get('wg_1d')}, wg_reducao={p.get('wg_reducao')})")
            continue
        log(f"{chave} {nome} [{info.get('backend_type')}, {tipo}]: medindo...")
        t0 = time.perf_counter()
        try:
            b = Banco(wgpu, ad)
            # teste de contas 2x (ruído de ~30% entre execuções); fica o maior
            wgc_alu = max(b.wg_concorrentes()[0], b.wg_concorrentes()[0])
            wgc = wgc_alu * FATOR_OCUPACAO
            w1, banda, r1 = b.wg_1d()
            wr, rr = b.wg_reducao()
            gf = b.gflops(wgc)
        except Exception as e:
            log(f"{chave} {nome}: falhou ({e}); fica sem perfil")
            continue
        ms = int((time.perf_counter() - t0) * 1000)
        perfis[chave] = {
            "nome": nome,
            "backend": info.get("backend_type"),
            "tipo": tipo,
            "versao": VERSAO,
            "wg_concorrentes": wgc,
            "wg_concorrentes_alu": wgc_alu,
            "fator_ocupacao": FATOR_OCUPACAO,
            "wg_1d": w1,
            "wg_reducao": wr,
            "banda_gbs": round(banda, 1),
            "gflops": round(gf, 1),
            "unidades_clinfo": unidades_clinfo(nome),
            "tempos_wg_1d_ms": {str(k): round(v, 3) for k, v in r1.items()},
            "tempos_wg_reducao_ms": {str(k): round(v, 3) for k, v in rr.items()},
            "limites": {k: ad.limits[k] for k in ("max-compute-invocations-per-workgroup",
                                                  "max-compute-workgroup-storage-size",
                                                  "max-storage-buffer-binding-size") if k in ad.limits},
            "calibracao_ms": ms,
            "medido_em": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        mudou = True
        log(f"{chave} {nome}: wg_concorrentes={wgc} (= {wgc_alu} unidades x {FATOR_OCUPACAO}) wg_1d={w1} wg_reducao={wr} "
            f"banda={banda:.0f} GB/s gflops={gf:.0f} clinfo={perfis[chave]['unidades_clinfo']} ({ms} ms)")

    if mudou:
        tmp = a.arquivo + ".tmp"
        with open(tmp, "w") as f:
            json.dump(perfis, f, indent=2, ensure_ascii=False)
        os.replace(tmp, a.arquivo)
        log(f"gravado em {a.arquivo}")
    log(f"pronto em {int((time.perf_counter() - t_total) * 1000)} ms")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # nunca derruba o sys
        log(f"erro inesperado ({e}); sem calibração")
        sys.exit(0)
