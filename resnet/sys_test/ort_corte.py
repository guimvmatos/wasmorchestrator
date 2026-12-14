#!/usr/bin/env python3
"""ort_corte.py (14/12) — impacto de cortar o modelo em 2 sessões do ONNX Runtime (CPU).

Sessão única: o .onnx inteiro. Com corte: o modelo é dividido no passo k do DFG
(mesmos pontos de corte válidos do ROAM, via ort_split.py/fase3_table.py); a sessão 1
roda a primeira parte, termina, e a saída dela é a entrada da sessão 2. Tudo no mesmo
processo (sem rede): mede só o custo de dividir em duas sessões.

As duas variantes são medidas em blocos (primeiro a sessão única, depois o corte). Confere que a saída com corte é igual à da sessão única.

Rode de resnet/sys_test/:
  python3 ort_corte.py --model 9  --onnx ../test_onnx/vgg16-bn-7.onnx --cut meio   --input ../components/client/input_image2.bin
  python3 ort_corte.py --model 14 --onnx ../test_onnx/yolo26n.onnx     --cut ultimo --input ../components/client/input_image.bin
  --cut: lista separada por vírgula: número do passo | primeiro | q1 | meio | q3 | ultimo
         (q1/meio/q3 = corte válido mais perto de 25/50/75% dos passos). Cada corte é
         medido contra uma sessão única medida logo antes dele.
"""
import argparse, csv, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ort_split as osp  # ensure_segments, load_dfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=int, required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--cut", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ep", choices=["cpu", "webgpu", "cuda"], default="cpu", help="cpu ou webgpu (ORT WebGPU, venv_ortwebgpu)")
    ap.add_argument("--vendor", type=int, default=0, help="WebGPU: vendor_id da placa (0 = a primeira)")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--csv", default="ort_corte_1412.csv")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    import onnxruntime as ort

    ft, nome, steps = osp.load_dfg(a.model)
    validos = sorted(k for k, *_ in ft.valid_cuts(steps))
    n = max(st["step"] for st in steps)
    FR = {"q1": 0.25, "meio": 0.5, "q3": 0.75}
    ks = []
    for c in a.cut.split(","):
        if c in FR:
            k = min(validos, key=lambda v: abs(v - n * FR[c]))
        elif c == "ultimo":
            k = validos[-1]
        elif c == "primeiro":
            k = validos[0]
        else:
            k = int(c)
        if k not in ks:
            ks.append(k)
    print(f"[CORTE] modelo {a.model} ({nome}): {n} passos; cortes válidos: {validos}")
    print(f"[CORTE] cortes medidos: {ks}")
    so = ort.SessionOptions()
    if a.ep == "webgpu":
        # 14/12: mesma forma de abrir a WebGPU do ort_server.py
        import onnxruntime_ep_webgpu as webgpu_ep
        ort.register_execution_provider_library("webgpu", webgpu_ep.get_library_path())
        devs = [d for d in ort.get_ep_devices() if d.ep_name == "WebGpuExecutionProvider"]
        if a.vendor:
            devs = [d for d in devs if d.device.vendor_id == a.vendor]
        if not devs:
            raise SystemExit("nenhum dispositivo WebGPU (confira VK_ICD_FILENAMES / --vendor)")
        print(f"[ORT] WebGPU em vendor={devs[0].device.vendor_id} device={devs[0].device.device_id}")
        so.add_provider_for_devices([devs[0]], {})
    if a.threads:
        so.intra_op_num_threads = a.threads
        so.inter_op_num_threads = 1
    for k in ks:
        medir(a, ort, so, k, n)


def sessao(ort, path, so, ep):
    if ep == "webgpu":
        return ort.InferenceSession(path, so)
    if ep == "cuda":
        s = ort.InferenceSession(path, so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        if s.get_providers()[0] != "CUDAExecutionProvider":
            raise SystemExit("CUDA não disponível (confira LD_LIBRARY_PATH do venv_ortgpu)")
        return s
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def medir(a, ort, so, k, n):
    print(f"[CORTE] depois do passo {k} (parte 1 = passos 1..{k}, parte 2 = {k + 1}..{n})")

    p1, p2 = osp.ensure_segments(a.model, a.onnx, (k,))
    # Sessão única com a MESMA limpeza das partes (ONNX antigos, IR 3, listam os pesos
    # como entradas; o ORT não os trata como constantes). Assim a única diferença é o corte.
    import onnx
    inteiro = os.path.join(osp.SPLIT_DIR, f"m{a.model}_cnone_limpo.onnx")
    if not os.path.exists(inteiro):
        base = onnx.load(a.onnx)
        inits = {t.name for t in base.graph.initializer}
        keep = [t for t in base.graph.input if t.name not in inits]
        del base.graph.input[:]
        base.graph.input.extend(keep)
        base.ir_version = max(base.ir_version, 4)
        onnx.save(base, inteiro)
    su = sessao(ort, inteiro, so, a.ep)
    s1 = sessao(ort, p1, so, a.ep)
    s2 = sessao(ort, p2, so, a.ep)
    iu = su.get_inputs()[0]
    shape = [d if isinstance(d, int) else 1 for d in iu.shape]
    x = np.fromfile(a.input, dtype=np.float32).reshape(shape)
    i1, i2 = s1.get_inputs()[0].name, s2.get_inputs()[0].name

    def unica():
        t0 = time.perf_counter()
        y = su.run(None, {iu.name: x})[0]
        return y, (time.perf_counter() - t0) * 1e3

    def corte():
        t0 = time.perf_counter()
        m = s1.run(None, {i1: x})[0]
        t1 = time.perf_counter()
        y = s2.run(None, {i2: m})[0]
        t2 = time.perf_counter()
        return y, m, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t2 - t0) * 1e3

    yu, _ = unica()
    yc, mid, *_ = corte()
    dif = float(np.max(np.abs(yu - yc)))
    print(f"[CORTE] tensor no corte: {mid.shape} = {mid.nbytes / 1e6:.2f} MB; saída igual à da sessão única: dif máx {dif:.2e} -> {'OK' if dif < (1e-4 if a.ep == 'cpu' else 1e-2) else 'DIFERENTE'}")
    # Em blocos (não alternado): cada sessão do ORT tem suas threads, que giram à espera
    # depois de cada run; alternar fazia as sessões disputarem os núcleos.
    for _ in range(a.warmup):
        unica()
    tu = [unica()[1] for _ in range(a.reps)]
    time.sleep(1)
    for _ in range(a.warmup):
        corte()
    t1s, t2s, tcs = [], [], []
    for _ in range(a.reps):
        _, _, t1, t2, tc = corte()
        t1s.append(t1); t2s.append(t2); tcs.append(tc)
    lab = a.label or f"m{a.model}-c{k}-{a.ep}"
    novo = not os.path.exists(a.csv)
    with open(a.csv, "a", newline="") as f:
        w = csv.writer(f)
        if novo:
            w.writerow(["label", "model", "cut", "threads", "rep", "unica_ms", "parte1_ms", "parte2_ms", "corte_ms", "mid_bytes", "dif_max"])
        for r in range(a.reps):
            w.writerow([lab, a.model, k, a.threads, r, f"{tu[r]:.4f}", f"{t1s[r]:.4f}", f"{t2s[r]:.4f}", f"{tcs[r]:.4f}", mid.nbytes, f"{dif:.3e}"])
    s = lambda v: "{:.2f} / {:.2f} / {:.2f} / {:.2f}".format(np.median(v), np.mean(v), np.percentile(v, 90), np.percentile(v, 99))
    print(f"[ORT] sessão única     : {s(tu)}  (mediana / média / p90 / p99, ms)")
    print(f"[ORT] com corte (total): {s(tcs)}  -> parte 1 {np.median(t1s):.2f} + parte 2 {np.median(t2s):.2f}")
    print(f"[ORT] impacto do corte : {np.median(tcs) - np.median(tu):+.2f} ms na mediana ({(np.median(tcs) / np.median(tu) - 1) * 100:+.1f}%)")


if __name__ == "__main__":
    main()
