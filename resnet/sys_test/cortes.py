#!/usr/bin/env python3
"""
cortes.py (09/12) — lista onde um modelo pode ser cortado e quanto dado passa em
cada corte. Não precisa de nada rodando: lê models.json, o DFG do modelo e o
ONNX original (para as formas dos tensores, por inferência de formas).

Corte "depois do passo k" (ordem dos passos do DFG): o nó A executa os passos
1..k e o nó B executa k+1..fim. Só vale onde o tensor está unificado: um único
tensor atravessa (sem ramo aberto). Por padrão só esses cortes são mostrados;
--todos mostra também as fronteiras com ramos abertos (não cortáveis). Kernel
fundido é um passo só: não há corte dentro dele. Não altera nenhum arquivo.

Uso (de resnet/sys_test/):
  python3 cortes.py                  # interativo: escolhe o modelo, mostra os cortes
  python3 cortes.py --modelo 12      # direto, um modelo (id do models.json)
  python3 cortes.py --modelo 12 --melhores 10   # só os 10 cortes com menos dados
  python3 cortes.py --modelo 12 --csv cortes_12.csv
  python3 cortes.py --modelo 12 --todos         # inclui fronteiras com ramos (não cortáveis)
"""
import argparse
import csv
import json
import os
import sys

RAIZ = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
NOMES_TIPO = {1: "conv", 2: "bn", 3: "relu", 4: "maxpool", 5: "add", 6: "gap", 7: "flatten", 8: "gemm",
              9: "dropout", 10: "sigmoid", 11: "mul", 12: "silu", 13: "split", 14: "concat", 15: "reshape",
              16: "transpose", 17: "matmul", 18: "resize", 19: "slice", 20: "sub", 21: "div", 22: "softmax",
              23: "convbn", 24: "convbnrelu", 25: "convbnsilu", 26: "addrelu"}


def carregar_modelos():
    with open(os.path.join(RAIZ, "models.json")) as f:
        return json.load(f)


def achar_onnx(nome):
    """test_onnx/<nome>.onnx, tirando sufixos -fused / -fused2."""
    base = nome
    for suf in ("-fused2", "-fused"):
        if base.endswith(suf):
            base = base[: -len(suf)]
    p = os.path.join(RAIZ, "test_onnx", base + ".onnx")
    return p if os.path.exists(p) else None


def formas_onnx(caminho):
    """nome do nó -> lista de (forma da saída); entrada principal -> forma."""
    import onnx
    from onnx import shape_inference
    m = onnx.load(caminho)
    try:
        m = shape_inference.infer_shapes(m)
    except Exception:
        pass
    g = m.graph
    forma = {}
    for vi in list(g.value_info) + list(g.input) + list(g.output):
        dims = [d.dim_value if d.dim_value > 0 else 1 for d in vi.type.tensor_type.shape.dim]
        forma[vi.name] = dims
    inits = {i.name for i in g.initializer}
    no = {}
    for n in g.node:
        no[n.name] = [forma.get(o, []) for o in n.output]
        for o in n.output:      # o DFG às vezes usa o nome do tensor de saída
            no.setdefault(o, [forma.get(o, [])])
    entrada = next((vi for vi in g.input if vi.name not in inits), None)
    return no, (forma.get(entrada.name, []) if entrada is not None else [])


def elems(sh):
    n = 1
    for d in sh:
        n *= max(1, d)
    return n if sh else 0


def fmt_bytes(b):
    if b >= 1 << 20:
        return f"{b / (1 << 20):.2f} MB"
    if b >= 1 << 10:
        return f"{b / (1 << 10):.1f} KB"
    return f"{b} B"


def cortes(mid, modelos):
    info = modelos[str(mid)]
    with open(os.path.join(RAIZ, info["dfg_path"])) as f:
        dfg = json.load(f)
    passos = sorted(dfg["steps"], key=lambda s: s["step"])
    onnx_p = achar_onnx(info["name"])
    no_formas, forma_in = ({}, [])
    if onnx_p:
        no_formas, forma_in = formas_onnx(onnx_p)
    # saída de cada passo (elementos); passos com várias saídas (split) somam todas (marcado "~")
    saida = {}
    aprox = set()
    for s in passos:
        if "out_shape" in s:
            saida[s["step"]] = elems(s["out_shape"])
            continue
        outs = no_formas.get(s["name"])
        if outs is None:
            outs = no_formas.get(s.get("params", {}).get("fused_layers", [s["name"]])[-1], [])
        if len(outs) > 1:
            aprox.add(s["step"])
        saida[s["step"]] = sum(elems(o) for o in outs)
    consumidores = {s["step"]: s.get("next_steps", []) for s in passos}
    linhas = []
    # corte 0 = antes do 1º passo (só a imagem vai para o outro nó)
    linhas.append({"k": 0, "passo": "(entrada)", "tipo": "-", "tensores": 1, "elem": elems(forma_in), "aprox": False})
    for i, s in enumerate(passos[:-1]):
        k = s["step"]
        feitos = {p["step"] for p in passos[: i + 1]}
        vivos = [p for p in feitos if any(c not in feitos for c in consumidores[p])]
        linhas.append({
            "k": k, "passo": s["name"], "tipo": NOMES_TIPO.get(s["kernel_type"], str(s["kernel_type"])),
            "tensores": len(vivos), "elem": sum(saida.get(p, 0) for p in vivos),
            "aprox": any(p in aprox for p in vivos),
        })
    return info, passos, linhas, onnx_p


def mostrar(mid, modelos, melhores=0, arq_csv=None, todos=False):
    info, passos, todas, onnx_p = cortes(mid, modelos)
    validas = [r for r in todas if r["tensores"] == 1 and not r["aprox"]]  # split aberto = ramo
    linhas = todas if todos else validas
    print(f"\n== modelo {mid}: {info['name']}  ({len(passos)} passos; DFG {info['dfg_path']}; formas: {os.path.relpath(onnx_p, RAIZ) if onnx_p else 'ONNX não achado'})")
    print(f"   corte k = nó A roda os passos 1..k, nó B roda k+1..fim. f32 = 4 bytes por elemento.")
    print(f"   {len(validas) - 1} cortes possíveis (tensor unificado) de {len(todas) - 1} fronteiras entre passos" + ("" if not todos else "; '*' = ramo aberto, não cortável"))
    vis = linhas
    if melhores:
        vis = sorted(linhas[1:], key=lambda r: r["elem"])[:melhores]
        vis = sorted(vis, key=lambda r: r["k"])
    mn = min(r["elem"] for r in validas[1:]) if len(validas) > 1 else 0
    print(f"   {'k':>4}  {'tipo':<11} {'tensores':>8} {'elementos':>11} {'dados':>10}  passo")
    for r in vis:
        marca = " <- menor" if r["elem"] == mn and r["k"] > 0 and r in validas else ""
        if r not in validas:
            marca = " *"
        til = "~" if r["aprox"] else " "
        print(f"   {r['k']:>4}  {r['tipo']:<11} {r['tensores']:>8} {r['elem']:>11} {til}{fmt_bytes(4 * r['elem']):>9}  {r['passo']}{marca}")
    if any(r["aprox"] for r in vis):
        print("   ~ = inclui um split: soma todas as saídas dele (pode ser um pouco maior que o real)")
    if arq_csv:
        with open(arq_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["k", "passo", "tipo", "tensores", "elementos", "bytes", "aprox", "cortavel"])
            for r in todas:
                w.writerow([r["k"], r["passo"], r["tipo"], r["tensores"], r["elem"], 4 * r["elem"], int(r["aprox"]), int(r["tensores"] == 1 and not r["aprox"])])
        print(f"   CSV: {arq_csv}")


def main():
    ap = argparse.ArgumentParser(description="Pontos de corte de um modelo e dados enviados em cada um")
    ap.add_argument("--modelo", type=int, help="id do models.json")
    ap.add_argument("--melhores", type=int, default=0, help="mostra só os N cortes com menos dados")
    ap.add_argument("--csv", help="grava todas as fronteiras neste CSV (coluna cortavel)")
    ap.add_argument("--todos", action="store_true", help="mostra também as fronteiras com ramos abertos")
    a = ap.parse_args()
    modelos = carregar_modelos()
    if a.modelo is not None:
        mostrar(a.modelo, modelos, a.melhores, a.csv, a.todos)
        return
    while True:
        print("\nModelos:")
        for k, v in sorted(modelos.items(), key=lambda x: int(x[0])):
            print(f"  {k:>3}  {v['name']}")
        e = input("id do modelo (Enter sai; 'id N' mostra só os N melhores): ").strip()
        if not e:
            return
        partes = e.split()
        try:
            mid = int(partes[0])
            n = int(partes[1]) if len(partes) > 1 else 0
        except ValueError:
            print("entrada inválida")
            continue
        if str(mid) not in modelos:
            print("id não existe")
            continue
        mostrar(mid, modelos, n)


if __name__ == "__main__":
    main()
