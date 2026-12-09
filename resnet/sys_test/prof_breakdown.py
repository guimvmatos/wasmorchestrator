#!/usr/bin/env python3
"""prof_breakdown.py — tempo e bytes de cada etapa de uma inferência (07/12).

Junta o CSV do client com os arquivos que o sys, o handler e os grupos gravam
em resnet/sys_test/ quando o arquivo `prof_on` existe:
  prof_handler.csv, prof_relay.csv, prof_req_<porta>.csv, prof_step_<porta>.csv

  python3 prof_breakdown.py --dir /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test \
      --client ../components/client/prof_0712.csv [--label r18f-gpu ...] [--out prof_out]

Para cada rótulo do client: (1) linha do tempo da requisição em etapas
consecutivas (a soma fecha com o e2e), (2) dentro dos passos, onde vai o tempo
(pesos, cópia pelo ABI, cálculo, GPU), (3) por tipo de operador, (4) bytes e
vazão de cada trecho. Mediana sobre as requisições (p10–p90 entre parênteses).
Grava também CSVs em --out.
"""
import argparse, csv, glob, os, re, statistics as st, sys
from collections import defaultdict

NOMES = {1: "conv", 2: "bn", 3: "relu", 4: "maxpool", 5: "add", 6: "gap", 7: "flatten", 8: "gemm",
         9: "dropout", 10: "sigmoid", 11: "mul", 12: "silu", 13: "split", 14: "concat", 15: "reshape",
         16: "transpose", 17: "matmul", 18: "resize", 19: "slice", 20: "sub", 21: "div", 22: "softmax",
         23: "convbn", 24: "convbnrelu", 25: "convbnsilu", 26: "addrelu"}
DISP = {1: "cpu", 2: "gpu", 3: "rede", 4: "gpu"}


def rd(p):
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


def num(r, k):
    try:
        return float(r[k])
    except (KeyError, ValueError, TypeError):
        return 0.0


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, max(0, int(round(p * (len(v) - 1)))))] if v else 0.0


def fmt(v, unit=1.0, nd=2):
    if not v:
        return "—"
    return f"{st.median(v) / unit:.{nd}f} ({q(v, .1) / unit:.{nd}f}–{q(v, .9) / unit:.{nd}f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--client", required=True)
    ap.add_argument("--label", nargs="*")
    ap.add_argument("--out", default="prof_out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    cli = [r for r in rd(a.client) if r.get("t0_us")]
    if not cli:
        sys.exit("CSV do client sem as colunas t0_us… (client antigo?)")
    labels = a.label or sorted({r["label"] for r in cli}, key=lambda x: [r["label"] for r in cli].index(x))
    H = {int(r["req"]): r for r in rd(os.path.join(a.dir, "prof_handler.csv"))}
    R = defaultdict(list)
    sem_req = []  # linhas da caixa de entrada sem request (versão de 07/12 com o bug do parse)
    for r in rd(os.path.join(a.dir, "prof_relay.csv")):
        if int(r["req"]) == 0:
            sem_req.append(r)
        else:
            R[int(r["req"])].append(r)
    G = defaultdict(list)
    S = defaultdict(list)
    for p in glob.glob(os.path.join(a.dir, "prof_req_*.csv")):
        for r in rd(p):
            G[int(r["req"])].append(r)
    for p in glob.glob(os.path.join(a.dir, "prof_step_*.csv")):
        for r in rd(p):
            S[int(r["req"])].append(r)
    # sem request: casa pelo tempo (chegada entre o handler serializar e o grupo receber)
    if sem_req:
        sem_req.sort(key=lambda x: num(x, "t_first"))
        for rq, h in H.items():
            gs = sorted(G.get(rq, []), key=lambda x: num(x, "t_hdr"))
            if not gs or R.get(rq):
                continue
            lo, hi = num(h, "t_ser"), num(gs[0], "t_hdr")
            for x in sem_req:
                if lo <= num(x, "t_first") <= hi:
                    R[rq].append(x)
                    break

    resumo = []
    for lab in labels:
        rows = [r for r in cli if r["label"] == lab]
        reqs = [int(r["request"]) for r in rows]
        e2e = [num(r, "e2e_ms") for r in rows]
        seg = defaultdict(list)        # etapa da linha do tempo -> [ms]
        comp = defaultdict(list)       # componente dentro dos passos -> [ms por req]
        tipo = defaultdict(lambda: defaultdict(list))  # (tipo, disp) -> componente -> [ms por req]
        hop = defaultdict(lambda: [[], []])  # trecho -> ([bytes], [us])
        relg = defaultdict(lambda: defaultdict(list))  # relógio da GPU: tipo -> {execução, n}
        faltou = 0
        for r in rows:
            rq = int(r["request"])
            h, gs, rs, ss = H.get(rq), sorted(G.get(rq, []), key=lambda x: num(x, "t_hdr")), \
                sorted(R.get(rq, []), key=lambda x: num(x, "t_first")), S.get(rq, [])
            if h is None or not gs:
                faltou += 1
                continue
            ev = [("início", num(r, "t0_us")), ("client serializa", num(r, "t_ser_us")),
                  ("client→handler (conexão + envio)", num(h, "t_read")), ("handler decodifica", num(h, "t_dec")),
                  ("handler lê models.json + grafo + tabela", num(h, "t_json")), ("handler serializa", num(h, "t_ser"))]
            for i, g in enumerate(gs):
                tag = f" [salto {i + 1}]" if len(gs) > 1 else ""
                rl = rs[i] if i < len(rs) else None
                if rl is not None:
                    ev += [(f"chega na caixa de entrada{tag}", num(rl, "t_first")),
                           (f"caixa de entrada lê o quadro{tag}", num(rl, "t_read")),
                           (f"fila da caixa de entrada{tag}", num(rl, "t_deq"))]
                    hop["caixa de entrada lê"][0].append(num(rl, "bytes")); hop["caixa de entrada lê"][1].append(num(rl, "t_read") - num(rl, "t_first"))
                    hop["caixa de entrada → grupo"][0].append(num(rl, "bytes")); hop["caixa de entrada → grupo"][1].append(num(rl, "t_written") - num(rl, "t_conn"))
                ev += [(f"grupo aceita a conexão{tag}", num(g, "t_hdr")), (f"grupo lê o quadro{tag}", num(g, "t_read")),
                       (f"grupo decodifica{tag}", num(g, "t_dec")), (f"passos do modelo{tag}", num(g, "t_steps_end")),
                       (f"grupo responde ao client{tag}", num(g, "t_end"))]
                if num(g, "rep_bytes") > 0:
                    hop["grupo → client (write)"][0].append(num(g, "rep_bytes")); hop["grupo → client (write)"][1].append(num(g, "rep_write_us"))
            ev += [("resposta chega ao client", num(r, "t_recv_us")), ("client decodifica", num(r, "t_dec_us"))]
            for (n0, t0), (n1, t1) in zip(ev, ev[1:]):
                seg[n1].append((t1 - t0) / 1000)
            hop["client → handler"][0].append(num(r, "req_bytes")); hop["client → handler"][1].append(num(h, "t_read") - num(r, "t_ser_us"))
            hop["handler → caixa de entrada (connect+write+ack)"][0].append(num(h, "out_bytes")); hop["handler → caixa de entrada (connect+write+ack)"][1].append(num(h, "t_ack") - num(h, "t_ser"))
            # dentro dos passos
            c = defaultdict(float)
            t = defaultdict(lambda: defaultdict(float))
            gpu_rel = defaultdict(lambda: defaultdict(float))
            dur_steps = 0.0
            for x in ss:
                d = int(num(x, "disp")); k = NOMES.get(int(num(x, "ktype")), x["ktype"]); dur = num(x, "dur_us")
                dur_steps += dur
                if d == 1:
                    kc = num(x, "kcomp_ns") / 1000; call = num(x, "call_us"); w = num(x, "w_us")
                    parts = {"cpu: leitura de pesos (cache)": w, "cpu: cálculo no kernel": kc,
                             "cpu: cópia pelo ABI + travessia": max(0.0, call - kc),
                             "cpu: resto do passo (monta Data, aloca saída)": max(0.0, dur - w - call)}
                    abi_bytes = 4 * (num(x, "in_elems") + num(x, "out_elems") + num(x, "w_elems") + num(x, "abi_back_in") + num(x, "abi_back_out"))
                    hop["ABI host↔kernel (CPU)"][0].append(abi_bytes); hop["ABI host↔kernel (CPU)"][1].append(max(1.0, call - kc))
                elif d in (2, 4):
                    up, sy, dn = num(x, "up_us"), num(x, "sync_us"), num(x, "down_us")
                    parts = {"gpu (CPU): upload": up, "gpu (CPU): download (inclui esperar a GPU terminar)": dn,
                             "gpu (CPU): preparo + envio do comando": max(0.0, dur - up - sy - dn)}
                    if sy > 0:
                        parts["gpu (CPU): espera por passo (medição antiga)"] = sy
                    gns, gap = num(x, "gpu_ns"), num(x, "gap_ns")
                    if gns > 0 or gap > 0:
                        gpu_rel[k]["execução na GPU"] += gns / 1e6
                        gpu_rel["_tot"]["execução na GPU"] += gns / 1e6
                        gpu_rel["_tot"]["GPU parada entre passos"] += gap / 1e6
                        gpu_rel[k]["n"] += 1
                    if up > 0:
                        hop["GPU upload"][0].append(4 * num(x, "in_elems")); hop["GPU upload"][1].append(up)
                    if dn > 0:
                        hop["GPU download"][0].append(4 * num(x, "out_elems")); hop["GPU download"][1].append(dn)
                else:
                    parts = {"rede: serializa": num(x, "net_ser_us"), "rede: connect": num(x, "net_conn_us"),
                             "rede: write": num(x, "net_write_us"), "rede: ack": num(x, "net_ack_us")}
                    parts["rede: resto"] = max(0.0, dur - sum(parts.values()))
                    hop["grupo → grupo (write+ack)"][0].append(num(x, "net_bytes")); hop["grupo → grupo (write+ack)"][1].append(num(x, "net_write_us") + num(x, "net_ack_us"))
                for n, v in parts.items():
                    c[n] += v / 1000
                    t[(k, DISP.get(d, "?"))][n.split(": ", 1)[1]] += v / 1000
                t[(k, DISP.get(d, "?"))]["total"] += dur / 1000
                t[(k, DISP.get(d, "?"))]["n"] += 1
            passos = sum((num(g, "t_steps_end") - num(g, "t_dec")) for g in gs) / 1000
            c["entre passos (fila, rota, log)"] = max(0.0, passos - dur_steps / 1000)
            for n, v in c.items():
                comp[n].append(v)
            for kd, dd in t.items():
                for n, v in dd.items():
                    tipo[kd][n].append(v)
            for kd, dd in gpu_rel.items():
                for n, v in dd.items():
                    relg[kd][n].append(v)

        n_ok = len(rows) - faltou
        out = [f"\n=== {lab}: {n_ok} requisições com perfil completo" + (f" ({faltou} sem handler/grupo)" if faltou else "")]
        out.append(f"e2e no client: {fmt(e2e)} ms")
        tot = st.median(e2e) if e2e else 1
        out.append("\n1) Linha do tempo (etapas consecutivas; a soma fecha com o e2e)")
        for n, v in seg.items():
            out.append(f"   {n:<48}{fmt(v):>26} ms  {100 * st.median(v) / tot:5.1f}%")
            resumo.append((lab, "etapa", n, st.median(v), q(v, .1), q(v, .9)))
        out.append("\n2) Dentro dos passos (soma por requisição)")
        for n, v in sorted(comp.items(), key=lambda kv: -st.median(kv[1])):
            out.append(f"   {n:<48}{fmt(v):>26} ms  {100 * st.median(v) / tot:5.1f}%")
            resumo.append((lab, "componente", n, st.median(v), q(v, .1), q(v, .9)))
        out.append("\n3) Por tipo de operador (soma por requisição; ms)")
        for (k, d), dd in sorted(tipo.items(), key=lambda kv: -st.median(kv[1]["total"])):
            det = "  ".join(f"{n} {st.median(v):.2f}" for n, v in dd.items() if n not in ("total", "n") and st.median(v) > 0.005)
            out.append(f"   {k:<11}{d:<5} passos {int(st.median(dd['n'])):>3}  total {st.median(dd['total']):8.2f}   {det}")
            resumo.append((lab, "tipo", f"{k}/{d}", st.median(dd["total"]), q(dd["total"], .1), q(dd["total"], .9)))
        if relg:
            out.append("\n5) Relógio da GPU (marcas de tempo da própria GPU; soma por requisição; ms)")
            tt = relg.pop("_tot", {})
            for n_, v in tt.items():
                out.append(f"   {n_:<48}{fmt(v):>26} ms")
                resumo.append((lab, "gpu_relogio", n_, st.median(v), q(v, .1), q(v, .9)))
            for k, dd in sorted(relg.items(), key=lambda kv: -st.median(kv[1]["execução na GPU"])):
                v = dd["execução na GPU"]
                out.append(f"   {k:<11} passos {int(st.median(dd['n'])):>3}   execução {st.median(v):8.3f} ms")
                resumo.append((lab, "gpu_tipo", k, st.median(v), q(v, .1), q(v, .9)))
        out.append("\n4) Bytes e vazão por trecho (mediana por ocorrência)")
        for n, (b, us) in hop.items():
            if not b:
                continue
            mbps = [bb / max(u, 1.0) for bb, u in zip(b, us)]  # bytes/µs = MB/s
            out.append(f"   {n:<48} {st.median(b) / 1e6:9.3f} MB  {st.median(us) / 1000:8.3f} ms  {st.median(mbps):9.1f} MB/s  (n={len(b)})")
            resumo.append((lab, "trecho_MBps", n, st.median(mbps), st.median(b), st.median(us)))
        print("\n".join(out))
        with open(os.path.join(a.out, f"breakdown_{re.sub(r'[^A-Za-z0-9_-]', '_', lab)}.txt"), "w") as f:
            f.write("\n".join(out) + "\n")
    with open(os.path.join(a.out, "resumo.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["label", "grupo", "item", "mediana", "p10_ou_bytes", "p90_ou_us"])
        w.writerows(resumo)
    print(f"\ntabelas em {a.out}/")


if __name__ == "__main__":
    main()
