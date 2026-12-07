#!/usr/bin/env python3
"""analyze_conc.py — análise do experimento de concorrência + cortes (01/12).

  python3 analyze_conc.py <pasta conc_...> --resnet <dir resnet/> --logs <receiver_logs*.jsonl ...>

Gera, dentro da pasta do experimento:
  windows.csv / tab_windows.tex   latência por cliente em cada janela (1 cliente, 2, ..., 10, depois de cada fase)
  fig_conc_timeline.pdf/.png      latência de cada cliente ao longo do tempo, com o início de cada cliente e o corte
  verify_summary.txt              checagem do caminho de 100% das requisições concluídas
  verify_failures.csv             requisições que falharam em alguma regra (se houver)

Regras da checagem (por requisição concluída no CSV do cliente):
  R1 todas as linhas de log da requisição têm o MESMO model_id cru (uma versão só) e a chave do cliente;
  R2 nenhuma linha marcou ver_miss (versão carimbada ausente no histórico do nó);
  R3 os passos executados (dispatch local / gpu-resident / *-split) são exatamente todos os passos do modelo;
  R4 cada passo executado rodou no nó que a versão carimbada manda (sem corte -> grupo do nó de entrada).
"""
import argparse
import collections
import csv
import glob
import json
import os
import statistics as st

EXEC = {"local", "gpu-resident", "gpu-resident-split", "local-split"}


def pct(v, p):
    v = sorted(v)
    if not v:
        return float("nan")
    k = (len(v) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def load_steps(resnet, model):
    reg = json.load(open(os.path.join(resnet, "models.json")))
    dfg = json.load(open(os.path.join(resnet, reg[str(model)]["dfg_path"])))
    return sorted(s["step"] for s in dfg["steps"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--resnet", required=True)
    ap.add_argument("--logs", nargs="*", default=[])
    a = ap.parse_args()
    ev = json.load(open(os.path.join(a.run, "events.json")))
    cfg = ev["cfg"]
    names = [c["name"] for c in cfg["clients"]]
    cl = ev["clients"]
    starts = [cl[n]["t_start_ms"] for n in names if n in cl]
    t0 = min(starts)

    # ---------- dados dos clientes ----------
    reqs = {}          # rid -> dict
    per_client = collections.defaultdict(list)
    for n in names:
        p = os.path.join(a.run, f"{n}.csv")
        if not os.path.exists(p):
            continue
        rows = list(csv.DictReader(open(p)))
        for i, r in enumerate(rows):
            t_done = int(r["timestamp_ms"])
            e2e = float(r["e2e_ms"])
            d = dict(client=n, key=cl[n]["key"], rid=int(r["request"]), t_done=t_done, t_send=t_done - e2e,
                     e2e=e2e, top1=r["top1"], first=(i == 0))
            reqs[d["rid"]] = d
            per_client[n].append(d)

    # ---------- janelas ----------
    wins = []
    order_starts = sorted((cl[n]["t_start_ms"], n) for n in names if n in cl)
    phases = ev.get("phases", [])
    first_phase = phases[0]["t_start_ms"] if phases else ev.get("t_end_ms")
    for i, (ts, n) in enumerate(order_starts):
        te = order_starts[i + 1][0] if i + 1 < len(order_starts) else first_phase
        wins.append((f"{i + 1} cliente" + ("s" if i else ""), ts, te))
    for j, ph in enumerate(phases):
        te = phases[j + 1]["t_start_ms"] if j + 1 < len(phases) else ev["t_end_ms"]
        wins.append((f"após {ph['label']}", ph["t_done_ms"], te))
    with open(os.path.join(a.run, "windows.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["window", "t_from_s", "t_to_s", "client", "n", "median_ms", "p95_ms", "mean_ms"])
        table = []
        for lab, ts, te in wins:
            row = [lab]
            for n in names:
                v = [d["e2e"] for d in per_client[n] if ts <= d["t_done"] < te and not d["first"]]
                if v:
                    w.writerow([lab, round((ts - t0) / 1000, 1), round((te - t0) / 1000, 1), n, len(v),
                                round(st.median(v), 1), round(pct(v, 95), 1), round(st.mean(v), 1)])
                row.append(st.median(v) if v else None)
            table.append(row)
    with open(os.path.join(a.run, "tab_windows.tex"), "w") as f:
        f.write("\\begin{table*}[t]\n\\centering\n\\caption{Median end-to-end latency (ms) per client as clients join "
                "every 30~s and after the live cuts. Clients \\_1 have priority~1 and are cut; clients \\_2 keep the "
                "original placement.}\n\\label{tab:conc-windows}\n\\small\n\\setlength{\\tabcolsep}{3pt}\n")
        f.write("\\begin{tabular}{@{}l" + "r" * len(names) + "@{}}\n\\toprule\n")
        f.write("Window & " + " & ".join(n.replace("_", "\\_") for n in names) + " \\\\\n\\midrule\n")
        for row in table:
            cells = ["--" if x is None else (f"{x:,.0f}".replace(",", "{,}")) for x in row[1:]]
            f.write(row[0].replace("_", "\\_") + " & " + " & ".join(cells) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

    # ---------- figura ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        COL = {6: "#2a78d6", 7: "#1baf7a", 8: "#eb6834", 9: "#6250d6", 3: "#c0396b"}
        NM = {6: "R18F", 7: "R34F", 8: "R50F", 9: "VGG16-BN", 3: "YOLO26n"}
        plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
        models = []
        for n in names:
            if cl[n]["model"] not in models:
                models.append(cl[n]["model"])
        fig, axs = plt.subplots(len(models), 1, figsize=(7.0, 1.25 * len(models) + 0.6), sharex=True)
        axs = list(axs) if len(models) > 1 else [axs]
        for ax, m in zip(axs, models):
            for n in names:
                if cl[n]["model"] != m:
                    continue
                pr = cl[n]["prio"]
                xs = [(d["t_done"] - t0) / 1000 for d in per_client[n]]
                ys = [d["e2e"] for d in per_client[n]]
                ax.scatter(xs, ys, s=6, marker="o" if pr else "^", color=COL.get(m, "#555") if pr else "#9a9994",
                           alpha=0.8 if pr else 0.6, linewidths=0, zorder=3, label=f"{n} (prio {pr})")
            for i, (ts, n) in enumerate(order_starts):
                ax.axvline((ts - t0) / 1000, color="#c9c8c3", lw=0.5, ls=(0, (2, 2)), zorder=1)
            for ph in phases:
                ax.axvline((ph["t_done_ms"] - t0) / 1000, color="#0b0b0b", lw=1.0, zorder=2)
            ax.set_yscale("log")
            ax.grid(axis="y", color="#e6e5e1", lw=0.5, zorder=0)
            ax.set_ylabel(NM.get(m, str(m)), fontsize=7.5)
            ax.legend(loc="upper left", fontsize=6, frameon=False, markerscale=1.5, handletextpad=0.2)
        top = axs[0]
        for i, (ts, n) in enumerate(order_starts):
            top.text((ts - t0) / 1000, 1.03, str(i + 1), transform=top.get_xaxis_transform(), fontsize=6.5,
                     color="#52514e", ha="center", va="bottom")
        for ph in phases:
            top.text((ph["t_done_ms"] - t0) / 1000, 1.03, "cuts", transform=top.get_xaxis_transform(), fontsize=7,
                     fontweight="bold", ha="left", va="bottom")
        axs[-1].set_xlabel("Time since the first client started (s); numbers mark when each client joined")
        fig.supylabel("End-to-end latency (ms, log)", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(a.run, "fig_conc_timeline.pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(a.run, "fig_conc_timeline.png"), dpi=200, bbox_inches="tight")
    except ImportError:
        print("matplotlib ausente: figura não gerada")

    # ---------- checagem de caminho ----------
    if not a.logs:
        print("sem --logs: checagem de caminho não feita")
        return
    files = [f for pat in a.logs for f in glob.glob(pat)]
    lines = collections.defaultdict(list)
    nl = bad_json = 0
    for fp in files:
        for raw in open(fp):
            try:
                o = json.loads(raw)
            except json.JSONDecodeError:
                bad_json += 1
                continue
            if "mid" not in o:
                continue  # linha de versão antiga do receiver
            rid = o.get("request")
            if rid in reqs:
                lines[rid].append(o)
                nl += 1
    entry_group = cfg["groups"][cfg["entry"]]
    plan = {}  # (key, version) -> ranges
    for r in ev.get("resets", []):
        plan[(int(r["key"]), int(r["version"]))] = []
    for c in ev.get("cuts", []):
        if c["ok"]:
            plan[(int(c["key"]), int(c["version"]))] = c["ranges"]
    steps_of = {}
    fails = []
    stats = collections.Counter()
    by_key_ver = collections.Counter()
    for rid, d in reqs.items():
        L = lines.get(rid, [])
        key = d["key"]
        model = key & 0xFF
        if model not in steps_of:
            steps_of[model] = load_steps(a.resnet, model)
        why = []
        if not L:
            why.append("sem_log")
        else:
            mids = {o["mid"] for o in L}
            if len(mids) != 1:
                why.append(f"R1_versoes={sorted(m >> 16 for m in mids)}")
            mid = L[0]["mid"]
            if (mid & 0xFFFF) != key:
                why.append(f"R1_chave={mid & 0xFFFF}")
            if any(o.get("ver_miss") for o in L):
                why.append("R2_ver_miss")
            ex = [o for o in L if o.get("dispatch") in EXEC]
            got = sorted({o["step"] for o in ex})
            if got != steps_of[model]:
                miss = sorted(set(steps_of[model]) - set(got))
                extra = sorted(set(got) - set(steps_of[model]))
                why.append(f"R3_faltam={miss[:5]}_sobram={extra[:5]}")
            ver = mid >> 16
            rng = plan.get((key, ver), [] if ver == 0 else None)
            if rng is None:
                why.append(f"R4_versao_{ver}_desconhecida")
            else:
                for o in ex:
                    exp = next((r["no"] for r in rng if r["de"] <= o["step"] <= r["ate"]), entry_group)
                    if o["node"] != exp:
                        why.append(f"R4_passo{o['step']}_em_{o['node']}_esperado_{exp}")
                        break
            by_key_ver[(key, ver)] += 1
        stats["total"] += 1
        if why:
            stats["falhou"] += 1
            fails.append((rid, d["client"], key, ";".join(why)))
        else:
            stats["ok"] += 1
    # requisições em voo em cada corte (cliente e controlador no mesmo relógio: luigi)
    inflight = []
    for c in ev.get("cuts", []):
        if not c["ok"] or not c["t_committed_ms"]:
            continue
        tc = c["t_committed_ms"]
        fl = [d for d in reqs.values() if d["key"] == c["key"] and d["t_send"] < tc < d["t_done"]]
        okf = sum(1 for d in fl if not any(f[0] == d["rid"] for f in fails))
        inflight.append((c["client"], c["version"], len(fl), okf))
    with open(os.path.join(a.run, "verify_failures.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["request", "client", "key", "motivo"])
        w.writerows(fails)
    with open(os.path.join(a.run, "verify_summary.txt"), "w") as f:
        f.write(f"arquivos de log: {len(files)}; linhas usadas: {nl}; linhas ilegíveis: {bad_json}\n")
        f.write(f"requisições concluídas: {stats['total']}; caminho válido: {stats['ok']}; falhas: {stats['falhou']}\n")
        f.write("por chave e versão (requisições):\n")
        for (k, v), n in sorted(by_key_ver.items()):
            f.write(f"  chave {k} v{v}: {n}\n")
        f.write("em voo no commit de cada corte (cliente, versão nova, em voo, com caminho válido):\n")
        for x in inflight:
            f.write(f"  {x[0]} v{x[1]}: {x[2]} em voo, {x[3]} válidas\n")
        top = collections.Counter(r[3].split(";")[0].split("=")[0] for r in fails)
        if top:
            f.write("tipos de falha: " + ", ".join(f"{k} {v}" for k, v in top.most_common()) + "\n")
    print(open(os.path.join(a.run, "verify_summary.txt")).read())


if __name__ == "__main__":
    main()
