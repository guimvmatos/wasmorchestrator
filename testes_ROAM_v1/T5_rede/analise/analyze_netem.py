#!/usr/bin/env python3
"""Recalcula os resultados de X1 e X3 a partir de entrada/. Uso: python3 analyze_netem.py"""
import csv, statistics as st, os
H = os.path.dirname(os.path.abspath(__file__))
def q(v, p): v = sorted(v); return v[min(len(v) - 1, int(round(p * (len(v) - 1))))]
out = []
# ---------- X1 ----------
rows = list(csv.DictReader(open(f"{H}/entrada/x1/x1.csv")))
lab = {}
for r in rows: lab.setdefault(r["label"], []).append(r)
x1 = []
RTT = {"base": 0, "rtt1": 1, "rtt5": 5, "rtt10": 10, "rtt25": 25, "bw100": 0}
for l, v in lab.items():
    e = [float(r["e2e_ms"]) for r in v]
    ob, cond = l.split("-")[2], l.split("-")[3]
    x1.append(dict(test="X1", outbox=ob, condition=cond, added_rtt_ms=RTT.get(cond.replace("base2", "base"), 0),
                   bw=("100mbit" if cond == "bw100" else "line"), n=len(e), wrong_top1=sum(r["top1"] != "530" for r in v),
                   median_ms=round(st.median(e), 1), mean_ms=round(st.mean(e), 1), p95_ms=round(q(e, .95), 1), p99_ms=round(q(e, .99), 1),
                   valid=("no (bw100 left applied)" if l.endswith("off-base") else "yes")))
with open(f"{H}/x1_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(x1[0])); w.writeheader(); w.writerows(x1)
def fit(pts):
    n = len(pts); mx = sum(x for x, _ in pts) / n; my = sum(y for _, y in pts) / n
    b = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts); a = my - b * mx
    ss = sum((y - my) ** 2 for _, y in pts); r2 = 1 - sum((y - a - b * x) ** 2 for x, y in pts) / ss
    return a, b, r2
M = {(r["outbox"], r["condition"]): r["median_ms"] for r in x1}
on = [(0, M[("on", "base")]), (1, M[("on", "rtt1")]), (5, M[("on", "rtt5")]), (10, M[("on", "rtt10")]), (25, M[("on", "rtt25")])]
off = [(0, M[("off", "base2")]), (10, M[("off", "rtt10")]), (25, M[("off", "rtt25")])]
a1, b1, r1 = fit(on); a0, b0, r0 = fit(off)
print("X1 outbox ON : slope %.1f ms/ms RTT, R2 %.4f, k = %.2f RTT/hop (25 hops)" % (b1, r1, b1 / 25))
print("X1 outbox OFF: slope %.1f ms/ms RTT, R2 %.4f, k = %.2f RTT/hop (25 hops)" % (b0, r0, b0 / 25))
LINE = 1e9  # enlace peach-mario de 1 GbE: a base ja inclui bytes/1 Gbit/s
d = M[("on", "bw100")] - M[("on", "base")]
pred = 9.13e6 * 8 * (1 / 100e6 - 1 / LINE) * 1000; naive = 9.13e6 * 8 / 100e6 * 1000
print("X1 bw100: measured +%.1f ms; predicted bytes*(1/100M-1/1G) +%.1f ms (error %+.1f%%); naive bytes/100M +%.1f ms (error %+.1f%%)" % (d, pred, 100*(d-pred)/pred, naive, 100*(d-naive)/naive))
# ---------- X3 ----------
R0 = list(csv.DictReader(open(f"{H}/entrada/x3/ufscar_x3.csv")))
x3 = []; ctl = []
for c in ["base", "rtt10", "bw100", "bw10"]:
    R = [r for r in R0 if r["label"] == "r18F-x3-" + c]
    S = list(csv.DictReader(open(f"{H}/entrada/x3/ufscar_x3_ctl_{c}.csv")))
    T0 = int(S[0]["t_committed_ms"]); R = [r for r in R if int(r["timestamp_ms"]) > T0 - 120000]
    def score(o):
        bad = 0
        for r in R:
            end = int(r["timestamp_ms"]) + o; e = float(r["e2e_ms"]); s = end - e; l = None
            for x in S:
                if s >= int(x["t_committed_ms"]): l = x["label"]
            if l is None or any(s < int(x["t_committed_ms"]) < end for x in S): continue
            if ("tudo" in l) != (e < 200): bad += 1
        return bad
    b = min((score(o), o) for o in range(-30000, 30001, 250)); b = min((score(o), o) for o in range(b[1] - 300, b[1] + 301, 10))
    off_ms = b[1]; G = {}; fly = []
    for r in R:
        end = int(r["timestamp_ms"]) + off_ms; e = float(r["e2e_ms"]); s = end - e
        if any(s < int(x["t_committed_ms"]) < end for x in S): fly.append(r); continue
        l = "before"
        for x in S:
            if s >= int(x["t_committed_ms"]): l = x["label"]
        G.setdefault(l, []).append(e)
    for l, v in G.items():
        if l == "before": continue
        x3.append(dict(test="X3", condition=c, config=l, n=len(v), median_ms=round(st.median(v), 1), mean_ms=round(st.mean(v), 1),
                       p95_ms=round(q(v, .95), 1), max_ms=round(max(v), 1)))
    for x in S:
        ctl.append(dict(condition=c, config=x["label"], prepare_ms=int(x["t_prepared_ms"]) - int(x["t_start_ms"]),
                        commit_ms=int(x["t_committed_ms"]) - int(x["t_prepared_ms"]), ok=x["ok"], built=x["built"]))
    print(f"X3 {c}: requests {len(R)}, wrong top1 {sum(r['top1'] != '530' for r in R)}, in flight at a commit {len(fly)} "
          f"(wrong {sum(r['top1'] != '530' for r in fly)}), changes {len(S)} ok {sum(x['ok'] == '1' for x in S)}, luigi clock offset {off_ms} ms, misclassified {b[0]}")
for name, data in (("x3_summary.csv", x3), ("x3_controller.csv", ctl)):
    with open(f"{H}/{name}", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
# ---------- X3: modelo de custo (bytes/banda e RTT) ----------
T = {"T1000 1-28, mario cauda": [200704], "T1000 1-19, mario resto": [401408], "T1000 1-10, mario resto": [802816],
     "mario cabeca, T1000 resto": [602112, 401408], "T1000, mario meio, T1000": [802816, 200704],
     "mario, T1000 meio, mario": [602112, 802816, 200704]}
med = {(r["condition"], r["config"]): r["median_ms"] for r in x3}
cm = []
for cfg, bs in T.items():
    tot = sum(bs); base = med[("base", cfg)]
    row = dict(config=cfg, crossings=len(bs), bytes_crossing=tot, base_median_ms=base)
    for c, bw in (("bw100", 100e6), ("bw10", 10e6)):
        pred = tot * 8 * (1 / bw - 1 / LINE) * 1000; meas = med[(c, cfg)] - base
        row[f"{c}_pred_ms"] = round(pred, 1); row[f"{c}_meas_ms"] = round(meas, 1); row[f"{c}_err_pct"] = round(100 * (meas - pred) / pred, 1)
    d = med[("rtt10", cfg)] - base
    row["rtt10_delta_ms"] = round(d, 1); row["rtt_per_crossing"] = round(d / 10 / len(bs), 2)
    cm.append(row)
with open(f"{H}/x3_cost_model.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(cm[0])); w.writeheader(); w.writerows(cm)
for r in cm: print(r)
