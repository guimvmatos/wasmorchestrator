#!/usr/bin/env python3
"""Figuras de X1 e X3 a partir de entrada/ e dos CSVs gerados por analyze_netem.py."""
import csv, os, statistics as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
H = os.path.dirname(os.path.abspath(__file__)); F = H + "/../figuras/"
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]; INK = "#333333"; MUTED = "#777777"
def save(fig, n): fig.savefig(F + n + ".pdf", bbox_inches="tight"); fig.savefig(F + n + ".png", dpi=200, bbox_inches="tight"); plt.close(fig)
x1 = list(csv.DictReader(open(H + "/x1_summary.csv")))
x3 = list(csv.DictReader(open(H + "/x3_summary.csv")))
cm = list(csv.DictReader(open(H + "/x3_cost_model.csv")))
ctl = list(csv.DictReader(open(H + "/x3_controller.csv")))
# ---------- F1: X1 latency vs added RTT ----------
def pts(ob, conds):
    m = {r["condition"]: r for r in x1 if r["outbox"] == ob}
    return [(float(m[c]["added_rtt_ms"]), float(m[c]["median_ms"]) / 1000, float(m[c]["p95_ms"]) / 1000) for c in conds]
on = pts("on", ["base", "rtt1", "rtt5", "rtt10", "rtt25"]); off = pts("off", ["base2", "rtt10", "rtt25"])
def fit(p):
    n = len(p); mx = sum(x for x, *_ in p) / n; my = sum(y for _, y, _ in p) / n
    b = sum((x - mx) * (y - my) for x, y, _ in p) / sum((x - mx) ** 2 for x, *_ in p); return my - b * mx, b
fig, ax = plt.subplots(figsize=(3.6, 2.6))
for p, col, lab in ((off, C[1], "new connection per hop"), (on, C[0], "persistent connection (outbox)")):
    a, b = fit(p)
    ax.plot([0, 25], [a, a + 25 * b], color=col, lw=1.2, alpha=.6)
    ax.plot([x for x, *_ in p], [y for _, y, _ in p], "o", color=col, ms=5, mec="white", mew=1.2, label=lab)
    ax.text(25.6, a + 25 * b, f"{b*1000:.0f} ms/ms\nk = {b*1000/25:.1f} RTT/hop", color=INK, va="center", fontsize=8)
ax.set_xlabel("Added RTT between nodes (ms)"); ax.set_ylabel("End-to-end latency (s)")
ax.set_xlim(-1, 25.5); ax.set_ylim(0, 6.8); ax.legend(frameon=False, loc="upper left", fontsize=8)
ax.set_title("ResNet-18, 25 inter-node hops per request", fontsize=9, color=INK, loc="left")
save(fig, "fig_x1_rtt_slope")
# ---------- F2: X3 timeline (4 small multiples) ----------
import importlib.util
R0 = list(csv.DictReader(open(H + "/entrada/x3/ufscar_x3.csv")))
OFF = {"base": 25240, "rtt10": 24230, "bw100": 24970, "bw10": 24140}
NAMES = {"base": "1 GbE (no netem)", "rtt10": "+10 ms RTT", "bw100": "100 Mbit/s", "bw10": "10 Mbit/s"}
SHORT = {"tudo T1000": "T1000", "fim: tudo T1000": "T1000", "T1000 1-10, mario resto": "T|M@10", "T1000 1-19, mario resto": "T|M@19",
         "T1000 1-28, mario cauda": "T|M@28", "mario cabeca, T1000 resto": "M|T@19", "T1000, mario meio, T1000": "T|M|T",
         "mario, T1000 meio, mario": "M|T|M"}
fig, axs = plt.subplots(4, 1, figsize=(7.0, 6.4), sharex=False)
for ax, c in zip(axs, ["base", "rtt10", "bw100", "bw10"]):
    S = list(csv.DictReader(open(H + f"/entrada/x3/ufscar_x3_ctl_{c}.csv"))); T0 = int(S[0]["t_committed_ms"])
    R = [r for r in R0 if r["label"] == "r18F-x3-" + c and int(r["timestamp_ms"]) > T0 - 120000]
    xs = [(int(r["timestamp_ms"]) + OFF[c] - float(r["e2e_ms"]) - T0) / 1000 for r in R]; ys = [float(r["e2e_ms"]) / 1000 for r in R]
    cps = [(int(x["t_committed_ms"]) - T0) / 1000 for x in S]
    for i, x in enumerate(S):
        if i + 1 < len(S):
            ax.axvspan(cps[i], cps[i + 1], color=("#f4f4f4" if i % 2 else "white"), lw=0)
            ax.text((cps[i] + cps[i + 1]) / 2, 6.3, SHORT[x["label"]], ha="center", va="top", fontsize=6, color=MUTED)
    for t in cps: ax.axvline(t, color="#bbbbbb", lw=0.6)
    ax.scatter(xs, ys, s=4, color=C[0], lw=0)
    ax.set_yscale("log"); ax.set_ylim(0.03, 7); ax.set_xlim(-3, cps[-1] + 8); ax.set_yticks([0.05, 0.1, 0.5, 1, 5]); ax.set_yticklabels(["0.05", "0.1", "0.5", "1", "5"])
    ax.text(-2.5, 0.4, NAMES[c], ha="left", fontsize=8, color=INK, fontweight="bold")
    ax.grid(axis="x", visible=False)
axs[-1].set_xlabel("Time since first placement update (s)"); axs[1].set_ylabel("End-to-end latency (s, log)")
axs[0].set_title("Live re-placement of ResNet-18F between T1000 and a CPU node (15 updates per condition; vertical lines = commits)", fontsize=8.5, color=INK, loc="left")
fig.tight_layout(h_pad=0.6); save(fig, "fig_x3_timeline")
# ---------- F3: X3 increment over base per config ----------
order = ["T1000 1-28, mario cauda", "T1000 1-19, mario resto", "T1000 1-10, mario resto", "mario cabeca, T1000 resto", "T1000, mario meio, T1000", "mario, T1000 meio, mario"]
lbl = ["T→M @28\n200 KB", "T→M @19\n401 KB", "T→M @10\n802 KB", "M→T @19\n602+401 KB", "T→M→T\n802+200 KB", "M→T→M\n602+802+200 KB"]
med = {(r["condition"], r["config"]): float(r["median_ms"]) for r in x3}
fig, ax = plt.subplots(figsize=(7.0, 2.6)); w = 0.26
for j, (c, col) in enumerate((("rtt10", C[3]), ("bw100", C[2]), ("bw10", C[1]))):
    vals = [med[(c, o)] - med[("base", o)] for o in order]
    xs = [i + (j - 1) * w for i in range(len(order))]
    ax.bar(xs, vals, w * 0.92, color=col, label=NAMES[c], edgecolor="white", lw=0.6)
    for x, v in zip(xs, vals): ax.text(x, v + 12, f"{v:.0f}", ha="center", fontsize=6.5, color=INK)
pred = {r["config"]: float(r["bw10_pred_ms"]) for r in cm}
for i, o in enumerate(order):
    ax.plot([i + w - w * 0.46, i + w + w * 0.46], [pred[o]] * 2, color=INK, lw=1.4)
ax.plot([], [], color=INK, lw=1.4, label="bytes/bandwidth prediction (10 Mbit/s)")
ax.set_xticks(range(len(order))); ax.set_xticklabels(lbl, fontsize=7); ax.set_ylabel("Added latency over 1 GbE (ms)")
ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left"); ax.set_ylim(0, 1700); ax.grid(axis="x", visible=False)
save(fig, "fig_x3_increment")
# ---------- F4: predicted vs measured (bandwidth term) ----------
fig, ax = plt.subplots(figsize=(3.2, 3.0))
P = [(float(r["bw10_pred_ms"]), float(r["bw10_meas_ms"])) for r in cm]; Q = [(float(r["bw100_pred_ms"]), float(r["bw100_meas_ms"])) for r in cm]
x1d = [r for r in x1 if r["outbox"] == "on"]; b0 = [float(r["median_ms"]) for r in x1d if r["condition"] == "base"][0]; bw = [float(r["median_ms"]) for r in x1d if r["condition"] == "bw100"][0]
X1p = (9.13e6 * 8 * (1 / 100e6 - 1 / 1e9) * 1000, bw - b0)
ax.plot([5, 2000], [5, 2000], color=MUTED, lw=0.8, ls="--"); ax.fill_between([5, 2000], [5 * 0.9, 1800], [5 * 1.1, 2200], color="#eeeeee", lw=0)
ax.scatter(*zip(*Q), s=26, color=C[2], label="live placement, 100 Mbit/s", edgecolor="white", lw=0.8, zorder=3)
ax.scatter(*zip(*P), s=26, color=C[1], label="live placement, 10 Mbit/s", edgecolor="white", lw=0.8, zorder=3)
ax.scatter([X1p[0]], [X1p[1]], s=34, marker="D", color=C[0], label="fixed placement, 100 Mbit/s", edgecolor="white", lw=0.8, zorder=3)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(8, 2000); ax.set_ylim(8, 2000)
ax.set_xlabel("Predicted added latency (ms)\nbytes × (1/bw − 1/1 Gbit/s)"); ax.set_ylabel("Measured added latency (ms)")
ax.text(12, 1300, "±10% band", fontsize=7, color=MUTED); ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.93))
save(fig, "fig_netem_bw_pred_vs_meas")
# ---------- F5: RTTs per crossing ----------
fig, ax = plt.subplots(figsize=(3.6, 2.5))
sizes = [("200 KB", "T1000 1-28, mario cauda"), ("401 KB", "T1000 1-19, mario resto"), ("802 KB", "T1000 1-10, mario resto")]
v = [float(next(r for r in cm if r["config"] == o)["rtt_per_crossing"]) for _, o in sizes]
ax.bar(range(3), v, 0.55, color=C[3], edgecolor="white")
for i, y in enumerate(v): ax.text(i, y + 0.2, f"{y:.1f}", ha="center", fontsize=8, color=INK)
ax.axhline(1.72, color=C[0], lw=1.4, label="X1, back-to-back hops: k = 1.7"); ax.legend(frameon=False, fontsize=7.5, loc="upper left")
ax.set_xticks(range(3)); ax.set_xticklabels([s for s, _ in sizes]); ax.set_xlabel("Tensor crossing the cut (X3, after 1–3 s idle)")
ax.set_ylabel("RTTs paid per crossing"); ax.set_ylim(0, 11); ax.grid(axis="x", visible=False)
save(fig, "fig_netem_rtt_per_crossing")
# ---------- F6: X3 controller times ----------
fig, ax = plt.subplots(figsize=(3.6, 2.4))
for j, c in enumerate(["base", "rtt10", "bw100", "bw10"]):
    p = [int(x["prepare_ms"]) for x in ctl if x["condition"] == c and x["config"] not in ("tudo T1000", "fim: tudo T1000")]
    m = [int(x["commit_ms"]) for x in ctl if x["condition"] == c and x["config"] not in ("tudo T1000", "fim: tudo T1000")]
    ax.scatter([j - 0.12] * len(p), p, s=14, color=C[0], edgecolor="white", lw=0.5, label="prepare" if j == 0 else None, zorder=3)
    ax.scatter([j + 0.12] * len(m), m, s=14, color=C[1], edgecolor="white", lw=0.5, label="commit" if j == 0 else None, zorder=3)
ax.set_yscale("log"); ax.set_xticks(range(4)); ax.set_xticklabels([NAMES[c].replace(" (no netem)", "") for c in ["base", "rtt10", "bw100", "bw10"]], fontsize=7.5)
ax.set_ylabel("Time per update (ms, log)"); ax.legend(frameon=False, fontsize=7.5); ax.grid(axis="x", visible=False)
save(fig, "fig_x3_controller")
print("ok")
