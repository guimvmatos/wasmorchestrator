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
# ---------- F2: X3 timeline (4 small multiples) ----------
import importlib.util
R0 = list(csv.DictReader(open(H + "/entrada/x3/ufscar_x3.csv")))
OFF = {"base": 25240, "rtt10": 24230, "bw100": 24970, "bw10": 24140}
NAMES = {"base": "1 GbE (no netem)", "rtt10": "+10 ms RTT", "bw100": "100 Mbit/s", "bw10": "10 Mbit/s"}
SHORT = {"tudo T1000": "T1000", "fim: tudo T1000": "T1000", "T1000 1-10, mario resto": "T|M@10", "T1000 1-19, mario resto": "T|M@19",
         "T1000 1-28, mario cauda": "T|M@28", "mario cabeca, T1000 resto": "M|T@19", "T1000, mario meio, T1000": "T|M|T",
         "mario, T1000 meio, mario": "M|T|M"}
fig, axs = plt.subplots(2, 1, figsize=(7.0, 3.4), sharex=False)
for ax, c in zip(axs, ["base", "bw10"]):
    S = list(csv.DictReader(open(H + f"/entrada/x3/ufscar_x3_ctl_{c}.csv"))); T0 = int(S[0]["t_committed_ms"])
    R = [r for r in R0 if r["label"] == "r18F-x3-" + c and int(r["timestamp_ms"]) > T0 - 120000]
    xs = [(int(r["timestamp_ms"]) + OFF[c] - float(r["e2e_ms"]) - T0) / 1000 for r in R]; ys = [float(r["e2e_ms"]) / 1000 for r in R]
    cps = [(int(x["t_committed_ms"]) - T0) / 1000 for x in S]
    for i, x in enumerate(S):
        if i + 1 < len(S):
            ax.axvspan(cps[i], cps[i + 1], color=("#f4f4f4" if i % 2 else "white"), lw=0)
            ax.text((cps[i] + cps[i + 1]) / 2, 13.5, SHORT[x["label"]], ha="center", va="top", fontsize=6, color=MUTED)
    for t in cps: ax.axvline(t, color="#bbbbbb", lw=0.6)
    ax.scatter(xs, ys, s=4, color=C[0], lw=0)
    ax.set_yscale("log"); ax.set_ylim(0.03, 15); ax.set_xlim(-3, cps[-1] + 8); ax.set_yticks([0.05, 0.1, 0.5, 1, 5]); ax.set_yticklabels(["0.05", "0.1", "0.5", "1", "5"])
    ax.text(-2.5, 0.4, NAMES[c], ha="left", fontsize=8, color=INK, fontweight="bold")
    ax.grid(axis="x", visible=False)
axs[-1].set_xlabel("Time since first placement update (s)"); fig.supylabel("End-to-end latency (s, log)", fontsize=9)
axs[0].set_title("Live re-placement of ResNet-18F between T1000 and a CPU node (15 updates per condition; vertical lines = commits)", fontsize=8.5, color=INK, loc="left")
fig.tight_layout(h_pad=0.6); save(fig, "fig_x3_timeline_2panel")
