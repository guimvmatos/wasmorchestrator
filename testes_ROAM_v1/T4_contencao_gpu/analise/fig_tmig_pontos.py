import csv, collections, statistics as st, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
import os
H = os.path.dirname(os.path.abspath(__file__)) + "/"
D = H + "entrada/"
FIG = H + "../figuras/"
INK="#0b0b0b"; INK2="#52514e"; GRID="#e6e5e1"
plt.rcParams.update({"font.size":8,"axes.labelsize":8,"xtick.labelsize":7,"ytick.labelsize":7,"axes.edgecolor":INK2,"axes.labelcolor":INK,
  "xtick.color":INK2,"ytick.color":INK2,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"axes.linewidth":0.6})
def load(ctlf,priof,clif,off):
    ctl=collections.defaultdict(dict)
    for r in csv.DictReader(open(D+ctlf)): ctl[r["label"]][r["event"]]=r
    pr=collections.defaultdict(list)
    for r in csv.DictReader(open(D+priof)): pr[r["label"]].append((int(r["timestamp_ms"]),float(r["gflops"])))
    cl=collections.defaultdict(list)
    for r in csv.DictReader(open(D+clif)): cl[r["label"]].append((int(r["timestamp_ms"])-float(r["e2e_ms"])+off,float(r["e2e_ms"])))
    return ctl,pr,cl
A=load("controller_tmig_v1.csv","priority_app_tmig_v1.csv","client_tmig_v1.csv",23190)
B=load("controller_tmig_v2.csv","priority_app_tmig_v2.csv","client_tmig_v2.csv",23170)
def one(S,lab):
    ctl,pr,cl=S; t=ctl[lab]["tomada"]; sig=int(t["t_signal_ms"]); com=int(t["t_committed_ms"] or sig); rel=int(ctl[lab]["liberada"]["t_signal_ms"])
    e=[x for s,x in cl[lab] if sig+2000<=s<rel]; g=[v for ts,v in pr[lab] if ts>com+2000]
    return st.mean(e), st.mean(g)
def avg(S,base):
    v=[one(S,f"{base}-r{r}") for r in (1,2)]; return np.mean([x[0] for x in v]),np.mean([x[1] for x in v]),v
rows=[ # label, data, base, T1000 part, moved part, group
 ("A",A,"C1-off-shared","1–40 (shared with the app)","—","none"),
 ("B",A,"C5-full-nb","—","RTX 4050 (remote): 1–40","rtx"),
 ("C",B,"I-full-igpu","—","Intel iGPU: 1–40","igpu"),
 ("D",A,"C3-full-local","—","local CPU: 1–40","cpu"),
 ("E",B,"K-tail10-nb","1–10","RTX 4050 (remote): 11–40","rtx"),
 ("F",B,"K-head28-nb","29–40","RTX 4050 (remote): 1–28","rtx"),
 ("G",B,"K-tail19-nb","1–19","RTX 4050 (remote): 20–40","rtx"),
 ("H",A,"C4-partial-nb","20–40","RTX 4050 (remote): 1–19","rtx"),
 ("I",B,"K-head10-nb","11–40","RTX 4050 (remote): 1–10","rtx"),
 ("J",B,"K-tail28-nb","1–28","RTX 4050 (remote): 29–40","rtx"),
 ("K",B,"I-tail19-igpu","1–19","Intel iGPU: 20–40","igpu"),
 ("L",A,"C2-partial-local","20–40","local CPU: 1–19","cpu"),
]
COL={"none":"#2a78d6","rtx":"#eb6834","igpu":"#6250d6","cpu":"#1baf7a"}
MK={"none":"o","rtx":"^","igpu":"s","cpu":"D"}
refg=st.mean([v for _,v in B[1]["REF-prio-60s"]])
res=[]
for L,S,base,t,m,g in rows:
    x,y,v=avg(S,base); res.append((L,x,y,t,m,g,v))
xmax=max(r[1] for r in res)
fig,a=plt.subplots(figsize=(5.4,3.2))
for L,x,y,t,m,g,v in res:
    a.scatter(x,y,s=38,color=COL[g],marker=MK[g],edgecolor="white",linewidth=0.7,zorder=4)
    if x>150: a.annotate(L,(x,y),xytext=(5,4),textcoords="offset points",fontsize=8,fontweight="bold",color=INK)
a.axhline(refg,color=INK2,lw=0.6,ls=(0,(3,2))); a.text(xmax*0.98,refg+3,f"app alone ({refg:.0f} GFLOP/s)",fontsize=6.5,color=INK2,ha="right")
a.axvline(49.6,color=INK2,lw=0.6,ls=(0,(3,2)))
a.set_xlim(0,xmax*1.06); a.set_ylim(96,222); a.set_yticks([100,120,140,160,180,200,220])
a.set_xlabel("Inference latency while the GPU is taken (ms, mean)"); a.set_ylabel("Priority app throughput (GFLOP/s, mean)")
a.grid(color=GRID,lw=0.5); a.set_axisbelow(True)
# inset for the dense region
ax=a.inset_axes([0.36,0.10,0.42,0.52])
for L,x,y,t,m,g,v in res:
    if x<=150:
        ax.scatter(x,y,s=34,color=COL[g],marker=MK[g],edgecolor="white",linewidth=0.7,zorder=4)
        off={"A":(5,-4),"B":(4,3),"E":(4,3),"F":(-9,2),"G":(4,3),"H":(4,-9),"I":(4,2),"J":(-9,-4)}.get(L,(4,3))
        ax.annotate(L,(x,y),xytext=off,textcoords="offset points",fontsize=7.5,fontweight="bold",color=INK)
ax.axvline(49.6,color=INK2,lw=0.6,ls=(0,(3,2)))
ax.set_xlim(25,110); ax.set_ylim(95,200); ax.tick_params(labelsize=6)
ax.grid(color=GRID,lw=0.4); ax.set_facecolor("white")
for s in ("top","right"): ax.spines[s].set_visible(True)
from matplotlib.patches import Rectangle
a.add_patch(Rectangle((25,97),85,100,fill=False,ec=INK2,lw=0.6,ls=(0,(2,2))))
a.annotate("",xy=(0.355,0.40),xycoords="axes fraction",xytext=(112,150),textcoords="data",arrowprops=dict(arrowstyle="-|>",color=INK2,lw=0.6))
ax.set_title("zoom: dashed box",fontsize=6.5,color=INK2,pad=2)
from matplotlib.lines import Line2D
h=[Line2D([0],[0],marker=MK[g],color="w",markerfacecolor=COL[g],markersize=6,label=n) for g,n in [("none","no move"),("rtx","→ RTX 4050 (remote)"),("igpu","→ Intel iGPU"),("cpu","→ local CPU")]]
a.legend(handles=h,loc="upper center",bbox_to_anchor=(0.5,1.12),ncol=4,frameon=False,fontsize=6.8)
ax.text(50.5,96,"inference alone\non T1000",fontsize=5.5,color=INK2,va="bottom")
fig.savefig(FIG+"fig_tmig_points_y100.pdf",bbox_inches="tight"); fig.savefig(FIG+"fig_tmig_points_y100.png",dpi=220,bbox_inches="tight")
# table
with open("/dev/null","w") as f:
    f.write("\\begin{table}[t]\n\\caption{Where each part of ResNet-18 (steps 1--40) runs while the T1000 is taken, and the mean result of two runs.}\n\\label{tab:tmig-points}\n\\small\n\\begin{tabular}{llrr}\n\\toprule\n & T1000 & Moved to & Inference (ms) & App (GFLOP/s) \\\\\n".replace("{llrr}","{lllrr}"))
    f.write("\\midrule\n")
    for L,x,y,t,m,g,v in res: f.write(f"{L} & {t} & {m} & {x:.0f} & {y:.0f} \\\\\n")
    f.write(f"\\midrule\n-- & 1--40 (alone, no app) & --- & 49.6 & --- \\\\\n-- & app alone & --- & --- & {refg:.0f} \\\\\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n")
for L,x,y,t,m,g,v in res: print(f"{L} | {t:28s} | {m:28s} | {x:7.1f} ms | {y:6.1f} GFLOP/s | rounds {[(round(a),round(b)) for a,b in v]}")
print("refg",refg,"xmax",xmax)
