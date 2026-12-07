"""Test 4: estatisticas por configuracao (2 rodadas) + Fig. 3 com barras de erro.
Barras = +-1 desvio-padrao das amostras dentro da janela de medicao (requisicoes / janelas de 250 ms),
juntando as duas rodadas; marcadores vazados = media de cada rodada."""
import csv, collections, statistics as st, numpy as np, matplotlib, os
import os
H = os.path.dirname(os.path.abspath(__file__)) + "/"
E = H + "entrada/"
FIG = H + "../figuras/"
TAB = H + "../tabelas/"

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
R=E
def load(ctlf,priof,clif,off):
    ctl=collections.defaultdict(dict)
    for r in csv.DictReader(open(R+ctlf)): ctl[r["label"]][r["event"]]=r
    pr=collections.defaultdict(list)
    for r in csv.DictReader(open(R+priof)): pr[r["label"]].append((int(r["timestamp_ms"]),float(r["gflops"])))
    cl=collections.defaultdict(list)
    for r in csv.DictReader(open(R+clif)): cl[r["label"]].append((int(r["timestamp_ms"])-float(r["e2e_ms"])+off,float(r["e2e_ms"])))
    return ctl,pr,cl
V1=load("controller_tmig_v1.csv","priority_app_tmig_v1.csv","client_tmig_v1.csv",23190)
V2=load("controller_tmig_v2.csv","priority_app_tmig_v2.csv","client_tmig_v2.csv",23170)
rows=[("A",V1,"C1-off-shared","none"),("B",V1,"C5-full-nb","rtx"),("C",V2,"I-full-igpu","igpu"),("D",V1,"C3-full-local","cpu"),
      ("E",V2,"K-tail10-nb","rtx"),("F",V2,"K-head28-nb","rtx"),("G",V2,"K-tail19-nb","rtx"),("H",V1,"C4-partial-nb","rtx"),
      ("I",V2,"K-head10-nb","rtx"),("J",V2,"K-tail28-nb","rtx"),("K",V2,"I-tail19-igpu","igpu"),("L",V1,"C2-partial-local","cpu")]
REFG=st.mean([v for _,v in V2[1]["REF-prio-60s"]])
def window(S,lab):
    ctl,pr,cl=S; t=ctl[lab]["tomada"]; sig=int(t["t_signal_ms"]); com=int(t["t_committed_ms"] or sig); rel=int(ctl[lab]["liberada"]["t_signal_ms"])
    return [x for s,x in cl[lab] if sig+2000<=s<rel],[v for ts,v in pr[lab] if ts>com+2000]
def pct(a,p): a=sorted(a); return float(np.percentile(a,p))
res=[]
for L,S,base,g in rows:
    E=[];G=[];runs=[]
    for r in (1,2):
        e,gg=window(S,f"{base}-r{r}"); E+=e; G+=gg; runs.append((st.mean(e),st.mean(gg),len(e),len(gg)))
    res.append(dict(L=L,g=g,mean=np.mean([x[0] for x in runs]),sd=st.stdev(E),med=st.median(E),p95=pct(E,95),p99=pct(E,99),n=len(E),
                    gmean=np.mean([x[1] for x in runs]),gsd=st.stdev(G),gn=len(G),runs=runs,
                    rmean_lat=np.mean([x[0] for x in runs]),rmean_g=np.mean([x[1] for x in runs])))
# ---- CSV + LaTeX table
with open(H+"tmig_stats.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["config","runs","requests_in_window","lat_mean_ms","lat_sd_ms","lat_median_ms","lat_p95_ms","lat_p99_ms",
        "run1_lat_mean","run2_lat_mean","app_gflops_mean","app_gflops_sd","app_windows","run1_gflops","run2_gflops","app_pct_alone"])
    for r in res:
        w.writerow([r["L"],2,r["n"],round(r["mean"],1),round(r["sd"],1),round(r["med"],1),round(r["p95"],1),round(r["p99"],1),
          round(r["runs"][0][0],1),round(r["runs"][1][0],1),round(r["gmean"],1),round(r["gsd"],1),r["gn"],round(r["runs"][0][1],1),round(r["runs"][1][1],1),round(100*r["gmean"]/REFG,1)])
def f1(x): return f"{x:,.1f}".replace(",","{,}")
with open(TAB+"tab_tmig_stats.tex","w") as f:
    f.write("\\begin{table}[t]\n\\centering\n\\caption{GPU-contention results over two independent runs per configuration. "
            "Latency statistics pool the requests of both runs inside the measurement window; throughput statistics pool the 250~ms samples. "
            f"Means are the average of the two run means; SDs and percentiles pool the samples of both runs. The priority application alone reaches {REFG:.1f}~GFLOP/s.}}\n"
            "\\label{tab:tmig-stats}\n\\small\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\n"
            " & & \\multicolumn{5}{c}{Inference latency (ms)} & \\multicolumn{2}{c}{Priority app (GFLOP/s)} \\\\\n"
            "\\cmidrule(lr){3-7}\\cmidrule(l){8-9}\n"
            "ID & $n$ & Mean $\\pm$ SD & Run means & Median & p95 & p99 & Mean $\\pm$ SD & Run means \\\\\n\\midrule\n")
    for r in res:
        rm=f"{f1(r['runs'][0][0])} / {f1(r['runs'][1][0])}"; gm=f"{r['runs'][0][1]:.1f} / {r['runs'][1][1]:.1f}"
        f.write(f"{r['L']} & {r['n']:,} & {f1(r['mean'])} $\\pm$ {f1(r['sd'])} & {rm} & {f1(r['med'])} & {f1(r['p95'])} & {f1(r['p99'])} & "
                f"{r['gmean']:.1f} $\\pm$ {r['gsd']:.1f} & {gm} \\\\\n".replace(",","{,}",1) if r['n']>=1000 else
                f"{r['L']} & {r['n']} & {f1(r['mean'])} $\\pm$ {f1(r['sd'])} & {rm} & {f1(r['med'])} & {f1(r['p95'])} & {f1(r['p99'])} & "
                f"{r['gmean']:.1f} $\\pm$ {r['gsd']:.1f} & {gm} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
# ---- figure
INK="#0b0b0b"; INK2="#52514e"; GRID="#e6e5e1"
plt.rcParams.update({"font.size":8,"axes.labelsize":8,"xtick.labelsize":7,"ytick.labelsize":7,"axes.edgecolor":INK2,"axes.labelcolor":INK,
  "xtick.color":INK2,"ytick.color":INK2,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"axes.linewidth":0.6})
COL={"none":"#2a78d6","rtx":"#eb6834","igpu":"#6250d6","cpu":"#1baf7a"}; MK={"none":"o","rtx":"^","igpu":"s","cpu":"D"}
def draw(ax,sel,lab_off=None,ms=38,fs=8):
    for r in sel:
        c=COL[r["g"]]
        ax.errorbar(r["mean"],r["gmean"],xerr=r["sd"],yerr=r["gsd"],fmt="none",ecolor=c,elinewidth=0.8,capsize=2,alpha=0.85,zorder=3)
        for (lm,gm,_,_) in r["runs"]:
            ax.scatter(lm,gm,s=ms*0.35,facecolor="white",edgecolor=c,linewidth=0.8,marker=MK[r["g"]],zorder=4)
        ax.scatter(r["mean"],r["gmean"],s=ms,color=c,marker=MK[r["g"]],edgecolor="white",linewidth=0.7,zorder=5)
        if lab_off is not None:
            off=lab_off.get(r["L"],(5,4)); ax.annotate(r["L"],(r["mean"],r["gmean"]),xytext=off,textcoords="offset points",fontsize=fs,fontweight="bold",color=INK)
xmax=max(r["mean"]+r["sd"] for r in res)
fig,a=plt.subplots(figsize=(5.4,3.3))
big=[r for r in res if r["mean"]>150]; small=[r for r in res if r["mean"]<=150]
draw(a,big,{"C":(6,4),"K":(6,-10),"L":(6,4),"D":(-12,6)})
a.axhline(REFG,color=INK2,lw=0.6,ls=(0,(3,2))); a.text(xmax*0.99,REFG+3,f"app alone ({REFG:.0f} GFLOP/s)",fontsize=6.5,color=INK2,ha="right")
a.axvline(49.4,color=INK2,lw=0.6,ls=(0,(3,2)))
a.set_xlim(0,xmax*1.04); a.set_ylim(88,228); a.set_yticks([100,120,140,160,180,200,220])
a.set_xlabel("Inference latency while the GPU is taken (ms, mean ± SD)"); a.set_ylabel("Priority app throughput (GFLOP/s, mean ± SD)")
a.grid(color=GRID,lw=0.5); a.set_axisbelow(True)
ax=a.inset_axes([0.25,0.07,0.42,0.48])
draw(ax,small,{"A":(5,-4),"B":(4,4),"E":(4,4),"F":(-10,3),"G":(5,4),"H":(-11,-10),"I":(5,2),"J":(-10,-5)},ms=34,fs=7.5)
ax.axvline(49.4,color=INK2,lw=0.6,ls=(0,(3,2)))
ax.set_xlim(20,118); ax.set_ylim(88,205); ax.tick_params(labelsize=6); ax.grid(color=GRID,lw=0.4); ax.set_facecolor("white")
for s in ("top","right"): ax.spines[s].set_visible(True)
a.add_patch(Rectangle((20,89),98,114,fill=False,ec=INK2,lw=0.6,ls=(0,(2,2))))
ax.set_title("zoom: dashed box",fontsize=6.5,color=INK2,pad=2)
ax.text(50.5,90,"inference alone\non T1000",fontsize=5.5,color=INK2,va="bottom")
h=[Line2D([0],[0],marker=MK[g],color="w",markerfacecolor=COL[g],markersize=6,label=n) for g,n in [("none","no move"),("rtx","→ RTX 4050 (remote)"),("igpu","→ Intel iGPU"),("cpu","→ local CPU")]]
h.append(Line2D([0],[0],marker="o",color="w",markerfacecolor="white",markeredgecolor=INK2,markersize=4,label="mean of each run"))
a.legend(handles=h,loc="upper center",bbox_to_anchor=(0.5,1.14),ncol=5,frameon=False,fontsize=6.3,handletextpad=0.2,columnspacing=0.8)
fig.savefig(FIG+"fig_tmig_points_err.pdf",bbox_inches="tight"); fig.savefig(FIG+"fig_tmig_points_err.png",dpi=220,bbox_inches="tight")
for r in res: print(r["L"],r["n"],round(r["mean"],1),round(r["sd"],1),round(r["med"],1),round(r["p95"],1),round(r["p99"],1),"|",round(r["gmean"],1),round(r["gsd"],1),"| runs",[(round(a,1),round(b,1)) for a,b,_,_ in r["runs"]])
