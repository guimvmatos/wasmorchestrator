import csv, collections, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os
H = os.path.dirname(os.path.abspath(__file__)) + "/"
D = H + "entrada/"
FIG = H + "../figuras/"
INK="#0b0b0b"; INK2="#52514e"; GRID="#e6e5e1"
plt.rcParams.update({"font.size":8,"axes.labelsize":8,"xtick.labelsize":7,"ytick.labelsize":7,"legend.fontsize":6.6,
  "axes.edgecolor":INK2,"axes.labelcolor":INK,"xtick.color":INK2,"ytick.color":INK2,"axes.spines.top":False,"axes.spines.right":False,
  "pdf.fonttype":42,"ps.fonttype":42,"axes.linewidth":0.6})
ctl=collections.defaultdict(dict); pr=collections.defaultdict(list); cl=collections.defaultdict(list)
for cf,pf,cli,off in (("controller_tmig_v1.csv","priority_app_tmig_v1.csv","client_tmig_v1.csv",23190),
                      ("controller_tmig_v2.csv","priority_app_tmig_v2.csv","client_tmig_v2.csv",23170)):
    for r in csv.DictReader(open(D+cf)): ctl[r["label"]][r["event"]]=r
    for r in csv.DictReader(open(D+pf)): pr[r["label"]].append((int(r["timestamp_ms"]),float(r["matmul_per_s"]),int(r["t_proc_start_ms"])))
    for r in csv.DictReader(open(D+cli)): cl[r["label"]].append((int(r["timestamp_ms"])-float(r["e2e_ms"])+off,float(r["e2e_ms"])))
REFP=211.5e9/(2*1024**3)
BLUE,PINK,YEL,PUR,GRN,ORA="#2a78d6","#e87ba4","#eda100","#6250d6","#1baf7a","#eb6834"
# letter, legend text, label base, color, linestyle, marker
CFG=[("A","A: no move (shared T1000)","C1-off-shared",BLUE,"-","o"),
     ("B","B: 1–40 → RTX 4050","C5-full-nb",PINK,"-","v"),
     ("E","E: 11–40 → RTX 4050","K-tail10-nb",YEL,"-","o"),
     ("F","F: 1–28 → RTX 4050","K-head28-nb",YEL,(0,(4,2)),"s"),
     ("G","G: 20–40 → RTX 4050","K-tail19-nb",YEL,"-","^"),
     ("H","H: 1–19 → RTX 4050","C4-partial-nb",YEL,(0,(4,2)),"v"),
     ("I","I: 1–10 → RTX 4050","K-head10-nb",YEL,(0,(1,1.5)),"D"),
     ("J","J: 29–40 → RTX 4050","K-tail28-nb",YEL,(0,(6,1.5,1,1.5)),"X"),
     ("C","C: 1–40 → Intel iGPU","I-full-igpu",PUR,"-","P"),
     ("K","K: 20–40 → Intel iGPU","I-tail19-igpu",PUR,(0,(4,2)),"X"),
     ("D","D: 1–40 → local CPU","C3-full-local",GRN,"-","D"),
     ("L","L: 1–19 → local CPU","C2-partial-local",ORA,"-","s")]
fig,(a1,a2)=plt.subplots(2,1,figsize=(5.6,4.6),sharex=True,gridspec_kw={"height_ratios":[1.25,1],"hspace":0.12})
lat={}; thr={}; rels=[]
for L,name,base,col,ls,mk in CFG:
    lab=base+"-r1"; t0=pr[lab][0][2]; rels.append((int(ctl[lab]["liberada"]["t_signal_ms"])-t0)/1000)
    com=int(ctl[lab]["tomada"]["t_committed_ms"] or ctl[lab]["tomada"]["t_signal_ms"]); rel=int(ctl[lab]["liberada"]["t_signal_ms"])
    xs=np.array([(s-t0)/1000 for s,_ in cl[lab]]); ys=np.array([e for _,e in cl[lab]])
    bx,by=[],[]
    for b in np.arange(-25,85,1.0):
        sel=ys[(xs>=b)&(xs<b+1)]
        if len(sel): bx.append(b+.5); by.append(np.median(sel))
    a1.plot(bx,by,color=col,lw=1.2,ls=ls,label=name,marker=mk,markevery=8,ms=3.2,markeredgecolor="white",markeredgewidth=0.5)
    lat[L]=np.median([e for s,e in cl[lab] if com+2000<=s<rel])
    px=np.array([(s-t0)/1000 for s,_,_ in pr[lab]]); pv=np.array([100*v/REFP for _,v,_ in pr[lab]])
    qx,qy=[],[]
    for b in np.arange(0,70,1.0):
        sel=pv[(px>=b)&(px<b+1)]
        if len(sel): qx.append(b+.5); qy.append(np.mean(sel))
    a2.plot(qx,qy,color=col,lw=1.1,ls=ls,marker=mk,markevery=8,ms=3.2,markeredgecolor="white",markeredgewidth=0.5)
    thr[L]=100*np.mean([v for ts,v,_ in pr[lab] if com+2000<ts<rel])/REFP
print({k:round(v,1) for k,v in lat.items()}); print({k:round(v,1) for k,v in thr.items()})
for a in (a1,a2):
    a.axvspan(0,np.mean(rels),color="#f0efec",zorder=0); a.grid(axis="y",color=GRID,lw=0.5); a.set_axisbelow(True)
a1.set_yscale("log"); a1.set_ylim(25,4500); a1.set_ylabel("Inference latency (ms)")
a1.set_yticks([30,50,100,300,1000,2000]); a1.set_yticklabels(["30","50","100","300","1000","2000"])
a1.text(1,3300,"higher-priority app holds the T1000",ha="left",va="center",color=INK2,fontsize=7)
# grouped direct labels (latency), placed right of center
def lbl(ax,x,y,t): ax.text(x,y,t,ha="left",va="center",fontsize=6.3,color=INK,bbox=dict(fc="white",ec="none",pad=0.15,alpha=0.9),zorder=5)
lbl(a1,62.5,lat["D"],"D"); lbl(a1,62.5,lat["L"],"L"); lbl(a1,62.5,lat["C"],"C"); lbl(a1,62.5,lat["K"],"K")
lbl(a1,62.5,108,"A, I, J"); lbl(a1,62.5,79,"G, H"); lbl(a1,62.5,59,"E, F"); lbl(a1,62.5,lat["B"],"B")
a2.set_ylim(0,112); a2.set_ylabel("Priority app throughput\n(% of running alone)"); a2.set_xlabel("Time since the priority app started (s)")
a2.set_xlim(-22,72)
g=[thr[k] for k in "BCDL"]
lbl(a2,62.5,92,f"B, C, D, L\n({min(g):.0f}–{max(g):.0f}%)"); lbl(a2,62.5,thr["K"]-2,f"K ({thr['K']:.0f}%)")
lbl(a2,62.5,69,f"E, F ({thr['F']:.0f}–{thr['E']:.0f}%)"); lbl(a2,62.5,57,f"G, H, I, J\n({thr['J']:.0f}–{thr['G']:.0f}%)"); lbl(a2,62.5,thr["A"]-2,f"A ({thr['A']:.0f}%)")
h,l=a1.get_legend_handles_labels()
fig.legend(h,l,loc="upper center",ncol=3,frameon=False,bbox_to_anchor=(0.5,1.075),columnspacing=1.0,handlelength=2.6)
fig.savefig(FIG+"fig_tmig_timeline_12cfg.pdf",bbox_inches="tight"); fig.savefig(FIG+"fig_tmig_timeline_12cfg.png",dpi=220,bbox_inches="tight")
