import csv, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H=os.path.dirname(os.path.abspath(__file__)); F=H+"/../figuras/"
plt.rcParams.update({"pdf.fonttype":42,"font.size":8,"axes.spines.top":False,"axes.spines.right":False,
  "axes.grid":True,"grid.color":"#e6e6e6","grid.linewidth":0.6,"axes.axisbelow":True})
C0,C1,C3,INK="#2a78d6","#eb6834","#eda100","#333333"
x1=list(csv.DictReader(open(H+"/x1_summary.csv"))); cm=list(csv.DictReader(open(H+"/x3_cost_model.csv")))
def pts(ob,conds):
    m={r["condition"]:r for r in x1 if r["outbox"]==ob}
    return [(float(m[c]["added_rtt_ms"]),float(m[c]["median_ms"])/1000) for c in conds]
on=pts("on",["base","rtt1","rtt5","rtt10","rtt25"]); off=pts("off",["base2","rtt10","rtt25"])
def fit(p):
    n=len(p); mx=sum(x for x,_ in p)/n; my=sum(y for _,y in p)/n
    b=sum((x-mx)*(y-my) for x,y in p)/sum((x-mx)**2 for x,_ in p); return my-b*mx,b
fig,(a,b)=plt.subplots(1,2,figsize=(7.0,2.5),gridspec_kw={"width_ratios":[1.25,1],"wspace":0.42})
for p,col,lab in ((off,C1,"new connection per transfer"),(on,C0,"persistent connection")):
    i,s=fit(p); a.plot([0,25],[i,i+25*s],color=col,lw=1.2,alpha=.6)
    a.plot([x for x,_ in p],[y for _,y in p],"o",color=col,ms=4.5,mec="white",mew=1,label=lab)
    a.text(25.8,i+25*s,f"{s*1000:.0f} ms/ms\nk = {s*1000/25:.1f}",color=INK,va="center",fontsize=7)
a.set_xlabel("Added RTT between nodes (ms)"); a.set_ylabel("End-to-end latency (s)")
a.set_xlim(-1,25.5); a.set_ylim(0,6.8); a.legend(frameon=False,loc="upper left",fontsize=7)
a.set_title("(a) Back-to-back transfers (25 per request)",fontsize=8,color=INK,loc="left")
sizes=[("200 KB","T1000 1-28, mario cauda"),("401 KB","T1000 1-19, mario resto"),("802 KB","T1000 1-10, mario resto")]
v=[float(next(r for r in cm if r["config"]==o)["rtt_per_crossing"]) for _,o in sizes]
b.bar(range(3),v,0.55,color=C3,edgecolor="white")
for i,y in enumerate(v): b.text(i,y+0.25,f"{y:.1f}",ha="center",fontsize=7.5,color=INK)
b.axhline(1.72,color=C0,lw=1.3,label="(a) persistent: k = 1.7")
b.legend(frameon=False,fontsize=7,loc="upper left")
b.set_xticks(range(3)); b.set_xticklabels([s for s,_ in sizes]); b.set_xlabel("Tensor crossing the cut")
b.set_ylabel("RTTs per crossing"); b.set_ylim(0,11); b.grid(axis="x",visible=False)
b.set_title("(b) Single crossing after 1–3 s idle",fontsize=8,color=INK,loc="left")
fig.savefig(F+"fig_netem_rtt_combined.pdf",bbox_inches="tight"); fig.savefig(F+"fig_netem_rtt_combined.png",dpi=220,bbox_inches="tight")
