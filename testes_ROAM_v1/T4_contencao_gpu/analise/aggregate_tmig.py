import csv,collections,statistics as st
import os
HERE=os.path.dirname(os.path.abspath(__file__))+"/"
OUT=HERE
def load(ctlf,priof,clif,off):
    ctl=collections.defaultdict(dict)
    for r in csv.DictReader(open(ctlf)): ctl[r["label"]][r["event"]]=r
    pr=collections.defaultdict(list)
    for r in csv.DictReader(open(priof)):
        pr[r["label"]].append((int(r["timestamp_ms"]),float(r["matmul_per_s"]),float(r["gflops"]),int(r["t_proc_start_ms"]),int(r["t_gpu_ready_ms"]),int(r.get("t_device_ms") or 0)))
    cl=collections.defaultdict(list)
    for r in csv.DictReader(open(clif)): cl[r["label"]].append((int(r["timestamp_ms"])-float(r["e2e_ms"])+off,float(r["e2e_ms"]),r["top1"]))
    return ctl,pr,cl
SETS={"v1":load(HERE+"entrada/controller_tmig_v1.csv",HERE+"entrada/priority_app_tmig_v1.csv",HERE+"entrada/client_tmig_v1.csv",23190),
      "v2":load(HERE+"entrada/controller_tmig_v2.csv",HERE+"entrada/priority_app_tmig_v2.csv",HERE+"entrada/client_tmig_v2.csv",23170)}
META={ # base label -> (letter, T1000 part, destination device, moved steps, description)
 "C1-off-shared":("A","1-40 (shared with app)","none","-","no move: inference and app share the T1000"),
 "C5-full-nb":("B","-","RTX 4050 (remote, over LAN)","1-40","move all to remote GPU"),
 "I-full-igpu":("C","-","Intel UHD iGPU (same host, other vendor)","1-40","move all to integrated GPU of another vendor"),
 "C3-full-local":("D","-","local CPU (same host)","1-40","move all to local CPU"),
 "K-tail10-nb":("E","1-10","RTX 4050 (remote)","11-40","partial: tail to remote GPU"),
 "K-head28-nb":("F","29-40","RTX 4050 (remote)","1-28","partial: head to remote GPU"),
 "K-tail19-nb":("G","1-19","RTX 4050 (remote)","20-40","partial: tail to remote GPU"),
 "C4-partial-nb":("H","20-40","RTX 4050 (remote)","1-19","partial: head to remote GPU"),
 "K-head10-nb":("I","11-40","RTX 4050 (remote)","1-10","partial: head to remote GPU"),
 "K-tail28-nb":("J","1-28","RTX 4050 (remote)","29-40","partial: tail to remote GPU"),
 "I-tail19-igpu":("K","1-19","Intel UHD iGPU (same host)","20-40","partial: tail to integrated GPU"),
 "C2-partial-local":("L","20-40","local CPU (same host)","1-19","partial: head to local CPU"),
}
REFG=st.mean([g for _,_,g,*_ in SETS["v2"][1]["REF-prio-60s"]])
REFM=st.median([m for _,m,*_ in SETS["v2"][1]["REF-prio-60s"]])
rows=[]
for ver,(ctl,pr,cl) in SETS.items():
    for lab in ctl:
        base=lab[:-3]
        if base not in META: continue
        L,t1000,dest,moved,desc=META[base]
        t=ctl[lab]["tomada"]; l=ctl[lab]["liberada"]; P=pr[lab]
        sig=int(t["t_signal_ms"]); com=int(t["t_committed_ms"] or sig); rel=int(l["t_signal_ms"]); back=(int(l["t_committed_ms"])-rel) if l["t_committed_ms"] else ""
        ps,gr,dv=P[0][3],P[0][4],P[0][5]
        def ph(a,b): return [x for s,x,_ in cl[lab] if a<=s<b]
        pre=ph(0,sig); dur=ph(sig+2000,rel); post=ph(rel+2000,1e15)
        g=[x for ts,_,x,*_ in P if ts>com+2000]
        rows.append(dict(letter=L,label=lab,round=lab[-1],mechanism=ver,description=desc,t1000_steps=t1000,destination=dest,moved_steps=moved,
          detect_after_app_start_ms=sig-ps, detect_before_app_device_ms=(dv-sig) if dv else "", detected_to_committed_ms=(com-sig) if t["t_committed_ms"] else "",
          release_to_back_ms=back, app_ready_after_start_ms=gr-ps, committed_before_app_ready_ms=(gr-com) if t["t_committed_ms"] else "",
          inf_before_median_ms=round(st.median(pre),1), inf_during_median_ms=round(st.median(dur),1), inf_during_mean_ms=round(st.mean(dur),1),
          inf_during_p99_ms=round(sorted(dur)[int(.99*(len(dur)-1))],1), inf_after_median_ms=round(st.median(post),1),
          app_gflops_during_mean=round(st.mean(g),1), app_pct_of_alone=round(100*st.mean(g)/REFG,1),
          requests=len(cl[lab]), wrong_top1=sum(1 for x in cl[lab] if x[2]!="530")))
rows.sort(key=lambda r:(r["letter"],r["round"]))
with open(OUT+"tmig_per_run.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
agg=collections.OrderedDict()
for r in rows: agg.setdefault(r["letter"],[]).append(r)
with open(OUT+"tmig_per_config_mean.csv","w",newline="") as f:
    keys=["letter","description","t1000_steps","destination","moved_steps","mechanism","inf_during_mean_ms","inf_during_median_ms","app_gflops_during_mean","app_pct_of_alone","detected_to_committed_ms","requests","wrong_top1"]
    w=csv.writer(f); w.writerow(keys)
    for L,rs in agg.items():
        def m(k):
            v=[r[k] for r in rs if r[k]!=""]; return round(sum(v)/len(v),1) if v else ""
        w.writerow([L,rs[0]["description"],rs[0]["t1000_steps"],rs[0]["destination"],rs[0]["moved_steps"],rs[0]["mechanism"],m("inf_during_mean_ms"),m("inf_during_median_ms"),m("app_gflops_during_mean"),m("app_pct_of_alone"),m("detected_to_committed_ms"),sum(r["requests"] for r in rs),sum(r["wrong_top1"] for r in rs)])
# references
cl1=SETS["v1"][2]; cl2=SETS["v2"][2]; P2=SETS["v2"][1]["REF-prio-60s"]; t0=P2[0][0]
ref=[("inference alone on T1000 (ResNet-18F)","median_ms",round(st.median([x for _,x,_ in cl1["REF-T1000"]]),1)),
     ("inference alone on local CPU of peach (1 thread)","median_ms",round(st.median([x for _,x,_ in cl1["REF-CPU-local"]]),1)),
     ("inference alone on remote RTX 4050","median_ms",round(st.median([x for _,x,_ in cl1["REF-RTX4050"]]),1)),
     ("inference alone on Intel iGPU","median_ms",round(st.median([x for _,x,_ in cl2["REF-iGPU"]]),1)),
     ("priority app alone on T1000, 60 s","mean_gflops",round(REFG,1)),
     ("priority app alone on T1000, 60 s","median_matmul_per_s",round(REFM,1)),
     ("priority app alone, first 10 s","mean_matmul_per_s",round(st.mean([m for ts,m,*_ in P2 if ts-t0<10000]),1)),
     ("priority app alone, last 10 s","mean_matmul_per_s",round(st.mean([m for ts,m,*_ in P2 if ts-t0>=50000]),1))]
with open(OUT+"tmig_references.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["reference","metric","value"]); w.writerows(ref)
print(open(OUT+"tmig_per_config_mean.csv").read()); print(ref)
