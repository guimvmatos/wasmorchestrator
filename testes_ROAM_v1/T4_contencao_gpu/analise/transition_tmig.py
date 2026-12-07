"""Transição e dispersão do T-MIG (a partir de entrada/). Gera tmig_transition.csv e tmig_dispersion.csv."""
import csv, statistics as st, importlib.util, os
H = os.path.dirname(os.path.abspath(__file__)) + "/"
spec = importlib.util.spec_from_file_location("agg", H + "aggregate_tmig.py"); agg = importlib.util.module_from_spec(spec)
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): spec.loader.exec_module(agg)
def q(v, p): v = sorted(v); return v[min(len(v)-1, int(round(p*(len(v)-1))))]
T = []; D = []
for ver, (ctl, pr, cl) in agg.SETS.items():
    for lab in ctl:
        base = lab[:-3]
        if base not in agg.META: continue
        L = agg.META[base][0]
        t = ctl[lab]["tomada"]; l = ctl[lab]["liberada"]
        sig = int(t["t_signal_ms"]); com = int(t["t_committed_ms"] or sig); rel = int(l["t_signal_ms"]); back = int(l["t_committed_ms"] or rel)
        R = cl[lab]  # (start_ms on peach clock, e2e, top1)
        pre = [e for s, e, _ in R if s < sig - 1000 and s > sig - 20000]
        fly = [e for s, e, _ in R if s < com < s + e]
        trans = [e for s, e, _ in R if sig <= s < sig + 2000]
        dur = [e for s, e, _ in R if sig + 2000 <= s < rel]
        flyb = [e for s, e, _ in R if s < back < s + e]
        post = [e for s, e, _ in R if back <= s < back + 2000]
        T.append(dict(letter=L, label=lab, mechanism=ver, pre_median_ms=round(st.median(pre), 1),
                      inflight_at_commit_n=len(fly), inflight_at_commit_max_ms=round(max(fly), 1) if fly else "",
                      first2s_n=len(trans), first2s_median_ms=round(st.median(trans), 1) if trans else "", first2s_max_ms=round(max(trans), 1) if trans else "",
                      steady_median_ms=round(st.median(dur), 1), steady_p99_ms=round(q(dur, .99), 1), steady_max_ms=round(max(dur), 1),
                      inflight_at_return_n=len(flyb), inflight_at_return_max_ms=round(max(flyb), 1) if flyb else "",
                      after_return_2s_median_ms=round(st.median(post), 1) if post else "", after_return_2s_max_ms=round(max(post), 1) if post else ""))
        g = [x for ts, _, x, *_ in pr[lab] if ts > com + 2000]
        D.append(dict(letter=L, label=lab, inf_mean_ms=round(st.mean(dur), 1), inf_sd_ms=round(st.pstdev(dur), 1), inf_n=len(dur),
                      app_mean_gflops=round(st.mean(g), 1), app_sd_gflops=round(st.pstdev(g), 1), app_windows=len(g)))
T.sort(key=lambda r: (r["letter"], r["label"])); D.sort(key=lambda r: (r["letter"], r["label"]))
for n, d in (("tmig_transition.csv", T), ("tmig_dispersion.csv", D)):
    with open(H + n, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(d[0])); w.writeheader(); w.writerows(d)
for r in T: print(r)
print()
for r in D: print(r)
