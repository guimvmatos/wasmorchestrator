#!/usr/bin/env python3
"""Test 3: por execução, atualizações aplicadas, requisições e top-1 (lê entrada/).
Execuções: C1, C2 (R18F), D1 (composição sob demanda), D2/D2b (YOLO26n), MM (multimodelo)."""
import csv, collections, os, statistics as st
H = os.path.dirname(os.path.abspath(__file__)) + "/entrada/"
RUNS = [("C1", "r18F-c1-intrig-jambu", "unicamp_cut_ctl_c1.csv", "roteiro_c1.txt"),
        ("C2", "r18F-c2-3maquinas", "unicamp_cut_ctl_c2.csv", "roteiro_c2.txt"),
        ("D1", "r18F-d1-monta-na-hora", "unicamp_cut_ctl_d1.csv", "roteiro_d1.txt"),
        ("D2", "yolo-d2-3maquinas", "unicamp_cut_ctl_d2.csv", "roteiro_yolo.txt"),
        ("D2b", "yolo-d2b-3maquinas", "unicamp_cut_ctl_d2b.csv", None)]
cli = collections.defaultdict(list)
for r in csv.DictReader(open(H + "unicamp_cut.csv")):
    cli[r["label"]].append(r)
def ctl(fn):
    return list(csv.DictReader(open(H + fn)))
print("execução\tatualizações (ok/total)\trequisições\ttop-1\tmediana ms\tmontados sob demanda")
for name, lab, cf, _ in RUNS:
    rows = cli[lab]; c = ctl(cf)
    ok = sum(1 for x in c if x["ok"] == "1")
    built = [x["built"] for x in c if x["built"]]
    t1 = collections.Counter(x["top1"] for x in rows)
    print(f"{name}\t{ok}/{len(c)}\t{len(rows)}\t{dict(t1)}\t{st.median(float(x['e2e_ms']) for x in rows):.1f}\t{built}")
# multimodelo: 3 clientes (R18F cortado, R50F e YOLO26n fixos na L40S)
c = ctl("unicamp_cut_ctl_mm.csv")
for i in (1, 2, 3):
    rows = list(csv.DictReader(open(H + f"mm-cut-c{i}.csv")))
    t1 = collections.Counter(x["top1"] for x in rows)
    print(f"MM cliente {i} ({rows[0]['label']})\t{sum(1 for x in c if x['ok']=='1')}/{len(c)} (só R18F)\t{len(rows)}\t{dict(t1)}\t{st.median(float(x['e2e_ms']) for x in rows):.1f}")
