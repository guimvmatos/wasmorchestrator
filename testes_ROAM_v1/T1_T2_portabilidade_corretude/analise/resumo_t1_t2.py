#!/usr/bin/env python3
"""Tests 1–2: requisições, mediana de latência e top-1 por dispositivo × modelo.
Lê entrada/*.csv (CSVs do cliente) e grava resumo_t1_t2.csv e ../tabelas/tab_execucoes.tex.
Rótulos: m<id>-<máquina>-<dispositivo>[-N1|-mesmobin]; r18F = m6, yolo = m3.
  -N1      = 1ª requisição (fria), contada à parte
  mesmobin = binário copiado de outra máquina (md5 idêntico)"""
import csv, glob, os, re, statistics as st, collections
H = os.path.dirname(os.path.abspath(__file__)) + "/"
MOD = {"1": "R50", "2": "VGG16-BN", "3": "YOLO26n", "4": "R18", "5": "R34", "6": "R18F", "7": "R34F", "8": "R50F", "9": "VGGF"}
DEV = {"intrig-gpuL": "L40S", "intrig-cpu": "Xeon 6526Y", "jambu-cpu": "EPYC 7313", "bf3-cpu": "BF3 (Arm)",
       "nb-4050": "RTX 4050", "peach-t1000": "T1000", "peach-igpu": "Intel iGPU", "mario-cpu": "Xeon D (mario)"}
EXPECT = {"1": "489", "2": "904", "4": "530", "5": "489", "6": "530", "7": "489", "8": "489", "9": "904"}
agg = collections.defaultdict(lambda: {"cold": 0, "lat": [], "top1": collections.Counter(), "copied": False})
for f in sorted(glob.glob(H + "entrada/*.csv")):
    for r in csv.DictReader(open(f)):
        lab = r["label"]
        m = re.match(r"(m\d|r18F|yolo)-(\w+)-(\w+?)(-N1|-mesmobin)?$", lab)
        if not m:
            continue
        mid = {"r18F": "6", "yolo": "3"}.get(m.group(1), m.group(1)[1:])
        dev = DEV.get(f"{m.group(2)}-{m.group(3)}", f"{m.group(2)}-{m.group(3)}")
        k = (dev, mid, m.group(4) == "-mesmobin")
        a = agg[k]
        if m.group(4) == "-N1":
            a["cold"] += 1
        else:
            a["lat"].append(float(r["e2e_ms"]))
        a["top1"][r["top1"]] += 1
rows = []
for (dev, mid, cp), a in sorted(agg.items()):
    exp = EXPECT.get(mid)
    ok = "n/a (YOLO)" if exp is None else ("ok" if set(a["top1"]) == {exp} else f"ERRADO {dict(a['top1'])}")
    rows.append([dev, MOD[mid], "copiado" if cp else "local", a["cold"], len(a["lat"]),
                 round(st.median(a["lat"]), 1) if a["lat"] else "", ok])
with open(H + "resumo_t1_t2.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dispositivo", "modelo", "binario", "frias", "medidas", "mediana_ms", "top1"])
    w.writerows(rows)
for r in rows:
    print(*r, sep="\t")
