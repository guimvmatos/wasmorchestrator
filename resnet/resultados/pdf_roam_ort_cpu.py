import csv, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
U='/mnt/user-data/uploads/'
M=[('R18','r18'),('R50','r50'),('VGG','vgg'),('YOLO','yolo')]
cl=list(csv.DictReader(open(U+'client/nb_justo_cpu_1312.csv')))
e2e={};reqs={}
for x in cl: e2e.setdefault(x['label'],[]).append(float(x['e2e_ms'])); reqs.setdefault(x['label'],set()).add(int(x['request']))
def inf(path,lab,a,b):
    return np.array([(int(x[b])-int(x[a]))/1000 for x in csv.DictReader(open(path)) if int(x['req']) in reqs[lab]])
PN={4:U+'resnet/sys_test/prof_req_justo_n4_1312.csv',1:U+'resnet/sys_test/prof_req_justo_n1_1312.csv'}
PO={t:U+f'resnet/ort_server/ort_cpu_t{t}_1312.csv' for t in (4,1,0)}
D={}
for nome,k in M:
    d={}
    for n in (4,1):
        d[f'Justo 1 — {n}×{n}']=(inf(PN[n],f'nos-n{n}-{k}','t_dec','t_steps_end'),inf(PO[n],f'ort-t{n}-{k}','t_run0','t_run1'))
        d[f'Justo 2 — {n}×{n}']=(np.array(e2e[f'nos-n{n}-{k}']),np.array(e2e[f'ort-t{n}-{k}']))
    d['ref1']=inf(PO[0],f'ort-t0-{k}','t_run0','t_run1'); d['ref2']=np.array(e2e[f'ort-t0-{k}'])
    D[nome]=d
st=lambda a:(np.median(a),a.mean(),np.percentile(a,90),np.percentile(a,99))
C1,C2='#2a6fdb','#e8833a'
CASOS={'Justo 1 — 4×4':'Imagem já na memória: ROAM passos do modelo no grupo (4 trabalhadores) × ORT session.run (4 threads)',
       'Justo 1 — 1×1':'Imagem já na memória: ROAM (1 trabalhador) × ORT session.run (1 thread)',
       'Justo 2 — 4×4':'Ponta a ponta nos dois: client→handler→[grupo ROAM 4 trab. | ORT 4 threads]→client',
       'Justo 2 — 1×1':'Ponta a ponta nos dois: client→handler→[grupo ROAM 1 trab. | ORT 1 thread]→client'}
with PdfPages('/home/claude/cmp/roam_vs_ort_cpu_1312.pdf') as pdf:
    f=plt.figure(figsize=(11.7,9.6)); f.text(0.05,0.95,'ROAM (WASM, CPU) × ONNX Runtime 1.32 CPU',fontsize=18,weight='bold')
    f.text(0.05,0.92,'Notebook, Intel Core 5 210H (governor performance), loopback, mesmo client e handler. ROAM: tag melhor-cpu-1312 (núcleos fixos). 200 execuções (ROAM 1 trab.: 100), aquecimento excluído.',fontsize=8.5)
    y=0.875
    for caso,desc in CASOS.items():
        f.text(0.05,y,f'{caso}: {desc}',fontsize=9.5,weight='bold'); y-=0.025
        rows=[['Modelo','ROAM med / média / p90 / p99 (ms)','ORT med / média / p90 / p99 (ms)','Taxa (mediana)']]
        for nome in D:
            a,b=D[nome][caso]; sa,sb=st(a),st(b); r=sa[0]/sb[0]
            tx=f'ORT {r:.2f}× mais rápido' if r>1.03 else (f'ROAM {1/r:.2f}× mais rápido' if r<0.97 else f'empate ({r:.2f})')
            rows.append([nome,' / '.join(f'{x:.1f}' for x in sa),' / '.join(f'{x:.1f}' for x in sb),tx])
        ax=f.add_axes([0.05,y-0.145,0.9,0.125]); ax.axis('off')
        t=ax.table(cellText=rows,loc='upper left',cellLoc='center',colWidths=[0.08,0.33,0.33,0.26]); t.auto_set_font_size(False); t.set_fontsize(8.5)
        for j in range(4): t[0,j].set_facecolor('#e9edf3'); t[0,j].set_text_props(weight='bold')
        y-=0.148
    f.text(0.05,y+0.005,'Referência: ORT padrão (todos os núcleos) — mediana / média / p90 / p99 (ms)',fontsize=9.5,weight='bold'); y-=0.025
    rows=[['Modelo','session.run','ponta a ponta']]+[[n,' / '.join(f'{x:.1f}' for x in st(D[n]['ref1'])),' / '.join(f'{x:.1f}' for x in st(D[n]['ref2']))] for n in D]
    ax=f.add_axes([0.05,y-0.145,0.9,0.125]); ax.axis('off')
    t=ax.table(cellText=rows,loc='upper left',cellLoc='center',colWidths=[0.08,0.33,0.33]); t.auto_set_font_size(False); t.set_fontsize(8.5)
    for j in range(3): t[0,j].set_facecolor('#e9edf3'); t[0,j].set_text_props(weight='bold')
    f.text(0.05,0.905,'Fontes: client/nb_justo_cpu_1312.csv; sys_test/prof_req_justo_n{4,1}_1312.csv (prof_lite: t_steps_end − t_dec); ort_server/ort_cpu_t{4,1,0}_1312.csv (t_run1 − t_run0). ORT CPUExecutionProvider, venv_ortwebgpu.',fontsize=6.5,color='#555')
    pdf.savefig(f); plt.close(f)
print('ok')
