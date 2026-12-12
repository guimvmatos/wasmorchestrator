import csv, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
U='/mnt/user-data/uploads/'
M=[('R18','10','r18','A-r18f2'),('R50','11','r50','A-r50f2'),('VGG','9','vgg','A-vggf'),('YOLO','12','yolo','A-yolof')]
cl=list(csv.DictReader(open(U+'client/nb_lite_1112.csv')))
ob=list(csv.DictReader(open(U+'client/ort_nb_1012b.csv')))
oe=list(csv.DictReader(open(U+'client/ort_e2e_1112.csv')))
pr=list(csv.DictReader(open(U+'resnet/sys_test/prof_req_28080.csv')))
D={}
for nome,mid,ok,la in M:
    roam_e2e=np.array([float(x['e2e_ms']) for x in cl if x['label']==la])
    ort_run=np.array([float(x['ms']) for x in ob if x['label']=='nb-ort-webgpu-4050' and x['modelo']==ok])
    ort_e2e=np.array([float(x['e2e_ms']) for x in oe if x['model_id']==mid])
    v=sorted([x for x in pr if 3540000<=int(x['req'])<3544000 and x['model']==mid],key=lambda x:int(x['req']))[-30:]
    roam_in=np.array([(int(x['t_steps_end'])-int(x['t_dec']))/1000 for x in v])
    D[nome]={'Injusto':(roam_e2e,ort_run),'Justo 1':(roam_in,ort_run),'Justo 2':(roam_e2e,ort_e2e)}
st=lambda a:(np.median(a),a.mean(),np.percentile(a,90),np.percentile(a,99))
C1,C2='#2a6fdb','#e8833a'
CASOS={'Injusto':'ROAM ponta a ponta (client→handler→grupo→client) × ORT só session.run',
       'Justo 1':'Imagem já na memória: ROAM passos do modelo no grupo × ORT session.run',
       'Justo 2':'Ponta a ponta nos dois: client→handler→[grupo ROAM | ORT]→client'}
with PdfPages('/home/claude/cmp/roam_vs_ort_webgpu_1112.pdf') as pdf:
    f=plt.figure(figsize=(11.7,8.3)); f.text(0.05,0.94,'ROAM (WASM + WebGPU) × ONNX Runtime 1.32 WebGPU',fontsize=18,weight='bold')
    f.text(0.05,0.905,'Notebook, RTX 4050 Laptop (3105/8001 MHz travados), kernel 7.0.0-44, driver 580.196.07, loopback. 30 execuções por caso, aquecimento (3) excluído. Todos PASS (top-1 igual).',fontsize=9)
    y=0.86
    for caso,desc in CASOS.items():
        f.text(0.05,y,f'{caso}: {desc}',fontsize=10,weight='bold'); y-=0.03
        rows=[['Modelo','ROAM med / média / p90 / p99 (ms)','ORT med / média / p90 / p99 (ms)','Taxa (mediana)']]
        for nome in D:
            a,b=D[nome][caso]; sa,sb=st(a),st(b); r=sa[0]/sb[0]
            tx=f'ORT {r:.2f}× mais rápido' if r>1.03 else (f'ROAM {1/r:.2f}× mais rápido' if r<0.97 else f'empate ({r:.2f})')
            rows.append([nome,' / '.join(f'{x:.2f}' for x in sa),' / '.join(f'{x:.2f}' for x in sb),tx])
        ax=f.add_axes([0.05,y-0.17,0.9,0.16]); ax.axis('off')
        t=ax.table(cellText=rows,loc='upper left',cellLoc='center',colWidths=[0.08,0.33,0.33,0.26]); t.auto_set_font_size(False); t.set_fontsize(9)
        for j in range(4): t[0,j].set_facecolor('#e9edf3'); t[0,j].set_text_props(weight='bold')
        y-=0.235
    f.text(0.05,0.04,'Fontes: client/nb_lite_1112.csv (A), client/ort_nb_1012b.csv, client/ort_e2e_1112.csv, sys_test/prof_req_28080.csv (req 3540000–3543999, prof_lite). ORT session.run medido em 10/12 (mesma máquina, kernel e driver).',fontsize=7,color='#555')
    pdf.savefig(f); plt.close(f)
    for caso,desc in CASOS.items():
        f,axs=plt.subplots(1,4,figsize=(11.7,8.3)); f.suptitle(f'{caso} — {desc}',fontsize=12,weight='bold')
        for ax,nome in zip(axs,D):
            a,b=D[nome][caso]
            vp=ax.violinplot([a,b],showmedians=True,showextrema=False,widths=0.8)
            for body,c in zip(vp['bodies'],[C1,C2]): body.set_facecolor(c); body.set_edgecolor(c); body.set_alpha(0.55)
            vp['cmedians'].set_color('#222')
            for i,arr in enumerate([a,b],1):
                ax.scatter(np.full(len(arr),i)+np.random.uniform(-0.08,0.08,len(arr)),arr,s=6,color='#333',alpha=0.5,zorder=3)
            ax.set_xticks([1,2]); ax.set_xticklabels(['ROAM','ORT WebGPU']); ax.set_title(nome,weight='bold')
            ax.set_ylabel('ms'); ax.grid(axis='y',alpha=0.3)
            sa,sb=st(a),st(b)
            ax.text(0.5,-0.12,f'ROAM: {sa[0]:.2f} / {sa[1]:.2f} / {sa[2]:.2f} / {sa[3]:.2f}\nORT:  {sb[0]:.2f} / {sb[1]:.2f} / {sb[2]:.2f} / {sb[3]:.2f}\n(mediana / média / p90 / p99)',transform=ax.transAxes,ha='center',va='top',fontsize=7.5,family='monospace')
        f.subplots_adjust(bottom=0.2,top=0.9,wspace=0.35)
        pdf.savefig(f); plt.close(f)
print('ok')
