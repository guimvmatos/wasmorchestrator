# 12/12: acrescenta ao roam_vs_ort_webgpu_1112.pdf uma página com os melhores números de 12/12.
import csv, sys, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pypdf import PdfReader, PdfWriter
U = '/mnt/user-data/uploads/'
conf = list(csv.DictReader(open(U + 'client/nb_confirma_1212.csv')))
blo = list(csv.DictReader(open(U + 'client/nb_blocos_1212.csv')))
ob = list(csv.DictReader(open(U + 'client/ort_nb_1012b.csv')))
oe = list(csv.DictReader(open(U + 'client/ort_e2e_1112.csv')))
# (nome, fonte ROAM, rótulo, chave ORT session.run, model_id no ORT ponta a ponta)
M = [('ResNet18', conf, 'conf-R18F2', 'r18', '10'), ('ResNet50', conf, 'conf-R50F2', 'r50', '11'),
     ('VGG16', conf, 'conf-VGGF', 'vgg', '9'), ('YOLO26n', blo, 'D-comF4-YOLO14', 'yolo', '12')]
st = lambda a: (np.median(a), a.mean(), np.percentile(a, 90), np.percentile(a, 99))
D = {}
for nome, src, lab, ok, mid in M:
    r = np.array([float(x['e2e_ms']) for x in src if x['label'] == lab])
    o1 = np.array([float(x['ms']) for x in ob if x['label'] == 'nb-ort-webgpu-4050' and x['modelo'] == ok])
    o2 = np.array([float(x['e2e_ms']) for x in oe if x['model_id'] == mid])
    D[nome] = (r, o1, o2)
    print(nome, len(r), len(o1), len(o2), [round(v, 2) for v in st(r)])
def taxa(a, b):
    r = np.median(a) / np.median(b)
    return f'ORT {r:.2f}× mais rápido' if r > 1.03 else (f'ROAM {1/r:.2f}× mais rápido' if r < 0.97 else f'empate ({r:.2f})')
C1, C2, C3 = '#2a6fdb', '#e8833a', '#9aa5b1'
with PdfPages('/home/claude/cmp/pag_1212.pdf') as pdf:
    f = plt.figure(figsize=(11.7, 8.3))
    f.text(0.05, 0.94, 'Atualização 12/12 — melhores números do ROAM (código do commit f2444eb)', fontsize=16, weight='bold')
    f.text(0.05, 0.905, 'Notebook, RTX 4050 Laptop, 1 sys + handler + client, sem corte, 200 execuções (aquecimento de 5 excluído), todos PASS (top-1 igual ao ORT CPU).\n'
           'ROAM: ResNet18/50 e VGG16 da rodada de confirmação de 12/12 12:59; YOLO26n de 12/12 12:32 (mesmo código e perfil). ORT: mesmas medidas das páginas anteriores.', fontsize=8.5)
    rows = [['Modelo', 'ROAM ponta a ponta\nmed / média / p90 / p99', 'ORT session.run\nmed / média / p90 / p99', 'ORT ponta a ponta\nmed / média / p90 / p99', 'Justo 2 (ponta a ponta)']]
    for nome, (r, o1, o2) in D.items():
        rows.append([nome] + [' / '.join(f'{x:.2f}' for x in st(a)) for a in (r, o1, o2)] + [taxa(r, o2)])
    ax = f.add_axes([0.05, 0.62, 0.9, 0.22]); ax.axis('off')
    t = ax.table(cellText=rows, loc='upper left', cellLoc='center', colWidths=[0.1, 0.24, 0.22, 0.22, 0.22])
    t.auto_set_font_size(False); t.set_fontsize(8.5); t.scale(1, 1.9)
    for j in range(5): t[0, j].set_facecolor('#e9edf3'); t[0, j].set_text_props(weight='bold')
    f.text(0.05, 0.57, 'Atenção: VGG16 e YOLO26n têm dois patamares que mudam entre subidas do sys (VGG 13,9 ou ~17,2 ms; YOLO ~18,3 ou ~22,7 ms; em geral opostos).\n'
           'A tabela mostra o patamar rápido de cada um; os dois nunca saíram rápidos na mesma subida. ResNet18/50 são estáveis (mesmo valor em todas as rodadas).', fontsize=8.5, color='#a33')
    for i, (nome, (r, o1, o2)) in enumerate(D.items()):
        ax = f.add_axes([0.06 + i * 0.235, 0.08, 0.19, 0.4])
        vp = ax.violinplot([r, o1, o2], showmedians=True, showextrema=False, widths=0.8)
        for body, c in zip(vp['bodies'], [C1, C2, C3]): body.set_facecolor(c); body.set_edgecolor(c); body.set_alpha(0.55)
        vp['cmedians'].set_color('#222')
        ax.set_xticks([1, 2, 3]); ax.set_xticklabels(['ROAM', 'ORT\nrun', 'ORT\nponta a ponta'], fontsize=7.5)
        ax.set_title(nome, weight='bold'); ax.set_ylabel('ms'); ax.grid(axis='y', alpha=0.3)
    f.text(0.05, 0.02, 'Fontes: client/nb_confirma_1212.csv (conf-*), client/nb_blocos_1212.csv (D-comF4-YOLO14), client/ort_nb_1012b.csv, client/ort_e2e_1112.csv.', fontsize=7, color='#555')
    pdf.savefig(f); plt.close(f)
w = PdfWriter()
for p in PdfReader(sys.argv[1]).pages: w.add_page(p)
for p in PdfReader('/home/claude/cmp/pag_1212.pdf').pages: w.add_page(p)
w.write(sys.argv[2])
print('ok')
