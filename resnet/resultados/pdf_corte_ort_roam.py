import csv, sys, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
ort_csv, roam_csv, out = sys.argv[1:4]
DISP = sys.argv[4] if len(sys.argv) > 4 else 'CPU'
J2 = list(csv.DictReader(open(sys.argv[5]))) if len(sys.argv) > 5 else None
def ortj2(lab):
    return np.array([float(x['e2e_ms']) for x in J2 if x['label'] == lab])
O = list(csv.DictReader(open(ort_csv)))
R = list(csv.DictReader(open(roam_csv)))
st = lambda v: (np.median(v), np.mean(v), np.percentile(v, 90), np.percentile(v, 99))
fm = lambda s: ' / '.join(f'{x:.1f}' for x in s)
MOD = [('10', 'r18', 'ResNet18', [8, 15, 22, 31]), ('11', 'r50', 'ResNet50', [20, 37, 53, 72]),
       ('9', 'vgg', 'VGG16', [7, 14, 21, 27]), ('14', 'yolo', 'YOLO26n', [7, 15])]
def roam(lab):
    return np.array([float(x['e2e_ms']) for x in R if x['label'] == lab])
rows = [['Modelo', 'Corte\n(passo)', 'Tensor\nno corte', 'ORT sessão única', 'ORT com corte\n(2 sessões)', 'Impacto\nORT',
         'ROAM sem corte\n(1 sys)', 'ROAM com corte\n(2 sys)', 'Impacto\nROAM']]
for mid, k, nome, cuts in MOD:
    r0 = roam(f'roam-c0-{k}')
    for i, c in enumerate(cuts):
        x = [y for y in O if y['model'] == mid and int(y['cut']) == c]
        u = np.array([float(y['unica_ms']) for y in x]); cc = np.array([float(y['corte_ms']) for y in x])
        if J2:
            u = ortj2(f'ort-c0-{k}'); cc = ortj2(f'ort-c{c}-{k}')
        rc = roam(f'roam-c{c}-{k}')
        do = np.median(cc) - np.median(u); dr = np.median(rc) - np.median(r0)
        rows.append([nome if i == 0 else '', str(c), f"{int(x[0]['mid_bytes'])/1e6:.2f} MB", fm(st(u)), fm(st(cc)),
                     f'{do:+.1f} ms\n({(np.median(cc)/np.median(u)-1)*100:+.0f}%)', fm(st(r0)), fm(st(rc)),
                     f'{dr:+.1f} ms\n({(np.median(rc)/np.median(r0)-1)*100:+.0f}%)'])
with PdfPages(out) as pdf:
    f = plt.figure(figsize=(16.5, 11.7))
    f.text(0.03, 0.955, f'Impacto do corte: ONNX Runtime 1.32 ({DISP}) × ROAM ({DISP})' + (' — justo 2 (ponta a ponta)' if J2 else ''), fontsize=20, weight='bold')
    HW = 'Intel Core 5 210H (governor performance)' if DISP == 'CPU' else 'RTX 4050 Laptop (3105/8001 MHz travados)'
    f.text(0.03, 0.935, f'Notebook, {HW}, 14/12. Tempos em ms: mediana / média / p90 / p99, sem aquecimento. Impacto = mediana com corte − mediana sem corte. Todos com saída conferida (ORT: diferença 0; ROAM: PASS).', fontsize=10, va='top')
    if J2:
        f.text(0.03, 0.918, 'ORT (JUSTO 2, ponta a ponta): o mesmo client e o mesmo handler; dois servidores ORT no lugar dos dois sys (cabeça 127.0.0.1 roda a parte 1 e manda o tensor por TCP à cauda 127.0.0.2,\n      que roda a parte 2 e responde ao client); sem corte, a cabeça roda o modelo inteiro. Mesmos submodelos (onnx.utils.Extractor), sessões abertas na subida, 200 execuções.', fontsize=10, va='top')
    else:
      f.text(0.03, 0.918, 'ORT: o .onnx é dividido no tensor do corte (onnx.utils.Extractor); sessão 1 roda a parte 1, termina, e a saída dela é a entrada da sessão 2. Mesmo processo, sem rede, ' + ('4 threads por sessão' if DISP == 'CPU' else 'WebGPU;\n      entre as sessões o tensor volta à memória do host') + ', 200 execuções.', fontsize=10, va='top')
    f.text(0.03, 0.884, 'ROAM: sem corte = 1 sys com o modelo inteiro; com corte = 2 sys na mesma máquina (127.0.0.1 → 127.0.0.2, tensor por TCP local), aplicado com cut_ctl. Ponta a ponta (client → handler → grupo(s) → client),\n      ' + ('4 trabalhadores, núcleos fixos; 200 execuções (VGG 100).' if DISP == 'CPU' else 'convs na GPU (WebGPU), os dois sys na mesma placa; o tensor do corte sai da GPU, passa por TCP local e volta à GPU; 200 execuções.'), fontsize=10, va='top')
    f.text(0.03, 0.85, 'Os mesmos pontos de corte nos dois (cortes válidos do DFG: um único tensor atravessa).' + (' COMPARAÇÃO JUSTA: os dois lados medidos ponta a ponta, pelo mesmo client e handler.' if J2 else ''), fontsize=10, va='top')
    if not J2:
      f.text(0.03, 0.834, 'ATENÇÃO — comparação INJUSTA em tempo absoluto: o ORT é medido com a imagem já na memória (só session.run, sem rede nem client); o ROAM é ponta a ponta. O impacto relativo do corte é comparável; o tempo absoluto não.', fontsize=10, va='top', color='#a3361b', weight='bold')
    ax = f.add_axes([0.03, 0.07, 0.94, 0.73]); ax.axis('off')
    t = ax.table(cellText=rows, loc='upper left', cellLoc='center', colWidths=[0.07, 0.05, 0.06, 0.15, 0.15, 0.07, 0.15, 0.15, 0.07])
    t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 2.55)
    for j in range(len(rows[0])):
        t[0, j].set_facecolor('#e9edf3'); t[0, j].set_text_props(weight='bold')
    for i in range(1, len(rows)):
        t[i, 5].set_facecolor('#fbeee6'); t[i, 8].set_facecolor('#e6f2fb')
    f.text(0.03, 0.035, f'Fontes: ' + (sys.argv[5].split('/')[-1] + ' (ort_server_corte.py, ORT ponta a ponta); tamanhos de tensor de ' if J2 else '') + f'{ort_csv.split("/")[-1]} (ort_corte.py); {roam_csv.split("/")[-1]} (após a correção dos tensores residentes na fronteira do corte, build_custom.py 14/12). Gerado por resultados/pdf_corte_ort_roam.py.', fontsize=8, color='#555')
    pdf.savefig(f); plt.close(f)
    C1, C2 = '#e8833a', '#2a6fdb'
    dados = []
    for mid, k, nome, cuts in MOD:
        r0 = roam(f'roam-c0-{k}')
        lin = []
        for c in cuts:
            x = [y for y in O if y['model'] == mid and int(y['cut']) == c]
            u = np.median([float(y['unica_ms']) for y in x]); cc = np.median([float(y['corte_ms']) for y in x])
            if J2:
                u = np.median(ortj2(f'ort-c0-{k}')); cc = np.median(ortj2(f'ort-c{c}-{k}'))
            rc = np.median(roam(f'roam-c{c}-{k}'))
            lin.append((c, int(x[0]['mid_bytes'])/1e6, u, cc, np.median(r0), rc))
        dados.append((nome, lin))
    for titulo, fn, ylab in [('Impacto do corte em % (mediana com corte / sem corte − 1)', lambda l: ((l[3]/l[2]-1)*100, (l[5]/l[4]-1)*100), '%'),
                             ('Impacto do corte em ms (mediana com corte − sem corte)', lambda l: (l[3]-l[2], l[5]-l[4]), 'ms')]:
        f, axs = plt.subplots(2, 2, figsize=(16.5, 11.7)); f.suptitle(titulo + (' — ORT × ROAM, ambos ponta a ponta' if J2 else ' — ORT (imagem na memória) × ROAM (ponta a ponta)'), fontsize=15, weight='bold')
        for ax, (nome, lin) in zip(axs.flat, dados):
            xs = np.arange(len(lin)); v = [fn(l) for l in lin]
            b1 = ax.bar(xs - 0.2, [a for a, _ in v], 0.38, color=C1, label=('ORT: 2 servidores × 1' if J2 else 'ORT: 2 sessões × sessão única'))
            b2 = ax.bar(xs + 0.2, [b for _, b in v], 0.38, color=C2, label='ROAM: 2 sys × 1 sys')
            ax.bar_label(b1, fmt='%+.1f', fontsize=9); ax.bar_label(b2, fmt='%+.1f', fontsize=9)
            ax.set_xticks(xs); ax.set_xticklabels([f'passo {l[0]}\n{l[1]:.2f} MB' for l in lin])
            ax.set_title(nome, weight='bold'); ax.set_ylabel(ylab); ax.grid(axis='y', alpha=0.3); ax.axhline(0, color='#888', lw=0.8)
        f.legend(handles=[b1, b2], loc='upper center', bbox_to_anchor=(0.5, 0.95), ncol=2, fontsize=11, frameon=False)
        f.subplots_adjust(hspace=0.35, top=0.88)
        pdf.savefig(f); plt.close(f)
    f, axs = plt.subplots(2, 2, figsize=(16.5, 11.7)); f.suptitle('Tempo absoluto (mediana, ms): sem corte e com corte em cada ponto', fontsize=15, weight='bold')
    for ax, (nome, lin) in zip(axs.flat, dados):
        xs = np.arange(len(lin) + 1)
        ort_v = [lin[0][2]] + [l[3] for l in lin]; roam_v = [lin[0][4]] + [l[5] for l in lin]
        b1 = ax.bar(xs - 0.2, ort_v, 0.38, color=C1, label='ORT ' + ('(ponta a ponta)' if J2 else '(imagem na memória)'))
        b2 = ax.bar(xs + 0.2, roam_v, 0.38, color=C2, label='ROAM (ponta a ponta)')
        ax.bar_label(b1, fmt='%.1f', fontsize=8); ax.bar_label(b2, fmt='%.1f', fontsize=8)
        ax.set_xticks(xs); ax.set_xticklabels(['sem corte'] + [f'passo {l[0]}' for l in lin])
        ax.set_title(nome, weight='bold'); ax.set_ylabel('ms'); ax.grid(axis='y', alpha=0.3)
    f.legend(handles=[b1, b2], loc='upper center', bbox_to_anchor=(0.5, 0.95), ncol=2, fontsize=11, frameon=False)
    f.subplots_adjust(hspace=0.35, top=0.88)
    pdf.savefig(f); plt.close(f)
print('ok')
