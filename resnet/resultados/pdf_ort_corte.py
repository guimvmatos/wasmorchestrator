import csv, sys, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
src, out = sys.argv[1], sys.argv[2]
r = list(csv.DictReader(open(src)))
NOME = {'9': 'VGG16 (id 9)', '14': 'YOLO26n (id 14)'}
st = lambda v: (np.median(v), np.mean(v), np.percentile(v, 90), np.percentile(v, 99))
fmt = lambda s: ' / '.join(f'{x:.1f}' for x in s)
rows = [['Modelo', 'Corte (passo)', 'Tensor no corte', 'Sessão única\nmed / média / p90 / p99', 'Com corte (2 sessões)\nmed / média / p90 / p99', 'Parte 1 + parte 2\n(medianas)', 'Impacto\n(mediana)']]
for m in ['9', '14']:
    x = [y for y in r if y['model'] == m]
    if not x: continue
    u = np.array([float(y['unica_ms']) for y in x]); c = np.array([float(y['corte_ms']) for y in x])
    p1 = np.array([float(y['parte1_ms']) for y in x]); p2 = np.array([float(y['parte2_ms']) for y in x])
    d = np.median(c) - np.median(u)
    rows.append([NOME[m], f"{x[0]['cut']}", f"{int(x[0]['mid_bytes'])/1e6:.2f} MB", fmt(st(u)), fmt(st(c)),
                 f'{np.median(p1):.1f} + {np.median(p2):.1f}', f'{d:+.1f} ms ({(np.median(c)/np.median(u)-1)*100:+.0f}%)'])
with PdfPages(out) as pdf:
    f = plt.figure(figsize=(11.7, 8.3))
    f.text(0.05, 0.93, 'ONNX Runtime 1.32 CPU: sessão única × modelo cortado em 2 sessões', fontsize=17, weight='bold')
    f.text(0.05, 0.895, 'Notebook, Intel Core 5 210H (governor performance), 4 threads por sessão, mesmo processo (sem rede). 200 execuções por caso, aquecimento (10) excluído. Tempos em ms.', fontsize=9)
    f.text(0.05, 0.84, 'Corte: o .onnx é dividido no tensor do corte (onnx.utils.Extractor); a sessão 1 roda a parte 1 e termina; a saída dela é a entrada da sessão 2.\nSaída com corte idêntica à da sessão única (diferença 0).', fontsize=9)
    ax = f.add_axes([0.05, 0.6, 0.9, 0.18]); ax.axis('off')
    t = ax.table(cellText=rows, loc='upper left', cellLoc='center', colWidths=[0.12, 0.09, 0.1, 0.2, 0.2, 0.13, 0.13])
    t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 2.6)
    for j in range(len(rows[0])): t[0, j].set_facecolor('#e9edf3'); t[0, j].set_text_props(weight='bold')
    notas = ['VGG: corte no meio (depois do passo 14 de 28; tensor 1×512×14×14). YOLO: corte válido mais avançado do YOLO fundido atual (depois do passo 15 de 180; tensor 1×128×80×80);',
             '   depois do passo 15 o YOLO abre ramos que só se juntam perto do fim, sem ponto com um tensor só atravessando.',
             'Sessão única usa o modelo inteiro com a mesma limpeza aplicada às partes (pesos fora das entradas do grafo), para que a única diferença seja o corte.',
             'Medição em blocos (primeiro a sessão única, depois o corte): cada sessão do ORT tem suas próprias threads, e alternar fazia as sessões disputarem os núcleos.']
    y = 0.55
    for n in notas:
        f.text(0.05, y, n, fontsize=8.5); y -= 0.03
    f.text(0.05, 0.05, f'Fonte: sys_test/ort_corte_1412.csv (ort_corte.py). Medição anterior alternada descartada: ort_corte_1412_alternado_invalido.csv.', fontsize=7, color='#555')
    pdf.savefig(f); plt.close(f)
print('ok')
