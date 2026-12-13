# Evolução da CPU (notebook Core 5 210H, N=4, 1 sys, sem corte). Para acrescentar
# uma coluna nova: adicionar uma linha em ETAPAS (rótulo do CSV + nome) e rodar de novo:
#   python3 evolucao_cpu.py <pasta_dos_csvs> <saida.pdf>
import csv, sys, os, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
D = sys.argv[1] if len(sys.argv) > 1 else '.'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'evolucao_cpu.pdf'
# (arquivo, prefixo do rótulo, nome da coluna, descrição)
ETAPAS = [
    ('nb_cpu_relaxed_1212.csv', 'semrelaxed-', 'Melhor antes\n(12/12)', 'conv paralela por canais (N=4), código do commit f2444eb'),
    ('nb_cpu_split_1312.csv', 'B-pixel-', 'Divisão por\npixels', 'conv repartida por faixas de linhas de saída (commit c143d97)'),
    ('nb_cpu_split_1312.csv', 'C-gemm-', 'Gemm: pesos 1x\n+ paralelo', 'camada densa sem reenviar pesos (411 MB no VGG) e repartida'),
    ('nb_cpu_split_1312.csv', 'E-winoU-', 'Winograd\nF(2x2,3x3)', 'Winograd nas 3x3 stride 1, pesos transformados guardados'),
    ('nb_cpu_split_1312.csv', 'F-res-', 'Tensores\nresidentes', 'saída das convs paralelas fica no runtime; o grupo recebe um apelido'),
    ('nb_cpu_split_1312.csv', 'G-res2-', 'Residentes v2', 'soma, soma+ReLU e maxpool também nos trabalhadores; o dado não volta ao grupo'),
    ('nb_cpu_split_1312.csv', 'I-dw-', 'Depthwise +\nconcat (YOLO)', 'residentes v3 (sigmoid, mul, concat, reshape, transpose, resize no runtime), conv depthwise direta, concat por junção'),
    ('nb_cpu_split_1312.csv', 'J-silu-', 'SiLU\nvetorial', 'SiLU aplicada depois da conv, 4 valores por vez (exp por polinômio); só YOLO e R50 medidos'),
]
# rótulos em minúsculas usados a partir da coluna F
# Referência fixa (não é etapa): ORT 1.32 CPU no mesmo notebook, só session.run, threads padrão
# (11/12, servidores-roteiro-1012). Valores: mediana / média / p95 / p99 (ms). NÃO é comparação justa:
# nosso = ponta a ponta; ORT = só a inferência dentro do processo.
ORT_CPU = {'R18F2': (6.2, 6.2, 6.4, 7.0), 'R50F2': (12.9, 13.0, 13.6, 14.5), 'VGGF': (48.6, 48.7, 49.5, 49.7), 'YOLO14': (14.1, 14.1, 14.3, 15.0)}
CURTO = {'R18F2': 'r18', 'R50F2': 'r50', 'VGGF': 'vgg', 'YOLO14': 'yolo'}
MOD = [('R18F2', 'ResNet18 fundido'), ('R50F2', 'ResNet50 fundido'), ('VGGF', 'VGG16 fundido'), ('YOLO14', 'YOLO26n fundido')]
cache = {}
def dados(arq, lab):
    if arq not in cache:
        cache[arq] = list(csv.DictReader(open(os.path.join(D, arq))))
    return np.array([float(x['e2e_ms']) for x in cache[arq] if x['label'] == lab])
st = lambda a: (np.median(a), a.mean(), np.percentile(a, 90), np.percentile(a, 99))
with PdfPages(OUT) as pdf:
    f = plt.figure(figsize=(14, 8.3))
    f.text(0.04, 0.95, 'Evolução da inferência na CPU — notebook (Core 5 210H, 4 trabalhadores), ponta a ponta', fontsize=15, weight='bold')
    f.text(0.04, 0.915, 'Cada coluna acrescenta uma otimização à anterior. Células: mediana / média / p90 / p99 (ms), aquecimento excluído. '
           'Todas as rodadas PASS (top-1 igual ao ORT).\nEntre parênteses: variação da mediana contra a coluna "Melhor antes". Ruído da máquina na madrugada de 13/12: até ~10%.', fontsize=8.5)
    rows = [['Modelo'] + [e[2].replace('\n', ' ') for e in ETAPAS] + ['ORT 1.32 CPU*']]
    meds = {}
    for m, nome in MOD:
        r = [nome]
        base = None
        for arq, pre, col, _ in ETAPAS:
            a = dados(arq, pre + m)
            if a.size == 0:
                a = dados(arq, pre + CURTO[m])
            if len(a) == 0:
                r.append('—'); continue
            s = st(a)
            base = s[0] if base is None else base
            meds.setdefault(m, []).append(s[0])
            var = '' if s[0] == base else f'\n({(s[0] / base - 1) * 100:+.0f}%)'
            r.append(' / '.join(f'{v:.1f}' for v in s) + var)
        o = ORT_CPU[m]
        r.append(' / '.join(f'{v:.1f}' for v in o) + f'\n(nós {meds[m][-1] / o[0]:.0f}x mais lentos)')
        rows.append(r)
    ax = f.add_axes([0.04, 0.5, 0.92, 0.38]); ax.axis('off')
    t = ax.table(cellText=rows, loc='upper left', cellLoc='center', colWidths=[0.12] + [0.87 / (len(ETAPAS) + 1)] * (len(ETAPAS) + 1))
    t.auto_set_font_size(False); t.set_fontsize(6.4); t.scale(1, 3.0)
    for j in range(len(ETAPAS) + 2): t[0, j].set_facecolor('#e9edf3'); t[0, j].set_text_props(weight='bold')
    for i in range(1, len(rows)): t[i, len(ETAPAS)].set_facecolor('#eaf5ea'); t[i, len(ETAPAS) + 1].set_facecolor('#fbeee6')
    y = 0.47
    for arq, pre, col, desc in ETAPAS:
        f.text(0.05, y, f'• {col.replace(chr(10), " ")}: {desc}', fontsize=8); y -= 0.022
    f.text(0.05, y + 0.012, '* ORT 1.32 CPU, mesmo notebook, 11/12: só session.run (imagem já na memória, threads padrão = todos os núcleos); mediana / média / p95 / p99. '
           '\nNÃO é justa: nosso = ponta a ponta com 4 trabalhadores. Comparação justa pendente (backlog).', fontsize=7.5, color='#8a3b12', va='top')
    for i, (m, nome) in enumerate(MOD):
        ax = f.add_axes([0.06 + i * 0.235, 0.05, 0.19, 0.17])
        v = meds.get(m, [])
        ax.bar(range(len(v)), v, color=['#9aa5b1'] + ['#2a6fdb'] * (len(v) - 1))
        ax.set_xticks(range(len(v))); ax.set_xticklabels([str(k) for k in range(len(v))], fontsize=8)
        ax.set_title(nome, fontsize=9, weight='bold'); ax.set_ylabel('mediana (ms)', fontsize=8); ax.grid(axis='y', alpha=0.3)
        for k, val in enumerate(v): ax.text(k, val, f'{val:.0f}', ha='center', va='bottom', fontsize=7)
    f.text(0.06, 0.025, 'Barras: 0 = melhor antes; 1.. = colunas seguintes, na ordem da tabela.', fontsize=7, color='#555')
    pdf.savefig(f); plt.close(f)
print('ok', OUT)
