# Testes complementares (fora do corpo do paper ou só citados)

| Pasta | Data / local | O que é | Números principais |
|---|---|---|---|
| `multicliente/` | 13/11, intrig (L40S) | 1, 2, 4 e 8 clientes simultâneos de R18F no mesmo grupo (`r18F-intrig-n<N>-c<i>.csv`); misturas de 4 modelos (`mix4-*`: R18, R34, R50, VGG; `mixy-*`: R18F, YOLO26n, R50F, VGGF) | vazão satura em ~125–130 req/s a partir de 2 clientes (o grupo atende em série); mix4 com as 4 medianas iguais (~101 ms); 4.600 requisições, todas corretas |
| `baseline_ort/` | 13/11, intrig, jambu, BF3 | ONNX Runtime nativo (`bench_monolithic.py`): CPU 1 thread e padrão; CUDA na L40S | ORT CUDA R18 0,50 ms, R50 1,11, VGG 1,53, YOLO 2,23 (ROAM 19–24× mais lento na mesma GPU); ORT 1 thread R18 16,7 (Xeon), 43,1 (EPYC), 141,1 ms (BF3) (ROAM 20–114× mais lento) |
| `ort_split/` | 14/11, UFSCar (peach + mario, CPU) | o mesmo protocolo de corte ao vivo aplicado a submodelos do ONNX Runtime (`ort_split.py`): modos preload, reload e naive | 45/45 trocas, 60.000+ requisições corretas; preload troca em ~0 ms com 450–500 MB; reload prepara 143–348 ms; naive: 1ª requisição após cada troca 145–390 ms. Detalhes: doc do projeto `claude/t5-ort-split-2026-11-14.md` |

As linhas `*-ort-cuda-intrig` de 04:44 em `baseline_ort/ort_intrig.csv` são **inválidas** (o CUDA falhou e o ORT caiu para CPU); as válidas são `*-ort-cudaOK-intrig`.
