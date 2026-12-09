# Resultados de medição (ROAM / wasmorchestrator)

Todas as rodadas no notebook (RTX 4050 Laptop, i7 RPL-P), client + handler + sys + grupo na mesma
máquina, **na tomada**, clocks travados (GPU 3105 MHz, memória 8001 MHz, governor `performance`).
30 inferências por modelo após 5 de aquecimento; mediana.

## Organização
- `<dia>/README.md` — o que mudou em cada rodada, tempos e conclusão.
- `<dia>/<rodada>/prof_gpu_*.csv` — CSV do client: uma linha por inferência (`label` = modelo +
  `semmed` (tempo real, marcas desligadas) ou `med` (medição detalhada ligada); `e2e_ms`).
- `<dia>/<rodada>/prof_gpu_*.txt` e pasta `prof_gpu_*/` — saída do `sys_test/prof_breakdown.py`.
- `<dia>/<rodada>/sys/` — CSVs do sys/grupo da rodada: `prof_handler.csv` (handler),
  `prof_req_28080.csv` (uma linha por requisição no grupo), `prof_step_28080.csv` (uma linha por
  passo: `gpu_ns` = execução no relógio da GPU, `gap_ns` = GPU parada antes do passo).
- `tempos_inferencia_*.pdf` — página "para onde vai o tempo" de cada rodada.

## Modelos (ids do models.json)
6 = ResNet-18 fundida (DFG de 07/12), 8 = ResNet-50 fundida, 9 = VGG-16 fundida, 3 = YOLO26n,
10 = ResNet-18 fused2 (add+relu), 11 = ResNet-50 fused2, 12 = YOLO26n fundido (conv+silu), 13 = ResNet-34 fused2.

## Evolução do tempo real (ms; DFG atual de cada modelo)
| Rodada | R18 | R50 | VGG | YOLO |
|---|---|---|---|---|
| 07/12 (base) | 23,6 | 72,2 | 170,1 | 66,0 |
| 08/12 r1 (tiling v1, sem msgpack, fusões 25/26) | 8,9 | 16,1 | 32,8 | 24,7 |
| 08/12 r2 (conv v2: split-K, Winograd; números fixos) | 4,1 | 8,1 | 15,6 | 22,2 |
| 09/12 r0 (perfil da placa medido pelo sys) | 4,0 | 9,0 | 16,7 | 22,4 |
| 09/12 r8 (custo por passo, concat numa chamada, fator 3) | 3,9 | 8,5 | 15,8 | 21,0 |
| **09/12 r11 (r8 + runtime: poll sem espera)** | **3,9–4,4** | **8,6** | **15,7** | **19,4** |

Detalhes completos e decisões: doc do projeto `claude/mudancas-0812.md`.
