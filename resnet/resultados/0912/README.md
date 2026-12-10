# 09/12 — perfil v3/v4, runtime, custo por passo, bloco 128×64
Em `<rodada>/sys/` estão os CSVs do sys/grupo **daquela** rodada.
- `r0_perfil_v3/` (13:30): calib v3 (unidades × 4 = 160 na RTX 4050). R18F2 4,0; R50F2 9,0; VGGF 16,7;
  YOLOF 22,4 ms. 8 PASS. PDF `tempos_inferencia_gpu_0912.pdf`. (A 1ª tentativa do dia foi na bateria:
  driver ignora o travamento de clocks — descartada.) `sys/prof_handler.csv` também tem linhas da r7
  (o handler seguiu escrevendo no arquivo movido).
- `r7_runtime_poll/` (15:35): **inválida para o runtime** — a mudança do poll foi compilada numa cópia do runtime
  fora do repositório (o sys usa `wasmorchestrator/wasi-gfx-runtime`). Na prática repete a r0. Achado que vale:
  GPU parada ≈ 20–25 µs por passo para qualquer operador (com medição ligada).
- `r8_custo_por_passo/` (15:55) — **melhor versão**: buffers de parâmetros em cache, layout/fila guardados,
  buffer de entrada reaproveitado, Concat numa chamada (`concat-r`), fator de ocupação 3 (alvo 120).
  R18F2 3,93; R50F2 8,53; VGGF 15,8; YOLOF 21,0. 8 PASS. PDF `tempos_inferencia_gpu_0912b.pdf`.
- `r9_bloco128/` (16:06): bloco 128×64 na conv (Winograd + comum). VGGF piorou para 20,3 ms.
- `r10_bloco128_so_comum/` (16:09): bloco 128×64 só no caminho comum, 4 modelos sem medição. Neutro →
  bloco 128×64 revertido (conv voltou à da r8). `sys/` tem os CSVs do sys das rodadas 10 e 11 juntos.
- `r11_runtime_poll_certo/` (17:05) — **versão final de 09/12**: r8 + runtime do repositório com a thread de
  fundo em `poll_all_devices(false)` (espera só no `map_and_read_sync`). 4 modelos sem medição, 4 PASS:
  R18F2 4,37; R50F2 8,56; VGGF 15,7; **YOLOF 19,4** (r8: 21,0). Ganho no YOLO (255 passos); R18 dentro do ruído do dia.

## CPU (09/12 tarde e 10/12) — explicação completa em `cpu_roam_explicacao_1012.pdf`
Sys só na CPU (`SYS_NO_GPU=1`), Core 5 210H (4 núcleos P + 4 E, 12 lógicos), na tomada, governor performance. Todos PASS.
- `cpu_antes/`: medição inicial — conv em laço direto, 1 núcleo, 98–99,5% do tempo. R18F2 1668; R50F2 6135; VGGF 16394; YOLOF 4114 ms.
- `cpu_conv_nova/`: conv em blocos + SIMD (`kernel/cpu_common/conv_cpu.h`): 171 / 360 / 1349 / 427 ms (9,6–17×).
- `cpu_gemm_matmul/`: gemm e matmul vetorizados (`cpu_common/gemm_cpu.h`): 171 / 357 / 1305 / 415.
- `cpu_paralela/`: conv em vários núcleos pelo runtime (`WASMORCH_PAR_CONV=1`, `par_conv.rs`):
  - v1 (09/12): N=4 → 98 / 199 / 621 / 315; N=8 pior. v2 (fila com várias fatias) pior em todos os N, descartada.
  - v3 (10/12): menos cópias no runtime + calibração por CPU (`sys_test/perfis_cpu.tsv`, menor N a até 5% do melhor) → N=4: 81 / 171 / 574 / 300.
  - v4 (10/12, final): pesos uma vez só (`load-weights` + `<kernel>-w` nos kernels de conv de CPU, `cpu_common/wstore.h`): sem paralelismo 161 / 332 / 1309 / 387; **N=4 76 / 157 / 599 / 270**. Escala para em 4 = núcleos P desta CPU (fatias iguais).
  - Total desde 09/12: 15–39×. PDF final `tempos_inferencia_cpu_par_1012_final.pdf`.
