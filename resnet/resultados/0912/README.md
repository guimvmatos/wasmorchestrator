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
