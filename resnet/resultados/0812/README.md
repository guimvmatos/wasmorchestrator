# 08/12 — msgpack fora, tiling na GPU, fusões 25/26, conv v2, perfil da placa
- `r1_conv_v1/` (rodada 1): WOR2/WOF2 binários (sem msgpack), cache de JSON no handler, conv com
  blocos 64×64×16, gemm como GEMV, fusões Conv+SiLU (25) e Add+ReLU (26).
  R18F 8,9; R50F 16,1; VGGF 32,8; YOLOF 24,7 ms. PDF `tempos_inferencia_gpu_0812.pdf`.
- `r2_conv_v2/` (rodada 2): conv v2 — split-K, laço vec4 com double buffering, Winograd F(2×2,3×3);
  limiares fixos (96 workgroups). R18F2 4,1; R50F2 8,1; VGGF 15,6; YOLOF 22,2. PDF `tempos_inferencia_gpu_0812b.pdf`.
- `r4_perfil_alu/` (rodada 4): perfil da placa medido pelo sys (calib v1, teste só de contas →
  wg_concorrentes = 28). Ficou mais lento (R50F 9,4): alvo do split-K baixo demais.
- `varredura/prof_varre_0812.csv`: `sys_test/varre_wg.sh` com wg_concorrentes 28…512 (labels `<modelo>-w<valor>`).
  Conclusão: só valores baixos pioram; de 64 a 512 fica plano. **Atenção:** a varredura das 18:25 rodou
  com clocks soltos (governor powersave) — vale a conclusão relativa, não os números absolutos.
- `cpu/prof_cpu_0812.csv`: corretude dos tipos 25/26 na CPU (1 inferência cada).
- `prof_r1_0812/`, `prof_r3_0812/`: CSVs do sys de rodadas de 08/12 (guardados na hora).
- `sys_anteriores/`, `sys_rodadas_0812/`: CSVs do sys guardados ao iniciar rodadas seguintes.
