# 07/12 — base de comparação
Build de 07/12: conv sem tiling (um thread por saída), msgpack no caminho, sem fusões 25/26.
- GPU: R18F 23,6 ms; R50F 72,2; VGGF 170,1; YOLO 66,0 (tempo real). Conv = 79–96% do tempo de GPU.
- `prof_0712*` / `prof_gpu_0712*`: breakdown; `prof_0712_inline*`: variante com os kernels inline.
- `sys_antes_de_0712/`: CSVs do sys de rodadas anteriores (guardados ao iniciar a de 07/12).
- PDFs: `tempos_inferencia_gpu_0712.pdf`, `tempos_inferencia_cpu_0712.pdf`.
