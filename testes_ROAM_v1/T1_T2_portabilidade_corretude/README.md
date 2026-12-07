# Tests 1–2 — Portabilidade dos binários e corretude da saída

## Intenção
1. **Portabilidade (Test 1):** um grupo de operadores compilado **uma vez** roda sem recompilar em CPUs x86 (AVX-512, AVX2) e Arm, e em GPUs de dois fabricantes.
2. **Corretude (Test 2):** a saída do ROAM bate com o ONNX Runtime para cada modelo e dispositivo.

## Como foi executado
- **Grupos locais (Site 2, 13/11; Site 1, 14/11 passo U3):** em cada máquina, o sys monta o grupo com o catálogo completo (24 operadores) e um cliente local em malha fechada faz: 1 requisição fria (`-N1`), aquecimento descartado (10–20, não registrado) e N medidas.
- **Binário copiado (`mesmobin`):**
  - GPU: grupo de 24 operadores montado no intrig (`same24gpu_intrig.wasm`, md5 `03cedf7a…`), copiado para o notebook e o peach e carregado pelo sys via `WASMORCH_PREBUILT`; rodou na L40S, RTX 4050, T1000 e iGPU Intel (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json`).
  - CPU: grupo montado no jambu (md5 `1882f0f4…`, 2,4 MB), copiado para intrig e BF3; R18F nos três.
- **Corretude:** `check_correctness.py` compara o tensor de saída inteiro de **uma** resposta (`output_received.bin`) com o ONNX Runtime CPU EP. Limiar de erro absoluto máximo 1e-3 (classificadores) e 1e-2 (YOLO26n). Nas séries, cada resposta tem o top-1 conferido (não existe para o YOLO26n).
- Roteiros originais: docs do projeto `claude/unicamp-testes-2026-11-13.md` e `claude/ufscar-roteiro-2026-11-14.md` (U3, U4).

## Arquivos
- `analise/entrada/` — CSVs do cliente: `site2_intrig.csv` (L40S e Xeon), `site2_jambu.csv` (EPYC), `site2_bf3.csv` (BF3), `site1_peach.csv` (T1000, iGPU), `site1_notebook.csv` (RTX 4050), `site1_mario.csv` (Xeon D). Colunas: `timestamp_ms` (fim da requisição), `label`, `model_id`, `request`, `top1`, tempos de serialização/envio/espera e `e2e_ms`.
- `analise/resumo_t1_t2.py` → `resumo_t1_t2.csv`: por dispositivo × modelo × binário (local ou copiado), frias, medidas, mediana e top-1.
- `dados/` — logs do sys de cada máquina e o binário de GPU copiado (`same24gpu_intrig.wasm`), evidência do md5.
- `tabelas/tab_execucoes_site2.tex` — requisições por modelo e dispositivo na Site 2 (1.588 no total).

## Resultados
- **Todos os pares dispositivo × modelo PASS** na saída completa (o registro do PASS está nos roteiros; os CSVs têm o top-1). Erros observados nos classificadores ~1e-5; no YOLO26n até 4,6e-3 (canal de caixas, em pixels).
- **Top-1 correto em 100% das requisições** de todas as séries.
- Binário de GPU copiado rodou em 4 GPUs de 2 fabricantes; binário de CPU em x86 AVX-512, x86 AVX2 e Arm.
- Medianas (ms): L40S R18F 10,0 / YOLO 43,4; RTX 4050 24,5 / 66,2; T1000 45,1 / 114,9; iGPU (copiado) 272,5; CPU R18F Xeon 1.903, EPYC 2.197, BF3 2.831, mario 5.207.

## Correção em relação a conversas anteriores
O U3 de 14/11 (Site 1) rodou **os 9 modelos na T1000 e na RTX 4050 com o código `1809642`** (ver `resumo_t1_t2.csv`). A afirmação de 27/11 de que esses dois dispositivos só tinham R18F e YOLO26n com o código final estava errada.

## Ressalvas
- Uma entrada por família de modelo na checagem completa.
- No Xeon e na BF3, o YOLO26n não teve a saída conferida.
