# testes_ROAM_v1 — resultados consolidados da versão submetida à CoNEXT 2027

Esta pasta reúne **todos os testes usados no paper "When the GPU Is Taken: Moving DNN Inference Live Across Heterogeneous Edge Devices"** (sistema ROAM, versão v1). Cada teste tem uma pasta com:

- `README.md` — intenção, como foi executado, o que foi medido, resultados principais e ressalvas;
- `dados/` — arquivos brutos como saíram das máquinas (CSVs do cliente, do controlador e da aplicação prioritária, logs do sys, roteiros);
- `analise/` — scripts que recalculam tudo a partir de `analise/entrada/` (cópia dos brutos usados) e os CSVs que eles geram;
- `figuras/` e `tabelas/` — PDFs/PNGs e LaTeX gerados pelos scripts (os mesmos do paper).

Para regenerar: `cd <teste>/analise && python3 <script>.py` (Python 3 + numpy + matplotlib).

## Índice

| Pasta | Teste no paper | Data / local | O que mostra |
|---|---|---|---|
| `00_ambiente/` | §4.1 (Setup) | — | máquinas, versões, relógios travados, onde cada componente roda |
| `T1_T2_portabilidade_corretude/` | Tests 1–2 | 13/11 Unicamp (Site 2) e 14/11 UFSCar (Site 1) | os mesmos binários rodam sem recompilar em 7 dispositivos e a saída bate com o ONNX Runtime |
| `T3_corte_ao_vivo/` | Test 3 | 13/11 Unicamp (Site 2) | trocas de posicionamento durante a inferência entre L40S, EPYC e BF3, inclusive composição sob demanda e multimodelo |
| `T4_contencao_gpu/` | Test 4 | 16/11 UFSCar (Site 1) | quando outra aplicação toma a T1000, mover a inferência (inteira ou em parte) para RTX 4050, iGPU ou CPU |
| `T5_rede/` | Test 5 (X1 e X3) | 11/11 e 14/11 UFSCar (Site 1) | custo de rede do corte: banda (previsível) e RTT (depende do estado do TCP) |
| `complementares/` | não está no paper (ou só citado) | 13–14/11 | multicliente, ONNX Runtime nativo (CPU e CUDA), protocolo sobre ORT (T5) |
| `paper_figuras/` | Fig. 1 | — | figura do catálogo de operadores (Lego) em drawio/SVG/PDF |

Em `_arquivo_pre_v1/` fica todo o resto que saiu das pastas de trabalho em 07/12 (resultados das fases 0–3, paper-v1 de 05–07/11, testes de fusão/corte de 09–10/11, `Claude outputs`, `mc*`, sobras das campanhas). Não entram no paper e ficam fora do git. Fora de `testes_ROAM_v1/` o repositório tem só código, entradas de teste e scripts em uso.

## Versão do código

- Tests 1–3 e X3: commit `1809642` (tag `cutctl-2026-11-12`).
- X1: commit `eb46edc` (caixa de saída persistente, antes do plano de controle de corte).
- Test 4: `1809642` + laço de controle do sys a 1 ms + `tmig_ctl.py`/`prio_app.py` (commit de 16/11, último do branch `resnet` antes de dezembro).

## Totais

| Teste | Execuções | Atualizações de posicionamento | Requisições |
|---|---|---|---|
| Tests 1–2 (Site 2, grupos locais) | 7 dispositivos × modelos | — | 1.588 |
| Tests 1–2 (Site 1, U3/U4) | 4 dispositivos | — | ~2.770 |
| Test 3 | 4 execuções (+C2 e D2b) | 43 (61 com C2 e D2b) | 30.232 (35.632) |
| Test 4 | 24 rodadas (12 configurações × 2) | 24 trocas + 24 voltas | 51.300 |
| Test 5 — X1 | 9 condições | — | 30–50 por condição |
| Test 5 — X3 | 4 condições | 60 | 8.000 |

Nenhuma requisição devolveu top-1 errado em nenhum teste.
