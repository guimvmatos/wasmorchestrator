# Test 3 — Corte ao vivo entre dispositivos heterogêneos (Site 2, 13/11)

## Intenção
Mostrar que o posicionamento de um modelo pode mudar **durante** a inferência, entre GPU (L40S), CPU x86 (EPYC) e DPU Arm (BF3), sem parar o serviço e sem resposta errada — inclusive quando o destino ainda não tem os operadores (composição sob demanda) e quando outros modelos continuam rodando no mesmo nó.

## Como foi executado
- Handler e controlador (`cut_ctl.py run <roteiro>`) no intrig; cliente no jambu; grupos no intrig (L40S), jambu (EPYC) e BF3, cada um com seu sys.
- O controlador aplica um roteiro (`analise/entrada/roteiro_*.txt`: `<espera_s> <modelo> <pontos|none> [grupos] # rótulo`) com duas fases por troca: prepara em todos os nós, depois grava.
- Intervalo entre trocas: 5 s (C1, C2, MM, D1) e 12 s (D2, YOLO). O cliente roda ao mesmo tempo (começa antes).

| Execução | Modelo | O que exercita | Cenário no paper |
|---|---|---|---|
| C1 | R18F | L40S ↔ EPYC, cortes 10/19/28, 7 posicionamentos | (c) |
| C2 | R18F | L40S + EPYC + BF3 | (não listado; roteiro reaproveitado no MM) |
| D1 | R18F | EPYC e BF3 **sem** os operadores: montados na hora (3,1 s e 6,5 s) | (e) |
| D2 | YOLO26n | cortes 4/17/28 nas 3 máquinas (interrompido em 732 requisições) | (a), (b), (d) |
| D2b | YOLO26n | composição sob demanda dos 14 operadores do YOLO no EPYC (4,4 s) | — |
| MM | R18F + R50F + YOLO26n | R18F percorre o roteiro do C2; R50F e YOLO fixos na L40S; 3 clientes | (f) |

## Arquivos
- `analise/entrada/unicamp_cut.csv` — cliente (todas as execuções, por `label`); `unicamp_cut_ctl_*.csv` — controlador (`t_start_ms`, `t_prepared_ms`, `t_committed_ms`, pontos, grupos, `ok`, `built` = operadores montados na hora); `mm-cut-c{1,2,3}.csv` — os 3 clientes do MM; `roteiro_*.txt`.
- `analise/resumo_t3.py` → `resumo_t3.txt`.
- `dados/` — logs do sys das 3 máquinas, `vmstat` do intrig e logs dos clientes do MM.
- `tabelas/tab_cenarios.tex`.

## Resultados (`resumo_t3.txt`)
| Execução | Atualizações | Requisições | Top-1 |
|---|---|---|---|
| C1 | 15/15 | 5.000 | 5.000 corretas |
| C2 | 15/15 | 5.000 | 5.000 corretas |
| D1 | 5/5 | 15.000 | 15.000 corretas; 779 requisições durante os preparos longos, mediana 11,4 ms (igual à base) |
| D2 | 8/8 | 732 | sem top-1 (YOLO); sem erro de execução |
| D2b | 3/3 | 400 | idem |
| MM | 15/15 | 5.000 R18F + 3.000 R50F + 1.500 YOLO | R18F e R50F 100% corretos; modelos não cortados não falharam |

Medianas por posicionamento (C1/C2/D2) estão em `claude/unicamp-testes-2026-11-13.md` (ex.: tudo na GPU ~10 ms; GPU 1–28 + EPYC 501 ms; GPU 1–28 + BF3 624 ms).

## Ressalvas
- Os logs por requisição dos grupos (`receiver_logs`) **não foram coletados** na Unicamp: o caminho de cada requisição não pode ser reconstruído; a consistência é inferida pelo top-1 e pela latência.
- Commits por nó não sincronizados nesta versão (corrigido depois, em `roam_ctl.py`, ainda não testado).
- Travadas raras no intrig (0,06%, até 4,7 s), provavelmente disco compartilhado.
