# Test 4 — Contenção de GPU: mover a inferência quando a GPU é tomada (Site 1, 16/11)

## Intenção
Quando uma aplicação de maior prioridade começa a usar a GPU onde roda a inferência (T1000 do peach), mover a inferência — inteira ou em parte — para outro dispositivo (RTX 4050 pela rede, iGPU Intel ou CPU local) e voltar quando a aplicação sai. Medir o que cada escolha devolve à aplicação e quanto custa à inferência, e quão rápido o sistema reage.

## Como foi executado
- **Inferência:** R18F (40 passos), 224×224 FP32, lote 1; cliente em malha fechada no luigi; tudo começa na T1000.
- **Aplicação prioritária** (`prio_app.py`): processo Python independente (wgpu-py/Vulkan) que multiplica matrizes 1024×1024 FP32 num shader WGSL; entra ~30 s depois do cliente, faz um lote de aquecimento (4 multiplicações + leitura), registra GFLOP/s em janelas de 250 ms e sai após 60 s. Não recebe prioridade de SO nem de GPU.
- **Controlador** (`tmig_ctl.py`) no peach, duas versões:

| | v1 (A, B, D, H, L) | v2 (C, E, F, G, I, J, K) |
|---|---|---|
| Detecção | `nvidia-smi`, intervalo 50 ms + tempo da chamada | NVML a cada 10 ms |
| Preparo do destino | depois da detecção | antes (`--prestage`) |
| Laço de controle do sys | 50 ms | 1 ms |

- **12 configurações × 2 rodadas** (tabela `tabelas/tab_configs.tex`; A = sem mover; B/C/D = modelo inteiro para RTX 4050/iGPU/CPU; E–J = cortes para a RTX 4050; K = cauda para a iGPU; L = 1–19 para a CPU).
- Destinos locais (iGPU porta 18090, CPU porta 18095) subidos à mão, fora do sys e sem caixa de entrada; a RTX 4050 (notebook) com sys.
- Janela de medição: de 2 s após o commit até a saída da aplicação (sem mover: 2 s após a detecção).
- Roteiros originais em `roteiros/` (`tmig-final-1611.md` = v1, `tmig-cortes-igpu-1611.md` = v2).

## Arquivos
- `analise/entrada/` — brutos agregados por versão: `client_tmig_v{1,2}.csv` (cliente, luigi), `controller_tmig_v{1,2}.csv` (eventos `tomada`/`liberada` com `t_signal_ms`, `t_prepared_ms`, `t_committed_ms`), `priority_app_tmig_v{1,2}.csv` (GFLOP/s por janela, `t_proc_start_ms`, `t_gpu_ready_ms`, `t_device_ms` só na v2). Relógio do luigi ~23,2 s atrás do peach: os scripts somam 23.190 ms (v1) e 23.170 ms (v2) ao cliente.
- `dados/` — os CSVs como saíram de cada máquina (`luigi/`, `peach/`, `cortes_luigi/`, `cortes_peach/`).
- `analise/aggregate_tmig.py` → `tmig_per_run.csv`, `tmig_per_config_mean.csv`, `tmig_references.csv`; `transition_tmig.py` → `tmig_transition.csv`, `tmig_dispersion.csv`; `fig_tmig_pontos.py`, `fig_tmig_timeline.py`, `fig_tab_tmig_estatisticas.py` → figuras e tabelas.
- `analise/RESUMO_PARA_LLM.md` — descrição completa do experimento em inglês (usada para revisão externa).

## Resultados (médias de 2 rodadas)

| Config | Inferência (ms) | Aplicação (% do valor sozinha, 211,5 GFLOP/s) |
|---|---|---|
| A sem mover | 97,7 | 47% |
| B tudo → RTX 4050 | 36,5 | 91% |
| C tudo → iGPU | 278,0 | 95% |
| D tudo → CPU | 1.446,5 | 91% |
| E–J cortes → RTX 4050 | 54,5–97,1 | 53–71% |
| K cauda → iGPU | 196,6 | 80% |
| L 1–19 → CPU | 830,5 | 89% |

- Referências sem a aplicação: T1000 49,4 ms; RTX 4050 (pelo mesmo caminho de rede) 35,3 ms; iGPU 278,4 ms; CPU 1.365 ms.
- **Reação:** detecção 273–351 ms (v1) e 247–315 ms (v2) após o início do processo da aplicação; detecção → commit 57–98 ms (v1) e 1–3 ms (v2). O commit saiu 247–328 ms (v1) e 360–481 ms (v2) **antes do fim do aquecimento** da aplicação; na v2, 190–280 ms antes de ela terminar de criar o device da GPU.
- **Transição:** a requisição em execução no commit terminou dentro da faixa do posicionamento antigo ou do novo; a mediana dos 2 s logo após o commit ficou 0–8% abaixo da do regime estável (excluir esse intervalo não favorece o ROAM).
- **Dispersão entre rodadas:** até 2,5% na latência (L) e 3,4 p.p. na vazão (C).
- 51.300 requisições, nenhuma perdida, nenhum top-1 errado.

## Figuras e tabelas
- `figuras/fig_tmig_points_err.pdf` — latência × vazão da aplicação, barras ±1 DP e média de cada rodada (versão revisada da Fig. 3).
- `figuras/fig_tmig_points_y100.pdf` — versão original da Fig. 3.
- `figuras/fig_tmig_timeline_12cfg.pdf` — latência e GFLOP/s ao longo do tempo nas 12 configurações.
- `tabelas/tab_configs.tex` (configurações + requisições), `tab_tmig_stats.tex` (média ± DP, mediana, p95, p99), `tab_tmig_points.tex`.

## Ressalvas
- As duas versões do controlador mudam três coisas ao mesmo tempo (monitor, ordem do preparo, laço do sys).
- Mesmo com o modelo inteiro fora, a aplicação não volta a 100% (causa não isolada: handler, controlador e sys continuam no Server 1).
- Duas rodadas por configuração: suficiente para consistência, não para intervalos de confiança entre rodadas.
