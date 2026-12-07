# Test 5 — Custo de rede do corte (Site 1: X1 em 11/11, X3 em 14/11)

## Intenção
Caracterizar quanto custa, na rede, executar um modelo em mais de um nó: o custo de transmissão (bytes ÷ banda) é previsível? O custo de RTT é uma constante por transferência? A troca de posicionamento ao vivo continua correta com a rede degradada?

## Como foi executado
- `tc netem` nos dois sentidos entre peach e mario (`sys_test/fase3_netem.sh set <ip> <atraso_ms> [banda]`): RTT adicionado (1, 5, 10, 25 ms) ou banda limitada (100 e 10 Mbit/s). Cliente no luigi.
- **X1 (posicionamento fixo, 11/11, código `eb46edc`):** R18 não fundido com operadores distribuídos por tipo entre peach e mario (25 travessias, 9,13 MB por requisição). Duas variantes: conexão persistente (caixa de saída) e conexão nova por transferência. 30–50 requisições por condição.
- **X3 (posicionamento ao vivo, 14/11, código `1809642`):** R18F entre T1000 (peach) e CPU do mario; roteiro de 15 trocas a cada 12 s (`entrada/x3/roteiro_x3.txt`, 7 posicionamentos com cortes 10/19/28); 2.000 requisições por condição (base, rtt10, bw100, bw10).
- Descrição detalhada e números em `analise/RESULTADOS_NETEM.md`.

## Arquivos
- `analise/entrada/x1/x1.csv`, `analise/entrada/x3/` (cliente `ufscar_x3.csv`, controlador `ufscar_x3_ctl_<cond>.csv`, roteiro).
- `analise/analyze_netem.py` → `x1_summary.csv`, `x3_summary.csv`, `x3_controller.csv`, `x3_cost_model.csv`; `figs_netem.py`, `figs_side_by_side.py`, `figs_x3_timeline_2panel.py` → `figuras/`.
- `dados/x1/` — logs dos grupos do X1 (`x1_peach_28080.jsonl.gz`, `x1_mario_28080.jsonl.gz`); `dados/x3/` — CSVs como saíram do peach, mario e luigi, e logs do sys.

## Resultados
- **Transmissão:** bytes × (1/banda − 1/1 Gbit/s) previu o acréscimo dentro de 8%: X3 a 10 Mbit/s −1,7% a +7,9%; X1 a 100 Mbit/s +7,8% (708,8 contra 657,4 ms). X3 a 100 Mbit/s inconclusivo (acréscimos de 14–116 ms sobre latências de 1,2–3,6 s, 4–18 requisições por posicionamento).
- **RTT:** X1 com conexão persistente 1,72 RTT por transferência (inclinação 42,9 ms/ms, R² 0,998, 5 pontos); com conexão nova 7,16 (179,1 ms/ms, 3 pontos). X3, após períodos ociosos: 3,5 / 6,8 / 9,5 RTT por travessia para 200 / 401 / 802 kB (hipótese: slow start depois de ocioso; não isolada).
- **X3 correto:** 60/60 trocas, 8.000/8.000 requisições com top-1 correto, 60 em execução durante trocas; o maior intervalo entre respostas ficou a menos de 0,1 s da mediana do posicionamento mais lento.

## Figuras
`fig_x1_rtt_slope`, `fig_netem_rtt_per_crossing`, `fig_netem_rtt_combined` (as duas lado a lado, usada no paper), `fig_netem_bw_pred_vs_meas`, `fig_x3_timeline_2panel` (usada no paper), `fig_x3_timeline`, `fig_x3_increment`, `fig_x3_controller`.

## Ressalvas
- Uma rodada por condição.
- RTT da Site 1 não medido diretamente.
- Sem medições com conexão nova a 1 e 5 ms nem a 100 Mbit/s.
