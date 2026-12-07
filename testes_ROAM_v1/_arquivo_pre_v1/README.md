# _arquivo_pre_v1 — tudo o que saiu das pastas de trabalho em 07/12

Nada aqui entra no paper nem é usado para rodar o sistema. Fica guardado para consulta.
Só este README vai para o git; o resto fica no disco (ver `.gitignore` da raiz).

| Pasta | Origem | Conteúdo |
|---|---|---|
| `resnet/Claude outputs`, `resnet/results_*`, `resnet/analise_final`, `resnet/claude_science` | `resnet/` | resultados e figuras das fases 0–3 e do paper-v1 (05–07/11) |
| `client/Claude outputs` | `resnet/components/client/` | roteiros e notas das campanhas (os do T4 que valem foram para `T4_contencao_gpu/roteiros`) |
| `client/mc`, `client/mc_tentativa1`, `client/mc_tentativa2` | `resnet/components/client/` | rodadas multicliente antigas |
| `client/*.csv`, `client/*.log`, `client/client_logs.jsonl.gz` | `resnet/components/client/` | saídas soltas do cliente (fases, fusão, outbox, cortes de 09–12/11 e cópias dos CSVs do v1) |
| `campanhas_v1_restante/unicamp_1311`, `ufscar_1411`, `tmig_1611` | `resnet/components/client/` | o que sobrou das pastas das campanhas depois de mover para cada teste o que é usado |
| `sys_test/` | `resnet/sys_test/` | logs antigos do sys e do receiver (comprimidos), `cut_ctl_log.csv` |
| `scripts_superados/` | `client/` e `sys_test/` | scripts de fases antigas que não rodam com o código atual |
| `raiz/results`, `raiz/gitignore_antigo` | raiz do repositório | resultados da primeira versão e o `.gitignore` anterior |
