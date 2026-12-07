#!/usr/bin/env bash
# organiza_e_limpa_0712.sh — consolida os resultados do ROAM v1 e limpa o repositório (07/12).
#
#   sudo bash /home/guimvmatos/Documents/wasmorchestrator/organiza_e_limpa_0712.sh            # SIMULAÇÃO: só lista
#   sudo bash /home/guimvmatos/Documents/wasmorchestrator/organiza_e_limpa_0712.sh --aplicar  # executa
#
# O que faz (nesta ordem):
#   A. move os dados brutos do ROAM v1 para testes_ROAM_v1/<teste>/dados (logs .jsonl grandes vão em .gz)
#   B. move TODO o resto de resultados/figuras/logs antigos para testes_ROAM_v1/_arquivo_pre_v1/
#      (Claude outputs, mc*, unicamp_1311, ufscar_1411, tmig_1611, results*, CSVs e logs soltos, scripts superados)
#   C. apaga o que se regenera: .tgz já extraídos, .wasm velhos, backups, cópias da tabela de rotas, DFGs antigos
#   D. tira do código os protótipos antigos (continuam no histórico do git)
#   E. grava o .gitignore novo da raiz
#   F. devolve a posse dos arquivos ao guimvmatos
# No fim, fora de testes_ROAM_v1 sobra só código, entradas de teste e scripts em uso.
# Não toca em: components/clientBkp, target/ dos crates em uso, bin_weights/, .git.
# Tudo o que faz fica em organiza_e_limpa_0712.log.

set -u
R="${ROAM_REPO:-/home/guimvmatos/Documents/wasmorchestrator}"
RS="$R/resnet"; C="$RS/components/client"; T="$R/testes_ROAM_v1"; H="$R/testes_ROAM_v1/_arquivo_pre_v1"
APLICAR=0; [ "${1:-}" = "--aplicar" ] && APLICAR=1
LOG="$R/organiza_e_limpa_0712.log"
N_MV=0; N_GZ=0; N_RM=0; BYTES_RM=0; FALTAM=0

say() { echo "$*"; [ $APLICAR -eq 1 ] && echo "$*" >> "$LOG"; }
sz() { du -sb "$1" 2>/dev/null | cut -f1; }

mv_to() {   # mv_to <origem> <diretório destino>
  local src="$1" dst="$2"
  if [ ! -e "$src" ]; then say "  (não existe) $src"; FALTAM=$((FALTAM+1)); return; fi
  say "  mover  $src -> $dst/"
  N_MV=$((N_MV+1))
  if [ $APLICAR -eq 1 ]; then mkdir -p "$dst" && mv -n "$src" "$dst/"; fi
}
gz_to() {   # gz_to <arquivo> <diretório destino>  (comprime e apaga o original)
  local src="$1" dst="$2"
  if [ ! -e "$src" ]; then say "  (não existe) $src"; FALTAM=$((FALTAM+1)); return; fi
  say "  gzip   $src -> $dst/$(basename "$src").gz  ($(( $(sz "$src") / 1048576 )) MB)"
  N_GZ=$((N_GZ+1))
  if [ $APLICAR -eq 1 ]; then mkdir -p "$dst" && gzip -9 -c "$src" > "$dst/$(basename "$src").gz" && rm -f "$src"; fi
}
del() {     # del <caminho>
  local p="$1"
  [ -e "$p" ] || [ -L "$p" ] || return 0
  local s; s=$(sz "$p"); BYTES_RM=$((BYTES_RM + ${s:-0}))
  say "  apagar $p  ($(( ${s:-0} / 1024 )) KB)"
  N_RM=$((N_RM+1))
  if [ $APLICAR -eq 1 ]; then rm -rf -- "$p"; fi
}

[ -d "$T" ] || { echo "ERRO: $T não existe (os READMEs e scripts devem estar lá antes)"; exit 1; }
[ $APLICAR -eq 1 ] && { echo "=== $(date '+%F %T') organiza_e_limpa_0712.sh --aplicar" > "$LOG"; }
echo "repositório: $R   modo: $([ $APLICAR -eq 1 ] && echo APLICAR || echo SIMULAÇÃO)"

U="$C/unicamp_1311"; UF="$C/ufscar_1411"; TM="$C/tmig_1611"

say ""; say "== A. dados brutos do ROAM v1 -> testes_ROAM_v1"
D="$T/T1_T2_portabilidade_corretude/dados"
mv_to "$U/same24gpu_intrig.wasm" "$D"
mv_to "$U/u1311/intrig/sys_intrig.log" "$D/site2_intrig"
mv_to "$U/u1311/bf3/sys_bf3.log" "$D/site2_bf3"
mv_to "$U/u1311j/sys_jambu.log" "$D/site2_jambu"
mv_to "$UF/uf1411/peach/sys_peach.log" "$D/site1_peach"
mv_to "$UF/uf1411/peach/sys_peach_igpu.log" "$D/site1_peach"
mv_to "$UF/uf1411/mario/sys_mario.log" "$D/site1_mario"
mv_to "$UF/sys_nb.log" "$D/site1_notebook"

D="$T/T3_corte_ao_vivo/dados"
mv_to "$U/u1311/intrig/vmstat_intrig.log" "$D"
for i in 1 2 3; do mv_to "$U/u1311/intrig/mc/mm-cut-c$i.log" "$D/multimodelo"; done

D="$T/T4_contencao_gpu/dados"
for d in luigi peach cortes_luigi cortes_peach; do mv_to "$TM/$d" "$D"; done
D="$T/T4_contencao_gpu/roteiros"
mv_to "$C/Claude outputs/tmig-final-1611.md" "$D"
mv_to "$C/Claude outputs/tmig-cortes-igpu-1611.md" "$D"
for f in tmig-roteiro-unico-1611.md tmig-continuacao-1611.md tmig-hoje-1611.md; do mv_to "$C/Claude outputs/$f" "$D/anteriores_superados"; done

D="$T/T5_rede/dados"
mv_to "$C/x1.csv" "$D/x1"
gz_to "$C/x1_peach_28080.jsonl" "$D/x1"
gz_to "$C/x1_mario_28080.jsonl" "$D/x1"
mv_to "$UF/uf1411/luigi/ufscar_x3.csv" "$D/x3/luigi"
for c in base rtt10 bw100 bw10; do mv_to "$UF/uf1411/peach/ufscar_x3_ctl_$c.csv" "$D/x3/peach"; done
mv_to "$UF/uf1411/peach/roteiro_x3.txt" "$D/x3/peach"

D="$T/complementares"
for f in "$U"/u1311/intrig/mc/r18F-intrig-* "$U"/u1311/intrig/mc/mix4-intrig-* "$U"/u1311/intrig/mc/mixy-intrig-*; do mv_to "$f" "$D/multicliente"; done
mv_to "$U/u1311/intrig/ort_intrig.csv" "$D/baseline_ort"
mv_to "$U/u1311j/ort_jambu.csv" "$D/baseline_ort"
mv_to "$U/u1311/bf3/ort_bf3.csv" "$D/baseline_ort"
mv_to "$UF/t5uf" "$D/ort_split"

D="$T/paper_figuras"
for f in "$RS/Claude outputs"/roam_architecture* "$RS/Claude outputs/fig_netcost.pdf"; do mv_to "$f" "$D"; done

say ""; say "== A2. logs grandes do T4 (16/11) -> T4/dados"
gz_to "$RS/sys_test/receiver_logs_28080.jsonl" "$T/T4_contencao_gpu/dados/sys_logs"
mv_to "$RS/sys_test/sys_hardware_metrics.jsonl" "$T/T4_contencao_gpu/dados/sys_logs"

say ""; say "== B. todo o resto de resultados antigos -> testes_ROAM_v1/_arquivo_pre_v1"
for d in results_final results_fase3 results_tentativa1 results_tentativa2 analise_final claude_science; do mv_to "$RS/$d" "$H/resnet"; done
mv_to "$RS/Claude outputs" "$H/resnet"
mv_to "$C/Claude outputs" "$H/client"
for d in mc mc_tentativa1 mc_tentativa2; do mv_to "$C/$d" "$H/client"; done
for f in fase1.csv fase2.csv final.csv final_nb.csv final_nb_tentativa1.csv final_nb_tentativa2.csv corte_nb.csv corte2_nb.csv \
         cut5_nb.csv cut5_nb_ctl.csv w4a_nb.csv w4c_nb.csv w4c2_nb.csv outbox_nb.csv outbox2_nb.csv fusao_nb.csv smoke.csv \
         srv_peach.csv ufscar.csv unicamp_cut.csv unicamp_cut_ctl_c1.csv unicamp_cut_ctl_c2.csv unicamp_intrig.csv unicamp_jambu.csv \
         vmstat_intrig_1311.log sys_4a_1011.log corte_ao_vivo_0911.log; do mv_to "$C/$f" "$H/client"; done
gz_to "$C/client_logs.jsonl" "$H/client"
for d in logs_old logs_tentativa1 logs_tentativa2; do mv_to "$RS/sys_test/$d" "$H/sys_test"; done
for f in "$RS"/sys_test/receiver_logs_*.jsonl; do [ "$(basename "$f")" = receiver_logs_28080.jsonl ] && continue; gz_to "$f" "$H/sys_test"; done
mv_to "$RS/sys_test/cut_ctl_log.csv" "$H/sys_test"
mv_to "$R/results" "$H/raiz"
mv_to "$RS/sys_test/cut_ctl_version.txt" "$H/sys_test"
# scripts superados (não rodam mais com o código atual ou só serviam a fases antigas)
for f in fase3_table.py corte_ao_vivo.sh; do mv_to "$RS/sys_test/$f" "$H/scripts_superados/sys_test"; done
for f in compare.py extract_and_validate.py yolo_diag.py bench_monolithic.py; do mv_to "$C/$f" "$H/scripts_superados/client"; done
# o que sobrou das pastas de dados do v1 (cópias dos CSVs que já estão em testes_ROAM_v1/*/analise/entrada)
for f in "$U"/*.tgz "$UF"/*.tgz "$TM"/*.tgz; do del "$f"; done
mv_to "$U" "$H/campanhas_v1_restante"; mv_to "$UF" "$H/campanhas_v1_restante"; mv_to "$TM" "$H/campanhas_v1_restante"

say ""; say "== C. apagar o que se regenera"
for f in rust_toolchain_1971.tgz src_pre4b.tar.gz rust_std_wasip2.tgz models_bkp_0911.json; do del "$RS/$f"; done
for f in "$RS"/sys_test/*.wasm "$RS"/components/receiver/*.wasm "$RS/components/receiver/dynamic_builder_gpu/node_all_gpu.wasm"; do del "$f"; done
for f in "routing_table copy.json" routing_table_antes_G2.json routing_table.json.anterior resnet18DFG.json resnet18DFG_bkp.json \
         resnet50DFG.json vgg16DFG.json yolo26nDFG.json "yolo26nDFG copy.json" yolo26nDFG2.json yolo26n_bkp_3010.json; do del "$RS/sys_test/$f"; done
del "$C/output_received.bin"
del "$RS/components/lib_copy_.rs"
while IFS= read -r -d '' p; do del "$p"; done < <(find "$RS" "$R/wasi-gfx-runtime" \
    \( -path '*/target' -o -path '*/.git' -o -path '*/clientBkp' -o -path '*/bin_weights' -o -path '*/wit/deps' \) -prune -o \
    \( -name '*_bkp_*' -o -name '*.bkp_*' -o -name '*_bkp.*' -o -name '*_pre4*' -o -name '*_pre5_*' -o -name '*_pre6_*' \
       -o -name '*_preX5_*' -o -name '*_preloop_*' -o -name '*_pretrace_*' -o -name '*.bak' -o -name '* copy*' \
       -o -name '*_corte_0911*' -o -name '*_fusao_0911*' -o -name '*_outbox_0911*' -o -name '*_pollon_*' \
       -o -name 'lib_pre*' -o -name 'world_pre*' -o -name '*.rs.txt' -o -name '__pycache__' \) -print0)

say ""; say "== D. protótipos antigos fora do código (continuam no histórico do git)"
for p in "$R/Distributed" "$R/Monolithic" "$R/stress.py" "$RS/c_code" "$RS/npy" "$RS/test" "$RS/test.c" "$RS/weights.def" "$RS/weights.h" \
         "$RS/converter.py" "$RS/converter_old.py" "$RS/converter_npy2bin.py" "$RS/gen_defs.py" \
         "$RS/components/wasm_gpu_runner" "$RS/components/receiver/dynamic_builder"; do del "$p"; done

say ""; say "== E. .gitignore da raiz"
say "  gravar $R/.gitignore (o antigo vai para $H/raiz/gitignore_antigo)"
if [ $APLICAR -eq 1 ]; then
  mkdir -p "$H/raiz"; cp "$R/.gitignore" "$H/raiz/gitignore_antigo" 2>/dev/null
  cat > "$R/.gitignore" <<'EOF'
# --- 07/12: organiza_e_limpa_0712.sh ---
.vscode/
target/
**/target/
__pycache__/
*.pyc
# saídas de execução (os resultados que valem ficam em testes_ROAM_v1/)
output_received.bin
client_logs.jsonl
receiver_logs_*.jsonl
sys_hardware_metrics.jsonl
handler_trace.csv
cut_ctl_log.csv
roam_ctl_log.csv
roam_ctl_versions.jsonl
routing_table.json*
resnet/sys_test/conc_*/
resnet/sys_test/*.wasm
resnet/components/client/*.csv
resnet/components/client/*.log
# backups e pacotes
*_bkp_*
*.bkp_*
*.bak
*.tgz
*.tar.gz
# pesos (gerados pelo test_onnx/onnx_to_dfg.py)
resnet/bin_weights/
# arquivo de resultados antigos e logs brutos grandes: ficam no disco, fora do git
testes_ROAM_v1/_arquivo_pre_v1/**
!testes_ROAM_v1/_arquivo_pre_v1/README.md
testes_ROAM_v1/**/*.jsonl.gz
organiza_e_limpa_0712.log
EOF
fi

say ""; say "== F. posse dos arquivos"
say "  chown -R guimvmatos:guimvmatos $T"
if [ $APLICAR -eq 1 ]; then chown -R guimvmatos:guimvmatos "$T" "$R/.gitignore" 2>/dev/null; fi

echo ""
echo "RESUMO: $N_MV para mover, $N_GZ para comprimir, $N_RM para apagar ($(( BYTES_RM / 1048576 )) MB), $FALTAM caminhos que não existem"
[ $APLICAR -eq 0 ] && echo "Nada foi alterado. Para executar: sudo bash $0 --aplicar"
[ $APLICAR -eq 1 ] && echo "Feito. Registro em $LOG"
