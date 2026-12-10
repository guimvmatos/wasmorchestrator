#!/bin/bash
# organizar_cpu_1012.sh — move as medições de CPU de 09–10/12 para
# resnet/resultados/0912/cpu_*/ (as pastas e PDFs já existem). Sys e handler PARADOS.
set -u
R=/home/guimvmatos/Documents/wasmorchestrator/resnet
S=$R/sys_test; C=$R/components/client; D=$R/resultados/0912
mv_if() { for f in "${@:1:$#-1}"; do [ -e "$f" ] && mv "$f" "${@: -1}/"; done; }
mkdir -p $D/cpu_gemm_matmul $D/cpu_paralela/sys
mv_if $C/prof_cpu_0912c.csv $S/prof_cpu_0912c.txt $S/prof_cpu_0912c $D/cpu_gemm_matmul
mv_if $C/prof_cpu_par_0912_v1.csv $C/prof_cpu_par_perfil_1012.csv $D/cpu_paralela
[ -f $C/prof_cpu_par_0912.csv ] && mv $C/prof_cpu_par_0912.csv $D/cpu_paralela/prof_cpu_par_1012_v4.csv
mv_if $S/prof_handler.csv $S/prof_relay.csv $S/prof_req_*.csv $S/prof_step_*.csv $D/cpu_paralela/sys
rm -f $C/prof_gpu_0912e.csv 2>/dev/null
echo "=== pronto"; ls $D/cpu_*
