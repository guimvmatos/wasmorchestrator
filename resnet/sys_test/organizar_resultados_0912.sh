#!/bin/bash
# organizar_resultados_0912.sh — move as medições para resnet/resultados/<dia>/<rodada>/
# (com README em cada dia), apaga backups e patches já aplicados (item 3 aprovado
# pelo usuário em 09/12) e completa o .gitignore. Rodar como root, sys/handler PARADOS.
set -u
R=/home/guimvmatos/Documents/wasmorchestrator/resnet
S=$R/sys_test; C=$R/components/client; B=$R/components/receiver/dynamic_builder_gpu; D=$R/resultados
mv_if() { for f in "${@:1:$#-1}"; do [ -e "$f" ] && mv "$f" "${@: -1}/"; done; }
mkdir -p $D/0712 $D/0812/r1_conv_v1 $D/0812/r2_conv_v2 $D/0812/r4_perfil_alu $D/0812/varredura $D/0812/cpu \
         $D/0912/r0_perfil_v3 $D/0912/r7_runtime_poll $D/0912/r8_custo_por_passo $D/0912/r9_bloco128 $D/0912/r10_bloco128_so_comum $D/0912/r11_runtime_poll_certo

# ---- 07/12
mv_if $S/prof_0712 $S/prof_0712.txt $S/prof_0712_inline $S/prof_0712_inline.txt $S/prof_gpu_0712 $S/prof_gpu_0712.txt \
      $C/prof_0712.csv $C/prof_gpu_0712.csv $D/0712
[ -d $S/prof_antigos_0712 ] && mv $S/prof_antigos_0712 $D/0712/sys_antes_de_0712
# ---- 08/12
mv_if $S/prof_gpu_0812 $C/prof_gpu_0812.csv $D/0812/r1_conv_v1
mv_if $S/prof_r1_0812 $S/prof_r3_0812 $D/0812
mv_if $S/prof_gpu_0812b $S/prof_gpu_0812b.txt $C/prof_gpu_0812b.csv $D/0812/r2_conv_v2
mv_if $S/prof_gpu_0812d $S/prof_gpu_0812d.txt $C/prof_gpu_0812d.csv $D/0812/r4_perfil_alu
mv_if $C/prof_varre_0812.csv $D/0812/varredura
mv_if $C/prof_cpu_0812.csv $D/0812/cpu
[ -d $S/prof_antigos_0812 ] && mv $S/prof_antigos_0812 $D/0812/sys_anteriores
[ -d $S/prof_antigos_0812e ] && mv $S/prof_antigos_0812e $D/0812/sys_rodadas_0812
# ---- 09/12 (prof_antigos_X guarda os dados do sys da rodada ANTERIOR a X)
mv_if $S/prof_gpu_0812e $S/prof_gpu_0812e.txt $C/prof_gpu_0812e.csv $D/0912/r0_perfil_v3
[ -d $S/prof_antigos_0912 ] && mv $S/prof_antigos_0912 $D/0912/r0_perfil_v3/sys
mv_if $S/prof_gpu_0912 $S/prof_gpu_0912.txt $C/prof_gpu_0912.csv $D/0912/r7_runtime_poll
[ -d $S/prof_antigos_0912b ] && mv $S/prof_antigos_0912b $D/0912/r7_runtime_poll/sys
mv_if $S/prof_gpu_0912b $S/prof_gpu_0912b.txt $C/prof_gpu_0912b.csv $D/0912/r8_custo_por_passo
[ -d $S/prof_antigos_0912c ] && mv $S/prof_antigos_0912c $D/0912/r8_custo_por_passo/sys
mv_if $S/prof_gpu_0912c $S/prof_gpu_0912c.txt $C/prof_gpu_0912c.csv $D/0912/r9_bloco128
[ -d $S/prof_antigos_0912d ] && mv $S/prof_antigos_0912d $D/0912/r9_bloco128/sys
mkdir -p $D/0912/r10_bloco128_so_comum/sys
mv_if $C/prof_gpu_0912d.csv $D/0912/r10_bloco128_so_comum
mv_if $C/prof_gpu_0912e.csv $D/0912/r11_runtime_poll_certo
mv_if $S/prof_handler.csv $S/prof_relay.csv $S/prof_req_*.csv $S/prof_step_*.csv $D/0912/r10_bloco128_so_comum/sys

# ---- item 3: backups e patches já aplicados (aprovado pelo usuário)
rm -f $S/calib_gpu_bkp_0912.py $S/Cargo_bkp_0812.toml $S/fase3_table_bkp_0812.py $S/prof_breakdown_bkp_0812.py \
      $S/perfis_gpu_antes_varre.json $C/Cargo_bkp_0812.toml \
      $B/build_custom_bkp_0712.py $B/build_custom_bkp_0812.py $B/build_custom_bkp_0812b.py $B/build_custom_bkp_0912.py \
      $B/build_custom_v2_0812.py $B/patch_fusion_0812.py $B/patch_profile_0812.py $B/patch_wire_0812.py

# ---- .gitignore (gerados a cada execução; os resultados organizados VÃO para o git)
G=/home/guimvmatos/Documents/wasmorchestrator/.gitignore
for l in 'resnet/sys_test/kernel_*.wasm' 'resnet/sys_test/prof_*.csv' 'resnet/sys_test/prof_on' 'resnet/sys_test/log_off' \
         'resnet/sys_test/routing_table.json.anterior' 'resnet/components/client/output_received.bin'; do
  grep -qxF "$l" $G || echo "$l" >> $G
done
echo "=== pronto"; ls $D/*
