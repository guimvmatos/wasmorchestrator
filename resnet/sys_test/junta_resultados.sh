#!/usr/bin/env bash
# junta_resultados.sh (14/12) — empacota os CSVs do bloco de corte desta máquina em /tmp/corte_<tag>.tgz
# Rode de resnet/sys_test/:  bash junta_resultados.sh <tag>
set -e
T=${1:?tag}; R=$(cd .. && pwd)
cd $R
tar czf /tmp/corte_$T.tgz $(ls components/client/corte_*_$T.csv sys_test/ort_corte_$T.csv sys_test/ort_j2_*_$T.csv ort_server/ort_j2_*_$T.csv sys_test/perfis_cpu.tsv 2>/dev/null)
ls -la /tmp/corte_$T.tgz; tar tzf /tmp/corte_$T.tgz
