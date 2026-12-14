#!/usr/bin/env bash
# prepara_sys2.sh (14/12) — cria resnet/sys_test2 (2º sys na mesma máquina, IP 127.0.0.2) a partir de sys_test.
# sys_test2 não vai para o git. Rode de resnet/sys_test/, como root. O 2º sys usa o binário de sys_test:
#   cd ../sys_test2 && ../sys_test/target/release/sys 2 127.0.0.2 [--no-gpu]
set -e
mkdir -p ../sys_test2
cp -f *.py *.json *.tsv ../sys_test2/ 2>/dev/null || true
rm -f ../sys_test2/routing_table.json.anterior ../sys_test2/prof_on ../sys_test2/prof_lite ../sys_test2/outbox_off
cd ../sys_test2
python3 fase3_table.py init 2 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27
ls ../sys_test2 | head -50
