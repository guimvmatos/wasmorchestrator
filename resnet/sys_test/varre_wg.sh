#!/usr/bin/env bash
# 08/12: varre o wg_concorrentes de uma placa no perfis_gpu.json e mede o tempo
# real (sem medição detalhada) de R18F2, R50F2, VGGF e YOLOF para cada valor.
# Para cada valor: grava no perfil, sobe o sys (sem calibrar), espera o grupo,
# roda o client, derruba o sys. No fim devolve o perfil original.
# Uso (de dentro de resnet/sys_test, com o handler no ar em outro terminal):
#   bash varre_wg.sh 4318:10401 "28 64 96 128 192 256 512"
set -uo pipefail
KEY="${1:?chave da placa, ex. 4318:10401}"
VALS="${2:-28 64 96 128 192 256 512}"
S=$(pwd)
C=$S/../components/client
CSV=$C/prof_varre_0812.csv
[ -f perfis_gpu.json ] || { echo "sem perfis_gpu.json"; exit 1; }
cp perfis_gpu.json perfis_gpu_antes_varre.json
rm -f prof_on; touch log_off
base=1100000
for W in $VALS; do
  python3 - "$KEY" "$W" <<'P'
import json, sys
d = json.load(open("perfis_gpu.json"))
d[sys.argv[1]]["wg_concorrentes"] = int(sys.argv[2])
json.dump(d, open("perfis_gpu.json", "w"), indent=2)
P
  LOG=/tmp/sys_varre_$W.log
  SYS_SEM_CALIB=1 setsid ./target/release/sys > $LOG 2>&1 &
  PG=$!
  for i in $(seq 1 180); do grep -q "Listening on" $LOG && break; sleep 1; done
  grep -m1 "\[PERFIL\]" $LOG
  for spec in "10 r18f2 input_image2.bin" "11 r50f2 input_image2.bin" "9 vggf input_image2.bin" "12 yolof input_image.bin"; do
    set -- $spec
    (cd $C && ./target/release/client $((base + $1 * 1000)) $1 $3 --warmup 5 --reps 30 --csv $CSV --label $2-w$W | grep mediana | sed "s/^/  w=$W $2: /")
  done
  base=$((base + 20000))
  kill -INT -- -$PG 2>/dev/null; sleep 4; kill -KILL -- -$PG 2>/dev/null; sleep 1
done
cp perfis_gpu_antes_varre.json perfis_gpu.json
rm -f log_off
echo "=== varredura pronta; perfil original de volta. CSV: $CSV"
