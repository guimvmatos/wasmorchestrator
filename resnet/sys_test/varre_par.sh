#!/usr/bin/env bash
# 09/12: conv de CPU paralela pelo runtime (opção C). Para cada número de
# trabalhadores N: sobe o sys só na CPU com WASMORCH_PAR_CONV=1 e
# WASMORCH_PAR_N=N, roda R18F2, R50F2, VGGF e YOLOF (tempo real + corretude),
# derruba o sys. N=0 = sem paralelismo (conv dentro do grupo, como antes).
# Uso (de dentro de resnet/sys_test, com o handler no ar em outro terminal):
#   bash varre_par.sh "0 1 2 4 8"
set -uo pipefail
VALS="${1:-0 1 2 4 8}"
S=$(pwd)
C=$S/../components/client
CSV=$C/prof_cpu_par_0912.csv
rm -f prof_on; touch log_off
base=2100000
for N in $VALS; do
  LOG=/tmp/sys_par_$N.log
  if [ "$N" = "0" ]; then
    SYS_NO_GPU=1 setsid ./target/release/sys > $LOG 2>&1 &
  else
    SYS_NO_GPU=1 WASMORCH_PAR_CONV=1 WASMORCH_PAR_N=$N setsid ./target/release/sys > $LOG 2>&1 &
  fi
  PG=$!
  for i in $(seq 1 240); do grep -q "Listening on" $LOG && break; sleep 1; done
  grep -m2 "\[PAR\]\|PAR_CONV" $LOG
  for spec in "10 r18f2 input_image2.bin resnet18-v1-7 1e-3" "11 r50f2 input_image2.bin resnet50-v1-7 1e-3" "9 vggf input_image2.bin vgg16-bn-7 1e-3" "12 yolof input_image.bin yolo26n 1e-2"; do
    set -- $spec
    (cd $C && ./target/release/client $((base + $1 * 1000)) $1 $3 --warmup 1 --reps 5 --csv $CSV --label $2-par$N | grep mediana | sed "s/^/  N=$N $2: /" \
      && python3 check_correctness.py --onnx ../../test_onnx/$4.onnx --input $3 --output output_received.bin --tol $5 | tail -1 | sed "s/^/  N=$N $2: /")
  done
  grep -m3 "PAR\] trabalhador.*parou\|panic" $LOG
  base=$((base + 20000))
  kill -INT -- -$PG 2>/dev/null; sleep 4; kill -KILL -- -$PG 2>/dev/null; sleep 1
done
rm -f log_off
echo "=== varredura pronta. CSV: $CSV"
