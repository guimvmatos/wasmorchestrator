#!/usr/bin/env bash
# 10/12: rodada dos 4 modelos (R18F2, R50F2, VGGF, YOLOF) numa máquina, com o
# código de 10/12 (GPU v2 + CPU paralela com pesos uma vez só).
# Sobe o sys sozinho, roda os 4 modelos (tempo real + corretude top-1), derruba o sys.
# Uso (de dentro de resnet/sys_test, com o handler no ar em outro terminal):
#   bash rodada_maquina.sh <rotulo> cpu            -> CPU, WASMORCH_PAR_CONV=1 (N pela calibração da máquina)
#   bash rodada_maquina.sh <rotulo> gpu [icd.json] -> GPU; o icd (VK_ICD_FILENAMES) escolhe a placa
# Variáveis: BASE (request id inicial, padrão 3000000), REPS (padrão 30), WARMUP (padrão 3).
set -uo pipefail
ROT="$1"; MODO="$2"; ICD="${3:-}"
REPS="${REPS:-30}"; WARMUP="${WARMUP:-3}"; base="${BASE:-3000000}"
S=$(pwd)
C=$S/../components/client
CSV=$C/maquinas_1012.csv
LOG=/tmp/sys_$ROT.log
if [ -n "$ICD" ] && [ ! -f "$ICD" ]; then echo "ICD $ICD não existe"; exit 1; fi
rm -f prof_on; touch log_off
if [ "$MODO" = "cpu" ]; then
  SYS_NO_GPU=1 WASMORCH_PAR_CONV=1 setsid ./target/release/sys > $LOG 2>&1 &
elif [ -n "$ICD" ]; then
  VK_ICD_FILENAMES=$ICD setsid ./target/release/sys > $LOG 2>&1 &
else
  setsid ./target/release/sys > $LOG 2>&1 &
fi
PG=$!
for i in $(seq 1 600); do grep -q "Listening on" $LOG && break; sleep 1; done
echo "=== $ROT ($MODO) $(hostname) $(date '+%F %T')"
grep -m1 "model name" /proc/cpuinfo
grep -m6 "\[CALIB\]\|\[PERFIL\]\|\[PAR\]\|PAR_CONV" $LOG
for spec in "10 r18f2 input_image2.bin resnet18-v1-7 1e-3" "11 r50f2 input_image2.bin resnet50-v1-7 1e-3" "9 vggf input_image2.bin vgg16-bn-7 1e-3" "12 yolof input_image.bin yolo26n 1e-2"; do
  set -- $spec
  (cd $C && ./target/release/client $((base + $1 * 1000)) $1 $3 --warmup $WARMUP --reps $REPS --csv $CSV --label $ROT-$2 | grep mediana | sed "s/^/  $ROT $2: /" \
    && python3 check_correctness.py --onnx ../../test_onnx/$4.onnx --input $3 --output output_received.bin --tol $5 | tail -1 | sed "s/^/  $ROT $2: /")
done
grep -m3 "panic\|PAR\] trabalhador.*parou" $LOG
kill -INT -- -$PG 2>/dev/null; sleep 4; kill -KILL -- -$PG 2>/dev/null; sleep 1
rm -f log_off
cp $LOG $C/sys_$ROT.log
echo "=== $ROT pronto. CSV: $CSV ; log do sys: $C/sys_$ROT.log"
