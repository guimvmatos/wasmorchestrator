#!/usr/bin/env bash
# corte_bloco.sh (14/12) — blocos de medição do corte (mesmos modelos e pontos em todas as máquinas).
# Rode de resnet/sys_test/, como root. Variáveis (com padrão):
#   PY=/root/venv_ort/bin/python3   python com onnxruntime (check_correctness e ort_corte)
#   REPS=200   WARM=10               repetições por caso (VGG usa REPS_VGG, padrão = REPS)
#   ALVO=127.0.0.1:8050              handler; A=127.0.0.1  B=127.0.0.2   (os dois sys / servidores ORT)
#
#   bash corte_bloco.sh roam   <tag>              ROAM: sem corte + cortes (2 sys no ar, handler no ar)
#   bash corte_bloco.sh ortj2  <tag>              ORT justo 2: idem com ort_server_corte.py (cabeça/cauda no ar)
#   bash corte_bloco.sh single <tag> <ep> [arg]   ORT sessão única × 2 sessões (ort_corte.py; ep = cpu|webgpu|cuda)
#                                                 arg extra vai para o ort_corte.py (ex.: "--threads 16" ou "--vendor 4318")
# Saídas: components/client/corte_<modo>_<tag>.csv  (single: sys_test/ort_corte_<tag>.csv)
set -u
SYS=$(pwd); C=$(cd ../components/client && pwd); O=$(cd ../test_onnx && pwd)
PY=${PY:-/root/venv_ort/bin/python3}; REPS=${REPS:-200}; WARM=${WARM:-10}; REPS_VGG=${REPS_VGG:-$REPS}
ALVO=${ALVO:-127.0.0.1:8050}; A=${A:-127.0.0.1}; B=${B:-127.0.0.2}
MODO=${1:?modo}; TAG=${2:?tag}
MODELOS="10:r18:resnet18-v1-7.onnx:input_image2.bin:1e-3:8 15 22 31
11:r50:resnet50-v1-7.onnx:input_image2.bin:1e-3:20 37 53 72
9:vgg:vgg16-bn-7.onnx:input_image2.bin:1e-3:7 14 21 27
14:yolo:yolo26n.onnx:input_image.bin:1e-2:7 15"
case $MODO in roam) BASE=5000000 ;; ortj2) BASE=6000000 ;; single) BASE=0 ;; *) echo "modo?"; exit 1 ;; esac

if [ "$MODO" = single ]; then
  EP=${3:?ep}; EXTRA=${4:-}
  while IFS=: read -r m nome onnx img tol cortes; do
    echo "== ORT single $nome ($EP) cortes $cortes"
    $PY ort_corte.py --ep $EP $EXTRA --model $m --onnx $O/$onnx --cut "$(echo $cortes | tr ' ' ,)" --input $C/$img \
      --reps $REPS --warmup $WARM --csv ort_corte_$TAG.csv 2>&1 | grep -E "^\[CORTE\] (depois|tensor)|^\[ORT\] (WebGPU|sessão|com corte|impacto)"
  done <<< "$MODELOS"
  exit 0
fi

S="--sys $A:9999,$B:9999"
while IFS=: read -r m nome onnx img tol cortes; do
  reps=$REPS; [ $nome = vgg ] && reps=$REPS_VGG
  for k in none $cortes; do
    if [ $MODO = roam ]; then
      if [ $k = none ]; then python3 cut_ctl.py apply $m none $S > /dev/null; else python3 cut_ctl.py apply $m $k $A:18080 $B:18080 $S > /dev/null; fi
    else
      if [ $k = none ]; then echo '{}' > ort_corte_ativo.json; else echo "{\"$m\": $k}" > ort_corte_ativo.json; fi
    fi
    id=$k; [ $k = none ] && id=0
    sleep 1; echo "== $MODO $nome corte $k"
    (cd $C && timeout 600 ./target/release/client $((BASE+m*10000+id*100)) $m $img $ALVO --warmup $WARM --reps $reps \
        --csv corte_${MODO}_$TAG.csv --label $MODO-c$id-$nome | grep mediana && \
     $PY check_correctness.py --onnx $O/$onnx --input $img --output output_received.bin --tol $tol | tail -1)
  done
  if [ $MODO = roam ]; then python3 cut_ctl.py apply $m none $S > /dev/null; else echo '{}' > ort_corte_ativo.json; fi
done <<< "$MODELOS"
