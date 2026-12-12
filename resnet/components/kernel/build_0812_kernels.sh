#!/usr/bin/env bash
# 08/12: compila os 9 kernels GPU (todos usam gpu_common/ e o perfil da placa)
# e os 2 kernels de CPU novos do dia (convbnsilu 25, addrelu 26).
# Mesma receita do rebuild_kernels_model_id.sh. Rodar a partir de resnet/components/kernel/.
set -uo pipefail
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env"
export PATH="$HOME/.cargo/bin:$PATH"
export WASI_SDK="${WASI_SDK:-/opt/wasi-sdk}"
FAILED=()
for name in convbnsilu addrelu convbnsiluadd; do
  echo "--- $name (CPU) ---"
  (
    set -e
    cd "$name"
    wit-bindgen c --world "${name}world" "${name}.wit"
    rm -f "${name}world_component.wasm"
    "$WASI_SDK/bin/clang" --target=wasm32-wasip2 \
      --sysroot="$WASI_SDK/share/wasi-sysroot" \
      -I"$WASI_SDK/share/wasi-sysroot/include/wasm32-wasip2" \
      -O3 -msimd128 \
      "${name}.c" "${name}world.c" "${name}world_component_type.o" \
      -o "${name}world_component.wasm" -mexec-model=reactor
    ls -l "${name}world_component.wasm"
  )
  if [ $? -ne 0 ]; then FAILED+=("$name"); fi
done
for name in conv_gpu convbn_gpu convbnrelu_gpu convbnsilu_gpu convbnsiluadd_gpu bn_gpu maxpool_gpu gap_gpu gemm_gpu ops_gpu; do
  echo "--- $name (GPU) ---"
  (
    set -e
    cd "$name"
    if [ ! -d wit/deps ]; then wkg wit fetch; fi
    rm -f "target/wasm32-wasip2/release/${name}.wasm"
    CC="" cargo build --target=wasm32-wasip2 --release 2>&1 | grep -E "^(error|warning: unused)|-->|Finished" | head -20
    ls -l "target/wasm32-wasip2/release/${name}.wasm"
  )
  if [ $? -ne 0 ]; then FAILED+=("$name"); fi
done
if [ ${#FAILED[@]} -eq 0 ]; then
  echo "=== 13 kernels compilados com sucesso (3 CPU + 10 GPU; 11/12: + convbnsiluadd) ==="
else
  echo "=== Falharam: ${FAILED[*]} ==="; exit 1
fi
