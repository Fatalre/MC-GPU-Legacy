#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

NVCC="${NVCC:-nvcc}"
HOST="${CUDAHOSTCXX:-/usr/bin/g++-13}"

mkdir -p bin

"$NVCC" \
    -ccbin "$HOST" \
    -std=c++17 \
    -O3 \
    -arch=sm_52 \
    --fmad=false \
    cuda/mc_cuda9.cu \
    -o bin/mc_cuda9

for mode in strict fma; do

    if [[ "$mode" == "strict" ]]; then
        FMA=false
    else
        FMA=true
    fi

    "$NVCC" \
        -ccbin "$HOST" \
        -std=c++17 \
        -O3 \
        -ptx \
        -arch=compute_52 \
        --fmad="$FMA" \
        cuda/mc_cuda9_ptx.cu \
        -o "bin/mc_cuda9_${mode}.ptx"

done

echo "MC-GPU Legacy CUDA build completed."

