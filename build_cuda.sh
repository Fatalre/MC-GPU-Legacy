#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

NVCC="${NVCC:-nvcc}"
HOST="${CUDAHOSTCXX:-/usr/bin/g++-13}"

mkdir -p bin

echo "========== BUILD ENVIRONMENT =========="

"$NVCC" --version
"$HOST" --version

echo "========== NATIVE CUDA =========="

"$NVCC" \
    -ccbin "$HOST" \
    -std=c++17 \
    -O3 \
    -arch=sm_52 \
    --fmad=false \
    cuda/mc_cuda9.cu \
    -o bin/mc_cuda9

build_ptx() {

    local source="$1"
    local target="$2"
    local fma="$3"

    echo "Building $target"

    "$NVCC" \
        -ccbin "$HOST" \
        -std=c++17 \
        -O3 \
        -ptx \
        -arch=compute_52 \
        --fmad="$fma" \
        --prec-div=true \
        --prec-sqrt=true \
        --ftz=false \
        "$source" \
        -o "$target"
}

for mode in strict fma; do

    if [[ "$mode" == "strict" ]]; then
        FMA=false
    else
        FMA=true
    fi

    build_ptx \
        cuda/mc_cuda9_ptx.cu \
        "bin/mc_cuda9_${mode}.ptx" \
        "$FMA"

    build_ptx \
        cuda/greenhouse9_ptx.cu \
        "bin/greenhouse9_${mode}.ptx" \
        "$FMA"

    build_ptx \
        cuda/greenhouse9_qoi.cu \
        "bin/greenhouse9_qoi_${mode}.ptx" \
        "$FMA"

done

echo "========== BUILD ARTIFACTS =========="

ls -lh bin/mc_cuda9 bin/*.ptx

echo "MC-GPU Legacy CUDA build completed."
