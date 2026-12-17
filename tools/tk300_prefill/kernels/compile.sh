#!/bin/bash
set -euo pipefail
dest=$(realpath -m "${1:-$PWD}")
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export CUDA_VISIBLE_DEVICES="" TMPDIR="$work"
R=${R:-/}
S=$R/usr/local/lib/python3.12/dist-packages
cuda=$R/usr/local/cuda-13.0
dg=$S/vllm/third_party/deep_gemm/include
mkdir -p "$dest"
cp "$dg/deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh" "$work/grouped.cuh"
patch -s -d "$work" -p1 --fuzz=0 < ../patches/grouped.patch
flags=(-std=c++20 -O3 --shared --cudart static "-Xcompiler=-fPIC,-fvisibility=hidden,-fno-gnu-unique"
       -Xptxas=-v -I"$work" -I"$dg" -I"$cuda/include" -I"$cuda/include/cccl"
       -I"$S/nvidia/cu13/include" -I"$S/nvidia/cu13/include/cccl")
"$cuda/bin/nvcc" "${flags[@]}" -gencode=arch=compute_120f,code=sm_120f \
    --compiler-options=-fconcepts --expt-relaxed-constexpr --expt-extended-lambda \
    --diag-suppress=39,161,174,177,186,940 --ptxas-options=--register-usage-level=10 \
    --compiler-options=-Wno-deprecated-declarations,-Wno-abi experts.cu -lcuda -o "$dest/experts.so"
"$cuda/bin/nvcc" "${flags[@]}" -gencode=arch=compute_120f,code=sm_120f \
    --compiler-options=-fconcepts --expt-relaxed-constexpr --expt-extended-lambda \
    --diag-suppress=39,161,174,177,186,940 --ptxas-options=--register-usage-level=10 \
    --compiler-options=-Wno-deprecated-declarations,-Wno-abi index.cu -lcuda -o "$dest/index.so"
for kernel in route post rotate pack qtail; do
    "$cuda/bin/nvcc" "${flags[@]}" -gencode=arch=compute_120a,code=sm_120a \
        "$kernel.cu" -o "$dest/$kernel.so"
done
g++ -std=c++17 -fPIC -shared -O3 -Wall -Wextra -I"$S/nvidia/cu13/include" \
    -I"$cuda/include" -I"$cuda/include/cccl" woa_lt.cpp -L"$S/nvidia/cu13/lib" \
    -l:libcublasLt.so.13 -o "$dest/woa_lt.so"
# Use unmodified pinned headers for the independent specialized launcher.
fi=${FLASHINFER_INCLUDE:-$S/flashinfer/data/include}
prefill=$fi/flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill
cp "$prefill/prefill_mg.cuh" "$work/variant.cuh"
patch -s -d "$work" -p1 --fuzz=0 < ../patches/mla.patch
"$cuda/bin/nvcc" "${flags[@]}" -gencode=arch=compute_120a,code=sm_120a \
    --use_fast_math -I"$fi" -I"$prefill" -I"$S/flashinfer/data/cutlass/include" \
    mla.cu -o "$dest/mla.so"
