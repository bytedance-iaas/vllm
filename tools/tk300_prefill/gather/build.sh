#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
R=${R:-}
CUDA=$R/usr/local/cuda-13.0
N=$R/usr/local/lib/python3.12/dist-packages/nvidia/cu13
CUDA_VISIBLE_DEVICES="" "$CUDA/bin/nvcc" -std=c++20 -O3 -gencode=arch=compute_120a,code=sm_120a --cudart static -Xcompiler=-fPIC --shared -Xptxas=-v -I"$CUDA/include" -I"$CUDA/include/cccl" -I"$N/include" -I"$N/include/cccl" gather.cu -o gather5120.so
