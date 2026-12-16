#!/bin/bash
set -euo pipefail

src=$(realpath "${1:?Usage: compile.sh DEEPEP_SOURCE [OUTPUT_DIR]}")
dest=$(realpath -m "${2:-$PWD}")
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work" CUDA_VISIBLE_DEVICES=""
mkdir -p "$work/deep_ep" "$work/includes/x86_64-linux-gnu/python3.12"
cp -R "$src/csrc" "$work/deep_ep/"
patch -s -d "$work/deep_ep" -p1 --fuzz=0 < "$here/../patches/deepep.patch"

R=${R:-/}
S=$R/usr/local/lib/python3.12/dist-packages
cuda=$R/usr/local/cuda-13.0
torch=$S/torch
nccl=$S/nvidia/nccl
cp "$R/usr/include/x86_64-linux-gnu/python3.12/pyconfig.h" "$work/includes/x86_64-linux-gnu/python3.12/"
inc=(-I"$work/deep_ep" -I"$src/deep_ep/include" -I"$torch/include"
     -I"$torch/include/torch/csrc/api/include" -I"$nccl/include"
     -I"$cuda/include" -I"$cuda/include/cccl"
     -I"$S/nvidia/cu13/include" -I"$S/nvidia/cu13/include/cccl")

g++ -std=c++20 -O1 -fPIC -fvisibility=hidden -I"$R/usr/include/python3.12" \
    -I"$work/includes" "${inc[@]}" -c "$here/binding.cpp" -o "$work/binding.o"
"$cuda/bin/nvcc" -std=c++20 -gencode=arch=compute_120a,code=sm_120a -O3 \
    -Xcompiler=-fPIC "${inc[@]}" -c "$work/deep_ep/csrc/kernels/magic/runtime.cu" \
    -o "$work/runtime.o"
name=deep_ep_magic_lsa_C.cpython-312-x86_64-linux-gnu.so
g++ -shared "$work/binding.o" "$work/runtime.o" -L"$torch/lib" -L"$nccl/lib" \
    -L"$S/nvidia/cu13/lib" -ltorch_python -ltorch -ltorch_cpu -ltorch_cuda \
    -lc10 -lc10_cuda -l:libnccl.so.2 -l:libcudart.so.13 -o "$work/$name"
mkdir -p "$dest"
install -m 755 "$work/$name" "$dest/$name"
