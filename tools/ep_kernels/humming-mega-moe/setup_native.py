# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build humming-mega-moe's private native0 extension."""

import os
import sys
from pathlib import Path

import torch
from setuptools import setup
from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension

os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
split_receive = "--split-receive" in sys.argv
if split_receive:
    sys.argv.remove("--split-receive")
source = Path(__file__).resolve().parent / "sources/native"
nccl = Path(
    os.environ.get(
        "EP_NCCL_ROOT_DIR",
        str(Path(torch.__file__).resolve().parent.parent / "nvidia/nccl"),
    )
)
cuda = Path(CUDA_HOME or "/usr/local/cuda")
component_headers = [f"-I{path}" for path in nccl.parent.glob("*/include")]
setup(
    name="vllm-humming-mega-moe-native0",
    version="0.0.1",
    ext_modules=[
        CUDAExtension(
            name="deep_ep_magic_C",
            sources=[
                str(source / "build-tools/bindings.cpp"),
                str(source / "csrc/kernels/magic/runtime.cu"),
            ],
            include_dirs=[
                str(source / "deep_ep/include"),
                str(source),
                str(nccl / "include"),
                str(cuda / "include/cccl"),
            ],
            library_dirs=[str(nccl / "lib")],
            extra_link_args=[
                f"-Wl,-rpath,{nccl / 'lib'}",
                "-l:libnccl.so.2",
            ],
            extra_compile_args={
                "cxx": ["-std=c++20", "-O2", *component_headers],
                "nvcc": [
                    "-std=c++20",
                    "-O3",
                    "-DEP_MAGIC_NATIVE_SIDECAR=0",
                    f"-DEP_MAGIC_SPLIT_RECEIVE={int(split_receive)}",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
