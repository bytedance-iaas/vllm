# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 dual-cache sparse MLA with partitioned CTA work above one wave."""

import torch

# FlashInfer SM120. Leave queries 0..109 intact, and distribute the remaining
# queries over a second wave of CTAs. All partition outputs use separate
# scratch (including the LSEs), never the caller's output tail.
_SM120_TILE_KERNEL = None
_SM120_TILE_INIT = False
_SM120_TILE_SEEN = False


def _sm120_one(s, a, b, n=1):
    if s.count(a) != n:
        raise ValueError("Unsupported FlashInfer SM120 header")
    return s.replace(a, b)


# This variant changes neither the 64-entry math tile nor the storage ABI.
def _sm120_split_header(d):
    k = d / "kernels/fp8_prefill/prefill_mg.cuh"
    s = _sm120_one(
        k.read_text(),
        "  const int s_i = blockIdx.x / REPLICATE_H;",
        """  static_assert(MT == ModelType::DSV4 && NUM_HEADS == 16 && DUAL_CACHE &&
                MG_N_HG_T == 1 && !ASSUME_FULL_TILES && BI == 64);
  constexpr int sm_count = 110;
  const int id = blockIdx.x;
  const bool split = (int)gridDim.x > num_tokens && id >= sm_count;
  int parts = 1, piece = 0, s_i = id, write_row = id;
  if (split) {
    parts = ((int)gridDim.x-sm_count) / (num_tokens-sm_count);
    int extra = id-sm_count;
    s_i = sm_count + extra / parts;
    piece = extra % parts;
    write_row = id;
  }""",
    )
    s = _sm120_one(
        s,
        "  const int main_ni = ASSUME_FULL_TILES ? NI : actual_ni;",
        "  int main_ni = ASSUME_FULL_TILES ? NI : actual_ni;",
    )
    s = _sm120_one(
        s,
        "  const int loop_bound = DUAL_CACHE ? ni_total : actual_ni;",
        """  int main_start = 0, extra_start = 0;
  if (split) {
    // Divide actual KV tiles, including mixed-length and empty rows.
    int lo = ni_total * piece / parts;
    int hi = ni_total * (piece + 1) / parts;
    main_start = min(lo,main_ni) * BI;
    extra_start = min(max(0,lo - main_ni) * BI,topk_extra_declared);
    int main_upper = min(hi,main_ni) * BI;
    int extra_upper = max(0,hi - main_ni) * BI;
    topk_len = max(0,min(topk_len,main_upper) - main_start);
    topk_len_extra = max(0,min(topk_len_extra,extra_upper) - extra_start);
    main_ni = (main_upper-main_start)/BI;
    ni_total = hi - lo;
  }
  const int loop_bound = ni_total;""",
    )
    s = _sm120_one(
        s,
        "indices + (size_t)s_i * cold.topk;",
        "indices + (size_t)s_i * cold.topk + main_start;",
        2,
    )
    s = _sm120_one(
        s,
        "indices_extra + (size_t)s_i * topk_extra_declared;",
        "indices_extra + (size_t)s_i * topk_extra_declared + extra_start;",
        2,
    )
    s = _sm120_one(
        s,
        "if (cold.attn_sink != nullptr) {",
        "if (cold.attn_sink != nullptr && piece==0) {",
        2,
    )
    s = _sm120_one(
        s,
        "out_base = (size_t)s_i * token_stride",
        """out_base = (size_t)(split ? id-110 : id) * token_stride""",
    )
    s = _sm120_one(
        s,
        "lse_idx = (size_t)s_i * cold.out_lse_stride_elems",
        "lse_idx = (size_t)write_row * cold.out_lse_stride_elems",
    )
    s = _sm120_one(
        s,
        "constexpr int BF16_PER_STORE = 8;",
        """bf16* row_buffer = split ? reinterpret_cast<bf16*>(out_lse+220*16) : output;
        constexpr int BF16_PER_STORE = 8;""",
    )
    s = _sm120_one(s, "&output[out_base + h", "&row_buffer[out_base + h")
    k.write_text(s)


def _sm120_prepare_tiles():
    global _SM120_TILE_KERNEL, _SM120_TILE_INIT
    if _SM120_TILE_INIT:
        return
    _SM120_TILE_INIT = True
    import ctypes
    import fcntl
    import hashlib
    import os
    import shutil
    import stat
    import subprocess
    import tempfile
    from pathlib import Path

    from vllm.logger import init_logger

    try:
        if (
            torch.cuda.get_device_capability() != (12, 0)
            or torch.cuda.get_device_properties(
                torch.accelerator.current_device_index()
            ).multi_processor_count
            != 110
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        import flashinfer

        data = Path(flashinfer.__file__).parent / "data"
        include = data / "include"
        prefix = Path("flashinfer/attention/sparse_mla_sm120")
        upstream = include / prefix
        header = upstream / "kernels/fp8_prefill/prefill_mg.cuh"
        if (
            hashlib.sha256(header.read_bytes()).hexdigest()
            != "ed1d65fc8f1be7b22503709784d6f87eb691340f1a9392071a31ce488fabe771"
        ):
            return
        # One build per user and host, keyed by the complete source, the installed
        # sparse kernel headers, the toolkit and PyTorch's CUDA runtime version.
        source = Path(__file__).with_suffix(".cu").read_bytes()
        digest = hashlib.sha256(Path(__file__).read_bytes())
        digest.update(source)
        for file in sorted(upstream.rglob("*.cuh")):
            digest.update(str(file.relative_to(upstream)).encode())
            digest.update(file.read_bytes())
        digest.update(subprocess.check_output(["nvcc", "--version"], timeout=15))
        digest.update(str(torch.version.cuda).encode())
        cache = Path(tempfile.gettempdir()) / (
            f"mla-sm120-{os.geteuid()}-{digest.hexdigest()}"
        )
        cache.mkdir(mode=0o700, exist_ok=True)
        st = cache.lstat()
        if (
            not stat.S_ISDIR(st.st_mode)
            or st.st_uid != os.geteuid()
            or st.st_mode & 0o077
        ):
            return
        so = cache / "tiles.so"
        with (cache / "build.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if not so.is_file():
                with tempfile.TemporaryDirectory(dir=cache) as directory:
                    tmp = Path(directory)
                    shutil.copytree(upstream, tmp / prefix)
                    _sm120_split_header(tmp / prefix)
                    cu = tmp / "tiles.cu"
                    cu.write_bytes(source)
                    command = [
                        "nvcc",
                        "-std=c++17",
                        "-O3",
                        "--use_fast_math",
                        "--expt-relaxed-constexpr",
                        "-gencode=arch=compute_120a,code=sm_120a",
                        "--shared",
                        "-Xcompiler=-fPIC",
                        "-Xcompiler=-fvisibility=hidden",
                        "-Xcompiler=-fvisibility-inlines-hidden",
                        "--cudart=shared",
                        "-I" + str(tmp),
                        "-I" + str(data / "cccl/libcudacxx/include"),
                        "-I" + str(include),
                        "-I" + str(data / "csrc/sparse_mla_sm120"),
                        str(cu),
                        "-o",
                        str(tmp / "tiles.so"),
                    ]
                    subprocess.run(
                        command, capture_output=True, timeout=100, check=True
                    )
                    os.replace(tmp / "tiles.so", so)
        kernel = ctypes.CDLL(str(so)).mla
        kernel.argtypes = (
            [ctypes.c_int] * 6
            + [ctypes.c_size_t] * 2
            + [ctypes.c_float]
            + [ctypes.c_void_p] * 12
        )
        kernel.restype = ctypes.c_int
        metadata = (ctypes.c_int * 6)()
        result = kernel(
            0, 0, 128, 128, 128, 512, 0, 0, 0.0, *([None] * 11), ctypes.byref(metadata)
        )
        if result != 0 or metadata[1] != 1 or tuple(metadata[4:]) != (384, 64):
            raise RuntimeError("Unexpected SM120 sparse kernel launch parameters")
        _SM120_TILE_KERNEL = (
            kernel,
            torch.accelerator.current_device_index(),
            tuple(metadata),
        )
    except (
        OSError,
        subprocess.SubprocessError,
        RuntimeError,
        ImportError,
        ValueError,
    ) as exc:
        init_logger(__name__).warning(
            "Retaining FlashInfer sparse MLA (%s)", type(exc).__name__
        )


def _sm120_try_tiles(q, main, idx, extra, ids, sink, lens, lengths, y, scale):
    global _SM120_TILE_SEEN
    if (
        _SM120_TILE_KERNEL is None
        or extra is None
        or ids is None
        or sink is None
        or lengths is None
        or not q.is_cuda
        or not 111 <= q.shape[0] <= 165
        or torch.compiler.is_compiling()
        or not torch.cuda.is_current_stream_capturing()
    ):
        return False
    kernel, device, _ = _SM120_TILE_KERNEL
    n = q.size(0)
    if (
        q.device.index != device
        or torch.accelerator.current_device_index() != device
        or q.dtype != torch.bfloat16
        or q.shape != (n, 16, 512)
        or y.dtype != q.dtype
        or y.shape != q.shape
        or y.data_ptr() == q.data_ptr()
        or not isinstance(scale, float)
        or sink.dtype != torch.float32
        or sink.numel() != 16
        or any(
            t.device != q.device
            or not t.is_contiguous()
            or t.data_ptr() % (4 if t.dtype == torch.int32 else 16)
            for t in (q, y, idx, ids, lens, lengths, sink)
        )
    ):
        return False
    for k in (main, extra):
        if (
            k.dtype != torch.uint8
            or k.device != q.device
            or k.ndim != 4
            or k.shape[2:] != (1, 584)
            or k.size(0) < 1
            or k.size(1) not in (2, 4, 8, 16, 32, 64, 128)
            or k.stride(1) != 584
            or k.stride(3) != 1
            or k.stride(0) < k.size(1) * 584
            or k.stride(0) % 16
            or k.data_ptr() % 16
        ):
            return False
    for i, row_lens in ((idx, lens), (ids, lengths)):
        if (
            i.dtype != torch.int32
            or i.ndim != 3
            or i.shape[:2] != (n, 1)
            or not 64 <= i.size(2) <= 1024
            or i.size(2) % 64
            or row_lens.dtype != torch.int32
            or row_lens.numel() != n
        ):
            return False
    # 220 LSE rows, followed by up to 110 rows of BF16 partition results.
    scratch = torch.empty(
        220 * 16 + 110 * 16 * 256, dtype=torch.float32, device=q.device
    )
    status = kernel(
        0,
        n,
        main.size(1),
        extra.size(1),
        idx.size(2),
        ids.size(2),
        main.stride(0),
        extra.stride(0),
        scale,
        *(
            t.data_ptr()
            for t in (q, main, idx, extra, ids, sink, lens, lengths, y, scratch)
        ),
        torch.cuda.current_stream(q.device).cuda_stream,
        None,
    )
    if status:
        raise RuntimeError(f"SM120 sparse tiled CTA launch failed ({status})")
    if not _SM120_TILE_SEEN:
        from vllm.logger import init_logger

        init_logger(__name__).info("SM120 H16 dual-cache CTA partition active")
        _SM120_TILE_SEEN = True
    return True
