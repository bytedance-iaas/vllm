# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP4 PCIe transport for SM120 Decode with FlashInfer IPC workspaces."""

from pathlib import Path
from typing import NamedTuple

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


class _Kernel(NamedTuple):
    filename: str
    entry: str
    numel: int
    int_args: int
    header: tuple[str, str]
    success: str


_REDUCE_HEADER = (
    "pcie_ipc_reduce_scatter.cuh",
    "9dabfa4988192a0726a129972aca839ffbe778ad3a6cf0c211238f7623d38976",
)
_GATHER_HEADER = (
    "pcie_ipc_all_gather.cuh",
    "8fc03a843f630d91851fe3e9ca5f55fc320117a163c47dc40d86d5d4106a1440",
)
_REDUCE = _Kernel(
    "tk300_reduce.cu",
    "run_rs",
    48 * 5120,
    4,
    _REDUCE_HEADER,
    "TP4 exact BF16 reduction enabled",
)
_VOCAB = _Kernel(
    "tk300_logits.cu",
    "run_logits",
    64 * 32768,
    7,
    _REDUCE_HEADER,
    "TP4 exact BF16 logit exchange ready",
)
_ENGRAM = _Kernel(
    "tk300_engram.cu",
    "run_window",
    64 * 32320,
    6,
    _GATHER_HEADER,
    "TP4 Engram exchange ready",
)


def _tp4_agree_transport(ws):
    return _agree(ws, _REDUCE)


def _tp4_agree_window(ws):
    return _agree(ws, _ENGRAM)


def _build(ws, kernel: _Kernel, source: bytes):
    import ctypes
    import hashlib
    import subprocess
    import tempfile

    import flashinfer

    props = torch.cuda.get_device_properties(ws.device)
    if not (
        (props.major, props.minor, props.multi_processor_count) == (12, 0, 110)
        and ws.world_size == 4
        and ws.dtype == torch.bfloat16
        and ws.max_numel == kernel.numel
        and ws.max_blocks == 64
        and len(ws._ipc_ptrs) == 4
        and all(ws._ipc_ptrs)
        and not torch.cuda.is_current_stream_capturing()
    ):
        return None
    inc = Path(flashinfer.__file__).parent / "data" / "include"
    for header, expected in (
        kernel.header,
        (
            "pcie_ipc_common.cuh",
            "87a2506340c59a5d3874a94a399296ec26b06073a042bc66834331399a372a5d",
        ),
    ):
        p = inc / "flashinfer" / "comm" / header
        if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            return None
    with tempfile.TemporaryDirectory(prefix="tk300-tp4-") as root:
        cu = Path(root) / "bf16.cu"
        so = Path(root) / "bf16.so"
        cu.write_bytes(source)
        subprocess.run(
            [
                "nvcc",
                "-std=c++17",
                "-O3",
                "--ftz=true",
                "-gencode=arch=compute_120a,code=sm_120a",
                "--shared",
                "-Xcompiler=-fPIC",
                "-Xcompiler=-fvisibility=hidden",
                "-Xcompiler=-fvisibility-inlines-hidden",
                "--cudart=shared",
                "-I" + str(inc),
                str(cu),
                "-o",
                str(so),
            ],
            check=True,
            timeout=100,
            capture_output=True,
        )
        lib = ctypes.CDLL(str(so))
        fn = getattr(lib, kernel.entry)
        fn.restype = ctypes.c_int
        fn.argtypes = (
            [ctypes.c_void_p] + [ctypes.c_int] * kernel.int_args + [ctypes.c_void_p] * 3
        )
        pointers = (ctypes.c_int64 * 4)(*ws._ipc_ptrs)
        return (fn, pointers, lib)


def _agree(ws, kernel: _Kernel):
    import hashlib

    import torch.distributed as dist

    # No rank may use a different wire layout. Only enable after every
    # member agrees on readiness and on the complete kernel definition.
    source = b""
    try:
        source = Path(__file__).with_name(kernel.filename).read_bytes()
        engine = _build(ws, kernel, source)
    except Exception as exc:
        logger.warning("TP4 %s build skipped (%s)", kernel.entry, type(exc).__name__)
        engine = None
    signature = hashlib.sha256(source).digest()
    local = torch.tensor(
        [int(engine is not None), *signature], dtype=torch.int32, device=ws.device
    )
    group = local.new_empty(ws.world_size * local.numel())
    dist.all_gather_into_tensor(group, local, group=ws.group)
    if engine is None or not torch.equal(
        group.view(ws.world_size, -1), local.expand(ws.world_size, -1)
    ):
        logger.warning("TP4 %s unavailable, keeping the standard path", kernel.entry)
        return None
    logger.info("%s", kernel.success)
    return engine


def _tp4_reduce_hidden(engine, ws, x):
    # Only called in the ordered capture path after ws.supports(x). All
    # peers have identical shapes. Reserve room for *every* group to escape.
    # This decision never depends on a local value or observed entropy.
    n = x.size(0) // 4
    if (
        engine is None
        or x.dtype != torch.bfloat16
        or x.size(1) != 5120
        or n < 16
        or n > 38
    ):
        return ws.reduce_scatter(x)
    fn, pointers, _lib = engine
    out = x.new_empty((n, x.size(1)))
    ws._check_stream("reduce_scatter")
    status = fn(
        pointers,
        ws.rank,
        ws.max_numel,
        ws.max_blocks,
        out.numel(),
        x.data_ptr(),
        out.data_ptr(),
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    if status != 0:
        # A local fallback after launch would violate the collective protocol.
        raise RuntimeError(f"TP4 BF16 reduce-scatter launch failed: {status}")
    return out


class _TP4VocabExchange:
    """Ordered, eager-only, variable-split TP4 logit exchange.

    The sharder supplies a single replicated list of split sizes. Every
    participant chooses the same protocol from that list, even a rank with
    no local logits. The independent workspace never overlaps an SP graph.
    """

    def __init__(self, group):
        from flashinfer.comm import PcieIpcReduceScatterWorkspace

        self.ws = PcieIpcReduceScatterWorkspace(group, 64 * 32768)
        self.engine = _agree(self.ws, _VOCAB)
        self.ordered = torch.cuda.Event()
        self.stream = None
        self.used = False

    def exchange(self, logits, meta):
        # All decisions here are invariant across the tensor-parallel group.
        # Leave captured sampling and custom vocabulary layouts untouched.
        if (
            self.engine is None
            or meta.tp_size != 4
            or logits.dtype != torch.bfloat16
            or logits.ndim != 2
            or logits.shape[1] != 32320
            or not logits.is_cuda
            or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        counts = tuple(meta.num_logits_per_rank)
        if (
            len(counts) != 4
            or min(counts) < 0
            or max(counts) > 64
            or sum(counts) != logits.shape[0]
            or not logits.shape[0]
        ):
            return None
        ws = self.ws
        n = counts[ws.rank]
        if n != meta.num_local_logits or logits.device != ws.device:
            raise RuntimeError("TP4 vocabulary ownership mismatch")
        x = logits.contiguous()
        if x.data_ptr() % 16:
            x = x.clone()
        y = x.new_empty((n, 4 * 32320))
        stream = torch.cuda.current_stream(x.device)
        if self.stream is not None and self.stream != stream:
            # A prior eager use can still be outstanding. Order its completion
            # on this stream before rebinding the double-buffered IPC slab.
            stream.wait_event(self.ordered)
            ws.rebind_stream()
        self.stream = stream
        ws._check_stream("tp4_vocab_exchange")
        fn, ptrs, _ = self.engine
        status = fn(
            ptrs,
            ws.rank,
            *counts,
            512,
            1,
            x.data_ptr(),
            y.data_ptr(),
            stream.cuda_stream,
        )
        if status:
            raise RuntimeError(f"TP4 logit exchange launch failed: {status}")
        self.ordered.record(stream)
        if not self.used:
            logger.info("TP4 exact BF16 logit exchange active")
            self.used = True
        return y

    def close(self):
        if self.stream is not None:
            self.ordered.synchronize()
        self.engine = None
        self.ws.destroy()


def _exchange_window(engine, ws, rows, heads, blocks, threads):
    ws._check_stream("all_gather")
    fn, pointers, _lib = engine
    out = rows.new_empty(((rows.size(0) + 3) // 4, heads, rows.size(2)))
    rc = fn(
        pointers,
        ws.rank,
        ws.max_numel,
        ws.max_blocks,
        rows.size(0),
        blocks,
        threads,
        rows.data_ptr(),
        out.data_ptr(),
        torch.cuda.current_stream(rows.device).cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"TP4 Engram exchange launch failed: {rc}")
    return out
