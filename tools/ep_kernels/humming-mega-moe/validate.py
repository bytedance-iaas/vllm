# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare DEP32 humming-mega-moe calls against an independently frozen bundle."""

import argparse
import ctypes
import gzip
import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected", type=Path)
    parser.add_argument(
        "--bf16-reference",
        action="store_true",
        help="Return the retained loop-v2 kernel's pre-INT8 diagnostic over BF16.",
    )
    args = parser.parse_args()

    import deep_ep
    import torch
    import torch.distributed as dist

    torch.accelerator.set_device_index(int(os.environ["LOCAL_RANK"]))
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    rank = dist.get_rank()
    if dist.get_world_size() != 32:
        raise ValueError("Launch 16 ranks on each of two hosts")
    spec = importlib.util.spec_from_file_location(
        "humming_mega_moe_validation_adapter", args.adapter
    )
    adapter = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = adapter
    spec.loader.exec_module(adapter)

    class UniqueId(ctypes.Structure):
        _fields_ = [("value", ctypes.c_char * 128)]

    nccl_root = Path(__import__("nvidia.nccl", fromlist=["nccl"]).__path__[0])
    nccl = ctypes.CDLL(str(nccl_root / "lib/libnccl.so.2"))
    nccl.ncclGetUniqueId.argtypes = [ctypes.POINTER(UniqueId)]
    nccl.ncclCommInitRank.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        UniqueId,
        ctypes.c_int,
    ]
    nccl.ncclCommDestroy.argtypes = [ctypes.c_void_p]
    unique = UniqueId()
    if rank == 0:
        assert nccl.ncclGetUniqueId(ctypes.byref(unique)) == 0
    objects = [bytes(unique) if rank == 0 else None]
    dist.broadcast_object_list(objects, src=0)
    comm = ctypes.c_void_p()
    assert (
        nccl.ncclCommInitRank(
            ctypes.byref(comm), 32, UniqueId.from_buffer_copy(objects[0]), rank
        )
        == 0
    )

    @dataclass
    class Handle:
        def get(self):
            return comm.value

    @dataclass
    class Stock:
        rank: int
        group: object
        nccl_handle: Handle
        world_size: int = 32

    @torch.inference_mode()
    def verify() -> None:
        w13 = torch.full((13, 160, 18432), 0x22222222, dtype=torch.int32, device="cuda")
        ws13 = torch.empty((13, 80, 2304), dtype=torch.int32, device="cuda")
        w2 = torch.empty((13, 72, 20480), dtype=torch.int32, device="cuda")
        ws2 = torch.empty((13, 36, 2560), dtype=torch.int32, device="cuda")
        for local in range(13):
            expert = rank * 13 + local
            ws13[local].fill_((119 + expert % 3) * 0x01010101)
            w2[local].fill_(-1431655766 if expert % 2 else 0x22222222)
            ws2[local].fill_((119 + expert % 2) * 0x01010101)
        # A frozen reference predates the public component rename.
        assets_type = getattr(adapter, "HummingMegaMoEAssets", None)
        session_type = getattr(adapter, "HummingMegaMoESession", None)
        if assets_type is None:
            assets_type = adapter.R35Assets
            session_type = adapter.R35Session
        assets = assets_type(args.assets, 96, 32, 13)
        if args.bf16_reference:
            build = json.loads((args.assets / "service-build.json").read_text())
            if build["partial_variant"] != "loop-v2" or args.expected is not None:
                raise ValueError("--bf16-reference needs loop-v2 and no --expected")
        session = session_type(Stock(rank, dist.group.WORLD, Handle()), 96, assets)
        session.reserve()
        session.start()
        expected = {}
        if args.expected is not None:
            with gzip.open(args.expected / f"rank-{rank:02d}.pt.gz", "rb") as stream:
                expected = torch.load(stream, weights_only=True)
        actual = {}
        receipts = []
        stream = torch.cuda.Stream()

        def verify_rows(rows):
            tokens = torch.arange(rows, device="cuda")[:, None]
            columns = torch.arange(5120, device="cuda")[None, :]
            positions = torch.arange(6, device="cuda")[None, :]
            data = torch.empty((rows, 5120), dtype=torch.float8_e4m3fn, device="cuda")
            scales = torch.empty((rows, 40), dtype=torch.int32, device="cuda")
            ids = torch.empty((rows, 6), dtype=torch.int32, device="cuda")
            weights = torch.empty((rows, 6), dtype=torch.float32, device="cuda")
            output = torch.empty((rows, 5120), dtype=torch.bfloat16, device="cuda")
            saved = torch.empty((40, rows, 5120), dtype=torch.bfloat16, device="cuda")
            phase_input = torch.zeros((1,), dtype=torch.int32, device="cuda")
            b = session.views(rows)
            capacity = 32 * rows
            diagnostic = (
                torch.empty((capacity, 5120), dtype=torch.bfloat16, device="cuda")
                if args.bf16_reference
                else None
            )
            ptr = lambda tensor: adapter.PTR(tensor.data_ptr())
            layout = (b["sorted"], b["experts"], b["padded"])

            def combine():
                if diagnostic is None and hasattr(session, "combine"):
                    return session.combine(b, output)
                # Frozen adapters only expose the low-level INT8 launch.
                session.partial.launch(
                    [
                        ptr(b["c2"]),
                        ptr(b["weights"]),
                        ptr(b["live"]),
                        ptr(session.expert_map),
                        ptr(b["psum"][-1:]),
                        ptr(b["partial"]),
                        ptr(diagnostic) if diagnostic is not None else adapter.PTR(0),
                        adapter.U32(capacity),
                    ],
                    capacity,
                    threads=128,
                    grid_y=assets.partial_grid_y.get(rows, 10),
                )
                if diagnostic is not None:
                    return session.runtime.combine(diagnostic, output, True, 0)
                return session.runtime.combine(b["partial"], output, True, 40)

            def invoke(call):
                phase = phase_input[0]
                data.copy_(
                    (
                        ((tokens + rank + phase + call) % 7 - 3)
                        * ((columns // 128) % 3 + 1)
                    )
                    .float()
                    .div_(128)
                )
                scales.fill_(0x7F7F7F7F)
                peer = (rank + tokens * 3 + positions.square() + call + phase * 7) % 32
                peer[:, 1] = peer[:, 0]
                peer[:, 4] = peer[:, 3]
                ids.copy_(peer * 13 + (tokens + positions + call) % 13)
                count = torch.where(
                    (phase == 1) & (rank % 5 == 0),
                    0,
                    torch.where(phase == 2, rows // 2, rows),
                )
                ids.masked_fill_(tokens >= count, -1)
                weights.copy_(
                    ((tokens + positions + rank + phase + call) % 9 - 4).float() / 32
                )
                if hasattr(session, "dispatch"):
                    session.dispatch(b, data, scales, ids, weights, w13)
                else:
                    session.runtime.dispatch(
                        data,
                        scales,
                        ids,
                        weights,
                        b["recv"],
                        b["scales"],
                        b["ids"],
                        b["weights"],
                        13,
                        False,
                        b["psum"],
                    )
                session.layout.launch(
                    [
                        ptr(b["ids"]),
                        ptr(b["psum"]),
                        ptr(b["live"]),
                        *(ptr(value) for value in layout),
                        ptr(b["w13_locks"]),
                        adapter.U32(rank),
                        adapter.U32(capacity),
                    ],
                    1,
                    shared=adapter.layout_shared(32, capacity, 13),
                )
                session.w13.launch(
                    [
                        ptr(b["recv"]),
                        ptr(w13),
                        ptr(b["scratch"]),
                        ptr(b["scales"]),
                        adapter.PTR(0),
                        ptr(ws13),
                        adapter.PTR(0),
                        ptr(b["act"]),
                        ptr(b["act_scales"]),
                        *(ptr(value) for value in layout),
                        adapter.PTR(0),
                        adapter.PTR(0),
                        ptr(b["w13_locks"]),
                        adapter.U32(capacity),
                        adapter.U32(6),
                        ctypes.c_bool(False),
                    ],
                    getattr(assets, "gemm_grid", 220),
                    threads=getattr(assets, "gemm_threads", 256),
                )
                session.w2.launch(
                    [
                        ptr(b["act"]),
                        ptr(w2),
                        ptr(b["c2"]),
                        ptr(b["act_scales"]),
                        adapter.PTR(0),
                        ptr(ws2),
                        adapter.PTR(0),
                        adapter.PTR(0),
                        adapter.PTR(0),
                        *(ptr(value) for value in layout),
                        adapter.PTR(0),
                        adapter.PTR(0),
                        ptr(b["w2_locks"]),
                        adapter.U32(capacity * 6),
                        adapter.U32(1),
                        ctypes.c_bool(False),
                    ],
                    getattr(assets, "gemm_grid", 220),
                    threads=getattr(assets, "gemm_threads", 256),
                )
                event = combine()
                deep_ep.EventOverlap(event).current_stream_wait()
                saved[call].copy_(output + call / 128)

            def check(key, value):
                value = value.cpu()
                assert torch.isfinite(value).all(), (rank, key)
                if args.expected is None:
                    actual[key] = value
                else:
                    assert torch.equal(value, expected[key]), (
                        rank,
                        key,
                        (value.float() - expected[key].float()).abs().max(),
                    )
                receipts.append({"key": key, "exact": args.expected is not None})

            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for phase in range(3):
                    phase_input.fill_(phase)
                    invoke(0)
                    stream.synchronize()
                    check(f"{rows}-eager-{phase}", saved[0])
                graph = torch.cuda.CUDAGraph(keep_graph=True)
                with torch.cuda.graph(graph, stream=stream):
                    for call in range(40):
                        invoke(call)
                scope = adapter.CaptureScope(
                    rows,
                    ((w13.data_ptr(), w2.data_ptr()),) * 40,
                    session,
                )
                scope.calls = [(int(session.w13.function), w13.data_ptr())] * 40
                scope.w2_calls = [int(session.w2.function)] * 40
                adapter.configure_graph(graph, scope)
                for phase in (2, 0, 1, 2):
                    phase_input.fill_(phase)
                    graph.replay()
                    value = saved.clone()
                    stream.synchronize()
                    check(f"{rows}-graph-{phase}", value)
                del graph

        row_counts = [1, 32, 64, 96]
        if args.bf16_reference or getattr(assets, "bf16", False):
            row_counts = [1, 8, 32, 40, 48, 64, 96]
        for rows in row_counts:
            verify_rows(rows)
        torch.accelerator.synchronize()
        session.destroy()
        args.output.mkdir(parents=True, exist_ok=True)
        if args.expected is None:
            with gzip.open(args.output / f"rank-{rank:02d}.pt.gz", "wb") as stream:
                torch.save(actual, stream)
        result = {
            "rank": rank,
            "world_size": 32,
            "passed": True,
            "kind": "synthetic_complete_operator",
            "receipts": receipts,
            "rows": row_counts,
            "bf16_reference": args.bf16_reference,
            "w13_nodes": 40,
            "w2_nodes": 40,
            "assets": assets.pins,
        }
        (args.output / f"rank-{rank:02d}.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        print(json.dumps({"rank": rank, "passed": True}), flush=True)

    verify()
    assert nccl.ncclCommDestroy(comm) == 0
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
