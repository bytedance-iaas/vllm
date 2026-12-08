# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check uniform EP admission fallback before allocating weights or native0."""

import argparse
import importlib.util
import json
import os
import sys
from datetime import timedelta
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    import torch.distributed as dist

    from vllm.config import (
        CompilationConfig,
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        VllmConfig,
    )
    from vllm.config.compilation import CUDAGraphMode
    from vllm.distributed import parallel_state
    from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager

    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    rank = dist.get_rank()
    if dist.get_world_size() != 32:
        raise ValueError("Launch 16 ranks on each of two hosts")
    local_rank = int(os.environ["LOCAL_RANK"])
    # Real vLLM group coordinators and graph manager; no device communicator
    # is needed because these cases must reject before constructing native0.
    parallel_state._EP = parallel_state.GroupCoordinator(
        [list(range(32))], local_rank, "gloo", False, group_name="ep"
    )
    parallel_state._PP = parallel_state.GroupCoordinator(
        [[index] for index in range(32)], local_rank, "gloo", False, group_name="pp"
    )
    spec = importlib.util.spec_from_file_location(
        "humming_mega_moe_admission_adapter", args.adapter
    )
    adapter = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = adapter
    spec.loader.exec_module(adapter)
    config = VllmConfig(
        model_config=ModelConfig(
            model=args.model,
            skip_tokenizer_init=True,
            max_model_len=192,
            dtype="bfloat16",
        ),
        parallel_config=ParallelConfig(
            data_parallel_size=32,
            data_parallel_size_local=16,
            enable_expert_parallel=True,
        ),
        scheduler_config=SchedulerConfig(
            max_num_seqs=32,
            max_num_batched_tokens=192,
            max_model_len=192,
            is_encoder_decoder=False,
        ),
        compilation_config=CompilationConfig(
            cudagraph_capture_sizes=[1, 6, 32, 64, 96, 192],
            max_cudagraph_capture_size=192,
        ),
    )
    cases = (
        ("disabled", "0", None, False),
        ("one-rank-enabled", "1" if rank == 0 else "0", None, rank == 0),
        ("invalid-capacity", "1", None, True),
        ("canonical-disable-overrides-alias", "0", "1", False),
        ("legacy-enable", None, "1", True),
    )
    receipts = []
    for name, canonical, legacy, expected_enabled in cases:
        for key, value in (
            ("TK300_HUMMING_MEGA_MOE", canonical),
            ("TK300_R35_MEGAMOE", legacy),
        ):
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        os.environ["TK300_HUMMING_MEGA_MOE_MAX_SOURCE_ROWS"] = "0"
        # Build stock descriptors without creating a CUDA graph pool/context.
        manager = ModelCudaGraphManager(
            config, torch.device("cpu"), CUDAGraphMode.NONE, 6
        )
        manager.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        manager._init_candidates()
        before = {key: tuple(values) for key, values in manager._capture_descs.items()}
        assert adapter.enabled() == expected_enabled
        adapter.initialize_target(manager, torch.nn.Identity())
        assert manager.humming_mega_moe_session is None
        assert not adapter._sessions
        assert before == {
            key: tuple(values) for key, values in manager._capture_descs.items()
        }
        reports = [None] * 32
        dist.all_gather_object(reports, {"rank": rank, "stock": True})
        assert {item["rank"] for item in reports} == set(range(32))
        assert all(item["stock"] for item in reports)
        receipts.append({"case": name, "uniform_stock_fallback": True})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"rank-{rank:02d}.json").write_text(
        json.dumps({"rank": rank, "passed": True, "cases": receipts}, indent=2) + "\n"
    )
    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
