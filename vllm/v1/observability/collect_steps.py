# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Collect the local PCP ranks' forward submissions as a Perfetto trace."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from vllm.v1.observability.eager_stages import EagerStageRecord, read_eager_stage_ring
from vllm.v1.observability.request_stages import RequestStage
from vllm.v1.observability.step_ring import ForwardStepRecord, read_forward_step_ring
from vllm.v1.observability.transfer_ring import (
    RequestStageRecord,
    SendStageRecord,
    read_request_stage_ring,
    read_send_stage_ring,
)


def capture(
    directory: Path, ranks: list[int], seconds: int
) -> tuple[
    dict[int, dict[int, ForwardStepRecord]],
    dict[int, dict[int, SendStageRecord]],
    dict[int, dict[int, EagerStageRecord]],
    dict[int, dict[int, RequestStageRecord]],
]:
    observed: dict[int, dict[int, ForwardStepRecord]] = {rank: {} for rank in ranks}
    sends: dict[int, dict[int, SendStageRecord]] = {rank: {} for rank in ranks}
    eager: dict[int, dict[int, EagerStageRecord]] = {rank: {} for rank in ranks}
    requests: dict[int, dict[int, RequestStageRecord]] = {rank: {} for rank in ranks}
    begin_ns = time.monotonic_ns()
    deadline_ns = begin_ns + seconds * 1_000_000_000
    while True:
        for rank in ranks:
            try:
                completed = read_request_stage_ring(
                    directory / f"vllm_request_r{rank}.bin"
                )
            except FileNotFoundError:
                completed = {}
            requests[rank].update(
                (seq, row)
                for seq, row in completed.items()
                if begin_ns <= row.stages[RequestStage.FIRST_TOKEN] <= deadline_ns
            )
            path = directory / f"vllm_step_ring_r{rank}.bin"
            try:
                samples = read_forward_step_ring(path)
            except FileNotFoundError:
                continue
            observed[rank].update(
                (step, row)
                for step, row in samples.items()
                if begin_ns <= row.start_ns <= deadline_ns
            )
            try:
                stages = read_send_stage_ring(directory / f"vllm_pd_send_r{rank}.bin")
            except FileNotFoundError:
                stages = {}
            sends[rank].update(
                (seq, row)
                for seq, row in stages.items()
                if begin_ns <= row.done_ns <= deadline_ns
            )
            try:
                stages = read_eager_stage_ring(
                    directory / f"vllm_eager_stage_r{rank}.bin"
                )
            except FileNotFoundError:
                continue
            eager[rank].update(
                (step, row)
                for step, row in stages.items()
                if begin_ns <= row.cpu_begin_ns <= deadline_ns
            )
        pending_ns = deadline_ns - time.monotonic_ns()
        if pending_ns <= 0:
            return observed, sends, eager, requests
        time.sleep(min(1, pending_ns / 1_000_000_000))


def trace(
    samples: dict[int, dict[int, ForwardStepRecord]],
    sends: dict[int, dict[int, SendStageRecord]] | None = None,
    eager: dict[int, dict[int, EagerStageRecord]] | None = None,
    requests: dict[int, dict[int, RequestStageRecord]] | None = None,
) -> dict:
    def forward_duration(rank, step):
        return samples[rank][step].gpu_forward_ns

    complete_steps = set.intersection(
        *(set(records.keys()) for records in samples.values())
    )
    slowest_by_step = {
        step: max(samples, key=lambda rank: forward_duration(rank, step))
        for step in complete_steps
    }
    events = []
    spreads = {}
    for rank, records in samples.items():
        events.append(
            {
                "name": "process_name",
                "ph": "M",
                "pid": rank,
                "tid": 0,
                "args": {"name": f"PCP rank {rank}"},
            }
        )
        for step, row in sorted(records.items()):
            args = asdict(row)
            args["capture_bucket"] = row.capture_bucket
            if step in complete_steps:
                slowest = slowest_by_step[step]
                if step not in spreads:
                    spreads[step] = forward_duration(slowest, step) - min(
                        forward_duration(other, step) for other in samples
                    )
                args["slowest_rank_id"] = slowest
                args["gpu_forward_spread_ns"] = spreads[step]
            events.append(
                {
                    "name": "CPU forward submission",
                    "cat": "vllm",
                    "ph": "X",
                    "pid": rank,
                    "tid": 0,
                    "ts": row.start_ns / 1000,
                    "dur": row.launch_ns / 1000,
                    "args": args,
                }
            )
        if sends and sends.get(rank):
            events.append(
                {
                    "name": "thread_name",
                    "ph": "M",
                    "pid": rank,
                    "tid": 1,
                    "args": {"name": "Mooncake send"},
                }
            )
            for row in sorted(sends[rank].values(), key=lambda row: row.submit_ns):
                for name, start, end in (
                    ("P ready to RDMA submit", row.ready_ns, row.submit_ns),
                    ("P RDMA executor", row.submit_ns, row.done_ns),
                ):
                    events.append(
                        {
                            "name": name,
                            "cat": "mooncake",
                            "ph": "X",
                            "pid": rank,
                            "tid": 1,
                            "ts": start / 1000,
                            "dur": (end - start) / 1000,
                            "args": {"transfer_digest": row.transfer_digest},
                        }
                    )
        if eager and eager.get(rank):
            for row in sorted(eager[rank].values(), key=lambda row: row.cpu_begin_ns):
                events.append(
                    {
                        "name": "Eager step stage sample",
                        "cat": "vllm",
                        "ph": "X",
                        "pid": rank,
                        "tid": 2,
                        "ts": row.cpu_begin_ns / 1000,
                        "dur": row.cpu_submit_ns / 1000,
                        "args": asdict(row),
                    }
                )
        if requests and requests.get(rank):
            events.append(
                {
                    "name": "thread_name",
                    "ph": "M",
                    "pid": rank,
                    "tid": 3,
                    "args": {"name": "P request stages"},
                }
            )
            for row in requests[rank].values():
                for stage in RequestStage:
                    if timestamp := row.stages[stage]:
                        events.append(
                            {
                                "name": stage.name,
                                "cat": "request",
                                "ph": "i",
                                "s": "t",
                                "pid": rank,
                                "tid": 3,
                                "ts": timestamp / 1000,
                                "args": {"transfer_digest": row.transfer_digest},
                            }
                        )
    return {
        "traceEvents": events,
        "displayTimeUnit": "ms",
        "otherData": {
            "samples_by_rank": {rank: len(rows) for rank, rows in samples.items()},
            "send_samples_by_rank": (
                {rank: len(rows) for rank, rows in sends.items()} if sends else {}
            ),
            "eager_samples_by_rank": (
                {rank: len(rows) for rank, rows in eager.items()} if eager else {}
            ),
            "request_samples_by_rank": (
                {rank: len(rows) for rank, rows in requests.items()} if requests else {}
            ),
            "complete_steps": len(complete_steps),
            "mean_rank_gpu_forward_spread_ns": (
                sum(spreads.values()) / len(spreads) if spreads else None
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--directory", type=Path, default=Path("/dev/shm"))
    parser.add_argument("--ranks", type=int, nargs="+", required=True)
    parser.add_argument("--seconds", type=int, default=60, choices=range(1, 61))
    args = parser.parse_args()
    if len(set(args.ranks)) != len(args.ranks) or min(args.ranks) < 0:
        parser.error("--ranks requires distinct, nonnegative rank indices")
    data, sends, eager, requests = capture(args.directory, args.ranks, args.seconds)
    if not any(data.values()):
        raise SystemExit("No forward step records collected")
    with args.output.open("x") as output:
        json.dump(trace(data, sends, eager, requests), output, separators=(",", ":"))
        output.write("\n")


if __name__ == "__main__":
    main()
