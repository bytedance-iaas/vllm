# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Collect the local PCP ranks' forward submissions as a Perfetto trace."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from vllm.v1.observability.step_ring import ForwardStepRecord, read_forward_step_ring


def capture(
    directory: Path, ranks: list[int], seconds: int
) -> dict[int, dict[int, ForwardStepRecord]]:
    observed: dict[int, dict[int, ForwardStepRecord]] = {rank: {} for rank in ranks}
    begin_ns = time.monotonic_ns()
    deadline_ns = begin_ns + seconds * 1_000_000_000
    while True:
        for rank in ranks:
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
        pending_ns = deadline_ns - time.monotonic_ns()
        if pending_ns <= 0:
            return observed
        time.sleep(min(1, pending_ns / 1_000_000_000))


def trace(samples: dict[int, dict[int, ForwardStepRecord]]) -> dict:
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
    return {
        "traceEvents": events,
        "displayTimeUnit": "ms",
        "otherData": {
            "samples_by_rank": {rank: len(rows) for rank, rows in samples.items()},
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
    data = capture(args.directory, args.ranks, args.seconds)
    if not any(data.values()):
        raise SystemExit("No forward step records collected")
    with args.output.open("x") as output:
        json.dump(trace(data), output, separators=(",", ":"))
        output.write("\n")


if __name__ == "__main__":
    main()
