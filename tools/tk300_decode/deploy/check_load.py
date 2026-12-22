# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate distinct DP, TP and EP workers against the expected startup messages."""

import argparse
from collections import Counter
from pathlib import Path

import regex as re

FEATURES = (
    "Humming INDEXED MXFP4 activations role=w13 layers=40",
    "Humming INDEXED MXFP4 activations role=w2 layers=40",
    "Magic EP32 INT8 return group=128",
    "Magic fused weighted return active",
    "Humming fused W2 E2M1 active",
    "Humming WO-A interleaved tiles active",
    "SM120 H16 dual-cache CTA partition active",
    "TP4 exact BF16 reduction enabled",
    "SM120 mHC FP32 row projection active",
    "TP4 exact BF16 logit exchange ready",
    "TP4 exact BF16 logit exchange active",
    "Magic32 LSA8 dispatch GIN3 settings loaded",
    "TP4 Engram window exchange active",
    "DSpark device request state active",
    "DSpark proposal rescaling active",
    "Magic32 FP4 direct INT32 route IDs",
    "Humming TP4 query transport packed enabled",
    "Humming INDEXED tile change applied",
    "Humming uses prealigned Magic routes",
    "DSpark TP4 local auxiliary projection enabled",
    "DSpark skips unused MTP residual gather",
    "Shared TP4 BF16 token embedding available locally",
    "DSpark compact Markov proposal exchange enabled",
    "DSpark packed support sampling enabled",
    "Created separate signed INT8 draft projection",
    "Calibrating independent DSpark experts: layers=3 slots=160",
)


def validate(head, worker):
    markers = sorted(FEATURES)
    ident = re.compile(r"Worker_DP(\d+)_TP(\d+)_EP(\d+)\b")
    lookup = re.compile(
        "|".join(re.escape(key) for key in sorted(markers, key=len, reverse=True))
        + r"(?!\w)"
    )
    out: list[dict] = []
    for role, data, start in [("head", head, 0), ("worker", worker, 16)]:
        matched: Counter[tuple[str, int]] = Counter()
        # TP setup and request-state allocation may precede the rank-aware logger
        # name. Only bind an early marker to a PID if subsequent labelled
        # startup lines prove a bijection on this host, for this one launch.
        early = {
            "TP4 exact BF16 reduction enabled",
            "TP4 exact BF16 logit exchange ready",
            "Magic32 LSA8 dispatch GIN3 settings loaded",
            "DSpark device request state active",
        }
        by_pid: dict[int, int] = {}
        by_rank: dict[int, int] = {}
        via_pid: Counter[str] = Counter()
        pending = []
        for line in data:
            m = lookup.search(line)
            if not m:
                continue
            key = m[0]
            label = ident.search(line[: m.start()])
            if not label:
                if key in early:
                    prefix = re.search(r"\(Worker pid=(\d+)\)", line[: m.start()])
                    if not prefix:
                        raise ValueError(f"{role} unknown worker for {key!r}")
                    pending.append((int(prefix[1]), key))
                continue
            dp, tp, ep = map(int, label.groups())
            proc = re.search(r"\bpid=(\d+)\)", line[label.end() : m.start()])
            if proc:
                pid = int(proc[1])
                if (
                    by_pid.setdefault(pid, ep) != ep
                    or by_rank.setdefault(ep, pid) != pid
                ):
                    raise ValueError(f"{role} rank/PID collision in startup log")
            if not (start <= ep < start + 16 and (dp, tp) == divmod(ep, 4)):
                raise ValueError(f"unexpected mapping {role} EP {ep} DP {dp} TP {tp}")
            matched[key, ep] += 1
        if pending:
            if len(by_pid) != 16 or len(by_rank) != 16:
                raise ValueError(f"{role} incomplete worker/PID assignment")
            for pid, key in pending:
                if pid not in by_pid:
                    raise ValueError(f"{role} unbound startup worker")
                matched[key, by_pid[pid]] += 1
                via_pid[key] += 1
        for key in markers:
            missing = [i for i in range(start, start + 16) if not matched[key, i]]
            excess = [i for i in range(start, start + 16) if matched[key, i] > 1]
            if missing or excess:
                raise ValueError(
                    f"{role} {key!r} missing {missing}, duplicate {excess}. "
                    "Use one complete startup per role."
                )
            out.append(
                dict(
                    role=role,
                    feature=key,
                    ep_first=start,
                    ep_last=start + 15,
                    distinct=16,
                    occurrences=16,
                )
            )
            if via_pid[key]:
                out[-1].update(early_pid_links=via_pid[key])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--head", type=Path, required=True)
    ap.add_argument("--worker", type=Path, required=True)
    args = ap.parse_args()
    with args.head.open(errors="replace") as h, args.worker.open(errors="replace") as w:
        validate(h, w)
    print(f"Verified {len(FEATURES)} startup markers on each of 32 EP ranks.")


if __name__ == "__main__":
    main()
