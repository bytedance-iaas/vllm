# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank-local terminal Mooncake send intervals on the host monotonic clock."""

import hashlib
import mmap
import os
import struct
from dataclasses import dataclass
from pathlib import Path

_SLOTS = 8192
_SEQUENCE = struct.Struct("<Q")
_RECORD = struct.Struct("<16sQQQ")
_STRIDE = _RECORD.size + _SEQUENCE.size


@dataclass(frozen=True, slots=True)
class SendStageRecord:
    sequence: int
    transfer_digest: str
    ready_ns: int
    submit_ns: int
    done_ns: int


class MooncakeSendStageRing:
    def __init__(self, rank: int, directory: Path = Path("/dev/shm")):
        self._path = directory / f"vllm_pd_send_r{rank}.bin"
        fd = os.open(self._path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            try:
                os.ftruncate(fd, _STRIDE * _SLOTS)
                self._ring = mmap.mmap(fd, 0)
            except BaseException:
                self._path.unlink()
                raise
        finally:
            os.close(fd)
        self._sequence = 0

    def record(
        self, transfer_id: str, ready_ns: int, submit_ns: int, done_ns: int
    ) -> None:
        self._sequence += 2
        offset = (self._sequence // 2 % _SLOTS) * _STRIDE
        digest = hashlib.blake2b(transfer_id.encode(), digest_size=16).digest()
        _SEQUENCE.pack_into(self._ring, offset, self._sequence | 1)
        _RECORD.pack_into(
            self._ring, offset + _SEQUENCE.size, digest, ready_ns, submit_ns, done_ns
        )
        _SEQUENCE.pack_into(self._ring, offset, self._sequence)

    def close(self) -> None:
        self._ring.close()
        self._path.unlink(missing_ok=True)


def read_send_stage_ring(path: Path) -> dict[int, SendStageRecord]:
    results = {}
    with path.open("rb") as fd, mmap.mmap(fd.fileno(), 0, access=mmap.ACCESS_READ) as ring:
        if len(ring) != _STRIDE * _SLOTS:
            raise ValueError(f"Invalid Mooncake send ring size for {path}")
        for offset in range(0, len(ring), _STRIDE):
            (seq,) = _SEQUENCE.unpack_from(ring, offset)
            if not seq or seq & 1:
                continue
            payload = ring[offset + _SEQUENCE.size : offset + _STRIDE]
            if _SEQUENCE.unpack_from(ring, offset)[0] != seq:
                continue
            digest, ready, submit, done = _RECORD.unpack(payload)
            results[seq] = SendStageRecord(seq, digest.hex(), ready, submit, done)
    return results
