# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request and Mooncake send records on the host monotonic clock."""

import hashlib
import mmap
import os
import struct
from dataclasses import dataclass
from pathlib import Path

from vllm.v1.observability.request_stages import REQUEST_STAGE_SLOTS

_SLOTS = 8192
_SEQUENCE = struct.Struct("<Q")
_SEND_RECORD = struct.Struct("<16sQQQ")
_REQUEST_RECORD = struct.Struct(f"<16s{REQUEST_STAGE_SLOTS}Q")


@dataclass(frozen=True, slots=True)
class SendStageRecord:
    sequence: int
    transfer_digest: str
    ready_ns: int
    submit_ns: int
    done_ns: int


@dataclass(frozen=True, slots=True)
class RequestStageRecord:
    sequence: int
    transfer_digest: str
    stages: tuple[int, ...]


class _RecordRing:
    def __init__(self, path: Path, record: struct.Struct):
        self._path = path
        self._record = record
        self._stride = _SEQUENCE.size + record.size
        fd = os.open(self._path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            try:
                os.ftruncate(fd, self._stride * _SLOTS)
                self._ring = mmap.mmap(fd, 0)
            except BaseException:
                self._path.unlink()
                raise
        finally:
            os.close(fd)
        self._sequence = 0

    def _write(self, transfer_id: str, *timestamps: int) -> None:
        self._sequence += 2
        offset = (self._sequence // 2 % _SLOTS) * self._stride
        digest = hashlib.blake2b(transfer_id.encode(), digest_size=16).digest()
        _SEQUENCE.pack_into(self._ring, offset, self._sequence | 1)
        self._record.pack_into(self._ring, offset + _SEQUENCE.size, digest, *timestamps)
        _SEQUENCE.pack_into(self._ring, offset, self._sequence)

    def close(self) -> None:
        self._ring.close()
        self._path.unlink(missing_ok=True)


class MooncakeSendStageRing(_RecordRing):
    def __init__(self, rank: int, directory: Path = Path("/dev/shm")):
        super().__init__(directory / f"vllm_pd_send_r{rank}.bin", _SEND_RECORD)

    def record(
        self, transfer_id: str, ready_ns: int, submit_ns: int, done_ns: int
    ) -> None:
        self._write(transfer_id, ready_ns, submit_ns, done_ns)


class RequestStageRing(_RecordRing):
    def __init__(self, rank: int, directory: Path = Path("/dev/shm")):
        super().__init__(directory / f"vllm_request_r{rank}.bin", _REQUEST_RECORD)

    def record(self, transfer_id: str, timestamps: tuple[int, ...]) -> None:
        self._write(transfer_id, *timestamps)


def _read(path: Path, record: struct.Struct):
    stride = _SEQUENCE.size + record.size
    with path.open("rb") as fd, mmap.mmap(fd.fileno(), 0, access=mmap.ACCESS_READ) as ring:
        if len(ring) != stride * _SLOTS:
            raise ValueError(f"Invalid stage ring size for {path}")
        for offset in range(0, len(ring), stride):
            (seq,) = _SEQUENCE.unpack_from(ring, offset)
            if not seq or seq & 1:
                continue
            payload = ring[offset + _SEQUENCE.size : offset + stride]
            if _SEQUENCE.unpack_from(ring, offset)[0] != seq:
                continue
            digest, *timestamps = record.unpack(payload)
            yield seq, digest.hex(), timestamps


def read_send_stage_ring(path: Path) -> dict[int, SendStageRecord]:
    return {
        seq: SendStageRecord(seq, digest, *timestamps)
        for seq, digest, timestamps in _read(path, _SEND_RECORD)
    }


def read_request_stage_ring(path: Path) -> dict[int, RequestStageRecord]:
    return {
        seq: RequestStageRecord(seq, digest, tuple(timestamps))
        for seq, digest, timestamps in _read(path, _REQUEST_RECORD)
    }
