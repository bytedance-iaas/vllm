# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Canary readback of the exact ranges in a single owned Mooncake WRITE."""

from __future__ import annotations

import ctypes
import hashlib
import mmap
from collections.abc import Callable
from concurrent.futures import Future
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

_MAX_AUDIT_BYTES = 32 * (1 << 20)


class MooncakeReadbackAudit:
    """Compare early P, actual D and post-forward P bytes before releasing."""

    def __init__(self, engine, device: int):
        from cuda.bindings import runtime

        self._rt = runtime
        self._engine = engine
        self._device = device
        self._unsafe_to_unmap: list[mmap.mmap] = []

    def eligible(self, lengths: list[int]) -> bool:
        return bool(lengths) and 0 < sum(lengths) <= _MAX_AUDIT_BYTES

    def run(
        self,
        peer: str,
        source: list[int],
        destination: list[int],
        lengths: list[int],
        current_writer: Future[torch.cuda.Event],
        write: Callable[[str, list[int], list[int], list[int]], int],
    ) -> tuple[int, dict[str, int | str]]:
        assert self.eligible(lengths)
        self._check_cuda(self._rt.cudaSetDevice(self._device))
        size = sum(lengths)
        scratch = mmap.mmap(-1, size)
        address = ctypes.addressof(ctypes.c_ubyte.from_buffer(scratch))
        registered = False
        pinned = False
        stream = None
        try:
            self._check_cuda(self._rt.cudaHostRegister(address, size, 0))
            pinned = True
            result = self._rt.cudaStreamCreateWithFlags(self._rt.cudaStreamNonBlocking)
            self._check_cuda(result)
            stream = result[1]
            before = self._gpu_digest(scratch, address, source, lengths, stream)
            status = write(peer, source, destination, lengths)
            if status != 0:
                return status, {}
            if self._engine.register_memory(address, size) != 0:
                raise RuntimeError("Mooncake canary scratch registration failed")
            registered = True
            buffers = []
            offset = address
            for length in lengths:
                buffers.append(offset)
                offset += length
            status = self._engine.batch_transfer_sync_read(
                peer, buffers, destination, lengths
            )
            if status != 0:
                raise RuntimeError(f"Mooncake readback failed: {status}")
            received = hashlib.sha256(scratch).hexdigest()
            current_writer.result(timeout=15).synchronize()
            after = self._gpu_digest(scratch, address, source, lengths, stream)
            return (0 if before == received == after else -1), {
                "bytes": size,
                "descriptors": len(lengths),
                "early_source_sha256": before,
                "destination_sha256": received,
                "post_forward_source_sha256": after,
            }
        finally:
            if stream is not None:
                try:
                    self._check_cuda(self._rt.cudaStreamSynchronize(stream))
                except RuntimeError:
                    self._unsafe_to_unmap.append(scratch)
                    raise
                finally:
                    self._rt.cudaStreamDestroy(stream)
            if registered and self._engine.unregister_memory(address) != 0:
                # Keep a registration whose revocation failed backed by memory
                # until the diagnostic process exits.
                self._unsafe_to_unmap.append(scratch)
                raise RuntimeError("Mooncake canary scratch deregistration failed")
            if pinned:
                try:
                    self._check_cuda(self._rt.cudaHostUnregister(address))
                except RuntimeError:
                    self._unsafe_to_unmap.append(scratch)
                    raise
            scratch.close()

    def _gpu_digest(
        self,
        scratch: mmap.mmap,
        address: int,
        source: list[int],
        lengths: list[int],
        stream,
    ) -> str:
        for pointer, length in zip(source, lengths, strict=True):
            self._check_cuda(
                self._rt.cudaMemcpyAsync(
                    address,
                    pointer,
                    length,
                    self._rt.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                    stream,
                )
            )
            address += length
        self._check_cuda(self._rt.cudaStreamSynchronize(stream))
        return hashlib.sha256(scratch).hexdigest()

    def _check_cuda(self, result) -> None:
        if result[0] != self._rt.cudaError_t.cudaSuccess:
            raise RuntimeError(f"Mooncake canary D2H failed: {result[0]}")
