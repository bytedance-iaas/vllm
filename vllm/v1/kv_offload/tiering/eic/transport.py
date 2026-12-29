# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Blocking EIC v5 SDK operations; each transfer lane has one owner."""

import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

import torch

from vllm.utils.math_utils import round_up
from vllm.v1.kv_offload.base import OffloadKey
from vllm.v1.kv_offload.tiering.eic.pages import DirectPages


@dataclass
class EicClient:
    sdk: Any
    storage: Any
    namespace: str
    ttl_seconds: int

    @classmethod
    @contextmanager
    def open(
        cls,
        *,
        endpoint: str,
        instance: str,
        namespace: str,
        flags_file: str,
        log_dir: str,
        ttl_seconds: int,
    ) -> Iterator["EicClient"]:
        import eic as sdk

        if sdk.__version__ != "1.7.3":
            raise ValueError("EIC v5 requires SDK 1.7.3")
        option = sdk.InitOption()
        option.transport_type = sdk.TransportType.TRANSPORT_RDMA
        option.flag_file, option.log_dir = flags_file, log_dir
        option.log_level = sdk.LogLevel(2)
        storage = sdk.Client()
        try:
            if storage.init(instance, endpoint.removeprefix("eic://"), option) != int(
                sdk.StatusCode.SUCCESS
            ):
                raise RuntimeError("EIC client initialization failed")
            yield cls(sdk, storage, namespace, ttl_seconds)
        finally:
            if storage.deinit() != int(sdk.StatusCode.SUCCESS):
                raise RuntimeError("EIC client deinitialization failed")

    def request(
        self,
        kind: Literal["exist", "load", "store"],
        names: Sequence[str],
        deadline: float | None,
        *,
        ptrs: Sequence[int] = (),
        nbytes: int = 0,
        retry_transient: bool = False,
    ) -> list[bool]:
        if not names:
            return []
        if kind != "exist" and (len(ptrs) != len(names) or nbytes <= 0):
            raise ValueError("Each EIC object needs its own payload buffer")
        sdk = self.sdk
        code = sdk.StatusCode
        transient = (
            tuple(
                getattr(code, name)
                for name in (
                    "CLIENT_INTERNAL_ERROR",
                    "NETWORK_ERROR",
                    "EIC_IO_BUSY",
                    "TIMEOUT",
                )
                if hasattr(code, name)
            )
            if retry_transient and kind != "store"
            else ()
        )
        hits = [False] * len(names)
        pending = list(range(len(names)))
        for attempt in range(2):
            if not pending:
                break
            vector = sdk.StringVector(names[i] for i in pending)
            if kind == "exist":
                option = sdk.ExistOption()
            else:
                buffers = sdk.IOBuffers()
                for i in pending:
                    buffers.append(ptrs[i], nbytes, True)
                if kind == "load":
                    option = sdk.GetOption()
                    option.atomic_read = True
                else:
                    option = sdk.SetOption()
                    option.atomic_write = True
                    option.ttl_second = self.ttl_seconds
            option.ns = self.namespace
            try:
                if deadline is not None:
                    ms = int((deadline - time.monotonic()) * 1000)
                    if ms <= 0:
                        raise TimeoutError("EIC job exceeded its deadline")
                    option.timeout_ms = (
                        3 * ms // 4
                        if not attempt and kind == "exist" and transient and ms >= 20
                        else ms
                    )
                if kind == "exist":
                    status, reply = self.storage.mexist(vector, option)
                elif kind == "load":
                    status, _, reply = self.storage.mget(vector, option, buffers)
                else:
                    status, reply = self.storage.mset(vector, buffers, option)
                # The binding materializes this vector on each attribute read.
                entries = reply.status_codes
                if len(entries) != len(pending) or not (
                    status in (code.SUCCESS, code.PARTIAL_FAILED, code.KEY_NOT_EXIST)
                    or (
                        kind != "store"
                        and status == code.FAILED
                        and any(v != code.SUCCESS for v in entries)
                        and all(
                            v in (code.SUCCESS, code.KEY_NOT_EXIST, *transient)
                            for v in entries
                        )
                    )
                ):
                    raise RuntimeError("Invalid EIC batch status or outcome count")
            except (RuntimeError, TimeoutError):
                if attempt:
                    break  # first-attempt successes still own their buffers
                raise
            retry = []
            for i, item in zip(pending, entries, strict=True):
                hits[i] = item == code.SUCCESS
                if item in transient:
                    retry.append(i)
            pending = retry
        return hits


@dataclass
class RegisteredLane:
    client: EicClient
    pages: DirectPages
    storage: torch.Tensor
    view: memoryview
    pitch: int

    @classmethod
    @contextmanager
    def open(
        cls, client: EicClient, pages: DirectPages, capacity: int
    ) -> Iterator["RegisteredLane"]:
        if not 1 <= capacity <= 256:
            raise ValueError("Invalid EIC v5 batch capacity")
        pitch = round_up(pages.payload_bytes, 4096)
        size = capacity * pitch
        backing = torch.empty(size + 4095, dtype=torch.uint8, device="cpu")
        staging = backing.narrow(0, -backing.data_ptr() % 4096, size)
        registered = client.sdk.IOBuffers()
        registered.append(staging.data_ptr(), size, True)
        info = client.sdk.MemoryInfo()
        info.type = client.sdk.MemoryType.MEMORY_DEFAULT
        with memoryview(staging.numpy()).cast("B") as view:
            if client.storage.register_memory(registered, info) is not True:
                raise RuntimeError("EIC staging registration failed")
            try:
                yield cls(client, pages, staging, view, pitch)
            finally:
                client.storage.unregister_memory(registered)

    def transfer(
        self,
        primary: memoryview,
        stride: int,
        keys: Sequence[OffloadKey],
        slots: Sequence[int],
        *,
        load: bool,
        deadline: float | None,
    ) -> list[bool]:
        if len(keys) != len(slots) or len(keys) > len(self.view) // self.pitch:
            raise ValueError("EIC batch exceeds the registered lane")
        if load and len(set(slots)) != len(slots):
            raise ValueError("An EIC read requires distinct primary slots")
        names = [self.pages.key(k) for k in keys]
        rows = [self.pages.slot(primary, stride, int(slot)) for slot in slots]
        size = self.pages.payload_bytes
        staged = [
            self.view[i * self.pitch : i * self.pitch + size] for i in range(len(keys))
        ]
        if not load:
            for dst, src in zip(staged, rows, strict=True):
                dst[:] = src
        hits = self.client.request(
            "load" if load else "store",
            names,
            deadline,
            ptrs=[self.storage.data_ptr() + i * self.pitch for i in range(len(keys))],
            nbytes=size,
            retry_transient=load,
        )
        if load:
            for hit, dst, src in zip(hits, rows, staged, strict=True):
                if hit:
                    dst[:] = src
        return hits
