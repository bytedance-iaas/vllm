# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import ctypes
from concurrent.futures import Future
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import Mock

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_connector
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnector,
    MooncakeConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.pcp_sender import (
    PCPRelayLedger,
    PCPRelayReply,
    PCPSenderAssignments,
    PCPSenderDirectory,
    SenderBindingError,
    WriterUnsettledError,
    resolve_sender_devices,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.readback_audit import (
    MooncakeReadbackAudit,
)
from vllm.v1.observability.level import ObsLevel


@pytest.mark.parametrize("canary", [False, True])
def test_early_publication_consumes_the_preceding_step_writer_fence(
    monkeypatch, canary
):
    created = []

    def event():
        result = Mock()
        created.append(result)
        return result

    monkeypatch.setattr(torch.cuda, "Event", event)
    level = ObsLevel.L3_CANARY if canary else ObsLevel.OFF
    monkeypatch.setattr(mooncake_connector, "ENGINE_LEVEL", level)
    connector = object.__new__(MooncakeConnector)
    connector.connector_worker = SimpleNamespace(is_sender_worker=True)
    connector._fence_pcp_saves = True
    connector._publish_with_previous_fence = True
    connector._previous_writer_fence = None
    connector._verify_after_forward = None
    connector._publish_saves = Mock()
    connector.bind_connector_metadata(MooncakeConnectorMetadata())
    connector._publish_saves.assert_not_called()
    connector.wait_for_save()
    assert len(created) == 1
    created[0].record.assert_called_once()
    connector._publish_saves.assert_called_once_with(created[0])
    connector._publish_saves.reset_mock()

    connector.bind_connector_metadata(MooncakeConnectorMetadata())
    connector._publish_saves.assert_called_once_with(created[0])
    current_writer = connector._verify_after_forward
    if canary:
        assert not current_writer.done()
    connector.wait_for_save()
    assert len(created) == 2
    created[1].record.assert_called_once()
    connector._publish_saves.assert_called_once_with(created[0])
    assert connector._verify_after_forward is None
    if canary:
        assert current_writer.result() is created[1]


@pytest.mark.parametrize("overwrite", [False, True])
def test_mooncake_canary_reads_actual_destination_and_checks_later_source(overwrite):
    source = (ctypes.c_ubyte * 4)(1, 2, 3, 4)
    destination = (ctypes.c_ubyte * 4)()
    event = Mock()
    if overwrite:
        event.synchronize.side_effect = lambda: source.__setitem__(3, 99)
    current_writer = Future()
    current_writer.set_result(event)

    def copy_async(dst, src, size, kind, stream):
        ctypes.memmove(dst, src, size)
        return (0,)

    def transfer(peer, local, remote, lengths, *, read):
        assert peer == "owner:1234"
        for local_ptr, remote_ptr, length in zip(local, remote, lengths, strict=True):
            dst, src = (local_ptr, remote_ptr) if read else (remote_ptr, local_ptr)
            ctypes.memmove(dst, src, length)
        return 0

    audit = object.__new__(MooncakeReadbackAudit)
    audit._device = 0
    audit._unsafe_to_unmap = []
    audit._rt = Mock()
    audit._rt.cudaError_t.cudaSuccess = 0
    audit._rt.cudaSetDevice.return_value = (0,)
    audit._rt.cudaHostRegister.return_value = (0,)
    audit._rt.cudaHostUnregister.return_value = (0,)
    audit._rt.cudaStreamCreateWithFlags.return_value = (0, "stream")
    audit._rt.cudaStreamSynchronize.return_value = (0,)
    audit._rt.cudaMemcpyAsync.side_effect = copy_async
    audit._engine = Mock()
    audit._engine.register_memory.return_value = 0
    audit._engine.unregister_memory.return_value = 0
    audit._engine.batch_transfer_sync_read.side_effect = (
        lambda *args: transfer(*args, read=True)
    )
    status, evidence = audit.run(
        "owner:1234",
        [ctypes.addressof(source), ctypes.addressof(source) + 2],
        [ctypes.addressof(destination), ctypes.addressof(destination) + 2],
        [2, 2],
        current_writer,
        lambda *args: transfer(*args, read=False),
    )

    assert bytes(destination) == bytes([1, 2, 3, 4])
    assert evidence["early_source_sha256"] == evidence["destination_sha256"]
    later_matches = (
        evidence["post_forward_source_sha256"] == evidence["destination_sha256"]
    )
    assert later_matches is not overwrite
    assert status == (-1 if overwrite else 0)
    event.synchronize.assert_called_once()
    audit._engine.unregister_memory.assert_called_once()
    audit._rt.cudaHostUnregister.assert_called_once()


def test_large_mooncake_canary_samples_matching_offsets_across_descriptors():
    space = 1 << 20
    src = [idx * space for idx in range(100)]
    dst = [ptr + 100 * space for ptr in src]
    sampled_src, sampled_dst, sampled_lengths = MooncakeReadbackAudit._audit_ranges(
        src, dst, [space] * len(src)
    )
    assert len(sampled_src) == len(sampled_dst) == len(sampled_lengths) == 32
    assert sampled_src[0] // space == 0 and sampled_src[-1] // space == len(src) - 1
    assert all(b - a == 100 * space for a, b in zip(sampled_src, sampled_dst))
    assert sum(sampled_lengths) == 2 * space


class TestPCPSenderAssignments(TestCase):
    def test_round_robin_replays_use_the_existing_owner(self):
        assignments = PCPSenderAssignments(8)
        for i in range(20):
            self.assertEqual(assignments.assign(f"p{i}", f"t{i}"), i % 8)
            self.assertEqual(assignments.assign(f"p{i}", f"t{i}"), i % 8)
            self.assertEqual(assignments.rank(f"p{i}"), i % 8)
        self.assertEqual(assignments.finish("p1"), "t1")
        self.assertIsNone(assignments.finish("p1"))
        self.assertEqual(assignments.rank("p2"), 2)

    def test_a_live_transfer_cannot_change_producer_request(self):
        assignments = PCPSenderAssignments(8)
        assignments.assign("p1", "t1")
        with self.assertRaisesRegex(SenderBindingError, "another request"):
            assignments.assign("p2", "t1")
        with self.assertRaisesRegex(SenderBindingError, "change transfer identity"):
            assignments.assign("p1", "t2")
        self.assertEqual(assignments.rank("p1"), 0)

    def test_device_policy_requires_full_profile_and_one_local_hca_per_rank(self):
        names = ["h1", "h2", "h1", "h2", "h3", "h4", "h3", "h4"]
        kwargs = dict(
            full_prefill_profile=True, pcp_size=8, pool_device_names="h1,h2,h3,h4"
        )
        self.assertEqual(
            resolve_sender_devices("round_robin", **kwargs, rank_device_names=names),
            tuple(names),
        )
        with self.assertRaisesRegex(ValueError, "one local"):
            resolve_sender_devices(
                "round_robin", **kwargs, rank_device_names=names[:7] + ["wrong"]
            )
        with self.assertRaisesRegex(ValueError, "Full-Prefill PCP8"):
            resolve_sender_devices(
                "round_robin",
                **(kwargs | {"full_prefill_profile": False}),
                rank_device_names=names,
            )
        self.assertIsNone(
            resolve_sender_devices("rank0", **kwargs, rank_device_names=None)
        )
        with self.assertRaisesRegex(ValueError, "require the round_robin"):
            resolve_sender_devices("rank0", **kwargs, rank_device_names=names)


class TestPCPSenderDirectory(IsolatedAsyncioTestCase):
    async def pull_before_publish(self, directory, tid):
        entered = asyncio.Event()

        async def resolve():
            entered.set()
            return await directory.resolve("current", tid, 2)

        task = asyncio.create_task(resolve())
        await asyncio.wait_for(entered.wait(), 2)
        self.assertFalse(task.done())
        return task

    async def test_decoder_first_waits_for_the_bound_physical_sender(self):
        directory = PCPSenderDirectory("current", 8, 4, 30)
        pull = await self.pull_before_publish(directory, "t1")
        directory.publish("current", "t1", 6)
        self.assertEqual(await asyncio.wait_for(pull, 2), 6)
        directory.publish("current", "t1", 6)
        self.assertEqual(await directory.resolve("current", "t1", 2), 6)
        with self.assertRaisesRegex(SenderBindingError, "change the owner"):
            directory.publish("current", "t1", 2)

    async def test_cancel_before_publish_wakes_pulls_without_a_new_owner(self):
        directory = PCPSenderDirectory("current", 8, 4, 30)
        pull = await self.pull_before_publish(directory, "t1")
        directory.retire("current", "t1")
        with self.assertRaisesRegex(SenderBindingError, "not active"):
            await asyncio.wait_for(pull, 2)
        with self.assertRaisesRegex(SenderBindingError, "terminal"):
            directory.publish("current", "t1", 2)

    async def test_old_epoch_completion_does_not_retire_current_transfer(self):
        directory = PCPSenderDirectory("current", 8, 4, 30)
        directory.publish("current", "t1", 5)
        with self.assertRaisesRegex(SenderBindingError, "epoch"):
            directory.retire("old", "t1")
        self.assertEqual(await directory.resolve("current", "t1", 2), 5)

    async def test_decode_only_timeout_releases_its_directory_slot(self):
        directory = PCPSenderDirectory("current", 8, 1, 30)
        with self.assertRaisesRegex(SenderBindingError, "Timed out"):
            await directory.resolve("current", "only-decode", 0)
        directory.publish("current", "next", 3)
        self.assertEqual(await directory.resolve("current", "next", 2), 3)

    async def test_retired_entries_live_for_the_retry_horizon(self):
        now = 100.0
        directory = PCPSenderDirectory("current", 8, 1, 30, clock=lambda: now)
        directory.publish("current", "t1", 1)
        directory.retire("current", "t1")
        for tick in (110.0, 129.0):
            now = tick
            with self.assertRaisesRegex(SenderBindingError, "admission exhausted"):
                directory.publish("current", "t2", 2)
            with self.assertRaisesRegex(SenderBindingError, "not active"):
                await directory.resolve("current", "t1", 2)
        now = 130.0
        directory.publish("current", "t2", 2)
        self.assertEqual(await directory.resolve("current", "t2", 2), 2)

    async def test_close_wakes_pending_pulls_and_rejects_new_announcements(self):
        directory = PCPSenderDirectory("current", 8, 4, 30)
        pull = await self.pull_before_publish(directory, "t1")
        directory.close()
        with self.assertRaisesRegex(SenderBindingError, "not active"):
            await asyncio.wait_for(pull, 2)
        with self.assertRaisesRegex(SenderBindingError, "epoch"):
            directory.publish("current", "t2", 1)


class TestPCPWriterClaim(IsolatedAsyncioTestCase):
    async def test_duplicate_cannot_open_another_writer_or_complete_live_failure(self):
        directory = PCPSenderDirectory("current", 8, 4, 30)
        directory.publish("current", "t1", 5)
        self.assertEqual(await directory.claim("current", "t1", 1), 5)
        with self.assertRaisesRegex(WriterUnsettledError, "has not settled"):
            await directory.claim("current", "t1", 0.05)
        directory.retire("current", "t1")
        with self.assertRaisesRegex(SenderBindingError, "not active"):
            await directory.claim("current", "t1", 1)


class TestPCPRelayLedger(TestCase):
    def test_split_reply_finishes_only_when_all_physical_writers_settle(self):
        ledger = PCPRelayLedger("current", {"a": 0, "b": 0, "c": 4})
        self.assertEqual(
            ledger.record("current", 0, ok=("a",)), PCPRelayReply(("a",), (), False)
        )
        self.assertEqual(
            ledger.record("current", 4, failed=("c",), terminal=True),
            PCPRelayReply((), ("c",), False),
        )
        self.assertEqual(
            ledger.record("current", 0, ok=("b",), terminal=True),
            PCPRelayReply(("b",), (), True),
        )
        self.assertEqual(
            ledger.record("current", 4, failed=("c",), terminal=True),
            PCPRelayReply((), (), False),
        )

    def test_bad_owner_or_unsettled_terminal_has_no_partial_effects(self):
        ledger = PCPRelayLedger("current", {"a": 0, "b": 0, "c": 4})
        with self.assertRaisesRegex(SenderBindingError, "epoch"):
            ledger.record("old", 0, ok=("a",))
        with self.assertRaisesRegex(SenderBindingError, "membership"):
            ledger.record("current", 0, ok=("a", "c"))
        with self.assertRaisesRegex(SenderBindingError, "without settling"):
            ledger.record("current", 0, ok=("a",), terminal=True)
        self.assertEqual(ledger.record("current", 0, ok=("a",)).ok, ("a",))
        with self.assertRaisesRegex(SenderBindingError, "settled request outcome"):
            ledger.record("current", 0, failed=("a",))


def test_async_writer_uses_the_committed_step_before_later_work():
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.pcp_sender import (
        PCPWriterHistory,
    )

    history = PCPWriterHistory[str](2)
    history.record(1, ("a", "b"), "fence1")
    history.record(2, ("b", "c"), "fence2")
    assert history.lookup({"a": 1}) == "fence1"
    assert history.lookup({"b": 2}) == "fence2"
    assert history.lookup({"a": 1, "c": 2}) == "fence2"
    assert history.lookup({"a": 1, "b": 2}) == "fence2"
    # An older write for this same ID cannot satisfy the later write.
    assert history.lookup({"b": 1}) is None
    assert history.lookup({"b": 2, "x": 2}) is None
    assert history.lookup({"a": 0}) is None
    assert history.lookup({}) is None
    assert history.lookup({"a": 3}) is None
    history.record(0, (), "no_forward")
    assert history.lookup({"a": 1}) == "fence1"
    history.record(3, ("d",), "fence3")
    assert history.lookup({"a": 1}) is None
    assert history.lookup({"d": 3}) == "fence3"


def test_async_writer_rejects_duplicate_or_reversed_steps():
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.pcp_sender import (
        PCPWriterHistory,
    )

    history = PCPWriterHistory[str](2)
    history.record(8, ("a",), "old")
    history.record(8, ("a",), "ambiguous")
    assert history.lookup({"a": 8}) is None
    history.record(9, ("b",), "new")
    assert history.lookup({"b": 9}) == "new"
    history.record(7, ("c",), "stale")
    assert history.lookup({"b": 9}) is None
    assert history.lookup({"c": 7}) is None


def test_async_writer_requires_a_complete_retired_batch():
    from vllm.v1.core.sched.output import KVConnectorBlockState, SchedulerOutput

    batch = SchedulerOutput.make_empty()
    batch.num_scheduled_tokens = {"live": 19}
    batch.total_num_scheduled_tokens = 19
    blocks = {"live": ([31, 12],)}
    batch.kv_connector_block_state = KVConnectorBlockState(
        req_ids=set(blocks),
        resolve_block_ids=blocks.__getitem__,
        boundary_state_offloads={},
        writer_step=8,
    )
    meta = MooncakeConnectorMetadata()
    meta.set_pcp_writers(batch)
    assert meta.pcp_writer_step == 8
    assert meta.pcp_writers == ("live",)
    meta.reqs_to_send = {
        "a": ("ta", [[3], [4]]),
        "new": ("tn", []),
        "empty": ("te", [[], []]),
    }
    meta.reqs_without_blocks.add("empty")
    assert meta.committed_writes() == {}
    meta.pcp_terminal_steps["a"] = 7
    assert meta.committed_writes() == {"a": 7}
    meta.reqs_to_send["other"] = ("to", [[5]])
    assert meta.committed_writes() == {}
    meta.pcp_terminal_steps["other"] = 6
    assert meta.committed_writes() == {"a": 7, "other": 6}
    meta.reqs_to_send["live"] = ("tl", [[31, 12]])
    meta.pcp_terminal_steps["live"] = 7
    assert meta.committed_writes() == {}


def test_prefetched_receipts_wait_for_matching_terminal_bind():
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.pcp_sender import (
        PCPWriterHistory,
    )

    history = PCPWriterHistory[str](2)
    history.record(7, ("a", "b"), "first")
    history.record(8, ("b", "c"), "second")
    assert history.reserve({"b": 7}) is None
    assert history.reserve({"a": 7, "b": 9}) is None
    assert history.reserve({"a": 7}) == "first"
    assert history.reserve({"a": 7, "b": 8}) is None
    assert history.reserve({"b": 8, "c": 8}) == "second"
    # The old GPU event can expire before the terminal command is bound.
    history.record(9, ("next",), "third")
    arrived = {"a", "b", "unrelated"}
    history.filter_completions(arrived)
    assert arrived == {"unrelated"}
    assert history.bind({"a": 8}) == set()
    assert history.bind({}) == set()
    assert history.bind({"a": 7}) == {"a"}
    ready = set()
    history.filter_completions(ready)
    assert ready == {"a"}
    assert history.bind({"a": 7}) == set()
    assert history.bind({"b": 8, "c": 8}) == {"b", "c"}
    late = {"c"}
    history.filter_completions(late)
    assert late == {"b", "c"}
    empty = set()
    history.filter_completions(empty)
    assert not empty


def test_committed_send_preserves_layout_without_publishing_other_work():
    meta = MooncakeConnectorMetadata()
    meta.scheduler_transfer_group_ids = (0, 2)
    meta.reqs_to_send.update(
        finished=("wire-a", [[2, 3], [4, 5, 6, 7]]),
        initial=("wire-b", []),
        empty=("wire-c", [[], []]),
    )
    meta.reqs_without_blocks.add("empty")
    meta.pcp_terminal_steps["finished"] = 17
    required = meta.committed_writes()
    assert required == {"finished": 17}
    early = meta.terminal_sends(required)
    assert early.scheduler_transfer_group_ids == (0, 2)
    assert early.reqs_to_send == {"finished": ("wire-a", [[2, 3], [4, 5, 6, 7]])}
    assert not early.reqs_without_blocks
    assert set(meta.reqs_to_send) == {"finished", "initial", "empty"}
