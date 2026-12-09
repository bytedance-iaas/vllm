# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import Mock

import torch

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


def test_early_publication_consumes_the_preceding_step_writer_fence(monkeypatch):
    created = []

    def event():
        result = Mock()
        created.append(result)
        return result

    monkeypatch.setattr(torch.cuda, "Event", event)
    connector = object.__new__(MooncakeConnector)
    connector.connector_worker = SimpleNamespace(is_sender_worker=True)
    connector._fence_pcp_saves = True
    connector._publish_with_previous_fence = True
    connector._previous_writer_fence = None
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
    connector.wait_for_save()
    assert len(created) == 2
    created[1].record.assert_called_once()
    connector._publish_saves.assert_called_once_with(created[0])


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
