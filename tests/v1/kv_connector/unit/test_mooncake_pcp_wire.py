# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import time
from unittest import IsolatedAsyncioTestCase
from uuid import uuid4

import msgspec
import zmq
import zmq.asyncio

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeXferMetadata,
    MooncakeXferResponse,
    MooncakeXferResponseStatus,
    _TimedSend,
)
from vllm.utils.network_utils import make_zmq_socket


class TestPCPWire(IsolatedAsyncioTestCase):
    async def test_timed_send_keeps_executor_result_and_descriptor_identity(self):
        src, dst, lengths = [1024], [2048], [512]
        calls = []

        def send(session, source, destination, sizes):
            calls.append((time.monotonic_ns(), session, source, destination, sizes))
            return -7

        op = _TimedSend(send)
        submit = time.monotonic_ns()
        ret = await asyncio.to_thread(op, "peer", src, dst, lengths)
        done = time.monotonic_ns()
        self.assertEqual(ret, -7)
        [(started, session, source, destination, sizes)] = calls
        self.assertEqual(session, "peer")
        self.assertIs(source, src)
        self.assertIs(destination, dst)
        self.assertIs(sizes, lengths)
        self.assertTrue(submit <= op.start_ns <= started <= op.end_ns <= done)

    async def test_timed_send_preserves_executor_error(self):
        failure = RuntimeError("transfer failed")

        def send(*args):
            raise failure

        op = _TimedSend(send)
        with self.assertRaises(RuntimeError) as caught:
            await asyncio.to_thread(op, "peer", [], [], [])
        self.assertIs(caught.exception, failure)
        self.assertTrue(0 < op.start_ns <= op.end_ns <= time.monotonic_ns())

    async def test_split_metadata_and_terminal_reply_round_trip_on_local_ipc(self):
        metadata = MooncakeXferMetadata(
            remote_hostname="127.0.0.1",
            remote_port=30200,
            remote_tp_size=1,
            remote_tp_rank=0,
            req_blocks={"a": ("transfer1", [[4, 5]]), "b": ("transfer2", [[6]])},
            kv_caches_base_addr=[4096],
            block_lens=[128],
            kv_block_lens=[128],
        )
        subset = msgspec.structs.replace(
            metadata, req_blocks={"b": metadata.req_blocks["b"]}
        )
        reply = MooncakeXferResponse(
            status=MooncakeXferResponseStatus.FINISH, ok_reqs=["b"]
        )
        context = zmq.asyncio.Context()
        owner = context.socket(zmq.ROUTER)
        address = f"ipc://@vllm-mooncake-pcp-test-{uuid4().hex}"
        try:
            owner.bind(address)
            with make_zmq_socket(
                context, address, zmq.DEALER, bind=False, linger=0
            ) as relay:
                await asyncio.wait_for(relay.send(msgspec.msgpack.encode(subset)), 2)
                identity, raw = await asyncio.wait_for(owner.recv_multipart(), 2)
                received = msgspec.msgpack.decode(raw, type=MooncakeXferMetadata)
                self.assertEqual(received.req_blocks, {"b": ("transfer2", [[6]])})
                self.assertEqual(
                    received.kv_caches_base_addr, metadata.kv_caches_base_addr
                )
                self.assertEqual(
                    (received.remote_tp_size, received.remote_pp_size), (1, 1)
                )
                await asyncio.wait_for(
                    owner.send_multipart((identity, msgspec.msgpack.encode(reply))), 2
                )
                result = msgspec.msgpack.decode(
                    await asyncio.wait_for(relay.recv(), 2), type=MooncakeXferResponse
                )
                self.assertEqual(
                    (result.status, result.ok_reqs),
                    (MooncakeXferResponseStatus.FINISH, ["b"]),
                )
        finally:
            owner.close(linger=0)
            context.term()
        self.assertEqual(set(metadata.req_blocks), {"a", "b"})
