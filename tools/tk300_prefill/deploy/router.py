# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route concurrent Mooncake submissions from a single DP8 producer to DP32."""

import asyncio
import time
from contextlib import asynccontextmanager
from itertools import count
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from starlette.background import BackgroundTask

PREFILL_DP = 8
DECODE_DP = 32


def producer_ids(data):
    """Require one TP1/PP1 registration per rank from the same Prefill run."""
    if not isinstance(data, dict) or set(data) != {str(i) for i in range(PREFILL_DP)}:
        raise ValueError("Incomplete Prefill registration")
    ids = {}
    epochs = set()
    for rank in range(PREFILL_DP):
        info = data[str(rank)]
        workers = info["worker_addr"]
        address = workers["0"]["0"]
        if (
            not isinstance(address, str)
            or not address
            or workers != {"0": {"0": address}}
        ):
            raise ValueError("Expected one worker per producer")
        identity = info["engine_id"]
        suffix = f"_dp{rank}"
        if not isinstance(identity, str) or not identity.endswith(suffix):
            raise ValueError("Incorrect producer rank")
        epochs.add(identity.removesuffix(suffix))
        ids[rank] = identity
    if len(epochs) != 1 or "" in epochs:
        raise ValueError("Mixed Prefill registrations")
    return ids


def forward(response, headers=None):
    return Response(
        content=response.content,
        status_code=response.status_code,
        media_type=response.headers.get("content-type"),
        headers=headers,
    )


def create_app(*, prefill, decode, bootstrap, timeout, max_tokens):
    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=5),
            limits=httpx.Limits(
                max_connections=None, max_keepalive_connections=128, keepalive_expiry=2
            ),
            trust_env=False,
        ) as client:
            app.state.client = client
            app.state.routes = count()
            app.state.lock = asyncio.Lock()
            app.state.expires = 0
            yield

    app = FastAPI(lifespan=lifespan)

    async def producers():
        state = app.state
        async with state.lock:
            if time.monotonic() >= state.expires:
                try:
                    response = await state.client.get(bootstrap + "/query", timeout=3)
                    response.raise_for_status()
                    state.ids = producer_ids(response.json())
                except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
                    raise HTTPException(503, "Mooncake Prefill is not ready") from error
                state.expires = time.monotonic() + 2
            return state.ids

    @app.get("/health")
    async def health():
        try:
            results = await asyncio.gather(
                app.state.client.get(prefill + "/health", timeout=2),
                app.state.client.get(decode + "/health", timeout=2),
            )
            for result in results:
                result.raise_for_status()
            await producers()
        except (httpx.HTTPError, HTTPException):
            return Response(status_code=503)
        return Response(status_code=200)

    @app.get("/runtime-info")
    async def runtime_info():
        ids = await producers()
        return {
            "prefill_runtime": "servingkit-dp8",
            "tensor_parallel_size": 1,
            "data_parallel_size": PREFILL_DP,
            "prefill_context_parallel_size": 1,
            "max_num_batched_tokens": max_tokens,
            "decode_ranks": DECODE_DP,
            "producer_engine_id": ids[0],
            "producer_engine_ids": ids,
            "producer_engine_epoch": ids[0].removesuffix("_dp0"),
        }

    @app.get("/v1/models")
    async def models():
        try:
            return forward(await app.state.client.get(decode + "/v1/models"))
        except httpx.RequestError as error:
            raise HTTPException(502, "Decode is unreachable") from error

    @app.post("/v1/completions")
    @app.post("/v1/chat/completions")
    async def completions(request: Request):
        try:
            payload = await request.json()
        except ValueError as error:
            raise HTTPException(400, "Expected JSON") from error
        if not isinstance(payload, dict) or payload.get("n", 1) != 1:
            raise HTTPException(400, "Expected a JSON object with n=1")
        ids = await producers()
        route = next(app.state.routes)
        p_rank, d_rank = route % PREFILL_DP, route % DECODE_DP
        headers = {"X-Prefill-DP-Rank": str(p_rank), "X-Decode-DP-Rank": str(d_rank)}
        transfer_id = f"pd-{uuid4().hex}"
        prompt = dict(
            payload, stream=False, max_tokens=1, min_tokens=1, ignore_eos=True
        )
        for key in ("stream_options", "stop", "stop_token_ids"):
            prompt.pop(key, None)
        if "max_completion_tokens" in prompt:
            prompt["max_completion_tokens"] = 1
        prompt["kv_transfer_params"] = {
            "do_remote_decode": True,
            "do_remote_prefill": False,
            "transfer_id": transfer_id,
        }
        payload["kv_transfer_params"] = {
            "do_remote_decode": False,
            "do_remote_prefill": True,
            "remote_bootstrap_addr": bootstrap,
            "remote_engine_id": ids[p_rank],
            "transfer_id": transfer_id,
        }

        client = app.state.client
        path = request.url.path
        upstream = client.build_request(
            "POST",
            decode + path,
            json=payload,
            headers={"X-data-parallel-rank": str(d_rank)},
        )
        # Decode can start waiting for the transfer while Prefill is computing.
        task = asyncio.create_task(client.send(upstream, stream=True))
        streaming = False
        try:
            result = await client.post(
                prefill + path,
                json=prompt,
                headers={"X-data-parallel-rank": str(p_rank)},
            )
            if not result.is_success:
                return forward(result, headers)
            response = await task
            if not payload.get("stream") or not response.is_success:
                await response.aread()
                return forward(response, headers)
            streaming = True
            return StreamingResponse(
                response.aiter_bytes(),
                status_code=response.status_code,
                media_type=response.headers.get("content-type"),
                headers=headers,
                background=BackgroundTask(response.aclose),
            )
        except httpx.RequestError as error:
            raise HTTPException(502, "P/D upstream is unreachable") from error
        finally:
            if not streaming:
                task.cancel()
                (result,) = await asyncio.gather(task, return_exceptions=True)
                if isinstance(result, httpx.Response):
                    await result.aclose()

    return app
