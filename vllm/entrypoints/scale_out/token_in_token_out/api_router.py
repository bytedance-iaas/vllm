# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import asyncio
import json
from collections.abc import Awaitable, Callable
from http import HTTPStatus
from typing import Any

import msgspec
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field

from vllm.engine.protocol import EngineClient
from vllm.entrypoints.serve.tokenize.serving import ServingTokenization
from vllm.entrypoints.serve.utils.api_utils import (
    load_aware_call,
    validate_json_request,
    with_cancellation,
)
from vllm.logger import init_logger

from ...serve.engine.protocol import ErrorResponse
from .protocol import (
    GenerateRequest,
    GenerateResponseBase,
)
from .serving import ServingTokens

logger = init_logger(__name__)


def tokenization(request: Request) -> ServingTokenization:
    return request.app.state.serving_tokenization


def generate_tokens(request: Request) -> ServingTokens | None:
    return request.app.state.serving_tokens


def engine_client(request: Request) -> EngineClient:
    return request.app.state.engine_client


class _TokenRequest(Request):
    """Decode long token arrays once, leaving schema validation to FastAPI."""

    async def json(self) -> Any:
        if not hasattr(self, "_json"):
            body = await self.body()
            try:
                self._json = msgspec.json.decode(body)
            except (msgspec.DecodeError, RecursionError, OverflowError):
                # Preserve Starlette's accepted encodings and FastAPI's JSON
                # error locations for inputs outside the fast decoder's subset.
                return await super().json()
        return self._json


class _GenerateRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Awaitable[Response]]:
        handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            return await handler(_TokenRequest(request.scope, request.receive))

        return handle


router = APIRouter()


@with_cancellation
@load_aware_call
async def generate(request: GenerateRequest, raw_request: Request):
    handler = generate_tokens(raw_request)
    if handler is None:
        raise NotImplementedError("The model does not support generate tokens API")

    generator = await handler.serve_tokens(request, raw_request)

    if isinstance(generator, ErrorResponse):
        return JSONResponse(
            content=generator.model_dump(), status_code=generator.error.code
        )

    elif isinstance(generator, GenerateResponseBase):
        return JSONResponse(content=generator.model_dump())

    return StreamingResponse(content=generator, media_type="text/event-stream")


router.add_api_route(
    "/inference/v1/generate",
    generate,
    methods=["POST"],
    route_class_override=_GenerateRoute,
    dependencies=[Depends(validate_json_request)],
    responses={
        HTTPStatus.OK.value: {"content": {"text/event-stream": {}}},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.NOT_FOUND.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)


class PDLeaseQuery(BaseModel):
    transfer_id: str | None = Field(default=None, min_length=1, max_length=128)
    epoch: str | None = Field(default=None, min_length=1, max_length=256)
    rank: int | None = Field(default=None, ge=0)
    cancel: bool = False
    producer_epoch: str | None = Field(default=None, min_length=1, max_length=256)


@router.post("/inference/v1/pd_lease_state")
async def pd_lease_state(query: PDLeaseQuery, raw_request: Request):
    if query.cancel and (query.epoch is None or query.transfer_id is None):
        raise HTTPException(400, "Cancelling requires a bound epoch and transfer ID")
    query_engine = getattr(engine_client(raw_request), "pd_lease_state", None)
    if query_engine is None:
        raise HTTPException(501, "This engine does not expose PD lease state")
    return await query_engine(
        query.transfer_id,
        query.epoch if query.cancel else None,
        query.rank,
        query.producer_epoch,
    )


class PDPageHoldQuery(BaseModel):
    transfer_id: str = Field(min_length=1, max_length=128)
    epoch: str = Field(min_length=1, max_length=256)
    rank: int = Field(ge=0)
    token_horizon: int | None = Field(default=None, gt=0)
    producer_epoch: str | None = Field(default=None, min_length=1, max_length=256)


@router.post(
    "/inference/v1/pd_page_hold", dependencies=[Depends(validate_json_request)]
)
async def pd_page_hold(query: PDPageHoldQuery, raw_request: Request):
    hold = getattr(engine_client(raw_request), "pd_page_hold", None)
    if hold is None:
        raise HTTPException(501, "This engine does not support owner page holds")
    return await hold(
        query.rank,
        query.transfer_id,
        query.epoch,
        query.token_horizon,
        query.producer_epoch,
    )


abort_router = APIRouter()


async def abort_requests(raw_request: Request):
    """Abort one or more requests. To be used in a
    Disaggregated Everything setup.
    """
    try:
        body = await raw_request.json()
    except json.JSONDecodeError as e:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"JSON decode error: {e}",
        ) from e
    request_ids = body.get("request_ids")
    if request_ids is None:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="Missing 'request_ids' in request body",
        )
    # Abort requests in background
    asyncio.create_task(engine_client(raw_request).abort(request_ids))
    return Response(status_code=200)


# Under the `/inference` prefix, so `--api-key` guards it.
router.add_api_route("/inference/v1/abort_requests", abort_requests, methods=["POST"])
# Unauthenticated legacy path, kept for existing `--tokens-only` deployments.
abort_router.add_api_route("/abort_requests", abort_requests, methods=["POST"])


def attach_router(app: FastAPI):
    app.include_router(router)
    if not getattr(app.state.args, "tokens_only", False):
        return
    # The RLHF dev router registers its own /abort_requests first. Registering
    # this one too would only add a shadowed route with a duplicate operation ID.
    has_abort_route = any(
        getattr(route, "path", None) == "/abort_requests" for route in app.routes
    )
    if not has_abort_route:
        app.include_router(abort_router)
