# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from http import HTTPStatus

from fastapi import APIRouter, Depends, Request
from starlette.responses import Response

from vllm.entrypoints.anthropic.protocol import AnthropicMessagesRequest
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.utils.api_utils import (
    create_json_response,
    validate_json_request,
)
from vllm.logger import init_logger
from vllm.renderers.deepseek_v4 import DeepseekV41Renderer
from vllm.renderers.prefix_token_cache import (
    PREFIX_TOKEN_CACHE_ENABLED,
    prefix_token_cache_principal,
)
from vllm.renderers.render_stage_timing import (
    RENDER_STAGE_HEADERS,
    RenderStageTiming,
    render_stage_timing,
)
from vllm.v1.observability.level import ObsLevel, runtime_allows

from ..token_in_token_out.protocol import GenerateRequest
from .serving import ServingRender

logger = init_logger(__name__)

router = APIRouter()


def render(request: Request) -> ServingRender | None:
    return getattr(request.app.state, "serving_render", None)


@router.post(
    "/v1/chat/completions/render",
    dependencies=[Depends(validate_json_request)],
    response_model=GenerateRequest,
    responses={
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.NOT_FOUND.value: {"model": ErrorResponse},
        HTTPStatus.NOT_IMPLEMENTED.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
async def render_chat_completion(request: ChatCompletionRequest, raw_request: Request):
    handler = render(raw_request)
    if handler is None:
        raise NotImplementedError(
            "The model does not support Chat Completions Render API"
        )

    if (
        RENDER_STAGE_HEADERS
        and runtime_allows(ObsLevel.L2_STAGE)
        and isinstance(handler.online_renderer.renderer, DeepseekV41Renderer)
    ):
        timing = RenderStageTiming()
        token = render_stage_timing.set(timing)
        try:
            response = await _render_chat_completion(handler, request, raw_request)
        finally:
            render_stage_timing.reset(token)
        if response.status_code == HTTPStatus.OK:
            response.headers.update(timing.headers())
        return response
    return await _render_chat_completion(handler, request, raw_request)


async def _render_chat_completion(
    handler: ServingRender, request: ChatCompletionRequest, raw_request: Request
) -> Response:
    principal = getattr(raw_request.state, "vllm_authenticated_api_key", None)
    if (
        PREFIX_TOKEN_CACHE_ENABLED
        and principal is not None
        and request.truncate_prompt_tokens is None
    ):
        reset = prefix_token_cache_principal.set((principal, request.model))
        try:
            result = await handler.render_chat_request(request, raw_request)
        finally:
            prefix_token_cache_principal.reset(reset)
    else:
        result = await handler.render_chat_request(request, raw_request)
    return create_json_response(result)


@router.post(
    "/v1/messages/render",
    dependencies=[Depends(validate_json_request)],
    response_model=GenerateRequest,
    responses={
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.NOT_FOUND.value: {"model": ErrorResponse},
        HTTPStatus.NOT_IMPLEMENTED.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
async def render_messages(request: AnthropicMessagesRequest, raw_request: Request):
    handler = render(raw_request)
    if handler is None:
        raise NotImplementedError("The model does not support Messages Render API")

    result = await handler.render_messages_request(request, raw_request)

    return create_json_response(result)


@router.post(
    "/v1/completions/render",
    dependencies=[Depends(validate_json_request)],
    response_model=list[GenerateRequest],
    responses={
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.NOT_FOUND.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
async def render_completion(request: CompletionRequest, raw_request: Request):
    handler = render(raw_request)
    if handler is None:
        raise NotImplementedError("The model does not support Completions Render API")

    result = await handler.render_completion_request(request, raw_request)

    return create_json_response(result)


@router.post(
    "/v1/responses/render",
    dependencies=[Depends(validate_json_request)],
    response_model=GenerateRequest,
    responses={
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.NOT_FOUND.value: {"model": ErrorResponse},
        HTTPStatus.NOT_IMPLEMENTED.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
async def render_responses(request: ResponsesRequest, raw_request: Request):
    handler = render(raw_request)
    if handler is None:
        raise NotImplementedError("The model does not support Responses Render API")

    result = await handler.render_responses_request(request)
    return create_json_response(result)
