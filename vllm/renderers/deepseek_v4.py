# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from contextvars import copy_context
from functools import partial
from time import perf_counter

from vllm.config import VllmConfig
from vllm.inputs import TextPrompt, TokensPrompt
from vllm.logger import init_logger
from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    ConversationMessage,
    parse_chat_messages,
    parse_chat_messages_async,
)
from vllm.tokenizers.deepseek_v4 import DeepseekV4Tokenizer
from vllm.utils.async_utils import make_async

from .base import BaseRenderer
from .inputs import DictPrompt
from .inputs.preprocess import parse_dec_only_prompt
from .params import ChatParams, TokenizeParams
from .prefix_token_cache import (
    LOG_PREFIX_TOKEN_CACHE_TIMING,
    PREFIX_TOKEN_CACHE_ENABLED,
    PrefixCacheText,
)

logger = init_logger(__name__)

_FIM_BEGIN = "<｜fim▁begin｜>"
_FIM_HOLE = "<｜fim▁hole｜>"
_FIM_END = "<｜fim▁end｜>"


class DeepseekV4Renderer(BaseRenderer[DeepseekV4Tokenizer]):
    def __init__(
        self,
        config: VllmConfig,
        tokenizer: DeepseekV4Tokenizer | None,
    ) -> None:
        super().__init__(config, tokenizer)

        self._apply_chat_template_async = make_async(
            self._apply_chat_template, executor=self._executor
        )

    def _apply_chat_template(self, *args, **kwargs):
        return self.get_tokenizer().apply_chat_template(*args, **kwargs), None

    def _build_prompt(self, rendered, mm_data, mm_uuids) -> DictPrompt:
        prompt_raw, image_order = rendered
        prompt = parse_dec_only_prompt(prompt_raw)
        if image_order is not None:
            for items in (mm_data, mm_uuids):
                if items is not None and "image" in items:
                    if image_order:
                        items["image"] = [items["image"][i] for i in image_order]
                    else:
                        del items["image"]
        if mm_data:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids:
            prompt["multi_modal_uuids"] = mm_uuids
        return prompt

    def render_completion_suffix(self, prompt: str, suffix: str) -> str | None:
        return f"{_FIM_BEGIN}{prompt}{_FIM_HOLE}{suffix}{_FIM_END}"

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        conversation, mm_data, mm_uuids = parse_chat_messages(
            messages,
            self.model_config,
            content_format="openai",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )

        rendered = self._apply_chat_template(
            conversation=conversation,
            messages=messages,
            **params.get_apply_chat_template_kwargs(),
        )

        return conversation, self._build_prompt(rendered, mm_data, mm_uuids)

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        conversation, mm_data, mm_uuids = await parse_chat_messages_async(
            messages,
            self.model_config,
            content_format="openai",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )

        rendered = await self._apply_chat_template_async(
            conversation=conversation,
            messages=messages,
            **params.get_apply_chat_template_kwargs(),
        )

        return conversation, self._build_prompt(rendered, mm_data, mm_uuids)


class DeepseekV41Renderer(DeepseekV4Renderer):
    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        if PREFIX_TOKEN_CACHE_ENABLED or LOG_PREFIX_TOKEN_CACHE_TIMING:
            self._apply_chat_template_async = self._submit_chat_template

    def _submit_chat_template(self, **kwargs):
        apply = partial(self._apply_chat_template, **kwargs)
        if LOG_PREFIX_TOKEN_CACHE_TIMING:
            queued = perf_counter()

            def timed_apply():
                logger.info(
                    "DSV41 render executor wait_ms=%.3f",
                    (perf_counter() - queued) * 1_000,
                )
                return self._apply_chat_template(**kwargs)

            apply = timed_apply

        run = partial(copy_context().run, apply)
        return asyncio.get_running_loop().run_in_executor(self._executor, run)

    def _tokenize_prompt(
        self, prompt: TextPrompt, params: TokenizeParams
    ) -> TokensPrompt:
        started = perf_counter() if LOG_PREFIX_TOKEN_CACHE_TIMING else 0.0
        tagged = prompt["prompt"]
        ids = None
        if isinstance(tagged, PrefixCacheText):
            text = prompt["prompt"] = str(tagged)
            if (
                not params.add_special_tokens
                and params.truncate_prompt_tokens is None
                and not params.return_token_offsets
                and not params.do_lower_case
                and not prompt.get("multi_modal_data")
                and not prompt.get("multi_modal_uuids")
                and tagged.cache.applies(text)
            ):
                # The common post-tokenization checks enforce the exact token
                # limit. Keep the verified IDs to avoid a second encode.
                ids = tagged.cache.encode(
                    text, tagged.scope, max_tokens=params.max_input_tokens
                )
        result = (
            self._build_tokens_prompt(ids, prompt)
            if ids is not None
            else super()._tokenize_prompt(prompt, params)
        )
        if LOG_PREFIX_TOKEN_CACHE_TIMING:
            logger.info(
                "DSV41 tokenize chars=%d tokens=%d cache_path=%s tokenize_ms=%.3f",
                len(prompt["prompt"]),
                len(result["prompt_token_ids"]),
                ids is not None,
                (perf_counter() - started) * 1_000,
            )
        return result

    def _apply_chat_template(self, *args, **kwargs):
        image_order: list[int] = []
        kwargs["image_order"] = image_order
        prompt_raw = self.get_tokenizer().apply_chat_template(*args, **kwargs)
        return prompt_raw, image_order
