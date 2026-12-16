# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
from time import perf_counter
from typing import Any

import regex as re
from transformers import TokenizersBackend

from vllm.logger import init_logger
from vllm.renderers.chat_utils import ChatCompletionMessageParam
from vllm.renderers.prefix_token_cache import (
    LOG_PREFIX_TOKEN_CACHE_TIMING,
    PREFIX_TOKEN_CACHE_ENABLED,
    PrefixCacheText,
    PrefixTokenCache,
    prefix_token_cache_principal,
)

from .deepseek_v41_encoding import (
    IMAGE_PLACEHOLDER,
    REASONING_EFFORT_MAPPINGS,
    encode_messages,
)
from .hf import HfTokenizer, get_cached_tokenizer
from .protocol import TokenizerLike

logger = init_logger(__name__)
_ESCAPED_MARKER = re.compile(r"[]|&lt;(?:[｜|]|/?think&gt;)")


def _cacheable_text(messages: list[dict[str, Any]], cache: PrefixTokenCache) -> bool:
    for message in messages:
        if message["role"] not in ("system", "developer", "user", "assistant") or (
            message["_image_indices"]
            or message.get("tools")
            or message.get("tool_calls")
            or message.get("content_blocks")
            or message.get("updated_tools")
            or message.get("task")
        ):
            return False
        for key in ("content", "reasoning_content"):
            text = message.get(key)
            if text is not None and (
                not isinstance(text, str)
                or _ESCAPED_MARKER.search(text)
                or cache.contains_added_token(text)
            ):
                return False
    return True


def _reject_image_placeholder(text: Any) -> None:
    if isinstance(text, str) and IMAGE_PLACEHOLDER in text:
        raise ValueError(
            f"Message text contains image special token {IMAGE_PLACEHOLDER!r}; "
            "provide images as image content parts."
        )


def _normalize_messages(
    messages: list[ChatCompletionMessageParam],
) -> list[dict[str, Any]]:
    # vLLM additions to the reference: Responses API part types, image_pil,
    # and ValueError (400) instead of the reference's asserts.
    result = [dict(message) for message in copy.deepcopy(messages)]
    image_idx = 0
    for message in result:
        image_indices = message["_image_indices"] = []
        role = message.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError(f"Invalid role: {role}")
        if "reasoning" in message:
            message["reasoning_content"] = message["reasoning"]
        _reject_image_placeholder(message.get("reasoning_content"))
        content = message.get("content")
        if isinstance(content, str):
            _reject_image_placeholder(content)
        elif isinstance(content, list):
            parts = []
            for block in content:
                part_type = block.get("type")
                if part_type in ("text", "input_text", "output_text"):
                    _reject_image_placeholder(block.get("text"))
                    parts.append(block.get("text", ""))
                elif part_type in ("image_url", "input_image", "image_pil"):
                    parts.append(IMAGE_PLACEHOLDER)
                    image_indices.append(image_idx)
                    image_idx += 1
                else:
                    raise ValueError(
                        "DeepSeek V4.1 supports text and image content only; "
                        f"got {part_type!r}"
                    )
            message["content"] = "\n\n".join(parts)
    return result


def get_deepseek_v41_tokenizer(tokenizer: HfTokenizer) -> HfTokenizer:
    """Wrap an HF tokenizer with the V4.1 prompt encoder."""
    wrapped = copy.copy(tokenizer)
    added_vocab = tokenizer.get_added_vocab()
    cache = (
        PrefixTokenCache.maybe_create(tokenizer) if PREFIX_TOKEN_CACHE_ENABLED else None
    )

    class _DeepseekV41Tokenizer(tokenizer.__class__):  # type: ignore
        def apply_chat_template(
            self,
            messages: list[ChatCompletionMessageParam],
            tools: list[dict[str, Any]] | None = None,
            image_order: list[int] | None = None,
            **kwargs,
        ) -> str | list[int]:
            started = perf_counter() if LOG_PREFIX_TOKEN_CACHE_TIMING else 0.0
            # The generic renderer's conversation has already flattened text
            # parts with '\n'. V4.1 encodes the original messages with '\n\n'.
            conversation = _normalize_messages(messages)
            if tools:
                system = next((m for m in conversation if m["role"] == "system"), None)
                if system is None:
                    system = {"role": "system", "content": ""}
                    conversation.insert(0, system)
                system["tools"] = tools

            thinking = bool(kwargs.get("thinking") or kwargs.get("enable_thinking"))
            if "thinking" not in kwargs and "enable_thinking" not in kwargs:
                thinking = True
            effort = kwargs.get("reasoning_effort")
            if effort == "none":
                thinking = False
                effort = None
            if effort is None:
                effort = "high"
            if not (
                (type(effort) is int and 1 <= effort <= 100)
                or (isinstance(effort, str) and effort in REASONING_EFFORT_MAPPINGS)
            ):
                raise ValueError(
                    "DeepSeek V4.1 reasoning_effort must be low, high, xhigh, max, "
                    "or an integer within [1, 100] in chat_template_kwargs"
                )

            drop_thinking = kwargs.get("drop_thinking", True)
            prompt = encode_messages(
                conversation,
                thinking_mode="thinking" if thinking else "chat",
                drop_thinking=drop_thinking,
                reasoning_effort=effort,
                image_order=image_order,
            )
            tokenize = kwargs.get("tokenize", True)
            tokenizer_kwargs = {
                key: kwargs[key]
                for key in ("truncation", "max_length")
                if key in kwargs
            }
            templated = perf_counter() if LOG_PREFIX_TOKEN_CACHE_TIMING else 0.0
            principal = prefix_token_cache_principal.get()
            use_cache = (
                cache is not None
                and principal is not None
                and not tokenizer_kwargs
                and not kwargs.get("chat_template")
                and not tools
                and cache.applies(prompt)
                and _cacheable_text(conversation, cache)
            )
            if not tokenize:
                if LOG_PREFIX_TOKEN_CACHE_TIMING:
                    logger.info(
                        "DSV41 template chars=%d template_ms=%.3f",
                        len(prompt),
                        (perf_counter() - started) * 1_000,
                    )
                if use_cache:
                    assert cache is not None and principal is not None
                    return PrefixCacheText(
                        prompt,
                        cache,
                        (principal, thinking, bool(drop_thinking), effort),
                    )
                return prompt

            if use_cache:
                assert cache is not None and principal is not None
                ids = cache.encode(
                    prompt, (principal, thinking, bool(drop_thinking), effort)
                )
            else:
                ids = self.encode(prompt, add_special_tokens=False, **tokenizer_kwargs)
            if LOG_PREFIX_TOKEN_CACHE_TIMING:
                logger.info(
                    "DSV41 render chars=%d tokens=%d cache_path=%s "
                    "template_ms=%.3f tokenize_ms=%.3f",
                    len(prompt),
                    len(ids),
                    use_cache,
                    (templated - started) * 1_000,
                    (perf_counter() - templated) * 1_000,
                )
            return ids

        def num_special_tokens_to_add(self) -> int:
            return len(self.encode(""))

        def get_added_vocab(self) -> dict[str, int]:
            return added_vocab.copy()

        def __reduce__(self):
            return get_deepseek_v41_tokenizer, (tokenizer,)

    _DeepseekV41Tokenizer.__name__ = f"DSV41{tokenizer.__class__.__name__}"
    wrapped.__class__ = _DeepseekV41Tokenizer
    return wrapped


class DeepseekV41Tokenizer(TokenizerLike):
    @classmethod
    def from_pretrained(cls, *args, **kwargs) -> HfTokenizer:
        tokenizer = TokenizersBackend.from_pretrained(*args, **kwargs)
        return get_cached_tokenizer(get_deepseek_v41_tokenizer(tokenizer))
