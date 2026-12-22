# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import json
import os
from collections.abc import Callable
from itertools import chain
from time import perf_counter
from typing import Any

import regex as re
from transformers import TokenizersBackend

from vllm.logger import init_logger
from vllm.renderers.chat_utils import ChatCompletionMessageParam
from vllm.renderers.prefix_token_cache import (
    LOG_PREFIX_TOKEN_CACHE_TIMING,
    PREFIX_TOKEN_CACHE_ENABLED,
    IdOnlyText,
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


# Both alternatives cross an isolated pre-tokenizer split. Restrict neighbours
# to a fixed subset outside the digit and ideograph ranges. A split inside a
# digit run would change the grouping into sets of three.
_IDS_CUT = re.compile(
    r"[0-9][ \n\r\tA-Za-z]|[ \n\r\tA-Za-z][0-9]"
    r"|[一-龥][ \t.,。，\r\nA-Za-z]|[ \t.,。，\r\nA-Za-z][一-龥]"
)


def _can_split_ids(state: dict[str, Any]) -> bool:
    model = state["model"]
    if model["type"] != "BPE" or model.get("dropout") or model.get("fuse_unk"):
        return False
    if state["normalizer"] not in (None, {"type": "Sequence", "normalizers": []}):
        return False
    if (state["post_processor"] or {}).get("type") not in (None, "ByteLevel"):
        return False
    pre = state["pre_tokenizer"] or {}
    if pre.get("type") != "Sequence":
        return False
    pieces = pre["pretokenizers"]
    patterns = [r"\p{N}{1,3}", "[一-龥\u3040-\u309f\u30a0-\u30ff]+"]
    if len(pieces) < len(patterns):
        return False
    for piece, pattern in zip(pieces[:2], patterns, strict=True):
        if piece != {
            "type": "Split",
            "pattern": {"Regex": pattern},
            "behavior": "Isolated",
            "invert": False,
        }:
            return False
    # Later splits operate per region. Neither an added prefix nor a special
    # token spanning a cut may alter a region when encoded independently.
    if any(
        step["type"] != "Split"
        and not (step["type"] == "ByteLevel" and not step["add_prefix_space"])
        for step in pieces[2:]
    ):
        return False
    return not any(
        item["single_word"]
        or item["lstrip"]
        or item["rstrip"]
        or _IDS_CUT.search(item["content"])
        for item in state["added_tokens"]
    )


def _ids_segments(text: str) -> list[str]:
    # Bound the fan-out and leave short strings intact. Never cut an arbitrary
    # number of characters if the next isolated region is far away.
    count = min(16, len(text) // 8192)
    if count < 2:
        return [text]
    parts = []
    start = 0
    for i in range(1, count):
        target = len(text) * i // count
        if target <= start:
            continue
        match = _IDS_CUT.search(text, target)
        if match is None:
            break
        stop = match.start() + 1
        parts.append(text[start:stop])
        start = stop
    parts.append(text[start:])
    return parts


def _make_ids_encoder(tokenizer: HfTokenizer) -> Callable[[str], list[int]] | None:
    """Private, read-only tokenizer for complete text when no offsets are needed."""
    mode = os.getenv("DSV41_FAST_TEXT_IDS")
    if mode not in ("1", "parallel"):
        return None
    from tokenizers import Tokenizer

    backend = getattr(tokenizer, "backend_tokenizer", None)
    if (
        not isinstance(backend, Tokenizer)
        or not hasattr(backend, "encode_batch_fast")
        or getattr(tokenizer, "split_special_tokens", False)
    ):
        return None
    # HF changes truncation and padding per call. Sharing the live instance
    # would let concurrent requests change the encoding of this prompt.
    serialized = backend.to_str()
    parallel = mode == "parallel" and _can_split_ids(json.loads(serialized))
    encoder = Tokenizer.from_str(serialized)
    encoder.no_truncation()
    encoder.no_padding()

    def encode_ids(text: str) -> list[int]:
        parts = _ids_segments(text) if parallel else [text]
        batch = encoder.encode_batch_fast(parts, add_special_tokens=False)
        if len(batch) == 1:
            return batch[0].ids
        return list(chain.from_iterable(item.ids for item in batch))

    return encode_ids


def get_deepseek_v41_tokenizer(tokenizer: HfTokenizer) -> HfTokenizer:
    """Wrap an HF tokenizer with the V4.1 prompt encoder."""
    wrapped = copy.copy(tokenizer)
    added_vocab = tokenizer.get_added_vocab()
    ids_encoder = _make_ids_encoder(tokenizer)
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
            fast_ids = (
                ids_encoder
                if not tokenizer_kwargs
                and not image_order
                and not tools
                and not self.split_special_tokens
                else None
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
                if fast_ids is not None and kwargs.get("_defer_text_ids"):
                    return IdOnlyText(prompt, fast_ids)
                return prompt

            if use_cache:
                assert cache is not None and principal is not None
                ids = cache.encode(
                    prompt, (principal, thinking, bool(drop_thinking), effort)
                )
            elif fast_ids is not None:
                ids = fast_ids(prompt)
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
