# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Token ids of recent long prompts, reused by the next turn of a conversation.

A multi-turn (agentic) chat request carries the whole conversation, and the next
turn's rendered prompt starts with the previous turn's text. An HF fast tokenizer
splits its added tokens (the chat template's special tokens) out of the text
before it normalizes and pre-tokenizes the pieces between them, so the ids of a
text equal the ids of its pieces cut right after any added token, concatenated.
This cache keeps, for each recent long prompt, its ids and a rolling digest of the
text at every such cut; a new prompt reuses the ids up to its deepest cut that a
cached prompt shares and encodes only the rest, piece by piece.

Measured on 600 InferenceX AgentX requests (MiniMax-M3.1, prompts p50 479K
characters / 157K tokens): encode p50 152 -> 9 ms, p90 525 -> 103 ms, ids equal on
every request; 98% of the characters are reused at the median.

Used only when every added token matches the raw text (no `lstrip` / `rstrip`
/ `single_word`; `normalized` only under an identity normalizer and when no two
added tokens can overlap in a text), for prompts of at least `MIN_CHARS` encoded
without special tokens and without offsets. The first `VERIFY_FIRST` prompts it
serves are also encoded whole and compared; a mismatch turns it off for the
process.
"""

import array
import hashlib
import json
import os
import threading
from collections import OrderedDict
from collections.abc import Callable
from contextvars import ContextVar
from time import perf_counter

import regex as re

from vllm.logger import init_logger
from vllm.v1.observability.level import legacy_trace_enabled

from .render_stage_timing import RENDER_STAGE_HEADERS, render_stage_timing

logger = init_logger(__name__)

PREFIX_TOKEN_CACHE_ENABLED = os.getenv("DSV41_PREFIX_TOKEN_CACHE") == "1"
LOG_PREFIX_TOKEN_CACHE_TIMING = legacy_trace_enabled(
    os.getenv("DSV41_PREFIX_TOKEN_CACHE_TIMING") == "1", ingress=True
)
# Set only at the authenticated dedicated render endpoint. Each cache also
# belongs to one tokenizer/backend instance.
CachePrincipal = tuple[bytes, str | None]
CacheScope = tuple[CachePrincipal, bool, bool, int | str]
DigestKey = tuple[CacheScope | None, bytes]
prefix_token_cache_principal: ContextVar[CachePrincipal | None] = ContextVar(
    "prefix_token_cache_principal", default=None
)

MIN_CHARS = 16384  # shorter prompts encode in a few ms
MAX_CHARS = 8 << 20  # bound untruncated encoding in the cache path
MAX_TOKENS = 32 << 20  # cached ids, 4 bytes each (128 MiB)
MAX_ENTRIES = 256
MAX_CUTS = 1024  # also bound digest index metadata per entry
VERIFY_FIRST = 8
SUPERSEDE_FRACTION = 0.9  # see `encode`: a hit entry reused this much is dropped


class IdOnlyText(str):
    """A rendered text prompt with an optional stateless ID encoder.

    Only the renderer executor can use the encoder. Preserve plain text
    across serialization, and never carry a prompt cache across requests.
    """

    encode_ids: Callable[[str], list[int]]

    def __new__(cls, text: str, encode_ids: Callable[[str], list[int]]):
        result = super().__new__(cls, text)
        result.encode_ids = encode_ids
        return result

    def __reduce__(self):
        return str, (str(self),)


class PrefixCacheText(str):
    """Rendered chat text carrying a cache scope to the tokenizer executor."""

    def __new__(cls, text: str, cache: "PrefixTokenCache", scope: CacheScope):
        result = super().__new__(cls, text)
        result.cache = cache
        result.scope = scope
        return result


def _is_identity(normalizer: dict | None) -> bool:
    """Whether a tokenizer.json normalizer leaves every text unchanged."""
    if normalizer is None:
        return True
    return normalizer.get("type") == "Sequence" and all(
        _is_identity(n) for n in normalizer.get("normalizers", [])
    )


def _may_overlap(contents: list[str]) -> bool:
    """Whether two different added tokens can overlap in a text: one inside
    the other, or a proper suffix of one a proper prefix of the other."""
    tokens = set(contents)
    starts: dict[str, set[str]] = {}
    for c in contents:
        for i in range(1, len(c)):
            starts.setdefault(c[:i], set()).add(c)
    for c in contents:
        for i in range(1, len(c)):
            if starts.get(c[i:], set()) - {c}:
                return True
        for i in range(len(c)):
            for j in range(i + 1, len(c) + 1):
                if j - i < len(c) and c[i:j] in tokens:
                    return True
    return False


class PrefixTokenCache:
    def __init__(self, backend, pattern: re.Pattern) -> None:
        self._backend = backend  # a private tokenizers.Tokenizer, no truncation
        self._pattern = pattern
        self._lock = threading.Lock()
        self._entries: OrderedDict[int, tuple[array.array, list[DigestKey]]] = (
            OrderedDict()
        )
        self._by_digest: dict[DigestKey, tuple[int, int]] = {}
        self._tokens = 0
        self._next_id = 0
        self._verify_left = VERIFY_FIRST
        self._verifying = 0
        self.enabled = True

    @classmethod
    def maybe_create(cls, tokenizer) -> "PrefixTokenCache | None":
        """A cache for an HF fast tokenizer whose added tokens match the raw
        text, else None."""
        try:
            from tokenizers import Tokenizer
        except ImportError:
            return None
        backend = getattr(tokenizer, "_tokenizer", None)
        if not isinstance(backend, Tokenizer) or getattr(
            tokenizer, "split_special_tokens", False
        ):
            return None
        added = list(backend.get_added_tokens_decoder().values())
        if not added or any(a.lstrip or a.rstrip or a.single_word for a in added):
            return None
        spec = backend.to_str()
        contents = sorted({a.content for a in added}, key=len, reverse=True)
        # The backend splits the raw text on the non-normalized added tokens,
        # normalizes the pieces, then splits them on the normalized ones. With
        # an identity normalizer that equals one split on all of them unless two
        # added tokens can overlap in a text (DeepSeek-V4.1 marks its chat
        # tokens normalized under an empty normalizer).
        if any(a.normalized for a in added) and (
            not _is_identity(json.loads(spec).get("normalizer"))
            or _may_overlap(contents)
        ):
            return None
        own = Tokenizer.from_str(spec)
        own.no_truncation()
        own.no_padding()
        pattern = re.compile("|".join(re.escape(c) for c in contents))
        logger.info(
            "Prefix token cache on for prompts of %d+ characters (%d added tokens)",
            MIN_CHARS,
            len(contents),
        )
        return cls(own, pattern)

    def applies(self, text: str) -> bool:
        return self.enabled and MIN_CHARS <= len(text) <= MAX_CHARS

    def contains_added_token(self, text: str) -> bool:
        return self._pattern.search(text) is not None

    def encode(
        self,
        text: str,
        scope: CacheScope | None = None,
        *,
        max_tokens: int | None = None,
    ) -> list[int]:
        """The ids of `text` encoded without special tokens."""
        started = perf_counter() if LOG_PREFIX_TOKEN_CACHE_TIMING else 0.0
        cuts = []
        for match in self._pattern.finditer(text):
            cuts.append(match.end())
            if len(cuts) > MAX_CUTS:
                return self._backend.encode(text, add_special_tokens=False).ids
        h = hashlib.blake2b(digest_size=16)
        digests, prev = [], 0
        for c in cuts:
            h.update(text[prev:c].encode())
            digests.append((scope, h.copy().digest()))
            prev = c
        best, head = -1, None
        hit_id: int | None = None  # the entry this prompt extends
        hit_n = 0
        lookup = perf_counter() if LOG_PREFIX_TOKEN_CACHE_TIMING else 0.0
        with self._lock:
            acquired = perf_counter() if LOG_PREFIX_TOKEN_CACHE_TIMING else 0.0
            for i in range(len(digests) - 1, -1, -1):
                hit = self._by_digest.get(digests[i])
                if hit is not None:
                    best, (hit_id, hit_n) = i, hit
                    self._entries.move_to_end(hit[0])
                    head = self._entries[hit[0]][0][: hit[1]]
                    break
        lookup_done = perf_counter() if LOG_PREFIX_TOKEN_CACHE_TIMING else 0.0
        ids = head if head is not None else array.array("i")
        start = cuts[best] if best >= 0 else 0
        pieces, ends, p = [], [], start
        for c in cuts[best + 1 :] + [len(text)]:
            if c > p:
                pieces.append(text[p:c])
                ends.append(c)
            p = c
        counts: dict[int, int] = {}
        k = best + 1
        if pieces:
            for enc, end in zip(
                self._backend.encode_batch(pieces, add_special_tokens=False), ends
            ):
                ids.extend(enc.ids)
                while k < len(cuts) and cuts[k] <= end:
                    counts[k] = len(ids)
                    k += 1
        with self._lock:
            verify = self.enabled and self._verify_left > self._verifying
            if verify:
                self._verifying += 1
            fallback = not self.enabled or (self._verify_left > 0 and not verify)
        if fallback:
            return self._backend.encode(text, add_special_tokens=False).ids
        if verify:
            matches = False
            try:
                whole = self._backend.encode(text, add_special_tokens=False).ids
                matches = whole == ids.tolist()
                if not matches:
                    logger.warning(
                        "Prefix token cache off: ids of a %d-character prompt differ "
                        "from a whole encode",
                        len(text),
                    )
                    return whole
            finally:
                with self._lock:
                    self._verifying -= 1
                    self._verify_left -= int(matches)
                    self.enabled &= matches
        if RENDER_STAGE_HEADERS and (timing := render_stage_timing.get()) is not None:
            timing.prefix_reused_tokens = hit_n
        inserting = perf_counter() if LOG_PREFIX_TOKEN_CACHE_TIMING else 0.0
        with self._lock:
            insert_acquired = perf_counter() if LOG_PREFIX_TOKEN_CACHE_TIMING else 0.0
            if (
                len(ids) > MAX_TOKENS
                or (max_tokens is not None and len(ids) > max_tokens)
                or not self.enabled
            ):
                # A verifier returns here only after comparing to a whole encode.
                return ids.tolist()
            for i in range(best + 1):  # the reused cuts now point at this prompt
                old = self._by_digest.get(digests[i])
                if old is not None:
                    counts[i] = old[1]
            eid = self._next_id
            self._next_id += 1
            self._entries[eid] = (ids, [digests[i] for i in counts])
            self._tokens += len(ids)
            for i, n in counts.items():
                self._by_digest[digests[i]] = (eid, n)
            # The entry this prompt extended (usually the conversation's previous
            # turn) is superseded when this prompt reuses nearly all of it: the
            # previous turn differs only in its tail (the generation prompt). Drop
            # it, so a conversation holds one entry instead of two until LRU
            # eviction; a later prompt sharing that tail re-encodes at most it.
            old_entry = self._entries.get(hit_id) if hit_id is not None else None
            if (
                hit_id is not None
                and old_entry is not None
                and hit_n >= SUPERSEDE_FRACTION * len(old_entry[0])
            ):
                for d in old_entry[1]:
                    if self._by_digest.get(d, (None,))[0] == hit_id:
                        del self._by_digest[d]
                del self._entries[hit_id]
                self._tokens -= len(old_entry[0])
            while self._tokens > MAX_TOKENS or len(self._entries) > MAX_ENTRIES:
                old_id, (old_ids, old_digests) = self._entries.popitem(last=False)
                self._tokens -= len(old_ids)
                for d in old_digests:
                    if self._by_digest.get(d, (None,))[0] == old_id:
                        del self._by_digest[d]
        if LOG_PREFIX_TOKEN_CACHE_TIMING:
            logger.info(
                "DSV41 prefix cache chars=%d reused_chars=%d reused_ids=%d "
                "verified=%s digest_ms=%.3f lookup_ms=%.3f lock_wait_ms=%.3f",
                len(text),
                start,
                hit_n,
                verify,
                (lookup - started) * 1_000,
                (lookup_done - lookup) * 1_000,
                (acquired - lookup + insert_acquired - inserting) * 1_000,
            )
        return ids.tolist()
