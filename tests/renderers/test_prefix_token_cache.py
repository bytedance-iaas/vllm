# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefix token cache: ids equal to a whole encode, reuse across turns."""

import pytest
from tokenizers import AddedToken, Tokenizer, models, normalizers, pre_tokenizers
from transformers import TokenizersBackend

from vllm.renderers import prefix_token_cache as ptc
from vllm.renderers.render_stage_timing import RenderStageTiming, render_stage_timing

SPECIALS = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]


def _tokenizer(rstrip: bool = False) -> TokenizersBackend:
    vocab = {chr(c): i for i, c in enumerate(range(32, 127))}
    merges = [("t", "h"), ("th", "e"), ("a", "n"), ("an", "d")]
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    bpe = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token=" "))
    bpe.pre_tokenizer = pre_tokenizers.Whitespace()
    bpe.add_special_tokens(
        [AddedToken(s, rstrip=rstrip, normalized=False) for s in SPECIALS]
    )
    return TokenizersBackend(tokenizer_object=bpe)


def _turns(n: int) -> list[str]:
    text, out = "", []
    for i in range(n):
        text += f"<|im_start|>user the and the turn {i} " * 40 + "<|im_end|>"
        out.append(text + "<|im_start|>assistant\n<think>")
        text += f"<|im_start|>assistant\n<think>and then</think>answer {i}<|im_end|>"
    return out


@pytest.fixture(autouse=True)
def _small(monkeypatch):
    monkeypatch.setattr(ptc, "MIN_CHARS", 1)


def test_ids_equal_whole_encode_and_reuse():
    tok = _tokenizer()
    cache = ptc.PrefixTokenCache.maybe_create(tok)
    assert cache is not None
    encoded = []
    real = cache._backend.encode_batch

    def counting(pieces, **kw):
        encoded.append(sum(len(p) for p in pieces))
        return real(pieces, **kw)

    cache._backend.encode_batch = counting
    texts = _turns(6)
    for text in texts:
        assert cache.encode(text) == tok.encode(text, add_special_tokens=False)
    assert cache.enabled
    # a later turn encodes only the characters the previous turn did not have
    for n, prev, text in zip(encoded[1:], texts, texts[1:]):
        assert n <= len(text) - len(prev) + len("and then</think>answer 0<|im_end|>")


def test_not_created_for_stripping_added_tokens():
    assert ptc.PrefixTokenCache.maybe_create(_tokenizer(rstrip=True)) is None


def test_render_timing_reports_only_tokens_reused_by_this_request(monkeypatch):
    monkeypatch.setattr(ptc, "RENDER_STAGE_HEADERS", True)
    monkeypatch.setattr(ptc, "VERIFY_FIRST", 0)
    tokenizer = _tokenizer()
    cache = ptc.PrefixTokenCache.maybe_create(tokenizer)
    assert cache is not None
    cold, long = _turns(2)
    for text, expected_hit in ((cold, False), (long, True)):
        timing = RenderStageTiming()
        token = render_stage_timing.set(timing)
        try:
            ids = cache.encode(text)
        finally:
            render_stage_timing.reset(token)
        assert ids == tokenizer.encode(text, add_special_tokens=False)
        assert bool(timing.prefix_reused_tokens) == expected_hit
        assert int(timing.headers()["X-Dsv41-Prefix-Reused-Tokens"]) < len(ids)
    assert render_stage_timing.get() is None


def test_character_cap_only_limits_cache_eligibility(monkeypatch):
    monkeypatch.setattr(ptc, "MAX_CHARS", 8)
    cache = ptc.PrefixTokenCache.maybe_create(_tokenizer())
    assert cache is not None
    assert cache.applies("a" * 8)
    assert not cache.applies("a" * 9)


def test_rejected_prompt_is_encoded_exactly_but_does_not_displace_the_prefix():
    tokenizer = _tokenizer()
    cache = ptc.PrefixTokenCache.maybe_create(tokenizer)
    assert cache is not None
    accepted, oversized = _turns(2)
    expected = tokenizer.encode(accepted, add_special_tokens=False)
    assert cache.encode(accepted, max_tokens=len(expected)) == expected
    entry_ids = set(cache._entries)
    assert cache.encode(oversized, max_tokens=len(expected)) == tokenizer.encode(
        oversized, add_special_tokens=False
    )
    assert set(cache._entries) == entry_ids


def test_eviction_keeps_ids_exact(monkeypatch):
    monkeypatch.setattr(ptc, "MAX_TOKENS", 2000)
    tok = _tokenizer()
    cache = ptc.PrefixTokenCache.maybe_create(tok)
    assert cache is not None
    for text in _turns(8) + _turns(3):
        assert cache.encode(text) == tok.encode(text, add_special_tokens=False)
    assert cache._tokens <= 2000 or len(cache._entries) == 1


def test_superseded_turn_is_dropped():
    tok = _tokenizer()
    cache = ptc.PrefixTokenCache.maybe_create(tok)
    assert cache is not None
    a, b = _turns(5), [t.replace("user the", "user an") for t in _turns(5)]
    for x, y in zip(a, b):  # two interleaved conversations
        assert cache.encode(x) == tok.encode(x, add_special_tokens=False)
        assert cache.encode(y) == tok.encode(y, add_special_tokens=False)
    # one entry per conversation, and the bookkeeping matches what is kept
    assert len(cache._entries) == 2
    assert cache._tokens == sum(len(ids) for ids, _ in cache._entries.values())
    assert {e for e, _ in cache._by_digest.values()} == set(cache._entries)
    # a prompt sharing a dropped turn's tail is still encoded exactly
    for text in a[:3] + b[:3]:
        assert cache.encode(text) == tok.encode(text, add_special_tokens=False)


def _normalized_tokenizer(normalizer=None, specials=SPECIALS) -> TokenizersBackend:
    """Added tokens marked normalized, as DeepSeek-V4.1's chat tokens are."""
    vocab = {chr(c): i for i, c in enumerate(range(32, 127))}
    bpe = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token=" "))
    bpe.pre_tokenizer = pre_tokenizers.Whitespace()
    if normalizer is not None:
        bpe.normalizer = normalizer
    bpe.add_special_tokens(
        [AddedToken(s, normalized=i % 2 == 0) for i, s in enumerate(specials)]
    )
    return TokenizersBackend(tokenizer_object=bpe)


@pytest.mark.parametrize(
    "normalizer", [None, normalizers.Sequence([])], ids=["none", "empty"]
)
def test_normalized_added_tokens_under_identity_normalizer(normalizer):
    tok = _normalized_tokenizer(normalizer)
    cache = ptc.PrefixTokenCache.maybe_create(tok)
    assert cache is not None
    for text in _turns(6):
        assert cache.encode(text) == tok.encode(text, add_special_tokens=False)
    assert cache.enabled


def test_not_created_for_normalized_tokens_under_a_real_normalizer():
    tok = _normalized_tokenizer(normalizers.Lowercase())
    assert ptc.PrefixTokenCache.maybe_create(tok) is None


@pytest.mark.parametrize(
    "specials",
    [["<x>", "x>y"], ["<x>", "a<x>b"]],
    ids=["suffix-is-prefix", "inside"],
)
def test_not_created_for_overlapping_normalized_tokens(specials):
    tok = _normalized_tokenizer(specials=specials)
    assert ptc.PrefixTokenCache.maybe_create(tok) is None


def test_overlap_check():
    assert not ptc._may_overlap(["｜DSML｜", "<think>", "</think>"])
    assert ptc._may_overlap(["<x>", "x>y"])
    assert ptc._may_overlap(["<x>", "a<x>b"])


def test_identical_prompt_in_distinct_scopes_encodes_again(monkeypatch):
    monkeypatch.setattr(ptc, "VERIFY_FIRST", 0)
    tok = _tokenizer()
    cache = ptc.PrefixTokenCache.maybe_create(tok)
    assert cache is not None
    encoded = []
    real = cache._backend.encode_batch

    def counting(pieces, **kwargs):
        encoded.append(sum(map(len, pieces)))
        return real(pieces, **kwargs)

    cache._backend.encode_batch = counting
    text = _turns(1)[0] + " suffix"
    expected = tok.encode(text, add_special_tokens=False)
    tenant_a = (b"tenant-a", "model")
    tenant_b = (b"tenant-b", "model")
    first = (tenant_a, True, True, "high")
    assert cache.encode(text, first) == expected
    assert cache.encode(text, first) == expected
    assert encoded[-1] < encoded[0]
    assert cache.encode(text, (tenant_b, True, True, "high")) == expected
    assert encoded[-1] == encoded[0]
    assert cache.encode(text, (tenant_a, True, True, "max")) == expected
    assert encoded[-1] == encoded[0]
    assert cache.encode(text, ((b"tenant-a", "other"), True, True, "high")) == expected
    assert encoded[-1] == encoded[0]
