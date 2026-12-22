# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compact TP4 proposal exchange and sampling for the TK300 DSpark draft."""

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    _DRAFT_NOISE_SALT,
    _log1p_neg_stable,
    murmur3_uniform32,
    murmur3_uniform64,
    spec_step_seed,
)


@triton.jit
def _pick_draft_candidates(
    X,
    Packed,
    GROUPS: tl.constexpr,
    V: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    groups = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    cols = groups[None, :] + tl.arange(0, WIDTH)[:, None] * GROUPS
    scores = tl.load(X + row * V + cols, mask=cols < V, other=-float("inf"))
    value, lane = tl.max(scores.to(tl.float32), axis=0, return_indices=True)
    idx = groups + lane.to(tl.int32) * GROUPS
    bits = value.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
    tl.store(Packed + row * GROUPS + groups, (bits << 16) | idx)


def _collect_draft_candidates(local, tp, groups, exact):
    rows, vocab = local.shape
    assert local.dtype == torch.bfloat16 and local.is_contiguous()
    assert vocab < 65536 and groups <= vocab and groups % 16 == 0
    if exact:
        # Exact local top-k on the base projection, before the Markov head.
        value, idx = local.topk(groups, dim=-1, sorted=False)
        packed = (value.contiguous().view(torch.int16).int() << 16) | idx.int()
    else:
        packed = local.new_empty((rows, groups), dtype=torch.int32)
        _pick_draft_candidates[(groups // 16, rows)](
            local,
            packed,
            groups,
            vocab,
            triton.next_power_of_2(triton.cdiv(vocab, groups)),
            16,
            num_warps=4,
        )
    candidates = packed.new_empty((tp.world_size, rows, groups))
    if _ipc_gather_packed(tp, packed, candidates):
        return candidates
    torch.distributed.all_gather_into_tensor(
        candidates.view(-1, groups),
        packed,
        group=tp.device_group,
    )
    return candidates


@triton.jit
def _scatter_scored_draft(
    Packed,
    Dest,
    step,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    VOCAB: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(1)
    group = tl.program_id(0) * TILE + tl.arange(0, TILE)
    owner = group // GROUPS
    col = group % GROUPS
    data = tl.load(Packed + (owner * ROWS + row) * GROUPS + col)
    token = owner * WIDTH + (data & 65535)
    value = (data >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    tl.store(Dest + (row * K + step) * VOCAB + token, value)


def _score_and_collect(base, weights, embed, dest, step, tp, groups, exact):
    # Only the Markov projection for this TP rank's vocabulary shard is
    # needed. The Markov weight itself is replicated. Keep the original
    # BF16 rounding point before combining both logits.
    n, k, vocab = dest.shape
    width = base.shape[-1]
    assert base.shape == (n, k, width) and width * tp.world_size == vocab
    adjusted = base[:, step] + torch.nn.functional.linear(embed, weights)
    scored = _collect_draft_candidates(adjusted.contiguous(), tp, groups, exact)
    _scatter_scored_draft[(tp.world_size * groups // 128, n)](
        scored,
        dest,
        step,
        n,
        width,
        k,
        groups,
        vocab,
        128,
        num_warps=1,
    )
    return dest[:, step]


def _sample_sparse_draft(self, num_reqs, head_hidden, tp, groups, exact):
    k = self.num_speculative_steps
    count = num_reqs * k
    hidden = head_hidden[self.sample_indices[:count]]
    normed = self.model.model.norm(hidden)
    if (
        self._integer_draft is not None
        and normed.dtype == torch.bfloat16
        and normed.is_contiguous()
        and count % 4 == 0
        and 32 <= count <= 180
    ):
        local = _integer_proposal(normed, self._integer_draft)
    else:
        local = self.model.logits_processor(
            self.model.lm_head,
            normed,
            skip_gather=True,
        )
    assert local.shape == (count, self.vocab_size // tp.world_size)
    base = local.view(num_reqs, k, -1)
    width = local.size(1)
    # Both gumbel sampling and the cached q consume this same pre-temperature
    # tensor. Zero probability outside the candidate set must stay -inf.
    previous = self._last_support
    use_packed = (
        previous is not None
        and groups == 512
        and not exact
        and self.acceptance_estimator is None
    )
    if use_packed:
        uncertainty = local.new_empty((num_reqs, k), dtype=torch.float32)
        dest = None
    else:
        if previous is not None:
            previous[:, :, 0].fill_(-1)
        dest = local.new_full((num_reqs, k, self.vocab_size), -float("inf"))
    weights = self.model.model.markov_head.markov_w2.weight
    w2 = weights.narrow(0, width * tp.rank_in_group, width)
    slots = self.sample_idx_mapping[:count].view(num_reqs, k)
    pos = self.sample_pos[:count].view(num_reqs, k)
    prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
    embeddings = []
    if use_packed:
        _begin_packed_draft(previous, self.draft_logits, slots)
    for step in range(k):
        markov = self.model.markov_embed(prev)
        embeddings.append(markov)
        if use_packed:
            scores = base[:, step] + torch.nn.functional.linear(markov, w2)
            packed = _collect_draft_candidates(scores.contiguous(), tp, groups, False)
            prev = _packed_sample(
                packed,
                self.draft_logits,
                previous,
                slots,
                self.temperature,
                self.seeds,
                pos,
                step,
                self.use_fp64_gumbel,
                uncertainty,
            )
        else:
            logits = _score_and_collect(base, w2, markov, dest, step, tp, groups, exact)
            prev = self._sample_logits(logits, slots[:, step], pos[:, step], step)
        self.draft_tokens[:num_reqs, step] = prev
    confidence = self.model.compute_confidence(
        hidden,
        torch.stack(embeddings, dim=1).flatten(0, 1),
    )
    if (
        use_packed
        and k == 4
        and num_reqs > 0
        and self.draft_token_confidence_probs.is_contiguous()
    ):
        _calibrate_draft_survival[(triton.cdiv(num_reqs * k, 128),)](
            confidence.contiguous(),
            uncertainty,
            self.draft_token_confidence_probs,
            num_reqs * k,
            1.0,
            128,
            num_warps=4,
        )
    else:
        self.draft_token_confidence_probs[:num_reqs] = confidence.view(num_reqs, k)


@triton.jit
def _quantize_proposal_rows(X, Int, Scale, Width: tl.constexpr, Block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, Block)
    i = row * Width + col
    x = tl.load(X + i, mask=col < Width, other=0.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), 0), 1.0e-32) / 127.0
    rounded = tl.extra.cuda.libdevice.rint(x / scale)
    q = tl.maximum(-127.0, tl.minimum(127.0, rounded))
    tl.store(Int + i, q.to(tl.int8), mask=col < Width)
    tl.store(Scale + row, scale)


@triton.jit
def _reconstruct_proposal(C, SRow, SCol, Out, Width: tl.constexpr, Block: tl.constexpr):
    row = tl.program_id(1)
    col = tl.program_id(0) * Block + tl.arange(0, Block)
    i = row * Width + col
    c = tl.load(C + i, mask=col < Width, other=0).to(tl.float32)
    s = tl.load(SRow + row)
    t = tl.load(SCol + col, mask=col < Width, other=0.0)
    tl.store(Out + i, c * (s * t), mask=col < Width)


def _quantize_proposal(x):
    rows, width = x.shape
    assert x.is_contiguous() and width == 5120
    y = x.new_empty((rows, width), dtype=torch.int8)
    s = x.new_empty((rows,), dtype=torch.float32)
    _quantize_proposal_rows[(rows,)](
        x,
        y,
        s,
        width,
        triton.next_power_of_2(width),
        num_warps=8,
    )
    return y, s


def _integer_proposal(x, packed):
    w, sw = packed
    q, sx = _quantize_proposal(x)
    acc = torch._int_mm(q, w.t())
    out = torch.empty_like(acc, dtype=x.dtype)
    r, c = out.shape
    _reconstruct_proposal[(triton.cdiv(c, 512), r)](
        acc,
        sx,
        sw,
        out,
        c,
        512,
        num_warps=4,
    )
    return out


@triton.jit
def _erase_proposals(
    Previous,
    Cache,
    Slots,
    V: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    item = tl.program_id(0)
    slot = tl.load(Slots + item).to(tl.int64)
    if slot < 0:
        return
    step = item % K
    row = slot * K + step
    # Any transition from dense sampling invalidates the sparse index.
    # Keep -1 until the next packed prediction is published at this slot.
    offset = row * N
    part = tl.program_id(1)
    if tl.load(Previous + offset) < 0:
        for b in range(part, tl.cdiv(V, BLOCK), PARTS):
            idx = b * BLOCK + tl.arange(0, BLOCK)
            tl.store(Cache + row * V + idx, -float("inf"), mask=idx < V)
    else:
        token = tl.load(Previous + offset + part * BLOCK + tl.arange(0, BLOCK))
        tl.store(Cache + row * V + token, -float("inf"))


@triton.jit
def _draw_packed_proposals(
    Packed,
    Cache,
    Previous,
    Slots,
    Temp,
    Seeds,
    Pos,
    Result,
    Uncertainty,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    STEP: tl.constexpr,
    WIDTH: tl.constexpr,
    G: tl.constexpr,
    FP64: tl.constexpr,
):
    r = tl.program_id(0)
    item = r * K + STEP
    slot = tl.load(Slots + item).to(tl.int64)
    valid = slot >= 0
    t = tl.load(Temp + slot, mask=valid, other=0.0).to(tl.float32)
    idx = tl.arange(0, 4 * G)
    shard = idx // G
    bucket = idx % G
    bits = tl.load(Packed + (shard * ROWS + r) * G + bucket)
    token = shard * WIDTH + (bits & 65535)
    raw = (bits >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    # Broadcast the same pre-temperature BF16 values to both the
    # Gumbel draw and the proposal probability cache. Center first so
    # scaling cannot lose small logit differences to a large offset.
    scale = 1.0
    tail = 0.0
    margin = 4.0
    if (t > 0.0) & ((scale != 1.0) | (margin > 0.0)):
        high0 = tl.max(raw.to(tl.float32), axis=0)
        if (high0 > -float("inf")) & (high0 < float("inf")):
            offset = raw.to(tl.float32) - high0
            out = offset * scale
            if margin > 0.0:
                # Continuous piecewise linear correction in units of the
                # requested temperature. A zero tail clips the support.
                floor0 = -t * margin
                wing = tl.fma(offset - floor0, tail, floor0 * scale)
                out = tl.where(
                    offset < floor0, tl.where(tail == 0.0, -float("inf"), wing), out
                )
            raw = out.to(tl.bfloat16)
    row = slot * K + STEP
    if valid:
        tl.store(Previous + row * (4 * G) + idx, token)
        tl.store(Cache + row * (4 * WIDTH) + token, raw)
    # The salts, request seeds, absolute token offsets, pre-temperature
    # rounding and global IDs follow gumbel_block_argmax exactly.
    x = raw.to(tl.float32)
    if t != 0.0:
        x = x / t
    # Conditional entropy before sampling. Exclude -inf entries. Temperature
    # zero and invalid rows use the trained confidence head without changes.
    if t > 0.0:
        peak = tl.max(x, axis=0)
        shifted = x - peak
        mass = tl.exp(shifted)
        total = tl.sum(mass, axis=0)
        moment = tl.sum(mass * tl.where(mass > 0.0, shifted, 0.0), axis=0)
        h = tl.maximum(0.0, tl.log(total) - moment / total)
        h = tl.where((total > 0.0) & (total <= 2048.0), h, -1.0)
    else:
        h = -1.0
    tl.store(Uncertainty + item, h)
    if FP64:
        x = x.to(tl.float64)
    if t != 0.0:
        pos = tl.load(Pos + item) - 1 + _DRAFT_NOISE_SALT
        seed = tl.load(Seeds + slot, mask=valid, other=0)
        seed = spec_step_seed(seed, STEP)
        if FP64:
            u = murmur3_uniform64(seed, pos, token)
            noise = -tl.log(-tl.log(u))
        else:
            u = murmur3_uniform32(seed, pos, token)
            noise = -tl.log(-_log1p_neg_stable(u))
        x += noise
    high = tl.max(x, axis=0)
    # Original ties prefer the lowest TOKEN id, not the lowest bucket.
    winner = tl.min(tl.where(x == high, token, 4 * WIDTH), axis=0)
    tl.store(Result + r, tl.where(high == -float("inf"), 0, winner))


def _begin_packed_draft(previous, cache, slots):
    n, k = slots.shape
    v = cache.shape[-1]
    width = previous.shape[-1]
    assert width % 512 == 0
    _erase_proposals[(n * k, width // 512)](
        previous,
        cache,
        slots,
        v,
        k,
        width,
        width // 512,
        512,
        num_warps=4,
    )


def _packed_sample(
    packed, cache, previous, slots, temperature, seeds, pos, step, fp64, uncertainty
):
    n, k = slots.shape
    choice = packed.new_empty(n, dtype=torch.int64)
    _draw_packed_proposals[(n,)](
        packed,
        cache,
        previous,
        slots,
        temperature,
        seeds,
        pos,
        choice,
        uncertainty,
        n,
        k,
        step,
        cache.shape[-1] // 4,
        packed.shape[-1],
        fp64,
        num_warps=8,
    )
    return choice


def _ipc_gather_packed(tp, packed, candidates):
    # Transport-only view. No BF16 conversion or arithmetic. Keep the
    # ordinary collective outside a serialized TP4 replay.
    if (
        tp.world_size != 4
        or packed.dtype != torch.int32
        or packed.ndim != 2
        or packed.shape[1] != 512
        or not packed.is_contiguous()
        or not torch.cuda.is_current_stream_capturing()
    ):
        return False
    ipc = getattr(tp.device_communicator, "sp_ipc_ag", None)
    if ipc is None:
        return False
    shard = packed.view(torch.bfloat16)
    if not ipc.supports(shard):
        return False
    ipc.all_gather(shard, out=candidates.view(torch.bfloat16).view(-1, shard.size(1)))
    return True


@triton.jit
def _calibrate_draft_survival(
    Confidence, Uncertainty, Output, count, WEIGHT: tl.constexpr, B: tl.constexpr
):
    # Only change the scores used to prioritize prefix verification. No change
    # to the draft proposal, Gumbel draw, rejection cache or sampling policy.
    index = tl.program_id(0) * B + tl.arange(0, B)
    c = tl.load(Confidence + index, index < count, 0.0).to(tl.float32)
    entropy = tl.load(Uncertainty + index, index < count, -1.0)
    p = tl.maximum(0.001, tl.minimum(c, 0.999))
    link = tl.log(p) - tl.log(1.0 - p)
    first = index % 4 == 0
    bias = tl.where(first, -0.20, -0.05)
    corrected = tl.sigmoid(0.9 * link + 0.8 * (1.0 - entropy) + bias)
    # Ignore invalid rows, zeros, exact certainties and temperature-zero draws.
    valid = (entropy >= 0.0) & (entropy < 8.0) & (c > 0.0) & (c < 1.0)
    val = c + WEIGHT * (corrected - c)
    tl.store(Output + index, tl.where(valid, val, c), index < count)
