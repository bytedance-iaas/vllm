# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 MXFP4 paged score. Layout is vector payloads then the UE8M0 page footer."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _score128(
    Q,
    QS,
    P,
    W,
    CTX,
    TAB,
    IDX,
    OUT,
    STRIDE,
    TSTR,
    CSTR,
    N: tl.constexpr,
    MAX,
    WARPSPLIT: tl.constexpr,
    H: tl.constexpr,
):
    r = tl.program_id(1)
    group = r // N
    end = tl.minimum(MAX, tl.load(CTX + group * CSTR + (r % N)))
    start = tl.program_id(0) * 64
    if start >= end:
        return
    if IDX is not None:
        group = tl.load(IDX + group)
    h = tl.arange(0, H)
    d = tl.arange(0, 64)
    s = tl.arange(0, 4)
    q = tl.load(Q + r * H * 64 + h[:, None] * 64 + d[None, :])
    qs = tl.load(QS + r * H * 4 + h[:, None] * 4 + s[None, :])
    w = tl.load(W + r * H + h).to(tl.float32)
    for col in range(start, end, WARPSPLIT * 64):
        page = tl.load(TAB + group * TSTR + col // 128).to(tl.int64)
        pos = (col % 128) + tl.arange(0, 64)
        base = P + page * STRIDE
        k = tl.load(base + pos[:, None] * 64 + d[None, :])
        ks = tl.load(base + 128 * 64 + pos[:, None] * 4 + s[None, :])
        v = tl.dot_scaled(q, qs, "e2m1", tl.trans(k), ks, "e2m1")
        out = tl.sum(tl.maximum(v, 0.0) * w[:, None], axis=0)
        kk = col + tl.arange(0, 64)
        tl.store(OUT + r * MAX + kk, out, kk < end)


def paged128(q, kv, weights, lengths, table, schedule, max_model_len, indices=None):
    x, scale = q
    b, n, h, d = x.shape
    assert d == 64 and h in (32, 64) and kv.shape[1:] == (128, 1, 68)
    assert kv.dtype == torch.uint8 and kv.stride(0) >= 128 * 68 and kv.stride(3) == 1
    assert x.dtype == torch.int8 and scale.dtype == torch.int32 and table.stride(1) == 1
    assert lengths.shape == (b, n) and lengths.stride(-1) == 1
    out = torch.empty((b * n, max_model_len), device=x.device, dtype=torch.float32)
    if b * n:
        tiles = min(triton.cdiv(max_model_len, 64), max(64, 2048 // (b * n)))
        _score128[(tiles, b * n)](
            x.contiguous().view(torch.uint8),
            scale.contiguous().view(torch.uint8),
            kv,
            weights.contiguous(),
            lengths,
            table,
            indices.contiguous() if indices is not None else None,
            out,
            kv.stride(0),
            table.stride(0),
            lengths.stride(0),
            n,
            max_model_len,
            tiles,
            h,
            num_warps=4,
        )
    return out
