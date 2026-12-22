# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.forward_context import get_forward_context
from vllm.triton_utils import tl, triton


@triton.jit
def _cv(x, y):
    return tl.inline_asm_elementwise(
        "{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, $1, $2; cvt.u32.u8 $0, t; }",
        constraints="=r,f,f",
        args=[y, x],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)


@triton.jit
def _expert4(
    X,
    Y,
    S,
    ENDS,
    M,
    K: tl.constexpr,
    GATE: tl.constexpr,
    CLIP: tl.constexpr,
    ALIGN: tl.constexpr,
    B: tl.constexpr,
    BOUND: tl.constexpr,
):
    j = tl.program_id(0)
    if ENDS is not None:
        e = tl.program_id(1)
        prev = tl.load(ENDS + e - 1, e > 0, other=0)
        base = tl.cdiv(prev, ALIGN) * ALIGN
        end = tl.load(ENDS + e)
    else:
        base = 0
        end = M
    i = tl.arange(0, B)
    for r in range(base + j, end, tl.num_programs(0)):
        x = tl.load(X + r * K * (2 if GATE else 1) + i, i < K, other=0.0)
        if GATE:
            up = tl.load(X + r * K * 2 + K + i, i < K, other=0.0)
            if CLIP > 0:
                x = tl.minimum(x.to(tl.float32), CLIP).to(X.dtype.element_ty)
                up = tl.clamp(up.to(tl.float32), -CLIP, CLIP).to(X.dtype.element_ty)
            f = x.to(tl.float32)
            x = (f / (1.0 + tl.exp(-f))).to(X.dtype.element_ty) * up
        v = x.to(tl.float32).reshape(B // 32, 32)
        m = tl.maximum(tl.max(tl.abs(v), axis=1), 1.0e-4)
        # Positive FP32 exponent rounded upwards, exactly at powers of two.
        ex = ((m / BOUND).to(tl.int32, bitcast=True) + 0x7FFFFF) >> 23
        a = v * ((254 - ex) << 23).to(tl.float32, bitcast=True)[:, None]
        lo, hi = tl.split(a.reshape(B // 2, 2))
        p = _cv(lo, hi)
        o = tl.arange(0, B // 2)
        tl.store(Y + r * (K // 2) + o, p, o < K // 2)
        if GATE:
            ii = tl.arange(0, B // 128)
            sf = tl.sum(
                ex.reshape(B // 128, 4) << (tl.arange(0, 4)[None, :] * 8), axis=1
            )
            tl.store(S + r + ii * M, sf, ii < K // 128)
        else:
            ii = tl.arange(0, B // 32)
            tl.store(S + r * (K // 32) + ii, ex, ii < K // 32)


def quantize_mxfp4(x, out=None, ends=None, align=0, clip=None):
    gate = out is not None
    m, k = x.shape
    if gate:
        k //= 2
    assert x.is_contiguous() and k % 128 == 0 and (not gate or m % 4 == 0)
    if gate:
        assert (
            out.is_contiguous() and out.shape == (m, k // 2) and out.dtype == torch.int8
        )
        scale = torch.empty((k // 128, m), dtype=torch.int32, device=x.device).T
    else:
        out = torch.empty((m, k // 2), dtype=torch.int8, device=x.device)
        scale = torch.empty((m, k // 32), dtype=torch.uint8, device=x.device)
    if m:
        grid = (m,) if ends is None else (256, ends.numel())
        _expert4[grid](
            x,
            out,
            scale,
            ends,
            m,
            k,
            gate,
            float(clip or 0.0),
            align,
            triton.next_power_of_2(k),
            6.0,
            num_warps=8,
        )
    return out, scale


def should_split(prepare_finalize) -> bool:
    # All ranks must enter the same collectives, even during warmup.
    meta = get_forward_context().dp_metadata
    return (
        meta is None
        or int(meta.num_tokens_across_dp_cpu.max())
        > prepare_finalize.buffer.chunk_capacity
    )


def stage_sizes(rows: int, limits: tuple[int, ...] | None) -> list[int]:
    if limits is None:
        return [(rows + 1) // 2, rows // 2]
    sizes = [max(1, rows * limit // 4096) for limit in limits]
    # Distribute the floor remainder without exceeding any rank's capacity.
    delta = rows - sum(sizes)
    for i, limit in enumerate(limits):
        if delta > 0 and sizes[i] < limit:
            sizes[i] += 1
            delta -= 1
    while delta < 0:
        sizes[sizes.index(max(sizes))] -= 1
        delta += 1
    return sizes


def apply_split(
    impl,
    hidden,
    w1,
    w2,
    ids,
    weights,
    activation,
    num_experts,
    expert_map,
    shared_experts,
    shared_experts_input,
):
    pf = impl.prepare_finalize
    buf = pf.buffer
    original = hidden.size(0)
    if original > buf.num_max_tokens_per_rank:
        raise ValueError("DP8 Magic capacity exceeded")
    count = len(buf.stage_limits) if buf.stage_limits else 2
    if original < count:
        # Idle ranks still enter every collective with no destinations.
        pad = count - original
        hidden = torch.cat((hidden, hidden.new_zeros((pad, hidden.size(1)))))
        ids = torch.cat((ids, ids.new_full((pad, ids.size(1)), -1)))
        weights = torch.cat((weights, weights.new_zeros((pad, weights.size(1)))))
    parts = []
    start = 0
    for size in stage_sizes(hidden.size(0), buf.stage_limits):
        parts.append(slice(start, start + size))
        start += size
    output = torch.empty_like(hidden, memory_format=torch.contiguous_format)
    streams = (buf.runtime, buf.side_runtime)

    def select(index):
        buf.stage = index
        buf.runtime = streams[index % 2]

    def prepare(index):
        select(index)
        rows = parts[index]
        batch = impl._prepare(
            hidden[rows], weights[rows], ids[rows], num_experts, expert_map, False
        )
        meta = batch[2]
        if meta is not None and buf.stage_limits and (True, True, True)[index]:
            meta.local_rows = buf.runtime.local_rows()
        return batch

    def experts(batch, alias=None):
        x, scale, meta, route_ids, route_weights = batch
        return impl._fused_experts(
            hidden.dtype,
            x,
            scale,
            w1,
            w2,
            route_weights,
            route_ids,
            activation,
            num_experts,
            w1.size(0),
            expert_map,
            False,
            meta,
            output_alias=alias,
        )

    receiver = None

    def wait():
        nonlocal receiver
        if receiver is not None:
            receiver()
            receiver = None

    def compute_previous():
        # Reuse the reserved output only after its consumer on the peer
        # communication stream has finished. Both GEMMs can run beforehand.
        if receiver is not None:
            if batch[2] is None:
                wait()
            else:
                batch[2].before_gather = wait
        result = experts(batch, reserved)
        assert result.data_ptr() == reserved.data_ptr()
        assert receiver is None

    try:
        if buf.first_output is None:
            buf.first_output = hidden.new_empty(
                (buf.world_size * buf.chunk_capacity, hidden.size(1))
            )
        batch = prepare(0)
        handle = pf.handles[0]
        for i in range(1, count):
            reserved = buf.first_output[: batch[0].size(0)]
            buf.overlap_callback = compute_previous
            following = prepare(i)
            next_handle = pf.handles[0]
            assert buf.overlap_callback is None
            select(i - 1)
            pf.handles[0] = handle
            if batch[2] is not None and batch[2].packed_peers:
                handle.peer_packets = True
            receiver = pf.finalize_async(
                output[parts[i - 1]],
                reserved,
                batch[4],
                batch[3],
                False,
                impl.fused_experts.finalize_weight_and_reduce_impl(),
            )
            batch, handle = following, next_handle

        select(count - 1)
        pf.handles[0] = handle
        # The final gather targets the regular workspace and can overlap send.
        result = experts(batch)
        wait()
        if batch[2] is not None and batch[2].packed_peers:
            handle.peer_packets = True
        last = parts[-1]
        impl._finalize(
            output[last],
            result,
            hidden[last],
            batch[4],
            batch[3],
            False,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )
    finally:
        buf.runtime = streams[0]
        buf.overlap_callback = None
        buf.stage = -1
    return output[:original]
