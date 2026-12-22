# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepEP v2 PCIe adapter using the Magic kernels from DeepEP PR #821."""

from dataclasses import dataclass

import deep_ep
import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton


@triton.jit
def _local_ids_kernel(src, dst, count, offset, experts_per_rank, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = pos < count
    idx = tl.load(src + pos, mask, other=-1)
    valid = (idx >= offset) & (idx < offset + experts_per_rank)
    local_id = tl.where(valid, idx - offset, -1)
    tl.store(dst + pos, local_id, mask)


def _as_local_ids(recv_ids, offset, experts_per_rank):
    # Magic returns int32 global IDs. The receiving backend expects local
    # int64 IDs with a -1 sentinel for padding and nonlocal assignments.
    assert recv_ids.is_contiguous() and recv_ids.dtype == torch.int32
    result = torch.empty_like(recv_ids, dtype=torch.int64)
    count = recv_ids.numel()
    if count:
        _local_ids_kernel[(triton.cdiv(count, 128),)](
            recv_ids,
            result,
            count,
            offset,
            experts_per_rank,
            BLOCK=128,
            num_warps=1,
        )
    return result


logger = init_logger(__name__)


@dataclass
class PCIeDispatchHandle:
    num_source_tokens: int
    psum_num_recv_tokens_per_scaleup_rank: torch.Tensor
    num_recv_tokens_per_expert_list: list[int]
    magic_alignment: tuple | None = None
    packed_return: torch.Tensor | None = None


class DeepEPV2PCIeBuffer:
    """Expose the graph-safe ElasticBuffer operations used by Decode."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_max_tokens_per_rank: int,
        hidden: int,
        num_topk: int,
        use_fp8_dispatch: bool,
        allow_hybrid_mode: bool,
        prefer_overlap_with_compute: bool,
        allow_multiple_reduction: bool,
        explicitly_destroy: bool,
    ) -> None:
        import deep_ep_magic_C
        from deep_ep.utils.comm import get_nccl_comm_handle

        if allow_hybrid_mode:
            raise ValueError("DeepEP v2 PCIe requires direct communication.")
        self.group = group
        self.world_size = group.size()
        self.rank = group.rank()
        self.hidden = hidden
        self.num_topk = num_topk
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.nccl_handle = get_nccl_comm_handle(group)
        # The pinned Magic runtime divides each workspace into two stages and
        # one slot per peer. Budget for a BF16 payload, routing IDs and weights,
        # a 128-byte slot header, and the worst-case per-row bulk alignment.
        row_bytes = hidden * 2 + num_topk * 8
        aligned_row_bytes = (row_bytes + 127) // 128 * 128
        rank_slot_bytes = 128 + num_max_tokens_per_rank * aligned_row_bytes
        workspace_bytes = max(256 << 20, 2 * self.world_size * rank_slot_bytes)
        self.runtime = deep_ep_magic_C.MagicBuffer(
            self.rank,
            self.world_size,
            self.nccl_handle.get(),
            num_max_tokens_per_rank,
            workspace_bytes,
        )
        if (
            envs.VLLM_TK300_FP4_DECODE
            and self.world_size == 32
            and self.num_topk == 6
            and hidden == 5120
        ):
            import os

            expected = {
                "EP_MAGIC_DISPATCH_GIN_BULK": "3",
                "EP_MAGIC_DISPATCH_LSA_BULK": "4",
                "EP_MAGIC_GIN_BULK": "2",
                "EP_MAGIC_LSA_BULK": "4",
                "EP_MAGIC_NUM_LSA_SEND_CTAS": "8",
            }
            if all(os.environ.get(k) == v for k, v in expected.items()):
                logger.info_once(
                    "Magic32 LSA8 dispatch GIN3 settings loaded", scope="process"
                )
        # Match MagicBuffer's collective lifecycle before peers can send.
        dist.barrier(group=group)
        logger.info(
            "DeepEP v2 SM120 PCIe Magic buffer initialized, rank=%d, world=%d, "
            "capacity=%d, hidden=%d, workspace_bytes=%d.",
            self.rank,
            self.world_size,
            num_max_tokens_per_rank,
            hidden,
            workspace_bytes,
        )

    def get_theoretical_num_sms(self, **kwargs) -> int:
        # Default single-node Magic grid has 16 send and world_size receive CTAs.
        return 16 + self.world_size

    def dispatch(
        self,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        num_experts: int,
        num_max_tokens_per_rank: int | None = None,
        do_expand: bool = False,
        do_cpu_sync: bool = False,
        async_with_compute_stream: bool = False,
        align_received_ids=None,
    ):
        if do_expand or do_cpu_sync:
            raise ValueError("DeepEP v2 PCIe currently requires the Decode layout.")
        if num_experts % self.world_size:
            raise ValueError("The number of experts must divide the EP group.")
        payload, scales = x if isinstance(x, tuple) else (x, None)
        capacity = self.world_size * (
            num_max_tokens_per_rank or self.num_max_tokens_per_rank
        )
        recv_payload = payload.new_empty((capacity, payload.shape[1]))
        recv_scales = (
            scales.new_empty((capacity, scales.shape[1]))
            if scales is not None
            else None
        )
        recv_ids, recv_weights, psum = _make_recv_metadata(
            payload,
            topk_weights,
            capacity,
            self.num_topk,
            self.world_size,
            64,
        )
        event = self.runtime.dispatch(
            payload,
            scales,
            topk_idx.to(torch.int32).contiguous(),
            topk_weights.contiguous(),
            recv_payload,
            recv_scales,
            recv_ids,
            recv_weights,
            num_experts // self.world_size,
            async_with_compute_stream,
            psum,
        )
        overlap = deep_ep.EventOverlap(event)
        # The ID conversion consumes the received routing table.
        if event is not None:
            overlap.current_stream_wait()
        offset = self.rank * (num_experts // self.world_size)
        ready = None
        if align_received_ids is not None:
            ready = align_received_ids(recv_ids, psum, offset)
        if ready is None:
            if envs.VLLM_TK300_FP4_DECODE:
                routed = _as_local_ids(recv_ids, offset, num_experts // self.world_size)
            else:
                routed = torch.where(
                    (recv_ids >= offset)
                    & (recv_ids < offset + num_experts // self.world_size),
                    recv_ids - offset,
                    -1,
                ).to(torch.int64)
            alignment = None
        else:
            routed, alignment = ready
        handle = PCIeDispatchHandle(payload.shape[0], psum, [], alignment)
        recv_x = (
            (recv_payload, recv_scales) if recv_scales is not None else recv_payload
        )
        return recv_x, routed, recv_weights, handle, deep_ep.EventOverlap()

    supports_direct_combine = True

    def combine(
        self,
        x: torch.Tensor,
        handle: PCIeDispatchHandle,
        topk_weights=None,
        async_with_compute_stream: bool = False,
        allocate_on_comm_stream: bool = False,
        output_buffer: torch.Tensor | None = None,
    ):
        output = output_buffer
        if output is None:
            output = x.new_empty((handle.num_source_tokens, self.hidden))
        else:
            assert output.is_contiguous() and output.dtype == x.dtype
            assert output.shape == (handle.num_source_tokens, self.hidden)
            assert output.device == x.device
        if not envs.VLLM_TK300_FP4_DECODE:
            event = self.runtime.combine(
                x.contiguous(), output, async_with_compute_stream, 0
            )
            return output, None, deep_ep.EventOverlap(event)
        payload = x.contiguous()
        scales = 0
        if (
            self.num_topk == 6
            and self.world_size == 32
            and self.hidden == 5120
            and x.dtype == torch.bfloat16
            and payload.ndim == 2
            and payload.shape[1] == self.hidden
        ):
            global _return_quant_logged
            if not _return_quant_logged:
                _return_quant_logger.info("Magic EP32 INT8 return group=128")
                _return_quant_logged = True
            if handle.packed_return is not None:
                payload, handle.packed_return = handle.packed_return, None
                scales = 5120 // 128
                assert payload.dtype == torch.uint8 and payload.is_contiguous()
                assert payload.shape == (x.shape[0], 5120 + 4 * scales)
            else:
                payload, scales = _magic_int8(
                    payload,
                    handle.psum_num_recv_tokens_per_scaleup_rank,
                    128,
                    1024,
                )
        event = self.runtime.combine(payload, output, async_with_compute_stream, scales)
        # The comm stream may still be reading the packed allocation while
        # the compute stream starts the shared FFN. Release it only on join.
        held = (payload,) if scales and event is not None else None
        return output, None, deep_ep.EventOverlap(event, extra_tensors=held)

    def destroy(self) -> None:
        mega_moe = getattr(self, "humming_mega_moe_session", None)
        if mega_moe is not None:
            mega_moe.destroy()
            self.humming_mega_moe_session = None
        if self.runtime is not None:
            self.runtime.destroy()
            self.runtime = None
        self.nccl_handle = None


@triton.jit(do_not_specialize=["n"])
def _initialize_recv_ids(ids, weights, psum, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(ids + i, -1, i < n)
    tl.store(weights + i, 0.0, i < n)
    tl.store(psum + i, 0, i < 32)


def _make_recv_metadata(payload, topk_weights, capacity, topk, world_size, tile=256):
    # Keep the sentinel and zero padding contractual. Graph replay may reduce
    # the number of messages from one step to the next, including to zero.
    n = capacity * topk
    if (
        envs.VLLM_TK300_FP4_DECODE
        and world_size == 32
        and topk in (3, 6)
        and 0 < n <= 24576
        and topk_weights.dtype == torch.float32
        and payload.device == topk_weights.device
        and payload.is_cuda
    ):
        ids = torch.empty((capacity, topk), dtype=torch.int32, device=payload.device)
        weights = topk_weights.new_empty((capacity, topk))
        psum = ids.new_empty((world_size,))
        _initialize_recv_ids[(triton.cdiv(n, tile),)](
            ids,
            weights,
            psum,
            n,
            BLOCK=tile,
            num_warps=1,
        )
    else:
        ids = torch.full((capacity, topk), -1, dtype=torch.int32, device=payload.device)
        weights = topk_weights.new_zeros((capacity, topk))
        psum = torch.zeros(world_size, dtype=torch.int32, device=payload.device)
    return ids, weights, psum


_return_quant_logged = False
_return_quant_logger = init_logger(__name__)


@triton.jit
def _pack_i8_rows(
    X, Bytes, Floats, Ends, H: tl.constexpr, G: tl.constexpr, TILE: tl.constexpr
):
    row = tl.program_id(0) // (H // TILE)
    if row >= tl.load(Ends):
        return
    first = tl.program_id(0) % (H // TILE) * TILE
    cols = first + tl.arange(0, TILE)
    x = tl.load(X + row * H + cols).to(tl.float32)
    blocks = tl.reshape(x, (TILE // G, G))
    mx = tl.max(tl.abs(blocks), axis=1)
    # Avoid inverted zero or denormal scales for empty subblocks.
    scale = tl.maximum(mx, 1.0e-32) * (1.0 / 127.0)
    z = blocks / scale[:, None]
    code = tl.extra.cuda.libdevice.rint(tl.maximum(-127.0, tl.minimum(127.0, z)))
    code = tl.reshape(code.to(tl.int8), (TILE,))
    packed_width: tl.constexpr = H + (H // G) * 4
    tl.store(Bytes + row * packed_width + cols, code.to(tl.uint8, bitcast=True))
    groups = first // G + tl.arange(0, TILE // G)
    tl.store(Floats + row * (packed_width // 4) + H // 4 + groups, scale)


def _magic_int8(inputs, psum, group_size, tile=1024):
    rows, hidden = inputs.shape
    groups = hidden // group_size
    assert inputs.is_contiguous() and inputs.dtype == torch.bfloat16
    assert hidden % tile == tile % group_size == groups % 4 == 0
    assert group_size >= 16 and group_size % 16 == 0
    result = inputs.new_empty((rows, hidden + 4 * groups), dtype=torch.uint8)
    if rows:
        _pack_i8_rows[(rows * (hidden // tile),)](
            inputs,
            result,
            result.view(torch.float32),
            psum[-1:],
            hidden,
            group_size,
            tile,
            num_warps=tile // 256,
        )
    return result, groups
