# SPDX-License-Identifier: Apache-2.0
"""Panel layout for a Humming MXMMA warp in a TK300 EP32 cooperative grid."""

import torch


def _scale_words(raw: torch.Tensor, warp_width: int) -> torch.Tensor:
    # Each lane quad holds two column pairs for two successive K32 steps.
    sf = raw.reshape(*raw.shape[:-3], 2, warp_width, 8, 4)
    body = sf[..., : warp_width // 4 * 4, :, :]
    lead = body.shape[:-3]
    body = body.reshape(*lead, -1, 2, 2, 8, 2, 2)
    body = body.permute(*range(len(lead)), -6, -3, -2, -5, -4, -1).contiguous()
    body = body.reshape(*lead, -1, 8, 4)
    if warp_width == 9:
        body = torch.cat((body, sf[..., -1:, :, :]), dim=-3)
    return body.flatten(-4).view(torch.int32)


def pack(
    weight: torch.Tensor, scales: torch.Tensor, *, rotate: bool = False
) -> torch.Tensor:
    """Produce contiguous expert rows, including scales for in-place EPLB."""
    e, n, half_k = weight.shape
    gate = (n, half_k) == (4608, 2560)
    if not gate and (n, half_k) != (5120, 1152):
        raise ValueError("expected gate/up or down for H=5120 and I=2304")
    if weight.element_size() != 1 or scales.shape != (e, n, half_k // 16):
        raise ValueError("expected MXFP4 bytes with one E8M0 scale per K32")
    if scales.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise TypeError("expected raw E8M0 scales")
    stripes = half_k // 64
    data = weight.contiguous().view(torch.int16)
    data = data.reshape(e, n // 8, 8, stripes, 4, 2, 4)
    data = data.permute(0, 1, 3, 2, 6, 4, 5).contiguous().view(torch.int32)
    data = data.reshape(e, n // 8, stripes, 32, 4)
    # Humming repack_native_mxf8f6f4 places K0:4 and K4:8 in opposite
    # nibbles of the same word. Repack at load time, never during replay.
    lo = data & 0xFFFF
    hi = (data >> 16) & 0xFFFF
    lo = (lo | (lo << 8)) & 0x00FF00FF
    hi = (hi | (hi << 8)) & 0x00FF00FF
    data = ((lo | (lo << 4)) & 0x0F0F0F0F) | (((hi | (hi << 4)) & 0x0F0F0F0F) << 4)
    if rotate:
        # Place the low FP4 nibble at bits [5:2] upfront. The other half
        # can then use a single funnel shift followed by the same mask.
        data = (data << 2) | ((data >> 30) & 3)
    sf = scales.contiguous().view(torch.uint8)
    sf = sf.reshape(e, n // 8, 8, stripes, 4).transpose(2, 3)

    def panels(start: int, groups: int, width: int):
        count = groups * width
        w = data[:, start : start + count]
        s = sf[:, start : start + count]
        w = w.reshape(e, groups, width, stripes, 32, 4).transpose(2, 3)
        s = s.reshape(e, groups, width, stripes, 8, 4).transpose(2, 3)
        return w.flatten(-3), _scale_words(s, width // 2)

    if gate:
        g, gs = panels(0, 36, 8)
        u, us = panels(288, 36, 8)
        packed = torch.cat((g, u, gs, us), dim=-1)
    else:
        # W2 has 32 N144 groups and four N128 groups. Keep the small tail
        # packed, with the original byte count and no padding between experts.
        wide = torch.cat(panels(0, 32, 18), dim=-1)
        tail = torch.cat(panels(576, 4, 16), dim=-1)
        packed = torch.cat((wide.flatten(1), tail.flatten(1)), dim=1)
    return packed.reshape(e, -1)


def views(panel: torch.Tensor, gate: bool):
    """Storage views for the EP32 launcher. Device code owns stripe addressing."""
    e = panel.shape[0]
    words = 4096 if gate else 2048
    storage = panel.view(e, 18 if gate else 40, 40 if gate else 18, words * 17 // 16)
    return storage[..., :words], storage[..., words:].view(torch.uint8)
