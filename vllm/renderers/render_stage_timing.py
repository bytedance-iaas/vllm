# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-request stage receipts for the dedicated DeepSeek V4.1 renderer."""

from contextvars import ContextVar
from dataclasses import dataclass

from vllm.v1.observability.level import ObsLevel, read_level

RENDER_STAGE_HEADERS = read_level(ingress=True) in (
    ObsLevel.L2_STAGE,
    ObsLevel.L3_CANARY,
)


@dataclass(slots=True)
class RenderStageTiming:
    template_queue_ms: float = 0.0
    template_apply_ms: float = 0.0
    tokenize_ms: float = 0.0
    prefix_reused_tokens: int = 0

    def headers(self) -> dict[str, str]:
        return {
            "X-Dsv41-Template-Queue-Ms": f"{self.template_queue_ms:.3f}",
            "X-Dsv41-Template-Apply-Ms": f"{self.template_apply_ms:.3f}",
            "X-Dsv41-Tokenize-Ms": f"{self.tokenize_ms:.3f}",
            "X-Dsv41-Prefix-Reused-Tokens": str(self.prefix_reused_tokens),
        }


render_stage_timing: ContextVar[RenderStageTiming | None] = ContextVar(
    "dsv41_render_stage_timing", default=None
)
