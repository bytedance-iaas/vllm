# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local vocabulary sharding for the DeepSeek-V4.1 target sampler on TK300."""

import socket
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch
import torch.distributed as dist

from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_dp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)
from vllm.platforms import current_platform
from vllm.v1.worker.dp_utils import should_skip_dp_coordination

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.dp_utils import DPSyncState

logger = init_logger(__name__)


class TK300PeerLMHead:
    """Run independent DP ranks' heads as one local vocabulary-parallel GEMM."""

    def __init__(
        self, config: VllmConfig, head: ParallelLMHead, logits: LogitsProcessor
    ) -> None:
        from iaas_kernels.rdma.tk300_lm_head import (
            HIDDEN,
            MAX_ROWS,
            TP,
            VOCAB,
            TK300LMHead,
        )

        parallel = config.parallel_config
        if (
            not current_platform.is_cuda()
            or parallel.tensor_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or parallel.data_parallel_size < TP
            or parallel.enable_elastic_ep
            or parallel.enable_fault_tolerance
            or parallel.enable_batch_sharded_sampling
            or parallel.use_ubatching
            or config.lora_config is not None
            or config.model_config.enable_sleep_mode
            or config.weight_transfer_config is not None
        ):
            raise ValueError("TK300 peer LM head requires static TP1/PP1/CP1 GPU DP")
        if (
            type(head.quant_method) is not UnquantizedEmbeddingMethod
            or head.weight.dtype != torch.bfloat16
            or head.weight.shape != (VOCAB, HIDDEN)
            or not head.weight.is_contiguous()
            or type(logits) is not LogitsProcessor
            or logits.head_dtype not in (None, torch.bfloat16)
            or logits.vocab_size != VOCAB
            or logits.soft_cap is not None
            or logits.scale != 1
            or logits.logits_as_input
        ):
            raise ValueError(
                "TK300 peer LM head requires a plain BF16 129280×5120 head"
            )

        dp = get_dp_group()
        props = torch.cuda.get_device_properties(head.weight.device)
        bus = (
            f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:"
            f"{props.pci_device_id:02x}.0"
        )
        switch = (Path("/sys/bus/pci/devices") / bus).resolve(strict=True).parents[1]
        gathered: list[tuple[str, str, str] | None] = [None] * dp.world_size
        dist.all_gather_object(
            gathered, (socket.gethostname(), str(switch), bus), group=dp.cpu_group
        )
        nodes = cast(list[tuple[str, str, str]], gathered)
        by_switch = defaultdict(list)
        for index, (host, pci_switch, _) in enumerate(nodes):
            by_switch[host, pci_switch].append(index)
        if any(
            len(indices) != TP or len({nodes[i][2] for i in indices}) != TP
            for indices in by_switch.values()
        ):
            raise ValueError("TK300 peer LM head needs four GPUs on each PCIe switch")

        self.dp_indices = next(
            indices for indices in by_switch.values() if dp.rank_in_group in indices
        )
        ranks = [dp.ranks[i] for i in self.dp_indices]
        self.group = dist.new_group(
            ranks,
            backend="nccl",
            use_local_synchronization=True,
            device_id=head.weight.device,
        )
        self.head = head
        self.max_rows = MAX_ROWS
        self.impl = TK300LMHead(self.group, max_rows=self.max_rows, prebuilt_only=True)
        self.repack_weight()
        self._logged_projection = False
        logger.info("TK300 peer LM head ready on ranks %s", ranks)

    def repack_weight(self) -> None:
        self.impl.pack_weight(self.head.weight)

    def project(
        self, hidden: torch.Tensor, dp_state: "DPSyncState | None"
    ) -> torch.Tensor | None:
        if dp_state is None or should_skip_dp_coordination():
            return None
        # These are the agreed graph bounds, or the real token counts in eager
        # mode. They also bound logits rows after adaptive verification refill.
        counts = dp_state.num_tokens_across_dp
        rows = max(int(counts[i]) for i in self.dp_indices)
        if rows > self.max_rows:
            return None
        if not self._logged_projection:
            logger.info("TK300 peer LM head active, group row bound %d", rows)
            self._logged_projection = True
        return self.project_graph(hidden, rows)

    def project_graph(self, hidden: torch.Tensor, graph_rows: int) -> torch.Tensor:
        return self.impl.forward(hidden, graph_rows=graph_rows)

    def close(self) -> None:
        self.impl.close()
        dist.destroy_process_group(self.group)
