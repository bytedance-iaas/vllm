# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable
from functools import cached_property
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_events import KVCacheEvent
from vllm.distributed.kv_transfer.kv_connector.v1 import (
    KVConnectorBase_V1,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVRequestPrefetcher,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
    get_offloading_group_ids,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
    OffloadPromMetrics,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.forward_context import ForwardContext
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.kv_offload.base import LookupResult
from vllm.v1.kv_offload.factory import OffloadingSpecFactory
from vllm.v1.kv_offload.tiering.eic import EicTierManager
from vllm.v1.kv_offload.tiering.eic_prefetch import EicPrefetchIntake
from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request


class OffloadingConnector(KVConnectorBase_V1, SupportsHMA):
    @cached_property
    def _bounding_group_ids(self) -> tuple[int, ...]:
        """Prefix-cacheable groups this connector does not offload.

        Never offer tokens for a range some group cannot cover: past such a
        group's own cached prefix its KV would be left unwritten.
        """
        offloaded = set(get_offloading_group_ids(self._kv_cache_config))
        return tuple(
            group_id
            for group_id, group in enumerate(self._kv_cache_config.kv_cache_groups)
            if group.kv_cache_spec.prefix_cacheable and group_id not in offloaded
        )

    @property
    def scheduler(self) -> OffloadingConnectorScheduler:
        assert self.connector_scheduler is not None
        return self.connector_scheduler

    @property
    def requires_kv_delivery(self) -> bool:
        # Runs as kv_both, but is a best-effort cache: a dropped save is just a
        # future cache miss, so opt out of the producer-role default.
        return False

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
        *,
        dsv41_full_prefill_pcp: bool = False,
    ):
        super().__init__(vllm_config, role, kv_cache_config)

        offloading_config = build_offloading_config(
            vllm_config,
            kv_cache_config,
            dsv41_full_prefill_pcp=dsv41_full_prefill_pcp,
        )
        self._canonical_layout = offloading_config.canonical_layout
        spec = OffloadingSpecFactory.create_spec(offloading_config)

        self.connector_scheduler: OffloadingConnectorScheduler | None = None
        self.connector_worker: OffloadingConnectorWorker | None = None
        self._request_prefetcher: KVRequestPrefetcher | None = None
        self._admission_prefix_tier: EicTierManager | None = None
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = OffloadingConnectorScheduler(
                spec, vllm_config, kv_cache_config
            )
        elif role == KVConnectorRole.WORKER:
            self.connector_worker = OffloadingConnectorWorker(
                spec, vllm_config, kv_cache_config
            )

    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        scheduler = self.connector_scheduler
        if scheduler is None:
            return
        manager = scheduler.manager
        if (
            not isinstance(manager, TieringOffloadingManager)
            or len(manager.secondary_tiers) != 1
            or len(scheduler.config.kv_group_configs) != 1
        ):
            return
        tier = manager.secondary_tiers[0]
        group = scheduler.config.kv_group_configs[0]
        if (
            not isinstance(tier, EicTierManager)
            or group.tokens_per_chunk != 128
            or group.sliding_window_size_in_chunks is not None
            or not tier.accepts_prefix_advisory(group.group_idx)
        ):
            return

        if tier.admission_promotion_enabled:
            self._admission_prefix_tier = tier
        elif manager.primary_tier.transfer_only:

            def eligible(request: Request) -> bool:
                params = request.kv_transfer_params
                return not params or (
                    "kv_load_tiers" not in params and "max_load_tokens" not in params
                )

            self._request_prefetcher = EicPrefetchIntake(
                tier, gpu_block_pool, group.group_idx, group.hashes_per_chunk, eligible
            )

    def get_request_prefetcher(self) -> KVRequestPrefetcher | None:
        return self._request_prefetcher

    def shutdown(self) -> None:
        if self.connector_worker is not None:
            self.connector_worker.shutdown()
        if self.connector_scheduler is not None:
            self.connector_scheduler.shutdown()

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)

    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata):
        assert self.connector_worker is not None
        assert isinstance(kv_connector_metadata, OffloadingConnectorMetadata)
        self.connector_worker.handle_preemptions(kv_connector_metadata)

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        super().bind_connector_metadata(connector_metadata)
        worker = self.connector_worker
        if worker is None:
            return
        assert isinstance(connector_metadata, OffloadingConnectorMetadata)
        if connector_metadata.load_jobs:
            # Preempted stores have been fenced and page zeroing is enqueued.
            # The transfer stream waits on that work. Starting here avoids
            # waiting for this step's forward as well in model runner V2.
            worker.submit_loads(connector_metadata)

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, OffloadingConnectorMetadata)
        self.connector_worker.submit_deferred_stores()

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs,
    ) -> None:
        pass

    def wait_for_save(self):
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, OffloadingConnectorMetadata)
        # Defer store jobs until the next step submits them.
        self.connector_worker.prepare_store_kv(self._connector_metadata)

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, OffloadingConnectorMetadata)
        return self.connector_worker.get_finished(finished_req_ids)

    def build_connector_worker_meta(self) -> OffloadingWorkerMetadata | None:
        if self.connector_worker is not None:
            return self.connector_worker.build_connector_worker_meta()
        return None

    def on_new_request(self, request: "Request") -> None:
        assert self.connector_scheduler is not None
        state = self.connector_scheduler.on_new_request(request)
        tier = self._admission_prefix_tier
        if tier is None:
            return
        params = request.kv_transfer_params or {}
        if (
            request.resumable
            or request.skip_reading_prefix_cache
            or not tier.accepts_admission_prompt(request.num_prompt_tokens)
            or "kv_load_tiers" in params
            or "max_load_tokens" in params
        ):
            return
        (group,) = self.connector_scheduler.config.kv_group_configs
        first_idx = group.hashes_per_chunk - 1
        assert self._kv_cache_manager is not None
        pool = self._kv_cache_manager.block_pool
        if (
            len(request.block_hashes) <= first_idx
            or pool.get_cached_block(request.block_hashes[first_idx], [group.group_idx])
            is not None
        ):
            return
        state.update_offload_keys()
        pages = (request.num_prompt_tokens - 1) // group.tokens_per_chunk
        keys = state.group_states[0].offload_keys[:pages]
        manager = self.connector_scheduler.manager
        assert isinstance(manager, TieringOffloadingManager)
        with manager.lock:
            if (
                keys
                and manager.primary_tier.lookup(keys[0], state.req_context)
                is LookupResult.MISS
            ):
                tier.submit_admission_promotion(state.req_context, keys)

    def fits_fresh_sync_load(
        self, request: "Request", num_external_tokens: int
    ) -> bool:
        scheduler = self.connector_scheduler
        if scheduler is None or self._admission_prefix_tier is None:
            return False
        config = scheduler.config
        size = num_external_tokens * config.kv_bytes_per_token
        return 0 < size <= config.sync_load_budget_bytes

    def has_ready_serial_eic_load(self, request: "Request") -> bool:
        tier = self._admission_prefix_tier
        scheduler = self.connector_scheduler
        return (
            tier is not None
            and scheduler is not None
            and scheduler.has_ready_serial_eic_load(request, tier)
        )

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        return self.get_num_new_matched_tokens_for_step(
            request, num_computed_tokens, None
        )

    def get_num_new_matched_tokens_for_step(
        self,
        request: "Request",
        num_computed_tokens: int,
        max_sync_compute_tokens: int | None,
    ) -> tuple[int | None, bool]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(
            request,
            num_computed_tokens,
            max_num_new_tokens=self._max_loadable_tokens(request, num_computed_tokens),
            max_sync_compute_tokens=(
                max_sync_compute_tokens
                if self._admission_prefix_tier is not None
                else None
            ),
        )

    def _max_loadable_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> int | None:
        """How far past ``num_computed_tokens`` a load may reach, if bounded.

        Bounded by the deepest prefix the groups this connector does not
        offload already hold, since nothing refills them beyond it.
        """
        if not self._bounding_group_ids:
            return None
        assert self._kv_cache_manager is not None
        coordinator = self._kv_cache_manager.coordinator
        assert isinstance(coordinator, HybridKVCacheCoordinator)
        _, per_group_hits = coordinator.find_longest_cache_hit_per_group(
            request.block_hashes, request.num_tokens - 1
        )
        bound = min(per_group_hits[group_id] for group_id in self._bounding_group_ids)
        return max(0, bound - num_computed_tokens)

    def get_external_cache_hit_sources(
        self,
        request: "Request",
        num_external_tokens: int,
    ) -> dict[CacheHitSource, int]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_external_cache_hit_sources(
            request, num_external_tokens
        )

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.update_state_after_alloc(
            request, blocks, num_external_tokens
        )

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def has_pending_push_work(self) -> bool:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.has_pending_push_work()

    def update_connector_output(self, connector_output: KVConnectorOutput):
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_connector_output(connector_output)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request)

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request)

    def take_events(self) -> Iterable[KVCacheEvent]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.take_events()

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        if vllm_config.attention_config.hisparse_config is not None:
            return "BLHNC"
        return "LBHNC"

    def reset_cache(self) -> bool | None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.reset_cache()
        return True

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        if self.connector_scheduler is not None:
            return self.connector_scheduler.get_stats()
        return None

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> KVConnectorStats | None:
        return (
            OffloadingConnectorStats(data=data)
            if data is not None
            else OffloadingConnectorStats()
        )

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> KVConnectorPromMetrics:
        return OffloadPromMetrics(
            vllm_config, metric_types, labelnames, per_engine_labelvalues
        )
