from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.configs.draft_parallel import DraftParallelLayout
from sglang.srt.configs.model_config import uses_compressed_kv_attention
from sglang.srt.mem_cache.kv.decl import STATE_PART
from sglang.srt.model_executor.graph_memory_usage import (
    merge_graph_memory_usage,
    merge_graph_time_usage,
)
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_memory,
    get_parallel,
    get_schedule,
)

if TYPE_CHECKING:
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.model_executor.model_runner import (
        ModelRunner,
        SamplingPrewarmResult,
    )
    from sglang.srt.model_executor.runner import BaseRunner
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

logger = logging.getLogger(__name__)


class HiCacheDraftMode(str, Enum):
    NONE = "none"
    FUSED = "fused"
    PACKED = "packed"
    SIDECAR = "sidecar"


@dataclass(frozen=True, slots=True)
class HiCacheDraftPlan:
    mode: HiCacheDraftMode = HiCacheDraftMode.NONE
    device_pools: tuple[object, ...] = ()


def _can_pack_hicache_mtp(
    spec_algorithm: SpeculativeAlgorithm,
    draft_runners: tuple[ModelRunner, ...],
    *,
    target_pool,
) -> bool:
    is_nextn_mtp = (
        spec_algorithm.is_eagle()
        and not spec_algorithm.is_eagle3()
        and all(
            runner.model_config.num_nextn_predict_layers for runner in draft_runners
        )
    )
    is_dspark_compressed_kv = (
        spec_algorithm.is_dspark()
        and uses_compressed_kv_attention(draft_runners[0].model_config.hf_config)
    )
    if not (is_nextn_mtp or is_dspark_compressed_kv):
        return False
    memory = get_memory()
    uses_host_pool = memory.enable_hierarchical_cache or (
        not memory.enable_unified_cache_external_linker
        and (
            get_disagg().disaggregation_decode_retraction_backup == "host_pool"
            or get_disagg().disaggregation_decode_enable_offload_kvcache
        )
    )
    if not uses_host_pool:
        return True
    draft_pools = tuple(runner.token_to_kv_pool for runner in draft_runners)
    from sglang.srt.mem_cache.sparse_mqa_kv_pool import SparseMqaTokenToKVPool

    # A BF16 draft cannot share the target's packed FP8 host rows. The
    # direct linker registers device buffers with their individual strides.
    if isinstance(target_pool, SparseMqaTokenToKVPool):
        return memory.enable_unified_cache_external_linker or all(
            pool.dtype == target_pool.dtype for pool in draft_pools
        )
    if _packed_swa_rows_match_target(target_pool, draft_pools):
        return True
    logger.info("HiCache draft SWA page size differs from target; using DRAFT_SWA.")
    return False


def _packed_swa_rows_match_target(target_pool, draft_pools) -> bool:
    """Whether every packed draft SWA row fits the target SWA host pages.

    A DSpark draft keeps its own architecture: a V4 draft under a V4.1 target
    has 608 B rows against the target's 544 B pages, so it needs a DRAFT_SWA
    sidecar instead of the target's packed SWA rows.
    """
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    if not isinstance(target_pool, DeepSeekV4TokenToKVPool):
        return True
    target_swa = target_pool.swa_kv_pool
    if target_swa is None:
        return True
    target_row_bytes = target_swa.paged_buffer_info().page_bytes
    for draft in draft_pools:
        if not isinstance(draft, DeepSeekV4TokenToKVPool):
            continue
        draft_swa = draft.swa_kv_pool
        if draft_swa is None:
            continue
        if draft_swa.paged_buffer_info().page_bytes != target_row_bytes:
            return False
    return True


def _check_hicache_draft_dcp_layout(
    mode: HiCacheDraftMode, draft_pools: tuple[object, ...]
) -> None:
    """Under DCP, packed host rows translate a draft with the target's owner
    rule, while a sidecar mirrors it untranslated. A DSA draft pool records
    which of the two layouts it has, so refuse a plan that reads the other."""
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool

    dsa_pools = [pool for pool in draft_pools if isinstance(pool, DSATokenToKVPool)]
    if not dsa_pools or get_parallel().attn_dcp_size <= 1:
        return
    if mode == HiCacheDraftMode.PACKED and any(p.dcp_replicated for p in dsa_pools):
        raise NotImplementedError(
            "HiCache packs this DSA MTP draft into the target's DCP-sharded "
            "host rows, but its device KV pool is replicated across the DCP "
            "group. The draft KV must shard like the target."
        )
    if mode == HiCacheDraftMode.SIDECAR and not all(
        p.dcp_replicated for p in dsa_pools
    ):
        raise NotImplementedError(
            "HiCache mirrors this DSA draft in an untranslated sidecar, but its "
            "device KV pool is DCP-sharded. Only a packed NextN MTP draft "
            "shares the target's DCP translation."
        )


class EagleDraftWorkerBase(ABC):
    # topk=1 chain constants for draft_forward's fast path; None when topk > 1.
    _topk1_parents_prealloc: Optional[torch.Tensor] = None
    _topk1_score_indices_prealloc: Optional[torch.Tensor] = None
    # Set by _capture_cuda_graphs(); None while nothing is captured.
    cuda_graph_runner: Optional[BaseRunner] = None
    cuda_graph_runner_for_draft_extend: Optional[BaseRunner] = None

    def __init__(self) -> None:
        self._specialized_graph_memory_usage: dict[str, float] = {}
        self._specialized_graph_time_usage: dict[str, float] = {}

    def refresh_weight_copies(self) -> None:
        """Re-derive weights the draft copied from the target, after an online update."""
        return

    @abstractmethod
    def draft():
        pass

    @abstractmethod
    def draft_extend():
        pass

    @property
    def draft_runners(self) -> list[ModelRunner]:
        """All draft model runners; multi-layer eagle overrides with its
        per-step runner list."""
        return [self.draft_runner]

    @property
    def graph_memory_usage(self) -> dict[str, float]:
        return merge_graph_memory_usage(
            *(runner.graph_memory_usage for runner in self.draft_runners),
            self._specialized_graph_memory_usage,
        )

    @property
    def graph_time_usage(self) -> dict[str, float]:
        return merge_graph_time_usage(
            *(runner.graph_time_usage for runner in self.draft_runners),
            self._specialized_graph_time_usage,
        )

    @property
    def weight_load_time(self) -> float:
        return sum(runner.weight_load_time for runner in self.draft_runners)

    @property
    def preloaded_weights_bytes(self) -> int:
        return sum(runner.preloaded_weights_bytes for runner in self.draft_runners)

    def alloc_memory_pool(self, **kwargs):
        pass

    def init_attention_backends(self):
        """Subclasses wrap this with their context managers (draft_tp_context,
        draft_model_scope, etc.) rather than reimplementing it."""
        self.draft_worker.init_attention_backends()
        self.init_attention_backend()

    def init_cuda_graphs(self):
        """Capture draft graphs (decode disabled on the draft TpModelWorker)."""
        self.draft_worker.init_cuda_graphs(capture_decode_cuda_graph=False)
        self._capture_cuda_graphs()

    def cuda_graph_runners(self) -> list:
        """The graph runners init_cuda_graphs() captured, for release at shutdown."""
        return [
            *self.draft_worker.cuda_graph_runners(),
            self.cuda_graph_runner,
            self.cuda_graph_runner_for_draft_extend,
        ]

    def _rebuild_topk1_chain_buffers(self) -> None:
        # For topk=1 the draft tree degenerates to a chain, so parent_list and
        # top_scores_index are runtime-invariant. Must be rebuilt after any
        # change to speculative_num_steps / speculative_num_draft_tokens.
        if self.topk != 1:
            return
        # _override_worker_state can set both directly, bypassing the hook that
        # pins this relation; the fast path is only valid when it holds.
        assert self.speculative_num_draft_tokens == self.speculative_num_steps + 1, (
            "topk=1 requires speculative_num_draft_tokens == speculative_num_steps + 1, "
            f"got {self.speculative_num_draft_tokens} and {self.speculative_num_steps}"
        )
        num_steps = self.speculative_num_steps
        decode_max_bs = (
            get_exec().graph.cuda_graph_config.decode.max_bs
            if get_exec().graph.cuda_graph_config is not None
            else None
        )
        max_bs = max(
            decode_max_bs or 0,
            get_schedule().max_running_requests or 0,
            1,
        )
        # A single-step chain has no parent entries (slow path drops the last
        # step). repeat (not expand): the kernel reads these as contiguous.
        parent_width = num_steps if num_steps > 1 else 0
        self._topk1_parents_prealloc = torch.arange(
            -1, parent_width - 1, dtype=torch.long, device=self.device
        ).repeat(max_bs, 1)
        self._topk1_score_indices_prealloc = torch.arange(
            num_steps, dtype=torch.long, device=self.device
        ).repeat(max_bs, 1)


class BaseSpecWorker(ABC):
    _hicache_draft_plan = HiCacheDraftPlan()
    draft_parallel_layout: DraftParallelLayout | None = None
    draft_weight_update_error: Optional[str] = None

    def __init__(self) -> None:
        self._additional_graph_memory_usage: dict[str, float] = {}
        self._additional_graph_time_usage: dict[str, float] = {}

    @property
    def hicache_draft_plan(self) -> HiCacheDraftPlan:
        return self._hicache_draft_plan

    @property
    def draft_window_reaches(self) -> dict[str, int]:
        """Reader reaches from committed length, keyed by actual storage band."""
        return {}

    def refresh_weight_copies(self) -> None:
        """Re-derive weights the draft copied from the target, after an online update."""
        return

    def weight_update_runners(self) -> list[tuple[str, ModelRunner]]:
        """(role, runner) pairs weight ops apply to; [] when the draft owns no weights."""
        # NGRAM and UNO have no draft model
        if self.draft_worker is None:
            return []
        return [("draft", runner) for runner in self.draft_worker.draft_runners]

    def draft_model_runners(self) -> tuple[ModelRunner, ...]:
        spec_algorithm = self.target_worker.model_runner.spec_algorithm
        draft_worker = self.draft_worker
        if (
            draft_worker is None
            or spec_algorithm.is_ngram()
            or spec_algorithm.is_frozen_kv_mtp()
            or spec_algorithm.is_dfly()
        ):
            return ()
        if spec_algorithm.is_dflash_family():
            return (draft_worker.model_runner,)
        return tuple(draft_worker.draft_runners)

    @property
    def primary_draft_kv_pool(self) -> Optional[object]:
        draft_runners = self.draft_model_runners()
        if not draft_runners:
            return None
        # A fused draft's KV lives in the target's pool: it has none of its own.
        if draft_runners[0].runner_ids.is_fused_draft:
            return None
        return draft_runners[0].token_to_kv_pool

    @property
    def target_worker(self) -> TpModelWorker:
        return self._target_worker

    @property
    def draft_worker(self) -> Optional[EagleDraftWorkerBase | TpModelWorker]:
        # dflash / dspark drive the draft model through a plain TpModelWorker;
        # ngram has no draft worker at all (returns None via its override).
        return self._draft_worker

    @property
    def graph_memory_usage(self) -> dict[str, float]:
        if self.draft_worker is None:
            draft_memory_usage = None
        else:
            draft_memory_usage = self.draft_worker.graph_memory_usage
        return merge_graph_memory_usage(
            draft_memory_usage,
            self._additional_graph_memory_usage,
        )

    @property
    def graph_time_usage(self) -> dict[str, float]:
        if self.draft_worker is None:
            draft_time_usage = None
        else:
            draft_time_usage = self.draft_worker.graph_time_usage
        return merge_graph_time_usage(
            draft_time_usage,
            self._additional_graph_time_usage,
        )

    @property
    def weight_load_time(self) -> float:
        if self.draft_worker is None:
            return 0.0
        return self.draft_worker.weight_load_time

    def prewarm_sampling(self) -> SamplingPrewarmResult:
        return self.target_worker.model_runner.prewarm_sampling()

    @property
    def preloaded_weights_bytes(self) -> int:
        if self.draft_worker is None:
            return 0
        return self.draft_worker.preloaded_weights_bytes

    @property
    def last_shared_read_runner(self):
        # The runner that runs the step's LAST shared-buffer-reading phase --
        # it owns the read-done event the scheduler's WAR barrier waits on.
        # Default is the target runner; override if the last phase runs
        # elsewhere (eagle's draft_extend runs on the draft runner).
        return self.target_worker.model_runner

    @property
    def spec_v2_attn_backends(self) -> tuple:
        """Attn backends touched by spec_v2 forward; OR-ed by decide_needs_cpu_seq_lens.
        Default returns target only; subclasses extend with draft backends."""
        return (self.target_worker.model_runner.attn_backend,)

    def clear_cache_pool(self):
        """Default no-op: the allocator and kv cache pool are shared with the
        target worker and cleared by the scheduler."""
        # TODO: move this method to BaseTpWorker and call through self.model_runner
        pass

    def _build_hicache_draft_plan(self) -> HiCacheDraftPlan:
        target_model_runner = self.target_worker.model_runner
        target_model_runner.mtp_draft_device_pools = ()
        target_model_runner.mtp_draft_mamba_pools = ()
        spec_algorithm = target_model_runner.spec_algorithm
        has_full_hicache_consumer = (
            get_memory().enable_hierarchical_cache
            or get_memory().enable_unified_cache_external_linker
            or get_disagg().disaggregation_decode_retraction_backup == "host_pool"
        )
        if not (
            has_full_hicache_consumer
            or get_disagg().disaggregation_decode_enable_offload_kvcache
        ):
            return HiCacheDraftPlan()

        draft_runners = self.draft_model_runners()
        if not draft_runners:
            return HiCacheDraftPlan()
        draft_pools = tuple(runner.token_to_kv_pool for runner in draft_runners)
        if any(runner.runner_ids.is_fused_draft for runner in draft_runners):
            from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
                validate_fused_hicache_draft,
            )

            validate_fused_hicache_draft(
                target_config=target_model_runner.kv_cache_configurator,
                draft_device_pools=draft_pools,
            )
            # The target's page envelopes already carry every draft layer.
            # Packing or adding a sidecar would back up the same bytes twice.
            return HiCacheDraftPlan(
                mode=HiCacheDraftMode.FUSED, device_pools=draft_pools
            )
        if _can_pack_hicache_mtp(
            spec_algorithm,
            draft_runners,
            target_pool=target_model_runner.token_to_kv_pool,
        ):
            _check_hicache_draft_dcp_layout(HiCacheDraftMode.PACKED, draft_pools)
            target_model_runner.mtp_draft_device_pools = draft_pools
            target_mamba_pool = (
                target_model_runner.token_to_kv_pool.layer_router.part_view(STATE_PART)
            )
            draft_mamba_pools = tuple(
                runner.token_to_kv_pool.layer_router.part_view(STATE_PART)
                for runner in draft_runners
            )
            # Shared state is already backed up with the target. Separate
            # draft state follows the target's Mamba slot indices.
            if any(
                pool is not None and pool is not target_mamba_pool
                for pool in draft_mamba_pools
            ):
                if not has_full_hicache_consumer:
                    # Decode offload does not support Mamba state pools.
                    target_model_runner.mtp_draft_device_pools = ()
                    return HiCacheDraftPlan()
                assert target_mamba_pool is not None, (
                    "Packed draft state requires target Mamba slot indices"
                )
                assert all(
                    pool is not None and pool is not target_mamba_pool
                    for pool in draft_mamba_pools
                ), "Packed MTP requires separate state for every draft layer"
                target_model_runner.mtp_draft_mamba_pools = draft_mamba_pools
            return HiCacheDraftPlan(
                mode=HiCacheDraftMode.PACKED,
                device_pools=draft_pools,
            )

        if not has_full_hicache_consumer:
            # DecodeKVCacheOffloadManager consumes packed/fused MTP layouts only;
            # skip registering unwired draft sidecar plans (e.g. EAGLE3 / DFlash).
            return HiCacheDraftPlan()

        if get_memory().enable_unified_cache_external_linker and len(draft_pools) > 1:
            raise NotImplementedError(
                "The external linker supports one non-packed draft KV pool."
            )

        # Preserve the legacy non-packed HiCache behavior: multi-layer
        # EAGLE registers only the first draft runner as the sidecar.
        sidecar_pools = draft_pools[:1]
        _check_hicache_draft_dcp_layout(HiCacheDraftMode.SIDECAR, sidecar_pools)
        return HiCacheDraftPlan(
            mode=HiCacheDraftMode.SIDECAR,
            device_pools=sidecar_pools,
        )

    def init_hicache_draft_plan(self) -> None:
        self._hicache_draft_plan = self._build_hicache_draft_plan()

    def _wait_for_fused_hicache_load(self, batch) -> None:
        if (
            self.hicache_draft_plan.mode == HiCacheDraftMode.FUSED
            and batch.hicache_consumer_index >= 0
        ):
            counter = self.target_worker.hicache_layer_transfer_counter
            # A draft's layer ids do not identify target transfer events. Wait
            # before dispatch so CUDA graph replay observes this dependency too.
            counter.events[batch.hicache_consumer_index].wait(counter.num_layers - 1)

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        sampling_params_pool=None,
    ):
        if self.draft_worker is not None:
            self.draft_worker.alloc_memory_pool(
                memory_pool_config=memory_pool_config,
                req_to_token_pool=req_to_token_pool,
                token_to_kv_pool_allocator=token_to_kv_pool_allocator,
                sampling_params_pool=sampling_params_pool,
            )
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        from sglang.srt.mem_cache.common import retraction_needs_rebootstrap

        disagg = get_disagg()
        # Only PD decode with cpu_tensor backup copies KV to CPU; a rebootstrap
        # pool recomputes it instead. DFlash keeps its own draft-pool registry.
        if (
            disagg.disaggregation_mode == "decode"
            and disagg.disaggregation_decode_retraction_backup == "cpu_tensor"
            and not self.target_worker.model_runner.spec_algorithm.is_dflash_family()
            and not get_memory().enable_unified_memory
            and not retraction_needs_rebootstrap(token_to_kv_pool_allocator)
        ):
            # Multi-layer EAGLE needs every runner.
            draft_pools = tuple(
                runner.token_to_kv_pool for runner in self.draft_model_runners()
            )
            if draft_pools:
                token_to_kv_pool_allocator.register_cpu_retraction_draft_pools(
                    draft_pools
                )

    def init_attention_backends(self):
        if self.draft_worker is not None:
            self.draft_worker.init_attention_backends()

    def init_cuda_graphs(self):
        if self.draft_worker is not None:
            self.draft_worker.init_cuda_graphs()

    def cuda_graph_runners(self) -> list:
        """The graph runners init_cuda_graphs() captured, for release at shutdown.
        The target's are the scheduler's to release; a worker that captures more
        in init_cuda_graphs() adds those runners here."""
        if self.draft_worker is None:
            return []
        return self.draft_worker.cuda_graph_runners()

    def on_verify_complete_cpu(
        self, num_correct_drafts_per_req: list[int], batch_size: int = 0
    ) -> None:
        """Hook called after verify finishes and accept counts are on CPU.

        Default no-op. Adaptive-aware workers override this to feed the
        controller without forcing a GPU→CPU sync in the worker hot path.
        """
        pass

    @property
    def has_bound_runtime(self) -> bool:
        """Whether a kernel build's runtime runs the decode round in place of
        this worker's own round."""
        return False

    def note_request_finished(self, *, rid: str, natural_stop: bool) -> None:
        """Hook called by the batch-result processor when a request finishes.

        Default no-op. DSpark overrides this to settle / censor its
        block-accept estimator state for the finished request.
        """
        pass

    def activate_step_by_batch(self, batch_size: int) -> None:
        """Activate the optimal adaptive step for the current batch size.

        Default no-op. Adaptive-aware workers override this to switch
        the runtime state before each draft round.
        """
        pass
