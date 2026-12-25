"""Runtime control-plane contract between Scheduler and speculative workers.

Boundary rules (enforced by ``scripts/lint/check_spec_boundaries.py``):
- Core layers (``managers``, ``mem_cache``, ``model_executor``) talk to live
  speculative workers only through ``BaseSpecWorker`` (runtime lifecycle,
  resource registration, weight updates, observability, and step dispatch) and
  through ``SpeculativeAlgorithm`` / ``CustomSpecAlgo`` (pre-worker and
  target-side hooks in ``spec_info.py`` / ``spec_registry.py``).
- Algorithm workers and kernel plugins are free to fuse across stages and read
  raw KV/buffer views internally, provided every resource they allocate is
  registered at this boundary:
  1. Custom CUDA graph runners implement release/reset and are returned by
     ``cuda_graph_runners()``.
  2. Shared GPU buffers and outputs go through ``CudaGraphBufferRegistry`` /
     ``GraphSharedOutput``.
  3. Draft runners and weight-owning runners are exposed via
     ``draft_model_runners()`` and ``weight_update_runners()``.
"""

from __future__ import annotations

from abc import ABC
from typing import TYPE_CHECKING, Any, Optional

from sglang.srt.configs.draft_parallel import DraftParallelLayout
from sglang.srt.mem_cache.hicache_draft_plan import (
    HiCacheDraftMode,
    HiCacheDraftPlan,
    build_hicache_draft_plan,
)
from sglang.srt.model_executor.graph_memory_usage import (
    merge_graph_memory_usage,
    merge_graph_time_usage,
)
from sglang.srt.runtime_context import get_disagg, get_memory

if TYPE_CHECKING:
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.model_executor.model_runner import (
        ModelRunner,
        SamplingPrewarmResult,
    )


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
        if self.draft_worker is None:
            return []
        return [("draft", runner) for runner in self.draft_worker.draft_runners]

    def draft_model_runners(self) -> tuple[ModelRunner, ...]:
        """Draft ``ModelRunner`` instances that own draft KV pools or graph state."""
        draft_worker = self.draft_worker
        if draft_worker is None:
            return ()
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
    def draft_worker(self) -> Optional[Any]:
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
        return build_hicache_draft_plan(
            self.target_worker.model_runner,
            self.draft_model_runners(),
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
        # pool recomputes it instead.
        if (
            disagg.disaggregation_mode == "decode"
            and disagg.disaggregation_decode_retraction_backup == "cpu_tensor"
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

    def extra_internal_state(self) -> dict[str, Any]:
        """Algorithm-specific fields merged into /get_internal_state."""
        return {}

    def spec_metrics_log_suffix(self) -> Optional[str]:
        """Optional algorithm-specific metrics segment appended to decode logs."""
        return None

    def on_verify_complete_cpu(
        self, num_correct_drafts_per_req: list[int], batch_size: int = 0
    ) -> None:
        """Hook called after verify finishes and accept counts are on CPU.

        Default no-op. Adaptive-aware workers override this to feed the
        controller without forcing a GPU->CPU sync in the worker hot path.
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
