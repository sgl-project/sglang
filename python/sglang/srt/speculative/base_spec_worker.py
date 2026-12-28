from __future__ import annotations

from abc import ABC
from typing import TYPE_CHECKING, Any, Optional

from sglang.srt.configs.draft_parallel import DraftParallelLayout
from sglang.srt.mem_cache.common import register_cpu_retraction_draft_pools
from sglang.srt.mem_cache.hicache_draft_plan import (
    HiCacheDraftMode,
    HiCacheDraftPlan,
    build_hicache_draft_plan,
)
from sglang.srt.model_executor.graph_memory_usage import (
    summarize_graph_memory_usage,
    summarize_graph_time_usage,
)
from sglang.srt.speculative.draft_worker_common import (
    alloc_draft_runner_memory_pool,
    collect_cuda_graph_runners,
)

if TYPE_CHECKING:
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.model_executor.model_runner import (
        ModelRunner,
        SamplingPrewarmResult,
    )


class BaseSpecWorker(ABC):
    _draft_worker: Optional[Any] = None
    _hicache_draft_plan = HiCacheDraftPlan()
    draft_parallel_layout: DraftParallelLayout | None = None
    draft_weight_update_error: Optional[str] = None
    draft_kv_ring: Optional[Any] = None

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

    def draft_model_runners(self) -> tuple[ModelRunner, ...]:
        """All draft ``ModelRunner`` instances owned by this worker; () when none."""
        return ()

    def token_indexed_draft_runners(self) -> tuple[ModelRunner, ...]:
        """Draft runners whose KV pool is indexed by target token ids."""
        return self.draft_model_runners()

    def fixed_kv_overhead_bytes(self, req_to_token_rows: int) -> int:
        """Request-scoped draft GPU memory deducted from the KV budget before sizing."""
        return 0

    def weight_update_runners(self) -> list[tuple[str, ModelRunner]]:
        """(role, runner) pairs weight ops apply to; [] when the draft owns no weights."""
        runners = self.draft_model_runners()
        if not runners:
            return []
        if len(runners) == 1:
            return [("draft", runners[0])]
        return [(f"draft_{i}", runner) for i, runner in enumerate(runners)]

    @property
    def primary_draft_kv_pool(self) -> Optional[object]:
        for runner in self.draft_model_runners():
            if not runner.owns_kv_pool:
                continue
            # A fused draft's KV lives in the target's unified arena, not a standalone pool.
            if runner.runner_ids.is_fused_draft:
                return None
            return runner.token_to_kv_pool
        return None

    @property
    def target_worker(self) -> TpModelWorker:
        return self._target_worker

    @property
    def draft_worker(self) -> Optional[Any]:
        return self._draft_worker

    @property
    def graph_memory_usage(self) -> dict[str, float]:
        return summarize_graph_memory_usage(self.cuda_graph_runners())

    @property
    def graph_time_usage(self) -> dict[str, float]:
        return summarize_graph_time_usage(self.cuda_graph_runners())

    @property
    def weight_load_time(self) -> float:
        return sum(
            (runner.weight_load_time for runner in self.draft_model_runners()),
            0.0,
        )

    def prewarm_sampling(self) -> SamplingPrewarmResult:
        return self.target_worker.model_runner.prewarm_sampling()

    @property
    def preloaded_weights_bytes(self) -> int:
        return sum(
            runner.preloaded_weights_bytes for runner in self.draft_model_runners()
        )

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

    def init_memory_pool(self) -> None:
        pool, allocator, sampling_params_pool = self.target_worker.get_memory_pool()
        self.alloc_memory_pool(
            memory_pool_config=self.target_worker.model_runner.memory_pool_config,
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=allocator,
            sampling_params_pool=sampling_params_pool,
        )
        self.init_hicache_draft_plan()
        register_cpu_retraction_draft_pools(
            allocator=allocator,
            draft_runners=self.draft_model_runners(),
            exclude_pools=(
                (self.draft_kv_ring.pool,) if self.draft_kv_ring is not None else ()
            ),
        )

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
        else:
            alloc_draft_runner_memory_pool(
                self.draft_model_runners(),
                memory_pool_config=memory_pool_config,
                req_to_token_pool=req_to_token_pool,
                token_to_kv_pool_allocator=token_to_kv_pool_allocator,
                sampling_params_pool=sampling_params_pool,
            )
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator

    def init_attention_backends(self):
        if self.draft_worker is not None:
            self.draft_worker.init_attention_backends()
        else:
            for runner in self.draft_model_runners():
                runner.init_attention_backends()

    def init_cuda_graphs(self):
        if self.draft_worker is not None:
            self.draft_worker.init_cuda_graphs()
        else:
            for runner in self.draft_model_runners():
                runner.init_cuda_graphs()

    def cuda_graph_runners(self) -> list:
        """The graph runners init_cuda_graphs() captured, for release at shutdown.
        The target's are the scheduler's to release; a worker that captures more
        in init_cuda_graphs() adds those runners here."""
        if self.draft_worker is not None:
            return self.draft_worker.cuda_graph_runners()
        return collect_cuda_graph_runners(self.draft_model_runners())

    def extra_internal_state(self) -> dict[str, Any]:
        """Extra /get_internal_state entries; values must be msgpack-native."""
        return {}

    def spec_metrics_log_suffix(self) -> Optional[str]:
        """Metrics fragment without a trailing ', ' separator, or None."""
        return None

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
