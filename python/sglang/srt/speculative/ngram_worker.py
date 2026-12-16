import contextlib
from dataclasses import dataclass
import logging
import time
from typing import List, Optional

import numpy as np
import torch

from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
from sglang.kernels.ops.speculative.reconstruct_tree import (
    reconstruct_indices_from_tree_mask_func,
)
from sglang.srt.configs.model_config import is_deepseek_dsa
from sglang.srt.kernel_plugins.nvidia.speculative_runtime import (
    STOCK_SPECULATIVE_RUNTIME_HOOKS,
)
from sglang.srt.layers.cp.cp_decode_attn_tp import can_defer_cp_decode_attn_tp
from sglang.srt.layers.dp_attention import get_cuda_graph_batch_size_alignment
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.cpu_graph_runner import CPUGraphRunner
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
    with_phase,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import DecodeCudaGraphRunner
from sglang.srt.observability.req_time_stats import set_time_batch
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    get_context,
    get_device,
    get_exec,
    get_schedule,
    get_spec,
    max_speculative_num_draft_tokens,
)
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.adaptive_runtime_state import (
    AdaptiveController,
    SpecRuntimeState,
)
from sglang.srt.speculative.adaptive_spec_params import AdaptiveSpeculativeParams
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker, EagleDraftWorkerBase
from sglang.srt.speculative.cpp_ngram.ngram_corpus import NgramCorpus
from sglang.srt.speculative.eagle_worker_common import (
    accept_draft_tree,
    bind_eagle_runtime_hooks,
)
from sglang.srt.speculative.ngram_info import NgramVerifyInput
from sglang.srt.speculative.spec_utils import (
    commit_mamba_states_after_verify,
    move_accept_tokens_to_target_kvcache,
    prepare_mamba_track_for_verify,
    record_stream_for_v2_verify,
)
from sglang.srt.utils import (
    ceil_align,
    get_available_gpu_memory,
    is_cpu,
    log_info_on_rank0,
)

_is_cpu = is_cpu()

logger = logging.getLogger(__name__)


USE_FULL_MASK = True
# Tail of each request's context inserted into the trie once its prefill ends.
NGRAM_EXTEND_PROMPT_WINDOW = 1024


def _derive_tree_links(
    mask: np.ndarray, bs: int, draft_token_num: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Host-side (retrive_next_token, retrive_next_sibling), matching what
    reconstruct_indices_from_tree_mask produces on device.

    ``mask[b, i, j]`` marks node j as an ancestor of node i, so i's immediate parent
    is the largest such j < i, and both links follow from the parents alone.
    """
    tree = mask.reshape(bs, draft_token_num, draft_token_num)
    node_order = np.arange(draft_token_num)
    ancestors = tree & (node_order < node_order[:, None])
    parents = np.where(ancestors.any(-1), (ancestors * node_order).argmax(-1), -1)

    next_token = np.full((bs, draft_token_num), -1, dtype=np.int64)
    next_sibling = np.full((bs, draft_token_num), -1, dtype=np.int64)
    for b in range(bs):
        # Descending scan, so every k > i is already recorded when i is reached.
        earliest_child_of = {}
        for i in reversed(range(draft_token_num)):
            next_token[b, i] = earliest_child_of.get(i, -1)
            parent = int(parents[b, i])
            if parent >= 0:
                next_sibling[b, i] = earliest_child_of.get(parent, -1)
                earliest_child_of[parent] = i
    return torch.from_numpy(next_token), torch.from_numpy(next_sibling)


@dataclass(frozen=True)
class _NgramBatchViews:
    """Zero-allocation contiguous per-batch-size slices for a fixed draft width."""

    draft_tokens_batch: list[torch.Tensor]
    tree_mask_batch: list[torch.Tensor]
    retrieve_indexes_batch: list[torch.Tensor]
    retrieve_next_token_batch: list[torch.Tensor]
    retrieve_next_sibling_batch: list[torch.Tensor]
    positions_batch: list[torch.Tensor]


class NGRAMWorker(BaseSpecWorker):
    _speculative_runtime_hooks = STOCK_SPECULATIVE_RUNTIME_HOOKS

    def alloc_memory_pool(self, **kwargs):
        # The target memory pool does not exist yet when __init__ runs.
        self.req_to_token_pool, self.token_to_kv_pool_allocator, _ = (
            self._target_worker.get_memory_pool()
        )
        self.max_batch_size = self.model_runner.max_running_requests
        self._init_preallocated_tensors()

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ):
        super().__init__()

        self.server_args = server_args
        self.gpu_id = gpu_id
        self._target_worker = target_worker
        self.model_runner = target_worker.model_runner
        self.page_size = get_schedule().page_size
        self.draft_token_num: int = get_spec().speculative_num_draft_tokens
        self.max_draft_token_num: int = (
            max_speculative_num_draft_tokens() or self.draft_token_num
        )
        self.max_trie_depth: int = get_spec().speculative_ngram_max_trie_depth
        self.speculative_num_draft_tokens = get_spec().speculative_num_draft_tokens
        self.topk = get_spec().speculative_eagle_topk
        self.speculative_num_steps = get_spec().speculative_num_steps
        # req_to_token_pool / token_to_kv_pool_allocator are set in
        # alloc_memory_pool(), after the target pools are allocated.
        self.device = get_device().device

        # rids of the last decode batch; used to erase corpus match state for
        # requests that left the batch (see forward_batch_generation).
        self._prev_decode_rids: set = set()
        self.staged_tree_parts: Optional[tuple] = None
        self.prev_token_ids: list[int] = []
        self.prev_accept_lens: list[int] = []
        self.prev_token_stride: int = 0
        self._batch_views: dict[int, _NgramBatchViews] = {}
        self._has_target_decode_graph: bool = False
        self._zero_step_full_mask: Optional[torch.Tensor] = None

        self.adaptive_controller: Optional[AdaptiveController] = None
        if get_spec().speculative_adaptive:
            self.adaptive_controller = AdaptiveController(
                self,
                AdaptiveSpeculativeParams(
                    initial_steps=self.speculative_num_steps,
                    cfg_path=get_spec().speculative_adaptive_config,
                ),
            )
            self.max_draft_token_num = max(
                self.max_draft_token_num,
                max(self.adaptive_controller.candidate_steps) + 1,
            )

        self.ngram_corpus = NgramCorpus(
            min_bfs_breadth=get_spec().speculative_ngram_min_bfs_breadth,
            max_bfs_breadth=get_spec().speculative_ngram_max_bfs_breadth,
            match_type=get_spec().speculative_ngram_match_type,
            capacity=get_spec().speculative_ngram_capacity,
            max_trie_depth=get_spec().speculative_ngram_max_trie_depth,
            draft_token_num=get_spec().speculative_num_draft_tokens,
            external_sam_budget=get_spec().speculative_ngram_external_sam_budget,
            external_corpus_max_tokens=get_spec().speculative_ngram_external_corpus_max_tokens,
        )
        if get_spec().speculative_ngram_external_corpus_path is not None:
            from sglang.srt.speculative.cpp_ngram.external_corpus import (
                iter_external_corpus_chunks,
            )

            corpus_path = get_spec().speculative_ngram_external_corpus_path
            chunks = list(
                iter_external_corpus_chunks(
                    corpus_path,
                    target_worker.tokenizer,
                    get_spec().speculative_ngram_external_corpus_max_tokens,
                )
            )
            loaded = self.add_external_corpus(corpus_path, chunks)
            self.commit_corpus_load(corpus_path, loaded)
            logger.info(
                "Loaded external ngram corpus '%s' (%d tokens).",
                corpus_path,
                loaded,
            )

    @property
    def draft_worker(self) -> Optional[EagleDraftWorkerBase]:
        # NGRAM has no draft model; drafts come from the CPU-side corpus.
        return None

    def clear_cache_pool(self):
        # Drain queued inserts first, or they land after the reset.
        self.ngram_corpus.synchronize()
        self.ngram_corpus.reset()
        self._prev_decode_rids = set()

    def init_attention_backends(self):
        super().init_attention_backends()
        self._speculative_runtime_hooks = bind_eagle_runtime_hooks(
            self.target_worker, supports_sharded_verify=False
        )

    def init_cuda_graphs(self):
        super().init_cuda_graphs()
        if self.adaptive_controller is not None:
            target_runner = self._target_worker.model_runner
            self._has_target_decode_graph = (
                target_runner.decode_cuda_graph_runner is not None
                and not isinstance(
                    target_runner.decode_cuda_graph_runner, CPUGraphRunner
                )
                and getattr(target_runner, "device", None) != "xpu"
            )
            self.adaptive_controller.register(
                SpecRuntimeState(
                    speculative_num_steps=self.speculative_num_steps,
                    speculative_num_draft_tokens=self.speculative_num_draft_tokens,
                    draft_attn_backend=None,
                    cuda_graph_runner=None,
                    target_attn_backend=target_runner.attn_backend,
                    target_graph_runner=target_runner.decode_cuda_graph_runner,
                    draft_extend_attn_backend=None,
                    cuda_graph_runner_for_draft_extend=None,
                )
            )
            cuda_graph_bs = self._resolve_adaptive_cuda_graph_bs(target_runner)
            self.adaptive_controller.init_states(cuda_graph_bs=cuda_graph_bs)

    def _resolve_adaptive_cuda_graph_bs(self, target_runner) -> Optional[list[int]]:
        if not self._has_target_decode_graph or check_cuda_graph_backend(
            Phase.DECODE, Backend.DISABLED
        ):
            return None
        cg_cfg = get_exec().graph.cuda_graph_config
        raw_bs = cg_cfg.decode.bs if cg_cfg is not None else None
        if not raw_bs:
            raw_bs = get_exec().graph.cuda_graph_bs_decode
        if not raw_bs:
            raw_bs = getattr(target_runner, "decode_cuda_graph_capture_bs", None)
        if not raw_bs:
            return None
        pool = getattr(target_runner, "req_to_token_pool", None)
        max_reqs = getattr(pool, "size", None)
        if max_reqs is not None:
            captured = (
                getattr(target_runner, "decode_cuda_graph_capture_bs", None) or ()
            )
            filtered = sorted({bs for bs in raw_bs if bs <= max_reqs} | set(captured))
            return filtered or None
        return sorted(set(raw_bs))

    def on_verify_complete_cpu(
        self, num_correct_drafts_per_req: list[int], batch_size: int = 0
    ) -> None:
        if self.adaptive_controller is not None:
            self.adaptive_controller.on_verify_complete(
                num_correct_drafts_per_req, batch_size=batch_size
            )

    def activate_step_by_batch(self, batch_size: int) -> None:
        if self.adaptive_controller is not None:
            self.adaptive_controller.activate_step_by_batch(batch_size)

    # -- Adaptive speculative decoding protocol --

    @staticmethod
    def _select_target_graph_runner_cls(target_model_runner) -> Optional[type]:
        if not current_platform.is_out_of_tree():
            getter = getattr(
                target_model_runner, "_decode_cuda_graph_runner_cls", None
            )
            return getter() if getter is not None else DecodeCudaGraphRunner
        if not current_platform.capabilities.graph_capture:
            return None
        return current_platform.get_graph_runner_cls()

    @staticmethod
    def _filter_aligned_cuda_graph_bs(
        target_model_runner,
        cuda_graph_bs: list[int],
        draft_token_num: int,
    ) -> list[int]:
        """Filter per-tier batch sizes using DecodeCudaGraphRunner's alignment rule.

        Prevents AssertionError(capture_bs=[]) when pruned batch sizes have no
        elements satisfying ``bs * draft_token_num % mul_base == 0``.
        """
        if not cuda_graph_bs:
            return []

        gather_fn = getattr(
            target_model_runner, "decode_graph_gather_requirements", None
        )
        gathered_buffer_required = any(gather_fn()) if gather_fn is not None else None

        decode_uses_tp_rows = False
        if can_defer_cp_decode_attn_tp():
            model_cfg = getattr(target_model_runner, "model_config", None)
            hf_config = getattr(model_cfg, "hf_config", None)
            if hf_config is not None:
                decode_uses_tp_rows = (
                    is_deepseek_dsa(hf_config)
                    and getattr(hf_config, "q_lora_rank", None) is not None
                )

        mul_base = get_cuda_graph_batch_size_alignment(
            gathered_buffer_required=gathered_buffer_required,
            include_cp_alignment=not decode_uses_tp_rows,
        )
        capture_bs = list(cuda_graph_bs)
        pool = getattr(target_model_runner, "req_to_token_pool", None)
        max_reqs = getattr(pool, "size", None)
        if max_reqs is not None:
            num_max_requests = ceil_align(max_reqs, mul_base)
            if max(capture_bs) > num_max_requests:
                capture_bs.append(num_max_requests)
            capture_bs = [bs for bs in capture_bs if bs <= num_max_requests]

        capture_bs = [
            bs for bs in capture_bs if bs > 0 and bs * draft_token_num % mul_base == 0
        ]
        return sorted(set(capture_bs))

    def build_adaptive_runtime_state(
        self,
        speculative_num_steps: int,
        speculative_num_draft_tokens: int,
        cuda_graph_bs: list[int] | None = None,
    ) -> SpecRuntimeState:
        """Build a SpecRuntimeState for the given NGRAM tier configuration."""
        tic = time.perf_counter()
        before_mem = get_available_gpu_memory(self.device, self.gpu_id)

        target_model_runner = self._target_worker.model_runner
        effective_cuda_graph_bs = cuda_graph_bs
        if self._has_target_decode_graph and not check_cuda_graph_backend(
            Phase.DECODE, Backend.DISABLED
        ):
            candidate_bs = cuda_graph_bs
            if candidate_bs is None:
                cg_cfg = get_exec().graph.cuda_graph_config
                candidate_bs = list(cg_cfg.decode.bs) if cg_cfg is not None else []
            effective_cuda_graph_bs = self._filter_aligned_cuda_graph_bs(
                target_model_runner,
                candidate_bs,
                speculative_num_draft_tokens,
            )

        with self._override_worker_state(
            speculative_num_steps,
            speculative_num_draft_tokens,
            cuda_graph_bs=effective_cuda_graph_bs,
        ):
            backup_init = target_model_runner.init_new_workspace
            try:
                target_attn_backend = target_model_runner._get_attention_backend(
                    init_new_workspace=True
                )
            finally:
                target_model_runner.init_new_workspace = backup_init

            if hasattr(target_model_runner, "prefill_attention_backend_str"):
                target_attn_backend.prefill_attention_backend_str = (
                    target_model_runner.prefill_attention_backend_str
                )
            if hasattr(target_model_runner, "decode_attention_backend_str"):
                target_attn_backend.decode_attention_backend_str = (
                    target_model_runner.decode_attention_backend_str
                )
            runner_ids = getattr(target_model_runner, "runner_ids", None)
            if runner_ids is not None:
                runner_ids.bind_and_verify_backends([target_attn_backend])

            target_graph_runner = None
            TargetGraphRunnerCls = None
            if self._has_target_decode_graph and not check_cuda_graph_backend(
                Phase.DECODE, Backend.DISABLED
            ):
                TargetGraphRunnerCls = self._select_target_graph_runner_cls(
                    target_model_runner
                )
            if TargetGraphRunnerCls is not None:
                target_graph_before_mem = get_available_gpu_memory(
                    self.device, self.gpu_id
                )
                target_graph_tic = time.perf_counter()
                target_graph_runner = TargetGraphRunnerCls(
                    target_model_runner,
                    attn_backend=target_attn_backend,
                    speculative_num_steps=speculative_num_steps,
                    speculative_num_draft_tokens=speculative_num_draft_tokens,
                )
                target_graph_after_mem = get_available_gpu_memory(
                    self.device, self.gpu_id
                )
                target_graph_time = time.perf_counter() - target_graph_tic
                self._additional_graph_memory_usage["target_verify"] = (
                    self._additional_graph_memory_usage.get("target_verify", 0.0)
                    + target_graph_before_mem
                    - target_graph_after_mem
                )
                self._additional_graph_time_usage["target_verify"] = (
                    self._additional_graph_time_usage.get("target_verify", 0.0)
                    + target_graph_time
                )

            state = SpecRuntimeState(
                speculative_num_steps=speculative_num_steps,
                speculative_num_draft_tokens=speculative_num_draft_tokens,
                draft_attn_backend=None,
                cuda_graph_runner=None,
                target_attn_backend=target_attn_backend,
                target_graph_runner=target_graph_runner,
                draft_extend_attn_backend=None,
                cuda_graph_runner_for_draft_extend=None,
            )

        after_mem = get_available_gpu_memory(self.device, self.gpu_id)
        log_info_on_rank0(
            logger,
            f"Built adaptive runtime state steps={speculative_num_steps}: "
            f"draft_tokens={speculative_num_draft_tokens}, "
            f"elapsed={time.perf_counter() - tic:.2f}s, "
            f"mem={(before_mem - after_mem):.2f}GB",
        )
        return state

    def apply_runtime_state(self, state: SpecRuntimeState) -> None:
        """Apply a pre-built runtime state to this worker."""
        if (
            self.speculative_num_steps == state.speculative_num_steps
            and self.draft_token_num == state.speculative_num_draft_tokens
        ):
            return

        log_info_on_rank0(
            logger,
            "Switch adaptive runtime state: "
            f"steps {self.speculative_num_steps} -> {state.speculative_num_steps}, "
            f"draft_tokens {self.speculative_num_draft_tokens} -> "
            f"{state.speculative_num_draft_tokens}",
        )

        self.speculative_num_steps = state.speculative_num_steps
        self.speculative_num_draft_tokens = state.speculative_num_draft_tokens
        self.draft_token_num = state.speculative_num_draft_tokens
        self._activate_batch_views(state.speculative_num_draft_tokens)
        self.ngram_corpus.set_draft_token_num(state.speculative_num_draft_tokens)

        self._target_worker.model_runner.attn_backend = state.target_attn_backend
        self._target_worker.model_runner.decode_cuda_graph_runner = (
            state.target_graph_runner
        )

        get_context().override(
            "adaptive_spec.restore",
            speculative_num_steps=state.speculative_num_steps,
            speculative_num_draft_tokens=state.speculative_num_draft_tokens,
        )

    @contextlib.contextmanager
    def _override_worker_state(
        self,
        speculative_num_steps: int,
        speculative_num_draft_tokens: int,
        cuda_graph_bs: list[int] | None = None,
    ):
        """Temporarily override server_args and worker attributes for graph capture."""
        exec_graph = get_exec().graph
        orig_cg_cfg = exec_graph.cuda_graph_config
        backup = (
            self.speculative_num_steps,
            self.speculative_num_draft_tokens,
            self.draft_token_num,
            get_spec().speculative_num_steps,
            get_spec().speculative_num_draft_tokens,
            orig_cg_cfg,
            exec_graph.cuda_graph_bs_decode,
            exec_graph.disable_cuda_graph,
        )

        self.speculative_num_steps = speculative_num_steps
        self.speculative_num_draft_tokens = speculative_num_draft_tokens
        self.draft_token_num = speculative_num_draft_tokens
        get_context().override(
            "adaptive_spec.capture_override",
            speculative_num_steps=speculative_num_steps,
            speculative_num_draft_tokens=speculative_num_draft_tokens,
        )
        if cuda_graph_bs is not None:
            cg_overrides = {
                "cuda_graph_bs_decode": cuda_graph_bs,
                **({"disable_cuda_graph": True} if not cuda_graph_bs else {}),
            }
            if orig_cg_cfg is not None:
                cg_overrides["cuda_graph_config"] = with_phase(
                    orig_cg_cfg,
                    Phase.DECODE,
                    bs=cuda_graph_bs,
                    **({"backend": Backend.DISABLED} if not cuda_graph_bs else {}),
                )
            get_context().override(
                "adaptive_spec.capture_override",
                **cg_overrides,
            )

        try:
            yield
        finally:
            (
                self.speculative_num_steps,
                self.speculative_num_draft_tokens,
                self.draft_token_num,
            ) = backup[:3]
            restore_fields = {
                "speculative_num_steps": backup[3],
                "speculative_num_draft_tokens": backup[4],
                "cuda_graph_bs_decode": backup[6],
                "disable_cuda_graph": backup[7],
            }
            if orig_cg_cfg is not None:
                restore_fields["cuda_graph_config"] = backup[5]
            get_context().override(
                "adaptive_spec.capture_restore",
                **restore_fields,
            )

    def add_external_corpus(self, corpus_id: str, token_chunks: list[list[int]]) -> int:
        return self.ngram_corpus.load_external_corpus_named(corpus_id, token_chunks)

    def commit_corpus_load(self, corpus_id: str, loaded_token_count: int) -> None:
        self.ngram_corpus.commit_external_corpus_load(corpus_id, loaded_token_count)

    def remove_external_corpus(self, corpus_id: str) -> None:
        self.ngram_corpus.remove_external_corpus(corpus_id)

    def list_external_corpora(self) -> dict[str, int]:
        return self.ngram_corpus.list_external_corpora()

    def _efficient_concat_last_n(self, seq1: List[int], seq2: List[int], n: int):
        seq2_len = len(seq2)
        if seq2_len >= n:
            return seq2[-n:]

        need_from_seq1 = n - seq2_len
        return seq1[-need_from_seq1:] + seq2

    def _build_batch_views(self, draft_token_num: int) -> _NgramBatchViews:
        if draft_token_num < 1 or draft_token_num > self.max_draft_token_num:
            raise ValueError(
                f"draft_token_num={draft_token_num} out of preallocated range "
                f"[1, {self.max_draft_token_num}]"
            )
        draft_tokens_batch = []
        tree_mask_batch = []
        retrieve_indexes_batch = []
        retrieve_next_token_batch = []
        retrieve_next_sibling_batch = []
        positions_batch = []

        for bs in range(0, self.max_batch_size + 1):
            n = bs * draft_token_num
            retrieve_indexes_batch.append(
                self.retrieve_indexes[:n].view(bs, draft_token_num)
            )
            retrieve_next_token_batch.append(
                self.retrieve_next_token[:n].view(bs, draft_token_num)
            )
            retrieve_next_sibling_batch.append(
                self.retrieve_next_sibling[:n].view(bs, draft_token_num)
            )
            positions_batch.append(self.positions[:n])
            draft_tokens_batch.append(self.draft_tokens[:n])
            tree_mask_batch.append(self.tree_mask[: n * draft_token_num])

        return _NgramBatchViews(
            draft_tokens_batch=draft_tokens_batch,
            tree_mask_batch=tree_mask_batch,
            retrieve_indexes_batch=retrieve_indexes_batch,
            retrieve_next_token_batch=retrieve_next_token_batch,
            retrieve_next_sibling_batch=retrieve_next_sibling_batch,
            positions_batch=positions_batch,
        )

    def _activate_batch_views(self, draft_token_num: int) -> None:
        if not self._batch_views:
            return
        views = self._batch_views.get(draft_token_num)
        if views is None:
            views = self._build_batch_views(draft_token_num)
            self._batch_views[draft_token_num] = views
        self.draft_tokens_batch = views.draft_tokens_batch
        self.tree_mask_batch = views.tree_mask_batch
        self.retrieve_indexes_batch = views.retrieve_indexes_batch
        self.retrieve_next_token_batch = views.retrieve_next_token_batch
        self.retrieve_next_sibling_batch = views.retrieve_next_sibling_batch
        self.positions_batch = views.positions_batch

    def _init_preallocated_tensors(self):
        max_d = max(self.max_draft_token_num, self.draft_token_num)
        if self.adaptive_controller is not None:
            max_d = max(max_d, max(self.adaptive_controller.candidate_steps) + 1)
        self.max_draft_token_num = max_d

        max_total_drafts = self.max_batch_size * max_d
        max_total_mask_size = self.max_batch_size * max_d * max_d

        # Flat 1D backing buffers so every per-tier .view(bs, d) slice is contiguous.
        self.draft_tokens = torch.empty(
            (max_total_drafts,), dtype=torch.int64, device=self.device
        )
        self.retrieve_indexes = torch.empty(
            (max_total_drafts,), dtype=torch.int64, device=self.device
        )
        self.retrieve_next_token = torch.empty(
            (max_total_drafts,), dtype=torch.int64, device=self.device
        )
        self.retrieve_next_sibling = torch.empty(
            (max_total_drafts,), dtype=torch.int64, device=self.device
        )
        self.positions = torch.empty(
            (max_total_drafts,), dtype=torch.int64, device=self.device
        )
        self.tree_mask = torch.empty(
            (max_total_mask_size,), dtype=torch.bool, device=self.device
        )
        # Preallocated 1-node verify tree metadata for steps == 0 plain-decode bypass.
        self._zero_step_retrieve_index = torch.arange(
            self.max_batch_size, dtype=torch.int64, device=self.device
        ).unsqueeze(1)
        self._zero_step_neg_ones = torch.full(
            (self.max_batch_size, 1), -1, dtype=torch.int64, device=self.device
        )
        self._zero_step_full_mask = torch.empty(
            (0,), dtype=torch.bool, device=self.device
        )

        candidate_draft_nums = {self.draft_token_num}
        if self.adaptive_controller is not None:
            candidate_draft_nums.update(
                steps + 1 for steps in self.adaptive_controller.candidate_steps
            )
        self._batch_views = {
            d: self._build_batch_views(d) for d in sorted(candidate_draft_nums)
        }
        self._activate_batch_views(self.draft_token_num)

    def _stage_prev_tokens(self, batch: ScheduleBatch) -> None:
        bs = len(batch.reqs)
        # Splice the last round's accepted tokens until its result is processed;
        # this launch is counted, so a count above one means it is not yet.
        pending = [req.inflight_steps > 1 for req in batch.reqs]

        if any(pending):
            prev_token_ids, prev_accept_lens = (
                batch.spec_info.accept_tokens,
                batch.spec_info.accept_lens,
            )
            if not prev_token_ids.is_cpu:
                prev_token_ids = prev_token_ids.cpu()
                prev_accept_lens = prev_accept_lens.cpu()
            prev_stride = (
                getattr(batch.spec_info, "accept_tokens_stride", None)
                or getattr(batch.spec_info, "draft_token_num", None)
                or self.draft_token_num
            )
            # Worker-level staging: written here at draft prep, consumed by
            # _update_ngram_corpus after verify within the same forward call.
            self.prev_token_ids = prev_token_ids.tolist()
            self.prev_accept_lens = [
                n if p else 0 for n, p in zip(prev_accept_lens.tolist(), pending)
            ]
            self.prev_token_stride = prev_stride
            assert bs == len(self.prev_accept_lens)
        else:
            # _update_ngram_corpus still reads the staging; fill it empty.
            self.prev_token_ids = []
            self.prev_accept_lens = [0] * bs
            self.prev_token_stride = 0

    def _prepare_draft_tokens(
        self, batch: ScheduleBatch
    ) -> tuple[np.ndarray, np.ndarray]:
        bs = len(batch.reqs)

        # Accept-independent prep, hoisted above the blocking .cpu() below.
        req_ids = [req.rid for req in batch.reqs]
        # Only the last max_trie_depth tokens can match; the ids are
        # array.array, so list() the tails for list concat below.
        # multimodal cache padding contains identities, not vocabulary token IDs
        input_tails = [
            list(req.origin_input_ids_unpadded[-self.max_trie_depth :])
            for req in batch.reqs
        ]
        output_tails = [
            list(req.output_ids[-self.max_trie_depth :]) for req in batch.reqs
        ]
        base_lens = [
            len(req.origin_input_ids_unpadded) + len(req.output_ids)
            for req in batch.reqs
        ]

        self._stage_prev_tokens(batch)
        stride = self.prev_token_stride

        self.ngram_corpus.synchronize()
        batch_tokens = []
        total_lens = []
        for i in range(bs):
            prev_tokens = self.prev_token_ids[
                i * stride : i * stride + self.prev_accept_lens[i]
            ]
            check_token = self._efficient_concat_last_n(
                input_tails[i],
                output_tails[i] + prev_tokens,
                self.max_trie_depth,
            )
            batch_tokens.append(check_token)
            total_lens.append(base_lens[i] + len(prev_tokens))
        req_drafts, mask = self.ngram_corpus.batch_get(
            req_ids,
            batch_tokens,
            total_lens,
            draft_token_num=self.draft_token_num,
        )
        total_draft_token_num = len(req_drafts)

        # Check if speculative decoding is needed; here we always enforce it
        assert total_draft_token_num == bs * self.draft_token_num, (
            f"{total_draft_token_num=}, {bs=}, {self.draft_token_num=}"
        )
        return req_drafts, mask

    def _prepare_zero_step_decode(self, batch: ScheduleBatch) -> None:
        """Prepare a 1-token TARGET_VERIFY batch when adaptive steps == 0.

        Skips NGRAM corpus search while still staging previous accepted tokens so
        _update_ngram_corpus keeps the trie warm for a later 0 -> nonzero switch.
        """
        bs = len(batch.reqs)
        self._stage_prev_tokens(batch)

        last_tokens = []
        stride = self.prev_token_stride
        for i, req in enumerate(batch.reqs):
            prev_len = self.prev_accept_lens[i]
            if prev_len > 0:
                last_tokens.append(self.prev_token_ids[i * stride + prev_len - 1])
            elif req.output_ids:
                last_tokens.append(req.output_ids[-1])
            else:
                last_tokens.append(req.origin_input_ids_unpadded[-1])

        req_drafts = np.asarray(last_tokens, dtype=np.int64)
        mask = np.ones((bs,), dtype=np.bool_)
        self.staged_tree_parts = (mask, req_drafts)

        draft_tokens = self.draft_tokens_batch[bs]
        draft_tokens.copy_(torch.from_numpy(req_drafts), non_blocking=True)

        retrieve_index = self._zero_step_retrieve_index[:bs]
        retrieve_next_token = self._zero_step_neg_ones[:bs]
        retrieve_next_sibling = self._zero_step_neg_ones[:bs]
        positions = self.positions_batch[bs]
        positions.copy_(batch.seq_lens)

        if USE_FULL_MASK and not _is_cpu:
            if batch.seq_lens_sum is not None:
                seq_lens_sum = batch.seq_lens_sum
            elif batch.seq_lens_cpu is not None:
                seq_lens_sum = int(batch.seq_lens_cpu.sum())
            else:
                seq_lens_sum = int(batch.seq_lens.sum().item())
            needed = seq_lens_sum + bs
            if (
                self._zero_step_full_mask is None
                or self._zero_step_full_mask.numel() < needed
            ):
                cur = (
                    0
                    if self._zero_step_full_mask is None
                    else self._zero_step_full_mask.numel()
                )
                new_cap = max(needed, cur * 2)
                self._zero_step_full_mask = torch.ones(
                    new_cap, dtype=torch.bool, device=self.device
                )
            tree_mask = self._zero_step_full_mask[:needed]
        else:
            tree_mask = self.tree_mask_batch[bs]
            tree_mask.fill_(True)

        batch.forward_mode = ForwardMode.TARGET_VERIFY
        batch.input_ids = draft_tokens
        batch.out_cache_loc = assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=batch.req_to_token_pool.req_to_token,
            start_offset=batch.seq_lens,
            end_offset=batch.seq_lens + 1,
            batch_size=bs,
            draft_token_num=1,
            device=self.device,
        )

        prepare_mamba_track_for_verify(batch)

        batch.spec_info = NgramVerifyInput(
            draft_token=draft_tokens,
            custom_mask=tree_mask,
            positions=positions,
            retrieve_index=retrieve_index,
            retrieve_next_token=retrieve_next_token,
            retrieve_next_sibling=retrieve_next_sibling,
            draft_token_num=1,
        )

    def _prepare_for_speculative_decoding(self, batch: ScheduleBatch):
        # Decode-only: extend goes through the plain target forward, and an
        # IDLE batch must keep its forward_mode instead of being rewritten to
        # TARGET_VERIFY below (relevant once DP attention support lands).
        if not batch.forward_mode.is_decode():
            return

        # Adaptive steps == 0 maps to draft_token_num == 1. Check draft_token_num
        # rather than speculative_num_steps because static NGRAM sets
        # speculative_num_steps = draft_tokens // max_bfs_breadth, which is 0
        # whenever draft_tokens < max_bfs_breadth.
        if self.draft_token_num == 1:
            self._prepare_zero_step_decode(batch)
            return

        bs = len(batch.reqs)

        retrieve_index = self.retrieve_indexes_batch[bs]
        retrieve_next_token = self.retrieve_next_token_batch[bs]
        retrieve_next_sibling = self.retrieve_next_sibling_batch[bs]
        positions = self.positions_batch[bs]
        tree_mask = self.tree_mask_batch[bs]
        draft_tokens = self.draft_tokens_batch[bs]

        # Pre-sync: only needs seq_lens_cpu, so build before the blocking
        # accept sync inside _prepare_draft_tokens.
        ones_masks = None
        if USE_FULL_MASK and not _is_cpu:
            ones_masks = [
                torch.ones(
                    (self.draft_token_num, batch.seq_lens_cpu[i]), device=self.device
                )
                for i in range(bs)
            ]

        req_drafts, mask = self._prepare_draft_tokens(batch)
        tree_mask.copy_(torch.from_numpy(mask), non_blocking=True)
        draft_tokens.copy_(torch.from_numpy(req_drafts), non_blocking=True)

        # Staged for the grammar bitmask and the uncommitted output ids, derived
        # after the verify launch below.
        self.staged_tree_parts = (mask, req_drafts)

        # generate positions and some indices using tree_mask
        reconstruct_indices_from_tree_mask_func(
            tree_mask,
            batch.seq_lens,
            positions,  # mutable
            retrieve_index,  # mutable
            retrieve_next_token,  # mutable
            retrieve_next_sibling,  # mutable
            bs,
            self.draft_token_num,
        )

        # NOTE: QLEN_MASK is faster than FULL_MASK, but requires corresponding changes in flashinfer.
        # Testing shows about 8% performance improvement (the effect is roughly proportional to batch size).
        if USE_FULL_MASK and not _is_cpu:
            tree_mask = []
            mask = mask.reshape(bs, self.draft_token_num, self.draft_token_num)
            # TODO(siyuan): the for loop here leads to significant overhead in large batch size. Can be written into a kernel.
            for i in range(bs):
                req_mask = torch.cat(
                    (
                        ones_masks[i],
                        torch.from_numpy(mask[i]).to(
                            device=self.device, non_blocking=True
                        ),
                    ),
                    dim=1,
                ).to(torch.bool)
                tree_mask.append(req_mask.flatten())
            tree_mask = torch.cat(tree_mask, dim=0)

        batch.forward_mode = ForwardMode.TARGET_VERIFY
        batch.input_ids = draft_tokens
        batch.out_cache_loc = assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=batch.req_to_token_pool.req_to_token,
            start_offset=batch.seq_lens,
            end_offset=batch.seq_lens + self.draft_token_num,
            batch_size=bs,
            draft_token_num=self.draft_token_num,
            device=self.device,
        )

        prepare_mamba_track_for_verify(batch)

        batch.spec_info = NgramVerifyInput(
            draft_token=draft_tokens,
            custom_mask=tree_mask,
            positions=positions,
            retrieve_index=retrieve_index,
            retrieve_next_token=retrieve_next_token,
            retrieve_next_sibling=retrieve_next_sibling,
            draft_token_num=self.draft_token_num,
        )

    def insert_prompt_tails(self, batch: ScheduleBatch) -> None:
        """Seed the trie with each request's context once its prefill finishes.

        Also called by PD decode on a prebuilt batch, which never runs an extend.
        """
        batch_tokens = []
        for req in batch.reqs:
            # A middle chunk would re-insert the same tail on every chunk.
            if req is batch.chunked_req:
                continue
            # Unpadded: multimodal pad values are cache identities, not tokens.
            tail = list(req.output_ids[-NGRAM_EXTEND_PROMPT_WINDOW:])
            need = NGRAM_EXTEND_PROMPT_WINDOW - len(tail)
            if need > 0:
                tail = list(req.origin_input_ids_unpadded[-need:]) + tail
            if tail:
                batch_tokens.append(tail)
        if batch_tokens:
            self.ngram_corpus.batch_put(batch_tokens)

    def _update_ngram_corpus(self, batch: ScheduleBatch):
        # Prompt context is inserted by insert_prompt_tails.
        batch_tokens = []
        stride = getattr(self, "prev_token_stride", self.draft_token_num)
        for i, req in enumerate(batch.reqs):
            prev_tokens = self.prev_token_ids[
                i * stride : i * stride + self.prev_accept_lens[i]
            ]
            put_ids = self._efficient_concat_last_n(
                list(req.origin_input_ids_unpadded[-self.max_trie_depth :]),
                list(req.output_ids[-self.max_trie_depth :]) + prev_tokens,
                self.max_trie_depth,
            )
            batch_tokens.append(put_ids)
        self.ngram_corpus.batch_put(batch_tokens)

    def forward_batch_generation(
        self, batch: ScheduleBatch, on_publish=None, pp_proxy_tensors=None
    ) -> GenerationBatchResult:
        fwd_stream = torch.get_device_module(self.device).current_stream()
        record_stream_for_v2_verify(batch, None, fwd_stream)
        bs = len(batch.reqs)

        if batch.forward_mode.is_decode() and bs > 0:
            self.activate_step_by_batch(bs)
        draft_token_num = self.draft_token_num

        set_time_batch(batch.reqs, "set_spec_draft_start_time", trace_only=True)
        self._prepare_for_speculative_decoding(batch)
        set_time_batch(batch.reqs, "set_spec_draft_end_time", trace_only=True)

        verify_input: NgramVerifyInput = batch.spec_info
        accept_lens = torch.ones(bs, dtype=torch.int32, device=self.device)

        if batch.forward_mode.is_target_verify():
            # NGRAM watermark contexts use the full-mask layout.
            verify = self.model_runner.sampling_pipeline.bind_verify(
                batch, VerifyRows.tree(verify_input, full_mask=True)
            )
            batch_result = self.target_worker.forward_batch_generation(
                batch, pp_proxy_tensors=pp_proxy_tensors, is_verify=True
            )

            logits_output, can_run_cuda_graph = (
                batch_result.logits_output,
                batch_result.can_run_cuda_graph,
            )

            host_tree = None
            if verify.needs_host_tree:
                # From the host tree rather than the device output: no readback to
                # wait on, and deriving here keeps it under the verify forward.
                mask, req_drafts = self.staged_tree_parts
                retrieve_next_token_cpu, retrieve_next_sibling_cpu = _derive_tree_links(
                    mask, bs, draft_token_num
                )
                host_tree = HostVerifyTree.from_host(
                    retrieve_next_token_cpu,
                    retrieve_next_sibling_cpu,
                    torch.from_numpy(req_drafts).to(torch.int64).view(bs, -1),
                )
            logits, sampling_info = verify.adjust(
                logits_output,
                host_tree=host_tree,
                # Host corpus lookup, so NGRAM stays synchronous: nothing pending.
                barrier=None,
            )
            accept = accept_draft_tree(
                batch,
                logits,
                sampling_info,
                watermark=verify.watermark is not None,
                verify_input=verify_input,
                logits_output=logits_output,
                speculative_runtime_hooks=self._speculative_runtime_hooks,
            )
            accept = verify.commit(accept, logits_output=logits_output)
            predict, accept_lens, accept_index = (
                accept.tokens,
                accept.accept_lens,
                accept.accept_index,
            )
            new_seq_lens = batch.seq_lens + accept_lens
            commit_mamba_states_after_verify(
                self.target_worker,
                batch,
                accept_lens,
                accept_index,
                draft_token_num,
            )
            accept_tokens = predict[accept_index].flatten()
            next_token_ids = accept_tokens

            # The KV mover expects drafts-only counts. NGRAM's
            # accept_lens includes the bonus token, matching scheduler output.
            # At draft_token_num == 1 (steps == 0), the single root token is
            # already in place at offset 0.
            if draft_token_num > 1:
                num_correct_drafts_per_req = accept_lens - 1
                move_accept_tokens_to_target_kvcache(
                    batch,
                    accept_index,
                    num_correct_drafts_per_req,
                    self.token_to_kv_pool_allocator,
                )
            if on_publish is not None:
                on_publish(new_seq_lens)

            self._update_ngram_corpus(batch)
            # Erase match state of requests that left the decode batch.
            # req.finished() is unusable here: under overlap it flips at result
            # processing, one iteration after the request left the batch.
            # The last batch's entries persist while idle (bounded, small).
            cur_rids = {req.rid for req in batch.reqs}
            departed_rids = self._prev_decode_rids - cur_rids
            if departed_rids:
                self.ngram_corpus.erase_match_state(list(departed_rids))
            self._prev_decode_rids = cur_rids
            batch.forward_mode = ForwardMode.DECODE

        else:
            batch_result = self.target_worker.forward_batch_generation(
                batch, pp_proxy_tensors=pp_proxy_tensors
            )
            if batch.forward_mode.is_extend():
                self.insert_prompt_tails(batch)
            logits_output, predict, can_run_cuda_graph = (
                batch_result.logits_output,
                batch_result.next_token_ids,
                batch_result.can_run_cuda_graph,
            )
            new_seq_lens = batch.seq_lens.clone()

            accept_tokens = torch.zeros(
                bs, draft_token_num, dtype=torch.int32, device=self.device
            )
            accept_tokens[:, 0] = predict
            accept_tokens = accept_tokens.flatten()
            next_token_ids = predict

            if on_publish is not None:
                on_publish(new_seq_lens)

        # Construct the next draft input
        next_draft_input = NgramVerifyInput(
            draft_token_num=draft_token_num,
            accept_tokens_stride=draft_token_num,
            new_seq_lens=new_seq_lens,
            accept_tokens=accept_tokens,
            accept_lens=accept_lens,
        )
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=next_token_ids,
            can_run_cuda_graph=can_run_cuda_graph,
            accept_lens=accept_lens,
            # Consumed by the non-overlap V2 scheduler branch to advance
            # batch.seq_lens after the isolation restore; overlap mode relays
            # it via on_publish instead.
            new_seq_lens=new_seq_lens,
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=draft_token_num,
        )
