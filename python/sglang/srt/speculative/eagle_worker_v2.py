from __future__ import annotations

import contextlib
import logging
import time
from typing import TYPE_CHECKING, Any, List, Optional

import torch

from sglang.kernels.ops.speculative.topk1 import draft_topk1_postprocess
from sglang.srt.configs.model_execution import draft_model_scope
from sglang.srt.disaggregation.utils import metadata_buffer_device
from sglang.srt.distributed.device_communicators.vocab_exchange import (
    distributed_argmax,
)
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.binding import megakernel_entry
from sglang.srt.kernel_plugins.nvidia.speculative_runtime import (
    STOCK_SPECULATIVE_RUNTIME_HOOKS,
)
from sglang.srt.layers.attention.index_topk_share import IndexTopKShareState
from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QSAMTPSharedSparseIndices,
    QwenSparseAttnBackend,
    QwenSparseMultiStepDraftBackend,
)
from sglang.srt.layers.dp_attention import require_mlp_tp_gather
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult, PrefillDraftHostRows
from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.graph_memory_usage import measure_graph_capture
from sglang.srt.model_executor.runner import (
    BaseRunner,
    DecodeCudaGraphRunner,
    get_batch_sizes_to_capture,
)
from sglang.srt.model_loader.weight_utils import get_pp_stage_load_group
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    get_context,
    get_device,
    get_disagg,
    get_exec,
    get_lora,
    get_model,
    get_parallel,
    get_schedule,
    get_spec,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import eagle_megakernel
from sglang.srt.speculative.adaptive_runtime_state import (
    AdaptiveController,
    SpecRuntimeState,
)
from sglang.srt.speculative.adaptive_spec_params import AdaptiveSpeculativeParams
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dp_spec_prefill_coordination import (
    DPSpecPrefillCoordinationPlan,
)
from sglang.srt.speculative.draft_parallel import (
    model_draft_parallel_spec,
    resolve_draft_parallel_layout,
)
from sglang.srt.speculative.draft_utils import DraftBackendFactory
from sglang.srt.speculative.draft_worker_common import (
    alloc_draft_runner_memory_pool,
    build_draft_model_runner,
    collect_cuda_graph_runners,
)
from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
    EAGLEDraftCudaGraphRunner,
)
from sglang.srt.speculative.eagle_draft_extend import (
    bind_shared_draft_embed_and_head,
    can_split_prefill_draft_extend,
    capture_draft_extend_cuda_graph,
    draft_extend_for_decode,
    draft_extend_for_prefill,
    ensure_dsa_extend_topk_buf,
    init_draft_token_map,
    init_dsa_index_share_state,
    refresh_nvfp4_draft_lm_head_copy,
    select_spec_graph_runner_cls,
)
from sglang.srt.speculative.eagle_info import (
    EagleDraftInput,
    EagleVerifyInput,
)
from sglang.srt.speculative.eagle_post_verify_graphs import EaglePostVerifyGraphs
from sglang.srt.speculative.eagle_utils import (
    compact_verify_max_top_k,
    default_tree_mask_mode,
    get_draft_recurrent_hidden_state_spec,
    organize_draft_results,
    per_step_draft_out_cache_loc,
)
from sglang.srt.speculative.eagle_worker_common import (
    bind_eagle_runtime_hooks,
    build_eagle_verify_input,
    build_topk1_chain_buffers,
    check_draft_branch_tail_copy,
    init_eagle_post_verify_graphs,
    prepare_for_draft,
    qsa_index_share_requested,
    run_eagle_verify,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_utils import (
    draft_pp_context,
    draft_tp_context,
    get_plan_stream,
    renorm_draft_probs,
    sample_draft_proposal,
    scatter_draft_probs_to_target_vocab,
    select_top_k_tokens,
    spec_stage_span,
    use_fused_draft_sample,
)
from sglang.srt.utils.async_probe import (
    maybe_assert_async,
    maybe_detect_inf,
    maybe_detect_nan,
    maybe_detect_oob,
)
from sglang.srt.utils.common import fast_topk
from sglang.srt.utils.device import (
    get_available_gpu_memory,
    is_cpu,
    is_cuda,
    is_hip,
    is_mlu,
    is_npu,
    is_pin_memory_available,
    is_sm100_supported,
)
from sglang.srt.utils.foundry_adapter import get_foundry_adapter
from sglang.srt.utils.log_utils import log_info_on_rank0

_is_cpu = is_cpu()
_is_npu = is_npu()
_is_cuda = is_cuda()
_is_hip = is_hip()
_is_mlu = is_mlu()


logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner


# BF16 draft logits are measured with this many draft tokens per request.
_BF16_LOGITS_NUM_DRAFT_TOKENS = 4


def resolve_bf16_draft_logits_processor(
    model: torch.nn.Module,
    *,
    hidden_size: int,
    vocab_size: int,
    tp_size: int,
) -> Optional[LogitsProcessor]:
    """The draft's logits processor that keeps greedy top-1 logits in BF16; None keeps
    the float32 logits path."""
    # Measured on SM100/SM103 for the Qwen4-35B-A3B MTP draft at TP1.
    if not (
        is_sm100_supported() and (hidden_size, vocab_size, tp_size) == (2048, 248320, 1)
    ):
        return None
    # A top-level submodule, or a wrapper's property forwarding its language model's.
    # A standalone Gemma 3 draft has neither and keeps the float32 path.
    processor = dict(model.named_children()).get("logits_processor")
    if processor is None and any(
        isinstance(vars(cls).get("logits_processor"), property)
        for cls in type(model).__mro__
    ):
        processor = model.logits_processor
    return processor if isinstance(processor, LogitsProcessor) else None


_NO_BF16_LOGITS = contextlib.nullcontext()


@contextlib.contextmanager
def _keep_decode_logits_dtype(processor: LogitsProcessor):
    processor.keep_decode_logits_dtype = True
    try:
        yield
    finally:
        processor.keep_decode_logits_dtype = False


class EAGLEWorkerV2(BaseSpecWorker):
    # Class defaults keep __new__-based unit-test harnesses and subclasses on stock values.
    draft_lm_head_nvfp4: bool = False
    _topk1_parents_prealloc: Optional[torch.Tensor] = None
    _topk1_score_indices_prealloc: Optional[torch.Tensor] = None
    cuda_graph_runner: Optional[BaseRunner] = None
    cuda_graph_runner_for_draft_extend: Optional[BaseRunner] = None
    draft_runtime: eagle_megakernel.EagleDraftRuntime = (
        eagle_megakernel.STOCK_EAGLE_DRAFT_RUNTIME
    )
    _bf16_draft_logits_processor: Optional[LogitsProcessor] = None
    _post_verify_graphs: Optional[EaglePostVerifyGraphs] = None
    _simulated_acc_len_rng: Optional[torch.Generator] = None
    _speculative_runtime_hooks = STOCK_SPECULATIVE_RUNTIME_HOOKS
    _async_copy_disagg_draft_to_cpu: bool = False
    draft_runner: Optional[ModelRunner] = None
    draft_attn_backend: Optional[Any] = None
    draft_extend_attn_backend: Optional[Any] = None
    hot_token_id: Optional[torch.Tensor] = None
    use_fused_draft_sample: bool = False
    draft_probs_need_vocab_scatter: bool = False
    adaptive_controller: Optional[AdaptiveController] = None
    # Set before graph capture: the draft graphs keep their logits on vocab shards
    # and take the top-1 with distributed_argmax.
    vocab_shard_draft: bool = False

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
        self.device = get_device().device
        self.page_size = get_schedule().page_size
        self.topk = get_spec().speculative_eagle_topk
        if get_spec().speculative_use_rejection_sampling:
            assert self.topk == 1, "Chain speculative sampling supports only topk=1"
        # Decided in alloc_memory_pool, once init_lm_head has fixed the draft logits width.
        self.use_fused_draft_sample = False
        self.speculative_num_steps = get_spec().speculative_num_steps
        self.speculative_num_draft_tokens = get_spec().speculative_num_draft_tokens
        self.speculative_algorithm = SpeculativeAlgorithm.from_string(
            get_spec().speculative_algorithm
        )

        self.enable_dp_spec_prefill_coordination = (
            envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get()
        )
        self._async_copy_disagg_draft_to_cpu = (
            self._should_async_copy_disagg_draft_to_cpu()
        )

        self.draft_runner: Optional[ModelRunner] = None
        self.draft_parallel_layout = None
        self.draft_attn_backend = None
        self.draft_extend_attn_backend = None
        self.cuda_graph_runner = None
        self.cuda_graph_runner_for_draft_extend = None
        self.dsa_extend_topk_buf: Optional[torch.Tensor] = None
        self.index_share_for_mtp_iteration = False
        self.dsa_seed_topk_width = None
        self.seed_dsa_topk_from_draft_extend = False
        self.can_split_prefill_draft_extend = False
        self.tree_mask_mode = default_tree_mask_mode()
        self.target_embed_and_head_shared = False
        self.hot_token_id = None
        self.adaptive_controller: Optional[AdaptiveController] = None

        self.plan_stream, self.plan_stream_ctx = get_plan_stream(self.device)

        # Only the last PP stage runs the draft; other EAGLEWorkerV2 instances
        # return proxies so scheduler dispatch remains rank-uniform.
        parallel = get_parallel()
        self._hosts_draft = parallel.pp_size == 1 or parallel.pp_group.is_last_rank
        if self._hosts_draft:
            self._rebuild_topk1_chain_buffers()
            self.draft_parallel_layout = self._resolve_draft_parallel_layout()
            # Only the last target PP stage loads the draft. Capture its TP group
            # before draft_pp_context hides the target's pipeline topology.
            load_group = get_pp_stage_load_group()
            with draft_tp_context(self.draft_parallel_layout), draft_pp_context():
                self.draft_runner = build_draft_model_runner(
                    server_args=server_args,
                    gpu_id=gpu_id,
                    nccl_port=nccl_port,
                    target_model_config=target_worker.model_runner.model_config,
                    load_group=load_group,
                )
            self._bf16_draft_logits_processor = resolve_bf16_draft_logits_processor(
                self.draft_runner.model,
                hidden_size=self.draft_runner.model_config.hidden_size,
                vocab_size=self.draft_runner.model_config.vocab_size,
                tp_size=parallel.tp_size,
            )
            self._validate_draft_model_config()
            self._init_dsa_index_share_state()
            self.can_split_prefill_draft_extend = self._can_split_prefill_draft_extend()
            self._maybe_share_embed_before_pool_sizing()
            self.adaptive_controller = self._init_adaptive_controller()

    def _resolve_draft_parallel_layout(self):
        return resolve_draft_parallel_layout(
            model_draft_parallel_spec(
                self.target_worker.model_runner.spec_aux_config.draft_model_config,
                spec_algorithm=self.speculative_algorithm,
            )
        )

    def _validate_draft_model_config(self) -> None:
        pass

    def _init_adaptive_controller(self) -> Optional[AdaptiveController]:
        if not get_spec().speculative_adaptive:
            return None
        return AdaptiveController(
            self,
            AdaptiveSpeculativeParams(
                initial_steps=self.speculative_num_steps,
                cfg_path=get_spec().speculative_adaptive_config,
            ),
        )

    def _should_async_copy_disagg_draft_to_cpu(self) -> bool:
        return (
            get_disagg().disaggregation_mode == "prefill"
            and self.speculative_algorithm.is_eagle()
            and get_parallel().pp_size == 1
            and is_pin_memory_available(self.device)
            and metadata_buffer_device() == "cpu"
        )

    def _maybe_share_embed_before_pool_sizing(self) -> None:
        """Under embedding replication the draft loads its own full embedding table on
        every rank. Share the target's now, so that copy is freed before the scheduler
        sizes the KV pool instead of after."""
        if envs.SGLANG_ENABLE_EMBED_REPLICATION.get():
            self._share_target_embed_and_head()

    def _share_target_embed_and_head(self) -> None:
        self.hot_token_id = init_draft_token_map(self.speculative_algorithm)
        self.init_lm_head()
        self.target_embed_and_head_shared = True

    @property
    def last_shared_read_runner(self):
        # Per the base contract: the step's last shared-buffer-reading phase is
        # draft_extend when this rank owns the draft. Non-last PP ranks execute
        # only the target prefill.
        if self.draft_runner is None:
            return self.target_worker.model_runner
        return self.draft_runner

    @property
    def spec_v2_attn_backends(self) -> tuple:
        # Every attn backend a spec_v2 forward touches; consumed by
        # decide_needs_cpu_seq_lens to gate the seq_lens_cpu D2H.
        if self.draft_runner is None:
            return (self.target_worker.model_runner.attn_backend,)
        return (
            self.target_worker.model_runner.attn_backend,
            self.draft_attn_backend,
            self.draft_extend_attn_backend or self.draft_runner.attn_backend,
        )

    def draft_model_runners(self) -> tuple[ModelRunner, ...]:
        if self.draft_runner is None:
            return ()
        return (self.draft_runner,)

    def refresh_weight_copies(self) -> None:
        """Re-derive the draft's NVFP4 lm_head from the target's current head."""
        refresh_nvfp4_draft_lm_head_copy(
            draft_lm_head_nvfp4=self.draft_lm_head_nvfp4,
            draft_runner=self.draft_runner,
            target_worker=self.target_worker,
            hot_token_id=self.hot_token_id,
        )

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        sampling_params_pool=None,
    ):
        """Allocate draft KV cache pools (called by scheduler)."""
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        if self.draft_runner is None:
            return
        alloc_draft_runner_memory_pool(
            self.draft_runner,
            memory_pool_config=memory_pool_config,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            sampling_params_pool=sampling_params_pool,
        )
        check_draft_branch_tail_copy(
            self.draft_runner.token_to_kv_pool, self.topk, get_schedule().page_size
        )
        if not self.target_embed_and_head_shared:
            self._share_target_embed_and_head()
        self._init_draft_probs_vocab_scatter()
        # The draft samples over its own logits: a hot-token map narrows them below the
        # target vocabulary, to widths the fused kernel may not take.
        self.use_fused_draft_sample = (
            get_spec().speculative_use_rejection_sampling
            and use_fused_draft_sample(self.draft_probs_vocab_size)
        )

        if get_spec().speculative_use_rejection_sampling:
            if (
                self.hot_token_id is not None
                and self.hot_token_id.shape[0] != self.target_vocab_size
            ):
                if get_disagg().disaggregation_mode == "decode":
                    # pd_first_draft_proposal builds a request's first q at the
                    # target vocabulary width, not the draft width q travels at.
                    raise ValueError(
                        "--speculative-use-rejection-sampling with a reduced draft "
                        "vocabulary is not supported on a PD-disaggregation decode "
                        "server."
                    )
                logger.info(
                    "Rejection sampling with a reduced draft vocabulary "
                    f"({self.hot_token_id.shape[0]} -> {self.target_vocab_size}): q is "
                    "scattered onto the target vocab through the d2t map, so non-hot "
                    "target tokens are never proposed and keep their full target "
                    "probability in the residual."
                )

    def _init_draft_probs_vocab_scatter(self) -> None:
        self.target_vocab_size = self.target_worker.model_config.vocab_size
        if self.hot_token_id is None:
            self.draft_probs_need_vocab_scatter = False
            return
        self.draft_probs_need_vocab_scatter = (
            # An identity-prefix map still needs expansion to the target width.
            self.hot_token_id.numel() != self.target_vocab_size
            or not torch.equal(
                self.hot_token_id,
                torch.arange(self.target_vocab_size, device=self.hot_token_id.device),
            )
        )

    @property
    def draft_probs_vocab_size(self) -> int:
        """Vocabulary width of draft probabilities before verification."""
        if self.hot_token_id is not None:
            return self.hot_token_id.shape[0]
        return self.draft_runner.model_config.vocab_size

    def init_attention_backends(self):
        if self.draft_runner is not None:
            with (
                draft_pp_context(),
                draft_tp_context(self.draft_parallel_layout),
                draft_model_scope(),
            ):
                self.draft_runner.init_attention_backends()
                self.init_attention_backend()
            # Pools and both attention backends exist; no graph is captured yet.
            self.draft_runtime = eagle_megakernel.init_eagle_draft_runtime(worker=self)
        # Resolve once before any eager or captured post-verify path runs.
        self._speculative_runtime_hooks = bind_eagle_runtime_hooks(
            self.target_worker, supports_sharded_verify=self.topk == 1
        )
        if (
            self.draft_runner is not None
            and envs.SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH.get()
        ):
            self._post_verify_graphs, self._simulated_acc_len_rng = (
                init_eagle_post_verify_graphs(
                    self.target_worker,
                    topk=self.topk,
                    speculative_runtime_hooks=self._speculative_runtime_hooks,
                )
            )

    def init_cuda_graphs(self) -> None:
        if self.draft_runner is not None:
            with (
                draft_pp_context(),
                draft_tp_context(self.draft_parallel_layout),
                draft_model_scope(),
            ):
                self.draft_runner.init_cuda_graphs(capture_decode_cuda_graph=False)
                if check_cuda_graph_backend(Phase.PREFILL, Backend.BREAKABLE):
                    self.draft_runner.init_prefill_cuda_graph(
                        force_for_draft_worker=True
                    )
                self.vocab_shard_draft = self._enable_vocab_shard_draft()
                self._capture_cuda_graphs()

            if (c := self.draft_runner.canary_manager) is not None:
                c.mark_init_finished()

        # Build adaptive runtime states after target and draft backends exist.
        if self.adaptive_controller is not None:
            self.adaptive_controller.register(
                SpecRuntimeState(
                    speculative_num_steps=self.speculative_num_steps,
                    speculative_num_draft_tokens=self.speculative_num_draft_tokens,
                    draft_attn_backend=self.draft_attn_backend,
                    cuda_graph_runner=self.cuda_graph_runner,
                    target_attn_backend=self.target_worker.model_runner.attn_backend,
                    target_graph_runner=self.target_worker.model_runner.decode_cuda_graph_runner,
                    draft_extend_attn_backend=self.draft_extend_attn_backend,
                    cuda_graph_runner_for_draft_extend=self.cuda_graph_runner_for_draft_extend,
                )
            )
            self.adaptive_controller.init_states(
                cuda_graph_bs=(
                    None
                    if check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED)
                    else get_exec().graph.cuda_graph_bs_decode
                ),
            )

    def cuda_graph_runners(self) -> list:
        runners = (
            [
                *collect_cuda_graph_runners(self.draft_runner),
                self.cuda_graph_runner,
                self.cuda_graph_runner_for_draft_extend,
            ]
            if self.draft_runner is not None
            else []
        )
        if self.adaptive_controller is not None:
            # Every step state keeps its own draft, verify and draft-extend
            # runners; exclude whichever target verify runner is currently
            # held by target_worker so target and draft stay disjoint.
            target_ids = {
                id(r) for r in self._target_worker.cuda_graph_runners() if r is not None
            }
            runners += [
                r
                for r in self.adaptive_controller.cuda_graph_runners()
                if r is not None and id(r) not in target_ids
            ]
        return runners

    def _rebuild_topk1_chain_buffers(self) -> None:
        self._topk1_parents_prealloc, self._topk1_score_indices_prealloc = (
            build_topk1_chain_buffers(
                topk=self.topk,
                num_steps=self.speculative_num_steps,
                num_draft_tokens=self.speculative_num_draft_tokens,
                device=self.device,
            )
        )

    def _init_dsa_index_share_state(self) -> None:
        # Populate DSA index-share fields from the draft runner's hf_config.
        # Reused by the attention unit-test harnesses, which skip __init__.
        state = init_dsa_index_share_state(self.draft_runner, topk=self.topk)
        self.index_share_for_mtp_iteration = state.enabled
        self.dsa_seed_topk_width = state.seed_topk_width
        self.seed_dsa_topk_from_draft_extend = state.seed_from_draft_extend

    def _can_split_prefill_draft_extend(self) -> bool:
        return can_split_prefill_draft_extend(self.draft_runner)

    def init_lm_head(self) -> None:
        self.hot_token_id, nvfp4 = bind_shared_draft_embed_and_head(
            target_worker=self.target_worker,
            draft_runner=self.draft_runner,
            speculative_algorithm=self.speculative_algorithm,
            hot_token_id=self.hot_token_id,
        )
        if nvfp4:
            self.draft_lm_head_nvfp4 = True

    def _enable_vocab_shard_draft(self) -> bool:
        """Keep a greedy draft's captured logits on vocab shards under pure DP attention.

        distributed_argmax needs every rank in one graph bucket and a top-1 consumer:
        no draft probs, token map, LoRA, megakernel draft step or out-of-tree runner.
        """
        parallel, spec = get_parallel(), get_spec()
        model = self.draft_runner.model
        if not (
            _is_cuda
            and not current_platform.is_out_of_tree()
            and parallel.attn_dp_size == parallel.tp_size
            and self.topk == 1
            and not spec.speculative_use_rejection_sampling
            and not spec.speculative_adaptive
            and self.hot_token_id is None
            and not get_lora().enable_lora
            and self.draft_runtime is eagle_megakernel.STOCK_EAGLE_DRAFT_RUNTIME
            and megakernel_entry(model, "draft_step_fold") is None
            # Without it each rank pads to its own draft graph bucket.
            and require_mlp_tp_gather()
            # Graph persistence restores the draft extend output without the top-1.
            and not get_foundry_adapter().enabled
            and isinstance(model.logits_processor, LogitsProcessor)
        ):
            return False
        layout = model.logits_processor.draft_vocab_layout(model.lm_head)
        if layout is None:
            return False
        model.logits_processor._draft_vocab_layout = layout
        log_info_on_rank0(logger, f"Draft logits stay on vocab shards: {layout.vocab}")
        return True

    def init_attention_backend(self):
        self.draft_extend_attn_backend = None

        draft_backend_factory = DraftBackendFactory(
            self.draft_runner,
            self.topk,
            self.speculative_num_steps,
            seed_dsa_topk_from_draft_extend=self.seed_dsa_topk_from_draft_extend,
            qsa_profile=parse_qsa_profile(self.draft_runner.model_config.hf_config),
        )

        # Initialize decode attention backend
        self.draft_attn_backend = draft_backend_factory.create_decode_backend()

        # Initialize draft extend attention backend (respects speculative_attention_mode setting)
        self.draft_extend_attn_backend = (
            draft_backend_factory.create_draft_extend_backend()
        )

        self.draft_runner.draft_attn_backend = self.draft_attn_backend
        if self.draft_extend_attn_backend is not None:
            self.draft_runner.attn_backend = self.draft_extend_attn_backend
        self._configure_qsa_mtp_index_share()
        self.tree_mask_mode = default_tree_mask_mode()

        # Boot guard: every backend a draft forward reaches must carry its
        # runner's runner_ids or the index builders emit virtual ids.
        runner_ids = self.draft_runner.runner_ids
        # DCP read production (e.g. a gathered draft prefill) needs it too,
        # but only ROCm shards the draft; CUDA keys on is_translating as before.
        if runner_ids.is_translating or (_is_hip and runner_ids.needs_read_translate):
            backends = [self.draft_extend_attn_backend]
            if self.draft_attn_backend is not None:
                if runner_ids.is_translating:
                    backends.append(self.draft_attn_backend)
                backends += self.draft_attn_backend.attn_backends
            runner_ids.bind_and_verify_backends(backends)

    def _configure_qsa_mtp_index_share(self) -> None:
        """Reuse the draft-extend QSA selection across the MTP decode steps;
        chain speculation only: with topk > 1 decode rows are not request-major."""
        hf_config = self.draft_runner.model_config.hf_config
        if (
            not qsa_index_share_requested(hf_config)
            or self.topk != 1
            or self.speculative_num_steps <= 1
            or not isinstance(self.draft_attn_backend, QwenSparseMultiStepDraftBackend)
            or not isinstance(self.draft_extend_attn_backend, QwenSparseAttnBackend)
        ):
            return
        if get_spec().speculative_adaptive:
            # Adaptive speculation switches SpecRuntimeState between the draft-extend
            # capture and the decode lookup; per-state index buffers would not match.
            logger.warning(
                "index_share_for_mtp_iteration is disabled under adaptive "
                "speculative decoding"
            )
            return
        from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer

        layer_ids = sorted(
            {
                module.layer_id
                for module in self.draft_runner.model.modules()
                if isinstance(module, QSAIndexer)
            }
        )
        if not layer_ids:
            return
        pool = self.draft_runner.token_to_kv_pool
        # The expansion emits token_topk + ratio - 1 columns (top-k blocks
        # plus the uncompressed tail of the capture position).
        expanded_width = pool.qsa_token_topk + pool.qsa_compress_ratio - 1
        state_cls = QSAMTPSharedSparseIndices
        state_kwargs = {}
        if _is_npu and self.draft_extend_attn_backend.use_npu_qsa_block_path:
            from sglang.srt.hardware_backend.npu.attention.qsa import DraftBlockIndices

            # [NPU QSA block path] Save draft-extend block IDs for later draft steps.
            state_cls = DraftBlockIndices
            state_kwargs["compress_ratio"] = pool.qsa_compress_ratio
        state = state_cls(
            layer_ids=layer_ids,
            num_requests=self.draft_runner.req_to_token_pool.req_to_token.shape[0],
            token_topk=expanded_width,
            tail_width=get_spec().speculative_num_steps + 1,
            device=self.draft_runner.device,
            **state_kwargs,
        )
        for backend in (self.draft_attn_backend, self.draft_extend_attn_backend):
            backend.set_mtp_shared_sparse_indices(state)
        logger.info(
            "QSA MTP index sharing enabled: draft decode steps reuse the "
            f"draft-extend selection for layers {layer_ids}"
        )

    def _capture_cuda_graphs(self) -> None:
        """Capture the draft CUDA graphs (decode + draft-extend)."""
        self.cuda_graph_runner = None
        self.cuda_graph_runner_for_draft_extend = None

        if _is_cpu or check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED):
            return

        if get_model().model_impl == "mindspore":
            return

        device_to_draft_runner = {
            "xpu": EAGLEDraftCudaGraphRunner,
            "npu": EAGLEDraftCudaGraphRunner,
            "cuda": EAGLEDraftCudaGraphRunner,
            "musa": EAGLEDraftCudaGraphRunner,
            "mlu": EAGLEDraftCudaGraphRunner,
        }
        decode_backend = get_exec().graph.cuda_graph_config.decode.backend
        capture_bs, _ = get_batch_sizes_to_capture(self.draft_runner)
        draft_runner_cls = (
            select_spec_graph_runner_cls(
                builtin_runner_cls=lambda: device_to_draft_runner[
                    self.target_worker.device
                ],
                oot_runner_cls=lambda: (
                    current_platform.get_speculative_graph_runner_cls(
                        algorithm=self.speculative_algorithm.name, phase="draft_decode"
                    )
                ),
            )
            if self.speculative_num_steps > 1
            else None
        )
        if draft_runner_cls is not None:
            with measure_graph_capture(
                "draft_decode", self.device, self.gpu_id
            ) as capture:
                log_info_on_rank0(
                    logger,
                    f"Capture draft decode CUDA graph begin. backend={decode_backend}, "
                    f"num_tokens_per_req={self.topk}, bs={capture_bs}, "
                    f"avail mem={capture.before_mem_gb:.2f} GB",
                )
                self.cuda_graph_runner = draft_runner_cls(self)
            self.cuda_graph_runner.capture_usage = capture.usage
            log_info_on_rank0(
                logger,
                "Capture draft decode CUDA graph end. "
                f"elapsed={capture.usage.time_s:.2f} s, "
                f"mem usage={capture.usage.memory_gb:.2f} GB, "
                f"avail mem={capture.after_mem_gb:.2f} GB.",
            )

        self.cuda_graph_runner_for_draft_extend = capture_draft_extend_cuda_graph(
            self,
            target_device=self.target_worker.device,
            device=self.device,
            gpu_id=self.gpu_id,
            draft_attn_backend=self.draft_attn_backend,
            speculative_num_draft_tokens=self.speculative_num_draft_tokens,
            capture_bs=capture_bs,
        )

    def draft(self, batch: ScheduleBatch, *, with_topology: bool = False):
        draft_input: EagleDraftInput = batch.spec_info
        forward_batch, can_run_decode_cuda_graph, iteration_ids = prepare_for_draft(
            draft_input,
            self.req_to_token_pool,
            batch,
            self.cuda_graph_runner,
            self.draft_runner,
            self.topk,
            self.speculative_num_steps,
            target_translator=self.target_worker.model_runner.runner_ids,
            num_draft_tokens=self.speculative_num_draft_tokens,
        )
        # A rank-local eager fallback can deadlock draft MoE collectives
        # across attention-DP ranks.
        if (
            can_run_decode_cuda_graph
            and not forward_batch.forward_mode.is_idle()
            and self.seed_dsa_topk_from_draft_extend
            and draft_input.dsa_topk_indices is None
            and not get_parallel().attn_dp_enabled
        ):
            can_run_decode_cuda_graph = False
        self.draft_runtime.begin_draft_round(
            runner=self.cuda_graph_runner,
            batch=batch,
            draft_input=draft_input,
            active=(
                can_run_decode_cuda_graph and not forward_batch.forward_mode.is_idle()
            ),
        )

        n_inner = self.speculative_num_steps - 1
        canary_outside_ctx = (
            c.with_ops_outside_graph(
                single_forward_indices=list(range(n_inner)),
                maybe_inaccurate_forward_batch=forward_batch,
            )
            if (c := self.draft_runner.canary_manager) is not None
            else contextlib.nullcontext()
        )

        with canary_outside_ctx:
            if can_run_decode_cuda_graph:
                parent_list, top_scores_index, draft_tokens, draft_probs = (
                    self.cuda_graph_runner.execute(forward_batch)
                )
                if draft_probs is not None:
                    # draft_probs is the one graph output read after the target
                    # forward rather than by it, and it points into the graph's
                    # private memory pool. The pool recycles that block in the
                    # meantime -- in practice the DSA top-k mask lands there and
                    # eagle_sample sees -inf. Copy out at the boundary.
                    draft_probs = draft_probs.clone()
            else:
                if (
                    not forward_batch.forward_mode.is_idle()
                    and self.speculative_num_steps > 1
                ):
                    # Skip attention backend init for 1-step draft,
                    # `draft_forward` only does sample in this case.
                    self.draft_attn_backend.init_forward_metadata(forward_batch)
                    forward_batch.mark_forward_metadata_ready()
                parent_list, top_scores_index, draft_tokens, draft_probs = (
                    self.draft_forward(
                        forward_batch,
                        greedy=forward_batch.sampling_info.facts.all_greedy,
                    )
                )

        verify_input = build_eagle_verify_input(
            batch,
            draft_input,
            parent_list,
            top_scores_index,
            draft_tokens,
            draft_probs,
            target_worker=self.target_worker,
            topk=self.topk,
            num_steps=self.speculative_num_steps,
            num_draft_tokens=self.speculative_num_draft_tokens,
            tree_mask_mode=self.tree_mask_mode,
            device=self.device,
            skip_cache_loc=_is_mlu and iteration_ids is not None,
        )
        if iteration_ids is not None:
            # Verify and draft extend write the window the draft planned.
            verify_input.iteration_ids = iteration_ids
            verify_input.prepared_out_cache_loc = iteration_ids.write_virtual
        if with_topology:
            # PP+spec relays the tree so every stage rebuilds the same verify
            # input; the mask build needs the topology this one was built from.
            # Returned rather than stashed on self so the caller owns lifetime.
            return verify_input, parent_list, top_scores_index
        return verify_input

    def draft_forward(self, forward_batch: ForwardBatch, *, greedy: bool):
        spec_info: EagleDraftInput = forward_batch.spec_info
        if forward_batch.forward_mode.is_idle():
            return self._draft_forward_idle(forward_batch, spec_info)

        out_cache_loc = forward_batch.out_cache_loc
        topk_p, topk_index, hidden_states = (
            spec_info.topk_p,
            spec_info.topk_index,
            spec_info.hidden_states,
        )

        maybe_detect_nan(topk_p, "draft_forward: NaN in initial topk_p from spec_info")

        if self.hot_token_id is not None:
            topk_index = self.hot_token_id[topk_index]

        out_cache_loc = per_step_draft_out_cache_loc(
            out_cache_loc,
            forward_batch.batch_size,
            self.topk,
            self.speculative_num_steps,
        )

        score_list: List[torch.Tensor] = []
        token_list: List[torch.Tensor] = []
        parents_list: List[torch.Tensor] = []
        # Verify commits argmax for an all-greedy batch and never reads the
        # draft distribution, so skip building it.
        needs_draft_probs = get_spec().speculative_use_rejection_sampling and not greedy
        draft_probs_list: Optional[List[torch.Tensor]] = None
        if needs_draft_probs:
            draft_probs_list = [spec_info.draft_probs]

        topk1_chain_fits = (
            self.topk == 1
            and topk_index.shape[0] <= self._topk1_parents_prealloc.shape[0]
        )
        # Materialize the chain directly only when the Triton kernel can write
        # every subsequent column. Other topk=1 paths retain the token list and
        # assemble it with one final cat instead of launching a copy per step.
        draft_tokens_topk1 = None
        if (
            topk1_chain_fits
            and (_is_cuda or _is_hip)
            and self.hot_token_id is None
            and not needs_draft_probs
        ):
            draft_tokens_topk1 = torch.empty(
                (topk_index.shape[0], self.speculative_num_steps),
                dtype=topk_index.dtype,
                device=topk_index.device,
            )
            draft_tokens_topk1[:, :1].copy_(topk_index)

        # A megakernel's top-1 fold, on a greedy chain without logprobs.
        captured_fold = fold = forward_batch.draft_step_fold
        if (
            draft_tokens_topk1 is None
            or forward_batch.mm_input_embeds is not None
            or forward_batch.return_logprob
        ):
            fold = None
        forward_batch.draft_step_fold = fold
        mrope = None
        if fold is not None and self.draft_runner.model_config.model_is_mrope:
            mrope = forward_batch.mrope_positions
            positions = forward_batch.positions
            if (
                mrope.shape != (3, positions.numel())
                or mrope.dtype != positions.dtype
                or mrope.untyped_storage().data_ptr()
                == positions.untyped_storage().data_ptr()
            ):
                mrope = None  # aliased operands keep the sequential updates

        scores = None
        # An adaptive worker can switch its width between batches.
        draft_logits_processor = (
            self._bf16_draft_logits_processor
            if draft_tokens_topk1 is not None and fold is None
            else None
        )
        use_bf16_logits = (
            draft_logits_processor is not None
            and self.speculative_num_draft_tokens == _BF16_LOGITS_NUM_DRAFT_TOKENS
        )
        bf16_logits_ctx = (
            _keep_decode_logits_dtype(draft_logits_processor)
            if use_bf16_logits
            else _NO_BF16_LOGITS
        )
        with (
            bf16_logits_ctx,
            IndexTopKShareState.mtp_iteration(
                forward_batch,
                enabled=self.index_share_for_mtp_iteration,
                keep_carry_seed=self.seed_dsa_topk_from_draft_extend,
            ),
        ):
            for i in range(self.speculative_num_steps):
                if draft_tokens_topk1 is not None:
                    input_ids = topk_index.flatten()
                else:
                    input_ids, hidden_states, scores, tree_info = select_top_k_tokens(
                        i, topk_p, topk_index, hidden_states, scores, self.topk
                    )
                    score_list.append(tree_info[0])
                    token_list.append(tree_info[1])
                    parents_list.append(tree_info[2])

                if i == self.speculative_num_steps - 1:
                    break

                forward_batch.input_ids = input_ids
                forward_batch.out_cache_loc = out_cache_loc[i]
                spec_info.hidden_states = hidden_states

                canary_index_ctx = (
                    c.with_active_single_forward_manager(i)
                    if (c := self.draft_runner.canary_manager) is not None
                    else contextlib.nullcontext()
                )
                with (
                    forward_context(
                        ForwardContext(
                            attn_backend=self.draft_attn_backend.attn_backends[i]
                        ),
                        forward_batch=forward_batch,
                    ),
                    canary_index_ctx,
                ):
                    logits_output = self.draft_runner.forward(
                        forward_batch
                    ).logits_output
                maybe_detect_nan(
                    logits_output.next_token_logits, f"draft_forward step {i}"
                )
                maybe_detect_inf(
                    logits_output.next_token_logits, f"draft_forward step {i}"
                )
                layout = logits_output.next_token_logits_layout
                if layout is not None:
                    # vocab_shard_draft: the pair exchange runs inside this graph.
                    topk_index = distributed_argmax(
                        logits_output.next_token_logits, layout
                    )
                    topk_p = torch.ones_like(topk_index, dtype=torch.float32)
                    forward_batch.positions.add_(1)
                    if draft_tokens_topk1 is not None:
                        draft_tokens_topk1[:, i + 1 : i + 2].copy_(topk_index)
                elif needs_draft_probs:
                    probs, topk_p, topk_index = sample_draft_proposal(
                        logits_output.next_token_logits,
                        forward_batch.sampling_info.temperatures,
                        forward_batch.sampling_info.top_ks,
                        sampling_seeds=forward_batch.sampling_info.sampling_seeds,
                        positions=forward_batch.positions + 1,
                        draft_step=i + 1,
                        fused=self.use_fused_draft_sample,
                    )
                    draft_probs_list.append(probs)
                    forward_batch.positions.add_(1)
                elif self.topk == 1:
                    if fold is not None:
                        topk_p, topk_index = fold.finalize(
                            logits_output.next_token_logits,
                            forward_batch.positions,
                            draft_tokens_topk1,
                            i + 1,
                            mrope,
                        )
                    elif _is_cuda or _is_hip:
                        topk_p, topk_index = draft_topk1_postprocess(
                            logits_output.next_token_logits,
                            forward_batch.positions,
                            draft_tokens_topk1,
                            i + 1,
                        )
                    else:
                        topk_index = torch.argmax(
                            logits_output.next_token_logits, dim=-1, keepdim=True
                        )
                        topk_p = torch.ones_like(topk_index, dtype=torch.float32)
                        forward_batch.positions.add_(1)
                else:
                    probs = renorm_draft_probs(
                        logits_output.next_token_logits,
                        forward_batch.sampling_info,
                        needs_draft_probs,
                    )
                    topk_p, topk_index = fast_topk(probs, self.topk, dim=-1)
                    forward_batch.positions.add_(1)
                if self.draft_runner.model_config.model_is_mrope and mrope is None:
                    forward_batch.mrope_positions.add_(1)
                vocab_bound = (
                    logits_output.next_token_logits.shape[-1]
                    if layout is None
                    else layout.vocab.vocab_size
                )
                maybe_detect_oob(
                    topk_index,
                    0,
                    vocab_bound,
                    f"draft_forward step {i}: topk_index OOB vs vocab_size={vocab_bound}",
                )
                if self.hot_token_id is not None:
                    topk_index = self.hot_token_id[topk_index]
                hidden_states = logits_output.hidden_states
        forward_batch.draft_step_fold = captured_fold

        if topk1_chain_fits:
            draft_tokens = draft_tokens_topk1
            if draft_tokens is None:
                draft_tokens = torch.cat(token_list, dim=1)

            bs = draft_tokens.shape[0]
            top_scores_index = self._topk1_score_indices_prealloc[:bs]
            parent_list = self._topk1_parents_prealloc[:bs]
        else:
            parent_list, top_scores_index, draft_tokens = organize_draft_results(
                score_list, token_list, parents_list, self.speculative_num_draft_tokens
            )

        draft_probs = self._build_verify_draft_probs(draft_probs_list, draft_tokens)
        return parent_list, top_scores_index, draft_tokens, draft_probs

    def _build_verify_draft_probs(
        self,
        draft_probs_list: Optional[List[torch.Tensor]],
        draft_tokens: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Stack per-step q and align it with chain slots for verification.

        Row i holds the distribution for chain slot i + 1; the verify kernel reads
        row ``step - 1`` for slot ``step``. None means the proposal distribution
        was not collected: rejection sampling is off, or the batch is all-greedy.
        """
        if draft_probs_list is None:
            return None
        draft_probs = torch.stack(draft_probs_list, dim=1)
        if not self.draft_probs_need_vocab_scatter:
            return draft_probs
        draft_probs = scatter_draft_probs_to_target_vocab(
            draft_probs, self.hot_token_id, self.target_vocab_size
        )
        # Every proposed token must have q > 0. Zero-mass rows are graph filler:
        # capture warms up on zeroed q, and replay zeroes padded rows.
        if envs.SGLANG_ENABLE_ASYNC_ASSERT.get():
            proposed_q = draft_probs.gather(
                -1, draft_tokens.to(torch.int64).unsqueeze(-1)
            )
            has_mass = draft_probs.sum(-1, keepdim=True) > 0
            maybe_assert_async(
                ((proposed_q > 0) | ~has_mass).all(),
                "draft_forward: q == 0 on a proposed draft token; draft_probs rows "
                "are misaligned with the chain slots or the d2t scatter is wrong",
            )
        return draft_probs

    def _draft_forward_idle(
        self, forward_batch: ForwardBatch, spec_info: EagleDraftInput
    ):
        """Run eager idle-rank collectives without materializing draft state."""
        input_ids = forward_batch.input_ids
        out_cache_loc = forward_batch.out_cache_loc
        hidden_states = spec_info.hidden_states

        # ModelRunner pads and unpads the empty batch on every call. Avoid the
        # normal tree/cache-layout path: idle outputs are discarded when the
        # verify input is built, but every rank must still enter each forward.
        for i in range(self.speculative_num_steps - 1):
            forward_batch.input_ids = input_ids
            forward_batch.out_cache_loc = out_cache_loc
            spec_info.hidden_states = hidden_states
            canary_index_ctx = (
                c.with_active_single_forward_manager(i)
                if (c := self.draft_runner.canary_manager) is not None
                else contextlib.nullcontext()
            )
            with (
                forward_context(
                    ForwardContext(
                        attn_backend=self.draft_attn_backend.attn_backends[i]
                    ),
                    forward_batch=forward_batch,
                ),
                canary_index_ctx,
            ):
                self.draft_runner.forward(forward_batch)

        return None, None, None, None

    def _get_dsa_extend_topk_buf(self, num_tokens: int) -> torch.Tensor:
        self.dsa_extend_topk_buf = ensure_dsa_extend_topk_buf(
            self.dsa_extend_topk_buf,
            num_tokens=num_tokens,
            width=self.dsa_seed_topk_width,
            device=self.device,
        )
        return self.dsa_extend_topk_buf[:num_tokens]

    def _draft_extend_for_prefill(
        self,
        batch: ScheduleBatch,
        target_hidden_states: torch.Tensor,
        next_token_ids: torch.Tensor,
        mm_input_embeds: Optional[torch.Tensor] = None,
        iteration_ids: Optional[IterationIds] = None,
    ) -> EagleDraftInput:
        return draft_extend_for_prefill(
            batch,
            draft_runner=self.draft_runner,
            target_worker=self.target_worker,
            target_hidden_states=target_hidden_states,
            next_token_ids=next_token_ids,
            speculative_algorithm=self.speculative_algorithm,
            topk=self.topk,
            use_fused_draft_sample=self.use_fused_draft_sample,
            draft_runtime=self.draft_runtime,
            can_split_prefill=self.can_split_prefill_draft_extend,
            seed_dsa_topk_from_draft_extend=self.seed_dsa_topk_from_draft_extend,
            get_dsa_extend_topk_buf=self._get_dsa_extend_topk_buf,
            mm_input_embeds=mm_input_embeds,
            iteration_ids=iteration_ids,
        )

    def _draft_extend_for_decode(
        self,
        batch: ScheduleBatch,
        batch_result: GenerationBatchResult,
        *,
        iteration_ids: Optional[IterationIds] = None,
    ) -> None:
        draft_extend_for_decode(
            batch,
            batch_result,
            draft_runner=self.draft_runner,
            cuda_graph_runner_for_draft_extend=self.cuda_graph_runner_for_draft_extend,
            speculative_num_draft_tokens=self.speculative_num_draft_tokens,
            topk=self.topk,
            device=self.device,
            plan_stream=self.plan_stream,
            plan_stream_ctx=self.plan_stream_ctx,
            use_fused_draft_sample=self.use_fused_draft_sample,
            draft_runtime=self.draft_runtime,
            seed_dsa_topk_from_draft_extend=self.seed_dsa_topk_from_draft_extend,
            get_dsa_extend_topk_buf=self._get_dsa_extend_topk_buf,
            vocab_shard_draft=self.vocab_shard_draft,
            iteration_ids=iteration_ids,
        )

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        self._wait_for_fused_hicache_load(batch)
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            if not (
                batch.is_extend_in_batch and self.enable_dp_spec_prefill_coordination
            ):
                return self._forward_prefill_batch(batch, on_publish, pp_proxy_tensors)
            else:
                if batch.dp_spec_prefill_coordination_metadata is None:
                    raise RuntimeError("Missing DP spec/prefill coordination metadata")
                plan = DPSpecPrefillCoordinationPlan(
                    *batch.dp_spec_prefill_coordination_metadata,
                    draft_width=self.topk,
                    verify_width=self.speculative_num_draft_tokens,
                )
                if not plan.heterogeneous:
                    return self._forward_prefill_batch(
                        batch, on_publish, pp_proxy_tensors
                    )
                else:
                    return self._forward_dp_spec_prefill_coordination(
                        batch, plan, on_publish, pp_proxy_tensors
                    )
        else:
            self.activate_step_by_batch(batch.seq_lens.shape[0])

            if batch.spec_info is None:
                capture_mode = (
                    CaptureHiddenMode.NULL
                    if self.speculative_algorithm.is_standalone()
                    else CaptureHiddenMode.LAST
                )
                hidden_size, hidden_dtype = get_draft_recurrent_hidden_state_spec(
                    self.draft_runner
                )
                batch.spec_info = EagleDraftInput.create_idle_input(
                    device=self.device,
                    hidden_size=hidden_size,
                    dtype=hidden_dtype,
                    topk=self.topk,
                    capture_hidden_mode=capture_mode,
                    vocab_size=self.draft_probs_vocab_size,
                )
            if batch.spec_info is not None and batch.spec_info.is_verify_input():
                # PP+spec: the scheduler pre-built this round's verify input
                # from relayed per-req chains -- it must match what earlier
                # stages already ran, so do not re-draft here.
                verify_input = batch.spec_info
            elif self.speculative_num_steps == 0:
                # Drafting disabled (high batch size). _draft_extend below still
                # runs, keeping draft KV warm for when the batch shrinks.
                verify_input = self._build_trivial_verify_input(batch)
            else:
                with (
                    draft_tp_context(self.draft_parallel_layout),
                    draft_model_scope(),
                    spec_stage_span("draft"),
                ):
                    verify_input: EagleVerifyInput = self.draft(batch)
            assert verify_input.is_verify_input()
            batch.spec_info = verify_input
            batch_output = self.verify(batch, pp_proxy_tensors=pp_proxy_tensors)
            # Publish before draft_extend so the fence is at verify-end.
            if on_publish is not None:
                on_publish(batch_output.new_seq_lens)
            if (
                self.speculative_num_steps == 0
                and envs.SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND.get()
            ):
                self._stub_skipped_draft_extend(batch, batch_output)
            else:
                with (
                    draft_tp_context(self.draft_parallel_layout),
                    draft_model_scope(),
                    spec_stage_span("draft_extend"),
                ):
                    self._draft_extend_for_decode(
                        batch, batch_output, iteration_ids=verify_input.iteration_ids
                    )
            if self._post_verify_graphs is not None:
                # The mamba state commit may still run on a side stream.
                self._post_verify_graphs.join()

            if (
                get_parallel().pp_size > 1
                and not batch.forward_mode.is_idle()
                and self.speculative_num_steps > 0
            ):
                # PP tail-draft: draft the NEXT round's chain now -- earlier
                # stages must have the tokens before running their half of the
                # next verify forward, so drafting cannot wait for the next
                # iteration. Mimic the head-of-iteration state draft() expects;
                # the scheduler's forward isolation reverts these SB edits, and
                # the chain rides out on batch_output.
                batch.spec_info = batch_output.next_draft_input
                batch.seq_lens = batch_output.new_seq_lens
                batch.forward_mode = ForwardMode.DECODE
                # eagle_prepare_for_verify left the verify tokens here; the
                # head-of-iteration draft always sees None (the scheduler
                # clears it), so mirror that state.
                batch.input_ids = None
                # Attention metadata planning reads the CPU copies; one D2H
                # per round (TODO: async or upper-bound estimate).
                batch.seq_lens_cpu = batch_output.new_seq_lens.to("cpu")
                batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
                with (
                    draft_tp_context(self.draft_parallel_layout),
                    draft_model_scope(),
                    spec_stage_span("draft"),
                ):
                    next_verify_input, parent_list, top_scores_index = self.draft(
                        batch, with_topology=True
                    )
                batch_output.next_verify_chain = next_verify_input.draft_token
                # The tree shape is data-dependent once topk > 1, so the other
                # stages cannot re-derive it; relay it alongside the tokens.
                # clone(): both come out of cuda-graph-owned buffers under
                # decode replay and would be overwritten before the relay.
                batch_output.next_verify_parent_list = parent_list.clone()
                batch_output.next_verify_top_scores_index = top_scores_index.clone()

            return batch_output

    def _forward_prefill_batch(
        self, batch, on_publish=None, pp_proxy_tensors=None, coordination_plan=None
    ):
        target_capture_mode = (
            CaptureHiddenMode.NULL
            if self.speculative_algorithm.is_standalone()
            else CaptureHiddenMode.FULL
        )
        batch_output = self.target_worker.forward_batch_generation(
            batch,
            pp_proxy_tensors=pp_proxy_tensors,
            capture_hidden_mode=target_capture_mode,
            return_iteration_ids=self.draft_runner is not None,
        )
        iteration_ids, batch_output.iteration_ids = batch_output.iteration_ids, None

        # Spec_v2 convention: batch.seq_lens = length BEFORE this iter's tokens.
        # Extend processed L prompt tokens; next verify iter expects same L.
        batch_output.new_seq_lens = batch.seq_lens
        # Publish before draft_extend so the fence is at target-end.
        if on_publish is not None:
            on_publish(batch_output.new_seq_lens)

        # A rank that does not host the draft (prefill-side PP builds it only on
        # the last stage) forwards the target's proxy tensors and stops here.
        if self.draft_runner is None:
            return batch_output

        if coordination_plan is not None:
            coordination_plan.apply(
                batch,
                "draft_extend",
                get_parallel().attn_dp_rank,
                local_only=(
                    len(batch.global_num_tokens) == 1
                    or self.draft_parallel_layout.local_dp
                ),
            )

        with (
            draft_tp_context(self.draft_parallel_layout),
            draft_model_scope(),
            spec_stage_span("draft_extend"),
        ):
            batch_output.next_draft_input = self._draft_extend_for_prefill(
                batch,
                batch_output.logits_output.hidden_states,
                batch_output.next_token_ids,
                batch_output.logits_output.mm_input_embeds,
                iteration_ids=iteration_ids,
            )
        if self._async_copy_disagg_draft_to_cpu and any(
            req is not batch.chunked_req for req in batch.reqs
        ):
            batch_output.prefill_draft_host = PrefillDraftHostRows.from_draft_input(
                batch_output.next_draft_input
            )
        return batch_output

    def _forward_dp_spec_prefill_coordination(
        self, batch, plan, on_publish, pp_proxy_tensors
    ):
        """Run draft, target, and draft-extend with each rank's local mode."""
        rank = get_parallel().attn_dp_rank
        target_local_only = len(batch.global_num_tokens) == 1
        # The draft MoE A2A backend may gather differently from the target.
        draft_local_only = (
            target_local_only
            if batch.draft_global_num_tokens is None
            else len(batch.draft_global_num_tokens) == 1
        ) or self.draft_parallel_layout.local_dp
        is_prefill = batch.forward_mode.is_extend()
        draft_batch = batch
        if is_prefill:
            draft_batch = ScheduleBatch.init_new(
                [],
                batch.req_to_token_pool,
                batch.token_to_kv_pool_allocator,
                batch.tree_cache,
                batch.model_config,
                batch.spec_algorithm,
                device=self.device,
            )
            draft_batch.prepare_for_idle()
            draft_batch.global_num_tokens = batch.global_num_tokens
            draft_batch.global_num_tokens_for_logprob = (
                batch.global_num_tokens_for_logprob
            )
        if draft_batch.spec_info is None:
            hidden_size, hidden_dtype = get_draft_recurrent_hidden_state_spec(
                self.draft_runner
            )
            draft_batch.spec_info = EagleDraftInput.create_idle_input(
                device=self.device,
                hidden_size=hidden_size,
                dtype=hidden_dtype,
                topk=self.topk,
                capture_hidden_mode=CaptureHiddenMode.LAST,
            )
        plan.apply(draft_batch, "draft", rank, local_only=draft_local_only)
        with (
            draft_tp_context(self.draft_parallel_layout),
            draft_model_scope(),
            spec_stage_span("draft"),
        ):
            verify_input = self.draft(draft_batch)

        plan.apply(batch, "target", rank, local_only=target_local_only)
        if is_prefill:
            result = self._forward_prefill_batch(
                batch, on_publish, pp_proxy_tensors, coordination_plan=plan
            )
            # Pin the temporary idle tensors through the overlap lifetime.
            result.extra_keep_alive_refs = list(result.extra_keep_alive_refs or ()) + [
                draft_batch
            ]
            return result

        batch.spec_info = verify_input
        result = self.verify(batch)
        if on_publish is not None:
            on_publish(result.new_seq_lens)
        plan.apply(batch, "draft_extend", rank, local_only=draft_local_only)
        with (
            draft_tp_context(self.draft_parallel_layout),
            draft_model_scope(),
            spec_stage_span("draft_extend"),
        ):
            self._draft_extend_for_decode(batch, result)
        if self._post_verify_graphs is not None:
            self._post_verify_graphs.join()
        return result

    def _build_trivial_verify_input(self, batch: ScheduleBatch) -> EagleVerifyInput:
        """Build a 1-node EagleVerifyInput rooted at the previous bonus token.

        Used when ``speculative_num_steps == 0`` to skip drafting while still
        routing through the existing TARGET_VERIFY graph captured at
        ``draft_token_num=1``: the kernel always accepts the root and samples
        one new bonus token from target logits -- functionally a plain decode.
        """
        if batch.forward_mode.is_idle():
            return EagleVerifyInput.create_idle_input(
                topk=self.topk, spec_steps=0, num_verify_tokens=1, device=self.device
            )

        draft_input: EagleDraftInput = batch.spec_info
        bs = batch.seq_lens.shape[0]
        device = self.device

        retrieve_index = torch.arange(bs, dtype=torch.long, device=device).unsqueeze(1)
        retrieve_next_token = torch.full((bs, 1), -1, dtype=torch.long, device=device)
        retrieve_next_sibling = torch.full((bs, 1), -1, dtype=torch.long, device=device)

        attn_backend = self.target_worker.model_runner.attn_backend
        verify_mask = attn_backend.verify_mask
        # Every position in a 1-node tree is visible, so an all-True fill is
        # correct under either layout.
        if verify_mask is not None and verify_mask.fits(bs):
            custom_mask = verify_mask.buffer
            custom_mask.fill_(True)
        else:
            if batch.seq_lens_sum is not None:
                seq_lens_sum = batch.seq_lens_sum
            elif batch.seq_lens_cpu is not None:
                seq_lens_sum = int(batch.seq_lens_cpu.sum())
            else:
                seq_lens_sum = (
                    bs * self.target_worker.model_runner.req_to_token_pool.row_width
                )
            custom_mask = torch.ones(seq_lens_sum + bs, dtype=torch.bool, device=device)

        positions = batch.seq_lens.to(torch.int64)

        return EagleVerifyInput(
            # bonus_tokens is int32; both verify kernels take int64 candidates.
            draft_token=draft_input.bonus_tokens.to(torch.int64),
            custom_mask=custom_mask,
            positions=positions,
            retrieve_index=retrieve_index,
            retrieve_next_token=retrieve_next_token,
            retrieve_next_sibling=retrieve_next_sibling,
            retrieve_cum_len=None,
            spec_steps=0,
            topk=self.topk,
            draft_token_num=1,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            seq_lens_sum=None,
            seq_lens_cpu=None,
        )

    def _stub_skipped_draft_extend(
        self, batch: ScheduleBatch, batch_output: GenerationBatchResult
    ) -> None:
        """Fill shape-valid stubs on next_draft_input when draft_extend is skipped.

        ``verify`` already set ``bonus_tokens`` (the only field the next steps=0
        verify reads). The overlap FutureMap still stashes topk_p/topk_index/
        hidden_states, so provide zeroed tensors of the right shape. They are never
        consumed while at steps=0; an upshift to steps>0 would draft from this stale
        state (cold recovery), which is the documented cost of this experimental flag.
        """
        next_draft_input: EagleDraftInput = batch_output.next_draft_input
        bs = batch.seq_lens.shape[0]
        device = self.device
        next_draft_input.topk_p = torch.zeros(
            (bs, self.topk), dtype=torch.float32, device=device
        )
        next_draft_input.topk_index = torch.zeros(
            (bs, self.topk), dtype=torch.int64, device=device
        )
        hidden_size, hidden_dtype = get_draft_recurrent_hidden_state_spec(
            self.draft_runner
        )
        if hidden_size is not None:
            next_draft_input.hidden_states = torch.zeros(
                (bs, hidden_size),
                dtype=hidden_dtype,
                device=device,
            )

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

    def build_adaptive_runtime_state(
        self,
        speculative_num_steps: int,
        speculative_num_draft_tokens: int,
        cuda_graph_bs=None,
    ) -> SpecRuntimeState:
        """Build a SpecRuntimeState for the given step configuration."""
        tic = time.perf_counter()
        before_mem = get_available_gpu_memory(self.device, self.gpu_id)

        with self._override_worker_state(
            speculative_num_steps,
            speculative_num_draft_tokens,
            cuda_graph_bs=cuda_graph_bs,
        ):
            # Draft overrides must end before target resources are constructed.
            with (
                draft_tp_context(self.draft_parallel_layout),
                draft_model_scope(),
            ):
                self.init_attention_backend()
                self._capture_cuda_graphs()

            # Build target attention backend and CUDA graph runner
            target_model_runner = self.target_worker.model_runner
            backup_init = target_model_runner.init_new_workspace
            try:
                target_attn_backend = target_model_runner._get_attention_backend(
                    init_new_workspace=True
                )
            finally:
                target_model_runner.init_new_workspace = backup_init

            target_graph_runner = None
            target_graph_runner_cls = None
            if not check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED):
                # Same runner class as the startup target verify graph on OOT.
                target_graph_runner_cls = select_spec_graph_runner_cls(
                    builtin_runner_cls=lambda: DecodeCudaGraphRunner,
                    oot_runner_cls=current_platform.get_graph_runner_cls,
                )
            if target_graph_runner_cls is not None:
                with measure_graph_capture(
                    "target_verify", self.device, self.gpu_id
                ) as capture:
                    target_graph_runner = target_graph_runner_cls(
                        target_model_runner,
                        attn_backend=target_attn_backend,
                        speculative_num_steps=speculative_num_steps,
                        speculative_num_draft_tokens=speculative_num_draft_tokens,
                    )
                target_graph_runner.capture_usage = capture.usage

            state = SpecRuntimeState(
                speculative_num_steps=speculative_num_steps,
                speculative_num_draft_tokens=speculative_num_draft_tokens,
                draft_attn_backend=self.draft_attn_backend,
                cuda_graph_runner=self.cuda_graph_runner,
                target_attn_backend=target_attn_backend,
                target_graph_runner=target_graph_runner,
                draft_extend_attn_backend=self.draft_extend_attn_backend,
                cuda_graph_runner_for_draft_extend=self.cuda_graph_runner_for_draft_extend,
            )

        after_mem = get_available_gpu_memory(self.device, self.gpu_id)
        log_info_on_rank0(
            logger,
            f"Built adaptive runtime state steps={speculative_num_steps}: "
            f"elapsed={time.perf_counter() - tic:.2f}s, "
            f"mem={(before_mem - after_mem):.2f}GB",
        )

        return state

    def apply_runtime_state(self, state: SpecRuntimeState) -> None:
        """Apply a pre-built runtime state to this worker."""
        if self.speculative_num_steps == state.speculative_num_steps:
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
        self.draft_attn_backend = state.draft_attn_backend
        self.draft_runner.draft_attn_backend = state.draft_attn_backend
        self.cuda_graph_runner = state.cuda_graph_runner
        self.draft_extend_attn_backend = state.draft_extend_attn_backend
        # Keep the runner's attn_backend in step with the active draft-extend
        # backend (the draft-extend forward reads draft_runner.attn_backend);
        # mirrors init_attention_backend. When None, the runner keeps its
        # initialized backend (consistent across step configs).
        if state.draft_extend_attn_backend is not None:
            self.draft_runner.attn_backend = state.draft_extend_attn_backend
        self.cuda_graph_runner_for_draft_extend = (
            state.cuda_graph_runner_for_draft_extend
        )
        self._rebuild_topk1_chain_buffers()

        # Target side
        self.target_worker.model_runner.attn_backend = state.target_attn_backend
        self.target_worker.model_runner.decode_cuda_graph_runner = (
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
        backup = (
            self.speculative_num_steps,
            self.speculative_num_draft_tokens,
            self.draft_attn_backend,
            self.draft_extend_attn_backend,
            self.draft_runner.draft_attn_backend,
            self.draft_runner.attn_backend,
            self.cuda_graph_runner,
            self.cuda_graph_runner_for_draft_extend,
            get_spec().speculative_num_steps,
            get_spec().speculative_num_draft_tokens,
            get_exec().graph.cuda_graph_bs_decode,
            get_exec().graph.disable_cuda_graph,
        )

        self.speculative_num_steps = speculative_num_steps
        self.speculative_num_draft_tokens = speculative_num_draft_tokens
        get_context().override(
            "adaptive_spec.capture_override",
            speculative_num_steps=speculative_num_steps,
            speculative_num_draft_tokens=speculative_num_draft_tokens,
        )
        if cuda_graph_bs is not None:
            # BS-aware adaptive spec may prune cuda_graph_bs to an empty list
            # for steps that no BS range uses (e.g. step=1). Disable graph
            # capture for those steps; restore in finally so subsequent steps
            # are not affected.
            get_context().override(
                "adaptive_spec.capture_override",
                cuda_graph_bs_decode=cuda_graph_bs,
                **({"disable_cuda_graph": True} if not cuda_graph_bs else {}),
            )
        self._rebuild_topk1_chain_buffers()

        try:
            yield
        finally:
            (
                self.speculative_num_steps,
                self.speculative_num_draft_tokens,
                self.draft_attn_backend,
                self.draft_extend_attn_backend,
                self.draft_runner.draft_attn_backend,
                self.draft_runner.attn_backend,
                self.cuda_graph_runner,
                self.cuda_graph_runner_for_draft_extend,
            ) = backup[:8]
            get_context().override(
                "adaptive_spec.capture_restore",
                speculative_num_steps=backup[8],
                speculative_num_draft_tokens=backup[9],
                cuda_graph_bs_decode=backup[10],
                disable_cuda_graph=backup[11],
            )
            self._rebuild_topk1_chain_buffers()

    def verify(self, batch: ScheduleBatch, pp_proxy_tensors=None):
        # SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING: the compact top-k branch, when
        # every request allows it, in the post-verify graphs and the eager verify
        max_top_k = compact_verify_max_top_k(batch)
        return run_eagle_verify(
            batch,
            speculative_runtime_hooks=self._speculative_runtime_hooks,
            pp_proxy_tensors=pp_proxy_tensors,
            target_worker=self.target_worker,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            plan_stream=self.plan_stream,
            plan_stream_ctx=self.plan_stream_ctx,
            topk=self.topk,
            num_draft_tokens=self.speculative_num_draft_tokens,
            device=self.device,
            finalize_tree_path=True,
            sampling_barrier=self.target_worker.sampling_barrier,
            uno_target_max_top_k=max_top_k,
            post_verify_graphs=self._post_verify_graphs,
            simulated_acc_len_rng=self._simulated_acc_len_rng,
            sparse_bonus_argmax=max_top_k is not None,
        )
