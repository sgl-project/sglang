from __future__ import annotations

import contextlib
import logging
import time
from typing import TYPE_CHECKING, Any, Callable, List, Optional

import torch

from sglang.kernels.ops.speculative.topk1 import (
    draft_topk1_argmax_only,
    draft_topk1_postprocess,
)
from sglang.srt.configs.model_config import get_dsa_mtp_topk_width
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
from sglang.srt.kv_canary.runner.canary_manager import context_tuple
from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
from sglang.srt.layers.attention.index_topk_share import IndexTopKShareState
from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QSAMTPSharedSparseIndices,
    QwenSparseAttnBackend,
    QwenSparseMultiStepDraftBackend,
)
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
from sglang.srt.layers.attention.trtllm_mla_backend import (
    TRTLLMMLABackend,
)
from sglang.srt.layers.dp_attention import require_mlp_tp_gather
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult, PrefillDraftHostRows
from sglang.srt.mem_cache.kv.alloc.iteration_ids import Cols, IterationIds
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
    PrefillCudaGraphRunner,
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
from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import (
    DraftExtendLogitsOutput,
    EAGLEDraftExtendCudaGraphRunner,
)
from sglang.srt.speculative.eagle_info import (
    EagleDraftExtendInput,
    EagleDraftInput,
    EagleVerifyInput,
)
from sglang.srt.speculative.eagle_post_verify_graphs import EaglePostVerifyGraphs
from sglang.srt.speculative.eagle_utils import (
    _eagle_prefill_tail_tokens,
    compact_verify_max_top_k,
    default_tree_mask_mode,
    get_draft_recurrent_hidden_state_spec,
    organize_draft_results,
    per_step_draft_out_cache_loc,
    should_split_prefill_draft_extend,
    split_prefill_draft_extend,
)
from sglang.srt.speculative.eagle_worker_common import (
    bind_eagle_runtime_hooks,
    build_eagle_verify_input,
    build_topk1_chain_buffers,
    check_draft_branch_tail_copy,
    prepare_for_draft,
    prepare_for_draft_extend,
    run_eagle_verify,
)
from sglang.srt.speculative.pp_draft_embedding import resolve_draft_embed_and_head
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_utils import (
    draft_pp_context,
    draft_top1_proposal,
    draft_tp_context,
    get_plan_stream,
    load_token_map,
    renorm_draft_probs,
    sample_draft_proposal,
    scatter_draft_probs_to_target_vocab,
    select_top_k_tokens,
    simulated_acc_len_generator,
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
    is_musa,
    is_npu,
    is_pin_memory_available,
    is_xpu,
)
from sglang.srt.utils.foundry_adapter import get_foundry_adapter
from sglang.srt.utils.log_utils import log_info_on_rank0

_is_cpu = is_cpu()
_is_npu = is_npu()
_is_cuda = is_cuda()
_is_musa = is_musa()
_is_hip = is_hip()
_is_mlu = is_mlu()
_is_xpu = is_xpu()


logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner


def _select_spec_graph_runner_cls(
    *,
    builtin_runner_cls: Callable[[], Optional[type]],
    oot_runner_cls: Callable[[], Optional[type]],
) -> Optional[type]:
    """Each callable runs only on its own kind of platform; None skips capture."""
    if not current_platform.is_out_of_tree():
        return builtin_runner_cls()
    if not current_platform.capabilities.graph_capture:
        return None
    return oot_runner_cls()


def _qsa_index_share_requested(hf_config) -> bool:
    """--json-model-override-args writes top-level hf_config attributes, while
    checkpoint configs carry the flag on the nested text_config; read both."""
    text_config = getattr(hf_config, "text_config", hf_config)
    return bool(
        getattr(
            text_config,
            "index_share_for_mtp_iteration",
            getattr(hf_config, "index_share_for_mtp_iteration", False),
        )
    )


def _prefill_graph_max_tokens(graph_runner: Optional[BaseRunner]) -> int:
    """The largest prefill batch this runner captured a graph for; 0 for an eager
    runner, which captures none."""
    if isinstance(graph_runner, PrefillCudaGraphRunner):
        return graph_runner.max_num_tokens
    return 0


class EagleDraftWorker:
    # A class default: StandaloneDraftWorker skips this __init__.
    draft_lm_head_nvfp4: bool = False
    _topk1_parents_prealloc: Optional[torch.Tensor] = None
    _topk1_score_indices_prealloc: Optional[torch.Tensor] = None
    cuda_graph_runner: Optional[BaseRunner] = None
    cuda_graph_runner_for_draft_extend: Optional[BaseRunner] = None

    # Always-present draft dispatch. init_attention_backends resolves it before
    # graph capture; the class default keeps __new__-based test harnesses on stock.
    draft_runtime: eagle_megakernel.EagleDraftRuntime = (
        eagle_megakernel.STOCK_EAGLE_DRAFT_RUNTIME
    )
    # Stacked draft probs [max_bs, steps, vocab], shared by the draft graphs of every
    # captured batch size; see _stack_draft_probs.
    _draft_probs_out: Optional[torch.Tensor] = None
    # Whether the last build wrote into that buffer, so the caller copies out only
    # a result the next draft would overwrite, not one that owns its memory.
    _draft_probs_aliased: bool = False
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
        # copy args
        self.server_args = server_args
        self.gpu_id = gpu_id
        self.target_worker = target_worker

        # Args for easy access
        self.device = get_device().device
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

        self._rebuild_topk1_chain_buffers()

        # Use the same attention topology during draft construction and execution.
        self.parallel_layout = resolve_draft_parallel_layout(
            model_draft_parallel_spec(
                target_worker.model_runner.spec_aux_config.draft_model_config,
                spec_algorithm=self.speculative_algorithm,
            )
        )
        # Only the last target PP stage loads the draft. Capture its TP group
        # before draft_pp_context hides the target's pipeline topology.
        load_group = get_pp_stage_load_group()
        with draft_tp_context(self.parallel_layout), draft_pp_context():
            self.draft_runner = build_draft_model_runner(
                server_args=server_args,
                gpu_id=gpu_id,
                nccl_port=nccl_port,
                target_model_config=target_worker.model_runner.model_config,
                load_group=load_group,
            )
        self._init_dsa_index_share_state()
        # Eager draft-extend seed buffer (graph paths use their own static ones).
        self.dsa_extend_topk_buf: Optional[torch.Tensor] = None
        self.can_split_prefill_draft_extend = self._can_split_prefill_draft_extend()
        self.tree_mask_mode = default_tree_mask_mode()

        self.plan_stream, self.plan_stream_ctx = get_plan_stream(self.device)

        self.target_embed_and_head_shared = False
        self._maybe_share_embed_before_pool_sizing()

    def _maybe_share_embed_before_pool_sizing(self):
        """Under embedding replication the draft loads its own full embedding table on
        every rank. Share the target's now, so that copy is freed before the scheduler
        sizes the KV pool instead of after."""
        if envs.SGLANG_ENABLE_EMBED_REPLICATION.get():
            self._share_target_embed_and_head()

    def _share_target_embed_and_head(self):
        self.init_token_map()
        self.init_lm_head()
        self.target_embed_and_head_shared = True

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
        with (
            draft_pp_context(),
            draft_tp_context(self.parallel_layout),
            draft_model_scope(),
        ):
            self.draft_runner.init_attention_backends()
            self.init_attention_backend()
        # the pools and both attention backends exist, no graph is captured yet
        self.draft_runtime = eagle_megakernel.init_eagle_draft_runtime(
            draft_worker=self
        )

    def init_cuda_graphs(self) -> None:
        with (
            draft_pp_context(),
            draft_tp_context(self.parallel_layout),
            draft_model_scope(),
        ):
            self.draft_runner.init_cuda_graphs(capture_decode_cuda_graph=False)
            if check_cuda_graph_backend(Phase.PREFILL, Backend.BREAKABLE):
                self.draft_runner.init_prefill_cuda_graph(force_for_draft_worker=True)
            self.vocab_shard_draft = self._enable_vocab_shard_draft()
            self._capture_cuda_graphs()

        if (c := self.draft_runner.canary_manager) is not None:
            c.mark_init_finished()

    def cuda_graph_runners(self) -> list:
        return [
            *collect_cuda_graph_runners(self.draft_runner),
            self.cuda_graph_runner,
            self.cuda_graph_runner_for_draft_extend,
        ]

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
        hf_config = self.draft_runner.model_config.hf_config
        # Reuse the first draft step's DSA indexer topk across the rest;
        # topk == 1 only (select_top_k_tokens reorders rows, desyncing indices).
        self.index_share_for_mtp_iteration = (
            getattr(hf_config, "index_share_for_mtp_iteration", False)
            and self.topk == 1
        )
        # GLM-5.2 MTP IndexShare: seed reused indexer top-k from draft-extend
        # (last verified token), not draft-decode step 0.
        self.dsa_index_topk = getattr(hf_config, "index_topk", None)
        self.dsa_seed_topk_width = (
            get_dsa_mtp_topk_width(hf_config)
            if self.index_share_for_mtp_iteration and self.dsa_index_topk is not None
            else None
        )
        self.seed_dsa_topk_from_draft_extend = (
            self.index_share_for_mtp_iteration and self.dsa_seed_topk_width is not None
        )

    def init_token_map(self):
        # Load hot token ids
        if self.speculative_algorithm.is_eagle3():
            if get_spec().speculative_token_map is not None:
                logger.warning(
                    "Speculative token map specified, but EAGLE3 models already have this. Ignoring the specified token map."
                )
            self.hot_token_id = None
        elif get_spec().speculative_token_map is not None:
            self.hot_token_id = load_token_map(get_spec().speculative_token_map)
        else:
            self.hot_token_id = None

    def init_lm_head(self):
        from sglang.srt.lora.layers import unwrap_lora_layer

        embed, head = self._resolve_shared_embed_and_head()
        target_lm_head = unwrap_lora_layer(
            getattr(self.target_worker.model_runner.model, "lm_head", None)
        )

        def maybe_share_target_lm_head():
            if (
                target_lm_head is not None
                and self.hot_token_id is None
                and getattr(self.draft_runner.model, "hot_token_id", None) is None
                and hasattr(self.draft_runner.model, "set_lm_head_from_target")
            ):
                self.draft_runner.model.set_lm_head_from_target(target_lm_head)

        if self.speculative_algorithm.is_eagle3():
            # most cases EAGLE3 models don't share lm_head
            # but some models (e.g. nvidia/gpt-oss-120b-Eagle3) shares
            if (
                hasattr(self.draft_runner.model, "load_lm_head_from_target")
                and self.draft_runner.model.load_lm_head_from_target
            ):
                self.draft_runner.model.set_embed_and_head(embed, head)
                maybe_share_target_lm_head()
            else:
                self.draft_runner.model.set_embed(embed)

            # grab hot token ids
            if self.draft_runner.model.hot_token_id is not None:
                self.hot_token_id = self.draft_runner.model.hot_token_id.to(
                    embed.device
                )

        else:
            if self.hot_token_id is not None and head is not None:
                head = head.clone()
                self.hot_token_id = self.hot_token_id.to(head.device)
                head.data = head.data[self.hot_token_id]

            # Share the embedding and lm_head
            self.draft_runner.model.set_embed_and_head(embed, head)
            maybe_share_target_lm_head()
            self._maybe_quantize_draft_lm_head()

    def _maybe_quantize_draft_lm_head(self):
        """Give the draft a private NVFP4 lm_head on SM120 Qwen; the target verifies in BF16."""
        from sglang.srt.speculative.draft_lm_head_nvfp4 import (
            make_nvfp4_draft_lm_head,
            nvfp4_draft_lm_head_applies,
        )

        draft_model = self.draft_runner.model
        if not nvfp4_draft_lm_head_applies(draft_model.lm_head):
            return
        draft_model.lm_head = make_nvfp4_draft_lm_head(
            draft_model.lm_head,
            memory_saver_adapter=self.draft_runner.memory_saver_adapter,
        )
        self.draft_lm_head_nvfp4 = True

    def refresh_weight_copies(self) -> None:
        """Re-derive the draft's NVFP4 lm_head from the target's current head."""
        if not self.draft_lm_head_nvfp4:
            return
        from sglang.srt.speculative.draft_lm_head_nvfp4 import (
            refresh_draft_lm_head_from_target,
        )

        refresh_draft_lm_head_from_target(
            head=self.draft_runner.model.lm_head,
            target_model=self.target_worker.model_runner.model,
            hot_token_id=self.hot_token_id,
        )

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

    def _resolve_shared_embed_and_head(self):
        target_runner = self.target_worker.model_runner
        return resolve_draft_embed_and_head(
            target_model=target_runner.model,
            draft_model=self.draft_runner.model,
            model_path=target_runner.model_config.model_path,
            revision=target_runner.model_config.revision,
            load_config=target_runner.load_config,
        )

    def init_attention_backend(self):
        # Create multi-step attn backends and cuda graph runners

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
            not _qsa_index_share_requested(hf_config)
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
        """Capture the draft worker's own cuda graphs (decode + draft-extend)."""
        self.cuda_graph_runner = None
        self.cuda_graph_runner_for_draft_extend = None

        if _is_cpu or check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED):
            return

        if get_model().model_impl == "mindspore":
            return

        Device2DraftCudaGraphRunner = {
            "xpu": EAGLEDraftCudaGraphRunner,
            "npu": EAGLEDraftCudaGraphRunner,
            "cuda": EAGLEDraftCudaGraphRunner,
            "musa": EAGLEDraftCudaGraphRunner,
            "mlu": EAGLEDraftCudaGraphRunner,
        }
        # Capture draft
        decode_backend = get_exec().graph.cuda_graph_config.decode.backend
        capture_bs, _ = get_batch_sizes_to_capture(self.draft_runner)
        draft_runner_cls = (
            _select_spec_graph_runner_cls(
                builtin_runner_cls=lambda: Device2DraftCudaGraphRunner[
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

        Device2ExtendCudaGraphRunner = {
            "xpu": EAGLEDraftExtendCudaGraphRunner,
            "npu": EAGLEDraftExtendCudaGraphRunner,
            "cuda": EAGLEDraftExtendCudaGraphRunner,
            "musa": EAGLEDraftCudaGraphRunner,
            "mlu": EAGLEDraftExtendCudaGraphRunner,
        }
        supports_hip_draft_extend_graph = False
        if _is_hip:
            # Keep imports local so non-HIP environments do not require these.
            # aiter packs draft-extend support into the decode (multi-step)
            # backend; DSV4 exposes it on the draft-extend backend itself.
            from sglang.srt.layers.attention.aiter_backend import (
                AiterMultiStepDraftBackend,
            )
            from sglang.srt.layers.attention.deepseek_v4_backend_hip_radix import (
                DeepseekV4HipRadixBackend,
            )
            from sglang.srt.layers.attention.dsa_backend import (
                DeepseekSparseAttnBackend,
            )

            supports_hip_draft_extend_graph = (
                isinstance(self.draft_attn_backend, AiterMultiStepDraftBackend)
                or isinstance(self.draft_extend_attn_backend, DeepseekV4HipRadixBackend)
                or isinstance(self.draft_extend_attn_backend, DeepseekSparseAttnBackend)
                or isinstance(self.draft_extend_attn_backend, QwenSparseAttnBackend)
            )

            # The vectorized_5d KV layout shuffles the cache as
            # (block, page, head, dim). A captured draft-extend graph bakes in
            # the capture-time gather length; on replay with a longer prompt the
            # attention reads the live KV offsets, desyncing the page/token
            # mapping and mixing token positions. Fall back to eager draft
            # extend (which re-reads live offsets each call) for this opt-in
            # layout; every other layout keeps the graph.
            if supports_hip_draft_extend_graph and (
                getattr(
                    self.draft_extend_attn_backend, "kv_cache_is_vectorized_5d", False
                )
                or any(
                    getattr(b, "kv_cache_is_vectorized_5d", False)
                    for b in getattr(self.draft_attn_backend, "attn_backends", [])
                )
            ):
                supports_hip_draft_extend_graph = False

        graph_supported_backend_types = [
            TritonAttnBackend,
            TRTLLMMLABackend,
            TRTLLMHAAttnBackend,
            FlashInferAttnBackend,
            QwenSparseAttnBackend,
        ]
        if _is_mlu:
            from sglang.srt.hardware_backend.mlu.attention.base_backend import (
                MLUAttentionBackend,
            )

            graph_supported_backend_types.append(MLUAttentionBackend)
        if _is_cuda or _is_musa:
            # DSA is CUDA-only; import lazily so non-CUDA builds don't pull in
            # deep_gemm and the rest of the sparse-attention stack at import time.
            from sglang.srt.layers.attention.dsa_backend import (
                DeepseekSparseAttnBackend,
            )

            graph_supported_backend_types.append(DeepseekSparseAttnBackend)
            from sglang.srt.layers.attention.deepseek_v4_backend import (
                DeepseekV4AttnBackend,
            )

            graph_supported_backend_types.append(DeepseekV4AttnBackend)
        if _is_cuda:
            # FlashAttention is CUDA-only here; import lazily so MUSA and NPU
            # builds don't pull sgl_kernel in at import time.
            from sglang.srt.layers.attention.flashattention_backend import (
                FlashAttentionBackend,
            )

            graph_supported_backend_types.append(FlashAttentionBackend)
            # FlashMLA is CUDA-only; import lazily so CPU builds don't pull
            # FlashMLA at import time.
            from sglang.srt.layers.attention.flashmla_backend import FlashMLABackend
            from sglang.srt.layers.attention.sparse_mqa_backend import (
                SparseMqaAttnBackend,
            )

            graph_supported_backend_types.extend(
                (FlashMLABackend, SparseMqaAttnBackend)
            )

        graph_supported_backend = isinstance(
            self.draft_extend_attn_backend,
            tuple(graph_supported_backend_types),
        )
        supports_builtin_draft_extend_graph = (
            _is_cuda or _is_musa or _is_mlu
        ) and graph_supported_backend
        extend_runner_cls = _select_spec_graph_runner_cls(
            builtin_runner_cls=lambda: (
                Device2ExtendCudaGraphRunner[self.target_worker.device]
                if (
                    _is_npu
                    or _is_xpu
                    or supports_builtin_draft_extend_graph
                    or supports_hip_draft_extend_graph
                )
                else None
            ),
            oot_runner_cls=lambda: current_platform.get_speculative_graph_runner_cls(
                algorithm=self.speculative_algorithm.name, phase="draft_extend"
            ),
        )
        # Capture extend
        # TODO: support draft extend cuda graph for more attention backends
        if (
            self.draft_extend_attn_backend
            and not envs.SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH.get()
            and extend_runner_cls is not None
        ):
            with measure_graph_capture(
                "draft_extend", self.device, self.gpu_id
            ) as capture:
                log_info_on_rank0(
                    logger,
                    f"Capture draft extend CUDA graph begin. backend={decode_backend}, "
                    f"num_tokens_per_req={self.speculative_num_draft_tokens}, "
                    f"bs={capture_bs}, avail mem={capture.before_mem_gb:.2f} GB",
                )
                self.cuda_graph_runner_for_draft_extend = extend_runner_cls(self)
                # draft_extend is the step's last shared-buffer-reading phase; its
                # read-done event is what the scheduler's WAR barrier waits on.
            self.cuda_graph_runner_for_draft_extend.capture_usage = capture.usage
            log_info_on_rank0(
                logger,
                "Capture draft extend CUDA graph end. "
                f"elapsed={capture.usage.time_s:.2f} s, "
                f"mem usage={capture.usage.memory_gb:.2f} GB, "
                f"avail mem={capture.after_mem_gb:.2f} GB.",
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
            # Run draft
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
                if draft_probs is not None and self._draft_probs_aliased:
                    # The stack wrote into the buffer it shares across drafts, and
                    # the next draft overwrites it. Copy out at the boundary the
                    # graph path above copies at. A batch over the captured cap,
                    # and the vocab scatter, already own what they return.
                    draft_probs = draft_probs.clone()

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
        # Parse args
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

        # Return values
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

        # Forward multiple steps
        scores = None
        with IndexTopKShareState.mtp_iteration(
            forward_batch,
            enabled=self.index_share_for_mtp_iteration,
            keep_carry_seed=self.seed_dsa_topk_from_draft_extend,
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

        # Organize the results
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
        self._draft_probs_aliased = False
        if draft_probs_list is None:
            return None
        if not self.draft_probs_need_vocab_scatter:
            return self._stack_draft_probs(draft_probs_list)
        draft_probs = torch.stack(draft_probs_list, dim=1)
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

    def _stack_draft_probs(self, draft_probs_list: List[torch.Tensor]) -> torch.Tensor:
        """``torch.stack(draft_probs_list, dim=1)`` written into one buffer sized for the
        largest captured batch, so the draft graph of each captured batch size does not
        keep its own [bs, steps, vocab] output alive. Sharing it is safe because verify
        consumes the probs on the same stream before the next draft overwrites them.

        The caller copies the eager path's result out at the verify boundary, the
        same place the graph path copies its own output out: a view handed to an
        eager draft would outlive the rule above, since with a PP>1 tail draft
        another micro-batch drafts before this one verifies.
        """
        first = draft_probs_list[0]
        bs = first.shape[0]
        shape = (len(draft_probs_list), first.shape[-1])
        out = self._draft_probs_out
        if out is None or out.shape[1:] != shape or out.dtype != first.dtype:
            max_bs = self._draft_probs_max_bs()
            # Allocating inside a capture would place the buffer in that graph's pool.
            if max_bs == 0 or torch.cuda.is_current_stream_capturing():
                return torch.stack(draft_probs_list, dim=1)
            out = torch.empty((max_bs, *shape), dtype=first.dtype, device=first.device)
            self._draft_probs_out = out
        if bs > out.shape[0]:
            return torch.stack(draft_probs_list, dim=1)
        self._draft_probs_aliased = True
        return torch.stack(draft_probs_list, dim=1, out=out[:bs])

    def _draft_probs_max_bs(self) -> int:
        """Rows the shared draft-probs buffer needs, or 0 when nothing writes there.

        Only a captured decode graph takes it, so the decode graph's largest batch
        bounds it -- not max_running_requests, which it used to inherit from the
        topk=1 preallocs. Reads nothing before those exist, so a worker built
        without them stays off this path.
        """
        if self._topk1_parents_prealloc is None:
            return 0
        # Shared with the graph page tables, and validated on the same hardware;
        # zero rows here means every draft stacks into its own tensor.
        if not _is_hip:
            return 0
        from sglang.srt.model_executor.cuda_graph_config import Backend

        graph_config = get_exec().graph.cuda_graph_config
        if graph_config is None or graph_config.decode.backend == Backend.DISABLED:
            return 0
        return graph_config.decode.max_bs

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

    def _draft_extend_for_prefill(
        self,
        batch: ScheduleBatch,
        target_hidden_states: torch.Tensor,
        next_token_ids: torch.Tensor,
        mm_input_embeds: Optional[torch.Tensor] = None,
        iteration_ids: Optional[IterationIds] = None,
    ):
        """
        Run draft model extend to correctly fill the KV cache.

        Args:
            batch: The batch to run.
            target_hidden_states: Hidden states from the target model forward
            next_token_ids: Next token ids generated from the target forward.
            iteration_ids: The target prefill's plan; the draft writes the same
                slots.
        """
        self.draft_runtime.note_draft_extend()
        if self.can_split_prefill_draft_extend and should_split_prefill_draft_extend(
            batch,
            mm_input_embeds=mm_input_embeds,
            draft_prefill_graph_max_tokens=_prefill_graph_max_tokens(
                self.draft_runner.prefill_cuda_graph_runner
            ),
            target_prefill_graph_max_tokens=_prefill_graph_max_tokens(
                self.target_worker.model_runner.prefill_cuda_graph_runner
            ),
        ):
            return self._draft_extend_for_prefill_split(
                batch,
                target_hidden_states=target_hidden_states,
                next_token_ids=next_token_ids,
                mm_input_embeds=mm_input_embeds,
                iteration_ids=iteration_ids,
            )

        # Construct input_ids
        if not batch.forward_mode.is_idle():
            # Chunked-prefill-aware tail tokens (see PR #26329).
            tail_tokens = _eagle_prefill_tail_tokens(batch, next_token_ids)

            new_input_ids = torch.empty_like(batch.input_ids)
            if mm_input_embeds is not None:
                # Rotate mm embeddings the same way as input_ids: shift left by
                # one per request so they stay aligned with the rotated ids. The
                # last position per request is filled by the draft model's own
                # embed_tokens lookup on next_token_ids (see DeepseekModelNextN).
                rotated_mm = torch.empty_like(mm_input_embeds)
            pt = 0
            for i, extend_len in enumerate(batch.extend_lens):
                input_ids = batch.input_ids[pt : pt + extend_len]
                new_input_ids[pt : pt + extend_len].copy_(
                    torch.cat((input_ids[1:], tail_tokens[i].reshape(1)))
                )
                if mm_input_embeds is not None:
                    rotated_mm[pt : pt + extend_len - 1].copy_(
                        mm_input_embeds[pt + 1 : pt + extend_len]
                    )
                pt += extend_len
            assert pt == batch.input_ids.numel()
            batch.input_ids = new_input_ids
            if mm_input_embeds is not None:
                mm_input_embeds = rotated_mm

        return self._run_draft_extend_for_prefill(
            batch,
            target_hidden_states=target_hidden_states,
            next_token_ids=next_token_ids,
            mm_input_embeds=mm_input_embeds,
            iteration_ids=iteration_ids,
        )

    def _can_split_prefill_draft_extend(self) -> bool:
        if not _is_cuda:
            return False
        supports_forward_kv_only = getattr(
            self.draft_runner.model, "supports_forward_kv_only", None
        )
        kv_cache_dtype = self.draft_runner.kv_cache_dtype
        return (
            supports_forward_kv_only is not None
            and supports_forward_kv_only(kv_cache_dtype=kv_cache_dtype)
            # With an FP8 cache and no prefix, these DSA prefills read fresh KV,
            # while the last-token pass reads the cache; flashmla_auto may pick one.
            and not (
                kv_cache_dtype == torch.float8_e4m3fn
                and get_exec().kernel.dsa_prefill_backend
                in (
                    "flashmla_sparse",
                    "flashmla_sparse_q8",
                    "triton_sparse_mla",
                    "flashmla_auto",
                )
            )
            and not get_parallel().attn_dp_enabled
            and not get_parallel().enable_prefill_cp
            # The split is not validated with decode context parallel's KV layout.
            and not get_parallel().dcp_enabled
            # The indexer top-k capturer copies the top-k rows per forward; the KV-only
            # pass computes none. Read the flag: this runs before the capturer exists.
            and not get_exec().features.enable_return_indexer_topk
        )

    def _draft_extend_for_prefill_split(
        self,
        batch: ScheduleBatch,
        *,
        target_hidden_states: torch.Tensor,
        next_token_ids: torch.Tensor,
        mm_input_embeds: Optional[torch.Tensor],
        iteration_ids: Optional[IterationIds],
    ) -> EagleDraftInput:
        """Write the draft KV of every request's tokens but its last without attention
        or MoE, then run the full draft layer on the last tokens."""
        tail_tokens = _eagle_prefill_tail_tokens(batch, next_token_ids)
        kv_batch, last_batch, kv_rows, last_rows = split_prefill_draft_extend(
            batch, tail_tokens=tail_tokens
        )

        kv_batch.spec_info = EagleDraftExtendInput(
            hidden_states=target_hidden_states[kv_rows],
            num_tokens_per_req=1,
            num_tokens_for_logprob_per_req=1,
            kv_only=True,
        )
        forward_batch = ForwardBatch.init_new(
            kv_batch,
            self.draft_runner,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            return_hidden_states_before_norm=False,
            iteration_ids=iteration_ids,
            write_cols=None if iteration_ids is None else kv_rows,
        )
        if mm_input_embeds is not None:
            forward_batch.mm_input_embeds = mm_input_embeds[kv_rows + 1]
        with self._draft_canary_ctx(forward_batch):
            self.draft_runner.forward(forward_batch)

        # The draft model embeds each last row from its tail token.
        return self._run_draft_extend_for_prefill(
            last_batch,
            target_hidden_states=target_hidden_states[last_rows],
            next_token_ids=next_token_ids,
            mm_input_embeds=(
                None if mm_input_embeds is None else mm_input_embeds[last_rows]
            ),
            iteration_ids=iteration_ids,
            write_cols=None if iteration_ids is None else last_rows,
        )

    def _run_draft_extend_for_prefill(
        self,
        batch: ScheduleBatch,
        *,
        target_hidden_states: torch.Tensor,
        next_token_ids: torch.Tensor,
        mm_input_embeds: Optional[torch.Tensor],
        iteration_ids: Optional[IterationIds] = None,
        write_cols: Optional[Cols] = None,
    ) -> EagleDraftInput:
        # Draft-extend spec_info for the extend forward; carries only
        # hidden_states + shape info.
        batch.spec_info = EagleDraftExtendInput(
            hidden_states=target_hidden_states,
            # draft mode is same with decode mode, only 1 token per req
            num_tokens_per_req=1,
            num_tokens_for_logprob_per_req=1,
        )

        # Run forward (LAST mode: only the final hidden state per request,
        # to feed the next draft step which expects [bs, hidden_dim]).
        # STANDALONE skips hidden states end-to-end.
        capture_hidden_mode = (
            CaptureHiddenMode.NULL
            if self.speculative_algorithm.is_standalone()
            else CaptureHiddenMode.LAST
        )
        forward_batch = ForwardBatch.init_new(
            batch,
            self.draft_runner,
            capture_hidden_mode=capture_hidden_mode,
            return_hidden_states_before_norm=False,
            iteration_ids=iteration_ids,
            write_cols=write_cols,
        )
        forward_batch.return_logprob = False
        if mm_input_embeds is not None:
            forward_batch.mm_input_embeds = mm_input_embeds

        # The last-token MTP body is selected only for eager draft prefill.
        if (
            _is_npu
            and envs.SGLANG_OPT_NPU_MTP_KV_ONLY_PREFILL.get()
            and self.draft_runner.prefill_cuda_graph_runner is None
            and forward_batch.forward_mode == ForwardMode.EXTEND
            and len(forward_batch.input_ids) >= 512
            and self.draft_runner.lora_manager is None
            and not forward_batch.contains_mm_inputs()
            and forward_batch.input_embeds is None
            and forward_batch.replace_embeds is None
            and mm_input_embeds is None
            and all(length > 0 for length in forward_batch.extend_seq_lens_cpu)
        ):
            supports = getattr(
                self.draft_runner.model, "supports_npu_last_token_prefill", None
            )
            if callable(supports) and supports(
                kv_cache_dtype=self.draft_runner.kv_cache_dtype
            ):
                forward_batch._qwen_mtp_last_token_only = True

        # Seed the first draft-decode loop from each request's last prefill
        # position. Gather last-per-req before the copy (prefill can be long).
        seed_from_extend = (
            self.seed_dsa_topk_from_draft_extend
            and not forward_batch.forward_mode.is_idle()
        )
        if seed_from_extend:
            bs = forward_batch.batch_size
            forward_batch.spec_info.dsa_seed_topk_capture = (
                self._get_dsa_extend_topk_buf(bs)
            )
            forward_batch.spec_info.dsa_seed_topk_select = (
                torch.cumsum(forward_batch.extend_seq_lens, dim=0) - 1
            ).long()

        with self._draft_canary_ctx(forward_batch):
            logits_output = self.draft_runner.forward(forward_batch).logits_output
        maybe_detect_nan(logits_output.next_token_logits, "draft_extend_for_prefill")
        maybe_detect_inf(logits_output.next_token_logits, "draft_extend_for_prefill")

        prefill_dsa_topk = None
        if seed_from_extend:
            prefill_dsa_topk = self.dsa_extend_topk_buf[:bs].clone()

        # Assemble the next-iter draft spec_info from the extend output.
        use_rejection_sampling = get_spec().speculative_use_rejection_sampling
        if (
            use_rejection_sampling
            and logits_output.next_token_logits.device.type == "mlu"
        ):
            from sglang.srt.hardware_backend.mlu.speculative.sampling import (
                sample_draft_proposal as mlu_sample_draft_proposal,
            )

            probs, topk_p, topk_index = mlu_sample_draft_proposal(
                logits_output.next_token_logits,
                batch.sampling_info,
                batch.seq_lens,
                fused=self.use_fused_draft_sample,
            )
        elif use_rejection_sampling:
            probs, topk_p, topk_index = sample_draft_proposal(
                logits_output.next_token_logits,
                batch.sampling_info.temperatures,
                # Greedy argmax is free in the fused kernel; the stock chain would add a full-vocab one.
                batch.sampling_info.top_ks if self.use_fused_draft_sample else None,
                sampling_seeds=batch.sampling_info.sampling_seeds,
                positions=batch.seq_lens,
                fused=self.use_fused_draft_sample,
            )
        else:
            probs = renorm_draft_probs(
                logits_output.next_token_logits, batch.sampling_info, False
            )
            topk_p, topk_index = fast_topk(probs, self.topk, dim=-1)
        return EagleDraftInput(
            topk_p=topk_p,
            topk_index=topk_index,
            draft_probs=probs if use_rejection_sampling else None,
            hidden_states=logits_output.hidden_states,
            bonus_tokens=next_token_ids,
            num_tokens_per_req=1,
            num_tokens_for_logprob_per_req=1,
            dsa_topk_indices=prefill_dsa_topk,
            cuda_graph_compatible=not (seed_from_extend and prefill_dsa_topk is None),
        )

    def _draft_canary_ctx(self, forward_batch: ForwardBatch):
        if (c := self.draft_runner.canary_manager) is None:
            return contextlib.nullcontext()
        return context_tuple(
            c.with_ops_outside_graph(
                single_forward_indices=[0],
                maybe_inaccurate_forward_batch=forward_batch,
            ),
            c.with_active_single_forward_manager(0),
        )

    def _get_dsa_extend_topk_buf(self, num_tokens: int) -> torch.Tensor:
        buf = self.dsa_extend_topk_buf
        if buf is None or buf.shape[0] < num_tokens:
            buf = torch.full(
                (num_tokens, self.dsa_seed_topk_width),
                -1,
                dtype=torch.int32,
                device=self.device,
            )
            self.dsa_extend_topk_buf = buf
        return buf[:num_tokens]

    def _draft_extend_for_decode(
        self,
        batch: ScheduleBatch,
        batch_result: GenerationBatchResult,
        *,
        iteration_ids: Optional[IterationIds] = None,
    ):
        self.draft_runtime.note_draft_extend()
        # Cast to int64 before entering plan stream to avoid cross-stream
        # synchronization issues with .to() inside the plan stream context.
        if batch_result.prepared_draft_extend_inputs is not None:
            num_correct_drafts, select_index, next_token_ids = (
                batch_result.prepared_draft_extend_inputs
            )
        elif batch_result.accept_lens.is_cuda:
            from sglang.kernels.ops.speculative.eagle import prepare_draft_extend_inputs

            num_correct_drafts, select_index, next_token_ids = (
                prepare_draft_extend_inputs(
                    batch_result.accept_lens,
                    batch_result.next_token_ids,
                    self.speculative_num_draft_tokens,
                )
            )
        else:
            num_correct_drafts = batch_result.accept_lens - 1
            select_index = (
                torch.arange(
                    0,
                    len(batch.seq_lens) * self.speculative_num_draft_tokens,
                    self.speculative_num_draft_tokens,
                    device=self.device,
                )
                + batch_result.accept_lens
                - 1
            )

            next_token_ids = batch_result.next_token_ids.to(torch.int64)

        # Batch 2: Draft extend
        draft_extend_input = EagleDraftExtendInput(
            hidden_states=batch_result.logits_output.hidden_states,
            # accept_lens includes the bonus token; correct drafts exclude it.
            num_correct_drafts=num_correct_drafts,
            num_accept_tokens=batch_result.accept_lens,
            # Draft-extend fills the whole tree width (num_draft_tokens) per req,
            # not num_steps + 1, so DP MLP-sync padding stays consistent for topk > 1.
            num_tokens_per_req=self.speculative_num_draft_tokens,
            num_tokens_for_logprob_per_req=self.speculative_num_draft_tokens,
        )
        # Prepare for draft extend in a separate stream
        if self.plan_stream:
            self.plan_stream.wait_stream(
                torch.get_device_module(self.device).current_stream()
            )
        with self.plan_stream_ctx:
            forward_batch = prepare_for_draft_extend(
                draft_extend_input,
                batch,
                next_token_ids,
                self.speculative_num_draft_tokens,
                self.draft_runner,
                self.cuda_graph_runner_for_draft_extend,
                return_hidden_states_before_norm=False,
                iteration_ids=iteration_ids,
            )

        if self.plan_stream:
            torch.get_device_module(self.device).current_stream().wait_stream(
                self.plan_stream
            )

        # Run draft extend batch in the main compute stream
        can_run_decode_cuda_graph = (
            self.cuda_graph_runner_for_draft_extend
            and self.cuda_graph_runner_for_draft_extend.can_run_graph(forward_batch)
        )

        # Eager path publishes the indexer top-k into a worker buffer (the graph
        # path uses the runner's static buffer). Gathered at select_index below.
        if self.seed_dsa_topk_from_draft_extend and not can_run_decode_cuda_graph:
            forward_batch.spec_info.dsa_seed_topk_capture = (
                self._get_dsa_extend_topk_buf(forward_batch.input_ids.shape[0])
            )

        canary_ctx = (
            context_tuple(
                c.with_ops_outside_graph(
                    single_forward_indices=[0],
                    maybe_inaccurate_forward_batch=forward_batch,
                ),
                c.with_active_single_forward_manager(0),
            )
            if (c := self.draft_runner.canary_manager) is not None
            else contextlib.nullcontext()
        )
        with canary_ctx:
            if can_run_decode_cuda_graph:
                draft_logits_output = self.cuda_graph_runner_for_draft_extend.execute(
                    forward_batch, select_index
                )
            else:
                draft_logits_output = self.draft_runner.forward(
                    forward_batch
                ).logits_output

        maybe_detect_nan(
            draft_logits_output.next_token_logits,
            f"draft_extend_for_decode (cuda_graph={can_run_decode_cuda_graph})",
        )
        maybe_detect_inf(
            draft_logits_output.next_token_logits,
            f"draft_extend_for_decode (cuda_graph={can_run_decode_cuda_graph})",
        )

        # The replay may also have computed the top-1 proposal and the seed rows
        # (EAGLEDraftExtendCudaGraphRunner.captures_top1); graph-owned, the overlap
        # scheduler copies them right after the forward.
        top1_from_graph = (
            can_run_decode_cuda_graph
            and isinstance(draft_logits_output, DraftExtendLogitsOutput)
            and draft_logits_output.topk_index is not None
        )

        # Gather the per-request last-position indexer top-k as the next loop's
        # seed (select_index already picks the last accepted position per req).
        dsa_seed_topk_indices = None
        if self.seed_dsa_topk_from_draft_extend and top1_from_graph:
            dsa_seed_topk_indices = draft_logits_output.dsa_seed_topk
        elif self.seed_dsa_topk_from_draft_extend:
            if can_run_decode_cuda_graph:
                dsa_extend_topk_capture = self.cuda_graph_runner_for_draft_extend.buffers.dsa_seed_topk_capture
            else:
                dsa_extend_topk_capture = forward_batch.spec_info.dsa_seed_topk_capture
            # Fancy indexing returns a fresh tensor (detached from the buffer).
            dsa_seed_topk_indices = dsa_extend_topk_capture[select_index]

        # Reorganize the spec info for the next batch
        if not can_run_decode_cuda_graph:
            if draft_logits_output.next_token_logits is not None:
                draft_logits_output.next_token_logits = (
                    draft_logits_output.next_token_logits[select_index]
                )
            if draft_logits_output.hidden_states is not None:
                draft_logits_output.hidden_states = draft_logits_output.hidden_states[
                    select_index
                ]

        # The always-present strategy returns captured top-1 or invokes this
        # unchanged selected-row stock sampler.
        def stock_extend_tokens():
            if can_run_decode_cuda_graph and self.vocab_shard_draft:
                runner = self.cuda_graph_runner_for_draft_extend
                ret_topk_index = runner.buffers.vocab_shard_topk_index[
                    : runner.raw_bs
                ].clone()
                return (
                    None,
                    torch.ones_like(ret_topk_index, dtype=torch.float32),
                    ret_topk_index,
                )
            if get_spec().speculative_use_rejection_sampling:
                if draft_logits_output.next_token_logits.device.type == "mlu":
                    from sglang.srt.hardware_backend.mlu.speculative.sampling import (
                        sample_draft_proposal as mlu_sample_draft_proposal,
                    )

                    return mlu_sample_draft_proposal(
                        draft_logits_output.next_token_logits,
                        batch.sampling_info,
                        batch_result.new_seq_lens,
                        fused=self.use_fused_draft_sample,
                    )
                return sample_draft_proposal(
                    draft_logits_output.next_token_logits,
                    batch.sampling_info.temperatures,
                    batch.sampling_info.top_ks,
                    sampling_seeds=batch.sampling_info.sampling_seeds,
                    positions=batch_result.new_seq_lens,
                    fused=self.use_fused_draft_sample,
                )
            if self.topk == 1 and _is_hip:
                ret_topk_p, ret_topk_index = draft_topk1_argmax_only(
                    draft_logits_output.next_token_logits
                )
            elif self.topk == 1:
                # Gated to CUDA: see #26358 — ROCm's argmax tie-break corrupts
                # MTP draft selection on FP8 logits.
                ret_topk_p, ret_topk_index = draft_top1_proposal(
                    draft_logits_output.next_token_logits
                )
            else:
                probs = renorm_draft_probs(
                    draft_logits_output.next_token_logits,
                    batch.sampling_info,
                    get_spec().speculative_use_rejection_sampling,
                )
                ret_topk_p, ret_topk_index = fast_topk(probs, self.topk, dim=-1)
            return None, ret_topk_p, ret_topk_index

        if top1_from_graph:
            ret_draft_probs, ret_topk_p, ret_topk_index = (
                None,
                draft_logits_output.topk_p,
                draft_logits_output.topk_index,
            )
        else:
            ret_draft_probs, ret_topk_p, ret_topk_index = (
                self.draft_runtime.extend_tokens(
                    runner=self.cuda_graph_runner_for_draft_extend,
                    batch=batch,
                    stock=stock_extend_tokens,
                    active=can_run_decode_cuda_graph,
                )
            )
        ret_hidden_states = draft_logits_output.hidden_states

        # Construct the return values
        next_draft_input = batch_result.next_draft_input
        (
            next_draft_input.topk_p,
            next_draft_input.topk_index,
            next_draft_input.hidden_states,
        ) = (
            ret_topk_p,
            ret_topk_index,
            ret_hidden_states,
        )
        if get_spec().speculative_use_rejection_sampling:
            next_draft_input.draft_probs = ret_draft_probs
        if self.seed_dsa_topk_from_draft_extend:
            next_draft_input.dsa_topk_indices = dsa_seed_topk_indices
        next_draft_input.cuda_graph_compatible = not (
            self.seed_dsa_topk_from_draft_extend and dsa_seed_topk_indices is None
        )


class EAGLEWorkerV2(BaseSpecWorker):
    # Initialized with the post-verify graphs; class defaults let unit-test
    # harnesses construct workers without __init__.
    _draft_worker: Optional[Any] = None
    _post_verify_graphs: Optional[EaglePostVerifyGraphs] = None
    _simulated_acc_len_rng: Optional[torch.Generator] = None
    _speculative_runtime_hooks = STOCK_SPECULATIVE_RUNTIME_HOOKS
    _async_copy_disagg_draft_to_cpu: bool = False

    @property
    def draft_worker(self) -> Optional[Any]:
        return self._draft_worker

    @property
    def draft_parallel_layout(self):
        return (
            self._draft_worker.parallel_layout
            if self._draft_worker is not None
            else None
        )

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ):
        super().__init__()

        # Parse arguments
        self.server_args = server_args
        self.topk = get_spec().speculative_eagle_topk
        self.speculative_num_steps = get_spec().speculative_num_steps
        self.speculative_num_draft_tokens = get_spec().speculative_num_draft_tokens
        self.gpu_id = gpu_id
        self.device = get_device().device
        self._target_worker = target_worker
        self.page_size = get_schedule().page_size
        self.speculative_algorithm = SpeculativeAlgorithm.from_string(
            get_spec().speculative_algorithm
        )

        self.enable_dp_spec_prefill_coordination = (
            envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get()
        )
        self._async_copy_disagg_draft_to_cpu = (
            self._should_async_copy_disagg_draft_to_cpu()
        )

        # Only the last PP stage runs the draft; other EAGLEWorkerV2 instances
        # return proxies so scheduler dispatch remains rank-uniform.
        self._hosts_draft = get_parallel().pp_group.is_last_rank
        self._draft_worker = (
            EagleDraftWorker(
                server_args,
                gpu_id,
                nccl_port,
                target_worker,
            )
            if self._hosts_draft
            else None
        )

        # Adaptive speculative
        self.adaptive_controller: Optional[AdaptiveController] = None
        if get_spec().speculative_adaptive and self._hosts_draft:
            self.adaptive_controller = AdaptiveController(
                self,
                AdaptiveSpeculativeParams(
                    initial_steps=self.speculative_num_steps,
                    cfg_path=get_spec().speculative_adaptive_config,
                ),
            )

        self.plan_stream, self.plan_stream_ctx = get_plan_stream(self.device)

    def _should_async_copy_disagg_draft_to_cpu(self) -> bool:
        return (
            get_disagg().disaggregation_mode == "prefill"
            and self.speculative_algorithm.is_eagle()
            and get_parallel().pp_size == 1
            and is_pin_memory_available(self.device)
            and metadata_buffer_device() == "cpu"
        )

    @property
    def last_shared_read_runner(self):
        # Per the base contract: the step's last shared-buffer-reading phase is
        # draft_extend when this rank owns the draft. Non-last PP ranks execute
        # only the target prefill.
        if self._draft_worker is None:
            return self._target_worker.model_runner
        return self._draft_worker.draft_runner

    @property
    def spec_v2_attn_backends(self) -> tuple:
        # Every attn backend a spec_v2 forward touches; consumed by
        # decide_needs_cpu_seq_lens to gate the seq_lens_cpu D2H.
        if self._draft_worker is None:
            return (self._target_worker.model_runner.attn_backend,)
        return (
            self._target_worker.model_runner.attn_backend,
            self._draft_worker.draft_attn_backend,
            self._draft_worker.draft_extend_attn_backend
            or self._draft_worker.draft_runner.attn_backend,
        )

    def draft_model_runners(self) -> tuple[ModelRunner, ...]:
        if self._draft_worker is None:
            return ()
        return (self._draft_worker.draft_runner,)

    def refresh_weight_copies(self) -> None:
        if self._draft_worker is not None:
            self._draft_worker.refresh_weight_copies()

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        sampling_params_pool=None,
    ):
        if self._draft_worker is not None:
            self._draft_worker.alloc_memory_pool(
                memory_pool_config=memory_pool_config,
                req_to_token_pool=req_to_token_pool,
                token_to_kv_pool_allocator=token_to_kv_pool_allocator,
                sampling_params_pool=sampling_params_pool,
            )
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator

    def init_attention_backends(self):
        if self._draft_worker is not None:
            self._draft_worker.init_attention_backends()
        # Resolve once before any eager or captured post-verify path runs.
        self._speculative_runtime_hooks = bind_eagle_runtime_hooks(
            self.target_worker, supports_sharded_verify=self.topk == 1
        )
        # not in __init__, which the standalone and frozen-KV workers do not run
        if (
            self._draft_worker is not None
            and envs.SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH.get()
        ):
            self._init_post_verify_graphs()

    def _init_post_verify_graphs(self) -> None:
        # A key is captured at its first rounds, which attention-DP ranks do not reach
        # together, and a capture may end in a collective over the TP group.
        if not _is_cuda or self.topk != 1 or get_parallel().attn_dp_enabled:
            logger.warning(
                "The EAGLE post-verify graphs are disabled: they need CUDA, a chain "
                "draft (topk 1) and no DP attention"
            )
            return
        # one stream of forced acceptance lengths, from which the post-verify
        # graphs and the eager verify both draw; the global CPU RNG otherwise
        self._simulated_acc_len_rng = simulated_acc_len_generator(
            self.target_worker.random_seed
        )
        self._post_verify_graphs = EaglePostVerifyGraphs(
            target_worker=self.target_worker,
            simulated_acc_len_rng=self._simulated_acc_len_rng,
            speculative_runtime_hooks=self._speculative_runtime_hooks,
        )

    def init_cuda_graphs(self):
        if self._draft_worker is not None:
            self._draft_worker.init_cuda_graphs()
        # Build adaptive runtime states after target and draft backends exist.
        if self.adaptive_controller is not None:
            self.adaptive_controller.register(
                SpecRuntimeState(
                    speculative_num_steps=self.speculative_num_steps,
                    speculative_num_draft_tokens=self.speculative_num_draft_tokens,
                    draft_attn_backend=self._draft_worker.draft_attn_backend,
                    cuda_graph_runner=self._draft_worker.cuda_graph_runner,
                    target_attn_backend=self._target_worker.model_runner.attn_backend,
                    target_graph_runner=self._target_worker.model_runner.decode_cuda_graph_runner,
                    draft_extend_attn_backend=self._draft_worker.draft_extend_attn_backend,
                    cuda_graph_runner_for_draft_extend=self._draft_worker.cuda_graph_runner_for_draft_extend,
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
            self._draft_worker.cuda_graph_runners()
            if self._draft_worker is not None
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
                    self.draft_worker.draft_runner
                )
                batch.spec_info = EagleDraftInput.create_idle_input(
                    device=self.device,
                    hidden_size=hidden_size,
                    dtype=hidden_dtype,
                    topk=self.topk,
                    capture_hidden_mode=capture_mode,
                    vocab_size=self.draft_worker.draft_probs_vocab_size,
                )
            if batch.spec_info is not None and batch.spec_info.is_verify_input():
                # PP+spec: the scheduler pre-built this round's verify input
                # from relayed per-req chains — it must match what earlier
                # stages already ran, so do not re-draft here.
                verify_input = batch.spec_info
            elif self.speculative_num_steps == 0:
                # Drafting disabled (high batch size). _draft_extend below still
                # runs, keeping draft KV warm for when the batch shrinks.
                verify_input = self._build_trivial_verify_input(batch)
            else:
                with (
                    draft_tp_context(self.draft_worker.parallel_layout),
                    draft_model_scope(),
                    spec_stage_span("draft"),
                ):
                    verify_input: EagleVerifyInput = self.draft_worker.draft(batch)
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
                    draft_tp_context(self.draft_worker.parallel_layout),
                    draft_model_scope(),
                    spec_stage_span("draft_extend"),
                ):
                    self.draft_worker._draft_extend_for_decode(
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
                # PP tail-draft: draft the NEXT round's chain now — earlier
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
                    draft_tp_context(self.draft_worker.parallel_layout),
                    draft_model_scope(),
                    spec_stage_span("draft"),
                ):
                    next_verify_input, parent_list, top_scores_index = (
                        self.draft_worker.draft(batch, with_topology=True)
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
        # Target prefill
        target_capture_mode = (
            CaptureHiddenMode.NULL
            if self.speculative_algorithm.is_standalone()
            else CaptureHiddenMode.FULL
        )
        batch_output = self.target_worker.forward_batch_generation(
            batch,
            pp_proxy_tensors=pp_proxy_tensors,
            capture_hidden_mode=target_capture_mode,
            return_iteration_ids=self._draft_worker is not None,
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
        if self._draft_worker is None:
            return batch_output

        if coordination_plan is not None:
            coordination_plan.apply(
                batch,
                "draft_extend",
                get_parallel().attn_dp_rank,
                local_only=(
                    len(batch.global_num_tokens) == 1
                    or self.draft_worker.parallel_layout.local_dp
                ),
            )

        # Draft prefill
        with (
            draft_tp_context(self.draft_worker.parallel_layout),
            draft_model_scope(),
            spec_stage_span("draft_extend"),
        ):
            batch_output.next_draft_input = self.draft_worker._draft_extend_for_prefill(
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
        ) or self.draft_worker.parallel_layout.local_dp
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
                self.draft_worker.draft_runner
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
            draft_tp_context(self.draft_worker.parallel_layout),
            draft_model_scope(),
            spec_stage_span("draft"),
        ):
            verify_input = self.draft_worker.draft(draft_batch)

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
            draft_tp_context(self.draft_worker.parallel_layout),
            draft_model_scope(),
            spec_stage_span("draft_extend"),
        ):
            self.draft_worker._draft_extend_for_decode(batch, result)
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

        attn_backend = self._target_worker.model_runner.attn_backend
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
                    bs * self._target_worker.model_runner.req_to_token_pool.row_width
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
            self.draft_worker.draft_runner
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
                draft_tp_context(self._draft_worker.parallel_layout),
                draft_model_scope(),
            ):
                self._draft_worker.init_attention_backend()
                self._draft_worker._capture_cuda_graphs()

            # Build target attention backend and CUDA graph runner
            target_model_runner = self._target_worker.model_runner
            backup_init = target_model_runner.init_new_workspace
            try:
                target_attn_backend = target_model_runner._get_attention_backend(
                    init_new_workspace=True
                )
            finally:
                target_model_runner.init_new_workspace = backup_init

            target_graph_runner = None
            TargetGraphRunnerCls = None
            if not check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED):
                # Same runner class as the startup target verify graph on OOT.
                TargetGraphRunnerCls = _select_spec_graph_runner_cls(
                    builtin_runner_cls=lambda: DecodeCudaGraphRunner,
                    oot_runner_cls=current_platform.get_graph_runner_cls,
                )
            if TargetGraphRunnerCls is not None:
                with measure_graph_capture(
                    "target_verify", self.device, self.gpu_id
                ) as capture:
                    target_graph_runner = TargetGraphRunnerCls(
                        target_model_runner,
                        attn_backend=target_attn_backend,
                        speculative_num_steps=speculative_num_steps,
                        speculative_num_draft_tokens=speculative_num_draft_tokens,
                    )
                target_graph_runner.capture_usage = capture.usage

            state = SpecRuntimeState(
                speculative_num_steps=speculative_num_steps,
                speculative_num_draft_tokens=speculative_num_draft_tokens,
                draft_attn_backend=self._draft_worker.draft_attn_backend,
                cuda_graph_runner=self._draft_worker.cuda_graph_runner,
                target_attn_backend=target_attn_backend,
                target_graph_runner=target_graph_runner,
                draft_extend_attn_backend=self._draft_worker.draft_extend_attn_backend,
                cuda_graph_runner_for_draft_extend=self._draft_worker.cuda_graph_runner_for_draft_extend,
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

        # Top-level
        self.speculative_num_steps = state.speculative_num_steps
        self.speculative_num_draft_tokens = state.speculative_num_draft_tokens

        # Draft side
        dw = self._draft_worker
        dw.speculative_num_steps = state.speculative_num_steps
        dw.speculative_num_draft_tokens = state.speculative_num_draft_tokens
        dw.draft_attn_backend = state.draft_attn_backend
        dw.draft_runner.draft_attn_backend = state.draft_attn_backend
        dw.cuda_graph_runner = state.cuda_graph_runner
        dw.draft_extend_attn_backend = state.draft_extend_attn_backend
        # Keep the runner's attn_backend in step with the active draft-extend
        # backend (the draft-extend forward reads draft_runner.attn_backend);
        # mirrors init_attention_backend. When None, the runner keeps its
        # initialized backend (consistent across step configs).
        if state.draft_extend_attn_backend is not None:
            dw.draft_runner.attn_backend = state.draft_extend_attn_backend
        dw.cuda_graph_runner_for_draft_extend = state.cuda_graph_runner_for_draft_extend
        dw._rebuild_topk1_chain_buffers()

        # Target side
        self._target_worker.model_runner.attn_backend = state.target_attn_backend
        self._target_worker.model_runner.decode_cuda_graph_runner = (
            state.target_graph_runner
        )

        # Sync server_args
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
        dw = self._draft_worker
        backup = (
            self.speculative_num_steps,
            self.speculative_num_draft_tokens,
            dw.speculative_num_steps,
            dw.speculative_num_draft_tokens,
            dw.draft_attn_backend,
            dw.draft_extend_attn_backend,
            dw.draft_runner.draft_attn_backend,
            dw.draft_runner.attn_backend,
            dw.cuda_graph_runner,
            dw.cuda_graph_runner_for_draft_extend,
            get_spec().speculative_num_steps,
            get_spec().speculative_num_draft_tokens,
            get_exec().graph.cuda_graph_bs_decode,
            get_exec().graph.disable_cuda_graph,
        )

        self.speculative_num_steps = speculative_num_steps
        self.speculative_num_draft_tokens = speculative_num_draft_tokens
        dw.speculative_num_steps = speculative_num_steps
        dw.speculative_num_draft_tokens = speculative_num_draft_tokens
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
        dw._rebuild_topk1_chain_buffers()

        try:
            yield
        finally:
            (
                self.speculative_num_steps,
                self.speculative_num_draft_tokens,
                dw.speculative_num_steps,
                dw.speculative_num_draft_tokens,
                dw.draft_attn_backend,
                dw.draft_extend_attn_backend,
                dw.draft_runner.draft_attn_backend,
                dw.draft_runner.attn_backend,
                dw.cuda_graph_runner,
                dw.cuda_graph_runner_for_draft_extend,
            ) = backup[:10]
            get_context().override(
                "adaptive_spec.capture_restore",
                speculative_num_steps=backup[10],
                speculative_num_draft_tokens=backup[11],
                cuda_graph_bs_decode=backup[12],
                disable_cuda_graph=backup[13],
            )
            dw._rebuild_topk1_chain_buffers()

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
