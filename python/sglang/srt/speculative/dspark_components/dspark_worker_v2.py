from __future__ import annotations

import copy
import logging
import weakref
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional, Protocol, runtime_checkable

import torch

from sglang.kernels.ops.speculative.dspark.blockwise_rejection import (
    make_rejection_noise,
)
from sglang.srt.configs.draft_parallel import DraftParallelSpec, DraftTPExecution
from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.configs.model_execution import draft_model_scope
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.dspark_runtime_binding import bind_dspark_runtime
from sglang.srt.layers.attention.dsv4.unified_kv_gate import (
    is_unified_kv_triton,
)
from sglang.srt.layers.dp_attention import get_dp_tp_group
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.lora.layers import unwrap_lora_layer
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.hicache_draft_plan import HiCacheDraftPlan
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_batch_info import (
    PPProxyTensors,
    compute_position,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_loader.weight_utils import get_pp_stage_load_group
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_memory,
    get_forward,
    get_parallel,
    get_platform,
    get_schedule,
    get_spec,
    mamba_track_grid,
)
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.verify_accept import BlockAccept
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dflash_draft_ring import (
    DFlashDraftKVRing,
    build_draft_kv_ring,
    draft_kv_ring_overhead_bytes,
)
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_utils import dspark_split_accept_group
from sglang.srt.speculative.dp_spec_prefill_coordination import (
    DPSpecPrefillCoordinationPlan,
)
from sglang.srt.speculative.draft_parallel import (
    model_draft_parallel_spec,
    resolve_draft_parallel_layout,
)
from sglang.srt.speculative.draft_worker_common import (
    alloc_draft_runner_memory_pool,
    build_block_pos_offsets,
    build_draft_model_runner,
    make_draft_block_spec_info,
    make_draft_sampler_capture_hook,
)
from sglang.srt.speculative.dspark_components.dspark_block_accept_estimator import (
    block_accept_estimate_enabled,
)
from sglang.srt.speculative.dspark_components.dspark_config import (
    DSV4_DRAFT_ATTENTION_BACKEND,
    draft_uses_compressed_kv_attention,
    resolve_runtime_config,
)
from sglang.srt.speculative.dspark_components.dspark_draft import (
    DraftBlockProposer,
    DraftBlockResult,
    DraftProposal,
    make_next_draft_input,
)
from sglang.srt.speculative.dspark_components.dspark_draft_ring_hip import (
    maybe_build_dspark_draft_kv_ring,
)
from sglang.srt.speculative.dspark_components.dspark_draft_sampler import (
    maybe_build_draft_sampler,
)
from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
    TargetHiddenKvInjector,
)
from sglang.srt.speculative.dspark_components.dspark_observability import (
    DsparkStepObservers,
    InfoSegment,
)
from sglang.srt.speculative.dspark_components.dspark_planner import (
    DSparkVerifyPlanner,
    VerifyWindow,
    alloc_verify_window,
    dp_global_verify_tier_num_tokens,
    idle_ragged_layout,
)
from sglang.srt.speculative.dspark_components.dspark_pp import (
    PPDSparkCandidate,
    PPDSparkIdentity,
    draft_owner,
    owned_token_rows,
    validate_identities,
)
from sglang.srt.speculative.dspark_components.dspark_verify import (
    CommitInjectCtx,
    DsparkVerifyEpilogue,
    ShardVerify,
    TargetVerifyExecutor,
    _shard_row_align,
    draft_folds_static_commit,
    target_model_type,
)
from sglang.srt.speculative.dspark_components.dspark_vp_shard import (
    DsparkVpShard,
    resolve_verify_shards,
)
from sglang.srt.speculative.online_acceptance_estimator import (
    OnlineAcceptanceEstimator,
)
from sglang.srt.speculative.ragged_verify import (
    RaggedVerifyLayout,
    RaggedVerifyMode,
    read_ragged_verify_mode,
)
from sglang.srt.speculative.spec_sampling_mask import (
    SpeculativeSamplingMaskCapture,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.srt.speculative.spec_utils import (
    draft_pp_context,
    draft_tp_context,
    prepare_mamba_track_for_verify,
)
from sglang.srt.utils import (
    is_cuda,
    is_cuda_alike,
    is_gfx942_supported,
    is_hip,
    is_npu,
)
from sglang.srt.utils.device import async_h2d, empty_device_cache, is_pin_memory_available
from sglang.srt.utils.log_utils import log_info_on_rank0

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

_is_npu = is_npu()


@runtime_checkable
class _SupportsDSparkTargetHiddenProjection(Protocol):
    def set_dspark_target_hidden_projector(
        self,
        projector: Callable[[torch.Tensor], torch.Tensor],
        *,
        num_context_features: int,
    ) -> bool: ...

    def should_project_dspark_target_hidden(
        self,
        *,
        forward_mode: ForwardMode,
        capture_hidden_mode: CaptureHiddenMode,
    ) -> bool: ...


def _configure_target_hidden_projection(
    *, target_model, draft_model, is_deepseek_v4_draft: bool
) -> bool:
    """Install the optional token-major projection before the target SP gather."""
    if is_deepseek_v4_draft:
        return False
    if not draft_model.supports_pre_gather_target_hidden_projection:
        return False
    if not isinstance(target_model, _SupportsDSparkTargetHiddenProjection):
        return False
    return bool(
        target_model.set_dspark_target_hidden_projector(
            draft_model.project_target_hidden,
            num_context_features=int(draft_model.num_context_features),
        )
    )


def _draft_requires_dp_sync(draft_spec: DraftParallelSpec) -> bool:
    return (
        get_parallel().attn_dp_enabled
        and draft_spec.tp_execution is DraftTPExecution.TARGET_LAYOUT
    )


@dataclass(frozen=True)
class PPDSparkCommitState:
    rids: tuple[str, ...]
    cache_loc: torch.Tensor
    cache_loc_2d: Optional[torch.Tensor]
    positions: torch.Tensor
    state_slot: Optional[torch.Tensor]
    final_pos: Optional[torch.Tensor] = None
    identities: tuple[PPDSparkIdentity, ...] = ()
    token_counts: tuple[int, ...] = ()


def _validate_dp_deepep_draft(draft_spec: DraftParallelSpec) -> None:
    if (
        get_parallel().attn_dp_enabled
        and not _is_npu
        and not get_platform().is_sail
        and get_moe_a2a_backend().is_deepep()
        and not draft_spec.dp_deepep
    ):
        raise ValueError(
            "DSpark + dp attention with DeepEP requires a draft model that "
            "declares DeepEP support; use --moe-a2a-backend none, megamoe, or "
            "mori for this draft."
        )


def _can_allocate(device: str, num_bytes: int) -> bool:
    try:
        probe = torch.zeros(num_bytes, dtype=torch.uint8, device=device)
    except torch.OutOfMemoryError:
        return False
    del probe
    # The graph pool cannot take blocks the default pool keeps cached.
    empty_device_cache()
    return True


def _target_graph_pool_scope(
    *,
    device: str,
    capture_decode_cuda_graph: bool,
    verify_mode: str,
    draft_model_runner: ModelRunner,
    target_model_runner: ModelRunner,
):
    if (
        device == "npu"
        and capture_decode_cuda_graph
        and envs.SGLANG_NPU_SHARE_DSPARK_GRAPH_POOL.get()
        and verify_mode == "static"
        # Mid-fold writes into the already captured target's input buffer.
        and not envs.SGLANG_OPT_DSV41_DSPARK_MID_FOLD.get()
    ):
        return get_forward().scoped(
            npu_dspark_graph_pair=(draft_model_runner, target_model_runner)
        )
    return None


class DSparkWorkerV2(BaseSpecWorker):
    """Non-last PP stages run only the target; draft state belongs to the last stage."""

    _rejection_noise = None
    _sim_step_raw = None
    _sim_seed_buf = None
    _prepare_inputs_once = False
    num_folded_verify_ids_steps = 0
    num_relayed_in_graph_steps = 0
    _runtime = None

    def draft_model_runners(self) -> tuple[ModelRunner, ...]:
        return (self.draft_model_runner,) if self._hosts_draft else ()

    def token_indexed_draft_runners(self) -> tuple[ModelRunner, ...]:
        if not self._hosts_draft or get_spec().speculative_dflash_draft_kv_ring:
            return ()
        return (self.draft_model_runner,)

    def fixed_kv_overhead_bytes(self, req_to_token_rows: int) -> int:
        return draft_kv_ring_overhead_bytes(
            self.draft_model_runner if self._hosts_draft else None,
            draft_parallel_layout=self.draft_parallel_layout,
            req_to_token_rows=req_to_token_rows,
        )

    def refresh_weight_copies(self) -> None:
        if not self._hosts_draft:
            return

        from sglang.srt.models.dspark import _refresh_mxfp8_weight_cache
        from sglang.srt.models.dspark_mla import MLADSparkModel

        if isinstance(self.draft_model, MLADSparkModel):
            head = self.draft_model.lm_head
            if head is not None:
                _refresh_mxfp8_weight_cache(weight=head.weight, owner=head)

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
        self.device = target_worker.device
        self.draft_kv_ring: Optional[DFlashDraftKVRing] = None
        self.enable_dp_spec_prefill_coordination = (
            envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get()
        )
        self._draft_is_moe = draft_uses_compressed_kv_attention()
        parallel = get_parallel()
        self.ps = parallel
        self._draft_dp_context_enabled = (
            parallel.attn_dp_enabled and not self._draft_is_moe
        )
        disaggregation_mode = get_disagg().disaggregation_mode
        self._is_pd_prefill = disaggregation_mode == "prefill"
        self._replicated_pp_draft = (
            get_spec().speculative_dspark_pp_replicated_draft and parallel.pp_size > 1
        )
        self._hosts_draft = self._replicated_pp_draft or parallel.pp_group.is_last_rank
        self._pp_draft_dp_enabled = (
            self._replicated_pp_draft and parallel.attn_dp_enabled
        )
        self._replicated_pp_decode = (
            self._replicated_pp_draft and disaggregation_mode == "decode"
        )
        self._replicate_pp_prefill_context = (
            self._replicated_pp_draft
            and self._is_pd_prefill
            and not get_memory().disable_radix_cache
        )
        self._pp_candidates = weakref.WeakKeyDictionary()
        if parallel.pp_size > 1 and "LingV3ForCausalLMDSparkMLA" in (
            self.model_runner.spec_aux_config.draft_model_config.hf_config.architectures
        ):
            raise ValueError(
                "Native Ling DSpark requires --pp-size 1; "
                "target hidden-state captures are not relayed across pipeline stages."
            )
        if not self._hosts_draft:
            self._publish_draft_weight_update_restriction()
            return

        draft_spec = model_draft_parallel_spec(
            target_worker.model_runner.spec_aux_config.draft_model_config,
            spec_algorithm=target_worker.model_runner.spec_algorithm,
            dspark_is_moe=self._draft_is_moe,
        )
        _validate_dp_deepep_draft(draft_spec)
        self._draft_requires_dp_sync = _draft_requires_dp_sync(draft_spec)
        self.draft_parallel_layout = resolve_draft_parallel_layout(draft_spec)
        self._decode_graph_allowed = (
            get_exec().graph.cuda_graph_config.decode.backend != Backend.DISABLED
            and not self._is_pd_prefill
        )
        if (
            get_parallel().attn_dp_enabled
            and not _is_npu
            and self._draft_is_moe
            and get_parallel().attn_tp_size > 1
        ):
            raise ValueError(
                "DSpark + dp attention with a DeepSeek-V4 (MoE) draft requires "
                "attn_tp == 1 (set --dp-size == --tp). attn_tp > 1 corrupts the "
                "MoE-under-DP all-reduce."
            )

        quarot_scope = nullcontext()
        quarot_config = None
        apply_quarot_to_draft = envs.SGLANG_NPU_GLM_DSPARK_APPLY_QUAROT_TO_DRAFT.get()
        if apply_quarot_to_draft and not _is_npu:
            logger.warning_once(
                "SGLANG_NPU_GLM_DSPARK_APPLY_QUAROT_TO_DRAFT=true was not "
                "applied because this is not an NPU runtime."
            )
        elif apply_quarot_to_draft and self._draft_is_moe:
            logger.warning_once(
                "SGLANG_NPU_GLM_DSPARK_APPLY_QUAROT_TO_DRAFT=true was not "
                "applied because the QuaRot adapter supports dense drafts only."
            )
        elif apply_quarot_to_draft:
            from sglang.srt.hardware_backend.npu.dspark_quarot import (
                build_glm_dspark_quarot_config,
                glm_dspark_quarot_scope,
                validate_glm_dspark_quarot_draft_loader,
            )

            quarot_config = build_glm_dspark_quarot_config(
                device=self.device,
                enabled=apply_quarot_to_draft,
                target_model_config=target_worker.model_runner.model_config,
                target_model=target_worker.model_runner.model,
            )
            if quarot_config is None:
                logger.warning_once(
                    "SGLANG_NPU_GLM_DSPARK_APPLY_QUAROT_TO_DRAFT=true was not "
                    "applied because the target is not a supported GLM DSA "
                    "ModelSlim model."
                )
            else:
                validate_glm_dspark_quarot_draft_loader(
                    load_format=(
                        server_args.speculative_draft_load_format
                        or server_args.load_format
                    ),
                    weight_cache_mode=server_args.weight_cache_mode,
                )
            quarot_scope = glm_dspark_quarot_scope(quarot_config)

        # Inside the draft scope the context answers the draft's narrowed rank.
        self._target_tp_rank = get_parallel().tp_rank
        load_group = get_pp_stage_load_group()
        with draft_pp_context(), self._draft_context(), quarot_scope:
            self.draft_model_runner = build_draft_model_runner(
                server_args=server_args,
                gpu_id=gpu_id,
                nccl_port=nccl_port,
                target_model_config=target_worker.model_runner.model_config,
                algo_label="DSPARK",
                attention_backend_override=(
                    DSV4_DRAFT_ATTENTION_BACKEND if self._draft_is_moe else None
                ),
                load_group=load_group,
            )
        self.draft_model = self.draft_model_runner.model
        self._draft_sampler = None
        self._draft_sampler_buffers = None

        if _is_npu:
            from sglang.srt.hardware_backend.npu.dspark_quarot import (
                log_glm_dspark_quarot_runtime_status,
            )

            log_glm_dspark_quarot_runtime_status(
                requested=apply_quarot_to_draft,
                draft_model=self.draft_model,
            )

        # The mask token is input-only (it is embedded, never sampled), so its
        # bound is the embedding-table row count: the PADDED vocab when the
        # target pads its embedding (e.g. Inkling true vocab 200058, padded
        # 201024, mask 200064), else the plain vocab size.
        target_model_config = self.target_worker.model_runner.model_config
        target_embed_rows = (
            getattr(target_model_config.hf_text_config, "padded_vocab_size", None)
            or target_model_config.vocab_size
        )
        # muP targets declare logits_mup_width_multiplier; the draft was
        # trained against the folded head, so compute_base_logits divides.
        self.draft_model.logits_mup_width_multiplier = getattr(
            target_model_config.hf_text_config, "logits_mup_width_multiplier", None
        )
        runtime_config = resolve_runtime_config(
            draft_hf_config=self.draft_model_runner.model_config.hf_config,
            speculative_num_draft_tokens=get_spec().speculative_num_draft_tokens,
            target_vocab_size=int(target_embed_rows),
        )
        self.gamma = runtime_config.gamma
        self.verify_num_draft_tokens = runtime_config.verify_num_draft_tokens
        self.sample_from_anchor = bool(self.draft_model.sample_from_anchor)
        self.query_token_num = self.gamma if self.sample_from_anchor else self.gamma + 1
        self.speculative_num_draft_tokens = self.verify_num_draft_tokens
        self._mask_token_id = runtime_config.mask_token_id

        parallel = get_parallel()
        self._tp_sync = SpecTpSync(get_dp_tp_group())
        self._split_accept_group = dspark_split_accept_group()
        self._draft_graph_group = (
            self.draft_parallel_layout.tp_group or parallel.tp_group
        )

        if get_parallel().tp_rank == 0:
            logger.info(
                "Initialized DSpark draft runner. attention_backend=%s, model=%s, "
                "gamma=%s, verify_num_draft_tokens=%s, query_token_num=%s, "
                "sample_from_anchor=%s, mask_token_id=%s, markov_head=%s",
                self.draft_model_runner.draft_attention_backend,
                self.draft_model.__class__.__name__,
                self.gamma,
                self.verify_num_draft_tokens,
                self.query_token_num,
                self.sample_from_anchor,
                self._mask_token_id,
                type(self.draft_model.markov_head).__name__,
            )

        self._block_pos_offsets = build_block_pos_offsets(
            length=self.verify_num_draft_tokens, device=self.device
        )
        # Verify-window positions, cache locs and the draft anchor column in one launch.
        self._prepare_inputs_once = (
            envs.SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE.get()
        )
        self.num_folded_verify_ids_steps = 0
        self.num_relayed_in_graph_steps = 0
        draft_window = getattr(self.draft_model, "draft_context_window_size", None)
        if (
            draft_window is not None
            and self.draft_model_runner.draft_attention_backend != "flashinfer"
        ):
            raise ValueError(
                "DSpark draft SWA requires FlashInfer MLA. "
                "Set --speculative-draft-attention-backend flashinfer."
            )
        self._draft_block_spec_info = make_draft_block_spec_info(
            draft_token_num=int(self.query_token_num),
            device=self.device,
            draft_context_window_size=draft_window,
        )

        if getattr(self.draft_model, "uses_own_vocab_modules", False):
            if get_parallel().tp_rank == 0:
                logger.info(
                    "DSpark draft uses its checkpoint-local embedding and LM head."
                )
        else:
            target_model = self.target_worker.model_runner.model
            lm_head = unwrap_lora_layer(getattr(target_model, "lm_head", None))
            if lm_head is None or not hasattr(lm_head, "weight"):
                raise RuntimeError(
                    "DSpark requires the target model to expose `lm_head` with `weight`."
                )
            with draft_model_scope():
                self.draft_model.attach_shared_modules(
                    embed_tokens=unwrap_lora_layer(
                        self._resolve_target_embed_tokens(target_model)
                    ),
                    lm_head=lm_head,
                )
        self._target_hidden_projection_enabled = False

        self._acceptance_estimator = self._build_acceptance_estimator()
        self._verify_planner = DSparkVerifyPlanner(
            draft_model=self.draft_model,
            gamma=self.gamma,
            model_runner=self.model_runner,
            device=self.device,
            tp_rank=get_parallel().tp_rank,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            tp_sync=self._tp_sync,
            online_confidence=self._acceptance_estimator is not None,
        )
        self._compact_attention_dp = False
        # NPU validates once the target backend can declare its capability.
        if (
            not _is_npu
            and get_parallel().attn_dp_enabled
            and not self._draft_is_moe
            and self._verify_planner.is_compact_mode
            and self._decode_graph_allowed
        ):
            raise ValueError(
                "DSpark dense-draft compact verify under attention DP does not "
                "yet support cuda graph (idle DP groups cannot join the token-keyed "
                "compact graph). Re-run with --disable-decode-cuda-graph --disable-prefill-cuda-graph (eager is lossless), "
                "or use SGLANG_RAGGED_VERIFY_MODE=static. The dsv4 (MoE) draft supports "
                "cuda graph under DP."
            )
        self._kv_injector = TargetHiddenKvInjector(
            draft_model=self.draft_model,
            draft_model_runner=self.draft_model_runner,
            model_runner=self.model_runner,
            device=self.device,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            block_pos_offsets=self._block_pos_offsets,
        )
        self._simulate_acc_len = float(envs.SGLANG_SIMULATE_ACC_LEN.get())
        # The step's simulated correct-draft count and bonus seed packed contiguously
        # so a single async H2D copy updates both.
        if self._simulate_acc_len > 0:
            self._sim_step_raw: Optional[torch.Tensor] = torch.zeros(
                (4,), dtype=torch.int32, device=self.device
            )
            self._simulated_num_correct_drafts: Optional[torch.Tensor] = (
                self._sim_step_raw[:2].view(torch.int64)
            )
            self._sim_seed_buf: Optional[torch.Tensor] = self._sim_step_raw[2:3]
        else:
            self._sim_step_raw = None
            self._simulated_num_correct_drafts = None
            self._sim_seed_buf = None
        self._greedy_draft = envs.SGLANG_DSPARK_USE_GREEDY_DRAFT.get()
        markov_head = self.draft_model.markov_head
        self._vp_shard = DsparkVpShard.for_head(self.draft_model.lm_head)
        self._vp_spans_dp = self._vp_shard is not None and self._vp_shard.spans_replicas
        if self._vp_spans_dp:
            self._vp_shard.check_draft_config(
                is_moe=self._draft_is_moe,
                graphs_allowed=self._decode_graph_allowed,
                estimator=self._acceptance_estimator,
                markov_head=markov_head,
                prefill_coordination=self.enable_dp_spec_prefill_coordination,
            )
        self._sharded_accept = (
            (is_hip() or self._vp_shard is not None)
            and not self._greedy_draft
            and self._acceptance_estimator is None
            and markov_head is not None
            and markov_head.vocab_shard is not None
        )
        if self._sharded_accept and self._vp_shard is not None:
            self._sharded_accept = self._vp_shard.enable_verify(
                self.model_runner.model, compact=self._verify_planner.is_compact_mode
            )
        if self._sharded_accept and self._target_tp_rank == 0:
            logger.info("DSpark sampling accept runs on the vocab shards.")
        if self._acceptance_estimator is not None and self._greedy_draft:
            raise ValueError(
                "The online acceptance estimator scores the draft step logits, which "
                "SGLANG_DSPARK_USE_GREEDY_DRAFT does not keep. Unset it, or use a "
                "draft checkpoint with a confidence head."
            )
        self._proposer = DraftBlockProposer(
            draft_model=self.draft_model,
            draft_model_runner=self.draft_model_runner,
            gamma=self.gamma,
            mask_token_id=self._mask_token_id,
            draft_block_spec_info=self._draft_block_spec_info,
            tp_sync=self._tp_sync,
            random_seed=target_worker.random_seed,
            greedy_draft=self._greedy_draft,
            sharded_accept=self._sharded_accept,
            dp_moe_sync=self._draft_requires_dp_sync,
            force_draft_embedding=self._replicated_pp_draft,
            acceptance_estimator=self._acceptance_estimator,
        )
        self._verify_epilogue = None
        # Counter-based draws from the server seed: every TP rank draws the same coins,
        # so no accept broadcast is needed.
        self._rejection_noise = (
            make_rejection_noise(self.target_worker.random_seed, self.device)
            if is_cuda() and envs.SGLANG_OPT_DSV41_BLOCKWISE_REJECTION.get()
            else None
        )
        target_is_dsv41 = target_model_type(self.target_worker) == "deepseek_v41"
        self._target_is_ergo = target_model_type(self.target_worker) == "ergo"
        static_pp1 = (
            self._verify_planner.mode_value == "static" and parallel.pp_size == 1
        )
        # Static verify can accept from target input_ids without a folded proposal.
        self._standalone_static_accept = static_pp1 and _is_npu
        static_allowed = self._standalone_static_accept or (
            static_pp1 and not parallel.attn_dp_enabled
        )
        dsv41_static = static_allowed and target_is_dsv41 and self._draft_is_moe
        from sglang.srt.models.dspark_mla import MLADSparkModel

        self._enable_ring_static_epilogue = (
            static_allowed
            and not dsv41_static
            and is_cuda()
            and get_spec().speculative_dflash_draft_kv_ring
            and isinstance(self.draft_model, MLADSparkModel)
        )
        if self._enable_ring_static_epilogue:
            self._prepare_inputs_once = True
            if self._rejection_noise is None:
                self._rejection_noise = make_rejection_noise(
                    self.target_worker.random_seed, self.device
                )
        # The KV pools do not exist yet; alloc_memory_pool checks that the draft
        # really folds once they do.
        self._static_epilogue_needs_draft_fold = (
            static_allowed
            and not dsv41_static
            and not self._enable_ring_static_epilogue
            and getattr(self.draft_model, "folds_static_verify_commit", False)
        )
        static_epilogue_supported = (
            self._standalone_static_accept
            or dsv41_static
            or self._static_epilogue_needs_draft_fold
            or self._enable_ring_static_epilogue
        )
        # ROCm (V4.1 target only): inside a HIP graph the accept-site TP broadcasts
        # need the group's pynccl communicator
        if (
            (self._verify_planner.is_compact_mode or static_epilogue_supported)
            and self._decode_graph_allowed
            and self._vp_shard is None
            and (is_cuda() or _is_npu or (is_cuda_alike() and target_is_dsv41))
        ):
            max_bs = max(get_exec().graph.cuda_graph_config.decode.bs)
            self._verify_epilogue = DsparkVerifyEpilogue(
                max_bs=max_bs,
                verify_num_draft_tokens=self.verify_num_draft_tokens,
                device=self.device,
                tp_sync=self._tp_sync,
                simulated_num_correct_drafts=self._simulated_num_correct_drafts,
                sim_seed_buf=self._sim_seed_buf,
                simulate_fold=envs.SGLANG_DSPARK_SIMULATE_FOLD.get(),
                post_fold=(
                    static_epilogue_supported
                    and (
                        envs.SGLANG_OPT_DSV41_DSPARK_POST_FOLD.get()
                        or self._enable_ring_static_epilogue
                    )
                ),
                commit_ctx=CommitInjectCtx(
                    draft_model=self.draft_model,
                    block_pos_offsets=self._block_pos_offsets,
                    resolve_pool=lambda: self.draft_model_runner.token_to_kv_pool,
                    resolve_req_to_token=lambda: (
                        self.model_runner.req_to_token_pool.req_to_token
                    ),
                    kv_injector=self._kv_injector,
                    resolve_engram_hasher=(
                        (
                            lambda: (
                                self.model_runner.ngram_embedding_manager.engram_hasher
                            )
                        )
                        if envs.SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH.get()
                        else None
                    ),
                ),
            )

        self._simulate_acc_greedy = (
            self._simulate_acc_len > 0 and envs.SGLANG_SIMULATE_ACC_GREEDY.get()
        )
        if (
            self._simulate_acc_len > 0
            and self._simulate_acc_len != 1.0
            and not self._verify_planner.is_verify_all
        ):
            raise ValueError(
                "SGLANG_SIMULATE_ACC_LEN>1.0 with DSpark requires a verify-all "
                "schedule (SGLANG_RAGGED_VERIFY_MODE=static, or =compact with the "
                "uninitialized/flat SPS table): a constant simulated correct_len>0 "
                "can exceed a trimmed request's verify budget (cap-accept, or "
                "compact with a profiled SPS table) and break the cutoff/cap "
                "accounting. SGLANG_SIMULATE_ACC_LEN=1.0 yields correct_len=0 "
                "(commit is the bonus token only), which stays within every verify "
                "budget and is safe in any mode. Got mode="
                f"{self._verify_planner.mode_value!r}, simulate_acc_len="
                f"{self._simulate_acc_len}."
            )

        self._verify_executor = self._build_verify_executor(
            target_worker=self.target_worker,
            gamma=self.gamma,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            model_runner=self.model_runner,
            kv_injector=self._kv_injector,
            tp_sync=self._tp_sync,
            verify_epilogue=self._verify_epilogue,
            simulate_acc_len=self._simulate_acc_len,
            simulated_num_correct_drafts=self._simulated_num_correct_drafts,
            sim_step_raw=self._sim_step_raw,
            block_verification=get_spec().speculative_use_block_verification,
            rejection_noise=self._rejection_noise,
            split_accept_group=self._split_accept_group,
            # Before the target's graph capture, which follows this worker's init.
            shard_verify=self._build_shard_verify(),
        )

        self._need_mamba_verify_commit = False

        self._observers = DsparkStepObservers(
            planner=self._verify_planner,
            gamma=self.gamma,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            tp_rank=get_parallel().tp_rank,
            device=self.device,
            simulate_acc_len=self._simulate_acc_len,
        )

        if self._is_pd_prefill and not self._draft_is_moe:
            with draft_model_scope():
                self.draft_model.prune_to_ctx_kv_injection()
        self._publish_draft_weight_update_restriction()
        self._bind_runtime()

    def _publish_draft_weight_update_restriction(self):
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _unsupported_derived_weight_cache_error,
        )

        pp = get_parallel().pp_group
        if pp.world_size == 1:
            return
        error = (
            _unsupported_derived_weight_cache_error(self.draft_model)
            if self._hosts_draft
            else None
        )
        error = pp.broadcast_object(error, src=pp.world_size - 1)
        self.draft_weight_update_error = error
        if error is not None:
            self.model_runner.model._derived_weight_cache_error = error

    def _bind_runtime(self) -> None:
        """Before either graph captures: a megakernel runtime's graph runners replace
        SGLang's, and its target runner records its own epilogue."""
        self._runtime = bind_dspark_runtime(self, self.model_runner.model)
        if self._runtime is not None:
            self.model_runner.decode_graph_runner_cls = (
                self._runtime.target_graph_runner
            )
            self.draft_model_runner.decode_graph_runner_cls = (
                self._runtime.draft_graph_runner
            )
        if (
            self._verify_epilogue is not None
            and self.model_runner.decode_graph_runner_cls is None
        ):
            self.model_runner.capture_tail_hooks.append(
                self._verify_epilogue.capture_hook
            )

    def _build_verify_executor(self, **kwargs):
        return TargetVerifyExecutor(**kwargs)

    @property
    def _simulated_acc_len_rng(self) -> Optional[torch.Generator]:
        return self._verify_executor._simulated_acc_len_rng

    def _on_prefill_target_hidden(self, batch, target_hidden):
        pass

    def _build_acceptance_estimator(self) -> Optional[OnlineAcceptanceEstimator]:
        if (
            read_ragged_verify_mode() is RaggedVerifyMode.STATIC
            or self.draft_model.confidence_head is not None
        ):
            return None
        log_info_on_rank0(
            logger,
            "DSpark ragged-verify confidences come from the online acceptance "
            f"estimator (gamma={self.gamma}, refit every "
            f"{OnlineAcceptanceEstimator.REFIT_INTERVAL} steps).",
        )
        return OnlineAcceptanceEstimator(
            num_positions=self.gamma,
            device=self.device,
            log_rank=get_parallel().tp_rank == 0,
        )

    def _observe_acceptance(
        self,
        *,
        features: torch.Tensor,
        accept: BlockAccept,
        layout: Optional[RaggedVerifyLayout],
    ) -> None:
        bs = features.shape[0]
        num_graded_drafts = (
            torch.full_like(accept.num_correct_drafts, self.gamma)
            if layout is None
            else torch.clamp(layout.verify_lens[:bs] - 1, max=self.gamma)
        )
        self._acceptance_estimator.observe(
            features=features,
            num_correct_drafts=accept.num_correct_drafts + accept.cap_trim_lens,
            num_graded_drafts=num_graded_drafts,
        )

    def _resolve_target_embed_tokens(self, target_model):
        if hasattr(target_model, "get_input_embeddings"):
            return target_model.get_input_embeddings()
        return target_model.model.get_input_embeddings()

    @property
    def carries_confidence(self) -> bool:
        if not self._hosts_draft:
            return False
        return self._verify_planner.carries_confidence

    @property
    def spec_v2_attn_backends(self) -> tuple:
        if not self._hosts_draft:
            return super().spec_v2_attn_backends
        return (
            self._target_worker.model_runner.attn_backend,
            self.draft_model_runner.attn_backend,
        )

    def __getattr__(self, name):
        if name == "_target_worker":
            raise AttributeError(name)
        return getattr(self.target_worker, name)

    def _draft_context(self):
        return draft_tp_context(self.draft_parallel_layout)

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        sampling_params_pool=None,
    ):
        if not self._hosts_draft:
            return
        alloc_draft_runner_memory_pool(
            self.draft_model_runner,
            memory_pool_config=memory_pool_config,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            sampling_params_pool=sampling_params_pool,
        )
        if is_hip():
            self.draft_kv_ring = maybe_build_dspark_draft_kv_ring(
                draft_hf_config=self.draft_model_runner.model_config.hf_config,
                draft_pool=self.draft_model_runner.token_to_kv_pool,
                req_to_token_rows=(
                    self.model_runner.req_to_token_pool.req_to_token.shape[0]
                ),
                device=self.device,
                log_rank_zero=self._target_tp_rank == 0,
            )
        elif get_spec().speculative_dflash_draft_kv_ring:
            self.draft_kv_ring = build_draft_kv_ring(
                pool=self.draft_model_runner.token_to_kv_pool,
                draft_hf_config=self.draft_model_runner.model_config.hf_config,
                req_to_token_rows=(
                    self.model_runner.req_to_token_pool.req_to_token.shape[0]
                ),
                block_size=self.verify_num_draft_tokens,
                device=self.device,
            )
        self._kv_injector.draft_kv_ring = self.draft_kv_ring
        if self._static_epilogue_needs_draft_fold and not draft_folds_static_commit(
            draft_model=self.draft_model, kv_injector=self._kv_injector
        ):
            raise ValueError(
                f"{type(self.draft_model).__name__} folds the static verify commit, "
                "but its FULL KV slots are not the target's unremapped slots"
            )

    def _build_hicache_draft_plan(self) -> HiCacheDraftPlan:
        # A ring holds no prefix: a cached prefix brings no draft KV back.
        if self.draft_kv_ring is not None:
            return HiCacheDraftPlan()
        return super()._build_hicache_draft_plan()

    def init_attention_backends(self):
        if not self._hosts_draft:
            return
        if self._verify_planner.is_compact_mode and get_parallel().attn_dp_enabled:
            self._compact_attention_dp = getattr(
                self.model_runner.attn_backend, "dspark_dsa_ragged_verify", False
            )
            if (
                not self._compact_attention_dp
                and not self._draft_is_moe
                and self._decode_graph_allowed
            ):
                raise ValueError(
                    "DSpark dense-draft compact verify under attention DP requires "
                    "a target attention backend with compact DP graph support. "
                    "Use SGLANG_RAGGED_VERIFY_MODE=static or disable decode graphs."
                )
        with draft_pp_context(), self._draft_context():
            self.draft_model_runner.init_attention_backends()
        if self.draft_kv_ring is not None:
            self.draft_model_runner.attn_backend.set_draft_kv_ring(self.draft_kv_ring)
        self._target_hidden_projection_enabled = _configure_target_hidden_projection(
            target_model=self.target_worker.model_runner.model,
            draft_model=self.draft_model,
            is_deepseek_v4_draft=self._draft_is_moe,
        )
        if self._target_hidden_projection_enabled and get_parallel().tp_rank == 0:
            logger.info(
                "DSpark prefill target-hidden projection runs before "
                "sequence-parallel gather."
            )
        self._need_mamba_verify_commit = mambaish_config(
            self.model_runner.model_config
        ) is not None and hasattr(
            self.model_runner.attn_backend,
            "update_mamba_state_after_mtp_verify",
        )

    def _fits_below_memory_gate(self, available_mem: float) -> bool:
        # gfx942: amdgpu_amdkfd_get_available_memory counts buffers rounded up to 2 MB,
        # so it reads low after thousands of graphs; a real 1 GB allocation decides.
        tried = is_gfx942_supported()
        if tried and self._tp_sync.group_all(
            SpecTpSyncSite.DSPARK_MEM,
            flag=_can_allocate(device=self.device, num_bytes=1 << 30),
            group=self._draft_graph_group,
        ):
            logger.info(
                "Capture DSpark draft cuda graph: %.2f GB GPU memory is reported "
                "available after target backend initialization, and 1 GB could "
                "be allocated.",
                available_mem,
            )
            return True
        logger.warning(
            "Disable DSpark draft cuda graph because only %.2f GB GPU "
            "memory is available after target backend initialization%s.",
            available_mem,
            ", and 1 GB could not be allocated on every rank" if tried else "",
        )
        return False

    def target_graph_pool_scope(self):
        if get_parallel().pp_size != 1:
            return None
        return _target_graph_pool_scope(
            device=self.device,
            capture_decode_cuda_graph=self._decode_graph_allowed,
            verify_mode=self._verify_planner.mode_value,
            draft_model_runner=self.draft_model_runner,
            target_model_runner=self.model_runner,
        )

    def init_cuda_graphs(self):
        if not self._hosts_draft:
            return
        # Pool allocation determines the per-rank running limit after worker construction.
        if self._vp_spans_dp:
            graph_limit = max(get_exec().graph.cuda_graph_config.decode.bs)
            running_limit = self.model_runner.max_running_requests
            if graph_limit < running_limit:
                raise ValueError(
                    f"Cross-replica LM-head VP needs a draft graph covering {running_limit} "
                    f"requests per rank, but the largest graph covers {graph_limit}."
                )
        capture_decode_cuda_graph = self._decode_graph_allowed
        available_mem = self._tp_sync.available_memory_gb(
            SpecTpSyncSite.DSPARK_MEM,
            self.device,
            self.gpu_id,
            group=self._draft_graph_group,
        )
        if is_cuda_alike() and capture_decode_cuda_graph and available_mem < 1.0:
            capture_decode_cuda_graph = self._fits_below_memory_gate(available_mem)
        with draft_pp_context(), self._draft_context():
            if capture_decode_cuda_graph:
                # Keep the draft model graph enabled when folded proposal is
                # disabled, but do not capture the proposal head as a tail
                # hook. The proposer will compute base logits and the Markov
                # block eagerly from the graph's hidden states instead. Apart
                # from being the intended precision fallback, skipping the
                # unused hook avoids paying for two proposal computations.
                if envs.SGLANG_DSPARK_FOLDED_PROPOSAL.get():
                    self._draft_sampler = self._maybe_build_draft_sampler()
                    if self._draft_sampler is not None:
                        self.draft_model_runner.capture_tail_hooks.append(
                            make_draft_sampler_capture_hook(self._draft_sampler)
                        )
                self._proposer.attach_draft_sampler(self._draft_sampler)
            if self._vp_spans_dp and (
                self._draft_sampler is None or self._draft_sampler.vp_size <= 1
            ):
                raise RuntimeError(
                    "DP-spanning LM-head VP with DSpark requires folded CUDA-graph "
                    "DsparkDraftSampler (ensure decode CUDA graph capture succeeds)."
                )
            self.draft_model_runner.init_cuda_graphs(
                capture_decode_cuda_graph=capture_decode_cuda_graph
            )

    def set_draft_sampler_buffers(self, buffers) -> None:
        self._draft_sampler_buffers = buffers

    def _maybe_build_draft_sampler(self):
        return maybe_build_draft_sampler(
            draft_model=self.draft_model,
            gamma=self.gamma,
            max_bs=max(get_exec().graph.cuda_graph_config.decode.bs),
            device=self.device,
            tp_rank=self._target_tp_rank,
            noise=self._proposer.noise,
            greedy_draft=self._greedy_draft,
            tp_sync=self._tp_sync,
            sampling_params_table=self.draft_model_runner.sampling_params_pool.table,
            sharded_accept=self._sharded_accept,
            out=(
                self._verify_epilogue.draft_tokens_buf
                if self._verify_epilogue is not None
                else None
            ),
            buffers=self._draft_sampler_buffers,
            acceptance_estimator=self._acceptance_estimator,
            base_logits_layout=self._proposer.base_logits_layout,
            fold_verify_ids=self._enable_ring_static_epilogue,
            verify_ids_out=self._target_verify_input_ids(),
        )

    def _target_verify_input_ids(self) -> Optional[torch.Tensor]:
        """The target verify graphs' input_ids slot as the mid fold's
        [max_bs, gamma + 1] verify ids, so the verify replay copies none; or None."""
        if not envs.SGLANG_OPT_DSV41_DSPARK_MID_FOLD.get():
            return None
        runner = self.target_worker.model_runner.decode_cuda_graph_runner
        max_bs = max(get_exec().graph.cuda_graph_config.decode.bs)
        width = self.gamma + 1
        input_ids = None if runner is None else runner.buffers.input_ids
        eligible = (
            input_ids is not None
            and runner.private_input_ids
            and runner.capture_forward_mode == ForwardMode.TARGET_VERIFY
            and not runner.ragged_verify_mode
            and runner.captured_req_width == width
            and self.verify_num_draft_tokens == width
            and input_ids.dtype == torch.int64
            and input_ids.is_contiguous()
            and input_ids.numel() >= max_bs * width
        )
        if self._target_tp_rank == 0:
            logger.info(
                "DSpark verify ids written in place into the verify graph inputs: %s.",
                (
                    "on"
                    if eligible
                    else "off (no private input_ids slot of the verify layout)"
                ),
            )
        if not eligible:
            return None
        return input_ids[: max_bs * width].view(max_bs, width)

    def clear_cache_pool(self):
        if not self._hosts_draft:
            return
        if self._runtime is not None:
            self._runtime.reset_cache()

    def set_dspark_forced_budget_frac(self, frac: Optional[float]) -> None:
        if not self._hosts_draft:
            return
        self._verify_planner.set_forced_budget_frac(frac)

    def clear_info_records(self) -> None:
        if not self._hosts_draft:
            return
        self._observers.clear_info_records()

    def extra_internal_state(self) -> dict[str, Any]:
        if not self._hosts_draft:
            return {}
        info_record = self._observers.dump_info_records()
        if info_record is None:
            return {}
        return {"dspark_info_record": info_record}

    def spec_metrics_log_suffix(self) -> Optional[str]:
        if not self._hosts_draft:
            return None
        return self._observers.block_accept_estimate_log_suffix()

    def note_request_finished(self, *, rid: str, natural_stop: bool) -> None:
        if not self._hosts_draft:
            return
        self._observers.note_request_finished(rid=rid, natural_stop=natural_stop)

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        *,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> GenerationBatchResult:
        if not self._hosts_draft:
            batch_output = self.target_worker.forward_batch_generation(
                batch,
                pp_proxy_tensors=pp_proxy_tensors,
                capture_hidden_mode=CaptureHiddenMode.FULL,
            )
            batch_output.new_seq_lens = batch.seq_lens
            if on_publish is not None:
                on_publish(batch_output.new_seq_lens)
            return batch_output

        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            if batch.is_extend_in_batch and self.enable_dp_spec_prefill_coordination:
                plan = DPSpecPrefillCoordinationPlan.for_dspark(
                    *batch.dp_spec_prefill_coordination_metadata,
                    draft_width=self._proposer.query_token_num,
                    verify_width=self.verify_num_draft_tokens,
                )
                if plan.dspark_prefill_mask is not None:
                    return self._forward_dp_spec_prefill_coordination(
                        batch, plan, on_publish, pp_proxy_tensors
                    )
            self._verify_planner.note_non_decode_step()
            self._observers.note_prefill_step()
            return self._forward_prefill(batch, on_publish, pp_proxy_tensors)

        if self._runtime is not None:
            # The bound runtime runs the whole round, or returns None for the stock one.
            result = self._runtime.decode_round(batch, on_publish=on_publish)
            if result is not None:
                return result
        return self._forward_decode(
            batch,
            on_publish,
            pp_proxy_tensors=pp_proxy_tensors,
        )

    def _forward_dp_spec_prefill_coordination(
        self, batch, plan, on_publish, pp_proxy_tensors
    ):
        """Pair local prefill with peer verification after the shared draft pass."""
        if not batch.forward_mode.is_extend():
            return self._forward_decode(
                batch,
                on_publish,
                pp_proxy_tensors=pp_proxy_tensors,
                coordination_plan=plan,
            )

        rank = get_parallel().attn_dp_rank
        target_local_only = len(batch.global_num_tokens) == 1
        plan.apply(
            batch,
            "draft",
            rank,
            local_only=target_local_only or self.draft_parallel_layout.local_dp,
        )
        with self._draft_context():
            self._proposer.run_idle_participation(batch)
        plan.apply(batch, "target", rank, local_only=target_local_only)
        self._verify_planner.note_non_decode_step()
        self._observers.note_prefill_step()
        return self._forward_prefill(batch, on_publish, pp_proxy_tensors)

    def _forward_prefill(
        self,
        batch: ScheduleBatch,
        on_publish,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> GenerationBatchResult:
        if batch.forward_mode.is_idle():
            return self._forward_idle_prefill(
                batch=batch,
                on_publish=on_publish,
                pp_proxy_tensors=pp_proxy_tensors,
                capture_hidden_mode=CaptureHiddenMode.FULL,
            )

        # Placing the draft KV reads scheduler-shared tables, which prefill
        # read-done releases once the target forward's own reads end.
        placement = self._kv_injector.place_prefill(batch)
        batch_output = self.target_worker.forward_batch_generation(
            batch,
            pp_proxy_tensors=pp_proxy_tensors,
            capture_hidden_mode=CaptureHiddenMode.FULL,
        )
        # BCG replay skips model-side Python, so re-evaluate the same pure predicate.
        target_hidden_is_projected = (
            self._target_hidden_projection_enabled
            and self.target_worker.model_runner.model.should_project_dspark_target_hidden(
                forward_mode=batch.forward_mode,
                capture_hidden_mode=CaptureHiddenMode.FULL,
            )
        )
        logits_output = batch_output.logits_output
        output_pp_proxy_tensors = batch_output.pp_hidden_states_proxy_tensors
        target_hidden = (
            logits_output.hidden_states
            if logits_output is not None
            else (
                output_pp_proxy_tensors.tensors.get("dspark_aux_hidden_states")
                if output_pp_proxy_tensors is not None
                else None
            )
        )
        next_token_ids = batch_output.next_token_ids
        if next_token_ids is not None:
            self._tp_sync.sync(SpecTpSyncSite.DSPARK_TARGET, next_token_ids)
        new_seq_lens = batch.seq_lens
        batch_output.new_seq_lens = new_seq_lens
        if on_publish is not None:
            on_publish(batch_output.new_seq_lens)

        if target_hidden is None and self.ps.pp_size <= 1:
            raise RuntimeError(
                "DSpark requires target aux hidden capture for prefill, but got None. "
                "Make sure the target model has DFlash layers-to-capture configured."
            )
        has_local_target_hidden = (
            target_hidden is not None and target_hidden.numel() > 0
        )
        if batch.extend_lens is None or batch.prefix_lens is None:
            raise RuntimeError(
                "DSpark expected extend_lens / prefix_lens in extend mode, got None."
            )
        if batch.out_cache_loc is None:
            raise RuntimeError("DSpark prefill expected out_cache_loc, but got None.")

        self._reset_prefill_swa_valid_from(batch, placement.positions.device)

        # Must inject before prefill returns: the scheduler may update radix
        # afterward, invalidating out_cache_loc.
        device = self.device
        pin_memory = is_pin_memory_available(device)
        ctx_lens = torch.tensor(
            batch.extend_lens, dtype=torch.int32, pin_memory=pin_memory
        ).to(device, non_blocking=True)
        draft_seq_lens = torch.tensor(
            batch.prefix_lens, dtype=torch.int32, pin_memory=pin_memory
        ).to(device, non_blocking=True)
        positions, _ = compute_position(
            self.model_runner.prefill_attention_backend_str,
            draft_seq_lens,
            ctx_lens,
            int(sum(batch.extend_lens)),
        )
        state_slot = final_pos = None
        if is_unified_kv_triton():
            repeats = ctx_lens.to(torch.int64)
            num_tokens = sum(batch.extend_lens)
            state_slot = torch.repeat_interleave(
                batch.req_pool_indices.to(device=device, dtype=torch.int64),
                repeats,
                output_size=num_tokens,
            )
            final_pos = torch.repeat_interleave(
                (draft_seq_lens + ctx_lens - 1).to(torch.int64),
                repeats,
                output_size=num_tokens,
            )
        cache_loc = batch.out_cache_loc
        token_counts = tuple(batch.extend_lens)
        token_indices = (
            logits_output.hidden_states_token_indices
            if logits_output is not None
            else None
        )
        if token_indices is not None:
            cache_loc = cache_loc[token_indices]
            positions = positions[token_indices]
            if state_slot is not None:
                state_slot = state_slot[token_indices]
                final_pos = final_pos[token_indices]
            boundaries = torch.tensor(
                batch.extend_lens, dtype=torch.int64, device=device
            ).cumsum(0)
            token_counts = tuple(
                torch.bincount(
                    torch.bucketize(token_indices, boundaries, right=True),
                    minlength=len(batch.extend_lens),
                ).tolist()
            )
        pp_commit_state = (
            PPDSparkCommitState(
                rids=tuple(req.rid for req in batch.reqs),
                cache_loc=cache_loc,
                cache_loc_2d=None,
                positions=positions,
                state_slot=state_slot,
                final_pos=final_pos,
                identities=tuple(PPDSparkIdentity.from_req(req) for req in batch.reqs),
                token_counts=token_counts,
            )
            if self._replicated_pp_draft
            else None
        )
        pp_projected_context = None
        incoming_ctx = (
            pp_proxy_tensors.tensors.get("dspark_ctx_acc")
            if pp_proxy_tensors is not None
            else None
        )
        local_ctx = None
        if self._draft_is_moe and has_local_target_hidden:
            local_ctx = self.draft_model.project_target_hidden_for_transfer(
                target_hidden
            )
        if output_pp_proxy_tensors is not None:
            output_pp_proxy_tensors.tensors.pop("dspark_aux_hidden_states", None)
        ctx_acc = None
        if incoming_ctx is not None and local_ctx is not None:
            ctx_acc = (
                incoming_ctx.to(device=local_ctx.device, dtype=local_ctx.dtype)
                + local_ctx
            )
        elif incoming_ctx is not None:
            ctx_acc = incoming_ctx.to(device=self.device, non_blocking=True)
        elif local_ctx is not None:
            ctx_acc = local_ctx
        if output_pp_proxy_tensors is not None:
            if ctx_acc is not None:
                output_pp_proxy_tensors.tensors["dspark_ctx_acc"] = ctx_acc
        elif ctx_acc is not None:
            if self._replicated_pp_draft:
                pp_projected_context = ctx_acc
            else:
                self._kv_injector.inject_projected_context(
                    projected_context=ctx_acc,
                    cache_loc=cache_loc,
                    positions=positions,
                    state_slot=state_slot,
                    final_pos=final_pos,
                )
        elif has_local_target_hidden and not (
            self.ps.pp_size > 1 and not self._draft_is_moe
        ):
            self._kv_injector.inject_target_hidden(
                target_hidden=target_hidden,
                cache_loc=cache_loc,
                positions=positions,
                state_slot=state_slot,
                final_pos=final_pos,
                target_hidden_is_projected=target_hidden_is_projected,
            )
        if (
            self._replicated_pp_draft
            and output_pp_proxy_tensors is None
            and pp_projected_context is None
        ):
            raise RuntimeError(
                "Replicated PP DSpark prefill produced no projected context on "
                "the final PP stage."
            )
        self._on_prefill_target_hidden(batch, target_hidden)
        # Avoid copying large hidden-state buffers to CPU in overlap scheduling.
        if logits_output is not None:
            logits_output.hidden_states = None
            logits_output.hidden_states_token_indices = None

        if next_token_ids is not None:
            batch_output.next_draft_input = make_next_draft_input(
                bonus_tokens=next_token_ids,
                new_seq_lens=new_seq_lens,
            )
        batch_output.pp_dspark_commit_state = pp_commit_state
        batch_output.pp_dspark_projected_context = pp_projected_context
        return batch_output

    def _reset_prefill_swa_valid_from(
        self, batch: ScheduleBatch, device: torch.device
    ) -> None:
        draft_pool = self._kv_injector.draft_model_runner.token_to_kv_pool
        if (
            getattr(draft_pool, "swa_valid_from", None) is None
            or batch.encoder_swa_reset is None
        ):
            return

        placed = [i for i, reset in enumerate(batch.encoder_swa_reset) if reset]
        if not placed:
            return

        placed_rows = async_h2d(placed, dtype=torch.int64, device=device)
        valid_from = async_h2d(
            [batch.prefix_lens[i] for i in placed],
            dtype=torch.int64,
            device=device,
        )
        draft_pool.set_swa_valid_from(
            batch.req_pool_indices.index_select(0, placed_rows), valid_from
        )

    def _forward_idle_prefill(
        self,
        *,
        batch: ScheduleBatch,
        on_publish,
        pp_proxy_tensors,
        capture_hidden_mode: CaptureHiddenMode,
    ) -> GenerationBatchResult:
        if get_parallel().attn_dp_enabled:
            batch_output = self.target_worker.forward_batch_generation(
                batch,
                pp_proxy_tensors=pp_proxy_tensors,
                capture_hidden_mode=capture_hidden_mode,
            )
            if self.ps.pp_rank < self.ps.pp_size - 1:
                return batch_output
        return self._decode_idle_result(on_publish=on_publish)

    def _idle_verify_ragged_layout(self, batch: ScheduleBatch):
        if batch.global_num_tokens is None or not self._verify_planner.is_compact_mode:
            return None
        global_bs = max(batch.global_num_tokens)
        if global_bs <= 0:
            return None
        return idle_ragged_layout(
            tier_num_reqs=global_bs,
            dp_tier_num_tokens=self._dp_verify_tier_num_tokens(batch),
            device=self.device,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            model_runner=self.model_runner,
        )

    def _dp_verify_tier_num_tokens(self, batch: ScheduleBatch) -> Optional[int]:
        if batch.global_num_tokens is None or not (
            self._compact_attention_dp
            or (
                self._draft_is_moe
                and get_parallel().attn_dp_enabled
                and self._verify_planner.is_compact_mode
            )
        ):
            return None
        return dp_global_verify_tier_num_tokens(
            global_tier_num_tokens=batch.global_spec_verify_tier_num_tokens
        )

    def _decode_idle_result(
        self,
        *,
        on_publish,
        draft_idle: bool = False,
    ) -> GenerationBatchResult:
        next_draft_input = make_next_draft_input(
            bonus_tokens=torch.empty((0,), device=self.device, dtype=torch.int64),
            new_seq_lens=torch.empty((0,), device=self.device, dtype=torch.int64),
        )
        if on_publish is not None:
            on_publish(next_draft_input.new_seq_lens)
        return GenerationBatchResult(
            logits_output=None,
            next_token_ids=torch.empty((0,), dtype=torch.int64, device=self.device),
            accept_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
            block_accept_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
            next_draft_input=next_draft_input,
            can_run_cuda_graph=False,
            speculative_num_draft_tokens=int(self.verify_num_draft_tokens),
            new_seq_lens=next_draft_input.new_seq_lens,
            pp_dspark_draft_idle=draft_idle,
        )

    def _vp_verify_needs_full_logits(
        self,
        *,
        batch: ScheduleBatch,
        sampling_info: SamplingBatchInfo,
        run_compact: bool,
    ) -> bool:
        facts = sampling_info.facts
        return (
            not self._sharded_accept
            or batch.sampling_info.facts.edits_logits
            or facts.edits_logits
            or facts.seeded
            or batch.sampling_info.facts.seeded
            or facts.all_greedy
            or facts.any_greedy
            or facts.truncates
            or self._verify_executor._block_verification
            or batch.return_logprob
            or sampling_info.sampling_mask_batch_indices is not None
            or run_compact
        )

    def _resolve_vp_verify_logits(
        self,
        *,
        batch: ScheduleBatch,
        bs: int,
        sampling_info: SamplingBatchInfo,
        run_compact: bool,
        proposal,
        draft_block: DraftBlockResult,
        logits_output,
    ) -> tuple[bool, DraftBlockResult]:
        if self._vp_shard is None:
            return False, draft_block
        vp_group = self._vp_shard.group
        shard = logits_output.vocab_slice
        needs_full = self._vp_verify_needs_full_logits(
            batch=batch, sampling_info=sampling_info, run_compact=run_compact
        )
        if not self._vp_spans_dp:
            if shard is not None and needs_full:
                logits_output.materialize_logits()
            return False, draft_block

        has_draft_vp = (
            draft_block.vp_stacked_bsg > 0 and draft_block.corrected_logits is not None
        )

        bsg = (
            logits_output.next_token_logits.shape[0]
            // (vp_group.world_size * self.verify_num_draft_tokens)
            if shard is not None
            else 0
        )
        local_can_vp_sharded = (
            shard is not None
            and proposal.folded
            and draft_block.vp_stacked_bsg == bsg
            and not needs_full
        )
        use_vp_sharded, draft_full = resolve_verify_shards(
            vp_group,
            logits_output,
            draft_block.corrected_logits if has_draft_vp else None,
            bs=bs,
            slots=self.verify_num_draft_tokens,
            draft_vocab_size=(
                self.draft_model.lm_head.org_vocab_size if has_draft_vp else 0
            ),
            can_accept=local_can_vp_sharded,
            need_full_draft=has_draft_vp and not sampling_info.facts.all_greedy,
            spans_replicas=self._vp_shard.spans_replicas,
        )
        if draft_full is not None:
            draft_block = DraftBlockResult(
                draft_tokens=draft_block.draft_tokens,
                corrected_logits=draft_full,
                greedy_mask=draft_block.greedy_mask,
                temperatures=draft_block.temperatures,
                greedy_draft=draft_block.greedy_draft,
                vocab_shard=None,
                noise=None,
                vp_stacked_bsg=0,
            )
        return use_vp_sharded, draft_block

    def _forward_decode(
        self,
        batch: ScheduleBatch,
        on_publish,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
        coordination_plan=None,
    ) -> GenerationBatchResult:
        if batch.spec_info is None:
            batch.spec_info = DFlashDraftInputV2.create_idle_input(device=self.device)
        draft_input = batch.spec_info
        if not isinstance(draft_input, DFlashDraftInputV2):
            raise RuntimeError(
                "DSpark spec-v2 expected DFlashDraftInputV2 state on the running batch."
            )

        global_num_reqs = (
            max(batch.global_num_tokens)
            if (self._draft_is_moe or self._compact_attention_dp)
            and get_parallel().attn_dp_enabled
            and batch.global_num_tokens is not None
            else None
        )
        if coordination_plan is not None:
            rank = get_parallel().attn_dp_rank
            target_local_only = len(batch.global_num_tokens) == 1
            coordination_plan.apply(
                batch,
                "draft",
                rank,
                local_only=target_local_only or self.draft_parallel_layout.local_dp,
            )

        if batch.forward_mode.is_idle():
            self._observers.note_idle_decode_step()
            if get_parallel().attn_dp_enabled:
                idle_layout = self._idle_verify_ragged_layout(batch)
                if self._replicated_pp_decode:
                    idle_verify_result = self._verify_executor.run_idle_participation(
                        batch=batch,
                        idle_layout=idle_layout,
                        pp_proxy_tensors=pp_proxy_tensors,
                    )
                    if self.ps.pp_rank < self.ps.pp_size - 1:
                        return idle_verify_result
                else:
                    if self._draft_requires_dp_sync:
                        self._proposer.run_idle_participation(batch)
                    if coordination_plan is not None:
                        coordination_plan.apply(
                            batch, "target", rank, local_only=target_local_only
                        )
                    self._verify_executor.run_idle_participation(
                        batch=batch,
                        idle_layout=idle_layout,
                        pp_proxy_tensors=pp_proxy_tensors,
                        draft_sampler=self._draft_sampler,
                        markov_head=self.draft_model.markov_head,
                        noise=self._proposer.noise,
                        draft_bsg=self._proposer.last_vp_draft_bsg,
                        greedy_draft=self._greedy_draft,
                        sharded_accept=self._sharded_accept,
                        vp_shard=self._vp_shard,
                    )
            return self._decode_idle_result(
                on_publish=on_publish,
                draft_idle=(
                    self._replicated_pp_decode
                    and self._draft_requires_dp_sync
                    and get_parallel().attn_dp_enabled
                ),
            )

        batch.seq_lens.record_stream(
            torch.get_device_module(self.device).current_stream()
        )
        bs = len(batch.seq_lens)
        device = self.device
        prefix_lens = batch.seq_lens

        target_model = self.target_worker.model_runner.model
        anchor_ids = (
            self._proposer.draft_block_ids_view(bs=bs, device=prefix_lens.device)
            if self._prepare_inputs_once
            else None
        )
        window_seq_lens_cpu = (
            batch.seq_lens_cpu
            if batch.seq_lens_cpu is not None
            else draft_input.nxt_kv_lens_cpu
        )
        sampling_info = batch.sampling_info
        simulate_bonus_sampling_info = None
        if (
            self._replicated_pp_decode
            and sampling_info is not None
            and not sampling_info.facts.all_greedy
        ):
            raise ValueError(
                "Replicated PP DSpark currently supports greedy sampling only."
            )
        self._observers.begin_step()
        verify_window = alloc_verify_window(
            batch=batch,
            bs=bs,
            device=device,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            block_pos_offsets=self._block_pos_offsets,
            model_runner=self.model_runner,
            seq_lens_cpu=window_seq_lens_cpu,
            bonus=draft_input.bonus_tokens.view(-1) if anchor_ids is not None else None,
            anchor_ids=anchor_ids,
            draft_kv_ring=self.draft_kv_ring,
        )

        facts = sampling_info.facts
        if self._replicated_pp_decode:
            proposal = self.consume_pp_draft(batch)
        else:
            # Simulated acceptance overrides num_correct_drafts; the bonus is drawn at
            # that row with the request's sampling params.
            if (
                self._simulated_num_correct_drafts is not None
                and not sampling_info.facts.all_greedy
            ):
                simulate_bonus_sampling_info = sampling_info
            if (
                self._simulate_acc_greedy
                and not facts.edits_logits
                and not facts.truncates
            ):
                sampling_info = SamplingBatchInfo.greedy(
                    bs, vocab_size=sampling_info.vocab_size, device=device
                )
            with self._draft_context(), self._observers.segment(InfoSegment.DRAFT):
                proposal = self._proposer.propose(
                    batch=batch,
                    draft_input=draft_input,
                    verify_window=verify_window,
                    bs=bs,
                    device=device,
                    target_model=target_model,
                    sampling_info=sampling_info,
                    anchor_prepared=anchor_ids is not None,
                )
        draft_block_ids = proposal.draft_block_ids
        draft_block = proposal.draft_block
        draft_tokens = draft_block.draft_tokens
        if coordination_plan is not None:
            coordination_plan.apply(batch, "target", rank, local_only=target_local_only)

        confidence = proposal.confidence
        verify_token_budget = self._verify_planner.resolve_verify_token_budget(
            draft_input=draft_input,
            confidence=confidence,
            prefix_lens=prefix_lens,
            req_pool_indices=batch.req_pool_indices,
        )

        layout = self._verify_planner.schedule_layout(
            req_pool_indices=batch.req_pool_indices,
            prefix_lens=prefix_lens,
            device=device,
            confidence=confidence,
            budget=verify_token_budget,
            global_num_reqs=global_num_reqs,
            dp_tier_num_tokens=self._dp_verify_tier_num_tokens(batch),
        )
        run_compact = self._verify_planner.should_run_compact(layout=layout)

        verify_ids_2d = proposal.verify_ids
        if verify_ids_2d is None:
            verify_ids_2d = torch.cat(
                [draft_block_ids[:, :1], draft_tokens], dim=1
            ).contiguous()
        else:
            self.num_folded_verify_ids_steps += 1
            if self.num_folded_verify_ids_steps == 1:
                logger.info("Verify ids read from the draft graph output (first step).")

        verify = self.target_worker.model_runner.sampling_pipeline.bind_verify(
            batch, VerifyRows.block(verify_ids_2d, positions=verify_window.positions_2d)
        )
        # Must stay ahead of the target verify launch below.
        host_tree = (
            HostVerifyTree.from_block(verify_ids_2d) if verify.needs_host_tree else None
        )

        fold_eligible = (
            self._verify_executor.verify_epilogue is not None
            and (proposal.folded or self._standalone_static_accept)
            # The epilogue's in-graph accept is greedy (AcceptGreedy);
            # sampling batches must take the eager accept path even when the
            # draft proposal itself folded.
            and sampling_info.facts.all_greedy
            # A live grammar forces the eager path: the folded epilogue accepts inside
            # the cuda graph off its own buffers, where the mask below never lands.
            and not facts.edits_logits
            # The graph accept is greedy: a sampled simulated bonus stays in the graph
            # only when the epilogue draws it there (SGLANG_DSPARK_SIMULATE_FOLD).
            and (
                simulate_bonus_sampling_info is None
                or self._verify_executor.verify_epilogue.simulate_fold
            )
        )
        self._verify_executor.begin_simulated_step()
        if fold_eligible and self._verify_executor.verify_epilogue.simulate_fold:
            self._verify_executor.verify_epilogue.begin_sim_bonus(
                bs,
                (
                    None
                    if simulate_bonus_sampling_info is None
                    else simulate_bonus_sampling_info.temperatures[:bs]
                ),
            )
        prepare_mamba_track_for_verify(batch)
        pp_commit_state = (
            self._build_pp_commit_state(batch, verify_window)
            if self._replicated_pp_decode
            else None
        )
        with self._observers.segment(InfoSegment.TARGET_VERIFY):
            if run_compact:
                target_verify, hidden_strided = self._verify_executor.run_compact(
                    batch=batch,
                    layout=layout,
                    draft_block_ids=draft_block_ids,
                    draft_tokens=draft_tokens,
                    bs=bs,
                    device=device,
                    verify_window=verify_window,
                    inject_gate=fold_eligible,
                    pp_proxy_tensors=pp_proxy_tensors,
                )
            else:
                if (
                    self._verify_epilogue is not None
                    and self._verify_planner.mode_value == "static"
                ):
                    self._verify_epilogue.begin_static_step(bs, fold_eligible)
                target_verify = self._verify_executor.run_non_compact(
                    batch=batch,
                    draft_input=draft_input,
                    verify_ids_2d=verify_ids_2d,
                    verify_window=verify_window,
                    pp_proxy_tensors=pp_proxy_tensors,
                )
                hidden_strided = None
        logits_output = target_verify.logits_output
        can_run_cuda_graph = target_verify.can_run_cuda_graph
        if self._replicated_pp_decode and logits_output is None:
            return GenerationBatchResult(
                pp_hidden_states_proxy_tensors=(
                    target_verify.pp_hidden_states_proxy_tensors
                ),
                can_run_cuda_graph=can_run_cuda_graph,
                next_draft_input=make_next_draft_input(
                    bonus_tokens=draft_input.bonus_tokens,
                    new_seq_lens=prefix_lens,
                ),
                speculative_num_draft_tokens=int(self.verify_num_draft_tokens),
                pp_dspark_commit_state=pp_commit_state,
            )
        target_on_shard = self._verify_executor.target_logits_on_shard(
            batch=batch, draft_block=draft_block, logits_output=logits_output
        )
        if not run_compact and self._target_is_ergo:
            with self._draft_context():
                self._verify_executor.begin_commit_projection(
                    logits_output=logits_output,
                    verify_window=verify_window,
                    bs=bs,
                    run_compact=run_compact,
                )
        epilogue = self._verify_executor.verify_epilogue
        folded_accept = (
            fold_eligible
            and can_run_cuda_graph
            and (run_compact or self._verify_planner.mode_value == "static")
        )
        use_vp_sharded, draft_block = self._resolve_vp_verify_logits(
            batch=batch,
            bs=bs,
            sampling_info=sampling_info,
            run_compact=run_compact,
            proposal=proposal,
            draft_block=draft_block,
            logits_output=logits_output,
        )
        # run_compact scatters its rows back to (bs * chain_len), so the rows
        # line up with the verify ids on both verify paths.
        target_logits, info = verify.adjust(
            logits_output,
            host_tree=host_tree,
            barrier=self.target_worker.sampling_barrier,
        )
        # Without a stage, adjust returns the batch's info, which would replace
        # a simulated greedy accept's stand-in.
        if facts.edits_logits:
            sampling_info = info
        if folded_accept:
            # Graph accepts need no logits-editing stage, so commit never cuts them.
            assert not facts.edits_logits
        accept = self._verify_executor.accept_and_finalize(
            folded_accept=folded_accept,
            bs=bs,
            verify_ids_2d=verify_ids_2d,
            target_logits=target_logits,
            draft_block=draft_block,
            sampling_info=sampling_info,
            draft_input=draft_input,
            layout=layout,
            prefix_lens=prefix_lens,
            draft_tokens=draft_tokens,
            simulate_bonus_sampling_info=simulate_bonus_sampling_info,
            target_sharded=logits_output.vocab_slice is not None,
            vp_stacked_target=use_vp_sharded,
            target_on_shard=target_on_shard,
        )
        accept = verify.commit(accept, logits_output=logits_output)
        if target_on_shard:
            # Nothing after the accept reads the shard (TargetVerifyExecutor.target_logits_on_shard).
            logits_output.replace_next_token_logits(None)
        if batch.hisparse_coordinator is not None:
            batch.hisparse_coordinator.commit_spec_accept_lens(
                batch, accept.accept_lens
            )
        if proposal.acceptance_features is not None and self._simulate_acc_len <= 0:
            self._observe_acceptance(
                features=proposal.acceptance_features,
                accept=accept,
                layout=layout if run_compact else None,
            )
        engram_in_graph = (
            folded_accept and not run_compact and epilogue.folds_engram_commit
        )
        # The static verify graph committed the engram history when it folded the accept.
        if not engram_in_graph:
            self.model_runner.ngram_embedding_manager.update_after_verify(
                verify_ids_2d=verify_ids_2d,
                req_pool_indices=batch.req_pool_indices,
                accept_lens=accept.accept_lens,
            )
        sampling_mask_capture = SpeculativeSamplingMaskCapture.from_logits(
            sampling_info,
            next_token_logits=target_logits,
            draft_input=draft_input,
            draft_token_num=self.verify_num_draft_tokens,
            bs=bs,
            greedy_mask=draft_block.greedy_mask,
        )
        if sampling_mask_capture is not None:
            logits_output.sampling_mask_output = sampling_mask_capture.build_output(
                accept_tokens=accept.tokens,
                accept_lens=accept.accept_lens,
            )
        relay = self._future_relay_in_graph(
            run_compact=run_compact, folded_accept=folded_accept
        )
        if relay is not None:
            relay.published_seq_lens = accept.new_seq_lens
        if on_publish is not None:
            if confidence is not None:
                on_publish(accept.new_seq_lens, confidence=confidence)
            else:
                on_publish(accept.new_seq_lens)

        self._commit_target_mamba_states_after_verify(
            batch=batch,
            seq_lens_pre_verify=prefix_lens,
            seq_lens_post_verify=accept.new_seq_lens,
            accept_lens=accept.accept_lens,
        )

        folded_commit = folded_accept and (
            epilogue.folds_commit if run_compact else epilogue.folds_static_commit
        )
        pp_projected_context = None
        if self._replicated_pp_decode:
            if run_compact:
                raise RuntimeError(
                    "Replicated PP DSpark does not support compact verify."
                )
            hidden = logits_output.hidden_states
            if hidden is None:
                raise RuntimeError(
                    "Replicated PP DSpark requires target hidden states on the "
                    "final PP stage."
                )
            pp_projected_context = self.draft_model.project_target_hidden_for_transfer(
                hidden
            )
        elif not folded_commit:
            # Every decode graph size shares one aux output, which the next
            # target forward overwrites.
            with self._draft_context():
                self._verify_executor.commit_hidden(
                    batch=batch,
                    layout=layout,
                    hidden_strided=hidden_strided,
                    verify_window=verify_window,
                    logits_output=logits_output,
                    commit_lens=accept.accept_lens,
                    bs=bs,
                    run_compact=run_compact,
                )
        logits_output.hidden_states = None

        self._observers.observe_verify_step(
            forward_ct=int(batch.forward_iter),
            reqs=batch.reqs,
            bs=bs,
            proposal_folded=proposal.folded,
            verify_ids_2d=verify_ids_2d,
            target_logits=logits_output.next_token_logits,
            layout=layout,
            confidence=confidence,
            confidence_raw=proposal.confidence_raw,
            prefix_lens=prefix_lens,
            draft_tokens=draft_tokens,
            draft_block=draft_block,
            sampling_info=sampling_info,
            facts=facts,
            num_correct_drafts=accept.num_correct_drafts,
            cap_trim_lens=accept.cap_trim_lens,
            bonus_tokens=accept.bonus_tokens,
            accept_lens=accept.accept_lens,
            verify_token_budget=verify_token_budget,
            req_pool_indices=batch.req_pool_indices,
            verify_tier_num_tokens=int(batch.spec_verify_tier_num_tokens),
            dp_tier_num_tokens=self._dp_verify_tier_num_tokens(batch),
        )

        next_draft_input = make_next_draft_input(
            bonus_tokens=accept.bonus_tokens,
            new_seq_lens=accept.new_seq_lens,
        )
        if relay is not None:
            relay.published_bonus = next_draft_input.bonus_tokens
        pp_next_proposal = None
        if self._replicated_pp_decode:
            self.commit_pp_draft_context(
                state=pp_commit_state,
                rids=pp_commit_state.rids,
                projected_context=pp_projected_context,
                commit_lens=accept.accept_lens,
            )
            if get_spec().speculative_draft_scheduling_policy == "tail":
                pp_next_proposal = self.prepare_pp_draft(batch, next_draft_input)
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=accept.tokens.reshape(-1),
            accept_lens=accept.accept_lens,
            block_accept_lens=self._block_accept_lens(
                accept=accept, folded_accept=folded_accept, bs=bs
            ),
            cap_lens=(
                layout.verify_lens.to(torch.int32) if layout is not None else None
            ),
            can_run_cuda_graph=can_run_cuda_graph,
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=int(self.verify_num_draft_tokens),
            new_seq_lens=accept.new_seq_lens,
            pp_dspark_commit_state=pp_commit_state,
            pp_dspark_projected_context=pp_projected_context,
            pp_dspark_next_proposal=pp_next_proposal,
        )

    def prepare_pp_draft(
        self, batch: ScheduleBatch, draft_input: DFlashDraftInputV2
    ) -> dict:
        bs = len(batch.seq_lens)
        prefix_lens = draft_input.new_seq_lens
        next_batch = copy.copy(batch)
        next_batch.seq_lens = prefix_lens
        verify_window = alloc_verify_window(
            batch=next_batch,
            bs=bs,
            device=self.device,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            block_pos_offsets=self._block_pos_offsets,
            model_runner=self.model_runner,
            seq_lens_cpu=draft_input.nxt_kv_lens_cpu,
        )
        identities = tuple(
            PPDSparkIdentity.from_req(req).next_round() for req in batch.reqs
        )
        rows = [
            i
            for i, req in enumerate(batch.reqs)
            if draft_owner(req.rid, self.ps.pp_size) == self.ps.pp_rank
        ]
        payload = {"identities": [identities[i].to_wire() for i in rows]}
        draft_batch = self._pp_draft_sync_batch(next_batch, local_bs=len(rows))
        if rows:
            from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

            index = torch.tensor(rows, dtype=torch.int64, device=self.device)
            owned = draft_batch
            owned.forward_mode = ForwardMode.DECODE
            owned.reqs = [batch.reqs[i] for i in rows]
            owned.req_pool_indices = batch.req_pool_indices[index]
            owned.req_pool_indices_cpu = batch.req_pool_indices_cpu[rows]
            owned.seq_lens = prefix_lens[index]
            owned.seq_lens_cpu = owned.seq_lens.to("cpu")
            owned.orig_seq_lens = batch.orig_seq_lens[index]
            owned.seq_lens_sum = None
            owned.spec_info = make_next_draft_input(
                bonus_tokens=draft_input.bonus_tokens[index],
                new_seq_lens=owned.seq_lens,
            )
            owned.sampling_info = SamplingBatchInfo(
                vocab_size=self.model_runner.model_config.vocab_size,
                device=self.device,
            )
            owned.sampling_info.set_step_state(
                owned.reqs,
                self.model_runner.sampling_params_pool.gather(
                    owned.req_pool_indices, owned.req_pool_indices_cpu
                ),
                num_prefill_rows=0,
            )
            owned_window = VerifyWindow(
                positions_2d=verify_window.positions_2d[index],
                verify_cache_loc=verify_window.verify_cache_loc_2d[index].reshape(-1),
                verify_cache_loc_2d=verify_window.verify_cache_loc_2d[index],
                iteration_ids=verify_window.iteration_ids.take_rows(index),
            )
            with self._draft_context(), self._observers.segment(InfoSegment.DRAFT):
                proposal = self._proposer.propose(
                    batch=owned,
                    draft_input=owned.spec_info,
                    verify_window=owned_window,
                    bs=len(rows),
                    device=self.device,
                    target_model=self.target_worker.model_runner.model,
                    sampling_info=owned.sampling_info,
                )
                confidence = proposal.confidence
            payload["draft_block_ids"] = proposal.draft_block_ids.clone()
            payload["draft_tokens"] = proposal.draft_block.draft_tokens.clone()
            if confidence is not None:
                payload["confidence"] = confidence.clone()
        elif self._pp_draft_dp_enabled:
            with self._draft_context(), self._observers.segment(InfoSegment.DRAFT):
                self._proposer.run_idle_participation(draft_batch)
        return payload

    def prepare_pp_idle_draft(self, batch: ScheduleBatch) -> None:
        with self._draft_context(), self._observers.segment(InfoSegment.DRAFT):
            self._proposer.run_idle_participation(
                self._pp_draft_sync_batch(batch, local_bs=0)
            )

    def _pp_draft_sync_batch(
        self, batch: ScheduleBatch, *, local_bs: int
    ) -> ScheduleBatch:
        if not self._pp_draft_dp_enabled:
            return batch
        global_counts = batch.draft_global_num_tokens
        if global_counts is None:
            raise RuntimeError(
                "PP DSpark requires owner counts from the scheduler DP sync."
            )
        if global_counts[self.ps.attn_dp_rank] != local_bs:
            raise RuntimeError(
                "PP DSpark owner count does not match the local filtered batch: "
                f"expected={global_counts[self.ps.attn_dp_rank]}, actual={local_bs}."
            )
        draft_batch = copy.copy(batch)
        draft_batch.global_num_tokens = global_counts
        draft_batch.global_num_tokens_for_logprob = global_counts
        return draft_batch

    def install_pp_draft(self, batch: ScheduleBatch, owner: int, payload: dict) -> None:
        expected = [
            PPDSparkIdentity.from_req(req).next_round()
            for req in batch.reqs
            if draft_owner(req.rid, self.ps.pp_size) == owner
        ]
        validate_identities(expected, payload["identities"])
        row = 0
        for req in batch.reqs:
            if draft_owner(req.rid, self.ps.pp_size) != owner:
                continue
            self._pp_candidates[req] = PPDSparkCandidate(
                identity=expected[row],
                draft_block_ids=payload["draft_block_ids"][row],
                draft_tokens=payload["draft_tokens"][row],
                confidence=payload["confidence"][row]
                if "confidence" in payload
                else None,
            )
            row += 1

    def consume_pp_draft(self, batch: ScheduleBatch) -> DraftProposal:
        blocks, tokens, confidences = [], [], []
        stream = torch.get_device_module(self.device).current_stream()
        for i, req in enumerate(batch.reqs):
            candidate = self._pp_candidates.pop(req, None)
            if candidate is None:
                # Bootstrap/retraction: a deterministic warmup verify seeds the
                # owner pipeline without an extra reverse-PP communication round.
                anchor = batch.spec_info.bonus_tokens[i]
                blocks.append(anchor.expand(self.query_token_num))
                tokens.append(anchor.expand(self.gamma))
                continue
            expected_identity = PPDSparkIdentity.from_req(req)
            if candidate.identity != expected_identity:
                anchor = batch.spec_info.bonus_tokens[i]
                blocks.append(anchor.expand(self.query_token_num))
                tokens.append(anchor.expand(self.gamma))
                continue
            candidate.draft_block_ids.record_stream(stream)
            candidate.draft_tokens.record_stream(stream)
            blocks.append(candidate.draft_block_ids)
            tokens.append(candidate.draft_tokens)
            if candidate.confidence is not None:
                candidate.confidence.record_stream(stream)
                confidences.append(candidate.confidence)
        return DraftProposal(
            draft_block_ids=torch.stack(blocks),
            draft_block=DraftBlockResult(
                draft_tokens=torch.stack(tokens),
                corrected_logits=None,
                greedy_draft=self._greedy_draft,
                greedy_mask=torch.ones(
                    len(batch.reqs), dtype=torch.bool, device=self.device
                ),
                temperatures=torch.ones(len(batch.reqs), device=self.device),
            ),
            confidence=torch.stack(confidences)
            if len(confidences) == len(batch.reqs)
            else None,
        )

    def _build_pp_commit_state(
        self, batch: ScheduleBatch, verify_window
    ) -> PPDSparkCommitState:
        state_slot = None
        if is_unified_kv_triton():
            verify_len = verify_window.verify_cache_loc_2d.shape[1]
            state_slot = (
                batch.req_pool_indices.view(-1, 1)
                .expand(len(batch.reqs), verify_len)
                .reshape(-1)
            )
        return PPDSparkCommitState(
            rids=tuple(req.rid for req in batch.reqs),
            cache_loc=verify_window.verify_cache_loc,
            cache_loc_2d=verify_window.verify_cache_loc_2d,
            positions=verify_window.positions_2d.reshape(-1),
            state_slot=state_slot,
            identities=tuple(PPDSparkIdentity.from_req(req) for req in batch.reqs),
            token_counts=(verify_window.positions_2d.shape[1],) * len(batch.reqs),
        )

    def commit_pp_draft_context(
        self,
        *,
        state: PPDSparkCommitState,
        rids: tuple[str, ...],
        projected_context: torch.Tensor,
        commit_lens: Optional[torch.Tensor],
        context_token_counts: Optional[tuple[int, ...]] = None,
    ) -> None:
        if state.rids != rids:
            raise RuntimeError(
                "Replicated PP DSpark result does not match the forward batch: "
                f"forward_rids={state.rids}, result_rids={rids}."
            )
        context_token_counts = (
            state.token_counts
            if context_token_counts is None
            else tuple(context_token_counts)
        )
        if len(context_token_counts) != len(state.token_counts):
            raise RuntimeError(
                "Replicated PP DSpark context counts do not match request rows: "
                f"context_counts={context_token_counts}, "
                f"stage_counts={state.token_counts}."
            )
        if any(
            context_count < 0 or context_count > stage_count
            for context_count, stage_count in zip(
                context_token_counts, state.token_counts
            )
        ):
            raise RuntimeError(
                "Replicated PP DSpark context rows exceed the stage-local chunk: "
                f"context_counts={context_token_counts}, "
                f"stage_counts={state.token_counts}."
            )
        context_rows = sum(context_token_counts)
        if projected_context.shape[0] < context_rows:
            raise RuntimeError(
                "Replicated PP DSpark projected context is shorter than its row "
                f"metadata: projected_rows={projected_context.shape[0]}, "
                f"context_rows={context_rows}."
            )
        if self._replicate_pp_prefill_context:
            # A later radix hit can be assigned to either rid-based draft owner.
            # Keep both Prefill replicas complete while the target token slots
            # (and the draft slots indexed by them) are retained by the tree.
            rows = list(range(len(rids)))
        else:
            rows, _ = owned_token_rows(
                rids, state.token_counts, self.ps.pp_rank, self.ps.pp_size
            )
        if not rows:
            return
        selected_rows = set(rows)
        stage_token_rows = []
        context_token_rows = []
        stage_offset = context_offset = 0
        for row, (stage_count, context_count) in enumerate(
            zip(state.token_counts, context_token_counts)
        ):
            if row in selected_rows:
                stage_token_rows.extend(
                    range(
                        stage_offset + stage_count - context_count,
                        stage_offset + stage_count,
                    )
                )
                context_token_rows.extend(
                    range(context_offset, context_offset + context_count)
                )
            stage_offset += stage_count
            context_offset += context_count
        stage_index = torch.tensor(
            stage_token_rows, dtype=torch.int64, device=self.device
        )
        context_index = torch.tensor(
            context_token_rows, dtype=torch.int64, device=self.device
        )
        inject_kwargs = dict(
            projected_context=projected_context[context_index],
            cache_loc=state.cache_loc[stage_index],
            positions=state.positions[stage_index],
            commit_lens=commit_lens[rows] if commit_lens is not None else None,
        )
        self._kv_injector.inject_projected_context(
            **inject_kwargs,
            cache_loc_2d=(
                state.cache_loc_2d[rows] if state.cache_loc_2d is not None else None
            ),
            state_slot=state.state_slot[stage_index]
            if state.state_slot is not None
            else None,
            final_pos=(
                state.final_pos[stage_index] if state.final_pos is not None else None
            ),
        )

    def _future_relay_in_graph(self, *, run_compact: bool, folded_accept: bool):
        """The FutureMap relay this step's static graph already scattered into
        (SGLANG_OPT_DSV41_DSPARK_POST_FOLD), or None for the host scatter."""
        epilogue = self._verify_executor.verify_epilogue
        if epilogue is None or run_compact or not folded_accept:
            return None
        relay = epilogue.future_relay
        if relay is None or not relay.adopted:
            return None
        self.num_relayed_in_graph_steps += 1
        if self.num_relayed_in_graph_steps == 1:
            logger.info("Seq lens and bonus relayed by the verify graph (first step).")
        return relay

    def _block_accept_lens(self, *, accept, folded_accept: bool, bs: int):
        in_graph = (
            self._verify_epilogue.read_block_accept_lens(bs)
            if folded_accept and self._verify_epilogue is not None
            else None
        )
        if in_graph is not None:
            return in_graph
        # Both truncations added back: the cutoff's cap_trim_lens, and the
        # first-row-only cut, which shortens accept_lens but not num_correct_drafts.
        return accept.num_correct_drafts + 1 + accept.cap_trim_lens

    def _build_shard_verify(self) -> Optional[ShardVerify]:
        """SGLANG_INKLING2_DSPARK_SHARDED_VERIFY=1: a target verify keeps its logits on the TP vocab shards
        when the step's accept is the sharded sampling accept, which reads only this rank's columns, instead of
        all-gathering the whole fp32 vocab inside the target forward. Sets the target LogitsProcessor's deferred
        gather; a step that needs the whole vocab gathers it after the forward (TargetVerifyExecutor.target_logits_on_shard). Off unless
        every rank can, and unless some step could use the shard (a configuration where every step would gather
        after the forward is slower than the knob off): the sharded accept, no verify epilogue (it reads the logits
        inside the verify graph), no compact verify (it gathers after every forward), no block verification or
        simulated acceptance (they read the whole vocab), no attention DP or PP, no observer that reads the
        whole-vocab logits, fp32 LM-head logits (the sharded accept reads fp32), a plain deferrable gather, the
        draft's vocab shard being the target LM head's, and a row alignment for the shard that gives the accept the
        Triton specialization it has on the gathered logits on every rank (bitwise the same accept)."""
        if not envs.SGLANG_INKLING2_DSPARK_SHARDED_VERIFY.get():
            return None
        processors = [
            module
            for module in self.target_worker.model_runner.model.modules()
            if isinstance(module, LogitsProcessor)
        ]
        processor = processors[0] if len(processors) == 1 else None
        markov_head = self.draft_model.markov_head
        shard = None if markov_head is None else markov_head.vocab_shard
        parallel = get_parallel()
        tp_size = parallel.tp_size
        aligns = []
        reason = None
        if not self._sharded_accept:
            reason = "the sampling accept does not run on the vocab shards"
        elif self._vp_shard is not None:
            reason = "LM-head vocabulary parallelism manages verify logits"
        elif self._verify_epilogue is not None:
            reason = "the verify epilogue reads the logits inside the verify graph"
        elif self._verify_planner.is_compact_mode:
            reason = "compact verify gathers the logits after every forward"
        elif get_spec().speculative_use_block_verification:
            reason = "block verification accepts on the whole vocab"
        elif self._simulated_num_correct_drafts is not None:
            reason = "simulated acceptance reads the whole-vocab logits"
        elif parallel.attn_dp_enabled:
            reason = "attention DP"
        elif parallel.pp_size != 1 or not self._hosts_draft:
            reason = "pipeline parallel"
        elif (
            envs.SGLANG_DSPARK_STS_COLLECT_PATH.get()
            or envs.SGLANG_DSPARK_DEBUG_CONFIDENCE_METRICS.get()
            or block_accept_estimate_enabled()
        ):
            reason = "an observer reads the whole-vocab target logits"
        elif processor is None:
            reason = f"{len(processors)} target LogitsProcessors"
        elif processor.final_logit_softcapping:
            reason = "the logits softcap follows the gather"
        elif not (processor.use_fp32_lm_head or processor.use_fp32_lm_head_output):
            reason = "the LM head does not output fp32 logits"
        elif (
            not processor.do_tensor_parallel_all_gather
            or processor.use_attn_tp_group
            or processor.do_tensor_parallel_all_gather_dp_attn
        ):
            reason = "no plain TP logits gather"
        elif (
            shard is None
            or tp_size <= 1
            or shard.start != parallel.tp_rank * shard.width
            or shard.width * tp_size != processor.vocab_size
        ):
            reason = "the draft's vocab shard is not the target's"
        else:
            aligns = [
                _shard_row_align(
                    start=r * shard.width,
                    width=shard.width,
                    vocab=processor.vocab_size,
                )
                for r in range(tp_size)
            ]
            if any(align is None for align in aligns):
                reason = (
                    "no shard row alignment matches the gathered logits' on every rank"
                )
        if reason is not None:
            if self._target_tp_rank == 0:
                logger.warning(
                    "SGLANG_INKLING2_DSPARK_SHARDED_VERIFY is set but off: %s.", reason
                )
            return None
        processor.defer_verify_gather = True
        processor.defer_plain_gather = True
        if self._target_tp_rank == 0:
            logger.info(
                "SGLANG_INKLING2_DSPARK_SHARDED_VERIFY: sampled verify steps accept on the %d-column vocab shards "
                "without the %d-column logits gather (row alignment per rank %s).",
                shard.width,
                processor.vocab_size,
                aligns,
            )
        return ShardVerify(processor=processor, row_align=aligns[parallel.tp_rank])

    def _commit_target_mamba_states_after_verify(
        self,
        *,
        batch: ScheduleBatch,
        seq_lens_pre_verify: torch.Tensor,
        seq_lens_post_verify: torch.Tensor,
        accept_lens: torch.Tensor,
    ) -> None:
        """Commit the last accepted verify step's KDA/mamba state (chain
        layout: step index = accept_lens - 1) into the persistent caches."""
        if not self._need_mamba_verify_commit:
            return
        # Chain layout only: step index = accept_lens - 1. A tree (topk > 1)
        # layout would need the accept-index mapping the shared spec_utils
        # commit helper does.
        assert get_spec().speculative_eagle_topk in (None, 1)
        attn_backend = self.target_worker.model_runner.attn_backend

        mamba_track_indices = batch.mamba_track_indices
        mamba_track_interval = 0

        if mamba_track_indices is not None:
            mamba_track_interval = mamba_track_grid(batch.tree_cache.page_size)
            seq_lens_cpu = batch.seq_lens_cpu
            if (
                _is_npu
                and seq_lens_cpu is not None
                and seq_lens_cpu.device.type == "cpu"
                and seq_lens_cpu.ndim == 1
                and seq_lens_cpu.numel() == seq_lens_pre_verify.numel()
                and seq_lens_cpu.dtype in (torch.int32, torch.int64)
            ):
                # Verify restores the CPU prefix lengths before the forward.
                # Acceptance can commit at most this many tokens, so this
                # check needs no device readback. Passing None also avoids
                # the NPU backend's conv-state self-copy for untracked rows.
                if all(
                    seq_len >= 0
                    and seq_len // mamba_track_interval
                    == (seq_len + self.verify_num_draft_tokens) // mamba_track_interval
                    for seq_len in seq_lens_cpu.tolist()
                ):
                    mamba_track_indices = None

        if accept_lens.is_cuda:
            from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
                fused_commit_track_indices,
            )

            last_correct_step_indices, mamba_steps_to_track = (
                fused_commit_track_indices(
                    None,
                    accept_lens,
                    seq_lens_pre_verify if mamba_track_indices is not None else None,
                    self.verify_num_draft_tokens,
                    mamba_track_interval,
                )
            )
        else:
            last_correct_step_indices = accept_lens.to(torch.int64) - 1
            mamba_steps_to_track = None
            if mamba_track_indices is not None:
                to_track_mask = (
                    seq_lens_pre_verify // mamba_track_interval
                    != seq_lens_post_verify // mamba_track_interval
                )
                tracking_point = (
                    seq_lens_post_verify // mamba_track_interval * mamba_track_interval
                )
                to_track_ith = torch.clamp(
                    tracking_point - seq_lens_pre_verify - 1, min=0
                )
                can_track_mask = to_track_mask & (
                    to_track_ith < accept_lens.to(to_track_ith.dtype)
                )
                mamba_steps_to_track = torch.where(
                    can_track_mask,
                    to_track_ith.to(torch.int64),
                    torch.full_like(to_track_ith, -1, dtype=torch.int64),
                )

        attn_backend.update_mamba_state_after_mtp_verify(
            last_correct_step_indices=last_correct_step_indices,
            mamba_track_indices=mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            model=self.target_worker.model_runner.model,
            req_pool_indices=batch.req_pool_indices,
            # Views of the verify's metadata: no forward has run since.
            state_slots=attn_backend.forward_state_slots(
                accept_lens.shape[0], mamba_track_indices
            ),
        )

    def get_confidence_budget_prepare(self):
        if not self._hosts_draft:
            return None
        return self._verify_planner.confidence_budget_prepare()
