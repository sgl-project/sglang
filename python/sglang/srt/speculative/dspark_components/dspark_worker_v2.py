import logging
import os
from contextlib import nullcontext
from typing import TYPE_CHECKING, Callable, Optional, Protocol, runtime_checkable

import torch

from sglang.kernels.ops.speculative.dspark.blockwise_rejection import (
    make_rejection_noise,
)
from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.configs.model_execution import draft_model_scope
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.dspark_runtime_binding import bind_dspark_runtime
from sglang.srt.layers.dp_attention import get_dp_tp_group
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.lora.layers import unwrap_lora_layer
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult, is_war_barrier_enabled
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_loader.weight_utils import get_pp_stage_load_group
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_parallel,
    get_schedule,
    get_spec,
    mamba_track_grid,
)
from sglang.srt.sampling.grammar_mask import build_verify_grammar_mask
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.verify_accept import BlockAccept
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dp_spec_prefill_coordination import (
    DPSpecPrefillCoordinationPlan,
)
from sglang.srt.speculative.draft_parallel import (
    model_draft_parallel_spec,
    resolve_draft_parallel_layout,
)
from sglang.srt.speculative.draft_worker_common import (
    build_block_pos_offsets,
    build_draft_tp_worker,
    make_draft_block_spec_info,
    make_draft_sampler_capture_hook,
)
from sglang.srt.speculative.dspark_components.dspark_config import (
    DSV4_DRAFT_ATTENTION_BACKEND,
    draft_uses_compressed_kv_attention,
    resolve_runtime_config,
)
from sglang.srt.speculative.dspark_components.dspark_deferred_draft_kv import (
    DeferredDraftKVStore,
)
from sglang.srt.speculative.dspark_components.dspark_draft import (
    DraftBlockProposer,
    make_next_draft_input,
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
    alloc_verify_window,
    dp_global_verify_tier_num_tokens,
    idle_ragged_layout,
)
from sglang.srt.speculative.dspark_components.dspark_sampling_accept_graph import (
    DsparkSamplingAcceptGraph,
)
from sglang.srt.speculative.dspark_components.dspark_verify import (
    CommitInjectCtx,
    DsparkVerifyEpilogue,
    TargetVerifyExecutor,
    draft_folds_static_commit,
    target_model_type,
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
)
from sglang.srt.utils import (
    is_cuda,
    is_cuda_alike,
    is_hip,
    is_npu,
)
from sglang.srt.utils.async_probe import maybe_detect_inf, maybe_detect_nan
from sglang.srt.utils.device import async_h2d
from sglang.srt.utils.log_utils import log_info_on_rank0

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

_is_npu = is_npu()


def _env_opt_in(name: str, *, default: bool = False) -> bool:
    """Boolean env switch with a dynamic subsystem default; `0`/`false`/`off` disables."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _resolve_post_fold(
    *, static_epilogue_supported: bool, attn_dp_enabled: bool, dp_post_fold_opt_in: bool
) -> bool:
    """Whether the static verify graph relays seq lens and the bonus itself."""
    if not static_epilogue_supported:
        return False
    switch = envs.SGLANG_OPT_DSV41_DSPARK_POST_FOLD
    if not attn_dp_enabled:
        return switch.get()
    # The switch defaults to the NV mega master, which the SM90 launch env never
    # sets: under attention DP the DP opt-in decides, and only an explicit false wins.
    return dp_post_fold_opt_in and (not switch.is_set() or switch.get())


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


def sim_draw_ahead_enabled(
    simulated_num_correct_drafts: Optional[torch.Tensor],
) -> bool:
    """SGLANG_OPT_DSV41_DSPARK_SIM_DRAW_AHEAD, only under simulated acceptance: with
    real acceptance there is no draw, so the step order stays as it was."""
    return (
        envs.SGLANG_OPT_DSV41_DSPARK_SIM_DRAW_AHEAD.get()
        and simulated_num_correct_drafts is not None
    )


class DSparkWorkerV2(BaseSpecWorker):
    """Non-last PP stages run only the target; draft state belongs to the last stage."""

    _sampling_accept_graph = None
    _full_verify_sampling_graph = None
    _rejection_noise = None
    _sim_draw_ahead = False
    num_sim_draws_ahead = 0
    _target_logits_processor = None
    _prepare_inputs_once = False
    num_folded_verify_ids_steps = 0
    num_relayed_in_graph_steps = 0
    _verify_inputs_ready = None
    _runtime = None

    def weight_update_runners(self) -> list[tuple[str, "ModelRunner"]]:
        return [("draft", self.draft_model_runner)] if self._hosts_draft else []

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        target_worker: TpModelWorker,
        draft_worker_cls: type[TpModelWorker] = TpModelWorker,
    ):
        super().__init__()

        self.server_args = server_args
        self.gpu_id = gpu_id
        self._target_worker = target_worker
        self.model_runner = target_worker.model_runner
        self.page_size = get_schedule().page_size
        self.device = target_worker.device
        self._draft_worker = None
        self.enable_dp_spec_prefill_coordination = (
            envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get()
        )
        self._hosts_draft = get_parallel().pp_group.is_last_rank
        if not self._hosts_draft:
            return

        self._draft_is_moe = draft_uses_compressed_kv_attention()
        self.draft_parallel_layout = resolve_draft_parallel_layout(
            model_draft_parallel_spec(
                target_worker.model_runner.spec_aux_config.draft_model_config,
                spec_algorithm=target_worker.model_runner.spec_algorithm,
                dspark_is_moe=self._draft_is_moe,
            )
        )
        self._is_pd_prefill = get_disagg().disaggregation_mode == "prefill"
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
            bundle = build_draft_tp_worker(
                server_args=server_args,
                gpu_id=gpu_id,
                nccl_port=nccl_port,
                target_model_config=target_worker.model_runner.model_config,
                algo_label="DSPARK",
                attention_backend_override=(
                    DSV4_DRAFT_ATTENTION_BACKEND if self._draft_is_moe else None
                ),
                draft_worker_cls=draft_worker_cls,
                random_seed=target_worker.random_seed,
                load_group=load_group,
            )
        self._draft_worker = bundle.draft_worker
        self.draft_model_runner = bundle.draft_model_runner
        self.draft_model = bundle.draft_model
        self._draft_sampler = None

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
        self._vocab_size = int(target_model_config.vocab_size)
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
        self._draft_graph_group = (
            self.draft_parallel_layout.tp_group or parallel.tp_group
        )

        if get_parallel().tp_rank == 0:
            logger.info(
                "Initialized DSpark draft runner. attention_backend=%s, model=%s, "
                "gamma=%s, verify_num_draft_tokens=%s, query_token_num=%s, "
                "sample_from_anchor=%s, mask_token_id=%s, markov_head=%s",
                bundle.resolved_attention_backend,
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
        self._draft_block_spec_info = make_draft_block_spec_info(
            draft_token_num=int(self.query_token_num), device=self.device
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
        block_verification = get_spec().speculative_use_block_verification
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
        if (
            get_parallel().attn_dp_enabled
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
        # The step's simulated correct-draft count, read by the eager and graph accepts.
        self._simulated_num_correct_drafts = (
            torch.zeros((1,), dtype=torch.int64, device=self.device)
            if self._simulate_acc_len > 0
            else None
        )
        # The simulated acceptance draw (and sim bonus seed) before the draft launch,
        # where the host waits on the previous verify anyway; off with real acceptance.
        self._sim_draw_ahead = sim_draw_ahead_enabled(
            self._simulated_num_correct_drafts
        )
        self.num_sim_draws_ahead = 0
        self._greedy_draft = envs.SGLANG_DSPARK_USE_GREEDY_DRAFT.get()
        markov_head = self.draft_model.markov_head
        self._sharded_accept = (
            is_hip()
            and not self._greedy_draft
            and self._acceptance_estimator is None
            and markov_head is not None
            and markov_head.vocab_shard is not None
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
            dp_moe_sync=self._draft_is_moe and get_parallel().attn_dp_enabled,
            acceptance_estimator=self._acceptance_estimator,
        )
        self._verify_epilogue = None
        self._deferred_draft_kv: Optional[DeferredDraftKVStore] = None
        self._sampling_accept_graph: Optional[DsparkSamplingAcceptGraph] = None
        # Counter-based draws from the server seed: every TP rank draws the same coins,
        # so no accept broadcast is needed.
        self._rejection_noise = (
            make_rejection_noise(self.target_worker.random_seed, self.device)
            if is_cuda() and envs.SGLANG_OPT_DSV41_BLOCKWISE_REJECTION.get()
            else None
        )
        target_is_dsv41 = target_model_type(self.target_worker) == "deepseek_v41"
        # SGLANG_OPT_DSV41_TARGET_METADATA_EARLY: the static verify's inputs are final
        # after the head; the target runner stages their metadata beside the draft.
        self._verify_inputs_ready: Optional[torch.cuda.Event] = (
            torch.cuda.Event()
            if envs.SGLANG_OPT_DSV41_TARGET_METADATA_EARLY.get()
            and self._verify_planner.mode_value == "static"
            and not get_parallel().attn_dp_enabled
            and torch.device(self.device).type == "cuda"
            else None
        )
        attn_dp_enabled = get_parallel().attn_dp_enabled
        self._full_verify_sampling_graph = _env_opt_in(
            "SGLANG_OPT_DSV41_FULL_VERIFY_SAMPLING_GRAPH",
            default=dsv41_sm90_on("decode"),
        )
        dp_static_epilogue_opt_in = (
            attn_dp_enabled
            and envs.SGLANG_OPT_DSV41_DP_STATIC_VERIFY_EPILOGUE.get()
            and get_parallel().attn_tp_size == 1
            and get_parallel().pp_size == 1
        )
        # SGLANG_OPT_DSV41_DP_POST_FOLD: the A/B switch for the relay scatter under
        # attention DP, where every rank replays the verify graph every step -- idle,
        # bucket-padded, or unarmed (_scatter_future_relay publishes neither).
        dp_post_fold_opt_in = (
            dp_static_epilogue_opt_in and envs.SGLANG_OPT_DSV41_DP_POST_FOLD.get()
        )
        dp_sampling_accept_switch = _env_opt_in(
            "SGLANG_OPT_DSV41_DP_SAMPLING_ACCEPT_GRAPH",
            default=dsv41_sm90_on("decode") or self._full_verify_sampling_graph,
        )
        dp_sampling_accept_graph_opt_in = (
            dp_static_epilogue_opt_in
            or (
                self._full_verify_sampling_graph
                and self._verify_planner.is_compact_mode
                and attn_dp_enabled
                and get_parallel().attn_tp_size == 1
                and get_parallel().pp_size == 1
            )
        ) and dp_sampling_accept_switch
        sampling_accept_graph_enabled = _env_opt_in(
            "SGLANG_OPT_DSV41_SAMPLING_ACCEPT_GRAPH",
            default=self._full_verify_sampling_graph or dp_sampling_accept_graph_opt_in,
        )
        allowed_non_compact_modes = (
            ("static", "cap-accept")
            if self._full_verify_sampling_graph
            else ("static",)
        )
        static_mode = (
            self._verify_planner.mode_value in allowed_non_compact_modes
            and (not attn_dp_enabled or dp_static_epilogue_opt_in)
            and get_parallel().pp_size == 1
        )
        dsv41_static = static_mode and target_is_dsv41 and self._draft_is_moe
        # The KV pools do not exist yet; alloc_memory_pool checks that the draft
        # really folds once they do. Keep dense-draft static commit off under DP.
        self._static_epilogue_needs_draft_fold = (
            static_mode
            and not attn_dp_enabled
            and not dsv41_static
            and getattr(self.draft_model, "folds_static_verify_commit", False)
        )
        static_epilogue_supported = (
            dsv41_static or self._static_epilogue_needs_draft_fold
        )
        # ROCm (V4.1 target only): inside a HIP graph the accept-site TP broadcasts
        # need the group's pynccl communicator
        if (
            (self._verify_planner.is_compact_mode or static_epilogue_supported)
            and self._decode_graph_allowed
            and (is_cuda() or _is_npu or (is_cuda_alike() and target_is_dsv41))
        ):
            decode_bs_tiers = list(get_exec().graph.cuda_graph_config.decode.bs)
            max_bs = max(decode_bs_tiers)
            post_fold = _resolve_post_fold(
                static_epilogue_supported=static_epilogue_supported,
                attn_dp_enabled=attn_dp_enabled,
                dp_post_fold_opt_in=dp_post_fold_opt_in,
            )
            self._verify_epilogue = DsparkVerifyEpilogue(
                max_bs=max_bs,
                verify_num_draft_tokens=self.verify_num_draft_tokens,
                device=self.device,
                tp_sync=self._tp_sync,
                vocab_size=self._vocab_size,
                simulated_num_correct_drafts=self._simulated_num_correct_drafts,
                simulate_fold=envs.SGLANG_DSPARK_SIMULATE_FOLD.get(),
                post_fold=post_fold,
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
            enable_sampling_accept_graph = (
                sampling_accept_graph_enabled
                and (
                    static_epilogue_supported
                    or (
                        self._full_verify_sampling_graph
                        and self._verify_planner.is_compact_mode
                        and get_parallel().pp_size == 1
                    )
                )
                and (not attn_dp_enabled or dp_sampling_accept_graph_opt_in)
                and is_cuda()
            )
            if (
                dp_static_epilogue_opt_in
                and static_epilogue_supported
                and get_parallel().tp_rank == 0
            ):
                logger.info(
                    "DSpark DP static verify epilogue enabled "
                    "(attn_dp_size=%d, attn_tp_size=1, post_fold=%s, "
                    "sampling_accept_graph=%s, deferred_draft_kv=off, "
                    "dedup_commit_kv_proj=%s).",
                    get_parallel().attn_dp_size,
                    post_fold,
                    "on" if enable_sampling_accept_graph else "off",
                    "on" if envs.SGLANG_OPT_DSV41_DEDUP_COMMIT_KV_PROJ.get() else "off",
                )
            if enable_sampling_accept_graph:
                self._sampling_accept_graph = DsparkSamplingAcceptGraph(
                    epilogue=self._verify_epilogue,
                    resolve_draft_sampler=lambda: self._draft_sampler,
                    tp_sync=self._tp_sync,
                    block_verification=block_verification,
                    device=self.device,
                    rejection_noise=self._rejection_noise,
                    capture_bs=decode_bs_tiers,
                    attn_dp_size=get_parallel().attn_dp_size,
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

        self._target_logits_processor = self._maybe_defer_verify_gather()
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
            block_verification=block_verification,
            rejection_noise=self._rejection_noise,
            target_logits_processor=self._target_logits_processor,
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

        self._bind_runtime()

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

    def _maybe_defer_verify_gather(self) -> Optional[LogitsProcessor]:
        """dsv41_sm90 decode: static target-verify logits stay vocab shards, the
        folded greedy accept argmaxes them in-graph and other steps gather them.
        Runs before the target graphs are captured; None keeps the full gather."""
        epilogue = self._verify_epilogue
        if (
            not dsv41_sm90_on("decode")
            or epilogue is None
            or self._verify_planner.mode_value != "static"
            # Simulating the bonus inside the target graph needs full logits.
            or epilogue.simulate_fold
            or getattr(epilogue, "simulated_num_correct_drafts", None) is not None
            or getattr(self, "_simulated_num_correct_drafts", None) is not None
            or getattr(self, "_simulate_acc_len", 0.0) > 0
            or self._sampling_accept_graph is not None
            # Both argmax the logits of folded steps on the host.
            or envs.SGLANG_DSPARK_DEBUG_CONFIDENCE_METRICS.get()
            or envs.SGLANG_DSPARK_STS_COLLECT_PATH.get()
        ):
            return None
        target_model = self.model_runner.model
        processor = target_model.logits_processor
        if not processor.defer_plain_verify_gather(
            unwrap_lora_layer(target_model.lm_head),
            prefer_nvlink=envs.SGLANG_DSPARK_NVLINK_VOCAB_GATHER.get(),
        ):
            return None
        epilogue.vocab_shard_argmax = processor.deferred_argmax
        epilogue.capture_gathered_sampling_logits = False
        if get_parallel().tp_rank == 0:
            logger.info("DSpark verify: vocab-sharded greedy accept in the graph.")
        return processor

    def _resolve_target_embed_tokens(self, target_model):
        if hasattr(target_model, "get_input_embeddings"):
            return target_model.get_input_embeddings()
        return target_model.model.get_input_embeddings()

    @property
    def carries_confidence(self) -> bool:
        return self._hosts_draft and self._verify_planner.carries_confidence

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
        self._draft_worker.alloc_memory_pool(
            memory_pool_config=memory_pool_config,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            sampling_params_pool=sampling_params_pool,
        )
        if self._static_epilogue_needs_draft_fold and not draft_folds_static_commit(
            draft_model=self.draft_model, kv_injector=self._kv_injector
        ):
            raise ValueError(
                f"{type(self.draft_model).__name__} folds the static verify commit, "
                "but its FULL KV slots are not the target's unremapped slots"
            )

    def init_attention_backends(self):
        if not self._hosts_draft:
            return
        with draft_pp_context(), self._draft_context():
            self._draft_worker.init_attention_backends()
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

    def init_cuda_graphs(self):
        if not self._hosts_draft:
            return
        capture_decode_cuda_graph = self._decode_graph_allowed
        available_mem = self._tp_sync.available_memory_gb(
            SpecTpSyncSite.DSPARK_MEM,
            self.device,
            self.gpu_id,
            group=self._draft_graph_group,
        )
        if is_cuda_alike() and capture_decode_cuda_graph:
            if available_mem < 1.0:
                capture_decode_cuda_graph = False
                logger.warning(
                    "Disable DSpark draft cuda graph because only %.2f GB GPU "
                    "memory is available after target backend initialization.",
                    available_mem,
                )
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
            deferred_draft_kv = self._deferred_draft_kv
            if deferred_draft_kv is not None:
                deferred_draft_kv.attach_draft(self.draft_model_runner, self._proposer)
            self._draft_worker.init_cuda_graphs(
                capture_decode_cuda_graph=capture_decode_cuda_graph
            )
            if deferred_draft_kv is not None:
                deferred_draft_kv.disarm()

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
            acceptance_estimator=self._acceptance_estimator,
        )

    def clear_cache_pool(self):
        if not self._hosts_draft:
            return
        if self._runtime is not None:
            self._runtime.reset_cache()
        # The staged rows' slots were just freed.
        if self._deferred_draft_kv is not None:
            self._deferred_draft_kv.disarm()

    def set_dspark_forced_budget_frac(self, frac: Optional[float]) -> None:
        if not self._hosts_draft:
            return
        self._verify_planner.set_forced_budget_frac(frac)

    def dump_info_records(self) -> Optional[dict]:
        if not self._hosts_draft:
            return None
        return self._observers.dump_info_records()

    def clear_info_records(self) -> None:
        if not self._hosts_draft:
            return
        self._observers.clear_info_records()

    def block_accept_estimate_log_suffix(self) -> Optional[str]:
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
        result = self._forward_draft_step(batch, on_publish, pp_proxy_tensors)
        if is_war_barrier_enabled():
            # The draft phases read shared buffers after the target's own event.
            read_done = torch.get_device_module(self.device).Event()
            read_done.record()
            self.model_runner.shared_read_done_event = read_done
        return result

    def _forward_draft_step(
        self, batch, on_publish, pp_proxy_tensors
    ) -> GenerationBatchResult:
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            if batch.is_extend_in_batch and self.enable_dp_spec_prefill_coordination:
                plan = DPSpecPrefillCoordinationPlan(
                    *batch.dp_spec_prefill_coordination_metadata,
                    draft_width=self._proposer.query_token_num,
                    verify_width=self.verify_num_draft_tokens,
                )
                if plan.heterogeneous:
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
        return self._forward_decode(batch, on_publish)

    def _forward_dp_spec_prefill_coordination(
        self, batch, plan, on_publish, pp_proxy_tensors
    ):
        """Pair local prefill with peer verification after the shared draft pass."""
        if not batch.forward_mode.is_extend():
            return self._forward_decode(batch, on_publish, coordination_plan=plan)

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
            if get_parallel().attn_dp_enabled:
                # Idle DP ranks still run the target to join its MoE collectives.
                # On the last PP stage that forward consumes the previous stage's
                # relay, so hand the received proxy through instead of dropping it.
                self.target_worker.forward_batch_generation(
                    batch,
                    pp_proxy_tensors=pp_proxy_tensors,
                    capture_hidden_mode=CaptureHiddenMode.FULL,
                )
            return self._decode_idle_result(on_publish=on_publish)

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
        next_token_ids = batch_output.next_token_ids
        self._tp_sync.sync(SpecTpSyncSite.DSPARK_TARGET, next_token_ids)
        new_seq_lens = batch.seq_lens
        batch_output.new_seq_lens = new_seq_lens
        if on_publish is not None:
            on_publish(batch_output.new_seq_lens)

        if logits_output.hidden_states is None:
            raise RuntimeError(
                "DSpark requires target aux hidden capture for prefill, but got None. "
                "Make sure the target model has DFlash layers-to-capture configured."
            )
        # Must inject before prefill returns: the scheduler may update radix
        # afterward, invalidating out_cache_loc.
        device = placement.positions.device
        draft_pool = self._kv_injector.draft_model_runner.token_to_kv_pool
        if (
            getattr(draft_pool, "swa_valid_from", None) is not None
            and batch.encoder_swa_reset is not None
        ):
            # A newly placed request's ring holds nothing below its cached prefix.
            placed = [i for i, reset in enumerate(batch.encoder_swa_reset) if reset]
            if placed:
                # Pinned copies and a device gather: a list index or a pageable
                # copy here would wait for the whole target forward.
                placed_rows = async_h2d(placed, dtype=torch.int64, device=device)
                valid_from = async_h2d(
                    [batch.prefix_lens[i] for i in placed],
                    dtype=torch.int64,
                    device=device,
                )
                draft_pool.set_swa_valid_from(
                    batch.req_pool_indices.index_select(0, placed_rows), valid_from
                )
        # Inject under the draft's TP placement, like the draft and decode paths.
        with self._draft_context():
            self._kv_injector.inject_prefill(
                placement,
                target_hidden=logits_output.hidden_states,
                token_indices=logits_output.hidden_states_token_indices,
                target_hidden_is_projected=target_hidden_is_projected,
            )
        self._on_prefill_target_hidden(batch, logits_output.hidden_states)
        # Avoid copying large hidden-state buffers to CPU in overlap scheduling.
        logits_output.hidden_states = None
        logits_output.hidden_states_token_indices = None

        batch_output.next_draft_input = make_next_draft_input(
            bonus_tokens=next_token_ids,
            new_seq_lens=new_seq_lens,
            vocab_size=self._vocab_size,
        )
        return batch_output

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
        if not (
            self._draft_is_moe
            and get_parallel().attn_dp_enabled
            and batch.global_num_tokens is not None
            and self._verify_planner.is_compact_mode
        ):
            return None
        return dp_global_verify_tier_num_tokens(
            global_tier_num_tokens=batch.global_spec_verify_tier_num_tokens
        )

    def _decode_idle_result(
        self,
        *,
        on_publish,
    ) -> GenerationBatchResult:
        next_draft_input = make_next_draft_input(
            bonus_tokens=torch.empty((0,), device=self.device, dtype=torch.int64),
            new_seq_lens=torch.empty((0,), device=self.device, dtype=torch.int64),
            vocab_size=self._vocab_size,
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
        )

    def _stage_target_verify_metadata(
        self, *, batch: ScheduleBatch, verify_window, seq_lens_cpu
    ) -> None:
        """Right after the draft graph's launch; the sources are the tensors the verify
        batch uses, and the side stream waits only for the head (_verify_inputs_ready)."""
        target_runner = self.target_worker.model_runner.decode_cuda_graph_runner
        if target_runner is None:
            return
        target_runner.stage_verify_metadata_early(
            seq_lens=batch.seq_lens,
            req_pool_indices=batch.req_pool_indices,
            out_cache_loc=verify_window.verify_cache_loc,
            positions=verify_window.positions_2d.reshape(-1),
            max_seq_len=(
                int(seq_lens_cpu.max())
                if seq_lens_cpu is not None and seq_lens_cpu.numel() > 0
                else None
            ),
            after=self._verify_inputs_ready,
        )

    def _forward_decode(
        self,
        batch: ScheduleBatch,
        on_publish,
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
            if self._draft_is_moe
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
                if self._draft_is_moe:
                    self._proposer.run_idle_participation(batch)
                if coordination_plan is not None:
                    coordination_plan.apply(
                        batch, "target", rank, local_only=target_local_only
                    )
                self._verify_executor.run_idle_participation(
                    batch=batch, idle_layout=self._idle_verify_ragged_layout(batch)
                )
            return self._decode_idle_result(on_publish=on_publish)

        batch.seq_lens.record_stream(
            torch.get_device_module(self.device).current_stream()
        )
        bs = len(batch.seq_lens)
        device = self.device
        prefix_lens = batch.seq_lens

        self._observers.begin_step()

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
        )
        if self._verify_inputs_ready is not None:
            # The verify's inputs are final here; the early metadata waits for this.
            self._verify_inputs_ready.record()

        sampling_info = batch.sampling_info
        facts = batch.sampling_info.facts
        # Simulated acceptance overrides num_correct_drafts; the bonus is drawn at that
        # row with the request's sampling params. SGLANG_SIMULATE_ACC_GREEDY also runs
        # the draft and accept greedy, on a greedy stand-in for the batch's info.
        simulate_bonus_sampling_info = None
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
        if self._sim_draw_ahead:
            self._begin_simulated_step_ahead(
                bs=bs, simulate_bonus_sampling_info=simulate_bonus_sampling_info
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
        if self._verify_inputs_ready is not None:
            self._stage_target_verify_metadata(
                batch=batch,
                verify_window=verify_window,
                seq_lens_cpu=window_seq_lens_cpu,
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
            and proposal.folded
            and self._verify_planner.mode_value in ("static", "compact")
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
        if not self._sim_draw_ahead:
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
                )
            else:
                if self._verify_epilogue is not None:
                    self._begin_non_compact_verify(bs, layout, fold_eligible)
                target_verify = self._verify_executor.run_non_compact(
                    batch=batch,
                    draft_input=draft_input,
                    verify_ids_2d=verify_ids_2d,
                    verify_window=verify_window,
                    # Only the folded greedy accept reads no full logits.
                    keep_vocab_shard=fold_eligible and not batch.return_logprob,
                )
                hidden_strided = None
        logits_output = target_verify.logits_output
        can_run_cuda_graph = target_verify.can_run_cuda_graph
        epilogue = self._verify_executor.verify_epilogue
        folded_accept = (
            fold_eligible
            and can_run_cuda_graph
            and (
                run_compact
                or (
                    self._verify_planner.mode_value == "static"
                    and target_verify.replayed_static_epilogue
                )
            )
        )
        want_sampling_graph = (
            not folded_accept
            and can_run_cuda_graph
            and (not run_compact or self._full_verify_sampling_graph_enabled())
            and self._sampling_graph_eligible(
                proposal_folded=proposal.folded,
                sampling_info=sampling_info,
                facts=facts,
                simulate_bonus_sampling_info=simulate_bonus_sampling_info,
            )
        )
        deferred_grammar_mask = None
        grammar_only_defer = (
            want_sampling_graph
            and self._full_verify_sampling_graph_enabled()
            and facts.grammar
            and not (
                facts.penalties
                or facts.logit_bias
                or facts.watermark
                or facts.custom_logit_processor
                or facts.sanitize
            )
            and host_tree is not None
            and logits_output.next_token_logits is not None
        )
        pre_adjust_sampling_info = sampling_info
        if grammar_only_defer:
            maybe_detect_nan(logits_output.next_token_logits, "verify: model logits")
            maybe_detect_inf(logits_output.next_token_logits, "verify: model logits")
            if self.target_worker.sampling_barrier is not None:
                self.target_worker.sampling_barrier()
            built_grammar_mask = build_verify_grammar_mask(
                grammars=batch.sampling_info.grammars,
                tree=host_tree,
                vocab_size=batch.sampling_info.vocab_size,
                device=logits_output.next_token_logits.device,
            )
            target_logits = logits_output.gather_vocab_shard()
            if (
                built_grammar_mask is not None
                and built_grammar_mask.vocab_mask.dtype == torch.int32
            ):
                deferred_grammar_mask = built_grammar_mask
            elif built_grammar_mask is not None:
                built_grammar_mask.apply(target_logits)
        else:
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
        if (
            self._target_logits_processor is not None
            and logits_output.next_token_logits is None
            and not folded_accept
        ):
            raise RuntimeError(
                "DSpark verify dropped the vocab-shard logits of an unfolded accept."
            )
        replayed_graph_key = getattr(target_verify, "replayed_graph_key", None)
        region_accept = None
        if want_sampling_graph and sampling_info is pre_adjust_sampling_info:
            if simulate_bonus_sampling_info is not None:
                epilogue.begin_sim_bonus(
                    bs, simulate_bonus_sampling_info.temperatures[:bs]
                )
            elif (
                epilogue is not None
                and epilogue.simulated_num_correct_drafts is not None
            ):
                epilogue.begin_sim_bonus(bs, None)
            region_accept = self._sampling_accept_graph.run(
                bs=bs,
                target_logits=target_logits,
                replayed_graph_key=replayed_graph_key,
                sampling_info=sampling_info,
                reqs=batch.reqs,
                grammar_vocab_mask=(
                    None
                    if deferred_grammar_mask is None
                    else deferred_grammar_mask.vocab_mask
                ),
                run_compact=run_compact,
                has_cutoff=(layout is not None),
                candidates_2d=verify_ids_2d,
            )
        if (
            deferred_grammar_mask is not None
            and region_accept is None
            and target_logits is not None
        ):
            deferred_grammar_mask.apply(target_logits)

        # The accept and its commits ran in a graph: the verify graph's fold or the
        # sampling-accept region replayed right after it.
        graph_accept = folded_accept or region_accept is not None
        if folded_accept:
            # Folded greedy accepts need no logits-editing stage, so commit never cuts them.
            assert not facts.edits_logits
        elif region_accept is not None:
            # Region accepts exclude watermark and custom logit processors, so commit
            # never cuts them or replaces sampling_info.
            assert not facts.watermark and not facts.custom_logit_processor
        if folded_accept and epilogue is not None:
            if run_compact:
                packed_bs = epilogue.compact_bs_by_key.get(replayed_graph_key, bs)
            else:
                replayed_io = epilogue.static_io_by_key.get(replayed_graph_key)
                packed_bs = (
                    int(replayed_io.candidates.shape[0])
                    if replayed_io is not None
                    else bs
                )
            epilogue.note_packed_result(packed_bs=packed_bs)
        elif not graph_accept and epilogue is not None:
            epilogue.clear_packed_result()
        if region_accept is not None:
            accept = region_accept
        else:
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
                reqs=batch.reqs,
            )
        accept = verify.commit(accept, logits_output=logits_output)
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
        if graph_accept and self._deferred_draft_kv is not None:
            self._deferred_draft_kv.note_staged(batch.reqs)
        engram_in_graph = (
            folded_accept and not run_compact and epilogue.folds_engram_commit
        ) or (
            region_accept is not None and self._sampling_accept_graph.committed_engram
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
            next_token_logits=logits_output.next_token_logits,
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
            run_compact=run_compact, folded_accept=graph_accept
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

        folded_commit = graph_accept and (
            epilogue.folds_commit if run_compact else epilogue.folds_static_commit
        )
        # Consume in this step: every decode graph size shares one aux output,
        # which the next target forward overwrites (resolve_aux_hidden_states_width).
        if not folded_commit:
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
                    target_verify=target_verify,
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
            vocab_size=self._vocab_size,
        )
        if relay is not None:
            relay.published_bonus = next_draft_input.bonus_tokens
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=accept.tokens.reshape(-1),
            accept_lens=accept.accept_lens,
            block_accept_lens=self._block_accept_lens(
                accept=accept, folded_accept=graph_accept, bs=bs
            ),
            cap_lens=(
                layout.verify_lens.to(torch.int32) if layout is not None else None
            ),
            can_run_cuda_graph=can_run_cuda_graph,
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=int(self.verify_num_draft_tokens),
            new_seq_lens=accept.new_seq_lens,
            persistent_result_copy_owner=epilogue if graph_accept else None,
            extra_keep_alive_refs=[target_verify.verify_forward_batch],
        )

    def _begin_non_compact_verify(
        self, bs: int, layout: Optional[RaggedVerifyLayout], fold_eligible: bool
    ) -> None:
        epilogue = self._verify_epilogue
        if self._verify_planner.mode_value == "static":
            epilogue.begin_static_step(bs, fold_eligible)
        elif layout is not None and bs <= epilogue.max_bs:
            epilogue.begin_step(layout.verify_lens, armed=False)
        else:
            # A live request without a cutoff verifies the entire block. The
            # sampling region has its own commit gate. Idle/oversize steps
            # are disarmed by begin_static_step.
            epilogue.begin_static_step(bs, False)

    def _full_verify_sampling_graph_enabled(self) -> bool:
        cached = getattr(self, "_full_verify_sampling_graph", None)
        if cached is not None:
            return bool(cached)
        return _env_opt_in(
            "SGLANG_OPT_DSV41_FULL_VERIFY_SAMPLING_GRAPH",
            default=dsv41_sm90_on("decode"),
        )

    def _sampling_graph_eligible(
        self,
        *,
        proposal_folded: bool,
        sampling_info,
        facts,
        simulate_bonus_sampling_info,
    ) -> bool:
        """Whether ``DsparkSamplingAcceptGraph`` can execute this verify step."""
        if (
            self._sampling_accept_graph is None
            or not proposal_folded
            or sampling_info is None
            # Captured sampling parameters carry no per-request RNG seeds.
            or facts.seeded
            or getattr(sampling_info, "sampling_seeds", None) is not None
        ):
            return False
        if not self._full_verify_sampling_graph_enabled():
            return (
                self._verify_planner.mode_value == "static"
                and not sampling_info.facts.any_greedy
                and not sampling_info.facts.truncates
                and not facts.edits_logits
                and (
                    simulate_bonus_sampling_info is None
                    or simulate_bonus_sampling_info is sampling_info
                )
            )
        if self._verify_planner.mode_value not in ("static", "cap-accept", "compact"):
            return False
        if facts.watermark or facts.custom_logit_processor:
            return False
        if sampling_info.facts.truncates and getattr(self, "_sharded_accept", False):
            return False
        if simulate_bonus_sampling_info is not None and (
            simulate_bonus_sampling_info is not sampling_info
            or sampling_info.facts.truncates
        ):
            return False
        return True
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

    def _begin_simulated_step_ahead(self, *, bs: int, simulate_bonus_sampling_info):
        """Issued before the draft launch (neither write depends on it); a step that
        turns out not fold-eligible ignores the sim bonus buffers."""
        executor = self._verify_executor
        executor.begin_simulated_step()
        epilogue = executor.verify_epilogue
        if epilogue is not None and epilogue.simulate_fold:
            epilogue.begin_sim_bonus(
                bs,
                (
                    None
                    if simulate_bonus_sampling_info is None
                    else simulate_bonus_sampling_info.temperatures[:bs]
                ),
            )
        self.num_sim_draws_ahead += 1
        if self.num_sim_draws_ahead == 1:
            logger.info(
                "Simulated acceptance drawn ahead of the draft launch (first step)."
            )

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
        )

    def get_confidence_budget_prepare(self):
        if not self._hosts_draft:
            return None
        return self._verify_planner.confidence_budget_prepare()
