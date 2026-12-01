import functools
import logging
import math
import os
import time
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch

from sglang.kernels.ops.memory.small_copy import try_small_copy
from sglang.kernels.ops.speculative.cache_locs import (
    assign_extend_cache_locs_func,
    rebuild_compact_draft_req_to_token_func,
)
from sglang.kernels.ops.speculative.dflash import (
    _compute_dflash_accept_bonus_triton_unchecked,
    _prepare_dflash_draft_block_unchecked,
    _prepare_dflash_mamba_commit,
    compute_dflash_correct_drafts_and_bonus,
    dflash_chain_accept_indices,
    dflash_commit_block,
)
from sglang.kernels.ops.speculative.dspark.dspark_accept import (
    AcceptGreedy,
    accept_sampling,
)
from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.kimi_k31_dflash_binding import (
    bind_dflash_runtime,
)
from sglang.srt.layers.dp_attention import get_dp_tp_group
from sglang.srt.layers.layernorm_sp import is_muse_spark_architecture
from sglang.srt.layers.logits_processor import (
    LogitsProcessor,
    LogitsProcessorOutput,
    should_apply_lm_head_quant_method,
)
from sglang.srt.lora.layers import unwrap_lora_layer
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.allocation import assign_req_to_token_pool_func
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
from sglang.srt.mem_cache.memory_pool import (
    KVWriteLoc,
    layer_window_locs,
)
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    compute_position,
    enable_num_token_non_padded,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.model_runner import SamplingPrewarmResult
from sglang.srt.model_executor.runner_utils.pool import (
    disable_graph_pool_borrow,
    graph_pool_borrow_enabled,
)
from sglang.srt.model_loader.weight_utils import get_pp_stage_load_group
from sglang.srt.models.dflash import DFlashMLAAttention
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_memory,
    get_parallel,
    get_schedule,
    get_spec,
    mamba_track_grid,
)
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_pipeline import VerifyStep
from sglang.srt.sampling.verify_accept import VerifyAccept
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker, HiCacheDraftPlan
from sglang.srt.speculative.dflash_dp import gather_draft_embedding
from sglang.srt.speculative.dflash_draft_l2_prefetch import (
    DraftL2Prefetch,
    draft_l2_prefetch_tensors,
)
from sglang.srt.speculative.dflash_draft_ring import (
    DFlashDraftKVRing,
    draft_kv_ring_is_paged,
    draft_kv_ring_rows_per_req_from_config,
)
from sglang.srt.speculative.dflash_draft_window_ring import DFlashDraftWindowRing
from sglang.srt.speculative.dflash_fused_aux_store import (
    FusedAuxStore,
    r5b_check_rounds,
    r5b_parts,
)
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_round_graphs import DFlashRoundGraphs
from sglang.srt.speculative.dflash_utils import (
    _get_or_create_chain_verify_buffers,
    apply_dflash_simulated_acceptance,
    can_dflash_use_fused_qkv_proj,
    compute_dflash_sampling_correct_drafts_and_bonus,
    get_dflash_attention_sliding_window_size,
    is_dense_head_weight,
    is_dflash_sampling_verify_available,
    parse_dflash_draft_config,
)
from sglang.srt.speculative.domino_corrector import (
    CorrectorContext,
    CorrectorDraftSampler,
)
from sglang.srt.speculative.domino_utils import (
    domino_greedy_rollout,
    validate_domino_runtime,
)
from sglang.srt.speculative.draft_parallel import (
    model_draft_parallel_spec,
    resolve_draft_parallel_layout,
)
from sglang.srt.speculative.draft_worker_common import (
    build_block_pos_offsets,
    build_draft_tp_worker,
    make_draft_block_spec_info,
    make_draft_input_v2,
    make_draft_sampler_capture_hook,
)
from sglang.srt.speculative.dspark_components.dspark_draft import resolve_greedy_mask
from sglang.srt.speculative.dspark_components.dspark_observability import (
    DecodeStepObservation,
    DsparkInfoDumper,
    resolve_enabled_components,
)
from sglang.srt.speculative.dspark_components.dspark_planner import (
    DSparkVerifyPlanner,
    VerifyWindow,
)
from sglang.srt.speculative.dspark_components.dspark_verify import (
    TargetVerifyExecutor,
)
from sglang.srt.speculative.lilicorr_utils import (
    build_lilicorr_draft_sampler,
    propose_lilicorr_block,
    publish_anchor,
    resolve_sampling_enabled,
    target_input_embeddings,
)
from sglang.srt.speculative.online_acceptance_estimator import (
    OnlineAcceptanceEstimator,
)
from sglang.srt.speculative.ragged_verify import (
    RaggedVerifyLayout,
    RaggedVerifyMode,
    read_ragged_verify_mode,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_sampling_mask import (
    SpeculativeSamplingMaskCapture,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.srt.speculative.verify_row_shard import (
    gather_full_logits,
    gather_request_values,
    local_forced_row_argmax,
    local_greedy_predict,
    row_shard_enabled,
    selector_sampling_accept_local,
)
from sglang.srt.speculative.spec_utils import (
    SIMULATE_ACC_LEN,
    SIMULATE_ACC_METHOD,
    SIMULATE_ACC_TOKEN_MODE,
    GrammarTree,
    check_simulate_acc_token_mode,
    draft_pp_context,
    draft_tp_context,
    sample_simulated_acc_len,
    simulated_acc_len_generator,
)
from sglang.srt.utils import (
    async_h2d,
    is_cuda,
    is_gfx95_supported,
    is_hip,
    is_npu,
    is_xpu,
)

_is_npu = is_npu()


if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.dflash_mla_ctx import MlaContextKV

logger = logging.getLogger(__name__)

_FusedKVMaterializeHelper = None


def _get_fused_kv_materialize_helper():
    global _FusedKVMaterializeHelper
    if _FusedKVMaterializeHelper is None:
        from sglang.kernels.ops.speculative.fused_kv_materialize import (
            FusedKVMaterializeHelper,
        )

        _FusedKVMaterializeHelper = FusedKVMaterializeHelper
    return _FusedKVMaterializeHelper


def _unit_scale_on_hip(scale):
    """ROCm: a missing draft KV scale becomes 1.0, which takes the fused fp8 write (bit-exact
    with the eager saturating cast it replaces); other platforms keep None."""
    return 1.0 if scale is None and is_hip() else scale


class _DflashDraftSampler:
    """Capture-safe greedy argmax over the target LM head, run inside the draft
    cuda graph so the draft sampling is captured and counted in fwd_occupancy.
    DFLASH's draft has no head of its own; it borrows the target `lm_head`.

    tp=1: plain argmax over the local (full) vocab shard.
    tp>1: per-rank shard (max, global id) -> all-gather -> first-max select.
    Tie resolution is bit-exact vs a full-vocab argmax: ranks own contiguous
    ascending vocab shards and torch.argmax returns the FIRST max index.
    No added-vocab support (the builder bails to eager in that case).
    """

    def __init__(
        self, *, weight, block_size, num_org, org_vocab_start, max_bs, tp_group=None
    ):
        self.weight = weight
        self.block_size = int(block_size)
        self.num_org = int(num_org)
        self.org_vocab_start = int(org_vocab_start)
        self.tp_group = tp_group
        self.tp_size = int(tp_group.world_size) if tp_group is not None else 1
        max_tokens = int(max_bs) * (self.block_size - 1)
        device = weight.device
        self.out = torch.empty((max_tokens,), dtype=torch.int64, device=device)
        if self.tp_size > 1:
            # Static buffers (fixed addresses) keep the in-graph select replay-safe.
            self.local_max = torch.empty(
                (max_tokens,), dtype=weight.dtype, device=device
            )
            self.local_arg = torch.empty(
                (max_tokens,), dtype=torch.int64, device=device
            )
            self.gathered_max = torch.empty(
                (self.tp_size * max_tokens,), dtype=weight.dtype, device=device
            )
            self.gathered_ids = torch.empty(
                (self.tp_size * max_tokens,), dtype=torch.int64, device=device
            )
            self.best_rank = torch.empty(
                (1, max_tokens), dtype=torch.int64, device=device
            )
            self.selected_ids = torch.empty(
                (1, max_tokens), dtype=torch.int64, device=device
            )

    def __call__(self, hidden_states, input_ids=None):
        # draft tokens are block positions 1: (pos 0 is the seeded bonus token)
        bs = hidden_states.shape[0] // self.block_size
        hs = hidden_states.view(bs, self.block_size, -1)[:, 1:, :].reshape(
            -1, hidden_states.shape[-1]
        )
        if hs.dtype != self.weight.dtype:
            hs = hs.to(self.weight.dtype)
        n = hs.shape[0]
        logits = torch.matmul(hs, self.weight[: self.num_org].T)
        if self.tp_size == 1:
            tokens = torch.argmax(logits, dim=-1).to(torch.long)
            if self.org_vocab_start:
                tokens += self.org_vocab_start
            self.out[:n].copy_(tokens)
            return
        local_max = self.local_max[:n]
        local_arg = self.local_arg[:n]
        torch.max(logits, dim=-1, out=(local_max, local_arg))
        if self.org_vocab_start:
            local_arg.add_(self.org_vocab_start)
        gathered_max = self.gathered_max[: self.tp_size * n]
        gathered_ids = self.gathered_ids[: self.tp_size * n]
        self.tp_group.all_gather_into_tensor(gathered_max, local_max)
        self.tp_group.all_gather_into_tensor(gathered_ids, local_arg)
        best_rank = self.best_rank[:, :n]
        torch.argmax(gathered_max.view(self.tp_size, n), dim=0, out=best_rank[0])
        selected = self.selected_ids[:, :n]
        torch.gather(gathered_ids.view(self.tp_size, n), 0, best_rank, out=selected)
        self.out[:n].copy_(selected.view(-1))


def _commit_accept(candidates, accept_len, bonus_tokens):
    """The committed block: drafted tokens shifted left, the bonus at the accept
    boundary. Returns it with the commit lengths."""
    out_tokens = torch.empty_like(candidates, dtype=torch.int64)
    out_tokens[:, :-1].copy_(candidates[:, 1:])
    out_tokens[:, -1].fill_(0)
    out_tokens.scatter_(1, accept_len.to(torch.int64)[:, None], bonus_tokens[:, None])
    return out_tokens, accept_len.to(torch.int32) + 1


def _resolve_dflash_embedding_module(draft_model, target_model):
    if getattr(draft_model, "is_nemotron_35_draft", False):
        embed_module = draft_model.get_input_embeddings()
        if embed_module is None:
            raise RuntimeError(
                "Nemotron 3.5 DFLASH draft requires its checkpoint embedding."
            )
        return embed_module
    return target_model.get_input_embeddings()


def _is_all_greedy(sampling_info) -> bool:
    return sampling_info is None or sampling_info.is_all_greedy


def _verify_logits_unadjusted(sampling_info) -> bool:
    """No stage edits or reads a verify row before the accept (grammar is
    checked on the batch)."""
    return not (
        sampling_info.has_custom_logit_processor
        or sampling_info.step_penalties is not None
        or sampling_info.logit_bias is not None
        or sampling_info.sampling_mask_batch_indices is not None
    )


def _selector_lattice(draft_model, pred_hidden, anchor_token_ids):
    # Row 0 is the anchor, unless shift_label: then row i drafts token i + 1.
    pred_hidden = pred_hidden[:, :-1] if draft_model.shift_label else pred_hidden[:, 1:]
    # Flattened to [N, H] and viewed back because the radix top-k kernel is 2D.
    bs, num_pred = pred_hidden.shape[0], pred_hidden.shape[1]
    candidate_ids, unary_logits = draft_model.compute_candidates(
        pred_hidden.reshape(-1, pred_hidden.shape[-1])
    )
    candidate_ids = candidate_ids.view(bs, num_pred, -1)
    return candidate_ids, draft_model.candidate_selector.build_lattice(
        candidate_ids=candidate_ids,
        unary_logits=unary_logits.view(bs, num_pred, -1),
        hidden_states=pred_hidden,
        anchor_token_ids=anchor_token_ids,
    )


def _walked_confidence(
    estimator,
    *,
    candidate_ids,
    scores,
    tokens,
    temperatures,
    greedy_mask,
    features_out=None,
    predictions_out=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(feature, conditional acceptance probability) of each draft token, both
    [bs, block_size - 1]. The feature scores the selector row the walk drew the
    token from, at the request's temperature (1 for a greedy row), never the
    token itself. The walk is recovered by matching each token against its
    slot's candidates, which are distinct vocabulary ids (a top-k)."""
    path = (candidate_ids == tokens.unsqueeze(-1)).int().argmax(dim=-1)
    rows = scores[:, 1:].gather(
        2, path[:, :-1, None, None].expand(-1, -1, 1, scores.shape[-1])
    )[:, :, 0]
    return estimator.predict(
        logits=torch.cat((scores[:, :1, 0], rows), dim=1),
        temperatures=temperatures.masked_fill(greedy_mask, 1.0),
        features_out=features_out,
        predictions_out=predictions_out,
    )


class _SelectorDraftSampler:
    """Selector decode folded into the draft cuda graph.

    On sampling-enabled backends, one captured graph serves both: it always walks
    the sampling path, and a static greedy_mask selects the argmax per row.
    """

    def __init__(
        self,
        *,
        draft_model,
        block_size,
        max_bs,
        device,
        sampling_enabled: bool,
        acceptance_estimator: Optional[OnlineAcceptanceEstimator] = None,
    ):
        self.draft_model = draft_model
        self.selector = draft_model.candidate_selector
        self.block_size = int(block_size)
        self.sampling_enabled = sampling_enabled
        max_bs, gamma, top_k = int(max_bs), self.block_size - 1, self.selector.top_k
        self.max_bs = max_bs
        self.out = torch.empty((max_bs * gamma,), dtype=torch.int64, device=device)
        # Written by the host before replay, or read after it; the addresses are
        # baked into the captured graph.
        self.temperatures = torch.ones((max_bs,), dtype=torch.float32, device=device)
        self.greedy_mask = torch.ones((max_bs,), dtype=torch.bool, device=device)
        self.uniforms = torch.empty((max_bs, gamma), dtype=torch.float32, device=device)
        self.candidate_out = torch.empty(
            (max_bs, gamma, top_k), dtype=torch.int64, device=device
        )
        self.q_out = torch.empty(
            (max_bs, gamma, top_k), dtype=torch.float32, device=device
        )
        # The verify planner's acceptance feature and confidence, when it
        # schedules a budget.
        self.acceptance_estimator = acceptance_estimator
        if acceptance_estimator is not None:
            self.feature_out = torch.empty(
                (max_bs, gamma), dtype=torch.float32, device=device
            )
            self.confidence_out = torch.empty_like(self.feature_out)

    def stage_sampling_params(self, *, bs: int, sampling_info) -> None:
        """Host-side refresh of the static sampling params; must run before the draft
        graph replay that consumes them."""
        if sampling_info is None or not self.sampling_enabled:
            self.temperatures[:bs].fill_(1.0)
            self.greedy_mask[:bs].fill_(True)
            return
        torch.clamp(
            sampling_info.temperatures.view(-1)[:bs].to(torch.float32),
            min=1e-5,
            out=self.temperatures[:bs],
        )
        self.greedy_mask[:bs].copy_(
            resolve_greedy_mask(
                bs=bs, sampling_info=sampling_info, device=self.greedy_mask.device
            )
        )

    def __call__(self, hidden_states, input_ids):
        bs = hidden_states.shape[0] // self.block_size
        block_ids = input_ids.view(bs, self.block_size)
        hs = hidden_states.view(bs, self.block_size, -1)
        candidate_ids, scores = _selector_lattice(self.draft_model, hs, block_ids[:, 0])
        # In-graph philox draw: each replay advances the generator and redraws.
        tokens, q_rows = self.selector.sample_path(
            candidate_ids=candidate_ids,
            scores=scores,
            uniforms=self.uniforms[:bs].uniform_(),
            temperatures=self.temperatures[:bs],
            greedy_mask=self.greedy_mask[:bs],
        )
        self.out[: tokens.numel()].copy_(tokens.reshape(-1))
        self.candidate_out[:bs].copy_(candidate_ids)
        self.q_out[:bs].copy_(q_rows)
        if self.acceptance_estimator is not None:
            _walked_confidence(
                self.acceptance_estimator,
                candidate_ids=candidate_ids,
                scores=scores,
                tokens=tokens,
                temperatures=self.temperatures[:bs],
                greedy_mask=self.greedy_mask[:bs],
                features_out=self.feature_out[:bs],
                predictions_out=self.confidence_out[:bs],
            )


class _DominoDraftSampler:
    """Capture-safe Domino rollout over a fixed-size draft block."""

    def __init__(
        self,
        *,
        target_embedding,
        lm_head_weight,
        prefix_gru,
        embed_proj,
        vocab_size,
        block_size,
        shift_label,
        max_bs,
        candidate_pool_size,
        tp_group=None,
        lm_head_org_vocab_start=0,
        lm_head_num_org=None,
        lm_head_num_org_padded=None,
    ):
        self.target_embedding = target_embedding
        self.lm_head_weight = lm_head_weight
        self.prefix_gru = prefix_gru
        self.embed_proj = embed_proj
        self.vocab_size = int(vocab_size)
        self.block_size = int(block_size)
        self.shift_label = bool(shift_label)
        self.candidate_pool_size = int(candidate_pool_size)
        self.tp_group = tp_group
        self.lm_head_org_vocab_start = int(lm_head_org_vocab_start)
        self.lm_head_num_org = lm_head_num_org
        self.lm_head_num_org_padded = lm_head_num_org_padded
        max_tokens = int(max_bs) * (self.block_size - 1)
        self.out = torch.empty(
            (max_tokens,), dtype=torch.int64, device=lm_head_weight.device
        )

    def __call__(self, hidden_states, input_ids=None):
        if input_ids is None:
            raise RuntimeError("Domino draft sampler requires block input_ids.")
        bs = hidden_states.shape[0] // self.block_size
        draft_hidden = hidden_states.view(bs, self.block_size, -1)
        bonus_tokens = input_ids.view(bs, self.block_size)[:, 0]
        proposals = domino_greedy_rollout(
            draft_hidden=draft_hidden,
            bonus_tokens=bonus_tokens,
            target_embedding=self.target_embedding,
            lm_head_weight=self.lm_head_weight,
            prefix_gru=self.prefix_gru,
            embed_proj=self.embed_proj,
            vocab_size=self.vocab_size,
            shift_label=self.shift_label,
            candidate_pool_size=self.candidate_pool_size,
            tp_group=self.tp_group,
            lm_head_org_vocab_start=self.lm_head_org_vocab_start,
            lm_head_num_org=self.lm_head_num_org,
            lm_head_num_org_padded=self.lm_head_num_org_padded,
            in_cuda_graph=True,
        )
        self.out[: bs * (self.block_size - 1)].copy_(proposals.reshape(-1))


class DFlashWorkerV2(BaseSpecWorker):
    """DFLASH speculative decoding worker (spec-v2).

    Drives both overlap and non-overlap scheduling, same as EAGLE: the
    scheduler runs it synchronously when overlap is disabled.
    """

    _hosts_draft: bool = True
    _runtime = None  # see kernel_plugins/nvidia/kimi_k31_dflash_binding.py
    # The rank-local window ring of a rank-local DFLASH window draft under DCP.
    draft_window_ring: Optional[DFlashDraftWindowRing] = None
    _verify_planner: Optional[DSparkVerifyPlanner] = None
    _aux_pending: bool = False
    _aux_inputs: Optional[Tuple[torch.Tensor, ...]] = None
    _aux_input_sets: Optional[dict] = None
    # The split aux append (_aux_project_decode / _aux_store_decode): its static
    # inputs, and this round's projection until its store.
    _aux_split_bufs: Optional[dict] = None
    # R5-B (dflash_fused_aux_store.py): the store's fused kernels per store key, the
    # reasons it declined (logged once each), and the parity checks still to run.
    _r5b_fused: Optional[dict] = None
    _r5b_declined: Optional[set] = None
    _r5b_store_on: bool = False
    _r5b_check_left: int = 0
    _r5b_check_stats: Optional[list] = None
    _aux_projected: Optional[tuple] = None
    corrector = None
    _use_round_graph: bool = False
    _round_graphs: Optional[DFlashRoundGraphs] = None

    @property
    def has_bound_runtime(self) -> bool:
        return self._runtime is not None

    def weight_update_runners(self) -> List[Tuple[str, "ModelRunner"]]:
        return [("draft", self.draft_model_runner)] if self._hosts_draft else []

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
        self._need_mamba_verify_commit = False
        self.page_size = get_schedule().page_size
        # Normalized in arg_groups.speculative_hook.handle_speculative_decoding.
        self.draft_window_size: Optional[int] = get_spec().speculative_draft_window_size
        self.use_compact_draft_cache = self.draft_window_size is not None
        self.device = target_worker.device
        self.draft_kv_ring: Optional[DFlashDraftKVRing] = None
        self.draft_window_ring = None

        self._warned_sampling_fallback = False
        self._warned_lilicorr_eager = False
        self._draft_probs_buf = None
        self._full_embed_gpu: Optional[torch.Tensor] = None
        # Under dp attention, peer DP ranks run different (idle) paths, so
        # spec broadcasts must stay within the attn-TP group.
        self._tp_sync = SpecTpSync(get_dp_tp_group())
        check_simulate_acc_token_mode()
        # The forced lengths overwrite accept_len after its broadcast, so every rank
        # draws them from the same server-seeded stream.
        self._simulated_acc_len_rng = (
            simulated_acc_len_generator(target_worker.random_seed)
            if SIMULATE_ACC_LEN > 0
            else None
        )

        # DP drafts use per-DP attention TP, independent of idle peers. CP
        # drafts use full TP without CP, including their backend and KV pool.
        self.draft_parallel_layout = resolve_draft_parallel_layout(
            model_draft_parallel_spec(
                target_worker.model_runner.spec_aux_config.draft_model_config,
                spec_algorithm=target_worker.model_runner.spec_algorithm,
            ),
            collapse_cp=True,
        )
        # Inside the draft scope the context answers the draft's narrowed rank.
        self._target_tp_rank = get_parallel().tp_rank
        # On a pipelined PD prefill only the last stage holds the draft: it gets the
        # aux hidden states on the PP proxy and sends the prompt's draft KV.
        self._hosts_draft = get_parallel().pp_group.is_last_rank
        if not self._hosts_draft:
            self._draft_worker = None
            self.draft_model_runner = None
            self.draft_model = None
            return
        # The earlier stages returned above: the load must join no all-rank collective.
        load_group = get_pp_stage_load_group()
        with draft_pp_context(), draft_tp_context(self.draft_parallel_layout):
            bundle = build_draft_tp_worker(
                server_args=server_args,
                gpu_id=gpu_id,
                nccl_port=nccl_port,
                target_model_config=target_worker.model_runner.model_config,
                algo_label="DFLASH",
                random_seed=target_worker.random_seed,
                load_group=load_group,
            )
        self._draft_worker = bundle.draft_worker
        self.draft_model_runner = bundle.draft_model_runner
        self._draft_compact_page_size = self._compact_draft_alignment_for_backend(
            self.page_size,
            bundle.resolved_attention_backend,
            target_worker.model_runner.model_config.hf_config.architectures,
        )
        self._draft_sampler = None
        self.draft_model = bundle.draft_model
        self.selector = self.draft_model.candidate_selector
        # Ascend keeps selector proposal aligned with its greedy-only verify path.
        self._selector_sampling_enabled = not _is_npu
        self.lilicorr = self.draft_model.lilicorr
        # The sampled commit rides the selector's accept path.
        self._lilicorr_sampling_enabled = self.lilicorr is not None and (
            resolve_sampling_enabled(device_supported=self._selector_sampling_enabled)
        )
        self._lilicorr_anchor: Optional[torch.Tensor] = None
        draft_config = parse_dflash_draft_config(
            draft_hf_config=self.draft_model_runner.model_config.hf_config
        )
        self.corrector = getattr(self.draft_model, "corrector", None)
        self.corrector_context: Optional[CorrectorContext] = None
        self._corrector_sampler: Optional[CorrectorDraftSampler] = None
        # No transfer carries the corrector's window: on a PD decode server it
        # starts at a request's first decode position.
        self._corrector_cold_start = (
            self.corrector is not None and get_disagg().disaggregation_mode == "decode"
        )
        self._is_domino = draft_config.is_domino
        if get_parallel().attn_dp_enabled and not _is_npu:
            if (
                self._is_domino and self.corrector is None
            ) or self.lilicorr is not None:
                raise ValueError(
                    "DFLASH with dp attention supports plain DFlash, DFlash2 and "
                    "transformer-corrector drafts; Domino GRU and LiLiCorr heads "
                    "are not supported."
                )
        self.domino_candidate_pool_size = int(
            get_spec().speculative_domino_candidate_pool_size
        )
        # A sampled proposal hands the accept its q over the candidate pool.
        self._corrector_sampling_enabled = (
            self.corrector is not None
            and self._selector_sampling_enabled
            and 0
            < self.domino_candidate_pool_size
            < int(self.model_runner.model_config.vocab_size)
        )
        if self._is_domino:
            if self.domino_candidate_pool_size < 0:
                raise ValueError(
                    "--speculative-domino-candidate-pool-size must be non-negative, "
                    f"got {self.domino_candidate_pool_size}."
                )
            target_model = self.target_worker.model_runner.model
            target_embedding = target_model.get_input_embeddings()
            lm_head = getattr(target_model, "lm_head", None)
            prefix_gru = getattr(self.draft_model, "prefix_gru", None)
            embed_proj = getattr(self.draft_model, "embed_proj", None)
            if (
                lm_head is None
                or embed_proj is None
                or (self.corrector is None and prefix_gru is None)
            ):
                raise ValueError(
                    "DFLASH Domino requires target lm_head and loaded Domino projector modules."
                )
            # Under dp attention the head is sharded over the draft's attention TP.
            with draft_tp_context(self.draft_parallel_layout):
                validate_domino_runtime(
                    device=torch.device(self.device),
                    tp_size=int(get_parallel().tp_group.world_size),
                    tp_rank=int(get_parallel().tp_rank),
                    target_vocab_size=int(self.model_runner.model_config.vocab_size),
                    draft_vocab_size=int(
                        self.draft_model_runner.model_config.vocab_size
                    ),
                    hidden_size=int(self.draft_model.config.hidden_size),
                    target_embedding=target_embedding,
                    lm_head=lm_head,
                    prefix_gru=prefix_gru,
                    embed_proj=embed_proj,
                )
        self._block_verification = get_spec().speculative_use_block_verification
        if (
            self._block_verification
            and not self._corrector_sampling_enabled
            and (
                self._is_domino
                or (self.selector is None and not self._lilicorr_sampling_enabled)
            )
            and get_parallel().tp_rank == 0
        ):
            # A greedy draft is a point mass, where token-wise verification
            # already accepts every prefix with its target probability.
            logger.warning(
                "--speculative-use-block-verification has no effect for this DFLASH "
                "draft: it proposes greedy tokens, and block verification only "
                "differs from token-wise verification for sampled proposals."
            )
        if get_spec().speculative_num_draft_tokens is None:
            # Should not happen (ServerArgs should have inferred it), but keep a fallback.
            self.block_size = int(draft_config.resolve_block_size(default=16))
        else:
            self.block_size = int(get_spec().speculative_num_draft_tokens)
            model_block_size = draft_config.block_size
            if model_block_size is None:
                model_block_size = getattr(self.draft_model, "block_size", None)
            if model_block_size is not None and int(model_block_size) != int(
                self.block_size
            ):
                logger.warning(
                    "DFLASH block size mismatch: using speculative_num_draft_tokens=%s but draft config block_size=%s.",
                    self.block_size,
                    model_block_size,
                )
        self.draft_model.set_block_size(self.block_size)
        self.speculative_num_draft_tokens = int(self.block_size)
        if self._is_domino and self.block_size <= 1:
            raise ValueError(
                "DFLASH Domino requires speculative_num_draft_tokens > 1, "
                f"got {self.block_size}."
            )

        self._mask_token = draft_config.mask_token
        self._mask_token_id_override = draft_config.mask_token_id
        self._mask_token_id = self._resolve_mask_token_id(
            mask_token=self._mask_token,
            mask_token_id=self._mask_token_id_override,
        )
        target_model = self._target_worker.model_runner.model
        self._noise_embed_scale = (
            float(target_model.get_dflash_noise_embedding_scale())
            if hasattr(target_model, "get_dflash_noise_embedding_scale")
            else 1.0
        )
        self._maybe_merge_trained_mask_embedding()
        self._cache_full_embed_weight()
        if get_parallel().tp_rank == 0:
            logger.info(
                "Initialized DFLASH draft runner. attention_backend=%s, model=%s, block_size=%s, draft_window_size=%s, compact_cache=%s",
                bundle.resolved_attention_backend,
                self.draft_model.__class__.__name__,
                self.block_size,
                self.draft_window_size,
                self.use_compact_draft_cache,
            )
            if self._is_domino and self.corrector is None:
                logger.info(
                    "DFLASH Domino rollout enabled (BF16, TP=%s, block-shared candidate pool size=%s).",
                    int(get_parallel().tp_group.world_size),
                    self.domino_candidate_pool_size,
                )
            logger.info(
                "DFLASH draft runner ready. mask_token=%s, mask_token_id=%s, mask_token_id_override=%s, noise_embed_scale=%s",
                self._mask_token,
                self._mask_token_id,
                self._mask_token_id_override,
                self._noise_embed_scale,
            )

        self._block_pos_offsets = build_block_pos_offsets(
            length=self.block_size, device=self.device
        )
        self._draft_block_ids_buf: Optional[torch.Tensor] = None  # [cap_bs, block_size]
        self._draft_block_positions_buf: Optional[torch.Tensor] = (
            None  # [cap_bs, block_size]
        )
        self._draft_block_tokens_buf: Optional[torch.Tensor] = (
            None  # [cap_bs, block_size]
        )
        self._draft_verify_out_cache_loc_buf: Optional[torch.Tensor] = (
            None  # [cap_bs, block_size]
        )
        self._draft_block_end_buf: Optional[torch.Tensor] = None  # [cap_bs]
        self._selector_sample: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._draft_seq_lens_cpu_buf: Optional[torch.Tensor] = None  # [cap_bs] on CPU
        self._draft_block_spec_info = make_draft_block_spec_info(
            draft_token_num=int(self.block_size), device=self.device
        )
        self._draft_greedy_gathered_max_buf: Optional[torch.Tensor] = None
        self._draft_greedy_gathered_ids_buf: Optional[torch.Tensor] = None
        self._draft_greedy_gather_cap: int = 0
        self._draft_greedy_local_max_buf: Optional[torch.Tensor] = None
        self._draft_greedy_local_arg_buf: Optional[torch.Tensor] = None
        self._draft_greedy_local_cap: int = 0
        self._draft_greedy_best_rank_buf: Optional[torch.Tensor] = None
        self._draft_greedy_rank_index_buf: Optional[torch.Tensor] = None
        self._draft_greedy_selected_ids_buf: Optional[torch.Tensor] = None
        self._draft_greedy_index_cap: int = 0
        self._use_fused_kv_materialize = is_cuda() or is_hip() or is_xpu()
        self._fused_kv_helper: Optional[object] = None
        if self._use_fused_kv_materialize:
            self._init_fused_kv_helper()

        supports_gpu_triton = is_cuda() or is_hip() or is_xpu()
        self._use_triton_prepare_block = supports_gpu_triton
        self._use_triton_accept_bonus = supports_gpu_triton
        # The legacy compact-rebuild path host-syncs twice per step (masked
        # gather's implicit nonzero D2H + lengths.max().item()); keep it only
        # for platforms without GPU triton.
        self._use_triton_compact_rebuild = supports_gpu_triton
        self._accept_bonus_buffer_cap: int = 0
        self._accept_bonus_buffer_slot: int = 0
        self._accept_len_buf: Optional[torch.Tensor] = None
        self._commit_lens_bufs: List[torch.Tensor] = []
        self._bonus_id_bufs: List[torch.Tensor] = []
        self._out_tokens_bufs: List[torch.Tensor] = []
        self._new_seq_lens_bufs: List[torch.Tensor] = []
        self._sharded_greedy_logits = (
            is_hip() and envs.SGLANG_ROCM_MUSE_SHARDED_GREEDY_LOGITS.get()
        )
        self._target_logits_processor = self._defer_target_verify_gather()
        self._aux_graphs = {}
        self._mamba_commit_buffers = None
        self._use_commit_metadata = (
            is_cuda() and envs.SGLANG_OPT_DFLASH_COMMIT_METADATA.get()
        )
        self._use_aux_graph = (
            is_cuda()
            and get_exec().graph.cuda_graph_config.decode.backend != Backend.DISABLED
            and self.lilicorr is None
            and envs.SGLANG_OPT_DFLASH_AUX_GRAPH.get()
        )
        self._batched_small_copy = envs.SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY.get()
        # A megakernel's decode round (kimi_k31_dflash_binding.py), or None for the stock
        # one; built before the KV pools are sized, so its allocations come out of the KV
        # budget.
        self._runtime = bind_dflash_runtime(self, target_model)
        # Side stream only where KV frees wait on it (overlap scheduler, no unified
        # memory or HiCache), and beside a bound runtime only if it joins the aux.
        self._aux_overlap = (
            self._use_aux_graph
            and (self._runtime is None or "join_aux" in self._runtime.bindings)
            and envs.SGLANG_OPT_DFLASH_AUX_OVERLAP.get()
            and not get_schedule().disable_overlap_schedule
            and not get_memory().enable_unified_memory
            and not get_memory().enable_hierarchical_cache
        )
        self._aux_stream: Optional[torch.cuda.Stream] = None
        self._aux_done: Optional[torch.cuda.Event] = None
        if self._aux_overlap:
            logger.info("DFLASH aux graph runs on a side stream beside the draft prep")
        # The stock round's accept and KDA commit replay from per-batch-size graphs
        # (dflash_round_graphs.py); built on the first decode round, once the
        # target's decode graph batch sizes are known.
        self._use_round_graph = (
            is_cuda()
            and get_exec().graph.cuda_graph_config.decode.backend != Backend.DISABLED
            and self.lilicorr is None
            and envs.SGLANG_OPT_DFLASH_ROUND_GRAPH.get()
        )
        self._round_graphs: Optional[DFlashRoundGraphs] = None
        self._init_verify_planner()
        self._row_shard_logged = 0
        self._row_shard_seen: set = set()
        self._verify_row_shard = self._maybe_enable_verify_row_shard()

    def _maybe_enable_verify_row_shard(self) -> bool:
        """Row-shard the target-verify sampling over the attention-TP group (the
        LM head's dp-lm-head vocab shards). Must run before the graphs capture."""
        target_lp = self._target_logits_processor
        if (
            target_lp is None
            or not row_shard_enabled()
            or self._verify_planner is not None
            or self.lilicorr is not None
            or self._runtime is not None
            or not hasattr(target_lp, "enable_verify_row_shard")
        ):
            return False
        lm_head = unwrap_lora_layer(self.target_worker.model_runner.model.lm_head)
        shard_width = getattr(lm_head, "num_embeddings_per_partition", None)
        if shard_width is None:
            return False
        enabled = target_lp.enable_verify_row_shard(
            block_size=int(self.block_size), shard_width=int(shard_width)
        )
        if enabled and self._target_tp_rank == 0:
            logger.info(
                "DFLASH verify sampling row-sharded over attention TP %d: verify "
                "logits row all-to-all (shard width %d, block %d) replaces the vocab "
                "all-gather; each rank samples its own requests",
                get_parallel().attn_tp_size,
                int(shard_width),
                int(self.block_size),
            )
        return enabled

    def _row_shard_sampling_ok(self, batch: ScheduleBatch, sampling_info, layout) -> bool:
        """Whether this verify batch can sample on row-sharded logits (rank-uniform:
        reads only the batch every attention-TP rank shares)."""
        if layout is not None or batch.has_grammar or batch.return_logprob:
            return False
        # Penalties (step_penalties), bias, custom processors and sampling masks
        # edit or read full rows.
        if sampling_info is not None and not _verify_logits_unadjusted(sampling_info):
            return False
        if self._selector_sample is not None:
            return True
        # The stock non-selector sampling kernel reads full rows; greedy reads argmax.
        return _is_all_greedy(sampling_info) or not is_dflash_sampling_verify_available()

    def _accept_block_row_shard(
        self,
        *,
        local_logits: torch.Tensor,
        shard,
        candidates: torch.Tensor,
        sampling_info,
        draft_input,
        prefix_lens: torch.Tensor,
        bs: int,
    ):
        """``_accept_block`` on row-sharded verify logits: each attention-TP rank
        samples its own requests; the per-request results are all-gathered."""
        block_size = int(self.block_size)
        if self._selector_sample is None:
            target_predict = local_greedy_predict(local_logits, shard, bs)
            return self._accept_block(
                candidates=candidates,
                next_token_logits=None,
                sampling_info=sampling_info,
                draft_input=draft_input,
                prefix_lens=prefix_lens,
                bs=bs,
                target_predict=target_predict,
            )
        candidate_ids, q_rows = self._selector_sample
        accept_local, bonus_local, self._draft_probs_buf = (
            selector_sampling_accept_local(
                local_logits=local_logits,
                shard=shard,
                candidates=candidates,
                candidate_ids=candidate_ids,
                q_rows=q_rows,
                sampling_info=sampling_info,
                draft_input=draft_input,
                draft_probs_buf=self._draft_probs_buf,
                block_verification=self._block_verification,
            )
        )
        values = [accept_local, bonus_local]
        forced_commit_len = None
        sim_real = SIMULATE_ACC_LEN > 0 and SIMULATE_ACC_TOKEN_MODE == "real-draft-token"
        if SIMULATE_ACC_LEN > 0:
            # The round's one draw; apply_dflash_simulated_acceptance takes it.
            forced_commit_len = sample_simulated_acc_len(
                SIMULATE_ACC_LEN,
                SIMULATE_ACC_METHOD,
                block_size,
                generator=self._simulated_acc_len_rng,
            )
            if sim_real:
                values.append(
                    local_forced_row_argmax(
                        local_logits, shard, bs, forced_commit_len - 1
                    )
                )
        gathered = gather_request_values(torch.stack(values), shard, bs)
        accept_len = gathered[0].to(torch.int32)
        bonus = gathered[1].contiguous()
        cap_trim_lens = torch.zeros_like(accept_len)
        self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, accept_len)
        self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, bonus)
        out_tokens, commit_lens = _commit_accept(candidates, accept_len, bonus)
        new_seq_lens = None
        if SIMULATE_ACC_LEN > 0:
            new_seq_lens = apply_dflash_simulated_acceptance(
                candidates=candidates,
                target_predict=None,
                accept_len=accept_len,
                commit_lens=commit_lens,
                bonus=bonus,
                out_tokens=out_tokens,
                simulate_acc_len=SIMULATE_ACC_LEN,
                simulate_acc_method=SIMULATE_ACC_METHOD,
                simulate_acc_token_mode=SIMULATE_ACC_TOKEN_MODE,
                next_token_logits=None,
                generator=self._simulated_acc_len_rng,
                prefix_lens=prefix_lens,
                new_seq_lens=None,
                forced_commit_len=forced_commit_len,
                target_bonus_tokens=(gathered[2].contiguous() if sim_real else None),
            )
            cap_trim_lens = None
        return accept_len, commit_lens, bonus, out_tokens, new_seq_lens, cap_trim_lens

    def _round_graphs_for(self, bs: int) -> Optional[DFlashRoundGraphs]:
        """The round graphs if they serve a batch of ``bs``, else None (eager)."""
        if not self._use_round_graph:
            return None
        graphs = self._round_graphs
        if graphs is None:
            capture_bs = self.model_runner.decode_cuda_graph_capture_bs
            if not capture_bs:
                return None
            max_bs = min(
                max(capture_bs), self._prewarm_batch_size(int(self.block_size))
            )
            # Every accept input and output keeps its address across replays: size
            # the buffers the accept reuses for the largest batch before any capture.
            self._ensure_accept_bonus_buffers(max_bs)
            self._ensure_draft_block_buffers(max_bs)
            _get_or_create_chain_verify_buffers(
                bs=max_bs,
                draft_token_num=int(self.block_size),
                device=torch.device(self.device),
            )
            graphs = self._round_graphs = DFlashRoundGraphs(self, max_bs=max_bs)
            if get_parallel().tp_rank == 0:
                logger.info(
                    "DFLASH round graphs: accept and KDA commit replay from CUDA "
                    "graphs for bs 1..%d (aux graphs=%s, aux overlap=%s)",
                    max_bs,
                    self._use_aux_graph,
                    self._aux_overlap,
                )
        if not graphs.enabled or bs > graphs.max_bs:
            return None
        return graphs

    @property
    def _accept_graphable(self) -> bool:
        """Whether the accept may replay from a graph: no rank-0 broadcast of its
        decision (a collective the graph would capture) and the Triton commit."""
        return self._use_triton_accept_bonus and not any(
            self._tp_sync.enabled(site)
            for site in (
                SpecTpSyncSite.DFLASH_SELECTOR,
                SpecTpSyncSite.DFLASH_ACCEPT_SAMPLE,
                SpecTpSyncSite.DFLASH_ACCEPT_GREEDY,
            )
        )

    def _init_verify_planner(self) -> None:
        """Confidence-scheduled verify (SGLANG_RAGGED_VERIFY_MODE cap-accept or
        compact) on DSpark's verify planner and target-verify executor. DFLASH
        drafts have no confidence head: an online acceptance estimator scores
        each draft token from the selector row it was drawn from."""
        gamma = int(self.block_size) - 1
        mode = read_ragged_verify_mode()
        self._verify_planner: Optional[DSparkVerifyPlanner] = None
        self._verify_executor: Optional[TargetVerifyExecutor] = None
        self._acceptance_estimator: Optional[OnlineAcceptanceEstimator] = None
        # This step's acceptance feature and confidence of the drafts.
        self._draft_feature: Optional[torch.Tensor] = None
        self._draft_confidence: Optional[torch.Tensor] = None
        # Per-step records for sglang.benchmark.dspark_sps_profiler; off unless
        # SGLANG_DSPARK_ENABLE_SPS_RECORD or SGLANG_DSPARK_DEBUG_DUMP is set.
        self._info_dumper = DsparkInfoDumper(
            components=resolve_enabled_components(),
            gamma=gamma,
            verify_num_draft_tokens=int(self.block_size),
            attn_tp_rank=get_parallel().attn_tp_rank,
            device=self.device,
            mode_value=mode.value,
            sps_report_interval=envs.SGLANG_DSPARK_LOG_SPS_PRED_INTERVAL.get(),
        )
        if mode is RaggedVerifyMode.STATIC:
            return
        if (
            self.selector is None
            or self._is_domino
            or not self._selector_sampling_enabled
        ):
            raise ValueError(
                f"SGLANG_RAGGED_VERIFY_MODE={mode.value!r} with DFLASH needs a "
                "selector draft (DFlash2) on a backend with selector sampling: "
                "its verify budget is planned from the selector's candidate scores."
            )
        if get_parallel().attn_dp_enabled:
            raise ValueError(
                f"SGLANG_RAGGED_VERIFY_MODE={mode.value!r} with DFLASH does not "
                "support attention DP yet; use SGLANG_RAGGED_VERIFY_MODE=static."
            )
        self._verify_planner = DSparkVerifyPlanner(
            draft_model=self.draft_model,
            gamma=gamma,
            model_runner=self.model_runner,
            device=self.device,
            tp_rank=get_parallel().tp_rank,
            verify_num_draft_tokens=int(self.block_size),
            tp_sync=self._tp_sync,
            online_confidence=True,
        )
        if (
            SIMULATE_ACC_LEN > 0
            and SIMULATE_ACC_LEN != 1.0
            and not self._verify_planner.is_verify_all
        ):
            raise ValueError(
                "SGLANG_SIMULATE_ACC_LEN other than 1.0 can force an acceptance "
                f"past a planned verify length; got {SIMULATE_ACC_LEN} with "
                f"SGLANG_RAGGED_VERIFY_MODE={mode.value!r}."
            )
        self._verify_executor = TargetVerifyExecutor(
            target_worker=self._target_worker,
            gamma=gamma,
            verify_num_draft_tokens=int(self.block_size),
            model_runner=self.model_runner,
            tp_sync=self._tp_sync,
        )
        self._acceptance_estimator = OnlineAcceptanceEstimator(
            num_positions=gamma,
            device=self.device,
            log_rank=get_parallel().tp_rank == 0,
        )

    def get_confidence_budget_prepare(self):
        if self._verify_planner is None:
            return None
        return self._verify_planner.confidence_budget_prepare()

    def set_dspark_forced_budget_frac(self, frac: Optional[float]) -> None:
        if self._verify_planner is not None:
            self._verify_planner.set_forced_budget_frac(frac)

    def dump_info_records(self) -> Optional[dict]:
        dumped = self._info_dumper.dump()
        if dumped is not None:
            dumped["simulate_acc_len"] = (
                SIMULATE_ACC_LEN if SIMULATE_ACC_LEN > 0 else None
            )
        return dumped

    def clear_info_records(self) -> None:
        self._info_dumper.clear()

    def _defer_target_verify_gather(self) -> Optional[LogitsProcessor]:
        processors = [
            module
            for module in self.target_worker.model_runner.model.modules()
            if isinstance(module, LogitsProcessor)
        ]
        if len(processors) != 1:
            return None
        processors[0].defer_verify_gather = True
        return processors[0]

    def _can_skip_verify_logits(self, verify: VerifyStep) -> bool:
        """The accept reads only the target argmax: the vocab shards stay ungathered."""
        if verify.batch.return_logprob or verify.route.adjusts_logits:
            return False
        sampling_info = verify.batch.sampling_info
        if sampling_info is None:
            return self._selector_sample is None
        # A sampling mask is captured from the full target distribution.
        if sampling_info.sampling_mask_batch_indices is not None:
            return False
        if sampling_info.is_all_greedy:
            return self._selector_sample is None
        if not self._sharded_greedy_logits:
            return False
        # A sampling batch whose accept is the argmax anyway: a simulated acceptance
        # overrides it, and without a sampling verify kernel it falls back to greedy.
        return SIMULATE_ACC_LEN > 0 or (
            self._selector_sample is None and not is_dflash_sampling_verify_available()
        )

    @property
    def spec_v2_attn_backends(self) -> tuple:
        # Every attn backend a spec_v2 forward touches; consumed by
        # decide_needs_cpu_seq_lens to gate the seq_lens_cpu D2H.
        if not self._hosts_draft:
            return (self._target_worker.model_runner.attn_backend,)
        return (
            self._target_worker.model_runner.attn_backend,
            self.draft_model_runner.attn_backend,
        )

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
    ):
        if not self._hosts_draft:
            return
        # Without draft windowing, the draft worker aliases the target
        # request->token mapping and allocation state. With draft windowing
        # enabled, the draft worker keeps a private compact req->token table
        # over the same global KV index space, so radix-cache/prefix-hit KV
        # remains reusable while draft attention sees only the recent window.
        with draft_tp_context(self.draft_parallel_layout):
            self._draft_worker.alloc_memory_pool(
                memory_pool_config=memory_pool_config,
                req_to_token_pool=(
                    None if self.use_compact_draft_cache else req_to_token_pool
                ),
                token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            )
        if get_spec().speculative_dflash_draft_kv_ring:
            self._init_draft_kv_ring()
        if self._draft_attends_rank_local():
            self._init_draft_window_ring()
        if self.corrector is not None:
            self.corrector_context = CorrectorContext(
                self.corrector,
                pool=self.draft_model_runner.token_to_kv_pool,
                req_pool_rows=self.model_runner.req_to_token_pool.req_to_token.shape[0],
            )

    def _init_draft_kv_ring(self) -> None:
        parallel = get_parallel()
        dcp_size = parallel.attn_dcp_size
        pool = self.draft_model_runner.token_to_kv_pool
        draft_hf_config = self.draft_model_runner.model_config.hf_config
        req_to_token_rows = self.model_runner.req_to_token_pool.req_to_token.shape[0]
        self.draft_kv_ring = DFlashDraftKVRing(
            rows_per_req=draft_kv_ring_rows_per_req_from_config(draft_hf_config),
            dcp_size=dcp_size,
            req_to_token_rows=req_to_token_rows,
            device=self.device,
            window_left=get_dflash_attention_sliding_window_size(draft_hf_config),
            dcp_rank=parallel.attn_dcp_rank,
            pool=pool,
            page_size=(
                pool.page_size if draft_kv_ring_is_paged(draft_hf_config) else None
            ),
        )
        self.draft_kv_ring.warm_block_locs(req_to_token_rows, self.block_size)
        if parallel.tp_rank == 0:
            logger.info(
                "DFLASH draft KV ring: %d rows per request per rank (%d positions), "
                "%d req_to_token rows, draft pool %d rows.",
                self.draft_kv_ring.rows_per_req,
                self.draft_kv_ring.span,
                req_to_token_rows,
                pool.size,
            )

    def _draft_attends_rank_local(self) -> bool:
        from sglang.srt.configs.model_config import dflash_draft_attends_rank_local

        return dflash_draft_attends_rank_local(
            self.draft_model_runner.model_config.hf_config,
            get_parallel().attn_dcp_size,
        )

    def _init_draft_window_ring(self) -> None:
        from sglang.srt.distributed.parallel_state import get_dcp_group

        parallel = get_parallel()
        pool = self.draft_model_runner.token_to_kv_pool
        draft_hf_config = self.draft_model_runner.model_config.hf_config
        req_to_token_pool = self.draft_model_runner.req_to_token_pool
        req_to_token_rows = self.model_runner.req_to_token_pool.req_to_token.shape[0]
        self.draft_window_ring = DFlashDraftWindowRing(
            source_pool=pool,
            req_to_token=req_to_token_pool.req_to_token,
            req_to_token_rows=req_to_token_rows,
            window_left=get_dflash_attention_sliding_window_size(draft_hf_config),
            block_size=int(self.block_size),
            page_size=int(pool.page_size),
            dcp_size=parallel.attn_dcp_size,
            dcp_rank=parallel.attn_dcp_rank,
            dcp_group=get_dcp_group(),
            device=self.device,
        )
        self.draft_window_ring.ring.warm_block_locs(req_to_token_rows, self.block_size)
        if parallel.tp_rank == 0:
            logger.info(
                "DFLASH rank-local draft attention: window ring of %d rows per "
                "request (window %d + block %d), %d req_to_token rows, %d rows, "
                "%.3f GB per rank; draft pool %d rows (DCP %d, sharded).",
                self.draft_window_ring.rows_per_req,
                self.draft_window_ring.window_left + 1,
                int(self.block_size),
                req_to_token_rows,
                self.draft_window_ring.rows,
                self.draft_window_ring.nbytes() / (1 << 30),
                pool.size,
                parallel.attn_dcp_size,
            )

    def _build_hicache_draft_plan(self) -> HiCacheDraftPlan:
        # A ring holds no prefix: a cached prefix brings no draft KV back.
        if self.draft_kv_ring is not None:
            return HiCacheDraftPlan()
        return super()._build_hicache_draft_plan()

    def init_attention_backends(self):
        if not self._hosts_draft:
            return
        with (
            draft_pp_context(),
            draft_tp_context(self.draft_parallel_layout),
        ):
            self._draft_worker.init_attention_backends()
        if self.draft_kv_ring is not None:
            self.draft_model_runner.attn_backend.set_draft_kv_ring(self.draft_kv_ring)
        if self._draft_attends_rank_local():
            backend = self.draft_model_runner.attn_backend
            if self.draft_window_ring is None or not hasattr(
                backend, "set_draft_kv_ring"
            ):
                raise RuntimeError(
                    "DFLASH rank-local draft attention needs its window ring on a "
                    f"trtllm / cute-dsl MLA draft backend, got {type(backend).__name__}."
                )
            # The draft's attention reads and writes the ring: its window indices
            # come from the ring layout, its KV from the ring pool.
            backend.set_draft_kv_ring(self.draft_window_ring.ring)
            backend.token_to_kv_pool = self.draft_window_ring.pool
        self._need_mamba_verify_commit = mambaish_config(
            self.model_runner.model_config
        ) is not None and hasattr(
            self.model_runner.attn_backend,
            "update_mamba_state_after_mtp_verify",
        )
        target_attn_backend = self.model_runner.attn_backend
        if (
            read_ragged_verify_mode() is RaggedVerifyMode.COMPACT
            and not target_attn_backend.supports_ragged_verify_graph
        ):
            raise ValueError(
                "SGLANG_RAGGED_VERIFY_MODE=compact verifies packed per-request "
                "token runs, which the target attention backend "
                f"{type(target_attn_backend).__name__} does not support; use "
                "SGLANG_RAGGED_VERIFY_MODE=cap-accept or static."
            )

    def init_cuda_graphs(self):
        if not self._hosts_draft:
            return
        # Read outside the narrowed draft scope, which hides the target's DP flag.
        target_dp_enabled = get_parallel().attn_dp_enabled
        with (
            draft_pp_context(),
            draft_tp_context(self.draft_parallel_layout),
        ):
            capture_decode_cuda_graph = (
                get_exec().graph.cuda_graph_config.decode.backend != Backend.DISABLED
            )
            if (
                capture_decode_cuda_graph
                and current_platform.is_out_of_tree()
                and not current_platform.capabilities.graph_capture
            ):
                capture_decode_cuda_graph = False
                logger.warning(
                    "Disable DFLASH draft cuda graph because %s does not support "
                    "device graph capture.",
                    type(current_platform).__name__,
                )
            if (is_cuda() or is_gfx95_supported()) and capture_decode_cuda_graph:
                available_mem = self._tp_sync.available_memory_gb(
                    SpecTpSyncSite.DFLASH_MEM,
                    self.device,
                    self.gpu_id,
                    group=get_parallel().tp_group,
                )
                if available_mem < 1.0:
                    capture_decode_cuda_graph = False
                    logger.warning(
                        "Disable DFLASH draft cuda graph because only %.2f GB GPU "
                        "memory is available after target backend initialization.",
                        available_mem,
                    )
            if capture_decode_cuda_graph:
                # Must run before capture so the draft graph folds it in.
                self._draft_sampler = self._maybe_build_draft_sampler()
                # A runtime that fills the verify graph's inputs while the draft graph
                # replays keeps the draft runner's inputs out of the process-wide
                # input-buffer pool, which shares them with the target's same-width
                # verify buffers.
                if getattr(self._runtime, "plans_verify_beside_draft", False):
                    self.draft_model_runner.private_graph_inputs = True
                # A runtime that loads the verify's graph inputs before the draft writes the
                # tokens needs the verify replay to copy them again.
                target_runner = self.target_worker.model_runner.decode_cuda_graph_runner
                if target_runner is not None and getattr(
                    self._runtime, "plans_verify_before_draft_writes", False
                ):
                    target_runner.keep_replay_input_copies()
                    if self._target_tp_rank == 0:
                        logger.info(
                            "DFLASH target verify replays copy their input_ids / positions "
                            "again: the runtime plans the verify before the draft writes them"
                        )
                if self._draft_sampler is not None:
                    self.draft_model_runner.capture_tail_hooks.append(
                        self._draft_sampler.capture_hook
                        if self.corrector is not None
                        else make_draft_sampler_capture_hook(self._draft_sampler)
                    )
                    if self.corrector is not None:
                        # The corrector's layer-independent inputs, beside the draft layers.
                        self.draft_model_runner.capture_head_hooks.append(
                            self._draft_sampler.capture_head_hook
                        )
                # A megakernel runtime's own tail work, after the sampler's (it reads its output).
                runtime_tail = getattr(self._runtime, "draft_graph_tail_hook", None)
                if runtime_tail is not None:
                    self.draft_model_runner.capture_tail_hooks.append(runtime_tail)
                if is_cuda() and envs.SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH.get():
                    self._install_draft_l2_prefetch()
            self._draft_worker.init_cuda_graphs(
                capture_decode_cuda_graph=capture_decode_cuda_graph
            )
            if target_dp_enabled and not _is_npu and self.selector is not None:
                self._warm_eager_selector()

    def _warm_eager_selector(self) -> None:
        # Build selector kernels before serving rather than under the watchdog.
        hidden = torch.zeros(
            (int(self.block_size), int(self.draft_model.config.hidden_size)),
            dtype=self.draft_model_runner.dtype,
            device=self.device,
        )
        self._propose_selector_block(
            draft_logits_output=LogitsProcessorOutput(
                next_token_logits=None, hidden_states=hidden
            ),
            bs=1,
            lm_head=unwrap_lora_layer(self._target_worker.model_runner.model.lm_head),
            anchor_token_ids=torch.zeros((1,), dtype=torch.int64, device=self.device),
            sampling_info=None,
        )

    def _install_draft_l2_prefetch(self) -> None:
        prefetch = DraftL2Prefetch(draft_l2_prefetch_tensors(self.draft_model))
        self.draft_model_runner.capture_head_hooks.append(prefetch.capture_head_hook)
        # Appended after the sampler's tail hook: the prefetch joins at the graph's end.
        self.draft_model_runner.capture_tail_hooks.append(prefetch.capture_tail_hook)

    def _prewarm_batch_size(self, block_size: int) -> int:
        """Largest batch the non-greedy verify path can see in one step."""
        bs = self.model_runner.max_decode_logits_rows() // block_size
        max_running_requests = self.model_runner.max_running_requests
        if max_running_requests is not None:
            bs = min(bs, int(max_running_requests))
        return max(1, bs)

    def _rehearsal_sampling_info(self, bs: int) -> SamplingBatchInfo:
        device = self.device
        return SamplingBatchInfo(
            temperatures=torch.ones((bs, 1), dtype=torch.float32, device=device),
            top_ps=torch.full((bs,), 0.95, dtype=torch.float32, device=device),
            top_ks=torch.zeros(bs, dtype=torch.int32, device=device),
            min_ps=torch.zeros(bs, dtype=torch.float32, device=device),
            is_all_greedy=False,
            is_any_greedy=False,
            need_top_p_sampling=True,
            # Top-k off: the sparse path is cheaper, so the dense full-vocab
            # renormalization is the peak this rehearsal has to reproduce.
            need_top_k_sampling=False,
            need_min_p_sampling=False,
            vocab_size=self.model_config.vocab_size,
        )

    def _measure_sampling_peak(
        self,
        *,
        candidates: torch.Tensor,
        target_logits: torch.Tensor,
        sampling_info: SamplingBatchInfo,
    ) -> int:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_bytes = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        compute_dflash_sampling_correct_drafts_and_bonus(
            candidates=candidates,
            next_token_logits=target_logits,
            sampling_info=sampling_info,
            max_top_k=None,
            uniform_top_k_value=None,
        )
        torch.cuda.synchronize()
        return torch.cuda.memory_stats()["allocated_bytes.all.peak"] - base_bytes

    def prewarm_sampling(self) -> SamplingPrewarmResult:
        """Rehearse the non-greedy verify path so an undersized graph-pool
        borrow surfaces at startup rather than under traffic."""
        # gfx950 prewarms the sampler without graph-pool borrowing; KV is sized before capture.
        if (
            not self._hosts_draft
            or not (is_cuda() or is_gfx95_supported())
            or not is_dflash_sampling_verify_available()
        ):
            return self.model_runner.prewarm_sampling()

        block_size = int(self.block_size)
        vocab_size = self.model_config.vocab_size
        bs = self._prewarm_batch_size(block_size)
        device = self.device

        sampling_info = self._rehearsal_sampling_info(bs)
        candidates = torch.zeros((bs, block_size), dtype=torch.int64, device=device)
        target_logits = torch.zeros(
            (bs * block_size, vocab_size), dtype=torch.float32, device=device
        )

        # Size the process-lifetime chain buffers before anything borrows. The
        # cache is keyed on device index, so pass the resolved device, not "cuda".
        _get_or_create_chain_verify_buffers(
            bs=bs, draft_token_num=block_size, device=target_logits.device
        )
        # One unborrowed pass, so any workspace a kernel caches for the process
        # lifetime lands outside graph storage and off the measured peak.
        with envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(False):
            self._measure_sampling_peak(
                candidates=candidates,
                target_logits=target_logits,
                sampling_info=sampling_info,
            )

        borrowing = graph_pool_borrow_enabled()
        try:
            peak_bytes = self._measure_sampling_peak(
                candidates=candidates,
                target_logits=target_logits,
                sampling_info=sampling_info,
            )
        except torch.OutOfMemoryError:
            if not borrowing:
                raise
            reason = (
                "DFLASH sampling rehearsal exhausted graph-pool memory for the "
                f"{bs}x{block_size}x{vocab_size} verify probability matrices"
            )
            logger.warning(
                "Graph pool %s; disabling borrowing and reserving the measured "
                "headroom in the post-capture KV sizing instead",
                reason,
            )
            disable_graph_pool_borrow(reason)
            peak_bytes = self._measure_sampling_peak(
                candidates=candidates,
                target_logits=target_logits,
                sampling_info=sampling_info,
            )

        sampling_input_bytes = target_logits.numel() * target_logits.element_size()
        result = SamplingPrewarmResult(
            sampling_input_bytes=sampling_input_bytes,
            sampling_headroom_bytes=peak_bytes + sampling_input_bytes,
        )
        self.model_runner.sampling_prewarm_result = result
        logger.info(
            "DFLASH sampling pre-warm: borrowing=%s bs=%d peak=%d B headroom=%d B",
            graph_pool_borrow_enabled(),
            bs,
            peak_bytes,
            result.sampling_headroom_bytes,
        )
        return result

    @torch.no_grad()
    def prewarm_after_kv_sizing(self) -> None:
        """Run, for every decode graph batch size, the first-use work of a stock
        decode round: capture its aux graph, which keeps the final KV pool
        addresses, and compile and size the greedy and sampled accepts; then a
        bound runtime's own pre-warm (``DFlashRuntime.prewarm``), which runs a
        sampled round of its phases past the verify for each size.

        Changes no request state: there is no batch, every commit length is 0
        (prefix writers skip such rows or send them to the reserved slot 0), and
        the RNG streams the accepts draw from are restored.
        """
        capture_bs = self.model_runner.decode_cuda_graph_capture_bs
        if not self._hosts_draft or not capture_bs:
            return
        block_size = int(self.block_size)
        device = torch.device(self.device)
        width = self.draft_model.num_context_features * int(
            self.draft_model.config.hidden_size
        )
        # As in the decode round: a draft with window ids and no ring appends eagerly.
        windowed = (
            self.draft_kv_ring is None
            and self.draft_model_runner.runner_ids.space(IdSpaceKind.SLIDING_WINDOW)
            is not None
        )
        draft_input = DFlashDraftInputV2.create_idle_input(device)
        # A startup selector warm-up leaves its sample; a round clears it first.
        saved = (self._accept_bonus_buffer_slot, self._selector_sample)
        self._selector_sample = None
        sim_rng = self._simulated_acc_len_rng
        sim_rng_state = None if sim_rng is None else sim_rng.get_state()
        # Past the largest batch a round can see, a graph batch size never runs.
        max_bs = min(max(capture_bs), self._prewarm_batch_size(block_size))
        tic = time.perf_counter()
        # The CPU RNG is always forked; a CPU device has no separate stream.
        with torch.random.fork_rng(
            devices=[] if device.type == "cpu" else [device], device_type=device.type
        ):
            # Largest first: the smaller aux graphs reuse its pool memory.
            for bs in range(max_bs, 0, -1):
                rows = bs * block_size
                loc = torch.zeros(rows, dtype=torch.int64, device=device)
                logits = torch.zeros(
                    (rows, self.model_config.vocab_size),
                    dtype=torch.float32,
                    device=device,
                )
                # Greedy, then sampled (where the build has the sampled verify).
                for sampling_info in (None, self._rehearsal_sampling_info(bs)):
                    self._accept_block(
                        candidates=loc.view(bs, block_size),
                        next_token_logits=logits,
                        sampling_info=sampling_info,
                        draft_input=draft_input,
                        prefix_lens=torch.zeros(bs, dtype=torch.int64, device=device),
                        bs=bs,
                    )
                # The first call captures; the second takes the replay path. A
                # corrector draft's graph takes the window's request rows, as the
                # round's does: row 0 with no committed row writes the reserved
                # window slot 0 only.
                for _ in range(2):
                    self._append_target_hidden_decode(
                        target_hidden=torch.zeros(
                            (rows, width), dtype=self.model_runner.dtype, device=device
                        ),
                        cache_loc=loc,
                        positions=loc,
                        cache_loc_2d=loc.view(bs, block_size),
                        commit_lens=torch.zeros(bs, dtype=torch.int32, device=device),
                        swa_cache_loc=loc if windowed else None,
                        corrector_req_pool_indices=(
                            torch.zeros(bs, dtype=torch.int64, device=device)
                            if self.corrector is not None
                            else None
                        ),
                        ring_cache_loc=(
                            loc if self.draft_window_ring is not None else None
                        ),
                    )
                    self._join_aux()
            # A bound runtime's round (a megakernel's) composes other phases than the
            # stock round above: it runs a sampled round of each batch size past the
            # verify, so that its first-use work does not land on the first request.
            runtime_prewarm = getattr(self._runtime, "prewarm", None)
            runtime_summary, runtime_s = None, 0.0
            if runtime_prewarm is not None:
                runtime_tic = time.perf_counter()
                runtime_summary = runtime_prewarm(
                    max_bs=max_bs,
                    sampling_info=self._rehearsal_sampling_info,
                    target_hidden=lambda rows: torch.zeros(
                        (rows, width), dtype=self.model_runner.dtype, device=device
                    ),
                    draft_input=draft_input,
                )
                self._join_aux()
                runtime_s = time.perf_counter() - runtime_tic
            torch.get_device_module(device).synchronize()
        self._accept_bonus_buffer_slot, self._selector_sample = saved
        if sim_rng is not None:
            sim_rng.set_state(sim_rng_state)
        logger.info(
            "DFLASH decode pre-warm: bs 1..%d, %d aux graphs, %.2f s%s",
            max_bs,
            len(self._aux_graphs),
            time.perf_counter() - tic,
            (
                f"; runtime: {runtime_summary} in {runtime_s:.2f} s"
                if runtime_summary is not None
                else ""
            ),
        )

    def _stage_draft_sampler(self, *, bs: int, sampling_info) -> None:
        # A batch past the sampler's static buffers has no captured bucket,
        # so its draft runs eager and the eager head reads none of them.
        sampler = self._draft_sampler
        if sampler is None:
            return
        if sampler.max_bs is None or bs <= sampler.max_bs:
            sampler.stage_sampling_params(bs=bs, sampling_info=sampling_info)

    def _maybe_build_draft_sampler(self):
        def _eager(reason):
            if self._target_tp_rank == 0:
                logger.info("DFLASH draft greedy head kept eager (reason=%s).", reason)
            return None

        if envs.SGLANG_DFLASH_EAGER_DRAFT_SAMPLER.get():
            return _eager("SGLANG_DFLASH_EAGER_DRAFT_SAMPLER=1")
        if self.block_size <= 1:
            return _eager("block_size<=1")
        target_model = self._target_worker.model_runner.model
        lm_head = unwrap_lora_layer(getattr(target_model, "lm_head", None))
        if lm_head is None:
            return _eager("no target lm_head")

        # A gate-admitted quantized head is capture-safe: the target's own
        # logits path already runs the same kernel under CUDA graphs.
        head_supported = is_dense_head_weight(
            getattr(lm_head, "weight", None)
        ) or should_apply_lm_head_quant_method(
            lm_head, getattr(lm_head, "quant_method", None)
        )

        if self.selector is not None:
            # compute_candidates needs the target lm_head attached before capture.
            if not head_supported:
                return _eager("unsupported quantized lm_head")
            self.draft_model.lm_head = lm_head
            if self._runtime is not None:
                sampler = self._runtime.draft_sampler(lm_head)
                if sampler is not None:
                    return sampler
            if self._target_tp_rank == 0:
                logger.info(
                    "DFLASH selector decode folded into the draft cuda graph "
                    "(sampling_enabled=%s).",
                    self._selector_sampling_enabled,
                )
            return _SelectorDraftSampler(
                draft_model=self.draft_model,
                block_size=self.block_size,
                max_bs=max(get_exec().graph.cuda_graph_config.decode.bs),
                device=self.device,
                sampling_enabled=self._selector_sampling_enabled,
                acceptance_estimator=self._acceptance_estimator,
            )
        if self.lilicorr is not None:
            if not head_supported:
                return _eager("unsupported quantized lm_head")
            return build_lilicorr_draft_sampler(
                sampling_enabled=self._lilicorr_sampling_enabled,
                head=self.lilicorr,
                draft_model=self.draft_model,
                embed_tokens=target_input_embeddings(target_model),
                lm_head=lm_head,
                block_size=self.block_size,
            )
        if self.corrector is not None:
            # A bound runtime picks its round's phases here. It may return its own
            # sampler for the corrector's rollout, which keeps the interface of SGLang's
            # (out, candidate_out, q_out, stage_sampling_params, capture_hook) and reads
            # the window the round's aux writes; an eager draft keeps SGLang's sampler.
            # A runtime that builds its own sampler (it binds corrector_sampler_builder)
            # is asked first; any other runtime is asked after SGLang's sampler exists, so
            # it can give that sampler another implementation (corrector_sampler).
            builds_own = (
                self._runtime is not None
                and "corrector_sampler_builder" in self._runtime.bindings
            )
            if builds_own:
                sampler = self._runtime.draft_sampler(lm_head)
                if sampler is not None:
                    return sampler
            if self._target_tp_rank == 0:
                logger.info(
                    "DFLASH corrector rollout folded into the draft cuda graph "
                    "(candidate pool size=%s, sampling_enabled=%s).",
                    self.domino_candidate_pool_size,
                    self._corrector_sampling_enabled,
                )
            self._corrector_sampler = self._build_corrector_sampler(
                max_bs=max(get_exec().graph.cuda_graph_config.decode.bs)
            )
            if self._runtime is not None and not builds_own:
                sampler = self._runtime.draft_sampler(lm_head)
                if sampler is not None:
                    return sampler
            return self._corrector_sampler
        if not hasattr(lm_head, "weight"):
            return _eager("quantized lm_head has no dense weight")
        if not is_dense_head_weight(lm_head.weight):
            # Quantized lm_head (FP8/INT) would break the static matmul.
            return _eager("quantized lm_head")
        tp_group = get_parallel().tp_group
        if self._is_domino:
            prefix_gru = self.draft_model.prefix_gru
            embed_proj = self.draft_model.embed_proj
            if prefix_gru is None or embed_proj is None:
                return _eager("Domino projector modules are unavailable")
            if self._target_tp_rank == 0:
                logger.info(
                    "DFLASH Domino rollout folded into the draft cuda graph (tp=%s).",
                    int(tp_group.world_size),
                )
            shard = getattr(lm_head, "shard_indices", None)
            return _DominoDraftSampler(
                target_embedding=target_model.get_input_embeddings(),
                lm_head_weight=lm_head.weight,
                prefix_gru=prefix_gru,
                embed_proj=embed_proj,
                vocab_size=int(self.model_runner.model_config.vocab_size),
                block_size=self.block_size,
                shift_label=self.draft_model.shift_label,
                max_bs=max(get_exec().graph.cuda_graph_config.decode.bs),
                candidate_pool_size=self.domino_candidate_pool_size,
                tp_group=tp_group,
                lm_head_org_vocab_start=(
                    int(shard.org_vocab_start_index) if shard is not None else 0
                ),
                lm_head_num_org=(
                    int(shard.num_org_elements) if shard is not None else None
                ),
                lm_head_num_org_padded=(
                    int(shard.num_org_elements_padded) if shard is not None else None
                ),
            )
        if not hasattr(lm_head, "shard_indices"):
            if tp_group.world_size != 1:
                # No shard metadata to recover per-rank vocab offsets from.
                return _eager("tp>1 without shard_indices")
            num_org = int(lm_head.weight.shape[0])
            org_vocab_start = 0
        else:
            shard = lm_head.shard_indices
            if int(shard.num_added_elements) != 0:
                return _eager("added vocab")
            num_org = int(shard.num_org_elements)
            org_vocab_start = int(shard.org_vocab_start_index)
        if self._target_tp_rank == 0:
            logger.info(
                "DFLASH draft greedy head folded into the draft cuda graph (tp=%d).",
                tp_group.world_size,
            )
        return _DflashDraftSampler(
            weight=lm_head.weight,
            block_size=self.block_size,
            num_org=num_org,
            org_vocab_start=org_vocab_start,
            max_bs=max(get_exec().graph.cuda_graph_config.decode.bs),
            tp_group=tp_group if tp_group.world_size > 1 else None,
        )

    def _build_corrector_sampler(self, *, max_bs: int) -> CorrectorDraftSampler:
        """Call inside the draft TP scope: the sampler's collectives span that group."""
        target_model = self._target_worker.model_runner.model
        embedding = unwrap_lora_layer(
            _resolve_dflash_embedding_module(self.draft_model, target_model)
        )
        if self._full_embed_gpu is not None:
            # As the noise embedding: a borrowed one may use target-wide collectives.
            embedding = functools.partial(
                torch.nn.functional.embedding, weight=self._full_embed_gpu
            )
        return CorrectorDraftSampler(
            corrector=self.corrector,
            context=self.corrector_context,
            embedding=embedding,
            lm_head=unwrap_lora_layer(target_model.lm_head),
            embed_proj=self.draft_model.embed_proj,
            tp_group=get_parallel().tp_group,
            vocab_size=int(self.model_runner.model_config.vocab_size),
            block_size=self.block_size,
            num_unary_slots=self.draft_model.draft_config.pure_draft_prefix_len,
            candidate_pool_size=self.domino_candidate_pool_size,
            sampling_enabled=self._corrector_sampling_enabled,
            max_bs=max_bs,
        )

    def _init_fused_kv_helper(self) -> None:
        """Initialize the fused KV materialization helper with pre-stacked weights."""
        try:
            layers = self.draft_model.layers
            fused_disable_reason: Optional[str] = None

            if len(layers) == 0:
                fused_disable_reason = "no layers found"
            elif not getattr(self.draft_model, "supports_fused_context_kv", True):
                fused_disable_reason = "draft model does not support fused context KV"

            if fused_disable_reason is not None:
                if get_parallel().tp_rank == 0:
                    logger.info(
                        "DFLASH fused KV materialization disabled: %s",
                        fused_disable_reason,
                    )
                self._use_fused_kv_materialize = False
                self._fused_kv_helper = None
                return

            for layer_idx, layer in enumerate(layers):
                attn = layer.self_attn
                eligible, reason = can_dflash_use_fused_qkv_proj(attn.qkv_proj)
                if not eligible:
                    fused_disable_reason = f"{reason}: layer={layer_idx}"
                    break

                # Keep semantics aligned with set_kv_buffer scaling behavior.
                k_scale = getattr(attn.attn, "k_scale", None)
                v_scale = getattr(attn.attn, "v_scale", None)
                if k_scale is not None and not math.isclose(float(k_scale), 1.0):
                    fused_disable_reason = (
                        "non-unit k_scale is not supported for fused KV path: "
                        f"layer={layer_idx}, k_scale={k_scale}"
                    )
                    break
                if v_scale is not None and not math.isclose(float(v_scale), 1.0):
                    fused_disable_reason = (
                        "non-unit v_scale is not supported for fused KV path: "
                        f"layer={layer_idx}, v_scale={v_scale}"
                    )
                    break

                rope_is_neox_style = bool(
                    getattr(attn.rotary_emb, "is_neox_style", True)
                )
                if not rope_is_neox_style:
                    fused_disable_reason = (
                        "non-neox RoPE is not supported for fused KV path: "
                        f"layer={layer_idx}, rope_is_neox_style={rope_is_neox_style}"
                    )
                    break

            if fused_disable_reason is not None:
                if get_parallel().tp_rank == 0:
                    logger.info(
                        "DFLASH fused KV materialization disabled: %s",
                        fused_disable_reason,
                    )
                self._use_fused_kv_materialize = False
                self._fused_kv_helper = None
                return

            FusedKVMaterializeHelper = _get_fused_kv_materialize_helper()
            first_attn = layers[0].self_attn
            rotary_emb = first_attn.rotary_emb

            self._fused_kv_helper = FusedKVMaterializeHelper(
                layers=layers,
                rotary_emb=rotary_emb,
                num_kv_heads=first_attn.num_kv_heads,
                head_dim=first_attn.head_dim,
                device=self.device,
                max_position_hint=self.target_worker.model_runner.model_config.context_len
                + int(self.block_size),
            )
            if get_parallel().tp_rank == 0:
                logger.info(
                    "DFLASH fused KV materialization enabled. "
                    "n_layers=%d, num_kv_heads=%d, head_dim=%d",
                    len(layers),
                    first_attn.num_kv_heads,
                    first_attn.head_dim,
                )
        except Exception as e:
            logger.warning(
                "DFLASH fused KV initialization failed, falling back to sequential path: %s",
                e,
            )
            self._use_fused_kv_materialize = False
            self._fused_kv_helper = None

    def _ensure_draft_block_buffers(self, bs: int) -> None:
        cap = (
            0
            if self._draft_block_ids_buf is None
            else int(self._draft_block_ids_buf.shape[0])
        )
        if cap >= int(bs):
            return

        new_cap = max(int(bs), cap * 2 if cap > 0 else int(bs))
        device = self.device
        block_size = int(self.block_size)
        self._draft_block_ids_buf = torch.empty(
            (new_cap, block_size), dtype=torch.long, device=device
        )
        self._draft_block_positions_buf = torch.empty(
            (new_cap, block_size), dtype=torch.int64, device=device
        )
        self._draft_block_tokens_buf = torch.empty(
            (new_cap, block_size), dtype=torch.long, device=device
        )
        self._draft_verify_out_cache_loc_buf = torch.empty(
            (new_cap, block_size), dtype=torch.int64, device=device
        )
        self._draft_block_end_buf = torch.empty(
            (new_cap,), dtype=torch.int32, device=device
        )
        self._draft_seq_lens_cpu_buf = torch.empty(
            (new_cap,), dtype=torch.int32, device="cpu"
        )

    def __getattr__(self, name):
        # Delegate anything not implemented yet to the target worker. Guard
        # the backing field so a lookup before __init__ sets it raises
        # AttributeError instead of recursing through the property.
        if name == "_target_worker":
            raise AttributeError(name)
        return getattr(self.target_worker, name)

    def _gather_req_to_token_masked(
        self,
        *,
        req_to_token: torch.Tensor,
        req_pool_indices: torch.Tensor,
        pos2d: torch.Tensor,
        mask: torch.Tensor,
        context: str,
    ) -> torch.Tensor:
        if pos2d.ndim != 2:
            raise RuntimeError(
                f"{context} expected 2D positions, got shape={tuple(pos2d.shape)}."
            )
        if mask.shape != pos2d.shape:
            raise RuntimeError(
                f"{context} mask/position shape mismatch: {tuple(mask.shape)} vs {tuple(pos2d.shape)}."
            )

        if req_pool_indices.dtype != torch.int64:
            req_pool_indices = req_pool_indices.to(torch.int64)
        if mask.dtype != torch.bool:
            mask = mask.to(torch.bool)

        req_to_token_row_width = int(req_to_token.shape[1])
        if req_to_token_row_width <= 0:
            if bool(mask.any().item()):
                raise RuntimeError(
                    f"{context} req_to_token table is empty but gather mask is non-empty."
                )
            return torch.empty((0,), dtype=torch.int64, device=self.device)

        # Only the masked-off rectangular padding can be out of range in the normal
        # ragged-batch case. Replace those don't-care columns with a valid in-range
        # position before the gather so the kernel only sees real positions.
        safe_pos2d = pos2d.masked_fill(~mask, 0)
        return req_to_token[req_pool_indices[:, None], safe_pos2d][mask].to(torch.int64)

    def _gather_req_to_token_segments(
        self,
        *,
        req_to_token: torch.Tensor,
        req_pool_indices: torch.Tensor,
        start: torch.Tensor | None,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        lengths = lengths.to(torch.int64)
        if lengths.numel() == 0:
            return torch.empty((0,), dtype=torch.int64, device=self.device)
        max_len = int(lengths.max().item())
        if max_len <= 0:
            return torch.empty((0,), dtype=torch.int64, device=self.device)

        if req_pool_indices.dtype != torch.int64:
            req_pool_indices = req_pool_indices.to(torch.int64)
        offsets = torch.arange(
            max_len, device=self.device, dtype=torch.int64
        ).unsqueeze(0)
        if start is None:
            pos2d = offsets.expand(req_pool_indices.shape[0], -1)
        else:
            pos2d = start.to(torch.int64).unsqueeze(1) + offsets
        mask = offsets < lengths.unsqueeze(1)
        return self._gather_req_to_token_masked(
            req_to_token=req_to_token,
            req_pool_indices=req_pool_indices,
            pos2d=pos2d,
            mask=mask,
            context="DFLASH req_to_token segment gather",
        )

    @staticmethod
    def _compact_draft_alignment_for_backend(
        page_size: int, backend: str, architectures: Optional[List[str]] = None
    ) -> int:
        # Muse Spark on ROCm: Triton reads individual token slots, so the compact
        # suffix need not start at a physical page boundary. Keep the 16-token
        # logical origin that defines the existing draft softmax and reduction
        # partitions. Other models and backends keep the page alignment.
        if (
            torch.version.hip is not None
            and architectures
            and is_muse_spark_architecture(architectures[0])
            and backend == "triton"
            and page_size in (32, 64, 128)
        ):
            return 16
        return page_size

    def _compute_compact_draft_seq_lens(self, seq_lens: torch.Tensor) -> torch.Tensor:
        assert self.draft_window_size is not None
        visible_lens = torch.clamp(
            seq_lens.to(dtype=torch.int32, device=self.device),
            max=int(self.draft_window_size),
        )
        if self._draft_compact_page_size <= 1:
            return visible_lens

        # Paged FA backends derive the page table from local token positions, so the
        # compact suffix must start on a page boundary. Keep up to page_size - 1 extra
        # tokens on the left to preserve valid local page structure.
        seq_lens_i64 = seq_lens.to(torch.int64)
        visible_lens_i64 = visible_lens.to(torch.int64)
        visible_start = seq_lens_i64 - visible_lens_i64
        aligned_start = visible_start - torch.remainder(
            visible_start, self._draft_compact_page_size
        )
        return (seq_lens_i64 - aligned_start).to(torch.int32)

    def _compute_compact_draft_seq_lens_host(
        self, host_seq_lens: torch.Tensor, out: torch.Tensor
    ) -> None:
        """Sync-free host upper bound for _compute_compact_draft_seq_lens.

        Deliberately NOT the exact page-align arithmetic: that mapping is a
        non-monotonic sawtooth in [window, window+page), so evaluating it on an
        over-estimated host len (the reserved overlap bound) could UNDER-shoot
        the true device value. min(len, window+page) is its monotonic envelope
        (always >= the exact compact len); consumers only need an upper bound.
        """
        assert self.draft_window_size is not None
        bound = int(self.draft_window_size) + (
            self._draft_compact_page_size if self._draft_compact_page_size > 1 else 0
        )
        lens = host_seq_lens.to(dtype=torch.int64, device="cpu")
        out.copy_(torch.clamp(lens, max=bound).to(torch.int32))

    def _fill_compact_seq_lens_cpu_bound(
        self,
        *,
        batch_seq_lens_cpu: Optional[torch.Tensor],
        nxt_kv_lens_cpu: Optional[torch.Tensor],
        out: torch.Tensor,
    ) -> None:
        """Fill the seq_lens_cpu planning bound, sync-free when a host-side
        length source is available; backends consume it as a safe upper bound
        (same contract as the non-compact path in forward_batch_generation)."""
        if batch_seq_lens_cpu is not None:
            self._compute_compact_draft_seq_lens_host(batch_seq_lens_cpu, out=out)
        elif nxt_kv_lens_cpu is not None:
            self._compute_compact_draft_seq_lens_host(nxt_kv_lens_cpu, out=out)
        else:
            # Compact device lengths never exceed the window plus one page.
            out.fill_(
                int(self.draft_window_size)
                + (
                    self._draft_compact_page_size
                    if self._draft_compact_page_size > 1
                    else 0
                )
            )

    def _rebuild_compact_draft_cache(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        draft_prefix_lens: torch.Tensor,
        verify_out_cache_loc_2d: torch.Tensor,
        bs: int,
        block_size: int,
    ) -> None:
        """Write the draft-local compact req->token rows: the committed suffix
        window at [0, draft_prefix_len) plus the verify block slots after it."""
        suffix_start = prefix_lens.to(torch.int64) - draft_prefix_lens.to(torch.int64)
        full_to_swa = self._draft_kv_full_to_swa_mapping()
        if self._use_triton_compact_rebuild:
            rebuild_compact_draft_req_to_token_func(
                draft_req_to_token=self.draft_model_runner.req_to_token_pool.req_to_token,
                target_req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                req_pool_indices=req_pool_indices,
                suffix_start=suffix_start,
                draft_prefix_lens=draft_prefix_lens,
                verify_out_cache_loc_2d=verify_out_cache_loc_2d,
                batch_size=bs,
                block_size=block_size,
                full_to_swa=full_to_swa,
            )
        else:
            suffix_cache_loc = self._gather_req_to_token_segments(
                req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                req_pool_indices=req_pool_indices,
                start=suffix_start,
                lengths=draft_prefix_lens,
            )
            if full_to_swa is not None:
                suffix_cache_loc = full_to_swa[suffix_cache_loc]
                verify_out_cache_loc_2d = full_to_swa[verify_out_cache_loc_2d]
            assign_req_to_token_pool_func(
                req_pool_indices,
                self.draft_model_runner.req_to_token_pool.req_to_token,
                torch.zeros_like(draft_prefix_lens),
                draft_prefix_lens,
                suffix_cache_loc,
                bs,
            )

            assert self._draft_block_end_buf is not None
            block_end = self._draft_block_end_buf[:bs]
            torch.add(draft_prefix_lens, block_size, out=block_end)
            assign_req_to_token_pool_func(
                req_pool_indices,
                self.draft_model_runner.req_to_token_pool.req_to_token,
                draft_prefix_lens,
                block_end,
                verify_out_cache_loc_2d.reshape(-1),
                bs,
            )

    def _draft_kv_full_to_swa_mapping(self) -> Optional[torch.Tensor]:
        """The target's full->SWA id table when the draft pool's rows are the
        target's sliding-window ids (SGLANG_ROCM_ENABLE_DFLASH_SWA_DRAFT_KV), else
        None. Its compact rows must name those ids, like its writes do."""
        if not self.draft_model_runner.token_to_kv_pool.follows_target_swa_ids:
            return None
        assert self.use_compact_draft_cache, (
            "a draft pool on the target's SWA ids needs the compact window"
        )
        return self.model_runner.token_to_kv_pool_allocator.full_to_swa_index_mapping

    def _maybe_merge_trained_mask_embedding(self) -> None:
        """Merge a trained mask embedding (mask_embedding.pt) into the target table.

        The target's own mask-token row is typically an untrained added-vocab
        slot; overwrite it with the learned vector. VocabParallelEmbedding-aware:
        each rank only updates the row if the token falls within its shard.
        """
        from sglang.srt.arg_groups.model_override_base import resolving_view

        draft_model_path = resolving_view(self.server_args).speculative_draft_model_path
        if draft_model_path is None:
            return

        mask_emb_path = os.path.join(draft_model_path, "mask_embedding.pt")
        if not os.path.exists(mask_emb_path):
            return

        saved = torch.load(mask_emb_path, map_location=self.device, weights_only=True)
        embedding_tensor = saved["embedding"]
        saved_token_id = int(saved["mask_token_id"])

        if saved_token_id != self._mask_token_id:
            raise ValueError(
                f"DFLASH mask_embedding.pt was trained with mask_token_id={saved_token_id}, "
                f"but the current resolved mask_token_id={self._mask_token_id}. "
                "These must match."
            )

        target_model = self._target_worker.model_runner.model
        embed_module = target_model.get_input_embeddings()

        if saved.get("per_position"):
            raise NotImplementedError(
                "DFLASH per-position mask embeddings are not supported in "
                "inference yet (mask_embedding.pt per_position=True)."
            )

        token_id = self._mask_token_id
        shard_indices = getattr(embed_module, "shard_indices", None)
        with torch.no_grad():
            if shard_indices is not None:
                # VocabParallelEmbedding: only update if this token is in our shard.
                start = shard_indices.org_vocab_start_index
                end = shard_indices.org_vocab_end_index
                if start <= token_id < end:
                    local_idx = token_id - start
                    embed_module.weight[local_idx].copy_(
                        embedding_tensor.to(embed_module.weight.dtype)
                    )
            else:
                embed_module.weight[token_id].copy_(
                    embedding_tensor.to(embed_module.weight.dtype)
                )

        if get_parallel().tp_rank == 0:
            logger.info(
                "Merged trained mask embedding into target model "
                "(mask_token_id=%s, source=%s)",
                self._mask_token_id,
                mask_emb_path,
            )

    def _cache_full_embed_weight(self) -> None:
        if not get_parallel().attn_dp_enabled:
            return
        embedding = unwrap_lora_layer(
            _resolve_dflash_embedding_module(
                self.draft_model, self._target_worker.model_runner.model
            )
        )
        # Reconstruct on the table's own group before DP ranks can go idle.
        self._full_embed_gpu = gather_draft_embedding(embedding)

    def _resolve_mask_token_id(
        self, *, mask_token: str, mask_token_id: Optional[int] = None
    ) -> int:
        if not isinstance(mask_token, str) or not mask_token:
            raise ValueError(
                f"DFLASH mask_token must be a non-empty string, got {mask_token!r}."
            )

        vocab_size = int(self.target_worker.model_runner.model_config.vocab_size)
        if mask_token_id is not None:
            resolved_id = int(mask_token_id)
            if resolved_id >= vocab_size:
                raise ValueError(
                    "DFLASH mask_token_id is outside the target vocab size. "
                    f"mask_token_id={resolved_id}, vocab_size={vocab_size}. "
                    f"This likely means mask_token={mask_token!r} requires vocab expansion beyond the model's embedding size. "
                    "SGLang does not support resizing target embeddings for DFLASH yet."
                )

            tokenizer = getattr(self.target_worker, "tokenizer", None)
            if tokenizer is not None:
                token_id_from_vocab = tokenizer.get_vocab().get(mask_token, None)
                if (
                    token_id_from_vocab is not None
                    and int(token_id_from_vocab) != resolved_id
                ):
                    raise ValueError(
                        "DFLASH config mismatch: dflash_config.mask_token_id conflicts with tokenizer vocab id "
                        f"for dflash_config.mask_token. mask_token={mask_token!r}, "
                        f"mask_token_id={resolved_id}, tokenizer_vocab_id={int(token_id_from_vocab)}."
                    )
            return resolved_id

        tokenizer = getattr(self.target_worker, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError(
                "DFLASH requires tokenizer initialization when dflash_config.mask_token_id is not set "
                "(skip_tokenizer_init is not supported in this mode)."
            )

        resolved_id = None
        if getattr(tokenizer, "mask_token", None) == mask_token:
            resolved_id = getattr(tokenizer, "mask_token_id", None)

        if resolved_id is None:
            # Prefer checking the explicit vocab mapping first.
            vocab = tokenizer.get_vocab()
            resolved_id = vocab.get(mask_token, None)

        if resolved_id is None:
            # Mirror the reference DFlash HF demo by adding the mask token to the tokenizer.
            # This is safe only when the resulting id stays within the target model vocab size.
            added = tokenizer.add_special_tokens({"mask_token": mask_token})
            resolved_id = getattr(tokenizer, "mask_token_id", None)
            if resolved_id is None:
                resolved_id = tokenizer.convert_tokens_to_ids(mask_token)

            if added and get_parallel().tp_rank == 0:
                logger.info(
                    "Added DFLASH mask token to tokenizer. token=%s, mask_token_id=%s, tokenizer_len=%s, model_vocab_size=%s",
                    mask_token,
                    resolved_id,
                    len(tokenizer),
                    vocab_size,
                )

        if resolved_id is None or int(resolved_id) < 0:
            raise ValueError(
                "DFLASH requires resolving a mask token id, but it could not be resolved. "
                f"mask_token={mask_token!r}."
            )

        if resolved_id >= vocab_size:
            raise ValueError(
                "DFLASH mask_token_id is outside the target vocab size. "
                f"mask_token_id={resolved_id}, vocab_size={vocab_size}. "
                f"This likely means mask_token={mask_token!r} requires vocab expansion beyond the model's embedding size. "
                "SGLang does not support resizing target embeddings for DFLASH yet."
            )

        return int(resolved_id)

    def _propose_selector_block(
        self,
        *,
        draft_logits_output,
        bs: int,
        lm_head,
        anchor_token_ids: torch.Tensor,
        sampling_info,
    ) -> torch.Tensor:
        """The eager fallback for batches the draft graph cannot take."""
        draft_model = self.draft_model
        if draft_model.lm_head is None:
            draft_model.lm_head = lm_head

        draft_hidden = draft_logits_output.hidden_states
        if draft_hidden is None:
            raise RuntimeError("DFLASH selector draft returned no hidden states.")
        draft_hidden = draft_hidden.view(bs, int(self.block_size), -1)
        num_pred = int(self.block_size) - 1

        candidate_ids, scores = _selector_lattice(
            draft_model, draft_hidden, anchor_token_ids
        )
        device = draft_hidden.device
        # Clamped like DSpark so greedy rows don't divide by zero.
        temperatures = (
            torch.ones(bs, dtype=torch.float32, device=device)
            if sampling_info is None or not self._selector_sampling_enabled
            else sampling_info.temperatures.view(-1).float().clamp_min(1e-5)
        )
        greedy_mask = (
            torch.ones(bs, dtype=torch.bool, device=device)
            if not self._selector_sampling_enabled
            else resolve_greedy_mask(bs=bs, sampling_info=sampling_info, device=device)
        )
        tokens, q_rows = self.selector.sample_path(
            candidate_ids=candidate_ids,
            scores=scores,
            uniforms=torch.rand(bs, num_pred, dtype=torch.float32, device=device),
            temperatures=temperatures,
            greedy_mask=greedy_mask,
        )
        if self._selector_sampling_enabled and not _is_all_greedy(sampling_info):
            self._selector_sample = (candidate_ids, q_rows)
        if self._acceptance_estimator is not None:
            self._draft_feature, self._draft_confidence = _walked_confidence(
                self._acceptance_estimator,
                candidate_ids=candidate_ids,
                scores=scores,
                tokens=tokens,
                temperatures=temperatures,
                greedy_mask=greedy_mask,
            )
        return tokens.view(bs, num_pred)

    def _selector_sampling_accept(
        self,
        *,
        candidates: torch.Tensor,
        next_token_logits: torch.Tensor,
        candidate_ids: torch.Tensor,
        q_rows: torch.Tensor,
        sampling_info,
        draft_input,
        cutoff_verify_lens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Scatter the selector's sparse q into a dense one for DSpark's kernel."""
        bs, block = candidates.shape
        gamma = block - 1
        vocab = int(next_token_logits.shape[-1])
        # A fresh dense q would zero the whole vocabulary to carry top_k per row.
        buffer = self._draft_probs_buf
        if buffer is None or buffer.shape[0] < bs or buffer.shape[1:] != (gamma, vocab):
            cap = bs if buffer is None else max(bs, buffer.shape[0] * 2)
            buffer = torch.zeros(
                (cap, gamma, vocab), dtype=torch.float32, device=candidates.device
            )
            self._draft_probs_buf = buffer
        draft_probs = buffer[:bs]
        try:
            draft_probs.scatter_(-1, candidate_ids, q_rows.float())
            accept_len, bonus, cap_trim_lens = accept_sampling(
                candidates=candidates,
                target_logits=next_token_logits,
                draft_probs=draft_probs,
                sampling_info=sampling_info,
                draft_input=draft_input,
                gamma=gamma,
                verify_num_draft_tokens=block,
                cutoff_verify_lens=cutoff_verify_lens,
                block_verification=self._block_verification,
            )
        finally:
            # Here, not before the next write: candidate_ids may be a view of a
            # buffer the next draft step overwrites. In finally because the next
            # call scatters different ids and reads q across the whole vocabulary.
            draft_probs.scatter_(-1, candidate_ids, 0.0)
        return accept_len.to(torch.int32), bonus.to(torch.int64), cap_trim_lens

    def _greedy_sample_from_quantized_head(
        self,
        *,
        hidden_states: torch.Tensor,
        lm_head,
        chunk_size: int,
    ) -> torch.Tensor:
        """Greedy argmax over a target LM head that has no dense ``weight``.

        A GGUF head stores packed ``qweight`` plus a type tag, so the dense path's
        ``weight[:num_org]`` slicing has nothing to slice. Logits come from the
        layer's own kernel instead -- the same call ``LogitsProcessor._get_logits``
        makes for GGUF models. Padding rows are excluded so argmax cannot return
        an id outside the real vocabulary.
        """
        tp_size = int(get_parallel().tp_group.world_size)
        if tp_size != 1:
            raise RuntimeError(
                "DFLASH with a quantized target lm_head is only supported at "
                f"tp=1, got tp_size={tp_size}."
            )

        num_tokens = int(hidden_states.shape[0])
        out_tokens = torch.empty(
            (num_tokens,), dtype=torch.long, device=hidden_states.device
        )
        num_org = int(getattr(lm_head, "org_vocab_size", 0)) or None

        for start in range(0, num_tokens, int(chunk_size)):
            end = min(num_tokens, start + int(chunk_size))
            logits = lm_head.quant_method.apply(lm_head, hidden_states[start:end], None)
            if num_org is not None and logits.shape[-1] > num_org:
                logits = logits[:, :num_org]
            out_tokens[start:end] = torch.argmax(logits, dim=-1).to(torch.long)
        return out_tokens

    def _greedy_sample_from_vocab_parallel_head(
        self,
        *,
        hidden_states: torch.Tensor,
        lm_head,
        chunk_size: int = 256,
    ) -> torch.Tensor:
        """Greedy argmax over the target LM head in a TP-safe way.

        We cannot materialize full logits for large vocabularies efficiently, and with
        TP>1 each rank only owns a shard of the LM head weight. This computes the
        per-rank max, gathers candidates across TP ranks, and selects the global max.
        """

        if hidden_states.numel() == 0:
            return torch.empty((0,), dtype=torch.long, device=hidden_states.device)

        if not is_dense_head_weight(getattr(lm_head, "weight", None)):
            return self._greedy_sample_from_quantized_head(
                hidden_states=hidden_states, lm_head=lm_head, chunk_size=chunk_size
            )

        weight = lm_head.weight  # [local_vocab_padded, hidden]
        weight_dtype = weight.dtype
        num_tokens = int(hidden_states.shape[0])
        out_tokens = torch.empty(
            (num_tokens,), dtype=torch.long, device=hidden_states.device
        )

        def _cast_hs(x: torch.Tensor) -> torch.Tensor:
            return x if x.dtype == weight_dtype else x.to(weight_dtype)

        if not hasattr(lm_head, "shard_indices"):
            for start in range(0, num_tokens, int(chunk_size)):
                end = min(num_tokens, start + int(chunk_size))
                hs = _cast_hs(hidden_states[start:end])
                logits = torch.matmul(hs, weight.T)
                out_tokens[start:end] = torch.argmax(logits, dim=-1).to(torch.long)
            return out_tokens

        shard = lm_head.shard_indices
        tp_group = get_parallel().tp_group
        tp_size = int(tp_group.world_size)

        # Valid ranges in the local shard (excluding padding):
        #   base vocab:  [0, num_org)
        #   added vocab: [num_org_padded, num_org_padded + num_added)
        num_org = int(shard.num_org_elements)
        num_org_padded = int(shard.num_org_elements_padded)
        num_added = int(shard.num_added_elements)
        org_vocab_start = int(shard.org_vocab_start_index)
        added_vocab_start = int(shard.added_vocab_start_index)

        def _ensure_local_reduce_buffers(
            chunk_len: int,
            value_dtype: torch.dtype,
            device: torch.device,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if (
                self._draft_greedy_local_cap < chunk_len
                or self._draft_greedy_local_max_buf is None
                or self._draft_greedy_local_arg_buf is None
                or self._draft_greedy_local_max_buf.dtype != value_dtype
                or self._draft_greedy_local_max_buf.device != device
                or self._draft_greedy_local_arg_buf.device != device
            ):
                cap = max(int(chunk_size), chunk_len)
                self._draft_greedy_local_max_buf = torch.empty(
                    (cap,), dtype=value_dtype, device=device
                )
                self._draft_greedy_local_arg_buf = torch.empty(
                    (cap,), dtype=torch.int64, device=device
                )
                self._draft_greedy_local_cap = cap
            return (
                self._draft_greedy_local_max_buf[:chunk_len],
                self._draft_greedy_local_arg_buf[:chunk_len],
            )

        # Fast path (common): single-rank greedy sampling over the base vocab shard.
        # Avoids extra max/id bookkeeping that is only needed for TP sync or added vocab.
        #
        # DFLASH draft sampling only materializes a small fixed block of hidden states
        # each step. On tp=1, splitting those states into many 256-token chunks adds
        # extra matmul/argmax launches without reducing peak memory meaningfully.
        if tp_size == 1 and num_added == 0:
            fast_chunk_size = max(int(chunk_size), 1024)
            for start in range(0, num_tokens, fast_chunk_size):
                end = min(num_tokens, start + fast_chunk_size)
                hs = _cast_hs(hidden_states[start:end])
                if num_org > 0:
                    base_logits = torch.matmul(hs, weight[:num_org].T)
                    local_max, local_arg = _ensure_local_reduce_buffers(
                        end - start, base_logits.dtype, hs.device
                    )
                    torch.max(base_logits, dim=-1, out=(local_max, local_arg))
                    out_tokens[start:end].copy_(local_arg)
                    out_tokens[start:end].add_(org_vocab_start)
                else:
                    out_tokens[start:end] = 0
            return out_tokens

        for start in range(0, num_tokens, int(chunk_size)):
            end = min(num_tokens, start + int(chunk_size))
            hs = _cast_hs(hidden_states[start:end])
            chunk_len = int(hs.shape[0])

            # Base vocab logits.
            if num_org > 0:
                base_logits = torch.matmul(hs, weight[:num_org].T)
                local_max, local_arg = _ensure_local_reduce_buffers(
                    chunk_len, base_logits.dtype, hs.device
                )
                torch.max(base_logits, dim=-1, out=(local_max, local_arg))
            else:
                local_max = torch.full(
                    (chunk_len,),
                    torch.finfo(weight_dtype).min,
                    dtype=weight_dtype,
                    device=hs.device,
                )
                local_arg = torch.zeros(
                    (chunk_len,), dtype=torch.int64, device=hs.device
                )

            # Added vocab logits (e.g., LoRA-added embeddings), if present.
            if num_added > 0:
                added_slice_start = num_org_padded
                added_slice_end = num_org_padded + num_added
                added_logits = torch.matmul(
                    hs, weight[added_slice_start:added_slice_end].T
                )
                added_max, added_arg = torch.max(added_logits, dim=-1)
                use_added = added_max > local_max
                local_max = torch.where(use_added, added_max, local_max)
                # For base/added conversion below, keep local_arg expressed in the full local
                # weight index space (base + padding + added), matching `lm_head.weight`.
                local_arg = torch.where(
                    use_added, added_arg.to(local_arg.dtype) + num_org_padded, local_arg
                )

            # Convert local argmax indices to global token ids.
            if num_added == 0:
                local_arg.add_(org_vocab_start)
                global_ids = local_arg
            else:
                global_ids = torch.empty(
                    (chunk_len,), dtype=torch.int64, device=hs.device
                )
                is_base = local_arg < num_org
                global_ids[is_base] = org_vocab_start + local_arg[is_base]
                global_ids[~is_base] = added_vocab_start + (
                    local_arg[~is_base] - num_org_padded
                )

            if tp_size == 1:
                out_tokens[start:end] = global_ids.to(torch.long)
                continue

            # Gather per-rank maxima and associated global ids, then select the global max.
            needed = tp_size * chunk_len
            chunk_cap = int(chunk_size)
            if (
                self._draft_greedy_gather_cap < needed
                or self._draft_greedy_gathered_max_buf is None
                or self._draft_greedy_gathered_ids_buf is None
                or self._draft_greedy_gathered_max_buf.dtype != local_max.dtype
                or self._draft_greedy_gathered_max_buf.device != hs.device
            ):
                # Allocate enough space for the max chunk size to avoid reallocations.
                cap = tp_size * chunk_cap
                self._draft_greedy_gathered_max_buf = torch.empty(
                    (cap,), dtype=local_max.dtype, device=hs.device
                )
                self._draft_greedy_gathered_ids_buf = torch.empty(
                    (cap,), dtype=global_ids.dtype, device=hs.device
                )
                self._draft_greedy_gather_cap = cap

            if (
                self._draft_greedy_index_cap < chunk_len
                or self._draft_greedy_best_rank_buf is None
                or self._draft_greedy_rank_index_buf is None
                or self._draft_greedy_selected_ids_buf is None
                or self._draft_greedy_best_rank_buf.device != hs.device
                or self._draft_greedy_selected_ids_buf.device != hs.device
            ):
                self._draft_greedy_best_rank_buf = torch.empty(
                    (chunk_cap,), dtype=torch.int64, device=hs.device
                )
                self._draft_greedy_rank_index_buf = torch.empty(
                    (1, chunk_cap), dtype=torch.int64, device=hs.device
                )
                self._draft_greedy_selected_ids_buf = torch.empty(
                    (1, chunk_cap), dtype=torch.int64, device=hs.device
                )
                self._draft_greedy_index_cap = chunk_cap

            gathered_max = self._draft_greedy_gathered_max_buf[:needed]
            gathered_ids = self._draft_greedy_gathered_ids_buf[:needed]

            tp_group.all_gather_into_tensor(gathered_max, local_max.contiguous())
            tp_group.all_gather_into_tensor(gathered_ids, global_ids.contiguous())
            gathered_max = gathered_max.view(tp_size, chunk_len)
            gathered_ids = gathered_ids.view(tp_size, chunk_len)

            best_rank = self._draft_greedy_best_rank_buf[:chunk_len]
            torch.argmax(gathered_max, dim=0, out=best_rank)

            rank_index = self._draft_greedy_rank_index_buf[:, :chunk_len]
            rank_index[0].copy_(best_rank)
            selected_ids = self._draft_greedy_selected_ids_buf[:, :chunk_len]
            torch.gather(gathered_ids, 0, rank_index, out=selected_ids)
            out_tokens[start:end].copy_(selected_ids.view(-1))

        return out_tokens

    def _draft_write_ids(
        self, plan: IterationIds, kind=IdSpaceKind.FULL
    ) -> Optional[torch.Tensor]:
        """The plan's write ids as the draft pool indexes them: the target's
        physical ids for a fused draft, the virtual ids for a private one."""
        return plan.write_ids(self.draft_model_runner.runner_ids, kind=kind)

    def _mla_context_kv(self) -> Optional["MlaContextKV"]:
        """The ROCm monokernel's stacked context-KV writer, or None."""
        if "_mla_ctx" not in self.__dict__:
            from sglang.srt.speculative.dflash_mla_ctx import MlaContextKV

            self._mla_ctx = MlaContextKV.for_worker(self)
        return self._mla_ctx

    def _append_target_hidden_to_draft_kv_by_loc(
        self,
        *,
        target_hidden: torch.Tensor,
        cache_loc: torch.Tensor,
        positions: torch.Tensor,
        cache_loc_2d: Optional[torch.Tensor] = None,
        commit_lens: Optional[torch.Tensor] = None,
        extend_lens: Optional[torch.Tensor] = None,
        swa_cache_loc: Optional[torch.Tensor] = None,
        projected: bool = False,
        corrector_locs: Optional[torch.Tensor] = None,
        ring_cache_loc_2d: Optional[torch.Tensor] = None,
    ) -> None:
        """Materialize target context features into the draft KV cache at explicit slots.

        ``ring_cache_loc_2d``: the same rows also go to the rank-local draft window
        ring (`draft_window_ring`) at these locs; with ``cache_loc_2d`` only.

        `projected=True`: `target_hidden` already went through `project_target_hidden`.

        For the spec-v2 overlap path, callers can pass dense `[bs, block_size]`
        `cache_loc_2d` plus `commit_lens`; the prefix-valid writer then commits
        only the live prefix rows without constructing masked/packed index tensors.
        `cache_loc_2d` holds the same ids as `cache_loc`, row-major.
        """
        if target_hidden is None:
            raise RuntimeError("DFLASH missing target hidden context features.")
        if target_hidden.numel() == 0:
            return
        if target_hidden.ndim != 2:
            raise ValueError(
                "DFLASH target_hidden must be 2D, "
                f"got shape={tuple(target_hidden.shape)}."
            )

        if cache_loc.ndim != 1:
            raise ValueError(
                f"DFLASH cache_loc must be 1D, got shape={tuple(cache_loc.shape)}."
            )
        if positions.ndim != 1:
            raise ValueError(
                f"DFLASH positions must be 1D, got shape={tuple(positions.shape)}."
            )
        num_tokens = int(target_hidden.shape[0])
        # Drop trailing alignment-padding rows (from TP/EP-size rounding)
        # before materializing into the draft KV; they would corrupt other
        # requests' cache slots.
        expected_tokens = int(cache_loc.numel())
        if num_tokens > expected_tokens:
            if not getattr(self, "_logged_padding_trim", False):
                logger.warning(
                    "DFLASH target_hidden has %d trailing padding row(s); trimming "
                    "to cache_loc length=%d (target_hidden=%d). Logged once per worker.",
                    num_tokens - expected_tokens,
                    expected_tokens,
                    num_tokens,
                )
                self._logged_padding_trim = True
            target_hidden = target_hidden[:expected_tokens]
            num_tokens = expected_tokens
        if int(cache_loc.numel()) != num_tokens:
            raise ValueError(
                "DFLASH cache_loc length mismatch: "
                f"cache_loc={int(cache_loc.numel())}, target_hidden={num_tokens}."
            )
        if int(positions.numel()) != num_tokens:
            raise ValueError(
                "DFLASH positions length mismatch: "
                f"positions={int(positions.numel())}, target_hidden={num_tokens}."
            )
        if cache_loc_2d is not None:
            if cache_loc_2d.ndim != 2:
                raise ValueError(
                    "DFLASH cache_loc_2d must be 2D, "
                    f"got shape={tuple(cache_loc_2d.shape)}."
                )
            if int(cache_loc_2d.numel()) != num_tokens:
                raise ValueError(
                    "DFLASH cache_loc_2d size mismatch: "
                    f"cache_loc_2d={int(cache_loc_2d.numel())}, target_hidden={num_tokens}."
                )
            if commit_lens is None:
                raise ValueError(
                    "DFLASH cache_loc_2d requires commit_lens for prefix-valid writes."
                )

        if swa_cache_loc is not None and swa_cache_loc.shape != cache_loc.shape:
            raise ValueError(
                "DFLASH full and window cache locations must have matching shapes."
            )
        if ring_cache_loc_2d is not None and (
            cache_loc_2d is None or ring_cache_loc_2d.shape != cache_loc_2d.shape
        ):
            raise ValueError(
                "DFLASH draft window ring locations take the shape of cache_loc_2d."
            )

        device = self.model_runner.device
        if cache_loc.device != device:
            cache_loc = cache_loc.to(device, non_blocking=True)
        if swa_cache_loc is not None:
            swa_cache_loc = swa_cache_loc.to(
                device=device, dtype=torch.int64, non_blocking=True
            )
        if positions.device != device:
            positions = positions.to(device, non_blocking=True)
        if target_hidden.device != device:
            target_hidden = target_hidden.to(device, non_blocking=True)

        if cache_loc.dtype != torch.int64:
            cache_loc = cache_loc.to(torch.int64)
        if positions.dtype != torch.int64:
            positions = positions.to(torch.int64)
        if cache_loc_2d is not None:
            if cache_loc_2d.device != device:
                cache_loc_2d = cache_loc_2d.to(device, non_blocking=True)
            if cache_loc_2d.dtype != torch.int64:
                cache_loc_2d = cache_loc_2d.to(torch.int64)
        if commit_lens is not None:
            if commit_lens.device != device:
                commit_lens = commit_lens.to(device, non_blocking=True)
            if commit_lens.dtype != torch.int32:
                commit_lens = commit_lens.to(torch.int32)

        # `cache_loc` arrives in the draft pool's id space (`_draft_write_ids`);
        # the callers' window buffers stay virtual for the compact
        # req_to_token rebuild.
        with (
            torch.inference_mode(),
            draft_tp_context(self.draft_parallel_layout),
        ):
            ctx_hidden = (
                target_hidden
                if projected
                else self.draft_model.project_target_hidden(target_hidden)
            )
            if corrector_locs is not None:
                self.corrector_context.write(
                    corrector_locs, self.corrector.project_context(ctx_hidden)
                )
            if self.lilicorr is not None:
                self._lilicorr_anchor = publish_anchor(
                    draft_sampler=self._draft_sampler,
                    ctx_hidden=ctx_hidden,
                    extend_lens=extend_lens,
                    commit_lens=commit_lens,
                )

            if cache_loc_2d is not None:
                bs = int(commit_lens.shape[0])
                if int(cache_loc_2d.shape[0]) != bs:
                    raise ValueError(
                        "DFLASH cache_loc_2d batch size mismatch: "
                        f"cache_loc_2d={tuple(cache_loc_2d.shape)}, commit_lens={tuple(commit_lens.shape)}."
                    )
                if bs == 0:
                    return
                if ring_cache_loc_2d is not None:
                    # The rank-local window ring serves MLA drafts only.
                    self._append_mla_context_kv_with_ring(
                        ctx_hidden=ctx_hidden,
                        positions=positions,
                        cache_loc=cache_loc,
                        cache_loc_2d=cache_loc_2d,
                        commit_lens=commit_lens,
                        swa_cache_loc=swa_cache_loc,
                        ring_cache_loc_2d=ring_cache_loc_2d,
                    )
                    return
                if self._use_fused_kv_materialize and self._fused_kv_helper is not None:
                    try:
                        self._append_target_hidden_fused(
                            ctx_hidden=ctx_hidden,
                            ctx_positions=positions,
                            ctx_cache_loc=cache_loc,
                            ctx_swa_cache_loc=swa_cache_loc,
                            ctx_cache_loc_2d=cache_loc_2d,
                            commit_lens=commit_lens,
                        )
                        return
                    except Exception as e:
                        logger.warning(
                            "DFLASH fused prefix-direct KV append failed; falling back to the per-layer prefix-direct path: %s",
                            e,
                        )
                        self._use_fused_kv_materialize = False
                        self._fused_kv_helper = None

                if is_gfx95_supported() and (ctx := self._mla_context_kv()) is not None:
                    pool = self.draft_model_runner.token_to_kv_pool
                    ctx.write(pool, positions, ctx_hidden, cache_loc_2d, commit_lens)
                    return
                for layer in self.draft_model.layers:
                    attn = layer.self_attn
                    layer_ctx_hidden = self.draft_model.prepare_context_hidden_for_kv(
                        layer, ctx_hidden
                    )
                    if isinstance(attn, DFlashMLAAttention):
                        attn.write_context_kv(
                            pool=self.draft_model_runner.token_to_kv_pool,
                            positions=positions,
                            hidden_states=layer_ctx_hidden,
                            cache_loc=cache_loc,
                            swa_cache_loc=swa_cache_loc,
                            cache_loc_2d=cache_loc_2d,
                            commit_lens=commit_lens,
                        )
                        continue
                    k, v = attn.kv_proj_only(layer_ctx_hidden)
                    k = attn.apply_k_norm(k)
                    k = attn.apply_k_rope(positions, k)
                    k = k.view(-1, attn.num_kv_heads, attn.head_dim)
                    v = v.view(-1, attn.num_kv_heads, attn.head_dim)

                    self.draft_model_runner.token_to_kv_pool.layer_router.layer(
                        attn.attn.layer_id
                    ).store_prefix(
                        attn.attn,
                        KVWriteLoc(
                            cache_loc_2d,
                            window_locs=layer_window_locs(
                                self.draft_model_runner.token_to_kv_pool,
                                attn.attn.layer_id,
                                swa_cache_loc.view_as(cache_loc_2d)
                                if swa_cache_loc is not None
                                else None,
                            ),
                            physical=True,
                        ),
                        commit_lens,
                        k,
                        v,
                        # ROCm: a unit scale where the layer has none, so the fused fp8
                        # write (one launch) replaces the eager clamp / cast / write fallback
                        _unit_scale_on_hip(attn.attn.k_scale),
                        _unit_scale_on_hip(attn.attn.v_scale),
                    )
                return

            if self._use_fused_kv_materialize and self._fused_kv_helper is not None:
                try:
                    self._append_target_hidden_fused(
                        ctx_hidden=ctx_hidden,
                        ctx_positions=positions,
                        ctx_cache_loc=cache_loc,
                        ctx_swa_cache_loc=swa_cache_loc,
                    )
                    return
                except Exception as e:
                    logger.warning(
                        "DFLASH fused KV append-by-loc failed; falling back to sequential path: %s",
                        e,
                    )
                    self._use_fused_kv_materialize = False
                    self._fused_kv_helper = None

            self._append_target_hidden_sequential(
                ctx_hidden=ctx_hidden,
                ctx_positions=positions,
                ctx_cache_loc=cache_loc,
                ctx_swa_cache_loc=swa_cache_loc,
            )

    def _append_mla_context_kv_with_ring(
        self,
        *,
        ctx_hidden: torch.Tensor,
        positions: torch.Tensor,
        cache_loc: torch.Tensor,
        cache_loc_2d: torch.Tensor,
        commit_lens: torch.Tensor,
        swa_cache_loc: Optional[torch.Tensor],
        ring_cache_loc_2d: torch.Tensor,
    ) -> None:
        """A verify block's committed rows into the draft pool (its DCP owner rule)
        and into the rank-local window ring (every row), one projection per layer."""
        ring_pool = self.draft_window_ring.pool
        for layer in self.draft_model.layers:
            attn = layer.self_attn
            if not isinstance(attn, DFlashMLAAttention):
                raise RuntimeError(
                    "DFLASH draft window ring serves MLA draft layers only, got "
                    f"{type(attn).__name__}."
                )
            attn.write_context_kv(
                pool=self.draft_model_runner.token_to_kv_pool,
                positions=positions,
                hidden_states=self.draft_model.prepare_context_hidden_for_kv(
                    layer, ctx_hidden
                ),
                cache_loc=cache_loc,
                swa_cache_loc=swa_cache_loc,
                cache_loc_2d=cache_loc_2d,
                commit_lens=commit_lens,
                ring_pool=ring_pool,
                ring_cache_loc_2d=ring_cache_loc_2d,
            )

    def _append_target_hidden_decode(
        self,
        *,
        target_hidden: torch.Tensor,
        cache_loc: torch.Tensor,
        positions: torch.Tensor,
        cache_loc_2d: torch.Tensor,
        commit_lens: torch.Tensor,
        swa_cache_loc: Optional[torch.Tensor] = None,
        corrector_locs: Optional[torch.Tensor] = None,
        corrector_req_pool_indices: Optional[torch.Tensor] = None,
        ring_cache_loc: Optional[torch.Tensor] = None,
    ) -> None:
        """Append a verify block's target features to the draft KV and, for a
        transformer-corrector draft, to the corrector's window.

        The window is written at ``corrector_locs`` when given, else at the
        locations ``corrector_req_pool_indices`` derives (`verify_locs`). An aux
        graph takes either one as a static input, so its replay always writes the
        window."""
        # The aux graphs hold no sliding-window locations: such drafts append eagerly.
        # So does a batch past the target's decode graphs, which runs eagerly too:
        # prewarm_after_kv_sizing captures every batch size up to there.
        bs = int(cache_loc_2d.shape[0])
        capture_bs = self.model_runner.decode_cuda_graph_capture_bs
        if (
            not self._use_aux_graph
            or swa_cache_loc is not None
            or bs > max(capture_bs, default=0)
        ):
            if corrector_locs is None and corrector_req_pool_indices is not None:
                corrector_locs = self.corrector_context.verify_locs(
                    corrector_req_pool_indices, positions.view(bs, -1), commit_lens
                )
            self._append_target_hidden_to_draft_kv_by_loc(
                target_hidden=target_hidden,
                cache_loc=cache_loc,
                positions=positions,
                cache_loc_2d=cache_loc_2d,
                commit_lens=commit_lens,
                swa_cache_loc=swa_cache_loc,
                corrector_locs=corrector_locs,
                ring_cache_loc_2d=(
                    None
                    if ring_cache_loc is None
                    else ring_cache_loc.view(cache_loc_2d.shape)
                ),
            )
            return
        # A TP-split fc all-reduces, so project on the main stream in program order;
        # the aux graph may replay on a side stream beside other collectives.
        projected = self.draft_model.fc_tp_columns is not None
        if projected:
            with torch.inference_mode(), draft_tp_context(self.draft_parallel_layout):
                target_hidden = self.draft_model.project_target_hidden(target_hidden)

        inputs = (target_hidden, cache_loc, positions, commit_lens)
        # The window ring's locs ride as a static input of their own.
        has_ring = ring_cache_loc is not None
        if has_ring:
            inputs += (ring_cache_loc,)
        if corrector_locs is not None:
            corrector_input = "locs"
            inputs += (corrector_locs,)
        elif corrector_req_pool_indices is not None:
            corrector_input = "req_pool_indices"
            inputs += (corrector_req_pool_indices[:bs],)
        else:
            corrector_input = None
        # The key names the corrector input: a graph captured without one never
        # writes the window, and must not serve a round that has one.
        key = (
            tuple(target_hidden.shape),
            tuple(cache_loc_2d.shape),
            corrector_input,
            has_ring,
            tuple((t.dtype, tuple(t.shape)) for t in inputs[1:]),
        )
        entry = self._aux_graphs.get(key)
        if entry is None:
            # One capture stream, memory pool and set of input buffers (sized for
            # the largest decode graph) serve every key: the graphs replay one at a
            # time, as each round joins the last replay before writing the inputs.
            max_bs = max(capture_bs)
            # Rows per request of each input: the block's rows, one per request.
            buffers = self._aux_input_buffers(inputs, bs=bs, max_bs=max_bs)
            static = tuple(buf[: t.shape[0]] for buf, t in zip(buffers, inputs))
            for dst, src in zip(static, inputs):
                dst.copy_(src)
            hidden_buf, loc_buf, pos_buf, commit_buf, *rest = static
            ring_buf = rest.pop(0) if has_ring else None
            corrector_buf = rest[0] if rest else None

            def append():
                locs = corrector_buf
                if corrector_input == "req_pool_indices":
                    locs = self.corrector_context.verify_locs(
                        corrector_buf, pos_buf.view(bs, -1), commit_buf
                    )
                self._append_target_hidden_to_draft_kv_by_loc(
                    target_hidden=hidden_buf,
                    cache_loc=loc_buf,
                    positions=pos_buf,
                    cache_loc_2d=loc_buf.view(cache_loc_2d.shape),
                    commit_lens=commit_buf,
                    projected=projected,
                    corrector_locs=locs,
                    ring_cache_loc_2d=(
                        None if ring_buf is None else ring_buf.view(cache_loc_2d.shape)
                    ),
                )

            stream = self._aux_capture_stream
            current = torch.cuda.current_stream(target_hidden.device)
            stream.wait_stream(current)
            # Warm-up before capture: rewriting only the committed rows is idempotent.
            with torch.cuda.stream(stream):
                append()
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._aux_pool, stream=stream):
                append()
            current.wait_stream(stream)
            entry = (static, graph)
            self._aux_graphs[key] = entry
            logger.info(
                "DFLASH aux CUDA graph captured rows=%d corrector=%s window_ring=%s",
                target_hidden.shape[0],
                corrector_input,
                has_ring,
            )
        elif self._batched_small_copy and try_small_copy(
            list(entry[0][1:]), list(inputs[1:])
        ):
            entry[0][0].copy_(inputs[0])
        else:
            for dst, src in zip(entry[0], inputs):
                dst.copy_(src)
        if self._aux_overlap:
            self._replay_aux_overlapped(entry[1])
        else:
            entry[1].replay()

    def _aux_input_buffers(
        self, inputs: Tuple[torch.Tensor, ...], *, bs: int, max_bs: int
    ) -> Tuple[torch.Tensor, ...]:
        """Max-size static buffers for the aux graph inputs, shared by every key
        whose inputs have the same dtypes and per-request shapes."""
        if self._aux_input_sets is None:
            self._aux_input_sets = {}
            self._aux_pool = torch.cuda.graph_pool_handle()
            self._aux_capture_stream = torch.cuda.Stream(device=inputs[0].device)
        sig = tuple((t.dtype, tuple(t.shape[1:]), t.shape[0] // bs) for t in inputs)
        buffers = self._aux_input_sets.get(sig)
        if buffers is None:
            buffers = tuple(
                t.new_zeros((t.shape[0] // bs * max_bs, *t.shape[1:])) for t in inputs
            )
            self._aux_input_sets[sig] = buffers
        return buffers

    def _replay_aux_overlapped(self, graph: torch.cuda.CUDAGraph) -> None:
        current = torch.cuda.current_stream(self.device)
        if self._aux_stream is None:
            self._aux_stream = torch.cuda.Stream(device=self.device)
            self._aux_done = torch.cuda.Event()
        self._aux_stream.wait_stream(current)
        with torch.cuda.stream(self._aux_stream):
            graph.replay()
        self._aux_done.record(self._aux_stream)
        self._aux_pending = True

    def _join_aux(self) -> None:
        if self._aux_pending:
            torch.cuda.current_stream(self.device).wait_event(self._aux_done)
            self._aux_pending = False

    # ---- The aux append split around the accept (a megakernel runtime's round).
    #
    # The aux graph projects the whole verify block and then writes only the
    # committed rows, so all of it waits for the accept. Split in two, the
    # projection (the context fc, the corrector's context and each MLA draft
    # layer's normalized latent and rotated k_pe) replays on the aux side stream
    # right after the verify, beside the accept and the recurrent commit; after
    # the accept, a second graph writes the committed rows and the corrector's
    # window. Same kernels on the same inputs as the one-graph append, so the
    # draft KV and the window hold the same bytes.

    def _aux_split_available(self, *, bs: int) -> bool:
        """Whether the split aux append serves a decode block of ``bs`` requests:
        the aux graph on its side stream, MLA draft layers written per layer (no
        fused writer, as with a draft window ring; no ROCm context writer), no
        lilicorr anchor."""
        capture_bs = self.model_runner.decode_cuda_graph_capture_bs
        return (
            self._aux_overlap
            and self.lilicorr is None
            and (
                self.draft_window_ring is not None
                or not (
                    self._use_fused_kv_materialize
                    and self._fused_kv_helper is not None
                )
            )
            and not is_gfx95_supported()
            and 0 < bs <= max(capture_bs, default=0)
            and all(
                isinstance(layer.self_attn, DFlashMLAAttention)
                for layer in self.draft_model.layers
            )
        )

    def _aux_side_stream(self) -> torch.cuda.Stream:
        if self._aux_stream is None:
            self._aux_stream = torch.cuda.Stream(device=self.device)
            self._aux_done = torch.cuda.Event()
        return self._aux_stream

    def _aux_split_buffer(self, name: str, shape, dtype) -> torch.Tensor:
        if self._aux_split_bufs is None:
            self._aux_split_bufs = {}
        key = (name, tuple(shape), dtype)
        buf = self._aux_split_bufs.get(key)
        if buf is None:
            buf = torch.zeros(shape, dtype=dtype, device=self.device)
            self._aux_split_bufs[key] = buf
        return buf

    def _aux_project_decode(
        self, *, target_hidden: torch.Tensor, positions: torch.Tensor, bs: int
    ) -> bool:
        """The commit-independent part of a decode block's aux append, replayed on
        the aux side stream behind the current stream (the verify). False, with
        nothing launched: not served (``_aux_split_available``); append with
        ``_append_target_hidden_decode`` instead. ``_aux_store_decode`` must follow
        in the same round."""
        if not self._aux_split_available(bs=bs):
            return False
        rows = int(positions.numel())
        if rows % bs:
            return False
        # Trailing alignment-padding rows are not the block's.
        target_hidden = target_hidden[:rows]
        stream = self._aux_side_stream()
        current = torch.cuda.current_stream(self.device)
        # A TP-split fc all-reduces: project in program order, on this stream.
        projected = self.draft_model.fc_tp_columns is not None
        if projected:
            with torch.inference_mode(), draft_tp_context(self.draft_parallel_layout):
                target_hidden = self.draft_model.project_target_hidden(target_hidden)
            target_hidden.record_stream(stream)
        capture_bs = self.model_runner.decode_cuda_graph_capture_bs
        max_rows = max(capture_bs) * (rows // bs)
        width = int(target_hidden.shape[-1])
        hidden_buf = self._aux_split_buffer(
            "hidden", (max_rows, width), target_hidden.dtype
        )[:rows]
        pos_buf = self._aux_split_buffer("positions", (max_rows,), torch.int64)[:rows]
        key = ("project", rows, width, target_hidden.dtype, projected)
        entry = self._aux_graphs.get(key)
        if entry is None:
            if self._aux_input_sets is None:
                self._aux_input_sets = {}
                self._aux_pool = torch.cuda.graph_pool_handle()
                self._aux_capture_stream = torch.cuda.Stream(device=self.device)
            hidden_buf.copy_(target_hidden)
            pos_buf.copy_(positions)
            corrector = self.corrector if self.corrector_context is not None else None

            def project():
                with (
                    torch.inference_mode(),
                    draft_tp_context(self.draft_parallel_layout),
                ):
                    ctx_hidden = (
                        hidden_buf
                        if projected
                        else self.draft_model.project_target_hidden(hidden_buf)
                    )
                    context = (
                        None if corrector is None else corrector.project_context(ctx_hidden)
                    )
                    kv = [
                        layer.self_attn.project_context_kv(
                            pos_buf,
                            self.draft_model.prepare_context_hidden_for_kv(
                                layer, ctx_hidden
                            ),
                        )
                        for layer in self.draft_model.layers
                    ]
                return context, kv

            capture = self._aux_capture_stream
            capture.wait_stream(current)
            with torch.cuda.stream(capture):
                project()
            current.wait_stream(capture)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._aux_pool, stream=capture):
                outputs = project()
            current.wait_stream(capture)
            entry = (graph, outputs)
            self._aux_graphs[key] = entry
            logger.info(
                "DFLASH aux projection CUDA graph captured rows=%d corrector=%s",
                rows,
                corrector is not None,
            )
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            hidden_buf.copy_(target_hidden)
            pos_buf.copy_(positions)
            entry[0].replay()
        self._aux_projected = (rows, bs, entry[1], pos_buf)
        return True

    def _aux_store_decode(
        self,
        *,
        cache_loc: torch.Tensor,
        cache_loc_2d: torch.Tensor,
        commit_lens: torch.Tensor,
        corrector_req_pool_indices: Optional[torch.Tensor] = None,
        ring_cache_loc: Optional[torch.Tensor] = None,
    ) -> None:
        """After the accept: the committed rows of this round's projection
        (``_aux_project_decode``) into the draft KV at ``cache_loc`` (and, given
        ``ring_cache_loc``, into the draft window ring at those locations, as
        ``_append_target_hidden_decode``), and, given
        ``corrector_req_pool_indices``, into the corrector's window at the
        locations SGLang's round writes (`verify_locs`, inside the graph). On the
        aux side stream, as ``_append_target_hidden_decode``: the round returns
        ``_aux_done`` and the next draft joins it."""
        projected = self._aux_projected
        self._aux_projected = None
        if projected is None:
            raise RuntimeError("DFLASH aux store without this round's projection")
        rows, bs, (context, kv), pos_buf = projected
        if tuple(cache_loc_2d.shape) != (bs, rows // bs):
            raise ValueError(
                f"DFLASH aux store: {tuple(cache_loc_2d.shape)=} for {rows} rows"
            )
        capture_bs = self.model_runner.decode_cuda_graph_capture_bs
        max_bs = max(capture_bs)
        block = rows // bs
        loc_buf = self._aux_split_buffer("loc", (max_bs * block,), torch.int64)[:rows]
        commit_buf = self._aux_split_buffer("commit", (max_bs,), torch.int32)[:bs]
        inputs = [cache_loc, commit_lens]
        statics = [loc_buf, commit_buf]
        has_ring = ring_cache_loc is not None
        if has_ring:
            if self.draft_window_ring is None:
                raise ValueError("DFLASH aux store: ring locations without a window ring")
            ring_buf = self._aux_split_buffer(
                "ring_loc", (max_bs * block,), ring_cache_loc.dtype
            )[:rows]
            inputs.append(ring_cache_loc.reshape(-1))
            statics.append(ring_buf)
        corrector = (
            corrector_req_pool_indices is not None
            and context is not None
            and self.corrector_context is not None
        )
        if corrector:
            rpi_buf = self._aux_split_buffer(
                "corrector_rpi", (max_bs,), corrector_req_pool_indices.dtype
            )[:bs]
            inputs.append(corrector_req_pool_indices[:bs])
            statics.append(rpi_buf)
        key = ("store", rows, bs, corrector, has_ring, id(kv))
        fused = self._r5b_store_kernel(
            key=key,
            kv=kv,
            context=context if corrector else None,
            rows=rows,
            bs=bs,
            has_ring=has_ring,
        )
        check = fused is not None and self._r5b_check_left > 0
        ref_key = key
        if fused is not None:
            key = ("store_fused",) + key[1:]
        entry = self._aux_graphs.get(key)
        if entry is None or not (
            self._batched_small_copy and try_small_copy(statics, inputs)
        ):
            for dst, src in zip(statics, inputs):
                dst.copy_(src)
        if check:
            # Parity check (SGLANG_DFLASH_R5B_CHECK): SGLang's writers, then the
            # fused kernel over the same rows; every touched row must match.
            self._r5b_check_left -= 1
            ref_entry = self._aux_graphs.get(ref_key)
            if ref_entry is None:
                ref_entry = self._capture_aux_store(
                    ref_key, None, statics, pos_buf, kv, context, rows, bs, block,
                    corrector, has_ring,
                )
            snap = dict(
                loc=loc_buf,
                ring_loc=ring_buf if has_ring else None,
                corrector_rpi=rpi_buf if corrector else None,
                positions=pos_buf,
            )
        if entry is None:
            entry = self._capture_aux_store(
                key, fused, statics, pos_buf, kv, context, rows, bs, block,
                corrector, has_ring,
            )
        if check:
            self._r5b_parity_check(ref_entry, entry, fused, snap)
        self._replay_aux_overlapped(entry)

    def _r5b_store_kernel(
        self, *, key, kv, context, rows: int, bs: int, has_ring: bool
    ) -> Optional[FusedAuxStore]:
        """R5-B's fused store for this store graph's key, or None (switched off,
        or the layout declined: SGLang's writers, as v11mk)."""
        if self._r5b_fused is None:
            # The switch is read once per worker (every rank reads the same env).
            self._r5b_fused = {}
            self._r5b_declined = set()
            self._r5b_store_on = "store" in r5b_parts()
            self._r5b_check_left = r5b_check_rounds() if self._r5b_store_on else 0
            self._r5b_check_stats = []
        if not self._r5b_store_on:
            return None
        if key in self._r5b_fused:
            return self._r5b_fused[key]
        fused, why = FusedAuxStore.build(
            attns=[layer.self_attn.attn_mqa for layer in self.draft_model.layers],
            kv=kv,
            pool=self.draft_model_runner.token_to_kv_pool,
            ring_pool=self.draft_window_ring.pool if has_ring else None,
            corrector_context=self.corrector_context if context is not None else None,
            context=context,
            rows=rows,
            bs=bs,
        )
        self._r5b_fused[key] = fused
        if get_parallel().tp_rank == 0:
            if fused is None:
                if why not in self._r5b_declined:
                    self._r5b_declined.add(why)
                    logger.warning(
                        "DFLASH R5-B fused aux store declined (SGLang's writers "
                        "store this round): %s",
                        why,
                    )
            else:
                logger.info("DFLASH R5-B fused aux store: %s", fused.describe())
        return fused

    def _capture_aux_store(
        self, key, fused, statics, pos_buf, kv, context, rows, bs, block, corrector,
        has_ring,
    ):
        """Captures one store graph over the static inputs: SGLang's per-layer
        writers (and the corrector's window), or R5-B's fused kernel."""
        loc_buf, commit_buf = statics[0], statics[1]
        rest = list(statics[2:])
        ring_buf = rest.pop(0) if has_ring else None
        rpi_buf = rest.pop(0) if corrector else None
        pool = self.draft_model_runner.token_to_kv_pool
        ring_pool = self.draft_window_ring.pool if has_ring else None
        current = torch.cuda.current_stream(self.device)

        def store():
            if fused is not None:
                fused.launch(
                    loc=loc_buf,
                    commit_lens=commit_buf,
                    ring_loc=ring_buf,
                    corrector_rpi=rpi_buf,
                    positions=pos_buf,
                )
                return
            with (
                torch.inference_mode(),
                draft_tp_context(self.draft_parallel_layout),
            ):
                if corrector:
                    locs = self.corrector_context.verify_locs(
                        rpi_buf, pos_buf.view(bs, -1), commit_buf
                    )
                    self.corrector_context.write(locs, context)
                for layer, (k_nope, k_pe) in zip(self.draft_model.layers, kv):
                    layer.self_attn.store_context_kv(
                        pool=pool,
                        k_nope=k_nope,
                        k_pe=k_pe,
                        cache_loc=loc_buf,
                        cache_loc_2d=loc_buf.view(bs, block),
                        commit_lens=commit_buf,
                        ring_pool=ring_pool,
                        ring_cache_loc_2d=(
                            ring_buf.view(bs, block) if has_ring else None
                        ),
                    )

        # Behind this round's projection (on the aux stream) and the accept.
        capture = self._aux_capture_stream
        capture.wait_stream(current)
        capture.wait_stream(self._aux_side_stream())
        # Warm-up before capture: rewriting only the committed rows is idempotent.
        with torch.cuda.stream(capture):
            store()
        current.wait_stream(capture)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._aux_pool, stream=capture):
            store()
        current.wait_stream(capture)
        entry = graph
        self._aux_graphs[key] = entry
        logger.info(
            "DFLASH aux store CUDA graph captured rows=%d corrector=%s "
            "window_ring=%s fused=%s",
            rows,
            corrector,
            has_ring,
            fused is not None,
        )
        return entry

    def _r5b_parity_check(self, ref_graph, fused_graph, fused, snap) -> None:
        """Replays SGLang's store graph, then the fused one, on the aux stream, and
        compares every row either may touch (synchronizes; check rounds only)."""
        stream = self._aux_side_stream()
        current = torch.cuda.current_stream(self.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            ref_graph.replay()
            a = fused.snapshot(**snap)
            fused_graph.replay()
            b = fused.snapshot(**snap)
        stream.synchronize()
        bad = [int((x != y).any(dim=-1).sum()) for x, y in zip(a, b)]
        rows = sum(int(x.shape[0]) for x in a)
        self._r5b_check_stats.append(sum(bad))
        n = len(self._r5b_check_stats)
        if sum(bad) or n <= 2 or self._r5b_check_left == 0:
            logger.info(
                "DFLASH R5-B parity check %d (tp rank %d): %d of %d touched rows differ "
                "(per target %s); total mismatching rows over %d checks: %d",
                n,
                get_parallel().tp_rank,
                sum(bad),
                rows,
                bad,
                n,
                sum(self._r5b_check_stats),
            )

    def _append_target_hidden_sequential(
        self,
        ctx_hidden: torch.Tensor,
        ctx_positions: torch.Tensor,
        ctx_cache_loc: torch.Tensor,
        ctx_swa_cache_loc: Optional[torch.Tensor] = None,
    ) -> None:
        for layer in self.draft_model.layers:
            attn = layer.self_attn
            layer_ctx_hidden = self.draft_model.prepare_context_hidden_for_kv(
                layer, ctx_hidden
            )
            if isinstance(attn, DFlashMLAAttention):
                attn.write_context_kv(
                    pool=self.draft_model_runner.token_to_kv_pool,
                    positions=ctx_positions,
                    hidden_states=layer_ctx_hidden,
                    cache_loc=ctx_cache_loc,
                    swa_cache_loc=ctx_swa_cache_loc,
                )
                continue
            if _is_npu:
                _, k, v = attn.forward_prepare_npu(ctx_positions, layer_ctx_hidden)
                # Keep V scaling consistent with forward().
                if attn.v_scale is not None:
                    v = v * attn.v_scale
            else:
                k, v = attn.kv_proj_only(layer_ctx_hidden)
                k = attn.apply_k_norm(k)
                k = attn.apply_k_rope(ctx_positions, k)
            k = k.view(-1, attn.num_kv_heads, attn.head_dim)
            v = v.view(-1, attn.num_kv_heads, attn.head_dim)
            self.draft_model_runner.token_to_kv_pool.layer_router.layer(
                attn.attn.layer_id
            ).store(
                attn.attn,
                KVWriteLoc(
                    ctx_cache_loc,
                    window_locs=layer_window_locs(
                        self.draft_model_runner.token_to_kv_pool,
                        attn.attn.layer_id,
                        ctx_swa_cache_loc,
                    ),
                    physical=True,
                ),
                k,
                v,
                attn.attn.k_scale,
                attn.attn.v_scale,
            )

    def _append_target_hidden_fused(
        self,
        ctx_hidden: torch.Tensor,
        ctx_positions: torch.Tensor,
        ctx_cache_loc: torch.Tensor,
        ctx_cache_loc_2d: Optional[torch.Tensor] = None,
        commit_lens: Optional[torch.Tensor] = None,
        ctx_swa_cache_loc: Optional[torch.Tensor] = None,
    ) -> None:
        """Fused KV materialization using batched projection + Triton kernel."""
        token_to_kv_pool = self.draft_model_runner.token_to_kv_pool
        if self._fused_kv_helper is None:
            raise RuntimeError("DFLASH fused KV helper is not initialized.")

        def _write_layer_kv(
            layer_idx: int,
            cache_k: torch.Tensor,
            cache_v: torch.Tensor,
        ) -> None:
            attn = self.draft_model.layers[layer_idx].self_attn.attn
            if ctx_cache_loc_2d is not None and commit_lens is not None:
                token_to_kv_pool.layer_router.layer(attn.layer_id).store_prefix(
                    attn,
                    KVWriteLoc(
                        ctx_cache_loc_2d,
                        window_locs=layer_window_locs(
                            token_to_kv_pool,
                            attn.layer_id,
                            ctx_swa_cache_loc.view_as(ctx_cache_loc_2d)
                            if ctx_swa_cache_loc is not None
                            else None,
                        ),
                        physical=True,
                    ),
                    commit_lens,
                    cache_k,
                    cache_v,
                    _unit_scale_on_hip(attn.k_scale),
                    _unit_scale_on_hip(attn.v_scale),
                )
            else:
                token_to_kv_pool.layer_router.layer(attn.layer_id).store(
                    attn,
                    KVWriteLoc(
                        ctx_cache_loc,
                        window_locs=layer_window_locs(
                            token_to_kv_pool, attn.layer_id, ctx_swa_cache_loc
                        ),
                        physical=True,
                    ),
                    cache_k,
                    cache_v,
                    attn.k_scale,
                    attn.v_scale,
                )

        self._fused_kv_helper.materialize(
            ctx_hidden=ctx_hidden,
            positions=ctx_positions,
            write_layer_kv=_write_layer_kv,
        )

    def _update_target_mamba_state_after_verify(
        self,
        *,
        batch: ScheduleBatch,
        seq_lens_pre_verify: torch.Tensor,
        seq_lens_post_verify: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Commit Mamba intermediate states for accepted verify steps.

        During TARGET_VERIFY, Mamba kernels run with `disable_state_update=True` and
        cache per-step intermediate states. After acceptance, we need to commit the
        state corresponding to each request's last accepted step.
        """
        if not self._need_mamba_verify_commit:
            return
        attn_backend = self.target_worker.model_runner.attn_backend

        mamba_steps_to_track = None
        if self._use_commit_metadata:
            bs = commit_lens.numel()
            if (
                self._mamba_commit_buffers is None
                or self._mamba_commit_buffers[0].numel() < bs
            ):
                self._mamba_commit_buffers = tuple(
                    torch.empty_like(commit_lens, dtype=torch.int64) for _ in range(2)
                )
            last_buf, track_buf = self._mamba_commit_buffers
            last_correct_step_indices = last_buf[:bs]
            has_track = batch.mamba_track_indices is not None
            _prepare_dflash_mamba_commit(
                seq_lens_pre_verify,
                commit_lens,
                last_correct_step_indices,
                track_buf[:bs],
                mamba_track_grid(batch.tree_cache.page_size) if has_track else 1,
                has_track,
            )
            if has_track:
                mamba_steps_to_track = track_buf[:bs]
        else:
            last_correct_step_indices = commit_lens.to(torch.int64) - 1
            if batch.mamba_track_indices is not None:
                mamba_track_interval = mamba_track_grid(batch.tree_cache.page_size)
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
                    to_track_ith < commit_lens.to(to_track_ith.dtype)
                )
                mamba_steps_to_track = torch.where(
                    can_track_mask,
                    to_track_ith.to(torch.int64),
                    torch.full_like(to_track_ith, -1, dtype=torch.int64),
                )

        model_runner = self.target_worker.model_runner
        if hasattr(attn_backend, "update_mamba_state_after_mtp_verify"):
            attn_backend.update_mamba_state_after_mtp_verify(
                last_correct_step_indices=last_correct_step_indices,
                mamba_track_indices=batch.mamba_track_indices,
                mamba_steps_to_track=mamba_steps_to_track,
                model=model_runner.model,
                req_pool_indices=batch.req_pool_indices[: commit_lens.shape[0]],
            )

    def _ensure_accept_bonus_buffers(self, bs: int) -> None:
        if self._accept_bonus_buffer_cap >= int(bs):
            return

        new_cap = max(
            int(bs),
            (
                self._accept_bonus_buffer_cap * 2
                if self._accept_bonus_buffer_cap > 0
                else int(bs)
            ),
        )
        device = self.device
        block_size = int(self.block_size)
        self._accept_len_buf = torch.empty((new_cap,), dtype=torch.int32, device=device)
        self._commit_lens_bufs = [
            torch.empty((new_cap,), dtype=torch.int32, device=device) for _ in range(2)
        ]
        # int64 keeps the downstream .to(torch.int64) a no-op.
        self._bonus_id_bufs = [
            torch.empty((new_cap,), dtype=torch.int64, device=device) for _ in range(2)
        ]
        self._out_tokens_bufs = [
            torch.empty((new_cap, block_size), dtype=torch.int64, device=device)
            for _ in range(2)
        ]
        self._new_seq_lens_bufs = [
            torch.empty((new_cap,), dtype=torch.int64, device=device) for _ in range(2)
        ]
        self._accept_bonus_buffer_cap = new_cap

    def _next_accept_bonus_buffers(
        self, bs: int
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        self._ensure_accept_bonus_buffers(bs)
        assert self._accept_len_buf is not None
        slot = self._accept_bonus_buffer_slot
        self._accept_bonus_buffer_slot = (slot + 1) % 2
        return (
            self._accept_len_buf[:bs],
            self._commit_lens_bufs[slot][:bs],
            self._bonus_id_bufs[slot][:bs],
            self._out_tokens_bufs[slot][:bs],
            self._new_seq_lens_bufs[slot][:bs],
        )

    def _accept_block(
        self,
        *,
        candidates: torch.Tensor,
        next_token_logits: torch.Tensor,
        sampling_info,
        draft_input,
        prefix_lens: torch.Tensor,
        bs: int,
        target_predict: Optional[torch.Tensor] = None,
        cutoff_verify_lens: Optional[torch.Tensor] = None,
    ):
        """With cutoff_verify_lens, request i accepts at most
        cutoff_verify_lens[i] - 1 drafts and takes its bonus from the last row
        it verified; cap_trim_lens counts the accepted drafts the cutoff cut."""
        # Through the class: callers and tests pass duck-typed workers.
        return DFlashWorkerV2._apply_simulated_acceptance(
            self,
            DFlashWorkerV2._accept_block_core(
                self,
                candidates=candidates,
                next_token_logits=next_token_logits,
                sampling_info=sampling_info,
                draft_input=draft_input,
                prefix_lens=prefix_lens,
                bs=bs,
                target_predict=target_predict,
                cutoff_verify_lens=cutoff_verify_lens,
            ),
            candidates=candidates,
            next_token_logits=next_token_logits,
            prefix_lens=prefix_lens,
        )

    def _apply_simulated_acceptance(
        self,
        accepted,
        *,
        candidates: torch.Tensor,
        next_token_logits: Optional[torch.Tensor],
        prefix_lens: torch.Tensor,
    ):
        """SGLANG_SIMULATE_ACC_LEN: overwrite the accept with a forced length drawn
        on the host (so it stays out of the accept graph)."""
        (
            accept_len,
            commit_lens,
            bonus,
            out_tokens,
            new_seq_lens,
            cap_trim_lens,
            target_predict,
        ) = accepted
        if SIMULATE_ACC_LEN > 0:
            # new_seq_lens, if the Triton accept wrote it, holds the real
            # accept; it comes back rewritten from the forced lengths, or None.
            new_seq_lens = apply_dflash_simulated_acceptance(
                candidates=candidates,
                target_predict=target_predict,
                accept_len=accept_len,
                commit_lens=commit_lens,
                bonus=bonus,
                out_tokens=out_tokens,
                simulate_acc_len=SIMULATE_ACC_LEN,
                simulate_acc_method=SIMULATE_ACC_METHOD,
                simulate_acc_token_mode=SIMULATE_ACC_TOKEN_MODE,
                next_token_logits=next_token_logits,
                generator=self._simulated_acc_len_rng,
                prefix_lens=prefix_lens,
                new_seq_lens=new_seq_lens,
            )
            cap_trim_lens = None
        return accept_len, commit_lens, bonus, out_tokens, new_seq_lens, cap_trim_lens

    def _accept_block_core(
        self,
        *,
        candidates: torch.Tensor,
        next_token_logits: torch.Tensor,
        sampling_info,
        draft_input,
        prefix_lens: torch.Tensor,
        bs: int,
        target_predict: Optional[torch.Tensor] = None,
        cutoff_verify_lens: Optional[torch.Tensor] = None,
    ):
        """The accept and commit block, without the simulated acceptance: device
        work only, which the round's accept graph captures."""
        out_tokens = None
        new_seq_lens = None
        cap_trim_lens = None
        # A resolved argmax (vocab-sharded verify) means the accept is greedy.
        if target_predict is None and self._selector_sample is not None:
            selector_candidate_ids, selector_q_rows = self._selector_sample
            accept_len, bonus, cap_trim_lens = self._selector_sampling_accept(
                candidates=candidates,
                next_token_logits=next_token_logits,
                candidate_ids=selector_candidate_ids,
                q_rows=selector_q_rows,
                sampling_info=sampling_info,
                draft_input=draft_input,
                cutoff_verify_lens=cutoff_verify_lens,
            )
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, accept_len)
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, bonus)
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, cap_trim_lens)
        elif target_predict is None and (
            not _is_all_greedy(sampling_info) and is_dflash_sampling_verify_available()
        ):
            # Ragged modes require a selector draft (_init_verify_planner); this
            # kernel cannot stop at a planned verify length.
            assert cutoff_verify_lens is None
            accept_len, bonus = compute_dflash_sampling_correct_drafts_and_bonus(
                candidates=candidates,
                next_token_logits=next_token_logits,
                sampling_info=sampling_info,
                max_top_k=draft_input.max_top_k,
                uniform_top_k_value=draft_input.uniform_top_k_value,
            )
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_SAMPLE, accept_len)
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_SAMPLE, bonus)
        else:
            if target_predict is None:
                target_predict = torch.argmax(next_token_logits, dim=-1)
            target_predict = target_predict.view(bs, int(self.block_size))
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_GREEDY, target_predict)
            if cutoff_verify_lens is not None:
                accept_len, bonus, cap_trim_lens = AcceptGreedy.execute(
                    candidates=candidates,
                    target_logits=None,
                    target_predict=target_predict,
                    verify_num_draft_tokens=int(self.block_size),
                    cutoff_verify_lens=cutoff_verify_lens,
                )
            elif self._use_triton_accept_bonus:
                try:
                    (
                        accept_len,
                        commit_lens,
                        bonus,
                        out_tokens,
                        new_seq_lens,
                    ) = self._next_accept_bonus_buffers(bs)
                    _compute_dflash_accept_bonus_triton_unchecked(
                        candidates=candidates,
                        target_top1=target_predict,
                        accept_lens_out=accept_len,
                        commit_lens_out=commit_lens,
                        bonus_ids_out=bonus,
                        out_tokens_out=out_tokens,
                        prefix_lens=prefix_lens,
                        new_seq_lens_out=new_seq_lens,
                    )
                except Exception as e:
                    self._use_triton_accept_bonus = False
                    logger.warning(
                        "DFLASH Triton accept/bonus failed; falling back to eager path: %s",
                        e,
                    )
                    accept_len, bonus = compute_dflash_correct_drafts_and_bonus(
                        candidates=candidates,
                        target_predict=target_predict,
                    )
                    # The buffers may be unwritten; the eager commit below rebuilds.
                    out_tokens = new_seq_lens = None
            else:
                accept_len, bonus = compute_dflash_correct_drafts_and_bonus(
                    candidates=candidates,
                    target_predict=target_predict,
                )
        if out_tokens is None:
            if self._use_triton_accept_bonus:
                _, commit_lens, _, out_tokens, new_seq_lens = (
                    self._next_accept_bonus_buffers(bs)
                )
                dflash_commit_block(
                    candidates=candidates,
                    num_correct_drafts=accept_len,
                    bonus_tokens=bonus,
                    prefix_lens=prefix_lens,
                    out_tokens=out_tokens,
                    num_accept_tokens_out=commit_lens,
                    new_seq_lens_out=new_seq_lens,
                )
            else:
                out_tokens, commit_lens = _commit_accept(candidates, accept_len, bonus)
        # The greedy branch's [bs, block] argmax, for the simulated acceptance.
        return (
            accept_len,
            commit_lens,
            bonus,
            out_tokens,
            new_seq_lens,
            cap_trim_lens,
            target_predict,
        )

    def _validate_phase1_sampling_support(self, batch: ScheduleBatch) -> None:
        sampling_info = batch.sampling_info
        if sampling_info is None or sampling_info.is_all_greedy:
            return

        if self.selector is not None:
            if self._selector_sampling_enabled:
                return
            if not self._warned_sampling_fallback and get_parallel().tp_rank == 0:
                logger.warning(
                    "DFLASH non-greedy verification is unavailable on this "
                    "build/device; falling back to greedy argmax verification. "
                    "The requested sampling distribution will not be preserved; "
                    "use temperature=0 and top_k=1 for lossless greedy decoding."
                )
                self._warned_sampling_fallback = True
            return

        # The sampled head hands verify the q it drew from, so no fallback is needed.
        if (
            self.lilicorr is not None and self._lilicorr_sampling_enabled
        ) or self._corrector_sampling_enabled:
            return

        if self.corrector is not None and not is_dflash_sampling_verify_available():
            raise ValueError(
                "Non-greedy decoding with a DFLASH transformer corrector requires "
                "the target-only sampling verification kernel."
            )

        if (
            not is_dflash_sampling_verify_available()
            and not self._warned_sampling_fallback
            and get_parallel().tp_rank == 0
        ):
            logger.warning(
                "DFLASH non-greedy verification is unavailable on this build/device; "
                "falling back to greedy argmax verification."
            )
            self._warned_sampling_fallback = True

    def _make_next_draft_input_prefill(
        self,
        *,
        bonus_tokens: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> DFlashDraftInputV2:
        return make_draft_input_v2(bonus_tokens=bonus_tokens, new_seq_lens=seq_lens)

    def _make_next_draft_input_decode(
        self,
        *,
        bonus_tokens: torch.Tensor,
        new_seq_lens: torch.Tensor,
    ) -> DFlashDraftInputV2:
        return make_draft_input_v2(bonus_tokens=bonus_tokens, new_seq_lens=new_seq_lens)

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        grammar_barrier=None,
        pp_proxy_tensors=None,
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
        self._validate_phase1_sampling_support(batch)
        if (
            batch.forward_mode.is_extend()
            or batch.is_extend_in_batch
            or batch.forward_mode.is_idle()
        ):
            # A pending aux append may own draft KV rows this forward reuses; only the
            # decode draft prep (no KV writes) runs beside it, up to the draft forward.
            self._join_aux()

        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            self._note_non_decode_step()
            self._wait_for_fused_hicache_load(batch)
            # Target prefill: capture DFlash aux hidden states for prompt tokens.
            batch_output = self.target_worker.forward_batch_generation(
                batch,
                pp_proxy_tensors=pp_proxy_tensors,
                capture_hidden_mode=CaptureHiddenMode.FULL,
                return_iteration_ids=True,
            )
            iteration_ids, batch_output.iteration_ids = batch_output.iteration_ids, None

            logits_output, next_token_ids = (
                batch_output.logits_output,
                batch_output.next_token_ids,
            )
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_TARGET, next_token_ids)
            new_seq_lens = batch.seq_lens
            batch_output.new_seq_lens = new_seq_lens
            if on_publish is not None:
                on_publish(batch_output.new_seq_lens)

            # An idle DP rank runs the empty target prefill above to stay in
            # the DP collective, but must skip the draft KV materialization,
            # which needs per-request extend info.
            if batch.forward_mode.is_idle():
                batch_output.next_draft_input = DFlashDraftInputV2.create_idle_input(
                    device=self.device
                )
                return batch_output

            if logits_output.hidden_states is None:
                raise RuntimeError(
                    "DFLASH requires target aux hidden capture for prefill, but got None. "
                    "Make sure the target model has DFlash layers-to-capture configured."
                )

            if batch.extend_lens is None or batch.prefix_lens is None:
                raise RuntimeError(
                    "DFLASH expected extend_lens / prefix_lens to be populated in extend mode, "
                    "but got None."
                )

            # Materialize prompt tokens into the draft KV cache immediately. This is required
            # for radix cache safety (the scheduler may update radix after prefill returns).
            device = next_token_ids.device
            # Enqueue metadata copies without waiting for the target prefill's
            # outstanding GPU work; the same stream orders their consumers.
            ctx_lens = async_h2d(batch.extend_lens, dtype=torch.int32, device=device)
            draft_seq_lens = async_h2d(
                batch.prefix_lens, dtype=torch.int32, device=device
            )

            if batch.out_cache_loc is None:
                raise RuntimeError(
                    "DFLASH prefill expected out_cache_loc, but got None."
                )
            positions, _ = compute_position(
                self.model_runner.prefill_attention_backend_str,
                draft_seq_lens,
                ctx_lens,
                int(sum(batch.extend_lens)),
            )
            if self.draft_kv_ring is not None:
                self.draft_kv_ring.record_floors(
                    batch.reqs,
                    batch.prefix_lens,
                    self.model_runner.req_to_token_pool.req_generation,
                )
                draft_cache_loc = self.draft_kv_ring.extend_locs(
                    req_pool_indices=batch.req_pool_indices,
                    positions=positions,
                    extend_lens=ctx_lens,
                    seq_ends=draft_seq_lens + ctx_lens,
                )
            else:
                # The draft KV goes to the slots the target prefill just wrote.
                draft_cache_loc = self._draft_write_ids(iteration_ids)
            self._append_target_hidden_to_draft_kv_by_loc(
                target_hidden=logits_output.hidden_states,
                cache_loc=draft_cache_loc,
                swa_cache_loc=(
                    None
                    if self.draft_kv_ring is not None
                    else self._draft_write_ids(
                        iteration_ids, IdSpaceKind.SLIDING_WINDOW
                    )
                ),
                positions=positions,
                extend_lens=ctx_lens,
                corrector_locs=(
                    self.corrector_context.extend_locs(
                        batch,
                        positions,
                        ctx_lens,
                        self.model_runner.req_to_token_pool.req_generation,
                    )
                    if self.corrector is not None
                    else None
                ),
            )

            # Avoid copying large hidden-state buffers to CPU in overlap scheduling.
            logits_output.hidden_states = None

            batch_output.next_draft_input = self._make_next_draft_input_prefill(
                bonus_tokens=next_token_ids,
                seq_lens=new_seq_lens,
            )
            return batch_output

        # Decode / target-verify stage.
        if batch.spec_info is None:
            batch.spec_info = DFlashDraftInputV2.create_idle_input(device=self.device)

        draft_input = batch.spec_info
        if not isinstance(draft_input, DFlashDraftInputV2):
            raise RuntimeError(
                "DFLASH spec-v2 expected DFlashDraftInputV2 state on the running batch."
            )

        if batch.forward_mode.is_idle():
            self._note_non_decode_step()
            # Under dp attention an idle DP rank must still run the target
            # verify forward (IDLE mode) so its cross-DP collectives stay in
            # lockstep with the active DP group; the draft block's
            # collectives are within-rank and skipped.
            idle_can_run_cuda_graph = False
            if get_parallel().attn_dp_enabled:
                idle_verify_input = DFlashVerifyInput(
                    draft_token=torch.empty((0,), dtype=torch.long, device=self.device),
                    positions=torch.empty((0,), dtype=torch.int64, device=self.device),
                    draft_token_num=int(self.block_size),
                    custom_mask=None,
                    capture_hidden_mode=CaptureHiddenMode.FULL,
                )
                # ModelRunner plans the metadata after DP padding fixes the shapes.
                idle_verify_forward_batch, idle_can_run_cuda_graph = (
                    idle_verify_input.prepare_for_verify(
                        batch, self._target_worker, defer_metadata_init=True
                    )
                )
                # Zero-row idle batch. NPU: mark ready so replay re-plans via
                # prepare_replay's recompute branch instead of from the empty
                # seq_lens. CUDA: leave unmarked so replay takes the full
                # planning path (the marked flag means pre-planned there).
                if _is_npu:
                    idle_verify_forward_batch.mark_forward_metadata_ready()
                self._target_worker.forward_batch_generation(
                    batch=None,
                    forward_batch=idle_verify_forward_batch,
                    is_verify=True,
                )
            empty_ids = torch.empty((0,), dtype=torch.int64, device=self.device)
            empty_lens = torch.empty((0,), dtype=torch.int32, device=self.device)
            next_draft_input = self._make_next_draft_input_decode(
                bonus_tokens=torch.empty((0,), device=self.device, dtype=torch.int64),
                new_seq_lens=torch.empty((0,), device=self.device, dtype=torch.int64),
            )
            if on_publish is not None:
                on_publish(next_draft_input.new_seq_lens)
            return GenerationBatchResult(
                logits_output=None,
                next_token_ids=empty_ids,
                accept_lens=empty_lens,
                next_draft_input=next_draft_input,
                can_run_cuda_graph=idle_can_run_cuda_graph,
                speculative_num_draft_tokens=int(self.block_size),
                new_seq_lens=next_draft_input.new_seq_lens,
            )

        if self._runtime is not None:
            # The bound runtime runs the whole round, or returns None for the stock one.
            result = self._runtime.decode_round(
                batch, on_publish=on_publish, grammar_barrier=grammar_barrier
            )
            if result is not None:
                return result

        # `seq_lens` is carried over from the previous overlap iteration and may have been
        # produced on another stream.
        batch.seq_lens.record_stream(
            torch.get_device_module(self.device).current_stream()
        )

        bs = len(batch.seq_lens)
        device = self.device
        self._info_dumper.begin_step()

        # --- 1) Draft a fixed block with the draft model.
        target_model = self.target_worker.model_runner.model
        embed_module = unwrap_lora_layer(
            _resolve_dflash_embedding_module(self.draft_model, target_model)
        )
        lm_head = unwrap_lora_layer(getattr(target_model, "lm_head", None))
        if lm_head is None or not (
            hasattr(lm_head, "weight")
            or callable(getattr(getattr(lm_head, "quant_method", None), "apply", None))
        ):
            raise RuntimeError(
                "DFLASH requires the target model to expose `lm_head` with either "
                "`weight` or a `quant_method` that can produce logits."
            )

        block_size = int(self.block_size)
        # Before the block buffers: the graphs' first use sizes them for their batch.
        round_graphs = self._round_graphs_for(bs)
        self._ensure_draft_block_buffers(bs)
        assert self._draft_block_ids_buf is not None
        assert self._draft_block_positions_buf is not None
        assert self._draft_block_tokens_buf is not None
        assert self._draft_verify_out_cache_loc_buf is not None
        assert self._draft_block_end_buf is not None
        assert self._draft_seq_lens_cpu_buf is not None

        block_ids = self._draft_block_ids_buf[:bs]
        prefix_lens = batch.seq_lens
        positions_2d = self._draft_block_positions_buf[:bs]
        verify_out_cache_loc_2d = self._draft_verify_out_cache_loc_buf[:bs]
        if self._use_triton_prepare_block:
            try:
                _prepare_dflash_draft_block_unchecked(
                    bonus_tokens=draft_input.bonus_tokens.view(-1),
                    prefix_lens=prefix_lens.view(-1),
                    req_pool_indices=batch.req_pool_indices.view(-1),
                    req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                    block_ids_out=block_ids,
                    positions_out=positions_2d,
                    cache_loc_out=verify_out_cache_loc_2d,
                    mask_token_id=int(self._mask_token_id),
                )
            except Exception as e:
                self._use_triton_prepare_block = False
                logger.warning(
                    "DFLASH Triton prepare_block failed; falling back to eager path: %s",
                    e,
                )
                block_ids.fill_(int(self._mask_token_id))
                block_ids[:, 0].copy_(draft_input.bonus_tokens)
                torch.add(
                    prefix_lens.unsqueeze(1),
                    self._block_pos_offsets,
                    out=positions_2d,
                )
                end_offset = prefix_lens + block_size
                verify_out_cache_loc = assign_extend_cache_locs_func(
                    req_pool_indices=batch.req_pool_indices,
                    req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                    start_offset=prefix_lens,
                    end_offset=end_offset,
                    batch_size=bs,
                    draft_token_num=block_size,
                    device=device,
                )
                verify_out_cache_loc_2d.copy_(verify_out_cache_loc.view(bs, block_size))
        else:
            block_ids.fill_(int(self._mask_token_id))
            block_ids[:, 0].copy_(draft_input.bonus_tokens)
            torch.add(
                prefix_lens.unsqueeze(1),
                self._block_pos_offsets,
                out=positions_2d,
            )
            end_offset = prefix_lens + block_size
            verify_out_cache_loc = assign_extend_cache_locs_func(
                req_pool_indices=batch.req_pool_indices,
                req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                start_offset=prefix_lens,
                end_offset=end_offset,
                batch_size=bs,
                draft_token_num=block_size,
                device=device,
            )
            verify_out_cache_loc_2d.copy_(verify_out_cache_loc.view(bs, block_size))

        if self._full_embed_gpu is not None:
            # A borrowed embedding may use target-wide collectives, while
            # other DP replicas are idle or looking up different token IDs.
            noise_embedding = torch.nn.functional.embedding(
                block_ids, self._full_embed_gpu
            )
        else:
            noise_embedding = embed_module(block_ids)
        if self._noise_embed_scale != 1.0:
            noise_embedding = noise_embedding * self._noise_embed_scale
        input_embeds = noise_embedding.view(-1, noise_embedding.shape[-1])

        positions = positions_2d.reshape(-1)
        verify_out_cache_loc = verify_out_cache_loc_2d.reshape(-1)
        # The iteration's window -- the draft block, the verify and the
        # target-hidden KV writes all write it -- planned once.
        iteration_ids = self.target_worker.model_runner.runner_ids.plan(
            req_pool_indices=batch.req_pool_indices,
            seq_lens=prefix_lens,
            seq_lens_cpu=(
                batch.seq_lens_cpu
                if batch.seq_lens_cpu is not None
                else draft_input.nxt_kv_lens_cpu
            ),
            write_virtual=verify_out_cache_loc,
            read_extent=block_size,
        )

        seq_lens_cpu = self._draft_seq_lens_cpu_buf[:bs]
        if self.use_compact_draft_cache:
            # Rebuild the draft-local sliding-window view from committed target state.
            draft_prefix_lens = self._compute_compact_draft_seq_lens(prefix_lens)
            self._fill_compact_seq_lens_cpu_bound(
                batch_seq_lens_cpu=batch.seq_lens_cpu,
                nxt_kv_lens_cpu=draft_input.nxt_kv_lens_cpu,
                out=seq_lens_cpu,
            )
            self._rebuild_compact_draft_cache(
                req_pool_indices=batch.req_pool_indices,
                prefix_lens=prefix_lens,
                draft_prefix_lens=draft_prefix_lens,
                verify_out_cache_loc_2d=verify_out_cache_loc_2d,
                bs=bs,
                block_size=block_size,
            )
            draft_seq_lens = draft_prefix_lens
            draft_seq_lens_sum = int(seq_lens_cpu.sum().item())
        else:
            # Non-windowed path uses the shared overallocated mapping directly.
            # Backend planning only needs a safe upper bound for the committed
            # prefix lengths, not the full allocator reservation length.
            draft_seq_lens = prefix_lens
            if batch.seq_lens_cpu is not None:
                # Host bound = committed prefix + one verify block.
                seq_lens_cpu.copy_(batch.seq_lens_cpu)
                seq_lens_cpu.add_(block_size)
                draft_seq_lens_sum = int(seq_lens_cpu.sum())
            elif draft_input.nxt_kv_lens_cpu is not None:
                # GPU-only backend: reserved is a safe over-estimate.
                seq_lens_cpu.copy_(draft_input.nxt_kv_lens_cpu)
                draft_seq_lens_sum = int(draft_input.nxt_kv_lens_sum)
            else:
                # Allocated lengths include the in-flight verify reservation.
                for i, req in enumerate(batch.reqs):
                    seq_lens_cpu[i] = req.kv.kv_allocated_len
                draft_seq_lens_sum = int(seq_lens_cpu.sum())

        forward_batch = ForwardBatch(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=bs,
            input_ids=block_ids.flatten(),
            req_pool_indices=batch.req_pool_indices,
            seq_lens=draft_seq_lens,
            out_cache_loc=verify_out_cache_loc,
            seq_lens_sum=draft_seq_lens_sum,
            seq_lens_cpu=seq_lens_cpu,
            positions=positions,
            input_embeds=input_embeds,
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            spec_info=self._draft_block_spec_info,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            num_token_non_padded=(
                torch.full((), bs * block_size, dtype=torch.int32, device=device)
                if enable_num_token_non_padded()
                else None
            ),
            global_num_token_non_padded_cpu=bs * block_size,
            can_run_decode_cuda_graph=batch.can_run_decode_cuda_graph,
        )
        # The draft block writes the whole window. A compact draft reads its
        # own `req_to_token` rows over its own lengths.
        draft_translator = self.draft_model_runner.runner_ids
        draft_plan = (
            iteration_ids.reads_from(
                draft_translator,
                seq_lens=draft_seq_lens,
                seq_lens_cpu=seq_lens_cpu,
                read_extent=block_size,
            )
            if self.use_compact_draft_cache
            else iteration_ids
        )
        draft_plan.bind(forward_batch, draft_translator)
        ring_block_locs = None
        if self.draft_kv_ring is not None:
            ring_block_locs = self.draft_kv_ring.block_locs(
                batch.req_pool_indices, positions, block_size
            )
            forward_batch.out_cache_loc = ring_block_locs
            forward_batch.out_cache_loc_virtual = None
        elif self.draft_window_ring is not None:
            # A request slot's first round brings its window into the ring. Join
            # the last aux append first: it may still write a freed slot's rows.
            self.draft_window_ring.fill_new_requests(
                batch.reqs,
                batch.req_pool_indices,
                prefix_lens,
                self.model_runner.req_to_token_pool.req_generation,
                before_fill=self._join_aux,
            )
            # The draft block writes its rows into the ring; the verify's committed
            # rows go to the pool and, at the same ring locs, to the ring.
            ring_block_locs = self.draft_window_ring.block_locs(
                batch.req_pool_indices, positions, block_size
            )
            forward_batch.out_cache_loc = ring_block_locs
            forward_batch.out_cache_loc_virtual = None

        if (
            self.selector is not None
            or self.lilicorr is not None
            or self._corrector_sampling_enabled
        ):
            self._selector_sample = None
            self._draft_feature = self._draft_confidence = None
            # Consumed by the in-graph sample; must be staged before the replay.
            self._stage_draft_sampler(bs=bs, sampling_info=batch.sampling_info)
        if self._corrector_cold_start:
            self.corrector_context.start_windows(
                batch.reqs, self.model_runner.req_to_token_pool.req_generation
            )

        self._join_aux()
        with (
            torch.inference_mode(),
            draft_tp_context(self.draft_parallel_layout),
        ):
            draft_out = self.draft_model_runner.forward(forward_batch)
        draft_logits_output = draft_out.logits_output

        if (
            self.corrector is not None
            and self._draft_sampler is not None
            and draft_out.can_run_graph
        ):
            draft_next = self._draft_sampler.out[: bs * (block_size - 1)].view(
                bs, block_size - 1
            )
            if self._corrector_sampling_enabled and not _is_all_greedy(
                batch.sampling_info
            ):
                self._selector_sample = (
                    self._draft_sampler.candidate_out[:bs],
                    self._draft_sampler.q_out[:bs],
                )
        elif self.corrector is not None:
            with draft_tp_context(self.draft_parallel_layout):
                if self._corrector_sampler is None:
                    self._corrector_sampler = self._build_corrector_sampler(max_bs=0)
                draft_next, corrector_candidate_ids, corrector_q_rows = (
                    self._corrector_sampler.propose(
                        hidden_states=draft_logits_output.hidden_states,
                        input_ids=forward_batch.input_ids,
                        req_pool_indices=batch.req_pool_indices,
                        positions=positions,
                        in_cuda_graph=False,
                        sampling=self._corrector_sampler.eager_sampling(
                            bs=bs, sampling_info=batch.sampling_info
                        ),
                    )
                )
            if corrector_q_rows is not None and not _is_all_greedy(batch.sampling_info):
                self._selector_sample = (corrector_candidate_ids, corrector_q_rows)
        elif (
            self._is_domino
            and self._draft_sampler is not None
            and draft_out.can_run_graph
        ):
            draft_next = self._draft_sampler.out[
                : bs * (int(self.block_size) - 1)
            ].view(bs, int(self.block_size) - 1)
        elif self._is_domino:
            draft_hidden = draft_logits_output.hidden_states
            if draft_hidden is None:
                raise RuntimeError("DFLASH draft model returned no hidden states.")
            draft_hidden = draft_hidden.view(bs, int(self.block_size), -1)
            prefix_gru = self.draft_model.prefix_gru
            embed_proj = self.draft_model.embed_proj
            if prefix_gru is None or embed_proj is None:
                raise RuntimeError("DFLASH Domino projector modules are unavailable.")
            tp_group = get_parallel().tp_group
            shard = getattr(lm_head, "shard_indices", None)
            draft_next = domino_greedy_rollout(
                draft_hidden=draft_hidden,
                bonus_tokens=block_ids[:, 0],
                target_embedding=embed_module,
                lm_head_weight=lm_head.weight,
                prefix_gru=prefix_gru,
                embed_proj=embed_proj,
                vocab_size=int(self.model_runner.model_config.vocab_size),
                shift_label=bool(self.draft_model.shift_label),
                candidate_pool_size=self.domino_candidate_pool_size,
                tp_group=tp_group,
                lm_head_org_vocab_start=(
                    int(shard.org_vocab_start_index) if shard is not None else 0
                ),
                lm_head_num_org=(
                    int(shard.num_org_elements) if shard is not None else None
                ),
                lm_head_num_org_padded=(
                    int(shard.num_org_elements_padded) if shard is not None else None
                ),
                in_cuda_graph=False,
            )
        elif self._draft_sampler is not None and draft_out.can_run_graph:
            draft_next = self._draft_sampler.out[
                : bs * (int(self.block_size) - 1)
            ].view(bs, int(self.block_size) - 1)
            if self._acceptance_estimator is not None:
                self._draft_feature = self._draft_sampler.feature_out[:bs]
                self._draft_confidence = self._draft_sampler.confidence_out[:bs]
            if (
                self.selector is not None
                and not _is_all_greedy(batch.sampling_info)
                and self._selector_sampling_enabled
            ):
                self._selector_sample = (
                    self._draft_sampler.candidate_out[:bs],
                    self._draft_sampler.q_out[:bs],
                )
            elif (
                self.lilicorr is not None
                and self._lilicorr_sampling_enabled
                and not _is_all_greedy(batch.sampling_info)
            ):
                self._selector_sample = (
                    self._draft_sampler.candidate_out[:bs],
                    self._draft_sampler.q_out[:bs],
                )
        elif self.selector is not None:
            with draft_tp_context(self.draft_parallel_layout):
                draft_next = self._propose_selector_block(
                    draft_logits_output=draft_logits_output,
                    bs=bs,
                    lm_head=lm_head,
                    anchor_token_ids=block_ids[:, 0],
                    sampling_info=batch.sampling_info,
                )
        elif self.lilicorr is not None:
            if (
                self._lilicorr_sampling_enabled
                and not self._warned_lilicorr_eager
                and get_parallel().tp_rank == 0
            ):
                logger.warning(
                    "LiLiCorr sampled draft ran the eager head on a decode step "
                    "(draft cuda graph unavailable for batch size %d; captured "
                    "buckets do not cover it, or graphs are disabled). Acceptance is "
                    "unaffected but expect a large throughput regression, and do not "
                    "compare tokens/s from this run against a folded one.",
                    bs,
                )
                self._warned_lilicorr_eager = True
            draft_hidden = draft_logits_output.hidden_states
            if draft_hidden is None:
                raise RuntimeError("DFLASH draft model returned no hidden states.")
            with draft_tp_context(self.draft_parallel_layout):
                draft_next, lilicorr_candidate_ids, lilicorr_q_rows = (
                    propose_lilicorr_block(
                        head=self.lilicorr,
                        draft_hidden=draft_hidden.view(bs, int(self.block_size), -1),
                        lm_head=lm_head,
                        embed_tokens=target_input_embeddings(
                            self.target_worker.model_runner.model
                        ),
                        anchor=self._lilicorr_anchor,
                        sampling_info=batch.sampling_info,
                        sampling_enabled=self._lilicorr_sampling_enabled,
                    )
                )
            if lilicorr_q_rows is not None and not _is_all_greedy(batch.sampling_info):
                self._selector_sample = (lilicorr_candidate_ids, lilicorr_q_rows)
        else:
            draft_hidden = draft_logits_output.hidden_states
            if draft_hidden is None:
                raise RuntimeError("DFLASH draft model returned no hidden states.")
            draft_hidden = draft_hidden.view(bs, int(self.block_size), -1)
            with draft_tp_context(self.draft_parallel_layout):
                draft_next = self._greedy_sample_from_vocab_parallel_head(
                    hidden_states=draft_hidden[:, 1:, :].reshape(
                        -1, draft_hidden.shape[-1]
                    ),
                    lm_head=lm_head,
                ).view(bs, int(self.block_size) - 1)

        draft_tokens = self._draft_block_tokens_buf[:bs]
        if not (
            bs == 1
            and self._batched_small_copy
            and try_small_copy(
                [draft_tokens[:, 0], draft_tokens[:, 1:]], [block_ids[:, 0], draft_next]
            )
        ):
            draft_tokens[:, 0].copy_(block_ids[:, 0])
            draft_tokens[:, 1:].copy_(draft_next)

        # Must stay ahead of the target verify launch below.
        grammar_tree = (
            GrammarTree.from_linear_chain(draft_tokens) if batch.has_grammar else None
        )

        # --- 2) Target verify.
        # TARGET_VERIFY uses standard causal masking; custom masks are unnecessary here.
        custom_mask = None

        verify_input_ids = draft_tokens.reshape(-1)
        verify_input = DFlashVerifyInput(
            draft_token=verify_input_ids,
            positions=positions,
            draft_token_num=int(self.block_size),
            custom_mask=custom_mask,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            iteration_ids=iteration_ids,
        )

        batch.out_cache_loc = verify_out_cache_loc
        if batch.hisparse_coordinator is not None:
            batch.hisparse_coordinator.prepare_spec_verify(batch)
        sampling_info = batch.sampling_info
        verify = self.target_worker.model_runner.sampling_pipeline.plan_verify(
            batch, watermark_full_mask=False
        )

        seq_lens_pre_verify = None
        if self._need_mamba_verify_commit:
            seq_lens_pre_verify = (
                batch.seq_lens.clone()
                if round_graphs is None
                else round_graphs.stash_pre_verify(batch.seq_lens)
            )
        confidence, verify_token_budget, layout = self._plan_verify(
            batch=batch, draft_input=draft_input, prefix_lens=prefix_lens
        )
        run_compact = self._verify_planner is not None and (
            self._verify_planner.should_run_compact(layout=layout)
        )
        if run_compact:
            target_out = self._run_compact_verify(
                batch=batch,
                layout=layout,
                draft_tokens=draft_tokens,
                verify_window=VerifyWindow(
                    positions_2d=positions_2d,
                    verify_cache_loc=verify_out_cache_loc,
                    verify_cache_loc_2d=verify_out_cache_loc_2d,
                    iteration_ids=iteration_ids,
                ),
            )
            routed_experts_output = indexer_topk_output = None
            kv_weight_version_record = None
        else:
            seq_lens_cpu_backup = batch.seq_lens_cpu
            seq_lens_sum_backup = batch.seq_lens_sum
            if seq_lens_cpu_backup is not None:
                # Verify host bound = committed prefix + one verify block (matches draft).
                verify_host_seq_lens = seq_lens_cpu_backup + block_size
                batch.seq_lens_cpu = verify_host_seq_lens
                batch.seq_lens_sum = int(verify_host_seq_lens.sum())
            elif draft_input.nxt_kv_lens_cpu is not None:
                batch.seq_lens_cpu = draft_input.nxt_kv_lens_cpu
                batch.seq_lens_sum = int(draft_input.nxt_kv_lens_sum)

            verify_forward_batch, _ = verify_input.prepare_for_verify(
                batch,
                self.target_worker,
                defer_metadata_init=get_parallel().attn_dp_enabled,
            )
            batch.seq_lens_cpu = seq_lens_cpu_backup
            batch.seq_lens_sum = seq_lens_sum_backup

            # Mixed-round guard: an extend rank's raw counts disagree with the
            # verify batch's spec-scaled counts on the DP-gather layout; run
            # eager (idle ranks are rejected by the same bucket check).
            if get_parallel().attn_dp_enabled and batch.is_extend_in_batch:
                verify_forward_batch.can_run_decode_cuda_graph = False

            if not (_is_npu or get_parallel().attn_dp_enabled):
                verify_forward_batch.mark_forward_metadata_ready()
            target_out = self.target_worker.forward_batch_generation(
                batch=None,
                forward_batch=verify_forward_batch,
                is_verify=True,
            )
            routed_experts_output = target_out.routed_experts_output
            indexer_topk_output = target_out.indexer_topk_output
            kv_weight_version_record = target_out.kv_weight_version_record
        logits_output = target_out.logits_output
        can_run_cuda_graph = target_out.can_run_cuda_graph
        target_predict = None
        row_shard = getattr(logits_output, "next_token_logits_row_shard", None)
        row_local = None
        if row_shard is not None:
            logits_output.next_token_logits_row_shard = None
            sharded = self._row_shard_sampling_ok(batch, sampling_info, layout)
            if row_shard.rank == 0 and self._row_shard_logged < 2:
                kind = "sharded" if sharded else "gathered"
                if kind not in self._row_shard_seen:
                    self._row_shard_seen.add(kind)
                    self._row_shard_logged += 1
                    logger.info(
                        "DFLASH verify row shard %s: bs=%d, requests/rank=%d, local rows "
                        "%s, selector=%s",
                        kind,
                        bs,
                        row_shard.requests_per_rank,
                        tuple(logits_output.next_token_logits.shape),
                        self._selector_sample is not None,
                    )
            if sharded:
                row_local = logits_output.next_token_logits
                logits_output.next_token_logits = None
            else:
                # Reads or edits full logits: rebuild the stock [bs * block, V].
                logits_output.next_token_logits = gather_full_logits(
                    logits_output.next_token_logits, row_shard, bs * block_size
                )
        target_lp = self._target_logits_processor
        # The accept graph serves a full verify; a planned (ragged) one runs eager,
        # and row-sharded logits accept eagerly on each rank's own requests.
        accept_graphs = (
            round_graphs
            if round_graphs is not None
            and layout is None
            and self._accept_graphable
            and row_local is None
            else None
        )
        if (
            row_local is None
            and target_lp is not None
            and target_lp.is_deferred_shard(logits_output.next_token_logits)
        ):
            if self._can_skip_verify_logits(verify):
                target_predict = target_lp.deferred_argmax(
                    logits_output.next_token_logits
                )
                logits_output.next_token_logits = None
            elif accept_graphs is not None:
                # Gathered straight into the accept graph's static logits.
                logits_output.next_token_logits = accept_graphs.gather_verify_logits(
                    target_lp, logits_output.next_token_logits
                )
            else:
                logits_output.next_token_logits = target_lp.finish_deferred_gather(
                    logits_output.next_token_logits
                )
        elif (
            accept_graphs is not None
            and logits_output.next_token_logits is not None
            and logits_output.next_token_logits.dtype == torch.float32
            and logits_output.next_token_logits.ndim == 2
        ):
            logits = logits_output.next_token_logits
            static = accept_graphs.static_logits(*logits.shape)
            if static.data_ptr() != logits.data_ptr():
                static.copy_(logits)
            logits_output.next_token_logits = static

        # A row-sharded verify has no grammar (_row_shard_sampling_ok).
        if row_local is None:
            verify.build_grammar_mask(
                grammar_tree, logits_output=logits_output, barrier=grammar_barrier
            )
        if sampling_info is not None and target_predict is None and row_local is None:
            # In place: DFlash refuses the watermark, the one stage that returns
            # new logits.
            verify.adjust(logits_output.next_token_logits, draft_tokens)

        candidates = draft_tokens
        accepted = None
        if accept_graphs is not None:
            accepted = accept_graphs.accept(
                candidates=candidates,
                next_token_logits=logits_output.next_token_logits,
                sampling_info=sampling_info,
                draft_input=draft_input,
                prefix_lens=prefix_lens,
                bs=bs,
                target_predict=target_predict,
            )
        if row_local is not None:
            (
                accept_len,
                commit_lens,
                bonus,
                out_tokens,
                new_seq_lens,
                cap_trim_lens,
            ) = self._accept_block_row_shard(
                local_logits=row_local,
                shard=row_shard,
                candidates=candidates,
                sampling_info=sampling_info,
                draft_input=draft_input,
                prefix_lens=prefix_lens,
                bs=bs,
            )
            row_local = None
        elif accepted is not None:
            (
                accept_len,
                commit_lens,
                bonus,
                out_tokens,
                new_seq_lens,
                cap_trim_lens,
            ) = self._apply_simulated_acceptance(
                accepted,
                candidates=candidates,
                next_token_logits=logits_output.next_token_logits,
                prefix_lens=prefix_lens,
            )
        else:
            (
                accept_len,
                commit_lens,
                bonus,
                out_tokens,
                new_seq_lens,
                cap_trim_lens,
            ) = self._accept_block(
                candidates=candidates,
                next_token_logits=logits_output.next_token_logits,
                sampling_info=sampling_info,
                draft_input=draft_input,
                prefix_lens=prefix_lens,
                bs=bs,
                target_predict=target_predict,
                cutoff_verify_lens=None if layout is None else layout.verify_lens,
            )
        verify.commit(
            VerifyAccept(tokens=out_tokens, accept_lens=commit_lens),
            logits_output=logits_output,
        )
        if self._acceptance_estimator is not None and SIMULATE_ACC_LEN <= 0:
            self._observe_acceptance(
                correct_len=accept_len,
                cap_trim_lens=cap_trim_lens,
                layout=layout if run_compact else None,
            )
        if batch.hisparse_coordinator is not None:
            batch.hisparse_coordinator.commit_spec_accept_tokens(
                batch=batch,
                accept_indices=dflash_chain_accept_indices(
                    num_accept_tokens=commit_lens, block_size=block_size
                ),
            )

        sampling_mask_capture = SpeculativeSamplingMaskCapture.from_logits(
            sampling_info,
            next_token_logits=logits_output.next_token_logits,
            draft_input=draft_input,
            draft_token_num=int(self.block_size),
            bs=bs,
        )
        if sampling_mask_capture is not None:
            logits_output.sampling_mask_output = sampling_mask_capture.build_output(
                out_tokens=out_tokens,
                commit_lens=commit_lens,
            )

        if self._need_mamba_verify_commit:
            assert seq_lens_pre_verify is not None
            if new_seq_lens is None:
                new_seq_lens = prefix_lens + commit_lens.to(prefix_lens.dtype)
            if round_graphs is None or not round_graphs.kda_commit(
                batch=batch,
                seq_lens_pre_verify=seq_lens_pre_verify,
                commit_lens=commit_lens,
            ):
                self._update_target_mamba_state_after_verify(
                    batch=batch,
                    seq_lens_pre_verify=seq_lens_pre_verify,
                    seq_lens_post_verify=new_seq_lens,
                    commit_lens=commit_lens,
                )

        if new_seq_lens is None:
            new_seq_lens = prefix_lens + commit_lens.to(prefix_lens.dtype)
        if on_publish is not None:
            if confidence is not None:
                on_publish(new_seq_lens, confidence=confidence)
            else:
                on_publish(new_seq_lens)
        if self._info_dumper.enabled:
            self._observe_decode_step(
                batch=batch,
                layout=layout,
                confidence=confidence,
                verify_token_budget=verify_token_budget,
                prefix_lens=prefix_lens,
                draft_tokens=draft_tokens,
                accept_len=accept_len,
                cap_trim_lens=cap_trim_lens,
                bonus=bonus,
                commit_lens=commit_lens,
            )

        # --- 3) Materialize committed verify-input tokens into draft KV cache.
        hidden = logits_output.hidden_states
        if hidden is None:
            raise RuntimeError(
                "DFLASH verify requires target hidden states, but got None."
            )
        hidden = hidden.view(bs, int(self.block_size), -1)

        # Consume in this step: every decode graph size shares one aux output,
        # which the next target forward overwrites (resolve_aux_hidden_states_width).
        cache_loc = (
            ring_block_locs
            if self.draft_kv_ring is not None
            else self._draft_write_ids(iteration_ids)
        )
        self._append_target_hidden_decode(
            target_hidden=hidden.reshape(-1, hidden.shape[-1]),
            cache_loc=cache_loc,
            cache_loc_2d=cache_loc.view(verify_out_cache_loc_2d.shape),
            positions=positions,
            commit_lens=commit_lens,
            # The corrector's window locations, derived inside the aux graph.
            corrector_req_pool_indices=(
                batch.req_pool_indices if self.corrector is not None else None
            ),
            swa_cache_loc=(
                None
                if self.draft_kv_ring is not None
                else self._draft_write_ids(iteration_ids, IdSpaceKind.SLIDING_WINDOW)
            ),
            ring_cache_loc=(
                ring_block_locs if self.draft_window_ring is not None else None
            ),
        )

        # Avoid copying large hidden-state buffers to CPU in overlap scheduling.
        logits_output.hidden_states = None

        next_draft_input = self._make_next_draft_input_decode(
            bonus_tokens=bonus,
            new_seq_lens=new_seq_lens,
        )

        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=out_tokens.reshape(-1),
            accept_lens=commit_lens,
            can_run_cuda_graph=can_run_cuda_graph,
            next_draft_input=next_draft_input,
            side_stream_done=self._aux_done if self._aux_pending else None,
            speculative_num_draft_tokens=int(self.block_size),
            # The non-overlap (sync) scheduler path advances batch.seq_lens
            # from the result; overlap carries it via next_draft_input instead.
            new_seq_lens=new_seq_lens,
            block_accept_lens=(
                None if cap_trim_lens is None else commit_lens + cap_trim_lens
            ),
            cap_lens=None if layout is None else layout.verify_lens.to(torch.int32),
            routed_experts_output=routed_experts_output,
            indexer_topk_output=indexer_topk_output,
            kv_weight_version_record=kv_weight_version_record,
        )

    def _note_non_decode_step(self) -> None:
        self._info_dumper.note_non_decode_step()
        if self._verify_planner is not None:
            self._verify_planner.note_non_decode_step()

    def _observe_acceptance(
        self,
        *,
        correct_len: torch.Tensor,
        cap_trim_lens: Optional[torch.Tensor],
        layout: Optional[RaggedVerifyLayout],
    ) -> None:
        gamma = int(self.block_size) - 1
        num_graded_drafts = (
            torch.full_like(correct_len, gamma)
            if layout is None
            else torch.clamp(layout.verify_lens - 1, max=gamma)
        )
        self._acceptance_estimator.observe(
            features=self._draft_feature,
            num_correct_drafts=(
                correct_len if cap_trim_lens is None else correct_len + cap_trim_lens
            ),
            num_graded_drafts=num_graded_drafts,
        )

    def _plan_verify(
        self,
        *,
        batch: ScheduleBatch,
        draft_input: DFlashDraftInputV2,
        prefix_lens: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], Optional[int], Optional[RaggedVerifyLayout]]:
        """(confidence, verify token budget, layout) of this step; a None layout
        verifies every draft. As for DSPARK, every TP rank computes the same
        confidence from the same draft, and the planner broadcasts the lengths."""
        if self._verify_planner is None:
            return None, None, None
        confidence = self._draft_confidence
        verify_token_budget = self._verify_planner.resolve_verify_token_budget(
            draft_input=draft_input,
            confidence=confidence,
            prefix_lens=prefix_lens,
            req_pool_indices=batch.req_pool_indices,
        )
        layout = self._verify_planner.schedule_layout(
            req_pool_indices=batch.req_pool_indices,
            prefix_lens=prefix_lens,
            device=self.device,
            confidence=confidence,
            budget=verify_token_budget,
        )
        return confidence, verify_token_budget, layout

    def _run_compact_verify(
        self,
        *,
        batch: ScheduleBatch,
        layout: RaggedVerifyLayout,
        draft_tokens: torch.Tensor,
        verify_window: VerifyWindow,
    ):
        """Verify only verify_lens[i] rows of request i. The logits (still on
        the vocabulary shard when the gather is deferred) and hidden states
        come back in the [bs * block_size] layout."""
        target_out, _ = self._verify_executor.run_compact(
            batch=batch,
            layout=layout,
            draft_block_ids=draft_tokens,
            draft_tokens=draft_tokens[:, 1:],
            bs=int(draft_tokens.shape[0]),
            device=self.device,
            verify_window=verify_window,
        )
        return target_out

    def _observe_decode_step(
        self,
        *,
        batch: ScheduleBatch,
        layout: Optional[RaggedVerifyLayout],
        confidence: Optional[torch.Tensor],
        verify_token_budget: Optional[int],
        prefix_lens: torch.Tensor,
        draft_tokens: torch.Tensor,
        accept_len: torch.Tensor,
        cap_trim_lens: Optional[torch.Tensor],
        bonus: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        planner = self._verify_planner
        decision = None if planner is None else planner.take_budget_decision()
        predicted_step_seconds = (
            None if decision is None else decision.predicted_step_seconds
        )
        num_verify_tokens = (
            draft_tokens.numel() if layout is None else layout.graph_num_tokens
        )
        self._info_dumper.observe_decode_step(
            DecodeStepObservation(
                forward_ct=int(batch.forward_iter),
                bs=int(draft_tokens.shape[0]),
                mode=self._info_dumper.mode_value,
                budget=verify_token_budget,
                lag_steps=None if planner is None else planner.lag_steps,
                num_verify_tokens=num_verify_tokens,
                verify_tokens_local=int(batch.spec_verify_tier_num_tokens),
                verify_tokens_dp_synced=-1,
                verify_tokens_graph_key=num_verify_tokens,
                predicted_step_ms=(
                    None
                    if predicted_step_seconds is None
                    else predicted_step_seconds * 1e3
                ),
                predicted_theta=None if decision is None else decision.predicted_theta,
                verify_lens=None if layout is None else layout.verify_lens,
                confidence=confidence,
                req_pool_indices=batch.req_pool_indices,
                prefix_lens=prefix_lens,
                draft_tokens=draft_tokens[:, 1:],
                bonus_tokens=bonus,
                correct_len=accept_len,
                cap_trim_lens=(
                    torch.zeros_like(commit_lens)
                    if cap_trim_lens is None
                    else cap_trim_lens
                ),
                commit_lens=commit_lens,
                rids=[req.rid for req in batch.reqs],
            )
        )
