import functools
import logging
import math
import os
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
from sglang.srt.configs.model_execution import draft_model_scope, in_draft_model_scope
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.binding import megakernel_enabled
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
from sglang.srt.layers.sampling_renorm import min_p_renorm_prob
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
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params_pool import SamplingParamsTable
from sglang.srt.sampling.sampling_pipeline import VerifyStep
from sglang.srt.sampling.verify_accept import BlockAccept
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker, HiCacheDraftPlan
from sglang.srt.speculative.dflash_aux_graph_runner import DFlashAuxGraphRunner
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
from sglang.srt.speculative.dflash_fused_select import FusedSelect, build_fused_select
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_sparse_verify import (
    DFlashSparseVerify,
    SparseSupport,
)
from sglang.srt.speculative.dflash_utils import (
    _dflash_top_k_renorm_prob,
    _dflash_top_p_renorm_prob,
    _get_or_create_chain_verify_buffers,
    apply_dflash_simulated_acceptance,
    block_accept_tokens,
    can_dflash_use_fused_qkv_proj,
    compute_dflash_sampling_correct_drafts_and_bonus,
    dspark_split_accept_group,
    get_dflash_attention_sliding_window_size,
    is_dense_head_weight,
    is_dflash_sampling_verify_available,
    parse_dflash_draft_config,
)
from sglang.srt.speculative.domino_corrector import (
    CorrectorContext,
    CorrectorDraftSampler,
    check_corrector_pd_transfer,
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
from sglang.srt.speculative.dspark_components.dspark_draft import (
    ForceGreedy,
    resolve_greedy_rows_by_slot,
)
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
    npu_adaptive_draft_width_enabled,
    npu_static_verify_max_bs,
    read_ragged_verify_mode,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_sampling_mask import (
    SpeculativeSamplingMaskCapture,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.srt.speculative.spec_utils import (
    SIMULATE_ACC_LEN,
    SIMULATE_ACC_METHOD,
    SIMULATE_ACC_TOKEN_MODE,
    check_simulate_acc_token_mode,
    draft_pp_context,
    draft_tp_context,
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


def _npu_selector_sampling_available() -> bool:
    """Return True when Ascend NPU has chain_speculative_sampling available."""
    if not _is_npu:
        return False
    try:
        from sgl_kernel_npu.operators.speculative import (
            chain_speculative_sampling,
        )

        return chain_speculative_sampling is not None
    except Exception:
        return False


@functools.lru_cache(maxsize=None)
def _resolve_npu_muse_tl_op(name: str):
    """Resolve an optional Ascend 950 TileLang op from sgl_kernel_npu (preferred)
    or the local sglang NPU module shim; returns None when unavailable."""
    if not _is_npu:
        return None
    try:
        from sgl_kernel_npu.operators.speculative import muse_glimmer as _sgl_mg

        if _sgl_mg.is_muse_glimmer_tilelang_available():
            fn = getattr(_sgl_mg, name, None)
            if fn is not None:
                return fn
    except Exception:
        pass
    try:
        from sglang.srt.hardware_backend.npu.modules import (
            muse_glimmer_tilelang as _local_mg,
        )

        if _local_mg.is_tilelang_available():
            return getattr(_local_mg, name, None)
    except Exception:
        pass
    return None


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
    """Capture-safe greedy argmax over a dense LM head, run inside the draft
    cuda graph so draft sampling is captured and counted in fwd_occupancy.
    Drafts borrow the target head unless they declare their own.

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

    def prepare_step(self, *, bs: int, sampling_info) -> None:
        pass

    def __call__(self, hidden_states, input_ids=None, req_pool_indices=None):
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


def _resolve_dflash_embedding_module(draft_model, target_model):
    with draft_model_scope():
        if getattr(draft_model, "is_nemotron_35_draft", False):
            embed_module = draft_model.get_input_embeddings()
            if embed_module is None:
                raise RuntimeError(
                    "Nemotron 3.5 DFLASH draft requires its checkpoint embedding."
                )
            return embed_module
    # The target's embedding is read in the caller's scope.
    return target_model.get_input_embeddings()


def _resolve_dflash_sampling_head(
    draft_model, target_model, *, has_own_lm_head: bool, draft_tp_size: int
):
    if not has_own_lm_head:
        return unwrap_lora_layer(target_model.lm_head)

    lm_head = draft_model.own_lm_head
    if lm_head is None:
        raise ValueError("DFLASH drafter declares an lm_head but has no loaded head.")
    if draft_tp_size != 1:
        weight = dict(lm_head.named_parameters(recurse=False)).get("weight")
        if not is_dense_head_weight(weight):
            raise ValueError(
                "DFLASH with a quantized draft lm_head is only supported at "
                f"draft_tp_size=1, got draft_tp_size={draft_tp_size}."
            )
    return lm_head


def _draft_rows(draft_model, block_hidden):
    # Row 0 is the anchor, unless shift_label: then row i drafts token i + 1.
    return block_hidden[:, :-1] if draft_model.shift_label else block_hidden[:, 1:]


@in_draft_model_scope
def _selector_lattice(draft_model, block_hidden, anchor_token_ids):
    pred_hidden = _draft_rows(draft_model, block_hidden)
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
    the sampling path, and a greedy_mask it reads from the batch's slots selects
    the argmax per row. Without sampling, every row is greedy at temperature 1.
    """

    def __init__(
        self,
        *,
        draft_model,
        block_size,
        max_bs,
        device,
        sampling_enabled: bool,
        sampling_params_table: SamplingParamsTable,
        acceptance_estimator: Optional[OnlineAcceptanceEstimator] = None,
        fused_select: Optional[FusedSelect] = None,
    ):
        self.draft_model = draft_model
        self.selector = draft_model.candidate_selector
        self.fused_select = fused_select
        self.block_size = int(block_size)
        self.sampling_enabled = sampling_enabled
        self.sampling_params_table = sampling_params_table
        self._force_greedy = ForceGreedy(device)
        max_bs, gamma, top_k = int(max_bs), self.block_size - 1, self.selector.top_k
        self.max_bs = max_bs
        self.out = torch.empty((max_bs * gamma,), dtype=torch.int64, device=device)
        # Written by the graph, or read after it; the addresses are baked into the
        # captured graph.
        self.temperatures = torch.ones((max_bs,), dtype=torch.float32, device=device)
        self.greedy_mask = torch.ones((max_bs,), dtype=torch.bool, device=device)
        self.uniforms = torch.empty((max_bs, gamma), dtype=torch.float32, device=device)
        self.candidate_out = torch.zeros(
            (max_bs, gamma, top_k), dtype=torch.int64, device=device
        )
        self.q_out = torch.zeros(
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

    def prepare_step(self, *, bs: int, sampling_info) -> None:
        self._force_greedy.set(sampling_info.facts.all_greedy)

    def _resolve_rows(self, bs, req_pool_indices):
        if self.sampling_enabled:
            resolve_greedy_rows_by_slot(
                self.sampling_params_table,
                req_pool_indices[:bs],
                force_greedy=self._force_greedy.flag,
                temperatures=self.temperatures[:bs],
                greedy_mask=self.greedy_mask[:bs],
            )

    def __call__(self, hidden_states, input_ids, req_pool_indices):
        active_block = int(getattr(self.draft_model, "block_size", self.block_size))
        active_gamma = active_block - 1
        bs = hidden_states.shape[0] // active_block
        self._resolve_rows(bs, req_pool_indices)
        block_ids = input_ids.view(bs, active_block)
        hs = hidden_states.view(bs, active_block, -1)
        if self.fused_select is not None:
            gamma = active_gamma
            self.fused_select(
                pred_hidden=_draft_rows(self.draft_model, hs),
                anchor_ids=block_ids[:, 0],
                temperatures=self.temperatures[:bs],
                greedy_mask=self.greedy_mask[:bs],
                uniforms=self.uniforms[:bs, :gamma].uniform_(),
                out=(
                    self.out[: bs * gamma].view(bs, gamma),
                    self.candidate_out[:bs, :gamma],
                    self.q_out[:bs, :gamma],
                ),
            )
            return
        if hs.device.type == "npu":
            tl_walk = _resolve_npu_muse_tl_op("fused_dflash_selector_walk_and_confidence")
            if tl_walk is not None:
                pred_hidden = _draft_rows(self.draft_model, hs)
                with draft_model_scope():
                    cand_2d, unary_2d = self.draft_model.compute_candidates(
                        pred_hidden.reshape(-1, pred_hidden.shape[-1])
                    )
                    hidden_proj = self.selector.hidden_projection(pred_hidden)
                cand_3d = cand_2d.view(bs, active_gamma, -1)
                unary_3d = unary_2d.view(bs, active_gamma, -1)
                unif_buf = self.uniforms[:bs].uniform_()
                est = self.acceptance_estimator
                if tl_walk(
                    predecessor_codebook=self.selector.predecessor_codebook,
                    successor_codebook=self.selector.successor_codebook,
                    hidden_proj=hidden_proj.contiguous(),
                    candidate_ids=cand_3d.contiguous(),
                    unary_logits=unary_3d.contiguous(),
                    anchor_token_ids=block_ids[:, 0].contiguous(),
                    uniforms=unif_buf,
                    temperatures=self.temperatures[:bs],
                    greedy_mask=self.greedy_mask[:bs],
                    tokens_out=self.out[: bs * active_gamma].view(bs, active_gamma),
                    candidate_out=self.candidate_out[:bs],
                    q_out=self.q_out[:bs],
                    slope=est.slope if est is not None else None,
                    intercepts=est.intercepts if est is not None else None,
                    features_out=self.feature_out[:bs] if est is not None else None,
                    confidence_out=self.confidence_out[:bs] if est is not None else None,
                ):
                    return
        candidate_ids, scores = _selector_lattice(self.draft_model, hs, block_ids[:, 0])
        # In-graph philox draw: each replay advances the generator and redraws.
        tokens, q_rows = self.selector.sample_path(
            candidate_ids=candidate_ids,
            scores=scores,
            uniforms=self.uniforms[:bs, :active_gamma].uniform_(),
            temperatures=self.temperatures[:bs],
            greedy_mask=self.greedy_mask[:bs],
        )
        self.out[: tokens.numel()].copy_(tokens.reshape(-1))
        self.candidate_out[:bs, :active_gamma].copy_(candidate_ids)
        self.q_out[:bs, :active_gamma].copy_(q_rows)
        if active_gamma < self.block_size - 1:
            self.candidate_out[:bs, active_gamma:].zero_()
            self.q_out[:bs, active_gamma:].zero_()
        if self.acceptance_estimator is not None:
            _walked_confidence(
                self.acceptance_estimator,
                candidate_ids=candidate_ids,
                scores=scores,
                tokens=tokens,
                temperatures=self.temperatures[:bs],
                greedy_mask=self.greedy_mask[:bs],
                features_out=self.feature_out[:bs, :active_gamma],
                predictions_out=self.confidence_out[:bs, :active_gamma],
            )
            if active_gamma < self.block_size - 1:
                self.feature_out[:bs, active_gamma:].zero_()
                self.confidence_out[:bs, active_gamma:].zero_()


class _BoundRuntimeDraftSampler:
    """A bound runtime's draft sampler, which stages its rows from the batch's
    sampling info and reads no slots."""

    def __init__(self, runtime_sampler):
        self.runtime_sampler = runtime_sampler

    # The output buffers the worker reads after the replay.
    @property
    def out(self):
        return self.runtime_sampler.out

    @property
    def candidate_out(self):
        return self.runtime_sampler.candidate_out

    @property
    def q_out(self):
        return self.runtime_sampler.q_out

    @property
    def feature_out(self):
        return self.runtime_sampler.feature_out

    @property
    def confidence_out(self):
        return self.runtime_sampler.confidence_out

    def prepare_step(self, *, bs: int, sampling_info) -> None:
        # A batch past its static buffers has no captured bucket: the draft runs
        # eager and reads none.
        if self.runtime_sampler.max_bs is None or bs <= self.runtime_sampler.max_bs:
            self.runtime_sampler.stage_sampling_params(
                bs=bs, sampling_info=sampling_info
            )

    def __call__(self, hidden_states, input_ids, req_pool_indices):
        self.runtime_sampler(hidden_states, input_ids)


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

    def prepare_step(self, *, bs: int, sampling_info) -> None:
        pass

    def __call__(self, hidden_states, input_ids=None, req_pool_indices=None):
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
    # see kernel_plugins/nvidia/kimi_k31_dflash_binding.py
    _megakernel_dflash_runtime = None
    _verify_planner: Optional[DSparkVerifyPlanner] = None
    _aux_pending: bool = False
    _split_accept_group = None
    _selector_sampler_cls = _SelectorDraftSampler

    @property
    def has_bound_runtime(self) -> bool:
        return self._megakernel_dflash_runtime is not None

    @property
    def requires_greedy_sampling(self) -> bool:
        """True when ragged verify (compact or cap-accept) runs on NPU without
        selector sampling, so non-greedy requests are rejected at admission."""
        if not (_is_npu and read_ragged_verify_mode() is not RaggedVerifyMode.STATIC):
            return False
        if not self._hosts_draft:
            return not _npu_selector_sampling_available()
        return (
            self._verify_planner is not None
            and self.selector is not None
            and not self._selector_sampling_enabled
        )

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
        self.corrector_context: Optional[CorrectorContext] = None
        self.has_corrector = (
            parse_dflash_draft_config(
                draft_hf_config=target_worker.model_runner.spec_aux_config.draft_model_config.hf_config
            ).corrector
            is not None
        )
        if self.has_corrector:
            disagg = get_disagg()
            check_corrector_pd_transfer(
                disaggregation_mode=disagg.disaggregation_mode,
                transfer_backend=disagg.disaggregation_transfer_backend,
            )

        self._warned_sampling_fallback = False
        self._warned_lilicorr_eager = False
        self._draft_probs_buf = None
        self._full_embed_gpu: Optional[torch.Tensor] = None
        # Under dp attention, peer DP ranks run different (idle) paths, so
        # spec broadcasts must stay within the attn-TP group.
        self._tp_sync = SpecTpSync(get_dp_tp_group())
        self._split_accept_group = dspark_split_accept_group()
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
        if hasattr(self.draft_model, "prepare_refinement"):
            from sglang.srt.arg_groups.model_override_base import resolved_view
            from sglang.srt.configs.dspine import validate_dspine_runtime

            if not is_cuda():
                raise ValueError("DSPINE currently requires NVIDIA CUDA")
            validate_dspine_runtime(resolved_view(server_args), self.draft_model.config)
            # Keep the prefill anchor and sampled commit identical across TP.
            # They draw independently of the proposal walk's shared uniforms.
            self._tp_sync.require(
                SpecTpSyncSite.DFLASH_TARGET, SpecTpSyncSite.DFLASH_SELECTOR
            )
            target_model = self.target_worker.model_runner.model
            with draft_tp_context(self.draft_parallel_layout), draft_model_scope():
                self.draft_model.prepare_refinement(
                    unwrap_lora_layer(getattr(target_model, "lm_head", None)),
                    tp_group=get_parallel().tp_group,
                )
        # A sequence-parallel Muse Spark target projects its packed captures with the draft's fc itself and gathers
        # the projected rows (ROCm only, where the Muse Spark target is the ROCm model).
        if (
            is_muse_spark_architecture(
                target_worker.model_runner.model_config.hf_config.architectures[0]
            )
            and self.draft_model.token_shards_context_fc
        ):
            target_worker.model_runner.model.set_dflash_context_projector(
                self.draft_model.project_context_shard
            )
            self.draft_model.context_projected_by_target = True
            if get_parallel().tp_rank == 0:
                logger.info(
                    "DFLASH prefill context projection runs before the target's "
                    "sequence-parallel gather."
                )
        self.selector = self.draft_model.candidate_selector
        # Before the scheduler sizes the KV pools, so they account for the hot head copy.
        self._bind_hot_vocab()
        # Enable selector sampling on NPU when chain_speculative_sampling is available.
        self._selector_sampling_enabled = (
            not _is_npu or _npu_selector_sampling_available()
        )
        self.lilicorr = self.draft_model.lilicorr
        # The sampled commit rides the selector's accept path.
        self._lilicorr_sampling_enabled = self.lilicorr is not None and (
            resolve_sampling_enabled(device_supported=self._selector_sampling_enabled)
        )
        self._lilicorr_anchor: Optional[torch.Tensor] = None
        draft_config = parse_dflash_draft_config(
            draft_hf_config=self.draft_model_runner.model_config.hf_config
        )
        self._sampling_lm_head = _resolve_dflash_sampling_head(
            self.draft_model,
            target_worker.model_runner.model,
            has_own_lm_head=draft_config.has_own_lm_head,
            draft_tp_size=self.draft_parallel_layout.attn_tp_size,
        )
        self.corrector = getattr(self.draft_model, "corrector", None)
        self._corrector_sampler: Optional[CorrectorDraftSampler] = None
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
        if get_exec().features.enable_watermark and not (
            (self.selector is not None and self._selector_sampling_enabled)
            or self._corrector_sampling_enabled
            or self._lilicorr_sampling_enabled
            or is_dflash_sampling_verify_available()
        ):
            raise ValueError("DFLASH watermarking requires sampled target verification")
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
        with draft_model_scope():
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
        if hasattr(self.draft_model, "configure_embed_dtype"):
            emb = _resolve_dflash_embedding_module(self.draft_model, target_model)
            with draft_model_scope():
                self.draft_model.configure_embed_dtype(unwrap_lora_layer(emb))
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
        self._draft_block_spec_infos = {
            int(self.block_size): self._draft_block_spec_info
        }
        self._adaptive_draft_width = (
            _is_npu
            and npu_adaptive_draft_width_enabled(self.block_size)
            and SIMULATE_ACC_LEN <= 0
            and self.selector is not None
            and self.corrector is None
            and not self._is_domino
            and self.lilicorr is None
            and self.draft_kv_ring is None
            and not envs.SGLANG_DFLASH_EAGER_DRAFT_SAMPLER.get()
        )
        self._static_verify_max_bs = npu_static_verify_max_bs()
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

        supports_gpu_triton = is_cuda() or is_hip() or is_xpu() or _is_npu
        self._use_triton_prepare_block = supports_gpu_triton
        self._use_triton_accept_bonus = supports_gpu_triton
        # The legacy compact-rebuild path host-syncs twice per step (masked
        # gather's implicit nonzero D2H + lengths.max().item()); keep it only
        # for platforms without GPU triton.
        self._use_triton_compact_rebuild = supports_gpu_triton
        self._accept_bonus_buffer_cap: int = 0
        self._accept_bonus_buffer_slot: int = 0
        self._num_correct_drafts_buf: Optional[torch.Tensor] = None
        self._accept_lens_bufs: List[torch.Tensor] = []
        self._bonus_tokens_bufs: List[torch.Tensor] = []
        self._accept_tokens_bufs: List[torch.Tensor] = []
        self._new_seq_lens_bufs: List[torch.Tensor] = []
        self._sharded_greedy_logits = (
            is_hip() and envs.SGLANG_ROCM_MUSE_SHARDED_GREEDY_LOGITS.get()
        )
        self._target_logits_processor = self._defer_target_verify_gather()
        # LiLiCorr stages the same candidate ids and q rows as the selector.
        self._sparse_verify = DFlashSparseVerify.create(
            logits_processor=self._target_logits_processor,
            tp_size=get_parallel().tp_group.world_size,
            has_selector=self.selector is not None or self._lilicorr_sampling_enabled,
            block_verification=self._block_verification,
            lm_head=unwrap_lora_layer(self.target_worker.model_runner.model.lm_head),
        )
        self._aux_graph_runner: Optional[DFlashAuxGraphRunner] = None
        self._logged_aux_graph_mismatch = False
        self._mamba_commit_buffers = None
        self._use_commit_metadata = (
            is_cuda() or is_hip() or _is_npu
        ) and envs.SGLANG_OPT_DFLASH_COMMIT_METADATA.get()
        self._use_aux_graph = (
            (is_cuda() or _is_npu)
            and get_exec().graph.cuda_graph_config.decode.backend != Backend.DISABLED
            and self.lilicorr is None
        )
        self._batched_small_copy = envs.SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY.get()
        # A megakernel's decode round (kimi_k31_dflash_binding.py), or None for the stock
        # one; built before the KV pools are sized, so its allocations come out of the KV
        # budget.
        self._megakernel_dflash_runtime = bind_dflash_runtime(self, target_model)
        # Side stream only where KV frees wait on it (overlap scheduler, no unified
        # memory or HiCache), and beside a bound runtime only if it joins the aux.
        self._aux_overlap = (
            self._use_aux_graph
            and (
                self._megakernel_dflash_runtime is None
                or "join_aux" in self._megakernel_dflash_runtime.bindings
            )
            and envs.SGLANG_OPT_DFLASH_AUX_OVERLAP.get()
            and get_schedule().launches_before_result
            and not get_memory().enable_unified_memory
            and not get_memory().enable_hierarchical_cache
        )
        self._aux_stream: Optional[torch.cuda.Stream] = None
        self._aux_done: Optional[torch.cuda.Event] = None
        if self._aux_overlap:
            logger.info("DFLASH aux graph runs on a side stream beside the draft prep")
        self._init_verify_planner()
        self._fused_select = self._maybe_build_fused_select()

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
            or (not self._selector_sampling_enabled and not _is_npu)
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

    @property
    def sparse_verify_ct(self) -> Optional[int]:
        """Verify steps accepted on the top-k support; None when it cannot run."""
        return None if self._sparse_verify is None else self._sparse_verify.verify_ct

    def _maybe_build_fused_select(self) -> Optional[FusedSelect]:
        """The fused selection (SM100), or None when it is off. Runs here: both models are loaded, and neither the
        KV cache sizing nor any graph capture has happened yet (it merges the head's weights)."""
        if self.selector is None or envs.SGLANG_DISABLE_DFLASH2_FUSED_SELECT.get():
            return None
        if megakernel_enabled():
            # The megakernel was built on the target before this runs and may hold the head's
            # weights, which the merge would move; it also brings its own draft selector head.
            if self._target_tp_rank == 0:
                logger.warning(
                    "DFlash2 fused selection disabled: the NVIDIA megakernel serves DFLASH."
                )
            return None
        if self._acceptance_estimator is not None:
            # The confidence-scheduled verify scores each draft from the selector's lattice
            # scores, which the fused kernels never write out.
            if self._target_tp_rank == 0:
                logger.warning(
                    "DFlash2 fused selection disabled: SGLANG_RAGGED_VERIFY_MODE needs the selector scores."
                )
            return None
        target_model = self._target_worker.model_runner.model
        draft_config = self.draft_model.draft_config
        fused_select, blocker = build_fused_select(
            target_model=target_model,
            lm_head=unwrap_lora_layer(target_model.lm_head),
            selector=self.selector,
            gamma=self.block_size - 1,
            # Larger eager batches take the unfused path; the batch size is the same on every rank.
            max_bs=max(get_exec().graph.cuda_graph_config.decode.bs, default=0),
            output_multiplier=draft_config.output_multiplier,
            final_logit_softcapping=draft_config.final_logit_softcapping,
            memory_saver_adapter=self._target_worker.model_runner.memory_saver_adapter,
        )
        if self._target_tp_rank == 0:
            if blocker is None:
                logger.info("DFlash2 fused selection enabled.")
            else:
                logger.warning("DFlash2 fused selection disabled: %s.", blocker)
        return fused_select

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
        sampling_info = verify.batch.sampling_info
        if verify.batch.return_logprob or sampling_info.facts.edits_logits:
            return False
        # A sampling mask is captured from the full target distribution.
        if sampling_info.sampling_mask_batch_indices is not None:
            return False
        if sampling_info.facts.all_greedy:
            return self._selector_sample is None
        if not self._sharded_greedy_logits:
            return False
        # A sampling batch whose accept is the argmax anyway: a simulated acceptance
        # overrides it, and without a sampling verify kernel it falls back to greedy.
        return SIMULATE_ACC_LEN > 0 or (
            self._selector_sample is None and not is_dflash_sampling_verify_available()
        )

    def _can_use_npu_compact_sparse_verify(
        self, verify: VerifyStep, draft_input
    ) -> bool:
        """Whether NPU sampled verify can consume deferred BF16 logits directly,
        skipping compact->strided scatter, dense FP32 softcap materialization,
        and dense ``[bs * gamma, vocab]`` ``draft_probs`` allocation."""
        if (
            not _is_npu
            or os.environ.get("SGLANG_NPU_DFLASH_SPARSE_VERIFY", "1")
            .strip()
            .lower()
            in ("0", "false", "no", "off")
            or self._target_logits_processor is None
            or self._selector_sample is None
            or self._block_verification
            or SIMULATE_ACC_LEN > 0
            or get_parallel().tp_size != 1
        ):
            return False
        sampling_info = verify.batch.sampling_info
        facts = sampling_info.facts
        if (
            verify.batch.return_logprob
            or facts.all_greedy
            or facts.edits_logits
            or sampling_info.sampling_mask_batch_indices is not None
            or sampling_info.request_filtered_rows is not None
        ):
            return False
        return True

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
        sampling_params_pool=None,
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
                sampling_params_pool=sampling_params_pool,
            )
        if get_spec().speculative_dflash_draft_kv_ring:
            self._init_draft_kv_ring()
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
                if self._draft_sampler is not None:
                    self.draft_model_runner.capture_tail_hooks.append(
                        self._draft_sampler.capture_hook
                        if self.corrector is not None
                        else make_draft_sampler_capture_hook(self._draft_sampler)
                    )
                    if self.corrector is not None:
                        self.draft_model_runner.capture_head_hooks.append(
                            self._draft_sampler.capture_head_hook
                        )
                elif getattr(
                    self.draft_model, "requires_draft_sampler_for_graph", False
                ):
                    # DSpine publishes refinement tensors during forward. A replay
                    # cannot refresh that Python state for an out-of-graph sampler.
                    capture_decode_cuda_graph = False
            if capture_decode_cuda_graph:
                runtime = self._megakernel_dflash_runtime
                if runtime is not None and runtime.draft_graph_tail_hook is not None:
                    self.draft_model_runner.capture_tail_hooks.append(
                        runtime.draft_graph_tail_hook
                    )
                if is_cuda() and envs.SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH.get():
                    self._install_draft_l2_prefetch()
            self._draft_worker.init_cuda_graphs(
                capture_decode_cuda_graph=capture_decode_cuda_graph
            )
            if target_dp_enabled and not _is_npu and self.selector is not None:
                self._warm_eager_selector()
        if capture_decode_cuda_graph and self._use_aux_graph:
            # After the target decode capture fixes its batch buckets, and before
            # post-capture KV sizing measures the free memory.
            self._init_aux_graph_runner()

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
            sampling_info=SamplingBatchInfo.greedy(
                1,
                vocab_size=self._target_worker.model_runner.model_config.vocab_size,
                device=self.device,
            ),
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
        if self._sparse_verify is not None and self.selector is not None:
            self._sparse_verify.prewarm(
                device=self.device,
                block_size=int(self.block_size),
                selector_top_k=self.selector.top_k,
                tp_group=get_parallel().tp_group,
            )

        block_size = int(self.block_size)
        vocab_size = self.model_config.vocab_size
        bs = self._prewarm_batch_size(block_size)
        device = self.device

        sampling_info = SamplingBatchInfo(
            temperatures=torch.ones((bs, 1), dtype=torch.float32, device=device),
            top_ps=torch.full((bs,), 0.95, dtype=torch.float32, device=device),
            top_ks=torch.zeros(bs, dtype=torch.int32, device=device),
            min_ps=torch.zeros(bs, dtype=torch.float32, device=device),
            # Top-k off: the sparse path is cheaper, so the dense full-vocab
            # renormalization is the peak this rehearsal has to reproduce.
            facts=SamplingFacts(need_top_k=False, need_top_p=True),
            vocab_size=vocab_size,
        )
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

    @property
    def _unwrapped_draft_sampler(self):
        """The draft sampler a bound runtime pulls: the one it built, not its wrapper."""
        sampler = self._draft_sampler
        if isinstance(sampler, _BoundRuntimeDraftSampler):
            return sampler.runtime_sampler
        return sampler

    def _maybe_build_draft_sampler(self):
        def _eager(reason):
            if self._target_tp_rank == 0:
                if getattr(self.draft_model, "requires_draft_sampler_for_graph", False):
                    logger.warning(
                        "DSpine draft CUDA graph disabled because its sampler must "
                        "be captured (eager sampler reason: %s).",
                        reason,
                    )
                else:
                    logger.info(
                        "DFLASH draft greedy head kept eager (reason=%s).", reason
                    )
            return None

        if envs.SGLANG_DFLASH_EAGER_DRAFT_SAMPLER.get():
            return _eager("SGLANG_DFLASH_EAGER_DRAFT_SAMPLER=1")
        if self.block_size <= 1:
            return _eager("block_size<=1")
        target_model = self._target_worker.model_runner.model
        lm_head = self._sampling_lm_head
        if lm_head is None:
            return _eager("no sampling lm_head")
        sampling_params_table = self.draft_model_runner.sampling_params_pool.table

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
            if self._megakernel_dflash_runtime is not None:
                sampler = self._megakernel_dflash_runtime.draft_sampler(lm_head)
                if sampler is not None:
                    return _BoundRuntimeDraftSampler(sampler)
            if self._target_tp_rank == 0:
                logger.info(
                    "DFLASH selector decode folded into the draft cuda graph "
                    "(sampling_enabled=%s).",
                    self._selector_sampling_enabled,
                )
            return self._selector_sampler_cls(
                draft_model=self.draft_model,
                block_size=self.block_size,
                max_bs=max(get_exec().graph.cuda_graph_config.decode.bs),
                device=self.device,
                sampling_enabled=self._selector_sampling_enabled,
                sampling_params_table=sampling_params_table,
                acceptance_estimator=self._acceptance_estimator,
                fused_select=self._fused_select,
            )
        if self.lilicorr is not None:
            if not head_supported:
                return _eager("unsupported quantized lm_head")
            return build_lilicorr_draft_sampler(
                sampling_enabled=self._lilicorr_sampling_enabled,
                sampling_params_table=sampling_params_table,
                head=self.lilicorr,
                draft_model=self.draft_model,
                embed_tokens=target_input_embeddings(target_model),
                lm_head=lm_head,
                block_size=self.block_size,
            )
        if self.corrector is not None:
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
            # A bound runtime picks its round's phases here; None keeps this sampler.
            if self._megakernel_dflash_runtime is not None:
                sampler = self._megakernel_dflash_runtime.draft_sampler(lm_head)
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
            sampling_params_table=self.draft_model_runner.sampling_params_pool.table,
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

    @in_draft_model_scope
    def refresh_weight_copies(self) -> None:
        """Re-copy derived weights after an online weight update (the hot-vocab
        lm_head rows of --speculative-token-map and Ascend MXFP8 weight caches)."""
        draft_model = self.__dict__.get("draft_model") if self._hosts_draft else None
        if draft_model is not None:
            if hasattr(draft_model, "refresh_hot_vocab"):
                draft_model.refresh_hot_vocab()
            if hasattr(draft_model, "refresh_npu_derived_weights"):
                draft_model.refresh_npu_derived_weights()
        if _is_npu:
            try:
                from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
                    refresh_npu_mxfp8_weight_cache,
                )
            except ImportError:
                refresh_npu_mxfp8_weight_cache = None

            if refresh_npu_mxfp8_weight_cache is not None:
                target_worker = self.__dict__.get("_target_worker")
                target_runner = (
                    getattr(target_worker, "model_runner", None)
                    if target_worker is not None
                    else None
                )
                target_model = (
                    getattr(target_runner, "model", None)
                    if target_runner is not None
                    else None
                )
                for head in (
                    self.__dict__.get("_sampling_lm_head"),
                    getattr(target_model, "lm_head", None),
                ):
                    if head is not None:
                        refresh_npu_mxfp8_weight_cache(getattr(head, "weight", None))

    @in_draft_model_scope
    def _bind_hot_vocab(self) -> None:
        token_map = get_spec().speculative_token_map
        if token_map is None or not hasattr(self.draft_model, "set_hot_vocab"):
            return
        from sglang.srt.speculative.spec_utils import load_token_map

        self.draft_model.lm_head = unwrap_lora_layer(
            self._target_worker.model_runner.model.lm_head
        )
        self.draft_model.set_hot_vocab(
            torch.tensor(load_token_map(token_map)),
            memory_saver_adapter=self.draft_model_runner.memory_saver_adapter,
        )
        if self._target_tp_rank == 0:
            logger.info(
                "DFLASH draft candidates restricted to %d hot tokens from %s.",
                self.draft_model.hot_token_ids.numel(),
                token_map,
            )

    def _propose_selector_block(
        self,
        *,
        draft_logits_output,
        bs: int,
        lm_head,
        anchor_token_ids: torch.Tensor,
        sampling_info,
        draft_block_size: Optional[int] = None,
    ) -> torch.Tensor:
        """The eager fallback for batches the draft graph cannot take."""
        draft_model = self.draft_model
        if draft_model.lm_head is None:
            draft_model.lm_head = lm_head

        draft_hidden = draft_logits_output.hidden_states
        if draft_hidden is None:
            raise RuntimeError("DFLASH selector draft returned no hidden states.")
        full_block_size = int(self.block_size)
        active_block_size = (
            full_block_size if draft_block_size is None else int(draft_block_size)
        )
        draft_hidden = draft_hidden.view(bs, active_block_size, -1)
        num_pred = active_block_size - 1
        full_gamma = full_block_size - 1

        device = draft_hidden.device
        # Clamped like DSpark so greedy rows don't divide by zero.
        temperatures = (
            torch.ones(bs, dtype=torch.float32, device=device)
            if not self._selector_sampling_enabled
            else sampling_info.temperatures.view(-1).float().clamp_min(1e-5)
        )
        greedy_mask = (
            torch.ones(bs, dtype=torch.bool, device=device)
            if not self._selector_sampling_enabled
            else (sampling_info.top_ks <= 1).view(-1)
        )
        uniforms = torch.rand(bs, num_pred, dtype=torch.float32, device=device)
        # bs is the same on every rank, so all ranks take the same branch (the fused kernels sync them).
        if self._fused_select is not None and self._fused_select.fits(bs * num_pred):
            tokens, candidate_ids, q_rows = self._fused_select(
                pred_hidden=_draft_rows(draft_model, draft_hidden),
                anchor_ids=anchor_token_ids,
                temperatures=temperatures,
                greedy_mask=greedy_mask,
                uniforms=uniforms,
            )
        else:
            candidate_ids, scores = _selector_lattice(
                draft_model, draft_hidden, anchor_token_ids
            )
            tokens, q_rows = self.selector.sample_path(
                candidate_ids=candidate_ids,
                scores=scores,
                uniforms=uniforms,
                temperatures=temperatures,
                greedy_mask=greedy_mask,
            )
        if self._selector_sampling_enabled and not sampling_info.facts.all_greedy:
            self._selector_sample = (candidate_ids, q_rows)
        if self._acceptance_estimator is not None:
            features, confidence = _walked_confidence(
                self._acceptance_estimator,
                candidate_ids=candidate_ids,
                scores=scores,
                tokens=tokens,
                temperatures=temperatures,
                greedy_mask=greedy_mask,
            )
            if num_pred < full_gamma:
                padded_features = features.new_zeros((bs, full_gamma))
                padded_confidence = confidence.new_zeros((bs, full_gamma))
                padded_features[:, :num_pred].copy_(features)
                padded_confidence[:, :num_pred].copy_(confidence)
                features, confidence = padded_features, padded_confidence
            self._draft_feature, self._draft_confidence = features, confidence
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
        vocab = int(next_token_logits.shape[-1])
        active_gamma = int(candidate_ids.shape[1])
        active_block = active_gamma + 1
        if active_block < block:
            # Adaptive draft narrowing produced fewer drafts than self.block_size - 1.
            # Slice to the active width so chain rejection sampling never inspects
            # unproposed tail slots and samples the bonus from target_probs[:, active_gamma].
            candidates = candidates[:, :active_block].contiguous()
            next_token_logits = (
                next_token_logits.view(bs, block, vocab)[:, :active_block, :]
                .contiguous()
                .reshape(bs * active_block, vocab)
            )
            block = active_block
        gamma = block - 1
        # A fresh dense q would zero the whole vocabulary to carry top_k per row.
        # Keep a flat [cap_rows, vocab] buffer so any (bs, gamma) view is contiguous.
        needed_rows = bs * gamma
        buffer = self._draft_probs_buf
        if (
            buffer is None
            or buffer.ndim != 2
            or buffer.shape[0] < needed_rows
            or buffer.shape[1] != vocab
        ):
            cap_rows = (
                needed_rows
                if buffer is None or buffer.ndim != 2
                else max(needed_rows, buffer.shape[0] * 2)
            )
            buffer = torch.zeros(
                (cap_rows, vocab), dtype=torch.float32, device=candidates.device
            )
            self._draft_probs_buf = buffer
        draft_probs = buffer[:needed_rows].view(bs, gamma, vocab)
        try:
            draft_probs.scatter_(-1, candidate_ids, q_rows.float())
            num_correct_drafts, bonus_tokens, cap_trim_lens = accept_sampling(
                candidates=candidates,
                target_logits=next_token_logits,
                draft_probs=draft_probs,
                sampling_info=sampling_info,
                draft_input=draft_input,
                gamma=gamma,
                verify_num_draft_tokens=block,
                cutoff_verify_lens=cutoff_verify_lens,
                block_verification=self._block_verification,
                split_group=self._split_accept_group,
            )
        finally:
            # Here, not before the next write: candidate_ids may be a view of a
            # buffer the next draft step overwrites. In finally because the next
            # call scatters different ids and reads q across the whole vocabulary.
            draft_probs.scatter_(-1, candidate_ids, 0.0)
        return (
            num_correct_drafts.to(torch.int32),
            bonus_tokens.to(torch.int64),
            cap_trim_lens,
        )

    def _npu_compact_selector_sampling_accept(
        self,
        *,
        candidates: torch.Tensor,
        raw_logits: torch.Tensor,
        target_lp: LogitsProcessor,
        candidate_ids: torch.Tensor,
        q_rows: torch.Tensor,
        sampling_info,
        draft_input,
        compact_layout: Optional[RaggedVerifyLayout] = None,
        cutoff_verify_lens: Optional[torch.Tensor] = None,
        uniform_samples: Optional[torch.Tensor] = None,
        uniform_samples_final: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """NPU sparse/compact selector-sampled verify directly on deferred BF16 logits.

        Path A (``need_top_k and 0 < max_top_k <= 128``):
            Runs ``torch.topk`` directly on raw compact BF16 logits, applies
            ``logit_scale`` + ``final_logit_softcapping`` + temperature on only
            the top-K values, uses single-pass TileLang ``fused_bf16_softcap_lse``
            for exact joint ``top_k + top_p`` mass rescaling (plus optional
            ``min_p``), and runs vectorized sparse chain rejection & residual
            bonus sampling with zero ``[T, V]`` FP32 or ``draft_probs`` tensors.
        Path B (``top_k == -1`` or ``max_top_k > 128``):
            Materializes FP32 logits only for the compact ``T_real`` rows,
            avoids ``[bs * gamma, V]`` ``draft_probs`` entirely, and subtracts
            only the 16 sparse selector entries on the ``bs`` final rows.
        """
        fused_bf16_softcap_lse = _resolve_npu_muse_tl_op("fused_bf16_softcap_lse")
        fused_dflash_sparse_chain_accept = _resolve_npu_muse_tl_op(
            "fused_dflash_sparse_chain_accept"
        )
        fused_scale_softcap_to_fp32 = _resolve_npu_muse_tl_op(
            "fused_scale_softcap_to_fp32"
        )

        bs, block = candidates.shape
        device = candidates.device
        active_gamma = int(candidate_ids.shape[1])
        active_block = active_gamma + 1
        valid_vocab = int(target_lp.valid_vocab_limit)
        if valid_vocab > int(raw_logits.shape[-1]):
            valid_vocab = int(raw_logits.shape[-1])
        logit_scale = target_lp.logit_scale
        softcap = target_lp.final_logit_softcapping
        if softcap is not None and float(softcap) <= 0.0:
            softcap = None

        if compact_layout is not None:
            if compact_layout.total_verify_tokens is not None:
                t_real = min(
                    int(compact_layout.total_verify_tokens), int(raw_logits.shape[0])
                )
            else:
                t_real = int(raw_logits.shape[0])
            raw_real = raw_logits[:t_real].contiguous()
            cand_active = candidates[:, :active_block]
        else:
            if active_block < block:
                raw_real = (
                    raw_logits.view(bs, block, -1)[:, :active_block, :]
                    .contiguous()
                    .reshape(bs * active_block, -1)
                )
                cand_active = candidates[:, :active_block]
            else:
                raw_real = raw_logits.contiguous()
                cand_active = candidates
            t_real = int(raw_real.shape[0])

        req_temps = sampling_info.temperatures.reshape(bs).to(
            device=device, dtype=torch.float32
        )

        if uniform_samples is None and uniform_samples_final is None:
            all_coins = torch.rand(
                (bs, active_gamma + 1), dtype=torch.float32, device=device
            )
            coins = all_coins[:, :active_gamma]
            coins_final = all_coins[:, active_gamma]
        else:
            if uniform_samples is None:
                coins = torch.rand(
                    (bs, active_gamma), dtype=torch.float32, device=device
                )
            else:
                coins = uniform_samples[:, :active_gamma].to(
                    device=device, dtype=torch.float32
                )
            if uniform_samples_final is None:
                coins_final = torch.rand((bs,), dtype=torch.float32, device=device)
            else:
                coins_final = uniform_samples_final.to(
                    device=device, dtype=torch.float32
                )

        facts = sampling_info.facts
        need_top_k = bool(facts.need_top_k)
        need_top_p = bool(facts.need_top_p)
        need_min_p = bool(facts.need_min_p)
        max_top_k = getattr(draft_input, "max_top_k", None)
        uniform_top_k_value = getattr(draft_input, "uniform_top_k_value", None)
        if need_top_k and max_top_k is None:
            max_top_k = int(sampling_info.top_ks.max().item())
        if max_top_k is not None:
            max_top_k = max(1, min(int(max_top_k), valid_vocab))

        use_path_a = (
            need_top_k
            and max_top_k is not None
            and 0 < max_top_k <= 128
            and max_top_k < valid_vocab
        )

        if use_path_a:
            k_ext = int(max_top_k)
            src_bf16 = (
                raw_real
                if valid_vocab == int(raw_real.shape[1])
                else raw_real[:, :valid_vocab]
            )
            topk_raw, topk_ids = torch.topk(
                src_bf16, k=k_ext, dim=-1, largest=True, sorted=True
            )
            full_lse = None
            row_temps_cached = None
            if need_top_p:
                if compact_layout is not None:
                    row_temps_cached = torch.repeat_interleave(
                        req_temps,
                        compact_layout.verify_lens.to(
                            device=device, dtype=torch.int64
                        ),
                        output_size=t_real,
                    ).clamp_min(1e-5)
                else:
                    row_temps_cached = req_temps.repeat_interleave(
                        active_block
                    ).clamp_min(1e-5)
                rmax_raw = topk_raw[:, 0].float()
                if logit_scale is not None and float(logit_scale) != 1.0:
                    rmax_raw = rmax_raw * float(logit_scale)
                if softcap is not None:
                    cap_f = float(softcap)
                    rmax_raw = cap_f * torch.tanh(rmax_raw / cap_f)
                rmax_scaled = (rmax_raw / row_temps_cached).contiguous()
                full_lse = (
                    fused_bf16_softcap_lse(
                        raw_real,
                        row_temps_cached,
                        valid_vocab=valid_vocab,
                        logit_scale=logit_scale,
                        softcap=softcap,
                        row_max=rmax_scaled,
                    )
                    if fused_bf16_softcap_lse is not None
                    else None
                )
                if full_lse is None:
                    fp = raw_real[:, :valid_vocab].float()
                    if logit_scale is not None and float(logit_scale) != 1.0:
                        fp = fp * float(logit_scale)
                    if softcap is not None:
                        cap_f = float(softcap)
                        fp = cap_f * torch.tanh(fp / cap_f)
                    full_lse = torch.logsumexp(
                        fp / row_temps_cached.unsqueeze(1), dim=-1
                    )

            if compact_layout is not None:
                starts_i32 = compact_layout.extend_start_loc
                vlens_i32 = compact_layout.verify_lens
            else:
                starts_i32 = torch.arange(
                    0, bs * active_block, active_block, dtype=torch.int32, device=device
                )
                vlens_i32 = (
                    cutoff_verify_lens
                    if cutoff_verify_lens is not None
                    else torch.full((bs,), active_block, dtype=torch.int32, device=device)
                )

            tl_res = (
                fused_dflash_sparse_chain_accept(
                    topk_vals=topk_raw,
                    topk_ids=topk_ids,
                    full_lse=full_lse,
                    candidates=candidates,
                    candidate_ids=candidate_ids,
                    q_rows=q_rows,
                    temperatures=req_temps,
                    top_ks=sampling_info.top_ks,
                    top_ps=(
                        sampling_info.top_ps
                        if need_top_p and sampling_info.top_ps is not None
                        else torch.ones((bs,), dtype=torch.float32, device=device)
                    ),
                    min_ps=(
                        sampling_info.min_ps
                        if need_min_p and sampling_info.min_ps is not None
                        else torch.zeros((bs,), dtype=torch.float32, device=device)
                    ),
                    coins=coins,
                    coins_final=coins_final,
                    starts=starts_i32,
                    vlens=vlens_i32,
                    compact_mode=(compact_layout is not None),
                    need_top_p=need_top_p,
                    need_min_p=need_min_p,
                    logit_scale=logit_scale,
                    softcap=softcap,
                )
                if fused_dflash_sparse_chain_accept is not None
                else None
            )
            if tl_res is not None:
                return tl_res

        q_rows_f = q_rows.float()
        cand_ids_i64 = candidate_ids.to(torch.int64)
        req_arange = torch.arange(bs, device=device, dtype=torch.int64)
        slots = torch.arange(active_block, device=device, dtype=torch.int64).unsqueeze(0)

        if compact_layout is not None:
            vlens = compact_layout.verify_lens.to(
                device=device, dtype=torch.int64
            ).clamp(min=1, max=active_block)
            starts = compact_layout.extend_start_loc.to(
                device=device, dtype=torch.int64
            )
            slot_valid = slots < vlens.unsqueeze(1)
            row_map = torch.where(
                slot_valid,
                (starts.unsqueeze(1) + slots).clamp(max=max(t_real - 1, 0)),
                torch.zeros((), device=device, dtype=torch.int64),
            )
            row_req = torch.zeros((t_real,), device=device, dtype=torch.int64)
            valid_compact_rows = row_map[slot_valid]
            valid_req_ids = req_arange.unsqueeze(1).expand(bs, active_block)[slot_valid]
            row_req.scatter_(0, valid_compact_rows, valid_req_ids)
            max_verified_drafts = (vlens - 1).to(torch.int32)
        else:
            vlens = None
            slot_valid = None
            row_map = torch.arange(
                bs * active_block, device=device, dtype=torch.int64
            ).view(bs, active_block)
            row_req = req_arange.repeat_interleave(active_block)
            max_verified_drafts = torch.full(
                (bs,), active_gamma, device=device, dtype=torch.int32
            )

        row_temps = req_temps[row_req].clamp_min(1e-5)

        if use_path_a:
            topk_logits = topk_raw.float()
            if logit_scale is not None and float(logit_scale) != 1.0:
                topk_logits = topk_logits * float(logit_scale)
            if softcap is not None:
                cap_f = float(softcap)
                topk_logits = cap_f * torch.tanh(topk_logits / cap_f)
            topk_logits = topk_logits / row_temps.unsqueeze(1)

            req_top_ks = (
                sampling_info.top_ks.reshape(bs)
                .to(device=device, dtype=torch.int64)
                .clamp(min=1, max=k_ext)
            )
            if uniform_top_k_value is None or int(uniform_top_k_value) != k_ext:
                row_top_ks = req_top_ks[row_req]
                ranks = torch.arange(k_ext, device=device, dtype=torch.int64).unsqueeze(
                    0
                )
                topk_logits = topk_logits.masked_fill(
                    ranks >= row_top_ks.unsqueeze(1), float("-inf")
                )

            topk_probs = torch.softmax(topk_logits, dim=-1)
            if need_top_p:
                row_top_ps = sampling_info.top_ps.reshape(bs).to(
                    device=device, dtype=torch.float32
                )[row_req]
                topk_lse = torch.logsumexp(topk_logits, dim=-1)
                topk_mass = torch.exp(topk_lse - full_lse).clamp_min(1e-30)
                adjusted_top_ps = torch.clamp(row_top_ps / topk_mass, max=1.0)
                probs_sum = torch.cumsum(topk_probs, dim=-1)
                topk_probs = topk_probs.masked_fill(
                    (probs_sum - topk_probs) > adjusted_top_ps.unsqueeze(1), 0.0
                )
                topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp_min(
                    1e-30
                )

            if need_min_p:
                row_min_ps = sampling_info.min_ps.reshape(bs).to(
                    device=device, dtype=torch.float32
                )[row_req]
                topk_probs = min_p_renorm_prob(topk_probs, row_min_ps)

            p_ids = topk_ids[row_map]  # [bs, active_block, k_ext]
            p_vals = topk_probs[row_map]  # [bs, active_block, k_ext]
            draft_toks = cand_active[:, 1:active_block].to(torch.int64)
            p_tok = (
                p_vals[:, :active_gamma, :]
                * (p_ids[:, :active_gamma, :] == draft_toks.unsqueeze(-1))
            ).sum(dim=-1)
            q_tok = (
                q_rows_f * (cand_ids_i64 == draft_toks.unsqueeze(-1))
            ).sum(dim=-1)
            accepted_step = (q_tok > 0.0) & (q_tok <= 1.0) & (coins * q_tok < p_tok)
            if slot_valid is not None:
                accepted_step = accepted_step & slot_valid[:, 1:active_block]
            num_correct_drafts = (
                torch.cumprod(accepted_step.to(torch.int32), dim=-1)
                .sum(dim=-1)
                .to(torch.int32)
            )

            if compact_layout is None and cutoff_verify_lens is not None:
                max_corr = (
                    cutoff_verify_lens.to(device=device, dtype=torch.int32) - 1
                ).clamp(min=0, max=active_gamma)
                cap_trim_lens = (num_correct_drafts - max_corr).clamp(min=0)
                num_correct_drafts = torch.minimum(num_correct_drafts, max_corr)
            else:
                cap_trim_lens = torch.zeros_like(num_correct_drafts)

            cur_slot = num_correct_drafts.to(torch.int64)
            b_ids = p_ids[req_arange, cur_slot]  # [bs, k_ext]
            b_p = p_vals[req_arange, cur_slot]  # [bs, k_ext]
            safe_q_slot = cur_slot.clamp(max=max(active_gamma - 1, 0))
            b_q_ids = cand_ids_i64[req_arange, safe_q_slot]  # [bs, K_sel]
            b_q_vals = q_rows_f[req_arange, safe_q_slot]  # [bs, K_sel]
            match = b_ids.unsqueeze(-1) == b_q_ids.unsqueeze(-2)
            q_on_sup = (match * b_q_vals.unsqueeze(-2)).sum(dim=-1)
            q_on_sup = torch.where(
                (q_on_sup >= 0.0) & (q_on_sup <= 1.0), q_on_sup, 0.0
            )
            is_rejected = (cap_trim_lens == 0) & (
                num_correct_drafts < max_verified_drafts
            )
            res_p = torch.where(
                is_rejected.unsqueeze(-1), (b_p - q_on_sup).clamp_min(0.0), b_p
            )
            norm_sum = res_p.sum(dim=-1, keepdim=True)
            res_p = torch.where(norm_sum > 0.0, res_p, b_p)
            norm_sum = res_p.sum(dim=-1, keepdim=True).clamp_min(1e-30)

            cdf = torch.cumsum(res_p, dim=-1)
            target_u = coins_final.unsqueeze(-1) * norm_sum
            ge = cdf > target_u
            has_ge = ge.any(dim=-1)
            first_ge = torch.argmax(ge.to(torch.int32), dim=-1)
            k_pos = torch.arange(k_ext, device=device, dtype=torch.int64).unsqueeze(0)
            last_pos = torch.where(
                res_p > 0.0, k_pos, torch.zeros_like(k_pos)
            ).amax(dim=-1)
            chosen_k = torch.where(has_ge, first_ge.to(torch.int64), last_pos)
            bonus_tokens = b_ids[req_arange, chosen_k].to(torch.int64)
            if compact_layout is None and cutoff_verify_lens is not None:
                trimmed_tok = cand_active[
                    req_arange, (cur_slot + 1).clamp(max=active_block - 1)
                ].to(torch.int64)
                bonus_tokens = torch.where(cap_trim_lens > 0, trimmed_tok, bonus_tokens)
            return num_correct_drafts, bonus_tokens, cap_trim_lens

        # Path B: full-vocab (top_k == -1 or max_top_k > 128) on compact rows only,
        # never allocating [bs * gamma, vocab] draft_probs.
        fp_logits = None
        if softcap is not None and fused_scale_softcap_to_fp32 is not None:
            fp_logits = fused_scale_softcap_to_fp32(
                raw_real, valid_vocab, logit_scale, float(softcap)
            )
        if fp_logits is None:
            fp_logits = raw_real[:, :valid_vocab].float()
            if logit_scale is not None and float(logit_scale) != 1.0:
                fp_logits = fp_logits * float(logit_scale)
            if softcap is not None:
                cap_f = float(softcap)
                fp_logits = cap_f * torch.tanh(fp_logits / cap_f)

        compact_probs = torch.softmax(fp_logits / row_temps.unsqueeze(1), dim=-1)
        del fp_logits
        if need_top_p:
            row_top_ps = sampling_info.top_ps.reshape(bs).to(
                device=device, dtype=torch.float32
            )[row_req]
            compact_probs = _dflash_top_p_renorm_prob(compact_probs, row_top_ps)
        if need_top_k:
            row_top_ks = (
                sampling_info.top_ks.reshape(bs)
                .to(device=device, dtype=torch.int64)[row_req]
                .clamp(min=1, max=valid_vocab)
            )
            compact_probs = _dflash_top_k_renorm_prob(compact_probs, row_top_ks)
        if need_min_p:
            row_min_ps = sampling_info.min_ps.reshape(bs).to(
                device=device, dtype=torch.float32
            )[row_req]
            compact_probs = min_p_renorm_prob(compact_probs, row_min_ps)

        draft_toks = cand_active[:, 1:active_block].to(torch.int64)
        draft_rows = row_map[:, :active_gamma]
        p_tok = compact_probs[draft_rows, draft_toks.clamp(min=0, max=valid_vocab - 1)]
        q_tok = (q_rows_f * (cand_ids_i64 == draft_toks.unsqueeze(-1))).sum(dim=-1)
        accepted_step = (q_tok > 0.0) & (q_tok <= 1.0) & (coins * q_tok < p_tok)
        if slot_valid is not None:
            accepted_step = accepted_step & slot_valid[:, 1:active_block]
        num_correct_drafts = (
            torch.cumprod(accepted_step.to(torch.int32), dim=-1)
            .sum(dim=-1)
            .to(torch.int32)
        )
        if compact_layout is None and cutoff_verify_lens is not None:
            max_corr = (
                cutoff_verify_lens.to(device=device, dtype=torch.int32) - 1
            ).clamp(min=0, max=active_gamma)
            cap_trim_lens = (num_correct_drafts - max_corr).clamp(min=0)
            num_correct_drafts = torch.minimum(num_correct_drafts, max_corr)
        else:
            cap_trim_lens = torch.zeros_like(num_correct_drafts)

        cur_slot = num_correct_drafts.to(torch.int64)
        final_rows = row_map[req_arange, cur_slot]
        final_p = compact_probs[final_rows].clone()  # [bs, valid_vocab]
        del compact_probs
        orig_final_p = final_p.clone()
        is_rejected = (cap_trim_lens == 0) & (num_correct_drafts < max_verified_drafts)
        safe_q_slot = cur_slot.clamp(max=max(active_gamma - 1, 0))
        b_q_ids = cand_ids_i64[req_arange, safe_q_slot].clamp(
            min=0, max=valid_vocab - 1
        )
        b_q_vals = q_rows_f[req_arange, safe_q_slot]
        b_q_vals = torch.where(
            is_rejected.unsqueeze(-1) & (b_q_vals >= 0.0) & (b_q_vals <= 1.0),
            b_q_vals,
            0.0,
        )
        final_p.scatter_add_(-1, b_q_ids, -b_q_vals)
        final_p.clamp_min_(0.0)
        norm_sum = final_p.sum(dim=-1, keepdim=True)
        final_p = torch.where(norm_sum > 0.0, final_p, orig_final_p)
        norm_sum = final_p.sum(dim=-1, keepdim=True).clamp_min(1e-30)

        cdf = torch.cumsum(final_p, dim=-1)
        target_u = coins_final.unsqueeze(-1) * norm_sum
        ge = cdf > target_u
        has_ge = ge.any(dim=-1)
        first_ge = torch.argmax(ge.to(torch.int32), dim=-1).to(torch.int64)
        fallback_tok = torch.argmax(final_p, dim=-1).to(torch.int64)
        bonus_tokens = torch.where(has_ge, first_ge, fallback_tok)
        if compact_layout is None and cutoff_verify_lens is not None:
            trimmed_tok = cand_active[
                req_arange, (cur_slot + 1).clamp(max=active_block - 1)
            ].to(torch.int64)
            bonus_tokens = torch.where(cap_trim_lens > 0, trimmed_tok, bonus_tokens)
        return num_correct_drafts, bonus_tokens, cap_trim_lens

    def _greedy_sample_from_quantized_head(
        self,
        *,
        hidden_states: torch.Tensor,
        lm_head,
        chunk_size: int,
    ) -> torch.Tensor:
        """Greedy argmax over a sampling LM head that has no dense ``weight``.

        A GGUF head stores packed ``qweight`` plus a type tag, so the dense path's
        ``weight[:num_org]`` slicing has nothing to slice. Logits come from the
        layer's own kernel instead -- the same call ``LogitsProcessor._get_logits``
        makes for GGUF models. Padding rows are excluded so argmax cannot return
        an id outside the real vocabulary.
        """
        tp_size = int(get_parallel().tp_group.world_size)
        if tp_size != 1:
            raise RuntimeError(
                "DFLASH with a quantized sampling lm_head is only supported at "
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
        """Greedy argmax over the sampling LM head in a TP-safe way.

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

    @in_draft_model_scope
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
    ) -> None:
        """Materialize target context features into the draft KV cache at explicit slots.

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
                if (
                    _is_npu
                    and (swa_cache_loc is None or not self._draft_writes_window_kv())
                    and hasattr(self.draft_model, "write_target_hidden_kv_npu_fused")
                    and self.draft_model.write_target_hidden_kv_npu_fused(
                        ctx_hidden=ctx_hidden,
                        positions=positions,
                        cache_loc=cache_loc,
                        pool=self.draft_model_runner.token_to_kv_pool,
                        commit_lens=commit_lens,
                        block_size=int(cache_loc_2d.shape[1]),
                    )
                ):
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
                    if hasattr(attn, "write_context_kv"):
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

            if (
                _is_npu
                and (swa_cache_loc is None or not self._draft_writes_window_kv())
                and hasattr(self.draft_model, "write_target_hidden_kv_npu_fused")
                and self.draft_model.write_target_hidden_kv_npu_fused(
                    ctx_hidden=ctx_hidden,
                    positions=positions,
                    cache_loc=cache_loc,
                    pool=self.draft_model_runner.token_to_kv_pool,
                )
            ):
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

    def _draft_writes_window_kv(self) -> bool:
        """Whether a draft layer writes a window sub-pool, at write ids the
        attention backend bundles per batch rather than the request's token ids."""
        router = self.draft_model_runner.token_to_kv_pool.layer_router
        for layer_id in router.layer_ids():
            kv_layer = router.layer(layer_id)
            if not kv_layer.plain and not kv_layer.owner:
                return True
        return False

    @in_draft_model_scope
    def _init_aux_graph_runner(self) -> None:
        target_runner = self.target_worker.model_runner
        decode_bs = sorted(target_runner.decode_cuda_graph_capture_bs)
        if not decode_bs:
            return
        if self._draft_writes_window_kv():
            # The aux graphs hold no sliding-window write ids, and such drafts
            # append eagerly when serving; capturing would write a window layer
            # without its ids.
            logger.info(
                "DFLASH aux CUDA graphs skipped: the draft writes sliding-window KV"
            )
            return
        # A verify step holds at most the running limit of this rank; past the
        # largest decode bucket the target decode is eager and so is the append.
        running = int(target_runner.max_running_requests)
        buckets = [bs for bs in decode_bs if bs < running]
        buckets.append(next((bs for bs in decode_bs if bs >= running), decode_bs[-1]))
        projected = self.draft_model.fc_tp_columns is not None
        width = self.draft_model.target_hidden_width
        hidden_dtype = target_runner.dtype
        if projected:
            # Serving projects under inference mode; this only reads the width and
            # dtype of the projected hidden.
            with torch.inference_mode(), draft_tp_context(self.draft_parallel_layout):
                probe = self.draft_model.project_target_hidden(
                    torch.zeros(
                        (int(self.block_size), width),
                        dtype=hidden_dtype,
                        device=self.device,
                    )
                )
            width, hidden_dtype = int(probe.shape[-1]), probe.dtype

        def append(hidden, cache_loc, positions, cache_loc_2d, commit_lens, corrector):
            self._append_target_hidden_to_draft_kv_by_loc(
                target_hidden=hidden,
                cache_loc=cache_loc,
                positions=positions,
                cache_loc_2d=cache_loc_2d,
                commit_lens=commit_lens,
                projected=projected,
                corrector_locs=corrector,
            )

        compact_tokens: tuple[int, ...] = ()
        aux_capture_bs = buckets
        if (
            _is_npu
            and self._verify_planner is not None
            and self._verify_planner.is_compact_mode
        ):
            from sglang.srt.speculative.dspark_components.dspark_planner import (
                ragged_capture_num_tokens,
            )

            cap_toks = ragged_capture_num_tokens(model_runner=target_runner)
            if cap_toks:
                compact_tokens = tuple(cap_toks)
                # Under NPU compact verify, high-BS steps append via
                # compact_graphs rather than full-block graphs. Keep static
                # full-block aux graphs only up to max(static_verify_max_bs, 8)
                # to stay within Ascend STARS 2.0 per-device NPUGraph model slots.
                aux_static_max = max(npu_static_verify_max_bs(), 8)
                aux_capture_bs = [
                    bs for bs in buckets if bs <= aux_static_max
                ] or [buckets[0]]
        runner = DFlashAuxGraphRunner(
            append,
            capture_bs=aux_capture_bs,
            block_size=int(self.block_size),
            hidden_width=width,
            hidden_dtype=hidden_dtype,
            with_corrector=self.corrector is not None,
            device=self.device,
            batched_small_copy=self._batched_small_copy,
            capture_compact_tokens=compact_tokens,
        )
        runner.capture()
        self._aux_graph_runner = runner
        logger.info(
            "DFLASH aux CUDA graphs captured: bs %s, block %d, compact_tokens %s",
            runner.capture_bs,
            runner.block_size,
            runner.capture_compact_tokens,
        )

    @in_draft_model_scope
    def _append_target_hidden_decode_compact(
        self,
        *,
        target_hidden: torch.Tensor,
        cache_loc: torch.Tensor,
        positions: torch.Tensor,
        swa_cache_loc: Optional[torch.Tensor] = None,
    ) -> None:
        runner = self._aux_graph_runner
        if runner is None or swa_cache_loc is not None:
            self._append_target_hidden_to_draft_kv_by_loc(
                target_hidden=target_hidden,
                cache_loc=cache_loc,
                positions=positions,
                swa_cache_loc=swa_cache_loc,
            )
            return
        # Match _append_target_hidden_decode: project TP-split fc on the main
        # stream before checking compact graph shape or replaying on aux stream.
        projected = self.draft_model.fc_tp_columns is not None
        if projected:
            with torch.inference_mode(), draft_tp_context(self.draft_parallel_layout):
                target_hidden = self.draft_model.project_target_hidden(target_hidden)
        if not runner.can_run_compact_graph(target_hidden):
            self._append_target_hidden_to_draft_kv_by_loc(
                target_hidden=target_hidden,
                cache_loc=cache_loc,
                positions=positions,
                projected=projected,
                swa_cache_loc=swa_cache_loc,
            )
            return
        graph = runner.load_compact_batch(
            target_hidden=target_hidden,
            cache_loc=cache_loc,
            positions=positions,
        )
        if self._aux_overlap:
            self._replay_aux_overlapped(graph)
        else:
            graph.replay()

    @in_draft_model_scope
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
    ) -> None:
        runner = self._aux_graph_runner
        # The aux graphs hold no sliding-window locations: such drafts append eagerly.
        if runner is None or swa_cache_loc is not None:
            self._append_target_hidden_to_draft_kv_by_loc(
                target_hidden=target_hidden,
                cache_loc=cache_loc,
                positions=positions,
                cache_loc_2d=cache_loc_2d,
                commit_lens=commit_lens,
                swa_cache_loc=swa_cache_loc,
                corrector_locs=corrector_locs,
            )
            return
        # A TP-split fc all-reduces, so project on the main stream in program order;
        # the aux graph may replay on a side stream beside other collectives.
        projected = self.draft_model.fc_tp_columns is not None
        if projected:
            with torch.inference_mode(), draft_tp_context(self.draft_parallel_layout):
                target_hidden = self.draft_model.project_target_hidden(target_hidden)
        bs = int(cache_loc_2d.shape[0])
        if not runner.can_run_graph(bs, target_hidden):
            # Past the largest bucket the target decode is eager too.
            if bs <= runner.max_bs and not self._logged_aux_graph_mismatch:
                logger.warning(
                    "DFLASH aux graph: target hidden %s %s does not match the "
                    "captured width %d, %s; appending eagerly. Logged once per worker.",
                    tuple(target_hidden.shape),
                    target_hidden.dtype,
                    runner.hidden_width,
                    runner.hidden_dtype,
                )
                self._logged_aux_graph_mismatch = True
            self._append_target_hidden_to_draft_kv_by_loc(
                target_hidden=target_hidden,
                cache_loc=cache_loc,
                positions=positions,
                cache_loc_2d=cache_loc_2d,
                commit_lens=commit_lens,
                projected=projected,
                corrector_locs=corrector_locs,
            )
            return
        graph = runner.load_batch(
            target_hidden=target_hidden,
            cache_loc=cache_loc,
            positions=positions,
            commit_lens=commit_lens,
            corrector_locs=corrector_locs,
        )
        if self._aux_overlap:
            self._replay_aux_overlapped(graph)
        else:
            graph.replay()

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

    @in_draft_model_scope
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
            if hasattr(attn, "write_context_kv"):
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
            num_requests = commit_lens.shape[0]
            attn_backend.update_mamba_state_after_mtp_verify(
                last_correct_step_indices=last_correct_step_indices,
                mamba_track_indices=batch.mamba_track_indices,
                mamba_steps_to_track=mamba_steps_to_track,
                model=model_runner.model,
                req_pool_indices=batch.req_pool_indices[:num_requests],
                # Views of the verify's metadata: no forward has run since.
                state_slots=attn_backend.forward_state_slots(
                    num_requests, batch.mamba_track_indices
                ),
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
        self._num_correct_drafts_buf = torch.empty(
            (new_cap,), dtype=torch.int32, device=device
        )
        self._accept_lens_bufs = [
            torch.empty((new_cap,), dtype=torch.int32, device=device) for _ in range(2)
        ]
        # int64 keeps the downstream .to(torch.int64) a no-op.
        self._bonus_tokens_bufs = [
            torch.empty((new_cap,), dtype=torch.int64, device=device) for _ in range(2)
        ]
        self._accept_tokens_bufs = [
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
        assert self._num_correct_drafts_buf is not None
        slot = self._accept_bonus_buffer_slot
        self._accept_bonus_buffer_slot = (slot + 1) % 2
        return (
            self._num_correct_drafts_buf[:bs],
            self._accept_lens_bufs[slot][:bs],
            self._bonus_tokens_bufs[slot][:bs],
            self._accept_tokens_bufs[slot][:bs],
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
        sparse_support: Optional[SparseSupport] = None,
        npu_sparse_raw_logits: Optional[torch.Tensor] = None,
        npu_sparse_layout: Optional[RaggedVerifyLayout] = None,
    ) -> BlockAccept:
        """With cutoff_verify_lens, request i accepts at most
        cutoff_verify_lens[i] - 1 drafts and takes its bonus from the last row
        it verified; cap_trim_lens counts the accepted drafts the cutoff cut."""
        accept_tokens = None
        new_seq_lens = None
        cap_trim_lens = None
        if npu_sparse_raw_logits is not None and self._selector_sample is not None:
            selector_candidate_ids, selector_q_rows = self._selector_sample
            num_correct_drafts, bonus_tokens, cap_trim_lens = (
                self._npu_compact_selector_sampling_accept(
                    candidates=candidates,
                    raw_logits=npu_sparse_raw_logits,
                    target_lp=self._target_logits_processor,
                    candidate_ids=selector_candidate_ids,
                    q_rows=selector_q_rows,
                    sampling_info=sampling_info,
                    draft_input=draft_input,
                    compact_layout=npu_sparse_layout,
                    cutoff_verify_lens=cutoff_verify_lens,
                )
            )
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, num_correct_drafts)
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, bonus_tokens)
            if cutoff_verify_lens is not None:
                self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, cap_trim_lens)
        elif sparse_support is not None:
            assert cutoff_verify_lens is None
            selector_candidate_ids, selector_q_rows = self._selector_sample
            num_correct_drafts, bonus_tokens = self._sparse_verify.accept(
                candidates=candidates,
                support=sparse_support,
                candidate_ids=selector_candidate_ids,
                q_rows=selector_q_rows,
                sampling_info=sampling_info,
                max_top_k=draft_input.max_top_k,
            )
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, num_correct_drafts)
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, bonus_tokens)
            # The dense selector accept reports zero cutoff trims, so block_accept_lens
            # still counts this step.
            cap_trim_lens = torch.zeros_like(num_correct_drafts)
        # Otherwise a resolved argmax (vocab-sharded verify) means the accept is greedy.
        elif target_predict is None and self._selector_sample is not None:
            selector_candidate_ids, selector_q_rows = self._selector_sample
            num_correct_drafts, bonus_tokens, cap_trim_lens = (
                self._selector_sampling_accept(
                    candidates=candidates,
                    next_token_logits=next_token_logits,
                    candidate_ids=selector_candidate_ids,
                    q_rows=selector_q_rows,
                    sampling_info=sampling_info,
                    draft_input=draft_input,
                    cutoff_verify_lens=cutoff_verify_lens,
                )
            )
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, num_correct_drafts)
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, bonus_tokens)
            if cutoff_verify_lens is not None:
                self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, cap_trim_lens)
        elif target_predict is None and (
            not sampling_info.facts.all_greedy and is_dflash_sampling_verify_available()
        ):
            # Ragged modes require a selector draft (_init_verify_planner); this
            # kernel cannot stop at a planned verify length.
            assert cutoff_verify_lens is None
            num_correct_drafts, bonus_tokens = (
                compute_dflash_sampling_correct_drafts_and_bonus(
                    candidates=candidates,
                    next_token_logits=next_token_logits,
                    sampling_info=sampling_info,
                    max_top_k=draft_input.max_top_k,
                    uniform_top_k_value=draft_input.uniform_top_k_value,
                )
            )
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_SAMPLE, num_correct_drafts)
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_SAMPLE, bonus_tokens)
        else:
            if target_predict is None:
                target_predict = torch.argmax(next_token_logits, dim=-1)
            target_predict = target_predict.view(bs, int(self.block_size))
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_GREEDY, target_predict)
            if cutoff_verify_lens is not None:
                num_correct_drafts, bonus_tokens, cap_trim_lens = AcceptGreedy.execute(
                    candidates=candidates,
                    target_logits=None,
                    target_predict=target_predict,
                    verify_num_draft_tokens=int(self.block_size),
                    cutoff_verify_lens=cutoff_verify_lens,
                )
            elif self._use_triton_accept_bonus:
                try:
                    (
                        num_correct_drafts,
                        accept_lens,
                        bonus_tokens,
                        accept_tokens,
                        new_seq_lens,
                    ) = self._next_accept_bonus_buffers(bs)
                    _compute_dflash_accept_bonus_triton_unchecked(
                        candidates=candidates,
                        target_top1=target_predict,
                        num_correct_drafts_out=num_correct_drafts,
                        num_accept_tokens_out=accept_lens,
                        bonus_tokens_out=bonus_tokens,
                        out_tokens=accept_tokens,
                        prefix_lens=prefix_lens,
                        new_seq_lens_out=new_seq_lens,
                    )
                except Exception as e:
                    self._use_triton_accept_bonus = False
                    logger.warning(
                        "DFLASH Triton accept/bonus failed; falling back to eager path: %s",
                        e,
                    )
                    num_correct_drafts, bonus_tokens = (
                        compute_dflash_correct_drafts_and_bonus(
                            candidates=candidates,
                            target_predict=target_predict,
                        )
                    )
                    # The buffers may be unwritten; the eager commit below rebuilds.
                    accept_tokens = new_seq_lens = None
            else:
                num_correct_drafts, bonus_tokens = (
                    compute_dflash_correct_drafts_and_bonus(
                        candidates=candidates,
                        target_predict=target_predict,
                    )
                )
        if accept_tokens is None:
            if self._use_triton_accept_bonus:
                _, accept_lens, _, accept_tokens, new_seq_lens = (
                    self._next_accept_bonus_buffers(bs)
                )
                dflash_commit_block(
                    candidates=candidates,
                    num_correct_drafts=num_correct_drafts,
                    bonus_tokens=bonus_tokens,
                    prefix_lens=prefix_lens,
                    out_tokens=accept_tokens,
                    num_accept_tokens_out=accept_lens,
                    new_seq_lens_out=new_seq_lens,
                )
            else:
                accept_tokens, accept_lens = block_accept_tokens(
                    candidates, num_correct_drafts, bonus_tokens
                )
        if SIMULATE_ACC_LEN > 0:
            # new_seq_lens, if a Triton kernel wrote it, holds the real
            # accept; it comes back rewritten from the forced lengths, or None.
            new_seq_lens = apply_dflash_simulated_acceptance(
                candidates=candidates,
                target_predict=target_predict,
                num_correct_drafts=num_correct_drafts,
                accept_lens=accept_lens,
                bonus_tokens=bonus_tokens,
                accept_tokens=accept_tokens,
                simulate_acc_len=SIMULATE_ACC_LEN,
                simulate_acc_method=SIMULATE_ACC_METHOD,
                simulate_acc_token_mode=SIMULATE_ACC_TOKEN_MODE,
                next_token_logits=next_token_logits,
                generator=self._simulated_acc_len_rng,
                prefix_lens=prefix_lens,
                new_seq_lens=new_seq_lens,
            )
            cap_trim_lens = None
        if new_seq_lens is None:
            new_seq_lens = prefix_lens + accept_lens.to(prefix_lens.dtype)

        return BlockAccept(
            num_correct_drafts=num_correct_drafts,
            bonus_tokens=bonus_tokens,
            accept_lens=accept_lens,
            tokens=accept_tokens,
            cap_trim_lens=cap_trim_lens,
            new_seq_lens=new_seq_lens,
        )

    def _validate_phase1_sampling_support(self, batch: ScheduleBatch) -> None:
        sampling_info = batch.sampling_info
        if sampling_info.facts.all_greedy:
            return

        if self.selector is not None:
            if self._selector_sampling_enabled:
                return
            # Non-greedy requests in ragged modes (compact / cap-accept) are
            # rejected at request admission via validate_dflash_request so one
            # request never terminates the scheduler; warn only if a caller
            # bypasses request admission directly.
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
            target_hidden, extra_hidden = self._split_target_hidden(
                logits_output.hidden_states
            )
            self._append_target_hidden_to_draft_kv_by_loc(
                target_hidden=target_hidden,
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
            self._after_target_prefill(
                batch,
                extra_hidden,
                next_token_ids,
                logits_output.mm_input_embeds,
                iteration_ids,
            )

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

        if (
            self._megakernel_dflash_runtime is not None
            and not batch.sampling_info.facts.watermark
        ):
            # The bound runtime runs the whole round, or returns None for the stock one.
            result = self._megakernel_dflash_runtime.decode_round(
                batch, on_publish=on_publish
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
        lm_head = self._sampling_lm_head
        if lm_head is None or not (
            hasattr(lm_head, "weight")
            or callable(getattr(getattr(lm_head, "quant_method", None), "apply", None))
        ):
            raise RuntimeError(
                "DFLASH requires the selected sampling head to expose either "
                "`weight` or a `quant_method` that can produce logits."
            )

        block_size = int(self.block_size)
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
        ring_block_locs = None
        if self._use_triton_prepare_block:
            try:
                ring_kwargs = {}
                if self.draft_kv_ring is not None:
                    ring_block_locs = torch.empty(
                        bs * block_size, dtype=torch.int64, device=device
                    )
                    ring_kwargs = self.draft_kv_ring.prepare_block_kwargs(
                        ring_block_locs
                    )
                _prepare_dflash_draft_block_unchecked(
                    bonus_tokens=draft_input.bonus_tokens.view(-1),
                    prefix_lens=prefix_lens.view(-1),
                    req_pool_indices=batch.req_pool_indices.view(-1),
                    req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                    block_ids_out=block_ids,
                    positions_out=positions_2d,
                    cache_loc_out=verify_out_cache_loc_2d,
                    mask_token_id=int(self._mask_token_id),
                    **ring_kwargs,
                )
            except Exception as e:
                ring_block_locs = None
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
        self._fill_draft_block(batch, block_ids)

        draft_block_size = self._resolve_adaptive_draft_block_size(
            batch=batch, bs=bs, block_size=block_size
        )
        if draft_block_size < block_size:
            draft_block_ids = block_ids[:, :draft_block_size].contiguous()
            draft_positions = (
                positions_2d[:, :draft_block_size].contiguous().reshape(-1)
            )
            # `draft_plan.bind(..., cols=slice(0, draft_block_size))` sets the
            # sliced `out_cache_loc` below; avoid slicing twice here.
            draft_out_cache_loc = None
            if draft_block_size not in self._draft_block_spec_infos:
                self._draft_block_spec_infos[draft_block_size] = (
                    make_draft_block_spec_info(
                        draft_token_num=draft_block_size, device=device
                    )
                )
            draft_spec_info = self._draft_block_spec_infos[draft_block_size]
        else:
            draft_block_ids = block_ids
            draft_positions = positions_2d.reshape(-1)
            draft_out_cache_loc = verify_out_cache_loc_2d.reshape(-1)
            draft_spec_info = self._draft_block_spec_info

        if self._full_embed_gpu is not None:
            # A borrowed embedding may use target-wide collectives, while
            # other DP replicas are idle or looking up different token IDs.
            noise_embedding = torch.nn.functional.embedding(
                draft_block_ids, self._full_embed_gpu
            )
        else:
            noise_embedding = embed_module(draft_block_ids)
        if self._noise_embed_scale != 1.0:
            noise_embedding = noise_embedding * self._noise_embed_scale
        input_embeds = self._condition_draft_embeds(
            noise_embedding.view(-1, noise_embedding.shape[-1])
        )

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
            if _is_npu:
                # Ascend FIA consumes seq_lens_cpu as the exact visible KV
                # length (compact committed prefix + active draft block), not a
                # monotonic planning envelope.
                seq_lens_cpu.copy_(
                    (draft_prefix_lens + draft_block_size).to(
                        dtype=seq_lens_cpu.dtype, device="cpu"
                    )
                )
            else:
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
                # Host bound = committed prefix + one draft block.
                seq_lens_cpu.copy_(batch.seq_lens_cpu)
                seq_lens_cpu.add_(draft_block_size)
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
            input_ids=draft_block_ids.flatten(),
            req_pool_indices=batch.req_pool_indices,
            seq_lens=draft_seq_lens,
            out_cache_loc=draft_out_cache_loc,
            seq_lens_sum=draft_seq_lens_sum,
            seq_lens_cpu=seq_lens_cpu,
            positions=draft_positions,
            input_embeds=input_embeds,
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            spec_info=draft_spec_info,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            num_token_non_padded=(
                torch.full((), bs * draft_block_size, dtype=torch.int32, device=device)
                if enable_num_token_non_padded()
                else None
            ),
            global_num_token_non_padded_cpu=bs * draft_block_size,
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
                read_extent=draft_block_size,
            )
            if self.use_compact_draft_cache
            else iteration_ids
        )
        draft_plan.bind(
            forward_batch,
            draft_translator,
            cols=slice(0, draft_block_size) if draft_block_size < block_size else None,
        )
        if self.draft_kv_ring is not None:
            if ring_block_locs is None:
                ring_block_locs = self.draft_kv_ring.block_locs(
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
        if self._draft_sampler is not None:
            # Consumed by the in-graph sample; must run before the replay.
            self._draft_sampler.prepare_step(bs=bs, sampling_info=batch.sampling_info)

        self._join_aux()
        narrow_draft_override = draft_block_size < block_size
        saved_draft_block_size = getattr(self.draft_model, "block_size", None)
        draft_attn_backend = getattr(self.draft_model_runner, "attn_backend", None)
        saved_draft_attn_tokens = (
            getattr(draft_attn_backend, "speculative_num_draft_tokens", None)
            if draft_attn_backend is not None
            else None
        )
        if narrow_draft_override:
            if hasattr(self.draft_model, "set_block_size"):
                self.draft_model.set_block_size(draft_block_size)
            if saved_draft_attn_tokens is not None:
                draft_attn_backend.speculative_num_draft_tokens = draft_block_size
        try:
            with (
                torch.inference_mode(),
                draft_tp_context(self.draft_parallel_layout),
            ):
                draft_out = self.draft_model_runner.forward(forward_batch)
        finally:
            if narrow_draft_override:
                if saved_draft_block_size is not None and hasattr(
                    self.draft_model, "set_block_size"
                ):
                    self.draft_model.set_block_size(saved_draft_block_size)
                if saved_draft_attn_tokens is not None:
                    draft_attn_backend.speculative_num_draft_tokens = (
                        saved_draft_attn_tokens
                    )
        draft_logits_output = draft_out.logits_output

        if (
            self.corrector is not None
            and self._draft_sampler is not None
            and draft_out.can_run_graph
        ):
            draft_next = self._draft_sampler.out[: bs * (block_size - 1)].view(
                bs, block_size - 1
            )
            if (
                self._corrector_sampling_enabled
                and not batch.sampling_info.facts.all_greedy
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
                            bs=bs,
                            sampling_info=batch.sampling_info,
                            req_pool_indices=batch.req_pool_indices,
                        ),
                    )
                )
            if (
                corrector_q_rows is not None
                and not batch.sampling_info.facts.all_greedy
            ):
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
                : bs * (draft_block_size - 1)
            ].view(bs, draft_block_size - 1)
            if self._acceptance_estimator is not None:
                self._draft_feature = self._draft_sampler.feature_out[:bs]
                self._draft_confidence = self._draft_sampler.confidence_out[:bs]
            if (
                self.selector is not None
                and not batch.sampling_info.facts.all_greedy
                and self._selector_sampling_enabled
            ):
                self._selector_sample = (
                    self._draft_sampler.candidate_out[:bs, : draft_block_size - 1],
                    self._draft_sampler.q_out[:bs, : draft_block_size - 1],
                )
            elif (
                self.lilicorr is not None
                and self._lilicorr_sampling_enabled
                and not batch.sampling_info.facts.all_greedy
            ):
                self._selector_sample = (
                    self._draft_sampler.candidate_out[:bs],
                    self._draft_sampler.q_out[:bs],
                )
        elif self.selector is not None:
            selector_kwargs = (
                {"draft_block_size": draft_block_size}
                if draft_block_size < block_size
                else {}
            )
            with draft_tp_context(self.draft_parallel_layout):
                draft_next = self._propose_selector_block(
                    draft_logits_output=draft_logits_output,
                    bs=bs,
                    lm_head=lm_head,
                    anchor_token_ids=block_ids[:, 0],
                    sampling_info=batch.sampling_info,
                    **selector_kwargs,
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
            if lilicorr_q_rows is not None and not batch.sampling_info.facts.all_greedy:
                self._selector_sample = (lilicorr_candidate_ids, lilicorr_q_rows)
        else:
            draft_hidden = draft_logits_output.hidden_states
            if draft_hidden is None:
                raise RuntimeError("DFLASH draft model returned no hidden states.")
            draft_hidden = draft_hidden.view(bs, draft_block_size, -1)
            with draft_tp_context(self.draft_parallel_layout):
                draft_next = self._greedy_sample_from_vocab_parallel_head(
                    hidden_states=draft_hidden[:, 1:, :].reshape(
                        -1, draft_hidden.shape[-1]
                    ),
                    lm_head=lm_head,
                ).view(bs, draft_block_size - 1)

        draft_tokens = self._draft_block_tokens_buf[:bs]
        if draft_block_size < block_size:
            draft_tokens[:, 0].copy_(block_ids[:, 0])
            draft_tokens[:, 1:draft_block_size].copy_(draft_next)
            draft_tokens[:, draft_block_size:].fill_(int(self._mask_token_id))
        elif not (
            bs == 1
            and self._batched_small_copy
            and try_small_copy(
                [draft_tokens[:, 0], draft_tokens[:, 1:]], [block_ids[:, 0], draft_next]
            )
        ):
            draft_tokens[:, 0].copy_(block_ids[:, 0])
            draft_tokens[:, 1:].copy_(draft_next)

        verify = self.target_worker.model_runner.sampling_pipeline.bind_verify(
            batch, VerifyRows.block(draft_tokens, positions=positions_2d)
        )
        # Must stay ahead of the target verify launch below.
        host_tree = (
            HostVerifyTree.from_block(draft_tokens) if verify.needs_host_tree else None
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

        seq_lens_pre_verify = (
            batch.seq_lens.clone() if self._need_mamba_verify_commit else None
        )
        if (
            self._verify_planner is not None
            and self._verify_planner.is_compact_mode
            and not self._verify_planner.has_forced_budget
            and self._static_verify_max_bs > 0
            and bs <= self._static_verify_max_bs
            and draft_block_size == block_size
        ):
            confidence, verify_token_budget, layout = (
                self._draft_confidence,
                None,
                None,
            )
        else:
            confidence, verify_token_budget, layout = self._plan_verify(
                batch=batch,
                draft_input=draft_input,
                prefix_lens=prefix_lens,
                max_verify_len=draft_block_size,
            )
        run_compact = self._verify_planner is not None and (
            self._verify_planner.should_run_compact(layout=layout)
        )
        compact_logits_unscattered = False
        compact_hidden_unscattered = False
        npu_compact_sparse = self._can_use_npu_compact_sparse_verify(
            verify=verify, draft_input=draft_input
        )
        if run_compact:
            skip_logits_scatter = (
                _is_npu
                and self._target_logits_processor is not None
                and (self._can_skip_verify_logits(verify) or npu_compact_sparse)
                and not layout.is_full_block(block_size)
            )
            skip_hidden_scatter = (
                _is_npu
                and not layout.is_full_block(block_size)
                and self.corrector is None
                and self.lilicorr is None
                and ring_block_locs is None
            )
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
                skip_logits_scatter=skip_logits_scatter,
                skip_hidden_scatter=skip_hidden_scatter,
            )
            compact_logits_unscattered = skip_logits_scatter
            compact_hidden_unscattered = skip_hidden_scatter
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
        target_lp = self._target_logits_processor
        # Deferred vocab shard: the accept reads its argmax only, or its top-k
        # support (sparse verify), or the gather finishes.
        argmax_on_shard = False
        sparse_on_shard = False
        npu_sparse_on_shard = False
        logits_layout = logits_output.next_token_logits_layout
        if (
            target_lp is not None
            and logits_layout is not None
            and logits_layout.kind == "vocab"
        ):
            argmax_on_shard = self._can_skip_verify_logits(verify)
            npu_sparse_on_shard = (
                not argmax_on_shard
                and npu_compact_sparse
                and logits_output.next_token_logits is not None
                and logits_output.next_token_logits.dtype == torch.bfloat16
                and (
                    target_lp.logit_scale is None
                    or float(target_lp.logit_scale) > 0.0
                )
            )
            # A staged selector sample implies a sampled (not all-greedy) batch.
            sparse_on_shard = (
                not argmax_on_shard
                and not npu_sparse_on_shard
                and self._sparse_verify is not None
                and layout is None
                and self._selector_sample is not None
                and self._sparse_verify.eligible(
                    verify=verify,
                    max_top_k=draft_input.max_top_k,
                    shard_width=logits_output.next_token_logits.shape[1],
                )
            )
            if not (argmax_on_shard or sparse_on_shard or npu_sparse_on_shard):
                if compact_logits_unscattered:
                    from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
                        ScatterCompactToStrided,
                    )

                    logits_output.next_token_logits = ScatterCompactToStrided.execute(
                        compact=logits_output.next_token_logits,
                        layout=layout,
                        fill_value=-1e9,
                        point_mass_fill=True,
                        verify_num_draft_tokens=block_size,
                    )
                    compact_logits_unscattered = False
                target_lp.materialize_deferred_logits(logits_output)
        elif compact_logits_unscattered:
            from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
                ScatterCompactToStrided,
            )

            logits_output.next_token_logits = ScatterCompactToStrided.execute(
                compact=logits_output.next_token_logits,
                layout=layout,
                fill_value=-1e9,
                point_mass_fill=True,
                verify_num_draft_tokens=block_size,
            )
            compact_logits_unscattered = False

        logits, info = verify.adjust(
            logits_output,
            host_tree=host_tree,
            barrier=self.target_worker.sampling_barrier,
        )
        target_predict = None
        sparse_support = None
        if argmax_on_shard:
            target_predict = target_lp.deferred_argmax(logits)
            if compact_logits_unscattered:
                rw_pred = getattr(self._verify_executor, "last_ragged_window", None)
                if rw_pred is not None and rw_pred.window_index is not None:
                    sink = bs * block_size
                    out_pred = target_predict.new_zeros((sink + 1,))
                    idx = torch.where(
                        rw_pred.window_index >= 0, rw_pred.window_index, sink
                    )
                    out_pred.scatter_(0, idx, target_predict)
                    target_predict = out_pred[:sink]
                else:
                    from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
                        ScatterCompactToStrided,
                    )

                    target_predict = ScatterCompactToStrided.torch(
                        compact=target_predict.unsqueeze(1),
                        layout=layout,
                        fill_value=0,
                        verify_num_draft_tokens=block_size,
                    ).squeeze(1)
        elif sparse_on_shard:
            # Eligible batches edit no logits, so `logits` is the model's shard.
            sparse_support = self._sparse_verify.support(
                tp_group=get_parallel().tp_group,
                logits_shard=logits,
                max_top_k=draft_input.max_top_k,
            )
            if SIMULATE_ACC_LEN > 0 and SIMULATE_ACC_TOKEN_MODE == "real-draft-token":
                target_predict = target_lp.deferred_argmax(logits).view(
                    bs, int(self.block_size)
                )
        accept = self._accept_block(
            candidates=draft_tokens,
            next_token_logits=(
                None
                if argmax_on_shard or sparse_on_shard or npu_sparse_on_shard
                else logits
            ),
            sampling_info=info,
            draft_input=draft_input,
            prefix_lens=prefix_lens,
            bs=bs,
            target_predict=target_predict,
            cutoff_verify_lens=None if layout is None else layout.verify_lens,
            sparse_support=sparse_support,
            npu_sparse_raw_logits=logits if npu_sparse_on_shard else None,
            npu_sparse_layout=(
                layout if (npu_sparse_on_shard and compact_logits_unscattered) else None
            ),
        )
        accept = verify.commit(accept, logits_output=logits_output)
        if argmax_on_shard or sparse_on_shard or npu_sparse_on_shard:
            # Nothing after the accept reads the shard (`_can_skip_verify_logits`,
            # `DFlashSparseVerify.eligible`, `_can_use_npu_compact_sparse_verify`).
            logits_output.replace_next_token_logits(None)
        if self._acceptance_estimator is not None and SIMULATE_ACC_LEN <= 0:
            self._observe_acceptance(
                accept=accept, layout=layout if run_compact else None
            )
        if batch.hisparse_coordinator is not None:
            batch.hisparse_coordinator.commit_spec_accept_tokens(
                batch=batch,
                accept_indices=dflash_chain_accept_indices(
                    num_accept_tokens=accept.accept_lens, block_size=block_size
                ),
            )

        sampling_mask_capture = SpeculativeSamplingMaskCapture.from_logits(
            info,
            next_token_logits=logits,
            draft_input=draft_input,
            draft_token_num=int(self.block_size),
            bs=bs,
        )
        if sampling_mask_capture is not None:
            logits_output.sampling_mask_output = sampling_mask_capture.build_output(
                accept_tokens=accept.tokens,
                accept_lens=accept.accept_lens,
            )

        if self._need_mamba_verify_commit:
            assert seq_lens_pre_verify is not None
            self._update_target_mamba_state_after_verify(
                batch=batch,
                seq_lens_pre_verify=seq_lens_pre_verify,
                seq_lens_post_verify=accept.new_seq_lens,
                commit_lens=accept.accept_lens,
            )

        if on_publish is not None:
            if confidence is not None:
                on_publish(accept.new_seq_lens, confidence=confidence)
            else:
                on_publish(accept.new_seq_lens)
        if self._info_dumper.enabled:
            self._observe_decode_step(
                batch=batch,
                layout=layout,
                confidence=confidence,
                verify_token_budget=verify_token_budget,
                prefix_lens=prefix_lens,
                draft_tokens=draft_tokens,
                num_correct_drafts=accept.num_correct_drafts,
                cap_trim_lens=accept.cap_trim_lens,
                bonus_tokens=accept.bonus_tokens,
                accept_lens=accept.accept_lens,
            )

        # --- 3) Materialize committed verify-input tokens into draft KV cache.
        hidden, extra_hidden = self._split_target_hidden(logits_output.hidden_states)
        if hidden is None:
            raise RuntimeError(
                "DFLASH verify requires target hidden states, but got None."
            )

        # Consume in this step: every decode graph size shares one aux output,
        # which the next target forward overwrites (resolve_aux_hidden_states_width).
        cache_loc = (
            ring_block_locs
            if ring_block_locs is not None
            else self._draft_write_ids(iteration_ids)
        )
        swa_write_loc = (
            None
            if ring_block_locs is not None
            else self._draft_write_ids(iteration_ids, IdSpaceKind.SLIDING_WINDOW)
        )
        rw = (
            getattr(self._verify_executor, "last_ragged_window", None)
            if compact_hidden_unscattered
            else None
        )
        if rw is not None and rw.window_index is not None:
            win_idx = rw.window_index
            valid = win_idx >= 0
            safe_idx = win_idx.clamp(min=0)
            req_idx = safe_idx // block_size
            within = safe_idx % block_size
            committed = valid & (within < accept.accept_lens[req_idx])
            compact_cache_loc = torch.where(
                committed, cache_loc[safe_idx], cache_loc.new_zeros(())
            )
            compact_swa_loc = (
                None
                if swa_write_loc is None
                else torch.where(
                    committed, swa_write_loc[safe_idx], swa_write_loc.new_zeros(())
                )
            )
            self._append_target_hidden_decode_compact(
                target_hidden=hidden,
                cache_loc=compact_cache_loc,
                positions=rw.positions,
                swa_cache_loc=compact_swa_loc,
            )
        else:
            hidden = hidden.view(bs, int(self.block_size), -1)
            self._append_target_hidden_decode(
                target_hidden=hidden.reshape(-1, hidden.shape[-1]),
                cache_loc=cache_loc,
                cache_loc_2d=cache_loc.view(verify_out_cache_loc_2d.shape),
                positions=positions,
                commit_lens=accept.accept_lens,
                corrector_locs=(
                    self.corrector_context.verify_locs(
                        batch.req_pool_indices,
                        positions.view(bs, block_size),
                        accept.accept_lens,
                    )
                    if self.corrector is not None
                    else None
                ),
                swa_cache_loc=swa_write_loc,
            )

        # Avoid copying large hidden-state buffers to CPU in overlap scheduling.
        logits_output.hidden_states = None
        self._after_target_verify(
            batch,
            extra_hidden,
            accept.tokens,
            accept.accept_lens,
            accept.new_seq_lens,
            iteration_ids,
        )

        next_draft_input = self._make_next_draft_input_decode(
            bonus_tokens=accept.bonus_tokens,
            new_seq_lens=accept.new_seq_lens,
        )

        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=accept.tokens.reshape(-1),
            accept_lens=accept.accept_lens,
            can_run_cuda_graph=can_run_cuda_graph,
            next_draft_input=next_draft_input,
            side_stream_done=self._aux_done if self._aux_pending else None,
            speculative_num_draft_tokens=int(self.block_size),
            # The non-overlap (sync) scheduler path advances batch.seq_lens
            # from the result; overlap carries it via next_draft_input instead.
            new_seq_lens=accept.new_seq_lens,
            # Both truncations added back: the cutoff's cap_trim_lens, and the
            # first-row-only cut, which shortens accept_lens but not num_correct_drafts.
            block_accept_lens=(
                None
                if accept.cap_trim_lens is None
                else accept.num_correct_drafts + 1 + accept.cap_trim_lens
            ),
            cap_lens=None if layout is None else layout.verify_lens.to(torch.int32),
            routed_experts_output=routed_experts_output,
            indexer_topk_output=indexer_topk_output,
            kv_weight_version_record=kv_weight_version_record,
        )

    def _split_target_hidden(self, hidden):
        return hidden, None

    def _fill_draft_block(self, batch: ScheduleBatch, block_ids: torch.Tensor) -> None:
        pass

    def _condition_draft_embeds(self, input_embeds: torch.Tensor) -> torch.Tensor:
        return input_embeds

    def _after_target_prefill(
        self, batch, extra_hidden, next_token_ids, mm_input_embeds, iteration_ids
    ) -> None:
        pass

    def _after_target_verify(
        self, batch, extra_hidden, out_tokens, commit_lens, new_seq_lens, iteration_ids
    ) -> None:
        pass

    def _note_non_decode_step(self) -> None:
        self._info_dumper.note_non_decode_step()
        if self._verify_planner is not None:
            self._verify_planner.note_non_decode_step()

    def _observe_acceptance(
        self, *, accept: BlockAccept, layout: Optional[RaggedVerifyLayout]
    ) -> None:
        gamma = int(self.block_size) - 1
        num_correct_drafts = accept.num_correct_drafts
        num_graded_drafts = (
            torch.full_like(num_correct_drafts, gamma)
            if layout is None
            else torch.clamp(layout.verify_lens - 1, max=gamma)
        )
        self._acceptance_estimator.observe(
            features=self._draft_feature,
            num_correct_drafts=(
                num_correct_drafts
                if accept.cap_trim_lens is None
                else num_correct_drafts + accept.cap_trim_lens
            ),
            num_graded_drafts=num_graded_drafts,
        )

    def _resolve_adaptive_draft_block_size(
        self,
        *,
        batch: ScheduleBatch,
        bs: int,
        block_size: int,
    ) -> int:
        """Return narrowed draft width only when a matching folded draft graph exists."""
        if (
            not self._adaptive_draft_width
            or SIMULATE_ACC_LEN > 0
            or self._draft_sampler is None
            or self.draft_kv_ring is not None
        ):
            return block_size
        draft_runner = self.draft_model_runner.decode_cuda_graph_runner
        if (
            draft_runner is None
            or not getattr(draft_runner, "_adaptive_draft_width", False)
            or getattr(draft_runner, "require_mlp_tp_gather", False)
            or (
                getattr(draft_runner, "require_mlp_sync", False)
                and not batch.can_run_decode_cuda_graph
            )
            or bs > draft_runner.max_bs
        ):
            return block_size
        if draft_runner.disable_padding:
            if bs not in draft_runner.capture_bs:
                return block_size
            padded_bs = bs
        else:
            padded_bs = draft_runner._pad_to_bucket(bs, draft_runner.capture_bs)
        return draft_runner._req_width_for_bs(padded_bs)

    def _plan_verify(
        self,
        *,
        batch: ScheduleBatch,
        draft_input: DFlashDraftInputV2,
        prefix_lens: torch.Tensor,
        max_verify_len: Optional[int] = None,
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
            max_verify_len=max_verify_len,
            survival_cpu=draft_input.verify_survival_cpu,
        )
        return confidence, verify_token_budget, layout

    def _run_compact_verify(
        self,
        *,
        batch: ScheduleBatch,
        layout: RaggedVerifyLayout,
        draft_tokens: torch.Tensor,
        verify_window: VerifyWindow,
        skip_logits_scatter: bool = False,
        skip_hidden_scatter: bool = False,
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
            skip_logits_scatter=skip_logits_scatter,
            skip_hidden_scatter=skip_hidden_scatter,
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
        num_correct_drafts: torch.Tensor,
        cap_trim_lens: Optional[torch.Tensor],
        bonus_tokens: torch.Tensor,
        accept_lens: torch.Tensor,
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
                bonus_tokens=bonus_tokens,
                num_correct_drafts=num_correct_drafts,
                cap_trim_lens=(
                    torch.zeros_like(accept_lens)
                    if cap_trim_lens is None
                    else cap_trim_lens
                ),
                accept_lens=accept_lens,
                rids=[req.rid for req in batch.reqs],
            )
        )
