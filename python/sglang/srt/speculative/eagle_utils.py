from __future__ import annotations

import logging
import math
import os
from contextlib import contextmanager
from functools import partial
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch

from sglang.kernels.ops.sampling import softmax as sampling_softmax
from sglang.kernels.ops.sampling.renorm import top_k_renorm_prob, top_p_renorm_prob
from sglang.kernels.ops.speculative import multi_cta_verify_sampling
from sglang.kernels.ops.speculative.row_argmax import (
    SPEC_ROW_ARGMAX,
    SPEC_ROW_ARGMAX_VERIFY,
    spec_row_argmax,
)
from sglang.kernels.ops.speculative.spec_tree import (
    TreeMaskMode,
    build_tree_kernel_efficient_func,
    verify_tree_greedy_func,
)
from sglang.kernels.ops.speculative.verify_sampling import (
    chain_speculative_sampling_triton,
    tree_speculative_sampling_target_only,
)
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4.dsv4_common_hooks import (
    maybe_build_dsv4_verify_bundle,
)
from sglang.srt.mem_cache.allocation import alloc_for_spec_decode
from sglang.srt.mem_cache.allocation_sizing import (
    get_alloc_reserve_per_decode,
    page_aligned_decode_alloc_lens,
)
from sglang.srt.runtime_context import get_exec, get_spec
from sglang.srt.speculative.sharded_verify import (
    VocabShard,
    gather_full_logits,
    sharded_target_tokens,
)
from sglang.srt.utils import (
    is_cpu,
    is_cuda,
    is_hip,
    is_xpu,
)
from sglang.srt.utils import host_trace
from sglang.srt.utils.async_probe import maybe_detect_oob

if TYPE_CHECKING:
    from sglang.srt.constrained.base_grammar_backend import GrammarMask
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.sampling.watermarking.core import WatermarkState
    from sglang.srt.speculative.eagle_info import EagleVerifyInput

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_xpu = is_xpu()
_is_cpu = is_cpu()
_COMPACT_VERIFY_SAMPLING = envs.SGLANG_Q35MF_EDGE_SPARSE_VERIFY_SAMPLING.get()
_PACKED_VERIFY_BCAST = envs.SGLANG_Q35MF_EDGE_PACKED_VERIFY_BCAST.get()
_FUSED_ACCEPT = envs.SGLANG_Q35MF_FUSED_ACCEPT.get()
# SGLANG_Q38_MG_TAIL (MGRAPH1, default off): on the compact top-k branch of a topk-1 chain, one CuTe DSL launch does
# fast_sample's tail, VerifyTreeGreedy, the injected acceptance and the commit outputs (q38_pv_tail.py)
_MG_TAIL = os.environ.get("SGLANG_Q38_MG_TAIL") == "1"
# SGLANG_Q38_MG_TAIL_CHECK: also run the served ops on the same draws and log differences (Q38_MG_TAIL_CHECK)
_MG_TAIL_CHECK = os.environ.get("SGLANG_Q38_MG_TAIL_CHECK") == "1"
_MG_STATS = [0, 0, 0]  # engaged rounds, checked rounds, rounds with a difference
_SHARDED_VERIFY = envs.SGLANG_Q35MF_SHARDED_VERIFY.get()

logger = logging.getLogger(__name__)


def per_step_draft_out_cache_loc(
    out_cache_loc: torch.Tensor,
    batch_size: int,
    topk: int,
    num_steps: int,
) -> torch.Tensor:
    """Per-step slice of the multi-step EAGLE draft out_cache_loc buffer.

    Single source of truth for the layout shared by EagleWorkerV2.draft_forward
    (per-step write target) and DeepseekV4AttnBackend (per-step compression
    write target baked into metadata).
    """
    expected = batch_size * topk * num_steps
    assert out_cache_loc.shape[0] == expected, (
        f"out_cache_loc.shape[0]={out_cache_loc.shape[0]} != "
        f"batch_size * topk * num_steps = {batch_size}*{topk}*{num_steps}={expected}"
    )
    return (
        out_cache_loc.view(batch_size, topk, num_steps)
        .permute(2, 0, 1)
        .reshape(num_steps, -1)
    )


@contextmanager
def draft_step_writes(
    forward_batch, step: int, *, topk: int, num_steps: int, enabled: bool
):
    """Bind draft step ``step``'s slice of the batch's write ids, as
    `EagleWorkerV2.draft_forward` slices them, and its columns of the
    iteration's write window, while a per-step backend derives its write
    targets (the window ids included) from the batch. A no-op unless
    ``enabled`` (the step's backend writes a window sub-pool)."""
    loc, cols = forward_batch.out_cache_loc, forward_batch.iteration_cols
    if loc is None or not enabled:
        yield
        return
    if cols is None:
        # The draft's own window, each row laid out (topk, num_steps).
        step_cols = slice(step, None, num_steps)
    else:
        # A chain draft writes the leading columns of the verify window.
        assert topk == 1 and isinstance(cols, slice) and cols.step is None
        step_cols = slice(cols.start + step, cols.start + step + 1)
    # Contiguous: a step's ids are strided across the window, and metadata
    # kernels read their write ids by contiguous offsets.
    forward_batch.out_cache_loc = per_step_draft_out_cache_loc(
        loc, forward_batch.batch_size, topk, num_steps
    )[step].contiguous()
    forward_batch.iteration_cols = step_cols
    try:
        yield
    finally:
        forward_batch.out_cache_loc, forward_batch.iteration_cols = loc, cols


def _eagle_prefill_tail_tokens(
    batch: ScheduleBatch, next_token_ids: torch.Tensor
) -> torch.Tensor:
    """Per-seq tail token for EAGLE prefill rotation; uses next prompt token for
    non-final chunks (chunked-prefill chain consistency, see PR #26329)."""
    tail_tokens = next_token_ids.to(batch.input_ids.dtype)
    next_prompt_token = batch.chunked_req_next_prompt_token
    if next_prompt_token is not None:
        for i, r in enumerate(batch.reqs):
            if r is batch.chunked_req:
                tail_tokens = tail_tokens.clone()
                # Keep the scalar as a kernel argument. Assigning a Python scalar
                # through scalar indexing issues a pageable H2D copy and
                # synchronizes the current CUDA stream before draft extend.
                tail_tokens[i : i + 1].fill_(next_prompt_token)
                break
    return tail_tokens


def organize_draft_results(
    score_list: List[torch.Tensor],
    token_list: List[torch.Tensor],
    parents_list: List[torch.Tensor],
    num_draft_token: int,
):
    # b, n, topk; n = 1 + (num_steps-1) * topk
    score_list = torch.cat(score_list, dim=1).flatten(1)
    # b, (topk + (num_steps-1) * topk)
    ss_token_list = torch.cat(token_list, dim=1)
    top_scores = torch.topk(score_list, num_draft_token - 1, dim=-1)
    top_scores_index = top_scores.indices
    top_scores_index = torch.sort(top_scores_index).values
    maybe_detect_oob(
        top_scores_index,
        0,
        ss_token_list.shape[1],
        "organize_draft_results: top_scores_index OOB for gather on ss_token_list",
    )
    draft_tokens = torch.gather(ss_token_list, index=top_scores_index, dim=1)

    if len(parents_list) > 1:
        parent_list = torch.cat(parents_list[:-1], dim=1)
    else:
        batch_size = parents_list[0].shape[0]
        parent_list = torch.empty(
            batch_size, 0, dtype=torch.long, device=parents_list[0].device
        )

    return parent_list, top_scores_index, draft_tokens


def default_tree_mask_mode() -> TreeMaskMode:
    # The CPU verify attention kernel (intel_amx) consumes the qlen x qlen
    # QLEN_ONLY tree mask directly; FULL_MASK is for the GPU kernels.
    return TreeMaskMode.QLEN_ONLY if _is_cpu else TreeMaskMode.FULL_MASK


def build_tree_kernel_efficient(
    bonus_tokens: torch.Tensor,
    parent_list: List[torch.Tensor],
    top_scores_index: torch.Tensor,
    draft_tokens: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_lens_sum: int,
    topk: int,
    spec_steps: int,
    num_verify_tokens: int,
    tree_mask_mode: TreeMaskMode = TreeMaskMode.FULL_MASK,
    tree_mask_buf: Optional[torch.Tensor] = None,
    fill_prefix_mask: bool = True,
):
    draft_tokens = torch.cat((bonus_tokens.unsqueeze(1), draft_tokens), dim=1).flatten()

    # seq_lens_sum == sum(seq_lens); seq_lens: sequence length without draft tokens
    bs = seq_lens.numel()
    device = seq_lens.device
    # e.g. for bs=1, tree_mask: num_draft_token, seq_lens_sum + num_draft_token (flattened)
    # where each row indicates the attending pattern of each draft token
    # if use_partial_packed_tree_mask is True, tree_mask: num_draft_token (flattened, packed)
    if tree_mask_buf is not None:
        tree_mask = tree_mask_buf
        if tree_mask_mode == TreeMaskMode.QLEN_ONLY:
            tree_mask.fill_(True)
        elif tree_mask_mode == TreeMaskMode.QLEN_ONLY_BITPACKING:
            tree_mask.fill_(0)
        elif tree_mask_mode == TreeMaskMode.FULL_MASK:
            # Only the [0, seq_len) prefix columns depend on this fill; the
            # kernel below writes every tree cell itself. Skip the (up to
            # 100s of MB) per-step memset when nothing reads the mask.
            if fill_prefix_mask:
                tree_mask.fill_(True)
        else:
            raise NotImplementedError(f"Invalid tree mask: {tree_mask_mode=}")
    elif tree_mask_mode == TreeMaskMode.QLEN_ONLY:
        tree_mask = torch.full(
            (num_verify_tokens * bs * num_verify_tokens,),
            True,
            dtype=torch.bool,
            device=device,
        )
    elif tree_mask_mode == TreeMaskMode.QLEN_ONLY_BITPACKING:
        packed_dtypes = [torch.uint8, torch.uint16, torch.uint32]
        packed_dtype_idx = int(math.ceil(math.log2((num_verify_tokens + 7) // 8)))
        tree_mask = torch.zeros(
            (num_verify_tokens * bs,),
            dtype=packed_dtypes[packed_dtype_idx],
            device=device,
        )
    elif tree_mask_mode == TreeMaskMode.FULL_MASK:
        mask_shape = (
            seq_lens_sum * num_verify_tokens
            + num_verify_tokens * num_verify_tokens * bs,
        )
        # Same reasoning as the preallocated branch above.
        tree_mask = (
            torch.full(mask_shape, True, dtype=torch.bool, device=device)
            if fill_prefix_mask
            else torch.empty(mask_shape, dtype=torch.bool, device=device)
        )
    else:
        raise NotImplementedError(f"Invalid tree mask: {tree_mask_mode=}")

    # TODO: make them torch.empty and fuse them into `sgl_build_tree_kernel`
    retrieve_buf = torch.full(
        (3, bs, num_verify_tokens), -1, device=device, dtype=torch.long
    )
    retrieve_index, retrieve_next_token, retrieve_next_sibling = retrieve_buf
    # position: where each token belongs to
    # e.g. if depth of each draft token is [0, 1, 1, 2] and the prompt length is 7
    # then, positions = [7, 8, 8, 9]
    positions = torch.empty((bs * num_verify_tokens,), device=device, dtype=torch.long)

    build_tree_kernel_efficient_func(
        parent_list,
        top_scores_index,
        seq_lens,
        tree_mask,
        positions,
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        topk,
        spec_steps,
        num_verify_tokens,
        tree_mask_mode,
    )
    return (
        tree_mask,
        positions,
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        draft_tokens,
    )


def get_draft_input_from_target_hidden_dim(model_runner: ModelRunner) -> int:
    """Width of the target hidden states fed into the draft model.

    This is the single source of truth and is derived entirely from config: for
    EAGLE3 aux mode the draft consumes `num_aux` concatenated target layers
    (each `target_hidden_size` wide); every other arch consumes the per-layer
    `spec_hidden_size`.

    Do NOT read this off a draft projection's `in_features` (e.g. an `fc`
    layer): that width is arch-specific.

    Note: read entirely from the *draft* `model_runner`'s config. The non-aux
    branch assumes the draft's `spec_hidden_size` equals the target hidden width
    fed to the draft (true for standard EAGLE, where the draft mirrors the
    target hidden size); aux mode reads the explicit `target_hidden_size`.
    """
    model_config = model_runner.model_config
    hf_config = model_config.hf_config
    eagle_config = getattr(hf_config, "eagle_config", None) or {}
    get_eagle_config = (
        eagle_config.get
        if isinstance(eagle_config, dict)
        else lambda key, default=None: getattr(eagle_config, key, default)
    )
    use_aux = get_eagle_config("use_aux_hidden_state", True)
    spec_algorithm = model_runner.spec_algorithm

    if not (spec_algorithm is not None and spec_algorithm.is_eagle3() and use_aux):
        return model_config.spec_hidden_size

    target_hidden = getattr(hf_config, "target_hidden_size", None)
    if target_hidden is None:
        target_hidden = model_config.hidden_size
    num_aux = getattr(hf_config, "num_aux_hidden_states", None)
    if num_aux is None:
        layer_ids = get_eagle_config("eagle_aux_hidden_state_layer_ids", None)
        if layer_ids is None:
            layer_ids = getattr(hf_config, "eagle_aux_hidden_state_layer_ids", None)
        num_aux = len(layer_ids) if layer_ids else 3
    return target_hidden * num_aux


def get_draft_recurrent_hidden_state_spec_from_config(
    model_config, spec_algorithm
) -> tuple[Optional[int], Optional[torch.dtype]]:
    """Return hidden_states width/dtype carried between draft decode steps.

    Config-only so callers without a draft runner can reach it: prefill-side PP
    builds the draft on the last stage alone, but the PD metadata wire schema it
    feeds has to come out identical on every rank.
    """
    if spec_algorithm.is_standalone():
        return None, None
    return model_config.spec_hidden_size, model_config.dtype


def get_draft_recurrent_hidden_state_spec(
    model_runner: ModelRunner,
) -> tuple[Optional[int], Optional[torch.dtype]]:
    """Return hidden_states width/dtype carried between draft decode steps."""
    return get_draft_recurrent_hidden_state_spec_from_config(
        model_runner.model_config, model_runner.spec_algorithm
    )


_PREPARE_FOR_VERIFY_DEPS = None


def eagle_prepare_for_verify(
    verify_input: EagleVerifyInput,
    req_to_token_pool: ReqToTokenPool,
    batch: ScheduleBatch,
    target_worker: TpModelWorker,
):
    # Imports must stay lazy (import-cycle safety) but only need to resolve
    # once, not on every decode cycle of this hot path.
    global _PREPARE_FOR_VERIFY_DEPS
    if _PREPARE_FOR_VERIFY_DEPS is None:
        from sglang.kernels.ops.speculative.cache_locs import (
            assign_extend_cache_locs_uniform_func,
        )
        from sglang.srt.model_executor.forward_batch_info import (
            CaptureHiddenMode,
            ForwardBatch,
            ForwardMode,
        )
        from sglang.srt.speculative.spec_utils import prepare_mamba_track_for_verify

        _PREPARE_FOR_VERIFY_DEPS = (
            assign_extend_cache_locs_uniform_func,
            CaptureHiddenMode,
            ForwardBatch,
            ForwardMode,
            prepare_mamba_track_for_verify,
        )
    (
        assign_extend_cache_locs_uniform_func,
        CaptureHiddenMode,
        ForwardBatch,
        ForwardMode,
        prepare_mamba_track_for_verify,
    ) = _PREPARE_FOR_VERIFY_DEPS

    if not batch.forward_mode.is_idle():
        # Assign cache locations
        bs = len(batch.req_pool_indices)
        batch.input_ids = verify_input.draft_token
        maybe_detect_oob(
            batch.input_ids,
            0,
            batch.model_config.vocab_size,
            "v2 prepare_for_verify input_ids",
        )
        device = batch.device
        # Uniform variant: end offsets (= start + draft_token_num) are computed
        # inside the kernel, keeping the eager `seq_lens + N` add off the host
        # critical path (bs=1 MTP inter-phase seam).
        if verify_input.prepared_out_cache_loc is not None:
            batch.out_cache_loc = verify_input.prepared_out_cache_loc
        else:
            batch.out_cache_loc = assign_extend_cache_locs_uniform_func(
                req_pool_indices=batch.req_pool_indices,
                req_to_token=req_to_token_pool.req_to_token,
                start_offset=batch.seq_lens,
                batch_size=bs,
                draft_token_num=verify_input.draft_token_num,
                device=device,
            )
        if batch.hisparse_coordinator is not None:
            batch.hisparse_coordinator.prepare_spec_verify(batch)

        batch.out_cache_loc_dsv4 = maybe_build_dsv4_verify_bundle(
            batch, verify_input.draft_token_num
        )

        prepare_mamba_track_for_verify(batch)

        # TBO's split_spec_info reads these; no-verify-sync leaves both None.
        verify_input.seq_lens_cpu = batch.seq_lens_cpu
        verify_input.seq_lens_sum = (
            int(batch.seq_lens_cpu.sum()) if batch.seq_lens_cpu is not None else None
        )

    # Get a forward batch
    batch.forward_mode = (
        ForwardMode.IDLE if batch.forward_mode.is_idle() else ForwardMode.TARGET_VERIFY
    )
    capture_mode = (
        CaptureHiddenMode.NULL
        if target_worker.model_runner.spec_algorithm.is_standalone()
        else CaptureHiddenMode.FULL
    )
    verify_forward_batch = ForwardBatch.init_new(
        batch,
        target_worker.model_runner,
        capture_hidden_mode=capture_mode,
        return_hidden_states_before_norm=False,
        spec_mrope_positions=verify_input.prepared_mrope_positions,
        iteration_ids=verify_input.iteration_ids,
    )
    if host_trace.ENABLED:
        host_trace.mark(host_trace.VPB)

    # Run attention backend plan and cuda graph preparation
    can_run_cuda_graph = bool(
        target_worker.model_runner.decode_cuda_graph_runner
        and target_worker.model_runner.decode_cuda_graph_runner.can_run_graph(
            verify_forward_batch
        )
    )
    if can_run_cuda_graph:
        target_worker.model_runner.decode_cuda_graph_runner.load_batch(
            verify_forward_batch
        )
        verify_forward_batch.mark_forward_metadata_ready()
        if host_trace.ENABLED:
            host_trace.mark(host_trace.VPC)
    # Non-cuda-graph: defer init to forward_extend, which runs after
    # `_forward_raw -> prepare_mlp_sync_batch` pads the batch. Initing
    # here would use pre-pad shapes and trip DSv4 indexer shape match.

    return verify_forward_batch, can_run_cuda_graph


def _seeded_verify_coins(
    *,
    sampling_seed: torch.Tensor,
    seq_lens: torch.Tensor,
    draft_token_num: int,
    device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Derive deterministic verify-side coins from per-request sampling seeds.

    Mirrors the main seeded-sampling path: murmur_hash32(seed, seq_lens,
    column) mapped to [0, 1). Columns [0, draft_token_num) drive the
    per-draft rejection coins; column draft_token_num drives the final
    fallback-sampling coin.

    Draft proposal draws use a separate domain-separated seeded stream in
    ``fast_sample``. Keeping the streams separate preserves the independence
    required by rejection sampling.
    """
    from sglang.kernels.ops.sampling.murmur_hash import murmur_hash32

    cols = torch.arange(draft_token_num + 1, device=device, dtype=torch.int64)
    hashed = murmur_hash32(
        sampling_seed.to(torch.uint64), seq_lens.to(torch.uint64), cols
    )
    uniforms = hashed.to(torch.float64) / torch.iinfo(torch.uint32).max
    # The float32 cast rounds the top 129 uint32 hashes to exactly 1.0, but
    # the sampling kernels expect half-open [0, 1) coins: a 1.0 coin walks
    # past the last CDF bucket and can return a zero-probability token.
    # Clamp to the largest float32 below one; every other coin value is
    # untouched, so previously verified bitwise baselines stay intact.
    max_coin = 1.0 - 2**-24
    coins = (
        uniforms[:, :draft_token_num].to(torch.float32).clamp_(max=max_coin)
    ).contiguous()
    coins_for_final_sampling = (
        uniforms[:, draft_token_num].to(torch.float32).clamp_(max=max_coin)
    ).contiguous()
    return coins, coins_for_final_sampling


def _verify_coins(
    *,
    sampling_info: SamplingBatchInfo,
    seq_lens: torch.Tensor,
    draft_token_num: int,
    candidates: torch.Tensor,
    device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rejection and final-sampling coins for verify: deterministic seeded
    coins when sampling_seed is set (see _seeded_verify_coins), torch.rand
    otherwise.
    """
    if sampling_info.sampling_seed is not None:
        return _seeded_verify_coins(
            sampling_seed=sampling_info.sampling_seed,
            seq_lens=seq_lens,
            draft_token_num=draft_token_num,
            device=device,
        )
    # coins for rejection sampling
    coins = torch.rand_like(candidates, dtype=torch.float32, device=device)
    # coins for final sampling
    coins_for_final_sampling = torch.rand(
        (candidates.shape[0],), dtype=torch.float32, device=device
    )
    return coins, coins_for_final_sampling


def _verify_uses_greedy(
    *,
    is_all_greedy: bool,
    is_cpu: bool,
    is_hip: bool,
    is_xpu: bool,
    use_rejection_sampling: bool,
) -> bool:
    """Whether EAGLE verify must commit argmax instead of taking the sampling path.

    HIP has no CUDA/MUSA sampling-verify kernels, so it used to be listed here
    unconditionally. Rejection sampling routes it through the pure-Triton chain
    sampler instead, so only a HIP run without that still has to go greedy. Every
    other platform reduces to the original predicate.
    """
    return is_all_greedy or is_cpu or is_xpu or (is_hip and not use_rejection_sampling)


def _can_use_sparse_uno_tree_target_sampling(
    max_top_k: Optional[int],
    sampling_info: SamplingBatchInfo,
) -> bool:
    if max_top_k is None:
        return False

    from sglang.srt.layers.logits_processor import _HEAD_SHARD
    from sglang.srt.speculative.uno_utils import _SPARSE_TOP_K_LIMIT

    return bool(
        _is_cuda
        and max_top_k <= _SPARSE_TOP_K_LIMIT
        # SGLANG_Q38_HEAD_SHARD's top-K logits have no dense branch: seeded rows draw
        # on the support from the seeded verify coins
        and (sampling_info.sampling_seed is None or _HEAD_SHARD)
        and not sampling_info.need_min_p_sampling
        and not get_spec().speculative_use_rejection_sampling
    )


def compact_verify_max_top_k(batch: ScheduleBatch) -> Optional[int]:
    """The support for eagle_sample's compact top-k branch under
    SGLANG_Q35MF_EDGE_SPARSE_VERIFY_SAMPLING, or None for the dense branch: every
    request must sample with a finite top-k within the compact limit."""
    if not _COMPACT_VERIFY_SAMPLING or batch.forward_mode.is_idle():
        return None
    from sglang.srt.layers.logits_processor import _HEAD_SHARD
    from sglang.srt.speculative.uno_utils import _SPARSE_TOP_K_LIMIT

    top_ks = [req.sampling_params.top_k for req in batch.reqs]
    if not top_ks or any(k > _SPARSE_TOP_K_LIMIT for k in top_ks):
        return None
    # SGLANG_Q38_HEAD_SHARD: a top_k 1 row samples column 0 of the merged top-K, the
    # greedy argmax, so greedy rows share the compact branch with sampled rows
    if any(k <= 1 for k in top_ks):
        if not _HEAD_SHARD or all(k <= 1 for k in top_ks):
            return None
    return max(top_ks)


_BF16_WIDEN_BUF: list = []


def widen_bf16_verify_logits(batch: ScheduleBatch, logits_output, max_top_k: Optional[int]) -> None:
    """SGLANG_Q38_VERIFY_BF16_TOPK: the verify logits stay BF16 only for a batch on LOGIT_TOPK's compact
    branch with nothing else reading them; any other batch gets them widened to FP32 here (exact), in a
    persistent buffer so post-verify graph keys stay stable."""
    logits = logits_output.next_token_logits
    if logits is None or logits.dtype != torch.bfloat16 or batch.forward_mode.is_idle():
        return
    from sglang.srt.speculative.uno_utils import logit_topk_applies

    si = batch.sampling_info
    if (
        max_top_k is not None
        and not si.is_all_greedy
        and _can_use_sparse_uno_tree_target_sampling(max_top_k, si)
        and logit_topk_applies(logits, max_top_k)
        and si.acc_additive_penalties is None
        and si.acc_scaling_penalties is None
        and si.logit_bias is None
        and not si.has_watermark_candidates
        and not batch.has_grammar
        and not batch.return_logprob
        and not envs.SGLANG_SANITIZE_NAN_LOGITS.get()
    ):
        return
    from sglang.kernels.ops.activation.softcap import cast_to_float32_logits

    rows, vocab = logits.shape
    if not _BF16_WIDEN_BUF or _BF16_WIDEN_BUF[0].shape[0] < rows or _BF16_WIDEN_BUF[0].shape[1] != vocab:
        _BF16_WIDEN_BUF[:] = [torch.empty((max(rows, 256), vocab), dtype=torch.float32, device=logits.device)]
    logits_output.next_token_logits = cast_to_float32_logits(logits, _BF16_WIDEN_BUF[0][:rows])


def _target_argmax(
    logits: torch.Tensor,
    vocab_shard: Optional[VocabShard],
    topk_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if topk_ids is not None:
        # SGLANG_Q38_HEAD_SHARD: column 0 of the merged top-K is the argmax
        return topk_ids[:, 0].contiguous()
    if vocab_shard is None:
        if SPEC_ROW_ARGMAX or SPEC_ROW_ARGMAX_VERIFY:
            # SGLANG_SPEC_ROW_ARGMAX_VERIFY=0 keeps torch.argmax here and logs it once
            return spec_row_argmax(logits, "verify target", split=SPEC_ROW_ARGMAX_VERIFY)
        return torch.argmax(logits, dim=-1)
    from sglang.srt.runtime_context import get_parallel

    return sharded_target_tokens(logits, vocab_shard, get_parallel().tp_group)


def _sharded_sampling_applies(
    *,
    verify_input: EagleVerifyInput,
    batch: ScheduleBatch,
    grammar_mask: Optional[GrammarMask],
    watermark: bool,
) -> bool:
    """Whether the verify samples on the vocabulary shards (SGLANG_Q35MF_SHARDED_VERIFY):
    a CUDA topk-1 chain whose rows are all greedy or temperature-only, nothing that
    reads or edits the full logits, and standard acceptance."""
    info = batch.sampling_info
    spec = get_spec()
    return (
        _is_cuda
        and verify_input.tree_topk == 1
        and grammar_mask is None
        and not watermark
        and not batch.return_logprob
        and info.acc_additive_penalties is None
        and info.acc_scaling_penalties is None
        and info.logit_bias is None
        and info.sampling_seed is None
        and (
            info.is_all_greedy
            or not (
                info.need_top_k_sampling
                or info.need_top_p_sampling
                or info.need_min_p_sampling
            )
        )
        and not spec.speculative_use_rejection_sampling
        and spec.speculative_accept_threshold_single == 1.0
        and spec.speculative_accept_threshold_acc == 1.0
    )


def _race_sampling_on() -> bool:
    # GB300 TEP verify: sampled top_k <= 20 rows race on the vocabulary shards.
    from sglang.srt.layers.dp_attention import is_sm103_tep

    return is_sm103_tep()


def _race_sampling_applies(
    *,
    verify_input: EagleVerifyInput,
    batch: ScheduleBatch,
    grammar_mask: Optional[GrammarMask],
    watermark: bool,
) -> bool:
    """_sharded_sampling_applies without its sampling-mode clause (the race takes top_k <= 20 /
    top_p / temperature)."""
    info = batch.sampling_info
    spec = get_spec()
    return (
        _is_cuda
        and verify_input.tree_topk == 1
        and grammar_mask is None
        and not watermark
        and not batch.return_logprob
        and info.acc_additive_penalties is None
        and info.acc_scaling_penalties is None
        and info.logit_bias is None
        and info.sampling_seed is None
        and not info.need_min_p_sampling
        and not spec.speculative_use_rejection_sampling
        and spec.speculative_accept_threshold_single == 1.0
        and spec.speculative_accept_threshold_acc == 1.0
    )


def eagle_sample(
    verify_input: EagleVerifyInput,
    batch: ScheduleBatch,
    logits_output: LogitsProcessorOutput,
    grammar_mask: Optional[GrammarMask] = None,
    uno_target_max_top_k: Optional[int] = None,
    *,
    watermark_state: Optional[WatermarkState] = None,
    watermark_full_mask: bool = True,
    simulated_acc_len: Optional[torch.Tensor] = None,
    simulated_acc_len_rng: Optional[torch.Generator] = None,
    sparse_bonus_argmax: bool = False,
    samp1_pending: Optional[dict] = None,
):
    """
    samp1_pending (SAMP1, the post-verify graph body): a dict that, when SAMP1's K1 ran, gets the deferred
    chain_accept(finish) arguments instead of the launch (accept_lens returned as None) for K2.
    Verify and find accepted tokens based on logits output and batch
    (which contains spec decoding information). simulated_acc_len: the injected
    acceptance length already drawn on the host, as a device int64 [1], so a CUDA
    graph can replay the injection. simulated_acc_len_rng: the generator to draw
    it from here otherwise (the global CPU RNG when None). sparse_bonus_argmax: an
    injected acceptance's bonus is the target argmax on the compact top-k branch
    too, as on the dense one.
    """
    from sglang.srt.layers.dp_attention import (
        is_dp_attention_enabled,
    )
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.sampling.penaltylib.repetition_penalty import (
        apply_scaling_penalties,
    )
    from sglang.srt.speculative.spec_utils import (
        SIMULATE_ACC_LEN,
        SIMULATE_ACC_TOKEN_MODE,
        generate_simulated_accept_index,
        generate_simulated_accept_index_device,
    )
    from sglang.srt.utils.async_probe import maybe_detect_nan, sanitize_nan_logits

    device = batch.device
    if batch.forward_mode.is_idle():
        predict = torch.empty(0, dtype=torch.int32, device=device)
        num_correct_drafts = torch.empty(0, dtype=torch.int32, device=device)
        accept_index = torch.empty(0, dtype=torch.int32, device=device)
        return predict, num_correct_drafts, accept_index

    bs = len(batch.seq_lens)
    sampling_info = batch.sampling_info
    next_token_logits = logits_output.next_token_logits
    vocab_shard = (
        logits_output.next_token_logits_vocab_shard if _SHARDED_VERIFY else None
    )
    race_target = race_amax = s1_outs = None
    if (
        vocab_shard is not None
        and _race_sampling_on()
        and uno_target_max_top_k is not None
        and uno_target_max_top_k <= 20
        and not sampling_info.is_all_greedy
        and _can_use_sparse_uno_tree_target_sampling(uno_target_max_top_k, sampling_info)
        and _race_sampling_applies(
            verify_input=verify_input,
            batch=batch,
            grammar_mask=grammar_mask,
            watermark=watermark_state is not None
            and sampling_info.has_watermark_candidates,
        )
    ):
        from sglang.srt.speculative.sharded_topk_race import race_target_tokens

        from sglang.srt.speculative.sharded_topk_race import (
            race_target_tokens_s1,
            samp1_on,
        )

        if (
            samp1_on()
            and bs == 1
            and verify_input.draft_token_num == verify_input.max_tree_depth
            and _chain_accept_applies(
                verify_input=verify_input,
                logits=next_token_logits,
                simulated_acc_len=simulated_acc_len,
                simulate_acc_len=SIMULATE_ACC_LEN,
                simulate_acc_token_mode=SIMULATE_ACC_TOKEN_MODE,
                watermark=watermark_state is not None
                and sampling_info.has_watermark_candidates,
            )
        ):
            # SAMP1 K1: the race's poll + final + chain_accept(verify) in one launch
            s1_outs = _verify_outputs(
                rows=next_token_logits.shape[0],
                bs=bs,
                depth=verify_input.max_tree_depth,
                device=device,
                packed=_PACKED_VERIFY_BCAST,
                init=False,
            )
            race_target, s1_done = race_target_tokens_s1(
                next_token_logits,
                vocab_shard,
                sampling_info,
                verify_input.draft_token_num,
                get_parallel().tp_group,
                (
                    s1_outs[0],
                    s1_outs[1],
                    s1_outs[2],
                    verify_input.draft_token.reshape(bs, verify_input.draft_token_num),
                    verify_input.retrieve_index,
                    verify_input.retrieve_next_token,
                    verify_input.retrieve_next_sibling,
                ),
                amax=race_amax,
            )
            if not s1_done:
                s1_outs = None
        else:
            race_target = race_target_tokens(
                next_token_logits,
                vocab_shard,
                sampling_info,
                verify_input.draft_token_num,
                get_parallel().tp_group,
                amax=race_amax,
            )
        if race_target is None:
            race_amax = None
    if (
        vocab_shard is not None
        and race_target is None
        and not _sharded_sampling_applies(
            verify_input=verify_input,
            batch=batch,
            grammar_mask=grammar_mask,
            watermark=watermark_state is not None
            and sampling_info.has_watermark_candidates,
        )
    ):
        next_token_logits = gather_full_logits(
            next_token_logits, vocab_shard, get_parallel().tp_group
        )
        logits_output.next_token_logits = next_token_logits
        logits_output.next_token_logits_vocab_shard = vocab_shard = None

    topk_ids = logits_output.next_token_topk_ids
    if topk_ids is not None:
        assert (
            sampling_info.acc_additive_penalties is None
            and sampling_info.acc_scaling_penalties is None
            and sampling_info.logit_bias is None
            and grammar_mask is None
            and watermark_state is None
            and not batch.return_logprob
        ), "SGLANG_Q38_HEAD_SHARD keeps only the top-K of the verify logits"

    sanitize_nan_logits(next_token_logits, "verify: target model logits")

    # Apply penalty
    # This is a relaxed version of penalties for speculative decoding.
    if sampling_info.acc_additive_penalties is not None:
        next_token_logits.add_(
            torch.repeat_interleave(
                sampling_info.acc_additive_penalties,
                verify_input.draft_token_num,
                dim=0,
            )
        )
    if sampling_info.acc_scaling_penalties is not None:
        apply_scaling_penalties(
            next_token_logits,
            torch.repeat_interleave(
                sampling_info.acc_scaling_penalties, verify_input.draft_token_num, dim=0
            ),
        )
    if sampling_info.logit_bias is not None:
        next_token_logits.add_(
            torch.repeat_interleave(
                sampling_info.logit_bias, verify_input.draft_token_num, dim=0
            )
        )

    # Apply grammar mask if provided
    if grammar_mask is not None:
        grammar_mask.apply(next_token_logits)

    watermark_context_hashes = None
    watermark_selected = None
    if watermark_state is not None and sampling_info.has_watermark_candidates:
        if batch.return_logprob:
            # compute_spec_logprobs reads logits_output after verify.
            next_token_logits = next_token_logits.clone()
        if next_token_logits.is_cuda:
            watermark_context_hashes, watermark_selected = (
                watermark_state.force_speculative_from_tree(
                    logits=next_token_logits,
                    req_pool_indices=batch.req_pool_indices,
                    draft_tokens=verify_input.draft_token,
                    custom_mask=verify_input.custom_mask,
                    positions=verify_input.positions,
                    sampling_info=sampling_info,
                    draft_token_num=verify_input.draft_token_num,
                    full_mask=watermark_full_mask,
                )
            )
        else:
            contexts, context_lengths = watermark_state.speculative_contexts(
                req_pool_indices=batch.req_pool_indices,
                draft_tokens=verify_input.draft_token,
                custom_mask=verify_input.custom_mask,
                positions=verify_input.positions,
                draft_token_num=verify_input.draft_token_num,
                full_mask=watermark_full_mask,
                context_windows=watermark_state.context_windows(sampling_info),
            )
            watermark_context_hashes, watermark_selected = (
                watermark_state.force_speculative(
                    logits=next_token_logits,
                    req_pool_indices=batch.req_pool_indices,
                    contexts=contexts,
                    context_lengths=context_lengths,
                    sampling_info=sampling_info,
                    draft_token_num=verify_input.draft_token_num,
                )
            )

    candidates = verify_input.draft_token.reshape(bs, verify_input.draft_token_num)
    predict_shape = list(next_token_logits.shape)[:-1]
    use_rejection_sampling = get_spec().speculative_use_rejection_sampling
    greedy = _verify_uses_greedy(
        is_all_greedy=sampling_info.is_all_greedy,
        is_cpu=_is_cpu,
        is_hip=_is_hip,
        is_xpu=_is_xpu,
        use_rejection_sampling=use_rejection_sampling,
    )
    sparse = not greedy and _can_use_sparse_uno_tree_target_sampling(
        uno_target_max_top_k,
        sampling_info,
    )
    # SGLANG_Q35MF_FUSED_ACCEPT: chain_accept writes every verify output itself
    chain = _chain_accept_applies(
        verify_input=verify_input,
        logits=next_token_logits,
        simulated_acc_len=simulated_acc_len,
        simulate_acc_len=SIMULATE_ACC_LEN,
        simulate_acc_token_mode=SIMULATE_ACC_TOKEN_MODE,
        watermark=watermark_state is not None
        and sampling_info.has_watermark_candidates,
    )
    fused_verify = chain and (greedy or sparse or vocab_shard is not None)
    if (
        _MG_TAIL
        and s1_outs is None
        and sparse
        and not fused_verify
        and _mg_tail_applies(
            verify_input=verify_input,
            batch=batch,
            logits=next_token_logits,
            topk_ids=topk_ids,
            vocab_shard=vocab_shard,
            race_target=race_target,
            watermark=watermark_state is not None
            and sampling_info.has_watermark_candidates,
            sparse_bonus_argmax=sparse_bonus_argmax,
        )
    ):
        return _mg_tail(
            verify_input=verify_input,
            batch=batch,
            logits=next_token_logits,
            max_top_k=uno_target_max_top_k,
            simulated_acc_len=simulated_acc_len,
            simulated_acc_len_rng=simulated_acc_len_rng,
        )
    if s1_outs is not None:
        assert fused_verify and race_target is not None
        predict, accept_index, num_correct_drafts, verify_out = s1_outs
    else:
        predict, accept_index, num_correct_drafts, verify_out = _verify_outputs(
            rows=math.prod(predict_shape),
            bs=bs,
            depth=verify_input.max_tree_depth,
            device=device,
            packed=_PACKED_VERIFY_BCAST,
            init=not fused_verify,
        )

    if topk_ids is not None:
        assert greedy or sparse, (
            "SGLANG_Q38_HEAD_SHARD needs all-greedy or top-k (1 < k <= "
            "SGLANG_Q38_HEAD_SHARD_K) sampling for every request"
        )

    # Sample tokens
    target_predict = None
    accept_lens = None
    # SGLANG_Q38_LOGIT_TOPK: the compact support's ids in canonical order (column 0 = argmax)
    canonical_topk_ids = None
    if greedy:
        target_predict = _target_argmax(next_token_logits, vocab_shard, topk_ids)
        target_predict = target_predict.reshape(bs, verify_input.draft_token_num)
        if fused_verify:
            accept_lens, accept_index = _chain_accept(
                predict=predict,
                accept_index=accept_index,
                num_correct_drafts=num_correct_drafts,
                candidates=candidates,
                verify_input=verify_input,
                target_predict=target_predict,
                bonus_target=target_predict,
                simulated_acc_len=simulated_acc_len if SIMULATE_ACC_LEN > 0 else None,
                real_draft_tokens=SIMULATE_ACC_TOKEN_MODE == "real-draft-token",
                finish=True,
            )
        else:
            predict, accept_index, num_correct_drafts = verify_tree_greedy_func(
                predicts=predict,  # mutable
                accept_index=accept_index,  # mutable
                accept_token_num=num_correct_drafts,  # mutable
                candidates=candidates,
                retrieve_index=verify_input.retrieve_index,
                retrieve_next_token=verify_input.retrieve_next_token,
                retrieve_next_sibling=verify_input.retrieve_next_sibling,
                target_predict=target_predict,
                topk=verify_input.tree_topk,
            )

        if _is_hip:
            # On ROCm, the per-rank draft tokens can differ, so ranks accept a
            # different number of drafts, desynchronize the committed seq_lens, and
            # deadlock the next TP collective. Broadcast from rank 0 to ensure
            # consistency, the same way the sampling branch below does.
            tp_group = (
                get_parallel().attn_tp_group
                if is_dp_attention_enabled()
                else get_parallel().tp_group
            )
            if tp_group.world_size > 1:
                tp_group.broadcast(predict, src=0)
                tp_group.broadcast(accept_index, src=0)
                tp_group.broadcast(num_correct_drafts, src=0)
    elif race_target is not None:
        # Every rank drew the same targets (sharded top-k race): no broadcast.
        target_predict = race_target.reshape(bs, verify_input.draft_token_num)
        if fused_verify and s1_outs is None:
            _chain_accept(
                predict=predict,
                accept_index=accept_index,
                num_correct_drafts=num_correct_drafts,
                candidates=candidates,
                verify_input=verify_input,
                target_predict=target_predict,
                bonus_target=None,
                simulated_acc_len=None,
                real_draft_tokens=False,
                finish=False,
            )
        elif s1_outs is None or os.environ.get("SGLANG_SAMP2_VTG_RERUN") == "1":  # K1 already wrote them; RERUN=1: old path (A/B)
            predict, accept_index, num_correct_drafts = verify_tree_greedy_func(
                predicts=predict,
                accept_index=accept_index,
                accept_token_num=num_correct_drafts,
                candidates=candidates,
                retrieve_index=verify_input.retrieve_index,
                retrieve_next_token=verify_input.retrieve_next_token,
                retrieve_next_sibling=verify_input.retrieve_next_sibling,
                target_predict=target_predict,
                topk=verify_input.tree_topk,
            )
    elif vocab_shard is not None:
        # temperature-only rows: a Gumbel-max target sample per row, then the greedy
        # check against it (exact for a topk-1 chain, whose drafts are deterministic)
        target_predict = sharded_target_tokens(
            next_token_logits,
            vocab_shard,
            get_parallel().tp_group,
            temperatures=torch.repeat_interleave(
                sampling_info.temperatures.view(-1),
                verify_input.draft_token_num,
                dim=0,
            ),
        ).reshape(bs, verify_input.draft_token_num)
        if fused_verify:
            _chain_accept(
                predict=predict,
                accept_index=accept_index,
                num_correct_drafts=num_correct_drafts,
                candidates=candidates,
                verify_input=verify_input,
                target_predict=target_predict,
                bonus_target=None,
                simulated_acc_len=None,
                real_draft_tokens=False,
                finish=False,
            )
        else:
            predict, accept_index, num_correct_drafts = verify_tree_greedy_func(
                predicts=predict,
                accept_index=accept_index,
                accept_token_num=num_correct_drafts,
                candidates=candidates,
                retrieve_index=verify_input.retrieve_index,
                retrieve_next_token=verify_input.retrieve_next_token,
                retrieve_next_sibling=verify_input.retrieve_next_sibling,
                target_predict=target_predict,
                topk=verify_input.tree_topk,
            )
    elif sparse:
        from sglang.srt.speculative.uno_utils import (
            sample_uno_tree_target_tokens,
        )

        # seeded: node j's target takes the dense branch's rejection coin j
        coins = (
            None
            if sampling_info.sampling_seed is None
            else _seeded_verify_coins(
                sampling_seed=sampling_info.sampling_seed,
                seq_lens=batch.seq_lens,
                draft_token_num=verify_input.draft_token_num,
                device=device,
            )[0]
        )
        if topk_ids is not None:
            from sglang.srt.speculative.uno_utils import (
                sample_uno_tree_target_tokens_from_topk,
            )

            target_predict = sample_uno_tree_target_tokens_from_topk(
                topk_logits=next_token_logits,
                topk_ids=topk_ids,
                sampling_info=sampling_info,
                batch_size=bs,
                verify_width=verify_input.draft_token_num,
                coins=coins,
            )
        else:
            target_predict, canonical_topk_ids = sample_uno_tree_target_tokens(
                next_token_logits=next_token_logits,
                sampling_info=sampling_info,
                batch_size=bs,
                verify_width=verify_input.draft_token_num,
                max_top_k=uno_target_max_top_k,
                coins=coins,
                return_support_ids=True,
            )
        if fused_verify:
            _chain_accept(
                predict=predict,
                accept_index=accept_index,
                num_correct_drafts=num_correct_drafts,
                candidates=candidates,
                verify_input=verify_input,
                target_predict=target_predict,
                bonus_target=None,
                simulated_acc_len=None,
                real_draft_tokens=False,
                finish=False,
            )
        else:
            predict, accept_index, num_correct_drafts = verify_tree_greedy_func(
                predicts=predict,
                accept_index=accept_index,
                accept_token_num=num_correct_drafts,
                candidates=candidates,
                retrieve_index=verify_input.retrieve_index,
                retrieve_next_token=verify_input.retrieve_next_token,
                retrieve_next_sibling=verify_input.retrieve_next_sibling,
                target_predict=target_predict,
                topk=verify_input.tree_topk,
            )

        tp_group = (
            get_parallel().attn_tp_group
            if is_dp_attention_enabled()
            else get_parallel().tp_group
        )
        if tp_group.world_size > 1:
            if verify_out is not None:
                tp_group.broadcast(verify_out, src=0)
            else:
                tp_group.broadcast(predict, src=0)
                tp_group.broadcast(accept_index, src=0)
                tp_group.broadcast(num_correct_drafts, src=0)
    else:
        if use_rejection_sampling:
            sampling_fn = chain_speculative_sampling_triton
            if get_spec().speculative_use_block_verification:
                sampling_fn = partial(sampling_fn, block_verification=True)
        else:
            sampling_fn = tree_speculative_sampling_target_only

        expanded_temperature = torch.repeat_interleave(
            sampling_info.temperatures, verify_input.draft_token_num, dim=0
        )  # (bs * num_draft_tokens, 1)

        if not use_rejection_sampling and multi_cta_verify_sampling.applies(
            next_token_logits
        ):
            # Bitwise to sampling_softmax (the same division) and the stock tree sampler.
            target_probs = multi_cta_verify_sampling.softmax(
                next_token_logits / expanded_temperature
            )
            sampling_fn = (
                multi_cta_verify_sampling.tree_speculative_sampling_target_only
            )
        else:
            target_probs = sampling_softmax(
                next_token_logits, temperatures=expanded_temperature
            )  # (bs * num_draft_tokens, vocab_size)
        maybe_detect_nan(target_probs, "v2 verify: target_probs after softmax")
        if sampling_info.need_top_k_sampling:
            target_probs = top_k_renorm_prob(
                target_probs,
                torch.repeat_interleave(
                    sampling_info.top_ks, verify_input.draft_token_num, dim=0
                ),
            )  # (bs * num_draft_tokens, vocab_size)
            maybe_detect_nan(target_probs, "v2 verify: target_probs after top_k_renorm")
        if sampling_info.need_top_p_sampling:
            target_probs = top_p_renorm_prob(
                target_probs,
                torch.repeat_interleave(
                    sampling_info.top_ps, verify_input.draft_token_num, dim=0
                ),
            )
            maybe_detect_nan(target_probs, "v2 verify: target_probs after top_p_renorm")
        target_probs = target_probs.reshape(bs, verify_input.draft_token_num, -1)
        draft_probs = (
            verify_input.draft_probs
            if use_rejection_sampling
            else torch.zeros_like(target_probs)
        )
        # Defense-in-depth behind the spec_hook startup allowlist: validate
        # the actual kernel inputs before the Triton kernel.
        if use_rejection_sampling and (
            draft_probs is None or draft_probs.shape[-1] != target_probs.shape[-1]
        ):
            raise ValueError(
                "Rejection sampling requires a target-vocab draft proposal "
                "distribution; the current speculative algorithm/draft worker "
                "does not produce one (draft_probs missing or vocab-mismatched)."
            )

        coins, coins_for_final_sampling = _verify_coins(
            sampling_info=sampling_info,
            seq_lens=batch.seq_lens,
            draft_token_num=verify_input.draft_token_num,
            candidates=candidates,
            device=device,
        )
        sampling_fn(
            predicts=predict,  # mutable
            accept_index=accept_index,  # mutable
            accept_token_num=num_correct_drafts,  # mutable
            candidates=candidates,
            # kwarg LHS retained as `retrive_*` to match sgl_kernel op schema.
            retrive_index=verify_input.retrieve_index,
            retrive_next_token=verify_input.retrieve_next_token,
            retrive_next_sibling=verify_input.retrieve_next_sibling,
            uniform_samples=coins,
            uniform_samples_for_final_sampling=coins_for_final_sampling,
            target_probs=target_probs,
            draft_probs=draft_probs,
            threshold_single=get_spec().speculative_accept_threshold_single,
            threshold_acc=get_spec().speculative_accept_threshold_acc,
            deterministic=True,
        )
        del (
            expanded_temperature,
            target_probs,
            draft_probs,
            coins,
            coins_for_final_sampling,
        )

        # Sync sampling results across TP ranks: different GPUs may
        # produce slightly different target_probs due to floating-point
        # non-determinism in softmax/top_k/top_p, causing different
        # sampled tokens. Broadcast from rank 0 to ensure consistency.
        tp_group = (
            get_parallel().attn_tp_group
            if is_dp_attention_enabled()
            else get_parallel().tp_group
        )
        if tp_group.world_size > 1:
            if verify_out is not None:
                tp_group.broadcast(verify_out, src=0)
            else:
                tp_group.broadcast(predict, src=0)
                tp_group.broadcast(accept_index, src=0)
                tp_group.broadcast(num_correct_drafts, src=0)

    if SIMULATE_ACC_LEN > 0 and accept_lens is None:
        # Do simulation. The helper builds (and returns) a replacement
        # accept_index of width spec_steps + 1, so pass max_tree_depth - 1
        # to keep the simulated width identical to the real one.
        if SIMULATE_ACC_TOKEN_MODE not in ("fixed", "real-draft-token"):
            raise ValueError(
                "Invalid SGLANG_SIMULATE_ACC_TOKEN_MODE "
                f"{SIMULATE_ACC_TOKEN_MODE!r}; expected 'fixed' or "
                "'real-draft-token'."
            )

        if SIMULATE_ACC_TOKEN_MODE == "real-draft-token":
            if verify_input.tree_topk != 1:
                raise ValueError(
                    "SGLANG_SIMULATE_ACC_LEN with real draft tokens currently "
                    "requires speculative_eagle_topk=1."
                )

            # Use target argmax as the synthetic bonus for non-greedy requests.
            if target_predict is None or sparse_bonus_argmax or vocab_shard is not None:
                if race_amax is not None and topk_ids is None:
                    target_predict = race_amax.reshape(bs, verify_input.draft_token_num)
                else:
                    if topk_ids is None and vocab_shard is None:
                        bonus_ids = canonical_topk_ids
                    else:
                        bonus_ids = topk_ids
                    target_predict = _target_argmax(
                        next_token_logits, vocab_shard, bonus_ids
                    ).reshape(bs, verify_input.draft_token_num)
        if chain and s1_outs is not None and samp1_pending is not None:
            # SAMP1 K2 runs this finish with the commit outputs and the draft window
            samp1_pending.update(
                predict=predict,
                accept_index=accept_index,
                num_correct_drafts=num_correct_drafts,
                candidates=candidates,
                bonus_target=target_predict,
                simulated_acc_len=simulated_acc_len,
                real_draft_tokens=SIMULATE_ACC_TOKEN_MODE == "real-draft-token",
            )
            return predict, None, accept_index
        if chain:
            accept_lens, accept_index = _chain_accept(
                predict=predict,
                accept_index=accept_index,
                num_correct_drafts=num_correct_drafts,
                candidates=candidates,
                verify_input=verify_input,
                target_predict=None,
                bonus_target=target_predict,
                simulated_acc_len=simulated_acc_len,
                real_draft_tokens=SIMULATE_ACC_TOKEN_MODE == "real-draft-token",
                finish=True,
            )
        elif simulated_acc_len is not None:
            accept_index = generate_simulated_accept_index_device(
                accept_index=accept_index,
                predict=predict,  # mutable
                num_correct_drafts=num_correct_drafts,  # mutable
                candidates=candidates,
                target_predict=target_predict,
                bs=bs,
                spec_steps=verify_input.max_tree_depth - 1,
                simulate_acc_len=simulated_acc_len,
                simulate_acc_token_mode=SIMULATE_ACC_TOKEN_MODE,
            )
        else:
            accept_index = generate_simulated_accept_index(
                accept_index=accept_index,
                predict=predict,  # mutable
                num_correct_drafts=num_correct_drafts,  # mutable
                candidates=candidates,
                target_predict=target_predict,
                simulate_acc_len=SIMULATE_ACC_LEN,
                simulate_acc_token_mode=SIMULATE_ACC_TOKEN_MODE,
                bs=bs,
                spec_steps=verify_input.max_tree_depth - 1,
                generator=simulated_acc_len_rng,
            )

    # `num_correct_drafts` stays drafts-only inside this function; the returned
    # tensor includes the trailing/bonus token via out-of-place +1 so the
    # name no longer flips semantics mid-function (naming doc C2).
    if (
        accept_lens is None
        and s1_outs is not None
        and samp1_pending is not None
        and watermark_state is None
    ):
        # SAMP1 K2: chain_accept(finish) writes accept_lens = num_correct_drafts + 1
        samp1_pending.update(
            predict=predict,
            accept_index=accept_index,
            num_correct_drafts=num_correct_drafts,
            candidates=candidates,
            bonus_target=None,
            simulated_acc_len=None,
            real_draft_tokens=False,
        )
        return predict, None, accept_index
    if accept_lens is None:
        accept_lens = num_correct_drafts + 1
    if watermark_state is not None and sampling_info.has_watermark_candidates:
        watermark_state.record_speculative(
            batch.req_pool_indices,
            watermark_context_hashes,
            watermark_selected,
            accept_index,
            accept_lens,
        )
    return predict, accept_lens, accept_index


def _mg_tail_applies(
    *,
    verify_input: EagleVerifyInput,
    batch: ScheduleBatch,
    logits: torch.Tensor,
    topk_ids: Optional[torch.Tensor],
    vocab_shard,
    race_target,
    watermark: bool,
    sparse_bonus_argmax: bool,
) -> bool:
    """SGLANG_Q38_MG_TAIL: a CUDA topk-1 chain (width = depth, a divisor of 32) on the unseeded compact top-k branch,
    full local logits, no broadcast (attention TP 1), and an injected acceptance (if any) with real draft tokens
    and the argmax bonus."""
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative.spec_utils import (
        SIMULATE_ACC_LEN,
        SIMULATE_ACC_TOKEN_MODE,
    )

    width = verify_input.draft_token_num
    if not logits.is_cuda or _is_hip or watermark or _PACKED_VERIFY_BCAST:
        return False
    if topk_ids is not None or vocab_shard is not None or race_target is not None:
        return False
    if batch.sampling_info.sampling_seed is not None:
        return False
    if not envs.SGLANG_OPT_USE_GUMBEL_SAMPLE.get():
        return False
    if verify_input.tree_topk != 1 or verify_input.max_tree_depth != width or 32 % width:
        return False
    if SIMULATE_ACC_LEN > 0 and (
        SIMULATE_ACC_TOKEN_MODE != "real-draft-token" or not sparse_bonus_argmax
    ):
        return False
    parallel = get_parallel()
    group = parallel.attn_tp_group if is_dp_attention_enabled() else parallel.tp_group
    return group.world_size == 1


def _mg_tail(
    *,
    verify_input: EagleVerifyInput,
    batch: ScheduleBatch,
    logits: torch.Tensor,
    max_top_k: int,
    simulated_acc_len: Optional[torch.Tensor],
    simulated_acc_len_rng: Optional[torch.Generator],
):
    """The served sparse branch's ops in their order (support, fast_sample's exponential draw, bonus argmax, host
    length draw), then one q38_pv_tail launch. Its commit outputs go to the caller in verify_input._q38_mg_commit."""
    from sglang.kernels.ops.speculative.q38_pv_tail import pv_tail
    from sglang.srt.speculative import uno_utils
    from sglang.srt.speculative.spec_utils import (
        SIMULATE_ACC_LEN,
        SIMULATE_ACC_METHOD,
        sample_simulated_acc_len,
    )

    bs = len(batch.seq_lens)
    width = verify_input.draft_token_num
    rng_state = torch.cuda.get_rng_state() if _MG_TAIL_CHECK else None
    support_ids, support_probs = uno_utils._build_sparse_target_support(
        next_token_logits=logits,
        sampling_info=batch.sampling_info,
        batch_size=bs,
        forward_width=width,
        max_top_k=max_top_k,
    )
    ids = support_ids.flatten(0, 1)
    probs = support_probs.flatten(0, 1)
    q = torch.empty_like(probs, dtype=torch.float32).exponential_(1.0)
    candidates = verify_input.draft_token.reshape(bs, width)
    sim = SIMULATE_ACC_LEN > 0
    bonus_target = candidates.reshape(-1)  # read by an injected acceptance only
    acc_len = 0
    if sim:
        canonical = (
            ids
            if uno_utils._LOGIT_BONUS_COL0
            and uno_utils.logit_topk_applies(logits, max_top_k)
            else None
        )
        bonus_target = _target_argmax(logits, None, canonical)
        acc_len = (
            simulated_acc_len
            if simulated_acc_len is not None
            else int(
                sample_simulated_acc_len(
                    SIMULATE_ACC_LEN,
                    SIMULATE_ACC_METHOD,
                    width,
                    generator=simulated_acc_len_rng,
                )
            )
        )
    out = pv_tail(
        probs,
        q,
        ids,
        candidates,
        verify_input.retrieve_index,
        verify_input.retrieve_next_token,
        verify_input.retrieve_next_sibling,
        bonus_target,
        acc_len,
        batch.seq_lens,
        sim=sim,
        real_tokens=True,
    )
    verify_input._q38_mg_commit = (out[3], out[4], (out[5], None), out[6:9])
    if not _MG_STATS[0]:
        logger.info(
            "Q38_MG_TAIL_ENGAGED bs=%d width=%d k=%d sim=%s host_len=%s ids=%s",
            bs, width, probs.shape[1], sim, isinstance(acc_len, int), ids.dtype,
        )
    _MG_STATS[0] += 1
    if rng_state is not None:
        _mg_tail_check(
            out,
            rng_state,
            verify_input=verify_input,
            batch=batch,
            logits=logits,
            max_top_k=max_top_k,
            bonus_target=bonus_target,
            acc_len=acc_len if sim else None,
        )
    return out[0], out[2], out[1]


def _mg_tail_check(out, rng_state, *, verify_input, batch, logits, max_top_k, bonus_target, acc_len):
    """SGLANG_Q38_MG_TAIL_CHECK: the served ops from the same CUDA RNG state and drawn length, compared bitwise."""
    from sglang.kernels.ops.speculative.eagle import prepare_verify_commit_outputs
    from sglang.kernels.ops.speculative.simulated_accept import simulated_accept
    from sglang.srt.speculative.spec_utils import (
        generate_simulated_accept_index_device,
    )
    from sglang.srt.speculative.uno_utils import sample_uno_tree_target_tokens

    after = torch.cuda.get_rng_state()
    torch.cuda.set_rng_state(rng_state)
    bs = len(batch.seq_lens)
    width = verify_input.draft_token_num
    predict, accept_index, num_correct, _ = _verify_outputs(
        rows=bs * width, bs=bs, depth=width, device=logits.device, packed=False, init=True
    )
    target = sample_uno_tree_target_tokens(
        next_token_logits=logits,
        sampling_info=batch.sampling_info,
        batch_size=bs,
        verify_width=width,
        max_top_k=max_top_k,
    )
    candidates = verify_input.draft_token.reshape(bs, width)
    predict, accept_index, num_correct = verify_tree_greedy_func(
        predicts=predict,
        accept_index=accept_index,
        accept_token_num=num_correct,
        candidates=candidates,
        retrieve_index=verify_input.retrieve_index,
        retrieve_next_token=verify_input.retrieve_next_token,
        retrieve_next_sibling=verify_input.retrieve_next_sibling,
        target_predict=target,
        topk=verify_input.tree_topk,
    )
    if isinstance(acc_len, int):
        accept_index = simulated_accept(
            accept_indices=accept_index,
            predict_tokens=predict,
            num_correct_drafts=num_correct,
            candidate_tokens=candidates,
            target_tokens=bonus_target.reshape(bs, width),
            width=width,
            num_accept_tokens=acc_len,
            real_tokens=True,
        )
    elif acc_len is not None:
        accept_index = generate_simulated_accept_index_device(
            accept_index=accept_index,
            predict=predict,
            num_correct_drafts=num_correct,
            candidates=candidates,
            target_predict=bonus_target.reshape(bs, width),
            bs=bs,
            spec_steps=width - 1,
            simulate_acc_len=acc_len,
            simulate_acc_token_mode="real-draft-token",
        )
    accept_lens = num_correct + 1
    new_seq_lens, bonus, steps, draft = prepare_verify_commit_outputs(
        predict, accept_index, accept_lens, batch.seq_lens, num_draft_tokens=width
    )
    ref = (predict, accept_index, accept_lens, new_seq_lens, bonus, steps[0]) + tuple(draft[:3])
    names = ("predict", "accept_index", "accept_lens", "new_seq_lens", "bonus", "last_steps", "correct", "select", "ids")
    bad = [
        f"{n}:{a.dtype}{tuple(a.shape)}/{b.dtype}{tuple(b.shape)}"
        for n, a, b in zip(names, out, ref)
        if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b)
    ]
    torch.cuda.set_rng_state(after)
    _MG_STATS[1] += 1
    _MG_STATS[2] += bool(bad)
    if bad:
        logger.warning("Q38_MG_TAIL_CHECK diff round=%d bs=%d %s", _MG_STATS[1], bs, bad)
    if bad or _MG_STATS[1] % 256 == 1:
        logger.info("Q38_MG_TAIL_CHECK rounds=%d bad=%d", _MG_STATS[1], _MG_STATS[2])


def _chain_accept_applies(
    *,
    verify_input: EagleVerifyInput,
    logits: torch.Tensor,
    simulated_acc_len: Optional[torch.Tensor],
    simulate_acc_len: float,
    simulate_acc_token_mode: str,
    watermark: bool,
) -> bool:
    """Whether chain_accept runs eagle_sample's tail (SGLANG_Q35MF_FUSED_ACCEPT): a CUDA
    chain draft whose tree width is the accept width, an injected length (if any)
    already on the device, and no watermark."""
    fused = _FUSED_ACCEPT or getattr(
        verify_input, "_q38_postverify_fused_accept", False
    )
    if not fused or not logits.is_cuda or _is_hip or watermark:
        return False
    if verify_input.tree_topk != 1:
        return False
    if verify_input.draft_token_num != verify_input.max_tree_depth:
        return False
    if simulate_acc_len > 0:
        return simulated_acc_len is not None and simulate_acc_token_mode in (
            "fixed",
            "real-draft-token",
        )
    return True


def _chain_accept(
    *,
    predict: torch.Tensor,
    accept_index: torch.Tensor,
    num_correct_drafts: torch.Tensor,
    candidates: torch.Tensor,
    verify_input: EagleVerifyInput,
    target_predict: Optional[torch.Tensor],
    bonus_target: Optional[torch.Tensor],
    simulated_acc_len: Optional[torch.Tensor],
    real_draft_tokens: bool,
    finish: bool,
):
    from sglang.kernels.ops.speculative.eagle import chain_accept

    return chain_accept(
        predict=predict,
        accept_index=accept_index,
        num_correct_drafts=num_correct_drafts,
        candidates=candidates,
        retrieve_index=verify_input.retrieve_index,
        retrieve_next_token=verify_input.retrieve_next_token,
        retrieve_next_sibling=verify_input.retrieve_next_sibling,
        target_predict=target_predict,
        bonus_target=bonus_target,
        simulated_acc_len=simulated_acc_len,
        real_draft_tokens=real_draft_tokens,
        verify=target_predict is not None,
        finish=finish,
    )


def _verify_outputs(
    *, rows: int, bs: int, depth: int, device, packed: bool, init: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """predict [rows] (zeros), accept_index [bs, depth] (-1) and num_correct_drafts
    [bs] int32; packed (SGLANG_Q35MF_EDGE_PACKED_VERIFY_BCAST): views of one buffer,
    returned last so a sampled result goes to the TP group in one broadcast. Without
    init they are left unset, for chain_accept to write whole."""
    if not packed:
        if not init:
            predict = torch.empty((rows,), dtype=torch.int32, device=device)
            accept_index = torch.empty((bs, depth), dtype=torch.int32, device=device)
        else:
            predict = torch.zeros((rows,), dtype=torch.int32, device=device)
            accept_index = torch.full(
                (bs, depth), -1, dtype=torch.int32, device=device
            )
        num_correct_drafts = torch.empty((bs,), dtype=torch.int32, device=device)
        return predict, accept_index, num_correct_drafts, None
    out = torch.empty((rows + bs * depth + bs,), dtype=torch.int32, device=device)
    predict = out[:rows]
    accept_index = out[rows : rows + bs * depth].view(bs, depth)
    if init:
        predict.zero_()
        accept_index.fill_(-1)
    return predict, accept_index, out[rows + bs * depth :], out


_DECODE_ALLOC = envs.SGLANG_PERFLL_HOST_DECODE_ALLOC.get()
# SGLANG_Q38_EAGER_H2D (default off; read per call; EAGER1): the decode KV lengths built on the
# host go to the device on a side stream that waits on nothing, instead of on the schedule stream behind the WAR
# barrier (the previous draft extend), where they sat on the next forward's critical path.
_EAGER_H2D = os.environ.get("SGLANG_Q38_EAGER_H2D", "0") == "1"
_H2D_STREAMS: dict = {}


def _h2d_off_war(cpu_tensors, device):
    """The same non_blocking copies as .to(device, non_blocking=True), issued on a side stream; the current stream
    waits for them (an event long complete by the time it gets there) and keeps the outputs alive for its own use."""
    dm = torch.get_device_module(device)
    cur = dm.current_stream()
    side = _H2D_STREAMS.get(cur.device)
    if side is None:
        side = _H2D_STREAMS[cur.device] = dm.Stream(device=cur.device)
    with dm.stream(side):
        outs = [t.to(device=device, non_blocking=True) for t in cpu_tensors]
    cur.wait_stream(side)
    for t in outs:
        t.record_stream(cur)
    return outs


def eagle_prepare_for_decode(batch: ScheduleBatch):
    batch.maybe_evict_swa()

    # Accumulate penalty
    # This is a relaxed version of penalties for speculative decoding.
    penalized = batch.sampling_info.penalizer_orchestrator.is_required
    if penalized:
        batch.cumulate_penalty_output_tokens()

    page_size = batch.token_to_kv_pool_allocator.page_size
    double_alloc = get_alloc_reserve_per_decode()

    cur_kv_lens, nxt_kv_lens, num_needed_tokens = page_aligned_decode_alloc_lens(
        batch.reqs,
        reserve=double_alloc,
        page_size=page_size,
    )
    for r in batch.reqs:
        r.decode_batch_idx += 1

    if num_needed_tokens == 0 and _DECODE_ALLOC:
        # nothing to allocate: the owner only raises the recorded lengths, from the list
        alloc_for_spec_decode(
            batch.tree_cache,
            batch.req_to_token_pool,
            reqs=batch.reqs,
            req_pool_indices=None,
            cur_kv_lens=None,
            cur_kv_lens_cpu=None,
            nxt_kv_lens=None,
            nxt_kv_lens_cpu=None,
            num_needed_tokens=0,
            nxt_kv_lens_list=nxt_kv_lens,
        )
        # SGLANG_PERFLL_STEP5A_SEQ_LENS: no launch on the schedule stream in this preparation
        batch.perfll_sched_idle = not (
            penalized
            or batch.tree_cache.supports_swa()
            or get_exec().mamba.enable_mamba_extra_buffer_lazy
        )
        return
    batch.perfll_sched_idle = False

    cur_kv_lens_cpu = torch.tensor(cur_kv_lens, dtype=torch.int32, device="cpu")
    nxt_kv_lens_cpu = torch.tensor(nxt_kv_lens, dtype=torch.int32, device="cpu")

    # Mirrorless opt-out: publish the host-side max of the page-aligned
    # kv_allocated_len (>= committed + alloc reserve, so it upper-bounds
    # every length attention can read next round) for the NPU backend's
    # D2H-free block-table gather sizing.
    if batch.seq_lens_cpu is None:
        batch.max_seq_len_host = int(cur_kv_lens_cpu.max())

    # Fail fast if the page>1 + topk>1 draft over-allocation
    # (get_alloc_reserve_per_decode) outgrows the req_to_token row: the write below
    # would OOB and free would leak KV. The row is widened to hold it in _init_pools
    # (PR #26972); fail here with a clear error, not on a later cryptic CUDA assert.

    if page_size > 1 and (get_spec().speculative_eagle_topk or 1) > 1:
        max_alloc_len = int(nxt_kv_lens_cpu.max())
        row_width = batch.req_to_token_pool.req_to_token.shape[1]
        assert max_alloc_len <= row_width, (
            f"spec v2 page>1 topk>1 draft over-allocation ({max_alloc_len}) exceeds "
            f"req_to_token row width ({row_width}); page_size={page_size}. Widen the "
            f"row to hold committed + get_alloc_reserve_per_decode (PR #26972)."
        )

    # non_blocking H2D: a blocking .to() syncs the schedule stream, which the WAR
    # barrier has chained to the prev forward -> host stalls a full forward.
    if _EAGER_H2D and _is_cuda and not torch.cuda.is_current_stream_capturing():
        cur_kv_lens_device, nxt_kv_lens_device = _h2d_off_war(
            (cur_kv_lens_cpu, nxt_kv_lens_cpu), batch.device
        )
    else:
        cur_kv_lens_device = cur_kv_lens_cpu.to(device=batch.device, non_blocking=True)
        nxt_kv_lens_device = nxt_kv_lens_cpu.to(device=batch.device, non_blocking=True)
    tree_cache = batch.tree_cache
    req_to_token_pool = batch.req_to_token_pool
    req_pool_indices = batch.req_pool_indices
    reqs = batch.reqs
    cur_kv_lens = cur_kv_lens_device
    nxt_kv_lens = nxt_kv_lens_device
    alloc_for_spec_decode(
        tree_cache,
        req_to_token_pool,
        reqs=reqs,
        req_pool_indices=req_pool_indices,
        cur_kv_lens=cur_kv_lens,
        cur_kv_lens_cpu=cur_kv_lens_cpu,
        nxt_kv_lens=nxt_kv_lens,
        nxt_kv_lens_cpu=nxt_kv_lens_cpu,
        num_needed_tokens=num_needed_tokens,
        batch=batch,
    )
