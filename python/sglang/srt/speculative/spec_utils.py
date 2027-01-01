from __future__ import annotations

import contextlib
import logging
import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, List, Literal, Optional, Tuple

import numpy as np
import torch
from huggingface_hub import snapshot_download

from sglang.kernels.ops.sampling import argmax as sampling_argmax
from sglang.kernels.ops.sampling import can_softmax_sample
from sglang.kernels.ops.sampling import softmax as sampling_softmax
from sglang.kernels.ops.sampling import softmax_sample as sampling_softmax_sample
from sglang.kernels.ops.speculative.cache_locs import (
    fill_front_out_cache_loc_func,
    generate_draft_decode_window_kv_indices,
)
from sglang.kernels.ops.speculative.eagle import (
    fill_accept_out_cache_loc_func,
)
from sglang.kernels.ops.speculative.tree_reject_sampling import (
    can_softmax_gumbel_topk_triton,
    softmax_gumbel_topk_triton,
)
from sglang.kernels.plugin_kernels.megakernel.spec import (
    RecurrentCommitIO,
    SupportsRecurrentCommit,
)
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.configs.draft_parallel import DraftParallelLayout
from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.configs.model_execution import draft_model_scope
from sglang.srt.distributed.parallel_state import (
    get_self_pp_group,
    patch_pipeline_parallel_group,
    patch_tensor_parallel_group,
)
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.binding import built_megakernel
from sglang.srt.layers.attention.linear.utils import (
    kda_replayssm_verify_commits_in_place,
    verify_scratch_source_rows,
)
from sglang.srt.layers.cp.base import disable_cp_strategy
from sglang.srt.mem_cache.decode_tracking import (
    resolve_verify_track_indices,
)
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.decl import STATE_PART
from sglang.srt.mem_cache.kv.track_slots import EMPTY_TRACKING, StateTrackMetadata
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_spec,
    mamba_track_grid,
)
from sglang.srt.utils import (
    is_cuda,
    is_npu,
    is_xpu,
    next_power_of_2,
)
from sglang.srt.utils.async_probe import maybe_assert_async, maybe_detect_oob
from sglang.srt.utils.common import fast_topk
from sglang.srt.utils.nvtx_utils import forward_nvtx_range

_is_cuda = is_cuda()
_is_npu = is_npu()
_is_xpu = is_xpu()

if TYPE_CHECKING:
    from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.speculative.spec_info import SpecInput, SpeculativeAlgorithm


if _is_cuda:
    from sglang.kernels.ops.sampling.argmax_jit import can_argmax
    from sglang.kernels.ops.speculative.row_argmax import div_argmax
    from sglang.kernels.ops.speculative.simulated_accept import simulated_accept


logger = logging.getLogger(__name__)


def resolve_num_tokens_per_req(
    *,
    phase: Literal["draft_decode", "draft_extend", "target_verify"],
    spec_algorithm=None,
    is_draft_worker: bool = False,
    num_draft_tokens: Optional[int] = None,
) -> int:
    """Single static derivation point for a spec phase's per-request token
    width (sizes capture shapes / buffers); the per-forward dynamic width
    lives on ``SpecInput.num_tokens_per_req``. Draft phases are
    EAGLE-family-only; "target_verify" is algorithm-generic via the hook.

    The widths come from the bags: adaptive spec captures each candidate step
    config with that config's leaves overridden, so the buffers being sized
    must follow the override rather than the startup values.
    """
    spec = get_spec()
    if phase == "draft_decode":
        return spec.speculative_eagle_topk
    if phase == "draft_extend":
        return spec.speculative_num_draft_tokens
    if phase == "target_verify":
        if num_draft_tokens is None:
            num_draft_tokens = spec.speculative_num_draft_tokens
        return spec_algorithm.get_num_tokens_per_req_for_target_verify(
            num_draft_tokens, is_draft_worker
        )
    raise ValueError(f"Unknown speculative phase: {phase}")


# Domain-separate draft proposal draws from target sampling and verify coins.
# The per-step offset also separates successive draft draws if their absolute
# position inputs overlap.
_DRAFT_GUMBEL_SEED_SALT = 0x44524146545F0000
# Odd signed-int64 mixing constant separating sibling frontier branches that
# share (request seed, position, draft_step) when topk > 1.
_DRAFT_BRANCH_SEED_STEP = 0x517CC1B727220A95


def sampled_tree_draft_token_bounds(num_steps: int, topk: int) -> Tuple[int, int]:
    """Return ``(n_min, n_full)`` valid ``speculative_num_draft_tokens`` bounds
    for unbiased sampled draft trees.

    Interior expanded levels must remain intact (pruning a node based on its
    own drawn probability biases the proposal), while last-level leaves may be
    deterministically truncated in ascending draw order.
    """
    if num_steps < 1 or topk < 1:
        raise ValueError(
            f"num_steps and topk must be >= 1, got num_steps={num_steps}, topk={topk}"
        )
    if topk == 1:
        n = num_steps + 1
        return n, n
    if num_steps == 1:
        return 2, 1 + topk
    n_full = 1 + topk + (num_steps - 1) * topk * topk
    n_min = 1 + topk + (num_steps - 2) * topk * topk + 1
    return n_min, n_full


def expand_draft_branch_seeds(sampling_seeds: torch.Tensor, topk: int) -> torch.Tensor:
    """Expand per-request seeds to ``(bs * topk,)`` with independent branch streams.

    Branch 0 retains the original request seed so ``topk == 1`` is unchanged.
    """
    if topk == 1:
        return sampling_seeds
    bs = sampling_seeds.shape[0]
    branch_offsets = (
        torch.arange(topk, dtype=torch.int64, device=sampling_seeds.device)
        * _DRAFT_BRANCH_SEED_STEP
    ).repeat(bs)
    return sampling_seeds.repeat_interleave(topk) + branch_offsets


def fast_sample(
    probs: torch.Tensor,
    num_samples: int = 1,
    *,
    sampling_seeds: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
    draft_step: int = 0,
    top_ks: Optional[torch.Tensor] = None,
):
    """Draw from ``probs`` with the exponential-race form of Gumbel-max.

    When ``sampling_seeds`` is provided, derive one exponential variate per
    request, position, draft step, and vocabulary entry with ``murmur_hash32``.
    This makes draft proposals reproducible under batch reordering and CUDA
    graph replay. The midpoint uint32 mapping stays strictly inside ``(0, 1)``,
    avoiding infinite exponential/Gumbel values at either hash endpoint.

    The unseeded path keeps using PyTorch's fast RNG-backed implementation.
    Set ``SGLANG_OPT_USE_GUMBEL_SAMPLE=0`` to make that path fall back to
    ``torch.multinomial``.
    """
    if sampling_seeds is not None:
        if positions is None:
            raise ValueError("positions are required for deterministic fast_sample")
        if sampling_seeds.shape != positions.shape:
            raise ValueError(
                "sampling_seeds and positions must have matching shapes, got "
                f"{sampling_seeds.shape} and {positions.shape}"
            )
        if sampling_seeds.numel() != probs.shape[0]:
            raise ValueError(
                "sampling_seeds must have one value per probability row, got "
                f"{sampling_seeds.numel()} seeds for {probs.shape[0]} rows"
            )

        from sglang.kernels.ops.sampling.murmur_hash import murmur_hash32

        if draft_step < 0:
            raise ValueError(f"draft_step must be non-negative, got {draft_step}")
        vocab_size = probs.shape[1]
        col_offset = draft_step * vocab_size
        if col_offset + vocab_size > 2**32:
            raise ValueError(
                "draft_step and vocabulary size exceed the uint32 hash-key range: "
                f"draft_step={draft_step}, vocab_size={vocab_size}"
            )

        # Encode (draft_step, token_id) in the uint32 column block instead of
        # altering the request seed; step zero retains its established stream.
        salted_seed = sampling_seeds + _DRAFT_GUMBEL_SEED_SALT
        col_indices = torch.arange(
            col_offset,
            col_offset + vocab_size,
            dtype=torch.int64,
            device=probs.device,
        )
        hashed = murmur_hash32(
            salted_seed.to(torch.uint64), positions.to(torch.uint64), col_indices
        )

        # If U ~ Uniform(0, 1), then -log(U) ~ Exp(1), and
        # argmax_i probs[i] / Exp_i samples from the categorical distribution.
        # Keep float64 for this first implementation, matching the established
        # deterministic sampler's numerical-conservatism policy.
        scores = hashed.to(torch.float64)
        del hashed
        scores.add_(0.5).div_(2.0**32).log_().neg_().reciprocal_()
        scores.mul_(probs)
    else:
        if not envs.SGLANG_OPT_USE_GUMBEL_SAMPLE.get():
            sample_index = torch.multinomial(probs, num_samples=num_samples)
            if top_ks is not None:
                greedy = (top_ks <= 1).view(-1, 1)
                if num_samples == 1:
                    greedy_index = probs.argmax(dim=-1, keepdim=True)
                else:
                    greedy_index = fast_topk(probs, num_samples, dim=-1)[1]
                sample_index = torch.where(greedy, greedy_index, sample_index)
            return probs.gather(1, sample_index), sample_index
        q = torch.empty_like(probs, dtype=torch.float32).exponential_(1.0)
        if (
            num_samples == 1
            and _is_cuda
            and probs.dtype == torch.float32
            # Unit column stride is enough: the multi-layer EAGLE single-graph
            # draft passes a [bs, step] view of a [max_bs, steps, vocab] buffer.
            and probs.stride(-1) == 1
            # Size gate measured on RTX PRO 6000, H100 and GB300; re-tune for others.
            and probs.numel() >= 1 << 23
            and can_argmax(q)
        ):
            # Same index as the clamp_min_ / division / sampling_argmax below.
            sample_index = div_argmax(
                probs, q, divisor_min=torch.finfo(torch.float32).tiny, ignore_nan=True
            ).unsqueeze(-1)
            return probs.gather(1, sample_index), sample_index
        q.clamp_min_(torch.finfo(torch.float32).tiny)
        scores = probs.float() / q

    if top_ks is not None and num_samples > 1:
        greedy = (top_ks <= 1).view(-1, 1)
        scores = torch.where(greedy, probs.to(scores.dtype), scores)

    if num_samples == 1:
        # The seeded path's float64 scores fall back to torch.argmax.
        sample_index = sampling_argmax(scores).unsqueeze(-1)
    else:
        sample_index = scores.topk(num_samples, dim=-1).indices
    sample_p = probs.gather(1, sample_index)
    return sample_p, sample_index


def renorm_draft_probs(
    next_token_logits: torch.Tensor,
    sampling_info,
    use_rejection_sampling: bool,
) -> torch.Tensor:
    """Draft-side next-token distribution.

    Plain softmax, except under rejection sampling where logits are
    temperature-scaled so the draft proposal q tracks the target sampling
    temperature (higher acceptance; correctness holds for any q).
    """
    if not use_rejection_sampling or not next_token_logits.size(0):
        return sampling_softmax(next_token_logits)
    return sampling_softmax(next_token_logits, temperatures=sampling_info.temperatures)


# Draft top-1 logits of at least this many entries take the sampler's split-row argmax;
# below it torch.argmax's GPU time is within the JIT call's extra host time.
_DRAFT_TOP1_SPLIT_ARGMAX_MIN_LOGITS = 1 << 23


def draft_top1_proposal(
    next_token_logits: torch.Tensor, *, in_cuda_graph: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    """EAGLE topk-1 draft proposal: ``(topk_p, topk_index)``, both ``[rows, 1]``, each
    row's argmax with probability 1. Shared by the eager draft extend and its CUDA
    graph. In a graph the split-row argmax applies at every size: the size bound only
    weighs the JIT call's extra host time, which a replay does not pay."""
    if _is_cuda and (
        in_cuda_graph
        or next_token_logits.numel() >= _DRAFT_TOP1_SPLIT_ARGMAX_MIN_LOGITS
    ):
        # Same token as torch.argmax for finite logits (ties: lowest index);
        # a row with NaN differs (torch.argmax returns the NaN).
        topk_index = sampling_argmax(next_token_logits).unsqueeze(-1)
    else:
        topk_index = torch.argmax(next_token_logits, dim=-1, keepdim=True)
    return torch.ones_like(topk_index, dtype=torch.float32), topk_index


def use_fused_draft_sample(vocab_size: int) -> bool:
    """Whether `sample_draft_proposal(..., fused=True)` applies: opted in
    (SGLANG_OPT_USE_FUSED_DRAFT_SAMPLE), not deterministic inference (seeded draws),
    Gumbel sampling on, and a device / vocabulary `softmax_sample` serves."""
    return (
        envs.SGLANG_OPT_USE_FUSED_DRAFT_SAMPLE.get()
        and not get_exec().deterministic.enable_deterministic_inference
        and envs.SGLANG_OPT_USE_GUMBEL_SAMPLE.get()
        and can_softmax_sample(vocab_size)
    )


def sample_draft_proposal(
    next_token_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: Optional[torch.Tensor] = None,
    *,
    num_samples: int = 1,
    sampling_seeds: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
    draft_step: int = 0,
    fused: bool = False,
):
    """Leviathan draft proposal: q = softmax(logits / T), X ~ q.

    Returns (q, q(X), X). For ``num_samples > 1``, draws ``num_samples`` tokens
    without replacement in draw order (Gumbel top-k). The verify's accept test
    is unbiased only if q is exactly the distribution X was drawn from, so
    callers must hand the returned q (not a recomputed one) to the verify.

    A greedy row (``top_k == 1``) proposes its deterministic top-k instead.
    SamplingParams rewrites temperature 0 to ``temperature=1.0, top_k=1``, so T
    alone cannot tell a greedy request from a T=1 one, and sampling a
    sharp-but-not-degenerate distribution proposes a non-argmax token often
    enough to cost real accept length.

    That row's X is then not drawn from the q returned beside it, which the
    unbiasedness argument above otherwise rests on. It stays correct because
    eagle_sample renormalises the target by the same per-row ``top_ks`` before
    the accept test, so a greedy row's p is one-hot: X equal to the target
    argmax accepts (p(X) = 1), any other X rejects (p(X) = 0) and the residual
    (p - q)+ it resamples from is p itself. Both arms commit the target argmax,
    which is what greedy means. Drop that renorm and this stops holding.
    """
    if fused and num_samples == 1:
        # One fused kernel; callers pass the `use_fused_draft_sample` decision.
        return sampling_softmax_sample(next_token_logits, temperatures, top_ks=top_ks)
    if top_ks is not None:
        # Assert rather than skip on a device mismatch: a host-side top_ks would
        # make this correction silently vanish, and the symptom -- draft accept
        # length quietly dropping about 20% -- reads as a model problem, not a
        # plumbing one.
        assert top_ks.device == next_token_logits.device, (
            f"top_ks must be on {next_token_logits.device} to reach the draft "
            f"proposal, got {top_ks.device}; the caller has to carry the real "
            "per-request top_k, not a host placeholder"
        )
    if (
        num_samples > 1
        and sampling_seeds is None
        and envs.SGLANG_OPT_USE_GUMBEL_SAMPLE.get()
        and can_softmax_gumbel_topk_triton(next_token_logits, num_samples)
    ):
        return softmax_gumbel_topk_triton(
            next_token_logits, temperatures, top_ks=top_ks, num_samples=num_samples
        )
    probs = sampling_softmax(next_token_logits, temperatures=temperatures)
    if num_samples > 1:
        if sampling_seeds is None and envs.SGLANG_OPT_USE_GUMBEL_SAMPLE.get():
            # Log-space Gumbel top-k over the positive support of fp32 `probs`:
            # logits / T - log(Exp(1)) matches log(q) + Gumbel without fp32
            # division underflow, masking `probs == 0` to -inf keeps draws
            # strictly aligned with the stored fp32 `q` the verifier reads, and
            # greedy rows blend in a single topk call (no duplicate fast_topk).
            temps = temperatures.float().view(-1, 1)
            safe_temps = torch.where(temps > 0.0, temps, torch.ones_like(temps))
            scaled_logits = next_token_logits.float() / safe_temps
            exp_noise = (
                torch.empty_like(scaled_logits, dtype=torch.float32)
                .exponential_(1.0)
                .clamp_min_(torch.finfo(torch.float32).tiny)
            )
            scores = torch.where(
                probs > 0.0, scaled_logits - exp_noise.log(), float("-inf")
            )
            if top_ks is not None:
                greedy = (top_ks <= 1).view(-1, 1)
                scores = torch.where(greedy, next_token_logits.float(), scores)
            topk_index = scores.topk(num_samples, dim=-1).indices
            topk_p = probs.gather(1, topk_index)
            return probs, topk_p, topk_index
        topk_p, topk_index = fast_sample(
            probs,
            num_samples=num_samples,
            sampling_seeds=sampling_seeds,
            positions=positions,
            draft_step=draft_step,
            top_ks=top_ks,
        )
        return probs, topk_p, topk_index
    topk_p, topk_index = fast_sample(
        probs,
        num_samples=1,
        sampling_seeds=sampling_seeds,
        positions=positions,
        draft_step=draft_step,
    )
    if top_ks is not None:
        greedy = (top_ks <= 1).view(-1, 1)
        topk_index = torch.where(greedy, probs.argmax(dim=-1, keepdim=True), topk_index)
        topk_p = probs.gather(1, topk_index)
    return probs, topk_p, topk_index


def scatter_draft_probs_to_target_vocab(
    draft_probs: torch.Tensor,
    hot_token_id: torch.Tensor,
    target_vocab_size: int,
) -> torch.Tensor:
    """Map reduced-vocabulary probabilities onto target token ids.

    ``hot_token_id`` maps the draft head's columns to target vocabulary columns.
    Columns outside the hot vocabulary have zero probability. The result is fp32,
    and the caller owns it independently of later calls.
    """
    out = torch.zeros(
        (*draft_probs.shape[:-1], target_vocab_size),
        dtype=torch.float32,
        device=draft_probs.device,
    )
    # hot_token_id must contain unique target IDs.
    # index_copy_ accepts the 1-D vocabulary map directly.
    out.index_copy_(-1, hot_token_id, draft_probs.to(torch.float32))
    return out


def draft_probs_need_vocab_scatter(
    hot_token_id: Optional[torch.Tensor],
    target_vocab_size: int,
) -> bool:
    if hot_token_id is None:
        return False
    return (
        # An identity-prefix map still needs expansion to the target width.
        hot_token_id.numel() != target_vocab_size
        or not torch.equal(
            hot_token_id,
            torch.arange(target_vocab_size, device=hot_token_id.device),
        )
    )


def build_verify_draft_probs(
    draft_probs_list: Optional[List[torch.Tensor]],
    draft_tokens: torch.Tensor,
    *,
    hot_token_id: Optional[torch.Tensor],
    target_vocab_size: int,
    need_vocab_scatter: bool,
    topk: int = 1,
    target_to_draft_id: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Assemble per-expanded-node q for verification.

    - ``topk == 1``: stacks per-step q into ``(bs, num_steps, vocab)`` and
      scatters reduced draft vocabs onto the target vocab width.
    - ``topk > 1``: concatenates per-level expanded rows into compact
      ``(bs, R, draft_vocab)`` with zero scatter; the tree verifier indexes
      reduced draft vocabs on the fly via ``target_to_draft_id``.

    None means the proposal distribution was not collected: rejection sampling
    is off, or the batch is all-greedy.
    """
    if draft_probs_list is None:
        return None
    if topk > 1:
        draft_probs = torch.cat(draft_probs_list, dim=1).to(torch.float32)
        if envs.SGLANG_ENABLE_ASYNC_ASSERT.get():
            bs, num_slots = draft_tokens.shape
            device = draft_probs.device
            if target_to_draft_id is not None:
                d_tokens = target_to_draft_id[draft_tokens.to(torch.int64)]
                valid_hot = d_tokens >= 0
                d_tokens_safe = d_tokens.clamp(min=0)
            else:
                valid_hot = None
                d_tokens_safe = draft_tokens.to(torch.int64)
            slot_idx = torch.arange(num_slots, device=device)
            parent_rows = slot_idx // topk
            child_ranks = slot_idx % topk
            bs_idx = torch.arange(bs, device=device).unsqueeze(1)
            proposed_q = draft_probs[bs_idx, parent_rows.unsqueeze(0), d_tokens_safe]
            if valid_hot is not None:
                proposed_q = torch.where(valid_hot, proposed_q, 0.0)
            row_nnz = (draft_probs > 0).sum(-1)  # (bs, R)
            parent_nnz = row_nnz[:, parent_rows]  # (bs, num_slots)
            ok = (proposed_q > 0) | (parent_nnz <= child_ranks.unsqueeze(0))
            if valid_hot is not None:
                # Any real (non-filler) row can only propose hot tokens.
                ok = ok & (valid_hot | (parent_nnz == 0))
            maybe_assert_async(
                ok.all(),
                "draft_forward: q == 0 on a proposed tree token; draft_probs "
                "rows are misaligned with tree slots or target_to_draft_id is wrong",
            )
        return draft_probs

    draft_probs = torch.stack(draft_probs_list, dim=1)
    if not need_vocab_scatter:
        return draft_probs
    draft_probs = scatter_draft_probs_to_target_vocab(
        draft_probs, hot_token_id, target_vocab_size
    )
    # Every proposed token must have q > 0. Zero-mass rows are graph filler:
    # capture warms up on zeroed q, and replay zeroes padded rows.
    if envs.SGLANG_ENABLE_ASYNC_ASSERT.get():
        proposed_q = draft_probs.gather(-1, draft_tokens.to(torch.int64).unsqueeze(-1))
        has_mass = draft_probs.sum(-1, keepdim=True) > 0
        maybe_assert_async(
            ((proposed_q > 0) | ~has_mass).all(),
            "draft_forward: q == 0 on a proposed draft token; draft_probs rows "
            "are misaligned with the chain slots or the d2t scatter is wrong",
        )
    return draft_probs


# Simulate acceptance length for benchmarking purposes
SIMULATE_ACC_LEN = envs.SGLANG_SIMULATE_ACC_LEN.get()  # turn off if < 0
SIMULATE_ACC_METHOD = envs.SGLANG_SIMULATE_ACC_METHOD.get()
SIMULATE_ACC_TOKEN_MODE = envs.SGLANG_SIMULATE_ACC_TOKEN_MODE.get()

# XORed into the server seed so these draws differ from other samplers'.
_SIM_ACC_LEN_DOMAIN = 0x0F3D6B8C2A915E47


def simulated_acc_len_generator(seed: int) -> torch.Generator:
    """The generator of the SGLANG_SIMULATE_ACC_LEN draws (forced lengths, and
    DSpark's bonus seed), seeded alike on every rank from the server seed."""
    return torch.Generator().manual_seed(
        (int(seed) ^ _SIM_ACC_LEN_DOMAIN) & 0x7FFFFFFFFFFFFFFF
    )


def check_simulate_acc_token_mode() -> None:
    if SIMULATE_ACC_LEN > 0 and SIMULATE_ACC_TOKEN_MODE not in (
        "fixed",
        "real-draft-token",
    ):
        raise ValueError(
            "Invalid SGLANG_SIMULATE_ACC_TOKEN_MODE "
            f"{SIMULATE_ACC_TOKEN_MODE!r}; expected 'fixed' or 'real-draft-token'."
        )


def draft_kv_indices_buffer_width(num_seqs: int, topk: int, max_kv_len: int) -> int:
    """Per-step row width of the EAGLE draft-decode kv_indices buffer.

    num_seqs * topk branches each attend up to max_kv_len KV slots; the topk
    factor is mandatory -- dropping it under-allocates and overflows the row (#27338, #27460).
    """
    assert num_seqs * topk * max_kv_len < 2**31, (
        "kv_indices flat offset would overflow int32; reduce batch/topk/context"
    )
    return num_seqs * topk * max_kv_len


def draft_kv_indices_used_len(
    seq_lens_sum: int, topk: int, bs: int, num_steps: int
) -> int:
    """kv_indices length used through num_steps draft-decode steps.

    bs = topk * num_seqs branches, one index appended per branch per step. Called with
    num_steps = i + 1 (per-step slice) and speculative_num_steps (capacity assert).
    """
    return seq_lens_sum * topk + bs * num_steps


def resolve_draft_decode_window(model_runner) -> Tuple[int, int]:
    """Resolve (window_size, sink_size) for generate_draft_decode_kv_indices.

    Returns (0, 0) -- full draft attention, the pristine read plan -- when
    --speculative-draft-window-size is unset, and also when the draft model
    already has a sliding window of its own: the index builder emits one KV list
    shared by every draft layer, so it cannot express a per-layer window, and the
    draft model's own window is authoritative -- whether it comes from the
    checkpoint or, for LlamaForCausalLMEagle3, from this same flag.
    """
    # Read through the resolving view: handle_speculative_decoding declares both
    # fields rather than assigning them, so the raw field holds the unvalidated input.
    cfg = resolving_view(model_runner.server_args)
    window_size = int(cfg.speculative_draft_window_size or 0)
    if window_size <= 0:
        return 0, 0
    # The runner's resolved window, not the raw config field: config keys
    # (sliding_window / window_size) are overloaded across model families, while
    # this is the same value the attention backends key their own SWA paths on.
    native_window = getattr(model_runner, "sliding_window_size", None)
    if native_window is not None and native_window > 0:
        # An equal window is the one that was asked for, applied per layer instead
        # of here (LlamaForCausalLMEagle3 routes this flag into its own window).
        if native_window != window_size:
            logger.warning(
                "Ignoring --speculative-draft-window-size=%d: this draft model has a "
                "sliding window of %d, which the attention backend applies per layer. "
                "Draft-decode windowing stays off.",
                window_size,
                native_window,
            )
        return 0, 0
    return window_size, int(cfg.speculative_draft_sink_size or 0)


def fill_draft_window_rail(
    runner_ids,
    forward_batch,
    window_kv_indices: torch.Tensor,
    window_kv_indptr: torch.Tensor,
    *,
    topk: int,
    num_steps: int,
    page_size: int,
    window: int,
) -> None:
    """Emit every draft step's window-clipped read ids into the per-step rows
    of ``window_kv_indices`` and their indptr into ``window_kv_indptr``: step
    i of a branch reads the last ``min(seq_len + i + 1, window)`` of its
    tokens, from the storage window layers use (``runner_ids.window_storage``).
    ``window`` is the number of tokens the backend's window layers attend."""
    num_seqs = forward_batch.batch_size
    width = num_seqs * topk * window
    assert window_kv_indices.shape[1] >= width, (
        f"window rail row {window_kv_indices.shape[1]} < "
        f"{num_seqs * topk} branch(es) x window {window}"
    )
    src = runner_ids.read_source(
        forward_batch.iteration_ids,
        req_pool_indices=forward_batch.req_pool_indices,
        bs=num_seqs,
        kind=runner_ids.window_storage,
    )
    generate_draft_decode_window_kv_indices[(num_steps, num_seqs, topk)](
        src.row_ids,
        src.ids,
        forward_batch.seq_lens,
        window_kv_indices,
        window_kv_indptr,
        forward_batch.positions,
        src.row_stride,
        window_kv_indices.shape[1],
        window_kv_indptr.shape[1],
        next_power_of_2(num_seqs),
        next_power_of_2(num_steps),
        next_power_of_2(num_seqs * topk),
        page_size,
        window,
        ENTRY_PAGE_SIZE=src.entry_page_size,
        v2p=src.v2p,
        TRANSLATE=src.v2p is not None,
    )
    if not src.is_translated and runner_ids.window_storage != IdSpaceKind.FULL:
        # Static pool: the legacy full->swa translate, as the target's window
        # reads apply it.
        for i in range(num_steps):
            row = window_kv_indices[i][:width]
            row.copy_(runner_ids.ids_in(runner_ids.window_storage, row))


def record_stream_each(tensors, stream):
    """Call record_stream(stream) on each cuda tensor in `tensors`, skipping
    non-tensor / non-cuda entries. Tells the caching allocator that the
    tensors are also used on `stream`, so memory is not recycled while
    queued work is still in flight after Python refs drop.
    """
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.is_cuda:
            t.record_stream(stream)


def record_stream_for_v2_verify(batch, verify_input, fwd_stream):
    """Mark pre-prepare SB / verify_input GPU tensors as used on `fwd_stream`.

    Spec V2 mutates SB mid-forward (`prepare_for_verify` rebinds
    `batch.input_ids` / `out_cache_loc`; `_draft_extend_for_decode` later
    replaces `batch.input_ids` again). Each rebind drops the only SB Python
    ref to the old tensor while the verify forward kernel may still be
    reading its memory on `fwd_stream`; `record_stream` tells the caching
    allocator to wait for `fwd_stream` before recycling the block.

    Covers pre-prepare tensors only; caller must also `record_stream_each`
    the post-prepare rebinds (new `batch.input_ids` / `out_cache_loc`).
    """
    candidates = [
        batch.seq_lens,
        batch.req_pool_indices,
        batch.input_ids,
        batch.out_cache_loc,
    ]
    if verify_input is not None:
        candidates.extend(
            [
                getattr(verify_input, attr, None)
                for attr in (
                    "draft_token",
                    "custom_mask",
                    "positions",
                    "prepared_out_cache_loc",
                    "prepared_mrope_positions",
                    "retrieve_index",
                    "retrieve_next_token",
                    "retrieve_next_sibling",
                    "draft_probs",
                    "draft_probs_row",
                    "target_to_draft_id",
                )
            ]
        )
    record_stream_each(candidates, fwd_stream)


def spec_need_hidden_states() -> bool:
    # STANDALONE drafts don't consume `spec_info.hidden_states` (vanilla LLM).
    # multi_layer_eagle, DFLASH, and DSPARK don't relay hidden_states through FutureMap.
    # TODO(lsyin): also skip when step == 1.
    spec = get_spec()
    if spec.speculative_algorithm in ("STANDALONE", "DFLASH", "DSPARK"):
        return False
    return not spec.enable_multi_layer_eagle


def _select_top_k_tokens_first(
    topk_p: torch.Tensor,
    topk_index: torch.Tensor,
    hidden_states: Optional[torch.Tensor],
    topk: int,
):
    input_ids = topk_index.flatten()
    if hidden_states is not None:
        hidden_states = hidden_states.repeat_interleave(topk, dim=0)

    tree_info = (
        topk_p.unsqueeze(1),  # (b, 1, topk)
        topk_index,  # (b, topk)
        torch.arange(-1, topk, dtype=torch.long, device=input_ids.device).expand(
            topk_p.shape[0], -1
        ),  # (b, topk + 1) — expand avoids the allocation of repeat
    )
    return input_ids, hidden_states, topk_p, tree_info


@torch.compile(dynamic=True, disable=_is_npu or _is_xpu)
def _select_top_k_tokens_later(
    i: int,
    topk_p: torch.Tensor,
    topk_index: torch.Tensor,
    hidden_states: torch.Tensor,
    scores: torch.Tensor,
    topk: int,
    spines: int = 0,
):
    topk_sq = topk * topk

    expand_scores = scores.unsqueeze(2) * topk_p.view(-1, topk, topk)
    # (b, topk, 1) * (b, topk, topk) -> (b, topk, topk)
    flat_scores = expand_scores.flatten(start_dim=1)  # (b, topk * topk)

    if spines <= 0:
        topk_cs_p, topk_cs_index = fast_topk(flat_scores, topk, dim=-1)  # (b, topk)
    elif spines >= topk:
        spine_idx = (
            torch.arange(topk, dtype=torch.long, device=flat_scores.device) * topk
        ).expand(flat_scores.shape[0], -1)
        topk_cs_index = spine_idx
        topk_cs_p = torch.gather(flat_scores, 1, spine_idx)
    else:
        # Reserve frontier rows 0..spines-1 for their first-drawn children
        # (flat indices 0, k, ..., (spines - 1) * k) so first-child spines reach
        # full depth; fill the remaining k - spines slots by highest path score.
        spine_idx = (
            torch.arange(spines, dtype=torch.long, device=flat_scores.device) * topk
        ).expand(flat_scores.shape[0], -1)
        masked_scores = flat_scores.clone()
        masked_scores.scatter_(1, spine_idx, -1.0)
        rest_p, rest_idx = fast_topk(masked_scores, topk - spines, dim=-1)
        spine_p = torch.gather(flat_scores, 1, spine_idx)
        topk_cs_index = torch.cat([spine_idx, rest_idx], dim=1)
        topk_cs_p = torch.cat([spine_p, rest_p], dim=1)

    topk_index = topk_index.view(-1, topk_sq)
    input_ids = torch.gather(topk_index, 1, topk_cs_index).flatten()

    if hidden_states is not None and hidden_states.shape[0] > 0:
        flat_cs = topk_cs_index.flatten()
        batch_offsets = torch.arange(
            0, hidden_states.shape[0], step=topk, device=flat_cs.device
        )
        selected_input_index = flat_cs // topk + batch_offsets.repeat_interleave(topk)
        hidden_states = hidden_states[selected_input_index]

    tree_info = (
        expand_scores,  # (b, topk, topk)
        topk_index,  # (b, topk * topk)
        topk_cs_index + (topk_sq * (i - 1) + topk),  # (b, topk)
    )
    return input_ids, hidden_states, topk_cs_p, tree_info


def select_top_k_tokens(
    i: int,
    topk_p: torch.Tensor,
    topk_index: torch.Tensor,
    hidden_states: torch.Tensor,
    scores: torch.Tensor,
    topk: int,
    spines: int = 0,
):
    if i == 0:
        return _select_top_k_tokens_first(topk_p, topk_index, hidden_states, topk)
    return _select_top_k_tokens_later(
        i, topk_p, topk_index, hidden_states, scores, topk, spines=spines
    )


def sample_simulated_acc_len(
    simulate_acc_len: float,
    simulate_acc_method: str,
    max_len: int,
    generator: Optional[torch.Generator] = None,
) -> int:
    """Sample a simulated acceptance length in [1, max_len]."""
    if simulate_acc_method == "multinomial":
        simulated_values = torch.normal(
            mean=simulate_acc_len,
            std=1.0,
            size=(1,),
            generator=generator,
            device="cpu",
        )
        # clamp simulated values to be between 1 and max_len
        simulated_values = torch.clamp(simulated_values, min=1.0, max=max_len)
        simulate_acc_len = int(simulated_values.round().item())
    elif simulate_acc_method == "match-expected":
        # multinomial sampling does not match the expected length
        # we keep it for the sake of compatibility of existing tests
        # but it's better to use "match-expected" for the cases that need to
        # match the expected length, One caveat is that this will only sample
        # either round down or round up of the expected length
        simulate_acc_len = max(1.0, min(max_len, simulate_acc_len))
        lower = int(simulate_acc_len // 1)
        upper = lower + 1 if lower < max_len else lower
        if lower == upper:
            simulate_acc_len = lower
        else:
            weight_upper = simulate_acc_len - lower
            weight_lower = 1.0 - weight_upper
            probs = torch.tensor([weight_lower, weight_upper], device="cpu")
            sampled_index = torch.multinomial(probs, num_samples=1, generator=generator)
            simulate_acc_len = lower if sampled_index == 0 else upper
    else:
        raise ValueError(f"Invalid simulate_acc_method: {simulate_acc_method}")
    return int(simulate_acc_len)


class SimulatedAccLenDraw:
    """The draws of sample_simulated_acc_len with fewer host allocations."""

    def __init__(self, simulate_acc_len: float, method: str, max_len: int):
        self._fallback = method != "match-expected"
        self._method = method
        self._acc_len = simulate_acc_len
        self._max_len = max_len
        acc_len = max(1.0, min(max_len, simulate_acc_len))
        self._lower = int(acc_len // 1)
        self._upper = self._lower + 1 if self._lower < max_len else self._lower
        weight_upper = acc_len - self._lower
        self._p0 = np.float32(1.0 - weight_upper)
        self._p1 = np.float32(weight_upper)
        self._q = torch.empty(2, dtype=torch.float32)
        self._q_np = self._q.numpy()

    def acc_len(self, generator: Optional[torch.Generator]) -> int:
        if self._fallback or self._lower == self._upper:
            return sample_simulated_acc_len(
                self._acc_len, self._method, self._max_len, generator=generator
            )
        self._q.exponential_(1, generator=generator)
        if self._p1 == 0.0:
            return self._lower
        if self._p0 == 0.0:
            return self._upper
        q0 = self._q_np[0]
        q1 = self._q_np[1]
        if q0 == 0.0:
            return self._lower
        if q1 == 0.0:
            return self._upper
        if (self._p1 / q1) > (self._p0 / q0):
            return self._upper
        return self._lower


def generate_simulated_accept_index(
    accept_index,
    predict,
    num_correct_drafts,
    candidates,
    target_predict,
    bs,
    spec_steps,
    simulate_acc_len: float = SIMULATE_ACC_LEN,
    simulate_acc_method: str = SIMULATE_ACC_METHOD,
    simulate_acc_token_mode: str = SIMULATE_ACC_TOKEN_MODE,
    generator: Optional[torch.Generator] = None,
):
    use_real_draft_tokens = simulate_acc_token_mode == "real-draft-token"

    assert simulate_acc_len > 0.0
    simulate_acc_len = sample_simulated_acc_len(
        simulate_acc_len, simulate_acc_method, spec_steps + 1, generator=generator
    )

    if _is_cuda and accept_index.is_cuda:
        return simulated_accept(
            accept_indices=accept_index,
            predict_tokens=predict,
            num_correct_drafts=num_correct_drafts,
            candidate_tokens=candidates,
            target_tokens=target_predict,
            width=spec_steps + 1,
            num_accept_tokens=simulate_acc_len,
            real_tokens=use_real_draft_tokens,
        )

    accept_indx_first_col = accept_index[:, 0].view(-1, 1)
    sim_accept_index = torch.full(
        (bs, spec_steps + 1), -1, dtype=torch.int32, device=accept_index.device
    )
    sim_accept_index[:, :simulate_acc_len] = accept_indx_first_col + torch.arange(
        simulate_acc_len, device=accept_index.device
    )
    num_correct_drafts.fill_(simulate_acc_len - 1)

    if not use_real_draft_tokens:
        predict.fill_(100)  # some legit token id
        return sim_accept_index

    # Use the topk=1 draft chain for forced acceptance, then a target-derived bonus.
    if simulate_acc_len > 1:
        draft_node_indices = sim_accept_index[:, : simulate_acc_len - 1].long()
        predict[draft_node_indices] = candidates[:, 1:simulate_acc_len].to(
            dtype=predict.dtype
        )
    bonus_node_indices = sim_accept_index[:, simulate_acc_len - 1].long()
    predict[bonus_node_indices] = target_predict[:, simulate_acc_len - 1].to(
        dtype=predict.dtype
    )
    return sim_accept_index


def generate_simulated_accept_index_device(
    accept_index: torch.Tensor,
    predict: torch.Tensor,
    num_correct_drafts: torch.Tensor,
    candidates: torch.Tensor,
    target_predict: Optional[torch.Tensor],
    bs: int,
    spec_steps: int,
    simulate_acc_len: torch.Tensor,
    simulate_acc_token_mode: str = SIMULATE_ACC_TOKEN_MODE,
) -> torch.Tensor:
    """generate_simulated_accept_index with the drawn length already on the device
    (int64 [1]); static shapes, so a CUDA graph can replay it. Writes the same values
    as the host-length version for the same length."""
    width = spec_steps + 1
    steps = torch.arange(width, device=accept_index.device, dtype=accept_index.dtype)
    accepted = steps.view(1, width) < simulate_acc_len
    sim_accept_index = torch.where(
        accepted,
        accept_index[:, :1] + steps.view(1, width),
        torch.full_like(steps, -1).view(1, width),
    )
    num_correct_drafts.copy_((simulate_acc_len - 1).expand(bs))
    if simulate_acc_token_mode != "real-draft-token":
        predict.fill_(100)  # some legit token id
        return sim_accept_index
    # Chain drafts (topk=1): node b*width + j sits at row b, column j of predict.
    rows = predict.view(bs, width)
    drafted = torch.cat([candidates[:, 1:], candidates[:, -1:]], dim=1).to(rows.dtype)
    rows.copy_(
        torch.where(
            steps < simulate_acc_len - 1,
            drafted,
            torch.where(
                steps == simulate_acc_len - 1, target_predict.to(rows.dtype), rows
            ),
        )
    )
    return sim_accept_index


def load_token_map(token_map_path: str) -> List[int]:
    if not os.path.exists(token_map_path):
        repo_id = os.path.dirname(token_map_path)
        file_name = os.path.basename(token_map_path)

        cache_dir = None
        if envs.SGLANG_USE_MODELSCOPE.get():
            from modelscope.utils.file_utils import get_model_cache_root

            cached_repo_path = os.path.join(get_model_cache_root(), repo_id)
            if os.path.exists(cached_repo_path):
                cache_dir = cached_repo_path

        if cache_dir is None:
            if envs.SGLANG_USE_MODELSCOPE.get():
                from modelscope.hub.snapshot_download import (
                    snapshot_download as download_func,
                )
            else:
                download_func = snapshot_download
            cache_dir = download_func(
                repo_id,
                ignore_patterns=["*.bin", "*.safetensors"],
            )

        token_map_path = os.path.join(cache_dir, file_name)
    hot_token_id = torch.load(token_map_path, weights_only=True)
    return token_ids_from_map(hot_token_id, token_map_path)


def token_ids_from_map(value: Any, source: str) -> torch.Tensor:
    """Token ids of a loaded --speculative-token-map, checked before the int64 cast.

    A cast alone would truncate fractional values (0.9 -> 0) into valid-looking ids.
    Lists are checked element by element in their own Python types, so a float
    such as 65535.999 cannot round to a whole number first and a bool cannot pass
    as 0/1; tensors are checked in their stored dtype. Whole-number floats load.
    """

    def reject(detail: str):
        raise ValueError(
            f"--speculative-token-map {source}: token ids must be integers; {detail}"
        )

    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bool or value.is_complex():
            reject(f"got a {value.dtype} tensor")
        if value.is_floating_point() and not bool(
            (torch.isfinite(value) & (value == value.trunc())).all()
        ):
            reject(f"the {value.dtype} tensor holds values that are not whole numbers")
        if value.is_floating_point():
            _warn_float_token_map(source, str(value.dtype))
        return value.to(torch.int64)
    if not isinstance(value, (list, tuple)):
        reject(f"expected a list or tensor of ids, got {type(value).__name__}")
    for item in value:
        whole = (isinstance(item, int) and not isinstance(item, bool)) or (
            isinstance(item, float) and item.is_integer()
        )
        if not whole:
            reject(f"got {item!r}")
    if any(isinstance(item, float) for item in value):
        _warn_float_token_map(source, "float")
    return torch.tensor([int(item) for item in value], dtype=torch.int64)


def _warn_float_token_map(source: str, dtype: str) -> None:
    logger.warning(
        "--speculative-token-map %s stores token ids as %s; loading them as "
        "integers. Check that the file holds token ids, not counts or scores.",
        source,
        dtype,
    )


@contextmanager
def draft_pp_context():
    # The draft model is one layer and never spans pipeline stages; give it a
    # single-member pp group so it initializes as if pp were off.
    with patch_pipeline_parallel_group(get_self_pp_group()):
        yield


def draft_tp_context(layout: DraftParallelLayout):
    """Enter an already-resolved draft placement from outside any draft scope."""
    if layout.tp_group is None:
        return contextlib.nullcontext()
    tp_context = patch_tensor_parallel_group(layout.tp_group, owns_attention=True)
    if layout.disable_cp:
        return _draft_without_cp(tp_context)
    return tp_context


@contextmanager
def _draft_without_cp(tp_context):
    with (
        tp_context,
        get_parallel().override(
            enable_prefill_cp=False, enable_cp_tp_group_sharing=False
        ),
        disable_cp_strategy(),
    ):
        yield


@contextmanager
def draft_scope(
    layout: DraftParallelLayout,
    *,
    isolate_pp: bool = False,
):
    pp_ctx = draft_pp_context() if isolate_pp else contextlib.nullcontext()
    with pp_ctx, draft_tp_context(layout), draft_model_scope():
        yield


def spec_stage_span(name: str):
    """Profiler span for a coarse speculative-decoding draft stage (``draft`` /
    ``draft_extend``). The target verify forward is covered by the ``step[VERIFY ...]``
    span in ``ModelRunner.forward``.
    """
    return forward_nvtx_range(name)


def move_accept_tokens_to_target_kvcache(
    batch: ScheduleBatch,
    accept_index: torch.Tensor,
    num_correct_drafts: torch.Tensor,
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
):
    """
    Move accepted tokens (drafts + bonus) to the target KV cache.

    Args:
        batch: The batch to run.
        accept_index: The index of the accepted tokens (incl. bonus).
        num_correct_drafts: Per-req count of correct drafts (excludes bonus);
            seq_lens is advanced by ``num_correct_drafts + 1`` to cover the bonus slot.
    """
    bs = len(batch.seq_lens)
    device = batch.seq_lens.device
    # accept_index element count, NOT bs * num_draft_tokens: for topk > 1 the
    # tree exceeds the accepted chain, over-reading accept_index (illegal memory).
    size = bs * accept_index.shape[1]

    # fill_accept_out_cache_loc reads out_cache_loc[accept_index]; -1 sentinel ok.
    maybe_detect_oob(
        accept_index,
        -1,
        batch.out_cache_loc.size(0),
        "spec v2 move_accept_tokens accept_index",
    )

    tgt_cache_loc = torch.zeros(
        size,
        dtype=torch.int64,
        device=device,
    )
    accept_out_cache_loc = torch.zeros(size, dtype=torch.int64, device=device)
    # The targets lead each request's verify window. Read them from that window,
    # not req_to_token: after verify's read-done the scheduler may hand a finished
    # request's row to a new request.
    fill_front_out_cache_loc_func(
        num_correct_drafts + 1,
        batch.out_cache_loc,
        tgt_cache_loc,
    )
    fill_accept_out_cache_loc_func(
        accept_index,
        batch.out_cache_loc,
        accept_out_cache_loc,
        size,
    )
    token_to_kv_pool_allocator.get_kvcache().move_kv_cache(
        tgt_cache_loc, accept_out_cache_loc
    )


class VerifyTrackIndices:
    """The last verify's mamba track indices, for prepare_mamba_track_for_verify to
    reuse while everything they are built from is unchanged."""

    def __init__(self):
        # the tensors themselves: a freed tensor's id can go to a new one
        self._req_pool_indices = self._mapping = self._indices = None
        self._positions = self._versions = None

    def resolve(self, batch: ScheduleBatch) -> torch.Tensor:
        """resolve_verify_track_indices, without its gathers and host-to-device
        copy when the request slots and the ping-pong mapping are the same tensors at
        the same versions, no track position moved and the last indices are unwritten.
        """
        req_pool_indices = batch.req_pool_indices
        mapping = (
            batch.req_to_token_pool.req_index_to_mamba_ping_pong_track_buffer_mapping
        )
        positions = tuple(
            pos if req.kv.mamba_next_track_idx is not None else -1
            for pos, req in zip(
                batch.decode_tracking.positions, batch.reqs, strict=True
            )
        )
        if (
            req_pool_indices is self._req_pool_indices
            and mapping is self._mapping
            and positions == self._positions
            and self._versions is not None
            and _versions(req_pool_indices, mapping, self._indices) == self._versions
        ):
            return self._indices
        indices = resolve_verify_track_indices(batch, positions)
        self._req_pool_indices, self._mapping = req_pool_indices, mapping
        self._indices, self._positions = indices, positions
        self._versions = _versions(req_pool_indices, mapping, indices)
        return indices


def _versions(*tensors: torch.Tensor) -> Optional[tuple[int, ...]]:
    # PyTorch bumps a tensor's version on every in-place write it makes; inference
    # tensors (SGLANG_ENABLE_TORCH_INFERENCE_MODE) have none, so they never match
    if any(t.is_inference() for t in tensors):
        return None
    return tuple(t._version for t in tensors)


# SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS: the verify rounds of this process reuse the last indices.
_VERIFY_TRACK_INDICES: Optional[VerifyTrackIndices] = (
    VerifyTrackIndices()
    if envs.SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS.get()
    else None
)


def prepare_mamba_track_for_verify(batch: ScheduleBatch) -> None:
    """Resolve the scheduled positions on the device just before TARGET_VERIFY.

    Clear the extend mask so only the post-verify commit writes a checkpoint.
    """
    mamba = get_exec().mamba
    if not mamba.enable_mamba_extra_buffer:
        return
    # An idle DP rank can run verify with only padding rows and no plan.
    if (
        not batch.token_to_kv_pool_allocator.state.tracks_decode_state
        or not batch.reqs
        or not mamba.enable_mamba_decode_tracking
    ):
        batch.state_track_metadata = EMPTY_TRACKING
        return
    plan = batch.decode_tracking
    assert plan is not None and len(plan.positions) == len(batch.reqs), (
        "verify requires a tracking plan for the launched rows"
    )
    if _VERIFY_TRACK_INDICES is not None and not mamba.enable_mamba_extra_buffer_lazy:
        indices = _VERIFY_TRACK_INDICES.resolve(batch)
    else:
        indices = resolve_verify_track_indices(batch, plan.positions)
    batch.state_track_metadata = StateTrackMetadata(indices=indices)


def _verify_commit_step_indices(
    *,
    batch: ScheduleBatch,
    accept_index: torch.Tensor,
    accept_lens: torch.Tensor,
    draft_token_num: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Step indices for a post-verify state commit: per req, the tree step of
    the last accepted node (reduces to accept_lens - 1 for topk == 1), and the
    mamba-track interval-crossing step (-1 = no crossing; None when tracking
    is off)."""
    bs = accept_lens.shape[0]
    if accept_index.is_cuda:
        from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
            fused_commit_track_indices,
        )

        track_grid = (
            mamba_track_grid(batch.tree_cache.page_size)
            if batch.mamba_track_indices is not None
            else 0
        )
        return fused_commit_track_indices(
            accept_index,
            accept_lens,
            batch.seq_lens if track_grid > 0 else None,
            draft_token_num,
            track_grid,
        )
    accept_indices_offset = torch.arange(
        0,
        bs * draft_token_num,
        step=draft_token_num,
        dtype=accept_lens.dtype,
        device=accept_lens.device,
    )
    req_idx = torch.arange(bs, dtype=torch.int64, device=accept_lens.device)
    last_correct_step_indices = (
        accept_index[req_idx, (accept_lens - 1).to(torch.int64)] - accept_indices_offset
    )
    if batch.mamba_track_indices is None:
        return last_correct_step_indices, None
    seq_lens_pre_verify = batch.seq_lens
    seq_lens_post_verify = batch.seq_lens + accept_lens
    mamba_track_interval = mamba_track_grid(batch.tree_cache.page_size)
    to_track_mask = (
        seq_lens_pre_verify // mamba_track_interval
        != seq_lens_post_verify // mamba_track_interval
    )
    tracking_point = seq_lens_post_verify // mamba_track_interval * mamba_track_interval
    to_track_ith = torch.clamp(tracking_point - seq_lens_pre_verify - 1, min=0).to(
        torch.int64
    )
    candidate_track_steps = accept_index[req_idx, to_track_ith] - accept_indices_offset
    mamba_steps_to_track = torch.where(
        to_track_mask,
        candidate_track_steps,
        torch.full_like(candidate_track_steps, -1),
    )
    return last_correct_step_indices, mamba_steps_to_track


def commit_mamba_states_after_verify(
    target_worker: TpModelWorker,
    batch: ScheduleBatch,
    accept_lens: torch.Tensor,
    accept_index: torch.Tensor,
    draft_token_num: int,
    prepared_step_indices: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
    state_slots: Optional[ForwardStateSlots] = None,
) -> None:
    """Commit accepted per-step mamba states into the persistent caches.

    During TARGET_VERIFY, hybrid linear attention backends keep per-step
    states in intermediate caches instead of advancing the persistent
    conv/ssm caches. After acceptance, the state of each request's last
    accepted step is committed back, plus the interval-crossing state used
    for prefix-cache tracking (mamba extra_buffer mode).

    Writes ``state_slots``, the verify forward's resolved slots by default, and
    looks up no table: it may run after the scheduler reused a finished row.

    No-op for models without mamba-style state or backends without the
    commit hook.
    """
    model_runner = target_worker.model_runner
    if mambaish_config(model_runner.model_config) is None:
        return
    if batch.forward_mode.is_idle() or accept_index.numel() == 0:
        return

    mamba_pool = model_runner.token_to_kv_pool.layer_router.part_view(STATE_PART)
    bs = accept_lens.shape[0]
    by_request_unit = (
        mamba_pool is not None and mamba_pool.verify_scratch_by_request_unit
    )
    if state_slots is None and by_request_unit:
        state_slots = model_runner.attn_backend.forward_state_slots(
            bs, batch.mamba_track_indices
        )
    src_indices_raw = verify_scratch_source_rows(
        by_request_unit=by_request_unit,
        state_slots=state_slots,
        request_rows=batch.req_pool_indices,
        num_requests=bs,
        request_ids=model_runner.runner_ids.request_ids() if by_request_unit else None,
    )
    # PLE side states keep their own static scratch (refused under unified
    # memory).
    ple_src_indices_raw = verify_scratch_source_rows(
        by_request_unit=False,
        state_slots=state_slots,
        request_rows=batch.req_pool_indices,
        num_requests=bs,
    )
    # `accept_lens` already includes the bonus token (drafts + 1 per req).
    if prepared_step_indices is None:
        last_correct_step_indices, mamba_steps_to_track = _verify_commit_step_indices(
            batch=batch,
            accept_index=accept_index,
            accept_lens=accept_lens,
            draft_token_num=draft_token_num,
        )
    else:
        last_correct_step_indices, mamba_steps_to_track = prepared_step_indices

    built = built_megakernel(model_runner.model)
    if isinstance(built, SupportsRecurrentCommit):
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            commit_ple_states_after_verify,
        )

        if state_slots is None:
            state_slots = model_runner.attn_backend.forward_state_slots(
                bs, batch.mamba_track_indices
            )
        working = state_slots.working[:bs]
        track = None if batch.mamba_track_indices is None else state_slots.track[:bs]
        io = RecurrentCommitIO(
            state_slots=working,
            track_slots=track,
            request_rows=batch.req_pool_indices[:bs],
            accept_lens=accept_lens,
            last_step=last_correct_step_indices,
            track_steps=mamba_steps_to_track,
            draft_token_num=draft_token_num,
            src_indices_raw=src_indices_raw,
        )
        if built.commit_recurrent_state(io):
            commit_ple_states_after_verify(
                model_runner.token_to_kv_pool.layer_router,
                working,
                last_correct_step_indices,
                track,
                mamba_steps_to_track,
                ple_src_indices_raw,
            )
            return

    replay_state_indices = replay_track_indices = None
    if mamba_pool is not None and (
        mamba_pool.replayssm_spec_fold or mamba_pool.replayssm_cache_base is not None
    ):
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            HybridLinearAttnBackend,
            commit_ple_states_after_verify,
        )

        linear_backend = model_runner.attn_backend
        if isinstance(linear_backend, HybridLinearAttnBackend):
            linear_backend = linear_backend.linear_attn_backend

        # Persistent destinations are state slots; a request-scoped ring is
        # indexed by the request units the forward resolved.
        if state_slots is None:
            state_slots = model_runner.attn_backend.forward_state_slots(
                bs, batch.mamba_track_indices
            )
        replay_state_indices = state_slots.working[:bs]
        if batch.mamba_track_indices is not None:
            replay_track_indices = state_slots.track[:bs]

    if mamba_pool is not None and mamba_pool.replayssm_is_mamba2:
        from sglang.kernels.ops.mamba.mamba2_replayssm_spec import (
            commit_mamba2_replayssm_after_verify,
        )
        from sglang.srt.layers.attention.mamba.mamba import mamba2_A_by_layer

        assert src_indices_raw is None
        commit_mamba2_replayssm_after_verify(
            spec_state=mamba_pool.get_speculative_mamba2_params_all_layers(),
            A_by_layer=mamba2_A_by_layer(
                model_runner.model, mamba_pool.mamba_layer_ids
            ),
            state_batch_indices=replay_state_indices,
            last_correct_step_indices=last_correct_step_indices,
            mamba_track_indices=replay_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
        )
        commit_ple_states_after_verify(
            model_runner.token_to_kv_pool.layer_router,
            replay_state_indices,
            last_correct_step_indices,
            replay_track_indices,
            mamba_steps_to_track,
            ple_src_indices_raw,
        )
        return

    # Fold-every-commit: replay the accepted prefix from the ring into
    # `temporal`; the same fold stores the interval-crossing state to the
    # track slot, so no SSM scatter or force-flush is needed here.
    if (
        mamba_pool is not None
        and mamba_pool.replayssm_spec_fold
        and not mamba_pool.replayssm_is_kda
    ):
        from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_fold import (
            commit_gdn_replayssm_fold_after_verify,
        )

        spec_state = mamba_pool.get_speculative_mamba2_params_all_layers()
        commit_gdn_replayssm_fold_after_verify(
            spec_state=spec_state,
            state_batch_indices=replay_state_indices,
            accept_lens=accept_lens,
            last_correct_step_indices=last_correct_step_indices,
            mamba_track_indices=replay_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            src_indices_raw=src_indices_raw,
            null_block_id=-1,
        )
        commit_ple_states_after_verify(
            model_runner.token_to_kv_pool.layer_router,
            replay_state_indices,
            last_correct_step_indices,
            replay_track_indices,
            mamba_steps_to_track,
            ple_src_indices_raw,
        )
        return

    # Circular ReplaySSM (GDN, topk <= 1): the ring owns the SSM state.
    if (
        mamba_pool is not None
        and mamba_pool.replayssm_cache_base is not None
        and not mamba_pool.replayssm_is_kda
    ):
        spec_state = mamba_pool.get_speculative_mamba2_params_all_layers()
        assert state_slots.request_units is not None, (
            "the GDN ring is indexed per request"
        )
        replay_indices = state_slots.request_units[:bs]
        # Advance the request cursors by the accepted count (incl. the bonus
        # token), fold capacity rows into `temporal`, and roll back conv.
        linear_backend.replayssm_dispatcher.commit_after_verify(
            spec_state=spec_state,
            write_pos=mamba_pool.replayssm_spec_write_pos,
            cache_base=mamba_pool.replayssm_cache_base,
            is_flush=mamba_pool.replayssm_is_flush,
            state_batch_indices=replay_state_indices,
            replay_indices=replay_indices,
            accept_lens=accept_lens,
            last_correct_step_indices=last_correct_step_indices,
            max_spec_len=draft_token_num,
            fold_every_commit=spec_state.temporal.dtype != torch.float32,
            mamba_track_indices=replay_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            src_indices_raw=src_indices_raw,
            null_block_id=-1,  # SGLang: valid slots >= 0, padding == -1
        )
        commit_ple_states_after_verify(
            model_runner.token_to_kv_pool.layer_router,
            replay_state_indices,
            last_correct_step_indices,
            replay_track_indices,
            mamba_steps_to_track,
            ple_src_indices_raw,
        )
        return

    # KDA ReplaySSM (fold-every-commit): KDA keeps its own recurrent verify kernel
    # for the OUTPUT, so we replay the accepted window into the fp32 checkpoint
    # (`temporal`) here on commit -- `temporal` is always the current committed
    # state. The draft window's raw inputs were written to the ring during verify
    # by the KDA backend. Gate on the fold flag + is_kda (the cursor tensors are
    # never allocated under fold, so they cannot serve as the signal).
    if (
        mamba_pool is not None
        and mamba_pool.replayssm_spec_fold
        and mamba_pool.replayssm_is_kda
    ):
        spec_state = mamba_pool.get_speculative_mamba2_params_all_layers()
        ring_indices = None
        if mamba_pool.replayssm_request_ring:
            # The ring rows the forward resolved, never the live request table.
            assert state_slots.request_units is not None, (
                "request-scoped ring without rows"
            )
            ring_indices = state_slots.request_units[: replay_state_indices.shape[0]]
        linear_backend.commit_replayssm_after_verify(
            spec_state=spec_state,
            state_batch_indices=replay_state_indices,
            accept_lens=accept_lens,  # incl. bonus token
            last_correct_step_indices=last_correct_step_indices,
            mamba_track_indices=replay_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            src_indices_raw=src_indices_raw,
            null_block_id=-1,  # SGLang: valid slots >= 0, padding == -1
            ring_indices=ring_indices,
            ssm_committed_in_verify=kda_replayssm_verify_commits_in_place(
                draft_token_num
            ),
        )
        return

    attn_backend = model_runner.attn_backend
    if hasattr(attn_backend, "update_mamba_state_after_mtp_verify"):
        attn_backend.update_mamba_state_after_mtp_verify(
            last_correct_step_indices=last_correct_step_indices,
            mamba_track_indices=batch.mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            model=model_runner.model,
            req_pool_indices=batch.req_pool_indices[:bs],
            state_slots=state_slots,
        )


def _gdn_ring_flushes_every_commit(spec_state) -> bool:
    """Whether the lazy cursor rule already empties the ring on every commit: with
    a fixed draft width at least half the ring, each nonempty commit flushes."""
    spec = get_spec()
    num_draft = spec.speculative_num_draft_tokens
    return (
        not spec.speculative_adaptive
        and num_draft is not None
        and 2 * num_draft >= spec_state.replayssm_d.shape[-2]
    )


def gdn_ring_commit_leaves_history(spec_state) -> bool:
    """Whether the circular GDN ring commit can leave accepted tokens in the ring,
    so a forward that reads `temporal` alone must fold them first. Only an fp32
    ring commits lazily."""
    return spec_state.temporal.dtype == torch.float32 and not (
        _gdn_ring_flushes_every_commit(spec_state)
    )


def relayed_commit_state_slots(
    target_worker: TpModelWorker, batch: ScheduleBatch
) -> Optional[ForwardStateSlots]:
    """The slots and request units a PP stage's relayed verify commit uses, resolved
    when it runs: the rows still belong to the batch, but a compaction may have moved
    the slots and units."""
    from sglang.srt.layers.attention.mamba.mamba2_metadata import (
        ForwardStateSlots,
    )

    model_runner = target_worker.model_runner
    if mambaish_config(model_runner.model_config) is None:
        return None
    req_pool = model_runner.req_to_token_pool
    state_ids = model_runner.runner_ids.state_ids(req_pool.state_sub_pool)
    track = batch.mamba_track_indices
    return ForwardStateSlots(
        state_ids.ids(req_pool.get_mamba_indices(batch.req_pool_indices)),
        None if track is None else state_ids.ids(track),
        request_units=model_runner.runner_ids.request_ids().ids(batch.req_pool_indices),
    )


def make_decode_prep_spec_input(
    spec_algo: SpeculativeAlgorithm, device: torch.device | str
) -> Optional[SpecInput]:
    if spec_algo.is_clover():
        from sglang.srt.speculative.clover_info import CloverDraftInput

        return CloverDraftInput.create_idle_input(device=device)
    if spec_algo.uses_block_verify():
        from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2

        return DFlashDraftInputV2.create_idle_input(device=device)
    if spec_algo.is_uno():
        from sglang.srt.speculative.uno_info import (
            UnoDraftInput,
            resolve_uno_forward_width,
        )

        return UnoDraftInput.create_idle_input(
            device=device,
            forward_width=resolve_uno_forward_width(),
        )
    return None


def make_decode_spec_input(
    spec_algo: SpeculativeAlgorithm,
    device: torch.device | str,
    seq_lens: torch.Tensor,
) -> SpecInput:
    from sglang.srt.model_executor.forward_mode import CaptureHiddenMode

    if spec_algo.is_ngram():
        from sglang.srt.speculative.ngram_info import NgramVerifyInput

        return NgramVerifyInput(
            draft_token_num=get_spec().speculative_num_draft_tokens,
            new_seq_lens=seq_lens,
        )
    prep_input = make_decode_prep_spec_input(spec_algo, device)
    if prep_input is not None:
        return prep_input
    capture_hidden_mode = (
        CaptureHiddenMode.NULL if spec_algo.is_standalone() else CaptureHiddenMode.LAST
    )
    if spec_algo.is_frozen_kv_mtp():
        from sglang.srt.speculative.frozen_kv_mtp_info import FrozenKVMTPDraftInput

        return FrozenKVMTPDraftInput(
            capture_hidden_mode=capture_hidden_mode,
            num_tokens_per_req=1,
            num_tokens_for_logprob_per_req=1,
        )
    from sglang.srt.speculative.eagle_info import EagleDraftInput

    return EagleDraftInput(
        capture_hidden_mode=capture_hidden_mode,
        num_tokens_per_req=1,
        num_tokens_for_logprob_per_req=1,
    )


def spec_prepare_for_decode(batch: ScheduleBatch) -> None:
    prep_input = make_decode_prep_spec_input(batch.spec_algorithm, batch.device)
    if prep_input is not None:
        batch.spec_info = prep_input
        prep_input.prepare_for_decode(batch)
    else:
        from sglang.srt.speculative.eagle_utils import eagle_prepare_for_decode

        eagle_prepare_for_decode(batch)


def get_plan_stream(
    device: str,
) -> Tuple[Any, contextlib.AbstractContextManager]:
    if envs.SGLANG_ENABLE_OVERLAP_PLAN_STREAM.get():
        plan_stream = torch.get_device_module(device).Stream()
        plan_stream_ctx = torch.get_device_module(device).stream(plan_stream)
        return plan_stream, plan_stream_ctx
    else:
        return None, contextlib.nullcontext()
