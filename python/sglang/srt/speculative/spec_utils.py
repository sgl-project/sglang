from __future__ import annotations

import contextlib
import logging
import os
import time
from contextlib import contextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, List, Literal, Optional, Tuple

import torch
from huggingface_hub import snapshot_download

from sglang.kernels.ops.sampling import softmax as sampling_softmax
from sglang.kernels.ops.speculative.cache_locs import (
    fill_front_out_cache_loc_func as fill_front_out_cache_loc_func,
)
from sglang.kernels.ops.speculative.cache_locs import (
    generate_draft_decode_kv_indices as generate_draft_decode_kv_indices,
)
from sglang.kernels.ops.speculative.cache_locs import (
    generate_draft_decode_window_kv_indices as generate_draft_decode_window_kv_indices,
)
from sglang.kernels.ops.speculative.eagle import (
    fill_accept_out_cache_loc_func as fill_accept_out_cache_loc_func,
)
from sglang.kernels.ops.speculative.row_argmax import row_argmax
from sglang.srt.arg_groups.overrides import resolving_view
from sglang.srt.configs.draft_parallel import DraftParallelLayout
from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.constrained.base_grammar_backend import GrammarMask
from sglang.srt.distributed.parallel_state import (
    get_self_pp_group,
    patch_pipeline_parallel_group,
    patch_tensor_parallel_group,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear.utils import (
    gdn_ucache_track_snapshots,
    pp_spec_stable_rows_enabled,
)
from sglang.srt.layers.cp.base import disable_cp_strategy
from sglang.srt.managers.schedule_batch import set_mamba_track_indices_from_reqs
from sglang.srt.managers.utils import _async_d2h
from sglang.srt.mem_cache.allocation import (
    assign_req_to_token_pool_func as assign_req_to_token_pool_func,
)
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.router import STATE_PART
from sglang.srt.runtime_context import (
    get_exec,
    get_memory,
    get_parallel,
    get_spec,
    mamba_track_grid,
    max_speculative_num_draft_tokens,
)
from sglang.srt.utils import (
    is_cuda,
    is_hip,
    is_musa,
    is_npu,
    is_xpu,
    next_power_of_2,
)
from sglang.srt.utils.async_probe import maybe_detect_oob
from sglang.srt.utils.common import fast_topk
from sglang.srt.utils.nvtx_utils import profile_range

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_npu = is_npu()
_is_musa = is_musa()
_is_xpu = is_xpu()

if TYPE_CHECKING:
    from sglang.srt.constrained.base_grammar_backend import BaseGrammarObject
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo


if _is_cuda:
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


def fast_sample(
    probs: torch.Tensor,
    num_samples: int = 1,
    *,
    sampling_seed: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
    draft_step: int = 0,
    need_p: bool = True,
):
    """Draw from ``probs`` with the exponential-race form of Gumbel-max.

    When ``sampling_seed`` is provided, derive one exponential variate per
    request, position, draft step, and vocabulary entry with ``murmur_hash32``.
    This makes draft proposals reproducible under batch reordering and CUDA
    graph replay. The midpoint uint32 mapping stays strictly inside ``(0, 1)``,
    avoiding infinite exponential/Gumbel values at either hash endpoint.

    The unseeded path keeps using PyTorch's fast RNG-backed implementation.
    Set ``SGLANG_OPT_USE_GUMBEL_SAMPLE=0`` to make that path fall back to
    ``torch.multinomial``.
    """
    if sampling_seed is not None:
        if positions is None:
            raise ValueError("positions are required for deterministic fast_sample")
        if sampling_seed.shape != positions.shape:
            raise ValueError(
                "sampling_seed and positions must have matching shapes, got "
                f"{sampling_seed.shape} and {positions.shape}"
            )
        if sampling_seed.numel() != probs.shape[0]:
            raise ValueError(
                "sampling_seed must have one value per probability row, got "
                f"{sampling_seed.numel()} seeds for {probs.shape[0]} rows"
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
        salted_seed = sampling_seed + _DRAFT_GUMBEL_SEED_SALT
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
            return probs.gather(1, sample_index), sample_index
        q = torch.empty_like(probs, dtype=torch.float32).exponential_(1.0)
        q.clamp_min_(torch.finfo(torch.float32).tiny)
        scores = probs.float() / q

    if num_samples == 1:
        # row_argmax is FP32-only; the seeded path keeps float64 scores.
        if scores.dtype == torch.float32:
            sample_index = row_argmax(scores).unsqueeze(-1)
        else:
            sample_index = scores.argmax(dim=-1, keepdim=True)
    else:
        sample_index = scores.topk(num_samples, dim=-1).indices
    if not need_p:
        # SGLANG_Q38_SPEC_FEWER_LAUNCHES: the caller drops sample_p; same draw, one gather fewer
        return None, sample_index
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


def sample_draft_proposal(
    next_token_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: Optional[torch.Tensor] = None,
    *,
    sampling_seed: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
    draft_step: int = 0,
):
    """Leviathan draft proposal: q = softmax(logits / T), X ~ q.

    Returns (q, q(X), X). The verify's accept test coin*q(X) < p(X) is unbiased
    only if q is exactly the distribution X was drawn from, so callers must hand
    the returned q (not a recomputed one) to the verify.

    A greedy row (``top_k == 1``) proposes its argmax instead. SamplingParams
    rewrites temperature 0 to ``temperature=1.0, top_k=1``, so T alone cannot
    tell a greedy request from a T=1 one, and sampling a sharp-but-not-
    degenerate distribution proposes a non-argmax token often enough to cost
    real accept length.

    That row's X is then not drawn from the q returned beside it, which the
    unbiasedness argument above otherwise rests on. It stays correct because
    eagle_sample renormalises the target by the same per-row ``top_ks`` before
    the accept test, so a greedy row's p is one-hot: X equal to the target
    argmax accepts (p(X) = 1), any other X rejects (p(X) = 0) and the residual
    (p - q)+ it resamples from is p itself. Both arms commit the target argmax,
    which is what greedy means. Drop that renorm and this stops holding.
    """
    probs = sampling_softmax(next_token_logits, temperatures=temperatures)
    topk_p, topk_index = fast_sample(
        probs,
        num_samples=1,
        sampling_seed=sampling_seed,
        positions=positions,
        draft_step=draft_step,
    )
    if top_ks is not None:
        # Assert rather than skip on a device mismatch: a host-side top_ks would
        # make this correction silently vanish, and the symptom -- draft accept
        # length quietly dropping about 20% -- reads as a model problem, not a
        # plumbing one.
        assert top_ks.device == probs.device, (
            f"top_ks must be on {probs.device} to reach the draft proposal, "
            f"got {top_ks.device}; the caller has to carry the real per-request "
            "top_k, not a host placeholder"
        )
        greedy = (top_ks <= 1).view(-1, 1)
        topk_index = torch.where(greedy, probs.argmax(dim=-1, keepdim=True), topk_index)
        topk_p = probs.gather(1, topk_index)
    return probs, topk_p, topk_index


# Simulate acceptance length for benchmarking purposes
SIMULATE_ACC_LEN = envs.SGLANG_SIMULATE_ACC_LEN.get()  # turn off if < 0
SIMULATE_ACC_METHOD = envs.SGLANG_SIMULATE_ACC_METHOD.get()
SIMULATE_ACC_TOKEN_MODE = envs.SGLANG_SIMULATE_ACC_TOKEN_MODE.get()
_COMMIT_CUDA = envs.SGLANG_Q35MF_COMMIT_CUDA.get()


def check_simulate_acc_token_mode() -> None:
    if SIMULATE_ACC_LEN > 0 and SIMULATE_ACC_TOKEN_MODE not in (
        "fixed",
        "real-draft-token",
    ):
        raise ValueError(
            "Invalid SGLANG_SIMULATE_ACC_TOKEN_MODE "
            f"{SIMULATE_ACC_TOKEN_MODE!r}; expected 'fixed' or 'real-draft-token'."
        )


TREE_TRAVERSE_TIME_THRESHOLD = 1  # TODO: set this properly
TREE_SPEC_KERNEL_AVAILABLE = (
    _is_cuda or _is_musa
)  # This kernel is only available for CUDA and MUSA now


def draft_kv_indices_buffer_width(
    num_seqs: int, topk: int, max_context_len: int
) -> int:
    """Per-step row width of the EAGLE draft-decode kv_indices buffer.

    num_seqs * topk branches each attend up to max_context_len KV slots; the topk
    factor is mandatory -- dropping it under-allocates and overflows the row (#27338, #27460).
    """
    assert num_seqs * topk * max_context_len < 2**31, (
        "kv_indices flat offset would overflow int32; reduce batch/topk/context"
    )
    return num_seqs * topk * max_context_len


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
    tokens, from the storage window layers use (``runner_ids.window_kv_kind``).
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
        kind=runner_ids.window_kv_kind,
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
    if (
        not src.is_translated
        and runner_ids.window_kv_kind == IdSpaceKind.SLIDING_WINDOW
    ):
        # Static pool: the legacy full->swa translate, as the target's window
        # reads apply it.
        for i in range(num_steps):
            row = window_kv_indices[i][:width]
            row.copy_(runner_ids.ids_in(IdSpaceKind.SLIDING_WINDOW, row))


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
):
    topk_sq = topk * topk

    expand_scores = scores.unsqueeze(2) * topk_p.view(-1, topk, topk)
    # (b, topk, 1) * (b, topk, topk) -> (b, topk, topk)

    topk_cs_p, topk_cs_index = fast_topk(
        expand_scores.flatten(start_dim=1), topk, dim=-1
    )  # (b, topk)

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
):
    if i == 0:
        return _select_top_k_tokens_first(topk_p, topk_index, hidden_states, topk)
    return _select_top_k_tokens_later(
        i, topk_p, topk_index, hidden_states, scores, topk
    )


class _SimAccLenStream:
    """Pre-drawn torch.multinomial(probs, 1, generator) outcomes for a 2-way probs:
    on CPU that call is argmax(probs / q) with q = Exp(1) draws of probs' shape, so a
    (block, 2) draw holds the next `block` calls' q in order."""

    def __init__(self, generator: torch.Generator, block: int = 4096):
        self.generator, self.block = generator, block
        self.q, self.pos, self.outcomes = None, block, {}

    def next_index(self, weight_lower: float, weight_upper: float) -> int:
        if self.pos >= self.block:
            self.q = torch.empty((self.block, 2), dtype=torch.float32)
            self.q.exponential_(1, generator=self.generator)
            self.pos, self.outcomes = 0, {}
        out = self.outcomes.get((weight_lower, weight_upper))
        if out is None:
            probs = torch.tensor([weight_lower, weight_upper], dtype=torch.float32)
            out = self.outcomes[(weight_lower, weight_upper)] = (
                torch.div(probs, self.q).argmax(dim=-1).tolist()
            )
        self.pos += 1
        return out[self.pos - 1]


_SIM_PREDRAW = envs.SGLANG_PERFLL_HOST_SIM_PREDRAW.get()
# id(generator) -> (generator, stream or None when the self-check failed)
_SIM_STREAMS: dict = {}


def _sim_stream(generator: torch.Generator, simulate_acc_len: float, max_len: int):
    entry = _SIM_STREAMS.get(id(generator))
    if entry is not None and entry[0] is generator:
        return entry[1]
    # Self-check on copies of the generator: 3 blocks of the stream against 192
    # single draws, outcomes and the generator state after them.
    state = generator.get_state()
    g_ref, g_new = torch.Generator(), torch.Generator()
    g_ref.set_state(state)
    g_new.set_state(state)
    ref = [
        _sample_simulated_acc_len(
            simulate_acc_len, "match-expected", max_len, generator=g_ref
        )
        for _ in range(192)
    ]
    probe = _SimAccLenStream(g_new, block=64)
    new = [
        _sample_simulated_acc_len(
            simulate_acc_len, "match-expected", max_len, stream=probe
        )
        for _ in range(192)
    ]
    ok = ref == new and torch.equal(g_ref.get_state(), g_new.get_state())
    stream = _SimAccLenStream(generator) if ok else None
    _SIM_STREAMS[id(generator)] = (generator, stream)
    logging.getLogger(__name__).info(
        "PERF-LL host: SIM_PREDRAW %s", "on" if ok else "off (self-check differs)"
    )
    return stream


def sample_simulated_acc_len(
    simulate_acc_len: float,
    simulate_acc_method: str,
    max_len: int,
    generator: Optional[torch.Generator] = None,
) -> int:
    """Sample a simulated acceptance length in [1, max_len]."""
    stream = None
    if (
        _SIM_PREDRAW
        and simulate_acc_method == "match-expected"
        and generator is not None
    ):
        stream = _sim_stream(generator, simulate_acc_len, max_len)
    return _sample_simulated_acc_len(
        simulate_acc_len, simulate_acc_method, max_len, generator, stream
    )


def _sample_simulated_acc_len(
    simulate_acc_len: float,
    simulate_acc_method: str,
    max_len: int,
    generator: Optional[torch.Generator] = None,
    stream: Optional[_SimAccLenStream] = None,
) -> int:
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
            if stream is not None:
                sampled_index = stream.next_index(weight_lower, weight_upper)
            else:
                probs = torch.tensor([weight_lower, weight_upper], device="cpu")
                sampled_index = torch.multinomial(
                    probs, num_samples=1, generator=generator
                )
            simulate_acc_len = lower if sampled_index == 0 else upper
    else:
        raise ValueError(f"Invalid simulate_acc_method: {simulate_acc_method}")
    return int(simulate_acc_len)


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


def traverse_tree(
    retrieve_next_token: torch.Tensor,
    retrieve_next_sibling: torch.Tensor,
    draft_tokens: torch.Tensor,
    grammar: BaseGrammarObject,
    allocate_token_bitmask: torch.Tensor,
    vocab_size: Optional[int] = None,
):
    """
    Traverse the tree constructed by the draft model to generate the logits mask.
    """
    assert (
        retrieve_next_token.shape == retrieve_next_sibling.shape == draft_tokens.shape
    )

    def dfs(
        curr: int,
        retrieve_next_token: torch.Tensor,
        retrieve_next_sibling: torch.Tensor,
        parent_pos: int,
    ):
        if curr == 0:
            # the first token generated by the target model, and thus it is always
            # accepted from the previous iteration
            is_accepted = True
        else:
            parent_bitmask = allocate_token_bitmask[parent_pos]
            current_token = draft_tokens[curr]
            if vocab_size and current_token >= vocab_size:
                is_accepted = False
            else:
                # 32 boolean bitmask values are packed into 32-bit integers
                is_accepted = (
                    parent_bitmask[current_token // 32] & (1 << (current_token % 32))
                ) != 0

        if is_accepted:
            if curr != 0:
                # Accept the current token
                grammar.accept_token(int(draft_tokens[curr]))
            if not grammar.is_terminated():
                # Generate the bitmask for the current token
                grammar.fill_vocab_mask(allocate_token_bitmask, curr)
                if retrieve_next_token[curr] != -1:
                    # Visit the child node
                    dfs(
                        int(retrieve_next_token[curr]),
                        retrieve_next_token,
                        retrieve_next_sibling,
                        curr,
                    )

            if curr != 0:
                # Rollback the current token
                grammar.rollback(1)

        if retrieve_next_sibling[curr] != -1:
            # Visit the sibling node
            dfs(
                int(retrieve_next_sibling[curr]),
                retrieve_next_token,
                retrieve_next_sibling,
                parent_pos,
            )

    dfs(0, retrieve_next_token, retrieve_next_sibling, -1)


def generate_token_bitmask(
    reqs: List[Req],
    retrieve_next_token_cpu: torch.Tensor,
    retrieve_next_sibling_cpu: torch.Tensor,
    draft_tokens_cpu: torch.Tensor,
    vocab_size: int,
) -> Tuple[Optional[torch.Tensor], Optional[BaseGrammarObject]]:
    """
    Generate the logit mask for structured output.
    Draft model's token can be either valid or invalid with respect to the grammar.
    We need to perform DFS to
    1. figure out which tokens are accepted by the grammar.
    2. if so, what is the corresponding logit mask.
    """

    num_draft_tokens = draft_tokens_cpu.shape[-1]

    allocate_token_bitmask = None
    assert len(reqs) == retrieve_next_token_cpu.shape[0]
    grammar = None
    for i, req in enumerate(reqs):
        if req.grammar is not None:
            if allocate_token_bitmask is None:
                allocate_token_bitmask = req.grammar.allocate_vocab_mask(
                    vocab_size=vocab_size,
                    batch_size=draft_tokens_cpu.numel(),
                    device="cpu",
                )
            grammar = req.grammar
            s = time.perf_counter()
            traverse_tree(
                retrieve_next_token_cpu[i],
                retrieve_next_sibling_cpu[i],
                draft_tokens_cpu[i],
                req.grammar,
                allocate_token_bitmask[
                    i * num_draft_tokens : (i + 1) * num_draft_tokens
                ],
                vocab_size=vocab_size,
            )
            tree_traverse_time = time.perf_counter() - s
            if tree_traverse_time > TREE_TRAVERSE_TIME_THRESHOLD:
                logger.warning(
                    f"Bit mask generation took {tree_traverse_time} seconds with "
                    f"grammar: {req.grammar}"
                )

    return allocate_token_bitmask, grammar


class GrammarTree:
    """The verify tree the grammar bitmask is built over, on the host.

    ``from_device`` starts an async copy, so build it before the target verify
    launch; ``from_host`` is for algorithms that build the tree there (NGRAM).
    """

    def __init__(self, host: Tuple[torch.Tensor, ...], done_event):
        self._host = host
        self._done = done_event

    @classmethod
    def from_device(
        cls,
        retrieve_next_token: torch.Tensor,
        retrieve_next_sibling: torch.Tensor,
        draft_token: torch.Tensor,
    ) -> GrammarTree:
        tensors = (retrieve_next_token, retrieve_next_sibling, draft_token)
        host = tuple(_async_d2h(t) for t in tensors)
        # Sources may be mixed -- an algorithm can synthesize part of the tree on
        # the host -- so the event has to key off whichever one is on device.
        device = next((t.device for t in tensors if t.device.type != "cpu"), None)
        if device is None:
            return cls(host, None)
        done = torch.get_device_module(device).Event()
        done.record()
        return cls(host, done)

    @classmethod
    def from_host(
        cls,
        retrieve_next_token: torch.Tensor,
        retrieve_next_sibling: torch.Tensor,
        draft_token: torch.Tensor,
    ) -> GrammarTree:
        return cls((retrieve_next_token, retrieve_next_sibling, draft_token), None)

    @classmethod
    def from_linear_chain(cls, verify_ids_2d: torch.Tensor) -> GrammarTree:
        """Degenerate tree for chain-verify algorithms: node i's only child is i + 1.

        ``verify_ids_2d`` is (bs, chain_len) with column 0 the already-committed
        token, so mask rows line up with the target's logits rows one-for-one.
        Only the ids need a copy; the links are fixed by the shape.
        """
        bs, chain_len = verify_ids_2d.shape
        next_token = torch.full((bs, chain_len), -1, dtype=torch.int64)
        next_token[:, :-1] = torch.arange(1, chain_len, dtype=torch.int64)
        next_sibling = torch.full((bs, chain_len), -1, dtype=torch.int64)
        return cls.from_device(next_token, next_sibling, verify_ids_2d)

    def resolve(self) -> Tuple[torch.Tensor, ...]:
        if self._done is not None:
            self._done.synchronize()
        return self._host


def build_grammar_vocab_mask(
    *,
    reqs: List[Req],
    tree: GrammarTree,
    sampling_info: SamplingBatchInfo,
    device,
    barrier: Optional[Callable[[], None]],
) -> Optional[GrammarMask]:
    """Build the constrained-decoding bitmask over a verify tree and stage it on device.

    Call it after the target verify launch -- every step here is host work, so it all
    overlaps that forward. ``barrier`` advances the previous batch's FSM over its
    committed tokens, which the traversal then reads, so it has to run first.
    """
    if barrier is not None:
        barrier()
    vocab_mask, grammar = generate_token_bitmask(
        reqs,
        *tree.resolve(),
        sampling_info.vocab_size,
    )
    if vocab_mask is None:
        return None

    # non_blocking is safe: the bitmask is pinned (see xgrammar_backend), and stream
    # order keeps the copy ahead of the sampler's apply_vocab_mask.
    vocab_mask = vocab_mask.to(device, non_blocking=True)
    # Otherwise the extend stage's leftover mask is applied instead.
    sampling_info.grammar_mask = None
    return GrammarMask(grammar, vocab_mask)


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
    return torch.tensor(hot_token_id, dtype=torch.int64)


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


def spec_stage_span(name: str):
    """Profiler span for a coarse speculative-decoding stage (``draft`` /
    ``draft_extend`` / ``verify``).
    """
    return profile_range(name)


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
        self._lazy_logged = False

    def set_from_reqs(self, batch: ScheduleBatch, track_positions=None) -> None:
        """set_mamba_track_indices_from_reqs, without its gathers and host-to-device
        copy when the request slots and the ping-pong mapping are the same tensors at
        the same versions, no track position moved and the last indices are unwritten.
        track_positions (GLUE2 SGLANG_Q38_N3B_LAZY): the lazy spec track plan; the key then
        also holds which requests have no next track slot (those rows are written -1).
        """
        req_pool_indices = batch.req_pool_indices
        mapping = (
            batch.req_to_token_pool.req_index_to_mamba_ping_pong_track_buffer_mapping
        )
        if track_positions is None:
            positions = tuple(req.kv.mamba_next_track_idx for req in batch.reqs)
        else:
            positions = (tuple(track_positions),
                         tuple(req.kv.mamba_next_track_idx is None for req in batch.reqs))
        if (
            req_pool_indices is self._req_pool_indices
            and mapping is self._mapping
            and positions == self._positions
            and self._versions is not None
            and _versions(req_pool_indices, mapping, self._indices) == self._versions
        ):
            batch.mamba_track_buffer_indices = (
                [0 if p is None else p for p in positions]
                if track_positions is None
                else list(track_positions)
            )
            batch.mamba_track_indices = self._indices
            if track_positions is not None and not self._lazy_logged:
                self._lazy_logged = True
                logger.info("GLUE2 N3B_LAZY engaged: verify track indices reused (bs %d)", len(batch.reqs))
            return
        set_mamba_track_indices_from_reqs(batch, track_positions)
        self._req_pool_indices, self._mapping = req_pool_indices, mapping
        self._indices, self._positions = batch.mamba_track_indices, positions
        self._versions = _versions(req_pool_indices, mapping, self._indices)


def _versions(*tensors: torch.Tensor) -> Optional[tuple[int, ...]]:
    # PyTorch bumps a tensor's version on every in-place write it makes; inference
    # tensors (SGLANG_ENABLE_TORCH_INFERENCE_MODE) have none, so they never match
    if any(t.is_inference() for t in tensors):
        return None
    return tuple(t._version for t in tensors)


# GLUE2 SGLANG_Q38_N3B_LAZY (read per call; q38_ab key): N3B's reuse also under the lazy spec track plan
_N3B_LAZY = os.environ.get("SGLANG_Q38_N3B_LAZY", "0") == "1"
# SGLANG_Q35MF_MKH_N3B: the verify rounds of this process reuse the last indices.
_VERIFY_TRACK_INDICES: Optional[VerifyTrackIndices] = (
    VerifyTrackIndices() if envs.SGLANG_Q35MF_MKH_N3B.get() else None
)


def prepare_mamba_track_for_verify(batch: ScheduleBatch) -> None:
    """Rebuild mamba track indices from reqs before a TARGET_VERIFY forward.

    Spec batches skip the refresh in prepare_for_decode, and filter/merge
    null these fields, so they must be rebuilt right before verify. Clearing
    the mask also keeps a stale extend-time mask from triggering in-forward
    tracking during TARGET_VERIFY; tracking is done in
    commit_mamba_states_after_verify instead.

    Lazy: gather the positions planned by mamba_lazy_spec_prepare. Runs
    inside forward isolation, so it must not mutate req/pool state.
    """
    if get_memory().radix_cache_skip_decode_insert or (
        get_exec().mamba.enable_gdn_replayssm_ucache
        and not gdn_ucache_track_snapshots()
    ):
        # The u-cache checkpoint lags its ring window: without track snapshots no
        # decode-time state may reach the tree, only the extend-time track slots.
        batch.mamba_track_indices = batch.mamba_track_mask = None
        return
    if not get_exec().mamba.enable_mamba_extra_buffer:
        return
    track_positions = None
    if get_exec().mamba.enable_mamba_extra_buffer_lazy:
        track_positions = batch.mamba_lazy_spec_track_positions_cpu
        assert track_positions is not None and len(track_positions) == len(
            batch.reqs
        ), (
            "lazy spec verify without a track plan: mamba_lazy_spec_prepare "
            "must run in prepare_for_decode for every spec decode iteration"
        )
    if track_positions is None and _VERIFY_TRACK_INDICES is not None:
        _VERIFY_TRACK_INDICES.set_from_reqs(batch)
    elif _N3B_LAZY and _VERIFY_TRACK_INDICES is not None:
        _VERIFY_TRACK_INDICES.set_from_reqs(batch, track_positions)
    else:
        set_mamba_track_indices_from_reqs(batch, track_positions)
    batch.mamba_track_mask = None
    batch.mamba_track_seqlens = None
    batch.mamba_prefill_track_mask_cpu = None
    batch.mamba_track_seqlens_cpu = None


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


# SGLANG_Q38_DRAFT_GLUE: EAGLE v2 arms the eager mamba commit onto a lowest-priority side
# stream (the post-verify graphs' side commit, which DP attention disables) and joins it
# after the draft extend; the draft model reads none of the committed state.
_DRAFT_GLUE_DELAY_CYCLES = int(os.environ.get("SGLANG_Q38_DRAFT_GLUE_DEBUG_DELAY_CYCLES", "0"))
_side_commit = None


def arm_side_mamba_commit() -> None:
    global _side_commit
    if _side_commit is None:
        _side_commit = SimpleNamespace(
            stream=torch.cuda.Stream(priority=0), done=torch.cuda.Event(), armed=False,
            pending=False,
        )
        logger.info(
            "Q38_DRAFT_GLUE side mamba commit: side priority %d, forward priority %d, delay %d cycles",
            _side_commit.stream.priority, torch.cuda.current_stream().priority,
            _DRAFT_GLUE_DELAY_CYCLES,
        )
    _side_commit.armed = True


def join_side_mamba_commit() -> None:
    s = _side_commit
    if s is None:
        return
    s.armed = False
    if s.pending:
        torch.cuda.current_stream().wait_event(s.done)
        s.pending = False


def commit_mamba_states_after_verify(
    target_worker: TpModelWorker,
    batch: ScheduleBatch,
    accept_lens: torch.Tensor,
    accept_index: torch.Tensor,
    draft_token_num: int,
    prepared_step_indices: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
) -> None:
    """Commit accepted per-step mamba states into the persistent caches.

    During TARGET_VERIFY, hybrid linear attention backends keep per-step
    states in intermediate caches instead of advancing the persistent
    conv/ssm caches. After acceptance, the state of each request's last
    accepted step is committed back, plus the interval-crossing state used
    for prefix-cache tracking (mamba extra_buffer mode).

    No-op for models without mamba-style state or backends without the
    commit hook.
    """
    model_runner = target_worker.model_runner
    if mambaish_config(model_runner.model_config) is None:
        return

    # ReplaySSM spec-verify path (Part B of #28511): the accepted drafts already
    # live in the per-slot circular ring (written during verify). Instead of
    # scattering an intermediate full SSM state into `temporal`, advance the
    # block-keyed cursors by the accepted count (the ring owns the SSM state; the
    # verify/flush kernel folds it into `temporal` periodically). The CONV state
    # still needs its usual accept-rollback, so we keep the conv-window scatter and
    # skip only the SSM scatter. GDN-only + linear-chain (topk<=1) -- the runtime
    # ring is allocated only then; KDA never allocates the cursors.
    req_pool = model_runner.req_to_token_pool
    mamba_pool = model_runner.token_to_kv_pool.layer_router.part_view(STATE_PART)
    bs = accept_lens.shape[0]
    src_indices_raw = (
        batch.req_pool_indices[:bs] if pp_spec_stable_rows_enabled() else None
    )

    # Fold-every-commit: replay the accepted prefix from the ring into
    # `temporal`; the same fold stores the interval-crossing state to the
    # track slot, so no SSM scatter or force-flush is needed here.
    if (
        mamba_pool is not None
        and mamba_pool.replayssm_spec_fold
        and not mamba_pool.replayssm_is_kda
    ):
        if batch.forward_mode.is_idle() or accept_index.numel() == 0:
            return
        from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_fold import (
            commit_gdn_replayssm_fold_after_verify,
        )

        spec_state = mamba_pool.get_speculative_mamba2_params_all_layers()
        state_batch_indices = req_pool.get_mamba_indices(batch.req_pool_indices)
        if prepared_step_indices is None:
            last_correct_step_indices, mamba_steps_to_track = (
                _verify_commit_step_indices(
                    batch=batch,
                    accept_index=accept_index,
                    accept_lens=accept_lens,
                    draft_token_num=draft_token_num,
                )
            )
        else:
            last_correct_step_indices, mamba_steps_to_track = prepared_step_indices
        commit_gdn_replayssm_fold_after_verify(
            spec_state=spec_state,
            state_batch_indices=state_batch_indices,
            accept_lens=accept_lens,
            last_correct_step_indices=last_correct_step_indices,
            mamba_track_indices=batch.mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            src_indices_raw=src_indices_raw,
            null_block_id=-1,
        )
        return

    if (
        mamba_pool is not None
        and mamba_pool.replayssm_cache_base is not None
        and not mamba_pool.replayssm_is_kda
    ):
        if batch.forward_mode.is_idle() or accept_index.numel() == 0:
            return
        from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
            commit_gdn_replayssm_circular,
            commit_gdn_replayssm_spec,
        )
        from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
            fused_conv_window_scatter_with_mask,
        )

        spec_state = mamba_pool.get_speculative_mamba2_params_all_layers()
        state_batch_indices = req_pool.get_mamba_indices(batch.req_pool_indices)
        replay_indices = batch.req_pool_indices
        if prepared_step_indices is None:
            last_correct_step_indices, mamba_steps_to_track = (
                _verify_commit_step_indices(
                    batch=batch,
                    accept_index=accept_index,
                    accept_lens=accept_lens,
                    draft_token_num=draft_token_num,
                )
            )
        else:
            last_correct_step_indices, mamba_steps_to_track = prepared_step_indices
        # Advance the per-request circular cursors by the accepted count (incl. the
        # bonus token). max_cache_len = ring length L = replayssm_d.shape[-2].
        commit_gdn_replayssm_spec(
            write_pos=mamba_pool.replayssm_spec_write_pos,
            cache_base=mamba_pool.replayssm_cache_base,
            is_flush=mamba_pool.replayssm_is_flush,
            num_accepted=accept_lens,  # [bs], includes the bonus token
            replay_indices=replay_indices,
            max_cache_len=spec_state.replayssm_d.shape[-2],
            max_spec_len=draft_token_num,
            fold_every_commit=spec_state.temporal.dtype != torch.float32,
            null_block_id=-1,  # SGLang: valid slots >= 0, padding == -1
        )
        # Capacity rows fold all layers in one launch; track rows snapshot the
        # exact crossing state without disturbing the active circular history.
        commit_gdn_replayssm_circular(
            checkpoint_state=spec_state.temporal,
            d_cache=spec_state.replayssm_d,
            k_cache=spec_state.replayssm_k,
            g_cache=spec_state.replayssm_g,
            d_residual_cache=spec_state.replayssm_rawv,
            k_residual_cache=spec_state.replayssm_rawk,
            state_batch_indices=state_batch_indices,
            replay_indices=replay_indices,
            write_pos=mamba_pool.replayssm_spec_write_pos,
            cache_base=mamba_pool.replayssm_cache_base,
            is_flush=mamba_pool.replayssm_is_flush,
            accept_lens=accept_lens,
            mamba_track_indices=batch.mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            null_block_id=-1,
            use_cuda=_COMMIT_CUDA,
        )
        # Roll back active conv state and snapshot its interval-crossing window.
        fused_conv_window_scatter_with_mask(
            spec_state.conv[0],
            spec_state.intermediate_conv_window[0],
            state_batch_indices,
            last_correct_step_indices,
            src_indices_raw,
        )
        if batch.mamba_track_indices is not None:
            fused_conv_window_scatter_with_mask(
                spec_state.conv[0],
                spec_state.intermediate_conv_window[0],
                batch.mamba_track_indices,
                mamba_steps_to_track,
                src_indices_raw,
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
        if batch.forward_mode.is_idle() or accept_index.numel() == 0:
            return
        from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import (
            commit_kda_replayssm_after_verify,
        )

        spec_state = mamba_pool.get_speculative_mamba2_params_all_layers()
        state_batch_indices = req_pool.get_mamba_indices(batch.req_pool_indices)
        accept_indices_offset = torch.arange(
            0,
            bs * draft_token_num,
            step=draft_token_num,
            dtype=accept_lens.dtype,
            device=accept_lens.device,
        )
        req_idx = torch.arange(bs, dtype=torch.int64, device=accept_lens.device)
        last_correct_step_indices = (
            accept_index[req_idx, (accept_lens - 1).to(torch.int64)]
            - accept_indices_offset
        )
        # extra_buffer: the interval-crossing step whose state must snapshot into
        # the track ping-pong slot (mirrors the regular commit's
        # mamba_steps_to_track); commit_kda_replayssm_spec folds it in one pass, so
        # `temporal` stays current and no device-side force-flush is needed.
        mamba_track_indices = batch.mamba_track_indices
        mamba_steps_to_track = None
        if mamba_track_indices is not None:
            ti = mamba_track_grid(batch.tree_cache.page_size)
            seq_pre = batch.seq_lens
            seq_post = batch.seq_lens + accept_lens
            to_track_mask = seq_pre // ti != seq_post // ti
            tracking_point = seq_post // ti * ti
            to_track_ith = torch.clamp(tracking_point - seq_pre - 1, min=0).to(
                torch.int64
            )
            candidate = accept_index[req_idx, to_track_ith] - accept_indices_offset
            mamba_steps_to_track = torch.where(
                to_track_mask, candidate, torch.full_like(candidate, -1)
            )
        commit_kda_replayssm_after_verify(
            spec_state=spec_state,
            state_batch_indices=state_batch_indices,
            accept_lens=accept_lens,  # incl. bonus token
            last_correct_step_indices=last_correct_step_indices,
            mamba_track_indices=mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            src_indices_raw=src_indices_raw,
            null_block_id=-1,  # SGLang: valid slots >= 0, padding == -1
        )
        return

    attn_backend = model_runner.attn_backend

    # `accept_lens` already includes the bonus token (drafts + 1 per req).
    if not batch.forward_mode.is_idle() and accept_index.numel() > 0:
        if prepared_step_indices is None:
            last_correct_step_indices, mamba_steps_to_track = (
                _verify_commit_step_indices(
                    batch=batch,
                    accept_index=accept_index,
                    accept_lens=accept_lens,
                    draft_token_num=draft_token_num,
                )
            )
        else:
            last_correct_step_indices, mamba_steps_to_track = prepared_step_indices

        if hasattr(attn_backend, "update_mamba_state_after_mtp_verify"):
            commit = lambda: attn_backend.update_mamba_state_after_mtp_verify(
                last_correct_step_indices=last_correct_step_indices,
                mamba_track_indices=batch.mamba_track_indices,
                mamba_steps_to_track=mamba_steps_to_track,
                model=model_runner.model,
                req_pool_indices=batch.req_pool_indices[:bs],
            )
            side = _side_commit
            if side is None or not side.armed or torch.cuda.is_current_stream_capturing():
                return commit()
            side.stream.wait_stream(torch.cuda.current_stream())
            # main-stream tensors the side stream reads: no reuse before it has run
            for t in (last_correct_step_indices, mamba_steps_to_track,
                      batch.mamba_track_indices, batch.req_pool_indices):
                if t is not None:
                    t.record_stream(side.stream)
            with torch.cuda.stream(side.stream):
                if _DRAFT_GLUE_DELAY_CYCLES:
                    torch.cuda._sleep(_DRAFT_GLUE_DELAY_CYCLES)
                commit()
            side.done.record(side.stream)
            side.pending = True


def spec_prepare_for_decode(batch: ScheduleBatch) -> None:
    """eagle/ngram share a stateless free function; dflash keeps stateful
    prep on its draft input -- the dispatcher routes.
    """
    if (
        get_exec().mamba.enable_mamba_extra_buffer_lazy
        and not get_memory().radix_cache_skip_decode_insert
        and not (
            get_exec().mamba.enable_gdn_replayssm_ucache
            and not gdn_ucache_track_snapshots()
        )
    ):
        # Scheduler phase (outside forward isolation).
        batch.mamba_lazy_spec_prepare(
            mamba_track_grid(batch.tree_cache.page_size),
            max_speculative_num_draft_tokens(),
        )
    if batch.spec_algorithm.is_dflash_family():
        batch.spec_info.prepare_for_decode(batch)
    elif batch.spec_algorithm.is_uno():
        from sglang.srt.speculative.uno_info import UnoDraftInput

        if not isinstance(batch.spec_info, UnoDraftInput):
            raise RuntimeError("UNO decode preparation requires UnoDraftInput")
        batch.spec_info.prepare_for_decode(batch)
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
