"""One-sample exponential race (Gumbel-max) over ``probs`` rows in two launches.

Replaces exponential_ / clamp / divide / argmax / gather (and the greedy-row argmax /
where / gather) of the unseeded draft proposal path: the PyTorch argmax reduces
a row with too little parallelism at vocabulary widths, and each of the other ops
is its own kernel in graph replay.

The variates come from philox keyed by the default CUDA generator's seed (all 64
bits), with counter words (column, row, draw lo, draw hi). An eager draw reserves
its draw number from the generator's offset, so ``torch.cuda.manual_seed`` and
``torch.cuda.set_rng_state`` govern it exactly like ``exponential_``. A graph
replay runs no host code, so captured draws take their number from a per-device
counter that the finalize kernel advances; the top bit of the draw word keeps
those numbers apart from reserved offsets. Every TP rank draws the same variates.
"""

from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl

_BLOCK = 8192
_TINY = 1.1754943508222875e-38
# One philox counter block per row and column; reserving 4 keeps the offset a
# multiple of 4, as PyTorch's own philox ops do.
_OFFSET_STEP = 4

# [key, draw counter] (int64) read by captured draws, one per device. Reseeding
# rewrites it in place (captured graphs hold its address) and restarts the counter.
_GRAPH_STATE: Dict[int, torch.Tensor] = {}
_GRAPH_SEED: Dict[int, int] = {}


def _as_int64(seed: int) -> int:
    return seed - (1 << 64) if seed >= 1 << 63 else seed


def _rekey(index: int, seed: int) -> None:
    _GRAPH_STATE[index].copy_(torch.tensor([_as_int64(seed), 0], dtype=torch.int64))
    _GRAPH_SEED[index] = seed


def reset_rng_state() -> None:
    """Re-key every device's captured-draw counter from its default generator and
    restart it. ``set_random_seed`` calls this, so a reseed reaches graph replays."""
    for index in _GRAPH_STATE:
        _rekey(index, torch.cuda.default_generators[index].initial_seed())


def _draw_rng(device: torch.device) -> Tuple[Optional[torch.Tensor], int, int]:
    """``(graph_state, key, draw)`` for one draw.

    Eager: ``graph_state`` is None and ``(key, draw)`` are the generator's seed and
    a freshly reserved offset. Under capture: the kernels read and advance
    ``graph_state`` instead.
    """
    index = device.index if device.index is not None else torch.cuda.current_device()
    if torch.cuda.is_current_stream_capturing():
        state = _GRAPH_STATE.get(index)
        if state is None:
            # Captured before any eager draw: a per-replay key from the generator.
            state = torch.randint(0, 2**62, (2,), dtype=torch.int64, device=device)
        return state, 0, 0
    generator = torch.cuda.default_generators[index]
    seed = generator.initial_seed()
    if index not in _GRAPH_STATE:
        _GRAPH_STATE[index] = torch.empty(2, dtype=torch.int64, device=device)
        _rekey(index, seed)
    elif _GRAPH_SEED[index] != seed:
        _rekey(index, seed)
    offset = generator.get_offset()
    generator.set_offset(offset + _OFFSET_STEP)
    return None, _as_int64(seed), offset


@triton.jit
def race_scores(
    p,
    mask,
    row,
    cols,
    top_ks,
    rng_state,
    rng_key,
    rng_draw,
    HAS_TOP_KS: tl.constexpr,
    RNG_ON_DEVICE: tl.constexpr,
    TINY: tl.constexpr,
):
    """Race scores ``p / E`` (``p`` itself on a greedy row); NaNs and masked
    columns score -1 so they never win."""
    greedy = False
    if HAS_TOP_KS:
        greedy = tl.load(top_ks + row) <= 1
    if greedy:
        scores = p
    else:
        if RNG_ON_DEVICE:
            key = tl.load(rng_state)
            draw = tl.load(rng_state + 1)
            draw_hi = ((draw >> 32) & 0x7FFFFFFF) | 0x80000000
        else:
            key = rng_key.to(tl.int64)
            draw = rng_draw.to(tl.int64)
            draw_hi = (draw >> 32) & 0x7FFFFFFF
        zero = cols * 0
        r, _, _, _ = tl.random.philox(
            key,
            cols.to(tl.uint32),
            (zero + row).to(tl.uint32),
            (zero + (draw & 0xFFFFFFFF)).to(tl.uint32),
            (zero + draw_hi).to(tl.uint32),
        )
        u = tl.random.uint_to_uniform_float(r)
        scores = p / tl.maximum(-tl.log(tl.maximum(u, TINY)), TINY)
    return tl.where(mask & (scores == scores), scores, -1.0)


@triton.jit(do_not_specialize=["rng_key", "rng_draw"])
def _race_partial_kernel(
    probs,
    probs_row_stride,
    rng_state,
    rng_key,
    rng_draw,
    top_ks,
    partial_vals,
    partial_indices,
    vocab_size,
    num_splits: tl.constexpr,
    HAS_TOP_KS: tl.constexpr,
    RNG_ON_DEVICE: tl.constexpr,
    BLOCK: tl.constexpr,
    TINY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    offsets = split * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < vocab_size
    p = tl.load(probs + row * probs_row_stride + offsets, mask=mask, other=0.0).to(
        tl.float32
    )
    scores = race_scores(
        p,
        mask,
        row,
        offsets,
        top_ks,
        rng_state,
        rng_key,
        rng_draw,
        HAS_TOP_KS,
        RNG_ON_DEVICE,
        TINY,
    )
    best = tl.max(scores, axis=0)
    index = tl.argmax(scores, axis=0)
    out = row * num_splits + split
    tl.store(partial_vals + out, best)
    tl.store(partial_indices + out, split * BLOCK + index)


@triton.jit
def _race_finalize_kernel(
    probs,
    probs_row_stride,
    partial_vals,
    partial_indices,
    sample_p,
    sample_index,
    rng_state,
    positions,
    draft_tokens,
    draft_tokens_stride,
    draft_token_column,
    num_splits: tl.constexpr,
    ADVANCE_DRAW: tl.constexpr,
    ADVANCE_POSITIONS: tl.constexpr,
    WRITE_DRAFT_TOKEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    vals = tl.load(
        partial_vals + row * num_splits + offsets,
        mask=offsets < num_splits,
        other=-float("inf"),
    )
    split = tl.argmax(vals, axis=0)
    index = tl.load(partial_indices + row * num_splits + split).to(tl.int64)
    tl.store(sample_index + row, index)
    tl.store(sample_p + row, tl.load(probs + row * probs_row_stride + index))
    if WRITE_DRAFT_TOKEN:
        tl.store(draft_tokens + row * draft_tokens_stride + draft_token_column, index)
    if ADVANCE_POSITIONS:
        tl.store(positions + row, tl.load(positions + row) + 1)
    if ADVANCE_DRAW:
        if row == 0:
            tl.store(rng_state + 1, tl.load(rng_state + 1) + 1)


def race_sample(
    probs: torch.Tensor,
    top_ks: Optional[torch.Tensor] = None,
    *,
    positions: Optional[torch.Tensor] = None,
    draft_tokens: Optional[torch.Tensor] = None,
    draft_token_column: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Draw X ~ probs per row (rows with ``top_ks <= 1`` take the argmax instead).

    Returns ``(probs[X], X)``, each ``[rows, 1]`` (fp32 / int64). The variates
    follow the default CUDA generator (see the module docstring), so graph replays
    draw fresh values and every TP rank draws the same ones.

    ``positions`` (if given) is advanced by one in place, and X is also stored
    into ``draft_tokens[:, draft_token_column]``, saving the separate launches.
    """
    assert probs.ndim == 2 and probs.stride(1) == 1
    rows, vocab_size = probs.shape
    sample_p = torch.empty((rows, 1), dtype=torch.float32, device=probs.device)
    sample_index = torch.empty((rows, 1), dtype=torch.int64, device=probs.device)
    if rows == 0:
        return sample_p, sample_index
    if positions is not None:
        assert positions.is_contiguous() and positions.shape[0] == rows
    if draft_tokens is not None:
        assert draft_tokens.dtype == torch.int64 and draft_tokens.stride(1) == 1
        assert draft_tokens.shape[0] == rows
    num_splits = triton.cdiv(vocab_size, _BLOCK)
    graph_state, key, draw = _draw_rng(probs.device)
    partial_vals = torch.empty(
        (rows, num_splits), dtype=torch.float32, device=probs.device
    )
    partial_indices = torch.empty(
        (rows, num_splits), dtype=torch.int32, device=probs.device
    )
    _race_partial_kernel[(rows, num_splits)](
        probs,
        probs.stride(0),
        graph_state if graph_state is not None else sample_index,
        key,
        draw,
        top_ks if top_ks is not None else sample_index,
        partial_vals,
        partial_indices,
        vocab_size,
        num_splits,
        HAS_TOP_KS=top_ks is not None,
        RNG_ON_DEVICE=graph_state is not None,
        BLOCK=_BLOCK,
        TINY=_TINY,
        num_warps=8,
    )
    _finalize(
        probs,
        partial_vals,
        partial_indices,
        sample_p,
        sample_index,
        graph_state,
        positions,
        draft_tokens,
        draft_token_column,
    )
    return sample_p, sample_index


def _finalize(
    probs,
    partial_vals,
    partial_indices,
    sample_p,
    sample_index,
    graph_state,
    positions,
    draft_tokens,
    draft_token_column,
):
    num_splits = partial_vals.shape[1]
    _race_finalize_kernel[(probs.shape[0],)](
        probs,
        probs.stride(0),
        partial_vals,
        partial_indices,
        sample_p,
        sample_index,
        graph_state if graph_state is not None else sample_index,
        positions if positions is not None else sample_index,
        draft_tokens if draft_tokens is not None else sample_index,
        draft_tokens.stride(0) if draft_tokens is not None else 0,
        draft_token_column,
        num_splits,
        ADVANCE_DRAW=graph_state is not None,
        ADVANCE_POSITIONS=positions is not None,
        WRITE_DRAFT_TOKEN=draft_tokens is not None,
        BLOCK=triton.next_power_of_2(num_splits),
        num_warps=1,
    )


def softmax_race_sample(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: Optional[torch.Tensor] = None,
    *,
    out: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
    draft_tokens: Optional[torch.Tensor] = None,
    draft_token_column: int = 0,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """``temperature_softmax`` then ``race_sample``, with the race partials taken
    in the softmax normalize pass (same draw, one launch and one probs read fewer).

    Returns ``(probs, probs[X], X)``, or None when the split softmax does not apply.
    """
    from sglang.kernels.ops.sampling.softmax_triton import (
        _normalize_kernel,
        _partial_max_sumexp_kernel,
        _split_geometry,
    )

    if (
        logits.ndim != 2
        or logits.dtype != torch.float32
        or logits.stride(1) != 1
        or not logits.is_cuda
        or logits.shape[0] == 0
    ):
        return None
    rows, vocab_size = logits.shape
    t = temperatures.reshape(-1)
    if (
        t.shape[0] != rows
        or t.stride(0) != 1
        or t.dtype != torch.float32
        or t.device != logits.device
    ):
        return None
    if positions is not None and (
        not positions.is_contiguous() or positions.shape[0] != rows
    ):
        return None
    if draft_tokens is not None and (
        draft_tokens.dtype != torch.int64
        or draft_tokens.stride(1) != 1
        or draft_tokens.shape[0] != rows
    ):
        return None
    block, num_splits = _split_geometry(rows, vocab_size)
    if num_splits == 1:
        return None
    if out is None:
        probs = torch.empty_like(logits)
    elif (
        out.shape == logits.shape
        and out.dtype == torch.float32
        and out.stride(1) == 1
        and out.device == logits.device
    ):
        probs = out
    else:
        return None
    device = logits.device
    graph_state, key, draw = _draw_rng(device)
    sample_p = torch.empty((rows, 1), dtype=torch.float32, device=device)
    sample_index = torch.empty((rows, 1), dtype=torch.int64, device=device)
    partial_max = torch.empty((rows, num_splits), dtype=torch.float32, device=device)
    partial_sum = torch.empty((rows, num_splits), dtype=torch.float32, device=device)
    race_vals = torch.empty((rows, num_splits), dtype=torch.float32, device=device)
    race_indices = torch.empty((rows, num_splits), dtype=torch.int32, device=device)
    _partial_max_sumexp_kernel[(rows, num_splits)](
        logits,
        t,
        partial_max,
        partial_sum,
        logits.stride(0),
        vocab_size,
        num_splits,
        1,
        BLOCK=block,
        num_warps=8,
    )
    _normalize_kernel[(rows, num_splits)](
        logits,
        t,
        partial_max,
        partial_sum,
        probs,
        logits.stride(0),
        probs.stride(0),
        vocab_size,
        num_splits,
        1,
        graph_state if graph_state is not None else sample_index,
        key,
        draw,
        top_ks if top_ks is not None else sample_index,
        race_vals,
        race_indices,
        BLOCK=block,
        SPLITS_BLOCK=triton.next_power_of_2(num_splits),
        RACE=True,
        HAS_TOP_KS=top_ks is not None,
        RNG_ON_DEVICE=graph_state is not None,
        TINY=_TINY,
        num_warps=8,
    )
    _finalize(
        probs,
        race_vals,
        race_indices,
        sample_p,
        sample_index,
        graph_state,
        positions,
        draft_tokens,
        draft_token_column,
    )
    return probs, sample_p, sample_index
