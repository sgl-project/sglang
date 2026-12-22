"""DICE draft scores: EAGLE tree children ranked with the verifier's seeded noise.

With a sampling seed, the token after a node at position ``p`` is
``multinomial_with_seed``'s Gumbel-max ``argmax_v(log p(v) + g(seed, p, v))``.
DICE scores the node's children with ``softmax_v((alpha * d(v) + T * g(seed, p, v))
/ sigma)``, ``d`` the draft logits, and verification commits the Gumbel-max token
at every node, so the output does not depend on the tree, ``alpha`` or ``sigma``.
Paper: https://arxiv.org/abs/2611.27891
"""

from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.ops.sampling.murmur_hash import fmix32, murmur3_mix


@triton.jit
def _dice_scores_kernel(
    logits_ptr,
    logits_stride,
    seeds_ptr,
    positions_ptr,
    token_ids_ptr,
    temperatures_ptr,
    top_ks_ptr,
    scores_ptr,
    partials_ptr,
    vocab_size,
    num_chunks,
    rows_per_req,
    logit_scale,
    noise_scale,
    HAS_TOKEN_IDS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    req = row // rows_per_req
    seed = tl.load(seeds_ptr + req).to(tl.uint64)
    h: tl.uint32 = 0
    h = murmur3_mix(h, (seed & 0xFFFFFFFF).to(tl.uint32))
    h = murmur3_mix(h, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32))
    h = murmur3_mix(h, tl.load(positions_ptr + row).to(tl.uint32))
    # A greedy row (top_k <= 1) keeps the plain draft softmax.
    sampled = tl.load(top_ks_ptr + req) > 1
    a = tl.where(sampled, logit_scale, 1.0)
    b = tl.where(sampled, noise_scale * tl.load(temperatures_ptr + req), 0.0)

    cols = chunk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < vocab_size
    z = tl.load(logits_ptr + row * logits_stride + cols, mask=mask, other=0.0)
    ids = tl.load(token_ids_ptr + cols, mask=mask, other=0) if HAS_TOKEN_IDS else cols
    # multinomial_with_seed's Gumbel noise of (seed, position, id), u = x / (2^32 - 1).
    # The largest draws have u near 1, so -log(u) comes from 1 - u, exact in integers.
    x = (fmix32(murmur3_mix(h, ids.to(tl.uint32)) ^ 16)).to(tl.int64)
    neg_log_u = tl.where(
        x < 2147483648,
        -tl.log(x.to(tl.float32) * 2.3283064370807974e-10),
        -libdevice.log1p(-((4294967295 - x).to(tl.float32) * 2.3283064370807974e-10)),
    )
    # The verifier's clamps: u == 1 counts as 1 - 2^-32, and u == 0 stays finite.
    g = -tl.log(tl.minimum(tl.maximum(neg_log_u, 2.3283064365386963e-10), 3.4e38))
    s = tl.where(mask, a * z.to(tl.float32) + b * g, float("-inf"))
    tl.store(scores_ptr + row * vocab_size + cols, s, mask=mask)
    chunk_max = tl.max(s, axis=0)
    partial = (row * num_chunks + chunk) * 2
    tl.store(partials_ptr + partial, chunk_max)
    tl.store(partials_ptr + partial + 1, tl.sum(tl.exp(s - chunk_max), axis=0))


@triton.jit
def _dice_normalize_kernel(
    scores_ptr,
    partials_ptr,
    vocab_size,
    num_chunks,
    BLOCK_SIZE: tl.constexpr,
    CHUNKS_BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    chunks = tl.arange(0, CHUNKS_BLOCK)
    partial = (row * num_chunks + chunks) * 2
    chunk_maxes = tl.load(
        partials_ptr + partial, mask=chunks < num_chunks, other=float("-inf")
    )
    chunk_sums = tl.load(
        partials_ptr + partial + 1, mask=chunks < num_chunks, other=0.0
    )
    row_max = tl.max(chunk_maxes, axis=0)
    lse = row_max + tl.log(tl.sum(chunk_sums * tl.exp(chunk_maxes - row_max), axis=0))

    cols = chunk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < vocab_size
    ptrs = scores_ptr + row * vocab_size + cols
    # The tree ranks nodes by the product of scores along their path; the 1/32
    # power keeps 8-step products above float32 underflow and changes no ranking.
    tl.store(ptrs, tl.exp((tl.load(ptrs, mask=mask) - lse) / 32), mask=mask)


def dice_draft_scores(
    logits: torch.Tensor,
    *,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    token_ids: Optional[torch.Tensor],
    rows_per_req: int,
    alpha: float,
    sigma: float,
) -> torch.Tensor:
    """float32 [rows, draft vocab] child scores, ranked like the tree's draft probs.

    Row ``r`` of ``logits`` expands a node at target position ``positions[r]`` of
    request ``r // rows_per_req``; ``seeds``, ``temperatures`` and ``top_ks`` are
    per request. ``token_ids`` maps draft columns to target ids (None: identity).
    """
    rows, vocab_size = logits.shape
    assert logits.stride(1) == 1 and positions.shape == (rows,)
    assert seeds.numel() * rows_per_req == rows == top_ks.numel() * rows_per_req
    assert temperatures.is_contiguous() and temperatures.numel() == seeds.numel()
    block_size = 4096
    num_chunks = triton.cdiv(vocab_size, block_size)
    scores = torch.empty((rows, vocab_size), dtype=torch.float32, device=logits.device)
    partials = torch.empty(
        (rows, num_chunks, 2), dtype=torch.float32, device=logits.device
    )
    if rows:
        _dice_scores_kernel[(rows, num_chunks)](
            logits,
            logits.stride(0),
            seeds,
            positions,
            token_ids if token_ids is not None else positions,
            temperatures,
            top_ks,
            scores,
            partials,
            vocab_size,
            num_chunks,
            rows_per_req,
            alpha / sigma,
            1.0 / sigma,
            HAS_TOKEN_IDS=token_ids is not None,
            BLOCK_SIZE=block_size,
            num_warps=8,
        )
        _dice_normalize_kernel[(rows, num_chunks)](
            scores,
            partials,
            vocab_size,
            num_chunks,
            BLOCK_SIZE=block_size,
            CHUNKS_BLOCK=triton.next_power_of_2(num_chunks),
            num_warps=8,
        )
    return scores
