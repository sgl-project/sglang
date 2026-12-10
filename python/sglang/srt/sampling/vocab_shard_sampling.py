# SPDX-License-Identifier: Apache-2.0
"""Decode sampling from vocabulary-parallel LM-head shards.

Under tensor parallelism the LM head leaves each rank a ``[rows, V / tp]`` slice
of the logits, and the stock decode step all-gathers the full ``[rows, V]``
logits before it samples. When every row is greedy, or samples from a bounded
top-k and nothing else reads the full logits, the same tokens follow from much
less data:

* a greedy batch needs each rank's best (value, token id) per row
  (``sharded_target_tokens``, bitwise ``torch.argmax`` over the gathered logits);
* a top-k batch needs each rank's top ``k`` (value, token id) pairs per row,
  ``k`` being the batch's largest top_k, plus the logsumexp of the rank's
  temperature-scaled slice. The global top-k is among the gathered candidates,
  and the global logsumexp gives every candidate its full-vocabulary
  probability, which top-p's nucleus and min-p's threshold are measured with,
  as in the stock samplers ("joint" top-k/top-p: both cut the original
  distribution).

The candidates are then filtered and drawn from in the stock order: top-k,
top-p on the full-vocabulary probabilities, min-p relative to the top
probability, then one draw in proportion to the kept probabilities.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.speculative.sharded_verify import VocabShard

# Largest batch top_k served from shards. Larger values gain little: a bigger
# candidate exchange and a slower local top-k.
MAX_VOCAB_SHARD_TOP_K = 256
# Smallest batch whose random rows are drawn from shards. The candidate path
# has a fixed cost (local top-k and logsumexp, a second collective, one merge
# kernel), so it only beats gathering the full logits once the gather has grown
# with the batch: near 4 rows for a 248K vocabulary at TP2 over PCIe; 8 leaves
# margin. Greedy batches always use the shards: they gather one key per row and
# rank, which beats the full gather from about 4 rows and costs a few tens of
# microseconds more at 1 row.
MIN_VOCAB_SHARD_RANDOM_ROWS = 8


def vocab_shard_top_k(
    info: SamplingBatchInfo,
    *,
    return_logprob: bool,
    shard_valid: int,
    allow_random: bool = True,
    min_random_rows: int = MIN_VOCAB_SHARD_RANDOM_ROWS,
) -> Optional[int]:
    """How many candidates per rank and row a decode step needs: 1 for a greedy
    batch, the batch's largest top_k for a bounded top-k batch, or None when
    the step needs the full logits.

    Every TP rank receives the same sampling parameters, so every rank takes
    the same branch and enters the same collective.
    """
    facts = info.facts
    if (
        return_logprob
        # a stage edits (or, with SGLANG_SANITIZE_NAN_LOGITS, sanitizes) the
        # full logits before the sampler reads them
        or facts.edits_logits
        # sampling masks report the filtered full-vocabulary support
        or info.sampling_mask_batch_indices is not None
    ):
        return None
    if facts.all_greedy:
        return 1
    if not allow_random or info.sampling_seeds is not None:
        # Seeded rows hash full-vocabulary positions; keep the stock sampler.
        return None
    if info.temperatures.shape[0] < min_random_rows:
        return None
    k = facts.max_top_k
    if k is None or k < 1 or k > min(MAX_VOCAB_SHARD_TOP_K, shard_valid):
        return None
    return k


@triton.jit
def _shard_lse_kernel(
    logits_ptr,
    stride_row,
    temps_ptr,
    out_max_ptr,
    out_sum_ptr,
    valid,
    span,
    BLOCK: tl.constexpr,
):
    """Program (row, part): max and sum(exp(x - max)) of x = logits / T over the
    columns [part * span, (part + 1) * span) of the row's valid columns."""
    row = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    parts = tl.num_programs(1)
    inv_t = 1.0 / tl.load(temps_ptr + row).to(tl.float32)
    lo = part * span
    hi = tl.minimum(lo + span, valid)
    m = tl.full([BLOCK], float("-inf"), tl.float32)
    s = tl.zeros([BLOCK], tl.float32)
    for off in range(lo, hi, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        x = tl.load(
            logits_ptr + row * stride_row + cols, mask=cols < hi, other=float("-inf")
        ).to(tl.float32)
        x = x * inv_t
        m_new = tl.maximum(m, x)
        # lanes that have only seen -inf keep s = 0
        alpha = tl.where(m_new == float("-inf"), 1.0, tl.exp(m - m_new))
        s = s * alpha + tl.where(x == float("-inf"), 0.0, tl.exp(x - m_new))
        m = m_new
    m_row = tl.max(m, axis=0)
    scale = tl.where(m == float("-inf"), 0.0, tl.exp(m - m_row))
    tl.store(out_max_ptr + row * parts + part, m_row)
    tl.store(out_sum_ptr + row * parts + part, tl.sum(s * scale, axis=0))


@triton.jit
def _shard_lse_combine_kernel(
    part_max_ptr, part_sum_ptr, out_ptr, out_stride, PARTS: tl.constexpr
):
    """Row logsumexp from the per-part (max, sum(exp(x - max))) pairs."""
    row = tl.program_id(0).to(tl.int64)
    p = tl.arange(0, PARTS)
    m = tl.load(part_max_ptr + row * PARTS + p)
    s = tl.load(part_sum_ptr + row * PARTS + p)
    m_row = tl.max(m, axis=0)
    m_safe = tl.where(m_row == float("-inf"), 0.0, m_row)
    total = tl.sum(tl.where(m == float("-inf"), 0.0, s * tl.exp(m - m_safe)), axis=0)
    tl.store(out_ptr + row * out_stride, m_safe + tl.log(total))


_LSE_BLOCK = 2048


def shard_logsumexp(
    logits: torch.Tensor,
    valid: int,
    temperatures: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """fp32 [rows] logsumexp of ``logits[:, :valid] / temperatures``, written
    to ``out`` (any fp32 [rows] view) when given."""
    rows = logits.shape[0]
    assert logits.stride(-1) == 1
    if out is None:
        out = torch.empty(rows, dtype=torch.float32, device=logits.device)
    # a power-of-two number of parts, each a whole number of blocks
    parts = triton.next_power_of_2(max(1, min(32, triton.cdiv(valid, 8 * _LSE_BLOCK))))
    span = triton.cdiv(triton.cdiv(valid, parts), _LSE_BLOCK) * _LSE_BLOCK
    part_max = torch.empty((rows, parts), dtype=torch.float32, device=logits.device)
    part_sum = torch.empty_like(part_max)
    if rows:
        # parts past the valid columns report max -inf and sum 0
        _shard_lse_kernel[(rows, parts)](
            logits,
            logits.stride(0),
            temperatures.reshape(-1).float().contiguous(),
            part_max,
            part_sum,
            valid,
            span,
            BLOCK=_LSE_BLOCK,
            num_warps=8,
        )
        _shard_lse_combine_kernel[(rows,)](
            part_max, part_sum, out, out.stride(0), PARTS=parts, num_warps=1
        )
    return out


def merge_shard_candidates(
    gathered: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``gathered`` is fp32 [tp, rows, 2k + 1]: per rank and row, k candidate
    logits, their global token ids, and the rank's logsumexp of logits / T.
    Returns the global top-k logits [rows, k] (sorted, descending), their token
    ids (int64) and the global logsumexp [rows]."""
    tp, rows, _ = gathered.shape
    values = gathered[..., :k].permute(1, 0, 2).reshape(rows, tp * k)
    ids = gathered[..., k : 2 * k].permute(1, 0, 2).reshape(rows, tp * k)
    lse = torch.logsumexp(gathered[..., 2 * k], dim=0)
    # Descending by value, ties to the lower token id (as the merge kernel and a
    # stable full-vocabulary sort order them): order by id, then stable-sort.
    by_id = ids.argsort(dim=-1)
    values, ids = values.gather(-1, by_id), ids.gather(-1, by_id)
    top_values, pos = values.sort(dim=-1, descending=True, stable=True)
    top_values, pos = top_values[:, :k], pos[:, :k]
    top_ids = ids.gather(-1, pos).long()
    return top_values, top_ids, lse


def filter_candidate_probs(
    values: torch.Tensor,
    lse: torch.Tensor,
    info: SamplingBatchInfo,
) -> torch.Tensor:
    """Full-vocabulary probabilities of the sorted candidates, zeroed where the
    stock samplers drop them: past the row's top_k, outside the top-p nucleus
    of the full distribution, below min_p times the top probability."""
    temps = info.temperatures.reshape(-1, 1).float()
    probs = torch.exp(values / temps - lse.unsqueeze(1))
    k = values.shape[1]
    col = torch.arange(k, device=values.device).view(1, -1)
    exclusive = torch.cumsum(probs, dim=-1) - probs
    drop = col >= info.top_ks.view(-1, 1)
    if info.facts.need_top_p:
        drop |= exclusive > info.top_ps.view(-1, 1)
    probs = probs.masked_fill(drop, 0.0)
    if info.facts.need_min_p:
        threshold = probs[:, :1] * info.min_ps.view(-1, 1)
        probs = probs.masked_fill(probs < threshold, 0.0)
    return probs


# Columns per program of the shortlist tie kernels.
_SHORTLIST_CHUNK = 4096


@triton.jit
def _shortlist_cut(top_ptr, top_stride, row, kk, k, BLOCK_K: tl.constexpr):
    """From a row's ``kk`` (k + 1, or k when the shard has only k columns)
    largest values: the cut value, which entries lie above it, and how many of
    the k slots the values equal to the cut fill."""
    offs = tl.arange(0, BLOCK_K)
    in_top = offs < kk
    values = tl.load(top_ptr + row * top_stride + offs, mask=in_top, other=0.0)
    values = values.to(tl.float32)
    cut = tl.min(tl.where(in_top, values, float("inf")), 0)
    above = in_top & (values > cut)
    num_above = tl.sum(above.to(tl.int32), 0)
    return values, above, cut, num_above, k - num_above


@triton.jit
def _shortlist_count_kernel(
    logits_ptr,
    logits_stride,
    top_values_ptr,
    top_ids_ptr,
    top_stride,
    packed_ptr,
    packed_stride,
    counts_ptr,
    valid,
    start,
    kk,
    k,
    CHUNK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Chunk 0 packs the candidates above the cut; when values equal to the cut
    fill some of the k slots, every chunk counts its columns equal to the cut."""
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    values, above, cut, num_above, num_tied = _shortlist_cut(
        top_values_ptr, top_stride, row, kk, k, BLOCK_K
    )
    if chunk == 0:
        offs = tl.arange(0, BLOCK_K)
        ids = tl.load(top_ids_ptr + row * top_stride + offs, mask=above, other=0)
        slot = tl.cumsum(above.to(tl.int32), 0) - 1
        out = packed_ptr + row * packed_stride
        tl.store(out + slot, values, mask=above)
        # token ids are below 2^24, so float32 holds them exactly
        tl.store(out + k + slot, (ids + start).to(tl.float32), mask=above)
    if num_tied > 0:
        cols = chunk * CHUNK + tl.arange(0, CHUNK)
        in_shard = cols < valid
        x = tl.load(logits_ptr + row * logits_stride + cols, mask=in_shard, other=0.0)
        tied = in_shard & (x.to(tl.float32) == cut)
        tl.store(
            counts_ptr + row * tl.num_programs(1) + chunk, tl.sum(tied.to(tl.int32), 0)
        )


@triton.jit
def _shortlist_fill_kernel(
    logits_ptr,
    logits_stride,
    top_values_ptr,
    top_stride,
    packed_ptr,
    packed_stride,
    counts_ptr,
    valid,
    start,
    kk,
    k,
    CHUNK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_CHUNKS: tl.constexpr,
):
    """Fill the remaining slots with the lowest token ids whose value equals the
    cut, as a stable descending sort orders them."""
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    _, _, cut, num_above, num_tied = _shortlist_cut(
        top_values_ptr, top_stride, row, kk, k, BLOCK_K
    )
    if num_tied > 0:
        earlier = tl.arange(0, BLOCK_CHUNKS)
        before = tl.sum(
            tl.load(
                counts_ptr + row * tl.num_programs(1) + earlier,
                mask=earlier < chunk,
                other=0,
            ),
            0,
        )
        if before < num_tied:
            cols = chunk * CHUNK + tl.arange(0, CHUNK)
            in_shard = cols < valid
            x = tl.load(
                logits_ptr + row * logits_stride + cols, mask=in_shard, other=0.0
            ).to(tl.float32)
            tied = in_shard & (x == cut)
            rank = before + tl.cumsum(tied.to(tl.int32), 0) - 1
            take = tied & (rank < num_tied)
            out = packed_ptr + row * packed_stride + num_above + rank
            tl.store(out, x, mask=take)
            tl.store(out + k, (cols + start).to(tl.float32), mask=take)


def pack_shard_candidates(
    logits: torch.Tensor, shard: VocabShard, temperatures: torch.Tensor, k: int
) -> torch.Tensor:
    """This rank's exchange for a top-k step: fp32 [rows, 2k + 1] = its top-k
    logits per row, their global token ids, and its logsumexp of logits / T.

    Values tied across the k-th place go to the lower token ids, so the
    candidates are the first k of a stable descending sort of the shard, the
    order the merge breaks ties in."""
    rows = logits.shape[0]
    valid = shard.valid
    assert logits.stride(-1) == 1
    # One more than k shows whether values tie across the k-th place, where
    # torch.topk's choice among them is unspecified.
    kk = min(k + 1, valid)
    top_values, top_ids = torch.topk(logits[:, :valid], kk, dim=-1, sorted=False)
    packed = torch.empty((rows, 2 * k + 1), dtype=torch.float32, device=logits.device)
    if rows:
        chunks = triton.cdiv(valid, _SHORTLIST_CHUNK)
        counts = torch.empty((rows, chunks), dtype=torch.int32, device=logits.device)
        common = dict(CHUNK=_SHORTLIST_CHUNK, BLOCK_K=triton.next_power_of_2(kk))
        _shortlist_count_kernel[(rows, chunks)](
            logits,
            logits.stride(0),
            top_values,
            top_ids,
            top_values.stride(0),
            packed,
            packed.stride(0),
            counts,
            valid,
            shard.start,
            kk,
            k,
            **common,
        )
        _shortlist_fill_kernel[(rows, chunks)](
            logits,
            logits.stride(0),
            top_values,
            top_values.stride(0),
            packed,
            packed.stride(0),
            counts,
            valid,
            shard.start,
            kk,
            k,
            BLOCK_CHUNKS=triton.next_power_of_2(chunks),
            **common,
        )
    shard_logsumexp(logits, valid, temperatures, out=packed[:, 2 * k])
    return packed


@triton.jit
def _merge_draw_kernel(
    gathered_ptr,
    rows,
    temps_ptr,
    top_ks_ptr,
    top_ps_ptr,
    min_ps_ptr,
    uniform_ptr,
    out_ptr,
    K: tl.constexpr,
    TP: tl.constexpr,
    TP_POW2: tl.constexpr,
    N_POW2: tl.constexpr,
    NEED_TOP_P: tl.constexpr,
    NEED_MIN_P: tl.constexpr,
):
    """One row of ``sample_from_candidates``: merge every rank's candidates,
    filter them as ``filter_candidate_probs`` does and draw one token."""
    row = tl.program_id(0).to(tl.int64)
    width = 2 * K + 1
    n = tl.arange(0, N_POW2)
    in_range = n < TP * K
    slot = (n // K).to(tl.int64) * rows * width + row * width + n % K
    value = tl.load(gathered_ptr + slot, mask=in_range, other=float("-inf"))

    r = tl.arange(0, TP_POW2)
    rank_lse = tl.load(
        gathered_ptr + r.to(tl.int64) * rows * width + row * width + 2 * K,
        mask=r < TP,
        other=float("-inf"),
    )
    lse_max = tl.max(rank_lse, axis=0)
    lse = lse_max + tl.log(tl.sum(tl.exp(rank_lse - lse_max), axis=0))

    token_id = tl.load(gathered_ptr + slot + K, mask=in_range, other=0.0).to(tl.int32)
    # Sort (value, token) pairs by value, descending, ties to the lower token
    # id as a stable full-vocabulary sort orders them: order-preserving int32
    # image of the fp32 value in the high word, 2^31 - 1 - token id in the low.
    bits = value.to(tl.int32, bitcast=True)
    key = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    packed = (key.to(tl.int64) << 32) + (0x7FFFFFFF - token_id).to(tl.int64)
    packed = tl.sort(packed, descending=True)
    token_id = 0x7FFFFFFF - (packed & 0xFFFFFFFF).to(tl.int32)
    key = (packed >> 32).to(tl.int32)
    value = tl.where(key >= 0, key, key ^ 0x7FFFFFFF).to(tl.float32, bitcast=True)

    inv_t = 1.0 / tl.load(temps_ptr + row)
    probs = tl.exp(value * inv_t - lse)
    drop = (n >= tl.load(top_ks_ptr + row)) | (n >= K) | (value == float("-inf"))
    if NEED_TOP_P:
        exclusive = tl.cumsum(probs, axis=0) - probs
        drop = drop | (exclusive > tl.load(top_ps_ptr + row))
    probs = tl.where(drop, 0.0, probs)
    if NEED_MIN_P:
        threshold = tl.max(probs, axis=0) * tl.load(min_ps_ptr + row)
        probs = tl.where(probs < threshold, 0.0, probs)

    # Exponential race: argmax(p / E), E ~ Exp(1), draws in proportion to p.
    u = tl.load(uniform_ptr + row * K + n, mask=n < K, other=0.0)
    race = tl.maximum(-tl.log(1.0 - u), 1.1754943508222875e-38)
    choice = tl.argmax(probs / race, axis=0)
    token = tl.sum(tl.where(n == choice, token_id, 0), axis=0)
    tl.store(out_ptr + row, token)


def sample_from_candidates(
    gathered: torch.Tensor,
    info: SamplingBatchInfo,
    k: int,
    uniform: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """int32 [rows] token ids drawn from every rank's packed candidates
    (fp32 [tp, rows, 2k + 1]), as the stock top-k/top-p/min-p samplers draw.
    ``uniform`` (fp32 [rows, k] in [0, 1)) fixes the draw; by default it comes
    from the torch generator, which every TP rank advances alike."""
    tp, rows, _ = gathered.shape
    if uniform is None:
        uniform = torch.rand((rows, k), dtype=torch.float32, device=gathered.device)
    if gathered.is_cuda:
        out = torch.empty(rows, dtype=torch.int32, device=gathered.device)
        if rows:
            _merge_draw_kernel[(rows,)](
                gathered.contiguous(),
                rows,
                info.temperatures.reshape(-1).float().contiguous(),
                info.top_ks.reshape(-1).contiguous(),
                info.top_ps.reshape(-1).float().contiguous(),
                info.min_ps.reshape(-1).float().contiguous(),
                uniform,
                out,
                K=k,
                TP=tp,
                TP_POW2=triton.next_power_of_2(tp),
                N_POW2=triton.next_power_of_2(tp * k),
                NEED_TOP_P=bool(info.facts.need_top_p),
                NEED_MIN_P=bool(info.facts.need_min_p),
                num_warps=4,
            )
        return out
    return _sample_from_candidates_torch(gathered, info, k, uniform)


def _sample_from_candidates_torch(
    gathered: torch.Tensor, info: SamplingBatchInfo, k: int, uniform: torch.Tensor
) -> torch.Tensor:
    """Reference for ``_merge_draw_kernel``."""
    values, ids, lse = merge_shard_candidates(gathered, k)
    probs = filter_candidate_probs(values, lse, info)
    # Exponential race: argmax(p / E) with E ~ Exp(1) draws in proportion to p.
    race = (-torch.log1p(-uniform)).clamp_min_(torch.finfo(torch.float32).tiny)
    choice = (probs / race).argmax(dim=-1, keepdim=True)
    # int32, as the stock top-k/top-p samplers return
    return ids.gather(-1, choice).view(-1).to(torch.int32)


def sample_from_vocab_shards(
    logits: torch.Tensor,
    shard: VocabShard,
    info: SamplingBatchInfo,
    k: int,
    tp_group,
) -> torch.Tensor:
    """Next token ids for a decode step from this rank's logits shard, as
    ``vocab_shard_top_k`` chose ``k``. Collective: every rank calls it."""
    from sglang.srt.speculative.sharded_verify import sharded_target_tokens

    if k == 1:
        # int64, as the stock greedy sampler returns
        return sharded_target_tokens(logits, shard, tp_group)
    packed = pack_shard_candidates(logits, shard, info.temperatures, k)
    gathered = torch.empty(
        (tp_group.world_size,) + tuple(packed.shape),
        dtype=packed.dtype,
        device=packed.device,
    )
    tp_group.all_gather_into_tensor(gathered.view(-1), packed.view(-1))
    return sample_from_candidates(gathered, info, k)
