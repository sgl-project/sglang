"""FlashMLA attention for DeepSeek-V4.1 NPU (A5 / arch35).

The A5 attention body calls FlashMLA's quantized sparse kernels directly:

* decode / target-verify flatten every query row into the paged decode API,
  feeding the window pool (528 B FP8 + UE8M0) as ``k_cache`` and the
  compressed pool (288 B FP4 + E4M3) as ``extra_k_cache`` with already
  physicalized sparse indices and per-row real lengths;
* prefill gathers both sides into one BF16 buffer and calls the varlen
  sparse API (``flash_mla_sparse_fwd``).

The scheduler metadata follows DeepInfer's production contract: a default
``FlashMLASchedMeta`` (both fields None) per config key, so FlashMLA plans
its own tile schedule. ``flash_mla`` / ``tilelang`` / ``tile_kernels`` are
hard dependencies of this module; imports stay lazy so other paths never
pay for them.
"""

from typing import Optional

import torch

# FlashMLA's supported per-CTA query-head counts.
_FLASHMLA_HEAD_CHOICES = (64, 128)


def _flash_mla():
    """(module, FlashMLASchedMeta) of the flash_mla wheel, imported lazily."""
    import flash_mla
    from flash_mla.flash_mla_interface import FlashMLASchedMeta

    return flash_mla, FlashMLASchedMeta


def flashmla_sched_meta() -> tuple:
    """A default-constructed FlashMLASchedMeta ((None, None)).

    DeepInfer's production runtime hands FlashMLA one of these per layer
    config key; the empty namedtuple makes the kernel plan its own schedule
    per call, which is both graph-safe (no addresses) and length-agnostic.
    """
    _, FlashMLASchedMeta = _flash_mla()
    return FlashMLASchedMeta()


def _pad_attention_heads(
    tensor: torch.Tensor, head_dim: int, attn_sink: Optional[torch.Tensor]
) -> tuple:
    """Pad heads to FlashMLA's supported sizes, retaining the original count."""
    num_heads = tensor.shape[head_dim]
    if num_heads in _FLASHMLA_HEAD_CHOICES:
        return tensor, attn_sink, num_heads
    if num_heads > _FLASHMLA_HEAD_CHOICES[-1]:
        raise ValueError(
            f"FlashMLA supports head counts up to {_FLASHMLA_HEAD_CHOICES[-1]}, "
            f"got {num_heads}"
        )
    padded_heads = next(choice for choice in _FLASHMLA_HEAD_CHOICES if choice > num_heads)
    pad_shape = list(tensor.shape)
    pad_shape[head_dim] = padded_heads - num_heads
    tensor = torch.cat((tensor, tensor.new_zeros(pad_shape)), dim=head_dim)
    if attn_sink is not None:
        attn_sink = torch.cat(
            (attn_sink, attn_sink.new_zeros(padded_heads - num_heads))
        )
    return tensor, attn_sink, num_heads


def dsv41_flashmla_decode(
    q: torch.Tensor,
    *,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor,
    extra_k_cache: Optional[torch.Tensor],
    extra_indices: Optional[torch.Tensor],
    extra_topk_length: Optional[torch.Tensor],
    sinks: Optional[torch.Tensor],
    softmax_scale: float,
    live_rows: Optional[torch.Tensor],
    head_dim_v: int = 512,
) -> torch.Tensor:
    """Decode-API attention over the quantized double pool.

    Args:
        q: [T, H, head_dim] bf16, already roped.
        k_cache: window pool [pages, page_size, 1, 528] uint8.
        indices: [T, 1, K] int32 physical window slots; -1 masks a column.
        topk_length: [T] int32 valid prefix per row, 0 skips the side.
        extra_*: the compressed pool (288 B rows) in the same shapes, or None.
        sinks: [H] fp32 attention sinks, or None.
        live_rows: [T] bool; dead rows read zeros (both-length-0 rows always
            read zeros regardless).

    Returns:
        [T, H, head_dim_v] bf16.
    """
    module, FlashMLASchedMeta = _flash_mla()
    q, sinks, num_heads = _pad_attention_heads(q, 1, sinks)
    output, _ = module.flash_mla_with_kvcache(
        q=q[:, None].contiguous(),
        k_cache=k_cache,
        block_table=None,
        cache_seqlens=None,
        indices=indices,
        topk_length=topk_length,
        head_dim_v=head_dim_v,
        softmax_scale=softmax_scale,
        tile_scheduler_metadata=FlashMLASchedMeta(),
        num_splits=None,
        causal=False,
        is_fp8_kvcache=True,
        enable_batch_invariant=False,
        attn_sink=sinks,
        extra_k_cache=extra_k_cache,
        extra_indices_in_kvcache=extra_indices,
        extra_topk_length=extra_topk_length,
    )
    out = output[:, 0]
    # A row with no live KV on either side has an undefined softmax; zero it
    # so padded / idle rows never leak NaNs into the projection. The mask
    # stays a device op (no host sync) so aclgraph can capture the call.
    dead = topk_length.reshape(-1) == 0
    if extra_topk_length is not None:
        dead = dead & (extra_topk_length.reshape(-1) == 0)
    if live_rows is not None:
        dead = dead | ~live_rows.reshape(-1)
    out = out.masked_fill(dead[:, None, None], 0)
    return out[:, :num_heads]


def dsv41_flashmla_sparse_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    kv_index: torch.Tensor,
    *,
    sinks: Optional[torch.Tensor],
    softmax_scale: float,
    head_dim_v: int = 512,
) -> torch.Tensor:
    """Varlen sparse prefill attention over a gathered BF16 KV buffer.

    Args:
        q: [total_q, H, head_dim] bf16, already roped.
        kv: [total_kv, 1, head_dim] bf16 gathered dequantized rows.
        kv_index: [total_q, W + K] int32 rows of ``kv``; -1 masks a column.
        sinks: [H] fp32 attention sinks, or None.

    Returns:
        [total_q, H, head_dim_v] bf16.
    """
    module, _ = _flash_mla()
    q, sinks, num_heads = _pad_attention_heads(q, 1, sinks)
    # The sparse kernel requires the index width padded to a multiple of 128.
    padding = (-kv_index.shape[1]) % 128
    if padding:
        kv_index = torch.nn.functional.pad(kv_index, (0, padding), value=-1)
    output, _, _ = module.flash_mla_sparse_fwd(
        q,
        kv,
        kv_index.unsqueeze(1).contiguous(),
        sm_scale=softmax_scale,
        attn_sink=sinks,
        topk_length=None,
    )
    return output[:, :num_heads]


def segments_from_sorted(selected: torch.Tensor, page_size: int) -> torch.Tensor:
    """Coalesce a sorted, unique, physical slot list into load segments.

    A segment cannot cross a page boundary, so runs break at page changes and
    at slot discontinuities. Each int32 row is [block, begin, end, dst] with
    dst addressing the compact destination list in ``selected`` order.
    """
    n = int(selected.numel())
    device = selected.device
    if n == 0:
        return torch.empty((0, 4), dtype=torch.int32, device=device)
    boundary = (selected[1:] != selected[:-1] + 1) | (
        selected[1:] // page_size != selected[:-1] // page_size
    )
    starts = torch.cat(
        (
            torch.zeros(1, dtype=torch.int64, device=device),
            torch.nonzero(boundary, as_tuple=False).flatten() + 1,
        )
    )
    ends = torch.cat((starts[1:], torch.full((1,), n, dtype=torch.int64, device=device)))
    source = selected[starts]
    offset = source % page_size
    return torch.stack(
        (source // page_size, offset, offset + ends - starts, starts), -1
    ).to(torch.int32).contiguous()


def dedup_slots(
    indices: torch.Tensor, scratch: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deduplicate physical slots (with -1 holes) into a gather plan.

    Returns ``(unique_slots, remapped)`` where ``unique_slots`` is the sorted
    unique slot list and ``remapped`` mirrors ``indices`` with each valid
    entry replaced by its position in ``unique_slots`` (-1 holes kept). Uses
    a pool-wide mark buffer instead of a full sort of the selected entries;
    ``scratch`` is a persistent int32 zeroed buffer sized to the pool, and is
    returned zeroed.
    """
    valid = indices >= 0
    flat = indices[valid]
    scratch[flat] = 1
    unique_slots = torch.nonzero(scratch, as_tuple=False).flatten()
    scratch[unique_slots] = 0
    remapped = torch.full_like(indices, -1)
    remapped[valid] = torch.searchsorted(unique_slots, flat).to(torch.int32)
    return unique_slots, remapped
