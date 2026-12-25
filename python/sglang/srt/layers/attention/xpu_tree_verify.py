"""Graph-safe topk > 1 tree attention for draft decode and target verify on intel_xpu.

Each query row attends the committed prefix plus its own tree branch, so the
backend runs a cascade: a paged pass over the prefix, merged through its
softmax LSE with an expand pass over each row's branch. Branch slots are
scattered token ids and the paged decode kernel reads only 64/128-token pages,
so each row's branch KV is copied into scratch pages; every shape is fixed, so
XPU graphs can record both passes.

Layers whose keys depend on the row's position get their own metadata:
sliding-window layers read the prefix pass row by row with a shared window
and move the per-row remainder into the expand pass, and chunked local layers
read the prefix from the chunk start and drop branch tokens of an earlier
chunk.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import msgspec
import torch
from sgl_kernel import flash_mla_decode, flash_mla_decode_get_workspace_size
from sgl_kernel.flash_attn import flash_attn_with_kvcache

# The paged decode kernel only takes 64/128-token pages, and one scratch page
# must hold a row's whole tree branch (at most Q tokens).
TREE_EXPAND_MAX_DRAFT_TOKENS = 128

# flash_mla_decode needs block_num % (128 / page) == 0 and at most 128 heads.
TREE_MLA_SCRATCH_PAGE = 128
_MLA_MAX_HEADS = 128

# flash_mla_decode returns a log2-domain LSE; merge_state_v2 takes natural log.
_LN2 = math.log(2.0)


class TreeCascade(msgspec.Struct, kw_only=True):
    """Cascade metadata of one layer kind for a forward. Prefix tables hold
    page ids; expand tables hold token slots, each row's valid ones first."""

    prefix_page_table: torch.Tensor
    prefix_cache_seqlens: torch.Tensor
    prefix_cu_seqlens_q: torch.Tensor
    prefix_max_seqlen_q: int
    prefix_max_seqlen_k: int
    # Keys before its query that the prefix pass keeps; -1 keeps all.
    prefix_window_left: int = -1
    # [rows] bool: rows whose chunk starts after the prefix, which they skip.
    prefix_empty_rows: Optional[torch.Tensor] = None
    expand_page_table: torch.Tensor
    expand_cache_seqlens: torch.Tensor
    expand_cu_seqlens_q: torch.Tensor


class TreeCascades(msgspec.Struct, kw_only=True):
    full: TreeCascade
    sliding_window: Optional[TreeCascade] = None
    chunked_local: Optional[TreeCascade] = None


_CASCADE_TENSORS = (
    "prefix_page_table",
    "prefix_cache_seqlens",
    "prefix_cu_seqlens_q",
    "prefix_empty_rows",
    "expand_page_table",
    "expand_cache_seqlens",
    "expand_cu_seqlens_q",
)


def clone_tree_cascade(cascade: TreeCascade) -> TreeCascade:
    """Private copies of the tensors, for a graph to capture."""
    return msgspec.structs.replace(
        cascade,
        **{
            name: getattr(cascade, name).clone()
            for name in _CASCADE_TENSORS
            if getattr(cascade, name) is not None
        },
    )


def copy_tree_cascade_(dst: TreeCascade, src: TreeCascade) -> None:
    for name in _CASCADE_TENSORS:
        if getattr(dst, name) is not None:
            getattr(dst, name).copy_(getattr(src, name))


def tree_expand_scratch_page(width: int) -> int:
    return 64 if width <= 64 else 128


def tree_expand_scratch_buffers(
    *,
    rows: int,
    width: int,
    k_shape: tuple[int, ...],
    v_shape: Optional[tuple[int, ...]],
    dtype: torch.dtype,
    device: torch.device,
    page: Optional[int] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Scratch for the expand pass: ``ceil(width / page)`` consecutive pages per
    row and their ``[rows, pages_per_row]`` page table. ``v_shape`` is None for
    MLA, whose latent cache holds keys and values in one tensor.

    Zero-filled: page entries past a row's branch are only ever written with
    another branch's KV, and a masked entry must hold a finite value, since
    the kernel multiplies it by a zero probability.
    """
    page = page or tree_expand_scratch_page(width)
    pages_per_row = -(-width // page)
    pages = rows * pages_per_row
    return (
        torch.zeros(pages, page, *k_shape, dtype=dtype, device=device),
        (
            None
            if v_shape is None
            else torch.zeros(pages, page, *v_shape, dtype=dtype, device=device)
        ),
        torch.arange(pages, dtype=torch.int32, device=device).view(rows, -1),
    )


def tree_verify_expand_metadata(
    *,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    custom_mask: torch.Tensor,
    num_draft_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand-pass metadata for topk > 1 target verify: a ``[bs * Q, Q]``
    int32 token-slot table per query row, valid tree-branch slots first, and
    each row's valid count. Only fixed-shape ops, so XPU graphs can record it.

    Valid slots are moved first by sorting on ``col`` (valid) / ``col + Q``
    (masked); the kernel reads only the first ``cache_seqlens[row]`` entries.
    A parent precedes its children in draft order, so a row lists its
    ancestors root first and itself last: entry ``j`` sits at position
    ``seq_len + j``.
    """
    q = num_draft_tokens
    bs = seq_lens.numel()
    offsets = torch.arange(q, device=seq_lens.device).unsqueeze(0)
    cols = offsets.expand(bs, -1) + seq_lens.unsqueeze(1)
    # custom_mask holds one (seq_len + Q)-wide row per query; read its Q
    # draft columns.
    row_starts = torch.nn.functional.pad(
        torch.cumsum((seq_lens + q).repeat_interleave(q), dim=0), (1, 0)
    )[:-1]
    mask_indices = cols.repeat_interleave(q, dim=0) + row_starts[:, None]
    # Graph replay passes a padded batch with the real custom_mask: keep pad
    # rows in range. Their outputs are discarded.
    mask_indices = mask_indices.clamp_(max=custom_mask.numel() - 1)
    mask = custom_mask[mask_indices.view(-1)].view(-1, q)

    col_indices = offsets.expand(mask.shape[0], q)
    keys = torch.where(mask, col_indices, col_indices + q)
    _, sort_order = torch.sort(keys, dim=1)
    slots = req_to_token[req_pool_indices.unsqueeze(1), cols].repeat_interleave(
        q, dim=0
    )
    page_table = slots.gather(1, sort_order).to(torch.int32)
    # A real row always attends to itself; one slot keeps pad rows non-empty.
    cache_seqlens = mask.sum(dim=1).clamp_(min=1).to(torch.int32)
    return page_table, cache_seqlens


def tree_sliding_window_cascade(
    *,
    full: TreeCascade,
    prefix_page_table: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    window: int,
    max_depth: int,
    to_window_slots: Optional[Callable[[torch.Tensor], torch.Tensor]],
) -> TreeCascade:
    """Cascade for sliding-window layers (keys at positions >= p - window for
    a query at p).

    The window start depends on each row's depth, so the prefix pass runs one
    sequence per row with a window shared by all rows, ``[L + max_depth -
    window, L)``; a row at depth ``d`` reads the rest of its window, ``[L + d
    - window, L + max_depth - window)``, in the expand pass, ahead of its
    branch. ``window > max_depth`` keeps the shared window non-empty and the
    whole branch inside the window.
    """
    rows_per_req = full.prefix_max_seqlen_q
    rows_seq_lens = full.prefix_cache_seqlens.repeat_interleave(rows_per_req)
    branch_lens = full.expand_cache_seqlens
    device = branch_lens.device

    band_lo = (rows_seq_lens + branch_lens - 1 - window).clamp(min=0)
    band_hi = (rows_seq_lens + max_depth - window).clamp(min=0)
    band_lens = (band_hi - band_lo).clamp(min=0)
    band_cols = (
        band_lo.long()[:, None] + torch.arange(max_depth, device=device)
    ).clamp(max=req_to_token.shape[1] - 1)
    band = req_to_token[
        req_pool_indices.repeat_interleave(rows_per_req)[:, None], band_cols
    ].to(torch.int32)
    slots = torch.cat([band, full.expand_page_table], dim=1)
    cols = torch.arange(slots.shape[1], device=device)
    # Each row's band entries, then its branch.
    src = torch.where(
        cols < band_lens[:, None], cols, cols - band_lens[:, None] + max_depth
    ).clamp(max=slots.shape[1] - 1)
    slots = slots.gather(1, src)
    if to_window_slots is not None:
        slots = to_window_slots(slots).to(torch.int32)

    return TreeCascade(
        prefix_page_table=prefix_page_table.repeat_interleave(rows_per_req, dim=0),
        prefix_cache_seqlens=rows_seq_lens,
        prefix_cu_seqlens_q=full.expand_cu_seqlens_q,
        prefix_max_seqlen_q=1,
        prefix_max_seqlen_k=full.prefix_max_seqlen_k,
        prefix_window_left=window - max_depth - 1,
        expand_page_table=slots,
        expand_cache_seqlens=(band_lens + branch_lens).to(torch.int32),
        expand_cu_seqlens_q=full.expand_cu_seqlens_q,
    )


def tree_chunked_local_cascade(
    *,
    full: TreeCascade,
    prefix_page_table: torch.Tensor,
    chunk_size: int,
    page_size: int,
    to_window_slots: Optional[Callable[[torch.Tensor], torch.Tensor]],
) -> TreeCascade:
    """Cascade for chunked local layers (keys in the query's own
    ``chunk_size`` chunk).

    The prefix pass reads from the chunk holding the last prefix token; a
    branch that crosses into the next chunk skips the prefix and its tokens
    before that chunk. ``chunk_size % page_size == 0`` keeps the chunk start
    on a page boundary.
    """
    rows_per_req = full.prefix_max_seqlen_q
    seq_lens = full.prefix_cache_seqlens.long()
    device = seq_lens.device

    chunk_starts = (seq_lens - 1).clamp(min=0) // chunk_size * chunk_size
    pages = prefix_page_table.shape[1]
    page_cols = (
        torch.arange(pages, device=device) + (chunk_starts // page_size)[:, None]
    ).clamp(max=pages - 1)

    rows_seq_lens = seq_lens.repeat_interleave(rows_per_req)
    branch_lens = full.expand_cache_seqlens.long()
    # Branch entry j sits at position seq_len + j; the row itself is last.
    row_chunk_starts = (rows_seq_lens + branch_lens - 1) // chunk_size * chunk_size
    skipped = (row_chunk_starts - rows_seq_lens).clamp(min=0)
    width = full.expand_page_table.shape[1]
    slot_cols = (torch.arange(width, device=device) + skipped[:, None]).clamp(
        max=width - 1
    )
    slots = full.expand_page_table.gather(1, slot_cols)
    if to_window_slots is not None:
        slots = to_window_slots(slots).to(torch.int32)

    return TreeCascade(
        prefix_page_table=prefix_page_table.gather(1, page_cols),
        prefix_cache_seqlens=(seq_lens - chunk_starts).to(torch.int32),
        prefix_cu_seqlens_q=full.prefix_cu_seqlens_q,
        prefix_max_seqlen_q=rows_per_req,
        prefix_max_seqlen_k=min(full.prefix_max_seqlen_k, chunk_size),
        prefix_empty_rows=row_chunk_starts >= rows_seq_lens,
        expand_page_table=slots,
        expand_cache_seqlens=(branch_lens - skipped).to(torch.int32),
        expand_cu_seqlens_q=full.expand_cu_seqlens_q,
    )


def tree_prefix_attention(
    *,
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    cascade: TreeCascade,
    scale: float,
    softcap: float,
    num_splits: int,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prefix pass: ``(out, lse)`` with ``lse`` as ``(total_q, Hq)``."""
    window_size = (
        (cascade.prefix_window_left, 0) if cascade.prefix_window_left >= 0 else (-1, -1)
    )
    out, lse, *_ = flash_attn_with_kvcache(
        q=q,
        k_cache=key_cache,
        v_cache=value_cache,
        page_table=cascade.prefix_page_table,
        cache_seqlens=cascade.prefix_cache_seqlens,
        cu_seqlens_q=cascade.prefix_cu_seqlens_q,
        cu_seqlens_k_new=None,
        max_seqlen_q=cascade.prefix_max_seqlen_q,
        max_seqlen_k=cascade.prefix_max_seqlen_k,
        softmax_scale=scale,
        causal=False,
        window_size=window_size,
        softcap=softcap,
        k_descale=k_descale,
        v_descale=v_descale,
        return_softmax_lse=True,
        num_splits=num_splits,
    )
    lse = lse.T
    if cascade.prefix_empty_rows is not None:
        lse = lse.masked_fill(cascade.prefix_empty_rows[:, None], float("-inf"))
    return out, lse.contiguous()


def _copy_branches_to_scratch(
    *,
    cache: torch.Tensor,
    page_table: torch.Tensor,
    scratch: torch.Tensor,
    scratch_page_table: torch.Tensor,
) -> None:
    rows, width = page_table.shape
    entry = scratch.shape[2:]
    flat = cache.reshape(-1, *entry)
    # A row's scratch pages are consecutive.
    per_row = scratch.view(scratch_page_table.shape[0], -1, *entry)
    per_row[:rows, :width].copy_(
        flat.index_select(0, page_table.reshape(-1).long()).view(rows, width, *entry)
    )


def tree_expand_attention(
    *,
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    scratch_k: torch.Tensor,
    scratch_v: torch.Tensor,
    scratch_page_table: torch.Tensor,
    scale: float,
    softcap: float,
) -> tuple[torch.Tensor, ...]:
    """Expand-pass attention: each query row attends to its tree-branch slots.

    Each row's branch KV is copied into its scratch pages and read by the
    paged decode kernel. Unlike a page_size=1 view, which sgl-kernel-xpu
    serves with a boolean-mask pack and ``.item()``, every shape is fixed, so
    XPU graphs capture it. Returns ``(out, softmax_lse)`` like the kernel.
    """
    rows = page_table.shape[0]
    for cache, scratch in ((key_cache, scratch_k), (value_cache, scratch_v)):
        _copy_branches_to_scratch(
            cache=cache,
            page_table=page_table,
            scratch=scratch,
            scratch_page_table=scratch_page_table,
        )
    return flash_attn_with_kvcache(
        q=q,
        k_cache=scratch_k,
        v_cache=scratch_v,
        page_table=scratch_page_table[:rows],
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k_new=None,
        max_seqlen_q=1,
        softmax_scale=scale,
        causal=False,
        softcap=softcap,
        return_softmax_lse=True,
    )


def tree_mla_workspace(
    *, max_seq_len: int, max_rows: int, page_size: int, device: torch.device
) -> torch.Tensor:
    """Workspace for both MLA passes, which pin ``num_kv_splits=1``; persistent,
    so graphs capture its address."""
    size = max(
        flash_mla_decode_get_workspace_size(
            max_seq_len=max_seq_len,
            num_batches=max_rows,
            num_heads=_MLA_MAX_HEADS,
            page_size=page,
            num_kv_splits=1,
        )
        for page in (page_size, TREE_MLA_SCRATCH_PAGE)
    )
    return torch.empty(size, dtype=torch.uint8, device=device)


def tree_mla_prefix_attention(
    *,
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_cache: torch.Tensor,
    cascade: TreeCascade,
    workspace: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MLA prefix pass: ``(out, natural-log lse)``, every row over the whole
    prefix. flash_mla_decode masks a request's query rows causally, but MLA
    has one latent KV head, so the rows ride in the head dim instead."""
    bs = cascade.prefix_cache_seqlens.shape[0]
    rows_per_req = cascade.prefix_max_seqlen_q
    heads = q_nope.shape[1]
    page_table = cascade.prefix_page_table
    blocks = TREE_MLA_SCRATCH_PAGE // kv_cache.shape[1]
    if page_table.shape[1] % blocks:
        page_table = torch.nn.functional.pad(
            page_table, (0, blocks - page_table.shape[1] % blocks)
        )
    q_nope = q_nope.view(bs, rows_per_req, heads, -1)
    q_rope = q_rope.view(bs, rows_per_req, heads, -1)
    group = max(1, _MLA_MAX_HEADS // heads)
    outs, lses = [], []
    for start in range(0, rows_per_req, group):
        n = min(group, rows_per_req - start)
        out, lse = flash_mla_decode(
            q_nope[:, start : start + n].reshape(bs, n * heads, -1),
            q_rope[:, start : start + n].reshape(bs, n * heads, -1),
            kv_cache,
            cascade.prefix_cache_seqlens,
            page_table,
            workspace,
            scale,
            num_kv_splits=1,
            return_lse=True,
        )
        outs.append(out.view(bs, n, heads, -1))
        lses.append(lse.view(bs, n, heads))
    out = torch.cat(outs, dim=1).view(bs * rows_per_req, heads, -1)
    lse = torch.cat(lses, dim=1).view(bs * rows_per_req, heads)
    return out, lse * _LN2


def tree_expand_mla_attention(
    *,
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    scratch: torch.Tensor,
    scratch_page_table: torch.Tensor,
    workspace: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MLA expand pass: ``(out, natural-log lse)``, each row over its branch
    copied into ``TREE_MLA_SCRATCH_PAGE``-token scratch pages."""
    _copy_branches_to_scratch(
        cache=kv_cache,
        page_table=page_table,
        scratch=scratch,
        scratch_page_table=scratch_page_table,
    )
    out, lse = flash_mla_decode(
        q_nope,
        q_rope,
        scratch,
        cache_seqlens,
        scratch_page_table[: page_table.shape[0]],
        workspace,
        scale,
        num_kv_splits=1,
        return_lse=True,
    )
    return out, lse * _LN2


def apply_attention_sinks(
    *, out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor
) -> torch.Tensor:
    """Fold per-head sink logits into a sink-free softmax output:
    ``out * Z / (Z + exp(sink)) = out * sigmoid(lse - sink)``."""
    scale = torch.sigmoid(lse - sinks.float()[None])
    return (out.float() * scale[..., None]).to(out.dtype)
