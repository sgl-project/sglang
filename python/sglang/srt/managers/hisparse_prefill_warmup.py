"""Prefill tail Top-k union warm-up for HiSparse decode device buffers.

Inspired by MFlashKV (Section 6.3): for long prompts whose length exceeds
``device_buffer_size``, keeping only the first ``device_buffer_size`` tokens
(staging path) or starting with an empty ``-1`` buffer (direct-to-host PD path)
causes heavy cold-start misses on decode step 1.

Recording the union of Top-k positions selected by the trailing
``min(L_ext, prefill_warmup_tokens)`` prefill query tokens—ranked by most-recent
selecting query position—seeds each layer's decode device buffer with salient
historical KV before step 1 at zero steady-state decode overhead.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, Optional, Sequence

import torch

if TYPE_CHECKING:
    from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator

logger = logging.getLogger(__name__)

# Bit-packing shift for `(token_id << _RANK_BITS) | rank`:
# supports up to 1M query tokens per prefill and up to 2^42 token IDs in int64.
_RANK_BITS = 20
_RANK_MASK = (1 << _RANK_BITS) - 1


def select_tail_topk_union(
    tail_topk: torch.Tensor,
    *,
    max_token_exclusive: int,
    capacity: int,
    rank_offset: int = 0,
    prev_tokens: Optional[torch.Tensor] = None,
    prev_ranks: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute up to ``capacity`` distinct salient token IDs from ``tail_topk``.

    Args:
        tail_topk: ``[W, K]`` integer tensor of logical KV positions selected by
            the trailing ``W`` prefill query rows.
        max_token_exclusive: Upper bound (exclusive) on valid KV positions
            (typically ``seq_len - 1`` so ``newest_token`` stays in its
            dedicated slot outside LRU).
        capacity: Maximum number of warmed tokens (``device_buffer_size``).
        rank_offset: Monotonic base rank for multi-chunk prefill merging.
        prev_tokens: Optional ``[M]`` int32 token IDs from an earlier prefill
            chunk of the same request and layer.
        prev_ranks: Optional ``[M]`` int32 last-selecting ranks for ``prev_tokens``.

    Returns:
        ``(tokens_i32, ranks_i32)`` sorted in descending recency order (index 0
        is hottest / MRU), length ``<= capacity``.
    """
    device = tail_topk.device
    empty_i32 = torch.empty((0,), dtype=torch.int32, device=device)
    if capacity <= 0 or max_token_exclusive <= 0:
        return empty_i32, empty_i32

    chunks_tok: list[torch.Tensor] = []
    chunks_rank: list[torch.Tensor] = []

    if prev_tokens is not None and prev_tokens.numel() > 0:
        assert prev_ranks is not None
        keep = (prev_tokens >= 0) & (prev_tokens < max_token_exclusive)
        if torch.any(keep):
            chunks_tok.append(prev_tokens[keep].to(torch.int64))
            chunks_rank.append(prev_ranks[keep].to(torch.int64))

    if tail_topk.numel() > 0:
        w, k = tail_topk.shape
        tok_flat = tail_topk.reshape(-1).to(torch.int64)
        # 1-based rank so every valid entry has rank >= 1, clamped to _RANK_MASK.
        row_ranks = (
            torch.arange(1, w + 1, dtype=torch.int64, device=device) + rank_offset
        ).clamp_(max=_RANK_MASK)
        rank_flat = row_ranks.unsqueeze(1).expand(w, k).reshape(-1)
        valid = (tok_flat >= 0) & (tok_flat < max_token_exclusive)
        if torch.any(valid):
            chunks_tok.append(tok_flat[valid])
            chunks_rank.append(rank_flat[valid])

    if not chunks_tok:
        return empty_i32, empty_i32

    all_tok = torch.cat(chunks_tok) if len(chunks_tok) > 1 else chunks_tok[0]
    all_rank = torch.cat(chunks_rank) if len(chunks_rank) > 1 else chunks_rank[0]

    # Sort descending by `(tok << _RANK_BITS) | rank`: for each unique token,
    # its first occurrence carries its maximum (most recent) selecting rank.
    packed = (all_tok << _RANK_BITS) | (all_rank & _RANK_MASK)
    packed_sorted, _ = torch.sort(packed, descending=True)
    tok_sorted = packed_sorted >> _RANK_BITS

    is_first = torch.empty_like(tok_sorted, dtype=torch.bool)
    is_first[0] = True
    if tok_sorted.numel() > 1:
        is_first[1:] = tok_sorted[1:] != tok_sorted[:-1]

    uniq_packed = packed_sorted[is_first]
    uniq_tok = uniq_packed >> _RANK_BITS
    uniq_rank = uniq_packed & _RANK_MASK

    # Order unique tokens by descending recency (tie-break by higher token ID,
    # favoring more recent positions within the context).
    recency_key = (uniq_rank << 32) | uniq_tok
    if recency_key.numel() > capacity:
        _, top_idx = torch.topk(recency_key, k=capacity, largest=True, sorted=True)
    else:
        _, top_idx = torch.sort(recency_key, descending=True)

    return uniq_tok[top_idx].to(torch.int32), uniq_rank[top_idx].to(torch.int32)


class HiSparsePrefillWarmup:
    """Per-request prefill tail Top-k union tracker for HiSparse decode warm-up.

    Holds lightweight temporary GPU tensors only for active prefilling requests
    when ``warmup_tokens > 0``; all state for a request is freed immediately
    once its decode device buffer is warmed (or if the request is released).
    """

    def __init__(
        self,
        *,
        warmup_tokens: int,
        device_buffer_size: int,
        layer_num: int,
        compress_ratio: int = 1,
        pool_layer_index: Optional[Sequence[int]] = None,
        shared_index_anchor: Optional[Dict[int, int]] = None,
    ) -> None:
        if warmup_tokens < 0:
            raise ValueError(
                f"prefill_warmup_tokens must be non-negative, got {warmup_tokens}"
            )
        self.warmup_tokens = int(warmup_tokens)
        self.device_buffer_size = int(device_buffer_size)
        self.layer_num = int(layer_num)
        self.compress_ratio = int(compress_ratio)
        self._pool_layer_index = pool_layer_index
        # Maps skip_layer -> anchor_layer for shared-index prefetch groups so
        # skip layers inherit their anchor's exact slot layout (lockstep).
        self._shared_index_anchor: Dict[int, int] = dict(shared_index_anchor or {})

        # req_pool_idx -> {pool_layer_id: (tokens_i32, ranks_i32, next_rank_offset)}
        self._pending: Dict[int, Dict[int, tuple[torch.Tensor, torch.Tensor, int]]] = {}

    @property
    def enabled(self) -> bool:
        return self.warmup_tokens > 0

    def _resolve_layer(self, layer_id: int) -> int:
        if self._pool_layer_index is not None:
            return self._pool_layer_index[layer_id]
        return layer_id

    def record_extend_topk(
        self,
        *,
        req_pool_indices: torch.Tensor,
        extend_seq_lens: Sequence[int],
        seq_lens: Sequence[int],
        layer_id: int,
        topk_indices: torch.Tensor,
        already_compressed: bool = False,
    ) -> None:
        """Record trailing prefill Top-k selections for each request in a batch."""
        if not self.enabled or topk_indices.numel() == 0:
            return
        pool_layer = self._resolve_layer(layer_id)
        if pool_layer in self._shared_index_anchor:
            return

        req_ids = (
            req_pool_indices.tolist()
            if isinstance(req_pool_indices, torch.Tensor)
            else list(req_pool_indices)
        )
        offset = 0
        for req_idx, ext_len, seq_len in zip(req_ids, extend_seq_lens, seq_lens):
            ext_len = int(ext_len)
            seq_len = int(seq_len)
            if ext_len <= 0:
                continue
            tail_len = min(ext_len, self.warmup_tokens)
            tail_start = offset + ext_len - tail_len
            tail_slice = topk_indices[tail_start : offset + ext_len]
            offset += ext_len

            # Convert to HiSparse buffer coordinate space when compressed (e.g. C4).
            host_seq_len = seq_len // self.compress_ratio
            if host_seq_len <= self.device_buffer_size:
                # Short prompts already fit entirely in device_buffer_size.
                continue

            if self.compress_ratio > 1 and not already_compressed:
                tail_slice = torch.where(
                    tail_slice >= 0, tail_slice // self.compress_ratio, tail_slice
                )

            req_map = self._pending.setdefault(int(req_idx), {})
            prev = req_map.get(pool_layer)
            if prev is not None and ext_len < self.warmup_tokens:
                prev_tokens, prev_ranks, rank_offset = prev
            else:
                prev_tokens, prev_ranks, rank_offset = None, None, 0

            tokens, ranks = select_tail_topk_union(
                tail_slice,
                max_token_exclusive=host_seq_len - 1,
                capacity=self.device_buffer_size,
                rank_offset=rank_offset,
                prev_tokens=prev_tokens,
                prev_ranks=prev_ranks,
            )
            if tokens.numel() > 0:
                req_map[pool_layer] = (tokens, ranks, rank_offset + tail_len)

    def has_warm_tokens(self, req_pool_idx: int) -> bool:
        return bool(self._pending.get(int(req_pool_idx)))

    def export_warm_tokens(self, req_pool_idx: int) -> Dict[int, torch.Tensor]:
        """Export recorded warm token IDs per layer (e.g. for PD prefill->decode handoff)."""
        req_map = self._pending.get(int(req_pool_idx))
        if not req_map:
            return {}
        return {layer_id: entry[0].clone() for layer_id, entry in req_map.items()}

    def import_warm_tokens(
        self, req_pool_idx: int, warm_by_layer: Dict[int, torch.Tensor]
    ) -> None:
        """Import precomputed warm token IDs on a decode node before direct admission."""
        if not self.enabled or not warm_by_layer:
            return
        req_map = self._pending.setdefault(int(req_pool_idx), {})
        for layer_id, tokens in warm_by_layer.items():
            if tokens.numel() == 0:
                continue
            clipped = tokens[: self.device_buffer_size].to(dtype=torch.int32)
            ranks = torch.arange(
                clipped.numel(), 0, -1, dtype=torch.int32, device=clipped.device
            )
            req_map[int(layer_id)] = (clipped, ranks, int(clipped.numel()))

    def clear(self, req_pool_idx: int) -> None:
        self._pending.pop(int(req_pool_idx), None)

    def clear_all(self) -> None:
        self._pending.clear()

    def apply_to_device_buffer(
        self,
        coordinator: HiSparseCoordinator,
        req_pool_idx: int,
        host_len: int,
    ) -> bool:
        """Seed each layer's decode device buffer from host DRAM using recorded salient tokens.

        Returns True if any layer was warmed. Always clears temporary tracking state
        for ``req_pool_idx`` before returning.
        """
        req_map = self._pending.pop(int(req_pool_idx), None)
        if (
            not self.enabled
            or not req_map
            or host_len <= coordinator.device_buffer_size
        ):
            return False

        warmed_any = False
        buf_size = coordinator.device_buffer_size
        io_backend = "kernel"

        for pool_layer in range(self.layer_num):
            src_layer = self._shared_index_anchor.get(pool_layer, pool_layer)
            entry = req_map.get(src_layer)
            if entry is None:
                continue
            warm_tokens = entry[0]
            # Defensive guard: keep only valid in-range tokens (< host_len - 1).
            valid = (warm_tokens >= 0) & (warm_tokens < host_len - 1)
            warm_tokens = warm_tokens[valid][:buf_size]
            if warm_tokens.numel() == 0:
                continue

            if coordinator.spec_swap.enabled:
                warm_tokens = coordinator.spec_swap.seed_layer_cache(
                    req_pool_idx=req_pool_idx,
                    layer_id=pool_layer,
                    warm_tokens=warm_tokens,
                )
                if warm_tokens.numel() == 0:
                    continue

            n = int(warm_tokens.numel())
            host_indices = coordinator.req_to_host_pool[
                req_pool_idx, warm_tokens.to(torch.long)
            ]
            device_locs = coordinator.req_device_buffer_token_locs[
                pool_layer, req_pool_idx, :n
            ].to(torch.int64)

            mem_layer_id = (
                coordinator.mem_pool_device.start_layer + pool_layer
                if coordinator.is_m3_hisparse
                else pool_layer
            )
            coordinator.mem_pool_host.load_to_device_per_layer(
                coordinator.mem_pool_device,
                host_indices,
                device_locs,
                mem_layer_id,
                io_backend=io_backend,
            )

            coordinator.req_device_buffer_tokens[pool_layer, req_pool_idx, :n] = (
                warm_tokens
            )
            if n < buf_size:
                coordinator.req_device_buffer_tokens[
                    pool_layer, req_pool_idx, n:buf_size
                ] = -1
            coordinator.lru_slots[pool_layer, req_pool_idx, :].copy_(
                coordinator._lru_init
            )
            warmed_any = True

        return warmed_any
