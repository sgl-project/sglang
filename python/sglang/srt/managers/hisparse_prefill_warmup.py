"""Prefill tail Top-k union warm-up for HiSparse decode device buffers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Sequence

import torch

if TYPE_CHECKING:
    from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator

# Bit-packing shift for `((token_id + 1) << _RANK_BITS) | rank`:
# supports up to 1M query tokens per prefill and up to 2^42 token IDs in int64.
_RANK_BITS = 20
_RANK_MASK = (1 << _RANK_BITS) - 1
_TOK_MASK = (1 << 32) - 1


def select_tail_topk_union(
    tail_topk: torch.Tensor,
    *,
    max_token_exclusive: int,
    capacity: int,
    rank_offset: int = 0,
    prev_tokens: Optional[torch.Tensor] = None,
    prev_ranks: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return fixed-size ``(tokens_i32, ranks_i32)`` sorted most-recent first.

    Excludes tokens ``>= max_token_exclusive`` (keeping ``newest_token`` out of
    LRU) and pads unused tail slots with ``(-1, 0)`` so no host sync occurs.
    """
    device = tail_topk.device
    if capacity <= 0 or max_token_exclusive <= 0:
        empty = torch.empty((0,), dtype=torch.int32, device=device)
        return empty, empty

    chunks_packed: list[torch.Tensor] = []

    if prev_tokens is not None and prev_tokens.numel() > 0:
        assert prev_ranks is not None
        p_tok = prev_tokens.to(torch.int64)
        p_rank = prev_ranks.to(torch.int64).clamp(min=0, max=_RANK_MASK)
        p_valid = (p_tok >= 0) & (p_tok < max_token_exclusive) & (p_rank > 0)
        p_packed = ((p_tok + 1) << _RANK_BITS) | p_rank
        chunks_packed.append(torch.where(p_valid, p_packed, 0))

    if tail_topk.numel() > 0:
        w, k = tail_topk.shape
        tok_flat = tail_topk.reshape(-1).to(torch.int64)
        row_ranks = (
            torch.arange(1, w + 1, dtype=torch.int64, device=device) + rank_offset
        ).clamp_(max=_RANK_MASK)
        rank_flat = row_ranks.unsqueeze(1).expand(w, k).reshape(-1)
        valid = (tok_flat >= 0) & (tok_flat < max_token_exclusive)
        t_packed = ((tok_flat + 1) << _RANK_BITS) | rank_flat
        chunks_packed.append(torch.where(valid, t_packed, 0))

    if not chunks_packed:
        empty = torch.empty((0,), dtype=torch.int32, device=device)
        return empty, empty

    packed = torch.cat(chunks_packed) if len(chunks_packed) > 1 else chunks_packed[0]
    # Descending sort places each unique token's max rank first and 0 sentinels last.
    packed_sorted, _ = torch.sort(packed, descending=True)
    tok_plus1 = packed_sorted >> _RANK_BITS

    is_first = torch.empty_like(tok_plus1, dtype=torch.bool)
    is_first[0] = tok_plus1[0] > 0
    if tok_plus1.numel() > 1:
        is_first[1:] = (tok_plus1[1:] > 0) & (tok_plus1[1:] != tok_plus1[:-1])

    rank_sorted = packed_sorted & _RANK_MASK
    recency_key = torch.where(
        is_first,
        (rank_sorted << 32) | tok_plus1,
        torch.zeros_like(packed_sorted),
    )

    k_out = min(capacity, recency_key.numel())
    top_keys, _ = torch.topk(recency_key, k=k_out, largest=True, sorted=True)
    out_tok = torch.where(top_keys > 0, (top_keys & _TOK_MASK) - 1, -1).to(torch.int32)
    out_rank = (top_keys >> 32).to(torch.int32)
    return out_tok, out_rank


class HiSparsePrefillWarmup:
    """Tracks trailing prefill Top-k tokens per request to warm decode buffers."""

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
        # Maps skip_layer -> anchor_layer so skip layers inherit the anchor's slot layout.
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
        req_pool_indices: torch.Tensor | Sequence[int],
        extend_seq_lens: Sequence[int],
        seq_lens: Sequence[int],
        layer_id: int,
        topk_indices: torch.Tensor,
        already_compressed: bool = False,
    ) -> None:
        if not self.enabled or topk_indices.numel() == 0:
            return
        pool_layer = self._resolve_layer(layer_id)
        if pool_layer in self._shared_index_anchor:
            return
        # Short prompts fit inside device_buffer_size; skip before touching req_pool_indices.
        if not any(
            int(s) // self.compress_ratio > self.device_buffer_size for s in seq_lens
        ):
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

            host_seq_len = seq_len // self.compress_ratio
            if host_seq_len <= self.device_buffer_size:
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
        """Seed each warmed layer's decode device buffer from host DRAM."""
        req_map = self._pending.pop(int(req_pool_idx), None)
        if (
            not self.enabled
            or not req_map
            or host_len <= coordinator.device_buffer_size
        ):
            return False

        warmed_any = False
        buf_size = coordinator.device_buffer_size
        lru_dtype = coordinator.lru_slots.dtype
        lru_dev = coordinator.lru_slots.device
        buf_arange = torch.arange(buf_size, dtype=torch.int64, device=lru_dev)

        for pool_layer in range(self.layer_num):
            src_layer = self._shared_index_anchor.get(pool_layer, pool_layer)
            entry = req_map.get(src_layer)
            if entry is None:
                continue
            warm_tokens = entry[0][:buf_size]
            m = warm_tokens.numel()
            if m == 0:
                continue
            valid = (warm_tokens >= 0) & (warm_tokens < host_len - 1)

            if coordinator.spec_swap.enabled:
                buf_toks, num_placed = coordinator.spec_swap.seed_layer_cache(
                    req_pool_idx=req_pool_idx,
                    layer_id=pool_layer,
                    warm_tokens=warm_tokens,
                    valid_mask=valid,
                )
            else:
                num_placed = valid.to(torch.int64).sum()
                fwd = torch.cumsum(valid.to(torch.int64), dim=0) - 1
                rev_slots = num_placed - 1 - fwd
                dst_idx = torch.where(valid, rev_slots, m)
                placed_pad = torch.full(
                    (m + 1,), -1, dtype=torch.int32, device=warm_tokens.device
                )
                placed_pad.scatter_(0, dst_idx, warm_tokens.to(torch.int32))
                buf_toks = placed_pad[:m]

            # Copy m fixed slots without GPU-CPU sync; -1 tail entries read slot 0
            # into unused device slots that remain marked -1 in req_device_buffer_tokens.
            safe_toks = torch.where(buf_toks >= 0, buf_toks, 0).to(torch.long)
            host_indices = coordinator.req_to_host_pool[req_pool_idx, safe_toks]
            device_locs = coordinator.req_device_buffer_token_locs[
                pool_layer, req_pool_idx, :m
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
                io_backend="kernel",
            )

            coordinator.req_device_buffer_tokens[pool_layer, req_pool_idx, :m] = (
                buf_toks
            )
            if m < buf_size:
                coordinator.req_device_buffer_tokens[
                    pool_layer, req_pool_idx, m:buf_size
                ] = -1
            # hisparse.cuh evicts from index 0 upward: empty slots [num_placed..buf-1]
            # come first, followed by warm slots [0..num_placed-1] coldest to hottest.
            lru_order = ((buf_arange + num_placed) % buf_size).to(lru_dtype)
            coordinator.lru_slots[pool_layer, req_pool_idx, :].copy_(lru_order)
            warmed_any = True

        return warmed_any
