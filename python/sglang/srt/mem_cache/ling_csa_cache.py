"""Ling compressed index keys and request-owned, pre-normalization tails.

Physical page IDs are shared with MLA; row offsets within each index page use
``P / r``. Main MLA KV always keeps its original token granularity.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from sglang.srt.configs.ling import LingSparseConfig


@dataclass
class LingCSAPending:
    raw_key: torch.Tensor
    raw_gate: torch.Tensor | None
    block_start_position: torch.Tensor
    valid_count: torch.Tensor
    expected_prefix: torch.Tensor
    generation: torch.Tensor

    def tensors(self):
        return (
            getattr(self, f.name)
            for f in fields(self)
            if getattr(self, f.name) is not None
        )


@dataclass
class LingCSAVerifyWorkspace:
    """Per-request-slot stash of one speculative verify draft window.

    Staging happens during the verify forward (csa_ops.stash_verify_pending)
    and preserves the pending tail until the accept lengths are known
    (update_verify_pending). Provisional compressed blocks are written
    separately, with visibility bounded by each query's causal length.
    `generation` mirrors the pending tail's stale-slot guard -- a stash is
    committed at most once and can never be reused across request-slot
    reallocations.
    """

    window: int
    raw_key: torch.Tensor  # [num_req_slots, window, index_head_dim] bf16
    raw_gate: torch.Tensor | None  # same layout when weighted_pooling
    positions: torch.Tensor  # [num_req_slots, window, position_axes] int64
    generation: torch.Tensor  # [num_req_slots] int64, -1 = empty

    def invalidate(self, slots):
        self.generation[slots] = -1


def ling_csa_pending_bytes(
    config: LingSparseConfig,
    num_req_slots: int,
    num_layers: int,
    verify_window: int = 0,
) -> int:
    # Raw projections are BF16; anchors, counters and generations are int64.
    per_slot = config.compress_ratio * config.index_head_dim * 2
    per_slot *= 2 if config.weighted_pooling else 1
    per_slot += (config.position_axes + 3) * 8
    if verify_window:
        projection = config.index_head_dim * 2 * (2 if config.weighted_pooling else 1)
        per_slot += verify_window * (projection + config.position_axes * 8) + 8
    return per_slot * num_req_slots * num_layers


class LingCSAIndexKeyCache:
    """One compressed page per MLA page and one unfinished block per request."""

    def __init__(self, config, kv_pool, req_pool):
        self.config = config
        config.validate_page_size(kv_pool.page_size)
        self.compress_ratio = config.compress_ratio
        self.compressed_page_size = kv_pool.page_size // self.compress_ratio
        self.num_req_slots = req_pool.req_to_token.size(0)
        self.device = kv_pool.device
        self.verify_window = 0
        self.verify = None
        self.generations = req_pool.req_generation.to(self.device, copy=True)
        pages = (kv_pool.size + kv_pool.page_size - 1) // kv_pool.page_size + 1
        width = self.compressed_page_size * (config.index_head_dim + 4)
        layers = kv_pool.full_attention_layer_id_mapping
        self.first_layer = min(layers)
        self.buffer = {
            layer: torch.zeros((pages, width), dtype=torch.uint8, device=self.device)
            for layer in layers
        }
        self.pending = {layer: self._allocate_pending() for layer in layers}
        req_pool.register_on_alloc_rows(self._on_alloc_rows)

    def _on_alloc_rows(self, rows: list[int]) -> None:
        # Keep the device mirror at a stable address across graph replays.
        slots = torch.as_tensor(rows, device=self.device, dtype=torch.long)
        self.generations[slots] += 1
        if self.verify is not None:
            for workspace in self.verify.values():
                workspace.invalidate(slots)

    def pending_rows(self):
        # A request may resume in a different slot on another worker. Only
        # committed projections, anchors and counts travel with it.
        for layer, pending in self.pending.items():
            for tensor in pending.tensors():
                if tensor is not pending.generation:
                    yield layer, tensor

    def bind_received_tail(self, slot):
        # Never accept a sender's generation or a provisional verify window.
        for pending in self.pending.values():
            pending.generation[slot] = self.generations[slot]

    def _allocate_pending(self) -> LingCSAPending:
        shape = (self.num_req_slots, self.compress_ratio, self.config.index_head_dim)

        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=self.device)

        return LingCSAPending(
            raw_key=zeros(shape, torch.bfloat16),
            raw_gate=(
                zeros(shape, torch.bfloat16) if self.config.weighted_pooling else None
            ),
            block_start_position=zeros(
                (self.num_req_slots, self.config.position_axes), torch.int64
            ),
            valid_count=zeros((self.num_req_slots,), torch.int64),
            expected_prefix=torch.full(
                (self.num_req_slots,), -1, dtype=torch.int64, device=self.device
            ),
            generation=torch.full(
                (self.num_req_slots,), -1, dtype=torch.int64, device=self.device
            ),
        )

    def get_pending(self, layer_id):
        return self.pending[layer_id]

    def ensure_verify_workspace(self, window: int) -> None:
        """Allocate the per-layer verify staging once, graph-capture-safe.

        Called from the attention backend init (before any capture): the
        static ragged verify layout carries one uniform draft window width
        for the server's lifetime. A second call with a different width is a
        server-args change and must be rebuilt, not aliased.
        """
        if window <= 1:
            raise ValueError("Ling CSA verify workspace needs a draft window > 1")
        if self.verify is not None:
            if self.verify_window != window:
                raise ValueError(
                    "Ling CSA verify workspace already allocated with window "
                    f"{self.verify_window}, refusing to switch to {window}"
                )
            return
        workspaces = {}
        for layer, pending in self.pending.items():
            shape = (self.num_req_slots, window, self.config.index_head_dim)
            workspaces[layer] = LingCSAVerifyWorkspace(
                window=window,
                raw_key=pending.raw_key.new_zeros(shape),
                raw_gate=(
                    pending.raw_gate.new_zeros(shape)
                    if pending.raw_gate is not None
                    else None
                ),
                positions=pending.block_start_position.new_zeros(
                    (self.num_req_slots, window, self.config.position_axes)
                ),
                generation=torch.full_like(pending.generation, -1),
            )
        self.verify_window = window
        self.verify = workspaces

    def get_verify_workspace(self, layer_id: int) -> LingCSAVerifyWorkspace:
        if self.verify is None:
            raise RuntimeError(
                "Ling CSA verify workspace was never allocated; the attention "
                "backend must call ensure_verify_workspace before capture"
            )
        return self.verify[layer_id]

    def get_buffer(self, layer_id):
        return self.buffer[layer_id]

    def token_to_compressed_slot(self, locations):
        return locations.long() // self.compress_ratio

    def _views(self, layer):
        page = self.buffer[layer]
        count, dim = self.compressed_page_size, self.config.index_head_dim
        keys = page[:, : count * dim].view(-1, count, dim)
        scales = page[:, count * dim :].view(torch.float32)
        return keys, scales

    def store_completed(self, layer, loc, keys, scales, active_mask):
        # Page zero belongs to padding. Redirect unfinished blocks there so the
        # write has a fixed shape even when replaying a decode CUDA graph.
        slots = torch.where(active_mask, loc.long(), 0)
        pages = slots // self.compressed_page_size
        offsets = slots % self.compressed_page_size
        key_buf, scale_buf = self._views(layer)
        key_buf[pages, offsets] = keys.contiguous().view(torch.uint8)
        scale_buf[pages, offsets] = scales.reshape(-1)

    def gather_dense(self, layer, count, pages):
        n_pages = (count + self.compressed_page_size - 1) // self.compressed_page_size
        ids = pages[:n_pages].long()
        keys, scales = self._views(layer)
        return (
            keys[ids].flatten(0, 1)[:count],
            scales[ids].flatten()[:count],
        )
