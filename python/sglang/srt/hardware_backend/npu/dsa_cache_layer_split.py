# SPDX-License-Identifier: Apache-2.0
"""Layer-sharded NPU MLA KV cache pool for context-parallel prefill.

NPU counterpart of ``sglang.srt.mem_cache.dsa_cache_layer_split.LayerSplitDSATokenToKVPool``:
splits the DSA MLA KV/indexer cache layers across context-parallel (CP) ranks so
each rank only materializes the layers it owns, reducing per-rank KV memory.
When a rank needs to read a layer it does not own, the owning rank broadcasts
that layer's buffer into a full-size per-rank remote scratch tensor.

The shard math / pairing discipline / per-kind state machine live in
``NPULayerSplitMixin``; this file provides the buffer layout, the broadcast
units, and the NPU-specific perf pieces (row-bound slicing, patch-write scratch
stores).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.hardware_backend.npu.layer_split_mixin import (
    NPULayerSplitMixin,
    _SplitKindState,
)
from sglang.srt.hardware_backend.npu.memory_pool_npu import (
    NPUDSATokenToKVPool,
    NPUMLATokenToKVPool,
)
from sglang.srt.mem_cache.memory_pool import unwrap_write_loc
from sglang.srt.utils.device import is_npu

if is_npu():
    from sgl_kernel_npu.operators.mem_cache import scatter_nd_update_

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention

logger = logging.getLogger(__name__)

KIND_KV = "kv"
KIND_INDEX = "index"

# Opt-in, zero-overhead-when-off probe for the owner-broadcast cost.
# forward (the bound setter runs once per forward).






class LayerSplitNPUMLATokenToKVPool(NPULayerSplitMixin, NPUMLATokenToKVPool):
    """NPU MLA KV pool that shards layers across CP ranks with owner-broadcast reads.

    Layout: ``k_buffer``/``v_buffer`` (and the indexer buffers) keep their stacked
    layer-first shape, but dim 0 holds only the *owned* layers; ``_kv_local_offset``
    rebases a global layer id onto the owned rows. Reads of non-owned layers
    broadcast the owner's layer buffer into the dedicated ``remote_*`` scratch
    tensors.
    """

    _kv_used_bound = 0
    _idx_used_bound = 0
    # Bound of the rows the current forward references (set once per forward
    # by the attention backend); 0 keeps get-time fallbacks full-width until
    # the first bound arrives.
    forward_row_bound = 0

    def __init__(
        self,
        *args,
        layer_shard_rank: int,
        layer_shard_size: int,
        **kwargs,
    ):
        self._init_layer_split(layer_shard_rank, layer_shard_size)
        super().__init__(*args, **kwargs)
        # First global layer index the PD transfer labels this stage with.
        self.layer_shard_start = self.start_layer + self._owned_local_layer_range()[0]

    def _create_buffers(self):
        self._log_layer_shard_plan("MLA")
        if self.enable_sparsity_driven_kv_offload:
            raise ValueError(
                "--enable-dsa-cache-layer-split is incompatible with "
                "sparsity-driven KV offload"
            )
        owned_start, owned_end = self._owned_local_layer_range()
        num_owned = owned_end - owned_start
        # Rebuild the indexer bookkeeping over owned layers only: the base
        # read/write paths resolve index buffers via _get_indexer_slot and
        # iterate self.indexer_layer_ids for transfer/state metadata.
        self.indexer_layer_ids = tuple(
            layer_id
            for layer_id in self.indexer_layer_ids
            if owned_start <= layer_id - self.start_layer < owned_end
        )
        self.num_indexer_layers = len(self.indexer_layer_ids)
        self.indexer_layer_id_to_slot = {
            layer_id: slot for slot, layer_id in enumerate(self.indexer_layer_ids)
        }
        # Delegate the owned-layer allocation to the base implementation. It
        # owns the per-config dtypes (modelslim fp8 latent / bf16 rope /
        # indexer store dtype), the pooled index page count
        # (index_size // (index_page_size * index_kpool)) and the optional
        # indexer scale buffer. Re-implementing it here let those drift, which
        # silently corrupts non-owned layer reads.
        super()._create_buffers()
        kv_pages = self.k_buffer.shape[1]
        index_pages = (
            0 if self.index_k_buffer is None else self.index_k_buffer.shape[1]
        )
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            # Full-size remote scratch per buffer type, refreshed by the
            # owner-broadcast whenever a non-owned layer is read. K and V
            # live in ONE flat byte allocation (one allocation, two dtype
            # views); dtypes come from the owned buffers so scratch reads and
            # writes stay byte-compatible with the base pool.
            _k_dtype = self.k_buffer.dtype
            _v_dtype = self.v_buffer.dtype
            _k_bytes = (
                kv_pages * self.page_size * self.kv_cache_dim * _k_dtype.itemsize
            )
            _v_bytes = (
                kv_pages * self.page_size * self.kr_cache_dim * _v_dtype.itemsize
            )
            remote_kv_all = torch.empty(
                _k_bytes + _v_bytes, dtype=torch.uint8, device=self.device
            )
            self.remote_kv_all = remote_kv_all
            self.remote_k_buffer = (
                remote_kv_all[:_k_bytes]
                .view(self.store_dtype)
                .view(kv_pages, self.page_size, 1, self.kv_cache_dim)
            )
            self.remote_v_buffer = (
                remote_kv_all[_k_bytes:]
                .view(_v_dtype)
                .view(kv_pages, self.page_size, 1, self.kr_cache_dim)
            )
            self._v_dtype = _v_dtype
            self._kv_capacity_tokens = kv_pages * self.page_size
            remote_index_k_buffer = None
            remote_index_k_scale_buffer = None
            if self.index_k_buffer is not None:
                remote_index_k_buffer = torch.empty(
                    (index_pages, self.index_page_size, 1, self.index_head_dim),
                    dtype=self.index_k_buffer.dtype,
                    device=self.device,
                )
                if self.index_k_scale_buffer is not None:
                    remote_index_k_scale_buffer = torch.empty(
                        (index_pages, self.index_page_size, 1),
                        dtype=self.index_k_scale_buffer.dtype,
                        device=self.device,
                    )
            self.remote_index_k_buffer = remote_index_k_buffer
            self.remote_index_k_scale_buffer = remote_index_k_scale_buffer

        # Row-space bound of the current kick's broadcast: rows [0, bound)
        # below the batch's patch-write region.
        self._kv_used_bound = 0
        self._idx_used_bound = 0
        # Bound of the rows the current forward references, set once per
        # forward by the attention backend. Get-time fallback broadcasts would
        # otherwise copy the whole pool (millions of rows) per layer.
        self.forward_row_bound = 0

        self._register_split_kind(KIND_KV, remote_kv_all)
        self._register_split_kind(KIND_INDEX, remote_index_k_buffer)

    def set_forward_row_bound(self, bound: int) -> None:
        """Limit this forward's owner broadcasts to its live cache rows."""
        self.forward_row_bound = max(int(bound), 0)

    def get_kv_size_bytes(self):
        # Scratch storage is persistent and must be included in memory reports.
        size = super().get_kv_size_bytes()
        for st in self._ls_states.values():
            if st.scratch is not None:
                size += st.scratch.nbytes
        scale = getattr(self, "remote_index_k_scale_buffer", None)
        if scale is not None:
            size += scale.nbytes
        return size

    def _kv_local_offset(self, layer_id: int) -> int:
        owned_start, _ = self._owned_local_layer_range()
        return layer_id - self.start_layer - owned_start

    def _kv_buffer_layer_num(self) -> int:
        # Base allocation sizes dim 0 from this hook; the split pool keeps only
        # the owned layers (see NPUMLATokenToKVPool._kv_buffer_layer_num).
        owned_start, owned_end = self._owned_local_layer_range()
        return owned_end - owned_start

    def _kv_buffer_layer_ids(self) -> range:
        owned_start, owned_end = self._owned_local_layer_range()
        return range(self.start_layer + owned_start, self.start_layer + owned_end)

    def _kv_slice_tokens(self, used_bound: Optional[int]) -> int:
        """Row-space slice of the remote scratches for a bound.
        The bound is POOL ROWS (token-major flat rows).
        """
        if not used_bound or used_bound <= 0:
            return self._kv_capacity_tokens
        return min(used_bound, self._kv_capacity_tokens)

    def _maybe_view_dtype(self, buffer: torch.Tensor) -> torch.Tensor:
        if self.store_dtype != self.dtype:
            return buffer.view(self.dtype)
        return buffer

    def _ensure_remote_kind(
        self,
        kind: str,
        layer_id: int,
        index=None,
        *,
        layer_transfer_counter=None,
    ) -> None:
        """Mixin ensure, with the get-time fallback bounded to the forward's
        live rows (a 0 bound keeps the upstream full-pool behavior)."""
        if index is None:
            bound = self.forward_row_bound or None
            if bound is not None and kind == KIND_INDEX:
                # The forward bound is token-space while the index cache
                # holds one row per index_kpool tokens: round up so the
                # partially filled pool row at the boundary is included.
                # Missing index_kpool (bare skeletons) degenerates to 1.
                kpool = getattr(self, "index_kpool", 1)
                bound = (bound + kpool - 1) // kpool
                self._idx_used_bound = self.forward_row_bound
            index = bound
        super()._ensure_remote_kind(
            kind, layer_id, index, layer_transfer_counter=layer_transfer_counter
        )

    def _split_broadcast_units(
        self, kind: str, layer_id: int, index
    ) -> List[Tuple[Optional[torch.Tensor], torch.Tensor]]:
        """Tensors carried by one kind broadcast: ``(owner_src, non_owner_dest)``.

        ``index`` is a token-row bound when given; 0/None keeps the upstream
        full-pool broadcast.
        """
        is_owner = self._is_layer_owned(layer_id)
        if kind == KIND_KV:
            slice_tokens = self._kv_slice_tokens(index)
            offset = self._kv_local_offset(layer_id)
            units = []
            if is_owner:
                units.append(
                    (
                        self.k_buffer[offset].view(-1, self.kv_cache_dim)[
                            :slice_tokens
                        ],
                        None,
                    )
                )
            else:
                units.append(
                    (
                        None,
                        self.remote_k_buffer.view(-1, self.kv_cache_dim)[
                            :slice_tokens
                        ],
                    )
                )
            # Layouts that carry the rope inside the main KV record (e.g.
            # GLM's modelslim scheme) report qk_rope_head_dim == 0 and keep a
            # 0-width V buffer; skip its broadcast. kr_cache_dim is
            # config-only, so every rank skips identically and the broadcast
            # stays paired across the CP group.
            if self.kr_cache_dim > 0:
                if is_owner:
                    units.append(
                        (
                            self.v_buffer[offset].view(-1, self.kr_cache_dim)[
                                :slice_tokens
                            ],
                            None,
                        )
                    )
                else:
                    units.append(
                        (
                            None,
                            self.remote_v_buffer.view(-1, self.kr_cache_dim)[
                                :slice_tokens
                            ],
                        )
                    )
            return units
        assert kind == KIND_INDEX, kind
        if self.remote_index_k_buffer is None:
            # No indexer scratch on this config: nothing to carry. Config-only,
            # so every rank returns an empty unit list and stays paired.
            return []
        cap_elems = self.remote_index_k_buffer.numel()
        cap_tokens = cap_elems // self.index_head_dim
        if index:
            # ``index`` is a pool-row count: the token-to-row rounding lives
            # with the callers (they know the bound's space), the units slice
            # the already-rounded row count.
            n_tok = min(index, cap_tokens)
        else:
            n_tok = cap_tokens
        n_elems = n_tok * self.index_head_dim
        units = []
        if is_owner:
            slot = self.indexer_layer_id_to_slot.get(layer_id)
            units.append((self.index_k_buffer[slot].view(-1)[:n_elems], None))
            if self.index_k_scale_buffer is not None:
                units.append((self.index_k_scale_buffer[slot], None))
        else:
            units.append((None, self.remote_index_k_buffer.view(-1)[:n_elems]))
            if self.remote_index_k_scale_buffer is not None:
                units.append((None, self.remote_index_k_scale_buffer))
        return units

    def prefetch_index_k_buffer(
        self, layer_id: int, used_bound: Optional[int] = None
    ) -> None:
        """Kick off an owner-broadcast of ``layer_id``'s index-K scratch.

        Skipped for quant indexers: the fp32 scale rows are not covered
        by the patch-write path, so those configs keep the get-time broadcast.
        """
        if (
            self.remote_index_k_buffer is None
            or self.remote_index_k_scale_buffer is not None
        ):
            return
        self._idx_used_bound = used_bound or 0
        # Round the token-space prefetch bound up to whole index rows.
        index = None
        if used_bound:
            # Round the token-space prefetch bound up to whole index rows
            # (missing index_kpool on bare skeletons degenerates to 1).
            kpool = getattr(self, "index_kpool", 1)
            index = (used_bound + kpool - 1) // kpool
        self._prefetch_kind(KIND_INDEX, layer_id, index)

    def prefetch_kv_buffer(
        self,
        layer_id: int,
        layer_transfer_counter=None,
        layer_transfer_idx: Optional[int] = None,
        used_bound: Optional[int] = None,
    ) -> None:
        """Kick off an owner-broadcast of ``layer_id``'s latent KV.

        One layer ahead of the read. This is the prefix-row delivery of the
        patch-write scheme: the broadcast carries the owner's pre-write bytes
        (prefix rows correct, this forward's new-token rows stale), and the
        layer's ``set_kv_buffer`` (``cp_gathered_chunk=True``) scatters the
        CP-gathered new rows on top and registers the layer so the get skips
        the broadcast entirely. Without the set-side patch-write the pending
        copy is discarded and the get falls back to the synchronous
        broadcast.
        """
        self._kv_used_bound = used_bound or 0
        self._prefetch_kind(
            KIND_KV,
            layer_id,
            self._kv_used_bound,
            layer_transfer_counter=layer_transfer_counter,
            layer_transfer_idx=layer_transfer_idx,
        )

    def get_kv_buffer(self, layer_id: int):
        self._raise_if_native_kv_cache_disabled()
        self._ensure_remote_kind(
            KIND_KV, layer_id, layer_transfer_counter=self.layer_transfer_counter
        )
        if self._is_layer_owned(layer_id):
            return super().get_kv_buffer(layer_id)
        # The remote scratch mirrors one layer's [pages, page_size, ...]
        # allocation, so the KPool-compress physical view applies to it too.
        # No dtype view here: the base get_kv_buffer returns the stored bytes.
        k, v = self._kpool_physical_kv_view(self.remote_k_buffer, self.remote_v_buffer)
        return k, v

    def get_key_buffer(self, layer_id: int):
        self._raise_if_native_kv_cache_disabled()
        self._ensure_remote_kind(
            KIND_KV, layer_id, layer_transfer_counter=self.layer_transfer_counter
        )
        if self._is_layer_owned(layer_id):
            return super().get_key_buffer(layer_id)
        return self._maybe_view_dtype(self.remote_k_buffer)

    def get_value_buffer(self, layer_id: int):
        self._raise_if_native_kv_cache_disabled()
        self._ensure_remote_kind(
            KIND_KV, layer_id, layer_transfer_counter=self.layer_transfer_counter
        )
        if self._is_layer_owned(layer_id):
            return super().get_value_buffer(layer_id)
        return self._maybe_view_dtype(self.remote_v_buffer)

    def get_index_k_buffer(self, layer_id: int):
        self._raise_if_native_kv_cache_disabled()
        if self.index_k_buffer is None:
            raise RuntimeError("NPU MLA index KV cache is not allocated.")
        # Every rank (owner included) goes through the broadcastable path so the
        # HCCL broadcast is paired across the CP group.
        self._ensure_remote_kind(
            KIND_INDEX, layer_id, layer_transfer_counter=self.layer_transfer_counter
        )
        if self._is_layer_owned(layer_id):
            return super().get_index_k_buffer(layer_id)
        # Same dtype-view rule as the base get_index_k_buffer: only an indexer
        # that follows the main KV's byte store is viewed back to the KV dtype.
        if self.index_k_store_dtype == self.store_dtype != self.dtype:
            return self.remote_index_k_buffer.view(self.dtype)
        return self.remote_index_k_buffer

    def get_index_k_scale_buffer(self, layer_id: int):
        self._ensure_remote_kind(
            KIND_INDEX, layer_id, layer_transfer_counter=self.layer_transfer_counter
        )
        if self._is_layer_owned(layer_id):
            return super().get_index_k_scale_buffer(layer_id)
        return self.remote_index_k_scale_buffer

    def set_kv_buffer(
        self,
        layer: RadixAttention,
        loc_info: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        cp_gathered_full: bool = False,
        cp_gathered_chunk: bool = False,
    ):
        layer_id = layer.layer_id
        st: _SplitKindState = self._split_state(KIND_KV)
        prefix_broadcast_pending = (
            st.pending_remote_broadcast and st.pending_remote_layer_id == layer_id
        )
        had_remote_copy = st.remote_layer_id == layer_id
        # Consume/invalidate the pending remote copy on EVERY rank
        # (before the owned-only early return), so the follow-up get-time
        # broadcast decision stays paired across the CP group. A write
        # this layer must re-broadcast on both ranks.
        if st.pending_remote_layer_id == layer_id:
            self._finalize_pending_kind(KIND_KV, set_remote_layer_id=False)
        self._invalidate_kind_cache(KIND_KV, layer_id)
        if (
            cp_gathered_full
            or (cp_gathered_chunk and (prefix_broadcast_pending or had_remote_copy))
        ) and self._remote_store_supported():
            if self._is_layer_owned(layer_id):
                super().set_kv_buffer(layer, loc_info, cache_k, cache_v)
                st.remote_layer_id = layer_id
            else:
                self._store_remote_copy(layer, loc_info, cache_k, cache_v)
            return
        if not self._is_layer_owned(layer_id):
            return
        super().set_kv_buffer(layer, loc_info, cache_k, cache_v)

    def _remote_store_supported(self) -> bool:
        """Whether the remote scratch can be seeded by the CP gather path.

        Must be config-only (identical on every rank) so the get-time
        broadcast decision stays paired across the CP group.
        """
        return not (self.use_combined_kv_buffer or self.use_fia_nz)

    def _store_remote_copy(
        self,
        layer: RadixAttention,
        loc_info: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
    ) -> None:
        """Cache a CP-gathered full-sequence copy into the remote scratch."""
        if self.use_combined_kv_buffer or self.use_fia_nz:
            return
        loc, _, _ = unwrap_write_loc(loc_info)
        if self.dsa_kv_cache_store_c8:
            if cache_v is None:
                cache_k, cache_v = cache_k.split(
                    [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
                )
            packed = self._pack_dsa_quant_kv_cache(cache_k, cache_v)
            scatter_nd_update_(
                self.remote_k_buffer.view(-1, 1, self.kv_cache_dim),
                loc.view(-1, 1),
                packed.view(-1, 1, self.kv_cache_dim),
            )
        else:
            if cache_v is None:
                cache_k, cache_v = cache_k.split(
                    [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
                )
            modelslim_kv_scheme = getattr(layer, "scheme", None)
            if modelslim_kv_scheme is not None:
                cache_k, cache_v, _ = modelslim_kv_scheme.quantize_cache(
                    cache_k, cache_v
                )
            elif cache_k.dtype != self.dtype:
                cache_k = cache_k.to(self.dtype)
                cache_v = cache_v.to(self.dtype)
            if self.store_dtype != self.dtype:
                cache_k = cache_k.view(self.store_dtype)
                cache_v = cache_v.view(self.store_dtype)
            scatter_nd_update_(
                self.remote_k_buffer.view(-1, 1, self.kv_lora_rank),
                loc.view(-1, 1),
                cache_k.view(-1, 1, self.kv_lora_rank),
            )
            # Same guard as the base _set_kv_buffer_npu: layouts that carry
            # the rope inside the main KV record report qk_rope_head_dim == 0
            # and allocate a 0-width v buffer.
            if self.qk_rope_head_dim > 0:
                scatter_nd_update_(
                    self.remote_v_buffer.view(-1, 1, self.qk_rope_head_dim),
                    loc.view(-1, 1),
                    cache_v.view(-1, 1, self.qk_rope_head_dim),
                )
        self._split_state(KIND_KV).remote_layer_id = layer.layer_id

    def set_index_k_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
        cp_gathered_full: bool = False,
        cp_gathered_chunk: bool = False,
    ):
        st: _SplitKindState = self._split_state(KIND_INDEX)
        prefix_broadcast_pending = (
            st.pending_remote_broadcast and st.pending_remote_layer_id == layer_id
        )
        had_remote_copy = st.remote_layer_id == layer_id
        if st.pending_remote_layer_id == layer_id:
            self._finalize_pending_kind(KIND_INDEX, set_remote_layer_id=False)
        # A write invalidates any cached remote copy before the owned-only
        # early return, so the next read re-broadcasts on every rank.
        self._invalidate_kind_cache(KIND_INDEX, layer_id)
        if (
            cp_gathered_full
            or (cp_gathered_chunk and (prefix_broadcast_pending or had_remote_copy))
        ) and self._remote_index_store_supported():
            if self._is_layer_owned(layer_id):
                super().set_index_k_buffer(layer_id, loc, index_k)
                st.remote_layer_id = layer_id
            else:
                self._store_remote_index_copy(layer_id, loc, index_k)
            return
        if not self._is_layer_owned(layer_id):
            return
        super().set_index_k_buffer(layer_id, loc, index_k)

    def _remote_index_store_supported(self) -> bool:
        # The quant indexer keeps a separate fp32 scale row per token that
        # the scratch store below does not handle; quant configs keep the
        # broadcast path. Config-only so the get-time broadcast decision
        # stays paired across the CP group.
        return self.remote_index_k_scale_buffer is None

    def _store_remote_index_copy(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
    ) -> None:
        """Cache a CP-gathered full-sequence index row copy into the remote
        scratch, so the follow-up get_index_k_buffer read hits
        ``remote_index_layer_id`` instead of issuing a synchronous owner
        broadcast."""
        # Mirror the base set_index_k_buffer dtype/quant handling: the remote
        # scratch has the indexer's own store dtype, which is not necessarily
        # the main KV dtype (int8 indexer under a bf16 KV).
        if self.indexer_kv_store_int8:
            assert index_k.dtype == self.index_k_store_dtype, (
                f"index_k.dtype has to be {self.index_k_store_dtype=} "
                f"but it is {index_k.dtype=}"
            )
        elif self.index_k_store_dtype != self.store_dtype:
            index_k = index_k.to(self.index_k_store_dtype)
        else:
            if index_k.dtype != self.dtype:
                index_k = index_k.to(self.dtype)
            if self.store_dtype != self.dtype:
                index_k = index_k.view(self.store_dtype)
        scatter_nd_update_(
            self.remote_index_k_buffer.view(-1, 1, self.index_head_dim),
            loc.view(-1, 1),
            index_k.view(-1, 1, self.index_head_dim),
        )
        self._split_state(KIND_INDEX).remote_layer_id = layer_id

    def set_index_k_scale_buffer(self, layer_id: int, loc, scale):
        self._invalidate_kind_cache(KIND_INDEX, layer_id)
        if not self._is_layer_owned(layer_id):
            return
        super().set_index_k_scale_buffer(layer_id, loc, scale)

    def invalidate_index_layer(self, layer_id: int) -> None:
        self._invalidate_kind_cache(KIND_INDEX, layer_id)

    def invalidate_index_buffer_for_layer(self, layer_id: int) -> None:
        # The kpool write paths (dsa_indexer_kpool / ascend backend) write the
        # GET'd index buffer in place, bypassing set_index_k_buffer's
        # invalidation. For a non-owned layer that buffer is the remote
        # scratch, which can go stale after owner-side radix moves or slot
        # reuse (the cached layer id would skip the next owner-broadcast).
        # Wait out any in-flight prefetch broadcast first (a late completion
        # would otherwise overwrite the fresh post-write scratch), then drop
        # the cached state so the next read re-broadcasts. All ranks execute
        # the same write plans, so the wait/skip stays paired.
        st = self._split_state(KIND_INDEX)
        if st.pending_remote_broadcast:
            self._finalize_pending_kind(
                KIND_INDEX, set_remote_layer_id=False, wait_works=True
            )
        st.remote_layer_id = None

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        if tgt_loc.numel() == 0:
            return
        tgt_flat = tgt_loc.view(-1).long()
        src_flat = src_loc.view(-1).long()
        for offset in range(self.k_buffer.shape[0]):
            self.k_buffer[offset][tgt_flat] = self.k_buffer[offset][src_flat]
            self.v_buffer[offset][tgt_flat] = self.v_buffer[offset][src_flat]
        if self.index_k_buffer is not None:
            # Index rows are pooled: token loc maps to loc // index_kpool
            # (page_size is a multiple of index_kpool, so this matches the
            # write plan's row space). Dedup like the base cpu-copy paths.
            index_tgt_flat = torch.unique_consecutive(tgt_flat // self.index_kpool)
            index_src_flat = torch.unique_consecutive(src_flat // self.index_kpool)
            for slot in range(self.index_k_buffer.shape[0]):
                self.index_k_buffer[slot][index_tgt_flat] = self.index_k_buffer[slot][
                    index_src_flat
                ]
                if self.index_k_scale_buffer is not None:
                    self.index_k_scale_buffer[slot][index_tgt_flat] = (
                        self.index_k_scale_buffer[slot][index_src_flat]
                    )

    def _get_disagg_buffer_entries(self):
        """PD transfer entries."""
        return super()._get_disagg_buffer_entries()

    def get_kv_transfer_layer_span(self, num_entries: int) -> int:
        """Layer count covered by ``num_entries`` contiguous buf entries.

        ``get_contiguous_buf_infos`` reports one entry per layer per buffer
        group (the groups of ``_get_disagg_buffer_entries``: latent k, non-c8
        v, indexer k, index scale), so the owned layer count is the entry
        count divided by the group count — not the raw entry count.
        """
        groups = 1  # latent k (v stays packed into k in c8 mode)
        if not self.dsa_kv_cache_store_c8:
            groups += 1  # v
        if self.index_head_dim is not None:
            groups += 1  # indexer k
            if self.index_k_scale_buffer is not None:
                groups += 1  # index scale
        assert groups > 0 and num_entries % groups == 0, (
            f"layer-split transfer reported {num_entries} entries, "
            f"not a multiple of {groups} buffer groups"
        )
        return num_entries // groups

    def _mla_native_buffers(self):
        from sglang.srt.mem_cache.device_pool_info import MLASplitBuffers

        # The buffers hold only owned layers (dim 0 == owned layers), so the
        # host pool consumes them positionally without slicing: row i holds
        # owned layer i, addressed in the owned-row space.
        return MLASplitBuffers(
            k=self.k_buffer,
            v=self.v_buffer,
            index_k=self.index_k_buffer,
            index_scales=self.index_k_scale_buffer,
            index_layer_indices=(
                tuple(range(self.index_k_buffer.shape[0]))
                if self.index_k_buffer is not None
                else ()
            ),
            k_width=self.kv_cache_dim,
            v_width=self.kr_cache_dim,
            index_width=self.index_head_dim or 0,
        )

    def _mla_buffer_info(self):
        from sglang.srt.mem_cache.device_pool_info import MLABufferInfo

        info = super()._mla_buffer_info()
        owned = self.k_buffer.shape[0]
        return MLABufferInfo(
            buffers=self._mla_native_buffers(),
            native_buffers=self._mla_native_buffers,
            data_ptrs=None,
            layer_indices=tuple(range(owned)),
            device_layer_num=owned,
            page_size=info.page_size,
            kv_lora_rank=info.kv_lora_rank,
            qk_rope_head_dim=info.qk_rope_head_dim,
            kv_cache_dim=info.kv_cache_dim,
            dtype=info.dtype,
            device=info.device,
            packed_fp8=info.packed_fp8,
        )

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        torch.npu.synchronize()
        buf_of_layers = [
            self._get_cpu_offload_layer_buffers(i)
            if self._is_local_layer_owned(i)
            else []
            for i in range(self.layer_num)
        ]
        uses_global_slots_per_layer = []
        for buffers in buf_of_layers:
            # MLA K/V is rank-local under DCP; replicated indexer buffers keep
            # allocator-global slot identities (same convention as the base pool).
            uses_global_slots_per_layer.append(
                [self.is_draft_worker, self.is_draft_worker]
                + [True] * (len(buffers) - 2)
                if buffers
                else []
            )

        kv_cache_cpu = self._chunk_copy_npu_to_cpu(
            buf_of_layers, indices, uses_global_slots_per_layer
        )
        torch.npu.synchronize()
        return kv_cache_cpu

    def load_cpu_copy(
        self, kv_cache_cpu, indices, mamba_indices=None, req_pool_index=None
    ):
        torch.npu.synchronize()
        chunk_size = self.cpu_offloading_chunk_size
        for local_layer_id in range(self.layer_num):
            if not self._is_local_layer_owned(local_layer_id):
                continue
            buffers = self._get_cpu_offload_layer_buffers(local_layer_id)
            for i in range(0, len(indices), chunk_size):
                chunk_indices = indices[i : i + chunk_size]
                chunk = kv_cache_cpu[local_layer_id][i // chunk_size]
                cpu_index = 0
                for buffer, uses_global_slots in zip(
                    buffers,
                    [self.is_draft_worker, self.is_draft_worker]
                    + [True] * (len(buffers) - 2),
                    strict=True,
                ):
                    cpu = chunk[cpu_index]
                    cpu_index += 1
                    target_indices = self._copy_indices_for_buffer(
                        chunk_indices, uses_global_slots
                    )
                    assert cpu.shape[0] == len(target_indices)
                    buffer[target_indices] = cpu.to(buffer.device, non_blocking=True)
        torch.npu.synchronize()


class LayerSplitNPUDSATokenToKVPool(LayerSplitNPUMLATokenToKVPool, NPUDSATokenToKVPool):
    """Hybrid DSA constructor/layout with the NPU layer-split storage contract.

    The DSA constructor translates skipped indexer layers before the common
    NPU MLA constructor calls the split buffer allocator.
    """
