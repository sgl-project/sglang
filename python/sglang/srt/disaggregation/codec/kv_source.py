"""Native KV-pool source for the codec export worker.

Replaces the synthetic resolver with sglang's own page mapping: given a
request and a frame descriptor (layer, component, absolute token range), it
returns a paged source the colleague's conversion kernels read directly
(``bf16_convert.convert_mla_layer`` / ``convert_index_k_layer``).

- c_KV / idx_k: the layer buffer of the serving ``token_to_kv_pool`` plus the
  page ids covering the frame's token range (``req_to_token_pool.req_to_token``
  mapped through the P page size).
- state components (idx_tail / kda_conv / kda_state): deferred to the state
  pool adapter - the mamba state indices are produced by
  ``state_indices_for_request`` but their buffer layout is left to a later
  step.

No separate page-mapping abstraction is built: this module calls the native
helpers from ``disaggregation/checksum.py`` and the pool's own buffers.
"""

from __future__ import annotations


import torch

from sglang.srt.disaggregation.codec.resolver import (
    StateSliceSource,
    TailSliceSource,
    _PagedSource,
)
from sglang.srt.disaggregation.codec.spi import ComponentId


class StateResolutionDeferred(NotImplementedError):
    """State components are not yet wired to the native pool."""


class NativeKVSource:
    """Resolve (req, descriptor) -> _PagedSource from the serving KV pool.

    ``pool`` is the scheduler's ``token_to_kv_pool`` (or the full-attention
    child of a hybrid pool); ``req_to_token`` is the
    ``req_to_token_pool.req_to_token`` table; ``page_size`` is the serving
    pool's native page in tokens (runtime; 64 * index_kpool for DSA).
    """

    def __init__(
        self,
        pool,
        req_to_token,
        page_size: int,
        *,
        mamba_index_map=None,
        mamba_translate=None,
        src_tp: int = 1,
        dst_tp: int = 1,
    ):
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool

        self._req_to_token = req_to_token
        self._page_size = page_size
        self._mamba_index_map = mamba_index_map
        # Unified memory pools store virtual slots in the mapping table; the
        # native send translates them before touching the state tensors.
        self._mamba_translate = mamba_translate
        self._src_tp = int(src_tp)
        self._dst_tp = int(dst_tp)
        self._state_meta_cache = None
        # Buffers are read through the scheduler's pool handle (its native
        # accessors map global layer ids); the child carries index_kpool.
        self._source_pool = pool
        if isinstance(pool, HybridLinearKVPool):
            self._pool = pool.full_kv_pool
        else:
            self._pool = pool
        self._index_kpool = getattr(self._pool, "index_kpool", 1)

    def page_ids_for(self, req_pool_idx: int, position_start: int,
                     position_end: int) -> torch.Tensor:
        """Page ids covering the frame's token range, in token order.

        Same selection the native sender uses (``kv_to_page_indices``: one
        page head per page of the range), so P and D pair up page by page;
        the planner has already rejected a non-page-aligned start. Never
        sort/unique here - physical pages may be non-monotonic ([7, 2]).
        """
        slots = self._req_to_token[
            req_pool_idx, position_start:position_end:self._page_size
        ]
        return torch.div(slots, self._page_size, rounding_mode="floor").to(torch.int64)

    def resolve(
        self, req_pool_idx: int, descriptor, payload_bytes: int, *, seq_len: int = 0
    ):
        component = descriptor.component
        if component in (ComponentId.MLA_KV, ComponentId.IDX_K,
                         ComponentId.PLAIN_K, ComponentId.PLAIN_V):
            layer_id = descriptor.layer_id
            buffer = self._layer_buffer(component, layer_id)
            page_ids = self.page_ids_for(
                req_pool_idx, descriptor.position_start, descriptor.position_end
            )
            return _PagedSource(
                buffer=buffer,
                page_ids=page_ids.tolist(),
                page_size=self._page_size_for(component),
                page_item_len=self._page_item_len(component),
                payload_bytes=payload_bytes,
            )
        if component == ComponentId.IDX_TAIL:
            return self._resolve_idx_tail(
                req_pool_idx, descriptor, payload_bytes, seq_len=seq_len)
        if component in (ComponentId.KDA_CONV, ComponentId.KDA_RECURRENT):
            return self._resolve_state(req_pool_idx, descriptor, payload_bytes)
        raise StateResolutionDeferred(
            f"component {component!r} has no codec source adapter"
        )

    # ---- DSA indexer tail ---------------------------------------------------
    def _resolve_idx_tail(
        self, req_pool_idx: int, descriptor, payload_bytes: int, *, seq_len: int = 0
    ):
        pool = self._source_pool
        getter = getattr(pool, "get_compress_tail_buffers", None)
        if getter is None:
            raise StateResolutionDeferred(
                "idx_tail needs a DSA pool with kpool compress"
            )
        tail_k, tail_score = getter(descriptor.layer_id)
        if tail_k is None or tail_score is None:
            raise StateResolutionDeferred(
                "idx_tail needs kpool compress, which is disabled"
            )
        tokens = int(self._index_kpool)
        if tail_k.dim() != 3 or tail_k.shape != tail_score.shape:
            raise RuntimeError(
                f"idx_tail banks must be [req, slot, dim] and equal, got "
                f"{tuple(tail_k.shape)} / {tuple(tail_score.shape)}"
            )
        width = int(tail_k.shape[1])
        head_dim = int(tail_k.shape[2])
        if tokens <= 0 or width < tokens or head_dim <= 0:
            raise RuntimeError(
                f"idx_tail geometry invalid: tokens={tokens} width={width} "
                f"head_dim={head_dim}"
            )
        # The D side copies the wire payload byte-for-byte into its ring:
        # payload row i must land in slot i, and each slot holds the token
        # most recently written there. Never rotate to oldest-first time
        # order -- slot 0 is not necessarily the oldest token.
        if width != tokens:
            raise StateResolutionDeferred(
                f"idx_tail ring width {width} != index_kpool {tokens}: the "
                "extra slots (spec decode) would need a payload covering the "
                "full ring; not supported yet"
            )
        end = int(seq_len) if seq_len > 0 else int(descriptor.position_end)
        if end <= 0:
            raise ValueError("idx_tail needs the request's prefill length")
        # Native valid-range rule: only seq_len % index_kpool rows are still
        # uncompressed; everything else in the ring is stale.
        from sglang.srt.disaggregation.utils import get_dsa_tail_state_indices

        indices = get_dsa_tail_state_indices(self._source_pool, req_pool_idx, end)
        valid_slots = set()
        if indices:
            _req, start_phys, first_n, second_start, second_n, tail_size = indices
            if int(tail_size) != width:
                raise RuntimeError(
                    f"idx_tail ring width mismatch: pool={tail_size} "
                    f"tensor={width}")
            valid_slots = {
                (int(start_phys) + i) % width for i in range(int(first_n))
            }
            valid_slots |= {
                (int(second_start) + i) % width for i in range(int(second_n))
            }
        slots = list(range(tokens))
        item_bytes = tokens * head_dim * int(tail_k.element_size())
        if 2 * item_bytes != int(payload_bytes):
            raise ValueError(
                f"idx_tail payload {payload_bytes}B != 2 banks x {tokens} "
                f"tokens x {head_dim} dims x {tail_k.element_size()}B"
            )
        return TailSliceSource(
            tensors=(tail_k, tail_score),
            req_pool_idx=req_pool_idx,
            slots=slots,
            payload_bytes=int(payload_bytes),
            valid_slots=valid_slots,
        )

    # ---- mamba state (TP-resliced) -----------------------------------------
    def _state_meta(self):
        """(component, layer) -> (tensor, slice dim, outer count, conv groups).

        The getters are aligned element-wise by the pool; the block arithmetic
        stays in the colleague's compute_mamba_state_slice_byte_blocks.
        """
        if self._state_meta_cache is not None:
            return self._state_meta_cache
        pool = self._source_pool
        get_infos = getattr(pool, "get_state_entry_infos", None)
        if get_infos is None:
            raise StateResolutionDeferred(
                "state components need a hybrid linear-attention pool"
            )
        infos = list(get_infos())
        dims = list(pool.get_state_dim_per_tensor())
        outers = list(pool.get_state_slice_outer_counts())
        groups = list(pool.get_state_conv_shard_groups())
        if not (len(infos) == len(dims) == len(outers) == len(groups)):
            raise RuntimeError(
                "mamba state metadata lengths disagree: "
                f"entries={len(infos)} dims={len(dims)} "
                f"outer={len(outers)} groups={len(groups)}"
            )
        meta = {}
        for (field, tensor, _slice_axis, layer_id), dim, outer, group in zip(
            infos, dims, outers, groups
        ):
            component = {
                "conv": ComponentId.KDA_CONV,
                "temporal": ComponentId.KDA_RECURRENT,
            }.get(field)
            if component is None:
                continue
            key = (component, int(layer_id))
            if key in meta:
                raise RuntimeError(f"duplicate mamba state entry {key}")
            meta[key] = (tensor, int(dim), int(outer), group)
        self._state_meta_cache = meta
        return meta

    def _resolve_state(self, req_pool_idx, descriptor, payload_bytes: int):
        from sglang.srt.disaggregation.utils import (
            compute_mamba_state_slice_byte_blocks,
        )

        meta = self._state_meta()
        key = (descriptor.component, int(descriptor.layer_id))
        entry = meta.get(key)
        if entry is None:
            raise StateResolutionDeferred(
                f"component {descriptor.component!r} layer "
                f"{descriptor.layer_id} has no mamba state entry"
            )
        if self._mamba_index_map is None:
            raise RuntimeError(
                "state components need req_index_to_mamba_index_mapping"
            )
        virtual = self._mamba_index_map[req_pool_idx]
        if self._mamba_translate is not None:
            virtual = self._mamba_translate(virtual)
        slot = int(virtual.reshape(-1)[0])
        tensor, src_dim, outer_count, conv_groups = entry
        src_item_len = int(tensor[0].nbytes)
        dst_item_len = int(payload_bytes)
        if src_dim == 0:
            dst_dim = 0
            if src_item_len != dst_item_len:
                raise ValueError(
                    f"replicated state item {src_item_len}B != payload "
                    f"{dst_item_len}B"
                )
        else:
            if (src_dim * self._src_tp) % self._dst_tp:
                raise ValueError(
                    f"state dim {src_dim} x src_tp {self._src_tp} is not "
                    f"divisible by dst_tp {self._dst_tp}"
                )
            if src_item_len * self._src_tp != dst_item_len * self._dst_tp:
                raise ValueError(
                    f"state source/destination byte width disagrees: "
                    f"src_item={src_item_len} x src_tp={self._src_tp} != "
                    f"dst_item={dst_item_len} x dst_tp={self._dst_tp}; "
                    f"check --mamba-ssm-dtype against the contract dtype "
                    f"(component={descriptor.component!r})"
                )
            dst_dim = src_dim * self._src_tp // self._dst_tp
        blocks = compute_mamba_state_slice_byte_blocks(
            src_item_len=src_item_len,
            dst_item_len=dst_item_len,
            src_dim=src_dim,
            dst_dim=dst_dim,
            outer_count=outer_count,
            src_attn_tp_size=self._src_tp,
            dst_attn_tp_size=self._dst_tp,
            dst_tp_rank_in_group=int(descriptor.dst_rank) % self._dst_tp,
            local_tp_rank_in_group=int(descriptor.src_rank),
            conv_shard_groups=conv_groups,
        )
        sent = 0
        for src_off, dst_off, nbytes in blocks:
            if src_off < 0 or dst_off < 0 or nbytes < 0:
                raise ValueError(f"bad state block {(src_off, dst_off, nbytes)}")
            if src_off + nbytes > src_item_len:
                raise ValueError(
                    f"state source block {src_off}+{nbytes} exceeds item "
                    f"{src_item_len}"
                )
            if dst_off + nbytes > dst_item_len:
                raise ValueError(
                    f"state dest block {dst_off}+{nbytes} exceeds payload "
                    f"{dst_item_len}"
                )
            sent += nbytes
        if sent != dst_item_len:
            raise ValueError(
                f"state blocks cover {sent}B of payload {dst_item_len}B "
                f"(component={descriptor.component!r} "
                f"layer={descriptor.layer_id} src_item={src_item_len} "
                f"src_dim={src_dim} dst_dim={dst_dim} outer={outer_count} "
                f"src_tp={self._src_tp} dst_tp={self._dst_tp} "
                f"src_rank={descriptor.src_rank} "
                f"dst_rank={descriptor.dst_rank} blocks={blocks[:4]})"
            )
        return StateSliceSource(
            tensor=tensor,
            slot=slot,
            blocks=blocks,
            payload_bytes=dst_item_len,
        )

    # ---- pool access --------------------------------------------------------
    def _layer_buffer(self, component: ComponentId, layer_id: int) -> torch.Tensor:
        # Descriptors carry global model layer ids; the native accessors map
        # them through the hybrid pool and wait for layer-wise KV transfer.
        if component == ComponentId.MLA_KV:
            return self._source_pool.get_key_buffer(layer_id)
        if component == ComponentId.IDX_K:
            return self._source_pool.get_index_k_with_scale_buffer(layer_id)
        if component == ComponentId.PLAIN_K:
            return self._source_pool.get_key_buffer(layer_id)
        if component == ComponentId.PLAIN_V:
            return self._source_pool.get_value_buffer(layer_id)
        raise KeyError(component)

    def _page_size_for(self, component: ComponentId) -> int:
        if component == ComponentId.IDX_K:
            # compressed indexer: several tokens share one index slot
            return max(1, self._page_size // self._index_kpool)
        return self._page_size

    def _page_item_len(self, component: ComponentId) -> int:
        if component == ComponentId.MLA_KV:
            return self._page_size * 528       # 512 fp8 + 16B scales per token
        if component == ComponentId.IDX_K:
            return self._page_size_for(component) * (128 + 4)  # 128 fp8 + 4B scale
        if component in (ComponentId.PLAIN_K, ComponentId.PLAIN_V):
            # Qwen3 bf16: 8 kv-heads x 128 head-dim x 2B per token.
            return self._page_size * 2048
        raise KeyError(component)
