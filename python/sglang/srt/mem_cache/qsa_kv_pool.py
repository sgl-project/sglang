"""KV pool carrying the QSA sparse-attention indexer caches.

``QSATokenToKVPool`` (compressed, Qwen4-Exp) adds the per-request pending
index-key/RoPE ring and the paged compressed-K cache on top of the hybrid
full/linear KV pool.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar, List, Optional

import msgspec
import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.layers.attention.qsa.config import QSAProfile
from sglang.srt.mem_cache.device_pool_info import (
    DevicePoolInfo,
    IndexKeyBufferInfo,
    IndexKeyLayout,
)
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.kv.build import bind_unit_part
from sglang.srt.mem_cache.kv.decl import (
    FullLayerParts,
    TensorPartDecl,
)
from sglang.srt.mem_cache.kv.layout.composite import PER_PAGE, UnitPart
from sglang.srt.mem_cache.kv.layout.parts import TensorEntryLayout
from sglang.srt.mem_cache.kv.plan import KVStoragePlan
from sglang.srt.mem_cache.kv.routed_cache import RoutedKVCache
from sglang.srt.mem_cache.layout.fused_draft import FusedDraftPlacement
from sglang.srt.mem_cache.memory_pool import GB, HybridLinearKVPool, MambaPool
from sglang.srt.mem_cache.page_interleave_pool import PageInterleaveKVPoolMixin
from sglang.srt.utils import is_npu

logger = logging.getLogger(__name__)
_is_npu = is_npu()

# State layer IDs are serialized as uint32 by the disaggregation protocols.
# Reserve the value below PLE's request-wide sentinel for QSA's request-wide
# RoPE ring, which is shared by all full-attention layers.
QSA_ROPE_STATE_LAYER_ID = (1 << 32) - 2


def _index_k_bytes(*, kv_heads: int, head_dim: int, dtype: torch.dtype) -> int:
    return kv_heads * head_dim * dtype.itemsize


# ``--qsa-indexer-dtype`` choices. The pending key ring stays bf16 regardless.
QSA_INDEXER_DTYPE_CHOICES = ("auto", "bfloat16", "fp8_e4m3")


def resolve_qsa_indexer_dtype(name: str) -> torch.dtype:
    """Storage dtype of the compressed QSA indexer cache for a CLI value."""
    if name in ("auto", "bfloat16"):
        return torch.bfloat16
    if name == "fp8_e4m3":
        return torch.float8_e4m3fn
    raise ValueError(
        f"Unsupported --qsa-indexer-dtype {name!r}; expected one of "
        f"{QSA_INDEXER_DTYPE_CHOICES}"
    )


def qsa_pending_ring_size(compress_ratio: int, max_rows_per_request: int = 1) -> int:
    span = int(compress_ratio) + max(int(max_rows_per_request), 1) - 1
    return 1 << (span - 1).bit_length()


@dataclass(frozen=True, kw_only=True)
class _CompressedKeyPart(UnitPart):
    placement: ClassVar[str] = PER_PAGE
    head_num: int
    head_dim: int
    compress_ratio: int
    dtype: torch.dtype

    @property
    def page_addressable(self):
        return True

    def _rows(self, page_size):
        if page_size % self.compress_ratio:
            raise ValueError("QSA page size must be a multiple of compress_ratio")
        return page_size // self.compress_ratio

    def _decl(self, page_size):
        return TensorPartDecl(
            name=self.name,
            shape=(self._rows(page_size), self.head_num, self.head_dim),
            dtype=self.dtype,
            layer_ids=tuple(range(self.layer_num)),
        )

    def nbytes(self, page_size):
        return TensorEntryLayout(
            (self._decl(page_size),),
            row_alignments={self.name: self.alignment()},
        ).entry_bytes

    def alignment(self):
        return max(self.dtype.itemsize, 16)

    def views(self, raw, *, offset, spec, pages):
        return list(
            TensorEntryLayout(
                (self._decl(spec.page_size),),
                row_alignments={self.name: self.alignment()},
            )
            .views(raw, pages, entry_bytes=spec.page_bytes(), offset_bytes=offset)[
                self.name
            ]
            .unbind(0)
        )


class QSACompressedKeyGeometry(msgspec.Struct, frozen=True, kw_only=True):
    """Compressed rows kept with full KV; opts into whole-page relocation."""

    head_num: int
    head_dim: int
    compress_ratio: int
    dtype: torch.dtype = torch.bfloat16
    part_name: str = "qsa_compressed_k"

    def __post_init__(self):
        if min(self.head_num, self.head_dim, self.compress_ratio) <= 0:
            raise ValueError("QSA key dimensions and compress_ratio must be positive")

    def requires_unit_layout(self):
        return True

    def unit_part(self, *, name, layer_num):
        return _CompressedKeyPart(
            name=name,
            layer_num=layer_num,
            head_num=self.head_num,
            head_dim=self.head_dim,
            compress_ratio=self.compress_ratio,
            dtype=self.dtype,
        )

    def unit_view(self, *, arena, spec, part, page_size):
        return tuple(spec.part_views(arena, part.name))


class _QSAIndexPoolMixin:
    """Indexer buffer access common to static and unified QSA storage."""

    # Pending-ring dtype: the raw keys are averaged from here, so it stays bf16.
    index_state_dtype = torch.bfloat16

    def get_qsa_key_state_buffer(self, layer_id: int) -> torch.Tensor:
        return self.qsa_key_state_buffer_pool[
            self._transfer_full_attention_id(layer_id)
        ]

    def set_qsa_key_state_buffer(
        self, layer_id: int, loc: torch.Tensor, token_k: torch.Tensor
    ) -> None:
        buffer = self.get_qsa_key_state_buffer(layer_id)
        buffer[self._slot_index(buffer, loc, grouped_ndim=4)] = token_k.to(buffer.dtype)

    @staticmethod
    def _slot_index(buffer: torch.Tensor, loc: torch.Tensor, grouped_ndim: int):
        loc = loc.long()
        size = buffer.shape[1]
        return (loc // size, loc % size) if buffer.ndim == grouped_ndim else loc

    def set_qsa_rope_position_buffer(
        self, loc: torch.Tensor, positions: torch.Tensor
    ) -> None:
        positions = positions.long()
        if positions.ndim == 1:
            positions = positions.unsqueeze(0).expand(3, -1)
        if positions.ndim != 2 or positions.shape[0] != 3:
            raise ValueError(
                f"QSA RoPE positions must be [tokens] or [3, tokens], got {positions.shape}"
            )
        positions_t = positions.transpose(0, 1)
        if _is_npu:
            # On 950DT, IndexPut can crash on non-contiguous positions
            # when the last prefill chunk contains only one token.
            positions_t = positions_t.contiguous()
        buffer = self.qsa_rope_position_buffer
        buffer[self._slot_index(buffer, loc, grouped_ndim=3)] = positions_t

    def get_qsa_rope_position_buffer(self, loc: torch.Tensor) -> torch.Tensor:
        buffer = self.qsa_rope_position_buffer
        return buffer[self._slot_index(buffer, loc, grouped_ndim=3)]

    def get_qsa_compressed_k_buffer(self, layer_id: int) -> torch.Tensor:
        # The indexer reads compressed keys before attention reads the full KV.
        self._wait_for_layer(layer_id)
        return self.qsa_compressed_k_buffer_pool[
            self._transfer_full_attention_id(layer_id)
        ]

    def set_qsa_compressed_k_buffer(
        self, layer_id: int, loc: torch.Tensor, compressed_k: torch.Tensor
    ) -> None:
        buffer = self.get_qsa_compressed_k_buffer(layer_id)
        indices = self._slot_index(buffer, loc, grouped_ndim=4)
        # Byte stores also support FP8, whose index_put is not implemented.
        buffer.view(torch.uint8)[indices] = compressed_k.to(buffer.dtype).view(
            torch.uint8
        )


class QSATokenToKVPool(_QSAIndexPoolMixin, HybridLinearKVPool):
    """Hybrid KV pool with the minimal BF16 state required by simple QSA."""

    def get_device_pool_infos(self) -> tuple[DevicePoolInfo, ...]:
        # Full KV is supplied by full_kv_pool; pending request rings stay resident.
        return (
            DevicePoolInfo(
                pool_name=PoolName.INDEXER,
                indices_from_pool=PoolName.KV,
                layer_ids=tuple(self.full_attention_layer_id_mapping),
                buffer_info=IndexKeyBufferInfo(
                    page_size=self.page_size,
                    compress_ratio=self.qsa_compress_ratio,
                    key_layout=IndexKeyLayout.KEY_ROWS,
                    buffers=tuple(self.qsa_compressed_k_buffer_pool),
                ),
            ),
        )

    # Full-KV pages are a multiple of the compress ratio, so no group straddles pages;
    # ``compressed_slot = full_slot // ratio`` needs no ownership bookkeeping;
    # lifecycle rides the full-KV allocator and radix tree.
    # Full slot 0 is the reserved padding slot; compressed slot 0 is the inert dump.

    @classmethod
    def qsa_bytes_per_token(
        cls,
        *,
        kv_heads: int,
        head_dim: int,
        compress_ratio: int,
        num_layers: int,
        compressed_dtype: torch.dtype = torch.bfloat16,
    ) -> int:
        """Per-token QSA index-cache cost: compressed keys only;
        the per-request pending ring is budgeted with the other per-request buffers."""
        index_k_bytes = _index_k_bytes(
            kv_heads=kv_heads, head_dim=head_dim, dtype=compressed_dtype
        )
        return index_k_bytes // compress_ratio * num_layers

    def __init__(
        self,
        *,
        size: int,
        dtype: torch.dtype,
        page_size: int,
        head_num: int,
        head_dim: int,
        full_attention_layer_ids: List[int],
        device: str,
        mamba_pool: MambaPool,
        qsa_index_kv_heads: int,
        qsa_index_head_dim: int,
        qsa_compress_ratio: int,
        qsa_token_topk: int,
        num_request_slots: int,
        enable_memory_saver: bool = False,
        enable_kv_cache_copy: bool = False,
        start_layer: Optional[int] = None,
        full_kv_pool_class: Optional[type] = None,
        quant_method=None,
        post_capture_active: bool = False,
        qsa_indexer_dtype: torch.dtype = torch.bfloat16,
        qsa_max_rows_per_request: int = 1,
    ):
        if page_size <= 1 or page_size % qsa_compress_ratio != 0:
            raise ValueError(
                "compressed QSA requires a paged full-KV cache with the page "
                "a multiple of the compress ratio (compressed slots are "
                f"full_slot // ratio): page_size={page_size}, "
                f"ratio={qsa_compress_ratio}. This needs the mamba "
                "extra-buffer strategy or "
                "--disable-radix-cache (see the Qwen4-Exp arg overrides)."
            )
        # super().__init__ computes mem_usage via the overridden get_kv_size_bytes,
        # so the QSA buffers get placeholders first; mem_usage is recomputed last.
        self.qsa_key_state_buffer_pool = []
        self.qsa_compressed_k_buffer_pool = []
        self.qsa_rope_position_buffer = torch.empty(0)
        super().__init__(
            size=size,
            dtype=dtype,
            page_size=page_size,
            head_num=head_num,
            head_dim=head_dim,
            full_attention_layer_ids=full_attention_layer_ids,
            device=device,
            mamba_pool=mamba_pool,
            enable_memory_saver=enable_memory_saver,
            enable_kv_cache_copy=enable_kv_cache_copy,
            use_mla=False,
            start_layer=start_layer,
            full_kv_pool_class=full_kv_pool_class,
            quant_method=quant_method,
            post_capture_active=post_capture_active,
        )
        if (
            min(
                qsa_index_kv_heads,
                qsa_index_head_dim,
                qsa_compress_ratio,
                qsa_token_topk,
            )
            <= 0
        ):
            raise ValueError("QSA cache configuration values must be positive")
        if qsa_token_topk % qsa_compress_ratio != 0:
            raise ValueError("qsa_token_topk must be divisible by qsa_compress_ratio")
        self.qsa_compress_ratio = int(qsa_compress_ratio)
        self.qsa_index_head_dim = int(qsa_index_head_dim)
        self.qsa_index_kv_heads = int(qsa_index_kv_heads)
        self.qsa_token_topk = int(qsa_token_topk)
        self.qsa_block_topk = self.qsa_token_topk // self.qsa_compress_ratio
        if qsa_indexer_dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise ValueError(
                "QSA compressed indexer cache dtype must be bfloat16 or "
                f"float8_e4m3fn, got {qsa_indexer_dtype}"
            )
        # Storage dtype of the compressed keys and the index Q (the GEMM operands).
        self.qsa_compressed_dtype = qsa_indexer_dtype
        logger.info(
            "QSA compressed indexer cache dtype: %s (pending ring %s)",
            self.qsa_compressed_dtype,
            self.index_state_dtype,
        )
        # KV sharding stripes the full K/V, but every rank compresses the whole
        # chunk, so compressed keys stay replicated over the widened slot space.
        shard_size = (
            self.full_kv_pool.shard_size
            if isinstance(self.full_kv_pool, PageInterleaveKVPoolMixin)
            else 1
        )
        state_size = (size + page_size) * shard_size
        # Compressed slots mirror the full-KV slot space 1:ratio; the "page"
        # seen by the scoring kernels is one full-KV page's worth of groups.
        self.qsa_compressed_page_size = page_size // self.qsa_compress_ratio
        self.qsa_compressed_capacity = -(state_size // -self.qsa_compress_ratio)
        # Pre-compression index-K state is a per-request ring, not a per-token cache:
        # only the members of groups still to be compressed must survive a
        # forward, addressed as ``req_pool_idx * ring + position % ring``
        # (qsa_pending_ring_size). Request slot 0 is never allocated, so rows
        # [0, ring) are the inert dump.
        if num_request_slots <= 0:
            raise ValueError(
                f"QSA pending ring needs request slots, got {num_request_slots}"
            )
        self.qsa_num_request_slots = int(num_request_slots)
        self.qsa_ring_size = qsa_pending_ring_size(
            self.qsa_compress_ratio, qsa_max_rows_per_request
        )
        ring_slots = self.qsa_num_request_slots * self.qsa_ring_size
        # These buffers participate in Mooncake PD transfer just like the base
        # KV and Mamba pools.  Keep their allocation in the same memory-saver
        # and Mooncake custom-pool regions; otherwise MNNVL cannot resolve the
        # ordinary CUDA allocation when the first QSA state page is sent.
        allocation_pool = self.full_kv_pool
        with (
            allocation_pool.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE),
            (
                torch.cuda.use_mem_pool(allocation_pool.custom_mem_pool)
                if allocation_pool.enable_custom_mem_pool
                else nullcontext()
            ),
        ):
            self.qsa_key_state_buffer_pool = [
                torch.zeros(
                    (
                        ring_slots,
                        self.qsa_index_kv_heads,
                        self.qsa_index_head_dim,
                    ),
                    dtype=self.index_state_dtype,
                    device=device,
                )
                for _ in full_attention_layer_ids
            ]
            # RoPE coordinates are layer-independent. Keep the exact Qwen4-Exp
            # MRoPE position of every incomplete key so compression can rotate
            # the pooled key with the group's real starting coordinate.
            self.qsa_rope_position_buffer = torch.zeros(
                (ring_slots, 3), dtype=torch.int64, device=device
            )
            # One contiguous allocation behind per-layer views: every layer's
            # compressed pages are addressable from a single base pointer.
            self.qsa_compressed_flat = torch.zeros(
                (
                    len(full_attention_layer_ids),
                    self.qsa_compressed_capacity
                    * self.qsa_index_kv_heads
                    * self.qsa_index_head_dim,
                ),
                dtype=self.qsa_compressed_dtype,
                device=device,
            )
        self.qsa_compressed_k_buffer_pool = [
            self.qsa_compressed_flat[layer_offset].view(
                self.qsa_compressed_capacity,
                self.qsa_index_kv_heads,
                self.qsa_index_head_dim,
            )
            for layer_offset in range(len(full_attention_layer_ids))
        ]
        k_size, v_size = self.get_kv_size_bytes()
        self.mem_usage = (k_size + v_size) / GB

    @staticmethod
    def _get_paged_state_buf_infos(tensors, page_size: int):
        return (
            [tensor.data_ptr() for tensor in tensors],
            [tensor.nbytes for tensor in tensors],
            [tensor[0].nbytes * page_size for tensor in tensors],
        )

    def get_qsa_pending_state_buf_infos(self):
        """Per-request pending key-state and RoPE ring transfer buffers."""
        # A PP stage without a local QSA layer never writes the shared RoPE
        # ring.  Do not register it as a transfer source: otherwise that stage
        # can race with a QSA-owning stage and overwrite valid positions with
        # its zero-initialized or stale contents.
        if not self.full_attention_layer_id_mapping:
            return [], [], []
        tensors = [*self.qsa_key_state_buffer_pool, self.qsa_rope_position_buffer]
        return self._get_paged_state_buf_infos(
            tensors,
            self.qsa_ring_size,
        )

    def get_qsa_pending_state_layer_ids(self):
        """Global layer metadata for the compact QSA pending-state list."""
        if not self.full_attention_layer_id_mapping:
            return []
        return [
            *self.full_attention_layer_id_mapping.keys(),
            QSA_ROPE_STATE_LAYER_ID,
        ]

    def get_qsa_compressed_state_layer_ids(self):
        """Global layer metadata for the compact compressed-K list."""
        return list(self.full_attention_layer_id_mapping.keys())

    def get_qsa_compressed_state_buf_infos(self):
        """Per-full-page compressed-K transfer buffers.

        One full KV page maps to one compressed page because the full page size
        is an integer multiple of the compression ratio.
        """
        return self._get_paged_state_buf_infos(
            self.qsa_compressed_k_buffer_pool,
            self.qsa_compressed_page_size,
        )

    def get_kv_size_bytes(self):
        k_size, v_size = super().get_kv_size_bytes()
        qsa_k_size = (
            sum(
                tensor.numel() * tensor.element_size()
                for tensor in self.qsa_key_state_buffer_pool
            )
            + sum(
                tensor.numel() * tensor.element_size()
                for tensor in self.qsa_compressed_k_buffer_pool
            )
            + self.qsa_rope_position_buffer.numel() * 8
        )
        return k_size + qsa_k_size, v_size


class QSAUnifiedKVCache(_QSAIndexPoolMixin, RoutedKVCache):
    """Unified KV cache exposing QSA compressed-key and pending-ring buffers."""

    @staticmethod
    def storage_parts(
        layer_ids: Sequence[int],
        profile: QSAProfile,
        compressed_dtype: torch.dtype,
        *,
        page_size: int,
        fused_draft: FusedDraftPlacement | None = None,
        draft_profile: QSAProfile | None = None,
        max_verify_tokens: int | None = None,
    ) -> tuple[tuple[FullLayerParts, ...], tuple[TensorPartDecl, ...]]:
        """Declare target/draft page parts and request rings before planning storage."""
        layers = tuple(layer_ids)
        if not layers:
            raise ValueError("QSA storage needs at least one attention layer")
        specs = [("qsa", profile, layers, layers)]
        if fused_draft is not None and draft_profile is None:
            raise ValueError(
                "QSA unified memory requires the fused draft model to use QSA attention"
            )
        if draft_profile is not None:
            if fused_draft is None:
                raise ValueError("QSA draft storage requires a fused draft placement")
            for runner in range(len(fused_draft.runners)):
                lanes = fused_draft.lanes_for(runner, "full")
                if len(lanes) != 1:
                    raise ValueError(
                        "QSA composite pages require one fused draft FULL lane"
                    )
                # One draft payload per page, anchored to one host layer rather
                # than repeated over every target layer. Pending rings keep the
                # draft's own layer IDs.
                specs.append(
                    (
                        f"qsa_draft_{runner}",
                        draft_profile,
                        tuple(range(len(lanes))),
                        layers[:1],
                    )
                )
        max_rows = max(int(max_verify_tokens or 1), 2 if fused_draft is not None else 1)
        page_parts = []
        requests = []
        for prefix, part_profile, part_layers, anchor_layers in specs:
            ratio = part_profile.compress_ratio
            if page_size < ratio or page_size % ratio:
                raise ValueError(
                    f"QSA page size {page_size} must be a multiple of ratio {ratio}"
                )
            page_parts.append(
                FullLayerParts(
                    layer_ids=anchor_layers,
                    geometry=QSACompressedKeyGeometry(
                        head_num=part_profile.kv_heads,
                        head_dim=part_profile.head_dim,
                        compress_ratio=ratio,
                        dtype=compressed_dtype,
                        part_name=f"{prefix}_compressed_k",
                    ),
                )
            )
            # Each request unit owns the complete ring; its outer stride also includes
            # any other request parts (for example the linear layers' ReplaySSM ring).
            pending_size = qsa_pending_ring_size(ratio, max_rows)
            requests.extend(
                (
                    TensorPartDecl(
                        name=f"{prefix}_pending_k",
                        shape=(
                            pending_size,
                            part_profile.kv_heads,
                            part_profile.head_dim,
                        ),
                        dtype=_QSAIndexPoolMixin.index_state_dtype,
                        layer_ids=part_layers,
                        alignment=16,
                    ),
                    TensorPartDecl(
                        name=f"{prefix}_pending_rope",
                        shape=(pending_size, 3),
                        dtype=torch.int64,
                    ),
                )
            )
        return tuple(page_parts), tuple(requests)

    def __init__(
        self,
        *,
        plan: KVStoragePlan,
        profile: QSAProfile,
        request_parts: Mapping[str, torch.Tensor],
        draft_runner: int | None = None,
        **kwargs,
    ):
        if tuple(name for name, _, _ in kwargs["layer_maps"]) != (kwargs["owner"],):
            raise ValueError(
                "QSA full-attention layers must reside on one owner sub-pool"
            )
        super().__init__(**kwargs)
        indices = {
            layer_id: self.layer_router.route(layer_id).index
            for layer_id in self._layer_maps[0][2]
        }
        if set(indices.values()) != set(range(self.layer_num)):
            raise ValueError(
                "QSA routed layer indices must be contiguous from 0 to layer_num - 1"
            )
        self.qsa_compress_ratio = profile.compress_ratio
        self.qsa_block_topk = profile.block_topk
        self.qsa_token_topk = profile.budget
        self.qsa_index_kv_heads = profile.kv_heads
        self.qsa_index_head_dim = profile.head_dim
        prefix = "qsa" if draft_runner is None else f"qsa_draft_{draft_runner}"
        self._compressed_part_name = f"{prefix}_compressed_k"
        pending_name = f"{prefix}_pending_k"
        pending_decl = next(
            part
            for request in plan.requests()
            for part in request.spec.parts
            if part.name == f"mamba.{pending_name}"
        )
        # unbind(0)[route(layer_id).index] must select that layer's declared ring.
        # Contiguous indices alone do not enforce this ordering contract.
        routed_layers = tuple(sorted(indices, key=indices.__getitem__))
        if pending_decl.layer_ids != routed_layers:
            raise ValueError(
                "QSA pending-ring declaration layer order must match routed layer indices: "
                f"declared {pending_decl.layer_ids}, routed {routed_layers}"
            )
        pending = request_parts[pending_name]
        self.qsa_ring_size = pending.shape[2]
        # Keep the request-unit axis: flattening these interleaved arena views
        # would allocate a disconnected copy instead of reading live state.
        self.qsa_key_state_buffer_pool = pending.unbind(0)
        if (
            len(plan.sub_pool(self._owner).part(self._compressed_part_name).layer_ids)
            != self.layer_num
            or len(self.qsa_key_state_buffer_pool) != self.layer_num
        ):
            raise ValueError(
                "QSA compressed and pending layer counts must match layer_num"
            )
        if draft_runner is not None:
            bind_unit_part(
                self.layer_router,
                plan,
                self._arena,
                sub_pool=self._owner,
                part_name=self._compressed_part_name,
                layer_ids=sorted(self._layer_maps[0][2]),
            )
        self.qsa_rope_position_buffer = request_parts[f"{prefix}_pending_rope"]

    @property
    def qsa_compressed_k_buffer_pool(self):
        view = self.layer_router.part_view(self._compressed_part_name)
        assert view is not None
        return view

    @cached_property
    def qsa_compressed_page_size(self):
        # The builder binds target parts after constructing the cache. Derive
        # runtime metadata from that live binding, as for qsa_compressed_dtype.
        compressed = self.qsa_compressed_k_buffer_pool
        rows = compressed[0].shape[1]
        if rows != self.page_size // self.qsa_compress_ratio or any(
            part.shape[:2] != compressed[0].shape[:2] for part in compressed
        ):
            raise ValueError(
                "QSA compressed page rows must match the bound KV page ratio"
            )
        return rows

    @property
    def qsa_compressed_dtype(self):
        return self.qsa_compressed_k_buffer_pool[0].dtype

    def get_qsa_compressed_k_buffer(self, layer_id: int) -> torch.Tensor:
        route = self.layer_router.read(layer_id, self._compressed_part_name)
        return route.view[route.view_layer_id]

    def _transfer_full_attention_id(self, layer_id: int) -> int:
        return self.layer_router.route(layer_id).index
