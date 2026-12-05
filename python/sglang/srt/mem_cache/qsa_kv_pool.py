"""KV pool carrying the QSA sparse-attention indexer caches.

``QSATokenToKVPool`` (compressed, Qwen4-Exp) adds the per-request pending
index-key/RoPE ring and the paged compressed-K cache on top of the hybrid
full/linear KV pool.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING, List, Optional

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
from sglang.srt.mem_cache.kv.decl import DerivedPartDecl, ScratchDecl, TensorPartDecl
from sglang.srt.mem_cache.kv.routed_cache import RoutedKVCache
from sglang.srt.mem_cache.memory_pool import GB, HybridLinearKVPool, MambaPool
from sglang.srt.mem_cache.page_interleave_pool import PageInterleaveKVPoolMixin

if TYPE_CHECKING:
    from sglang.srt.mem_cache.kv.plan import KVStoragePlan

logger = logging.getLogger(__name__)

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


class QSAIndexAccess:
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
        buffer[loc.long()] = token_k.to(buffer.dtype)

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
        self.qsa_rope_position_buffer[loc.long()] = positions.transpose(0, 1)

    def get_qsa_rope_position_buffer(self, loc: torch.Tensor) -> torch.Tensor:
        return self.qsa_rope_position_buffer[loc.long()]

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
        buffer[loc.long()] = compressed_k.to(buffer.dtype)


class QSATokenToKVPool(QSAIndexAccess, HybridLinearKVPool):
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
        # only the pending group's ``ratio`` members must survive a forward,
        # addressed as ``req_pool_idx * ratio + position % ratio``.
        # Request slot 0 is never allocated, so rows [0, ratio) are the inert dump.
        if num_request_slots <= 0:
            raise ValueError(
                f"QSA pending ring needs request slots, got {num_request_slots}"
            )
        self.qsa_num_request_slots = int(num_request_slots)
        ring_slots = self.qsa_num_request_slots * self.qsa_compress_ratio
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
            self.qsa_compress_ratio,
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


def _part_prefix(draft_runner: int | None) -> str:
    return "qsa" if draft_runner is None else f"qsa_draft_{draft_runner}"


def qsa_storage_parts(
    layer_ids: Sequence[int],
    profile: QSAProfile,
    page_size: int,
    compressed_dtype: torch.dtype,
    *,
    sub_pool: str = "full",
    draft_runner: int | None = None,
    pending_groups: int = 1,
) -> tuple[DerivedPartDecl, tuple[ScratchDecl, ...]]:
    """Declare page-indexed compressed keys and request-row pending ring scratch."""
    ratio = profile.compress_ratio
    if page_size < ratio or page_size % ratio:
        raise ValueError(
            f"QSA page size {page_size} must be a multiple of ratio {ratio}"
        )
    layers = tuple(layer_ids)
    if not layers:
        raise ValueError("QSA storage needs at least one attention layer")
    prefix = _part_prefix(draft_runner)
    pending_size = ratio * pending_groups
    index_shape = (profile.kv_heads, profile.head_dim)
    compressed = TensorPartDecl(
        name=f"{prefix}_compressed_k",
        shape=(page_size // ratio, *index_shape),
        dtype=compressed_dtype,
        layer_ids=layers,
    )
    # Dense request-row scratch preserves req_pool_idx * ring_size indexing.
    pending = TensorPartDecl(
        name=f"{prefix}_pending_k",
        shape=(pending_size, *index_shape),
        dtype=QSAIndexAccess.index_state_dtype,
        layer_ids=layers,
    )
    rope = TensorPartDecl(
        name=f"{prefix}_pending_rope", shape=(pending_size, 3), dtype=torch.int64
    )
    return (
        DerivedPartDecl(sub_pool=sub_pool, part=compressed),
        (ScratchDecl(part=pending), ScratchDecl(part=rope)),
    )


def with_qsa_storage(
    plan: KVStoragePlan,
    profile: QSAProfile,
    compressed_dtype: torch.dtype,
    *,
    draft_profile: QSAProfile | None,
    max_verify_tokens: int | None,
) -> KVStoragePlan:
    ratio = min(profile.compress_ratio, (draft_profile or profile).compress_ratio)
    if max_verify_tokens is not None and max_verify_tokens > ratio:
        raise ValueError(
            "QSA unified memory requires the maximum speculative verify width "
            f"({max_verify_tokens}) to fit within the QSA compression ratio ({ratio})."
        )
    owner = plan.owner()
    placement = plan.fused_draft
    # Keep two groups when speculative verify can write into the next group
    # before the previous group compresses or its proposals are accepted.
    pending_groups = 2 if (placement is not None or (max_verify_tokens or 0) > 1) else 1
    index, pending = qsa_storage_parts(
        owner.layer_ids,
        profile,
        plan.page_size,
        compressed_dtype,
        sub_pool=owner.name,
        pending_groups=pending_groups,
    )
    derived = [*plan.derived_parts, index]
    scratch = [*plan.scratch, *pending]
    if draft_profile is not None:
        if placement is None:
            raise ValueError("QSA draft storage requires a fused draft placement")
        for runner in range(len(placement.runners)):
            lanes = placement.lanes_for(runner, owner.name)
            index, pending = qsa_storage_parts(
                range(len(lanes)),
                draft_profile,
                plan.page_size,
                compressed_dtype,
                sub_pool=owner.name,
                draft_runner=runner,
                pending_groups=pending_groups,
            )
            derived.append(index)
            scratch.extend(pending)
    return msgspec.structs.replace(
        plan, derived_parts=tuple(derived), scratch=tuple(scratch)
    )


class QSAUnifiedKVCache(QSAIndexAccess, RoutedKVCache):
    """Unified KV cache exposing QSA compressed-key and pending-ring buffers."""

    def __init__(
        self,
        *,
        profile: QSAProfile,
        request_parts: Mapping[str, torch.Tensor],
        draft_runner: int | None = None,
        **kwargs,
    ):
        if draft_runner is not None and tuple(
            name for name, _, _ in kwargs["layer_maps"]
        ) != (kwargs["owner"],):
            raise ValueError("A unified QSA draft requires FULL lanes")
        super().__init__(**kwargs)
        self.qsa_compress_ratio = profile.compress_ratio
        self.qsa_block_topk = profile.block_topk
        self.qsa_token_topk = profile.budget
        self.qsa_index_kv_heads = profile.kv_heads
        self.qsa_index_head_dim = profile.head_dim
        self.qsa_compressed_page_size = self.page_size // profile.compress_ratio
        prefix = _part_prefix(draft_runner)
        page_parts = self._arena.page_parts[self._owner].tensors
        compressed = page_parts[f"{prefix}_compressed_k"].flatten(1, 2)
        self.qsa_compressed_k_buffer_pool = compressed.unbind(0)
        self.qsa_compressed_dtype = compressed.dtype
        pending = request_parts[f"{prefix}_pending_k"]
        self.qsa_pending_ring_size = pending.shape[2]
        self.qsa_key_state_buffer_pool = pending.flatten(1, 2).unbind(0)
        self.qsa_rope_position_buffer = request_parts[f"{prefix}_pending_rope"].flatten(
            0, 1
        )

    def _transfer_full_attention_id(self, layer_id: int) -> int:
        return self.layer_router.route(layer_id).index

    def _wait_for_layer(self, layer_id: int) -> None:
        self.layer_router.read(layer_id)


def qsa_cache_factory(
    profile: QSAProfile,
    *,
    draft_runner: int | None = None,
    request_parts: Mapping[str, torch.Tensor] | None = None,
) -> Callable[..., QSAUnifiedKVCache]:
    """Return a cache constructor for ``UnifiedBuildContext`` or ``bind_fused_draft``."""

    def _build(
        *,
        request_parts: Mapping[str, torch.Tensor] | None = request_parts,
        **kwargs,
    ) -> QSAUnifiedKVCache:
        if request_parts is None:
            raise ValueError(
                "Unified QSA storage requires request scratch for pending-ring buffers"
            )
        return QSAUnifiedKVCache(
            profile=profile,
            request_parts=request_parts,
            draft_runner=draft_runner,
            **kwargs,
        )

    return _build
