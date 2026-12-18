"""Deduplicate MLA/DSA host cache across attention-TP ranks."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.mem_cache.kv.memory.views import MLAKVView
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    MLATokenToKVPool,
    MLATokenToKVPoolFP4,
)
from sglang.srt.mem_cache.mla_host_dedup_p2p import (
    POOL_KIND_DRAFT_IDX,
    POOL_KIND_DRAFT_KV,
    POOL_KIND_TARGET_IDX,
    POOL_KIND_TARGET_KV,
    P2PCETransport,
)
from sglang.srt.mem_cache.page_interleave_pool import PageInterleaveKVPoolMixin
from sglang.srt.runtime_context import get_memory, get_parallel
from sglang.srt.utils import is_cuda

logger = logging.getLogger(__name__)


# These backends tolerate buffer-less host pools on non-source ranks.
_DEDUP_COMPATIBLE_STORAGE = frozenset({None, "", "file"})


def _infer_pool_device(device_pool) -> torch.device:
    """Extract CUDA device from a native pool or hybrid pool group."""
    dev = getattr(device_pool, "device", None)
    if dev is not None:
        return torch.device(dev)
    entry_map = getattr(device_pool, "entry_map", None)
    if entry_map:
        first_pool = next(iter(entry_map.values()))
        components = getattr(first_pool, "components", None)
        if components and components[0]:
            return torch.device(components[0][0].device)
    return torch.device("cuda", torch.cuda.current_device())


class _PreparedBroadcast(tuple):
    """2-tuple ``(indices, page_idx)`` carrying an immutable ``batch_epoch``."""

    batch_epoch: int

    def __new__(
        cls,
        indices: torch.Tensor,
        page_idx: Optional[torch.Tensor],
        batch_epoch: int,
    ):
        obj = super().__new__(cls, (indices, page_idx))
        obj.batch_epoch = batch_epoch & 0xFF
        return obj


def storage_supports_host_dedup(storage_backend: Optional[str]) -> bool:
    """Whether MLA/DSA host-memory dedup can engage with this storage backend."""
    return storage_backend in _DEDUP_COMPATIBLE_STORAGE


def mla_dedup_rank_and_size() -> tuple[int, int]:
    """Attn-TP rank/size when DP attention is enabled, model-TP otherwise."""
    parallel = get_parallel()
    if is_dp_attention_enabled():
        return parallel.attn_tp_rank, parallel.attn_tp_size
    return parallel.tp_rank, parallel.tp_size


def mla_host_dedup_eligible(kv_cache, storage_backend: Optional[str]) -> bool:
    """Rank-independent gate. CUDA only; FP4/sharded/DCP/buffer-only excluded."""
    parallel = get_parallel()
    return (
        isinstance(kv_cache, MLAKVView)
        and kv_cache.storage_rank_replicated
        and not isinstance(kv_cache, MLATokenToKVPoolFP4)
        and not isinstance(kv_cache, PageInterleaveKVPoolMixin)
        and not parallel.dcp_enabled
        and not getattr(kv_cache, "layer_shard_enabled", False)
        and get_memory().hicache_host_memory_mode == "cache"
        and is_cuda()
        and storage_supports_host_dedup(storage_backend)
    )


class MLAHostDedupBroadcaster:
    """Layerwise MLA/DSA broadcast via zero-SM NVLink P2P CE or NCCL."""

    def __init__(
        self,
        device_pool: MLATokenToKVPool,
        group: Optional[torch.distributed.ProcessGroup],
        src_global_rank: int,
        *,
        packed_draft_device_pools: tuple = (),
        p2p_ce: Optional[P2PCETransport] = None,
        group_ranks: Optional[Sequence[int]] = None,
        layer_stripe_enabled: bool = False,
    ):
        self.device_pool = device_pool
        self.group = group
        self.src_global_rank = src_global_rank
        self.p2p_ce = p2p_ce
        self.use_p2p_ce = p2p_ce is not None
        if p2p_ce is not None:
            self.dedup_rank = p2p_ce.dedup_rank
            self.dedup_size = p2p_ce.dedup_size
        else:
            self.dedup_rank, self.dedup_size = mla_dedup_rank_and_size()
        self.is_src = self.dedup_rank == 0
        self.group_ranks = (
            tuple(group_ranks)
            if group_ranks is not None
            else tuple(range(self.dedup_size))
        )
        self.layer_stripe_enabled = bool(layer_stripe_enabled and self.dedup_size > 1)
        self.layer_num = device_pool.layer_num
        self.device = device_pool.device
        self.packed_draft_device_pools = tuple(packed_draft_device_pools)
        self._draft_pools_by_layer: dict[int, list[tuple[int, object]]] = {}
        for depth, draft_pool in enumerate(self.packed_draft_device_pools):
            target_layer = min(depth, max(self.layer_num - 1, 0))
            self._draft_pools_by_layer.setdefault(target_layer, []).append(
                (depth, draft_pool)
            )
        self.chunk_tokens = envs.SGLANG_MLA_DEDUP_CHUNK_TOKENS.get()
        if self.chunk_tokens <= 0:
            raise ValueError(
                "SGLANG_MLA_DEDUP_CHUNK_TOKENS must be positive, "
                f"got {self.chunk_tokens}."
            )
        self.kv_elem = device_pool.kv_cache_dim
        self.kv_staging = (
            None
            if self.use_p2p_ce
            else torch.empty(
                self.layer_num * self.chunk_tokens * self.kv_elem,
                dtype=device_pool.kv_buffer[0].dtype,
                device=self.device,
            )
        )
        self.idx_bufs = None
        self.idx_elem = None
        self.idx_staging = None
        self.owned_idx_layers: frozenset[int] = frozenset()
        sample_idx = None
        if (
            isinstance(device_pool, DSATokenToKVPool)
            and device_pool.index_k_with_scale_buffer
        ):
            skip = getattr(device_pool, "skip_topk_layers", None)
            if skip is None:
                live = [
                    i
                    for i, buf in enumerate(device_pool.index_k_with_scale_buffer)
                    if buf.shape[0] > 0
                ]
            else:
                live = [
                    i
                    for i, s in enumerate(skip)
                    if not s and device_pool.index_k_with_scale_buffer[i].shape[0] > 0
                ]
            if live:
                self.owned_idx_layers = frozenset(live)
                self.idx_bufs = device_pool.index_k_with_scale_buffer
                sample_idx = self.idx_bufs[live[0]]
        if sample_idx is None:
            for draft_pool in self.packed_draft_device_pools:
                if (
                    isinstance(draft_pool, DSATokenToKVPool)
                    and draft_pool.index_k_with_scale_buffer
                ):
                    skip = getattr(draft_pool, "skip_topk_layers", None)
                    buf0 = draft_pool.index_k_with_scale_buffer[0]
                    if (skip is None or not skip[0]) and buf0.shape[0] > 0:
                        sample_idx = buf0
                        break
        self.has_idx = sample_idx is not None
        if sample_idx is not None:
            self.idx_elem = math.prod(sample_idx.shape[1:]) or 1
            if not self.use_p2p_ce:
                page_size = max(1, getattr(device_pool, "page_size", 1))
                chunk_pages = max(1, (self.chunk_tokens + page_size - 1) // page_size)
                self.idx_staging = torch.empty(
                    self.layer_num * chunk_pages * self.idx_elem,
                    dtype=sample_idx.dtype,
                    device=self.device,
                )

        # Deterministic layer ownership across attention-TP ranks:
        # - Target KV layers stripe by layer_id % dedup_size.
        # - Live DSA indexer layers stripe by ordinal among non-skipped layers
        #   so stride-2/stride-4 skip_topk patterns balance evenly across ranks.
        # - Packed draft depth d is owned by (layer_num + d) % dedup_size.
        sorted_idx_layers = sorted(self.owned_idx_layers)
        self._idx_owner_map: dict[int, int] = {
            layer_id: (ord_idx % self.dedup_size if self.layer_stripe_enabled else 0)
            for ord_idx, layer_id in enumerate(sorted_idx_layers)
        }
        self.owned_target_kv_layers: tuple[int, ...] = tuple(
            layer_id
            for layer_id in range(self.layer_num)
            if self.kv_owner_for_layer(layer_id) == self.dedup_rank
        )
        self.owned_target_idx_layers: tuple[int, ...] = tuple(
            layer_id
            for layer_id in sorted_idx_layers
            if self.idx_owner_for_layer(layer_id) == self.dedup_rank
        )
        self.owned_draft_depths: tuple[int, ...] = tuple(
            depth
            for depth in range(len(self.packed_draft_device_pools))
            if self.draft_owner(depth) == self.dedup_rank
        )
        logger.info(
            "MLA host-dedup broadcast configured: transport=%s, rank=%d/%d, "
            "layer_stripe=%s, local_kv_layers=%d/%d, local_idx_layers=%d/%d, "
            "local_drafts=%d/%d",
            "p2p_ce" if self.use_p2p_ce else "nccl",
            self.dedup_rank,
            self.dedup_size,
            self.layer_stripe_enabled,
            len(self.owned_target_kv_layers),
            self.layer_num,
            len(self.owned_target_idx_layers),
            len(self.owned_idx_layers),
            len(self.owned_draft_depths),
            len(self.packed_draft_device_pools),
        )

    def kv_owner_for_layer(self, layer_id: int) -> int:
        if not getattr(self, "layer_stripe_enabled", False):
            return 0
        return layer_id % self.dedup_size

    def idx_owner_for_layer(self, layer_id: int) -> int:
        if not getattr(self, "layer_stripe_enabled", False):
            return 0
        return self._idx_owner_map[layer_id]

    def draft_owner(self, depth: int) -> int:
        if not getattr(self, "layer_stripe_enabled", False):
            return 0
        return (self.layer_num + depth) % self.dedup_size

    @classmethod
    def build(
        cls,
        device_pool,
        tp_group: torch.distributed.ProcessGroup,
        attn_tp_group: Optional[torch.distributed.ProcessGroup],
        *,
        packed_draft_device_pools: tuple = (),
        layer_stripe_enabled: bool = False,
    ) -> MLAHostDedupBroadcaster:
        """Build zero-SM P2P CE transport (when enabled & eligible) or NCCL group."""
        from sglang.srt.distributed.parallel_state import create_custom_parallel_group

        base_group = tp_group
        if is_dp_attention_enabled() and attn_tp_group is not None:
            base_group = attn_tp_group
        group_ranks = list(torch.distributed.get_process_group_ranks(base_group))

        extra_kwargs: dict = {}
        if packed_draft_device_pools:
            extra_kwargs["packed_draft_device_pools"] = packed_draft_device_pools
        if layer_stripe_enabled:
            extra_kwargs["layer_stripe_enabled"] = layer_stripe_enabled

        if envs.SGLANG_MLA_DEDUP_P2P_CE.get():
            dedup_size = len(group_ranks)
            dedup_rank = torch.distributed.get_rank(base_group)
            device = _infer_pool_device(device_pool)
            p2p_ce: Optional[P2PCETransport] = None
            if dedup_size > 1 and device.type == "cuda":
                init_group = create_custom_parallel_group(
                    group_ranks=group_ranks, backend="gloo"
                )
                try:
                    p2p_ce = P2PCETransport.try_build(
                        init_group=init_group,
                        dedup_rank=dedup_rank,
                        dedup_size=dedup_size,
                        device=device,
                    )
                finally:
                    try:
                        torch.distributed.destroy_process_group(init_group)
                    except Exception:
                        pass
            if p2p_ce is not None:
                return cls(
                    device_pool,
                    group=None,
                    src_global_rank=group_ranks[0],
                    p2p_ce=p2p_ce,
                    group_ranks=group_ranks,
                    **extra_kwargs,
                )
            msg = (
                "MLA host-dedup P2P CE was requested (SGLANG_MLA_DEDUP_P2P_CE=1) "
                "but initialization failed; falling back to NCCL broadcast."
            )
            if envs.SGLANG_MLA_DEDUP_P2P_CE_STRICT.get():
                raise RuntimeError(msg)
            logger.warning(msg)

        group = create_custom_parallel_group(
            group_ranks=group_ranks, backend="nccl"
        )
        broadcaster = cls(
            device_pool,
            group,
            src_global_rank=group_ranks[0],
            group_ranks=group_ranks,
            **extra_kwargs,
        )
        broadcaster._warmup_group()
        return broadcaster

    def _warmup_group(self) -> None:
        """Initialize the NCCL communicator before serving."""
        if self.group is None or self.kv_staging is None:
            return
        warmup = self.kv_staging[:1]
        bcast_tensor = (
            warmup.view(torch.uint8)
            if warmup.dtype.is_floating_point and warmup.element_size() == 1
            else warmup
        )
        senders = range(self.dedup_size) if self.layer_stripe_enabled else (0,)
        for src_rank in senders:
            if self.dedup_rank == src_rank:
                bcast_tensor.zero_()
            torch.distributed.broadcast(
                bcast_tensor, src=self.group_ranks[src_rank], group=self.group
            )
        torch.cuda.synchronize(self.device)
        logger.info("MLA host-dedup NCCL broadcast group warmup completed")

    def prepare_broadcast(
        self, device_indices: torch.Tensor, load_stream
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Prepare reusable KV/indexer indices for one layerwise load."""
        indices = device_indices
        if not indices.is_cuda and self.device.type == "cuda":
            indices = indices.to(self.device)
        if indices.dtype != torch.int64:
            indices = indices.to(torch.int64)
        if indices.is_cuda:
            indices.record_stream(load_stream)

        page_idx = None
        if getattr(self, "has_idx", False) or self.idx_bufs is not None:
            page_size = self.device_pool.page_size
            if page_size > 1:
                if indices.numel() % page_size != 0:
                    raise ValueError(
                        "DSA dedup broadcast expects page-aligned device indices: "
                        f"got {indices.numel()} indices for page_size={page_size}."
                    )
                # Preserve logical page order across rank-local allocations.
                page_idx = indices[::page_size] // page_size
            else:
                page_idx = indices
            if page_idx.is_cuda:
                page_idx.record_stream(load_stream)
        batch_epoch = (getattr(self, "_next_batch_epoch", 0) % 255) + 1
        self._next_batch_epoch = batch_epoch
        return _PreparedBroadcast(indices, page_idx, batch_epoch)

    def broadcast_loaded_layer(
        self,
        layer_id: int,
        prepared: tuple[torch.Tensor, Optional[torch.Tensor]],
        *,
        src_dedup_rank: Optional[int] = None,
        idx_src_dedup_rank: Optional[int] = None,
        include_target_kv: bool = True,
        include_target_idx: bool = True,
        include_draft_kv_pools: Optional[set[int]] = None,
        include_draft_idx_pools: Optional[set[int]] = None,
    ) -> None:
        """Broadcast one loaded KV layer, optional DSA indexer, and packed drafts."""
        indices, page_idx = prepared
        batch_epoch = getattr(prepared, "batch_epoch", 0)
        kv_src = (
            self.kv_owner_for_layer(layer_id)
            if src_dedup_rank is None
            else src_dedup_rank
        )
        if include_target_kv:
            self._bcast_layer(
                self.device_pool.kv_buffer,
                self.kv_staging,
                indices,
                self.device_pool.kv_cache_dim,
                layer_id,
                src_dedup_rank=kv_src,
                pool_kind=POOL_KIND_TARGET_KV,
                logical_layer_id=layer_id,
                batch_epoch=batch_epoch,
            )
        owned_idx = getattr(self, "owned_idx_layers", None)
        idx_layer_live = (
            self.idx_bufs is not None
            and layer_id < len(self.idx_bufs)
            and self.idx_bufs[layer_id].shape[0] > 0
            and (owned_idx is None or layer_id in owned_idx)
        )
        if include_target_idx and idx_layer_live:
            assert page_idx is not None
            idx_src = (
                self.idx_owner_for_layer(layer_id)
                if idx_src_dedup_rank is None
                else idx_src_dedup_rank
            )
            self._bcast_layer(
                self.idx_bufs,
                self.idx_staging,
                page_idx,
                self.idx_elem,
                layer_id,
                src_dedup_rank=idx_src,
                pool_kind=POOL_KIND_TARGET_IDX,
                logical_layer_id=layer_id,
                batch_epoch=batch_epoch,
            )
        draft_map = getattr(self, "_draft_pools_by_layer", None)
        if not draft_map:
            return
        for depth, draft_pool in draft_map.get(layer_id, ()):
            pool_id = id(draft_pool)
            draft_src = self.draft_owner(depth)
            if include_draft_kv_pools is None or pool_id in include_draft_kv_pools:
                draft_kv_elem = math.prod(draft_pool.kv_buffer[0].shape[1:]) or 1
                self._bcast_layer(
                    draft_pool.kv_buffer,
                    self.kv_staging,
                    indices,
                    draft_kv_elem,
                    0,
                    src_dedup_rank=draft_src,
                    pool_kind=POOL_KIND_DRAFT_KV,
                    logical_layer_id=depth,
                    batch_epoch=batch_epoch,
                )
            if (
                (include_draft_idx_pools is None or pool_id in include_draft_idx_pools)
                and getattr(self, "has_idx", False)
                and isinstance(draft_pool, DSATokenToKVPool)
                and draft_pool.index_k_with_scale_buffer
            ):
                skip = getattr(draft_pool, "skip_topk_layers", None)
                buf0 = draft_pool.index_k_with_scale_buffer[0]
                if (skip is None or not skip[0]) and buf0.shape[0] > 0:
                    assert page_idx is not None
                    draft_idx_elem = math.prod(buf0.shape[1:]) or 1
                    self._bcast_layer(
                        draft_pool.index_k_with_scale_buffer,
                        self.idx_staging,
                        page_idx,
                        draft_idx_elem,
                        0,
                        src_dedup_rank=draft_src,
                        pool_kind=POOL_KIND_DRAFT_IDX,
                        logical_layer_id=depth,
                        batch_epoch=batch_epoch,
                    )

    def _bcast_layer(
        self,
        buf_list,
        staging,
        target,
        elem,
        layer_id: int,
        *,
        src_dedup_rank: int = 0,
        pool_kind: int = POOL_KIND_TARGET_KV,
        logical_layer_id: Optional[int] = None,
        batch_epoch: int = 0,
    ) -> None:
        """Broadcast one layer in chunks using P2P CE or NCCL fallback."""
        p2p_ce = getattr(self, "p2p_ce", None)
        if p2p_ce is not None:
            p2p_ce.broadcast_layer(
                buf_list[layer_id],
                target,
                elem,
                src_dedup_rank=src_dedup_rank,
                pool_kind=pool_kind,
                logical_layer_id=(
                    layer_id if logical_layer_id is None else logical_layer_id
                ),
                batch_epoch=batch_epoch,
            )
            return

        n = target.shape[0]
        if n == 0:
            return
        rows_per_chunk = staging.numel() // elem
        assert rows_per_chunk > 0
        layer_buf = buf_list[layer_id]
        row_shape = layer_buf.shape[1:]
        if src_dedup_rank == 0 and getattr(self, "group_ranks", None) is None:
            is_layer_src = self.is_src
            src_global = self.src_global_rank
        else:
            is_layer_src = self.dedup_rank == src_dedup_rank
            src_global = self.group_ranks[src_dedup_rank]

        for start in range(0, n, rows_per_chunk):
            cur = min(rows_per_chunk, n - start)
            idx = target[start : start + cur]
            chunk = staging[: cur * elem]
            chunk_rows = chunk.view(cur, *row_shape)
            if is_layer_src:
                torch.index_select(layer_buf, 0, idx, out=chunk_rows)
            bcast_tensor = (
                chunk.view(torch.uint8)
                if chunk.dtype.is_floating_point and chunk.element_size() == 1
                else chunk
            )
            torch.distributed.broadcast(
                bcast_tensor, src=src_global, group=self.group
            )
            if not is_layer_src:
                layer_buf.index_copy_(0, idx, chunk_rows)

    def destroy(self) -> None:
        if getattr(self, "p2p_ce", None) is not None:
            try:
                self.p2p_ce.destroy()
            except Exception:
                pass
            self.p2p_ce = None
            self.use_p2p_ce = False
        if self.group is None:
            return
        try:
            torch.distributed.destroy_process_group(self.group)
        except Exception:
            pass
        self.group = None


@dataclass
class MLAHostDedupContext:
    """All state owned by the optional MLA host-dedup path."""

    broadcaster: MLAHostDedupBroadcaster
    prefetch_hits_sync_groups: Optional[List[torch.distributed.ProcessGroup]]
    prefetch_completion_sync_groups: Optional[List[torch.distributed.ProcessGroup]]
    producer_stream: Optional[object] = None
    last_write_finish_event: Optional[object] = None

    @property
    def is_src(self) -> bool:
        return self.broadcaster.is_src

    @property
    def layer_stripe_enabled(self) -> bool:
        return self.broadcaster.layer_stripe_enabled

    @property
    def is_dummy_rank(self) -> bool:
        if self.layer_stripe_enabled:
            return False
        return not self.is_src

    @property
    def uses_p2p_ce(self) -> bool:
        return self.broadcaster.use_p2p_ce

    @property
    def needs_forward_stream_serialization(self) -> bool:
        return not self.broadcaster.use_p2p_ce

    def destroy(self) -> None:
        self.broadcaster.destroy()
        groups = (self.prefetch_hits_sync_groups or []) + (
            self.prefetch_completion_sync_groups or []
        )
        for group in groups:
            try:
                torch.distributed.destroy_process_group(group)
            except Exception:
                pass
        self.prefetch_hits_sync_groups = None
        self.prefetch_completion_sync_groups = None


def maybe_create_mla_host_dedup_context(
    kv_cache,
    tp_group: torch.distributed.ProcessGroup,
    attn_cp_group: Optional[torch.distributed.ProcessGroup],
    attn_tp_group: Optional[torch.distributed.ProcessGroup],
    storage_backend: Optional[str],
    enabled: bool = False,
    *,
    packed_draft_device_pools: tuple = (),
) -> Optional[MLAHostDedupContext]:
    """Create dedup state before host allocation, or preserve the original path."""
    if not enabled:
        return None
    if not mla_host_dedup_eligible(kv_cache, storage_backend):
        return None
    if mla_dedup_rank_and_size()[1] <= 1:
        return None

    # Layer-striping across attention-TP ranks requires pure L2 host cache
    # (no L3 storage backend expecting full-layer pages on rank 0).
    layer_stripe_enabled = bool(
        envs.SGLANG_MLA_DEDUP_LAYER_STRIPE.get() and storage_backend in (None, "")
    )
    broadcaster = MLAHostDedupBroadcaster.build(
        kv_cache,
        tp_group,
        attn_tp_group,
        packed_draft_device_pools=packed_draft_device_pools,
        layer_stripe_enabled=layer_stripe_enabled,
    )
    prefetch_hits_sync_groups = None
    prefetch_completion_sync_groups = None
    if storage_backend is not None:
        prefetch_hits_sync_groups = _prebuild_prefetch_sync_groups(
            tp_group, attn_cp_group, attn_tp_group
        )
        prefetch_completion_sync_groups = _prebuild_prefetch_sync_groups(
            tp_group, attn_cp_group, attn_tp_group
        )
    return MLAHostDedupContext(
        broadcaster,
        prefetch_hits_sync_groups,
        prefetch_completion_sync_groups,
    )


def _prebuild_prefetch_sync_groups(
    tp_group: torch.distributed.ProcessGroup,
    attn_cp_group: Optional[torch.distributed.ProcessGroup],
    attn_tp_group: Optional[torch.distributed.ProcessGroup],
) -> List[torch.distributed.ProcessGroup]:
    """Prebuild one set of HiCache storage synchronization groups."""
    from sglang.srt.distributed.parallel_state import create_custom_parallel_group

    groups: List[torch.distributed.ProcessGroup] = []
    seen_rank_sets = set()
    if attn_cp_group is not None or attn_tp_group is not None:
        base_groups = [attn_cp_group, attn_tp_group]
    else:
        base_groups = [tp_group]
    for group in base_groups:
        if group is None or torch.distributed.get_world_size(group=group) == 1:
            continue
        ranks = tuple(torch.distributed.get_process_group_ranks(group))
        if ranks in seen_rank_sets:
            continue
        seen_rank_sets.add(ranks)
        groups.append(
            create_custom_parallel_group(group_ranks=list(ranks), backend="gloo")
        )
    return groups
