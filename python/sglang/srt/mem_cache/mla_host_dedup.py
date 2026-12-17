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
    POOL_KIND_TARGET_IDX,
    POOL_KIND_TARGET_KV,
    P2PCETransport,
)
from sglang.srt.runtime_context import get_parallel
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
    """Rank-independent gate. CUDA only; FP4 excluded (its per-rank scale
    buffer is not covered by the broadcast)."""
    return (
        isinstance(kv_cache, MLAKVView)
        and kv_cache.storage_rank_replicated
        and not isinstance(kv_cache, MLATokenToKVPoolFP4)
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
        p2p_ce: Optional[P2PCETransport] = None,
        group_ranks: Optional[Sequence[int]] = None,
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
        self.layer_num = device_pool.layer_num
        self.device = device_pool.device
        self.chunk_tokens = envs.SGLANG_MLA_DEDUP_CHUNK_TOKENS.get()
        if self.chunk_tokens <= 0:
            raise ValueError(
                "SGLANG_MLA_DEDUP_CHUNK_TOKENS must be positive, "
                f"got {self.chunk_tokens}."
            )
        self.kv_staging = (
            None
            if self.use_p2p_ce
            else torch.empty(
                self.layer_num * self.chunk_tokens * device_pool.kv_cache_dim,
                dtype=device_pool.kv_buffer[0].dtype,
                device=self.device,
            )
        )
        self.idx_bufs = None
        self.idx_elem = None
        self.idx_staging = None
        if (
            isinstance(device_pool, DSATokenToKVPool)
            and device_pool.index_k_with_scale_buffer
        ):
            self.idx_bufs = device_pool.index_k_with_scale_buffer
            sample_idx = next(
                (buf for buf in self.idx_bufs if buf.shape[0] > 0),
                self.idx_bufs[0],
            )
            self.idx_elem = math.prod(sample_idx.shape[1:]) or 1
            if not self.use_p2p_ce:
                self.idx_staging = torch.empty(
                    self.layer_num * self.chunk_tokens * self.idx_elem,
                    dtype=sample_idx.dtype,
                    device=self.device,
                )
        logger.info(
            "MLA host-dedup broadcast configured: transport=%s, base_tokens=%d, "
            "effective_layer_tokens=%d",
            "p2p_ce" if self.use_p2p_ce else "nccl",
            self.chunk_tokens,
            self.layer_num * self.chunk_tokens,
        )

    @classmethod
    def build(
        cls,
        device_pool,
        tp_group: torch.distributed.ProcessGroup,
        attn_tp_group: Optional[torch.distributed.ProcessGroup],
    ) -> MLAHostDedupBroadcaster:
        """Build zero-SM P2P CE transport (when enabled & eligible) or NCCL group."""
        from sglang.srt.distributed.parallel_state import create_custom_parallel_group

        base_group = tp_group
        if is_dp_attention_enabled() and attn_tp_group is not None:
            base_group = attn_tp_group
        group_ranks = list(torch.distributed.get_process_group_ranks(base_group))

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
        )
        broadcaster._warmup_group()
        return broadcaster

    def _warmup_group(self) -> None:
        """Initialize the NCCL communicator before serving."""
        if self.group is None or self.kv_staging is None:
            return
        warmup = self.kv_staging[:1]
        if self.is_src:
            warmup.zero_()
        torch.distributed.broadcast(warmup, src=self.src_global_rank, group=self.group)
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
        if self.idx_bufs is not None:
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
        # Cycle 1..255 so every prepared batch carries a non-zero immutable epoch
        # bound to its returned tuple (immune to interleaved prepare_broadcast calls).
        batch_epoch = (getattr(self, "_next_batch_epoch", 0) % 255) + 1
        self._next_batch_epoch = batch_epoch
        return _PreparedBroadcast(indices, page_idx, batch_epoch)

    def broadcast_loaded_layer(
        self,
        layer_id: int,
        prepared: tuple[torch.Tensor, Optional[torch.Tensor]],
        *,
        src_dedup_rank: int = 0,
        idx_src_dedup_rank: Optional[int] = None,
    ) -> None:
        """Broadcast one loaded KV layer and its optional DSA indexer layer."""
        indices, page_idx = prepared
        batch_epoch = getattr(prepared, "batch_epoch", 0)
        self._bcast_layer(
            self.device_pool.kv_buffer,
            self.kv_staging,
            indices,
            self.device_pool.kv_cache_dim,
            layer_id,
            src_dedup_rank=src_dedup_rank,
            pool_kind=POOL_KIND_TARGET_KV,
            logical_layer_id=layer_id,
            batch_epoch=batch_epoch,
        )
        if (
            self.idx_bufs is not None
            and layer_id < len(self.idx_bufs)
            and self.idx_bufs[layer_id].shape[0] > 0
        ):
            assert page_idx is not None
            self._bcast_layer(
                self.idx_bufs,
                self.idx_staging,
                page_idx,
                self.idx_elem,
                layer_id,
                src_dedup_rank=(
                    src_dedup_rank
                    if idx_src_dedup_rank is None
                    else idx_src_dedup_rank
                ),
                pool_kind=POOL_KIND_TARGET_IDX,
                logical_layer_id=layer_id,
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
    def is_dummy_rank(self) -> bool:
        return not self.is_src

    @property
    def uses_p2p_ce(self) -> bool:
        return self.broadcaster.use_p2p_ce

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
) -> Optional[MLAHostDedupContext]:
    """Create dedup state before host allocation, or preserve the original path."""
    if not enabled:
        return None
    if not mla_host_dedup_eligible(kv_cache, storage_backend):
        return None
    if mla_dedup_rank_and_size()[1] <= 1:
        return None

    broadcaster = MLAHostDedupBroadcaster.build(kv_cache, tp_group, attn_tp_group)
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
