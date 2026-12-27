"""NPU Engram offload through MemFabric SHARED DRAM pools.

Owners pack layer chunks into one slot. A3 reads packed codes/scales directly;
A5 uses MTE or AICPU/URMA entry_gather with device-resident scales. MemFabric
assigns pool ranks, discovers contributors and synchronizes loading through its
ConfigStore.
"""

from __future__ import annotations

import atexit
import ctypes
import logging
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
from sglang.srt.arg_groups.engram_config import EngramPoolConfig
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.utils import is_npu_arch22
from sglang.srt.layers.engram import EngramLayout, _e8m0_to_float
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_schedule,
    max_speculative_num_draft_tokens,
)
from sglang.srt.utils.device import is_device_stream_capturing

logger = logging.getLogger(__name__)

_GIB = 1 << 30
# OFFLOAD_ENTRY_GATHER_MAX_ENTRY_BYTES in acc_offload.h.
_MAX_ENTRY_BYTES = 64 * 1024


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _host_tensor(addr: int, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """A torch view over pool memory at `addr` (same trick as offload.empty)."""
    numel = 1
    for size in shape:
        numel *= size
    itemsize = torch.tensor([], dtype=dtype).element_size()
    buf = (ctypes.c_int8 * (numel * itemsize)).from_address(addr)
    return torch.frombuffer(buf, dtype=dtype).reshape(shape)


def _current_device_id() -> int:
    return torch.npu.current_device()


@dataclass(frozen=True)
class EngramOffloadTable:
    """Layer chunks use base + owner_ranks[i // rows] * slot + block_offset
    + (i % rows) * entry_bytes for logical row i.
    """

    num_embeddings: int
    # host view of this rank's chunk, [rows, entry_bytes] uint8
    pool_weight: torch.Tensor
    # chunk rows per slot (ceil sharding; the last chunk's tail is unused)
    rows: int
    # chunk start inside every slot
    block_offset: int
    # row pitch in bytes (head_dim for arch35 fp8)
    entry_bytes: int


class EngramOffloadManager:
    """Owns the process-wide acc_offload SHARED entity and the engram layout."""

    def __init__(
        self,
        entity,
        world_size: int,
        rank: int,
        slot: int,
        tables: list[EngramOffloadTable],
        owner_ranks: list[int],
        aicpu: bool,
        local_pool: bool = True,
    ):
        self._entity = entity
        self.world_size = world_size
        self.rank = rank
        self.slot = slot
        self._tables = tables
        self.owner_ranks = owner_ranks
        self.owner_index = owner_ranks.index(rank) if rank in owner_ranks else None
        self.rows_per_slot = sum(table.rows for table in tables)
        self._owners: Optional[torch.Tensor] = None
        self._prefetch_stream: Optional[torch.npu.Stream] = None
        self._compute_stream: Optional[torch.npu.Stream] = None
        self.aicpu = aicpu
        self.local_mte = local_pool and not aicpu
        self._registered_buffers: list[torch.Tensor] = []

    def make_buffers(
        self, capacity: int, entry_bytes: int, device: torch.device
    ) -> _OffloadForwardBuffers:
        buffers = _OffloadForwardBuffers(capacity, entry_bytes, device)
        if self.aicpu:
            # Keep storage alive through teardown, including partial registration failures.
            self._registered_buffers.append(buffers.staging)
            ret = self._entity.register_memory(
                buffers.staging.data_ptr(), buffers.staging.numel()
            )
            if ret != 0:
                raise RuntimeError(f"[engram_offload] register_memory failed ({ret})")
        return buffers

    def prefetch_stream(self) -> torch.npu.Stream:
        """One shared side stream so earlier Engram layers finish before later ones."""
        if self._prefetch_stream is None:
            self._prefetch_stream = torch.npu.Stream()
        return self._prefetch_stream

    def compute_stream(self) -> torch.npu.Stream:
        """The Engram WKV side stream, kept separate from host gathers.

        The gathers and WKV both depend on the same hash, but the next layer's
        gather must not queue behind this layer's projection. When the caller
        chooses the shared-stream mode, it uses prefetch_stream() instead.
        """
        if self._compute_stream is None:
            self._compute_stream = torch.npu.Stream()
        return self._compute_stream

    def prepare_owners(self, device: torch.device) -> None:
        if self._owners is None and self.owner_ranks != list(
            range(len(self.owner_ranks))
        ):
            self._owners = torch.tensor(
                self.owner_ranks, dtype=torch.int64, device=device
            )

    def encode_ids(self, ids: torch.Tensor, table: EngramOffloadTable) -> torch.Tensor:
        self.prepare_owners(ids.device)
        owner = ids // table.rows
        if self._owners is not None:
            owner = self._owners[owner]
        return (
            owner * self.rows_per_slot
            + table.block_offset // table.entry_bytes
            + ids % table.rows
        )

    def finish_load(self, layer_index: int) -> None:
        ret = self._entity.synchronize(f"table/{layer_index}")
        if ret != 0:
            raise RuntimeError(
                f"[engram_offload] table load synchronization failed ({ret})"
            )

    def table(self, layer_hash_index: int) -> EngramOffloadTable:
        return self._tables[layer_hash_index]

    def entry_gather(self, dst, ids: torch.Tensor, count, device: torch.device) -> int:
        """Async gather on the current NPU stream; ordering with the following
        dequant ops comes from the stream itself."""
        return self._entity.entry_gather(dst, ids, count, device)

    def uninitialize(self) -> None:
        logger.info(
            "[engram_offload] rank %d: pool uninitialize (collective teardown)",
            self.rank,
        )
        ret = self._entity.uninitialize()
        if ret in (None, 0):
            self._registered_buffers.clear()


def _make_offload_entity():
    try:
        from memfabric_hybrid import offload
    except ImportError as e:
        raise RuntimeError(
            "NPU Engram host offload requires memfabric-hybrid with Offload.join "
            "and synchronize support and matching acc_offload kernels; set "
            "MEMFABRIC_HYBRID_EXTEND_LIB_PATH to the kernel library, or use "
            "--engram-config placement 'gpu' for device-resident tables"
        ) from e
    return offload.Offload()


def _create_pool_tables(chunks, slot_base: int, entry_bytes: int, rank: int):
    tables = []
    for layer_hash_index, (block_offset, rows, num_embeddings) in enumerate(chunks):
        logger.info(
            "[engram_offload] rank %d: registered table %d (E=%d "
            "rows_per_owner=%d block_off=%d entry=%dB)",
            rank,
            layer_hash_index,
            num_embeddings,
            rows,
            block_offset,
            entry_bytes,
        )
        tables.append(
            EngramOffloadTable(
                num_embeddings=num_embeddings,
                pool_weight=(
                    _host_tensor(
                        slot_base + block_offset, (rows, entry_bytes), torch.uint8
                    )
                    if slot_base
                    else torch.empty((0, entry_bytes), dtype=torch.uint8, device="cpu")
                ),
                rows=rows,
                block_offset=block_offset,
                entry_bytes=entry_bytes,
            )
        )
    return tables


def _plan_pool_layout(layout: EngramLayout, owner_count: int):
    entry_bytes = layout.head_dim
    if is_npu_arch22():
        entry_bytes += layout.head_dim // FP8_BLOCK_SIZE
    assert 1 <= entry_bytes <= _MAX_ENTRY_BYTES, (
        f"engram row {entry_bytes}B exceeds the {_MAX_ENTRY_BYTES}B entry_gather limit"
    )
    # Each owner packs the same layer offsets; ceil sharding leaves unused tail rows.
    chunks = []
    offset = 0
    for num_embeddings in layout.num_embeddings:
        rows = -(-num_embeddings // owner_count)
        chunks.append((offset, rows, num_embeddings))
        offset += rows * entry_bytes
    used = offset
    slot = _align_up(used, _GIB)
    return entry_bytes, chunks, used, slot


def _allocate_pool(entity, config, entry_bytes: int, rows_per_slot: int):
    ret = entity.initialize(config)
    if ret != 0:
        detail = ""
        err_fn = getattr(entity, "get_last_err_msg", None)
        if err_fn is not None:
            detail = f": {err_fn()}"
        raise RuntimeError(
            f"[engram_offload] offload.initialize failed ({ret}){detail}; on "
            "the SHARED scene all pool members must agree on membership "
            "and table layout (check --engram-config pool)"
        )

    slot_base = entity.malloc(config.alloc_size, 0) if config.alloc_size else 0
    if config.alloc_size and slot_base == 0:
        raise RuntimeError(
            f"[engram_offload] offload.malloc({config.alloc_size}) failed: host DRAM "
            "exhausted for the engram pool"
        )

    ret = entity.register_entry_table(entry_bytes, rows_per_slot)
    if ret != 0:
        raise RuntimeError(f"[engram_offload] register_entry_table failed ({ret})")
    return slot_base


def _open_engram_offload(layout: EngramLayout) -> EngramOffloadManager:
    pool = get_exec().offload.engram_config.pool or EngramPoolConfig()
    aicpu = pool.executor == "aicpu"
    if aicpu and is_npu_arch22():
        raise ValueError(
            "A3 Engram pools use executor 'mte', including cross-node pools"
        )
    parallel = get_parallel()
    if parallel.pp_size != 1:
        raise ValueError("Engram host pools do not support pipeline parallelism")
    world = pool.world_size
    if not world:
        if parallel.tp_size % parallel.nnodes:
            raise ValueError(
                "Engram node-local pool requires TP evenly distributed across nodes"
            )
        world = parallel.tp_size // parallel.nnodes * parallel.dp_size
        if world <= 0:
            raise ValueError("Engram node-local pool needs a positive worker count")

    entity = _make_offload_entity()
    config = entity.OffloadConfig()
    config.device_id = _current_device_id()
    config.world_size = world
    config.scene = entity.Scene.SHARED
    if aicpu:
        config.executor = entity.Executor.AICPU
    config.store_url = pool.store_url or "tcp://127.0.0.1:8500"
    try:
        rank, owner_ranks = entity.join(config, pool.contribute, pool.timeout_seconds)
        entry_bytes, chunks, used, slot = _plan_pool_layout(layout, len(owner_ranks))
        config.reserve_size = slot
        config.alloc_size = slot if pool.contribute else 0
        slot_base = _allocate_pool(entity, config, entry_bytes, used // entry_bytes)
        tables = _create_pool_tables(chunks, slot_base, entry_bytes, rank)
    except BaseException:
        entity.uninitialize()
        raise
    manager = EngramOffloadManager(
        entity,
        world,
        rank,
        slot,
        tables,
        owner_ranks,
        aicpu,
        local_pool=parallel.nnodes == 1 and not pool.world_size,
    )
    atexit.register(manager.uninitialize)
    logger.info(
        "[engram_offload] pool init: slot=%.2f GiB, tables=%.2f MiB (%.1f%% "
        "used), row=%dB, world=%d rank=%d owners=%s contribute=%s executor=%s store=%s",
        slot / _GIB,
        used / (1 << 20),
        100.0 * used / slot,
        entry_bytes,
        world,
        rank,
        owner_ranks,
        pool.contribute,
        pool.executor,
        config.store_url,
    )
    return manager


_MANAGER: Optional[EngramOffloadManager] = None


def get_engram_offload_manager(layout: EngramLayout) -> EngramOffloadManager:
    """Reuse one pool; every rank must construct layers in the same order."""
    global _MANAGER
    if _MANAGER is None:
        _MANAGER = _open_engram_offload(layout)
    return _MANAGER


class _OffloadForwardBuffers:
    """Entry-aligned device buffers retained for the lifetime of captured graphs."""

    def __init__(self, capacity: int, entry_bytes: int, device: torch.device):
        self.capacity = capacity
        self.ids = torch.empty(capacity, dtype=torch.int64, device=device)
        self.count = torch.empty(1, dtype=torch.int32, device=device)
        # entry_gather packs the gathered rows at dst + i * entry_bytes.
        self._backing = torch.empty(
            capacity * entry_bytes + entry_bytes - 1, dtype=torch.uint8, device=device
        )
        self.staging = self._backing[-self._backing.data_ptr() % entry_bytes :]


class NpuEngramOffloadBackend:
    """Full-table A3/A5 lookup through the process-wide MemFabric pool."""

    def __init__(
        self,
        layout: EngramLayout,
        dim: int,
        layer_id: int,
        weight_dtype: torch.dtype = torch.float8_e4m3fn,
    ):
        layer_hash_index = layout.layer_ids.index(layer_id)
        self._layer_hash_index = layer_hash_index
        self._dim = dim
        self._n_hash_cols = (layout.max_ngram_size - 1) * layout.n_heads
        self._code_dtype = weight_dtype
        self._packed = is_npu_arch22()
        self._manager = get_engram_offload_manager(layout)
        self._table = self._manager.table(layer_hash_index)
        # Chunk ownership follows owner_ranks, not the physical pool rank.
        self.rows = self._table.rows if self._manager.owner_index is not None else 0
        self.row_start = (self._manager.owner_index or 0) * self._table.rows
        self._finalized = False
        self._buffers: Optional[_OffloadForwardBuffers] = None
        self._scale: Optional[torch.Tensor] = None
        self._mapped_bases: Optional[torch.Tensor] = None
        # Cross-layer async prefetch (prefetch()/gather() handshake).
        self._pending: Optional[tuple] = None

    def install_params(self, embed: nn.Module) -> None:
        """Install checkpoint loaders; codes are loaded directly into pool DRAM."""
        embed._derived_weight_cache_error = (
            "Online weight updates are not supported with MemFabric Engram offload; "
            "restart the service to load new weights."
        )
        device = torch.empty(0).device
        embed.rows = self.rows
        embed.row_start = self.row_start
        embed.weight = nn.Parameter(
            torch.empty(self.rows, self._dim, dtype=self._code_dtype, device="meta"),
            requires_grad=False,
        )
        embed.weight.weight_loader = self._load_weight_rows
        embed.scale = nn.Parameter(
            torch.empty(
                self.rows if self._packed else self._table.num_embeddings,
                self._dim // FP8_BLOCK_SIZE,
                dtype=torch.float8_e8m0fnu,
                device="meta" if self._packed else device,
            ),
            requires_grad=False,
        )
        embed.scale.weight_loader = self._load_scale_rows
        self._scale = embed.scale
        if self._packed:
            self._init_mapped_bases(device)
        logger.info(
            "[engram_offload] rank %d: layer %d OFFLOAD mode engaged "
            "(E=%d chunk_rows=%d entry=%dB block_off=%d; "
            "mapped=%s code_dtype=%s)",
            self._manager.rank,
            self._layer_hash_index,
            self._table.num_embeddings,
            self.rows,
            self._table.entry_bytes,
            self._table.block_offset,
            self._packed,
            self._code_dtype,
        )

    def _init_mapped_bases(self, device: torch.device) -> None:
        query = getattr(self._manager._entity, "get_mapped_pool", None)
        base, stride = query() if query is not None else (0, 0)
        if not base or stride != self._manager.slot:
            raise RuntimeError(
                "A3 Engram offload requires MemFabric mapped-pool support"
            )
        self._mapped_bases = torch.tensor(
            [
                base + rank * stride + self._table.block_offset
                for rank in self._manager.owner_ranks
            ],
            dtype=torch.int64,
            device=device,
        )

    def _load_weight_rows(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        if self._finalized:
            raise RuntimeError("Engram offload does not support online weight updates")
        expected = (self._table.num_embeddings, self._dim)
        if (
            loaded_weight.dtype != self._code_dtype
            or tuple(loaded_weight.shape) != expected
        ):
            raise ValueError(
                f"Engram checkpoint {loaded_weight.dtype} {tuple(loaded_weight.shape)} "
                f"does not match {self._code_dtype} {expected}"
            )
        rows = loaded_weight[self.row_start : self.row_start + self.rows]
        codes = self._table.pool_weight[:, : self._dim]
        codes[: rows.shape[0]].copy_(rows.view(torch.uint8))
        codes[rows.shape[0] :].zero_()

    def _load_scale_rows(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        if self._finalized:
            raise RuntimeError("Engram offload does not support online weight updates")
        expected = (self._table.num_embeddings, self._dim // FP8_BLOCK_SIZE)
        if (
            loaded_weight.dtype not in (torch.float8_e8m0fnu, torch.uint8)
            or tuple(loaded_weight.shape) != expected
        ):
            raise ValueError(
                "Engram checkpoint scales must match the E8M0 table layout"
            )
        scales = loaded_weight.view(torch.uint8)
        if self._packed:
            rows = scales[self.row_start : self.row_start + self.rows]
            target = self._table.pool_weight[:, self._dim :]
            target[: rows.shape[0]].copy_(rows)
            target[rows.shape[0] :].zero_()
        else:
            param.data.view(torch.uint8).copy_(scales)

    def finish_load(self, label: str) -> None:
        """Publish completed CPU writes before preparing graph metadata."""
        if self._finalized:
            return
        assert self._scale is not None, "install_params must run before finish_load"
        self._manager.finish_load(self._layer_hash_index)
        self._finalized = True
        logger.info(
            "[engram_offload] rank %d: %s pool chunk ready "
            "(%d rows x %dB @ slot off %d)",
            self._manager.rank,
            label,
            self.rows,
            self._table.entry_bytes,
            self._table.block_offset,
        )
        if self._mapped_bases is not None:
            return
        # Initialize the side streams outside graph capture; the manager
        # allocates them lazily, which is unsafe if first used by a capture.
        if envs.SGLANG_NPU_ENGRAM_OFFLOAD_PREFETCH.get():
            self._manager.prefetch_stream()
        if self.side_stream_enabled() and not (
            envs.SGLANG_NPU_ENGRAM_WKV_SHARE_GATHER_STREAM.get()
        ):
            self._manager.compute_stream()
        self._manager.prepare_owners(self._scale.device)
        # Captured graphs retain these addresses; include expanded MTP batches.
        chunked_prefill = get_schedule().chunked_prefill_size or 0
        decode_bs = get_exec().graph.cuda_graph_config.decode.max_bs or 0
        decode_width = max_speculative_num_draft_tokens() or 1
        max_tokens = max(chunked_prefill, decode_bs * decode_width, 0)
        if max_tokens:
            self._buffers = self._manager.make_buffers(
                max_tokens * self._n_hash_cols,
                self._table.entry_bytes,
                self._scale.device,
            )
            logger.info(
                "[engram_offload] rank %d: %s forward buffers pre-sized and "
                "frozen (capacity=%d ids for max %d tokens x %d cols)",
                self._manager.rank,
                label,
                self._buffers.capacity,
                max_tokens,
                self._n_hash_cols,
            )

    def _ensure_buffers(
        self, count: int, device: torch.device
    ) -> _OffloadForwardBuffers:
        buffers = self._buffers
        if buffers is None:
            if self._manager.aicpu and is_device_stream_capturing(device):
                raise RuntimeError(
                    "[engram_offload] AICPU buffers must be registered before graph capture"
                )
            self._buffers = self._manager.make_buffers(
                count, self._table.entry_bytes, device
            )
            return self._buffers
        if buffers.capacity >= count:
            return buffers
        if is_device_stream_capturing(device):
            raise RuntimeError(
                f"[engram_offload] frozen buffers (capacity {buffers.capacity}) "
                f"cannot serve a capture of {count} ids; preallocation "
                "undersized the graph batch (check chunked_prefill_size and "
                "the decode max batch size)"
            )
        if self._manager.aicpu:
            # Reuse the registered destination; oversized eager requests are chunked.
            return buffers
        # Eager allocations must not replace buffers referenced by existing graphs.
        logger.warning(
            "[engram_offload] rank %d: layer %d eager lookup of %d ids "
            "exceeds frozen capacity %d; using a throwaway buffer",
            self._manager.rank,
            self._layer_hash_index,
            count,
            buffers.capacity,
        )
        return _OffloadForwardBuffers(count, self._table.entry_bytes, device)

    def gather(self, indices: torch.Tensor) -> torch.Tensor:
        """indices [T, n_hash_cols] -> bf16 [T, n_hash_cols, head_dim]."""
        pending = self._pending
        self._pending = None
        if pending is not None:
            out, event, shape = pending
            if shape == tuple(indices.shape):
                stream = torch.npu.current_stream()
                stream.wait_event(event)
                # The tensor was allocated on the prefetch stream; tell the
                # allocator the consumer's stream so its block is not reused
                # under the kernels still reading it. During graph capture the
                # tensor comes from the capture pool, which tracks cross-stream
                # use itself.
                record = getattr(out, "record_stream", None)
                if record is not None and not is_device_stream_capturing(
                    indices.device
                ):
                    record(stream)
                return out
        return self._gather_now(indices)

    def prefetch(self, indices: torch.Tensor) -> bool:
        """Start this layer's host lookup on a side stream.

        ``entry_gather`` reads host DRAM through the MemFabric pool and only
        needs the hash ids, which the model has before layer 0. Running it on a
        dedicated stream lets one Engram layer's lookup hide under the dense
        layers in front of it. During graph capture the launch is captured into
        the decode graph (fork at the hash ids, join at the layer's gather), so
        the replay keeps the lookup off the main stream. Returns False when the
        normal inline path must run instead (empty batch, frozen-buffer
        overflow, mapped-base tables).
        """
        assert self._finalized, "engram offload rows are not flushed yet"
        self._pending = None
        if self._mapped_bases is not None:
            return False
        if indices.numel() == 0:
            return False
        buffers = self._buffers
        if buffers is None or indices.numel() > buffers.capacity:
            return False
        # During graph capture this launch is captured like any other: the
        # wait_stream below becomes the graph fork, the layer's gather() the
        # join, so the decode replay runs the lookup on the side stream with no
        # host involvement. The capacity guard above covers capture (buffers are
        # frozen before capture; growth during capture raises in
        # _ensure_buffers, which falls back to the inline gather).
        stream = self._manager.prefetch_stream()
        current = torch.npu.current_stream()
        if current == stream:
            # Already on the prefetch stream: the model moved the hash onto
            # it and chains this launch behind the hash kernel inside its
            # stream context, so the ordering is implicit and there is
            # nothing to fork from. The layer's gather() still joins through
            # the recorded event below.
            out = self._gather_now(indices)
            event = stream.record_event()
            self._pending = (out, event, tuple(indices.shape))
            return True
        # The hash ids come from the main stream (they may be a fresh slice).
        stream.wait_stream(current)
        with torch.npu.stream(stream):
            out = self._gather_now(indices)
            event = stream.record_event()
        self._pending = (out, event, tuple(indices.shape))
        return True

    def prefetch_stream(self) -> torch.npu.Stream:
        """The shared side stream, which the model also hashes on.

        Exposed so the model can run the engram hash kernel ahead of the
        layer gathers on the same stream. A prefetch() called
        from inside that stream context takes the on-stream branch above.
        """
        return self._manager.prefetch_stream()

    def side_stream_enabled(self) -> bool:
        return (
            self._manager.local_mte
            and self._mapped_bases is None
            and envs.SGLANG_NPU_ENGRAM_OFFLOAD_PREFETCH.get()
            and envs.SGLANG_NPU_ENGRAM_WKV_SIDE_STREAM.get()
        )

    def project_prefetched(self, project):
        """Transfer ownership of the pending gather to the WKV stream."""
        if self._pending is None or not self.side_stream_enabled():
            return None
        rows, ready, shape = self._pending
        self._pending = None
        gather = self.prefetch_stream()
        stream = (
            gather
            if envs.SGLANG_NPU_ENGRAM_WKV_SHARE_GATHER_STREAM.get()
            else self._manager.compute_stream()
        )
        keepalive = None
        if stream != gather:
            stream.wait_event(ready)
            if is_device_stream_capturing(rows.device):
                # The NPU graph pool can reuse this block for the next gather
                # while WKV is still reading it. Keep it until the join.
                keepalive = rows
            else:
                rows.record_stream(stream)
        with torch.npu.stream(stream):
            kv = project(rows.flatten(-2))
            return kv, stream.record_event(), shape, keepalive

    def _gather_now(self, indices: torch.Tensor) -> torch.Tensor:
        assert self._finalized, "engram offload rows are not flushed yet"
        if self._mapped_bases is not None:
            from sgl_kernel_npu.operators.embedding import mapped_engram_gather

            return mapped_engram_gather(
                self._mapped_bases,
                indices,
                self._table.rows,
                self._table.num_embeddings,
                self._dim,
                FP8_BLOCK_SIZE,
                self._code_dtype == torch.float8_e4m3fn,
                impl="triton",
            )
        num_tokens, num_cols = indices.shape
        count = indices.numel()
        if count == 0:
            # An idle DP batch must not freeze a zero-capacity buffer.
            return torch.empty(
                num_tokens,
                num_cols,
                self._dim,
                dtype=torch.bfloat16,
                device=indices.device,
            )
        buffers = self._ensure_buffers(count, indices.device)
        if count > buffers.capacity:
            return torch.cat(
                [
                    self._gather_now(chunk)
                    for chunk in indices.split(buffers.capacity // num_cols)
                ],
                dim=0,
            )
        # Layer IDs are a strided [T, L, H] slice; preserve [T, H] for copy_.
        encoded = self._manager.encode_ids(indices, self._table)
        buffers.ids[:count].view(indices.shape).copy_(encoded)
        buffers.count.fill_(count)
        ret = self._manager.entry_gather(
            buffers.staging,
            buffers.ids,
            buffers.count,
            indices.device,
        )
        if ret != 0:
            raise RuntimeError(f"[engram_offload] entry_gather failed with code {ret}")
        staged = buffers.staging[: count * self._table.entry_bytes]
        # A5 has no E8M0 cast; use the device-table path's byte decoder.
        rows = (
            staged.view(self._code_dtype)
            .reshape(num_tokens, num_cols, self._dim)
            .float()
            .unflatten(-1, (-1, FP8_BLOCK_SIZE))
        )
        scales = _e8m0_to_float(self._scale.view(torch.uint8)[indices]).unsqueeze(-1)
        return (rows * scales).flatten(-2).to(torch.bfloat16)
