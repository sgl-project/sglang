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
from sglang.srt.hardware_backend.npu.utils import is_npu_arch22
from sglang.srt.layers.engram import EngramLayout, _e8m0_to_float
from sglang.srt.model_executor.forward_mode import ForwardMode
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
        self.aicpu = aicpu
        self._lookup_stream = None
        self._registered_buffers: list[torch.Tensor] = []

    def lookup_stream(self, device: torch.device):
        """One native AICPU execution stream for the entire pool's lifetime."""
        assert self.aicpu
        if self._lookup_stream is None:
            if is_device_stream_capturing(device):
                raise RuntimeError(
                    "[engram_offload] AICPU stream must be created before graph capture"
                )
            self._lookup_stream = torch.npu.Stream(device=device)
        return self._lookup_stream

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
    pool = get_exec().offload.engram_config.pool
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
        entity, world, rank, slot, tables, owner_ranks, aicpu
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
        self, layout: EngramLayout, dim: int, layer_id: int, storage: dict | None = None
    ):
        layer_hash_index = layout.layer_ids.index(layer_id)
        self._layer_hash_index = layer_hash_index
        self._dim = dim
        self._n_hash_cols = (layout.max_ngram_size - 1) * layout.n_heads
        self._code_dtype = torch.int8 if storage is not None else torch.float8_e4m3fn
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

    @property
    def supports_prefetch(self) -> bool:
        """A5 host lookups have no TP collectives and can run ahead of layers."""
        return not self._packed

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
        self._manager.prepare_owners(self._scale.device)
        if self._manager.aicpu:
            self._manager.lookup_stream(self._scale.device)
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
        assert self._finalized, "engram offload rows are not flushed yet"
        if not self._manager.aicpu or indices.numel() == 0:
            return self._gather_on_current_stream(indices)
        # Native RDMA queue/notify state is bound to one execution stream. Both
        # inline prefill and decode prefetch (including graph capture) use it.
        stream = self._manager.lookup_stream(indices.device)
        caller = torch.npu.current_stream(indices.device)
        if caller == stream:
            return self._gather_on_current_stream(indices)
        stream.wait_stream(caller)
        indices.record_stream(stream)
        try:
            with torch.npu.stream(stream):
                rows = self._gather_on_current_stream(indices)
                rows.record_stream(caller)
                return rows
        finally:
            # Device-side join, not a host synchronize. It also retires partial
            # submissions on failure before a caller can reuse staging buffers.
            caller.wait_stream(stream)

    def _gather_on_current_stream(self, indices: torch.Tensor) -> torch.Tensor:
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
                    self._gather_on_current_stream(chunk)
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


@dataclass
class PrefetchedEngramRows:
    rows: torch.Tensor
    ready: torch.npu.Event

    def wait(self) -> torch.Tensor:
        stream = torch.npu.current_stream()
        stream.wait_event(self.ready)
        # The allocation belongs to the producer stream. Keep it alive until the
        # consumer's projection has finished, including eager allocator reuse.
        self.rows.record_stream(stream)
        return self.rows


class NpuEngramPrefetch:
    """One hash/history update per step, with a separate ready event per layer.

    Model forwards on a rank must remain serialized, as required by the existing
    shared history and offload staging buffers. All ready events are joined by
    their consumers before the forward returns. Events/stream are created before
    graph capture; capture records both the fork and each consumer join.
    """

    @classmethod
    def maybe_create(cls, hasher, layers):
        layers = [(index, engram) for index, engram in layers if engram is not None]
        if hasher is None or not layers:
            return None
        for layer_id, engram in layers:
            backend = getattr(engram.embed, "_offload_backend", None)
            if not getattr(backend, "supports_prefetch", False):
                # In particular, never reorder a lookup containing TP collectives.
                logger.debug(
                    "NPU Engram layer %d has no eligible host table; "
                    "keeping inline lookup",
                    layer_id,
                )
                return None
        return cls(hasher, layers)

    def __init__(self, hasher, layers):
        self._hasher = hasher
        self._layers = layers
        self._stream = torch.npu.Stream()
        self._inputs_ready = torch.npu.Event()
        self._ready = {index: torch.npu.Event() for index, _ in layers}
        logger.info(
            "NPU Engram prefill/decode prefetch enabled for layers %s",
            [index for index, _ in layers],
        )

    def prefetch(self, input_ids, forward_batch, *, cp_active=False):
        mode = forward_batch.forward_mode
        if (
            mode not in (ForwardMode.DECODE, ForwardMode.EXTEND, ForwardMode.MIXED)
            or cp_active
            or input_ids.shape[0] == 0
        ):
            return None
        current_stream = torch.npu.current_stream()
        self._inputs_ready.record(current_stream)
        self._stream.wait_event(self._inputs_ready)
        # Inputs may be temporary tensors owned by the main stream. History and
        # hash parameters are persistent model buffers; the fork orders writes
        # from prefill/verify or slot reuse before this step reads them.
        inputs = (
            input_ids,
            forward_batch.positions,
            forward_batch.req_pool_indices,
            forward_batch.out_cache_loc,
        )
        if mode != ForwardMode.DECODE:
            inputs += (
                forward_batch.extend_seq_lens,
                forward_batch.extend_start_loc,
                forward_batch.engram_history,
            )
        for tensor in inputs:
            if tensor is not None:
                tensor.record_stream(self._stream)
        pending = {}
        try:
            with torch.npu.stream(self._stream):
                hash_ids = self._hasher(input_ids, forward_batch)
                for index, engram in self._layers:
                    rows = engram.embed_rows(
                        hash_ids[:, engram.layer_hash_index], forward_batch, False
                    )
                    ready = self._ready[index]
                    ready.record(self._stream)
                    pending[index] = PrefetchedEngramRows(rows, ready)
        except BaseException:
            current_stream.wait_stream(self._stream)
            raise
        return pending
