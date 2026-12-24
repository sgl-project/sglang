# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""KV pools striped at logical-page granularity across a shard group.

Per-layer pool tensors keep the stock shape and size — identical rows on every
rank; only the written rows differ: each rank persists the rows it owns under
the pure placement bijection (``mem_cache/page_interleave.py``).

Central consequence for the forward pass: during a sharded prefill, extend
attention never reads the KV pool — a rank's pool holds only its stripe of
the prefix *and* of the current chunk. Attention reads a per-layer assembled
scratch slot laid out ``[prefix region | chunk region | trash page]``:

- The prefix is allgathered from the shard group into the slot one layer
  ahead, off the compute stream. Under rotated owner-classed allocation the
  owners of a cached prefix's pages are exactly cyclic, so per-rank owned
  counts differ by <= 1: each rank packs its own prefix pages in local-page
  order, padded to ``ceil(prefix_pages / N)`` pages with the (never
  referenced) trash page, into its block of the slot on a dedicated side
  stream — a *regular* in-place allgather, owner-major output, no reorder
  pass.
- Multicast gather (single-node shard groups on GPUs with CUDA multicast):
  both slots are carved out of one PyTorch symmetric-memory buffer, and
  ``MulticastAllGather`` copies each rank's block to its place on every rank
  through the buffer's multicast mapping. The pool's ``TransferChain`` issues
  copy-engine chunks (zero SMs) behind the NVLink transfer gate, so a foreground
  ``paused_background_transfers(Link.NVLINK)`` bracket stops the gather at
  the next chunk boundary. Every rank carves the same offsets, because a
  multicast copy lands at the same offset in every rank's buffer.
  Otherwise the prefix is NCCL-allgathered on the side stream, with a
  dedicated ``PyNcclCommunicator``.
- The chunk region is staged locally on the compute stream where the write
  path already holds the full chunk (GQA CP allgathers K/V before the pool
  write; MLA latent is replicated across the shard group at write time).
- The trash page absorbs padded/dummy locations (the reserved logical pages
  covering loc < N*ps, and any location outside the current batch's plan).

Scratch addressing goes through a per-batch ``logical page -> scratch
page`` lookup (``_page_pos``, one int32 per logical page, rebuilt in
``begin_shard_extend``): purely local, mirrored by construction, and valid
for any consumer index vector (attention page tables, MLA prefix
``kv_indices``), not just whole-prefix position arithmetic.

Layer-ahead pipelining needs no model changes: acquiring layer ``l``'s slot
for reading kicks layer ``l+1``'s gather. Reads happen in SPMD lockstep on
every rank, so the collective order is symmetric by construction.
"""

from __future__ import annotations

import logging
import math
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
import torch

from sglang.kernels.ops.attention.dsa.dequant_k_cache import (
    dequantize_k_cache_paged_dsa,
)
from sglang.kernels.ops.kvcache import dsa_index_k_cache
from sglang.kernels.ops.kvcache.kvcache import can_use_store_cache
from sglang.kernels.ops.kvcache.mla_buffer import (
    get_mla_kv_buffer_triton,
    set_mla_kv_buffer_triton,
)
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.distributed.device_communicators.gated_transfer import (
    Link,
    TransferChain,
)
from sglang.srt.distributed.device_communicators.multicast_all_gather import (
    MulticastAllGather,
    MulticastUnavailableError,
    has_multicast_support,
)
from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
from sglang.srt.distributed.parallel_state import in_the_same_node_as
from sglang.srt.environ import envs
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache import page_interleave
from sglang.srt.mem_cache.index_key_cache import IndexKeyCache
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    MHATokenToKVPool,
    MLATokenToKVPool,
    unwrap_write_loc,
)
from sglang.srt.utils import ceil_div, is_cuda
from sglang.srt.utils.common import ceil_align

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.mem_cache.page_interleave import PageShardSpec

logger = logging.getLogger(__name__)

# (shape, dtype) of one scratch tensor.
_TensorSpec = Tuple[Tuple[int, ...], torch.dtype]

_NUM_SCRATCH_SLOTS = 2
# Every slot tensor starts on a 4 KiB boundary of the symmetric buffer.
_SCRATCH_ALIGN_BYTES = 4096


def _multicast_gather_supported(
    *,
    memory_saver_enabled: bool,
    custom_mem_pool,
    shard_group: GroupCoordinator,
    device: torch.device,
) -> bool:
    """Collective over ``shard_group``: every rank returns the same verdict."""
    # Symmetric memory sits outside both the memory-saver region and a custom
    # mem pool, so either one keeps the torch-allocated scratch.
    if (
        memory_saver_enabled
        or custom_mem_pool is not None
        or not is_cuda()
        or not has_multicast_support(device)
    ):
        return False
    # A multicast mapping spans one NVLink domain; only single-node shard
    # groups are verified.
    return all(in_the_same_node_as(shard_group.cpu_group, source_rank=0))


def _symmetric_scratch_layout(
    specs: Dict[str, _TensorSpec], num_slots: int
) -> Tuple[List[Dict[str, int]], int]:
    """Byte offset of every slot tensor in one buffer, and the buffer size.

    Depends only on ``specs``, so it is identical on every rank.
    """
    offsets = []
    nbytes = 0
    for _ in range(num_slots):
        slot_offsets = {}
        for name, (shape, dtype) in specs.items():
            slot_offsets[name] = nbytes
            nbytes += ceil_align(
                math.prod(shape) * dtype.itemsize, _SCRATCH_ALIGN_BYTES
            )
        offsets.append(slot_offsets)
    return offsets, nbytes


def _view_bytes(
    buf: torch.Tensor, offset: int, shape: Tuple[int, ...], dtype: torch.dtype
) -> torch.Tensor:
    nbytes = math.prod(shape) * dtype.itemsize
    return buf[offset : offset + nbytes].view(dtype).view(shape)


def _store_local_rows(dst: torch.Tensor, rows: torch.Tensor, src: torch.Tensor) -> None:
    """Scatter whole rows without writing the reserved padding row."""
    if rows.is_cuda:
        # With no separate RoPE tensor the MLA kernel copies a flat row and
        # skips index 0. Plain dst[rows] = src would race with gather padding.
        flat = src.flatten(1)
        if flat.stride(1) != 1:
            flat = flat.contiguous()
        set_mla_kv_buffer_triton(dst, rows, flat, None)
    else:
        owned = rows != 0
        dst[rows[owned]] = src[owned]


def _current_stream(pool):
    device_index = getattr(pool, "_device_index", None)
    if device_index is not None:
        return pool.device_module.current_stream(device_index)
    return pool.device_module.current_stream()


def _get_coord_plan_buffer(
    pool, n_total: int, device: torch.device
) -> Tuple[torch.Tensor, Optional[torch.cuda.Event]]:
    """Return a contiguous host buffer for ragged page coordinates.

    On CUDA, reuse a small pool of pinned buffers guarded by copy-completion
    events so overlapping batches avoid per-batch host pinning and syncs.
    """
    if device.type != "cuda":
        return torch.empty((2, n_total), dtype=torch.int64), None
    slots = getattr(pool, "_coord_plan_slots", None)
    if slots is None:
        slots = []
        pool._coord_plan_slots = slots
    needed = 2 * n_total
    for i, (host, copied) in enumerate(slots):
        if copied.query():
            if host.numel() < needed:
                host = torch.empty((needed,), dtype=torch.int64, pin_memory=True)
                slots[i] = (host, copied)
            return host[:needed].view(2, n_total), copied
    capacity = max(needed, max((h.numel() for h, _ in slots), default=0))
    host = torch.empty((capacity,), dtype=torch.int64, pin_memory=True)
    copied = torch.cuda.Event()
    if len(slots) < 4:
        slots.append((host, copied))
    return host[:needed].view(2, n_total), copied


def _build_ragged_page_coords(
    prefix_counts: List[int],
    chunk_counts: List[int],
    n_prefix: int,
    n_chunk: int,
    page_size: int,
    row_out: np.ndarray,
    col_out: np.ndarray,
) -> None:
    """Populate batch row and token column coordinates for prefix then chunk pages."""
    batch_idx = np.arange(len(prefix_counts), dtype=np.int64)
    p_arr = np.asarray(prefix_counts, dtype=np.int64)
    if n_prefix:
        p_rows = np.repeat(batch_idx, p_arr)
        p_starts = np.cumsum(p_arr) - p_arr
        row_out[:n_prefix] = p_rows
        col_out[:n_prefix] = (
            np.arange(n_prefix, dtype=np.int64) - p_starts[p_rows]
        ) * page_size
    if n_chunk:
        c_arr = np.asarray(chunk_counts, dtype=np.int64)
        c_rows = np.repeat(batch_idx, c_arr)
        c_starts = np.cumsum(c_arr) - c_arr
        row_out[n_prefix:] = c_rows
        col_out[n_prefix:] = (
            p_arr[c_rows] + (np.arange(n_chunk, dtype=np.int64) - c_starts[c_rows])
        ) * page_size


def _run_prefetch_body(pool, local_layer: int, slot: _ScratchSlot) -> None:
    if pool.layer_transfer_counter is not None:
        # HiCache loads this layer's rows on its own stream, and the gather
        # bypasses the waiting base getters.
        pool.layer_transfer_counter.wait_until(local_layer)
    pairs = pool._gather_pairs(local_layer)
    if pairs:
        # Enter communicator state once per layer across all tensor pairs.
        comm_ctx = (
            nullcontext()
            if pool._multicast_gather is not None
            else pool.kv_gather_comm.change_state(enable=True)
        )
        with comm_ctx:
            for pool_buf, name in pairs:
                send_rows = pool._gather_send_rows(name)
                block = send_rows.numel()
                output = slot.tensors[name][: pool.shard_size * block]
                send = output[pool.shard_rank * block : (pool.shard_rank + 1) * block]
                torch.index_select(pool_buf, 0, send_rows, out=send)
                if pool._multicast_gather is not None:
                    # Copy-engine chunks on the gather's chain, after the pack.
                    slot.ticket = pool._multicast_gather.run(
                        send, output=output, after=pool.kv_gather_stream
                    )
                else:
                    # In-place regular allgather: send is exactly the rank's
                    # block of the output, every rank contributes `block` rows.
                    pool.kv_gather_comm.all_gather(output, send)
    if pool._multicast_gather is None:
        slot.ready.record(pool.kv_gather_stream)


class _ScratchSlot:
    """One half of the double buffer: scratch tensors + ready event (the
    NCCL gather) or the ticket of its last multicast gather.

    ``resident_key`` identifies what the slot currently holds — ``(layer_id,
    epoch)`` — so repeated reads of the same layer skip the re-gather and a
    new batch (epoch bump) retires stale residency without any invalidation
    walk.
    """

    def __init__(self, tensors: Dict[str, torch.Tensor], device_module):
        self.tensors = tensors
        self.ready = device_module.Event()
        self.ticket: Optional[int] = None
        self.resident_key: Optional[Tuple[int, int]] = None
        # Remember the last acquired layer-epoch and stream so paired K/V or
        # DSA getters on the same stream skip duplicate waits and prefetches.
        self.acquired_key: Optional[Tuple[int, int]] = None
        self.acquired_stream = None


class PageInterleaveKVPoolMixin:
    """Shard-generic state and mechanics; mixed into concrete pools below.

    Subclasses call ``_init_page_shard_state`` after the base pool has created
    its buffers, and implement ``_scratch_tensor_specs`` (per-slot tensor
    shapes and dtypes) and ``_gather_pairs`` (pool buffer -> scratch tensor
    pairs of one layer).
    """

    # ---- init ---------------------------------------------------------------

    def _init_page_shard_state(
        self, shard_spec: PageShardSpec, shard_group: GroupCoordinator
    ):
        spec = shard_spec
        assert spec.shard_size > 1, "page-interleave sharding needs shard_size > 1"
        assert spec.shard_size == shard_group.world_size
        assert spec.shard_rank == shard_group.rank_in_group
        assert spec.page_size == self.page_size
        # The batch's prefix region is split into equal per-rank gather
        # blocks, so it must be a multiple of the full-group span. The chunk
        # region is per-page; admission checks both regions against this spec.
        assert spec.max_prefix_tokens % spec.logical_page_size == 0
        assert spec.chunk_tokens % spec.page_size == 0

        self.shard_spec = spec
        self.shard_group = shard_group
        self.placement = page_interleave.PageInterleavePlacement(spec)
        self.shard_rank = spec.shard_rank
        self.shard_size = spec.shard_size
        self.device_module = torch.get_device_module(self.device)
        storage_device = torch.device(self.device)
        if self.device_module is torch.cuda:
            self._device_index: Optional[int] = (
                storage_device.index
                if storage_device.index is not None
                else torch.cuda.current_device()
            )
            self._use_cuda_fast_stream = True
        elif hasattr(self.device_module, "current_device"):
            self._device_index = (
                storage_device.index
                if storage_device.index is not None
                else self.device_module.current_device()
            )
            self._use_cuda_fast_stream = False
        else:
            self._device_index = None
            self._use_cuda_fast_stream = False

        # Check the pool's storage device before probing its shard group.
        multicast_device = None
        if torch.device(self.device).type == "cuda":
            device = torch.device(self.device)
            if device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            if _multicast_gather_supported(
                memory_saver_enabled=self.memory_saver_adapter.enabled,
                custom_mem_pool=self.custom_mem_pool,
                shard_group=shard_group,
                device=device,
            ):
                multicast_device = device
        # Packs this rank's block off the compute stream (and runs the NCCL
        # gather without multicast).
        self.kv_gather_stream = self.device_module.Stream()

        # Scratch: [prefix | chunk | trash page], double-buffered.
        scratch_rows = spec.scratch_rows
        self._chunk_base = spec.max_prefix_tokens
        self._trash_base = spec.max_prefix_tokens + spec.chunk_tokens
        # Set when the scratch is mapped for multicast on every rank.
        self._multicast_gather: Optional[MulticastAllGather] = None
        slot_tensors = self._alloc_scratch(scratch_rows, multicast_device)
        self._slots = [
            _ScratchSlot(tensors, self.device_module) for tensors in slot_tensors
        ]
        # Otherwise a dedicated communicator, so the layer-ahead gathers never
        # interleave with the group's main collectives.
        self.kv_gather_comm: Optional[PyNcclCommunicator] = None
        if self._multicast_gather is None:
            self.kv_gather_comm = PyNcclCommunicator(
                group=shard_group.cpu_group, device=shard_group.device
            )
            if not self.kv_gather_comm.available:
                raise RuntimeError(
                    "Page-interleave KV cache requires an available PyNccl "
                    "communicator."
                )
        with self._torch_alloc_context():
            # Per-batch absolute scratch-page index of every logical page.
            # Unplanned pages initially target the trash page. Logical page
            # ids run [0, N * (size/ps + 1)) — N per physical page of one
            # rank's pool incl. the reserved padded page.
            self._page_pos = torch.full(
                (spec.shard_size * (self.size // spec.page_size + 2),),
                self._trash_base // spec.page_size,
                dtype=torch.int32,
                device=self.device,
            )

        self._epoch = 0
        self._shard_extend_active = False
        self._block_pages = 0
        # Strictly larger than any local physical page id: the owner-major
        # sort key of logical page l is (l % N) * stride + l // N.
        self._local_page_stride = self.size // spec.page_size + 2
        self._debug_plan_checks = envs.SGLANG_DEBUG_MEMORY_POOL.get()
        self._send_pages: Optional[torch.Tensor] = None
        self._send_rows: Optional[torch.Tensor] = None
        self._write_plan_key = None
        self._write_plan: Optional[torch.Tensor] = None
        self._translate_cache: Dict[Tuple[int, int], torch.Tensor] = {}
        self._page_offsets = torch.arange(
            spec.page_size, dtype=torch.int64, device=self.device
        )
        self._chunk_pos_slots = torch.arange(
            self._chunk_base // spec.page_size,
            self._trash_base // spec.page_size,
            dtype=torch.int32,
            device=self.device,
        )
        init_coord_pages = (
            spec.max_prefix_tokens + spec.chunk_tokens
        ) // spec.page_size
        if self._use_cuda_fast_stream and init_coord_pages > 0:
            self._coord_plan_slots: List[Tuple[torch.Tensor, torch.cuda.Event]] = [
                (
                    torch.empty(
                        (2 * init_coord_pages,), dtype=torch.int64, pin_memory=True
                    ),
                    torch.cuda.Event(),
                )
                for _ in range(2)
            ]
        else:
            self._coord_plan_slots = []

        scratch_bytes = sum(
            tensor.numel() * tensor.element_size()
            for slot in self._slots
            for tensor in slot.tensors.values()
        )
        logger.info(
            "Page-interleave KV sharding enabled: shard_rank=%d shard_size=%d "
            "page_size=%d prefix_tokens=%d chunk_tokens=%d scratch_rows=%d x2 "
            "(%.2f MiB per rank, charged against the KV budget), "
            "prefix gather=%s. "
            "Batch admission is limited by this scratch capacity.",
            self.shard_rank,
            self.shard_size,
            spec.page_size,
            spec.max_prefix_tokens,
            spec.chunk_tokens,
            scratch_rows,
            scratch_bytes / (1024 * 1024),
            "multicast" if self._multicast_gather is not None else "NCCL",
        )

    @contextmanager
    def _torch_alloc_context(self):
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            with (
                torch.cuda.use_mem_pool(self.custom_mem_pool)
                if self.custom_mem_pool
                else nullcontext()
            ):
                yield

    def _alloc_scratch(
        self, rows: int, multicast_device: Optional[torch.device]
    ) -> List[Dict[str, torch.Tensor]]:
        """Every slot's tensors: in one symmetric buffer on
        ``multicast_device`` (collective over the shard group), else torch
        tensors."""
        specs = self._scratch_tensor_specs(rows)
        if multicast_device is not None:
            return self._alloc_multicast_scratch(specs, multicast_device)
        with self._torch_alloc_context():
            return [
                {
                    name: torch.zeros(shape, dtype=dtype, device=self.device)
                    for name, (shape, dtype) in specs.items()
                }
                for _ in range(_NUM_SCRATCH_SLOTS)
            ]

    def _alloc_multicast_scratch(
        self, specs: Dict[str, _TensorSpec], device: torch.device
    ) -> List[Dict[str, torch.Tensor]]:
        from torch.distributed import _symmetric_memory as symm_mem

        offsets, nbytes = _symmetric_scratch_layout(specs, num_slots=_NUM_SCRATCH_SLOTS)
        buf = symm_mem.empty(nbytes, dtype=torch.uint8, device=device)
        buf.zero_()
        slots = [
            {
                name: _view_bytes(
                    buf, offset=slot_offsets[name], shape=shape, dtype=dtype
                )
                for name, (shape, dtype) in specs.items()
            }
            for slot_offsets in offsets
        ]
        with torch.cuda.device(device):
            chain = TransferChain(Link.NVLINK)
        try:
            # Named by the cpu_group, like the other symmetric-memory users.
            self._multicast_gather = MulticastAllGather(
                self.shard_group.cpu_group, buf, chain
            )
        except MulticastUnavailableError as error:
            # Raised on every rank alike; the chain stays idle.
            logger.warning(
                "The KV-shard gather scratch has no multicast mapping on every "
                "rank (%s); the prefix allgather falls back to NCCL SM kernels.",
                error,
            )
        return slots

    def set_kv_buffer_prefix_valid(self, *args, **kwargs):
        raise NotImplementedError(
            "prefix-valid commit is unsupported under logical-page KV sharding "
            "(it writes pool rows directly, bypassing the ownership filter)"
        )

    # ---- subclass hooks -------------------------------------------------------

    def _scratch_tensor_specs(self, rows: int) -> Dict[str, _TensorSpec]:
        raise NotImplementedError

    def _gather_pairs(self, local_layer: int) -> List[Tuple[torch.Tensor, str]]:
        """(pool buffer of ``local_layer``, scratch tensor name) pairs."""
        raise NotImplementedError

    def _gather_send_rows(self, name: str) -> torch.Tensor:
        """Source indices in a gather pair's first dimension (tokens by default)."""
        return self._send_rows

    # ---- per-batch plan -------------------------------------------------------

    def begin_shard_extend(
        self,
        req_to_token: torch.Tensor,
        req_pool_indices: torch.Tensor,
        prefix_lens_cpu: List[int],
        seq_lens_cpu: List[int],
    ) -> None:
        """Capture the batch's gather plan and kick the first layer's gather.

        Called once per scheduled extend batch, at attention-metadata build
        time (after ``req_to_token`` holds the batch's allocation). All inputs
        are mirrored across ranks, so every rank derives the identical plan.
        """
        spec = self.shard_spec
        ps, shard_size = spec.page_size, spec.shard_size

        # Per-request page samples. One logical page per position-page
        # (whole-page draws + ps-aligned chunk starts), so stride-ps sampling
        # enumerates each request's pages in position order — no run
        # collapsing. block_pages (the padded allgather block) is the
        # sync-free host bound sum_i ceil(K_i / N): each request's prefix is
        # ONE cyclic rotation run (graft-declined inserts + per-request
        # bases), so a rank owns at most ceil(K_i / N) of its pages, and the
        # cross-request dedup below only shrinks per-rank counts.
        # Gather only page starts in one batch. Indexing a row with a single
        # device scalar would synchronize the forward stream per request.
        if isinstance(prefix_lens_cpu, torch.Tensor):
            prefix_list = prefix_lens_cpu.tolist()
        else:
            prefix_list = [int(x) for x in prefix_lens_cpu]
        if isinstance(seq_lens_cpu, torch.Tensor):
            seq_list = seq_lens_cpu.tolist()
        else:
            seq_list = [int(x) for x in seq_lens_cpu]

        prefix_counts: List[int] = []
        chunk_counts: List[int] = []
        block_pages = 0
        n_prefix = 0
        n_chunk = 0
        for prefix_len, seq_len in zip(prefix_list, seq_list):
            assert prefix_len % ps == 0, (
                f"sharded prefill requires physical-page-aligned prefixes "
                f"(the radix-tree match quantum), got prefix_len="
                f"{prefix_len}, page_size={ps}"
            )
            prefix_end = prefix_len // ps
            chunk_cnt = (
                ceil_div(seq_len, ps) - prefix_end if seq_len > prefix_len else 0
            )
            prefix_counts.append(prefix_end)
            chunk_counts.append(chunk_cnt)
            if prefix_end:
                block_pages += ceil_div(prefix_end, shard_size)
                n_prefix += prefix_end
            if chunk_cnt:
                n_chunk += chunk_cnt

        n_prefix_slots = shard_size * block_pages
        assert n_prefix_slots * ps <= spec.max_prefix_tokens, (
            f"prefix ({n_prefix} samples, padded gather span "
            f"{n_prefix_slots * ps} tokens) exceeds the scratch prefix "
            f"capacity ({spec.max_prefix_tokens}) — the PrefillAdder scratch "
            f"reservation should have deferred this batch"
        )
        assert n_chunk * ps <= spec.chunk_tokens, (
            f"chunk ({n_chunk * ps} tokens) exceeds the scratch chunk "
            f"capacity ({spec.chunk_tokens})"
        )

        # Sample only active prefix and chunk page starts rather than a
        # rectangular slice up to max_len, avoiding work and temporary memory
        # amplification on mixed long and short batches.
        n_total = n_prefix + n_chunk
        if n_total:
            coords_host, copied = _get_coord_plan_buffer(
                self, n_total, req_to_token.device
            )
            row_np, col_np = coords_host.numpy()
            _build_ragged_page_coords(
                prefix_counts, chunk_counts, n_prefix, n_chunk, ps, row_np, col_np
            )
            if coords_host.is_pinned():
                coords = coords_host.to(req_to_token.device, non_blocking=True)
                if copied is not None:
                    copied.record(_current_stream(self))
            else:
                coords = coords_host.to(req_to_token.device)
            if req_pool_indices.device != req_to_token.device:
                req_pool_indices = req_pool_indices.to(req_to_token.device)
            all_pages = (
                req_to_token[req_pool_indices[coords[0]], coords[1]].long() // ps
            )
            prefix_pages = all_pages[:n_prefix]
            chunk_pages = all_pages[n_prefix:]
            if self._debug_plan_checks and n_prefix:
                # Owner-congruence: each request's prefix owners must be
                # exactly cyclic — the block bound above relies on it. A
                # broken rotation would overflow a rank's block and the
                # translation would silently address the wrong scratch
                # rows. Fail loud instead (debug mode syncs).
                offset = 0
                for i, prefix_end in enumerate(prefix_counts):
                    if not prefix_end:
                        continue
                    pages_i = prefix_pages[offset : offset + prefix_end]
                    offset += prefix_end
                    owners = pages_i % shard_size
                    expected = (
                        int(owners[0])
                        + torch.arange(
                            prefix_end, dtype=torch.int64, device=self.device
                        )
                    ) % shard_size
                    assert torch.equal(owners, expected), (
                        f"sharded prefix owners of request {i} are not "
                        f"cyclic — rotation base out of sync "
                        f"(owners[:16]={owners[:16].tolist()})"
                    )
        else:
            empty = torch.empty((0,), dtype=torch.int64, device=self.device)
            prefix_pages = empty
            chunk_pages = empty

        self._page_pos.fill_(self._trash_base // ps)
        if n_prefix:
            # Owner-major slot assignment: sort the batch's sampled pages by
            # (owner, local page) so rank r's pages are contiguous at
            # r * block_pages in local-page order — the same order rank r
            # packs its send block below, on every rank (mirrored).
            owners = prefix_pages % shard_size
            local_pages = prefix_pages // shard_size
            keys, order = torch.sort(owners * self._local_page_stride + local_pages)
            sorted_pages = prefix_pages[order]
            sorted_owners = owners[order]
            # Only the first copy advances the slot. All copies write the
            # same slot, without reading a unique-page count back to the host.
            first = torch.ones_like(keys, dtype=torch.bool)
            first[1:] = keys[1:] != keys[:-1]
            first_i64 = first.long()
            counts = keys.new_zeros(shard_size)
            counts.scatter_add_(0, sorted_owners, first_i64)
            torch._assert_async(counts.max() <= block_pages)
            starts = torch.cumsum(counts, 0) - counts
            within = torch.cumsum(first_i64, 0) - 1 - starts[sorted_owners]
            self._page_pos[sorted_pages] = (sorted_owners * block_pages + within).to(
                torch.int32
            )
        if n_chunk:
            chunk_slots = getattr(self, "_chunk_pos_slots", None)
            if chunk_slots is not None and n_chunk <= chunk_slots.numel():
                self._page_pos[chunk_pages] = chunk_slots[:n_chunk]
            else:
                self._page_pos[chunk_pages] = torch.arange(
                    self._chunk_base // ps,
                    self._chunk_base // ps + n_chunk,
                    dtype=torch.int32,
                    device=self.device,
                )

        self._epoch += 1
        self._block_pages = block_pages
        self._shard_extend_active = True
        self._translate_cache.clear()
        if block_pages:
            # This rank's owned pages in slot order (already local-sorted) —
            # logical page l is its local physical page l // N — padded to
            # the regular allgather block with the reserved trash page
            # (local page 0), whose rows the plan never references.
            owned = (sorted_owners == self.shard_rank) & first
            indices = torch.nonzero_static(owned, size=block_pages).flatten()
            self._send_pages = torch.where(
                indices >= 0, sorted_pages[indices] // shard_size, 0
            )
            page_offsets = getattr(self, "_page_offsets", None)
            if page_offsets is None:
                page_offsets = torch.arange(ps, dtype=torch.int64, device=self.device)
            self._send_rows = (self._send_pages[:, None] * ps + page_offsets).reshape(
                -1
            )
            self._prefetch_layer(self.start_layer)
        else:
            self._send_pages = None
            self._send_rows = None

    def end_shard_extend(self) -> None:
        """Mark no sharded extend in flight (non-extend forward modes)."""
        self._shard_extend_active = False

    # ---- translation ----------------------------------------------------------

    def translate_loc_to_scratch(self, loc: torch.Tensor) -> torch.Tensor:
        """Logical token slots -> rows of the current batch's scratch slots.

        ``_page_pos`` holds every logical page's absolute scratch page slot:
        prefix pages owner-major in ``[0, N * block_pages)`` (rank ``l % N``'s
        pages contiguous at ``rank * block_pages``, local-page order), chunk
        pages in batch-sequence order at ``_chunk_base``, and anything outside
        the plan at the trash page.
        """
        ps = self.shard_spec.page_size
        loc64 = loc.long()
        scratch_page = self._page_pos[loc64 // ps].long()
        return scratch_page * ps + loc64 % ps

    # ---- the layer-ahead gather -------------------------------------------------

    def _prefetch_layer(self, layer_id: int, current_stream=None) -> None:
        """Kick the allgather assembling ``layer_id``'s prefix into its slot,
        behind the gather stream. Idempotent per ``(layer_id, epoch)``."""
        local_layer = layer_id - self.start_layer
        if local_layer >= self.layer_num:
            return
        slot = self._slots[layer_id % 2]
        key = (layer_id, self._epoch)
        if slot.resident_key == key:
            return
        if current_stream is None:
            current_stream = _current_stream(self)
        # Order the gather after all prior compute-stream work: the
        # previous tenant's reads (attention of layer_id - 2) and the pool
        # writes that produced the prefix rows.
        self.kv_gather_stream.wait_stream(current_stream)
        if getattr(self, "_use_cuda_fast_stream", False) and (
            current_stream.device_index == self.kv_gather_stream.device_index
        ):
            # Avoid torch.cuda.StreamContext per-layer device lookup overhead
            # when both streams live on this pool's single CUDA device.
            torch.cuda.set_stream(self.kv_gather_stream)
            try:
                _run_prefetch_body(self, local_layer, slot)
            finally:
                torch.cuda.set_stream(current_stream)
        else:
            with self.device_module.stream(self.kv_gather_stream):
                _run_prefetch_body(self, local_layer, slot)
        slot.resident_key = key

    def _acquire_slot_for_read(self, layer_id: int) -> _ScratchSlot:
        """Block the compute stream on the slot's gather (a no-op when the
        layer-ahead gather already landed) and kick the next layer's
        gather. A residency miss is a caller bug — the batch plan captured by
        ``begin_shard_extend`` must have prefetched this layer."""
        assert self._shard_extend_active, (
            "sharded pool read outside an active sharded extend batch "
            "(begin_shard_extend not called?)"
        )
        slot = self._slots[layer_id % 2]
        if self._block_pages:
            key = (layer_id, self._epoch)
            assert slot.resident_key == key, (
                f"prefix scratch miss for layer {layer_id} "
                f"(resident={slot.resident_key}, epoch={self._epoch})"
            )
            current = _current_stream(self)
            if (
                getattr(slot, "acquired_key", None) == key
                and getattr(slot, "acquired_stream", None) == current
            ):
                return slot
            if self._multicast_gather is not None:
                # The slot's last run lands after every earlier one, once
                # every rank's copies have arrived (its exit barrier).
                self._multicast_gather.chain.wait(slot.ticket, stream=current)
            else:
                current.wait_event(slot.ready)
            self._prefetch_layer(layer_id + 1, current)
            slot.acquired_key = key
            slot.acquired_stream = current
        return slot

    def _translate_loc_cached(self, loc: torch.Tensor) -> torch.Tensor:
        """Per-batch memoized ``translate_loc_to_scratch`` for the per-layer
        callers: the same loc tensors (``out_cache_loc`` at every layer's
        ``set_kv_buffer``; the prefix ``kv_indices`` at every layer's
        ``get_mla_kv_buffer``) arrive at all layers of a forward, and the
        plan is frozen per batch — so each distinct loc tensor is translated
        once per batch instead of once per layer. ``begin_shard_extend`` clears
        the cache when it installs a new plan."""
        key = (loc.data_ptr(), loc.numel())
        rows = self._translate_cache.get(key)
        if rows is None:
            rows = self.translate_loc_to_scratch(loc)
            self._translate_cache[key] = rows
        return rows

    # ---- write plan (owner filter), cached per (loc tensor, epoch) --------------

    def _get_write_plan(self, loc: torch.Tensor) -> torch.Tensor:
        """Local row per token, with the reserved skip index 0 for other ranks.

        Keeping the input shape avoids a synchronizing nonzero and per-layer
        index_selects. Only an active extend guarantees that a reused location
        buffer has the same contents throughout the epoch.
        """
        key = (loc.data_ptr(), loc.numel(), self._epoch)
        if not self._shard_extend_active or self._write_plan_key != key:
            self._write_plan = torch.where(
                self.placement.local_mask(loc, self.shard_rank),
                self.placement.local_index(loc),
                0,
            )
            self._write_plan_key = key
        return self._write_plan


class PageInterleaveMHATokenToKVPool(PageInterleaveKVPoolMixin, MHATokenToKVPool):
    """MHA/GQA pool striped across the attention CP group.

    The write path relies on the prefill CP strategy materializing the full
    chunk's K/V before ``set_kv_buffer`` receives the full (unsplit)
    ``out_cache_loc`` on every rank. Each rank persists only its stripe and
    stages the full chunk into the current layer's scratch chunk region
    (extend attention reads prefix *and* chunk through the scratch page table).
    """

    def __init__(
        self,
        *args,
        shard_spec: PageShardSpec,
        shard_group: GroupCoordinator,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        assert not self.use_hnd, "KV sharding supports the NHD layout only"
        assert self.kv_cache_layout == "nhd", (
            f"KV sharding supports the NHD layout only, got {self.kv_cache_layout}"
        )
        assert not self.post_capture_active
        self._init_page_shard_state(shard_spec, shard_group)
        row_bytes = self.row_dim * self.store_dtype.itemsize
        v_row_bytes = self.v_row_dim * self.store_dtype.itemsize
        self._use_store_cache = (
            self.device_module is torch.cuda
            and can_use_store_cache(row_bytes, v_row_bytes)
        )

    def _scratch_tensor_specs(self, rows: int) -> Dict[str, _TensorSpec]:
        return {
            "k": ((rows, self.head_num, self.head_dim), self.store_dtype),
            "v": ((rows, self.head_num, self.v_head_dim), self.store_dtype),
        }

    def _gather_pairs(self, local_layer: int):
        return [
            (self.k_buffer[local_layer], "k"),
            (self.v_buffer[local_layer], "v"),
        ]

    def set_kv_buffer(
        self,
        layer: RadixAttention,
        loc_info,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        layer_id_override: Optional[int] = None,
        dcp_kv_mask: Optional[torch.Tensor] = None,
    ):
        assert dcp_kv_mask is None, "DCP is mutually exclusive with KV sharding"
        loc, _, _ = unwrap_write_loc(loc_info)
        if not loc.numel():
            return
        layer_id = (
            layer_id_override if layer_id_override is not None else layer.layer_id
        )

        if cache_k.dtype != self.dtype:
            if k_scale is not None:
                cache_k = cache_k / k_scale
            if v_scale is not None:
                cache_v = cache_v / v_scale
            cache_k = cache_k.to(self.dtype)
            cache_v = cache_v.to(self.dtype)
        if self.store_dtype != self.dtype:
            cache_k = cache_k.view(self.store_dtype)
            cache_v = cache_v.view(self.store_dtype)

        if self._shard_extend_active:
            # Stage the full chunk into this layer's slot on the compute
            # stream: ordered before this layer's attention read for free
            # and disjoint from the gather stream, which only writes the
            # prefix region. Padded locations translate to the trash page.
            slot = self._slots[layer_id % 2]
            rows = self._translate_loc_cached(loc)
            slot.tensors["k"][rows] = cache_k
            slot.tensors["v"][rows] = cache_v

        local_rows = self._get_write_plan(loc)
        local_layer = layer_id - self.start_layer
        if self._use_store_cache:
            self._store_kv_layer(local_layer, local_rows, cache_k, cache_v)
        else:
            _store_local_rows(self.k_buffer[local_layer], local_rows, cache_k)
            _store_local_rows(self.v_buffer[local_layer], local_rows, cache_v)

    def get_key_buffer(self, layer_id: int):
        if self._shard_extend_active:
            slot = self._acquire_slot_for_read(layer_id)
            k = slot.tensors["k"]
            return k.view(self.dtype) if self.store_dtype != self.dtype else k
        return super().get_key_buffer(layer_id)

    def get_value_buffer(self, layer_id: int):
        if self._shard_extend_active:
            slot = self._acquire_slot_for_read(layer_id)
            v = slot.tensors["v"]
            return v.view(self.dtype) if self.store_dtype != self.dtype else v
        return super().get_value_buffer(layer_id)


class PageInterleaveMLATokenToKVPool(PageInterleaveKVPoolMixin, MLATokenToKVPool):
    """MLA latent pool striped across its shard group (the attn-CP group when
    prefill CP is active, the attn-TP group otherwise — see
    ``page_interleave.get_kv_shard_group``).

    The latent KV reaching the write path is identical on every shard-group
    rank (``ReplicatedLinear`` projection across attn-TP; the prefill CP
    strategy's latent-KV rebuild across attn-CP), so the write filter needs no
    compute-time communication. Read consumers, all served from the assembled
    scratch: the chunked-prefix MHA path fetches prefix rows through
    ``get_mla_kv_buffer``; the absorbed-MLA and one-shot paths read
    ``get_key_buffer``/``get_value_buffer`` through the translated page
    table. The current chunk is staged into the slot at write time so the
    page-table consumers cover ``[prefix | chunk]`` uniformly.
    """

    def __init__(
        self,
        *args,
        shard_spec: PageShardSpec,
        shard_group: GroupCoordinator,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        assert not self.use_dsa, "DSA models are not supported by KV sharding yet"
        self._init_page_shard_state(shard_spec, shard_group)

    def _scratch_tensor_specs(self, rows: int) -> Dict[str, _TensorSpec]:
        return {"kv": ((rows, 1, self.kv_cache_dim), self.store_dtype)}

    def _gather_pairs(self, local_layer: int):
        kv_buf = self.kv_buffer[local_layer]
        return [(kv_buf, "kv")] if kv_buf.shape[0] else []

    def _scratch_kv(self, slot: _ScratchSlot) -> torch.Tensor:
        kv = slot.tensors["kv"]
        if self.store_dtype != self.dtype:
            return kv.view(self.dtype)
        return kv

    def set_kv_buffer(
        self,
        layer: RadixAttention,
        loc_info,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        layer_id_override: Optional[int] = None,
    ):
        loc, _, _ = unwrap_write_loc(loc_info)
        assert not self.dsa_kv_cache_store_fp8
        if not loc.numel():
            return
        layer_id = (
            layer_id_override if layer_id_override is not None else layer.layer_id
        )
        if cache_k.dtype != self.dtype:
            cache_k = cache_k.to(self.dtype)
        if self._shard_extend_active:
            # Stage the full chunk into this layer's slot (compute
            # stream): the absorbed / one-shot readers cover the current
            # chunk through the translated page table too.
            slot = self._slots[layer_id % 2]
            rows = self._translate_loc_cached(loc)
            self._scratch_kv(slot)[rows] = cache_k
        _store_local_rows(
            self.kv_buffer[layer_id - self.start_layer],
            self._get_write_plan(loc),
            cache_k.view(self.store_dtype),
        )

    def set_mla_kv_buffer(
        self,
        layer: RadixAttention,
        loc_info,
        cache_k_nope: torch.Tensor,
        cache_k_rope: torch.Tensor,
        layer_id_override: Optional[int] = None,
    ):
        loc, _, _ = unwrap_write_loc(loc_info)
        if not loc.numel():
            return
        layer_id = (
            layer_id_override if layer_id_override is not None else layer.layer_id
        )
        if self._shard_extend_active:
            slot = self._slots[layer_id % 2]
            rows = self._translate_loc_cached(loc)
            self._write_mla_kv_buffer(
                slot.tensors["kv"], rows, cache_k_nope, cache_k_rope
            )
        super().set_mla_kv_buffer(
            layer,
            self._get_write_plan(loc),
            cache_k_nope,
            cache_k_rope,
            layer_id_override=layer_id_override,
        )

    def get_kv_buffer_shape(self):
        # Shape probes (e.g. the eager runner's DCP-metadata prep) must not
        # route through the attention getters below — they may run before
        # this batch's metadata build while the previous batch's shard-extend
        # flag is still set.
        k = self.kv_buffer[0]
        return k.shape, k[..., : self.kv_lora_rank].shape

    def get_key_buffer(self, layer_id: int):
        # During a sharded extend the pool holds only this rank's stripe;
        # page-table readers (absorbed MLA, incl. the CP zigzag wrapper) get
        # the assembled scratch — metadata.page_table is already translated
        # to scratch rows.
        if self._shard_extend_active:
            return self._scratch_kv(self._acquire_slot_for_read(layer_id))
        return super().get_key_buffer(layer_id)

    def get_value_buffer(self, layer_id: int):
        if self._shard_extend_active:
            kv = self._scratch_kv(self._acquire_slot_for_read(layer_id))
            return kv[..., : self.kv_lora_rank]
        return super().get_value_buffer(layer_id)

    def get_mla_kv_buffer(
        self,
        layer: RadixAttention,
        loc: torch.Tensor,
        dst_dtype: Optional[torch.dtype] = None,
        layer_id_override: Optional[int] = None,
    ):
        slot = self._acquire_slot_for_read(
            layer_id_override if layer_id_override is not None else layer.layer_id
        )
        rows = self._translate_loc_cached(loc)
        kv_buffer = slot.tensors["kv"]
        if self.store_dtype != self.dtype:
            kv_buffer = kv_buffer.view(self.dtype)
        dst_dtype = dst_dtype or self.dtype
        cache_k_nope = torch.empty(
            (loc.shape[0], 1, self.kv_lora_rank),
            dtype=dst_dtype,
            device=kv_buffer.device,
        )
        cache_k_rope = torch.empty(
            (loc.shape[0], 1, self.qk_rope_head_dim),
            dtype=dst_dtype,
            device=kv_buffer.device,
        )
        get_mla_kv_buffer_triton(kv_buffer, rows, cache_k_nope, cache_k_rope)
        return cache_k_nope, cache_k_rope


class _PageInterleaveIndexKeyCache(IndexKeyCache):
    """Packed indexer pages using the latent pool's ownership and scratch plan."""

    def get_buffer(self, layer_id: int) -> torch.Tensor:
        pool = self.pool
        local = self.get_local_buffer(layer_id)
        if pool._shard_extend_active:
            slot = pool._acquire_slot_for_read(layer_id)
            # Raw getters preserve the empty skip-topk placeholder, but still
            # advance layer prefetch rather than exposing stale scratch bytes.
            return slot.tensors["index_k"] if local.shape[0] else local
        return local

    def _scratch_pages(self, layer_id: int, page_indices: torch.Tensor) -> torch.Tensor:
        assert self.pool._shard_extend_active, (
            "logical indexer page reads require begin_shard_extend"
        )
        assert self.buffer[layer_id - self.pool.start_layer].shape[0], (
            "cannot read indexer keys for a skip-topk layer"
        )
        return self.pool._page_pos[page_indices.long()]

    def get_k_and_scale(
        self,
        layer_id: int,
        seq_len_tensor: torch.Tensor,
        page_indices: torch.Tensor,
        seq_len_sum: int,
        max_seq_len: int,
    ):
        return super().get_k_and_scale(
            layer_id,
            seq_len_tensor,
            self._scratch_pages(layer_id, page_indices),
            seq_len_sum,
            max_seq_len,
        )

    def write_targets(
        self, layer_id: int, loc: torch.Tensor
    ) -> List[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        """(buffer, token slots, selected token rows or None) for a write.

        During an extend every token is staged at its scratch slot; owned
        tokens also persist at their local slots. Writers apply their own
        quantization to each target, so sharded bytes match unsharded ones.
        """
        if loc.numel() == 0:
            return []
        pool = self.pool
        local = self.buffer[layer_id - pool.start_layer]
        assert local.shape[0], "cannot write indexer keys for a skip-topk layer"
        targets = []
        if pool._shard_extend_active:
            targets.append(
                (
                    pool._slots[layer_id % 2].tensors["index_k"],
                    pool.translate_loc_to_scratch(loc),
                    None,
                )
            )
        # Indexer callers may reuse or mutate their location tensors. Compute
        # fresh indices instead of memoizing only their pointer and length.
        owned_idx = torch.nonzero(
            pool.placement.local_mask(loc, pool.shard_rank)
        ).squeeze(1)
        if owned_idx.numel():
            targets.append(
                (local, pool.placement.local_index(loc[owned_idx]), owned_idx)
            )
        return targets

    def store_quantized(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
        index_k_scale: torch.Tensor,
    ) -> None:
        for buf, slots, rows in self.write_targets(layer_id, loc):
            dsa_index_k_cache.SetKAndS.execute(
                pool=self.pool,
                buf=buf,
                loc=slots,
                index_k=index_k if rows is None else index_k.index_select(0, rows),
                index_k_scale=(
                    index_k_scale
                    if rows is None
                    else index_k_scale.index_select(0, rows)
                ),
            )


class PageInterleaveDSATokenToKVPool(PageInterleaveMLATokenToKVPool, DSATokenToKVPool):
    """DSA latent and indexer caches sharing one logical-page shard plan.

    The buffers use different units along their first dimension:
    - Latent KV: [num_tokens, 1, kv_cache_dim], one token per row.
    - Indexer: [num_pages, page_size * (128 + 4)] in uint8, one page per row.
      Each page packs all 128-element FP8 keys first, followed by one FP32
      scale per token. With page_size=64, one indexer row contains 8448 bytes.

    For example, local page 2 corresponds to latent rows 128..191 but indexer
    row 2 when page_size=64. The ``_gather_send_rows`` hook therefore selects
    ``_send_rows`` for latent KV and ``_send_pages`` for the indexer, letting
    the shared gather compute rank offsets and block sizes in the correct
    units while retaining the same page ownership order and scratch plan.
    Prefix gathers copy complete packed indexer pages; chunk stores stage
    every token and persist only the owning rank's tokens.

    ``get_index_k_scale_buffer`` accepts logical page IDs during an active
    sharded extend. Consumers of the raw ``get_index_k_with_scale_buffer``
    must translate their page IDs with the batch's scratch plan themselves,
    just as consumers of ``get_key_buffer`` do. Outside an extend, raw getters
    expose owner-local storage; ``index_key_cache.get_local_buffer`` always
    exposes that storage.
    """

    def __init__(
        self,
        *args,
        shard_spec: PageShardSpec,
        shard_group: GroupCoordinator,
        **kwargs,
    ):
        # Initialize both DSA buffers before allocating their shared scratch;
        # the ordinary sharded MLA constructor deliberately rejects use_dsa.
        DSATokenToKVPool.__init__(self, *args, **kwargs)
        assert self.index_buf_size == self.size, (
            "page-interleave DSA requires equal latent and indexer capacities"
        )
        # Indexer locations are translated in token units, which equal k-pool
        # slots only when every page keeps all of its tokens.
        assert self.index_kpool == 1, (
            f"page-interleave DSA does not support index_kpool={self.index_kpool}"
        )
        self._init_page_shard_state(shard_spec, shard_group)

    def _create_index_key_cache(self) -> IndexKeyCache:
        return _PageInterleaveIndexKeyCache(self, self.index_buf_size)

    def _scratch_tensor_specs(self, rows: int) -> Dict[str, _TensorSpec]:
        specs = super()._scratch_tensor_specs(rows)
        specs["index_k"] = (
            self.index_key_cache._buffer_shape(rows // self.page_size),
            self.index_k_with_scale_buffer_dtype,
        )
        return specs

    def _gather_pairs(self, local_layer: int):
        pairs = super()._gather_pairs(local_layer)
        index_k = self.index_k_with_scale_buffer[local_layer]
        if index_k.shape[0]:
            pairs.append((index_k, "index_k"))
        return pairs

    def _gather_send_rows(self, name: str) -> torch.Tensor:
        # The indexer's first dimension counts complete pages, while latent
        # storage counts tokens. Both use the exact same page ownership order.
        if name == "index_k":
            return self._send_pages
        return super()._gather_send_rows(name)

    def get_index_k_with_scale_buffer(self, layer_id: int) -> torch.Tensor:
        return self.index_key_cache.get_buffer(layer_id)

    def set_kv_buffer(
        self,
        layer: RadixAttention,
        loc_info,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        layer_id_override: Optional[int] = None,
    ):
        if self.dsa_kv_cache_store_fp8:
            raise NotImplementedError(
                "packed DSA latent writes require set_mla_kv_buffer"
            )
        return super().set_kv_buffer(
            layer, loc_info, cache_k, cache_v, layer_id_override
        )

    def get_mla_kv_buffer(
        self,
        layer: RadixAttention,
        loc: torch.Tensor,
        dst_dtype: Optional[torch.dtype] = None,
        layer_id_override: Optional[int] = None,
    ):
        """Read logical rows as separate NoPE and RoPE tensors.

        Packed FP8 rows contain scales and BF16 RoPE bytes, so decode them
        after gathering instead of using the ordinary MLA row-copy kernel.
        The DSA decoder produces BF16 by default; an explicit ``dst_dtype``
        converts those decoded values to the requested type.
        """
        if not self.dsa_kv_cache_store_fp8:
            return super().get_mla_kv_buffer(
                layer, loc, dst_dtype, layer_id_override=layer_id_override
            )

        slot = self._acquire_slot_for_read(
            layer_id_override if layer_id_override is not None else layer.layer_id
        )
        rows = self.translate_loc_to_scratch(loc)
        kv = dequantize_k_cache_paged_dsa(self._scratch_kv(slot), rows)
        if dst_dtype is not None:
            kv = kv.to(dst_dtype)
        return (
            kv[..., : self.kv_lora_rank].contiguous(),
            kv[..., self.kv_lora_rank :].contiguous(),
        )

    def get_value_buffer(self, layer_id: int):
        if self.dsa_kv_cache_store_fp8:
            raise NotImplementedError(
                "packed DSA latent reads require the raw key buffer and a DSA backend"
            )
        return super().get_value_buffer(layer_id)

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        raise NotImplementedError(
            "DSA cache relocation requires a transfer between logical-page owners"
        )

    def get_cpu_copy(self, indices, mamba_indices=None):
        raise NotImplementedError(
            "DSA CPU offload is unsupported under logical-page KV sharding"
        )

    def load_cpu_copy(self, kv_cache_cpu_dict, indices, mamba_indices=None):
        raise NotImplementedError(
            "DSA CPU restore is unsupported under logical-page KV sharding"
        )
