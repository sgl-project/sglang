# SPDX-License-Identifier: Apache-2.0
"""Single-node MAGI-2 Direct NVLink EP2/EP4/EP8 exchange.

Writes each peer's slice straight into that peer's final layout in symmetric
NVLink memory, eliminating separate HBM pack/unpack round-trips while running
concurrently with the independent shared / modality MLP branches.
"""

from __future__ import annotations

import logging
import weakref
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only environments without Triton
    triton = None
    tl = None

logger = logging.getLogger(__name__)

SUPPORTED_DIRECT_EP_SIZES = (2, 4, 8)


def _select_put_tile(w_loc_u64: int) -> tuple[int, int, int]:
    """Choose ``(row_block, col_block, num_warps)`` for 128-bit vectorized puts.

    Targets an 8 KiB (1024 uint64) tile per CTA iteration across EP2/EP4/EP8:
      - EP2 (W_loc=4096 bf16 = 1024 u64): row_block=1, col_block=1024, warps=8
      - EP4 (W_loc=2048 bf16 =  512 u64): row_block=2, col_block=512,  warps=8
      - EP8 (W_loc=1024 bf16 =  256 u64): row_block=4, col_block=256,  warps=8
    """
    col_block = min(1024, w_loc_u64 & -w_loc_u64)
    row_block = max(1, min(16, 1024 // col_block))
    tile_u64 = row_block * col_block
    num_warps = 8 if tile_u64 >= 512 else 4
    return row_block, col_block, num_warps


def _is_graph_owner_alive(ref: weakref.ReferenceType[object]) -> bool:
    owner = ref()
    if owner is None:
        return False
    segments = getattr(owner, "_segments", None)
    if segments is not None and len(segments) == 0:
        return False
    return True


@dataclass
class _PinnedGraphAllocation:
    handle: object
    buffer: torch.Tensor
    peers: torch.Tensor
    owners: list[weakref.ReferenceType[object]]
    untracked: bool = False


if triton is not None:

    @triton.jit
    def _put_u64(
        x_ptr,
        peers_ptr,
        rank,
        rows,
        EP_SIZE: tl.constexpr,
        W_LOC_U64: tl.constexpr,
        RETURN: tl.constexpr,
        ROW_BLOCK: tl.constexpr,
        COL_BLOCK: tl.constexpr,
    ):
        x_u64 = tl.cast(x_ptr, tl.pointer_type(tl.uint64))
        cols_per_row: tl.constexpr = W_LOC_U64 // COL_BLOCK
        stride_full: tl.constexpr = EP_SIZE * W_LOC_U64
        rank_i64 = tl.cast(rank, tl.int64)
        rows_i64 = tl.cast(rows, tl.int64)

        if ROW_BLOCK == 1:
            total_tiles = rows * cols_per_row * EP_SIZE
            for pid in tl.range(
                tl.program_id(0), total_tiles, tl.num_programs(0), num_stages=3
            ):
                # Start with remote peers first so NVLink transfers overlap local work.
                peer = (pid + rank + 1) % EP_SIZE
                rem = pid // EP_SIZE
                col_tile = rem % cols_per_row
                row = tl.cast(rem // cols_per_row, tl.int64)
                col_off = col_tile * COL_BLOCK + tl.arange(0, COL_BLOCK)
                col_off = tl.max_contiguous(tl.multiple_of(col_off, 2), COL_BLOCK)
                dst_u64 = tl.multiple_of(
                    tl.load(peers_ptr + peer).to(tl.pointer_type(tl.uint64)), 16
                )
                peer_i64 = tl.cast(peer, tl.int64)
                if RETURN:
                    src_base = (peer_i64 * rows_i64 + row) * W_LOC_U64
                    dst_base = row * stride_full + rank_i64 * W_LOC_U64
                else:
                    src_base = row * stride_full + peer_i64 * W_LOC_U64
                    dst_base = (rank_i64 * rows_i64 + row) * W_LOC_U64
                val = tl.load(x_u64 + src_base + col_off, eviction_policy="evict_first")
                tl.store(
                    dst_u64 + dst_base + col_off, val, eviction_policy="evict_first"
                )
        else:
            n_row_tiles = tl.cdiv(rows, ROW_BLOCK)
            total_tiles = n_row_tiles * cols_per_row * EP_SIZE
            c_off = tl.arange(0, COL_BLOCK)
            r_off = tl.arange(0, ROW_BLOCK)
            for pid in tl.range(
                tl.program_id(0), total_tiles, tl.num_programs(0), num_stages=3
            ):
                peer = (pid + rank + 1) % EP_SIZE
                rem = pid // EP_SIZE
                col_tile = rem % cols_per_row
                row_tile = rem // cols_per_row
                row_idx = row_tile * ROW_BLOCK + r_off
                r_mask = row_idx < rows
                row_i64 = row_idx.to(tl.int64)
                col = col_tile * COL_BLOCK + c_off
                col = tl.max_contiguous(tl.multiple_of(col, 2), COL_BLOCK)
                dst_u64 = tl.multiple_of(
                    tl.load(peers_ptr + peer).to(tl.pointer_type(tl.uint64)), 16
                )
                peer_i64 = tl.cast(peer, tl.int64)
                if RETURN:
                    src_idx = (
                        peer_i64 * rows_i64 + row_i64[:, None]
                    ) * W_LOC_U64 + col[None, :]
                    dst_idx = (
                        row_i64[:, None] * stride_full
                        + rank_i64 * W_LOC_U64
                        + col[None, :]
                    )
                else:
                    src_idx = (
                        row_i64[:, None] * stride_full
                        + peer_i64 * W_LOC_U64
                        + col[None, :]
                    )
                    dst_idx = (
                        rank_i64 * rows_i64 + row_i64[:, None]
                    ) * W_LOC_U64 + col[None, :]
                mask = r_mask[:, None]
                val = tl.load(
                    x_u64 + src_idx,
                    mask=mask,
                    other=0,
                    eviction_policy="evict_first",
                )
                tl.store(
                    dst_u64 + dst_idx,
                    val,
                    mask=mask,
                    eviction_policy="evict_first",
                )
else:
    _put_u64 = None


class Magi2DirectEPExchange:
    """One private symmetric NVLink allocation shared by all MoE blocks.

    Supports single-node full-NVLink EP2/EP4/EP8 on NVIDIA Hopper (SM90) and
    Blackwell (SM100/SM103). The returned view is borrowed until the next
    exchange; callers consume the routed input and merge projection before
    reusing the storage.

    Safe under CUDA Graph / Breakable CUDA Graph capture once warmed up:
    pre-allocated symmetric buffers and ``copy_stream`` fork/join events capture
    cleanly without graph breaks. If a subsequent eager request grows the
    high-water buffer, captured allocations stay alive only while their owning
    CUDA graphs remain live and are freed automatically when those graphs are
    evicted or reset.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        *,
        num_heads: int = 16,
        head_dim: int = 512,
    ) -> None:
        ep_size = dist.get_world_size(group)
        if ep_size not in SUPPORTED_DIRECT_EP_SIZES:
            raise ValueError(
                f"MAGI-2 direct EP supports ep_size in {SUPPORTED_DIRECT_EP_SIZES}, "
                f"got {ep_size}"
            )
        if num_heads <= 0 or num_heads % ep_size != 0:
            raise ValueError(
                f"num_heads ({num_heads}) must be a positive multiple of ep_size ({ep_size})"
            )
        local_heads = num_heads // ep_size
        local_width = local_heads * head_dim
        if head_dim <= 0 or local_width % 8 != 0:
            raise ValueError(
                f"local_heads * head_dim ({local_width}) must be a positive multiple of 8"
            )

        self.group = group
        self.ep_size = ep_size
        self.rank = dist.get_rank(group)
        self.num_heads = num_heads
        self.local_heads = local_heads
        self.head_dim = head_dim
        self.local_width = local_width
        self.hidden_size = ep_size * local_width
        self._w_loc_u64 = local_width // 4
        self._row_block, self._col_block, self._num_warps = _select_put_tile(
            self._w_loc_u64
        )
        self._cols_per_row = self._w_loc_u64 // self._col_block
        self.max_rows = (2**31 - 1) // (self.ep_size * self._cols_per_row)

        self.buffer: torch.Tensor | None = None
        self.handle = None
        self.peers: torch.Tensor | None = None
        self.stream: torch.cuda.Stream | None = None
        self.copy_stream: torch.cuda.Stream | None = None
        self._vote_buf: torch.Tensor | None = None
        self._max_ctas: int = 256
        self._compiled_returns: set[bool] = set()
        self._scoped_graph_owner: object | None = None
        self._active_graph_owners: list[weakref.ReferenceType[object]] = []
        self._active_captured_untracked: bool = False
        self._pinned_graph_allocations: list[_PinnedGraphAllocation] = []
        self._unavailable: bool = False

    @contextmanager
    def graph_capture_scope(self, graph_owner: object):
        """Bind ``graph_owner``'s lifetime to allocations captured inside this block."""
        prev = self._scoped_graph_owner
        self._scoped_graph_owner = graph_owner
        try:
            yield
        finally:
            self._scoped_graph_owner = prev

    def _on_graph_owner_collected(self, _ref: object) -> None:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
        self.prune_graph_allocations()

    def _record_graph_capture(self, graph_owner: object | None) -> None:
        owner = graph_owner if graph_owner is not None else self._scoped_graph_owner
        if owner is None:
            self._active_captured_untracked = True
            return
        for existing in self._active_graph_owners:
            if existing() is owner:
                return
        try:
            self._active_graph_owners.append(
                weakref.ref(owner, self._on_graph_owner_collected)
            )
        except TypeError:
            self._active_captured_untracked = True

    def prune_graph_allocations(self) -> int:
        """Release retired allocations whose owning CUDA graphs were evicted or reset."""
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return 0
        self._active_graph_owners = [
            r for r in self._active_graph_owners if _is_graph_owner_alive(r)
        ]
        if not self._pinned_graph_allocations:
            return 0
        keep: list[_PinnedGraphAllocation] = []
        dead: list[_PinnedGraphAllocation] = []
        for item in self._pinned_graph_allocations:
            item.owners = [r for r in item.owners if _is_graph_owner_alive(r)]
            if item.untracked or item.owners:
                keep.append(item)
            else:
                dead.append(item)
        if not dead:
            return 0
        if self.copy_stream is not None:
            self.copy_stream.synchronize()
        if self.stream is not None:
            self.stream.synchronize()
        self._pinned_graph_allocations = keep
        released = len(dead)
        dead.clear()
        return released

    def release_graph_allocations(self) -> int:
        """Force-release all retired graph allocations once all graphs are dropped."""
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return 0
        self._active_graph_owners.clear()
        self._active_captured_untracked = False
        released = len(self._pinned_graph_allocations)
        if released:
            if self.copy_stream is not None:
                self.copy_stream.synchronize()
            if self.stream is not None:
                self.stream.synchronize()
            self._pinned_graph_allocations.clear()
        return released

    def _retire_current_allocation(self) -> None:
        if self.handle is None or self.buffer is None or self.peers is None:
            self.handle = None
            self.buffer = None
            self.peers = None
            self._active_graph_owners.clear()
            self._active_captured_untracked = False
            return
        live_owners = [r for r in self._active_graph_owners if _is_graph_owner_alive(r)]
        if live_owners or self._active_captured_untracked:
            self._pinned_graph_allocations.append(
                _PinnedGraphAllocation(
                    handle=self.handle,
                    buffer=self.buffer,
                    peers=self.peers,
                    owners=live_owners,
                    untracked=self._active_captured_untracked,
                )
            )
        self.handle = None
        self.buffer = None
        self.peers = None
        self._active_graph_owners = []
        self._active_captured_untracked = False

    def _log_and_mark_unavailable(self, exc: BaseException | None) -> None:
        if exc is not None:
            logger.warning(
                "MAGI-2 direct NVLink EP unavailable on rank %d (%s); "
                "falling back to NCCL exchange across all ranks.",
                self.rank,
                exc,
            )
        else:
            logger.warning(
                "MAGI-2 direct NVLink EP unavailable on a peer rank; "
                "falling back to NCCL exchange on rank %d.",
                self.rank,
            )
        self._unavailable = True
        self.handle = None
        self.buffer = None
        self.peers = None
        self._active_graph_owners.clear()
        self._active_captured_untracked = False

    def is_ready_for_capture(
        self, rows: int, device: torch.device, *, returning: bool | None = None
    ) -> bool:
        """Whether ``exchange`` can execute inside an active CUDA Graph capture."""
        if (
            self._unavailable
            or self.buffer is None
            or self.handle is None
            or self.peers is None
            or self.copy_stream is None
            or len(self.buffer) < rows
            or self.buffer.device != device
        ):
            return False
        if returning is None:
            return False in self._compiled_returns and True in self._compiled_returns
        return returning in self._compiled_returns

    def ensure_reserved(self, rows: int, device: torch.device) -> bool:
        """Reserve symmetric storage lazily; coordinates fallback across all ranks."""
        self.prune_graph_allocations()
        if self._unavailable:
            return False
        if (
            self.buffer is not None
            and len(self.buffer) >= rows
            and self.buffer.device == device
            and self.copy_stream is not None
        ):
            return True
        return self._reserve(rows, device)

    def _reserve(self, rows: int, device: torch.device) -> bool:
        stream = torch.cuda.current_stream(device)
        if (
            self.buffer is not None
            and self.buffer.device == device
            and len(self.buffer) >= rows
            and self.copy_stream is not None
        ):
            return True

        # Pre-allocate the 1-word status tensor before symmetric allocation so an
        # OOM inside sym.empty never prevents rank-wide coordination.
        if self._vote_buf is None or self._vote_buf.device != device:
            with torch.inference_mode(False), torch.no_grad():
                self._vote_buf = torch.ones(1, dtype=torch.int32, device=device)

        if self.buffer is not None:
            # All peers must finish consuming the old allocation before growth.
            if self.stream is not None and self.stream != stream:
                stream.wait_stream(self.stream)
            if self.copy_stream is not None:
                stream.wait_stream(self.copy_stream)
            self.handle.barrier()
            stream.synchronize()
            self._retire_current_allocation()

        # Phase 1: rank-local stream & symmetric buffer allocation. Agree across
        # the EP group BEFORE entering collective sym.rendezvous().
        sym = None
        new_buf: torch.Tensor | None = None
        copy_stream = self.copy_stream
        max_ctas = self._max_ctas
        local_exc: BaseException | None = None
        try:
            import torch.distributed._symmetric_memory as sym

            with torch.inference_mode(False), torch.no_grad():
                if copy_stream is None or copy_stream.device != device:
                    # High-priority copy stream prevents inter-rank barrier skew when
                    # concurrent Tensor Core GEMMs saturate SMs on the main stream.
                    copy_stream = torch.cuda.Stream(device=device, priority=-1)
                    sm_count = torch.cuda.get_device_properties(
                        device
                    ).multi_processor_count
                    # 256 CTAs (~1.7-2x SM count on B200/H200) saturates NVLink while
                    # co-scheduling cleanly alongside both BF16 and NVFP4 MLPs.
                    max_ctas = max(256, min(320, 2 * sm_count))
                new_buf = sym.empty(
                    (rows, self.hidden_size), dtype=torch.bfloat16, device=device
                )
        except (
            RuntimeError,
            NotImplementedError,
            OSError,
            ImportError,
            AttributeError,
        ) as exc:
            local_exc = exc

        self._vote_buf.fill_(1 if (local_exc is None and new_buf is not None) else 0)
        dist.all_reduce(self._vote_buf, op=dist.ReduceOp.MIN, group=self.group)
        if int(self._vote_buf.item()) == 0:
            del new_buf
            self._log_and_mark_unavailable(local_exc)
            return False

        # Phase 2: collective rendezvous + peer pointer table, verified across all
        # ranks so no rank enters handle.barrier() while a peer falls back to NCCL.
        new_handle = None
        new_peers: torch.Tensor | None = None
        rendezvous_exc: BaseException | None = None
        try:
            with torch.inference_mode(False), torch.no_grad():
                new_handle = sym.rendezvous(new_buf, self.group)
                ptrs = [
                    new_handle.get_buffer(i, new_buf.shape, new_buf.dtype).data_ptr()
                    for i in range(self.ep_size)
                ]
                new_peers = torch.tensor(ptrs, device=device, dtype=torch.int64)
        except (RuntimeError, NotImplementedError, OSError, AttributeError) as exc:
            rendezvous_exc = exc

        self._vote_buf.fill_(
            1
            if (
                rendezvous_exc is None
                and new_handle is not None
                and new_peers is not None
            )
            else 0
        )
        dist.all_reduce(self._vote_buf, op=dist.ReduceOp.MIN, group=self.group)
        if int(self._vote_buf.item()) == 0:
            del new_peers, new_handle, new_buf
            self._log_and_mark_unavailable(rendezvous_exc)
            return False

        self.copy_stream = copy_stream
        self._max_ctas = max_ctas
        self.stream = stream
        self.buffer = new_buf
        self.handle = new_handle
        self.peers = new_peers
        return True

    def _grid_for(self, rows: int) -> tuple[int]:
        n_row_tiles = (rows + self._row_block - 1) // self._row_block
        total_tiles = n_row_tiles * self._cols_per_row * self.ep_size
        return (min(self._max_ctas, total_tiles),)

    def exchange(
        self,
        x: torch.Tensor,
        *,
        returning: bool,
        beside,
        graph_owner: object | None = None,
    ):
        if x.numel() % self.hidden_size != 0:
            raise ValueError(
                f"Invalid MAGI-2 direct EP head layout: numel={x.numel()} not divisible "
                f"by hidden_size={self.hidden_size}"
            )
        rows = x.numel() // self.hidden_size
        expected_shape = (
            (rows * self.ep_size, self.local_heads, self.head_dim)
            if returning
            else (rows, self.hidden_size)
        )
        if (
            not 0 < rows <= self.max_rows
            or x.shape != expected_shape
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.data_ptr() % 8 != 0
        ):
            raise ValueError(
                f"Invalid MAGI-2 direct EP head layout: shape={tuple(x.shape)}, "
                f"expected={expected_shape}, dtype={x.dtype}, contiguous={x.is_contiguous()}"
            )

        capturing = torch.cuda.is_current_stream_capturing()
        stream = torch.cuda.current_stream(x.device)
        if capturing:
            if not self.is_ready_for_capture(rows, x.device, returning=returning):
                raise RuntimeError(
                    "Magi2DirectEPExchange requires warmup before CUDA Graph capture"
                )
            self._record_graph_capture(graph_owner)
        else:
            if not self.ensure_reserved(rows, x.device):
                raise RuntimeError(
                    "Magi2DirectEPExchange symmetric memory reservation failed"
                )
            if self.stream is not None and self.stream != stream:
                # Serialize buffer reuse cleanly across stream handoffs (e.g. eager -> BCG warmup).
                self.copy_stream.wait_stream(self.stream)
                self.stream = stream

        # Never read directly from self.buffer while peers overwrite it.
        if x.untyped_storage().data_ptr() == self.buffer.untyped_storage().data_ptr():
            x = x.clone()

        grid = self._grid_for(rows)
        # x and the borrowed buffer belong to the caller stream. Join before
        # either can be released, even if the independent branch raises.
        self.copy_stream.wait_stream(stream)
        with torch.cuda.stream(self.copy_stream):
            self.handle.barrier(channel=0)
            _put_u64[grid](
                x,
                self.peers,
                self.rank,
                rows,
                self.ep_size,
                self._w_loc_u64,
                returning,
                self._row_block,
                self._col_block,
                num_warps=self._num_warps,
            )
            self.handle.barrier(channel=1)
        if not capturing:
            self._compiled_returns.add(returning)
        try:
            result = beside()
        finally:
            stream.wait_stream(self.copy_stream)
        out = self.buffer[:rows]
        return (
            out if returning else out.view(-1, self.local_heads, self.head_dim)
        ), result


class Magi2EP8Exchange(Magi2DirectEPExchange):
    """Backwards-compatible EP8 alias for :class:`Magi2DirectEPExchange`."""

    def __init__(self, group: dist.ProcessGroup) -> None:
        if dist.get_world_size(group) != 8:
            raise ValueError("MAGI-2 EP8 requires eight peers")
        super().__init__(group, num_heads=16, head_dim=512)
