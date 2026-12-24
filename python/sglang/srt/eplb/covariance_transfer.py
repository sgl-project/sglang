"""Copy-Engine NVLink packed transfers with symmetric memory and CuTe scatter.

Adapted from vllm-project/vllm#75288 (rebalance_execute.py & eplb_communicator.py).
Packs multiple changed layers into a single-layer symmetric-memory receive buffer,
pushes peer rows with ``cudaMemcpyAsync`` (Copy Engine, zero SM contention), and
commits local rows with ``cudaMemcpyAsync`` (contiguous) or 128-bit CuTe DSL
scatter (small discontiguous commits).
"""

from __future__ import annotations

import ctypes
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist

from sglang.srt.eplb._packed_scatter import compile_scatter, has_cutedsl, scatter_rows

logger = logging.getLogger(__name__)

_CUDART_MEMCPY_D2D = 3
_cudart_copy_fn: Callable[[int, int, int, int], None] | None = None


def _get_ce_copy_fn() -> Callable[[int, int, int, int], None]:
    global _cudart_copy_fn
    if _cudart_copy_fn is not None:
        return _cudart_copy_fn
    try:
        from cuda.bindings import runtime as cudart

        d2d = cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice

        def _copy(dst: int, src: int, size: int, stream: int) -> None:
            (err,) = cudart.cudaMemcpyAsync(dst, src, size, d2d, stream)
            if int(err) != 0:
                raise RuntimeError(f"Cov-EPLB cudaMemcpyAsync failed: {err}")

        _cudart_copy_fn = _copy
        return _cudart_copy_fn
    except Exception:
        pass

    lib = ctypes.CDLL("libcudart.so")
    fn = lib.cudaMemcpyAsync
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int

    def _ctypes_copy(dst: int, src: int, size: int, stream: int) -> None:
        err = fn(dst, src, size, _CUDART_MEMCPY_D2D, stream)
        if err != 0:
            raise RuntimeError(f"Cov-EPLB cudaMemcpyAsync failed: {err}")

    _cudart_copy_fn = _ctypes_copy
    return _cudart_copy_fn


def ce_copy_d2d(dst: int, src: int, size: int, stream: int) -> None:
    """Enqueue an async device-to-device Copy-Engine transfer."""
    _get_ce_copy_fn()(dst, src, size, stream)


def _is_row_dense(t: torch.Tensor) -> bool:
    """True if each expert slot ``t[r]`` is a contiguous byte block of size ``row_bytes``."""
    if t.shape[0] <= 0:
        return False
    if t.is_contiguous():
        return True
    row_elems = t.numel() // t.shape[0]
    if t.stride(0) != row_elems:
        return False
    # Dense transposed 2D slice per expert: shape (E, M, N), stride (M*N, 1, M).
    if t.ndim == 3 and t.stride() == (row_elems, 1, t.shape[1]):
        return True
    return t[0].is_contiguous()


def _as_flat_rows(t: torch.Tensor) -> torch.Tensor:
    """Return a contiguous 2D ``[E, row_elems]`` view over a row-dense tensor."""
    if t.is_contiguous():
        return t.view(t.shape[0], -1)
    row_elems = t.numel() // t.shape[0]
    return t.as_strided((t.shape[0], row_elems), (row_elems, 1))


def _as_words(t: torch.Tensor) -> torch.Tensor:
    return _as_flat_rows(t).view(torch.int32)


@dataclass(slots=True)
class PackedLayerCommit:
    """Local destination rows and receive-buffer rows for one changed layer."""

    layer_idx: int
    dst_rows: list[int]
    buf_rows: list[int]
    pointers: Sequence[int] = ()

    @property
    def contiguous(self) -> bool:
        return bool(self.dst_rows) and (
            self.dst_rows[-1] - self.dst_rows[0] + 1 == len(self.dst_rows)
        )


@dataclass(slots=True)
class PackedTransfer:
    """One batch of changed layers sharing the single-layer symmetric buffer."""

    start_layer: int
    end_layer: int
    packed_layers: list[PackedLayerCommit]
    sends: list[tuple[int, int, int, int]]
    """(layer_idx, local_src_row, dst_rank, buf_row)."""
    indices: torch.Tensor | None = None
    scatter: Sequence[Callable | None] = ()

    @property
    def layer_ids(self) -> list[int]:
        return [item.layer_idx for item in self.packed_layers]

    def prepare_indices(
        self,
        weights: dict[int, Sequence[torch.Tensor]],
        comm: SymmMemPackedCommunicator,
    ) -> dict[int, list[int]]:
        pointers: dict[int, list[int]] = {}
        rows: list[int] = []
        for item in self.packed_layers:
            ptrs = [w.data_ptr() for w in weights[item.layer_idx]]
            item.pointers = pointers[item.layer_idx] = ptrs
            if item.dst_rows and not item.contiguous:
                rows.extend(item.dst_rows)
                rows.extend(item.buf_rows)
        if rows:
            # Allocate a tiny per-batch pinned buffer (~384 B) so back-to-back
            # batches cannot overwrite indices while an earlier async H2D copy
            # is still in flight on the compute stream.
            pin = any(
                w.is_cuda
                for item in self.packed_layers
                for w in weights[item.layer_idx]
            )
            self.indices = torch.tensor(rows, dtype=torch.int32, pin_memory=pin)
            self.scatter = comm.scatter
        return pointers

    def commit(
        self,
        weights: dict[int, Sequence[torch.Tensor]],
        buffer: Sequence[torch.Tensor],
    ) -> None:
        if not self.packed_layers:
            return
        if not buffer[0].is_cuda:
            for item in self.packed_layers:
                if not item.dst_rows:
                    continue
                for d, s in zip(weights[item.layer_idx], buffer):
                    d[item.dst_rows] = s[item.buf_rows]
            return

        rows = (
            self.indices.to(buffer[0].device, non_blocking=True)
            if self.indices is not None
            else None
        )
        offset = 0
        stream = torch.cuda.current_stream().cuda_stream
        for item in self.packed_layers:
            n = len(item.dst_rows)
            if not n:
                continue
            if item.contiguous:
                for ptr, src in zip(item.pointers, buffer):
                    size = src.nbytes // src.shape[0]
                    ce_copy_d2d(
                        ptr + item.dst_rows[0] * size,
                        src.data_ptr() + item.buf_rows[0] * size,
                        n * size,
                        stream,
                    )
            else:
                assert rows is not None
                indices = rows[offset : offset + 2 * n]
                offset += 2 * n
                for d, s, kernel in zip(weights[item.layer_idx], buffer, self.scatter):
                    if n <= 8 and kernel is not None:
                        kernel(_as_words(d), _as_words(s), indices)
                    else:
                        scatter_rows(_as_flat_rows(d), _as_flat_rows(s), indices, n)


def source_slots_for_dst(
    old_row: np.ndarray, new_row: np.ndarray, dst: np.ndarray
) -> np.ndarray:
    """Map changed destination slots to their pre-swap source slots.

    Exact even when replicated logical experts exist, because replicated slots
    are pinned (``old_row[s] == new_row[s]``) and moved slots are unique
    singletons.
    """
    if not dst.size:
        return np.empty(0, dtype=np.int64)
    inv_old = np.empty(int(old_row.max()) + 1, dtype=np.int64)
    inv_old[old_row[dst]] = dst
    return inv_old[new_row[dst]]


def plan_packed_transfer(
    old_map: np.ndarray,
    new_map: np.ndarray,
    start: int,
    rank: int,
    num_local: int,
) -> PackedTransfer:
    """Pack consecutive changed layers until any rank would exhaust ``num_local``."""
    num_ranks = old_map.shape[1] // num_local
    slots = [0] * num_ranks
    layers: list[PackedLayerCommit] = []
    sends: list[tuple[int, int, int, int]] = []
    end = start
    while end < len(old_map):
        dst = np.flatnonzero(old_map[end] != new_map[end])
        if dst.size:
            counts = np.bincount(dst // num_local, minlength=num_ranks)
            if (counts + slots > num_local).any():
                break
            src = source_slots_for_dst(old_map[end], new_map[end], dst)
            rows: list[int] = []
            first = slots[rank]
            for i, j in zip(src.tolist(), dst.tolist()):
                peer, row = divmod(j, num_local)
                if i // num_local == rank:
                    sends.append((end, i % num_local, peer, slots[peer]))
                if peer == rank:
                    rows.append(row)
                slots[peer] += 1
            layers.append(PackedLayerCommit(end, rows, list(range(first, slots[rank]))))
        end += 1
    return PackedTransfer(start, end, layers, sends)


def plan_all_packed_transfers(
    old_map: np.ndarray,
    new_map: np.ndarray,
    rank: int,
    num_local: int,
) -> list[PackedTransfer]:
    """Partition all changed layers into packed batches sharing one buffer."""
    batches: list[PackedTransfer] = []
    start = 0
    while start < len(old_map):
        batch = plan_packed_transfer(old_map, new_map, start, rank, num_local)
        if batch.packed_layers:
            batches.append(batch)
        assert batch.end_layer > start
        start = batch.end_layer
    return batches


class SymmMemPackedCommunicator:
    """Single-layer symmetric-memory receive buffer with Copy-Engine peer pushes."""

    def __init__(
        self,
        raw_buffer: torch.Tensor,
        hdl,
        local_views: list[torch.Tensor],
        peer_ptrs: list[list[int]],
        row_bytes: list[int],
        scatter: list[Callable | None],
        slots: int,
    ):
        self._raw_buffer = raw_buffer
        self._hdl = hdl
        self.buffer = local_views
        self._peer_ptrs = peer_ptrs
        self.row_bytes = row_bytes
        self.scatter = scatter

    @classmethod
    def try_create(
        cls,
        weights: dict[int, Sequence[torch.Tensor]],
        routed_layers: Sequence[int] | None,
        group: dist.ProcessGroup | None = None,
    ) -> SymmMemPackedCommunicator | None:
        """Create a symmetric-memory communicator if all ranks agree it is supported."""
        layer_ids = sorted(weights) if routed_layers is None else list(routed_layers)
        valid = bool(layer_ids)
        template: Sequence[torch.Tensor] = ()
        if valid:
            template = weights[layer_ids[0]]
            valid = bool(template) and all(
                t.is_cuda and _is_row_dense(t) for t in template
            )
        if valid:
            for lid in layer_ids[1:]:
                tensors = weights[lid]
                if len(tensors) != len(template) or any(
                    not (
                        w.is_cuda
                        and _is_row_dense(w)
                        and w.device == b.device
                        and w.shape == b.shape
                        and w.stride() == b.stride()
                        and w.dtype == b.dtype
                    )
                    for w, b in zip(tensors, template)
                ):
                    valid = False
                    break

        try:
            import torch.distributed._symmetric_memory as symm_mem
        except Exception:
            valid = False
            symm_mem = None

        device = template[0].device if template else torch.device("cpu")
        vote = torch.tensor(
            [0 if valid else 1],
            dtype=torch.int32,
            device=device,
        )
        dist.all_reduce(vote, op=dist.ReduceOp.SUM, group=group)
        if vote.item() != 0 or symm_mem is None:
            return None

        world = dist.get_world_size(group)
        rank = dist.get_rank(group)
        # Compute 16-byte aligned offsets in a single flat symmetric buffer.
        offsets: list[int] = []
        total_bytes = 0
        for t in template:
            offsets.append(total_bytes)
            total_bytes += (t.nbytes + 15) // 16 * 16

        raw = None
        hdl = None
        ok = True
        try:
            with torch.inference_mode(False):
                raw = symm_mem.empty(total_bytes, dtype=torch.uint8, device=device)
                pg = group if group is not None else dist.group.WORLD
                hdl = symm_mem.rendezvous(raw, group=pg)
                # Verify peer buffer access works across the full EP group.
                for peer in range(world):
                    hdl.get_buffer(peer, (total_bytes,), torch.uint8)
        except Exception as exc:
            logger.info("Cov-EPLB SymmMem unavailable, falling back to NCCL: %s", exc)
            ok = False

        vote_ok = torch.tensor([0 if ok else 1], dtype=torch.int32, device=device)
        dist.all_reduce(vote_ok, op=dist.ReduceOp.SUM, group=group)
        if vote_ok.item() != 0:
            return None

        assert raw is not None and hdl is not None
        slots = template[0].shape[0]
        row_bytes = [t.nbytes // slots for t in template]

        def _slice_views(buf: torch.Tensor) -> list[torch.Tensor]:
            return [
                buf.narrow(0, off, t.nbytes).view(t.dtype).view(t.shape[0], -1)
                for off, t in zip(offsets, template)
            ]

        peer_ptrs = []
        local_views: list[torch.Tensor] = []
        for peer in range(world):
            pbuf = hdl.get_buffer(peer, (total_bytes,), torch.uint8)
            views = _slice_views(pbuf)
            peer_ptrs.append([v.data_ptr() for v in views])
            if peer == rank:
                local_views = views

        scatter: list[Callable | None] = [None] * len(template)
        if has_cutedsl() and torch.cuda.get_device_capability(device)[0] >= 9:
            for i, width in enumerate(row_bytes):
                if width % 4096 == 0 and all(
                    weights[lid][i].data_ptr() % 16 == 0 for lid in layer_ids
                ):
                    try:
                        scatter[i] = compile_scatter(slots, width // 4)
                    except Exception as exc:
                        logger.warning(
                            "Cov-EPLB CuTe scatter compile failed for tensor %d: %s",
                            i,
                            exc,
                        )

        logger.info(
            "Cov-EPLB enabled SymmMem Copy-Engine packed transfer "
            "(buffer_bytes=%d, cute_scatter=%d/%d)",
            total_bytes,
            sum(s is not None for s in scatter),
            len(scatter),
        )
        return cls(raw, hdl, local_views, peer_ptrs, row_bytes, scatter, slots)

    def barrier(self) -> None:
        """Lightweight NVLink symmetric-memory barrier (falls back to all_reduce)."""
        if hasattr(self._hdl, "barrier"):
            self._hdl.barrier(channel=0)
        else:
            dist.all_reduce(torch.ones(1, device=self._raw_buffer.device))

    def push_packed(
        self,
        sends: list[tuple[int, int, int, int]],
        pointers: dict[int, list[int]],
    ) -> None:
        """Push local source rows into peers' symmetric receive buffers via CE."""
        stream = torch.cuda.current_stream().cuda_stream
        for layer, src, peer, row in sends:
            for d, s, n in zip(self._peer_ptrs[peer], pointers[layer], self.row_bytes):
                ce_copy_d2d(d + row * n, s + src * n, n, stream)
