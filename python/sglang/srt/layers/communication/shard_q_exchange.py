"""Symmetric-memory workspace for the DSA prefill shard-Q exchange.

One workspace per head-sharded group: a q buffer that receives every rank's
heads of this rank's row block, and an output buffer that receives this rank's
heads of every row. Peers push straight into them (kernels/ops/communication/
shard_q_push.py); a barrier before a push keeps a peer from overwriting rows
its owner still reads, and one after it publishes the writes. The DCP group's
exchange also runs the prefill KV / index-K gathers (``gather_rows``).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from sglang.kernels.ops.communication.shard_q_push import (
    multicast_rows,
    push_cols_to_peers,
    push_rows_to_peers,
    push_words_to_peers,
)


class ShardQExchange:
    def __init__(self, group: dist.ProcessGroup) -> None:
        self.group = group
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self._buffers: dict[str, tuple[torch.Tensor, object, torch.Tensor]] = {}
        self._unmappable: dict[str, int] = {}

    def _buffer(
        self, name: str, nbytes: int, device: torch.device, *, may_fail: bool = False
    ):
        """Symmetric byte buffer ``name`` of at least ``nbytes``, with its
        handle and every rank's base address. Growing it is collective; with
        ``may_fail`` a growth some rank cannot map returns None on every rank."""
        entry = self._buffers.get(name)
        if entry is None or entry[0].numel() < nbytes:
            if nbytes >= self._unmappable.get(name, nbytes + 1):
                return None
            if entry is not None:
                entry[1].barrier(channel=0)
                torch.cuda.current_stream().synchronize()
            if may_fail:
                storage = self._try_empty(nbytes, device)
                if storage is None:
                    self._unmappable[name] = nbytes
                    return None
            else:
                storage = symm_mem.empty(nbytes, dtype=torch.uint8, device=device)
            handle = symm_mem.rendezvous(storage, self.group)
            ptrs = torch.tensor(handle.buffer_ptrs, dtype=torch.int64, device=device)
            entry = (storage, handle, ptrs)
            self._buffers[name] = entry
        return entry

    def _try_empty(self, nbytes: int, device: torch.device) -> Optional[torch.Tensor]:
        # Symmetric memory is mapped outside the caching allocator: return its free blocks first.
        torch.cuda.empty_cache()
        try:
            storage = symm_mem.empty(nbytes, dtype=torch.uint8, device=device)
        except RuntimeError as error:
            if "out of memory" not in str(error).lower():
                raise
            storage = None
        ok = torch.tensor([storage is not None], dtype=torch.int32, device=device)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=self.group)
        return storage if ok.item() else None

    def gather_rows(
        self,
        name: str,
        src: torch.Tensor,
        dst_rows: torch.Tensor,
        rows: int,
        *,
        src_rows: Optional[torch.Tensor] = None,
        side: Optional[torch.Tensor] = None,
    ) -> Optional[tuple[torch.Tensor, Optional[torch.Tensor]]]:
        """Every rank's local rows into one ``[rows, W]`` uint8 layout: row
        ``src_rows[k]`` (or ``k``) of ``src`` ``[N, W]`` lands at row
        ``dst_rows[k]``, and ``side[k]`` (a 4-byte word) at word ``dst_rows[k]``
        of a ``[rows]`` int32 region. Views of the buffer, valid until the next
        call with ``name``; None on every rank without multicast or memory."""
        width = src.shape[1]
        main_bytes = rows * width
        side_bytes = rows * 4 if side is not None else 0
        entry = self._buffer(name, main_bytes + side_bytes, src.device, may_fail=True)
        if entry is None or not entry[1].multicast_ptr:
            return None
        storage, handle, ptrs = entry
        handle.barrier(channel=0)
        multicast_rows(src, dst_rows, handle.multicast_ptr, src_rows=src_rows)
        if side is not None:
            push_words_to_peers(side, dst_rows, ptrs, dst_off=main_bytes // 4)
        handle.barrier(channel=0)
        main = storage[:main_bytes].view(rows, width)
        if side is None:
            return main, None
        return main, storage[main_bytes : main_bytes + side_bytes].view(torch.int32)

    def exchange_q(
        self, q: torch.Tensor, bounds: torch.Tensor, *, max_count: int, count: int
    ) -> torch.Tensor:
        """``[rows, H, D]`` head-sharded q -> this rank's ``count`` rows of
        ``bounds`` (device int32, ``world + 1``) with every rank's heads,
        ``[count, world * H, D]`` (a view of the buffer)."""
        _, heads, dim = q.shape
        row_bytes = heads * dim * q.element_size()
        storage, handle, ptrs = self._buffer(
            "q", max(max_count, 1) * self.world * row_bytes, q.device
        )
        handle.barrier(channel=0)
        push_rows_to_peers(
            q.contiguous(),
            ptrs,
            bounds,
            max_count=max_count,
            dst_stride_bytes=self.world * row_bytes,
            dst_col_bytes=self.rank * row_bytes,
        )
        handle.barrier(channel=0)
        return (
            storage[: count * self.world * row_bytes]
            .view(q.dtype)
            .view(count, self.world * heads, dim)
        )

    def exchange_out(self, out: torch.Tensor, *, row0: int, rows: int) -> torch.Tensor:
        """This rank's ``[count, world * H, Dv]`` rows, starting at batch row
        ``row0`` -> its heads of every row, ``[rows, H, Dv]`` (a view of the
        buffer, valid until the next call)."""
        count, all_heads, dim = out.shape
        heads = all_heads // self.world
        row_bytes = heads * dim * out.element_size()
        storage, handle, ptrs = self._buffer("out", rows * row_bytes, out.device)
        handle.barrier(channel=0)
        push_cols_to_peers(out.view(count, self.world, heads, dim), ptrs, row0=row0)
        handle.barrier(channel=0)
        return storage[: rows * row_bytes].view(out.dtype).view(rows, heads, dim)


_exchanges: dict[tuple[int, str], Optional[ShardQExchange]] = {}


def get_shard_q_exchange(group: dist.ProcessGroup) -> Optional[ShardQExchange]:
    """The group's exchange, or None without symmetric memory (NCCL fallback)."""
    key = (id(group), getattr(group, "group_name", ""))
    if key not in _exchanges:
        try:
            probe = symm_mem.empty(16, dtype=torch.uint8, device="cuda")
        except Exception:
            probe = None
        # rendezvous is collective: enter it only if every rank allocated.
        ok = torch.tensor([probe is not None], dtype=torch.int32, device="cuda")
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
        exchange = None
        if ok.item():
            try:
                symm_mem.rendezvous(probe, group)
                rdv_ok = 1
            except Exception:
                rdv_ok = 0
            # Agree across the group so an asymmetric rendezvous failure cannot
            # split ranks between symmetric-memory and NCCL fallback.
            ok.fill_(rdv_ok)
            dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
            if ok.item():
                exchange = ShardQExchange(group)
        _exchanges[key] = exchange
    return _exchanges[key]
