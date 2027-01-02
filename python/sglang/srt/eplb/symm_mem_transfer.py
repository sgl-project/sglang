# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-project/vllm#75288, Copyright contributors to the vLLM project.

from __future__ import annotations

import ctypes
import logging
from functools import cache
from typing import Callable

import msgspec
import numpy as np
import torch
import torch.distributed as dist

from sglang.srt.eplb._packed_scatter import compile_scatter, scatter_rows

logger = logging.getLogger(__name__)


@cache
def _copy_fn():
    try:
        from cuda.bindings import runtime
    except ImportError:
        fn = ctypes.CDLL("libcudart.so").cudaMemcpyAsync
        ptr = ctypes.c_void_p
        fn.argtypes = [ptr, ptr, ctypes.c_size_t, ctypes.c_int, ptr]
        fn.restype = ctypes.c_int
        return lambda dst, src, size, stream: fn(dst, src, size, 3, stream)

    d2d = runtime.cudaMemcpyKind.cudaMemcpyDeviceToDevice
    return lambda dst, src, size, stream: runtime.cudaMemcpyAsync(
        dst, src, size, d2d, stream
    )[0]


def ce_copy_d2d(dst: int, src: int, size: int, stream: int):
    err = _copy_fn()(dst, src, size, stream)
    if int(err):
        raise RuntimeError(f"EPLB cudaMemcpyAsync failed: {err}")


class _LayerCommit(msgspec.Struct):
    layer_id: int
    dst_rows: list[int]
    start: int

    @property
    def contiguous(self):
        rows = self.dst_rows
        return bool(rows) and rows[-1] - rows[0] + 1 == len(rows)


class PackedTransfer(msgspec.Struct):
    layers: list[_LayerCommit] = []
    sends: list[tuple[int, int, int, int]] = []  # layer, source, peer, buffer row
    indices: torch.Tensor | None = None
    scatter: list[Callable | None] = []

    @property
    def layer_ids(self):
        return [item.layer_id for item in self.layers]

    def prepare_indices(self, weights, comm):
        pointers = {}
        rows = []
        for item in self.layers:
            pointers[item.layer_id] = [w.data_ptr() for w in weights[item.layer_id]]
            if item.dst_rows and not item.contiguous:
                rows.extend(item.dst_rows)
                rows.extend(range(item.start, item.start + len(item.dst_rows)))
        if rows:
            # Each batch owns its pinned source until the async H2D copy retires.
            self.indices = torch.tensor(
                rows, dtype=torch.int32, pin_memory=comm.local_views[0].is_cuda
            )
            self.scatter = comm.scatter
        return pointers

    def commit(self, weights, local_views, stream):
        if self.indices is not None:
            rows = self.indices.to(local_views[0].device, non_blocking=True)
        offset = 0
        for item in self.layers:
            n = len(item.dst_rows)
            if not n:
                continue
            components = weights[item.layer_id]
            if item.contiguous:
                for dst, src in zip(components, local_views):
                    first = item.dst_rows[0]
                    if dst.is_cuda:
                        size = src[0].nbytes
                        ce_copy_d2d(
                            dst.data_ptr() + first * size,
                            src.data_ptr() + item.start * size,
                            n * size,
                            stream,
                        )
                    else:
                        dst[first : first + n].copy_(src[item.start : item.start + n])
                continue

            indices = rows[offset : offset + 2 * n]
            offset += 2 * n
            for dst, src, kernel in zip(components, local_views, self.scatter):
                if n <= 8 and kernel is not None and dst.data_ptr() % 16 == 0:
                    kernel(dst, src, indices)
                else:
                    scatter_rows(dst, src, indices, n)


def source_slots_for_dst(old_row, new_row, dst, capacity):
    size = len(old_row)
    slots = np.arange(size)
    local = np.full((size // capacity, size), size, dtype=np.int64)
    np.minimum.at(local, (slots // capacity, old_row), slots)
    wanted = new_row[dst]
    src = local[dst // capacity, wanted]
    missing = src == size
    if missing.any():
        src[missing] = local.min(axis=0)[wanted[missing]]
    return src


def plan_all_packed_transfers(
    old_map, new_map, layer_ids, rank, num_local, max_layers_per_batch=None
) -> list[PackedTransfer]:
    old_map, new_map = np.asarray(old_map), np.asarray(new_map)
    world = old_map.shape[1] // num_local
    used = [0] * world
    batches = []
    batch = PackedTransfer()
    for layer in layer_ids:
        old, new = old_map[layer], new_map[layer]
        dst = np.flatnonzero(old != new)
        if not dst.size:
            continue
        # Every rank splits at the same layer, even ranks with no local moves.
        counts = np.bincount(dst // num_local, minlength=world)
        if (max_layers_per_batch and len(batch.layers) == max_layers_per_batch) or (
            counts + used > num_local
        ).any():
            batches.append(batch)
            batch = PackedTransfer()
            used = [0] * world

        item = _LayerCommit(layer, [], used[rank])
        batch.layers.append(item)
        src = source_slots_for_dst(old, new, dst, num_local)
        for i, j in zip(src.tolist(), dst.tolist()):
            peer, row = divmod(j, num_local)
            if i // num_local == rank:
                batch.sends.append((layer, i % num_local, peer, used[peer]))
            if peer == rank:
                item.dst_rows.append(row)
            used[peer] += 1
    if batch.layers:
        batches.append(batch)
    return batches


def _all_ready(vote, ok):
    vote.fill_(int(ok))
    dist.all_reduce(vote, op=dist.ReduceOp.MIN)
    return bool(vote.item())


def _scatter_kernel(t):
    if (
        not t.is_cuda
        or t[0].nbytes % 4096
        or torch.cuda.get_device_capability(t.device)[0] < 9
    ):
        return None
    try:
        return compile_scatter(*t.shape)
    except ImportError:
        return None
    except Exception as exc:
        logger.warning("EPLB CuTe scatter unavailable: %s", exc)
        return None


class SymmMemPackedCommunicator:
    def __init__(self, raw, hdl, buffers, offsets, template, fmt):
        self._raw = raw
        self._hdl = hdl
        self.fmt = fmt
        self.local_views = [
            raw.narrow(0, off, t.nbytes).view(torch.int32).view(t.shape)
            for off, t in zip(offsets, template)
        ]
        self._peer_ptrs = [[buf.data_ptr() + off for off in offsets] for buf in buffers]
        self._row_bytes = [t[0].nbytes for t in template]
        self.scatter = [_scatter_kernel(t) for t in template]

    @classmethod
    def try_create(cls, template, fmt, vote):
        offsets = []
        total_bytes = 0
        for t in template:
            offsets.append(total_bytes)
            total_bytes += (t.nbytes + 15) // 16 * 16

        try:
            import torch.distributed._symmetric_memory as symm_mem

            _copy_fn()
            with torch.inference_mode(False):
                raw = symm_mem.empty(total_bytes, dtype=torch.uint8, device=vote.device)
        except Exception as exc:
            logger.info("EPLB SymmMem allocation unavailable: %s", exc)
            raw = None
        # Rendezvous is collective. No peer may enter after a failed allocation.
        if not _all_ready(vote, raw is not None):
            return None
        try:
            with torch.inference_mode(False):
                hdl = symm_mem.rendezvous(raw, group=dist.group.WORLD)
                buffers = [
                    hdl.get_buffer(peer, (total_bytes,), torch.uint8)
                    for peer in range(dist.get_world_size())
                ]
        except Exception as exc:
            logger.info("EPLB SymmMem rendezvous unavailable: %s", exc)
            buffers = None
        if not _all_ready(vote, buffers is not None):
            return None

        comm = cls(raw, hdl, buffers, offsets, template, fmt)
        if dist.get_rank() == 0:
            logger.info(
                "SymmMemPackedTransfer: enabled Copy-Engine transfer "
                "(buffer_bytes=%d, cute_scatter=%d/%d)",
                total_bytes,
                sum(k is not None for k in comm.scatter),
                len(template),
            )
        return comm

    def barrier(self, channel=0):
        try:
            barrier = self._hdl.barrier
        except AttributeError:
            dist.all_reduce(self._raw.new_zeros(1))
        else:
            barrier(channel=channel)

    def push_packed(self, sends, pointers, stream):
        for layer, src, peer, row in sends:
            for d, s, n in zip(self._peer_ptrs[peer], pointers[layer], self._row_bytes):
                ce_copy_d2d(d + row * n, s + src * n, n, stream)
