"""Resolve a HiSparse miss plan against host block frames backed by SSD.

The plan-only swap-in (``load_blocks_to_device_buffer_mha`` with ``skip_io``)
records ``miss_src`` from the request's host-location table. Under the SSD tier
that table holds ``SSD_POS_BASE - pos`` for every token position, so each miss
names its token. This kernel maps every missed (request, block) of one layer to
a host frame, takes a frame off the layer's free stack and emits SSD reads for
blocks that are not resident, and rewrites ``miss_src`` to host slots so that
``copy_cache_planned_mha`` can finish the swap-in.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    import tvm_ffi

# miss_src values at or below this encode a token position as SSD_POS_BASE - pos;
# -1 stays free for the host table's "unallocated" sentinel.
SSD_POS_BASE = -2

ERROR_OUT_OF_FRAMES = 1
_SSD_POS_BASE = tl.constexpr(SSD_POS_BASE)
_ERROR_OUT_OF_FRAMES = tl.constexpr(ERROR_OUT_OF_FRAMES)

# Rows of the request tensor SSDIoEngine.run consumes (IoReq in ssd_io.cu):
# [file offset, host address, len | op << 32 | file index << 48], int64.
IO_REQ_WORDS = 3
IO_OP_READ = 0
IO_OP_WRITE = 1
_IO_REQ_WORDS = tl.constexpr(IO_REQ_WORDS)
_IO_OP_READ = tl.constexpr(IO_OP_READ)

# SSDIoEngine.error() codes; mirrors ErrorCode in ssd_io.cu.
SSD_IO_ERRORS = {
    1: "a read or write failed",
    2: "a request addressed host memory outside the registered regions",
    3: "a request named a file index out of range",
    4: "no request completed for 10 s",
}


@cache_once
def _ssd_io_engine_cls() -> type:
    # Not at module scope: every HiSparse server imports this module, XPU ones
    # included, and those may not have tvm_ffi.
    import tvm_ffi

    load_jit(
        "ssd_io", cuda_files=["kvcacheio/ssd_io.cu"], header_only=False
    ).register_once()

    @tvm_ffi.register_object("sgl.SSDIoEngine")
    class SSDIoEngine(tvm_ffi.Object):
        def __init__(self, *args) -> None:
            self.__ffi_init__(*args)

    return SSDIoEngine


def open_ssd_io_engine(
    *, paths: list[str], writable: bool, num_threads: int, regions: list[torch.Tensor]
) -> tvm_ffi.Object:
    """Open ``paths`` with O_DIRECT for GPU-submitted I/O into pinned ``regions``.

    ``engine.run(reqs, count)`` serves ``reqs[:count]`` (CUDA int64
    [N, IO_REQ_WORDS] rows, ``count`` a CUDA int32 [1] read on the device) and
    makes the current stream wait until they are done. It is one kernel launch,
    so it can be captured in a CUDA graph. ``engine.error()`` is a sticky code
    from ``SSD_IO_ERRORS``, 0 while every request succeeded. Host addresses,
    file offsets and lengths must suit O_DIRECT (4 KiB-aligned).
    """
    return _ssd_io_engine_cls()(
        paths,
        writable,
        num_threads,
        [t.data_ptr() for t in regions],
        [t.numel() * t.element_size() for t in regions],
    )


@triton.jit
def _resolve_ssd_misses_kernel(
    miss_src_ptr,
    miss_src_stride,
    miss_count_ptr,
    top_k_blocks_ptr,
    top_k_stride,
    req_pool_indices_ptr,
    num_real_reqs_ptr,
    frame_of_ptr,
    frame_of_stride,
    frame_owner_ptr,
    last_use_ptr,
    step_ptr,
    free_frames_ptr,
    free_count_ptr,
    io_reqs_ptr,
    io_count_ptr,
    error_ptr,
    layer,
    num_layers,
    max_blocks,
    host_k_addr,
    host_v_addr,
    item_size_bytes,
    num_files,
    BLOCK_TOKENS: tl.constexpr,
    NUM_TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    num_real = tl.load(num_real_reqs_ptr)
    cnt = tl.load(miss_count_ptr + row)
    if (row < num_real) & (cnt > 0):
        req = tl.load(req_pool_indices_ptr + row).to(tl.int64)
        ks = tl.arange(0, K_PAD)
        blocks = tl.load(
            top_k_blocks_ptr + row * top_k_stride + ks, mask=ks < NUM_TOP_K, other=-1
        )
        valid_k = (ks < NUM_TOP_K) & (blocks >= 0) & (blocks < max_blocks)
        # A repeated block id resolves through its first occurrence only.
        earlier_dup = (
            (blocks[:, None] == blocks[None, :])
            & (ks[None, :] < ks[:, None])
            & valid_k[None, :]
        )
        first = valid_k & (tl.sum(earlier_dup.to(tl.int32), axis=1) == 0)

        row_src = miss_src_ptr + row * miss_src_stride
        need = tl.zeros([K_PAD], dtype=tl.int32)
        for start in range(0, cnt, CHUNK):
            cols = start + tl.arange(0, CHUNK)
            src = tl.load(row_src + cols, mask=cols < cnt, other=0)
            encoded = (cols < cnt) & (src <= _SSD_POS_BASE)
            blk = ((_SSD_POS_BASE - src) // BLOCK_TOKENS).to(tl.int32)
            hit = (blk[:, None] == blocks[None, :]) & encoded[:, None] & first[None, :]
            need = tl.maximum(need, tl.max(hit.to(tl.int32), axis=0))
        need_b = need > 0

        frame_ptrs = frame_of_ptr + req * frame_of_stride + blocks
        frame = tl.load(frame_ptrs, mask=need_b, other=-1)
        alloc = need_b & (frame < 0)
        n_alloc = tl.sum(alloc.to(tl.int32), axis=0)
        ok = n_alloc >= 0
        if n_alloc > 0:
            old = tl.atomic_add(free_count_ptr, -n_alloc)
            ok = old >= n_alloc
            if ok:
                rank = tl.cumsum(alloc.to(tl.int32), axis=0) - 1
                new_frame = tl.load(
                    free_frames_ptr + (old - 1 - rank), mask=alloc, other=-1
                )
                tl.store(frame_ptrs, new_frame, mask=alloc)
                ext = req * max_blocks + blocks.to(tl.int64)
                tl.store(frame_owner_ptr + new_frame, ext, mask=alloc)
                frame = tl.where(alloc, new_frame, frame)

                block_bytes = BLOCK_TOKENS * item_size_bytes
                file_off = ((ext // num_files) * num_layers + layer) * 2 * block_bytes
                host_off = frame.to(tl.int64) * BLOCK_TOKENS * item_size_bytes
                word2 = block_bytes | (_IO_OP_READ << 32) | ((ext % num_files) << 48)
                io_base = tl.atomic_add(io_count_ptr, 2 * n_alloc)
                req_k = io_reqs_ptr + (io_base + 2 * rank).to(tl.int64) * _IO_REQ_WORDS
                req_v = req_k + _IO_REQ_WORDS
                tl.store(req_k, file_off, mask=alloc)
                tl.store(req_k + 1, host_k_addr + host_off, mask=alloc)
                tl.store(req_k + 2, word2, mask=alloc)
                tl.store(req_v, file_off + block_bytes, mask=alloc)
                tl.store(req_v + 1, host_v_addr + host_off, mask=alloc)
                tl.store(req_v + 2, word2, mask=alloc)
            else:
                # Give the frames back and drop this row's copies; the caller
                # must treat a nonzero error as fatal for the step.
                tl.atomic_add(free_count_ptr, n_alloc)
                tl.atomic_or(error_ptr, _ERROR_OUT_OF_FRAMES)
                tl.store(miss_count_ptr + row, 0)

        if ok:
            step = tl.load(step_ptr)
            tl.store(last_use_ptr + frame, step + tl.zeros_like(frame), mask=need_b)
            for start in range(0, cnt, CHUNK):
                cols = start + tl.arange(0, CHUNK)
                src = tl.load(row_src + cols, mask=cols < cnt, other=0)
                encoded = (cols < cnt) & (src <= _SSD_POS_BASE)
                pos = _SSD_POS_BASE - src
                blk = (pos // BLOCK_TOKENS).to(tl.int32)
                hit = (
                    (blk[:, None] == blocks[None, :])
                    & encoded[:, None]
                    & first[None, :]
                )
                f = tl.max(tl.where(hit, frame[None, :], -1), axis=1).to(tl.int64)
                slot = f * BLOCK_TOKENS + pos % BLOCK_TOKENS
                tl.store(row_src + cols, slot, mask=encoded & (f >= 0))


def resolve_ssd_misses(
    *,
    miss_src: torch.Tensor,
    miss_count: torch.Tensor,
    top_k_blocks: torch.Tensor,
    req_pool_indices: torch.Tensor,
    num_real_reqs: torch.Tensor,
    frame_of: torch.Tensor,
    frame_owner: torch.Tensor,
    last_use: torch.Tensor,
    step: torch.Tensor,
    free_frames: torch.Tensor,
    free_count: torch.Tensor,
    io_reqs: torch.Tensor,
    io_count: torch.Tensor,
    error: torch.Tensor,
    layer: int,
    num_layers: int,
    host_k_addr: int,
    host_v_addr: int,
    item_size_bytes: int,
    block_tokens: int,
    num_files: int,
    chunk: int = 256,
) -> None:
    """Map one layer's encoded misses to host frames and emit SSD reads.

    Per-layer state: ``frame_of`` [max_reqs, max_blocks] int32 (-1 = not
    resident), ``frame_owner`` [num_frames] int64 (req * max_blocks + block),
    ``last_use`` [num_frames] int32, ``free_frames`` [num_frames] int32 stack
    with ``free_count`` [1] int32 entries. Frame ``f`` starts at host slot
    ``f * block_tokens``. ``io_count`` is reset here; at most
    ``2 * bs * num_top_k`` rows of ``io_reqs`` [N, 3] int64 are written, one K
    and one V read of ``block_tokens * item_size_bytes`` bytes per new frame.
    The file holding (req, block) is ``(req * max_blocks + block) % num_files``.
    """
    bs, num_top_k = top_k_blocks.shape
    max_blocks = frame_of.size(1)
    assert miss_src.dtype == torch.int64 and miss_count.dtype == torch.int32
    assert top_k_blocks.dtype == torch.int32 and frame_of.dtype == torch.int32
    assert frame_owner.dtype == torch.int64 and free_frames.dtype == torch.int32
    assert io_reqs.dtype == torch.int64 and io_reqs.shape[1] == IO_REQ_WORDS
    assert io_reqs.shape[0] >= 2 * bs * num_top_k
    assert frame_of.stride(1) == 1 and top_k_blocks.stride(1) == 1
    assert miss_src.stride(1) == 1 and io_reqs.is_contiguous()
    io_count.zero_()
    _resolve_ssd_misses_kernel[(bs,)](
        miss_src,
        miss_src.stride(0),
        miss_count,
        top_k_blocks,
        top_k_blocks.stride(0),
        req_pool_indices,
        num_real_reqs,
        frame_of,
        frame_of.stride(0),
        frame_owner,
        last_use,
        step,
        free_frames,
        free_count,
        io_reqs,
        io_count,
        error,
        layer,
        num_layers,
        max_blocks,
        host_k_addr,
        host_v_addr,
        item_size_bytes,
        num_files,
        BLOCK_TOKENS=block_tokens,
        NUM_TOP_K=num_top_k,
        K_PAD=triton.next_power_of_2(num_top_k),
        CHUNK=chunk,
    )
