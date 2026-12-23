"""Vectorized 128-bit CuTe DSL scatter kernel for small discontiguous expert commits.

Adapted from vllm-project/vllm#75288 (_packed_scatter.py). Copies 4 KiB per CTA
with one 128-bit (4 x int32) vector per thread, falling back to Triton when
CuTe DSL is unavailable or row width is not 4 KiB-aligned.
"""

from __future__ import annotations

from functools import cache

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    _HAS_TRITON = False


def has_cutedsl() -> bool:
    try:
        import cutlass  # noqa: F401
        import cutlass.cute  # noqa: F401

        return True
    except Exception:
        return False


@cache
def compile_scatter(slots: int, words: int):
    """Compile a CuTe DSL 128-bit scatter kernel for ``[slots, words]`` int32 views."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

    @cute.kernel
    def _scatter_kernel(dst, src, rows):
        tid, _, _ = cute.arch.thread_idx()
        tile, slot, _ = cute.arch.block_idx()
        col = (tile * 256 + tid) * 4
        send = (
            src.iterator + cutlass.Int64(rows[rows.shape[0] // 2 + slot]) * src.shape[1]
        )
        recv = dst.iterator + cutlass.Int64(rows[slot]) * dst.shape[1]
        layout = cute.make_layout((4,))
        vec = cute.make_rmem_tensor((4,), cutlass.Int32)
        cute.autovec_copy(cute.make_tensor(send + col, layout), vec)
        cute.autovec_copy(vec, cute.make_tensor(recv + col, layout))

    @cute.jit
    def _scatter_entry(dst, src, rows, stream):
        _scatter_kernel(dst, src, rows).launch(
            grid=(dst.shape[1] // 1024, rows.shape[0] // 2, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    data = make_fake_tensor(cutlass.Int32, (slots, words), (words, 1), assumed_align=16)
    indices = make_fake_tensor(
        cutlass.Int32, (cute.sym_int(divisibility=2),), (1,), assumed_align=4
    )
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        _scatter_entry, data, data, indices, stream, options="--enable-tvm-ffi"
    )


if _HAS_TRITON:

    @triton.jit
    def _copy_rows_kernel(
        dst_ptr,
        src_ptr,
        rows_ptr,
        num_rows,
        row_len,
        BLOCK: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        tile_idx = tl.program_id(1)
        dst_row = tl.load(rows_ptr + row_idx).to(tl.int64)
        src_row = tl.load(rows_ptr + num_rows + row_idx).to(tl.int64)
        offs = tile_idx * BLOCK + tl.arange(0, BLOCK)
        mask = offs < row_len
        vals = tl.load(src_ptr + src_row * row_len + offs, mask=mask)
        tl.store(dst_ptr + dst_row * row_len + offs, vals, mask=mask)


def scatter_rows(
    dst: torch.Tensor, src: torch.Tensor, rows: torch.Tensor, n: int
) -> None:
    """Scatter ``n`` rows from ``src`` into ``dst`` using ``rows = [dst..., src...]``."""
    if not dst.is_cuda or not _HAS_TRITON:
        dst_idx = rows[:n].long()
        src_idx = rows[n : 2 * n].long()
        dst[dst_idx] = src[src_idx]
        return
    row_len = dst.numel() // dst.shape[0]
    block = max(1, 16384 // dst.element_size())
    _copy_rows_kernel[(n, triton.cdiv(row_len, block))](
        dst, src, rows, n, row_len, BLOCK=block
    )
