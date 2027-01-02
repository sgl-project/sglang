# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-project/vllm#75288, Copyright contributors to the vLLM project.

from functools import cache

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


@cache
def compile_scatter(slots: int, words: int):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

    @cute.kernel
    def scatter(dst, src, rows):
        tid, _, _ = cute.arch.thread_idx()
        tile, slot, _ = cute.arch.block_idx()
        col = (tile * 256 + tid) * 4
        src_row = cutlass.Int64(rows[rows.shape[0] // 2 + slot])
        dst_row = cutlass.Int64(rows[slot])
        send = src.iterator + src_row * src.shape[1] + col
        recv = dst.iterator + dst_row * dst.shape[1] + col
        layout = cute.make_layout((4,))
        vec = cute.make_rmem_tensor((4,), cutlass.Int32)
        cute.autovec_copy(cute.make_tensor(send, layout), vec)
        cute.autovec_copy(vec, cute.make_tensor(recv, layout))

    @cute.jit
    def launch(dst, src, rows, stream):
        scatter(dst, src, rows).launch(
            grid=(dst.shape[1] // 1024, rows.shape[0] // 2, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    data = make_fake_tensor(cutlass.Int32, (slots, words), (words, 1), assumed_align=16)
    indices = make_fake_tensor(
        cutlass.Int32, (cute.sym_int(divisibility=2),), (1,), assumed_align=4
    )
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(launch, data, data, indices, stream, options="--enable-tvm-ffi")


if triton is not None:

    @triton.jit
    def _copy_rows_kernel(dst, src, rows, n, words, BLOCK: tl.constexpr):
        i = tl.program_id(0)
        d = tl.load(rows + i).to(tl.int64)
        s = tl.load(rows + n + i).to(tl.int64)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        values = tl.load(src + s * words + col, mask=col < words)
        tl.store(dst + d * words + col, values, mask=col < words)


def scatter_rows(dst, src, rows, n):
    if not dst.is_cuda or triton is None:
        dst[rows[:n]] = src[rows[n:]]
        return
    words = dst.shape[1]
    _copy_rows_kernel[(n, triton.cdiv(words, 4096))](
        dst, src, rows, n, words, BLOCK=4096
    )
