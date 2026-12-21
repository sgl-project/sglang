import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows"])
def _stage(
    dst,
    dst_positions,
    src,
    positions,
    rows,
    STRIDE_ROW: tl.constexpr,
    STRIDE_HEAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    src_offset = row * STRIDE_ROW + (col // HEAD_DIM) * STRIDE_HEAD + col % HEAD_DIM
    value = tl.load(src + src_offset, (row < rows) & (col < WIDTH), other=0)
    tl.store(dst + row * WIDTH + col, value, col < WIDTH)
    if tile == 0:
        # Position zero refers to a valid RoPE row for every padding token.
        pos = tl.load(positions + row, row < rows, other=0)
        tl.store(dst_positions + row, pos)


def stage_prefill_wo_a(dst, dst_positions, src, positions):
    """Pack a possibly head-padded view and refresh both padding and live positions."""
    width = src.shape[1] * src.shape[2]
    block = 1024
    _stage[(triton.cdiv(width, block), dst.shape[0])](
        dst,
        dst_positions,
        src,
        positions,
        src.shape[0],
        src.stride(0),
        src.stride(1),
        src.shape[2],
        width,
        block,
    )
