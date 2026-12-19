import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

MIS_CONV_TILE_ROWS = 16


@gluon.jit
def _mis_branch_conv_tile(
    x,
    weights,
    bias,
    table,
    stride_x,
    SW0: gl.constexpr,
    SW1: gl.constexpr,
    CACHE_TYPE: gl.constexpr,
    HAS_BIAS: gl.constexpr,
    SILU: gl.constexpr,
    BM: gl.constexpr,
):
    BD: gl.constexpr = 256
    tile = table + 6 * gl.program_id(0)
    src = gl.load(tile)
    dst = gl.load(tile + 1)
    count = gl.load(tile + 2)
    query_start = gl.load(tile + 3)
    history_end = gl.load(tile + 4)
    new_branch = gl.load(tile + 5)

    # A lane owns all tokens for its features, so window shifts stay in registers.
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [1, 2], [1, 0])
    row_layout: gl.constexpr = gl.SliceLayout(1, layout)
    col_layout: gl.constexpr = gl.SliceLayout(0, layout)
    row = gl.arange(0, BM * 2, layout=row_layout) - 3
    col = gl.program_id(1) * BD + gl.arange(0, BD, layout=col_layout)
    input_row = gl.where(row < 0, history_end + row, src + row)
    x_values = gl.load(
        x + input_row[:, None].to(gl.int64) * stride_x + col[None, :],
        (input_row[:, None] >= query_start) & (row[:, None] < count),
        0,
    )
    if CACHE_TYPE != x.dtype.element_ty:
        x_values = gl.where(
            ((row < 0) & (new_branch != 0))[:, None],
            x_values.to(CACHE_TYPE).to(x.dtype.element_ty),
            x_values,
        )
    m = gl.arange(0, BM, layout=row_layout)
    acc = gl.full((BM, BD), 0, gl.float32, layout)
    if HAS_BIAS:
        acc += gl.load(bias + col)[None, :].to(gl.float32)
    for tap in gl.static_range(4):
        shifted = (m + tap)[:, None] + gl.full((BM, BD), 0, gl.int32, layout)
        w = gl.load(weights + col * SW0 + tap * SW1)
        acc += gl.gather(x_values, shifted, 0) * w[None, :]
    if SILU:
        acc = acc / (1 + gl.exp(-acc))
    return acc, dst, m, col, count


@gluon.jit(do_not_specialize=["stride_x"])
def _mis_branch_conv(
    x,
    weights,
    bias,
    table,
    out,
    stride_x,
    D: gl.constexpr,
    SW0: gl.constexpr,
    SW1: gl.constexpr,
    CACHE_TYPE: gl.constexpr,
    HAS_BIAS: gl.constexpr,
    SILU: gl.constexpr,
    BM: gl.constexpr,
):
    acc, dst, m, col, count = _mis_branch_conv_tile(
        x, weights, bias, table, stride_x, SW0, SW1, CACHE_TYPE, HAS_BIAS, SILU, BM
    )
    gl.store(
        out + (dst + m[:, None]).to(gl.int64) * D + col[None, :],
        acc,
        m[:, None] < count,
    )


def mis_branch_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    block_table: torch.Tensor,
    output_rows: int,
    cache_dtype: torch.dtype,
    activation: str | None,
) -> torch.Tensor:
    """Hopper FP16 width-4 MIS convolution, without gathering inputs or cloning states.

    Table rows hold source/destination starts, a valid row count, query start,
    history end and a first-item-tile flag. The caller owns in-range addresses and
    non-overlapping output spans. Query history rounds through the cache dtype.
    """
    _validate_mis_branch_conv(x, weight, bias, block_table, cache_dtype, activation)
    channels = x.shape[1]
    out = x.new_empty((output_rows, channels))
    if output_rows:
        _mis_branch_conv[(block_table.shape[0], channels // 256)](
            x,
            weight,
            bias,
            block_table,
            out,
            x.stride(0),
            channels,
            *weight.stride(),
            gl.bfloat16 if cache_dtype == torch.bfloat16 else gl.float16,
            bias is not None,
            activation is not None,
            MIS_CONV_TILE_ROWS,
            num_warps=2,
        )
    return out


def _validate_mis_branch_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    block_table: torch.Tensor,
    cache_dtype: torch.dtype,
    activation: str | None,
) -> None:
    if (
        x.ndim != 2
        or x.dtype != torch.float16
        or x.stride(1) != 1
        or x.shape[1] == 0
        or x.shape[1] % 256
        or weight.shape != (x.shape[1], 4)
        or weight.dtype != x.dtype
        or weight.device != x.device
        or cache_dtype not in (torch.float16, torch.bfloat16)
        or activation not in (None, "silu", "swish")
    ):
        raise ValueError(
            "Unsupported MIS branch convolution shape, dtype or activation"
        )
    if (
        block_table.ndim != 2
        or block_table.shape[1] != 6
        or block_table.dtype != torch.int32
        or block_table.device != x.device
        or not block_table.is_contiguous()
    ):
        raise ValueError(
            "MIS branch convolution requires a contiguous int32 block table"
        )
    if bias is not None and (
        bias.shape != (x.shape[1],)
        or not bias.is_contiguous()
        or bias.device != x.device
    ):
        raise ValueError(
            "MIS branch convolution requires a contiguous per-channel bias"
        )
