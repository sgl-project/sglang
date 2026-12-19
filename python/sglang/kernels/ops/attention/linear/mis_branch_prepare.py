import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from sglang.kernels.ops.mamba.mis_branch_conv import (
    MIS_CONV_TILE_ROWS,
    _mis_branch_conv_tile,
    _validate_mis_branch_conv,
)


@gluon.jit(do_not_specialize=["stride_x", "stride_a", "stride_b"])
def _mis_branch_prepare(
    x,
    weight,
    bias,
    table,
    a,
    b,
    a_log,
    dt_bias,
    q,
    k,
    v,
    g,
    beta,
    stride_x,
    stride_a,
    stride_b,
    AS1: gl.constexpr,
    BS1: gl.constexpr,
    SW0: gl.constexpr,
    SW1: gl.constexpr,
    AL: gl.constexpr,
    DT: gl.constexpr,
    CACHE_TYPE: gl.constexpr,
    HAS_BIAS: gl.constexpr,
    SILU: gl.constexpr,
    BM: gl.constexpr,
):
    block = gl.program_id(1)
    if block == 24:
        tile = table + 6 * gl.program_id(0)
        src, dst, count = gl.load(tile), gl.load(tile + 1), gl.load(tile + 2)
        layout: gl.constexpr = gl.BlockedLayout([1, 4], [8, 4], [2, 1], [1, 0])
        m = gl.arange(0, BM, layout=gl.SliceLayout(1, layout))
        h = gl.arange(0, 16, layout=gl.SliceLayout(0, layout))
        mask = m[:, None] < count
        token = (src + m[:, None]).to(gl.int64)
        av = gl.load(a + token * stride_a + h[None, :] * AS1, mask, 0).to(gl.float32)
        bv = gl.load(b + token * stride_b + h[None, :] * BS1, mask, 0).to(gl.float32)
        av += gl.load(dt_bias + h * DT)[None, :].to(gl.float32)
        al = gl.load(a_log + h * AL).to(gl.float32)
        decay = -gl.exp(al)[None, :] * gl.where(av <= 20, gl.log(1 + gl.exp(av)), av)
        update = (1 / (1 + gl.exp(-bv))).to(b.dtype.element_ty)
        offsets = (dst + m[:, None]) * 16 + h[None, :]
        gl.store(g + offsets, decay, mask)
        gl.store(beta + offsets, update, mask)
    else:
        conv, start, rows, cols, size = _mis_branch_conv_tile(
            x, weight, bias, table, stride_x, SW0, SW1, CACHE_TYPE, HAS_BIAS, SILU, BM
        )
        if block < 16:
            # Two heads per CTA; keep the FP16 convolution boundary before L2 norm.
            heads = gl.reshape(conv.to(gl.float16).to(gl.float32), (BM, 2, 128))
            norm = gl.sqrt(gl.sum(heads * heads, 2) + 1e-6)
            conv = gl.convert_layout(
                gl.reshape(heads / norm[:, :, None], (BM, 256)), conv.type.layout
            )
        addr = (start + rows[:, None]).to(gl.int64) * 2048 + cols[None, :] % 2048
        valid = rows[:, None] < size
        if block < 8:
            gl.store(q + addr, conv, valid)
        elif block < 16:
            gl.store(k + addr, conv, valid)
        else:
            gl.store(v + addr, conv, valid)


def mis_branch_gdn_prepare(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    block_table: torch.Tensor,
    output_rows: int,
    cache_dtype: torch.dtype,
    activation: str | None,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convolve candidate windows directly into compact normalized Q/K, V and gates.

    Hopper FP16 only, with 16 Q/K/V heads of width 128. Uses the same branch
    table as ``mis_branch_causal_conv1d`` and rounds beta through b's dtype.
    """
    _validate_mis_branch_conv(x, weight, bias, block_table, cache_dtype, activation)
    if (
        not x.is_cuda
        or x.shape[1] != 6144
        or a.shape != (x.shape[0], 16)
        or b.shape != a.shape
        or a_log.shape != (16,)
        or dt_bias.shape != (16,)
        or any(t.device != x.device for t in (a, b, a_log, dt_bias))
        or any(
            t.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            for t in (a, b, a_log, dt_bias)
        )
    ):
        raise ValueError("Unsupported MIS branch GDN preparation inputs")
    q, k, v = (x.new_empty((1, output_rows, 16, 128)) for _ in range(3))
    g, beta = (x.new_empty((1, output_rows, 16), dtype=torch.float32) for _ in range(2))
    if output_rows:
        _mis_branch_prepare[(block_table.shape[0], 25)](
            x,
            weight,
            bias,
            block_table,
            a,
            b,
            a_log,
            dt_bias,
            q,
            k,
            v,
            g,
            beta,
            x.stride(0),
            a.stride(0),
            b.stride(0),
            a.stride(1),
            b.stride(1),
            *weight.stride(),
            a_log.stride(0),
            dt_bias.stride(0),
            gl.bfloat16 if cache_dtype == torch.bfloat16 else gl.float16,
            bias is not None,
            activation is not None,
            MIS_CONV_TILE_ROWS,
            num_warps=2,
        )
    return q, k, v, g, beta
