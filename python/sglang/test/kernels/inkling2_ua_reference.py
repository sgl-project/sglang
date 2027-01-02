"""Reference producer of the UA-Gluon fork's sheared relative bias (inkling2_ua_hip),
which tests compare the kernel's own bias computation (FOLD) against."""

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from sglang.kernels.ops.attention.inkling2_ua_hip import E_PAD


@gluon.jit
def _rel_bias_sheared_kernel(
    R,
    Proj,
    Pos,
    Out,
    rows,
    stride_rt,
    stride_rh,
    stride_ot,
    stride_oh,
    H: gl.constexpr,
    D: gl.constexpr,
    E: gl.constexpr,
    KEY0_BACK: gl.constexpr,
    BM: gl.constexpr,
    BN: gl.constexpr,
):
    # rows are (token, head) pairs: one MFMA over K = D (bitwise the einsum's GEMM), then the
    # tile goes to 64 lanes per row, so each store writes 128 contiguous bytes of one row (the
    # rows start pos % 8 elements off alignment, which rules out vector stores)
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[32, 32, 16], transposed=True, warps_per_cta=[4, 1]
    )
    blk_a: gl.constexpr = gl.BlockedLayout([1, 8], [32, 2], [4, 1], [1, 0])
    blk_w: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [4, 1], [1, 0])
    st: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [4, 1], [1, 0])
    m0 = gl.program_id(0) * BM
    n0 = gl.program_id(1) * BN

    ma = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, blk_a))
    da = gl.arange(0, D, layout=gl.SliceLayout(0, blk_a))
    ta = ma // H
    a = gl.load(
        R + ta[:, None] * stride_rt + (ma % H)[:, None] * stride_rh + da[None, :],
        mask=(ma < rows)[:, None],
        other=0.0,
    )
    dw = gl.arange(0, D, layout=gl.SliceLayout(1, blk_w))
    ew = n0 + gl.arange(0, BN, layout=gl.SliceLayout(0, blk_w))
    # column j of the tile is distance E - 1 - j, so a row's columns ascend in memory
    w = gl.load(Proj + dw[:, None] * E + (E - 1 - ew)[None, :])
    acc = gl.amd.cdna4.mfma(
        gl.convert_layout(
            a, gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
        ),
        gl.convert_layout(
            w, gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
        ),
        gl.zeros([BM, BN], gl.float32, layout=mfma),
    )
    b = gl.convert_layout(acc.to(Out.dtype.element_ty), st)

    ms = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, st))
    es = n0 + gl.arange(0, BN, layout=gl.SliceLayout(0, st))
    ok = ms < rows
    ts = ms // H
    col0 = gl.load(Pos + ts, mask=ok, other=0) % 8 + KEY0_BACK  # column of distance 0
    row = ts.to(gl.int64) * stride_ot + (ms % H) * stride_oh + col0 - (E - 1)
    gl.store(Out + row[:, None] + es[None, :], b, mask=ok[:, None])


def rel_bias_sheared(r: torch.Tensor, proj: torch.Tensor, positions: torch.Tensor):
    """einsum("thd,de->the", r, proj) in the sheared layout: (T, H, E_PAD), each row's run
    shifted by its token's position (module docstring). One slack row on each side of the
    view absorbs the kernel's reads at the buffer's ends."""
    T, H, D = r.shape
    E = proj.shape[1]
    assert E == 1024 and r.stride(-1) == 1 and proj.is_contiguous()
    buf = r.new_empty((T + 2, H, E_PAD))
    out = buf[1 : T + 1]
    BM, BN = 128, 128
    if T:
        _rel_bias_sheared_kernel[(triton.cdiv(T * H, BM), E // BN)](
            r,
            proj,
            positions,
            out,
            T * H,
            r.stride(0),
            r.stride(1),
            out.stride(0),
            out.stride(1),
            H=H,
            D=D,
            E=E,
            KEY0_BACK=E_PAD - 8,
            BM=BM,
            BN=BN,
            num_warps=4,
        )
    return out
