"""Solve of ``chunk_fwd`` for gfx1250, in Gluon: A = (I + tril(beta * gate * K K^T, -1))^-1.

The Triton kernel's substitution exchanges a row of the matrix and every reduction between
threads. Here a thread holds whole columns of the inverse and all four diagonal blocks are
inverted together, so a step only reads a row of the matrix from LDS; the inputs come
through the Tensor Data Mover, and the whole tile is written, zeros included.

Covers bf16 k with a bf16 or fp32 beta and an fp32 gate; one warp a (value head, chunk).
Same bits as the Triton kernel at one warp: sums run in its order, without fma.
"""

from typing import Optional

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language.amd import cdna5

BLOCK = 16


def supports(
    k: torch.Tensor,
    g: Optional[torch.Tensor],
    beta: torch.Tensor,
    cu_seqlens: Optional[torch.Tensor],
    chunk_size: int,
) -> bool:
    return (
        k.dtype == torch.bfloat16
        and beta.dtype in (torch.bfloat16, torch.float32)
        and g is not None
        and g.dtype == torch.float32
        and cu_seqlens is not None
        and k.shape[0] == 1
        and k.shape[-1] in (32, 64, 128)
        and chunk_size == 64
    )


@gluon.jit
def _fold(x, half: ttgl.constexpr, NB: ttgl.constexpr, BC: ttgl.constexpr):
    lower = ttgl.amd.slice(x, [NB, half, BC], [0, 0, 0])
    return lower + ttgl.amd.slice(x, [NB, half, BC], [0, half, 0])


@gluon.jit
def _invert_diagonal(
    m_buf,
    NB: ttgl.constexpr,
    BC: ttgl.constexpr,
    BT: ttgl.constexpr,
    DIAG: ttgl.constexpr,
):
    """Inverses of the unit lower triangular diagonal blocks, [block, row, column]."""
    ROWS: ttgl.constexpr = ttgl.SliceLayout(2, DIAG)
    COLS: ttgl.constexpr = ttgl.SliceLayout(1, DIAG)
    r_b = ttgl.arange(0, NB, layout=ttgl.SliceLayout(1, ROWS))
    r = ttgl.arange(0, BC, layout=ttgl.SliceLayout(0, ROWS))
    c_b = ttgl.arange(0, NB, layout=ttgl.SliceLayout(1, COLS))
    c = ttgl.arange(0, BC, layout=ttgl.SliceLayout(0, COLS))
    m_rows = m_buf.reshape([NB, BC * BT])
    b_x = ttgl.zeros([NB, BC, BC], ttgl.float32, DIAG)
    for i in ttgl.static_range(1, BC):
        # Row i of each block: once by the rows it multiplies, once by the own columns.
        a_r = -m_rows.gather(i * BT + r_b[:, None] * BC + r[None, :], axis=1)
        a_c = -m_rows.gather(i * BT + c_b[:, None] * BC + c[None, :], axis=1)
        # The Triton kernel reduces over 16 lanes, halving with a stride of 8, 4, 2, 1.
        x = _fold(a_r[:, :, None] * b_x, 8, NB, BC)
        x = _fold(_fold(_fold(x, 4, NB, BC), 2, NB, BC), 1, NB, BC)
        x_i = a_c + ttgl.sum(x, axis=1)
        b_x += ttgl.where((r == i)[None, :, None], x_i[:, None, :], 0.0)
    ones = ttgl.full([NB, BC, BC], 1.0, ttgl.float32, DIAG)
    return b_x + ttgl.where(r[None, :, None] == c[None, None, :], ones, 0.0)


@gluon.jit
def _solve_kernel(
    k,
    g,
    beta,
    A,
    cu_seqlens,
    chunk_indices,
    H: ttgl.constexpr,
    Hg: ttgl.constexpr,
    K: ttgl.constexpr,
    BT: ttgl.constexpr,
    BC: ttgl.constexpr,
):
    # Layouts are built here and not passed in: each launch would hash them again.
    KEY_SMEM: ttgl.constexpr = ttgl.PaddedSharedLayout.with_identity_for(
        [[K, 8]], [BT, K], [1, 0]
    )
    OUT_SMEM: ttgl.constexpr = ttgl.PaddedSharedLayout.with_identity_for(
        [[BT, 8]], [BT, BT], [1, 0]
    )
    PLAIN: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    PLAIN_3D: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    ACC: ttgl.constexpr = ttgl.amd.AMDWMMALayout(3, True, [], [], [16, 16, 32])
    ACC_F32: ttgl.constexpr = ttgl.amd.AMDWMMALayout(3, False, [], [], [16, 16, 4])
    # Lanes: the parity of the block, then the column.
    DIAG: ttgl.constexpr = ttgl.BlockedLayout(
        [1, BC, 1], [2, 1, BC], [1, 1, 1], [2, 1, 0]
    )
    NB: ttgl.constexpr = BT // BC
    dt: ttgl.constexpr = k.dtype.element_ty
    f32: ttgl.constexpr = ttgl.float32
    i_h = ttgl.program_id(0)
    i_tg = ttgl.program_id(1)
    i_n = ttgl.load(chunk_indices + i_tg * 2).to(ttgl.int32)
    row = ttgl.load(chunk_indices + i_tg * 2 + 1).to(ttgl.int32) * BT
    bos = ttgl.load(cu_seqlens + i_n).to(ttgl.int32)
    T = ttgl.load(cu_seqlens + i_n + 1).to(ttgl.int32) - bos
    # A captured prefill graph pads the chunk table past the sequence.
    if row >= T:
        return
    bos = bos.to(ttgl.int64)
    head = bos * H + i_h

    k_desc = cdna5.tdm.make_tensor_descriptor(
        base=k + (bos * Hg + i_h // (H // Hg)) * K,
        shape=(T, K),
        strides=(Hg * K, 1),
        block_shape=(BT, K),
        layout=KEY_SMEM,
    )
    beta_desc = cdna5.tdm.make_tensor_descriptor(
        base=beta + head,
        shape=(T, 1),
        strides=(H, 1),
        block_shape=(BT, 1),
        layout=PLAIN,
    )
    g_desc = cdna5.tdm.make_tensor_descriptor(
        base=g + head,
        shape=(T, 1),
        strides=(H, 1),
        block_shape=(BT, 1),
        layout=PLAIN,
    )
    A_desc = cdna5.tdm.make_tensor_descriptor(
        base=A + head * BT,
        shape=(T, BT),
        strides=(H * BT, 1),
        block_shape=(BT, BT),
        layout=OUT_SMEM,
    )
    k_in = ttgl.allocate_shared_memory(dt, [BT, K], KEY_SMEM)
    beta_in = ttgl.allocate_shared_memory(beta.dtype.element_ty, [BT, 1], PLAIN)
    g_in = ttgl.allocate_shared_memory(f32, [BT, 1], PLAIN)
    cdna5.tdm.async_load(k_desc, [row, 0], k_in)
    cdna5.tdm.async_load(beta_desc, [row, 0], beta_in)
    cdna5.tdm.async_load(g_desc, [row, 0], g_in)
    m_buf = ttgl.allocate_shared_memory(f32, [BT, BT], PLAIN)
    diag = ttgl.allocate_shared_memory(f32, [1, NB, BC, BC], PLAIN_3D).index(0)
    diag_rows = diag.reshape([NB * BC, BC])
    x_buf = ttgl.allocate_shared_memory(f32, [NB * NB, BC, BC], PLAIN)
    out = ttgl.allocate_shared_memory(dt, [BT, BT], OUT_SMEM)
    cdna5.tdm.async_wait(0)

    ROWS: ttgl.constexpr = ttgl.SliceLayout(1, ACC)
    COLS: ttgl.constexpr = ttgl.SliceLayout(0, ACC)
    b_kk = cdna5.wmma(
        k_in.load(layout=ttgl.DotOperandLayout(0, ACC, 8)),
        k_in.permute([1, 0]).load(layout=ttgl.DotOperandLayout(1, ACC, 8)),
        ttgl.zeros([BT, BT], f32, ACC),
    )
    g_col = g_in.reshape([BT])
    d = g_col.load(layout=ROWS)[:, None] - g_col.load(layout=COLS)[None, :]
    b_kk *= ttgl.exp(ttgl.where(d <= 0, d, -float("inf")))
    lower = (
        ttgl.arange(0, BT, layout=ROWS)[:, None]
        > ttgl.arange(0, BT, layout=COLS)[None, :]
    )
    b_beta = beta_in.reshape([BT]).load(layout=ROWS).to(f32)
    m_buf.store(ttgl.where(lower, b_kk, 0.0) * b_beta[:, None])
    diag.store(_invert_diagonal(m_buf, NB, BC, BT, DIAG))

    LHS: ttgl.constexpr = ttgl.DotOperandLayout(0, ACC_F32, 2)
    RHS: ttgl.constexpr = ttgl.DotOperandLayout(1, ACC_F32, 2)
    zeros = ttgl.zeros([BC, BC], f32, ACC_F32)
    out.store(ttgl.zeros([BT, BT], dt, ACC))
    # x[b, c] = -inv[b] @ sum_e m[b, e] @ x[e, c], block by block below the diagonal
    for b in ttgl.static_range(NB):
        out_row = out.slice(b * BC, BC)
        m_row = m_buf.slice(b * BC, BC)
        inv_b = diag_rows.slice(b * BC, BC)
        out_row.slice(b * BC, BC, dim=1).store(inv_b.load(layout=ACC_F32).to(dt))
        for c in ttgl.static_range(b):
            x_slot = x_buf.index(b * NB + c)
            inv_c = diag_rows.slice(c * BC, BC).load(layout=RHS)
            if c == b - 1:
                # The Triton kernel's association next to the diagonal: (inv m) inv.
                m_bc = m_row.slice(c * BC, BC, dim=1).load(layout=RHS)
                x_slot.store(cdna5.wmma(inv_b.load(layout=LHS), m_bc, zeros))
                b_x = -cdna5.wmma(x_slot.load(layout=LHS), inv_c, zeros)
            else:
                m_be = m_row.slice(c * BC, BC, dim=1).load(layout=LHS)
                b_p = cdna5.wmma(m_be, inv_c, zeros)
                for e in ttgl.static_range(c + 1, b):
                    m_be = m_row.slice(e * BC, BC, dim=1).load(layout=LHS)
                    x_ec = x_buf.index(e * NB + c).load(layout=RHS)
                    b_p = cdna5.wmma(m_be, x_ec, b_p)
                b_p = ttgl.convert_layout(b_p, RHS)
                b_x = -cdna5.wmma(inv_b.load(layout=LHS), b_p, zeros)
            x_slot.store(b_x)
            out_row.slice(c * BC, BC, dim=1).store(b_x.to(dt))
    cdna5.tdm.async_store(A_desc, [row, 0], out)
    cdna5.tdm.async_wait(0)


def launch(
    *,
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
) -> None:
    Hg, K = k.shape[-2:]
    H, BT = A.shape[-2:]
    _solve_kernel[(H, len(chunk_indices))](
        k,
        g,
        beta,
        A,
        cu_seqlens,
        chunk_indices,
        H=H,
        Hg=Hg,
        K=K,
        BT=BT,
        BC=BLOCK,
        num_warps=1,
        enable_fp_fusion=False,
    )
