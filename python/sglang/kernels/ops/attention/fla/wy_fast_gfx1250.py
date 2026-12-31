"""``recompute_w_u_fwd_kernel`` for gfx1250, in Gluon: w = A(k beta exp(g)), u = A(v beta).

Every tile, beta and the gate included, streams into LDS through the Tensor Data Mover
(TDM). beta and g hold one value of a head per token row: plain loads touch a cache line
for each of them, in every warp, and take longer than the rest of the program. The warps
split the columns of k and v and share A; u and w leave through the LDS of v and k.

Covers bf16 k / v / beta / A with an fp32 gate; same bits as the Triton kernel.
"""

from typing import Optional

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language.amd import cdna5

NUM_WARPS = 4


def supports(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g_cumsum: torch.Tensor,
    A: torch.Tensor,
    cu_seqlens: Optional[torch.Tensor],
) -> bool:
    return (
        k.dtype == v.dtype == A.dtype == torch.bfloat16
        and beta.dtype in (torch.bfloat16, torch.float32)
        and g_cumsum.dtype == torch.float32
        and cu_seqlens is not None
        and k.shape[0] == 1
        and k.shape[-1] in (64, 128)
        and v.shape[-1] in (64, 128)
        and A.shape[-1] == 64
    )


@gluon.jit
def _w_u_kernel(
    k,
    v,
    beta,
    w,
    u,
    A,
    g,
    cu_seqlens,
    chunk_indices,
    stride_v_t,
    stride_v_h,
    H: ttgl.constexpr,
    Hg: ttgl.constexpr,
    K: ttgl.constexpr,
    V: ttgl.constexpr,
    BT: ttgl.constexpr,
):
    # Layouts are built here and not passed in: each launch would hash them again.
    KEY_SMEM: ttgl.constexpr = ttgl.PaddedSharedLayout.with_identity_for(
        [[K, 8]], [BT, K], [1, 0]
    )
    VALUE_SMEM: ttgl.constexpr = ttgl.PaddedSharedLayout.with_identity_for(
        [[V, 8]], [BT, V], [1, 0]
    )
    A_SMEM: ttgl.constexpr = ttgl.PaddedSharedLayout.with_identity_for(
        [[BT, 8]], [BT, BT], [1, 0]
    )
    COL_SMEM: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    # Four warps split the columns of k and v.
    ACC: ttgl.constexpr = ttgl.amd.AMDWMMALayout(
        3, True, [[0, 1], [0, 2]], [], [16, 16, 32]
    )
    # Not transposed: each thread holds the elements the WMMA right operand wants.
    COLS: ttgl.constexpr = ttgl.amd.AMDWMMALayout(
        3, False, [[0, 1], [0, 2]], [], [16, 16, 32]
    )
    dt: ttgl.constexpr = k.dtype.element_ty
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

    beta_desc = cdna5.tdm.make_tensor_descriptor(
        base=beta + head,
        shape=(T, 1),
        strides=(H, 1),
        block_shape=(BT, 1),
        layout=COL_SMEM,
    )
    g_desc = cdna5.tdm.make_tensor_descriptor(
        base=g + head,
        shape=(T, 1),
        strides=(H, 1),
        block_shape=(BT, 1),
        layout=COL_SMEM,
    )
    k_desc = cdna5.tdm.make_tensor_descriptor(
        base=k + (bos * Hg + i_h // (H // Hg)) * K,
        shape=(T, K),
        strides=(Hg * K, 1),
        block_shape=(BT, K),
        layout=KEY_SMEM,
    )
    v_desc = cdna5.tdm.make_tensor_descriptor(
        base=v + bos * stride_v_t + i_h * stride_v_h,
        shape=(T, V),
        strides=(stride_v_t, 1),
        block_shape=(BT, V),
        layout=VALUE_SMEM,
    )
    A_desc = cdna5.tdm.make_tensor_descriptor(
        base=A + head * BT,
        shape=(T, BT),
        strides=(H * BT, 1),
        block_shape=(BT, BT),
        layout=A_SMEM,
    )
    w_desc = cdna5.tdm.make_tensor_descriptor(
        base=w + head * K,
        shape=(T, K),
        strides=(H * K, 1),
        block_shape=(BT, K),
        layout=KEY_SMEM,
    )
    u_desc = cdna5.tdm.make_tensor_descriptor(
        base=u + head * V,
        shape=(T, V),
        strides=(H * V, 1),
        block_shape=(BT, V),
        layout=VALUE_SMEM,
    )
    beta_in = ttgl.allocate_shared_memory(beta.dtype.element_ty, [BT, 1], COL_SMEM)
    g_in = ttgl.allocate_shared_memory(ttgl.float32, [BT, 1], COL_SMEM)
    k_buf = ttgl.allocate_shared_memory(dt, [BT, K], KEY_SMEM)
    v_buf = ttgl.allocate_shared_memory(dt, [BT, V], VALUE_SMEM)
    A_in = ttgl.allocate_shared_memory(dt, [BT, BT], A_SMEM)
    cdna5.tdm.async_load(beta_desc, [row, 0], beta_in)
    cdna5.tdm.async_load(g_desc, [row, 0], g_in)
    cdna5.tdm.async_load(k_desc, [row, 0], k_buf)
    cdna5.tdm.async_load(v_desc, [row, 0], v_buf)
    cdna5.tdm.async_load(A_desc, [row, 0], A_in)
    cdna5.tdm.async_wait(0)

    RHS: ttgl.constexpr = ttgl.DotOperandLayout(1, ACC, 8)
    ROWS: ttgl.constexpr = ttgl.SliceLayout(1, COLS)
    b_beta = beta_in.reshape([BT]).load(layout=ROWS)[:, None]
    b_g = ttgl.exp(g_in.reshape([BT]).load(layout=ROWS))[:, None]
    b_A = A_in.load(layout=ttgl.DotOperandLayout(0, ACC, 8))
    b_vb = (v_buf.load(layout=COLS) * b_beta).to(dt)
    b_kb = (k_buf.load(layout=COLS) * b_beta * b_g).to(dt)
    b_u = cdna5.wmma(
        b_A, ttgl.convert_layout(b_vb, RHS), ttgl.zeros([BT, V], ttgl.float32, ACC)
    )
    b_w = cdna5.wmma(
        b_A, ttgl.convert_layout(b_kb, RHS), ttgl.zeros([BT, K], ttgl.float32, ACC)
    )
    v_buf.store(b_u.to(dt))
    k_buf.store(b_w.to(dt))
    cdna5.tdm.async_store(u_desc, [row, 0], v_buf)
    cdna5.tdm.async_store(w_desc, [row, 0], k_buf)
    cdna5.tdm.async_wait(0)


def launch(
    *,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    A: torch.Tensor,
    g_cumsum: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
) -> None:
    Hg, K = k.shape[-2:]
    H, V = v.shape[-2:]
    BT = A.shape[-1]
    _w_u_kernel[(H, len(chunk_indices))](
        k,
        v,
        beta,
        w,
        u,
        A,
        g_cumsum,
        cu_seqlens,
        chunk_indices,
        v.stride(1),
        v.stride(2),
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        num_warps=NUM_WARPS,
    )
