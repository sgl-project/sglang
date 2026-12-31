"""Output kernel of ``chunk_o`` for gfx1250, three value heads a program, in Gluon.

All of a program's tiles stream into LDS through the Tensor Data Mover (TDM) before it
computes, so it waits for memory about once; the warps split the value columns and share
q and the gated q @ k^T. LDS decides how many programs overlap on a CU: the output takes
the place of the values, the gated scores that of k, the third state that of the first.

Contract of ``chunk_fwd_kernel_o_grouped_three_head`` for [1, T, Hg, 128] q / k and
3 * Hg value heads of 128; same bits as ``chunk_fwd_kernel_o``.
"""

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language.amd import cdna5

HEADS_PER_KEY = 3
NUM_WARPS = 4


@gluon.jit
def _gated_scores(b_A, g_in, j, BT: ttgl.constexpr, ACC: ttgl.constexpr):
    g_row = g_in.gather(ttgl.full([BT, 1], j, ttgl.int32, ACC), axis=1)
    g_col = g_in.permute([1, 0]).gather(ttgl.full([1, BT], j, ttgl.int32, ACC), axis=0)
    d = g_row - g_col
    return b_A * ttgl.exp(ttgl.where(d <= 0, d, -float("inf")))


@gluon.jit
def _output_kernel(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    Hg: ttgl.constexpr,
    R: ttgl.constexpr,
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
    STATE_SMEM: ttgl.constexpr = ttgl.PaddedSharedLayout.with_identity_for(
        [[K, 8]], [1, V, K], [2, 1, 0]
    )
    GATE_SMEM: ttgl.constexpr = ttgl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    # Four warps split the value columns, and the columns of the scores.
    ACC: ttgl.constexpr = ttgl.amd.AMDWMMALayout(
        3, True, [[0, 1], [0, 2]], [], [16, 16, 32]
    )
    H: ttgl.constexpr = Hg * R
    dt: ttgl.constexpr = q.dtype.element_ty
    i_hg = ttgl.program_id(0)
    i_tg = ttgl.program_id(1)
    i_n = ttgl.load(chunk_indices + i_tg * 2).to(ttgl.int32)
    row = ttgl.load(chunk_indices + i_tg * 2 + 1).to(ttgl.int32) * BT
    bos = ttgl.load(cu_seqlens + i_n).to(ttgl.int32)
    T = ttgl.load(cu_seqlens + i_n + 1).to(ttgl.int32) - bos
    # A captured prefill graph pads the chunk table past the sequence.
    if row >= T:
        return
    bos = bos.to(ttgl.int64)
    h0 = i_hg * R

    q_desc = cdna5.tdm.make_tensor_descriptor(
        base=q + (bos * Hg + i_hg) * K,
        shape=(T, K),
        strides=(Hg * K, 1),
        block_shape=(BT, K),
        layout=KEY_SMEM,
    )
    k_desc = cdna5.tdm.make_tensor_descriptor(
        base=k + (bos * Hg + i_hg) * K,
        shape=(T, K),
        strides=(Hg * K, 1),
        block_shape=(BT, K),
        layout=KEY_SMEM,
    )
    g_desc = cdna5.tdm.make_tensor_descriptor(
        base=g + bos * H,
        shape=(T, H),
        strides=(H, 1),
        block_shape=(BT, 4),
        layout=GATE_SMEM,
    )
    h_desc = cdna5.tdm.make_tensor_descriptor(
        base=h + i_tg.to(ttgl.int64) * (H * V * K),
        shape=(H, V, K),
        strides=(V * K, K, 1),
        block_shape=(1, V, K),
        layout=STATE_SMEM,
    )
    v_desc = cdna5.tdm.make_tensor_descriptor(
        base=v + bos * (H * V),
        shape=(T, H * V),
        strides=(H * V, 1),
        block_shape=(BT, V),
        layout=VALUE_SMEM,
    )
    o_desc = cdna5.tdm.make_tensor_descriptor(
        base=o + bos * (H * V),
        shape=(T, H * V),
        strides=(H * V, 1),
        block_shape=(BT, V),
        layout=VALUE_SMEM,
    )
    q_in = ttgl.allocate_shared_memory(dt, [BT, K], KEY_SMEM)
    k_in = ttgl.allocate_shared_memory(dt, [BT, K], KEY_SMEM)
    g_in = ttgl.allocate_shared_memory(ttgl.float32, [BT, 4], GATE_SMEM)
    h_in = ttgl.allocate_shared_memory(dt, [2, 1, V, K], STATE_SMEM)
    v_in = ttgl.allocate_shared_memory(dt, [R, BT, V], VALUE_SMEM)

    # Copies complete in order; each async_wait below names the copies that may still run.
    cdna5.tdm.async_load(q_desc, [row, 0], q_in)
    cdna5.tdm.async_load(k_desc, [row, 0], k_in)
    cdna5.tdm.async_load(g_desc, [row, h0], g_in)
    cdna5.tdm.async_load(h_desc, [h0, 0, 0], h_in.index(0))
    cdna5.tdm.async_load(v_desc, [row, h0 * V], v_in.index(0))
    cdna5.tdm.async_load(h_desc, [h0 + 1, 0, 0], h_in.index(1))
    cdna5.tdm.async_load(v_desc, [row, (h0 + 1) * V], v_in.index(1))
    cdna5.tdm.async_load(v_desc, [row, (h0 + 2) * V], v_in.index(2))

    cdna5.tdm.async_wait(5)  # h, v of head 0; h, v of head 1; v of head 2
    b_A = cdna5.wmma(
        q_in.load(layout=ttgl.DotOperandLayout(0, ACC, 8)),
        k_in.permute([1, 0]).load(layout=ttgl.DotOperandLayout(1, ACC, 8)),
        ttgl.zeros([BT, BT], ttgl.float32, ACC),
    )
    o_row = ttgl.arange(0, BT, layout=ttgl.SliceLayout(1, ACC))
    o_col = ttgl.arange(0, BT, layout=ttgl.SliceLayout(0, ACC))
    b_A = ttgl.where(o_row[:, None] >= o_col[None, :], b_A, 0.0)

    LHS: ttgl.constexpr = ttgl.DotOperandLayout(0, ACC, 8)
    RHS: ttgl.constexpr = ttgl.DotOperandLayout(1, ACC, 8)
    b_q = q_in.load(layout=LHS)
    a_buf = k_in.slice(0, BT, dim=1)
    for j in ttgl.static_range(R):
        a_buf.store(_gated_scores(b_A, g_in, j, BT, ACC).to(dt))
        if j == 0:
            cdna5.tdm.async_wait(3)  # h, v of head 1; v of head 2
        elif j == 1:
            cdna5.tdm.async_wait(3)  # v, h of head 2; output of head 0
        else:
            cdna5.tdm.async_wait(2)  # outputs of heads 0 and 1
        b_h = h_in.index(j % 2).reshape([V, K]).permute([1, 0]).load(layout=RHS)
        if j == 0:
            cdna5.tdm.async_load(h_desc, [h0 + 2, 0, 0], h_in.index(0))
        zeros = ttgl.zeros([BT, V], ttgl.float32, ACC)
        b_o = cdna5.wmma(b_q, b_h, zeros)
        b_o *= ttgl.exp(g_in.gather(ttgl.full([BT, 1], j, ttgl.int32, ACC), axis=1))
        v_slot = v_in.index(j)
        b_av = cdna5.wmma(a_buf.load(layout=LHS), v_slot.load(layout=RHS), zeros)
        # The fma chunk_fwd_kernel_o's scale * (state + values) contracts to.
        b_o = ttgl.fma(b_av, scale, b_o * scale)
        v_slot.store(b_o.to(dt))
        cdna5.tdm.async_store(o_desc, [row, (h0 + j) * V], v_slot)
    cdna5.tdm.async_wait(0)


def launch(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor,
    o: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    scale: float,
    chunk_size: int,
) -> None:
    Hg, K = q.shape[-2:]
    H, V = v.shape[-2:]
    assert H == HEADS_PER_KEY * Hg
    _output_kernel[(Hg, h.shape[1])](
        q,
        k,
        v,
        h,
        g,
        o,
        cu_seqlens,
        chunk_indices,
        scale,
        Hg=Hg,
        R=HEADS_PER_KEY,
        K=K,
        V=V,
        BT=chunk_size,
        num_warps=NUM_WARPS,
    )
