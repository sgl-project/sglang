"""Gluon kernels of the fused GDN chunk prefill on gfx1250 (see gdn_gfx1250.py)."""

from typing import Optional, Tuple

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

CHUNK_SIZE = 64
# h+o (value rows per program, warps, ring stages), measured at H 48, Hg 16, K = V = 128.
_H_O_BV, _H_O_WARPS, _H_O_STAGES = 32, 2, 2

_tdm = gl.amd.gfx1250.tdm


@gluon.jit
def _load_chunk(
    dw, dq, dk, du, da, w_s, q_s, k_s, u_s, a_s, i,
    BT: gl.constexpr, NUM_STAGES: gl.constexpr,
):  # fmt: skip
    s = i % NUM_STAGES
    uw = _tdm.update_tensor_descriptor(dw, add_offsets=[i * BT, 0], clamp_bounds=True)
    uq = _tdm.update_tensor_descriptor(dq, add_offsets=[i * BT, 0], clamp_bounds=True)
    uk = _tdm.update_tensor_descriptor(dk, add_offsets=[i * BT, 0], clamp_bounds=True)
    uu = _tdm.update_tensor_descriptor(du, add_offsets=[i * BT, 0], clamp_bounds=True)
    ua = _tdm.update_tensor_descriptor(da, add_offsets=[i * BT, 0], clamp_bounds=True)
    _tdm.async_load_fused([(uw, w_s.index(s), 0b01), (uq, q_s.index(s), 0b10)])
    _tdm.async_load_fused([(uk, k_s.index(s), 0b01), (uu, u_s.index(s), 0b10)])
    _tdm.async_load(ua, dest=a_s.index(s))


@gluon.jit
def _state_mm(b0, b1, b2, b3, x, acc, B_OP: gl.constexpr):
    # acc + h x^T with h given as its four bf16 K = 32 quarters: one WMMA chain in K order
    acc = gl.amd.gfx1250.wmma(b0, x.slice(0, 32, dim=1).permute([1, 0]).load(B_OP), acc)
    acc = gl.amd.gfx1250.wmma(
        b1, x.slice(32, 32, dim=1).permute([1, 0]).load(B_OP), acc
    )
    acc = gl.amd.gfx1250.wmma(
        b2, x.slice(64, 32, dim=1).permute([1, 0]).load(B_OP), acc
    )
    acc = gl.amd.gfx1250.wmma(
        b3, x.slice(96, 32, dim=1).permute([1, 0]).load(B_OP), acc
    )
    return acc


@gluon.jit
def _step(
    S0, S1, S2, S3, g_c, gl_c, i, g_p, w_s, q_s, k_s, u_s, a_s, o_s, o_p, h_p, s_off,
    T_n, scale,
    H: gl.constexpr, K: gl.constexpr, V: gl.constexpr, BT: gl.constexpr,
    BV: gl.constexpr, NUM_STAGES: gl.constexpr, MMA: gl.constexpr,
    A_OP: gl.constexpr, B_OP: gl.constexpr, G1: gl.constexpr, SAVE_H: gl.constexpr,
):  # fmt: skip
    s = i % NUM_STAGES
    if SAVE_H:
        h_i = h_p + i.to(gl.int64) * (H * V * K)
        gl.amd.gfx1250.buffer_store(S0.to(h_p.dtype.element_ty), h_i, s_off)
        gl.amd.gfx1250.buffer_store(S1.to(h_p.dtype.element_ty), h_i + 32, s_off)
        gl.amd.gfx1250.buffer_store(S2.to(h_p.dtype.element_ty), h_i + 64, s_off)
        gl.amd.gfx1250.buffer_store(S3.to(h_p.dtype.element_ty), h_i + 96, s_off)
    COL: gl.constexpr = gl.SliceLayout(0, MMA)
    e_g = gl.convert_layout(gl.exp(g_c), COL)
    e_gv = gl.convert_layout(
        gl.exp(gl.where(gl_c - g_c <= 0, gl_c - g_c, float("-inf"))), COL
    )
    e_last = gl.exp(gl_c)
    # The next chunk's gates, used one step later. T_n >= 1 here, so the indices are
    # clamped instead of masked (a masked strided load branches per element).
    t1 = (i + 1) * BT + gl.arange(0, BT, G1)
    g_n = gl.load(g_p + gl.minimum(t1, T_n - 1).to(gl.int64) * H)
    g_n = gl.where(t1 < T_n, g_n, 0.0)
    gl_n = gl.load(g_p + (gl.minimum((i + 2) * BT, T_n) - 1).to(gl.int64) * H)

    zero_t = gl.zeros([BV, BT], gl.float32, MMA)
    b0 = gl.convert_layout(S0.to(gl.bfloat16), A_OP, assert_trivial=True)
    b1 = gl.convert_layout(S1.to(gl.bfloat16), A_OP, assert_trivial=True)
    b2 = gl.convert_layout(S2.to(gl.bfloat16), A_OP, assert_trivial=True)
    b3 = gl.convert_layout(S3.to(gl.bfloat16), A_OP, assert_trivial=True)
    # v_new^T = u^T - h w^T
    v = u_s.index(s).permute([1, 0]).load(MMA).to(gl.float32)
    v = v - _state_mm(b0, b1, b2, b3, w_s.index(s), zero_t, B_OP)
    # h = h exp(g_last) + (v_new^T exp(g_last - g)) k, the add kept out of the WMMA
    vgb = gl.convert_layout(
        (v * e_gv[None, :]).to(gl.bfloat16), A_OP, assert_trivial=True
    )
    k_c = k_s.index(s)
    zero_q = gl.zeros([BV, 32], gl.float32, MMA)
    S0 = S0 * e_last + gl.amd.gfx1250.wmma(
        vgb, k_c.slice(0, 32, dim=1).load(B_OP), zero_q
    )
    S1 = S1 * e_last + gl.amd.gfx1250.wmma(
        vgb, k_c.slice(32, 32, dim=1).load(B_OP), zero_q
    )
    S2 = S2 * e_last + gl.amd.gfx1250.wmma(
        vgb, k_c.slice(64, 32, dim=1).load(B_OP), zero_q
    )
    S3 = S3 * e_last + gl.amd.gfx1250.wmma(
        vgb, k_c.slice(96, 32, dim=1).load(B_OP), zero_q
    )
    # o^T = (h q^T) exp(g) * scale + v_new^T A_qk^T * scale, with h before the update and
    # the fma chunk_fwd_kernel_o's expression contracts to
    y = _state_mm(b0, b1, b2, b3, q_s.index(s), zero_t, B_OP) * e_g[None, :]
    vn = gl.convert_layout(v.to(gl.bfloat16), A_OP, assert_trivial=True)
    od = gl.amd.gfx1250.wmma(vn, a_s.index(s).permute([1, 0]).load(B_OP), zero_t)
    o = gl.fma(od, scale, y * scale)
    # o^T goes through LDS so that the global stores run along V.
    o_s.store(o.to(o_s.dtype))
    output_t = o_s.permute([1, 0]).load(A_OP)
    r = gl.arange(0, BT, gl.SliceLayout(1, A_OP))[:, None]
    c = gl.arange(0, BV, gl.SliceLayout(0, A_OP))[None, :]
    gl.amd.gfx1250.buffer_store(
        output_t,
        o_p + (i * BT).to(gl.int64) * (H * V),
        r * (H * V) + c,
        mask=r < T_n - i * BT,
    )
    return S0, S1, S2, S3, g_n, gl_n


@gluon.jit
def chunk_gdn_h_o_kernel(
    q_ptr, k_ptr, u_ptr, w_ptr, g_ptr, a_ptr, o_ptr, h_ptr, state_ptr, state_idx_ptr,
    stride_state, cu_ptr, chunk_off_ptr, scale,
    H: gl.constexpr, HG: gl.constexpr, K: gl.constexpr, V: gl.constexpr,
    BT: gl.constexpr, BV: gl.constexpr, NUM_STAGES: gl.constexpr,
    SAVE_H: gl.constexpr, INPLACE_UPDATE: gl.constexpr,
):  # fmt: skip
    """chunk_gated_delta_rule_fwd_h and chunk_fwd_kernel_o for one (sequence, value head,
    BV rows of V) per program, at 2 warps. The [BV, K] state stays in transposed WMMA
    accumulators (four K = 32 quarters) and is the A operand of h w^T and h q^T; v_new^T
    is the A operand of v_new^T A_qk^T and of the update; every accumulator -> operand
    conversion is register-only. The chunk's w / q / k / u / A_qk tiles come through a
    NUM_STAGES-deep ring of tensor-data-mover loads. Each value is the same sum of the
    same products in the same order as in the two Triton kernels (the K = 128 chains
    run over the quarters in K order), so the outputs are bitwise equal."""
    gl.static_assert(BT == 64 and K == 128 and V == 128 and BV % 32 == 0)
    MMA: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3, transposed=True, warp_bases=[[1, 0]], instr_shape=[16, 16, 32]
    )
    A_OP: gl.constexpr = gl.DotOperandLayout(0, MMA, 8)
    B_OP: gl.constexpr = gl.DotOperandLayout(1, MMA, 8)
    # the chunk's gates, one per lane
    G1: gl.constexpr = gl.BlockedLayout([1], [32], [2], [0])
    NV: gl.constexpr = V // BV
    P: gl.constexpr = NUM_STAGES - 1

    pid = gl.program_id(0)
    i_v = pid % NV
    i_h = (pid // NV) % H
    i_n = pid // (NV * H)
    i_hg = i_h // (H // HG)
    bos = gl.load(cu_ptr + i_n).to(gl.int32)
    T_n = gl.load(cu_ptr + i_n + 1).to(gl.int32) - bos
    nc = gl.cdiv(T_n, BT)

    # offsets of one [BV, 32] quarter of the program's state block
    rv = gl.arange(0, BV, gl.SliceLayout(1, MMA))
    ck = gl.arange(0, 32, gl.SliceLayout(0, MMA))
    s_off = rv[:, None] * K + ck[None, :]
    index = gl.load(state_idx_ptr + i_n).to(gl.int64)
    valid = index >= 0
    s_p = state_ptr + index * stride_state + (i_h * V + i_v * BV) * K
    S0 = gl.zeros([BV, 32], gl.float32, MMA)
    S1 = gl.zeros([BV, 32], gl.float32, MMA)
    S2 = gl.zeros([BV, 32], gl.float32, MMA)
    S3 = gl.zeros([BV, 32], gl.float32, MMA)
    if valid:
        S0 = S0 + gl.amd.gfx1250.buffer_load(s_p, s_off).to(gl.float32)
        S1 = S1 + gl.amd.gfx1250.buffer_load(s_p + 32, s_off).to(gl.float32)
        S2 = S2 + gl.amd.gfx1250.buffer_load(s_p + 64, s_off).to(gl.float32)
        S3 = S3 + gl.amd.gfx1250.buffer_load(s_p + 96, s_off).to(gl.float32)

    SL_K: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[K, 8]], [BT, K], [1, 0]
    )
    SL_V: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BV, 8]], [BT, BV], [1, 0]
    )
    SL_A: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BT, 8]], [BT, BT], [1, 0]
    )
    SL_O: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BT, 8]], [BV, BT], [1, 0]
    )
    w_s = gl.allocate_shared_memory(w_ptr.dtype.element_ty, [NUM_STAGES, BT, K], SL_K)
    q_s = gl.allocate_shared_memory(q_ptr.dtype.element_ty, [NUM_STAGES, BT, K], SL_K)
    k_s = gl.allocate_shared_memory(k_ptr.dtype.element_ty, [NUM_STAGES, BT, K], SL_K)
    u_s = gl.allocate_shared_memory(u_ptr.dtype.element_ty, [NUM_STAGES, BT, BV], SL_V)
    a_s = gl.allocate_shared_memory(a_ptr.dtype.element_ty, [NUM_STAGES, BT, BT], SL_A)
    o_s = gl.allocate_shared_memory(o_ptr.dtype.element_ty, [BV, BT], SL_O)

    # One descriptor per sequence: the clamp zero-fills the rows past T_n.
    tok = bos.to(gl.int64)
    dw = _tdm.make_tensor_descriptor(
        base=w_ptr + tok * (H * K) + i_h * K,
        shape=(T_n, K),
        strides=(H * K, 1),
        block_shape=(BT, K),
        layout=SL_K,
    )
    dq = _tdm.make_tensor_descriptor(
        base=q_ptr + tok * (HG * K) + i_hg * K,
        shape=(T_n, K),
        strides=(HG * K, 1),
        block_shape=(BT, K),
        layout=SL_K,
    )
    dk = _tdm.make_tensor_descriptor(
        base=k_ptr + tok * (HG * K) + i_hg * K,
        shape=(T_n, K),
        strides=(HG * K, 1),
        block_shape=(BT, K),
        layout=SL_K,
    )
    du = _tdm.make_tensor_descriptor(
        base=u_ptr + tok * (H * V) + i_h * V + i_v * BV,
        shape=(T_n, BV),
        strides=(H * V, 1),
        block_shape=(BT, BV),
        layout=SL_V,
    )
    da = _tdm.make_tensor_descriptor(
        base=a_ptr + tok * (H * BT) + i_h * BT,
        shape=(T_n, BT),
        strides=(H * BT, 1),
        block_shape=(BT, BT),
        layout=SL_A,
    )
    o_p = o_ptr + tok * (H * V) + i_h * V + i_v * BV
    if SAVE_H:
        boh = gl.load(chunk_off_ptr + i_n).to(gl.int64)
        h_p = h_ptr + (boh * H + i_h) * (V * K) + i_v * BV * K
    else:
        h_p = h_ptr
    g_p = g_ptr + tok * H + i_h
    rt = gl.arange(0, BT, G1)
    g_c = gl.load(g_p + rt.to(gl.int64) * H, mask=rt < T_n, other=0.0)
    gl_c = gl.load(
        g_p + gl.maximum(gl.minimum(BT, T_n) - 1, 0).to(gl.int64) * H,
        mask=T_n > 0,
        other=0.0,
    )

    # A chunk is 3 tensor-data-mover ops per warp, so waiting down to P * 3 leaves the
    # newest P chunks in flight. A warp's wait covers only its own share of a stage's
    # tiles; the compiler's shared-memory hazard pass puts a workgroup barrier between
    # the wait and the stage's first read (an explicit gl.barrier() would also drain
    # the o stores).
    for j in gl.static_range(P):
        if j < nc:
            _load_chunk(dw, dq, dk, du, da, w_s, q_s, k_s, u_s, a_s, j, BT, NUM_STAGES)
    for i in range(nc - P):
        _load_chunk(dw, dq, dk, du, da, w_s, q_s, k_s, u_s, a_s, i + P, BT, NUM_STAGES)
        _tdm.async_wait(P * 3)
        S0, S1, S2, S3, g_c, gl_c = _step(
            S0, S1, S2, S3, g_c, gl_c, i, g_p, w_s, q_s, k_s, u_s, a_s, o_s, o_p, h_p,
            s_off, T_n, scale, H, K, V, BT, BV, NUM_STAGES, MMA, A_OP, B_OP, G1, SAVE_H,
        )  # fmt: skip
    for i in range(gl.maximum(nc - P, 0), nc):
        _tdm.async_wait(0)
        S0, S1, S2, S3, g_c, gl_c = _step(
            S0, S1, S2, S3, g_c, gl_c, i, g_p, w_s, q_s, k_s, u_s, a_s, o_s, o_p, h_p,
            s_off, T_n, scale, H, K, V, BT, BV, NUM_STAGES, MMA, A_OP, B_OP, G1, SAVE_H,
        )  # fmt: skip

    if INPLACE_UPDATE and valid:
        gl.amd.gfx1250.buffer_store(S0.to(state_ptr.dtype.element_ty), s_p, s_off)
        gl.amd.gfx1250.buffer_store(S1.to(state_ptr.dtype.element_ty), s_p + 32, s_off)
        gl.amd.gfx1250.buffer_store(S2.to(state_ptr.dtype.element_ty), s_p + 64, s_off)
        gl.amd.gfx1250.buffer_store(S3.to(state_ptr.dtype.element_ty), s_p + 96, s_off)


def chunk_gdn_h_o(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor,
    A_qk: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    inplace_update: bool,
    chunk_offsets: Optional[torch.Tensor],
    o: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """(o, per-chunk states h if chunk_offsets is given) of
    chunk_gated_delta_rule_fwd_h + chunk_fwd_o for contiguous [1, T, Hg, 128] bf16 q / k,
    [1, T, H, 128] bf16 w / u, [1, T, H, 64] bf16 A_qk, fp32 [1, T, H] g and a pool of contiguous [H, 128, 128] state slots;
    o (contiguous [1, T, H, 128]) is written in place when given."""
    _, T, Hg, K = k.shape
    H, V = u.shape[-2], u.shape[-1]
    N = len(cu_seqlens) - 1
    save_h = chunk_offsets is not None
    h = k.new_empty(1, len(chunk_indices), H, V, K) if save_h else None
    if o is None:
        # Rows past cu_seqlens[-1] stay unwritten (chunk_fwd_o zero-fills them); the
        # backend passes only the batch's tokens, and checking would need a host sync.
        o = torch.empty_like(u)
    chunk_gdn_h_o_kernel[(N * H * (V // _H_O_BV),)](
        q,
        k,
        u,
        w,
        g,
        A_qk,
        o,
        o if h is None else h,
        initial_state,
        initial_state_indices,
        initial_state.stride(0),
        cu_seqlens,
        chunk_offsets if save_h else cu_seqlens,
        scale,
        H=H,
        HG=Hg,
        K=K,
        V=V,
        BT=CHUNK_SIZE,
        BV=_H_O_BV,
        NUM_STAGES=_H_O_STAGES,
        SAVE_H=save_h,
        INPLACE_UPDATE=inplace_update,
        num_warps=_H_O_WARPS,
    )
    return o, h
