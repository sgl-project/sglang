"""Gluon MoE GEMM for gfx1250 with FP8 activations and FP8 weights.

Scales are per tensor: one activation scale for the call and one weight scale
per expert, applied to the fp32 accumulator before the bias. Rows are consumed
in the expert-sorted order described by aiter's routing metadata (``ExptHist``,
``ExptOffs``, ``ExptData``); GEMM 1 gathers token rows through ``GatherIndx``.

W uses SGLang's FusedMoE layout ``(E, N, K)`` with K contiguous. Each W tile is
staged as ``(BLOCK_N, BLOCK_K)`` and read through a permuted view, so the
checkpoint weights are consumed without a re-layout.
"""

import functools
from typing import Optional

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

_WMMA_K = gl.constexpr(128)


def _blocked_2d(num_warps: int, rows: int, cols: int, vec: int):
    tn = max(1, min(32, cols // vec))
    tm = 32 // tn
    wm = max(1, min(num_warps, rows // tm))
    wn = num_warps // wm
    return gl.BlockedLayout([1, vec], [tm, tn], [wm, wn], [1, 0])


@functools.cache
def get_moe_a8w8_layouts(num_warps, BLOCK_M, BLOCK_N, BLOCK_K, OUT_BLOCK_N, idx_width):
    if num_warps == 4:
        warp_bases = [[0, 1], [0, 2]]
    elif BLOCK_M == 16:
        warp_bases = [[0, 1], [0, 2], [0, 4]]
    else:
        warp_bases = [[0, 1], [0, 2], [1, 0]]
    wmma = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=warp_bases,
        reg_bases=[],
        instr_shape=[16, 16, _WMMA_K.value],
    )
    return dict(
        WMMA_LAYOUT=wmma,
        DOT_LAYOUT_X=gl.DotOperandLayout(operand_index=0, parent=wmma, k_width=16),
        DOT_LAYOUT_W=gl.DotOperandLayout(operand_index=1, parent=wmma, k_width=16),
        SHARED_LAYOUT_X=gl.PaddedSharedLayout.with_identity_for(
            [[BLOCK_K, 16]], [BLOCK_M, BLOCK_K], [1, 0]
        ),
        SHARED_LAYOUT_W=gl.PaddedSharedLayout.with_identity_for(
            [[BLOCK_K, 16]], [BLOCK_N, BLOCK_K], [1, 0]
        ),
        ACC_LAYOUT=_blocked_2d(num_warps, BLOCK_M, BLOCK_N, 8),
        OUT_LAYOUT=_blocked_2d(num_warps, BLOCK_M, OUT_BLOCK_N, 8),
        IDX_LAYOUT=gl.SliceLayout(
            0,
            gl.BlockedLayout([1, idx_width], [32, 1], [1, num_warps], [0, 1]),
        ),
    )


@gluon.jit
def _consume_k_block(
    acc,
    x_slot,
    w_slot,
    DOT_LAYOUT_X: gl.constexpr,
    DOT_LAYOUT_W: gl.constexpr,
    NUM_SUBTILES: gl.constexpr,
):
    SUB: gl.constexpr = _WMMA_K
    x_cur = x_slot.slice(0, SUB, dim=1).load(layout=DOT_LAYOUT_X)
    w_cur = w_slot.slice(0, SUB, dim=1).permute((1, 0)).load(layout=DOT_LAYOUT_W)
    for j in gl.static_range(NUM_SUBTILES - 1):
        x_nxt = x_slot.slice((j + 1) * SUB, SUB, dim=1).load(layout=DOT_LAYOUT_X)
        w_nxt = (
            w_slot.slice((j + 1) * SUB, SUB, dim=1)
            .permute((1, 0))
            .load(layout=DOT_LAYOUT_W)
        )
        acc = gl.amd.gfx1250.wmma(x_cur, w_cur, acc)
        x_cur = x_nxt
        w_cur = w_nxt
    return gl.amd.gfx1250.wmma(x_cur, w_cur, acc)


@gluon.jit
def _swiglu_oai(acc, alpha, limit):
    # Gate on even columns, up on odd columns: silu_alpha(gate) * (up + 1).
    BM: gl.constexpr = acc.shape[0]
    BN: gl.constexpr = acc.shape[1]
    gate, up = gl.split(gl.reshape(acc, (BM, BN // 2, 2)))
    gate = gl.minimum(gate, limit)
    up = gl.minimum(gl.maximum(up, -limit), limit)
    s = gate / (1.0 + gl.exp2(-1.4426950408889634 * alpha * gate))
    return s * up + s


@gluon.jit
def _moe_gemm_a8w8_kernel(
    Y,
    stride_y_m,
    stride_y_n,
    X,
    stride_x_m,
    stride_x_k,
    XScale,
    W,
    stride_w_e,
    stride_w_n,
    stride_w_k,
    WScale,
    B,
    stride_b_e,
    Gammas,
    num_tokens,
    N,
    K,
    GatherIndx,
    ExptHist,
    ExptOffs,
    ExptData,
    grid_n,
    alpha,
    limit,
    APPLY_SWIGLU: gl.constexpr,
    ACTIVATION_REDUCTION_N: gl.constexpr,
    N_EXPTS_ACT: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    EVEN_K: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    DOT_LAYOUT_X: gl.constexpr,
    DOT_LAYOUT_W: gl.constexpr,
    SHARED_LAYOUT_X: gl.constexpr,
    SHARED_LAYOUT_W: gl.constexpr,
    ACC_LAYOUT: gl.constexpr,
    OUT_LAYOUT: gl.constexpr,
    IDX_LAYOUT: gl.constexpr,
):
    NUM_TDM_OPS: gl.constexpr = 2
    NUM_SUBTILES: gl.constexpr = BLOCK_K // _WMMA_K
    OUT_BLOCK_N: gl.constexpr = BLOCK_N // ACTIVATION_REDUCTION_N
    CLAMP_BOUNDS: gl.constexpr = not EVEN_K
    yN = N // ACTIVATION_REDUCTION_N

    pid = gl.program_id(0)
    pid_m = pid // grid_n
    pid_n = pid % grid_n

    expt_data = gl.load(ExptData + pid_m)
    if expt_data == -1:
        return
    expt_id = expt_data & 0x0000FFFF
    block_id = expt_data >> 16
    M = gl.load(ExptHist + expt_id)
    start_m = gl.load(ExptOffs + expt_id)
    off_m = BLOCK_M * block_id

    if GatherIndx is None:
        X += start_m.to(gl.int64) * stride_x_m
        x_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=X,
            shape=(M, K),
            strides=(stride_x_m, stride_x_k),
            block_shape=(BLOCK_M, BLOCK_K),
            layout=SHARED_LAYOUT_X,
        )
        offs_x_m = off_m
    else:
        if GatherIndx.dtype.element_ty == gl.uint16:
            oob_idx = num_tokens.to(gl.uint16)
        else:
            oob_idx = num_tokens
        offs_x_m = off_m + gl.arange(0, BLOCK_M, layout=IDX_LAYOUT)
        mask_idx = offs_x_m < M
        offs_x_m = offs_x_m % M
        offs_x_m = gl.load(GatherIndx + start_m + offs_x_m) // N_EXPTS_ACT
        offs_x_m = gl.where(mask_idx, offs_x_m, oob_idx)
        x_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=X,
            shape=(num_tokens, K),
            strides=(stride_x_m, stride_x_k),
            block_shape=(BLOCK_M, BLOCK_K),
            layout=SHARED_LAYOUT_X,
        )

    off_n = pid_n * BLOCK_N
    W += expt_id.to(gl.int64) * stride_w_e
    w_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=W,
        shape=(N, K),
        strides=(stride_w_n, stride_w_k),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=SHARED_LAYOUT_W,
    )

    x_buffer = gl.allocate_shared_memory(
        x_desc.dtype, shape=[NUM_BUFFERS] + x_desc.block_shape, layout=x_desc.layout
    )
    w_buffer = gl.allocate_shared_memory(
        w_desc.dtype, shape=[NUM_BUFFERS] + w_desc.block_shape, layout=w_desc.layout
    )

    write_idx = 0
    read_idx = 0
    for _ in gl.static_range(NUM_BUFFERS - 1):
        w_idx = write_idx % NUM_BUFFERS
        if GatherIndx is None:
            gl.amd.gfx1250.tdm.async_load(x_desc, [offs_x_m, 0], x_buffer.index(w_idx))
        else:
            gl.amd.gfx1250.tdm.async_gather(x_desc, offs_x_m, x_buffer.index(w_idx))
        gl.amd.gfx1250.tdm.async_load(w_desc, [off_n, 0], w_buffer.index(w_idx))
        x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            x_desc, add_offsets=[0, BLOCK_K], clamp_bounds=CLAMP_BOUNDS
        )
        w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            w_desc, add_offsets=[0, BLOCK_K], clamp_bounds=CLAMP_BOUNDS
        )
        write_idx += 1

    num_k_iter = (K + BLOCK_K - 1) // BLOCK_K
    acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)

    for _ in range(num_k_iter - (NUM_BUFFERS - 1)):
        w_idx = write_idx % NUM_BUFFERS
        if GatherIndx is None:
            gl.amd.gfx1250.tdm.async_load(x_desc, [offs_x_m, 0], x_buffer.index(w_idx))
        else:
            gl.amd.gfx1250.tdm.async_gather(x_desc, offs_x_m, x_buffer.index(w_idx))
        gl.amd.gfx1250.tdm.async_load(w_desc, [off_n, 0], w_buffer.index(w_idx))
        x_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            x_desc, add_offsets=[0, BLOCK_K], clamp_bounds=CLAMP_BOUNDS
        )
        w_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            w_desc, add_offsets=[0, BLOCK_K], clamp_bounds=CLAMP_BOUNDS
        )
        write_idx += 1

        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1) * NUM_TDM_OPS)
        r_idx = read_idx % NUM_BUFFERS
        acc = _consume_k_block(
            acc,
            x_buffer.index(r_idx),
            w_buffer.index(r_idx),
            DOT_LAYOUT_X,
            DOT_LAYOUT_W,
            NUM_SUBTILES,
        )
        read_idx += 1

    for i in gl.static_range(NUM_BUFFERS - 1):
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2 - i) * NUM_TDM_OPS)
        r_idx = read_idx % NUM_BUFFERS
        acc = _consume_k_block(
            acc,
            x_buffer.index(r_idx),
            w_buffer.index(r_idx),
            DOT_LAYOUT_X,
            DOT_LAYOUT_W,
            NUM_SUBTILES,
        )
        read_idx += 1

    acc = gl.convert_layout(acc, ACC_LAYOUT)
    acc = acc * (gl.load(XScale) * gl.load(WScale + expt_id))
    if B is not None:
        offs_b = off_n + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, ACC_LAYOUT))
        bias = gl.load(
            B + expt_id.to(gl.int64) * stride_b_e + offs_b,
            mask=offs_b < N,
            other=0.0,
        )
        acc = acc + bias.to(gl.float32)[None, :]

    if APPLY_SWIGLU:
        out = gl.convert_layout(_swiglu_oai(acc, alpha, limit), OUT_LAYOUT)
    else:
        out = gl.convert_layout(acc, OUT_LAYOUT)

    offs_m = off_m + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, OUT_LAYOUT))
    offs_n = pid_n * OUT_BLOCK_N + gl.arange(
        0, OUT_BLOCK_N, layout=gl.SliceLayout(0, OUT_LAYOUT)
    )
    mask_m = offs_m < M
    if Gammas is not None:
        gammas = gl.load(Gammas + start_m + offs_m, mask=mask_m, other=0.0)
        out = out * gammas.to(gl.float32)[:, None]

    rows = (start_m + offs_m).to(gl.int64)
    y_ptrs = Y + rows[:, None] * stride_y_m + offs_n[None, :] * stride_y_n
    gl.store(
        y_ptrs,
        out.to(Y.dtype.element_ty),
        mask=mask_m[:, None] & (offs_n[None, :] < yN),
    )


_DEFAULT_CONFIGS = {
    # block_m: (BLOCK_N, BLOCK_K, NUM_BUFFERS, num_warps)
    16: (128, 256, 3, 4),
    32: (128, 256, 3, 4),
    64: (128, 128, 3, 4),
    128: (128, 128, 3, 8),
}


def moe_gemm_a8w8(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    routing_data,
    gather_indx: Optional[torch.Tensor] = None,
    gammas: Optional[torch.Tensor] = None,
    apply_swiglu: bool = False,
    alpha: float = 1.0,
    limit: float = 7.0,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    config: Optional[tuple] = None,
) -> torch.Tensor:
    """Expert-sorted FP8 MoE GEMM, gfx1250 only (per-tensor scales, top-k routing).

    ``x`` is ``[num_tokens, K]`` FP8 when ``gather_indx`` is given (rows are
    gathered by ``gather_indx // n_expts_act``), otherwise ``[n_rows, K]`` FP8
    already in expert-sorted order. ``w`` is ``[E, N, K]`` FP8, ``w_scale``
    ``[E]`` fp32, ``x_scale`` a one-element fp32 tensor, ``bias`` ``[E, N]``.
    Returns ``[n_rows, N]`` (``[n_rows, N // 2]`` with SwiGLU) in sorted order;
    rows of gates this rank does not own are left untouched.
    """
    assert x.dtype == w.dtype and x.element_size() == 1, (x.dtype, w.dtype)
    assert w.stride(-1) == 1, "w must be K-contiguous [E, N, K]"
    assert x.stride(-1) == 1, "x must be K-contiguous"
    E, N, K = w.shape
    assert x.shape[-1] == K, f"x K={x.shape[-1]} != w K={K}"
    n_rows = x.shape[0] if gather_indx is None else gather_indx.shape[0]
    block_m = routing_data.block_m
    BLOCK_N, BLOCK_K, NUM_BUFFERS, num_warps = config or _DEFAULT_CONFIGS[block_m]
    NUM_BUFFERS = max(1, min(NUM_BUFFERS, triton.cdiv(K, BLOCK_K)))
    reduction_n = 2 if apply_swiglu else 1
    out_n = N // reduction_n
    if out is None:
        out = torch.empty((n_rows, out_n), device=x.device, dtype=out_dtype)

    expt_data = routing_data.expt_data
    grid_m = routing_data.n_blocks(n_rows, block_m)
    grid_n = triton.cdiv(N, BLOCK_N)
    idx_width = (
        16 if (gather_indx is not None and gather_indx.dtype == torch.uint16) else 8
    )

    _moe_gemm_a8w8_kernel[(grid_m * grid_n,)](
        out,
        out.stride(0),
        out.stride(1),
        x,
        x.stride(0),
        x.stride(1),
        x_scale,
        w,
        w.stride(0),
        w.stride(1),
        w.stride(2),
        w_scale,
        bias,
        None if bias is None else bias.stride(0),
        gammas,
        x.shape[0],
        N,
        K,
        gather_indx,
        expt_data.hist,
        expt_data.token_offs_raw,
        expt_data.block_pid_map,
        grid_n,
        alpha,
        limit,
        APPLY_SWIGLU=apply_swiglu,
        ACTIVATION_REDUCTION_N=reduction_n,
        N_EXPTS_ACT=routing_data.n_expts_act,
        BLOCK_M=block_m,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        NUM_BUFFERS=NUM_BUFFERS,
        EVEN_K=K % BLOCK_K == 0,
        num_warps=num_warps,
        **get_moe_a8w8_layouts(
            num_warps, block_m, BLOCK_N, BLOCK_K, BLOCK_N // reduction_n, idx_width
        ),
    )
    return out
