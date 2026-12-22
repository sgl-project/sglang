"""Width-generic gated causal conv1d Triton kernels for LFM3 on ROCm.

LFM3's ``Lfm3ShortConv`` fuses ``B_gate * x``, a depthwise causal conv1d with
``conv_L_cache`` taps (K=7), and the ``C_gate`` output gate. The CuTe DSL
implementation in ``cutedsl_gated_conv.py`` is CUDA-only, so ROCm currently
falls back to a per-request ``F.conv1d`` loop with extra transposes/copies.
These kernels keep the packed ``[B_gate | C_gate | x]`` layout and perform the
same fp32 math on token-major tensors for both decode and varlen prefill.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _gated_conv_prefill_kernel(
    proj_ptr,
    weight_ptr,
    bias_ptr,
    state_ptr,
    query_start_loc_ptr,
    cache_indices_ptr,
    has_initial_state_ptr,
    out_ptr,
    proj_stride_t: tl.constexpr,
    weight_stride_d: tl.constexpr,
    state_stride_slot: tl.constexpr,
    state_stride_d: tl.constexpr,
    state_stride_w: tl.constexpr,
    out_stride_t: tl.constexpr,
    blocks_per_seq,
    num_slots,
    dim: tl.constexpr,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid = tl.program_id(0)
    seq = pid // blocks_per_seq
    token_block = pid - seq * blocks_per_seq
    start = tl.load(query_start_loc_ptr + seq)
    end = tl.load(query_start_loc_ptr + seq + 1)
    treq = end - start

    slot = tl.load(cache_indices_ptr + seq)
    active = (slot >= 0) & (slot < num_slots)
    slot_c = tl.where(active, slot, 0)
    has_init = tl.load(has_initial_state_ptr + seq) != 0

    d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    valid_d = d < dim
    t_rel = token_block * BLOCK_T + tl.arange(0, BLOCK_T)
    valid_t = t_rel < treq
    active_t = valid_t & active

    acc = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + d, mask=valid_d, other=0.0).to(tl.float32)
        acc += bias[None, :]

    for k in tl.static_range(0, K):
        pos = t_rel - (K - 1) + k
        in_seq = (pos >= 0) & (pos < treq)
        pidx = start + pos
        mask_proj = (valid_t & active & in_seq)[:, None] & valid_d[None, :]
        b = tl.load(
            proj_ptr + pidx[:, None] * proj_stride_t + d[None, :],
            mask=mask_proj,
            other=0.0,
        ).to(tl.float32)
        x = tl.load(
            proj_ptr + pidx[:, None] * proj_stride_t + (2 * dim + d[None, :]),
            mask=mask_proj,
            other=0.0,
        ).to(tl.float32)
        bx = b * x

        use_state = (pos < 0) & (pos >= -(K - 1)) & valid_t & active & has_init
        state_idx = pos + (K - 1)
        state_mask = use_state[:, None] & valid_d[None, :]
        st = tl.load(
            state_ptr
            + slot_c * state_stride_slot
            + d[None, :] * state_stride_d
            + state_idx[:, None] * state_stride_w,
            mask=state_mask,
            other=0.0,
        ).to(tl.float32)
        bx = tl.where(in_seq[:, None], bx, st)

        w = tl.load(weight_ptr + d * weight_stride_d + k, mask=valid_d, other=0.0).to(
            tl.float32
        )
        acc += bx * w[None, :]

    c_gate = tl.load(
        proj_ptr + (start + t_rel)[:, None] * proj_stride_t + (dim + d[None, :]),
        mask=active_t[:, None] & valid_d[None, :],
        other=0.0,
    ).to(tl.float32)
    y = tl.where(active_t[:, None], acc * c_gate, 0.0).to(out_ptr.dtype.element_ty)
    tl.store(
        out_ptr + (start + t_rel)[:, None] * out_stride_t + d[None, :],
        y,
        mask=valid_t[:, None] & valid_d[None, :],
    )

    # Only the first token block touches the initial state and writes the final
    # rolling window; later blocks read the halo from proj, so there is no
    # cross-block state dependency.
    if token_block == 0:
        # Order the initial-state halo loads above before overwriting the state.
        tl.debug_barrier()
        write_state = (treq > 0) & active
        for j in tl.static_range(0, K - 1):
            pos_w = treq - (K - 1) + j
            in_seq_w = pos_w >= 0
            pidx_w = start + pos_w
            b_w = tl.load(
                proj_ptr + pidx_w * proj_stride_t + d,
                mask=valid_d & write_state & in_seq_w,
                other=0.0,
            ).to(tl.float32)
            x_w = tl.load(
                proj_ptr + pidx_w * proj_stride_t + 2 * dim + d,
                mask=valid_d & write_state & in_seq_w,
                other=0.0,
            ).to(tl.float32)
            bx_w = b_w * x_w
            state_idx_w = treq + j
            st_w = tl.load(
                state_ptr
                + slot_c * state_stride_slot
                + d * state_stride_d
                + state_idx_w * state_stride_w,
                mask=valid_d & write_state & (~in_seq_w) & has_init,
                other=0.0,
            ).to(tl.float32)
            val_w = tl.where(in_seq_w, bx_w, st_w)
            tl.store(
                state_ptr
                + slot_c * state_stride_slot
                + d * state_stride_d
                + j * state_stride_w,
                val_w.to(state_ptr.dtype.element_ty),
                mask=valid_d & write_state,
            )


@triton.jit
def _gated_conv_decode_kernel(
    proj_ptr,
    weight_ptr,
    bias_ptr,
    state_ptr,
    cache_indices_ptr,
    out_ptr,
    proj_stride_t: tl.constexpr,
    weight_stride_d: tl.constexpr,
    state_stride_slot: tl.constexpr,
    state_stride_d: tl.constexpr,
    state_stride_w: tl.constexpr,
    out_stride_t: tl.constexpr,
    num_slots,
    dim: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    token = tl.program_id(0)
    d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    valid_d = d < dim

    slot = tl.load(cache_indices_ptr + token)
    active = (slot >= 0) & (slot < num_slots)
    slot_c = tl.where(active, slot, 0)

    j = tl.arange(0, K_PAD)[:, None]
    state_base = slot_c * state_stride_slot + d[None, :] * state_stride_d
    prev = tl.load(
        state_ptr + state_base + j * state_stride_w,
        mask=active & valid_d[None, :] & (j < K - 1),
        other=0.0,
    ).to(tl.float32)
    # Load the shifted tail before any state store so the in-place update cannot
    # race with the write of the new Bx value into row K-2.
    shifted = tl.load(
        state_ptr + state_base + (j + 1) * state_stride_w,
        mask=active & valid_d[None, :] & (j < K - 2),
        other=0.0,
    )
    k = tl.arange(0, K_PAD)[:, None]
    w_prev = tl.load(
        weight_ptr + d[None, :] * weight_stride_d + k,
        mask=valid_d[None, :] & (k < K - 1),
        other=0.0,
    ).to(tl.float32)

    b_gate = tl.load(proj_ptr + token * proj_stride_t + d, mask=valid_d, other=0.0).to(
        tl.float32
    )
    x = tl.load(
        proj_ptr + token * proj_stride_t + 2 * dim + d, mask=valid_d, other=0.0
    ).to(tl.float32)
    c_gate = tl.load(
        proj_ptr + token * proj_stride_t + dim + d, mask=valid_d, other=0.0
    ).to(tl.float32)
    bx = b_gate * x
    w_last = tl.load(
        weight_ptr + d * weight_stride_d + (K - 1), mask=valid_d, other=0.0
    ).to(tl.float32)

    acc = tl.sum(prev * w_prev, axis=0) + bx * w_last
    if HAS_BIAS:
        acc += tl.load(bias_ptr + d, mask=valid_d, other=0.0).to(tl.float32)

    y = tl.where(active, acc * c_gate, 0.0).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + token * out_stride_t + d, y, mask=valid_d)

    tl.store(
        state_ptr + state_base + j * state_stride_w,
        shifted,
        mask=active & valid_d[None, :] & (j < K - 2),
    )
    tl.store(
        state_ptr + state_base + (K - 2) * state_stride_w,
        bx.to(state_ptr.dtype.element_ty),
        mask=active & valid_d,
    )


def gated_causal_conv1d_prefill_triton(
    proj: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    query_start_loc: torch.Tensor,
    slot_idx: torch.Tensor,
    has_initial_state: torch.Tensor,
    max_seq_len: int | None = None,
    block_t: int = 32,
    block_d: int | None = None,
) -> torch.Tensor:
    """Triton C-gated depthwise causal conv prefill (varlen, token-major)."""
    tokens = proj.shape[0]
    dim = weight.shape[0]
    K = weight.shape[-1]
    out = proj.new_empty((tokens, dim))
    if tokens == 0:
        return out
    num_sequences = query_start_loc.numel() - 1
    if max_seq_len is None:
        max_seq_len = tokens
    if block_d is None:
        # Wider channel tiles amortize the K-tap loop on long prefill chunks;
        # 128 is faster for short/medium chunks on gfx1151.
        block_d = 256 if max_seq_len >= 4096 else 128
    blocks_per_seq = triton.cdiv(max_seq_len, block_t)
    grid = (num_sequences * blocks_per_seq, triton.cdiv(dim, block_d))
    bias_ptr = bias if bias is not None else weight
    _gated_conv_prefill_kernel[grid](
        proj,
        weight,
        bias_ptr,
        conv_state,
        query_start_loc,
        slot_idx,
        has_initial_state,
        out,
        proj.stride(0),
        weight.stride(0),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        out.stride(0),
        blocks_per_seq,
        conv_state.shape[0],
        dim,
        K,
        BLOCK_T=block_t,
        BLOCK_D=block_d,
        HAS_BIAS=bias is not None,
        num_warps=4,
    )
    return out


def gated_causal_conv1d_decode_triton(
    proj: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    slot_idx: torch.Tensor,
    block_d: int = 128,
) -> torch.Tensor:
    """Triton C-gated depthwise causal conv decode (one token per request)."""
    tokens = proj.shape[0]
    dim = weight.shape[0]
    K = weight.shape[-1]
    out = proj.new_empty((tokens, dim))
    if tokens == 0:
        return out
    k_pad = triton.next_power_of_2(K)
    grid = (tokens, triton.cdiv(dim, block_d))
    bias_ptr = bias if bias is not None else weight
    _gated_conv_decode_kernel[grid](
        proj,
        weight,
        bias_ptr,
        conv_state,
        slot_idx,
        out,
        proj.stride(0),
        weight.stride(0),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        out.stride(0),
        conv_state.shape[0],
        dim,
        K,
        K_PAD=k_pad,
        BLOCK_D=block_d,
        HAS_BIAS=bias is not None,
        num_warps=4,
    )
    return out
