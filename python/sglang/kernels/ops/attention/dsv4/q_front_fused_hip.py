"""DeepSeek-V4 attention Q front on gfx950: wqkv_a split-K reduce + q_norm + fp8 quant.

The stock target-verify chain on gfx950, when aiter's tuned block-fp8 table sends wqkv_a
(N 2048, K 7168) to the Triton preshuffle split-K GEMM, is three launches:

    _gemm_a8w8_blockscale_preshuffle_kernel  fp32 partials [KSPLIT, M, 2048]
    _gemm_a8w8_blockscale_reduce_kernel      sum over KSPLIT -> bf16 qkv_a [M, 2048]
    _fused_rms_fp8_group_quant_kernel        q_norm RMSNorm + fp8 group-128 quant of
                                             q_lora = qkv_a[:, :1536]

``fused_qkv_a_reduce_q_norm_quant`` takes the partials of the first launch and does the
other two in one row-local kernel. The partial sum is one in-thread fp32 sum over the
KSPLIT planes in plane order (the stock reduce tile also keeps the whole KSPLIT axis in one
thread), rounded to bf16 and stored. The q_norm part re-reads that bf16 row with the stock
kernel's load shape (BLOCK_SIZE_N 2048, 4 warps, .cg), so the RMS sum, the scale and the fp8
rounding follow the stock reduction order. No atomics. Every output is bit-equal to the
stock chain.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _qkv_a_reduce_q_norm_quant_kernel(
    pp_ptr,  # fp32 [KSPLIT, M, N] split-K partials
    qkv_ptr,  # bf16 [M, N] reduced qkv_a (output)
    w_ptr,  # q_norm weight [N1]
    out1_ptr,  # bf16 [M, N1] normed q_lora (output)
    fp8_ptr,  # fp8 [M, N1] (output)
    bs_ptr,  # fp32 group scales (output; strides given)
    eps,
    N,
    N1,
    stride_pp_k,
    stride_pp_m,
    stride_qkv_m,
    stride_out1_m,
    stride_fp8_m,
    stride_bs_m,
    stride_bs_g,
    KSPLIT: tl.constexpr,
    BLOCK_N_FULL: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    QUANT_BLOCK_SIZE: tl.constexpr,
    DTYPE_MAX: tl.constexpr,
    DTYPE_MIN: tl.constexpr,
):
    m_pid = tl.program_id(0)
    # split-K reduce of one full row (q_lora + kv slice): fp32 sum over the planes, bf16 store
    offs_k = tl.arange(0, KSPLIT)
    offs_n = tl.arange(0, BLOCK_N_FULL)
    nmask = offs_n < N
    pp = tl.load(
        pp_ptr
        + m_pid.to(tl.int64) * stride_pp_m
        + offs_k[:, None] * stride_pp_k
        + offs_n[None, :],
        mask=nmask[None, :],
        other=0.0,
    )
    c = tl.sum(pp, axis=0)
    tl.store(
        qkv_ptr + m_pid * stride_qkv_m + offs_n,
        c.to(qkv_ptr.type.element_ty),
        mask=nmask,
    )
    tl.debug_barrier()

    # q_norm RMSNorm + fp8 group quant: the body of aiter _fused_rms_fp8_group_quant_kernel
    # (FIRST_INPUT_OUT, no residual, no second input) on the bf16 row just written
    n_offs = tl.arange(0, BLOCK_SIZE_N)
    NUM_QUANT_BLOCKS: tl.constexpr = BLOCK_SIZE_N // QUANT_BLOCK_SIZE
    mask1 = n_offs < N1
    inp1 = tl.load(
        qkv_ptr + m_pid * stride_qkv_m + n_offs,
        mask=mask1,
        other=0.0,
        cache_modifier=".cg",
    ).to(tl.float32)
    w1 = tl.load(w_ptr + n_offs, mask=mask1, other=0.0).to(tl.float32)
    row_norm = inp1 * inp1
    row_norm = tl.sum(row_norm, axis=-1)
    norm_factor = tl.math.rsqrt((row_norm / N1) + eps)
    norm1 = inp1 * norm_factor * w1
    tl.store(out1_ptr + m_pid * stride_out1_m + n_offs, norm1, mask=mask1)

    x = norm1.reshape(1, NUM_QUANT_BLOCKS, QUANT_BLOCK_SIZE)
    mx = tl.maximum(tl.max(tl.abs(x), axis=-1), 1e-10)
    scale_out = mx.to(tl.float32) / DTYPE_MAX
    scale_recip = 1.0 / scale_out.reshape(1, NUM_QUANT_BLOCKS, 1)
    x = tl.clamp(x * scale_recip, DTYPE_MIN, DTYPE_MAX)
    q = tl.ravel(x)
    s = tl.ravel(scale_out)
    tl.store(
        fp8_ptr + m_pid * stride_fp8_m + n_offs,
        q.to(fp8_ptr.dtype.element_ty),
        mask=mask1,
    )
    g_offs = tl.arange(0, NUM_QUANT_BLOCKS)
    num_bs_cols = (N1 + QUANT_BLOCK_SIZE - 1) // QUANT_BLOCK_SIZE
    tl.store(
        bs_ptr + m_pid * stride_bs_m + g_offs * stride_bs_g,
        s.to(bs_ptr.dtype.element_ty),
        mask=g_offs < num_bs_cols,
    )


def fused_qkv_a_reduce_q_norm_quant(
    partials: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    n1: int,
    transpose_scale: bool,
    group_size: int = 128,
    dtype_quant: torch.dtype = torch.float8_e4m3fn,
):
    """Reduce the split-K partials of wqkv_a and q_norm + quantize the q_lora slice.

    partials: fp32 [KSPLIT, M, N] from aiter's Triton preshuffle GEMM with
    ``skip_reduce=True``; KSPLIT must be a power of two. Returns
    ``(qkv_a bf16 [M, N], q_lora_normed bf16 [M, n1], q_lora_fp8 [M, n1], scales fp32)``
    with the scales laid out as aiter ``fused_rms_fp8_group_quant(transpose_scale=...)``
    returns them (callers apply ``view_aiter_fused_rms_transposed_fp8_scale`` as for stock).
    """
    ksplit, m, n = partials.shape
    assert partials.dtype == torch.float32 and partials.stride(2) == 1
    assert ksplit & (ksplit - 1) == 0, "KSPLIT must be a power of two"
    dev = partials.device
    qkv = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    out1 = torch.empty((m, n1), dtype=torch.bfloat16, device=dev)
    q8 = torch.empty((m, n1), dtype=dtype_quant, device=dev)
    nbs = (n1 + group_size - 1) // group_size
    if transpose_scale:
        bs = torch.empty((nbs, m), dtype=torch.float32, device=dev)
        bs_m, bs_g = bs.stride(1), bs.stride(0)
        # the (nbs, M) buffer presented as (M, nbs), like the stock wrapper returns it
        bs = bs.view(m, nbs)
    else:
        bs = torch.empty((m, nbs), dtype=torch.float32, device=dev)
        bs_m, bs_g = bs.stride(0), bs.stride(1)
    block_size_n = max(triton.next_power_of_2(n1), group_size)
    num_warps = (
        1
        if block_size_n <= 512
        else 4
        if block_size_n <= 2048
        else 8
        if block_size_n <= 4096
        else 16
    )
    dmax = torch.finfo(dtype_quant).max
    _qkv_a_reduce_q_norm_quant_kernel[(m,)](
        partials,
        qkv,
        weight,
        out1,
        q8,
        bs,
        eps,
        n,
        n1,
        partials.stride(0),
        partials.stride(1),
        qkv.stride(0),
        out1.stride(0),
        q8.stride(0),
        bs_m,
        bs_g,
        KSPLIT=ksplit,
        BLOCK_N_FULL=triton.next_power_of_2(n),
        BLOCK_SIZE_N=block_size_n,
        QUANT_BLOCK_SIZE=group_size,
        DTYPE_MAX=dmax,
        DTYPE_MIN=-dmax,
        num_warps=num_warps,
    )
    return qkv, out1, q8, bs
