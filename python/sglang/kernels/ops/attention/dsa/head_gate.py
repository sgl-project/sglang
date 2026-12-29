import torch
import triton
import triton.language as tl


@triton.jit
def _hadamard128_butterfly(x, BLOCK_M: tl.constexpr, STRIDE: tl.constexpr):
    # Pairs (i, i + STRIDE) with bit log2(STRIDE) of i clear -> (lo + hi, lo - hi).
    x4 = tl.reshape(x, [BLOCK_M, 128 // (2 * STRIDE), 2, STRIDE])
    x4 = tl.permute(x4, [0, 1, 3, 2])
    lo, hi = tl.split(x4)
    y = tl.permute(tl.join(lo + hi, lo - hi), [0, 1, 3, 2])
    return tl.reshape(y, [BLOCK_M, 128])


@triton.jit
def _hadamard128_rows(x, BLOCK_M: tl.constexpr):
    # rotate_activation of fp32 rows [BLOCK_M, 128]: the stage order of the JIT
    # hadamard_transform for 128 (strides 1..64), its scale, then the bf16 output.
    x = _hadamard128_butterfly(x, BLOCK_M, 1)
    x = _hadamard128_butterfly(x, BLOCK_M, 2)
    x = _hadamard128_butterfly(x, BLOCK_M, 4)
    x = _hadamard128_butterfly(x, BLOCK_M, 8)
    x = _hadamard128_butterfly(x, BLOCK_M, 16)
    x = _hadamard128_butterfly(x, BLOCK_M, 32)
    x = _hadamard128_butterfly(x, BLOCK_M, 64)
    return (x * 0.08838834764831845).to(tl.bfloat16).to(tl.float32)


# ROWS is not specialized: one compile serves every decode / verify batch size
@triton.jit(do_not_specialize=["ROWS", "LOG1P_STRIDE"])
def _indexer_q_quant_head_gate_kernel(
    Q,
    G,
    Q8,
    W,
    LOG1P,
    SSMAX_S,
    SSMAX_B,
    ROWS,
    LOG1P_STRIDE,
    HEADS: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    GATE_SCALE: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BF16_GATE_ROUND: tl.constexpr = True,
    USE_SSMAX: tl.constexpr = False,
    ROTATE: tl.constexpr = False,
):
    # Keep act_quant's arithmetic and (BF16_GATE_ROUND) the BF16 gate rounding point.
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, 128)
    q = tl.load(
        Q + rows[:, None] * 128 + cols[None, :], rows[:, None] < ROWS, other=0
    ).to(tl.float32)
    if ROTATE:
        q = _hadamard128_rows(q, BLOCK_M)
    amax = tl.maximum(tl.max(tl.abs(q), 1), 1e-4)
    scale = amax * (1.0 / 448.0)
    if ROUND_SCALE:
        scale = tl.exp2(tl.ceil(tl.log2(scale)))
    quant = tl.minimum(tl.maximum(q / scale[:, None], -448.0), 448.0)
    tl.store(Q8 + rows[:, None] * 128 + cols[None, :], quant, rows[:, None] < ROWS)
    tok = rows // HEADS
    head = rows % HEADS
    gate = tl.load(G + tok * GATE_STRIDE + head, rows < ROWS, other=0).to(tl.float32)
    if USE_SSMAX:
        lp = tl.load(LOG1P + tok * LOG1P_STRIDE, rows < ROWS, other=0).to(tl.float32)
        s = tl.load(SSMAX_S + head, rows < ROWS, other=0).to(tl.float32)
        b = tl.load(SSMAX_B + head, rows < ROWS, other=0).to(tl.float32)
        gate = (gate * (lp * s + b)).to(tl.bfloat16).to(tl.float32)
    if BF16_GATE_ROUND:
        gate = (gate * GATE_SCALE).to(tl.bfloat16).to(tl.float32)
    else:
        gate = gate * GATE_SCALE
    tl.store(W + rows, gate * scale * SOFTMAX_SCALE, rows < ROWS)


def indexer_q_quant_head_gate(
    query: torch.Tensor,
    gate: torch.Tensor,
    softmax_scale: float,
    scale_fmt: str | None = None,
    *,
    bf16_head_gate: bool = True,
    ssmax_log1p_pos: torch.Tensor | None = None,
    ssmax_s: torch.Tensor | None = None,
    ssmax_b: torch.Tensor | None = None,
    rotate: bool = False,
    gate_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """No-RoPE indexer Q quantization and head-gate scaling (Kimi, GLM-5 k-pool).

    Equivalent to act_quant(query, 128, scale_fmt), followed by
    float(bf16(gate * gate_scale)) * q_scale * softmax_scale, gate_scale
    defaulting to heads**-0.5. SSMax first rounds gate * (log1p_pos * s + b) to
    bf16; bf16_head_gate=False drops bf16(). rotate=True first applies
    rotate_activation (the 128-wide Hadamard, bf16 out) to query, bit-exact.
    Query is contiguous [tokens, heads, 128]; gate is bf16 or fp32 and may have
    a padded row stride.
    """
    assert query.is_cuda and query.dtype == torch.bfloat16
    assert query.ndim == 3 and query.shape[-1] == 128 and query.is_contiguous()
    tokens, heads, _ = query.shape
    assert gate.shape == (tokens, heads) and gate.stride(-1) == 1
    assert gate.device == query.device
    assert gate.dtype in (torch.bfloat16, torch.float32)
    use_ssmax = ssmax_log1p_pos is not None
    if use_ssmax:
        assert ssmax_s is not None and ssmax_b is not None
        assert ssmax_log1p_pos.shape == (tokens,)
        assert ssmax_s.shape == (heads,) and ssmax_s.is_contiguous()
        assert ssmax_b.shape == (heads,) and ssmax_b.is_contiguous()
    q8 = torch.empty_like(query, dtype=torch.float8_e4m3fn)
    weights = torch.empty((tokens, heads, 1), device=query.device, dtype=torch.float32)
    if tokens:
        _indexer_q_quant_head_gate_kernel[(triton.cdiv(tokens * heads, 32),)](
            query,
            gate,
            q8,
            weights,
            ssmax_log1p_pos if use_ssmax else gate,
            ssmax_s if use_ssmax else gate,
            ssmax_b if use_ssmax else gate,
            tokens * heads,
            ssmax_log1p_pos.stride(0) if use_ssmax else 0,
            heads,
            gate.stride(0),
            heads**-0.5 if gate_scale is None else gate_scale,
            softmax_scale,
            scale_fmt is not None,
            32,
            BF16_GATE_ROUND=bf16_head_gate,
            USE_SSMAX=use_ssmax,
            ROTATE=rotate,
            num_stages=0 if scale_fmt is not None else 2,
        )
    return q8, weights


@triton.jit(do_not_specialize=["ROWS"])
def _indexer_head_gate_kernel(
    G,
    W,
    ROWS,
    HEADS: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    GATE_SCALE: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    gate = tl.load(
        G + rows // HEADS * GATE_STRIDE + rows % HEADS, rows < ROWS, other=0
    ).to(tl.float32)
    gate = (gate * GATE_SCALE).to(tl.bfloat16).to(tl.float32)
    tl.store(W + rows, gate * SOFTMAX_SCALE, rows < ROWS)


def indexer_head_gate(gate: torch.Tensor, softmax_scale: float) -> torch.Tensor:
    """BF16 head-gate scaling for an indexer whose query carries no scale.

    Equivalent to float(bf16(gate * heads**-0.5)).unsqueeze(-1) * softmax_scale.
    Gate is [tokens, heads] and may have a padded row stride.
    """
    assert gate.is_cuda and gate.dtype == torch.bfloat16
    assert gate.ndim == 2 and gate.stride(-1) == 1
    tokens, heads = gate.shape
    weights = torch.empty((tokens, heads, 1), device=gate.device, dtype=torch.float32)
    if tokens:
        _indexer_head_gate_kernel[(triton.cdiv(tokens * heads, 256),)](
            gate,
            weights,
            tokens * heads,
            heads,
            gate.stride(0),
            heads**-0.5,
            softmax_scale,
            256,
        )
    return weights


INDEXER_HEAD_GATE_PROJ_MAX_M = 16


@triton.jit
def _indexer_head_gate_proj_kernel(
    X,
    W,
    OUT,
    M,
    stride_xm,
    stride_wn,
    stride_om,
    scale,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # One program per head; the K loop is unrolled so every load issues up front.
    h = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    for k0 in tl.static_range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        w = tl.load(W + h * stride_wn + offs_k, mask=mask_k, other=0.0)
        x = tl.load(
            X + offs_m[:, None] * stride_xm + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += x * w[None, :].to(tl.float32)
    tl.store(OUT + offs_m * stride_om + h, tl.sum(acc, axis=1) * scale, mask=mask_m)


def indexer_head_gate_proj(
    x: torch.Tensor, weight: torch.Tensor, scale: float
) -> torch.Tensor:
    """``(x.float() @ weight.T) * scale`` for the DSA indexer's fp32 weights_proj.

    x is [M, K] bf16 or fp32 with M <= INDEXER_HEAD_GATE_PROJ_MAX_M, weight is
    [heads, K] fp32; returns [M, heads] fp32. Every product is an fp32 FMA (no
    TF32), as in cuBLAS's SIMT sgemm, but the fp32 summation order differs.
    """
    assert x.is_cuda and x.ndim == 2 and weight.ndim == 2
    assert x.shape[1] == weight.shape[1] and weight.dtype == torch.float32
    m, k = x.shape
    assert m <= INDEXER_HEAD_GATE_PROJ_MAX_M
    x = x if x.stride(1) == 1 else x.contiguous()
    weight = weight if weight.stride(1) == 1 else weight.contiguous()
    out = torch.empty((m, weight.shape[0]), dtype=torch.float32, device=x.device)
    if m == 0:
        return out
    block_m = triton.next_power_of_2(m)
    _indexer_head_gate_proj_kernel[(weight.shape[0],)](
        x,
        weight,
        out,
        m,
        x.stride(0),
        weight.stride(0),
        out.stride(0),
        float(scale),
        K=k,
        BLOCK_M=block_m,
        BLOCK_K=512 if block_m <= 8 else 256,
        num_warps=4,
    )
    return out
