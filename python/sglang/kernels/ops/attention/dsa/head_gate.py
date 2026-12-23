import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp8_bytes import e4m3_store_view, store_e4m3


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
):
    # Keep act_quant's arithmetic and (BF16_GATE_ROUND) the BF16 gate rounding point.
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, 128)
    q = tl.load(
        Q + rows[:, None] * 128 + cols[None, :], rows[:, None] < ROWS, other=0
    ).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(q), 1), 1e-4)
    scale = amax * (1.0 / 448.0)
    if ROUND_SCALE:
        scale = tl.exp2(tl.ceil(tl.log2(scale)))
    quant = tl.minimum(tl.maximum(q / scale[:, None], -448.0), 448.0)
    store_e4m3(Q8 + rows[:, None] * 128 + cols[None, :], quant, rows[:, None] < ROWS)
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Kimi's no-RoPE indexer Q quantization and BF16 head-gate scaling.

    Equivalent to act_quant(query, 128, scale_fmt), followed by
    float(bf16(gate * heads**-0.5)) * q_scale * softmax_scale.
    SSMax first rounds gate * (log1p_pos * s + b) to bf16; bf16_head_gate=False drops bf16().
    Query is contiguous [tokens, heads, 128]; gate may have a padded row stride.
    """
    assert query.is_cuda and query.dtype == torch.bfloat16
    assert query.ndim == 3 and query.shape[-1] == 128 and query.is_contiguous()
    tokens, heads, _ = query.shape
    assert gate.shape == (tokens, heads) and gate.stride(-1) == 1
    assert gate.device == query.device and gate.dtype == torch.bfloat16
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
            e4m3_store_view(q8),
            weights,
            ssmax_log1p_pos if use_ssmax else gate,
            ssmax_s if use_ssmax else gate,
            ssmax_b if use_ssmax else gate,
            tokens * heads,
            ssmax_log1p_pos.stride(0) if use_ssmax else 0,
            heads,
            gate.stride(0),
            heads**-0.5,
            softmax_scale,
            scale_fmt is not None,
            32,
            BF16_GATE_ROUND=bf16_head_gate,
            USE_SSMAX=use_ssmax,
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
