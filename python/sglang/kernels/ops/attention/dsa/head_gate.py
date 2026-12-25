import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.dsa.index_k_norm_store import (
    _index_k_norm_store_token,
)
from sglang.kernels.ops.quantization.dsa_quant_k_cache import (
    _quantize_k_cache_store_body,
    quantize_k_cache_store_plan,
)


@triton.jit
def _indexer_q_quant_head_gate_block(
    Q,
    G,
    Q8,
    W,
    ROWS,
    block_id,
    HEADS: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    GATE_SCALE: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    Q_STRIDE_T: tl.constexpr,
    LOG1P=None,
    SSMAX_S=None,
    SSMAX_B=None,
    LOG1P_STRIDE=0,
    BF16_GATE_ROUND: tl.constexpr = True,
    USE_SSMAX: tl.constexpr = False,
):
    # Keep act_quant's arithmetic and the BF16 gate rounding point unchanged.
    rows = block_id * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, 128)
    q_off = (rows // HEADS) * Q_STRIDE_T + (rows % HEADS) * 128
    q = tl.load(Q + q_off[:, None] + cols[None, :], rows[:, None] < ROWS, other=0).to(
        tl.float32
    )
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
    Q_STRIDE_T: tl.constexpr,
    BF16_GATE_ROUND: tl.constexpr = True,
    USE_SSMAX: tl.constexpr = False,
):
    _indexer_q_quant_head_gate_block(
        Q,
        G,
        Q8,
        W,
        ROWS,
        tl.program_id(0),
        HEADS,
        GATE_STRIDE,
        GATE_SCALE,
        SOFTMAX_SCALE,
        ROUND_SCALE,
        BLOCK_M,
        Q_STRIDE_T,
        LOG1P,
        SSMAX_S,
        SSMAX_B,
        LOG1P_STRIDE,
        BF16_GATE_ROUND,
        USE_SSMAX,
    )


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
    Query [tokens, heads, 128] and gate can both have a padded token stride.
    """
    assert query.is_cuda and query.dtype == torch.bfloat16
    assert (
        query.ndim == 3
        and query.shape[-1] == 128
        and query.stride(1) == 128
        and query.stride(2) == 1
    )
    tokens, heads, _ = query.shape
    assert gate.shape == (tokens, heads) and gate.stride(-1) == 1
    assert gate.device == query.device and gate.dtype == torch.bfloat16
    use_ssmax = ssmax_log1p_pos is not None
    if use_ssmax:
        assert ssmax_s is not None and ssmax_b is not None
        assert ssmax_log1p_pos.shape == (tokens,)
        assert ssmax_s.shape == (heads,) and ssmax_s.is_contiguous()
        assert ssmax_b.shape == (heads,) and ssmax_b.is_contiguous()
    q8 = torch.empty(query.shape, device=query.device, dtype=torch.float8_e4m3fn)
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
            heads**-0.5,
            softmax_scale,
            scale_fmt is not None,
            32,
            Q_STRIDE_T=query.stride(0),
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


@triton.jit(do_not_specialize=["ROWS", "TOKENS", "NQ_BLOCKS"])
def _indexer_front_kernel(
    Q,
    G,
    Q8,
    W,
    ROWS,
    K,
    KW,
    KB,
    SLOT,
    CACHE_Q,
    CACHE_S,
    k_stride,
    eps,
    TOKENS,
    NQ_BLOCKS,
    KV_Q,
    KV_U8,
    KV_NOPE,
    KV_ROPE,
    KV_LOC,
    kv_reserved,
    kv_nope_stride,
    kv_rope_stride,
    HEADS: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    GATE_SCALE: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    TOK_STRIDE: tl.constexpr,
    Q_STRIDE_T: tl.constexpr,
    HAS_KV: tl.constexpr = False,
    KV_BLOCKS: tl.constexpr = 1,
    KV_ROW_STRIDE: tl.constexpr = 0,
    KV_PAGE_SIZE: tl.constexpr = 1,
    KV_PAGE_STRIDE: tl.constexpr = 0,
    KV_NOPE_BLOCKS: tl.constexpr = 4,
    KV_DIM_NOPE: tl.constexpr = 512,
    KV_DIM_ROPE: tl.constexpr = 0,
    KV_NOPE_PART_BYTES: tl.constexpr = 528,
    KV_UE8M0: tl.constexpr = False,
    KV_DCP_RANK: tl.constexpr = 0,
    KV_DCP_WORLD: tl.constexpr = 1,
):
    # programs: NQ_BLOCKS q blocks, then one index-K token each, then the MLA KV store
    pid = tl.program_id(0)
    if pid < NQ_BLOCKS:
        _indexer_q_quant_head_gate_block(
            Q,
            G,
            Q8,
            W,
            ROWS,
            pid,
            HEADS,
            GATE_STRIDE,
            GATE_SCALE,
            SOFTMAX_SCALE,
            ROUND_SCALE,
            BLOCK_M,
            Q_STRIDE_T,
        )
    elif pid >= NQ_BLOCKS + TOKENS:
        if HAS_KV:
            # the deferred MLA KV store: _quantize_k_cache_store_kernel's
            # (token, block) program, flattened
            j = pid - NQ_BLOCKS - TOKENS
            _quantize_k_cache_store_body(
                KV_Q,
                KV_U8,
                KV_NOPE,
                KV_ROPE,
                KV_LOC,
                kv_reserved,
                kv_nope_stride,
                kv_rope_stride,
                (j // KV_BLOCKS).to(tl.int64),
                j % KV_BLOCKS,
                KV_ROW_STRIDE,
                KV_PAGE_SIZE,
                KV_PAGE_STRIDE,
                KV_NOPE_BLOCKS,
                128,
                KV_DIM_NOPE,
                KV_DIM_ROPE,
                KV_NOPE_PART_BYTES,
                -448.0,
                448.0,
                KV_UE8M0,
                KV_DCP_RANK,
                KV_DCP_WORLD,
            )
    else:
        _index_k_norm_store_token(
            K,
            KW,
            KB,
            SLOT,
            CACHE_Q,
            CACHE_S,
            k_stride,
            eps,
            pid - NQ_BLOCKS,
            D,
            PAGE,
            TOK_STRIDE,
        )


def indexer_front(
    query: torch.Tensor,
    gate: torch.Tensor,
    softmax_scale: float,
    scale_fmt: str | None,
    key: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    eps: float,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    mla_kv_store: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``index_k_norm_store`` and ``indexer_q_quant_head_gate`` in one launch;
    same arguments, same outputs, same cache bytes. ``mla_kv_store`` (the
    arguments of ``quantize_k_cache_store``) adds that write to the launch."""
    assert query.is_cuda and query.dtype == torch.bfloat16
    assert (
        query.ndim == 3
        and query.shape[-1] == 128
        and query.stride(1) == 128
        and query.stride(2) == 1
    )
    tokens, heads, _ = query.shape
    assert gate.shape == (tokens, heads) and gate.stride(-1) == 1
    assert gate.device == query.device and gate.dtype == torch.bfloat16
    key_tokens, d = key.shape
    assert d == 128 and key.dtype == torch.bfloat16 and key.stride(-1) == 1
    assert norm_weight.dtype == torch.float32 and norm_bias.dtype == torch.float32
    q8 = torch.empty(query.shape, device=query.device, dtype=torch.float8_e4m3fn)
    weights = torch.empty((tokens, heads, 1), device=query.device, dtype=torch.float32)
    num_q_blocks = triton.cdiv(tokens * heads, 32)
    if mla_kv_store is None:
        # HAS_KV=False never reads the KV store's pointers and strides
        kv_args, kv_constexprs, kv_programs = [query] * 5 + [0, 0, 0], {}, 0
    else:
        kv_args, kv_constexprs, kv_programs = quantize_k_cache_store_plan(
            **mla_kv_store
        )
    num_programs = num_q_blocks + key_tokens + kv_programs
    if num_programs == 0:
        return q8, weights
    flat = kv_cache.reshape(-1)
    _indexer_front_kernel[(num_programs,)](
        query,
        gate,
        q8,
        weights,
        tokens * heads,
        key,
        norm_weight,
        norm_bias,
        slot_mapping,
        flat,
        flat.view(torch.uint8).view(torch.float32),
        key.stride(0),
        eps,
        key_tokens,
        num_q_blocks,
        *kv_args,
        heads,
        gate.stride(0),
        heads**-0.5,
        softmax_scale,
        scale_fmt is not None,
        32,
        D=128,
        PAGE=64,
        TOK_STRIDE=132,
        Q_STRIDE_T=query.stride(0),
        HAS_KV=kv_programs > 0,
        **kv_constexprs,
        num_stages=0 if scale_fmt is not None else 2,
    )
    return q8, weights
