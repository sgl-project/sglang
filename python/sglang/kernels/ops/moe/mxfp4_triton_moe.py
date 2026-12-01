"""MXFP4 MoE experts in Triton for SM80, batch invariant.

Weights stay as stored in the checkpoint: e2m1 bytes and ue8m0 scales per 32
values, decoded exactly in the kernel (``fp4_bytes``). Activations follow the
DeepSeek-V4 reference: before each GEMM they are quantized to e4m3 with a ue8m0
scale per 32 values and dequantized (``_fake_quant``, exact), and the GEMMs
round to BF16.

Each token's sum over its experts is accumulated with atomics in fixed point
(int64 at 2**30). Integer addition is associative, so the result doesn't depend
on the order the programs finish in, nor on which experts the other tokens
chose. Every tile row is its own dot product, in an order fixed by the shape,
so a token's output doesn't depend on the batch either, except across the
GEMV path for one or two tokens, which ``batch_invariant`` turns off.

Launch 1: gate/up GEMM + clamped SwiGLU * route weight + activation quant of
the down input. Launch 2: down GEMM + fixed-point sum over each token's experts.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp4_bytes import (
    fp4_bf16,
    fp4_bytes,
    fp4_codes,
    fp4_scales_fit,
    load_fp4_block,
)

FIXED_ONE = 2.0**30
# Up to this many tokens one program per (slot, rows, K split), no sorting.
GEMV_TOKENS = 2


@triton.jit
def _fake_quant(x, ROWS: tl.constexpr, COLS: tl.constexpr):
    """e4m3 quant + dequant per 32 values with a ue8m0 scale, as BF16 (exact).

    amax floors at 1e-4, the scale is the power of two at or above amax / 448,
    and rounding is to nearest even. Integer ops only (no FP8 types on SM80).
    """
    v = x.to(tl.float32)
    grouped = tl.reshape(tl.abs(v), (ROWS, COLS // 32, 32))
    amax = tl.maximum(tl.max(grouped, axis=2), 1e-4)
    ratio = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exponent = (ratio >> 23) + ((ratio & 0x7FFFFF) != 0).to(tl.int32)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    inverse = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    a = tl.reshape(tl.minimum(grouped * inverse[:, :, None], 448.0), (ROWS, COLS))
    # Normal range: round the float32 mantissa to 3 bits, ties to even.
    bits = a.to(tl.int32, bitcast=True)
    normal = ((bits + 0x7FFFF + ((bits >> 20) & 1)) >> 20) << 20
    # Subnormal range: multiples of 2**-9, ties to even.
    units = a * 512.0
    whole = units.to(tl.int32)
    rest = units - whole.to(tl.float32)
    whole += ((rest > 0.5) | ((rest == 0.5) & ((whole & 1) == 1))).to(tl.int32)
    subnormal = whole.to(tl.float32) * (1.0 / 512.0)
    q = tl.where(a < 1.0 / 64.0, subnormal, normal.to(tl.float32, bitcast=True))
    q = tl.reshape(
        tl.reshape(q, (ROWS, COLS // 32, 32)) * scale[:, :, None], (ROWS, COLS)
    )
    # The input's sign bit, so that -0.0 stays -0.0 as in torch's e4m3 cast.
    sign = (v.to(tl.int32, bitcast=True) >> 31) << 31
    q = (q.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)
    return q.to(tl.bfloat16)


@triton.jit
def swiglu(gate, up, route, limit):
    """The reference's clamped SwiGLU on BF16-rounded GEMM outputs, in float32."""
    g = tl.minimum(gate.to(tl.bfloat16).to(tl.float32), limit)
    u = tl.maximum(tl.minimum(up.to(tl.bfloat16).to(tl.float32), limit), -limit)
    return (g * tl.sigmoid(g) * u * route).to(tl.bfloat16)


@triton.jit
def _quant_kernel(
    x_ptr, y_ptr, x_stride, rows, cols, BM: tl.constexpr, BK: tl.constexpr
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    k = tl.program_id(1) * BK + tl.arange(0, BK)
    mask = (m < rows)[:, None] & (k < cols)[None, :]
    x = tl.load(x_ptr + m[:, None] * x_stride + k[None, :], mask=mask, other=0.0)
    tl.store(y_ptr + m[:, None] * cols + k[None, :], _fake_quant(x, BM, BK), mask=mask)


def _quantize_activation(x: torch.Tensor) -> torch.Tensor:
    rows, cols = x.shape
    y = x.new_empty(rows, cols, dtype=torch.bfloat16)
    # Each 32-value group is quantized on its own, so the tile can't change bits.
    bm, bk = (4, 128) if rows <= 64 or cols % 256 else (16, 256)
    _quant_kernel[(triton.cdiv(rows, bm), cols // bk)](
        x, y, x.stride(0), rows, cols, BM=bm, BK=bk, num_warps=4
    )
    return y


@triton.jit
def _gate_up_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    route_ptr,
    sorted_ptr,
    expert_ptr,
    padded_ptr,
    out_ptr,
    x_stride,
    slots,
    topk,
    inter,
    hidden,
    limit,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PACKED: tl.constexpr,
    SWAP: tl.constexpr,
):
    """SWAP computes the transposed product, weights as the MMA's first operand:
    same bits. With PACKED the next tile's scale codes load a tile ahead."""
    block = tl.program_id(0)
    if block * BM >= tl.load(padded_ptr):
        return
    expert = tl.load(expert_ptr + block)
    if expert < 0:
        return
    e = expert.to(tl.int64)
    base = e * (2 * inter) * (hidden // 2)
    scale_base = e * (2 * inter) * (hidden // 32)

    slot = tl.load(sorted_ptr + block * BM + tl.arange(0, BM))
    slot_ok = (slot >= 0) & (slot < slots)
    slot = tl.where(slot_ok, slot, 0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    n_ok = n < inter
    if SWAP:
        gate = tl.zeros((BN, BM), tl.float32)
        up = tl.zeros((BN, BM), tl.float32)
    else:
        gate = tl.zeros((BM, BN), tl.float32)
        up = tl.zeros((BM, BN), tl.float32)
    tiles = hidden // BK
    if PACKED:
        cg = fp4_codes(s_ptr, scale_base, n, n_ok, 0, hidden, BN, BK)
        cu = fp4_codes(s_ptr, scale_base, n + inter, n_ok, 0, hidden, BN, BK)
    for tile in range(0, tiles):
        k = tile * BK + tl.arange(0, BK)
        a = tl.load(
            x_ptr + (slot // topk)[:, None] * x_stride + k[None, :],
            mask=slot_ok[:, None],
            other=0.0,
        )
        if PACKED:
            ahead = tl.minimum(tile + 1, tiles - 1) * BK
            ng = fp4_codes(s_ptr, scale_base, n, n_ok, ahead, hidden, BN, BK)
            nu = fp4_codes(s_ptr, scale_base, n + inter, n_ok, ahead, hidden, BN, BK)
            wg = fp4_bf16(
                fp4_bytes(w_ptr, base, n, n_ok, tile * BK, hidden, BN, BK), cg, BN, BK
            )
            wu = fp4_bf16(
                fp4_bytes(w_ptr, base, n + inter, n_ok, tile * BK, hidden, BN, BK),
                cu,
                BN,
                BK,
            )
            cg = ng
            cu = nu
        else:
            wg = load_fp4_block(
                w_ptr, s_ptr, base, scale_base, n, n_ok, tile * BK, hidden, BN, BK
            ).to(tl.bfloat16)
            wu = load_fp4_block(
                w_ptr,
                s_ptr,
                base,
                scale_base,
                n + inter,
                n_ok,
                tile * BK,
                hidden,
                BN,
                BK,
            ).to(tl.bfloat16)
        if SWAP:
            gate += tl.dot(wg, tl.trans(a))
            up += tl.dot(wu, tl.trans(a))
        else:
            gate += tl.dot(a, tl.trans(wg))
            up += tl.dot(a, tl.trans(wu))
    if SWAP:
        gate = tl.trans(gate)
        up = tl.trans(up)

    route = tl.load(route_ptr + slot, mask=slot_ok, other=0.0).to(tl.float32)
    y = swiglu(gate, up, route[:, None], limit)
    tl.store(
        out_ptr + slot[:, None] * inter + n[None, :],
        _fake_quant(y, BM, BN),
        mask=slot_ok[:, None] & n_ok[None, :],
    )


@triton.jit
def _down_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    sorted_ptr,
    expert_ptr,
    padded_ptr,
    out_ptr,
    slots,
    topk,
    inter,
    hidden,
    fixed_one,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PACKED: tl.constexpr,
    SWAP: tl.constexpr,
):
    block = tl.program_id(0)
    if block * BM >= tl.load(padded_ptr):
        return
    expert = tl.load(expert_ptr + block)
    if expert < 0:
        return
    e = expert.to(tl.int64)
    base = e * hidden * (inter // 2)
    scale_base = e * hidden * (inter // 32)

    slot = tl.load(sorted_ptr + block * BM + tl.arange(0, BM))
    slot_ok = (slot >= 0) & (slot < slots)
    slot = tl.where(slot_ok, slot, 0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    n_ok = n < hidden
    if SWAP:
        acc = tl.zeros((BN, BM), tl.float32)
    else:
        acc = tl.zeros((BM, BN), tl.float32)
    tiles = inter // BK
    if PACKED:
        c = fp4_codes(s_ptr, scale_base, n, n_ok, 0, inter, BN, BK)
    for tile in range(0, tiles):
        k = tile * BK + tl.arange(0, BK)
        a = tl.load(
            x_ptr + slot[:, None] * inter + k[None, :], mask=slot_ok[:, None], other=0.0
        )
        if PACKED:
            ahead = tl.minimum(tile + 1, tiles - 1) * BK
            nc = fp4_codes(s_ptr, scale_base, n, n_ok, ahead, inter, BN, BK)
            w = fp4_bf16(
                fp4_bytes(w_ptr, base, n, n_ok, tile * BK, inter, BN, BK), c, BN, BK
            )
            c = nc
        else:
            w = load_fp4_block(
                w_ptr, s_ptr, base, scale_base, n, n_ok, tile * BK, inter, BN, BK
            ).to(tl.bfloat16)
        if SWAP:
            acc += tl.dot(w, tl.trans(a))
        else:
            acc += tl.dot(a, tl.trans(w))
    if SWAP:
        acc = tl.trans(acc)
    tl.atomic_add(
        out_ptr + (slot // topk)[:, None] * hidden + n[None, :],
        (acc.to(tl.bfloat16).to(tl.float32) * fixed_one).to(tl.int64),
        mask=slot_ok[:, None] & n_ok[None, :],
        sem="relaxed",
    )


@triton.jit
def _gate_up_gemv(
    x_ptr,
    w_ptr,
    s_ptr,
    ids_ptr,
    out_ptr,
    x_stride,
    slots,
    topk,
    inter,
    hidden,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT: tl.constexpr,
):
    slot = tl.program_id(0)
    expert = tl.load(ids_ptr + slot).to(tl.int64)
    if expert < 0:
        return
    base = expert * (2 * inter) * (hidden // 2)
    scale_base = expert * (2 * inter) * (hidden // 32)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    n_ok = n < 2 * inter
    acc = tl.zeros((BN,), tl.float32)
    for tile in range(tl.program_id(2), hidden // BK, SPLIT):
        k = tile * BK + tl.arange(0, BK)
        a = _fake_quant(tl.load(x_ptr + (slot // topk) * x_stride + k[None, :]), 1, BK)
        w = load_fp4_block(
            w_ptr, s_ptr, base, scale_base, n, n_ok, tile * BK, hidden, BN, BK
        )
        acc += tl.sum(w * a.to(tl.float32), axis=1)
    tl.store(
        out_ptr + (tl.program_id(2) * slots + slot) * (2 * inter) + n, acc, mask=n_ok
    )


@triton.jit
def _act_down_gemv(
    mid_ptr,
    route_ptr,
    w_ptr,
    s_ptr,
    ids_ptr,
    out_ptr,
    slots,
    topk,
    inter,
    hidden,
    limit,
    fixed_one,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT: tl.constexpr,
):
    slot = tl.program_id(0)
    expert = tl.load(ids_ptr + slot).to(tl.int64)
    if expert < 0:
        return
    base = expert * hidden * (inter // 2)
    scale_base = expert * hidden * (inter // 32)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    n_ok = n < hidden
    route = tl.load(route_ptr + slot).to(tl.float32)
    mid = mid_ptr + slot * (2 * inter)
    acc = tl.zeros((BN,), tl.float32)
    for tile in range(0, inter // BK):
        k = (tile * BK + tl.arange(0, BK))[None, :]
        g = tl.zeros((1, BK), tl.float32)
        u = tl.zeros((1, BK), tl.float32)
        for part in range(0, SPLIT):  # fixed order
            g += tl.load(mid + part * slots * (2 * inter) + k)
            u += tl.load(mid + part * slots * (2 * inter) + inter + k)
        a = _fake_quant(swiglu(g, u, route, limit), 1, BK)
        w = load_fp4_block(
            w_ptr, s_ptr, base, scale_base, n, n_ok, tile * BK, inter, BN, BK
        )
        acc += tl.sum(w * a.to(tl.float32), axis=1)
    tl.atomic_add(
        out_ptr + (slot // topk) * hidden + n,
        (acc.to(tl.bfloat16).to(tl.float32) * fixed_one).to(tl.int64),
        mask=n_ok,
        sem="relaxed",
    )


@triton.jit
def _from_fixed_kernel(fixed_ptr, out_ptr, size, inverse, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = i < size
    value = tl.load(fixed_ptr + i, mask=ok, other=0).to(tl.float32) * inverse
    tl.store(out_ptr + i, value.to(out_ptr.dtype.element_ty), mask=ok)


def _from_fixed(fixed: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    out = torch.empty(fixed.shape, dtype=dtype, device=fixed.device)
    size = fixed.numel()
    _from_fixed_kernel[(triton.cdiv(size, 512),)](
        fixed, out, size, 1.0 / FIXED_ONE, BLOCK=512, num_warps=4
    )
    return out


def mxfp4_triton_moe(
    x: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
    swiglu_limit: float = float("inf"),
    packed: bool | None = None,
    batch_invariant: bool = False,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """MoE over ``x`` [T, hidden] BF16, before the TP reduce.

    w13 [E, 2 * inter, hidden // 2] and w2 [E, hidden, inter // 2] are packed
    e2m1 bytes (gate rows, then up rows), s13 and s2 their ue8m0 codes per 32
    values. Experts with an id outside [0, num_experts) are skipped.

    packed: use the packed BF16 decoder (same bits, every scale code <= 128);
        None checks the scales here, which syncs.
    batch_invariant: no GEMV path for 1-2 tokens, whose sums run in another
        order, so that every batch size gives a token the same bits.
    """
    tokens, hidden = x.shape
    if tokens == 0:
        return torch.zeros(0, hidden, dtype=out_dtype, device=x.device)
    inter = w13.shape[1] // 2
    assert inter % 32 == 0 and hidden % 128 == 0, (inter, hidden)
    if x.stride(1) != 1:
        x = x.contiguous()
    out = torch.zeros(tokens, hidden, dtype=torch.int64, device=x.device)
    topk = topk_ids.shape[1]
    slots = tokens * topk
    bn = 64 if inter % 64 == 0 else 32
    w13, s13, w2, s2 = [t.view(torch.uint8) for t in (w13, s13, w2, s2)]
    route = topk_weights.contiguous().view(-1)

    if tokens <= GEMV_TOKENS and not batch_invariant:
        ids = topk_ids.contiguous().view(-1)
        split = 8
        # Slots of skipped experts are never read, so this needs no zeroing.
        middle = torch.empty(
            split, slots, 2 * inter, dtype=torch.float32, device=x.device
        )
        _gate_up_gemv[(slots, triton.cdiv(2 * inter, 32), split)](
            x, w13, s13, ids, middle, x.stride(0), slots, topk, inter, hidden,
            BN=32, BK=128, SPLIT=split, num_warps=4,
        )  # fmt: skip
        _act_down_gemv[(slots, triton.cdiv(hidden, 32))](
            middle, route, w2, s2, ids, out, slots, topk, inter, hidden,
            float(swiglu_limit), FIXED_ONE, BN=32, BK=bn, SPLIT=split, num_warps=4,
        )  # fmt: skip
        return _from_fixed(out, out_dtype)

    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
        moe_align_block_size,
    )

    if packed is None:
        packed = fp4_scales_fit(s13) and fp4_scales_fit(s2)
    # BM = 64 overflows SM80's shared memory in these kernels.
    bm = 16 if slots < 8 * num_experts else 32
    sorted_ids, block_experts, padded = moe_align_block_size(topk_ids, bm, num_experts)
    x = _quantize_activation(x)
    blocks = triton.cdiv(sorted_ids.shape[0], bm)
    # Tiles from sweeps on A100. BK, BN and SWAP don't change the bits, the K
    # order within a tile does (the down GEMM's BK stays at bn).
    if packed:
        gate_bk, gate_stages, gate_swap = (64 if bm == 32 else 128), 2, True
        down_bn, down_stages, down_swap = 128, 2, bm == 16
    else:
        gate_bk, gate_stages, gate_swap = 128, 3, False
        down_bn, down_stages, down_swap = 64, 3, False
    middle = torch.empty(slots, inter, dtype=torch.bfloat16, device=x.device)
    _gate_up_kernel[(blocks, inter // bn)](
        x, w13, s13, route, sorted_ids, block_experts, padded, middle,
        x.stride(0), slots, topk, inter, hidden, float(swiglu_limit),
        BM=bm, BN=bn, BK=gate_bk, PACKED=packed, SWAP=gate_swap,
        num_warps=4, num_stages=gate_stages,
    )  # fmt: skip
    _down_kernel[(blocks, triton.cdiv(hidden, down_bn))](
        middle, w2, s2, sorted_ids, block_experts, padded, out,
        slots, topk, inter, hidden, FIXED_ONE,
        BM=bm, BN=down_bn, BK=bn, PACKED=packed, SWAP=down_swap,
        num_warps=4, num_stages=down_stages,
    )  # fmt: skip
    return _from_fixed(out, out_dtype)
