"""NVFP4 and MXFP8 expert GEMMs on Hopper through the Marlin MoE kernel (weight-only
dequantization, BF16 MMA). Activations are fake-quantized to their quantized values
(NVFP4 without the per-row outer scale). For NVFP4 the Marlin global scale is 1, so
the BF16 output is the rounded raw accumulator and the outer scales are applied by
the consumer, like the native path's raw accumulator."""

import functools

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import empty_sentinel, is_arch_support_pdl, load_jit
from sglang.kernels.ops.moe.inkling2_experts_sm90 import (
    ROW_LOOP_MIN_ROWS,
    _nvfp4_values,
    _ue8m0,
)
from sglang.kernels.ops.moe.inkling2_experts_sm90 import (
    fake_quantize as _triton_fake_quantize,
)
from sglang.kernels.ops.moe.inkling2_experts_sm90 import (
    fake_quantize_mxfp8 as _triton_fake_quantize_mxfp8,
)
from sglang.kernels.ops.moe.inkling2_moe import (
    _capped_swiglu,
    _mxfp8_block,
    _rcp_rn,
)
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.quantization.gptq_marlin_repack import gptq_marlin_repack
from sglang.srt.layers.quantization.marlin_utils import (
    marlin_make_workspace,
    marlin_permute_scales,
)
from sglang.srt.layers.quantization.marlin_utils_fp4 import (
    _permute_moe_fp4_scales_for_marlin,
    _repack_moe_fp4_weight_for_marlin,
    nvfp4_marlin_process_global_scale,
    nvfp4_marlin_process_scales,
)
from sglang.srt.layers.quantization.marlin_utils_fp8 import (
    fp8_fused_exponent_bias_into_scales,
    pack_fp8_to_int32,
)
from sglang.srt.layers.quantization.utils import get_scalar_types

_, _scalar_types = get_scalar_types()
ROUTE_BLOCKS = 256
GEMV_MAX_EXPERTS = 128
# kTileK in marlin_gemv.cuh.
GEMV_TILE_K = 16
SWIGLU_BLOCK = 256
# Min expected rows per global expert where torch._grouped_mm amortizes on-the-fly
# BF16 dequantization over Marlin mma.sync (H200 Mini EP4: 1.02x-1.22x at 1024 tokens,
# 1.76x-2.22x at 8192 tokens across uniform and skewed routes).
GROUPED_MIN_ROWS_PER_EXPERT = 64
# Bounds transient BF16 dequantized weights per layer (~324 MiB w13 / 162 MiB w2 at EP4).
MAX_DEQUANT_BYTES = 512 << 20
SWIGLU_SINGLE_PASS_MAX_N = 2048
GATHER_BLOCK = 1024
GATHER_GRID_MAX = 2048
SORTED_SWIGLU_GRID_MAX = 4096
# <= 256 tokens at top_k=8 where compact decode beats Marlin on both uniform (1.54x-2.69x)
# and skewed (1.18x-2.66x) routes; 512 skewed regresses (0.82x-0.93x).
DECODE_COMPACT_MAX_IDS = 2048
DECODE_COMPACT_MAX_EXPERTS = 128
PREFILL_ROUTE_TILES = 128
# Gate SM90 MoE fast paths to measured Inkling-2-Mini shapes so larger configs
# (e.g., Inkling-2-Small hidden=4608, inter=2304) stay on upstream paths.
OPS_MAX_HIDDEN = 2304
OPS_MAX_INTER = 1152
OPS_MAX_TOP_K = 32


def repack(weight, scales):
    """(experts, n, k // 2) packed weights and (experts, n, k // 16) e4m3 scales ->
    Marlin weights, Marlin scales, and unit global scales."""
    experts, n, half_k = weight.shape
    k = half_k * 2
    perm = torch.empty(0, dtype=torch.int, device=weight.device)
    marlin_weight = _repack_moe_fp4_weight_for_marlin(
        weight, num_experts=experts, size_n=n, size_k=k, perm=perm
    )
    marlin_scales = _permute_moe_fp4_scales_for_marlin(
        scales.to(torch.bfloat16),
        num_experts=experts,
        size_n=n,
        size_k=k,
        group_size=16,
        process_scales=nvfp4_marlin_process_scales,
    )
    global_scale = nvfp4_marlin_process_global_scale(
        torch.ones(experts, dtype=torch.bfloat16, device=weight.device)
    )
    return marlin_weight, marlin_scales, global_scale


def repack_mxfp8(weight, scales):
    """(experts, n, k) e4m3 weights and (experts, n, k // 32) e8m0 scales -> Marlin
    weights and Marlin BF16 scales (no global scale)."""
    experts, n, k = weight.shape
    if int(scales.max()) >= 135:
        raise ValueError("MXFP8 scales overflow Marlin's BF16 exponent-bias fold")
    perm = torch.empty(0, dtype=torch.int, device=weight.device)
    marlin_weight = torch.stack(
        [
            gptq_marlin_repack(
                b_q_weight=pack_fp8_to_int32(
                    weight[e], size_k_first=False
                ).T.contiguous(),
                perm=perm,
                size_k=k,
                size_n=n,
                num_bits=8,
            )
            for e in range(experts)
        ]
    )
    bf16_scales = torch.exp2(scales.float() - 127).to(torch.bfloat16)
    marlin_scales = torch.stack(
        [
            fp8_fused_exponent_bias_into_scales(
                marlin_permute_scales(
                    s=bf16_scales[e].T.contiguous(), size_k=k, size_n=n, group_size=32
                )
            )
            for e in range(experts)
        ]
    )
    return marlin_weight, marlin_scales, None


@functools.cache
def _workspace(device, stream):
    return marlin_make_workspace(device, 4), torch.zeros(1, device=device)


@triton.jit
def _marlin_route(
    Counts,
    Offsets,
    Dst2Src,
    SortedIds,
    ExpertIds,
    NumPadded,
    rows,
    max_blocks,
    E: tl.constexpr,
    E_POW2: tl.constexpr,
    BSM: tl.constexpr,
    BLOCKS: tl.constexpr,
):
    experts = tl.arange(0, E_POW2)
    counts = tl.load(Counts + experts, experts < E, other=0)
    blocks = (counts + BSM - 1) // BSM
    ends = tl.cumsum(blocks, 0)
    starts = ends - blocks
    b = tl.program_id(0) * BLOCKS + tl.arange(0, BLOCKS)
    expert = tl.sum((ends[None, :] <= b[:, None]).to(tl.int32), 1)
    total = tl.sum(blocks, 0)
    valid = b < total
    in_range = b < max_blocks
    tl.store(ExpertIds + b, tl.where(valid, expert, -1), in_range)
    start = tl.sum(tl.where(experts[None, :] == expert[:, None], starts[None, :], 0), 1)
    count = tl.sum(tl.where(experts[None, :] == expert[:, None], counts[None, :], 0), 1)
    offset = tl.load(Offsets + expert, valid, other=0)
    slots = tl.arange(0, BSM)
    local = (b - start)[:, None] * BSM + slots[None, :]
    used = valid[:, None] & (local < count[:, None])
    ids = offset[:, None] + local
    if Dst2Src is not None:
        ids = tl.load(Dst2Src + ids, used, other=0)
    ids = tl.where(used, ids, rows)
    tl.store(SortedIds + b[:, None] * BSM + slots[None, :], ids, in_range[:, None])
    if tl.program_id(0) == 0:
        tl.store(NumPadded, total * BSM)


def route(counts, offsets, rows, tokens, dst2src=None, block_size=None):
    """Marlin block routing for the local experts' rows in [offsets[0], offsets[-1])
    of the expert-sorted order; with dst2src, the routed ids are source positions."""
    experts = counts.numel()
    block_size = block_size or _block_size(min(tokens, rows) / experts)
    max_blocks = triton.cdiv(rows, block_size) + experts
    sorted_ids = torch.empty(
        max_blocks * block_size, dtype=torch.int32, device=counts.device
    )
    expert_ids = torch.empty(max_blocks, dtype=torch.int32, device=counts.device)
    num_padded = torch.empty(1, dtype=torch.int32, device=counts.device)
    blocks = min(ROUTE_BLOCKS, triton.next_power_of_2(max_blocks))
    _marlin_route[(triton.cdiv(max_blocks, blocks),)](
        counts,
        offsets,
        dst2src,
        sorted_ids,
        expert_ids,
        num_padded,
        rows,
        max_blocks,
        experts,
        triton.next_power_of_2(experts),
        block_size,
        blocks,
    )
    return sorted_ids, expert_ids, num_padded, block_size


def _block_size(rows_per_expert):
    for size in (8, 16, 32, 64):
        if rows_per_expert / size < (0.5 if size == 8 else 0.9):
            return size
    return 64


def gemm(xq, marlin, out_size, routing, top_k):
    """BF16-rounded raw accumulator rows: row r of the result is xq[r // top_k] times
    the weights of the expert r is routed to (routed rows only)."""
    weight, scales, global_scale = marlin
    rows, width = xq.shape
    out = torch.empty((rows * top_k, out_size), dtype=torch.bfloat16, device=xq.device)
    if rows:
        sorted_ids, expert_ids, num_padded, size = routing
        workspace, topk_weights = _workspace(
            xq.device, torch.cuda.current_stream(xq.device).cuda_stream
        )
        moe_wna16_marlin_gemm(
            xq,
            out,
            weight,
            None,
            scales,
            global_scale,
            None,
            None,
            None,
            workspace,
            sorted_ids,
            expert_ids,
            num_padded,
            topk_weights,
            moe_block_size=size,
            top_k=top_k,
            mul_topk_weights=False,
            is_ep=False,
            b_q_type=(
                _scalar_types.float4_e2m1f
                if global_scale is not None
                else _scalar_types.float8_e4m3fn
            ),
            size_m=rows,
            size_n=out_size,
            size_k=width,
            is_k_full=True,
            use_atomic_add=False,
            use_fp32_reduce=True,
        )
    return out


@functools.cache
def _gemv_module(nvfp4, n, k, splits, warps):
    args = f"{str(nvfp4).lower()}, {n}, {k}, {splits}, {warps}"
    return load_jit(
        "marlin_moe_gemv",
        *(str(a) for a in (nvfp4, n, k, splits, warps)),
        cuda_files=["gemm/marlin_moe/marlin_moe_gemv.cuh"],
        cuda_wrappers=[("run", f"marlin_moe_gemv::run<{args}>")],
    )


def uses_gemv(marlin, tokens, num_local):
    """Whether gemv() beats gemm() for this many tokens (rows per expert <= tokens)."""
    nvfp4 = marlin[2] is not None
    return num_local <= GEMV_MAX_EXPERTS and tokens <= (8 if nvfp4 else 2)


def _gemv_config(tokens, width, nvfp4=False, num_local=None):
    if nvfp4 and tokens <= 2 and width in (1152, 2304):
        # Tuned on H200 for the 2304-wide looped 27B experts (128 or 32 local).
        if width == 1152:
            splits, warps = 1, 12
        elif num_local is not None and num_local <= 32:
            splits, warps = 2, 12
        else:
            splits, warps = (2, 4) if tokens == 1 else (1, 8)
    else:
        splits, warps = (4, 4) if tokens <= 2 or width > 2304 else (1, 8)
    # The kernel needs the K tiles to divide evenly over splits x warps.
    k_tiles = width // GEMV_TILE_K
    while k_tiles % (splits * warps):
        if splits > 1:
            splits //= 2
        else:
            warps //= 2
    return splits, warps


def gemv(xq, marlin, out_size, metadata, top_k, tokens, splits=None, warps=None):
    """gemm() for few rows per expert (8 per pass), on the same Marlin weights:
    metadata is (counts, offsets, dst2src) of the local experts' rows; tokens
    picks the K split and warps."""
    weight, scales, global_scale = marlin
    counts, offsets, dst2src = metadata
    rows, width = xq.shape
    out = torch.empty((rows * top_k, out_size), dtype=torch.bfloat16, device=xq.device)
    if splits is None:
        splits, warps = _gemv_config(
            tokens, width, global_scale is not None, counts.numel()
        )
    if out_size % 64 or width % (16 * splits * warps):
        raise ValueError(
            f"Marlin MoE GEMV needs N % 64 == 0 and K % {16 * splits * warps} == 0,"
            f" got N={out_size}, K={width}"
        )
    slots = min(counts.numel(), rows * top_k)
    if slots:
        module = _gemv_module(global_scale is not None, out_size, width, splits, warps)
        module.run(xq, weight, scales, out, counts, offsets, dst2src, slots, top_k)
    return out


@triton.jit
def _split_sum(X, offs, mask, split_stride, SPLITS: tl.constexpr, ROUND: tl.constexpr):
    """X[offs] where X holds SPLITS split-K partials split_stride apart (as
    experts_hip.expert_gemm returns them): their sum in split order, rounded to BF16
    with ROUND."""
    x = tl.load(X + offs, mask, other=0)
    if SPLITS > 1:
        for split in tl.static_range(1, SPLITS):
            x += tl.load(X + split * split_stride + offs, mask, other=0)
        if ROUND:
            x = x.to(tl.bfloat16)
    return x


@triton.jit
def _row_scale(XAmax, WAmax, WDenominator, expert, amax_row):
    denominator = 1536.0 * tl.load(WDenominator)
    return (tl.load(XAmax + amax_row) * tl.load(WAmax + expert)) * _rcp_rn(denominator)


@triton.jit
def _swiglu_fake_quantize(
    X,
    Ids,
    Gammas,
    XAmax,
    WAmax,
    WDenominator,
    Y,
    YAmax,
    start,
    num_local,
    TOP_K: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    split_stride=0,
    SPLITS: tl.constexpr = 1,
):
    row = tl.program_id(0).to(tl.int64)
    expert = tl.load(Ids + row) - start
    if (expert < 0) | (expert >= num_local):
        return
    scale = _row_scale(XAmax, WAmax, WDenominator, expert, row // TOP_K)
    gamma = tl.load(Gammas + row)
    amax = tl.zeros((), tl.float32)
    for chunk in range(tl.cdiv(N, BLOCK)):
        cols = chunk * BLOCK + tl.arange(0, BLOCK)
        y = _scaled_swiglu(
            X, row, cols, cols < N, scale, gamma, N, GATE_CAP, UP_CAP,
            split_stride, SPLITS,
        )  # fmt: skip
        amax = tl.maximum(amax, tl.max(tl.abs(y), 0))
    tl.store(YAmax + row, amax)
    for chunk in range(tl.cdiv(N, BLOCK)):
        _swiglu_quantize_chunk(
            X, Y, row, chunk, scale, gamma, amax, N, BLOCK, GATE_CAP, UP_CAP,
            split_stride, SPLITS,
        )  # fmt: skip


@triton.jit
def _swiglu_chunks(
    X,
    Ids,
    Gammas,
    XAmax,
    WAmax,
    WDenominator,
    Y,
    Partials,
    start,
    num_local,
    TOP_K: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNKS: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    split_stride=0,
    SPLITS: tl.constexpr = 1,
):
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    expert = tl.load(Ids + row) - start
    if (expert < 0) | (expert >= num_local):
        return
    scale = _row_scale(XAmax, WAmax, WDenominator, expert, row // TOP_K)
    cols = chunk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    y = _scaled_swiglu(
        X, row, cols, mask, scale, tl.load(Gammas + row), N, GATE_CAP, UP_CAP,
        split_stride, SPLITS,
    )  # fmt: skip
    tl.store(Y + row * N + cols, y.to(tl.bfloat16), mask)
    tl.store(Partials + row * CHUNKS + chunk, tl.max(tl.abs(y), 0))


@triton.jit
def _quantize_chunks(
    Ids,
    Y,
    Q,
    Partials,
    YAmax,
    start,
    num_local,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNKS: tl.constexpr,
    CHUNKS_POW2: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    expert = tl.load(Ids + row) - start
    if (expert < 0) | (expert >= num_local):
        return
    chunks = tl.arange(0, CHUNKS_POW2)
    amax = tl.max(
        tl.load(Partials + row * CHUNKS + chunks, chunks < CHUNKS, other=0), 0
    )
    if chunk == 0:
        tl.store(YAmax + row, amax)
    cols = chunk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    y = tl.load(Y + row * N + cols, mask, other=0).to(tl.float32)
    q = tl.reshape(_nvfp4_values(tl.reshape(y, (BLOCK // 16, 16)), amax), (BLOCK,))
    tl.store(Q + row * N + cols, q.to(Q.dtype.element_ty), mask)


@triton.jit
def _swiglu_quantize_chunk(
    X,
    Y,
    row,
    chunk,
    scale,
    gamma,
    amax,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    split_stride=0,
    SPLITS: tl.constexpr = 1,
):
    cols = chunk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    y = _scaled_swiglu(
        X, row, cols, mask, scale, gamma, N, GATE_CAP, UP_CAP, split_stride, SPLITS
    )
    q = tl.reshape(_nvfp4_values(tl.reshape(y, (BLOCK // 16, 16)), amax), (BLOCK,))
    tl.store(Y + row * N + cols, q.to(Y.dtype.element_ty), mask)


@triton.jit
def _scaled_swiglu(
    X,
    row,
    cols,
    mask,
    scale,
    gamma,
    N: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    split_stride=0,
    SPLITS: tl.constexpr = 1,
):
    gate = _split_sum(X, row * 2 * N + 2 * cols, mask, split_stride, SPLITS, False)
    up = _split_sum(X, row * 2 * N + 2 * cols + 1, mask, split_stride, SPLITS, False)
    gate = (gate * scale).to(tl.bfloat16).to(tl.float32)
    up = (up * scale).to(tl.bfloat16).to(tl.float32)
    y = _capped_swiglu(gate, up, gamma, GATE_CAP, UP_CAP)
    return y.to(tl.bfloat16).to(tl.float32)


def _splits(x):
    """(the first split's 2-D view, split count) of a (splits, rows, n) partials
    tensor; a 2-D tensor is one split."""
    if x.dim() == 3:
        return x[0], x.shape[0]
    return x, 1


def swiglu_fake_quantize(
    acc, ids, gammas, scales, start, num_local, top_k, caps, out_dtype=torch.bfloat16
):
    """routed_swiglu of the raw w13 accumulator rows (source order) followed by the
    NVFP4 fake quantization of the w2 input; rows not routed here are left unset.
    acc may be (splits, rows, 2 * width) FP32 split-K partials, summed here."""
    acc, splits = _splits(acc)
    rows, width = acc.shape[0], acc.shape[1] // 2
    split = dict(split_stride=acc.numel() if splits > 1 else 0, SPLITS=splits)
    y = torch.empty((rows, width), dtype=out_dtype, device=acc.device)
    amax = torch.empty(rows, dtype=torch.float32, device=acc.device)
    if not rows:
        return y, amax
    x_amax, w_amax, w_denominator = scales
    common = (start, num_local)
    # ROCm: launch-bound at decode sizes, so one row-loop kernel beats the two
    # chunked ones there too; both round through BF16 the same way (bitwise)
    if rows >= ROW_LOOP_MIN_ROWS or torch.version.hip:
        _swiglu_fake_quantize[(rows,)](
            acc,
            ids,
            gammas,
            x_amax,
            w_amax,
            w_denominator,
            y,
            amax,
            *common,
            top_k,
            width,
            SWIGLU_BLOCK,
            *caps,
            **split,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return y, amax
    chunks = triton.cdiv(width, SWIGLU_BLOCK)
    partials = torch.empty((rows, chunks), dtype=torch.float32, device=acc.device)
    grid = (rows, chunks)
    # The BF16-rounded activations, quantized from that rounding into y.
    rounded = (
        y if out_dtype == torch.bfloat16 else torch.empty_like(y, dtype=torch.bfloat16)
    )
    _swiglu_chunks[grid](
        acc,
        ids,
        gammas,
        x_amax,
        w_amax,
        w_denominator,
        rounded,
        partials,
        *common,
        top_k,
        width,
        SWIGLU_BLOCK,
        chunks,
        *caps,
        **split,
        enable_fp_fusion=False,
    )
    _quantize_chunks[grid](
        ids,
        rounded,
        y,
        partials,
        amax,
        *common,
        width,
        SWIGLU_BLOCK,
        chunks,
        triton.next_power_of_2(chunks),
        enable_fp_fusion=False,
    )
    return y, amax


@triton.jit
def _source_partial(
    X,
    Ids,
    XAmax,
    WAmax,
    WDenominator,
    Y,
    start,
    num_local,
    TOP_K: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    split_stride=0,
    SPLITS: tl.constexpr = 1,
    ROUND: tl.constexpr = False,
):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    total = tl.zeros((BLOCK,), tl.float32)
    for k in tl.static_range(TOP_K):
        row = token * TOP_K + k
        expert = tl.load(Ids + row) - start
        if (expert >= 0) & (expert < num_local):
            x = _split_sum(X, row * N + cols, mask, split_stride, SPLITS, ROUND)
            if XAmax is not None:
                scale = _row_scale(XAmax, WAmax, WDenominator, expert, row)
                x = (x * scale).to(tl.bfloat16)
            total += x.to(tl.float32)
    tl.store(Y + token * N + cols, total, mask)


def source_partial(x, ids, scales, start, num_local, top_k, out=None, round_bf16=False):
    """FP32 per-token sums, in top-k order, of the BF16-rounded (scaled, for NVFP4)
    rows routed to this rank's experts. x may be (splits, rows, n) FP32 split-K
    partials, summed here (and with round_bf16 rounded to BF16, as a BF16 reduce)."""
    x, splits = _splits(x)
    tokens = x.shape[0] // top_k
    if out is None:
        out = torch.empty((tokens, x.shape[1]), dtype=torch.float32, device=x.device)
    if out.numel():
        _source_partial[(tokens, triton.cdiv(out.shape[1], 1024))](
            x,
            ids,
            *scales,
            out,
            start,
            num_local,
            top_k,
            out.shape[1],
            1024,
            split_stride=x.numel() if splits > 1 else 0,
            SPLITS=splits,
            ROUND=round_bf16 and splits > 1,
            enable_fp_fusion=False,
        )
    return out


@triton.jit
def _swiglu_fake_quantize_mxfp8(
    X,
    Ids,
    Gammas,
    Y,
    start,
    num_local,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    split_stride=0,
    SPLITS: tl.constexpr = 1,
):
    row = tl.program_id(0).to(tl.int64)
    expert = tl.load(Ids + row) - start
    if (expert < 0) | (expert >= num_local):
        return
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    # Split-K partials sum to what the BF16 reduce would have stored.
    gate = _split_sum(X, row * 2 * N + 2 * cols, mask, split_stride, SPLITS, True)
    up = _split_sum(X, row * 2 * N + 2 * cols + 1, mask, split_stride, SPLITS, True)
    gate, up = gate.to(tl.float32), up.to(tl.float32)
    y = _capped_swiglu(gate, up, tl.load(Gammas + row), GATE_CAP, UP_CAP)
    y = y.to(tl.bfloat16).to(tl.float32)
    values, exponent = _mxfp8_block(tl.reshape(y, (BLOCK // 32, 32)))
    q = values.to(tl.float32) * _ue8m0(exponent)[:, None]
    tl.store(Y + row * N + cols, tl.reshape(q, (BLOCK,)).to(tl.bfloat16), mask)


def swiglu_fake_quantize_mxfp8(acc, ids, gammas, start, num_local, caps):
    """routed_swiglu of the BF16 w13 output rows (source order) followed by the MXFP8
    fake quantization of the w2 input; rows not routed here are left unset. acc may
    be (splits, rows, 2 * width) FP32 split-K partials, summed and rounded here."""
    acc, splits = _splits(acc)
    rows, width = acc.shape[0], acc.shape[1] // 2
    y = torch.empty((rows, width), dtype=torch.bfloat16, device=acc.device)
    if rows:
        _swiglu_fake_quantize_mxfp8[(rows, triton.cdiv(width, SWIGLU_BLOCK))](
            acc,
            ids,
            gammas,
            y,
            start,
            num_local,
            width,
            SWIGLU_BLOCK,
            *caps,
            split_stride=acc.numel() if splits > 1 else 0,
            SPLITS=splits,
            enable_fp_fusion=False,
        )
    return y


@functools.cache
def _is_sm90_device(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) == (9, 0)


def uses_grouped_gemm(
    marlin_w13,
    marlin_w2,
    tokens: int,
    num_local: int,
    top_k: int,
    num_global: int,
    hidden: int,
    w13_n: int,
    w2_n: int,
) -> bool:
    """Whether large-M Hopper prefill should dequantize Marlin experts on the
    fly into BF16 and run native WGMMA grouped GEMM (torch._grouped_mm).
    Fully CUDA-graph-capture safe (zero D2H synchronization)."""
    if (
        not hasattr(torch, "_grouped_mm")
        or tokens <= 0
        or num_local <= 0
        or tokens * top_k < num_global * GROUPED_MIN_ROWS_PER_EXPERT
    ):
        return False
    weight = marlin_w13[0]
    if not weight.is_cuda or not _is_sm90_device(weight.device.index):
        return False
    if w13_n <= 0 or w13_n % 64 != 0 or w2_n <= 0 or w2_n % 64 != 0:
        return False
    inter = w13_n // 2
    if hidden > OPS_MAX_HIDDEN or inter > OPS_MAX_INTER or w2_n > OPS_MAX_HIDDEN:
        return False
    k_align_w13 = 16 if marlin_w13[2] is not None else 32
    k_align_w2 = 16 if marlin_w2[2] is not None else 32
    if hidden % k_align_w13 != 0 or inter % k_align_w2 != 0:
        return False
    max_weight_bytes = num_local * max(w13_n * hidden, w2_n * inter) * 2
    return max_weight_bytes <= MAX_DEQUANT_BYTES


@functools.cache
def _dequant_module(nvfp4: bool, use_pdl: bool):
    args = f"{str(nvfp4).lower()}, {str(use_pdl).lower()}"
    return load_jit(
        "marlin_moe_dequant",
        str(nvfp4),
        str(use_pdl),
        cuda_files=["gemm/marlin_moe/marlin_moe_dequant.cuh"],
        cuda_wrappers=[("run", f"marlin_moe_dequant::run<{args}>")],
    )


def dequant(marlin, out_size: int, width: int) -> torch.Tensor:
    """Dequantize Marlin-packed NVFP4 or MXFP8 expert weights into contiguous
    (num_experts, out_size, width) BF16."""
    weight, scales, global_scale = marlin
    num_experts = weight.shape[0]
    out = torch.empty(
        (num_experts, out_size, width), dtype=torch.bfloat16, device=weight.device
    )
    if num_experts:
        nvfp4 = global_scale is not None
        use_pdl = is_arch_support_pdl()
        _dequant_module(nvfp4, use_pdl).run(weight, scales, out, out_size, width)
    return out


@triton.jit
def _gather_local_rows(
    X,
    Dst2Src,
    Offsets,
    Out,
    LocalSrc2Dst,
    num_local,
    TOP_K: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    base = tl.load(Offsets)
    local_rows = tl.load(Offsets + num_local) - base
    for r in range(tl.program_id(0), local_rows, tl.num_programs(0)):
        r64 = r.to(tl.int64)
        src = tl.load(Dst2Src + (base + r).to(tl.int64)).to(tl.int64)
        tl.store(LocalSrc2Dst + src, r)
        token = src // TOP_K
        for col_start in tl.static_range(0, K, BLOCK):
            cols = col_start + tl.arange(0, BLOCK)
            mask = cols < K
            v = tl.load(X + token * K + cols, mask, other=0)
            tl.store(Out + r64 * K + cols, v, mask)


def gather_local_rows(
    xq: torch.Tensor, dst2src: torch.Tensor, offsets: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather this rank's expert-sorted input rows into Out[:local_rows] and
    record LocalSrc2Dst[src] = local_row in one pass (zero D2H sync)."""
    n = dst2src.numel()
    width = xq.shape[1]
    num_local = offsets.numel() - 1
    out = torch.empty((n, width), dtype=xq.dtype, device=xq.device)
    local_src2dst = torch.empty((n,), dtype=torch.int32, device=xq.device)
    if n and num_local > 0:
        pdl = is_arch_support_pdl()
        _gather_local_rows[(min(n, GATHER_GRID_MAX),)](
            xq,
            dst2src,
            offsets,
            out,
            local_src2dst,
            num_local,
            top_k,
            width,
            GATHER_BLOCK,
            USE_PDL=pdl,
            num_warps=8,
            **({"launch_pdl": True} if pdl else {}),
        )
    return out, local_src2dst


@triton.jit
def _swiglu_fake_quantize_sorted_1pass(
    X,
    Ids,
    Dst2Src,
    Gammas,
    Offsets,
    XAmax,
    WAmax,
    WDenominator,
    Y,
    YAmax,
    start,
    num_local,
    TOP_K: tl.constexpr,
    N: tl.constexpr,
    N_POW2: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    base = tl.load(Offsets)
    local_rows = tl.load(Offsets + num_local) - base
    cols = tl.arange(0, N_POW2)
    mask = cols < N
    pair_idx = tl.arange(0, 2)[None, :]
    col_offs = 2 * cols[:, None] + pair_idx
    pair_mask = mask[:, None] & (pair_idx < 2)
    for r in range(tl.program_id(0), local_rows, tl.num_programs(0)):
        r64 = r.to(tl.int64)
        src = tl.load(Dst2Src + (base + r).to(tl.int64)).to(tl.int64)
        expert = tl.load(Ids + src) - start
        scale = _row_scale(XAmax, WAmax, WDenominator, expert, src // TOP_K)
        gamma = tl.load(Gammas + src)
        gu = tl.load(X + r64 * (2 * N) + col_offs, pair_mask, other=0)
        gate, up = tl.split(gu.to(tl.float32))
        gate = (gate * scale).to(tl.bfloat16).to(tl.float32)
        up = (up * scale).to(tl.bfloat16).to(tl.float32)
        y = _capped_swiglu(gate, up, gamma, GATE_CAP, UP_CAP)
        y = y.to(tl.bfloat16).to(tl.float32)
        y = tl.where(mask, y, 0.0)
        amax = tl.max(tl.abs(y), 0)
        tl.store(YAmax + r64, amax)
        q = tl.reshape(
            _nvfp4_values(tl.reshape(y, (N_POW2 // 16, 16)), amax), (N_POW2,)
        )
        tl.store(Y + r64 * N + cols, q.to(Y.dtype.element_ty), mask)


@triton.jit
def _swiglu_fake_quantize_sorted_2pass(
    X,
    Ids,
    Dst2Src,
    Gammas,
    Offsets,
    XAmax,
    WAmax,
    WDenominator,
    Y,
    YAmax,
    start,
    num_local,
    TOP_K: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    base = tl.load(Offsets)
    local_rows = tl.load(Offsets + num_local) - base
    pair_idx = tl.arange(0, 2)[None, :]
    for r in range(tl.program_id(0), local_rows, tl.num_programs(0)):
        r64 = r.to(tl.int64)
        src = tl.load(Dst2Src + (base + r).to(tl.int64)).to(tl.int64)
        expert = tl.load(Ids + src) - start
        scale = _row_scale(XAmax, WAmax, WDenominator, expert, src // TOP_K)
        gamma = tl.load(Gammas + src)
        amax = tl.zeros((), tl.float32)
        for chunk in range(tl.cdiv(N, BLOCK)):
            cols = chunk * BLOCK + tl.arange(0, BLOCK)
            mask = cols < N
            gu = tl.load(
                X + r64 * (2 * N) + 2 * cols[:, None] + pair_idx,
                mask[:, None] & (pair_idx < 2),
                other=0,
            )
            gate, up = tl.split(gu.to(tl.float32))
            gate = (gate * scale).to(tl.bfloat16).to(tl.float32)
            up = (up * scale).to(tl.bfloat16).to(tl.float32)
            y = _capped_swiglu(gate, up, gamma, GATE_CAP, UP_CAP)
            y = tl.where(mask, y.to(tl.bfloat16).to(tl.float32), 0.0)
            amax = tl.maximum(amax, tl.max(tl.abs(y), 0))
        tl.store(YAmax + r64, amax)
        for chunk in range(tl.cdiv(N, BLOCK)):
            cols = chunk * BLOCK + tl.arange(0, BLOCK)
            mask = cols < N
            gu = tl.load(
                X + r64 * (2 * N) + 2 * cols[:, None] + pair_idx,
                mask[:, None] & (pair_idx < 2),
                other=0,
            )
            gate, up = tl.split(gu.to(tl.float32))
            gate = (gate * scale).to(tl.bfloat16).to(tl.float32)
            up = (up * scale).to(tl.bfloat16).to(tl.float32)
            y = _capped_swiglu(gate, up, gamma, GATE_CAP, UP_CAP)
            y = y.to(tl.bfloat16).to(tl.float32)
            q = tl.reshape(
                _nvfp4_values(tl.reshape(y, (BLOCK // 16, 16)), amax), (BLOCK,)
            )
            tl.store(Y + r64 * N + cols, q.to(Y.dtype.element_ty), mask)


def swiglu_fake_quantize_sorted(
    acc,
    ids,
    dst2src,
    gammas,
    offsets,
    scales,
    start,
    num_local,
    top_k,
    caps,
    out_dtype=torch.bfloat16,
):
    """Single-pass register-resident SwiGLU + NVFP4 fake-quantization over
    this rank's compact expert-sorted rows acc[:local_rows] (zero D2H sync)."""
    rows, width = acc.shape[0], acc.shape[1] // 2
    y = torch.empty((rows, width), dtype=out_dtype, device=acc.device)
    amax = torch.empty(rows, dtype=torch.float32, device=acc.device)
    if not rows or num_local <= 0:
        return y, amax
    x_amax, w_amax, w_denominator = scales
    pdl = is_arch_support_pdl()
    launch = {"launch_pdl": True} if pdl else {}
    grid = (min(rows, SORTED_SWIGLU_GRID_MAX),)
    if width <= SWIGLU_SINGLE_PASS_MAX_N:
        n_pow2 = max(16, triton.next_power_of_2(width))
        _swiglu_fake_quantize_sorted_1pass[grid](
            acc,
            ids,
            dst2src,
            gammas,
            offsets,
            x_amax,
            w_amax,
            w_denominator,
            y,
            amax,
            start,
            num_local,
            top_k,
            width,
            n_pow2,
            *caps,
            USE_PDL=pdl,
            num_warps=8 if n_pow2 >= 1024 else 4,
            enable_fp_fusion=False,
            **launch,
        )
    else:
        _swiglu_fake_quantize_sorted_2pass[grid](
            acc,
            ids,
            dst2src,
            gammas,
            offsets,
            x_amax,
            w_amax,
            w_denominator,
            y,
            amax,
            start,
            num_local,
            top_k,
            width,
            SWIGLU_BLOCK,
            *caps,
            USE_PDL=pdl,
            num_warps=4,
            enable_fp_fusion=False,
            **launch,
        )
    return y, amax


@triton.jit
def _swiglu_fake_quantize_sorted_mxfp8(
    X,
    Dst2Src,
    Gammas,
    Offsets,
    Y,
    num_local,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    base = tl.load(Offsets)
    local_rows = tl.load(Offsets + num_local) - base
    pair_idx = tl.arange(0, 2)[None, :]
    for r in range(tl.program_id(0), local_rows, tl.num_programs(0)):
        r64 = r.to(tl.int64)
        src = tl.load(Dst2Src + (base + r).to(tl.int64)).to(tl.int64)
        gamma = tl.load(Gammas + src)
        for col_start in tl.static_range(0, N, BLOCK):
            cols = col_start + tl.arange(0, BLOCK)
            mask = cols < N
            gu = tl.load(
                X + r64 * (2 * N) + 2 * cols[:, None] + pair_idx,
                mask[:, None] & (pair_idx < 2),
                other=0,
            )
            gate, up = tl.split(gu.to(tl.float32))
            y = _capped_swiglu(gate, up, gamma, GATE_CAP, UP_CAP)
            y = y.to(tl.bfloat16).to(tl.float32)
            values, exponent = _mxfp8_block(tl.reshape(y, (BLOCK // 32, 32)))
            q = values.to(tl.float32) * _ue8m0(exponent)[:, None]
            tl.store(Y + r64 * N + cols, tl.reshape(q, (BLOCK,)).to(tl.bfloat16), mask)


def swiglu_fake_quantize_sorted_mxfp8(
    acc, dst2src, gammas, offsets, num_local, caps
) -> torch.Tensor:
    """SwiGLU + MXFP8 fake-quantization over this rank's compact expert-sorted
    rows acc[:local_rows] (zero D2H sync)."""
    rows, width = acc.shape[0], acc.shape[1] // 2
    y = torch.empty((rows, width), dtype=torch.bfloat16, device=acc.device)
    if rows and num_local > 0:
        pdl = is_arch_support_pdl()
        _swiglu_fake_quantize_sorted_mxfp8[(min(rows, SORTED_SWIGLU_GRID_MAX),)](
            acc,
            dst2src,
            gammas,
            offsets,
            y,
            num_local,
            width,
            SWIGLU_BLOCK,
            *caps,
            USE_PDL=pdl,
            num_warps=4,
            enable_fp_fusion=False,
            **({"launch_pdl": True} if pdl else {}),
        )
    return y


@triton.jit
def _sorted_partial(
    X,
    Ids,
    LocalSrc2Dst,
    XAmax,
    WAmax,
    WDenominator,
    Y,
    start,
    num_local,
    TOP_K: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    total = tl.zeros((BLOCK,), tl.float32)
    for k in tl.static_range(TOP_K):
        row = token * TOP_K + k
        expert = tl.load(Ids + row) - start
        if (expert >= 0) & (expert < num_local):
            local_row = tl.load(LocalSrc2Dst + row).to(tl.int64)
            x = tl.load(X + local_row * N + cols, mask, other=0)
            if XAmax is not None:
                scale = _row_scale(XAmax, WAmax, WDenominator, expert, local_row)
                x = (x * scale).to(tl.bfloat16)
            total += x.to(tl.float32)
    tl.store(Y + token * N + cols, total, mask)


@functools.cache
def _decode_module(
    nvfp4: bool, input_sorted: bool, n: int, k: int, warps: int, use_pdl: bool
):
    args = (
        f"{str(nvfp4).lower()}, {str(input_sorted).lower()}, "
        f"{n}, {k}, {warps}, {str(use_pdl).lower()}"
    )
    return load_jit(
        "marlin_moe_decode_sm90",
        *(str(a) for a in (nvfp4, input_sorted, n, k, warps, use_pdl)),
        cuda_files=["gemm/marlin_moe/marlin_moe_decode_sm90.cuh"],
        cuda_wrappers=[("run", f"marlin_moe_decode_sm90::run<{args}>")],
    )


@functools.cache
def _ops_module(use_pdl: bool):
    pdl = str(use_pdl).lower()
    return load_jit(
        "marlin_moe_ops_sm90",
        str(use_pdl),
        cuda_files=["gemm/marlin_moe/marlin_moe_ops_sm90.cuh"],
        cuda_wrappers=[
            ("decode_route", f"marlin_moe_ops_sm90::decode_route<{pdl}>"),
            (
                "prefill_route_gather",
                f"marlin_moe_ops_sm90::prefill_route_gather<{pdl}>",
            ),
            (
                "fake_quantize_nvfp4",
                f"marlin_moe_ops_sm90::fake_quantize_nvfp4<{pdl}>",
            ),
            (
                "fake_quantize_mxfp8",
                f"marlin_moe_ops_sm90::fake_quantize_mxfp8<{pdl}>",
            ),
            (
                "swiglu_fake_quantize_compact_nvfp4",
                f"marlin_moe_ops_sm90::swiglu_fake_quantize_compact_nvfp4<{pdl}>",
            ),
            (
                "swiglu_fake_quantize_compact_mxfp8",
                f"marlin_moe_ops_sm90::swiglu_fake_quantize_compact_mxfp8<{pdl}>",
            ),
            (
                "sorted_partial_nvfp4_bf16",
                f"marlin_moe_ops_sm90::sorted_partial<true, true, {pdl}>",
            ),
            (
                "sorted_partial_nvfp4_f32",
                f"marlin_moe_ops_sm90::sorted_partial<true, false, {pdl}>",
            ),
            (
                "sorted_partial_mxfp8_bf16",
                f"marlin_moe_ops_sm90::sorted_partial<false, true, {pdl}>",
            ),
            (
                "sorted_partial_mxfp8_f32",
                f"marlin_moe_ops_sm90::sorted_partial<false, false, {pdl}>",
            ),
        ],
    )


def _decode_warps(nvfp4: bool, k: int) -> int:
    if k <= 0 or k % 16 != 0 or (not nvfp4 and k % 32 != 0):
        return 0
    k_tiles = k // 16
    for warps in (8, 6, 4, 2, 1):
        if k_tiles % warps == 0 and (k_tiles // warps) % 2 == 0:
            return warps
    if nvfp4:
        for warps in (8, 6, 4, 2, 1):
            if k_tiles % warps == 0:
                return warps
    return 0


def uses_decode_compact(
    marlin_w13,
    marlin_w2,
    tokens: int,
    num_local: int,
    top_k: int,
    hidden: int,
    w13_n: int,
    w2_n: int,
) -> bool:
    """Whether decode/low-M Hopper MoE should run the compact SM90 Marlin
    pipeline (1-CTA local counting sort + 16-row m_block scheduler, direct
    Marlin->MMA persistent GEMM, single-pass SwiGLU+quant, CUDA top-k partial).
    Fully CUDA-graph-capture safe (zero D2H synchronization)."""
    n = tokens * top_k
    if (
        tokens <= 0
        or n > DECODE_COMPACT_MAX_IDS
        or num_local <= 0
        or num_local > DECODE_COMPACT_MAX_EXPERTS
        or top_k <= 0
        or top_k > OPS_MAX_TOP_K
    ):
        return False
    if uses_gemv(marlin_w13, tokens, num_local):
        return False
    weight = marlin_w13[0]
    if not weight.is_cuda or not _is_sm90_device(weight.device.index):
        return False
    if w13_n <= 0 or w13_n % 64 != 0 or w2_n <= 0 or w2_n % 64 != 0:
        return False
    inter = w13_n // 2
    if hidden > OPS_MAX_HIDDEN or inter > OPS_MAX_INTER or w2_n > OPS_MAX_HIDDEN:
        return False
    nvfp4_w13 = marlin_w13[2] is not None
    nvfp4_w2 = marlin_w2[2] is not None
    if nvfp4_w13 != nvfp4_w2:
        return False
    return _decode_warps(nvfp4_w13, hidden) > 0 and _decode_warps(nvfp4_w2, inter) > 0


def can_use_prefill_route_sm90(
    num_local: int, width: int, device: torch.device
) -> bool:
    """Whether Hopper large-M prefill can use the CUDA counting-sort + gather."""
    return (
        device.type == "cuda"
        and _is_sm90_device(device.index)
        and 0 < num_local <= DECODE_COMPACT_MAX_EXPERTS
        and 0 < width <= OPS_MAX_HIDDEN
        and width % 8 == 0
    )


def fake_quantize_sm90(x: torch.Tensor, nvfp4: bool):
    """Single-pass Hopper SM90 CUDA activation fake-quantization (NVFP4 or
    MXFP8) with PDL; falls back to Triton experts_sm90 when ineligible."""
    rows, width = x.shape
    k_align = 16 if nvfp4 else 32
    use_cuda = (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and _is_sm90_device(x.device.index)
        and 0 < width <= OPS_MAX_HIDDEN
        and width % k_align == 0
    )
    if not use_cuda:
        return _triton_fake_quantize(x) if nvfp4 else _triton_fake_quantize_mxfp8(x)
    y = torch.empty((rows, width), dtype=torch.bfloat16, device=x.device)
    if nvfp4:
        amax = torch.empty(rows, dtype=torch.float32, device=x.device)
        if rows:
            _ops_module(is_arch_support_pdl()).fake_quantize_nvfp4(x, y, amax)
        return y, amax
    if rows:
        _ops_module(is_arch_support_pdl()).fake_quantize_mxfp8(x, y)
    return y


def decode_route(ids: torch.Tensor, weights: torch.Tensor, start: int, num_local: int):
    """Single-CTA Hopper local counting sort and 16-row m_block scheduler.
    Zero D2H synchronization; safe under CUDA graph capture and replay."""
    flat = ids.contiguous().flatten()
    if flat.dtype != torch.int32:
        flat = flat.to(torch.int32)
    gammas = weights.contiguous().flatten()
    if gammas.dtype != torch.float32:
        gammas = gammas.float()
    n = flat.numel()
    device = flat.device
    max_m_blocks = n if n <= num_local else num_local + (n - num_local) // 16
    local_offsets = torch.empty(num_local + 1, dtype=torch.int32, device=device)
    local_dst2src = torch.empty(n, dtype=torch.int32, device=device)
    local_src2dst = torch.empty(n, dtype=torch.int32, device=device)
    local_expert = torch.empty(n, dtype=torch.int32, device=device)
    local_gamma = torch.empty(n, dtype=torch.float32, device=device)
    m_block_expert = torch.empty(max_m_blocks, dtype=torch.int32, device=device)
    m_block_row0 = torch.empty(max_m_blocks, dtype=torch.int32, device=device)
    m_block_rows = torch.empty(max_m_blocks, dtype=torch.int32, device=device)
    num_m_blocks = torch.empty(1, dtype=torch.int32, device=device)
    if n and num_local > 0:
        _ops_module(is_arch_support_pdl()).decode_route(
            flat,
            gammas,
            local_offsets,
            local_dst2src,
            local_src2dst,
            local_expert,
            local_gamma,
            m_block_expert,
            m_block_row0,
            m_block_rows,
            num_m_blocks,
            start,
            num_local,
        )
    return (
        local_offsets,
        local_dst2src,
        local_src2dst,
        local_expert,
        local_gamma,
        m_block_expert,
        m_block_row0,
        m_block_rows,
        num_m_blocks,
        max_m_blocks,
    )


def decode_gemm(
    x: torch.Tensor,
    marlin,
    out_size: int,
    meta,
    *,
    input_sorted: bool,
    top_k: int,
    n_rows: int,
) -> torch.Tensor:
    """Compact Hopper SM90 Marlin decode GEMM emitting active sorted rows
    into out[:local_rows]. Zero D2H synchronization."""
    weight, scales, global_scale = marlin
    (
        _local_offsets,
        local_dst2src,
        _local_src2dst,
        _local_expert,
        _local_gamma,
        m_block_expert,
        m_block_row0,
        m_block_rows,
        num_m_blocks,
        max_m_blocks,
    ) = meta
    width = x.shape[1]
    nvfp4 = global_scale is not None
    warps = _decode_warps(nvfp4, width)
    if out_size % 64 != 0 or warps == 0:
        raise ValueError(
            f"Marlin decode SM90 needs N % 64 == 0 and valid K, got N={out_size}, K={width}"
        )
    out = torch.empty((n_rows, out_size), dtype=torch.bfloat16, device=x.device)
    if max_m_blocks > 0 and n_rows > 0:
        use_pdl = is_arch_support_pdl()
        mod = _decode_module(nvfp4, input_sorted, out_size, width, warps, use_pdl)
        mod.run(
            x,
            weight,
            scales,
            out,
            m_block_expert,
            m_block_row0,
            m_block_rows,
            num_m_blocks,
            local_dst2src,
            max_m_blocks,
            top_k,
        )
    return out


def prefill_route_gather(
    ids: torch.Tensor,
    weights: torch.Tensor,
    xq: torch.Tensor,
    start: int,
    num_local: int,
    top_k: int,
):
    """Three-stage Hopper local counting sort + 128-bit coalesced gather
    for large-M grouped GEMMs. Zero D2H synchronization."""
    flat = ids.contiguous().flatten()
    if flat.dtype != torch.int32:
        flat = flat.to(torch.int32)
    gammas = weights.contiguous().flatten()
    if gammas.dtype != torch.float32:
        gammas = gammas.float()
    n = flat.numel()
    width = xq.shape[1]
    device = flat.device
    local_offsets = torch.empty(num_local + 1, dtype=torch.int32, device=device)
    local_offs = torch.empty(num_local, dtype=torch.int32, device=device)
    local_dst2src = torch.empty(n, dtype=torch.int32, device=device)
    local_src2dst = torch.empty(n, dtype=torch.int32, device=device)
    local_expert = torch.empty(n, dtype=torch.int32, device=device)
    local_gamma = torch.empty(n, dtype=torch.float32, device=device)
    x_sorted = torch.empty((n, width), dtype=xq.dtype, device=device)
    if n and num_local > 0:
        tile_sz = (n + PREFILL_ROUTE_TILES - 1) // PREFILL_ROUTE_TILES
        num_tiles = (n + tile_sz - 1) // tile_sz
        tile_counts = torch.empty(
            num_tiles * num_local, dtype=torch.int32, device=device
        )
        tile_offsets = torch.empty(
            num_tiles * num_local, dtype=torch.int32, device=device
        )
        _ops_module(is_arch_support_pdl()).prefill_route_gather(
            flat,
            gammas,
            xq,
            tile_counts,
            tile_offsets,
            local_offsets,
            local_offs,
            local_dst2src,
            local_src2dst,
            local_expert,
            local_gamma,
            x_sorted,
            start,
            num_local,
            top_k,
        )
        del tile_counts, tile_offsets
    return (
        local_offs,
        local_offsets,
        local_dst2src,
        local_src2dst,
        local_expert,
        local_gamma,
        x_sorted,
    )


def swiglu_fake_quantize_compact(
    acc: torch.Tensor,
    local_dst2src: torch.Tensor,
    local_expert: torch.Tensor,
    local_gamma: torch.Tensor,
    local_offsets: torch.Tensor,
    scales,
    num_local: int,
    top_k: int,
    caps,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass Hopper CUDA SwiGLU + NVFP4 fake-quantize over compact
    sorted local rows acc[:local_rows] (zero D2H sync)."""
    rows, width = acc.shape[0], acc.shape[1] // 2
    y = torch.empty((rows, width), dtype=torch.bfloat16, device=acc.device)
    amax = torch.empty(rows, dtype=torch.float32, device=acc.device)
    if rows and num_local > 0:
        x_amax, w_amax, w_denominator = scales
        _ops_module(is_arch_support_pdl()).swiglu_fake_quantize_compact_nvfp4(
            acc,
            local_dst2src,
            local_expert,
            local_gamma,
            local_offsets,
            x_amax,
            w_amax,
            w_denominator,
            y,
            amax,
            num_local,
            top_k,
            float(caps[0]),
            float(caps[1]),
        )
    return y, amax


def swiglu_fake_quantize_compact_mxfp8(
    acc: torch.Tensor,
    local_gamma: torch.Tensor,
    local_offsets: torch.Tensor,
    num_local: int,
    caps,
) -> torch.Tensor:
    """Single-pass Hopper CUDA SwiGLU + MXFP8 fake-quantize over compact
    sorted local rows acc[:local_rows] (zero D2H sync)."""
    rows, width = acc.shape[0], acc.shape[1] // 2
    y = torch.empty((rows, width), dtype=torch.bfloat16, device=acc.device)
    if rows and num_local > 0:
        _ops_module(is_arch_support_pdl()).swiglu_fake_quantize_compact_mxfp8(
            acc,
            local_gamma,
            local_offsets,
            y,
            num_local,
            float(caps[0]),
            float(caps[1]),
        )
    return y


def sorted_partial(
    x, ids, local_src2dst, scales, start, num_local, top_k, out=None
) -> torch.Tensor:
    """FP32 per-token sums, in exact top-k order, of this rank's compact
    expert-sorted output rows x[local_src2dst[row]]."""
    tokens = ids.numel() // top_k
    width = x.shape[1]
    if out is None:
        out = torch.empty((tokens, width), dtype=torch.float32, device=x.device)
    if not out.numel():
        return out
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and out.is_contiguous()
        and out.data_ptr() % 16 == 0
        and out.dtype in (torch.bfloat16, torch.float32)
        and _is_sm90_device(x.device.index)
        and 0 < width <= OPS_MAX_HIDDEN
        and width % 8 == 0
        and 0 < top_k <= OPS_MAX_TOP_K
    ):
        ids_i32 = ids.contiguous().flatten()
        if ids_i32.dtype != torch.int32:
            ids_i32 = ids_i32.to(torch.int32)
        src2dst_i32 = local_src2dst.contiguous().flatten()
        if src2dst_i32.dtype != torch.int32:
            src2dst_i32 = src2dst_i32.to(torch.int32)
        nvfp4 = scales[0] is not None
        out_bf16 = out.dtype == torch.bfloat16
        mod = _ops_module(is_arch_support_pdl())
        if nvfp4:
            y_amax, w2_amax, w2_denom = scales
            fn = (
                mod.sorted_partial_nvfp4_bf16
                if out_bf16
                else mod.sorted_partial_nvfp4_f32
            )
            fn(
                x,
                ids_i32,
                src2dst_i32,
                y_amax,
                w2_amax,
                w2_denom,
                out,
                start,
                num_local,
                top_k,
            )
        else:
            empty_f32 = empty_sentinel(x.device, torch.float32)
            fn = (
                mod.sorted_partial_mxfp8_bf16
                if out_bf16
                else mod.sorted_partial_mxfp8_f32
            )
            fn(
                x,
                ids_i32,
                src2dst_i32,
                empty_f32,
                empty_f32,
                empty_f32,
                out,
                start,
                num_local,
                top_k,
            )
        return out
    pdl = is_arch_support_pdl()
    _sorted_partial[(tokens, triton.cdiv(width, 1024))](
        x,
        ids,
        local_src2dst,
        *scales,
        out,
        start,
        num_local,
        top_k,
        width,
        1024,
        USE_PDL=pdl,
        enable_fp_fusion=False,
        **({"launch_pdl": True} if pdl else {}),
    )
    return out
