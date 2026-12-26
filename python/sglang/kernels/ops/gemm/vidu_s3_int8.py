# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (transformer/triton_ops/int8.py).
"""Groupwise W8A8 linear projection with exact integer dots and FP32 accumulation.

On SM103 the INT8 weights can also be held in BF16 (``prepare_int8_weights``).
Activations are then quantized straight to BF16 and each K group runs on BF16
Tensor Cores without converting tiles in the kernel. The dot of one group is an
integer of magnitude at most ``group_size * 127 * 127``. For groups of up to
1024 lanes that stays below 2**24, so the FP32 dot equals the INT32 dot exactly.
The per-group scaling is unchanged, so both paths produce the same bits.

On SM12x the weight scales are stored group-major (``prepare_int8_weights``)
and activations are quantized with group-major scales, so each K group reads
two contiguous scale vectors instead of one strided element per row and column.
"""

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

# 1024 * 127 * 127 < 2**24: every partial sum of one group is an exact FP32 integer.
MAX_EXACT_BF16_GROUP = 1024


def exact_bf16_supported(device: torch.device) -> bool:
    """SM103 runs the exact BF16 form faster than its INT8 tensor cores."""
    device = torch.device(device)
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (
        10,
        3,
    )


def scales_by_group_supported(device: torch.device) -> bool:
    """SM12x reads group-major scales in grouped_matmul_by_group."""
    device = torch.device(device)
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 12


@triton.jit
def maximum_with_nan(left, right):
    return tl.maximum(left, right, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def quantize_groups(
    X,
    QUANTIZED,
    SCALES,
    M,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SCALES_BY_GROUP: tl.constexpr = False,
    SCALE_ROW_STRIDE=None,
    SCALE_GROUP_STRIDE=None,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    group = tl.program_id(1).to(tl.int64)
    lanes = tl.arange(0, BLOCK_K)
    columns = group * GROUP_SIZE + lanes
    valid = (rows[:, None] < M) & (lanes[None, :] < GROUP_SIZE)
    offsets = rows[:, None] * K + columns[None, :]
    values = tl.load(X + offsets, valid, other=0).to(tl.float32)
    amax = tl.reduce(tl.abs(values), axis=1, combine_fn=maximum_with_nan)
    scale = tl.maximum(amax, 1.0e-6, propagate_nan=tl.PropagateNan.ALL) * (1.0 / 127.0)
    quantized = libdevice.nearbyint(tl.div_rn(values, scale[:, None]))
    quantized = tl.minimum(tl.maximum(quantized, -127.0), 127.0).to(tl.int8)
    # BF16 holds every INT8 value exactly; the cast is a no-op for INT8 storage.
    tl.store(QUANTIZED + offsets, quantized.to(QUANTIZED.dtype.element_ty), valid)
    if SCALE_ROW_STRIDE is not None:
        tl.store(
            SCALES + rows * SCALE_ROW_STRIDE + group * SCALE_GROUP_STRIDE,
            scale,
            rows < M,
        )
    elif SCALES_BY_GROUP:
        tl.store(SCALES + group * M + rows, scale, rows < M)
    else:
        tl.store(SCALES + rows * GROUPS + group, scale, rows < M)


@triton.jit
def grouped_matmul(
    QUANTIZED,
    ACT_SCALES,
    WEIGHT,
    WEIGHT_SCALES,
    OUTPUT,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    W_SCALE_N: tl.constexpr,
    W_SCALE_G: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EXACT_BF16_DOT: tl.constexpr = False,
    USE_TMA: tl.constexpr = False,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    lanes = tl.arange(0, BLOCK_K)
    accumulator = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
    for group in range(GROUPS):
        k = group * GROUP_SIZE + lanes
        # Overlap scale latency with the tile loads and dot.
        act_scale = tl.load(ACT_SCALES + rows * GROUPS + group, rows < M, other=0)
        weight_scale = tl.load(
            WEIGHT_SCALES + columns * W_SCALE_N + group * W_SCALE_G,
            columns < N,
            other=0,
        )
        if USE_TMA:
            a = QUANTIZED.load([tl.program_id(0) * BLOCK_M, group * GROUP_SIZE])
            b = tl.trans(WEIGHT.load([tl.program_id(1) * BLOCK_N, group * GROUP_SIZE]))
        else:
            a = tl.load(
                QUANTIZED + rows[:, None] * K + k[None, :],
                (rows[:, None] < M) & (lanes[None, :] < GROUP_SIZE),
                other=0,
            )
            b = tl.load(
                WEIGHT + columns[None, :] * K + k[:, None],
                (columns[None, :] < N) & (lanes[:, None] < GROUP_SIZE),
                other=0,
            )
        if EXACT_BF16_DOT:
            # BF16 represents every INT8 exactly. Every integer partial sum has
            # magnitude <= 128 * 128**2 (2**21), so it fits exactly in FP32.
            tl.static_assert(GROUP_SIZE == 64 or GROUP_SIZE == 128)
            dot = tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            dot = tl.dot(a, b, out_dtype=tl.int32)
        # Each K group has its own scale. Match addcmul(dot, a_scale * w_scale)
        # in the original group order, rather than scaling one full-K dot.
        scale = act_scale[:, None] * weight_scale[None, :]
        accumulator = tl.fma(dot.to(tl.float32), scale, accumulator)
    tl.store(
        OUTPUT + rows[:, None] * N + columns[None, :],
        accumulator,
        (rows[:, None] < M) & (columns[None, :] < N),
    )


@triton.jit
def grouped_matmul_bf16(
    a_desc,
    ACT_SCALES,
    w_desc,
    WEIGHT_SCALES,
    OUTPUT,
    M,
    N: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGES: tl.constexpr,
):
    """grouped_matmul with BF16-held integers, TMA loads and warp specialization."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for group in tl.range(0, GROUPS, num_stages=STAGES, warp_specialize=True):
        a = a_desc.load([pid_m * BLOCK_M, group * GROUP_SIZE])
        b = w_desc.load([pid_n * BLOCK_N, group * GROUP_SIZE])
        # An exact integer: see MAX_EXACT_BF16_GROUP.
        dot = tl.dot(a, b.T, out_dtype=tl.float32)
        act_scale = tl.load(ACT_SCALES + rows * GROUPS + group, rows < M, other=0)
        weight_scale = tl.load(
            WEIGHT_SCALES + columns * GROUPS + group, columns < N, other=0
        )
        scale = act_scale[:, None] * weight_scale[None, :]
        accumulator = tl.fma(dot, scale, accumulator)
    tl.store(
        OUTPUT + rows[:, None].to(tl.int64) * N + columns[None, :],
        accumulator,
        (rows[:, None] < M) & (columns[None, :] < N),
    )


@triton.jit
def grouped_matmul_by_group(
    a_desc,
    ACT_SCALES,
    w_desc,
    WEIGHT_SCALES,
    OUTPUT,
    M,
    N: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    W_SCALE_N: tl.constexpr,
    W_SCALE_G: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_M: tl.constexpr,
    STAGES: tl.constexpr,
):
    """grouped_matmul with TMA loads and group-major activation scales.

    Tiles run in GROUP_M-row bands so neighbouring programs share weight tiles
    in L2. The integer dots and the per-group FMA order are unchanged.
    """
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    band = GROUP_M * tl.cdiv(N, BLOCK_N)
    first_m = pid // band * GROUP_M
    band_m = min(num_m - first_m, GROUP_M)
    pid_m = first_m + pid % band % band_m
    pid_n = pid % band // band_m
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for group in tl.range(0, GROUPS, num_stages=STAGES):
        a = a_desc.load([pid_m * BLOCK_M, group * GROUP_SIZE])
        b = w_desc.load([pid_n * BLOCK_N, group * GROUP_SIZE])
        dot = tl.dot(a, b.T, out_dtype=tl.int32)
        act_scale = tl.load(ACT_SCALES + group * M + rows, rows < M, other=0)
        weight_scale = tl.load(
            WEIGHT_SCALES + columns * W_SCALE_N + group * W_SCALE_G,
            columns < N,
            other=0,
        )
        scale = act_scale[:, None] * weight_scale[None, :]
        accumulator = tl.fma(dot.to(tl.float32), scale, accumulator)
    tl.store(
        OUTPUT + rows[:, None].to(tl.int64) * N + columns[None, :],
        accumulator,
        (rows[:, None] < M) & (columns[None, :] < N),
    )


@triton.jit
def swiglu_fc1_quantize(
    a_desc,
    ACT_SCALES,
    w_desc,
    WEIGHT_SCALES,
    QUANTIZED,
    SCALES,
    M,
    FFN: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    W_SCALE_N: tl.constexpr,
    W_SCALE_G: tl.constexpr,
    BLOCK_M: tl.constexpr,
    GROUP_M: tl.constexpr,
    STAGES: tl.constexpr,
):
    """FC1, SwiGLU and the FC2 activation quantization in one pass.

    The FC1 weight rows alternate 64 gate rows and their 64 up rows
    (``interleave_gate_up``), so one 128-row tile yields one FC2 quantization
    group. Each value is rounded as in the unfused chain: FC1 output to BF16,
    silu(gate) * up in FP32 to BF16, then quantize_groups.
    """
    OUT_GROUP: tl.constexpr = 64
    BLOCK_N: tl.constexpr = 2 * OUT_GROUP
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    band = GROUP_M * (FFN // OUT_GROUP)
    first_m = pid // band * GROUP_M
    band_m = min(num_m - first_m, GROUP_M)
    pid_m = first_m + pid % band % band_m
    pid_n = pid % band // band_m
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    weight_rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for group in tl.range(0, GROUPS, num_stages=STAGES):
        # Overlap scale latency with TMA loads and dot.
        act_scale = tl.load(ACT_SCALES + group * M + rows, rows < M, other=0)
        weight_scale = tl.load(
            WEIGHT_SCALES + weight_rows * W_SCALE_N + group * W_SCALE_G
        )
        a = a_desc.load([pid_m * BLOCK_M, group * GROUP_SIZE])
        b = w_desc.load([pid_n * BLOCK_N, group * GROUP_SIZE])
        dot = tl.dot(a, b.T, out_dtype=tl.int32)
        scale = act_scale[:, None] * weight_scale[None, :]
        accumulator = tl.fma(dot.to(tl.float32), scale, accumulator)
    gate, up = tl.split(
        tl.permute(tl.reshape(accumulator, (BLOCK_M, 2, OUT_GROUP)), (0, 2, 1))
    )
    gate = gate.to(tl.bfloat16).to(tl.float32)
    up = up.to(tl.bfloat16).to(tl.float32)
    # F.silu in FP32 is x / (1 + expf(-x)) with IEEE division.
    silu = tl.div_rn(gate, 1.0 + libdevice.exp(-gate))
    values = (silu * up).to(tl.bfloat16).to(tl.float32)
    amax = tl.reduce(tl.abs(values), axis=1, combine_fn=maximum_with_nan)
    scale = tl.maximum(amax, 1.0e-6, propagate_nan=tl.PropagateNan.ALL) * (1.0 / 127.0)
    # One rcp_rn per row plus FMA refinement matches div_rn over every BF16 pair.
    inv_scale = libdevice.rcp_rn(scale)[:, None]
    q = values * inv_scale
    q = tl.where(
        inv_scale > 0.0, tl.fma(tl.fma(-q, scale[:, None], values), inv_scale, q), q
    )
    quantized = libdevice.nearbyint(q)
    quantized = tl.minimum(tl.maximum(quantized, -127.0), 127.0).to(tl.int8)
    columns = pid_n * OUT_GROUP + tl.arange(0, OUT_GROUP)
    tl.store(
        QUANTIZED + rows[:, None].to(tl.int64) * FFN + columns[None, :],
        quantized,
        rows[:, None] < M,
    )
    tl.store(SCALES + pid_n * M + rows, scale, rows < M)


def quantize_rows(
    flat: Tensor,
    group_size: int,
    dtype: torch.dtype = torch.int8,
    scales_by_group: bool = False,
) -> tuple[Tensor, Tensor]:
    """Quantize [M, K] to INT8 values per group, stored as ``dtype`` (INT8 or BF16).

    The scales are [M, K / group_size]; ``scales_by_group`` stores them group-major.
    """
    m, k = flat.shape
    groups = k // group_size
    quantized = torch.empty((m, k), device=flat.device, dtype=dtype)
    if scales_by_group:
        scales = torch.empty((groups, m), device=flat.device, dtype=torch.float32).T
    else:
        scales = torch.empty((m, groups), device=flat.device, dtype=torch.float32)
    if m:
        block_k = max(32, triton.next_power_of_2(group_size))
        quantize_groups[(triton.cdiv(m, 16), groups)](
            flat,
            quantized,
            scales,
            m,
            k,
            groups,
            group_size,
            16,
            block_k,
            SCALES_BY_GROUP=scales_by_group,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return quantized, scales


def weight_layout(
    weight: Tensor, weight_scale: Tensor, width: int, device: torch.device
) -> tuple[int, int]:
    if weight.ndim != 2 or weight_scale.ndim != 2:
        raise ValueError("INT8 weights and scales must be two-dimensional")
    n, k = weight.shape
    groups = weight_scale.shape[1]
    if min(n, k, groups) < 1 or weight_scale.shape[0] != n or k % groups or width != k:
        raise ValueError(
            "INT8 weight/scale shapes must match the input and divide K into whole groups"
        )
    weight_dtype = torch.bfloat16 if weight.dtype == torch.bfloat16 else torch.int8
    if weight_dtype == torch.bfloat16 and k // groups > MAX_EXACT_BF16_GROUP:
        raise ValueError("BF16-held INT8 weights need groups of at most 1024 lanes")
    for tensor, dtype in ((weight, weight_dtype), (weight_scale, torch.float32)):
        if (
            tensor.device != device
            or tensor.dtype != dtype
            or not (
                tensor.is_contiguous() or tensor is weight_scale and by_group(tensor)
            )
        ):
            raise ValueError(
                "INT8 weights/scales must have their declared dtype, be contiguous "
                "(scales may be group-major) and share x's device"
            )
    return n, groups


def by_group(scales: Tensor) -> bool:
    """Whether [rows, groups] scales are stored group-major (``scales.T`` contiguous)."""
    return scales.shape[1] > 1 and scales.T.is_contiguous()


def int8_matmul(quantized, scales, weight, weight_scale, output):
    m, k = quantized.shape
    n, groups = weight_scale.shape
    group_size = k // groups
    block_k = max(32, triton.next_power_of_2(group_size))
    w_scale_n, w_scale_g = weight_scale.stride()
    block_m, block_n, warps = 16, 64, 4
    stages = 2
    exact_bf16_dot = False
    use_tma = False
    if min(m, n) >= 128 and block_k <= 128:
        block_m, block_n, warps = (128, 128, 8) if m * n >= (1 << 24) else (64, 128, 4)
        if m >= 512 and group_size in (64, 128):
            sm = torch.cuda.get_device_capability(quantized.device)
            large_projection = n >= 1024 and k >= 1024
            if sm == (10, 3):
                # SM103 uses BF16 Tensor Cores for exact, bounded INT8 groups.
                block_m, block_n, warps = 64, 64, 4
                if large_projection:
                    exact_bf16_dot = True
                    block_n, stages = 128, 3
            elif sm == (9, 0):
                # H200: wider output tiles and a deeper pipeline keep the
                # per-group INT32 dots and in-order FP32 accumulation unchanged.
                block_m, block_n, warps = (
                    (128, 128, 8) if group_size == 64 and k > 8192 else (64, 256, 8)
                )
                stages = 3
            # TMA feeds both SM100's native INT8 MMA and SM103's BF16 MMA.
            # Each K stride is a multiple of its 64- or 128-byte group.
            if (
                large_projection
                and sm in ((10, 0), (10, 3))
                and not torch.compiler.is_compiling()
                and max(m, n, k) < (1 << 31)
                and quantized.data_ptr() % 16 == 0
                and weight.data_ptr() % 16 == 0
            ):
                from triton.tools.tensor_descriptor import TensorDescriptor

                use_tma = True
                block_m, block_n, warps = 64, 128, 4
                stages = 4 if group_size == 128 else 3
                quantized = TensorDescriptor.from_tensor(
                    quantized, [block_m, group_size]
                )
                weight = TensorDescriptor.from_tensor(weight, [block_n, group_size])
    elif block_k <= 128 and groups > 1 and w_scale_n == 1 and w_scale_g > 1:
        # Pipeline group-major fallback loads without calling by_group() (.T view);
        # keep row-major and single-group [N, 1] (which may have stride (1, N)) at 2.
        stages = 3
    grouped_matmul[(triton.cdiv(m, block_m), triton.cdiv(n, block_n))](
        quantized,
        scales,
        weight,
        weight_scale,
        output,
        m,
        n,
        k,
        groups,
        group_size,
        w_scale_n,
        w_scale_g,
        block_m,
        block_n,
        block_k,
        EXACT_BF16_DOT=exact_bf16_dot,
        USE_TMA=use_tma,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=False,
    )


def bf16_integer_matmul(quantized, scales, weight, weight_scale, output):
    """int8_matmul for INT8 values held in BF16 activations and weights."""
    from triton.tools.tensor_descriptor import TensorDescriptor

    # grouped_matmul_bf16 assumes row-major scales, unlike the strided INT8 kernels.
    weight_scale = weight_scale.contiguous()
    m, k = quantized.shape
    n, groups = weight_scale.shape
    group_size = k // groups
    block_m, block_n = 128, 128
    a_desc = TensorDescriptor.from_tensor(quantized, [block_m, group_size])
    w_desc = TensorDescriptor.from_tensor(weight, [block_n, group_size])
    grouped_matmul_bf16[(triton.cdiv(m, block_m), triton.cdiv(n, block_n))](
        a_desc,
        scales,
        w_desc,
        weight_scale,
        output,
        m,
        n,
        groups,
        group_size,
        block_m,
        block_n,
        3,
        num_warps=8,
        enable_fp_fusion=False,
    )


def by_group_matmul(quantized, scales, weight, weight_scale, output):
    """int8_matmul for group-major activation scales, on SM12x."""
    from triton.tools.tensor_descriptor import TensorDescriptor

    m, k = quantized.shape
    n, groups = weight_scale.shape
    group_size = k // groups
    if m < 128:
        # Deeper pipelining hides per-group latency on small-M projections (e.g. audio).
        block_m = min(64, max(16, triton.next_power_of_2(m)))
        block_n, warps, group_m, stages = 64, 4, 4, 4
    elif group_size == 128:
        block_m, block_n, warps, group_m, stages = 128, 128, 8, 16, 3
    else:
        block_m, block_n, warps, group_m, stages = 128, 64, 4, 4, 3
    a_desc = TensorDescriptor.from_tensor(quantized, [block_m, group_size])
    w_desc = TensorDescriptor.from_tensor(weight, [block_n, group_size])
    grouped_matmul_by_group[(triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)](
        a_desc,
        scales,
        w_desc,
        weight_scale,
        output,
        m,
        n,
        groups,
        group_size,
        weight_scale.stride(0),
        weight_scale.stride(1),
        block_m,
        block_n,
        group_m,
        stages,
        num_warps=warps,
        enable_fp_fusion=False,
    )


def use_by_group(flat: Tensor, weight: Tensor, group_size: int) -> bool:
    return (
        weight.dtype == torch.int8
        and scales_by_group_supported(flat.device)
        and weight.shape[0] >= 128
        and group_size in (64, 128)
        and flat.shape[1] % 16 == 0
        and weight.data_ptr() % 16 == 0
        and not torch.compiler.is_compiling()
    )


def interleave_gate_up(packed: Tensor, block: int = 64) -> Tensor:
    """Reorder [gate; up] rows as alternating blocks: gate[0:64], up[0:64], gate[64:128], ..."""
    width = packed.shape[0] // 2
    return packed.unflatten(0, (2, width // block, block)).transpose(0, 1).flatten(0, 2)


def int8_swiglu_quantize(
    x: Tensor, weight: Tensor, weight_scale: Tensor
) -> tuple[Tensor, Tensor]:
    """FC1 + SwiGLU, quantized for FC2: INT8 [M, F] and group-major [M, F / 64] scales.

    ``weight`` and ``weight_scale`` hold FC1 rows in ``interleave_gate_up`` order.
    Equals quantize_rows(swiglu(int8_linear(x, fc1)), 64) bit for bit.
    """
    from triton.tools.tensor_descriptor import TensorDescriptor

    k = x.shape[-1]
    flat = x.reshape(-1, k).contiguous()
    m = flat.shape[0]
    ffn, groups = weight.shape[0] // 2, weight_scale.shape[1]
    group_size = k // groups
    quantized = torch.empty((m, ffn), device=x.device, dtype=torch.int8)
    scales = torch.empty((ffn // 64, m), device=x.device, dtype=torch.float32).T
    with torch.cuda.device(x.device):
        act, act_scales = quantize_rows(flat, group_size, scales_by_group=True)
        block_m, warps = (32, 4) if m <= 64 else (128, 8)
        a_desc = TensorDescriptor.from_tensor(act, [block_m, group_size])
        w_desc = TensorDescriptor.from_tensor(weight, [128, group_size])
        swiglu_fc1_quantize[(triton.cdiv(m, block_m) * (ffn // 64),)](
            a_desc,
            act_scales,
            w_desc,
            weight_scale,
            quantized,
            scales,
            m,
            ffn,
            groups,
            group_size,
            weight_scale.stride(0),
            weight_scale.stride(1),
            block_m,
            8,
            3,
            num_warps=warps,
            enable_fp_fusion=False,
        )
    return quantized, scales


def int8_linear_quantized(
    quantized: Tensor,
    scales: Tensor,
    weight: Tensor,
    weight_scale: Tensor,
    dtype: torch.dtype,
) -> Tensor:
    """int8_linear on activations already quantized by int8_swiglu_quantize."""
    m = quantized.shape[0]
    output = torch.empty((m, weight.shape[0]), device=quantized.device, dtype=dtype)
    with torch.cuda.device(quantized.device):
        by_group_matmul(quantized, scales, weight, weight_scale, output)
    return output


_SM90_MODULE = None


def _sm90_module():
    """JIT-build the SM90 WGMMA kernel once; None if it cannot be built here."""
    global _SM90_MODULE
    if _SM90_MODULE is None:
        try:
            from sglang.kernels.jit.utils import load_jit

            _SM90_MODULE = load_jit(
                "vidu_s3_int8_sm90",
                cuda_files=["gemm/vidu_s3_int8_sm90.cuh"],
                cuda_wrappers=[("group_gemm", "vidu_s3_int8_group_gemm")],
                extra_dependencies=["cutlass"],
                extra_cuda_cflags=["-DNDEBUG", "--expt-relaxed-constexpr"],
                cuda_arch_policy="specific",
            )
        except Exception:  # missing toolchain or headers: keep the Triton path
            _SM90_MODULE = False
    return _SM90_MODULE or None


def sm90_gemm_available(device: torch.device) -> bool:
    """The H200 TMA + WGMMA INT8 GEMM is built and serves this device."""
    return (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device) == (9, 0)
        and _sm90_module() is not None
    )


def _transposed_weight_scale(weight_scale: Tensor) -> Tensor:
    # [N, groups] -> [groups, N] once per weight; refreshed if offload moves it.
    cached = getattr(weight_scale, "_vidu_s3_sm90_scale_t", None)
    if cached is None or cached[0] != weight_scale.data_ptr():
        cached = (weight_scale.data_ptr(), weight_scale.t().contiguous())
        weight_scale._vidu_s3_sm90_scale_t = cached
    return cached[1]


def _int8_linear_sm90(
    flat: Tensor, weight: Tensor, weight_scale: Tensor, output: Tensor
) -> bool:
    m, k = flat.shape
    n, groups = weight_scale.shape
    group_size = k // groups
    if (
        weight.dtype != torch.int8
        or group_size not in (64, 128)
        or k % 128
        or groups % 2
        or n % 8
        or output.dtype != torch.bfloat16
        or torch.cuda.get_device_capability(flat.device) != (9, 0)
    ):
        return False
    module = _sm90_module()
    if module is None:
        return False
    quantized = torch.empty((m, k), device=flat.device, dtype=torch.int8)
    padded_m = (m + 3) // 4 * 4  # TMA needs 16-byte row strides for the scales
    scales = torch.empty((groups, padded_m), device=flat.device, dtype=torch.float32)
    block_k = max(32, triton.next_power_of_2(group_size))
    quantize_groups[(triton.cdiv(m, 16), groups)](
        flat,
        quantized,
        scales,
        m,
        k,
        groups,
        group_size,
        16,
        block_k,
        SCALE_ROW_STRIDE=1,
        SCALE_GROUP_STRIDE=padded_m,
        num_warps=4,
        enable_fp_fusion=False,
    )
    module.group_gemm(
        output,
        quantized,
        scales,
        weight,
        _transposed_weight_scale(weight_scale),
        group_size,
    )
    return True


def int8_linear(x: Tensor, weight: Tensor, weight_scale: Tensor) -> Tensor:
    """Apply [N,K] INT8 weights with FP32 [N,K/G] scales; keep x's dtype and leading shape.

    ``weight`` is either INT8 or the same values held in BF16 (see
    ``exact_bf16_supported``); both give identical outputs.
    """
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("INT8 linear requires CUDA FP16, BF16 or FP32 activations")
    if x.ndim < 1:
        raise ValueError("INT8 weights and scales must be two-dimensional")
    k = x.shape[-1]
    n, groups = weight_layout(weight, weight_scale, k, x.device)
    flat = x.reshape(-1, k).contiguous()
    m = flat.shape[0]
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if m:
        with torch.cuda.device(x.device):
            if use_by_group(flat, weight, k // groups):
                quantized, scales = quantize_rows(
                    flat, k // groups, scales_by_group=True
                )
                by_group_matmul(quantized, scales, weight, weight_scale, output)
                return output.reshape(*x.shape[:-1], n)
            if weight.dtype == torch.bfloat16:
                quantized, scales = quantize_rows(flat, k // groups, torch.bfloat16)
                bf16_integer_matmul(quantized, scales, weight, weight_scale, output)
            # H200: TMA + WGMMA kernel with the same INT32 group dots and FP32
            # order as the Triton kernel, so the output is bit-identical.
            elif not _int8_linear_sm90(flat, weight, weight_scale, output):
                quantized, scales = quantize_rows(flat, k // groups)
                int8_matmul(quantized, scales, weight, weight_scale, output)
    return output.reshape(*x.shape[:-1], n)


@triton.jit(do_not_specialize=["M"])
def fused_swiglu_quantize_groups(
    FC1_OUT,
    QUANTIZED,
    SCALES,
    M,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    OUT_BF16: tl.constexpr,
):
    """Fused ``(F.silu(gate.float()) * up.float()).to(bf16)`` + groupwise INT8 quantize."""
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    group = tl.program_id(1).to(tl.int64)
    lanes = tl.arange(0, BLOCK_K)
    columns = group * GROUP_SIZE + lanes
    valid = (rows[:, None] < M) & (lanes[None, :] < GROUP_SIZE)
    in_base = rows[:, None] * (2 * K) + columns[None, :]
    gate = tl.load(FC1_OUT + in_base, valid, other=0).to(tl.float32)
    up = tl.load(FC1_OUT + in_base + K, valid, other=0).to(tl.float32)
    silu_gate = tl.div_rn(gate, 1.0 + libdevice.exp(-gate))
    # Preserve the reference BF16 rounding boundary before groupwise quantization.
    hidden_bf16 = (silu_gate * up).to(tl.bfloat16)
    values = tl.where(valid, hidden_bf16.to(tl.float32), 0.0)
    amax = tl.reduce(tl.abs(values), axis=1, combine_fn=maximum_with_nan)
    scale = tl.maximum(amax, 1.0e-6, propagate_nan=tl.PropagateNan.ALL) * (1.0 / 127.0)
    quantized = libdevice.nearbyint(tl.div_rn(values, scale[:, None]))
    quantized_i8 = tl.minimum(tl.maximum(quantized, -127.0), 127.0).to(tl.int8)
    out_offsets = rows[:, None] * K + columns[None, :]
    if OUT_BF16:
        tl.store(QUANTIZED + out_offsets, quantized_i8.to(tl.bfloat16), valid)
    else:
        tl.store(QUANTIZED + out_offsets, quantized_i8, valid)
    tl.store(SCALES + rows * GROUPS + group, scale, rows < M)


def swiglu_quantize_rows(
    flat: Tensor, group_size: int, dtype: torch.dtype = torch.int8
) -> tuple[Tensor, Tensor]:
    """Fused SwiGLU(BF16) + groupwise INT8 quantize, stored as ``dtype`` (INT8 or BF16)."""
    m, two_k = flat.shape
    k = two_k // 2
    groups = k // group_size
    out_bf16 = dtype == torch.bfloat16
    quantized = torch.empty((m, k), device=flat.device, dtype=dtype)
    scales = torch.empty((m, groups), device=flat.device, dtype=torch.float32)
    if m:
        block_k = max(32, triton.next_power_of_2(group_size))
        fused_swiglu_quantize_groups[(triton.cdiv(m, 16), groups)](
            flat,
            quantized,
            scales,
            m,
            k,
            groups,
            group_size,
            16,
            block_k,
            out_bf16,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return quantized, scales


def int8_swiglu_linear(
    fc1_out: Tensor,
    weight: Tensor,
    weight_scale: Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    """Fused SwiGLU(fc1_out) + groupwise INT8 quantization + INT8/BF16-held GEMM.

    Bit-exact with ``int8_linear((F.silu(gate.float()) * up.float()).to(bf16), ...)``.
    """
    if not fc1_out.is_cuda or fc1_out.dtype != torch.bfloat16:
        raise ValueError("Fused SwiGLU INT8 linear requires CUDA BF16 activations")
    if fc1_out.ndim < 1 or fc1_out.shape[-1] % 2:
        raise ValueError("Fused SwiGLU INT8 linear requires an even trailing dimension")
    k = fc1_out.shape[-1] // 2
    n, groups = weight_layout(weight, weight_scale, k, fc1_out.device)
    group_size = k // groups
    flat = fc1_out.reshape(-1, 2 * k).contiguous()
    m = flat.shape[0]
    target_dtype = out_dtype or fc1_out.dtype
    output = torch.empty((m, n), device=fc1_out.device, dtype=target_dtype)
    if m:
        out_bf16 = weight.dtype == torch.bfloat16
        q_dtype = torch.bfloat16 if out_bf16 else torch.int8
        with torch.cuda.device(fc1_out.device):
            quantized, scales = swiglu_quantize_rows(flat, group_size, q_dtype)
            if out_bf16:
                bf16_integer_matmul(quantized, scales, weight, weight_scale, output)
            else:
                int8_matmul(quantized, scales, weight, weight_scale, output)
    return output.reshape(*fc1_out.shape[:-1], n)


def int8_linear_from_quantized(
    quantized: Tensor,
    scales: Tensor,
    weight: Tensor,
    weight_scale: Tensor,
    out_dtype: torch.dtype,
) -> Tensor:
    """Groupwise W8A8 GEMM on pre-quantized activations across all supported backends."""
    m = quantized.shape[0]
    n = weight.shape[0]
    output = torch.empty((m, n), device=quantized.device, dtype=out_dtype)
    if m == 0:
        return output
    if weight_scale.T.is_contiguous() and scales.stride(0) == 1:
        return int8_linear_quantized(quantized, scales, weight, weight_scale, out_dtype)
    with torch.cuda.device(quantized.device):
        if weight.dtype == torch.bfloat16:
            bf16_integer_matmul(quantized, scales, weight, weight_scale, output)
        else:
            int8_matmul(quantized, scales, weight, weight_scale, output)
    return output


def int8_swiglu_quantize_prequantized(
    act: Tensor,
    act_scales: Tensor,
    weight: Tensor,
    weight_scale: Tensor,
) -> tuple[Tensor, Tensor]:
    """FC1 + SwiGLU + FC2 quantization on pre-quantized INT8 activations (SM12x layout)."""
    from triton.tools.tensor_descriptor import TensorDescriptor

    m, k = act.shape
    ffn, groups = weight.shape[0] // 2, weight_scale.shape[1]
    group_size = k // groups
    quantized = torch.empty((m, ffn), device=act.device, dtype=torch.int8)
    scales = torch.empty((ffn // 64, m), device=act.device, dtype=torch.float32).T
    if m == 0:
        return quantized, scales
    with torch.cuda.device(act.device):
        block_m, warps = (32, 4) if m <= 64 else (128, 8)
        a_desc = TensorDescriptor.from_tensor(act, [block_m, group_size])
        w_desc = TensorDescriptor.from_tensor(weight, [128, group_size])
        swiglu_fc1_quantize[(triton.cdiv(m, block_m) * (ffn // 64),)](
            a_desc,
            act_scales,
            w_desc,
            weight_scale,
            quantized,
            scales,
            m,
            ffn,
            groups,
            group_size,
            weight_scale.stride(0),
            weight_scale.stride(1),
            block_m,
            8,
            3,
            num_warps=warps,
            enable_fp_fusion=False,
        )
    return quantized, scales
