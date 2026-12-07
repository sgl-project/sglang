# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (transformer/triton_ops/int8.py).
"""Groupwise W8A8 linear projection with exact integer dots and FP32 accumulation.

On SM103 the INT8 weights can also be held in BF16 (``hold_int8_weights_in_bf16``).
Activations are then quantized straight to BF16 and each K group runs on BF16
Tensor Cores without converting tiles in the kernel. The dot of one group is an
integer of magnitude at most ``group_size * 127 * 127``. For groups of up to
1024 lanes that stays below 2**24, so the FP32 dot equals the INT32 dot exactly.
The per-group scaling is unchanged, so both paths produce the same bits.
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
    if SCALE_ROW_STRIDE is None:
        tl.store(SCALES + rows * GROUPS + group, scale, rows < M)
    else:
        tl.store(
            SCALES + rows * SCALE_ROW_STRIDE + group * SCALE_GROUP_STRIDE,
            scale,
            rows < M,
        )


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
        act_scale = tl.load(ACT_SCALES + rows * GROUPS + group, rows < M, other=0)
        weight_scale = tl.load(
            WEIGHT_SCALES + columns * GROUPS + group, columns < N, other=0
        )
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


def quantize_rows(
    flat: Tensor, group_size: int, dtype: torch.dtype = torch.int8
) -> tuple[Tensor, Tensor]:
    """Quantize [M, K] to INT8 values per group, stored as ``dtype`` (INT8 or BF16)."""
    m, k = flat.shape
    groups = k // group_size
    quantized = torch.empty((m, k), device=flat.device, dtype=dtype)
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
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                "INT8 weights/scales must have their declared dtype, be contiguous and share x's device"
            )
    return n, groups


def int8_matmul(quantized, scales, weight, weight_scale, output):
    m, k = quantized.shape
    n, groups = weight_scale.shape
    group_size = k // groups
    block_k = max(32, triton.next_power_of_2(group_size))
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
        1,
        padded_m,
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
