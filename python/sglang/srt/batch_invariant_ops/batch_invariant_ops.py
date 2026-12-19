# Adapted from https://github.com/thinking-machines-lab/batch_invariant_ops/blob/main/batch_invariant_ops/batch_invariant_ops.py

import contextlib
import threading
from collections import namedtuple
from collections.abc import Callable
from typing import Any, Dict, Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.layers.deep_gemm_wrapper.configurer import ENABLE_JIT_DEEPGEMM
from sglang.srt.utils import is_gfx95_supported, is_npu
from sglang.srt.utils.common import calc_diff
from sglang.srt.utils.device import (
    get_device_core_count,
    get_dispatch_device_backend,
)

from .flashinfer_support import flashinfer_bi_supported

_is_npu = is_npu()
_is_gfx95 = is_gfx95_supported()
if _is_npu:
    import torch_npu

if ENABLE_JIT_DEEPGEMM:
    import deep_gemm

_ENABLE_MM_DEEPGEMM = envs.SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM.get()
# If true, allows to fallback to batch variant gemm when the shape cannot be run in DeepGEMM
_ENABLE_MM_FALLBACK_VARIANT = (
    envs.SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT.get()
)
# Cross-checks DeepGEMM against the Triton kernel on every call.
_ENABLE_MM_COMPARISON_TEST = (
    envs.SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_COMPARISON_TEST.get()
)

if not _ENABLE_MM_DEEPGEMM:
    print("Disable DeepGEMM in batch invariant ops. Performance may be suboptimal.")

__all__ = [
    "set_batch_invariant_mode",
    "is_batch_invariant_mode_enabled",
    "disable_batch_invariant_mode",
    "enable_batch_invariant_mode",
]


def _matmul_launch_metadata(
    grid: Callable[..., Any], kernel: Any, args: Dict[str, Any]
) -> Dict[str, Any]:
    ret = {}
    m, n, k = args["M"], args["N"], args["K"]
    ret["name"] = f"{kernel.name} [M={m}, N={n}, K={k}]"
    if "tiles_per_update" in args:
        ret["name"] = (
            f"{kernel.name} [M={m}, N={n}, K={k}, tiles_per_update={args['tiles_per_update']:02}]"
        )
    if "c_ptr" in args:
        bytes_per_elem = args["c_ptr"].element_size()
    else:
        bytes_per_elem = 1 if args["FP8_OUTPUT"] else 2
    ret[f"flops{bytes_per_elem * 8}"] = 2.0 * m * n * k
    ret["bytes"] = bytes_per_elem * (m * k + n * k + m * n)
    return ret


@triton.jit
def _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M, NUM_SMS):
    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (tile_id % group_size_m)
    pid_n = (tile_id % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@triton.jit(launch_metadata=_matmul_launch_metadata)
def matmul_kernel_persistent(
    a_ptr,
    b_ptr,
    c_ptr,  #
    bias_ptr,
    M,
    N,
    K,  #
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,  #
    BLOCK_SIZE_N: tl.constexpr,  #
    BLOCK_SIZE_K: tl.constexpr,  #
    GROUP_SIZE_M: tl.constexpr,  #
    NUM_SMS: tl.constexpr,  #
    A_LARGE: tl.constexpr,
    B_LARGE: tl.constexpr,
    C_LARGE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    num_tiles = num_pid_m * num_pid_n

    offs_k_for_mask = tl.arange(0, BLOCK_SIZE_K)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True):
        pid_m, pid_n = _compute_pid(
            tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M, NUM_SMS
        )
        start_m = pid_m * BLOCK_SIZE_M
        start_n = pid_n * BLOCK_SIZE_N
        offs_am = start_m + tl.arange(0, BLOCK_SIZE_M)
        offs_bn = start_n + tl.arange(0, BLOCK_SIZE_N)
        if A_LARGE:
            offs_am = offs_am.to(tl.int64)
        if B_LARGE:
            offs_bn = offs_bn.to(tl.int64)
        offs_am = tl.where(offs_am < M, offs_am, 0)
        offs_bn = tl.where(offs_bn < N, offs_bn, 0)
        offs_am = tl.max_contiguous(tl.multiple_of(offs_am, BLOCK_SIZE_M), BLOCK_SIZE_M)
        offs_bn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for ki in range(k_tiles):
            if A_LARGE or B_LARGE:
                offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
            else:
                offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
            a_ptrs = a_ptr + (
                offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
            )
            b_ptrs = b_ptr + (
                offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
            )

            a = tl.load(
                a_ptrs, mask=offs_k_for_mask[None, :] < K - ki * BLOCK_SIZE_K, other=0.0
            )
            b = tl.load(
                b_ptrs, mask=offs_k_for_mask[:, None] < K - ki * BLOCK_SIZE_K, other=0.0
            )
            accumulator = tl.dot(a, b, accumulator)

        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        if C_LARGE:
            offs_cm = offs_cm.to(tl.int64)
            offs_cn = offs_cn.to(tl.int64)
        c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        if HAS_BIAS:
            bias_ptrs = bias_ptr + offs_cn
            bias = tl.load(bias_ptrs, mask=offs_cn < N, other=0.0).to(tl.float32)
            accumulator += bias
        if c_ptr.dtype.element_ty == tl.float8e4nv:
            c = accumulator.to(tl.float8e4nv)
        elif c_ptr.dtype.element_ty == tl.bfloat16:
            c = accumulator.to(tl.bfloat16)
        elif c_ptr.dtype.element_ty == tl.float32:
            c = accumulator.to(tl.float32)
        else:
            c = accumulator.to(tl.float16)
        tl.store(c_ptrs, c, mask=c_mask)


def _matmul_persistent_configs() -> dict:
    configs = {
        torch.bfloat16: {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
        },
        torch.float16: {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 256,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
        },
        torch.float32: {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
        },
    }
    if _is_gfx95:
        # Measured on MI350X: faster than the default on average over M = 1-4096
        # on dense and MoE linear shapes up to N ~ 8k, neutral on wider N; needs
        # gfx950's 160 KB of LDS.
        configs[torch.bfloat16] = {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
            "matrix_instr_nonkdim": 16,
        }
    return configs


def _max_strided_offset(t: torch.Tensor) -> int:
    if t.numel() == 0:
        return 0
    return sum((s - 1) * abs(st) for s, st in zip(t.shape, t.stride()))


def _matmul_persistent_triton(
    a: torch.Tensor,
    b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
):
    # Check constraints.
    assert a.shape[1] == b.shape[0], "Incompatible dimensions"
    assert a.dtype == b.dtype, "Incompatible dtypes"
    assert bias is None or bias.dim() == 1, (
        "Currently assuming bias is 1D, let Horace know if you run into this"
    )
    NUM_SMS = get_device_core_count()
    M, K = a.shape
    K, N = b.shape
    # Allocates output.
    c = torch.empty((M, N), device=a.device, dtype=out_dtype)

    # 1D launch kernel where each block gets its own program.
    def grid(META):
        return (
            min(
                NUM_SMS,
                triton.cdiv(M, META["BLOCK_SIZE_M"])
                * triton.cdiv(N, META["BLOCK_SIZE_N"]),
            ),
        )

    configs = _matmul_persistent_configs()
    # print(a.device, b.device, c.device)
    matmul_kernel_persistent[grid](
        a,
        b,
        c,  #
        bias,
        M,
        N,
        K,  #
        a.stride(0),
        a.stride(1),  #
        b.stride(0),
        b.stride(1),  #
        c.stride(0),
        c.stride(1),  #
        NUM_SMS=NUM_SMS,  #
        A_LARGE=_max_strided_offset(a) >= 2**31,
        B_LARGE=_max_strided_offset(b) >= 2**31,
        C_LARGE=_max_strided_offset(c) >= 2**31,
        HAS_BIAS=bias is not None,
        **configs[a.dtype],
    )
    return c


# The segmented matmul splits K into _SEGMENT_COUNT fixed segments and adds the
# segment sums in order, at every M. Small M runs the segments in separate programs
# (fp32 partials, then a fixed-order reduce) and large M runs them in one program;
# both give the same bits, so tiles and the split may be chosen by M and N. Outputs
# with the same BLOCK_K and segment count were bitwise equal across tiles and warps
# on MI350X; changing either changes the numerics.
_SEGMENT_COUNT = 4
_SEGMENT_BLOCK_K = 64
# With a single BLOCK_K step per segment the compiler folds the segment's sum into the
# running total when the segments run in one program, so the split and unsplit launches
# round differently; K up to this size keeps the persistent kernel.
_SEGMENT_MIN_K = _SEGMENT_COUNT * _SEGMENT_BLOCK_K


@triton.jit
def _segmented_matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    partial_ptr,
    bias_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    SEGMENT_K: tl.constexpr,
    SEGMENT_COUNT: tl.constexpr,
    SPLIT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(0)
    segment = tl.program_id(1)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    first_pid_m = (pid // num_pid_in_group) * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % num_pid_in_group) % group_size_m
    pid_n = (pid % num_pid_in_group) // group_size_m
    offs_m = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)).to(tl.int64)
    offs_n = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    total = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    first = segment if SPLIT else 0
    last = segment + 1 if SPLIT else SEGMENT_COUNT
    for s in range(first, last):
        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k0 in range(0, SEGMENT_K, BLOCK_SIZE_K):
            k = s * SEGMENT_K + k0 + offs_k
            a = tl.load(
                a_ptr + offs_m[:, None] * stride_am + k[None, :] * stride_ak,
                mask=(offs_m[:, None] < M) & (k[None, :] < K),
                other=0.0,
            )
            b = tl.load(
                b_ptr + k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
                mask=(k[:, None] < K) & (offs_n[None, :] < N),
                other=0.0,
            )
            acc = tl.dot(a, b, acc)
        total += acc
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    if SPLIT:
        tl.store(
            partial_ptr
            + segment.to(tl.int64) * M * N
            + offs_m[:, None] * N
            + offs_n[None, :],
            total,
            mask=mask,
        )
    else:
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0)
            total += bias.to(tl.float32)[None, :]
        tl.store(
            c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            total.to(c_ptr.dtype.element_ty),
            mask=mask,
        )


@triton.jit
def _segment_reduce_kernel(
    partial_ptr,
    c_ptr,
    bias_ptr,
    M,
    N,
    SEGMENT_COUNT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M * N
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in range(SEGMENT_COUNT):
        total += tl.load(
            partial_ptr + s * (M * N).to(tl.int64) + offs, mask=mask, other=0.0
        )
    if HAS_BIAS:
        total += tl.load(bias_ptr + offs % N, mask=mask, other=0.0).to(tl.float32)
    tl.store(c_ptr + offs, total.to(c_ptr.dtype.element_ty), mask=mask)


def _segmented_matmul_launch(M: int, N: int) -> tuple:
    """(BLOCK_SIZE_M, BLOCK_SIZE_N, num_warps, num_stages, split) by M and N.

    None of these change the bits. Measured on MI350X over the bf16 linear shapes of
    Qwen3-8B, Qwen3.8-27B, Qwen3-30B-A3B and gpt-oss-20b, M = 1-8192.

    Without the split, one program loops over all segments, and it is never
    software-pipelined (num_stages 1): with pipelining across that loop the output
    was not run-to-run deterministic for some K on MI350X.
    """
    if N < 1024:
        return 32, 64, 4, 2, True
    if M <= 32:
        return 32, 128, 4, 3, True
    if M <= 64:
        return 64, 128, 8, 3, True
    if N <= 8192:
        if M <= 256:
            return 128, 128, 8, 3, True
        if M <= 1024:
            return 128, 128, 8, 2, True
        if M <= 2048:
            return 128, 128, 8, 1, False
        return 128, 256, 8, 1, False
    if M <= 128:
        return 128, 128, 8, 2, True
    return 256, 128, 8, 1, False


def _matmul_segmented_triton(
    a: torch.Tensor,
    b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
):
    M, K = a.shape
    N = b.shape[1]
    block_m, block_n, num_warps, num_stages, split = _segmented_matmul_launch(M, N)
    num_tiles = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
    segment_k = (
        triton.cdiv(triton.cdiv(K, _SEGMENT_COUNT), _SEGMENT_BLOCK_K) * _SEGMENT_BLOCK_K
    )
    c = torch.empty((M, N), device=a.device, dtype=out_dtype)
    partial = (
        torch.empty((_SEGMENT_COUNT, M, N), device=a.device, dtype=torch.float32)
        if split
        else c
    )
    _segmented_matmul_kernel[(num_tiles, _SEGMENT_COUNT if split else 1)](
        a,
        b,
        c,
        partial,
        bias,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        SEGMENT_K=segment_k,
        SEGMENT_COUNT=_SEGMENT_COUNT,
        SPLIT=split,
        HAS_BIAS=bias is not None,
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=_SEGMENT_BLOCK_K,
        GROUP_SIZE_M=8,
        num_warps=num_warps,
        num_stages=num_stages,
        matrix_instr_nonkdim=16,
    )
    if split:
        # Measured on MI350X: the smaller block is faster up to M = 64.
        block = 1024 if M <= 64 else 4096
        _segment_reduce_kernel[(triton.cdiv(M * N, block),)](
            partial,
            c,
            bias,
            M,
            N,
            SEGMENT_COUNT=_SEGMENT_COUNT,
            HAS_BIAS=bias is not None,
            BLOCK=block,
        )
    return c


def _matmul_persistent_deepgemm(
    a: torch.Tensor,
    b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
):
    M, K = a.shape
    K, N = b.shape
    out = torch.empty((M, N), device=a.device, dtype=out_dtype)

    # DeepGEMM 0.2 defaults BF16 GEMMs to cuBLASLt, whose reduction can
    # depend on the batch size. Older wheels always use the invariant kernel.
    get_deterministic = getattr(deep_gemm, "get_deterministic_algorithms", None)
    deterministic = get_deterministic() if get_deterministic else True
    if not deterministic:
        deep_gemm.use_deterministic_algorithms(True)
    try:
        deep_gemm.bf16_gemm_nn(a, b, out)
    except RuntimeError as e:
        raise RuntimeError(
            f"DeepGEMM failed for matrix shapes M={M}, N={N}, K={K}. "
            f"This typically occurs when dimensions are too small for DeepGEMM's TMA descriptors. "
            f"Consider increasing MIN_DEEPGEMM_DIM in matmul_persistent() or disabling DeepGEMM "
            f"for small matrices. Original error: {e}"
        ) from e
    finally:
        if not deterministic:
            deep_gemm.use_deterministic_algorithms(False)

    # TODO can this be put in DeepGEMM's `c`?
    if bias is not None:
        out += bias

    return out


def _flashinfer_mm_bf16_supported(device_index: int) -> bool:
    return flashinfer_bi_supported(device_index, "mm_bf16")


def _can_use_flashinfer_mm_bf16(
    a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype
) -> bool:
    # Depends on the device, the dtypes and the weight only, never on M:
    # switching providers with the batch size would break batch invariance
    # even though each provider is batch-invariant on its own.
    K, N = b.shape
    return (
        a.is_cuda
        and a.shape[0] > 0
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and out_dtype == torch.bfloat16
        and K > 0
        and N > 0
        and K % 8 == 0
        and N % 8 == 0
        # (K, N) row-major, or the transpose of a row-major (N, K) weight.
        and (
            (b.stride(1) == 1 and b.stride(0) == N)
            or (b.stride(0) == 1 and b.stride(1) == K)
        )
        and b.data_ptr() % 16 == 0
        # Read per call, not cached, so a trainer process can flip it too.
        and envs.SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS.get()
        and _flashinfer_mm_bf16_supported(a.device.index)
    )


def _matmul_persistent_flashinfer(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None = None,
):
    from flashinfer import mm_bf16

    out = mm_bf16(a, b, backend="auto", batch_invariant=True)
    # Add the bias after rounding, as the DeepGEMM path does; mm_bf16's fused
    # bias is a different numerical class.
    if bias is not None:
        out += bias
    return out


def matmul_persistent(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
):
    M, K = a.shape
    K_b, N = b.shape
    assert K == K_b, "Incompatible dimensions"
    assert a.dtype == b.dtype, "Incompatible dtypes"
    out_dtype = out_dtype or a.dtype

    if M == 0 or N == 0:
        return torch.empty((M, N), device=a.device, dtype=out_dtype)
    if K == 0:
        out = torch.zeros((M, N), device=a.device, dtype=out_dtype)
        if bias is not None:
            out += bias
        return out

    if _can_use_flashinfer_mm_bf16(a, b, out_dtype):
        return _matmul_persistent_flashinfer(a=a, b=b, bias=bias)

    # DeepGEMM has minimum dimension requirements for TMA descriptors.
    # Check explicit row-major strides instead of a.is_contiguous(): PyTorch
    # ignores stride(0) when M == 1, which would otherwise send a padded (1, K)
    # view to DeepGEMM while (M, K) falls back to Triton.
    MIN_DEEPGEMM_DIM = 16
    element_size = a.element_size()
    deepgemm_tma_aligned = (N * element_size) % 16 == 0 and (K * element_size) % 16 == 0
    a_row_major = a.stride(1) == 1 and a.stride(0) == K

    if (
        _ENABLE_MM_DEEPGEMM
        and ENABLE_JIT_DEEPGEMM
        and (a.dtype == torch.bfloat16)
        and (b.dtype == torch.bfloat16)
        and (out_dtype == torch.bfloat16)
        and a_row_major
        and b.transpose(0, 1).is_contiguous()
        and N >= MIN_DEEPGEMM_DIM
        and deepgemm_tma_aligned
    ):
        if _ENABLE_MM_COMPARISON_TEST:
            out_triton = _matmul_persistent_triton(
                a=a, b=b, bias=bias, out_dtype=out_dtype
            )
            out_deepgemm = _matmul_persistent_deepgemm(
                a=a, b=b, bias=bias, out_dtype=out_dtype
            )
            diff = calc_diff(out_triton, out_deepgemm)
            assert diff < 0.0001, f"{diff=} {out_triton=} {out_deepgemm=}"
            # can be enabled for debugging
            # print(
            #     f"{diff=} "
            #     f"{(out_triton - out_deepgemm).abs().mean()=} "
            #     f"{(out_triton - out_deepgemm).abs().sum()=} "
            #     f"{torch.sum(out_triton != out_deepgemm)=} "
            # )
            # print(f"{a=} {b=} {bias=} {out_triton=} {out_deepgemm=}")
            return out_deepgemm

        return _matmul_persistent_deepgemm(a=a, b=b, bias=bias, out_dtype=out_dtype)

    if _ENABLE_MM_FALLBACK_VARIANT and out_dtype == a.dtype:
        out = torch.einsum("ik,kj->ij", a, b)
        if bias is not None:
            out += bias
        return out

    if (
        _is_gfx95
        and a.dtype == torch.bfloat16
        and out_dtype == torch.bfloat16
        and K > _SEGMENT_MIN_K
    ):
        return _matmul_segmented_triton(a=a, b=b, bias=bias, out_dtype=out_dtype)

    return _matmul_persistent_triton(a=a, b=b, bias=bias, out_dtype=out_dtype)


@triton.jit
def _log_softmax_kernel(
    input_ptr,
    output_ptr,
    input_row_stride: tl.constexpr,
    output_row_stride: tl.constexpr,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Compute log_softmax along the last dimension of a 2D tensor.
    Each block handles one row of the input tensor.
    """
    # Get the row index for this block
    row_idx = tl.program_id(0).to(tl.int64)

    # Compute base pointers for input and output rows
    row_start_ptr = input_ptr + row_idx * input_row_stride
    output_row_start_ptr = output_ptr + row_idx * output_row_stride

    # Step 1: Find maximum value in the row for numerical stability
    # Load first block to infer dtype and initialize max_val with correct type
    col_idx_init = tl.arange(0, BLOCK_SIZE)
    mask_init = col_idx_init < n_cols
    vals_init = tl.load(
        row_start_ptr + col_idx_init, mask=mask_init, other=-float("inf")
    )
    max_val = tl.max(vals_init)

    # Continue with remaining blocks
    for col_offset in range(BLOCK_SIZE, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols

        # Load values
        vals = tl.load(row_start_ptr + col_idx, mask=mask, other=-float("inf"))

        # Update maximum
        max_val = tl.max(tl.maximum(vals, max_val))

    # Step 2: Compute sum of exp(x - max_val)
    # Initialize sum_exp with correct dtype by using tl.sum on a zero vector
    sum_exp = tl.sum(tl.zeros([1], dtype=max_val.dtype))

    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols

        # Load values
        vals = tl.load(row_start_ptr + col_idx, mask=mask, other=0.0)

        # Compute exp(x - max_val) and accumulate
        exp_vals = tl.exp(vals - max_val)
        sum_exp += tl.sum(tl.where(mask, exp_vals, 0.0))

    # Compute log(sum_exp)
    log_sum_exp = tl.log(sum_exp)

    # Step 3: Compute final log_softmax values: x - max_val - log_sum_exp
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols

        # Load values
        vals = tl.load(row_start_ptr + col_idx, mask=mask)

        # Compute log_softmax
        output = vals - max_val - log_sum_exp

        # Store results
        tl.store(output_row_start_ptr + col_idx, output, mask=mask)


def log_softmax(input: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Compute log_softmax using Triton kernel.

    Args:
        input: Input tensor
        dim: Dimension along which to compute log_softmax (only -1 or last dim supported)

    Returns:
        Tensor with log_softmax applied along the specified dimension
    """
    if dim != -1 and dim != input.ndim - 1:
        raise ValueError(
            "This implementation only supports log_softmax along the last dimension"
        )

    # Flatten all dimensions except the last one
    original_shape = input.shape
    input_2d = input.reshape(-1, input.shape[-1])
    input_2d = input_2d.contiguous()

    n_rows, n_cols = input_2d.shape

    # Allocate output tensor
    output = torch.empty_like(input_2d)

    # Choose block size based on the number of columns
    BLOCK_SIZE = 1024

    # Launch kernel with one block per row
    grid = (n_rows,)
    _log_softmax_kernel[grid](
        input_2d,
        output,
        input_2d.stride(0),
        output.stride(0),
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    # Reshape output back to original shape
    return output.reshape(original_shape)


_MEAN_MAX_PROGRAMS = 1 << 20


@triton.jit
def mean_kernel(
    input_ptr,
    output_ptr,
    input_stride0,
    input_stride1,
    input_stride2,
    output_stride0,
    output_stride1,
    M,  # size before reduction dim
    N,  # size of reduction dim
    K,  # size after reduction dim
    BLOCK_SIZE: tl.constexpr,
):
    """
    Kernel for computing mean along a single dimension.
    Input is viewed as (M, N, K) where N is the dimension being reduced.
    """
    # Each program computes output elements pid, pid + num_programs, ...; the grid is
    # capped (see mean_dim), and every element is reduced the same way whichever
    # program computes it.
    for pid in range(tl.program_id(0), M * K, tl.num_programs(0)):
        # Compute output indices
        m_idx = pid // K
        k_idx = pid % K

        # Accumulate sum across reduction dimension
        acc = 0.0
        for n_start in range(0, N, BLOCK_SIZE):
            n_offsets = n_start + tl.arange(0, BLOCK_SIZE)
            mask = n_offsets < N

            # Calculate input indices
            input_idx = (
                m_idx * input_stride0
                + n_offsets * input_stride1
                + k_idx * input_stride2
            )

            # Load and accumulate
            vals = tl.load(input_ptr + input_idx, mask=mask, other=0.0)
            acc += tl.sum(vals)

        # Compute mean and store
        mean_val = acc / N
        output_idx = m_idx * output_stride0 + k_idx * output_stride1
        tl.store(output_ptr + output_idx, mean_val)


def mean_dim(
    input: torch.Tensor,
    dim: int,
    keepdim: bool = False,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """
    Triton implementation of torch.mean with single dimension reduction.

    Args:
        input: Input tensor
        dim: Single dimension along which to compute mean
        keepdim: Whether to keep the reduced dimension
        dtype: Output dtype. If None, uses input dtype (or float32 for integer inputs)

    Returns:
        Tensor with mean values along specified dimension
    """
    # Validate inputs
    assert input.is_cuda or input.is_xpu, "Input must be a CUDA or XPU tensor"
    assert -input.ndim <= dim < input.ndim, (
        f"Invalid dimension {dim} for tensor with {input.ndim} dimensions"
    )

    # Handle negative dim
    if dim < 0:
        dim = dim + input.ndim

    # Handle dtype
    if dtype is None:
        if input.dtype in [torch.int8, torch.int16, torch.int32, torch.int64]:
            dtype = torch.float32
        else:
            dtype = input.dtype

    # Convert input to appropriate dtype if needed
    if input.dtype != dtype:
        input = input.to(dtype)

    # Get input shape and strides
    shape = list(input.shape)

    # Calculate dimensions for kernel
    M = 1
    for i in range(dim):
        M *= shape[i]

    N = shape[dim]

    K = 1
    for i in range(dim + 1, len(shape)):
        K *= shape[i]

    # Reshape input to 3D view (M, N, K)
    input_3d = input.reshape(M, N, K)

    # Create output shape
    if keepdim:
        output_shape = shape.copy()
        output_shape[dim] = 1
    else:
        output_shape = shape[:dim] + shape[dim + 1 :]

    # Create output tensor
    output = torch.empty(output_shape, dtype=dtype, device=input.device)

    # Reshape output for kernel
    if keepdim:
        output_2d = output.reshape(M, 1, K).squeeze(1)
    else:
        output_2d = output.reshape(M, K)

    # Launch kernel. One program per output element, up to a cap: HIP rejects a
    # launch of more than 2**32 threads in total (e.g. the mean over 4 of a
    # [8192, 4, 4096] tensor), so beyond the cap programs loop over elements.
    grid = (min(M * K, _MEAN_MAX_PROGRAMS),)
    BLOCK_SIZE = 1024

    mean_kernel[grid](
        input_3d,
        output_2d,
        input_3d.stride(0),
        input_3d.stride(1),
        input_3d.stride(2),
        output_2d.stride(0),
        output_2d.stride(1) if output_2d.ndim > 1 else 0,
        M,
        N,
        K,
        BLOCK_SIZE,
    )

    return output


def mm_batch_invariant(a, b):
    return matmul_persistent(a, b)


_SUPPORTED_GEMM_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _validate_matmul_out_dtype(
    in_dtype: torch.dtype, out_dtype: torch.dtype, op_name: str
) -> None:
    if in_dtype not in _SUPPORTED_GEMM_DTYPES:
        raise RuntimeError(f"{op_name}: unsupported input dtype {in_dtype}")
    if out_dtype == in_dtype:
        return
    if in_dtype in (torch.bfloat16, torch.float16) and out_dtype == torch.float32:
        return
    raise RuntimeError(
        f"{op_name}: unsupported out_dtype {out_dtype} for input dtype {in_dtype}"
    )


def _validate_2d_matmul_inputs(a: torch.Tensor, b: torch.Tensor, op_name: str) -> None:
    if a.ndim != 2 or b.ndim != 2:
        raise RuntimeError(
            f"{op_name}: expected 2D tensors, got shapes {tuple(a.shape)} and {tuple(b.shape)}"
        )
    if a.shape[1] != b.shape[0]:
        raise RuntimeError(
            f"{op_name}: incompatible matrix shapes {tuple(a.shape)} and {tuple(b.shape)}"
        )
    if a.dtype != b.dtype:
        raise RuntimeError(
            f"{op_name}: mismatched input dtypes {a.dtype} and {b.dtype}"
        )
    if a.device != b.device:
        raise RuntimeError(
            f"{op_name}: mismatched input devices {a.device} and {b.device}"
        )


def _validate_out_tensor(
    out: torch.Tensor,
    expected_dtype: torch.dtype,
    expected_device: torch.device,
    expected_shape: tuple[int, ...],
) -> None:
    if out.dtype != expected_dtype:
        raise RuntimeError(
            f"Expected out tensor dtype {expected_dtype}, got {out.dtype}"
        )
    if out.device != expected_device:
        raise RuntimeError(
            f"Expected out tensor device {expected_device}, got {out.device}"
        )
    if out.shape != expected_shape and out.numel() != 0:
        raise RuntimeError(
            f"Expected out tensor shape {expected_shape}, got {tuple(out.shape)}"
        )


def _validate_3d_bmm_inputs(a: torch.Tensor, b: torch.Tensor, op_name: str) -> None:
    if a.ndim != 3 or b.ndim != 3:
        raise RuntimeError(
            f"{op_name}: expected 3D tensors, got shapes {tuple(a.shape)} and {tuple(b.shape)}"
        )
    if a.shape[0] != b.shape[0] or a.shape[2] != b.shape[1]:
        raise RuntimeError(
            f"{op_name}: incompatible shapes {tuple(a.shape)} and {tuple(b.shape)}"
        )
    if a.dtype != b.dtype:
        raise RuntimeError(
            f"{op_name}: mismatched input dtypes {a.dtype} and {b.dtype}"
        )
    if a.device != b.device:
        raise RuntimeError(
            f"{op_name}: mismatched input devices {a.device} and {b.device}"
        )


def _copy_to_out(result: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    _validate_out_tensor(out, result.dtype, result.device, tuple(result.shape))
    if out.shape != result.shape:
        out.resize_(result.shape)
    return out.copy_(result)


def mm_out_batch_invariant(
    a: torch.Tensor, b: torch.Tensor, *, out: torch.Tensor
) -> torch.Tensor:
    _validate_2d_matmul_inputs(a, b, "mm.out")
    _validate_out_tensor(out, a.dtype, a.device, (a.shape[0], b.shape[1]))
    return _copy_to_out(matmul_persistent(a, b), out)


def addmm_batch_invariant(bias, a, b):
    return matmul_persistent(a, b, bias=bias)


# TorchInductor lowers mm/addmm/bmm/mm.dtype to extern_kernels.<op>(..., out=buf),
# which dispatches the .out / .dtype_out overload rather than the default one.
def addmm_out_batch_invariant(bias, a, b, *, beta=1, alpha=1, out):
    _validate_2d_matmul_inputs(a, b, "addmm.out")
    if bias.dtype != a.dtype:
        raise RuntimeError(
            f"addmm_out_batch_invariant: expected bias dtype {a.dtype}, got {bias.dtype}"
        )
    if bias.device != a.device:
        raise RuntimeError(
            f"addmm_out_batch_invariant: expected bias device {a.device}, got {bias.device}"
        )
    M, K = a.shape
    N = b.shape[1]
    _validate_out_tensor(out, a.dtype, a.device, (M, N))
    bias_exp = bias.expand(M, N)
    if M == 0 or N == 0:
        return _copy_to_out(torch.empty((M, N), device=a.device, dtype=a.dtype), out)
    if K == 0:
        if beta == 0:
            result = torch.zeros((M, N), device=a.device, dtype=a.dtype)
        elif beta == 1:
            result = bias_exp.contiguous()
        else:
            # Match native CUDA Blas.cpp empty-reduction scalar conversion.
            result = torch.mul(
                bias_exp, torch.scalar_tensor(beta, dtype=a.dtype, device=a.device)
            )
        return _copy_to_out(result, out)
    if (
        beta == 1
        and alpha == 1
        and bias.dim() == 1
        and bias.shape[0] == N
        and (N <= 1 or bias.stride(0) == 1)
    ):
        result = matmul_persistent(a, b, bias=bias)
    else:
        # Accumulate in FP32 before applying scaling or unfused bias so FP16
        # intermediates (e.g. 65536 - 32 or 65536 * 0.5) do not overflow before
        # final rounding, and keep GEMM backend selection independent of M.
        accum_dtype = (
            torch.float32 if a.dtype in (torch.float16, torch.bfloat16) else a.dtype
        )
        result = matmul_persistent(a, b, out_dtype=accum_dtype)
        if alpha != 1:
            result = result * alpha
        if beta != 0:
            bias_acc = (
                bias_exp.to(accum_dtype) if bias_exp.dtype != accum_dtype else bias_exp
            )
            result = result + (bias_acc if beta == 1 else bias_acc * beta)
        if result.dtype != a.dtype:
            result = result.to(a.dtype)
    return _copy_to_out(result, out)


def bmm_out_batch_invariant(a, b, *, out, out_dtype=None):
    # Compute into a fresh contiguous buffer before resizing/copying into out so
    # aliasing (out is a or b), empty-out aliasing, and large-stride output views
    # never race or exceed 32-bit strided kernel indexing.
    _validate_3d_bmm_inputs(a, b, "bmm.out")
    res_dtype = out_dtype or a.dtype
    _validate_matmul_out_dtype(a.dtype, res_dtype, "bmm.out")
    _validate_out_tensor(out, res_dtype, a.device, (a.shape[0], a.shape[1], b.shape[2]))
    result = _bmm_batch_invariant_impl(a, b, out_dtype=out_dtype)
    return _copy_to_out(result, out)


def _log_softmax_batch_invariant(input, dim, _half_to_float):
    assert not _half_to_float, "not implemented"
    return log_softmax(input, dim=dim)


def mean_batch_invariant(input, dim, keepdim=False, dtype: torch.dtype | None = None):
    assert dtype is None or dtype == torch.float32, f"unsupported dtype: {dtype}"
    if len(dim) == 1:
        return mean_dim(input, dim[0], keepdim=keepdim)
    else:
        assert input.dtype in {
            torch.float16,
            torch.bfloat16,
            torch.float32,
        }, "only float types supported for now"
        n_elems = 1
        for d in dim:
            n_elems *= input.shape[d]
        return torch.sum(input, dim=dim, keepdim=keepdim, dtype=torch.float32) / n_elems


@triton.jit
def bmm_kernel_persistent(
    a_ptr,
    b_ptr,
    c_ptr,  #
    B,
    M,
    N,
    K,  #
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_cb,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,  #
    BLOCK_SIZE_N: tl.constexpr,  #
    BLOCK_SIZE_K: tl.constexpr,  #
    GROUP_SIZE_M: tl.constexpr,  #
    NUM_SMS: tl.constexpr,  #
    A_LARGE: tl.constexpr,
    B_LARGE: tl.constexpr,
    C_LARGE: tl.constexpr,
):
    """
    Batched matrix multiplication kernel that processes batches in parallel.
    Each tile processes a (BLOCK_SIZE_M, BLOCK_SIZE_N) output block for a specific batch.
    """
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    num_tiles_per_batch = num_pid_m * num_pid_n
    num_tiles_total = B * num_tiles_per_batch

    offs_k_for_mask = tl.arange(0, BLOCK_SIZE_K)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    # Process tiles in a deterministic order: batch-major ordering
    for tile_id in tl.range(start_pid, num_tiles_total, NUM_SMS, flatten=True):
        # Decompose tile_id into batch and within-batch tile
        batch_idx = tile_id // num_tiles_per_batch
        tile_in_batch = tile_id % num_tiles_per_batch

        pid_m, pid_n = _compute_pid(
            tile_in_batch, num_pid_in_group, num_pid_m, GROUP_SIZE_M, NUM_SMS
        )
        start_m = pid_m * BLOCK_SIZE_M
        start_n = pid_n * BLOCK_SIZE_N
        offs_am = start_m + tl.arange(0, BLOCK_SIZE_M)
        offs_bn = start_n + tl.arange(0, BLOCK_SIZE_N)
        if A_LARGE:
            offs_am = offs_am.to(tl.int64)
        if B_LARGE:
            offs_bn = offs_bn.to(tl.int64)
        offs_am = tl.where(offs_am < M, offs_am, 0)
        offs_bn = tl.where(offs_bn < N, offs_bn, 0)
        offs_am = tl.max_contiguous(tl.multiple_of(offs_am, BLOCK_SIZE_M), BLOCK_SIZE_M)
        offs_bn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        # Add batch offset
        if A_LARGE or B_LARGE or C_LARGE:
            batch_idx_typed = batch_idx.to(tl.int64)
        else:
            batch_idx_typed = batch_idx

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for ki in range(k_tiles):
            if A_LARGE or B_LARGE:
                offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
            else:
                offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)

            a_ptrs = a_ptr + (
                batch_idx_typed * stride_ab
                + offs_am[:, None] * stride_am
                + offs_k[None, :] * stride_ak
            )
            b_ptrs = b_ptr + (
                batch_idx_typed * stride_bb
                + offs_k[:, None] * stride_bk
                + offs_bn[None, :] * stride_bn
            )

            a = tl.load(
                a_ptrs, mask=offs_k_for_mask[None, :] < K - ki * BLOCK_SIZE_K, other=0.0
            )
            b = tl.load(
                b_ptrs, mask=offs_k_for_mask[:, None] < K - ki * BLOCK_SIZE_K, other=0.0
            )
            accumulator = tl.dot(a, b, accumulator)

        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        if C_LARGE:
            offs_cm = offs_cm.to(tl.int64)
            offs_cn = offs_cn.to(tl.int64)
        c_ptrs = (
            c_ptr
            + batch_idx_typed * stride_cb
            + stride_cm * offs_cm[:, None]
            + stride_cn * offs_cn[None, :]
        )
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)

        if c_ptr.dtype.element_ty == tl.float8e4nv:
            c = accumulator.to(tl.float8e4nv)
        elif c_ptr.dtype.element_ty == tl.bfloat16:
            c = accumulator.to(tl.bfloat16)
        elif c_ptr.dtype.element_ty == tl.float32:
            c = accumulator.to(tl.float32)
        else:
            c = accumulator.to(tl.float16)
        tl.store(c_ptrs, c, mask=c_mask)


def _bmm_batch_invariant_impl(a, b, out_dtype: torch.dtype | None = None):
    # Batched matrix multiply: (B, M, K) x (B, K, N) -> (B, M, N)
    # Process batches in parallel with our persistent kernel
    _validate_3d_bmm_inputs(a, b, "bmm_batch_invariant")

    B = a.shape[0]
    M = a.shape[1]
    K = a.shape[2]
    N = b.shape[2]
    dtype = a.dtype
    res_dtype = out_dtype or dtype
    _validate_matmul_out_dtype(dtype, res_dtype, "bmm_batch_invariant")

    c = torch.empty((B, M, N), device=a.device, dtype=res_dtype)
    if B == 0 or M == 0 or N == 0:
        return c
    if K == 0:
        c.zero_()
        return c

    NUM_SMS = get_device_core_count()

    # Use fixed kernel configuration for determinism
    configs = {
        torch.bfloat16: {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
        },
        torch.float16: {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 256,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
        },
        torch.float32: {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
        },
    }

    config = configs.get(dtype)
    if config is None:
        raise ValueError(
            f"Unsupported dtype {dtype} for bmm_batch_invariant. "
            f"Supported dtypes are: {list(configs.keys())}"
        )

    # Grid: limit by NUM_SMS for persistent kernel approach
    num_tiles_per_batch = triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(
        N, config["BLOCK_SIZE_N"]
    )
    num_tiles_total = B * num_tiles_per_batch
    grid = (min(NUM_SMS, num_tiles_total),)

    bmm_kernel_persistent[grid](
        a,
        b,
        c,  #
        B,
        M,
        N,
        K,  #
        a.stride(0),
        a.stride(1),
        a.stride(2),  #
        b.stride(0),
        b.stride(1),
        b.stride(2),  #
        c.stride(0),
        c.stride(1),
        c.stride(2),  #
        NUM_SMS=NUM_SMS,  #
        A_LARGE=_max_strided_offset(a) >= 2**31,
        B_LARGE=_max_strided_offset(b) >= 2**31,
        C_LARGE=_max_strided_offset(c) >= 2**31,
        **config,
    )

    return c


def bmm_batch_invariant(a, b, out_dtype=None, *, out=None):
    if out is not None:
        return bmm_out_batch_invariant(a, b, out=out, out_dtype=out_dtype)
    return _bmm_batch_invariant_impl(a, b, out_dtype=out_dtype)


@triton.jit
def _rms_norm_kernel(
    input_ptr,
    weight_ptr,
    output_ptr,
    input_row_stride: tl.constexpr,
    output_row_stride: tl.constexpr,
    n_cols: tl.constexpr,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Compute RMS normalization along the last dimension of a 2D tensor.
    RMS Norm: y = x / sqrt(mean(x^2) + eps) * weight
    Each block handles one row of the input tensor.
    """
    row_idx = tl.program_id(0).to(tl.int64)
    row_start_ptr = input_ptr + row_idx * input_row_stride
    output_row_start_ptr = output_ptr + row_idx * output_row_stride

    # Step 1: Compute sum of squares in float32 to avoid overflow
    sum_sq = tl.zeros([1], dtype=tl.float32)
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols

        vals = tl.load(row_start_ptr + col_idx, mask=mask, other=0.0)
        # Convert to float32 for accumulation to prevent overflow
        vals_f32 = vals.to(tl.float32)
        sq_vals = vals_f32 * vals_f32
        sum_sq += tl.sum(tl.where(mask, sq_vals, 0.0))

    # Step 2: Compute RMS (root mean square) in float32
    mean_sq = sum_sq / n_cols
    rms = tl.sqrt(mean_sq + eps)
    inv_rms = 1.0 / rms

    # Step 3: Normalize and apply weight
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols
        vals = tl.load(row_start_ptr + col_idx, mask=mask, other=0.0)
        weight = tl.load(weight_ptr + col_idx, mask=mask, other=1.0)
        # Compute in float32 then convert back to input dtype
        vals_f32 = vals.to(tl.float32)
        weight_f32 = weight.to(tl.float32)
        output_f32 = vals_f32 * inv_rms * weight_f32
        output = output_f32.to(vals.dtype)
        tl.store(output_row_start_ptr + col_idx, output, mask=mask)


def rms_norm(
    input: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """
    Compute RMS normalization using Triton kernel.

    RMS Norm normalizes the input by the root mean square and scales by weight:
    output = input / sqrt(mean(input^2) + eps) * weight

    Args:
        input: Input tensor of shape (..., hidden_size)
        weight: Weight tensor of shape (hidden_size,)
        eps: Small constant for numerical stability

    Returns:
        Tensor with RMS normalization applied along the last dimension
    """
    assert weight.dim() == 1, "Weight must be 1-dimensional"
    assert input.shape[-1] == weight.shape[0], (
        f"Input last dimension ({input.shape[-1]}) must match "
        f"weight dimension ({weight.shape[0]})"
    )

    # Flatten all dimensions except the last one
    original_shape = input.shape
    input_2d = input.reshape(-1, input.shape[-1])
    input_2d = input_2d.contiguous()
    weight = weight.contiguous()

    n_rows, n_cols = input_2d.shape

    output = torch.empty_like(input_2d)
    BLOCK_SIZE = 1024
    grid = (n_rows,)
    _rms_norm_kernel[grid](
        input_2d,
        weight,
        output,
        input_2d.stride(0),
        output.stride(0),
        n_cols,
        eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return output.reshape(original_shape)


def rms_norm_batch_invariant(
    input: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """
    Batch-invariant wrapper for RMS normalization.

    This function provides a deterministic, batch-invariant implementation
    of RMS normalization for use with the batch_invariant mode.

    Adapted from @https://github.com/vllm-project/vllm/blob/66a168a197ba214a5b70a74fa2e713c9eeb3251a/vllm/model_executor/layers/batch_invariant.py#L649

    Args:
        input: Input tensor of shape (..., hidden_size)
        weight: Weight tensor of shape (hidden_size,)
        eps: Small constant for numerical stability

    Returns:
        RMS normalized tensor
    """
    return rms_norm(input, weight, eps=eps)


@triton.jit
def _fused_add_rms_norm_kernel(
    input_ptr,
    residual_ptr,
    addend_ptr,
    weight_ptr,
    output_ptr,
    residual_out_ptr,
    input_row_stride: tl.constexpr,
    residual_row_stride: tl.constexpr,
    addend_row_stride: tl.constexpr,
    output_row_stride: tl.constexpr,
    residual_out_row_stride: tl.constexpr,
    n_cols: tl.constexpr,
    eps,
    HAS_ADDEND: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Add the residual (and an optional addend) to the input in float32, store the
    sum as the new residual, and RMS-normalize the sum.
    Each block handles one row, so a row's result does not depend on the others.
    """
    row_idx = tl.program_id(0).to(tl.int64)
    input_row = input_ptr + row_idx * input_row_stride
    residual_row = residual_ptr + row_idx * residual_row_stride
    addend_row = addend_ptr + row_idx * addend_row_stride
    output_row = output_ptr + row_idx * output_row_stride
    residual_out_row = residual_out_ptr + row_idx * residual_out_row_stride

    # Step 1: Sum in float32, store the new residual, accumulate the sum of squares
    sum_sq = tl.zeros([1], dtype=tl.float32)
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols
        vals_f32 = tl.load(input_row + col_idx, mask=mask, other=0.0).to(tl.float32)
        vals_f32 += tl.load(residual_row + col_idx, mask=mask, other=0.0).to(tl.float32)
        if HAS_ADDEND:
            vals_f32 += tl.load(addend_row + col_idx, mask=mask, other=0.0).to(
                tl.float32
            )
        tl.store(
            residual_out_row + col_idx,
            vals_f32.to(residual_out_ptr.dtype.element_ty),
            mask=mask,
        )
        sum_sq += tl.sum(tl.where(mask, vals_f32 * vals_f32, 0.0))

    # Step 2: Compute RMS (root mean square) in float32
    mean_sq = sum_sq / n_cols
    rms = tl.sqrt(mean_sq + eps)
    inv_rms = 1.0 / rms

    # Step 3: Recompute the float32 sum, normalize and apply weight
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols
        vals_f32 = tl.load(input_row + col_idx, mask=mask, other=0.0).to(tl.float32)
        vals_f32 += tl.load(residual_row + col_idx, mask=mask, other=0.0).to(tl.float32)
        if HAS_ADDEND:
            vals_f32 += tl.load(addend_row + col_idx, mask=mask, other=0.0).to(
                tl.float32
            )
        weight_f32 = tl.load(weight_ptr + col_idx, mask=mask, other=1.0).to(tl.float32)
        output_f32 = vals_f32 * inv_rms * weight_f32
        tl.store(
            output_row + col_idx,
            output_f32.to(output_ptr.dtype.element_ty),
            mask=mask,
        )


def fused_add_rms_norm_batch_invariant(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    addend: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    residual_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Batch-invariant fused residual add and RMS normalization.

    sum = input + residual (+ addend), computed in float32
    output = sum / sqrt(mean(sum^2) + eps) * weight

    Args:
        input: Input tensor of shape (..., hidden_size)
        residual: Residual tensor of the same shape
        weight: Weight tensor of shape (hidden_size,)
        eps: Small constant for numerical stability
        addend: Optional tensor of the same shape, added after the residual
        out_dtype: dtype of the output (default: input's dtype)
        residual_dtype: dtype of the new residual (default: input's dtype)

    Returns:
        (output, new residual), both of the input's shape
    """
    assert weight.dim() == 1, "Weight must be 1-dimensional"
    assert input.shape[-1] == weight.shape[0], (
        f"Input last dimension ({input.shape[-1]}) must match "
        f"weight dimension ({weight.shape[0]})"
    )
    assert residual.shape == input.shape, "Residual must match the input's shape"

    original_shape = input.shape
    input_2d = input.reshape(-1, input.shape[-1]).contiguous()
    residual_2d = residual.reshape(-1, input.shape[-1]).contiguous()
    addend_2d = (
        addend.reshape(-1, input.shape[-1]).contiguous()
        if addend is not None
        else input_2d
    )
    weight = weight.contiguous()

    n_rows, n_cols = input_2d.shape
    output = torch.empty_like(input_2d, dtype=out_dtype or input.dtype)
    residual_out = torch.empty_like(input_2d, dtype=residual_dtype or input.dtype)
    BLOCK_SIZE = 1024
    grid = (n_rows,)
    _fused_add_rms_norm_kernel[grid](
        input_2d,
        residual_2d,
        addend_2d,
        weight,
        output,
        residual_out,
        input_2d.stride(0),
        residual_2d.stride(0),
        addend_2d.stride(0),
        output.stride(0),
        residual_out.stride(0),
        n_cols,
        eps,
        HAS_ADDEND=addend is not None,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return output.reshape(original_shape), residual_out.reshape(original_shape)


_ONES_CACHE: dict[Tuple, torch.Tensor] = {}


def _get_or_make_ones(shape, device, dtype) -> torch.Tensor:
    key = (tuple(shape), device, dtype)
    t = _ONES_CACHE.get(key)
    if t is None:
        t = torch.ones(shape, device=device, dtype=dtype)
        _ONES_CACHE[key] = t
    return t


def _rms_norm_aten_compat(input, normalized_shape, weight=None, eps=None):
    if eps is None:
        eps = torch.finfo(input.dtype).eps
    if weight is None:
        weight = _get_or_make_ones(normalized_shape, input.device, input.dtype)
    assert tuple(normalized_shape) == (input.shape[-1],), (
        "rms_norm_batch_invariant only supports last-dim normalization "
        f"(got normalized_shape={tuple(normalized_shape)}, "
        f"input.shape={tuple(input.shape)})"
    )
    return rms_norm_batch_invariant(input, weight, eps=eps)


def _mm_dtype_compat(self, mat2, out_dtype):
    _validate_2d_matmul_inputs(self, mat2, "mm.dtype")
    _validate_matmul_out_dtype(self.dtype, out_dtype, "mm.dtype")
    return matmul_persistent(self.contiguous(), mat2.contiguous(), out_dtype=out_dtype)


def _mm_dtype_out_compat(self, mat2, out_dtype, *, out):
    _validate_2d_matmul_inputs(self, mat2, "mm.dtype_out")
    _validate_matmul_out_dtype(self.dtype, out_dtype, "mm.dtype_out")
    _validate_out_tensor(out, out_dtype, self.device, (self.shape[0], mat2.shape[1]))
    return _copy_to_out(
        matmul_persistent(self.contiguous(), mat2.contiguous(), out_dtype=out_dtype),
        out,
    )


def _bmm_dtype_compat(self, mat2, out_dtype):
    return _bmm_batch_invariant_impl(self, mat2, out_dtype=out_dtype)


def _bmm_dtype_out_compat(self, mat2, out_dtype, *, out):
    return bmm_out_batch_invariant(self, mat2, out=out, out_dtype=out_dtype)


_batch_invariant_LOCK = threading.RLock()
_batch_invariant_MODE = False
_batch_invariant_LIB = None
_batch_invariant_BMM_ENABLED = False


def is_batch_invariant_mode_enabled():
    return _batch_invariant_MODE


def enable_batch_invariant_mode(enable_bmm: bool = True):
    global _batch_invariant_MODE, _batch_invariant_LIB, _batch_invariant_BMM_ENABLED
    with _batch_invariant_LOCK:
        if _batch_invariant_MODE:
            return

        dispatch_key = get_dispatch_device_backend()
        lib = torch.library.Library("aten", "IMPL")
        bmm_registered = False
        try:
            if not _is_npu:
                # Register for detected device
                lib.impl("aten::mm", mm_batch_invariant, dispatch_key)
                lib.impl("aten::mm.out", mm_out_batch_invariant, dispatch_key)
                lib.impl("aten::addmm", addmm_batch_invariant, dispatch_key)
                lib.impl("aten::addmm.out", addmm_out_batch_invariant, dispatch_key)
                lib.impl(
                    "aten::_log_softmax", _log_softmax_batch_invariant, dispatch_key
                )
                lib.impl("aten::mean.dim", mean_batch_invariant, dispatch_key)
                lib.impl("aten::rms_norm", _rms_norm_aten_compat, dispatch_key)
                lib.impl("aten::mm.dtype", _mm_dtype_compat, dispatch_key)
                lib.impl("aten::mm.dtype_out", _mm_dtype_out_compat, dispatch_key)

                if enable_bmm:
                    lib.impl("aten::bmm", bmm_batch_invariant, dispatch_key)
                    lib.impl("aten::bmm.out", bmm_out_batch_invariant, dispatch_key)
                    bmm_overloads = torch.ops.aten.bmm.overloads()
                    if "dtype" in bmm_overloads:
                        lib.impl("aten::bmm.dtype", _bmm_dtype_compat, dispatch_key)
                    if "dtype_out" in bmm_overloads:
                        lib.impl(
                            "aten::bmm.dtype_out", _bmm_dtype_out_compat, dispatch_key
                        )
                    bmm_registered = True
            else:
                from sglang.srt.hardware_backend.npu.batch_invariant_ops.npu_batch_invariant_ops import (
                    npu_add_rms_norm_batch_invariant,
                    npu_fia_batch_invariant_get_max_workspace,
                    npu_fused_infer_attention_score_batch_invariant,
                    npu_log_softmax_batch_invariant,
                    npu_matmul_batch_invariant,
                    npu_mean_batch_invariant,
                    npu_mm_batch_invariant,
                )

                lib.impl("aten::mm", npu_mm_batch_invariant, dispatch_key)
                lib.impl("aten::matmul", npu_matmul_batch_invariant, dispatch_key)
                lib.impl("aten::mean.dim", npu_mean_batch_invariant, dispatch_key)
                lib.impl(
                    "aten::_log_softmax", npu_log_softmax_batch_invariant, dispatch_key
                )
                torch.ops.npu.npu_fused_infer_attention_score = (
                    npu_fused_infer_attention_score_batch_invariant
                )
                torch_npu.npu_fused_infer_attention_score = (
                    npu_fused_infer_attention_score_batch_invariant
                )
                torch_npu._npu_fused_infer_attention_score_get_max_workspace = (
                    npu_fia_batch_invariant_get_max_workspace
                )
                torch_npu.npu_add_rms_norm = npu_add_rms_norm_batch_invariant
        except Exception:
            lib._destroy()
            raise

        _batch_invariant_LIB = lib
        _batch_invariant_BMM_ENABLED = bmm_registered
        _batch_invariant_MODE = True


def disable_batch_invariant_mode():
    global _batch_invariant_MODE, _batch_invariant_LIB, _batch_invariant_BMM_ENABLED
    with _batch_invariant_LOCK:
        if _batch_invariant_LIB is not None:
            _batch_invariant_LIB._destroy()
        _batch_invariant_BMM_ENABLED = False
        _batch_invariant_MODE = False
        _batch_invariant_LIB = None


@contextlib.contextmanager
def set_batch_invariant_mode(enabled: bool = True):
    previous_mode = _batch_invariant_MODE
    previous_bmm_enabled = _batch_invariant_BMM_ENABLED
    try:
        if enabled:
            enable_batch_invariant_mode()
        else:
            disable_batch_invariant_mode()
        yield
    finally:
        if (_batch_invariant_MODE, _batch_invariant_BMM_ENABLED) != (
            previous_mode,
            previous_bmm_enabled,
        ):
            disable_batch_invariant_mode()
            if previous_mode:
                enable_batch_invariant_mode(enable_bmm=previous_bmm_enabled)


AttentionBlockSize = namedtuple("AttentionBlockSize", ["block_m", "block_n"])


def get_batch_invariant_attention_block_size() -> AttentionBlockSize:
    return AttentionBlockSize(block_m=16, block_n=16)
