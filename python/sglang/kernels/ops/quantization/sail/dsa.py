from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args


@cache_once
def per_token_quant_fp8_module(dtype):
    from sglang.kernels.jit.utils.compile.toolchain import toolkit_home

    cuda_cflags = ["--use_fast_math", "-DSGL_PER_TOKEN_QUANT_SAIL"]
    include_paths = []
    if torch.cuda.get_device_capability()[0] >= 9:
        cccl = toolkit_home() / "include" / "cccl"
        if (cccl / "cuda" / "ptx").is_file():
            cuda_cflags.append("-DSGL_PER_TOKEN_QUANT_SAIL_BULK")
            include_paths.append(str(cccl))
    args = make_cpp_args(dtype)
    return load_jit(
        "per_token_quant_fp8",
        "fast_math",
        *args,
        cuda_files=["sail/per_token_quant_fp8.cuh"],
        cuda_wrappers=[("per_token_quant_fp8", f"per_token_quant_fp8<{args}>")],
        extra_cuda_cflags=cuda_cflags,
        extra_include_paths=include_paths,
    )


@triton.jit
def _mxfp4_quant(
    x,
    packed,
    scales,
    loc,
    N: tl.constexpr,
    FLOOR_AMAX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    PAGE_SIZE: tl.constexpr = 0,
    CACHE_STRIDE: tl.constexpr = 0,
    DCP_SIZE: tl.constexpr = 1,
    DCP_RANK: tl.constexpr = 0,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.arange(0, 128)
    values = tl.load(
        x + rows[:, None].to(tl.int64) * 128 + columns[None, :], rows[:, None] < N, 0
    ).to(tl.float32)
    groups = tl.reshape(values, (BLOCK_M, 4, 32))
    amax = tl.max(tl.abs(groups), axis=2)
    if FLOOR_AMAX:
        amax = tl.maximum(amax, 1e-4)
    exponent = ((amax / 6.0).to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000
    scale = exponent.to(tl.float32, bitcast=True)
    inv = tl.where(scale == 0, 0, 1.0 / scale)
    quantized = tl.reshape(groups * inv[:, :, None], (BLOCK_M, 128))
    # Software RTNE matches the source branch; SAIL PTX support is not gated by CUDA capability.
    bits = quantized.to(tl.uint32, bitcast=True)
    exp = (bits >> 23) & 0xFF
    mantissa_orig = bits & 0x7FFFFF
    subnormal = exp < 127
    shift = tl.minimum(tl.maximum(126 - exp.to(tl.int32), 0), 31)
    mantissa_pre = 0x400000 | (mantissa_orig >> 1)
    mantissa = tl.where(subnormal, mantissa_pre >> shift, mantissa_orig)
    exp = tl.maximum(exp, 126) - 126
    m2bits = mantissa >> 21
    sticky = (mantissa & 0x1FFFFF) != 0
    sticky |= subnormal & (
        ((mantissa_orig & 1) != 0) | ((mantissa_pre & ((1 << shift) - 1)) != 0)
    )
    increment = (m2bits & 1) & (sticky | ((m2bits >> 1) & 1))
    magnitude = tl.minimum((((exp << 2) | m2bits) + increment) >> 1, 7)
    code = (((bits >> 28) & 8) | magnitude).to(tl.uint8)
    lo, hi = tl.split(tl.reshape(code, (BLOCK_M, 64, 2)))
    if PAGE_SIZE:
        slots = tl.load(loc + rows, rows < N, -1).to(tl.int64)
        valid = (rows < N) & (slots >= 0) & (slots % DCP_SIZE == DCP_RANK)
        slots //= DCP_SIZE
        pages, offsets = slots // PAGE_SIZE, slots % PAGE_SIZE
        addresses = (
            pages[:, None] * CACHE_STRIDE
            + offsets[:, None] * 64
            + tl.arange(0, 64)[None, :]
        )
        tl.store(packed + addresses, lo | (hi << 4), valid[:, None])
        addresses = (
            pages[:, None] * CACHE_STRIDE
            + PAGE_SIZE * 64
            + offsets[:, None] * 4
            + tl.arange(0, 4)[None, :]
        )
        tl.store(packed + addresses, (exponent >> 23).to(tl.uint8), valid[:, None])
    else:
        tl.store(
            packed + rows[:, None].to(tl.int64) * 64 + tl.arange(0, 64)[None, :],
            lo | (hi << 4),
            rows[:, None] < N,
        )
        sf = tl.sum((exponent >> 23) << (tl.arange(0, 4)[None, :] * 8), axis=1)
        tl.store(scales + rows, sf.to(tl.int32), rows < N)


def quantize_mxfp4(x: torch.Tensor, *, floor_amax: bool = False):
    """Share one UE8M0 scale per 32 values; 128 values yield 64 packed bytes and one int32."""
    assert x.shape[-1] == 128 and x.dtype in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    )
    shape = x.shape[:-1]
    x = x.contiguous().view(-1, 128)
    packed = torch.empty((x.shape[0], 64), dtype=torch.uint8, device=x.device)
    scales = torch.empty((x.shape[0],), dtype=torch.int32, device=x.device)
    if x.shape[0]:
        _mxfp4_quant[(triton.cdiv(x.shape[0], 8),)](
            x,
            packed,
            scales,
            None,
            x.shape[0],
            floor_amax,
            8,
        )
    return packed.view(*shape, 64).view(torch.int8), scales.view(shape)


@cache_once
def _mla_cache_module(dtype, dim_nope, dim_rope, group_size):
    if dtype != torch.bfloat16 or dim_rope not in (0, 64):
        raise ValueError("SAIL MLA JIT requires BF16 input and RoPE dimension 0 or 64")
    if (
        group_size < 16
        or group_size & (group_size - 1)
        or dim_nope <= 0
        or dim_nope % group_size
    ):
        raise ValueError(
            "SAIL MLA JIT requires a power-of-two group size >= 16 dividing NoPE"
        )
    args = make_cpp_args(dtype, dim_nope, dim_rope, group_size)
    return load_jit(
        "sail_dsa_mla_cache",
        *args,
        cuda_files=["sail/dsa_mla_cache.cuh"],
        cuda_wrappers=[("run", f"SailQuantizeMLACacheKernel<{args}>::run")],
    )


def quantize_mla_cache_separate(k_nope, k_rope, group_size=128):
    """Convert SAIL BF16 NoPE to FP8 with FP32 scales; keep BF16 RoPE, allowing empty rows and zero RoPE."""
    k_nope = k_nope.squeeze(1) if k_nope.ndim == 3 else k_nope
    if k_nope.ndim != 2:
        raise ValueError("SAIL MLA JIT requires [N, D] or [N, 1, D] NoPE input")
    rows, dim_nope = k_nope.shape
    if k_rope is None:
        k_rope = k_nope.new_empty((rows, 0))
    else:
        k_rope = k_rope.squeeze(1) if k_rope.ndim == 3 else k_rope
    if k_rope.ndim != 2:
        raise ValueError("SAIL MLA JIT requires [N, D] or [N, 1, D] RoPE input")
    k_nope, k_rope = k_nope.contiguous(), k_rope.contiguous()
    dim_rope = k_rope.shape[1]
    module = _mla_cache_module(k_nope.dtype, dim_nope, dim_rope, group_size)
    nope = torch.empty(
        (rows, dim_nope + dim_nope // group_size * 4),
        dtype=torch.uint8,
        device=k_nope.device,
    )
    rope = torch.empty((rows, dim_rope * 2), dtype=torch.uint8, device=k_nope.device)
    module.run(nope, rope, k_nope, k_rope)
    return nope.unsqueeze(1), rope.unsqueeze(1)
