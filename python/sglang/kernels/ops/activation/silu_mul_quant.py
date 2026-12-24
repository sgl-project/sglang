"""SAIL-only JIT kernels fusing SiLU, multiply and MXFP4/FP8/INT8 quantization."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.jit.utils.common import is_sail_runtime

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SAIL_ONLY_MSG = (
    "{name} requires SAIL (__ppu_sgmdf); use the generic fallback otherwise."
)

_TP_BLOCK_N_FAST = 512  # full-warp (32 threads), for H divisible by 512
_TP_BLOCK_N_MID = 256  # half-warp (16 threads), for H divisible by 256
_TP_BLOCK_N_SAFE = 128  # 1/4-warp (8 threads), for any even H
_EP_BLOCK_N = 256
_FP8_BLOCK_THREADS = 256


@cache_once
def _jit_tp_module(apply_clamp: bool, block_n: int) -> Module:
    if not is_sail_runtime():
        raise RuntimeError(_SAIL_ONLY_MSG.format(name="silu_and_mul_post_quant_mxfp4"))
    clamp_str = "true" if apply_clamp else "false"
    return load_jit(
        "silu_and_mul_post_quant_mxfp4",
        str(block_n),
        clamp_str,
        cuda_files=["sail/silu_and_mul_post_quant_mxfp4.cuh"],
        cuda_wrappers=[
            ("run", f"SiluMulMxfp4TP<{block_n},{clamp_str}>::run"),
        ],
        extra_cuda_cflags=["-use_fast_math"],
    )


def silu_and_mul_post_quant_mxfp4(
    gateup: torch.Tensor,
    swiglu_limit: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert gateup.ndim == 2, "input must be 2D (N, 2H)"
    assert gateup.dtype == torch.bfloat16, "input must be bfloat16"
    gateup = gateup.contiguous()

    N, two_H = gateup.shape
    H = two_H // 2
    assert two_H % 2 == 0, "input last dim must be even"
    assert H > 0 and H % 2 == 0, f"H must be positive and even, got H={H}"

    # Dynamic block_n: prefer largest aligned block for better warp utilization
    if H % _TP_BLOCK_N_FAST == 0:
        block_n = _TP_BLOCK_N_FAST
    elif H % _TP_BLOCK_N_MID == 0:
        block_n = _TP_BLOCK_N_MID
    else:
        block_n = _TP_BLOCK_N_SAFE

    # H_padded: H rounded up to block_n; kernel writes scale for all groups in [0, H_padded)
    H_padded = ((H + block_n - 1) // block_n) * block_n
    S_alloc = H_padded // 64
    S_valid = (H + 63) // 64

    out_quant = torch.empty((N, H // 2), dtype=torch.uint8, device=gateup.device)
    out_scale = torch.empty((S_alloc, N), dtype=torch.uint16, device=gateup.device)

    if N == 0:
        return out_quant, out_scale[:S_valid, :].t()

    apply_clamp = swiglu_limit is not None
    limit_val = float(swiglu_limit) if apply_clamp else 0.0

    module = _jit_tp_module(apply_clamp, block_n)
    module.run(gateup, out_quant, out_scale, limit_val)

    return out_quant, out_scale[:S_valid, :].t()


@cache_once
def _jit_fp8_module(apply_clamp: bool, apply_gemm1_alpha: bool) -> Module:
    if not is_sail_runtime():
        raise RuntimeError(
            _SAIL_ONLY_MSG.format(name="silu_and_mul_post_per_token_quant_fp8")
        )
    clamp_str = "true" if apply_clamp else "false"
    alpha_str = "true" if apply_gemm1_alpha else "false"
    return load_jit(
        "silu_and_mul_post_per_token_quant_fp8",
        clamp_str,
        alpha_str,
        cuda_files=["sail/silu_and_mul_post_per_token_quant_fp8.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"SiluMulFp8TP<{_FP8_BLOCK_THREADS},{clamp_str},{alpha_str}>::run",
            ),
        ],
        extra_cuda_cflags=["-use_fast_math"],
    )


def silu_and_mul_post_per_token_quant_fp8(
    gateup: torch.Tensor,
    swiglu_limit: Optional[float] = None,
    gemm1_alpha: Optional[float] = None,
    gemm1_clamp_limit: Optional[float] = None,
    eps: float = 1e-10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert gateup.ndim == 2, "input must be 2D (N, 2H)"
    assert gateup.dtype == torch.bfloat16, "input must be bfloat16"
    gateup = gateup.contiguous()

    N, two_H = gateup.shape
    H = two_H // 2
    assert two_H % 2 == 0, "input last dim must be even"
    assert H > 0 and H % 8 == 0, f"H must be positive and multiple of 8, got H={H}"

    output = torch.empty((N, H), dtype=torch.float8_e4m3fn, device=gateup.device)
    output_scale = torch.empty((N, 1), dtype=torch.float32, device=gateup.device)

    if N == 0:
        return output, output_scale

    apply_clamp = swiglu_limit is not None
    apply_gemm1_alpha = gemm1_alpha is not None
    assert not (apply_clamp and apply_gemm1_alpha), (
        "swiglu_limit (DeepSeek V4) and gemm1_alpha (oai-swiglu) are mutually exclusive"
    )
    if apply_gemm1_alpha:
        assert gemm1_clamp_limit is not None, "gemm1_alpha requires gemm1_clamp_limit"

    limit_val = float(swiglu_limit) if apply_clamp else 0.0
    alpha_val = float(gemm1_alpha) if apply_gemm1_alpha else 0.0
    clamp_val = float(gemm1_clamp_limit) if apply_gemm1_alpha else 0.0

    module = _jit_fp8_module(apply_clamp, apply_gemm1_alpha)
    module.run(
        gateup, output, output_scale, limit_val, alpha_val, clamp_val, float(eps)
    )

    return output, output_scale


@cache_once
def _jit_ep_module(apply_clamp: bool) -> Module:
    if not is_sail_runtime():
        raise RuntimeError(
            _SAIL_ONLY_MSG.format(name="silu_and_mul_masked_post_quant_mxfp4")
        )
    clamp_str = "true" if apply_clamp else "false"
    return load_jit(
        "silu_and_mul_masked_post_quant_mxfp4",
        clamp_str,
        cuda_files=["sail/silu_and_mul_masked_post_quant_mxfp4.cuh"],
        cuda_wrappers=[
            ("run", f"SiluMulMxfp4EP<{_EP_BLOCK_N},{clamp_str}>::run"),
        ],
        extra_cuda_cflags=["-use_fast_math"],
    )


def silu_and_mul_masked_post_quant_mxfp4(
    input: torch.Tensor,
    masked_m: torch.Tensor,
    swiglu_limit: Optional[float] = None,
    expected_m: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert input.ndim == 3, "input must be 3D (E, T, 2H)"
    assert input.dtype == torch.bfloat16, "input must be bfloat16"
    assert masked_m.dtype == torch.int32, "masked_m must be int32"

    E, T, two_H = input.shape
    H = two_H // 2
    assert two_H % 2 == 0, "input last dim must be even"
    assert H > 0 and H % 2 == 0, f"H must be positive and even, got H={H}"
    assert masked_m.shape == (E,), "masked_m must have one count per expert"

    # H_padded: H rounded up to block_n; kernel writes scale for all groups in [0, H_padded)
    H_padded = ((H + _EP_BLOCK_N - 1) // _EP_BLOCK_N) * _EP_BLOCK_N
    S_alloc = H_padded // 64
    S_valid = (H + 63) // 64

    out_quant = torch.empty((E, T, H // 2), dtype=torch.uint8, device=input.device)
    out_scale = torch.empty((E, S_alloc, T), dtype=torch.uint16, device=input.device)

    if E == 0 or T == 0:
        return out_quant, out_scale[:, :S_valid, :]

    apply_clamp = swiglu_limit is not None
    limit_val = float(swiglu_limit) if apply_clamp else 0.0

    max_masked_m = int(expected_m) if expected_m is not None else int(T)

    module = _jit_ep_module(apply_clamp)
    module.run(input, out_quant, out_scale, masked_m, limit_val, max_masked_m)

    return out_quant, out_scale[:, :S_valid, :]


@cache_once
def _jit_fp8_masked_module(
    apply_clamp: bool, apply_gemm1_alpha: bool, scale_ue8m0: bool
) -> Module:
    if not is_sail_runtime():
        raise RuntimeError(
            _SAIL_ONLY_MSG.format(name="silu_and_mul_masked_post_per_token_quant_fp8")
        )
    clamp_str = "true" if apply_clamp else "false"
    alpha_str = "true" if apply_gemm1_alpha else "false"
    ue8m0_str = "true" if scale_ue8m0 else "false"
    return load_jit(
        "silu_and_mul_masked_post_per_token_quant_fp8",
        clamp_str,
        alpha_str,
        ue8m0_str,
        cuda_files=["sail/silu_and_mul_masked_post_per_token_quant_fp8.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"SiluMulFp8MaskedEP<{_FP8_BLOCK_THREADS},{clamp_str},"
                f"{alpha_str},{ue8m0_str}>::run",
            ),
        ],
        extra_cuda_cflags=["-use_fast_math"],
    )


def silu_and_mul_masked_post_per_token_quant_fp8(
    input: torch.Tensor,
    masked_m: torch.Tensor,
    swiglu_limit: Optional[float] = None,
    expected_m: Optional[int] = None,
    scale_ue8m0: bool = False,
    gemm1_alpha: Optional[float] = None,
    gemm1_clamp_limit: Optional[float] = None,
    eps: float = 1e-10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert input.ndim == 3, "input must be 3D (E, T, 2H)"
    assert input.dtype == torch.bfloat16, "input must be bfloat16"
    assert masked_m.dtype == torch.int32, "masked_m must be int32"
    assert input.shape[0] == masked_m.shape[0]

    E, T, two_H = input.shape
    H = two_H // 2
    assert H > 0 and H % 8 == 0, f"H must be positive and multiple of 8, got H={H}"

    apply_clamp = swiglu_limit is not None
    apply_gemm1_alpha = gemm1_alpha is not None
    assert not (apply_clamp and apply_gemm1_alpha), (
        "swiglu_limit (DeepSeek V4) and gemm1_alpha (oai-swiglu) are mutually exclusive"
    )
    if apply_gemm1_alpha:
        assert gemm1_clamp_limit is not None, "gemm1_alpha requires gemm1_clamp_limit"

    out_quant = torch.empty((E, T, H), dtype=torch.float8_e4m3fn, device=input.device)
    out_scale = torch.empty((E, T, 1), dtype=torch.float32, device=input.device)

    if E == 0 or T == 0:
        return out_quant, out_scale

    limit_val = float(swiglu_limit) if apply_clamp else 0.0
    alpha_val = float(gemm1_alpha) if apply_gemm1_alpha else 0.0
    clamp_val = float(gemm1_clamp_limit) if apply_gemm1_alpha else 0.0

    max_masked_m = int(expected_m) if expected_m is not None else int(T)

    module = _jit_fp8_masked_module(apply_clamp, apply_gemm1_alpha, scale_ue8m0)
    module.run(
        input,
        out_quant,
        out_scale,
        masked_m,
        limit_val,
        alpha_val,
        clamp_val,
        float(eps),
        max_masked_m,
    )

    return out_quant, out_scale


# Mirrors SiluMulInt8TP: 8-element vector alignment and kMaxSmemN for 256-thread CTAs.
_INT8_MAX_HIDDEN_SIZE = 24576


def can_fuse_silu_mul_int8(hidden_size: int) -> bool:
    return hidden_size % 8 == 0 and hidden_size <= _INT8_MAX_HIDDEN_SIZE


@cache_once
def _jit_int8_module(
    apply_clamp: bool, block_threads: int, single_round: bool
) -> Module:
    if not is_sail_runtime():
        raise RuntimeError(
            _SAIL_ONLY_MSG.format(name="silu_and_mul_post_per_token_quant_int8")
        )
    clamp_str = "true" if apply_clamp else "false"
    single_str = "true" if single_round else "false"
    return load_jit(
        "silu_and_mul_post_per_token_quant_int8",
        str(block_threads),
        clamp_str,
        single_str,
        cuda_files=["sail/silu_and_mul_post_per_token_quant_int8.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"SiluMulInt8TP<{block_threads},{clamp_str},{single_str}>::run",
            ),
        ],
    )


def silu_and_mul_post_per_token_quant_int8(
    gateup: torch.Tensor,
    swiglu_limit: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """SAIL fused SwiGLU activation and dynamic per-token RNE INT8 quantization.

    Accepts contiguous 2D BF16 ``gateup`` of shape ``(N, 2H)`` with
    ``0 < H <= 24576`` and ``H % 8 == 0``. Computes
    ``(gate * __ppu_sgmdf(gate)) * up`` in FP32 without BF16 intermediate
    staging and quantizes each row to ``int8`` with IEEE-754
    round-to-nearest-even (``__float2int_rn``) and ``absmax`` floor ``1e-10``.
    """
    N, two_H = gateup.shape
    H = two_H // 2

    output = torch.empty((N, H), dtype=torch.int8, device=gateup.device)
    output_scale = torch.empty((N, 1), dtype=torch.float32, device=gateup.device)

    # Single-round register path requires H <= 8 * block_threads (measured
    # 2.24-2.27 TB/s on ZW810E); wider H stages float4 rounds in shared memory.
    if H <= 512:
        block_threads, single_round = 64, True
    elif H <= 1024:
        block_threads, single_round = 128, True
    elif H <= 2048:
        block_threads, single_round = 256, True
    else:
        block_threads, single_round = 256, False

    apply_clamp = swiglu_limit is not None
    limit_val = float(swiglu_limit) if apply_clamp else 0.0
    module = _jit_int8_module(apply_clamp, block_threads, single_round)
    module.run(gateup, output, output_scale, limit_val)
    return output, output_scale
