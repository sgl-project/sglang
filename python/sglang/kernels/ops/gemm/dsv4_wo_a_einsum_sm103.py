from __future__ import annotations

import importlib.util
import pathlib
from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi.module import Module

GROUPS, RANK, GROUP_K, SCALE_K, MAX_M = 8, 1024, 4096, 32, 128


@cache_once
def _has_deep_gemm_headers() -> bool:
    spec = importlib.util.find_spec("deep_gemm")
    if spec is None or spec.origin is None:
        return False
    inc = pathlib.Path(spec.origin).resolve().parent / "include"
    return (inc / "deep_gemm/ptx/tcgen05.cuh").is_file()


def is_wo_a_einsum_sm103_supported() -> bool:
    return current_arch().is_sm(10, 3) and _has_deep_gemm_headers()


@cache_once
def _jit_module() -> Module:
    if not current_arch().is_sm(10, 3):
        raise RuntimeError("wo_a_einsum_mxfp8_sm103 requires CUDA SM103a")
    return load_jit(
        "dsv4_wo_a_einsum_sm103",
        cuda_files=["deepseek_v4/wo_a_einsum_sm103.cuh"],
        cuda_wrappers=[("run", "wo_a_einsum_sm103_run")],
        extra_dependencies=["cutlass"],
        cuda_arch_policy="specific",
    )


def precompile_wo_a_einsum_sm103() -> None:
    """Eagerly compile and cache the SM103a JIT module before CUDA graph capture."""
    _jit_module()


def pretranspose_wo_a_weight_scales(w_sf: torch.Tensor) -> torch.Tensor:
    """Offline UTCCP pre-transpose for [8, 1024, 32] int32 weight scale factors."""
    if w_sf.shape != (GROUPS, RANK, SCALE_K) or w_sf.dtype != torch.int32:
        raise ValueError(f"Expected {(GROUPS, RANK, SCALE_K)} int32 w_sf")
    return (
        w_sf.permute(0, 2, 1)
        .reshape(GROUPS, SCALE_K, 8, 4, 32)
        .permute(0, 1, 2, 4, 3)
        .contiguous()
        .view(GROUPS, SCALE_K, RANK)
        .transpose(1, 2)
    )


@debug_kernel_api
def wo_a_einsum_mxfp8_sm103(
    o_fp8: torch.Tensor,
    o_s: torch.Tensor,
    w_fp8: torch.Tensor,
    w_sf_t: torch.Tensor,
    y_out: torch.Tensor,
    y_sf_out: torch.Tensor,
    *,
    use_pdl: bool = False,
) -> None:
    """SM103a Split-K=2 2-CTA DSMEM MXFP8 wo_a_einsum (static weights if use_pdl)."""
    _jit_module().run(o_fp8, o_s, w_fp8, w_sf_t, y_out, y_sf_out, use_pdl)
