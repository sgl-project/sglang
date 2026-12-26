from __future__ import annotations

import importlib.util
import logging
import pathlib
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

GROUPS, RANK, GROUP_K, SCALE_K, MAX_M = 8, 1024, 4096, 32, 128


@cache_once
def is_wo_a_einsum_sm103_supported() -> bool:
    if not current_arch().is_sm(10, 3):
        return False
    spec = importlib.util.find_spec("deep_gemm")
    if spec is None or spec.origin is None:
        return False
    inc = pathlib.Path(spec.origin).resolve().parent / "include"
    return (inc / "deep_gemm/ptx/tcgen05.cuh").is_file()


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "dsv4_wo_a_einsum_sm103",
        cuda_files=["deepseek_v4/wo_a_einsum_sm103.cuh"],
        cuda_wrappers=[("run", "wo_a_einsum_sm103_run")],
        extra_dependencies=["cutlass"],
        cuda_arch_policy="specific",
    )


@cache_once
def precompile_wo_a_einsum_sm103() -> bool:
    try:
        _jit_module()
    except Exception:
        logger.warning(
            "SM103 wo_a einsum JIT compilation failed. Falling back to DeepGEMM.",
            exc_info=True,
        )
        return False
    return True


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


def _ok_fp8(t: torch.Tensor, shape: tuple[int, int, int]) -> bool:
    s0, s1, s2 = t.stride()
    return (
        t.shape == shape
        and t.dtype == torch.float8_e4m3fn
        and s2 == 1
        and s0 > 0
        and s1 >= GROUP_K
        and ((s0 | s1 | t.data_ptr()) & 15) == 0
    )


def can_use_wo_a_einsum_sm103(
    o_fp8: torch.Tensor,
    o_s: torch.Tensor,
    w_fp8: torch.Tensor,
    w_sf_t: Optional[torch.Tensor],
    y_out: torch.Tensor,
    y_sf_out: torch.Tensor,
) -> bool:
    if w_sf_t is None or not o_fp8.is_cuda or o_fp8.ndim != 3:
        return False
    m, dev = o_fp8.shape[0], o_fp8.device
    if not (
        1 <= m <= MAX_M
        and all(t.device == dev for t in (o_s, w_fp8, w_sf_t, y_out, y_sf_out))
        and _ok_fp8(o_fp8, (m, GROUPS, GROUP_K))
        and _ok_fp8(w_fp8, (GROUPS, RANK, GROUP_K))
        and o_s.shape == (m, GROUPS, SCALE_K)
        and o_s.dtype == torch.int32
        and w_sf_t.shape == (GROUPS, RANK, SCALE_K)
        and w_sf_t.dtype == torch.int32
        and y_out.shape == (m, GROUPS * RANK)
        and y_out.dtype == torch.float8_e4m3fn
        and y_out.is_contiguous()
        and (y_out.data_ptr() & 15) == 0
        and y_sf_out.shape == (1, 64, 32, 4)
        and y_sf_out.dtype == torch.int32
        and y_sf_out.is_contiguous()
    ):
        return False
    os0, os1, os2 = o_s.stride()
    ws0, ws1, ws2 = w_sf_t.stride()
    return (
        os0 == 1
        and min(os1, os2) >= m
        and ((os1 | os2) & 3) == 0
        and (o_s.data_ptr() & 15) == 0
        and ws1 == 1
        and ws2 >= RANK
        and ws0 >= SCALE_K * ws2
        and ((ws0 | ws2) & 3) == 0
        and (w_sf_t.data_ptr() & 15) == 0
    )


@register_custom_op(mutates_args=["y_out", "y_sf_out"])
def _wo_a_einsum_mxfp8_sm103_op(
    o_fp8: torch.Tensor,
    o_s: torch.Tensor,
    w_fp8: torch.Tensor,
    w_sf_t: torch.Tensor,
    y_out: torch.Tensor,
    y_sf_out: torch.Tensor,
    use_pdl: bool,
) -> None:
    _jit_module().run(o_fp8, o_s, w_fp8, w_sf_t, y_out, y_sf_out, use_pdl)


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
    _wo_a_einsum_mxfp8_sm103_op(o_fp8, o_s, w_fp8, w_sf_t, y_out, y_sf_out, use_pdl)
