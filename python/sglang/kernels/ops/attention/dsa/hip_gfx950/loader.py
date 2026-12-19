"""JIT build + load of the gfx950 DSA-indexer kernels, on the first gated
call -- never in a timed region or a graph capture.

A module per kernel rather than one because the flags differ per kernel: the
logits kernel wants its own -mllvm set, the qk kernel needs aiter's headers.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, Tuple

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

# The accepted configuration of each kernel.  Changing one of these means
# editing the kernel it belongs to; the sources reject any other value rather
# than mis-launching.
LOGITS_HIST_BITS = 12  # must match logits_hist_m<8, 12> and topk_transform.cuh
LOGITS_BLOCKS_PER_ROW = 48
TOPK_G = 64
# fp4_mqa_logits.cuh's histogram, and the topk_select.cuh build that reads it
FP4_LOGITS_HIST_BITS = 10


def require_gfx950() -> None:
    """Raise off gfx950. The kernels are raw gfx950 (CDNA4 MFMA, wave64), which
    the kernel registry's HIP capability cannot express, so the registered entry
    points check before they build or launch anything."""
    hip = current_arch().hip
    arch = "no HIP device" if hip is None else hip.gcn_arch
    if arch != "gfx950":
        raise RuntimeError(f"gfx950-only DSA kernel, got {arch}")


@cache_once
def topk_select_module(hist_bits: int = LOGITS_HIST_BITS) -> Module:
    """topk_select.cuh: the FP4 indexer's selector. The FP8 indexer keeps
    topk_transform.cuh, which is faster on its shapes (MI355X)."""
    # The width is a module argument as well as a -D. The -D already keys the
    # cache; the argument keeps two widths in separate modules, so their exports
    # cannot collide in one process.
    return load_jit(
        "dsa_gfx950_topk_select",
        f"hist_bits{hist_bits}",
        cuda_files=["dsa_gfx950/topk_select.cuh"],
        cuda_wrappers=[
            ("topk_transform", "TopKTransformKernel::run"),
            ("topk_from_logits", "TopKFromLogitsKernel::run"),
            ("hist_stride", "TopKHistStride::run"),
        ],
        extra_cuda_cflags=["-O3", f"-DDSA_TOPK_HIST_BITS={hist_bits}"],
    )


@cache_once
def fp4_logits_module() -> Module:
    """fp4_mqa_logits.cuh: the FP4 indexer's decode logits and their histogram."""
    return load_jit(
        "dsa_gfx950_fp4_logits",
        f"hist_bits{FP4_LOGITS_HIST_BITS}",
        cuda_files=["dsa_gfx950/fp4_mqa_logits.cuh"],
        cuda_wrappers=[("fp4_logits_hist", "Fp4LogitsHistKernel::run")],
        extra_cuda_cflags=["-O3", f"-DDSA_TOPK_HIST_BITS={FP4_LOGITS_HIST_BITS}"],
    )


@cache_once
def modules() -> Tuple[Module, Module, Module, Module]:
    """(gemv, qk, logits, topk) modules, or raise. qk goes early: it is the one
    that can fail for a reason outside this tree (a missing or stale aiter)."""
    gemv = load_jit(
        "dsa_gfx950_dual_gemv",
        cuda_files=["dsa_gfx950/dual_gemv_bf16.cuh"],
        cuda_wrappers=[("dual_gemv_bf16", "DualGemvBf16Kernel::run")],
        extra_cuda_cflags=["-O3"],
    )
    # Includes aiter's hip_reduce.h and opus.hpp, so the numeric helpers are the
    # same code aiter's own fused indexer uses. opus.hpp needs the C++20 the JIT
    # defaults already pass.
    qk = load_jit(
        "dsa_gfx950_qk",
        cuda_files=["dsa_gfx950/qk_rope_hadamard_quant.cuh"],
        cuda_wrappers=[
            (
                "indexer_qk_rope_hadamard_quant_and_cache",
                "QkRopeHadamardQuantKernel::run",
            )
        ],
        extra_cuda_cflags=["-O3", "-Wno-unused-result"],
        extra_dependencies=["aiter"],
    )
    logits = load_jit(
        "dsa_gfx950_logits",
        cuda_files=["dsa_gfx950/paged_mqa_logits.cuh"],
        cuda_wrappers=[("logits_hist", "PagedMqaLogitsKernel::run")],
        extra_cuda_cflags=[
            "-O3",
            "-fno-honor-nans",
            "-mllvm",
            "-amdgpu-mfma-vgpr-form",
            "-mllvm",
            "-amdgpu-early-inline-all=true",
            "-mllvm",
            "-amdgpu-function-calls=false",
            "-Wno-unused-result",
        ],
    )
    # The width is a module argument as well as a -D. The -D already keys the
    # cache; the argument keeps two widths in separate modules, so their exports
    # cannot collide in one process.
    topk = load_jit(
        "dsa_gfx950_topk",
        f"hist_bits{LOGITS_HIST_BITS}",
        cuda_files=["dsa_gfx950/topk_transform.cuh"],
        cuda_wrappers=[
            ("topk_transform", "TopKTransformKernel::run"),
            ("hist_stride", "TopKHistStride::run"),
        ],
        extra_cuda_cflags=["-O3", f"-DDSA_TOPK_HIST_BITS={LOGITS_HIST_BITS}"],
    )
    return gemv, qk, logits, topk


@cache_once
def modules_or_none() -> Optional[Tuple[Module, ...]]:
    """Build once; on failure log and return None. Whether the caller falls back
    or refuses is the gate's decision, so this does not claim either."""
    try:
        return modules()
    except Exception as e:  # noqa: BLE001 - a build failure must never be fatal
        logger.warning("gfx950 fused DSA indexer unavailable, build failed: %s", e)
        return None


@cache_once
def topk_select_module_or_none() -> Optional[Module]:
    """topk_select_module, or None after logging a build failure (as modules_or_none)."""
    try:
        return topk_select_module()
    except Exception as e:  # noqa: BLE001 - a build failure must never be fatal
        logger.warning("gfx950 DSA top-k unavailable, build failed: %s", e)
        return None


@cache_once
def fp4_logits_modules_or_none() -> Optional[Tuple[Module, Module]]:
    """(fp4_logits_module, the top-k build that reads its histogram), or None
    after logging a build failure."""
    try:
        return fp4_logits_module(), topk_select_module(FP4_LOGITS_HIST_BITS)
    except Exception as e:  # noqa: BLE001 - a build failure must never be fatal
        logger.warning("gfx950 FP4 DSA logits unavailable, build failed: %s", e)
        return None
