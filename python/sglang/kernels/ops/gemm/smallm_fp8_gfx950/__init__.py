"""gfx950 small-M W8A8 FP8 GEMM (per-token x per-channel, bf16 out) on aiter's (16, 16)-preshuffled weights.

`smallm_fp8_gemm.hip` is built with hipcc at first use and launched like smallm_moe_gfx950. On by default for the
Qwen3.5-397B AttnFP8 TP4 and TP2 projection shapes below. The MiniMax-M3.1 TP4 rows (MINIMAX_M31_SHAPES)
are looked up only with extra_shapes=True, on gfx950.
"""

import ctypes
import logging
import os
import subprocess

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils.hipcc import (
    HipKernel,
    build_gfx950_module,
    hip_version,
)

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "smallm_fp8_gemm.hip")
# (N, K) -> ((max M, n-tiles per block, k steps per wave, waves, LDS-staged activations 0/1), ...), first match wins.
# The last field is whether the activations are staged in LDS; it is independent of the M range.
# Measured faster than aiter gemm_a8w8_bpreshuffle: packed GDN in_proj, attention qkv_proj, out_proj / o_proj.
SHAPES = {
    # TP4
    (5184, 4096): ((16, 2, 8, 8, 1), (28, 2, 4, 16, 0)),
    (4608, 4096): ((16, 2, 8, 8, 1), (28, 2, 4, 16, 0)),
    (4096, 2048): ((12, 1, 8, 4, 0), (36, 1, 4, 8, 0)),
    # TP2
    (10304, 4096): ((8, 1, 16, 4, 1), (16, 4, 8, 8, 1), (32, 4, 4, 16, 0)),
    (8704, 4096): ((4, 1, 16, 4, 1), (16, 4, 8, 8, 1)),
    (4096, 4096): ((8, 1, 8, 8, 0), (16, 1, 8, 8, 1), (40, 1, 4, 16, 0)),
}
# MiniMax-M3.1 TP4 rowwise-fp8 dense projections, only where the kernel measured faster than aiter
# gemm_a8w8_bpreshuffle on MI355X: qkv + index and draft k/v stack (M 1..12), shared gate_up (M 12..16) and
# shared down (M 4). (N, K) -> ((min M, max M, n-tiles per block, k steps per wave, waves, LDS-staged
# activations 0/1), ...): a row applies for min M <= M <= max M. Any other M, and any (N, K) not listed (the
# other dense projections of the model), keeps aiter gemm_a8w8_bpreshuffle. Not merged into SHAPES: these rows
# are looked up only when the caller passes extra_shapes=True (see SGLANG_SMALLM_FP8_GEMM in
# fp8_utils._ptpc_gemm), and only on gfx950.
# Each row maps to a `SMALLM_FP8_GEMM((max M + 15) // 16, n-tiles, steps, waves, lds)` line in
# smallm_fp8_gemm.hip. The kernel has no cross-block coordination (no atomics, counters or workspace):
# every block owns disjoint output tiles and reduces over K inside the block.
MINIMAX_M31_SHAPES = {
    (2560, 6144): ((1, 8, 1, 12, 8, 1), (9, 12, 1, 8, 12, 1)),
    (1280, 6144): ((1, 8, 1, 12, 8, 1), (9, 12, 1, 8, 12, 1)),
    (1536, 6144): ((12, 16, 1, 8, 12, 1),),
    (6144, 768): ((4, 4, 2, 2, 6, 0),),
}
_mod = None
_kernels = {}
logger = logging.getLogger(__name__)


class Args(ctypes.Structure):
    _pack_ = 1
    _fields_ = [(n, ctypes.c_void_p) for n in ("x", "w", "xs", "ws", "out")] + [
        (n, ctypes.c_int32) for n in ("M", "N", "lda", "xs_stride")
    ]


def _is_gfx950() -> bool:
    hip = current_arch().hip
    return hip is not None and hip.gcn_arch == "gfx950"


def smallm_fp8_gemm_enabled() -> bool:
    global _mod
    if _mod is None:
        _mod = False
        if _is_gfx950() and hip_version() >= (7, 2, 0):
            try:
                _mod = build_gfx950_module(_SRC, "sglang_smallm_fp8_")
            except (OSError, subprocess.CalledProcessError, RuntimeError) as e:
                logger.warning("smallm_fp8_gemm disabled: %s", e)
    return _mod is not False


def smallm_fp8_gemm_config(M, N, K, extra_shapes=False):
    for max_m, *cfg in SHAPES.get((N, K), ()):
        if M <= max_m:
            return cfg
    if extra_shapes and (N, K) not in SHAPES and _is_gfx950():
        for min_m, max_m, *cfg in MINIMAX_M31_SHAPES.get((N, K), ()):
            if min_m <= M <= max_m:
                return cfg
    return None


def smallm_fp8_gemm_supported(XQ, WQ, x_scale, dtype, extra_shapes=False) -> bool:
    """XQ fp8 [M, K], WQ the (16, 16)-shuffled fp8 [N, K], fp32 x_scale [M, 1], bf16 out."""
    return (
        XQ.dim() == 2
        and XQ.dtype == WQ.dtype == torch.float8_e4m3fn
        and dtype == torch.bfloat16
        and smallm_fp8_gemm_config(XQ.shape[0], *WQ.shape, extra_shapes) is not None
        and XQ.shape[1] == WQ.shape[1]
        and XQ.stride(1) == 1
        and WQ.is_contiguous()
        and x_scale.numel() == XQ.shape[0]
        and x_scale.dtype == torch.float32
        and not torch.compiler.is_compiling()
        and smallm_fp8_gemm_enabled()
    )


def smallm_fp8_gemm(XQ, WQ, x_scale, w_scale, dtype, extra_shapes=False):
    """Drop-in for aiter gemm_a8w8_bpreshuffle where smallm_fp8_gemm_supported(); w_scale fp32 [N, 1]."""
    (M, K), N = XQ.shape, WQ.shape[0]
    nt, steps, waves, xlds = cfg = smallm_fp8_gemm_config(M, N, K, extra_shapes)
    mt = (M + 15) // 16
    kernel = _kernels.get((mt, *cfg))
    if kernel is None:
        name = f"smallm_fp8_gemm_m{mt}_n{nt}_s{steps}_w{waves}_x{xlds}"
        kernel = _kernels[(mt, *cfg)] = HipKernel(_mod, name)
    out = torch.empty(M, N, dtype=torch.bfloat16, device=XQ.device)
    xs = x_scale.view(M, -1)[:, 0]
    ptrs = (XQ, WQ, xs, w_scale.contiguous(), out)
    args = Args(*(t.data_ptr() for t in ptrs), M, N, XQ.stride(0), xs.stride(0))
    stream = torch.cuda.current_stream().cuda_stream
    kernel.launch(N // (16 * nt), args, stream, 64 * waves, M * (K + 16) * xlds)
    return out
