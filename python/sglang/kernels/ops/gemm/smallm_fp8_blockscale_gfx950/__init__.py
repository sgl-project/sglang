"""gfx950 small-M FP8 block-scale GEMM with fused activation quant."""

import ctypes
import logging
import os
import subprocess

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils.hipcc import (
    HipKernel,
    build_gfx950_module,
    check_hip,
    hip_lib,
)
from sglang.srt.environ import envs

_SRC = os.path.join(os.path.dirname(__file__), "smallm_fp8_blockscale_gemm.hip")
# (N, K) -> ((max M, M tiles/block, N tiles/block, K steps/wave, waves), ...), first match wins.
SHAPES = {
    # Qwen3.5-397B (TP2/TP4/TP8) & Qwen3-235B (TP4/TP8)
    (5120, 4096): ((16, 1, 2, 4, 16), (32, 2, 2, 4, 16)),
    (4608, 4096): ((16, 1, 2, 4, 16), (32, 2, 2, 4, 16)),
    (4096, 2048): ((8, 1, 1, 4, 8), (16, 1, 1, 2, 16), (32, 2, 1, 4, 8)),
    (2560, 4096): ((16, 1, 1, 4, 16), (32, 2, 1, 4, 16)),
    (2304, 4096): ((16, 1, 1, 4, 16), (48, 1, 2, 4, 16)),
    (1280, 4096): ((48, 1, 1, 4, 16), (64, 1, 2, 4, 16)),
    (4096, 1024): ((16, 1, 1, 2, 8), (32, 2, 1, 2, 8)),
    (4096, 512): ((16, 1, 1, 2, 4), (64, 1, 2, 2, 4)),
    # GLM-5.3-Flash (TP4 & TP8; also shares (4096, 512) above)
    (6144, 4096): ((16, 1, 2, 4, 16),),
    (4096, 3072): ((16, 1, 1, 4, 12), (32, 1, 2, 6, 8)),
    (3072, 4096): ((16, 1, 1, 4, 16), (64, 1, 2, 4, 16)),
    (4096, 1536): ((32, 1, 2, 2, 12), (64, 2, 2, 2, 12)),
    (1024, 4096): ((64, 1, 1, 4, 16),),
    # GLM-5.3 / GLM-5.2 (TP8; wq_b shares (4096, 2048) above)
    (2624, 6144): ((12, 1, 1, 6, 16),),
    (2048, 2048): ((32, 1, 1, 2, 16), (64, 1, 2, 2, 16)),
    (6144, 2048): ((16, 1, 2, 2, 16), (32, 2, 2, 2, 16)),
    (128, 6144): ((64, 1, 1, 6, 16),),
    (3072, 6144): ((16, 1, 1, 6, 16), (32, 1, 2, 8, 12)),
    (6144, 1536): ((16, 1, 2, 2, 12), (48, 2, 2, 2, 12)),
}
_mod = None
_fns = {}
logger = logging.getLogger(__name__)


class Args(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("x", "w", "ws", "out")] + [
        (n, ctypes.c_int32) for n in ("M", "N", "lda")
    ]


# (N, K) -> max M at which this kernel on a bf16 input beats the bpreshuffle GEMM
# on an input its producer already quantized (fused RMSNorm, flatten, or SiLU-and-mul).
# Measured on MI355X; re-measure when either GEMM or the shape table changes.
_BEATS_PREQUANTIZED_MAX_M = {
    (5120, 4096): 4,
    (4608, 4096): 4,
    (4096, 2048): 16,
    (2560, 4096): 12,
    (2304, 4096): 48,
    (1280, 4096): 64,
    (4096, 1024): 16,
    (4096, 512): 12,
    (6144, 4096): 16,
    (4096, 3072): 32,
    (3072, 4096): 64,
    (4096, 1536): 64,
    (1024, 4096): 64,
    (2624, 6144): 4,
    (2048, 2048): 64,
    (6144, 2048): 24,
    (128, 6144): 12,
    (3072, 6144): 32,
    (6144, 1536): 24,
}


def _is_gfx950() -> bool:
    hip = current_arch().hip
    return hip is not None and hip.gcn_arch == "gfx950"


def _config(M, N, K):
    if M <= 0:
        return None
    return next((cfg for max_m, *cfg in SHAPES.get((N, K), ()) if M <= max_m), None)


def prefers_bf16_input(M, N, K) -> bool:
    """Whether an (M, K) input to an (N, K) preshuffled weight should reach this
    kernel in bf16 rather than be quantized by its producer: the kernel takes
    it, and this pair is faster than the pre-quantized one."""
    return (
        _mod is not False
        and _is_gfx950()
        and envs.SGLANG_ROCM_SMALLM_FP8_BS.get()
        and _config(M, N, K) is not None
        and M <= _BEATS_PREQUANTIZED_MAX_M.get((N, K), 0)
    )


def try_smallm_fp8_bs_linear(x, WQ, w_scale):
    """Run the fused kernel, or return None for fallback.

    Covers gfx950 only, the (N, K) of SHAPES up to their max M rows: a finite 2D bf16
    ``x``, a 2D e4m3fn weight in aiter's ``shuffle_weight(W, (16, 16))`` layout and fp32
    128x128 block scales of ceil(N / 128) rows on the same HIP device. Rejects every
    other shape, dtype, device and scale layout, an unaligned row stride or base
    pointer, and torch.compile tracing.
    """
    global _mod
    if _mod is False or x.ndim != 2 or WQ.ndim != 2:
        return None
    (M, K), N = x.shape, WQ.shape[0]
    cfg = _config(M, N, K)
    if not (
        cfg is not None
        and envs.SGLANG_ROCM_SMALLM_FP8_BS.get()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.stride(0) <= 0x7FFFFFFF
        and x.data_ptr() % 16 == 0
        and WQ.device == x.device
        and WQ.dtype == torch.float8_e4m3fn
        and WQ.shape[1] == K
        and WQ.is_contiguous()
        and WQ.data_ptr() % 16 == 0
        and getattr(WQ, "is_shuffled", False)
        and w_scale.device == x.device
        and w_scale.dtype == torch.float32
        # ceil: a layer fused from two checkpoint matrices can end on a partial block
        and w_scale.shape == ((N + 127) // 128, K // 128)
        and w_scale.is_contiguous()
        and not torch.compiler.is_compiling()
    ):
        return None
    if _mod is None:
        if not _is_gfx950():
            _mod = False
            return None
        try:
            _mod = build_gfx950_module(_SRC, "sglang_smallm_fp8_bs_")
        except (OSError, subprocess.CalledProcessError, RuntimeError) as e:
            _mod = False
            logger.warning("smallm_fp8_bs disabled: %s", e)
            return None
    mt, nt, steps, waves = key = tuple(cfg)
    hip, fn = hip_lib(), _fns.get(key)
    if fn is None:
        fn = _fns[key] = HipKernel(
            _mod, "smallm_fp8_bs_m{}_n{}_s{}_w{}".format(*key)
        ).fn
    out = torch.empty(M, N, dtype=torch.bfloat16, device=x.device)
    args = Args(*(t.data_ptr() for t in (x, WQ, w_scale, out)), M, N, x.stride(0))
    params = (ctypes.c_void_p * 1)(ctypes.addressof(args))
    stream = torch.cuda.current_stream(x.device).cuda_stream
    grid_x = N // (16 * nt)
    grid_y = (M + 16 * mt - 1) // (16 * mt)
    block = 64 * waves
    rc = hip.hipModuleLaunchKernel(
        fn, grid_x, grid_y, 1, block, 1, 1, 0, stream, params, None
    )
    check_hip(rc, "launch")
    return out
