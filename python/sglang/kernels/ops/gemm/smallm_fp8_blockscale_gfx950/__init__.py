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
    # Qwen3.5 / Qwen3.8-Flash-Next (TP4 & TP8)
    (5120, 4096): ((16, 1, 2, 4, 16), (32, 2, 2, 4, 16)),
    (4608, 4096): ((16, 1, 2, 4, 16), (32, 2, 2, 4, 16)),
    (4096, 2048): ((8, 1, 1, 4, 8), (16, 1, 1, 2, 16), (32, 2, 1, 4, 8)),
    (2560, 4096): ((16, 1, 1, 4, 16), (32, 2, 1, 4, 16)),
    (2304, 4096): ((16, 1, 1, 4, 16), (48, 1, 2, 4, 16)),
    (1280, 4096): ((48, 1, 1, 4, 16), (64, 1, 2, 4, 16)),
    (4096, 1024): ((16, 1, 1, 2, 8), (32, 2, 1, 2, 8)),
    (4096, 512): ((16, 1, 1, 2, 4), (64, 1, 2, 2, 4)),
    # GLM-5.3 (TP8)
    (2624, 6144): ((12, 1, 1, 6, 16),),
    (2048, 2048): ((32, 1, 1, 2, 16), (64, 1, 2, 2, 16)),
    (6144, 2048): ((16, 1, 2, 2, 16), (32, 2, 2, 2, 16)),
    (128, 6144): ((64, 1, 1, 6, 16),),
    (3072, 6144): ((16, 1, 1, 6, 16), (32, 1, 2, 8, 12)),
    (6144, 1536): ((16, 1, 2, 2, 12), (48, 2, 2, 2, 12)),
    # MiniMax-M3.1-Flash (TP4)
    (2560, 6144): ((16, 1, 1, 6, 16), (64, 1, 2, 8, 12)),
    (1536, 6144): ((32, 1, 1, 6, 16), (64, 1, 2, 8, 12)),
    (6144, 768): ((64, 1, 2, 2, 6),),
    (6144, 3072): ((12, 1, 2, 4, 12), (16, 1, 2, 6, 8), (32, 2, 2, 4, 12)),
    (2304, 6144): ((16, 1, 1, 6, 16), (64, 1, 2, 8, 12)),
}
_mod = None
_fns = {}
logger = logging.getLogger(__name__)


class Args(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("x", "w", "ws", "out")] + [
        (n, ctypes.c_int32) for n in ("M", "N", "lda")
    ]


# (N, K) -> max M at which this kernel on a bf16 input beats the bpreshuffle GEMM
# on an input its producer already quantized (fused RMSNorm or SiLU-and-mul).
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
    (2624, 6144): 4,
    (2048, 2048): 64,
    (6144, 2048): 16,
    (128, 6144): 12,
    (3072, 6144): 32,
    (6144, 1536): 24,
    (2560, 6144): 64,
    (1536, 6144): 64,
    (6144, 768): 24,
    (6144, 3072): 16,
    (2304, 6144): 64,
}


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
        and envs.SGLANG_ROCM_SMALLM_FP8_BS.get()
        and _config(M, N, K) is not None
        and M <= _BEATS_PREQUANTIZED_MAX_M.get((N, K), 0)
    )


def try_smallm_fp8_bs_linear(x, WQ, w_scale):
    """Run the fused kernel, or return None for fallback.

    Covers gfx950 only, the (N, K) of SHAPES up to their max M rows: a bf16 ``x``, an
    e4m3fn weight in aiter's ``shuffle_weight(W, (16, 16))`` layout and fp32 128x128
    block scales of ceil(N / 128) rows. Rejects every other shape, dtype and scale
    layout, an unaligned row stride or base pointer, and torch.compile tracing.
    """
    global _mod
    (M, K), N = x.shape, WQ.shape[0]
    cfg = _config(M, N, K)
    if not (
        _mod is not False
        and cfg is not None
        and envs.SGLANG_ROCM_SMALLM_FP8_BS.get()
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and WQ.dtype == torch.float8_e4m3fn
        and WQ.shape[1] == K
        and WQ.is_contiguous()
        and WQ.data_ptr() % 16 == 0
        and getattr(WQ, "is_shuffled", False)
        and w_scale.dtype == torch.float32
        # ceil: a layer fused from two checkpoint matrices can end on a partial block
        and w_scale.shape == ((N + 127) // 128, K // 128)
        and w_scale.is_contiguous()
        and not torch.compiler.is_compiling()
    ):
        return None
    if _mod is None:
        hip = current_arch().hip
        if hip is None or hip.gcn_arch != "gfx950":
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
