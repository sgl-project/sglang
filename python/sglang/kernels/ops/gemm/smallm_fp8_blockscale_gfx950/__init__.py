"""gfx950 small-M FP8 block-scale GEMM with fused activation quant."""

import ctypes
import logging
import os
import subprocess
import tempfile

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils.hipcc import (
    HipKernel,
    check_hip,
    hip_lib,
    hipcc_path,
)
from sglang.srt.environ import envs

_SRC = os.path.join(os.path.dirname(__file__), "smallm_fp8_blockscale_gemm.hip")
# (N, K) -> ((max M, (M tiles/block, N tiles/block, K steps/wave, waves)), ...), first match wins.
SHAPES = {
    # Qwen3.5-397B (TP2/TP4/TP8) & Qwen3-235B (TP4/TP8)
    (5120, 4096): ((16, (1, 2, 4, 16)),),
    (4608, 4096): ((16, (1, 2, 4, 16)),),
    (4096, 2048): ((32, (1, 1, 2, 16)),),
    (2560, 4096): ((16, (1, 1, 4, 16)), (48, (1, 2, 4, 16))),
    (2304, 4096): ((16, (1, 1, 4, 16)), (48, (1, 2, 4, 16))),
    (1280, 4096): ((48, (1, 1, 4, 16)), (64, (1, 2, 4, 16))),
    (4096, 1024): ((32, (1, 1, 2, 8)),),
    (4096, 512): ((16, (1, 1, 2, 4)), (64, (1, 2, 2, 4))),
    # GLM-5.3-Flash (TP4 & TP8; also shares (4096, 512) above)
    (6144, 4096): ((16, (1, 2, 4, 16)),),
    (4096, 3072): ((16, (1, 1, 4, 12)), (32, (1, 2, 6, 8))),
    (3072, 4096): ((16, (1, 1, 4, 16)), (64, (1, 2, 4, 16))),
    (4096, 1536): ((16, (1, 1, 2, 12)), (32, (1, 2, 2, 12)), (64, (2, 2, 2, 12))),
    (1024, 4096): ((64, (1, 1, 4, 16)),),
    # GLM-5.3 / GLM-5.2 (TP8/TP4; wq_b/q_b_proj share (4096, 2048), o_proj shares (6144, 4096))
    (2624, 6144): ((8, (1, 1, 6, 16)),),
    (2048, 2048): ((32, (1, 1, 2, 16)), (64, (1, 2, 2, 16))),
    (6144, 2048): ((16, (1, 2, 2, 16)), (32, (2, 2, 2, 16))),
    (128, 6144): ((64, (1, 1, 6, 16)),),
    (3072, 6144): ((16, (1, 1, 6, 16)), (32, (1, 2, 8, 12))),
    (6144, 1536): ((16, (1, 2, 2, 12)), (32, (2, 2, 2, 12))),
}
_arch_is_gfx950: bool | None = None
_disabled = False
_co_path: str | None = None
_mods: dict[int, ctypes.c_void_p] = {}
_fns: dict[tuple[int, int, int, int, int], ctypes.c_void_p] = {}
logger = logging.getLogger(__name__)


class Args(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("x", "w", "ws", "out")] + [
        (n, ctypes.c_int32) for n in ("M", "N", "lda")
    ]


# (N, K) -> max M at which this kernel on a bf16 input beats the bpreshuffle GEMM
# on an input its producer already quantized (fused add+RMSNorm, flatten, clamp+SiLU,
# or SiLU-and-mul). Measured on MI355X with >= 1 GiB weight rotation.
_BEATS_PREQUANTIZED_MAX_M = {
    (5120, 4096): 16,
    (4608, 4096): 16,
    (4096, 2048): 24,
    (2560, 4096): 48,
    (2304, 4096): 48,
    (1280, 4096): 64,
    (4096, 1024): 16,
    (4096, 512): 12,
    (6144, 4096): 16,
    (4096, 3072): 16,
    (3072, 4096): 64,
    (4096, 1536): 64,
    (1024, 4096): 64,
    (2624, 6144): 4,
    (2048, 2048): 64,
    (6144, 2048): 32,
    (128, 6144): 64,
    (3072, 6144): 32,
    (6144, 1536): 16,
}
assert set(_BEATS_PREQUANTIZED_MAX_M) == set(SHAPES) and all(
    0 <= m <= SHAPES[k][-1][0] for k, m in _BEATS_PREQUANTIZED_MAX_M.items()
)


def _is_gfx950() -> bool:
    global _arch_is_gfx950
    if _arch_is_gfx950 is None:
        hip = current_arch().hip
        _arch_is_gfx950 = hip is not None and hip.gcn_arch == "gfx950"
    return _arch_is_gfx950


def _config(M: int, N: int, K: int):
    if M > 0:
        for max_m, cfg in SHAPES.get((N, K), ()):
            if M <= max_m:
                return cfg
    return None


def _disable(reason) -> None:
    global _disabled
    _disabled = True
    logger.warning("smallm_fp8_bs disabled: %s", reason)


def _load_fn(dev: int, cfg: tuple[int, int, int, int]):
    global _co_path
    if torch.cuda.is_current_stream_capturing():
        return None
    if not _is_gfx950():
        _disable("not a gfx950 device")
        return None
    try:
        if _co_path is None:
            co = os.path.join(tempfile.mkdtemp(prefix="sglang_smallm_fp8_bs_"), "k.co")
            subprocess.run(
                [
                    hipcc_path(),
                    "--genco",
                    "--offload-arch=gfx950",
                    "-O3",
                    "-o",
                    co,
                    _SRC,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            _co_path = co
        with torch.cuda.device(dev):
            mod = _mods.get(dev)
            if mod is None:
                mod = ctypes.c_void_p()
                check_hip(
                    hip_lib().hipModuleLoad(ctypes.byref(mod), _co_path.encode()),
                    "hipModuleLoad",
                )
                _mods[dev] = mod
            fn = HipKernel(mod, "smallm_fp8_bs_m{}_n{}_s{}_w{}".format(*cfg)).fn
            _fns[(dev, *cfg)] = fn
            return fn
    except subprocess.CalledProcessError as e:
        _disable(f"hipcc failed: {e.stderr}")
        return None
    except (OSError, RuntimeError) as e:
        _disable(e)
        return None


def prefers_bf16_input(M: int, N: int, K: int) -> bool:
    """Whether an (M, K) input to an (N, K) preshuffled weight should reach this
    kernel in bf16 rather than be quantized by its producer: the kernel takes
    it, and this pair is faster than the pre-quantized one."""
    return (
        0 < M <= _BEATS_PREQUANTIZED_MAX_M.get((N, K), 0)
        and not _disabled
        and _is_gfx950()
        and envs.SGLANG_ROCM_SMALLM_FP8_BS.get()
        and not torch.compiler.is_compiling()
    )


def try_smallm_fp8_bs_linear(x, WQ, w_scale):
    """Run the fused kernel, or return None for fallback.

    Covers gfx950 only, the (N, K) of SHAPES up to their max M rows: a 2D bf16 ``x``
    (matching ``aiter_per1x128_quant`` bit-for-bit on finite groups and canonicalizing
    non-finite outputs to quiet NaN / Inf), a 2D e4m3fn weight in aiter's
    ``shuffle_weight(W, (16, 16))`` layout and fp32 128x128 block scales of
    ceil(N / 128) rows on the same HIP device. Rejects every other shape, dtype,
    device and scale layout, an unaligned row stride or base pointer, and
    torch.compile tracing.
    """
    if _disabled or x.ndim != 2 or WQ.ndim != 2:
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
    dev = x.get_device()
    if WQ.get_device() != dev or w_scale.get_device() != dev:
        return None
    fn = _fns.get((dev, *cfg))
    if fn is None:
        fn = _load_fn(dev, cfg)
        if fn is None:
            return None
    mt, nt, steps, waves = cfg
    out = torch.empty(M, N, dtype=torch.bfloat16, device=x.device)
    args = Args(
        x.data_ptr(),
        WQ.data_ptr(),
        w_scale.data_ptr(),
        out.data_ptr(),
        M,
        N,
        x.stride(0),
    )
    params = (ctypes.c_void_p * 1)(ctypes.addressof(args))
    grid_x = N // (16 * nt)
    grid_y = (M + 16 * mt - 1) // (16 * mt)
    block = 64 * waves
    if torch.cuda.current_device() == dev:
        stream = torch.cuda.current_stream().cuda_stream
        rc = hip_lib().hipModuleLaunchKernel(
            fn, grid_x, grid_y, 1, block, 1, 1, 0, stream, params, None
        )
    else:
        with torch.cuda.device(dev):
            stream = torch.cuda.current_stream().cuda_stream
            rc = hip_lib().hipModuleLaunchKernel(
                fn, grid_x, grid_y, 1, block, 1, 1, 0, stream, params, None
            )
    check_hip(rc, "launch")
    return out
