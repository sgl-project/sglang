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
# (N, K) -> (max M, N tiles/block, K steps/wave, waves), first match wins.
SHAPES = {
    (5120, 4096): ((32, 2, 4, 16),),
    (4608, 4096): ((32, 2, 4, 16),),
    (4096, 2048): ((8, 1, 4, 8), (16, 1, 2, 16), (32, 1, 4, 8)),
    (2560, 4096): ((32, 1, 4, 16),),
    (4096, 1024): ((32, 1, 2, 8),),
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
    (4096, 1024): 16,
}


def _config(M, N, K):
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


def _load() -> bool:
    """Build the gfx950 module once; False (and stay disabled) off gfx950 or on a build error."""
    global _mod
    if _mod is None:
        hip = current_arch().hip
        if hip is None or hip.gcn_arch != "gfx950":
            _mod = False
            return False
        try:
            _mod = build_gfx950_module(_SRC, "sglang_smallm_fp8_bs_")
        except (OSError, subprocess.CalledProcessError, RuntimeError) as e:
            _mod = False
            logger.warning("smallm_fp8_bs disabled: %s", e)
    return _mod is not False


def try_smallm_fp8_bs_linear(x, WQ, w_scale):
    """Run the fused kernel, or return None for fallback."""
    (M, K), N = x.shape, WQ.shape[0]
    cfg = _config(M, N, K)
    if not (
        _mod is not False
        and envs.SGLANG_ROCM_SMALLM_FP8_BS.get()
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and getattr(WQ, "is_shuffled", False)
        and w_scale.shape == (N // 128, K // 128)
        and w_scale.is_contiguous()
        and cfg is not None
        and not torch.compiler.is_compiling()
    ):
        return None
    if not _load():
        return None
    key = ((M + 15) // 16, *cfg)
    hip, fn = hip_lib(), _fns.get(key)
    if fn is None:
        fn = _fns[key] = HipKernel(
            _mod, "smallm_fp8_bs_m{}_n{}_s{}_w{}".format(*key)
        ).fn
    out = torch.empty(M, N, dtype=torch.bfloat16, device=x.device)
    args = Args(*(t.data_ptr() for t in (x, WQ, w_scale, out)), M, N, x.stride(0))
    params = (ctypes.c_void_p * 1)(ctypes.addressof(args))
    stream = torch.cuda.current_stream().cuda_stream
    grid, block = N // (16 * key[1]), 64 * key[3]
    rc = hip.hipModuleLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, stream, params, None)
    check_hip(rc, "launch")
    return out


# Split-K decode table, for GLM-5 decode (N, K) where the bpreshuffle GEMM's default tile
# puts only N / 64 workgroups on a long K loop and leaves most of the 256 CUs idle.
# (N, K) -> ((max M, (MT, NT, STEPS, ITERS, WAVES[, KSPLIT]), XLDS), ...), first match wins:
# block = NT n-tiles x MT m-tiles, WAVES waves splitting K, each ITERS x STEPS x 64 deep;
# KSPLIT > 1 (smallm_fp8_bs3_*) also splits K over KSPLIT blocks per output tile, the last
# to finish reducing the fp32 partials. A bf16 input is quantized in the kernel (as
# smallm_fp8_bs), loaded through LDS if XLDS; a producer-quantized input is used as is.
# Times: MI350X, cold weights, CK bpreshuffle default -> this table
# (benchmark/kernels/quantization/bench_smallm_fp8_blockscale_splitk.py).
SPLITK_SHAPES = {
    # DEP8 (attention TP1); M > 32 stays on CK
    (6144, 16384): (  # o_proj: 75 -> 20 us, M 32: 29 us
        (16, (1, 2, 2, 2, 8, 8), False),
        (32, (2, 2, 2, 1, 16, 8), False),
    ),
    (16384, 2048): (  # q_b_proj: 13 -> 7.9 us, M 32: 12.7 -> 9.7 us
        (16, (1, 2, 4, 1, 8), False),
        (32, (2, 2, 2, 1, 16), False),
    ),
    (512, 6144): (  # shared gate_up TP8: 29 -> 5.2 (M 16) / 7.0 (M 128) us
        (16, (1, 1, 2, 1, 8, 6), True),
        (128, (1, 2, 2, 1, 8, 6), True),
    ),
    # MLA / DSA indexer / dense MLP, both TP8 and DEP8 (bf16 input: aiter 1x128 quant +
    # GEMM [+ reduce] -> one launch; M 1-16 / 17-32 / 33-64)
    (2624, 6144): (  # fused_qkv_a: 10.5 -> 6.9 us, M 32: 12.6 -> 9.6 us
        (16, (1, 2, 2, 1, 16, 3), True),
        (32, (2, 2, 2, 1, 16, 3), False),
    ),
    (128, 6144): ((64, (1, 1, 2, 1, 8, 6), True),),  # indexer wk: 12 -> 4.1-5.2 us
    (2048, 2048): (  # q_b_proj TP8: 6.5 -> 3.2 / 3.7 / 4.1 us
        (32, (1, 1, 2, 2, 8), False),
        (64, (1, 2, 4, 1, 8), False),
    ),
    (6144, 2048): (  # o_proj TP8: 6.9 -> 4.3 / 5.5 us
        (16, (1, 2, 2, 1, 16), False),
        (32, (2, 2, 2, 1, 16), False),
    ),
    (3072, 6144): (  # dense gate_up TP8: 18 -> 7.2 / 10.4 / 14.1 us
        (16, (1, 4, 2, 1, 16, 3), True),
        (32, (1, 2, 2, 6, 8), True),
        (64, (1, 4, 2, 6, 8), False),
    ),
    (6144, 1536): (  # dense down TP8: 6.1 -> 4.2 / 5.2 us
        (16, (1, 1, 2, 3, 4), False),
        (32, (1, 4, 2, 3, 4), False),
    ),
    (6144, 256): (  # shared down TP8: 4.0 -> 2.5 / 3.0 / 3.3 us
        (32, (1, 1, 2, 1, 2), False),
        (64, (1, 2, 2, 1, 2), False),
    ),
}


class Args2(ctypes.Structure):
    _fields_ = (
        [(n, ctypes.c_void_p) for n in ("x", "w", "ws", "out", "xs")]
        + [(n, ctypes.c_int32) for n in ("M", "N", "lda", "xs_m", "xs_k")]
        + [(n, ctypes.c_void_p) for n in ("part", "cnt")]
    )


# (N, K, kernel config, M tiles) -> (fp32 partials, zeroed per-tile counters) of a "bs3"
# GEMM. The kernel re-arms each counter to 0, so one buffer serves every call (and
# every captured graph) of that shape on the stream; allocated on the first eager call.
_splitk_ws = {}


def _bs3_workspace(N, K, cfg, grid_n, grid_m, device):
    key = (device, N, K, cfg, grid_m)
    buf = _splitk_ws.get(key)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        mt, nt, _, _, _, ksplit = cfg
        tiles = grid_n * grid_m
        buf = _splitk_ws[key] = (
            torch.empty(
                tiles * ksplit * nt * mt * 256, dtype=torch.float32, device=device
            ),
            torch.zeros(tiles, dtype=torch.int32, device=device),
        )
    return buf


def _splitk_config(M, N, K):
    for max_m, cfg, xlds in SPLITK_SHAPES.get((N, K), ()):
        if M <= max_m:
            return cfg, xlds
    return None


def _run_bs2(x, x_scale, WQ, w_scale, cfg, xlds):
    """cfg: (MT, NT, STEPS, ITERS, WAVES) for smallm_fp8_bs2_*, or with a trailing
    KSPLIT for the cross-block split-K smallm_fp8_bs3_*. None if a bs3 workspace would
    have to be allocated under graph capture."""
    mt, nt, steps, iters, waves = cfg[:5]
    ksplit = cfg[5] if len(cfg) > 5 and cfg[5] > 1 else 0
    cfg = cfg if ksplit else cfg[:5]
    (M, K), N = x.shape, WQ.shape[0]
    fp8_in = x_scale is not None
    grid_n, grid_m = N // (16 * nt), (M + 16 * mt - 1) // (16 * mt)
    part = cnt = None
    if ksplit:
        ws = _bs3_workspace(N, K, cfg, grid_n, grid_m, x.device)
        if ws is None:
            return None
        part, cnt = ws[0].data_ptr(), ws[1].data_ptr()
    name = (
        "smallm_fp8_bs3_m{}_n{}_s{}_i{}_w{}_k{}_f{}"
        if ksplit
        else "smallm_fp8_bs2_m{}_n{}_s{}_i{}_w{}_f{}"
    ).format(*cfg, 1 if fp8_in else 2 if xlds else 0)
    fn = _fns.get(name)
    if fn is None:
        fn = _fns[name] = HipKernel(_mod, name).fn
    out = torch.empty(M, N, dtype=torch.bfloat16, device=x.device)
    xs = (x_scale.data_ptr(), *x_scale.stride()) if fp8_in else (None, 0, 0)
    args = Args2(
        x.data_ptr(), WQ.data_ptr(), w_scale.data_ptr(), out.data_ptr(), xs[0],
        M, N, x.stride(0), xs[1], xs[2], part, cnt,
    )  # fmt: skip
    params = (ctypes.c_void_p * 1)(ctypes.addressof(args))
    stream = torch.cuda.current_stream().cuda_stream
    rc = hip_lib().hipModuleLaunchKernel(
        fn, grid_n, grid_m, max(ksplit, 1), 64 * waves, 1, 1, 0, stream, params, None
    )
    check_hip(rc, "launch")
    return out


def try_splitk_fp8_bs_linear(x, WQ, w_scale, x_scale=None):
    """SPLITK_SHAPES GEMM of a bf16 x, or of an fp8 x with its fp32 [M, K / 128] scale
    (any strides) when x_scale is given; None for fallback."""
    (M, K), N = x.shape, WQ.shape[0]
    splitk = _splitk_config(M, N, K)
    if not (
        splitk is not None
        and _mod is not False
        and envs.SGLANG_ROCM_SMALLM_FP8_BS.get()
        and x.dtype == (torch.bfloat16 if x_scale is None else torch.float8_e4m3fn)
        and x.stride(1) == 1
        and x.stride(0) * x.element_size() % 16 == 0
        and x.data_ptr() % 16 == 0
        and (
            x_scale is None
            or (x_scale.dtype == torch.float32 and x_scale.shape == (M, K // 128))
        )
        and getattr(WQ, "is_shuffled", False)
        and WQ.is_contiguous()
        and w_scale.shape == ((N + 127) // 128, K // 128)
        and w_scale.dtype == torch.float32
        and w_scale.is_contiguous()
        and not torch.compiler.is_compiling()
    ):
        return None
    if not _load():
        return None
    return _run_bs2(x, x_scale, WQ, w_scale, *splitk)  # None: fall back
