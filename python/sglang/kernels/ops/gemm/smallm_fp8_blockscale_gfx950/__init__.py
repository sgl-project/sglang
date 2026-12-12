"""gfx950 small-M FP8 block-scale GEMM with fused activation quant.

Split-K bands (SHAPES entries with a fifth field) write fp32 partials to a
workspace; a second kernel on the same stream sums them in a fixed order, so
stream order, not a cross-block fence, publishes them. The output is stable
run to run for a fixed batch, but not batch-invariant: the kernel, the split
and so the summation order depend on the M band a batch falls in. When
SGLANG_ENABLE_DETERMINISTIC_INFERENCE is set (--enable-deterministic-inference),
every M of a shape with a split-K band goes to the fallback GEMM.

Workspaces are keyed by (device, stream, N, K), so calls on two streams never
share one; calls on one stream run in order. A captured call uses the workspace
of the stream it was captured on, so graphs captured on one stream must not be
replayed concurrently on two streams. The workspace needs no initialization, so
the first call on a stream may be eager or captured.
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
    check_hip,
    hip_lib,
)
from sglang.srt.environ import envs

_SRC = os.path.join(os.path.dirname(__file__), "smallm_fp8_blockscale_gemm.hip")
# (N, K) -> (max M, N tiles/block, K steps/wave, waves[, K splits]), first match wins. K == splits * waves * steps * 64.
# K splits > 1 (split-K, grid.y = splits) is for narrow N or deep K, where N / 16 / tiles blocks would leave the GPU
# idle or each wave too much serial K. An entry of max M alone, (max M,), sends that band to the fallback GEMM.
SHAPES = {
    (128, 6144): ((96, 1, 2, 8, 6),),
    # GLM-5.3 TP4 fused q_a + kv_a (N = 2624: 164 n-tiles, 20.5 scale blocks). M 49-64: CK/Triton is as fast.
    (2624, 6144): (
        (8, 1, 6, 16),
        (32, 2, 4, 8, 3),
        (48, 2, 2, 16, 3),
        (64,),
        (96, 2, 4, 8, 3),
    ),
    # GLM-5.3 TP4 o_proj. M > 48: the bpreshuffle GEMM wins.
    (6144, 4096): ((16, 2, 8, 8), (32, 3, 4, 8, 2), (48, 3, 2, 8, 4)),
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
    _fields_ = (
        [(n, ctypes.c_void_p) for n in ("x", "w", "ws", "out")]
        + [(n, ctypes.c_int32) for n in ("M", "N", "lda")]
        + [("part", ctypes.c_void_p)]
    )


class ReduceArgs(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("part", "out")] + [
        (n, ctypes.c_int32) for n in ("MN", "KS")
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
# split-K workspaces, (device, stream, N, K) -> fp32 partials [splits * max M * N]. Calls on one stream are
# ordered, so one workspace per stream serves every layer.
_split_ws = {}
_reduce_fn = None
# (M, N, K) -> (kernel, grid.x, block, K splits, workspace size or None): the per-call setup, built once.
_plans = {}
# shapes with a split-K band: their kernel and split change with the M band, so
# they all go to the fallback GEMM under SGLANG_ENABLE_DETERMINISTIC_INFERENCE
_SPLIT_K_SHAPES = {nk for nk, bands in SHAPES.items() if any(len(b) > 4 for b in bands)}


def _config(M, N, K):
    """(N tiles/block, K steps/wave, waves, K splits) for (M, N, K), or None: the fallback GEMM."""
    if M < 1 or (
        (N, K) in _SPLIT_K_SHAPES and envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
    ):
        return None
    cfg = next((cfg for max_m, *cfg in SHAPES.get((N, K), ()) if M <= max_m), None)
    return None if not cfg else (tuple(cfg) + (1,))[:4]


def _plan(M, N, K, cfg):
    key = ((M + 15) // 16, *cfg)
    name = "smallm_fp8_bs_m{}_n{}_s{}_w{}".format(*key[:4])
    splits = cfg[3]
    fn = _fns.get(key)
    if fn is None:
        fn = _fns[key] = HipKernel(
            _mod, name + (f"_k{splits}" if splits > 1 else "")
        ).fn
    entries = [c for c in SHAPES[(N, K)] if len(c) > 1]
    max_s = max((tuple(c) + (1,))[4] for c in entries)
    size = max_s * max(c[0] for c in entries) * N if max_s > 1 else None
    return fn, N // (16 * cfg[0]), 64 * cfg[2], splits, size


def _workspace(device, stream, N, K, size):
    """This stream's split-K partials (see the module docstring)."""
    ws = _split_ws.get((device, stream, N, K))
    if ws is None:
        ws = _split_ws[(device, stream, N, K)] = torch.empty(
            size, dtype=torch.float32, device=device
        )
    return ws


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
    """Run the fused kernel, or return None for fallback."""
    global _mod, _reduce_fn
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
        and w_scale.shape
        == ((N + 127) // 128, K // 128)  # N = 2624: a partial last block
        and w_scale.is_contiguous()
        and cfg is not None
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
    plan = _plans.get((M, N, K))
    if plan is None:
        plan = _plans[(M, N, K)] = _plan(M, N, K, cfg)
    fn, grid, block, splits, size = plan
    stream = torch.cuda.current_stream().cuda_stream
    out = torch.empty(M, N, dtype=torch.bfloat16, device=x.device)
    part = _workspace(x.device, stream, N, K, size) if splits > 1 else None
    ptrs = [t.data_ptr() for t in (x, WQ, w_scale, out)]
    args = Args(*ptrs, M, N, x.stride(0), part.data_ptr() if splits > 1 else None)
    params = (ctypes.c_void_p * 1)(ctypes.addressof(args))
    hip = hip_lib()
    rc = hip.hipModuleLaunchKernel(
        fn, grid, splits, 1, block, 1, 1, 0, stream, params, None
    )
    check_hip(rc, "launch")
    if splits > 1:
        if _reduce_fn is None:
            _reduce_fn = HipKernel(_mod, "smallm_fp8_bs_reduce").fn
        rargs = ReduceArgs(part.data_ptr(), out.data_ptr(), M * N, splits)
        rparams = (ctypes.c_void_p * 1)(ctypes.addressof(rargs))
        rgrid = (M * N // 4 + 255) // 256
        rc = hip.hipModuleLaunchKernel(
            _reduce_fn, rgrid, 1, 1, 256, 1, 1, 0, stream, rparams, None
        )
    check_hip(rc, "launch")
    return out
