"""gfx942 small-M FP8 block-scale GEMM with fused activation quant."""

import ctypes
import logging
import os

import torch

from sglang.kernels.jit.utils.hipcc import HipKernel, check_hip, hip_lib
from sglang.srt.environ import envs

_DIR = os.path.dirname(__file__)
KERNELS = {
    (k, t): (
        f"smallm_fp8_bs_gfx942_k{k}" + (f"_t{t}" if t > 1 else "") + ".co",
        name + (f"_t{t}" if t > 1 else "") + "_sh_gy_pk",
        block,
    )
    for k, name, block in (
        (4096, "m3l_fx_o16", 1024),
        (3072, "m3l_fx_k3072", 768),
        (1536, "m3l_fx_k1536", 768),
    )
    for t in (1, 2, 4)
}
# (N, K) -> ((max M, tiles per workgroup), ...); bit-identical and faster on MI300X
SHAPES = {
    (4096, 4096): ((16, 1), (32, 2), (64, 4)),
    (2048, 4096): ((32, 1), (64, 2)),
    (4096, 1536): ((16, 1), (32, 2), (64, 4)),
    (4096, 3072): ((16, 1), (32, 2), (64, 4)),
    (6144, 4096): ((16, 2), (48, 4)),
}
_fns = {}
logger = logging.getLogger(__name__)


class Args(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_void_p),
        ("unused_xs", ctypes.c_void_p),
        ("unused_xs_row", ctypes.c_int64),
        ("unused_xs_col", ctypes.c_int64),
        ("w", ctypes.c_void_p),
        ("ws", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("M", ctypes.c_int32),
        ("N", ctypes.c_int32),
        ("unused_dbg", ctypes.c_void_p),
    ]


def try_smallm_fp8_bs_linear(x, WQ, w_scale):
    """Run the fused kernel on a preshuffled weight, or return None for fallback."""
    (M, K), N = x.shape, WQ.shape[0]
    t = next((t for max_m, t in SHAPES.get((N, K), ()) if 0 < M <= max_m), 0)
    if not (
        t
        and _fns.get((K, t)) is not False
        and envs.SGLANG_ROCM_SMALLM_FP8_BS.get()
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and x.stride(0) == K
        and x.data_ptr() % 16 == 0
        and WQ.dtype == torch.float8_e4m3fnuz
        and WQ.is_contiguous()
        and w_scale.dtype == torch.float32
        and w_scale.shape == (N // 128, K // 128)
        and w_scale.is_contiguous()
        and not torch.compiler.is_compiling()
    ):
        return None
    fn = _fns.get((K, t))
    if fn is None:
        co, name, _ = KERNELS[K, t]
        try:
            arch = torch.cuda.get_device_properties(x.device).gcnArchName
            if arch.split(":")[0] != "gfx942":
                _fns[K, t] = False
                return None
            mod = ctypes.c_void_p()
            path = os.path.join(_DIR, co).encode()
            check_hip(hip_lib().hipModuleLoad(ctypes.byref(mod), path), "hipModuleLoad")
            fn = _fns[K, t] = HipKernel(mod, name)
        except (OSError, RuntimeError) as e:
            _fns[K, t] = False
            logger.warning("smallm_fp8_bs_gfx942 K=%d tiles=%d disabled: %s", K, t, e)
            return None
    out = torch.empty(M, N, dtype=torch.bfloat16, device=x.device)
    args = Args(
        x.data_ptr(),
        None,
        0,
        0,
        WQ.data_ptr(),
        w_scale.data_ptr(),
        out.data_ptr(),
        M,
        N,
        None,
    )
    stream = torch.cuda.current_stream().cuda_stream
    grid = (N // (16 * t), (M + 15) // 16)
    fn.launch(grid, args, stream, block=KERNELS[K, t][2])
    return out
