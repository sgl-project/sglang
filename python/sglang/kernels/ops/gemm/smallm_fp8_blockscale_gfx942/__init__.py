"""gfx942 small-M FP8 block-scale GEMM with fused activation quant."""

import ctypes
import logging
import os

import torch

from sglang.kernels.jit.utils.hipcc import HipKernel, check_hip, hip_lib
from sglang.srt.environ import envs

_DIR = os.path.dirname(__file__)
KERNELS = {
    (4096, 1): ("smallm_fp8_bs_gfx942_k4096.co", "m3l_fx_o16_sh", 1024),
    (4096, 2): ("smallm_fp8_bs_gfx942_k4096_t2.co", "m3l_fx_o16_t2_sh", 1024),
    (3072, 1): ("smallm_fp8_bs_gfx942_k3072.co", "m3l_fx_k3072_sh", 768),
    (1536, 1): ("smallm_fp8_bs_gfx942_k1536.co", "m3l_fx_k1536_sh", 768),
}
# (N, K) -> (max M, tiles per workgroup); bit-identical and faster on MI300X
SHAPES = {
    (4096, 4096): (16, 1),
    (2048, 4096): (16, 1),
    (4096, 1536): (16, 1),
    (4096, 3072): (16, 1),
    (6144, 4096): (16, 2),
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
    if not (x.dim() == 2 and WQ.dim() == 2 and x.is_cuda):
        return None
    (M, K), N = x.shape, WQ.shape[0]
    max_m, t = SHAPES.get((N, K), (0, 1))
    if not (
        0 < M <= max_m
        and _fns.get((K, t)) is not False
        and envs.SGLANG_ROCM_SMALLM_FP8_BS.get()
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and x.stride(0) == K
        and x.data_ptr() % 16 == 0
        and WQ.dtype == torch.float8_e4m3fnuz
        and WQ.is_contiguous()
        and WQ.shape[1] == K
        and WQ.device == x.device
        and w_scale.device == x.device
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
    fn.launch(N // (16 * t), args, stream, block=KERNELS[K, t][2])
    return out
