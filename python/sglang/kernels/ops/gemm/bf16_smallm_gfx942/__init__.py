"""gfx942 BF16 GEMM for decode-sized M; bit-identical to F.linear except REORDERED."""

import ctypes
import logging
import os

import torch

from sglang.kernels.jit.utils.hipcc import HipKernel, check_hip, hip_lib
from sglang.srt.environ import envs

_DIR = os.path.dirname(__file__)
KERNELS = {
    "a": ("bf16_gfx942_n4096_k2048_a.co", "glm_oproj_gfx942_a", 512, 512),
    "b": ("bf16_gfx942_n4096_k2048_b.co", "glm_oproj_gfx942_b", 512, 512),
    "c": ("bf16_gfx942_n4096_k2048_c.co", "glm_oproj_gfx942_c", 512, 512),
    "d": ("bf16_gfx942_n4096_k2048_d.co", "glm_oproj_gfx942_d", 512, 512),
    "r": ("bf16_gfx942_n4096_k2048_r.co", "glm_oproj_gfx942_r1", 2048, 256),
    "s": ("bf16_gfx942_n4096_k2048_r.co", "glm_oproj_gfx942_r2", 2048, 256),
    "e": ("bf16_gfx942_n6416_k4096_a.co", "glm_kda_inproj_gfx942_a", 3208, 64),
    "f": ("bf16_gfx942_n6416_k4096_b.co", "glm_kda_inproj_gfx942_b", 6416, 128),
    "g": ("bf16_gfx942_n6416_k4096_c.co", "glm_kda_inproj_gfx942_c", 3208, 128),
    "h": ("bf16_gfx942_n3336_k4096_a.co", "bf16_gfx942_n3336_k4096_a", 3584, 256),
    "i": ("bf16_gfx942_n3336_k4096_b.co", "bf16_gfx942_n3336_k4096_b", 3336, 256),
    "j": ("bf16_gfx942_n3336_k4096_c.co", "bf16_gfx942_n3336_k4096_c", 1668, 128),
}
# (N, K) -> kernel per M (index M - 1); MI300X.
SHAPES = {
    (4096, 2048): "aabcbddcdddddddd",
}
REORDERED = {
    (4096, 2048): "rs",
    (6416, 4096): "efgg",
    (3336, 4096): "hijj",
}
_fns = {}
logger = logging.getLogger(__name__)


class Args(ctypes.Structure):
    _pack_ = 4
    _fields_ = [
        ("x", ctypes.c_void_p),
        ("w", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("M", ctypes.c_int32),
    ]


def try_bf16_smallm_linear(x, weight):
    """Return F.linear(x, weight) from a prebuilt kernel, or None for fallback."""
    if not (x.dim() == 2 and x.is_cuda):
        return None
    (M, K), N = x.shape, weight.shape[0]
    table = SHAPES.get((N, weight.shape[1]))
    fast = REORDERED.get((N, weight.shape[1]))
    if fast and M <= len(fast) and envs.SGLANG_ROCM_BF16_SMALLM_GFX942_REORDERED.get():
        table = fast
    if not (
        table is not None
        and envs.SGLANG_ROCM_BF16_SMALLM_GFX942.get()
        and 1 <= M <= len(table)
        and K == weight.shape[1]
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
        and x.device == weight.device
        and not torch.compiler.is_compiling()
    ):
        return None
    key = (x.device.index, table[M - 1])
    fn = _fns.get(key)
    if fn is False:
        return None
    if fn is None:
        try:
            if (
                torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0]
                != "gfx942"
            ):
                _fns[key] = False
                return None
            co, name = KERNELS[key[1]][:2]
            mod = ctypes.c_void_p()
            with torch.cuda.device(x.device):
                check_hip(
                    hip_lib().hipModuleLoad(
                        ctypes.byref(mod), os.path.join(_DIR, co).encode()
                    ),
                    "hipModuleLoad",
                )
                fn = _fns[key] = HipKernel(mod, name)
        except (OSError, RuntimeError) as e:
            _fns[key] = False
            logger.warning("bf16_smallm_gfx942 %s disabled: %s", key[1], e)
            return None
    out = torch.empty(M, N, dtype=torch.bfloat16, device=x.device)
    args = Args(x.data_ptr(), weight.data_ptr(), out.data_ptr(), M)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    grid, block = KERNELS[key[1]][2:]
    fn.launch(grid, args, stream, block=block)
    return out
