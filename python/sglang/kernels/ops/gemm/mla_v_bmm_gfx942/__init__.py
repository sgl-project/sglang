"""gfx942 MLA v-absorb bmm of DeepSeek-V3/R1 at TP8 decode sizes (fp8 w_vc)."""

import ctypes
import functools
import logging
import os

import torch

from sglang.kernels.jit.utils.hipcc import HipKernel, check_hip, hip_lib
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs

_CO = os.path.join(os.path.dirname(__file__), "mla_v_bmm_gfx942.co")
logger = logging.getLogger(__name__)


class Args(ctypes.Structure):
    _pack_ = 4
    _fields_ = [
        ("x", ctypes.c_void_p),
        ("w", ctypes.c_void_p),
        ("ws", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("unused_0", ctypes.c_void_p),
        ("unused_1", ctypes.c_void_p),
        ("unused_2", ctypes.c_void_p),
        ("unused_3", ctypes.c_void_p),
        ("M", ctypes.c_int32),
    ]


@functools.cache
def _kernels(device):
    try:
        if (
            torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
            != "gfx942"
        ):
            return None
        mod = ctypes.c_void_p()
        with torch.cuda.device(device):
            check_hip(
                hip_lib().hipModuleLoad(ctypes.byref(mod), _CO.encode()),
                "hipModuleLoad",
            )
            names = ("fmu_dsr1_o_vq_y", "fmu_dsr1_o_vq_y_r1", "fmu_dsr1_o_vq_y64_r1")
            return {n: HipKernel(mod, n) for n in names}
    except (OSError, RuntimeError) as e:
        logger.warning("mla_v_bmm_gfx942 disabled: %s", e)
        return None


def try_mla_v_bmm(x, w, w_scale, out):
    """out = bmm(x, w.to(bf16) * w_scale) per head, or False for fallback."""
    M = x.shape[0]
    if not (
        1 <= M <= 64
        and envs.SGLANG_ROCM_MLA_V_BMM_GFX942.get()
        and not is_batch_invariant_mode_enabled()
        and x.is_cuda
        and w.device == x.device
        and out.device == x.device
        and x.dtype == torch.bfloat16
        and x.shape == (M, 16, 512)
        and x.is_contiguous()
        and w.dtype == torch.float8_e4m3fnuz
        and w.shape == (16, 512, 128)
        and w.stride() == (65536, 1, 512)
        and isinstance(w_scale, torch.Tensor)
        and w_scale.dim() == 0
        and w_scale.dtype == torch.float32
        and w_scale.device == x.device
        and out.dtype == torch.bfloat16
        and out.shape == (M, 16, 128)
        and out.is_contiguous()
        and not torch.compiler.is_compiling()
    ):
        return False
    fns = _kernels(x.device)
    if fns is None:
        return False
    name = "y" if M <= 16 else "y_r1" if M <= 48 else "y64_r1"
    fn = fns["fmu_dsr1_o_vq_" + name]
    args = Args(
        x.data_ptr(),
        w.data_ptr(),
        w_scale.data_ptr(),
        out.data_ptr(),
        None,
        None,
        None,
        None,
        M,
    )
    stream = torch.cuda.current_stream(x.device).cuda_stream
    if M <= 16:
        fn.launch(128, args, stream, block=256)
    else:
        _launch_2d(fn, (128, (M + 15) // 16), args, stream, 256)
    return True


def _launch_2d(fn, grid, args, stream, block):
    size = ctypes.c_size_t(ctypes.sizeof(args))
    extra = (ctypes.c_void_p * 5)(
        1,
        ctypes.cast(ctypes.byref(args), ctypes.c_void_p).value,
        2,
        ctypes.cast(ctypes.byref(size), ctypes.c_void_p).value,
        3,
    )
    check_hip(
        hip_lib().hipModuleLaunchKernel(
            fn.fn,
            grid[0],
            grid[1],
            1,
            block,
            1,
            1,
            0,
            ctypes.c_void_p(stream),
            None,
            ctypes.cast(extra, ctypes.c_void_p),
        ),
        "hipModuleLaunchKernel",
    )
