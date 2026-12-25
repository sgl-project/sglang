"""gfx942 BF16 lm_head for decode-sized M, bit-identical to x @ weight.T."""

import ctypes
import json
import logging
import os

import torch

from sglang.kernels.jit.utils.hipcc import HipKernel, check_hip, hip_lib
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs

_DIR = os.path.dirname(__file__)
with open(os.path.join(_DIR, "table.json")) as f:
    SHAPES = {
        tuple(int(v) for v in shape.split("x")): {
            int(m): tuple(entry) for m, entry in per_m.items()
        }
        for shape, per_m in json.load(f).items()
    }
_BLOCK = 256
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


class WideArgs(Args):
    _pack_ = 4
    _fields_ = [
        ("nb", ctypes.c_int32),
        ("inv", ctypes.c_int32),
        ("pad", ctypes.c_int32),
        ("tmp", ctypes.c_void_p),
    ]


def _ok(t, shape, device):
    return (
        tuple(t.shape) == shape
        and t.dtype == torch.bfloat16
        and t.device == device
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
    )


def try_lmhead_linear(x, weight, out=None):
    """Return x @ weight.T (in out when given) from a prebuilt kernel, or None."""
    if x.dim() != 2 or weight.dim() != 2:
        return None
    (M, K), (N, KW) = x.shape, weight.shape
    entry = SHAPES.get((N, KW), {}).get(M)
    if not (
        entry is not None
        and envs.SGLANG_ROCM_LMHEAD_GFX942.get()
        and not is_batch_invariant_mode_enabled()
        and K == KW
        and _ok(x, (M, K), weight.device)
        and _ok(weight, (N, K), weight.device)
        and (out is None or _ok(out, (M, N), weight.device))
        and not torch.compiler.is_compiling()
    ):
        return None
    co, name, rows, per_cu, *wide = entry
    fn = _fns.get(co)
    if fn is False:
        return None
    if fn is None:
        try:
            if (
                torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0]
                != "gfx942"
            ):
                _fns[co] = False
                return None
            mod = ctypes.c_void_p()
            check_hip(
                hip_lib().hipModuleLoad(
                    ctypes.byref(mod), os.path.join(_DIR, co).encode()
                ),
                "hipModuleLoad",
            )
            fn = _fns[co] = HipKernel(mod, name)
            fn.cus = torch.cuda.get_device_properties(x.device).multi_processor_count
        except (OSError, RuntimeError) as e:
            _fns[co] = False
            logger.warning("lmhead_gfx942 %s disabled: %s", co, e)
            return None
    if out is None:
        out = torch.empty(M, N, dtype=torch.bfloat16, device=x.device)
    ptrs = x.data_ptr(), weight.data_ptr(), out.data_ptr()
    if wide:
        grid, block, tmp_bytes = wide
        tmp = torch.empty(tmp_bytes, dtype=torch.uint8, device=x.device)
        args = WideArgs(*ptrs, M, 1, 65537, 0, tmp.data_ptr() or None)
    else:
        grid = fn.cus * per_cu if per_cu else (N + rows - 1) // rows
        block = _BLOCK
        args = Args(*ptrs, M)
    fn.launch(grid, args, torch.cuda.current_stream().cuda_stream, block=block)
    return out
