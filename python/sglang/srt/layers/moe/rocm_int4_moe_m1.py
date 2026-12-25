"""Kimi K2.x int4 W4A16 MoE, one token, gfx942 (SGLANG_ROCM_INT4_MOE_M1=0: off)."""

import ctypes
import os
from typing import Optional

import torch

from sglang.srt.utils import is_gfx942_supported

_E, _H, _TOPK, _G = 384, 7168, 8, 32
_KERNELS = {256: "int4_moe_m1_i256", 512: "int4_moe_m1_i512"}
_SLOTS = 8200 + 16 * 304 + 16
_CO = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "rocm_kernels",
    "int4_w4a16_moe_m1_gfx942.co",
)

_state = {}


def _enabled() -> bool:
    if os.environ.get("SGLANG_ROCM_INT4_MOE_M1", "1") == "0":
        return False
    if "ok" not in _state:
        _state["ok"] = is_gfx942_supported() and os.path.exists(_CO)
    return _state["ok"]


def _hip():
    if "hip" not in _state:
        libs = sorted(
            {ln.split()[-1] for ln in open("/proc/self/maps") if "libamdhip64" in ln}
        )
        hip = ctypes.CDLL(libs[0])
        hip.hipModuleLoad.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        hip.hipModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        hip.hipModuleLaunchKernel.argtypes = (
            [ctypes.c_void_p]
            + [ctypes.c_uint] * 6
            + [
                ctypes.c_uint,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
            ]
        )
        _state["hip"] = hip
    return _state["hip"]


def _functions(device: torch.device):
    key = ("fn", device.index)
    if key not in _state:
        hip = _hip()
        mod = ctypes.c_void_p()
        with torch.cuda.device(device):
            if hip.hipModuleLoad(ctypes.byref(mod), _CO.encode()) != 0:
                raise RuntimeError(f"hipModuleLoad failed for {_CO}")
        fns = {}
        for inter, name in _KERNELS.items():
            fn = ctypes.c_void_p()
            if hip.hipModuleGetFunction(ctypes.byref(fn), mod, name.encode()) != 0:
                raise RuntimeError(f"kernel {name} not found in {_CO}")
            fns[inter] = fn
        _state[key] = (mod, fns)
    return _state[key][1]


def _buffers(device: torch.device, stream: int, inter: int):
    key = ("buf", device.index, stream, inter)
    if key not in _state:
        act = torch.zeros(_TOPK * 512 * 2, dtype=torch.int16, device=device)
        slot = torch.zeros(_SLOTS, dtype=torch.int32, device=device)
        _state[key] = (act, slot)
    return _state[key]


def maybe_int4_moe_m1(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w1_scale: Optional[torch.Tensor],
    w2_scale: Optional[torch.Tensor],
    inplace: bool,
) -> Optional[torch.Tensor]:
    """Run the single-kernel path and return the output, or None if it does not apply."""
    if not _enabled():
        return None
    if (
        hidden_states.dim() != 2
        or hidden_states.shape[0] != 1
        or hidden_states.shape[1] != _H
    ):
        return None
    inter = w2.shape[-1] * 2
    if inter not in _KERNELS or w1_scale is None or w2_scale is None:
        return None
    if not (
        hidden_states.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
        and w1.dtype == torch.uint8
        and tuple(w1.shape) == (_E, 2 * inter, _H // 2)
        and w1.is_contiguous()
        and w1_scale.dtype == torch.bfloat16
        and tuple(w1_scale.shape) == (_E, 2 * inter, _H // _G)
        and w1_scale.is_contiguous()
        and w2.dtype == torch.uint8
        and tuple(w2.shape) == (_E, _H, inter // 2)
        and w2.is_contiguous()
        and w2_scale.dtype == torch.bfloat16
        and tuple(w2_scale.shape) == (_E, _H, inter // _G)
        and w2_scale.is_contiguous()
        and tuple(topk_ids.shape) == (1, _TOPK)
        and topk_ids.dtype in (torch.int32, torch.int64)
        and tuple(topk_weights.shape) == (1, _TOPK)
        and topk_weights.dtype == torch.float32
        and topk_weights.is_contiguous()
    ):
        return None
    device = hidden_states.device
    stream = torch.cuda.current_stream(device).cuda_stream
    fn = _functions(device)[inter]
    act, slot = _buffers(device, stream, inter)
    ids = topk_ids
    if ids.dtype != torch.int32 or not ids.is_contiguous():
        ids = ids.to(torch.int32).contiguous()
    out = hidden_states if inplace else torch.empty_like(hidden_states)
    args = [
        hidden_states,
        w1,
        w1_scale,
        ids,
        act,
        w2,
        w2_scale,
        topk_weights,
        out,
        slot,
    ]
    vals = [ctypes.c_void_p(t.data_ptr()) for t in args]
    ptrs = (ctypes.c_void_p * len(vals))(
        *[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in vals]
    )
    if inplace:
        # Blocks write out while others still read x: read from a private copy.
        x = hidden_states.clone()
        vals[0] = ctypes.c_void_p(x.data_ptr())
        ptrs[0] = ctypes.cast(ctypes.byref(vals[0]), ctypes.c_void_p)
    r = _hip().hipModuleLaunchKernel(
        fn,
        304 if inter == 512 else 256,
        1,
        1,
        512,
        1,
        1,
        0,
        ctypes.c_void_p(stream),
        ptrs,
        None,
    )
    if r != 0:
        raise RuntimeError(f"hipModuleLaunchKernel failed: {r}")
    return out
