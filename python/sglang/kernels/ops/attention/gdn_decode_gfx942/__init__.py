"""Prebuilt gfx942 kernels: Qwen3.5 GDN packed decode, bit-identical to fla, B 1-256."""

import ctypes
import logging
import os

import torch

from sglang.kernels.jit.utils.hipcc import HipKernel, check_hip, hip_lib
from sglang.srt.environ import envs
from sglang.srt.utils import is_gfx942_supported

_DIR = os.path.dirname(os.path.abspath(__file__))
H, HV, D = 2, 8, 128
QKV_DIM = (2 * H + HV) * D
HIP_KERNELS = (
    (1, 3, "gdn_c1_f000_x24", 1, 4),
    (4, 4, "gdn_c2_f000_x408", 2, 4),
    (5, 9, "gdn_c2_f000_x152", 2, 4),
    (10, 11, "gdn_c2_f000_x408", 2, 4),
    (12, 12, "gdnw_c2_x408", 2, 16),
    (13, 22, "gdnw_c4_x3096", 4, 16),
)
HIP_CO = "gdn_decode_gfx942_hip.co"
# (min B, max B, code object, symbol, grid y, shared bytes)
KERNELS = (
    (
        4,
        16,
        "gdn_decode_gfx942_bv8.co",
        "fused_recurrent_gated_delta_rule_packed_decode_kernel",
        16,
        16,
    ),
    (17, 48, "gdn_decode_gfx942_t2_bv8.co", "gdn2", 8, 16),
    (49, 96, "gdn_decode_gfx942_t2_bv4.co", "gdn2", 16, 0),
    (97, 256, "gdn_decode_gfx942_t2_bv8.co", "gdn2", 8, 16),
)
HIP_KERNELS_BF16 = (
    (1, 4, "gdn_c1_f002_x152", 2, 4),
    (5, 18, "gdn_c2_f002_x216", 4, 4),
    (19, 30, "gdn_c2_f002_x152", 4, 4),
    (31, 36, "gdn_c4_f002_x216", 8, 4),
    (37, 44, "gdn_c2_f002_x216", 4, 4),
    (45, 56, "gdn_c4_f002_x216", 8, 4),
    (57, 80, "gdnw_c4_x3096", 8, 8),
)
HIP_CO_BF16 = "gdn_decode_gfx942_bf16_hip.co"
KERNELS_BF16 = (
    (81, 112, "gdn_decode_gfx942_bf16_t2_bv16.co", "gdn2", 4, 512),
    (113, 256, "gdn_decode_gfx942_bf16_t1_bv32.co", "gdn2", 4, 512),
)
_PTRS = ("mixed_qkv", "a", "b", "A_log", "dt_bias", "o", "h0", "ht", "indices")
_STRIDES = ("s_qkv", "s_a", "s_b", "s_h0", "s_ht")
_BUILT_STRIDES = (QKV_DIM, HV, HV, HV * D * D, HV * D * D)
_mods: dict = {}
_fns: dict = {}
_disabled = False
logger = logging.getLogger(__name__)


class ArgsBv8(ctypes.Structure):
    _pack_ = 1
    _fields_ = [(n, ctypes.c_void_p) for n in _PTRS] + [
        ("scale", ctypes.c_float),
        ("pad", ctypes.c_int32),
        ("scratch0", ctypes.c_void_p),
        ("scratch1", ctypes.c_void_p),
    ]


class ArgsHip(ctypes.Structure):
    _fields_ = (
        [
            (n, ctypes.c_void_p)
            for n in ("mixed_qkv", "a", "b", "A_log", "dt_bias", "o", "h0", "indices")
        ]
        + [("s_h0", ctypes.c_int64), ("scale", ctypes.c_float)]
        + [(n, ctypes.c_int32) for n in ("s_qkv", "s_a", "s_b", "batch", "waves")]
    )


class ArgsT2(ctypes.Structure):
    _pack_ = 1
    _fields_ = (
        [(n, ctypes.c_void_p) for n in _PTRS]
        + [("scale", ctypes.c_float)]
        + [(n, ctypes.c_int32) for n in _STRIDES]
        + [("scratch0", ctypes.c_void_p), ("scratch1", ctypes.c_void_p)]
    )


def _kernel(entry):
    global _disabled
    co, sym = entry[2], entry[3]
    fn = _fns.get((co, sym))
    if fn is None and not _disabled:
        try:
            mod = _mods.get(co)
            if mod is None:
                mod = ctypes.c_void_p()
                check_hip(
                    hip_lib().hipModuleLoad(
                        ctypes.byref(mod), os.path.join(_DIR, co).encode()
                    ),
                    f"hipModuleLoad {co}",
                )
                _mods[co] = mod
            fn = _fns[(co, sym)] = HipKernel(mod, sym)
        except Exception as e:  # noqa: BLE001
            _disabled = True
            logger.warning(f"gfx942 GDN decode code objects disabled: {e}")
    return fn


def _aligned(*ts):
    return all(t.data_ptr() % 16 == 0 for t in ts)


def try_packed_decode(
    mixed_qkv, a, b, A_log, dt_bias, scale, initial_state, out, ssm_state_indices
):
    B = mixed_qkv.shape[0]
    if initial_state.dtype == torch.bfloat16:
        hip_co, hips, tritons = HIP_CO_BF16, HIP_KERNELS_BF16, KERNELS_BF16
    else:
        hip_co, hips, tritons = HIP_CO, HIP_KERNELS, KERNELS
    hip = next((e for e in hips if e[0] <= B <= e[1]), None)
    entry = hip or next((e for e in tritons if e[0] <= B <= e[1]), None)
    s_h = initial_state.stride(0) if initial_state.dim() == 4 else 0
    if not (
        entry is not None
        and envs.SGLANG_ROCM_GDN_DECODE_GFX942.get()
        and is_gfx942_supported()
        and not torch.compiler.is_compiling()
        and mixed_qkv.dtype == a.dtype == b.dtype == out.dtype == torch.bfloat16
        and initial_state.dtype in (torch.float32, torch.bfloat16)
        and A_log.dtype == torch.float32
        and dt_bias.dtype == torch.bfloat16
        and ssm_state_indices.dtype == torch.int32
        and tuple(mixed_qkv.shape) == (B, QKV_DIM)
        and tuple(a.shape) == tuple(b.shape) == (B, HV)
        and tuple(out.shape) == (B, 1, HV, D)
        and out.is_contiguous()
        and tuple(ssm_state_indices.shape) == (B,)
        and ssm_state_indices.stride(0) == 1
        and initial_state.dim() == 4
        and tuple(initial_state.shape[1:]) == (HV, D, D)
        and tuple(initial_state.stride()[1:]) == (D * D, D, 1)
        and mixed_qkv.stride(1) == a.stride(1) == b.stride(1) == 1
        and A_log.is_contiguous()
        and dt_bias.is_contiguous()
        and _aligned(
            mixed_qkv, a, b, A_log, dt_bias, out, initial_state, ssm_state_indices
        )
    ):
        return False
    pool_bytes = initial_state.shape[0] * s_h * initial_state.element_size()
    if hip is None and pool_bytes >= 2**31:
        return False
    strides = (mixed_qkv.stride(0), a.stride(0), b.stride(0), s_h, s_h)
    if hip is not None:
        align = 16 // initial_state.element_size()
        if mixed_qkv.stride(0) % align or s_h % align:
            return False
        fn = _kernel((0, 0, hip_co, hip[2]))
        if fn is None:
            return False
        args = ArgsHip(
            mixed_qkv.data_ptr(),
            a.data_ptr(),
            b.data_ptr(),
            A_log.data_ptr(),
            dt_bias.data_ptr(),
            out.data_ptr(),
            initial_state.data_ptr(),
            ssm_state_indices.data_ptr(),
            s_h,
            float(scale),
            *strides[:3],
            B,
            hip[4],
        )
        waves = B * HV * D // (2 * hip[3])
        fn.launch(
            -(-waves // hip[4]),
            args,
            torch.cuda.current_stream().cuda_stream,
            block=64 * hip[4],
        )
        return True
    if entry[0] == 4:
        if strides != _BUILT_STRIDES:
            return False
    elif not all(
        (s % 16 == 0) == (c % 16 == 0) and (s == 1) == (c == 1)
        for s, c in zip(strides, _BUILT_STRIDES)
    ):
        return False
    fn = _kernel(entry)
    if fn is None:
        return False
    ptrs = [
        t.data_ptr()
        for t in (
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            out,
            initial_state,
            initial_state,
            ssm_state_indices,
        )
    ]
    if entry[0] == 4:
        args = ArgsBv8(*ptrs, float(scale), 0, None, None)
    else:
        args = ArgsT2(*ptrs, float(scale), *strides, None, None)
    fn.launch(
        (B * HV, entry[4]),
        args,
        torch.cuda.current_stream().cuda_stream,
        block=64,
        shared=entry[5],
    )
    return True
