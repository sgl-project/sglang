"""Prebuilt gfx942 kernel: GLM-5 Next DSA decode q_a / kv_a RMSNorm + per-1x128 fp8 quant of q, bit-identical to aiter."""

import ctypes
import logging
import os

import torch

from sglang.kernels.jit.utils.hipcc import HipKernel, check_hip, hip_lib
from sglang.srt.environ import envs

_CO = os.path.join(os.path.dirname(__file__), "glm5_dsa_norm_quant_gfx942.co")
Q_LORA, KV_LORA = 1536, 512
QKV_LD = Q_LORA + KV_LORA
MAX_M = 256
_fns = {}
logger = logging.getLogger(__name__)


class ArgsQKNorm(ctypes.Structure):
    _fields_ = [
        ("q", ctypes.c_void_p),
        ("scale", ctypes.c_void_p),
        ("q_out", ctypes.c_void_p),
        ("k_out", ctypes.c_void_p),
        ("qkv", ctypes.c_void_p),
        ("q_weight", ctypes.c_void_p),
        ("k_weight", ctypes.c_void_p),
        ("ld", ctypes.c_int32),
        ("M", ctypes.c_int32),
        ("nq", ctypes.c_int32),
        ("nk", ctypes.c_int32),
        ("eps", ctypes.c_float),
        ("eps_d", ctypes.c_double),
    ]


def _kernel(device):
    fn = _fns.get("k")
    if fn is None:
        try:
            arch = torch.cuda.get_device_properties(device).gcnArchName
            if arch.split(":")[0] != "gfx942":
                fn = False
            else:
                mod = ctypes.c_void_p()
                check_hip(
                    hip_lib().hipModuleLoad(ctypes.byref(mod), _CO.encode()),
                    "hipModuleLoad",
                )
                fn = HipKernel(mod, "dnq_glm_b")
        except (OSError, RuntimeError) as e:
            fn = False
            logger.warning("glm5_dsa_norm_quant_gfx942 disabled: %s", e)
        _fns["k"] = fn
    return fn


def try_qk_rmsnorm_quant(q, q_weight, k, k_weight, eps):
    """((q_fp8, scale), q_norm, k_out) like fused_qk_rmsnorm + per-1x128 quant of q, or None."""
    M = q.shape[0]
    if not (
        envs.SGLANG_ROCM_GLM5_DSA_NORM_QUANT_GFX942.get()
        and not torch.compiler.is_compiling()
        and 1 <= M <= MAX_M
        and q.shape == (M, Q_LORA)
        and k.shape == (M, KV_LORA)
        and q.stride() == (QKV_LD, 1)
        and k.stride() == (QKV_LD, 1)
        and k.data_ptr() == q.data_ptr() + Q_LORA * q.element_size()
        and q_weight.shape == (Q_LORA,)
        and k_weight.shape == (KV_LORA,)
        and all(t.dtype == torch.bfloat16 for t in (q, k, q_weight, k_weight))
        and q_weight.is_contiguous()
        and k_weight.is_contiguous()
    ):
        return None
    fn = _kernel(q.device)
    if not fn:
        return None
    q8 = torch.empty(M, Q_LORA, dtype=torch.float8_e4m3fnuz, device=q.device)
    scale = torch.empty(M * (Q_LORA // 128), dtype=torch.float32, device=q.device)
    q_out = torch.empty(M, Q_LORA, dtype=torch.bfloat16, device=q.device)
    k_out = torch.empty(M, KV_LORA, dtype=torch.bfloat16, device=q.device)
    args = ArgsQKNorm(
        q8.data_ptr(),
        scale.data_ptr(),
        q_out.data_ptr(),
        k_out.data_ptr(),
        q.data_ptr(),
        q_weight.data_ptr(),
        k_weight.data_ptr(),
        QKV_LD,
        M,
        Q_LORA,
        KV_LORA,
        eps,
        eps,
    )
    stream = torch.cuda.current_stream().cuda_stream
    fn.launch((M, 2), args, stream, block=256)
    scale_view = torch.as_strided(scale, (M, Q_LORA // 128), (1, M))
    return (q8, scale_view), q_out, k_out
