"""Prebuilt gfx942 kernels: DeepSeek-R1 decode RMSNorm + per-1x128 fp8 quant, bit-identical to aiter."""

import ctypes
import logging
import os

import torch

from sglang.kernels.jit.utils.hipcc import HipKernel, check_hip, hip_lib
from sglang.srt.environ import envs

_CO = os.path.join(os.path.dirname(__file__), "dsr1_norm_quant_gfx942.co")
HIDDEN, Q_LORA, KV_LORA = 7168, 1536, 512
QKV_LD = 2112
MAX_M = 256
_fns = {}
logger = logging.getLogger(__name__)


class ArgsNormAdd(ctypes.Structure):
    _fields_ = [
        ("q", ctypes.c_void_p),
        ("scale", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("residual_out", ctypes.c_void_p),
        ("x", ctypes.c_void_p),
        ("residual", ctypes.c_void_p),
        ("weight", ctypes.c_void_p),
        ("M", ctypes.c_int32),
        ("n", ctypes.c_int32),
        ("eps", ctypes.c_float),
        ("eps_d", ctypes.c_double),
    ]


class ArgsQKNorm(ctypes.Structure):
    _fields_ = [
        ("q", ctypes.c_void_p),
        ("scale", ctypes.c_void_p),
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


def _kernels(device):
    fns = _fns.get("k")
    if fns is None:
        try:
            arch = torch.cuda.get_device_properties(device).gcnArchName
            if arch.split(":")[0] != "gfx942":
                fns = False
            else:
                mod = ctypes.c_void_p()
                check_hip(
                    hip_lib().hipModuleLoad(ctypes.byref(mod), _CO.encode()),
                    "hipModuleLoad",
                )
                fns = {n: HipKernel(mod, n) for n in ("dnq_dsr1_a", "dnq_dsr1_b")}
        except (OSError, RuntimeError) as e:
            fns = False
            logger.warning("dsr1_norm_quant_gfx942 disabled: %s", e)
        _fns["k"] = fns
    return fns


def takes_quantized_input(proj, use_dsa):
    block = getattr(getattr(proj, "quant_method", None), "weight_block_size", None)
    return (
        not use_dsa
        and getattr(proj, "aiter_bpreshuffled", False)
        and proj.weight.dtype == torch.float8_e4m3fnuz
        and block is not None
        and list(block) == [128, 128]
    )


def _bf16(*ts):
    return all(t.dtype == torch.bfloat16 for t in ts)


def _quant_out(M, n, device):
    q = torch.empty(M, n, dtype=torch.float8_e4m3fnuz, device=device)
    scale = torch.empty(M * (n // 128), dtype=torch.float32, device=device)
    return q, scale, torch.as_strided(scale, (M, n // 128), (1, M))


def try_add_rmsnorm_quant(x, residual, weight, eps):
    """((q, scale), x + residual) like rmsnorm2d_fwd_with_add + per-1x128 quant, or None."""
    M = x.shape[0]
    if not (
        envs.SGLANG_ROCM_DSR1_NORM_QUANT_GFX942.get()
        and not torch.compiler.is_compiling()
        and 1 <= M <= MAX_M
        and x.dim() == 2
        and x.shape == (M, HIDDEN)
        and residual.shape == (M, HIDDEN)
        and weight.shape == (HIDDEN,)
        and _bf16(x, residual, weight)
        and x.is_contiguous()
        and residual.is_contiguous()
        and weight.is_contiguous()
    ):
        return None
    fns = _kernels(x.device)
    if not fns:
        return None
    q, scale, scale_view = _quant_out(M, HIDDEN, x.device)
    residual_out = torch.empty_like(x)
    args = ArgsNormAdd(
        q.data_ptr(),
        scale.data_ptr(),
        None,
        residual_out.data_ptr(),
        x.data_ptr(),
        residual.data_ptr(),
        weight.data_ptr(),
        M,
        HIDDEN,
        eps,
        eps,
    )
    stream = torch.cuda.current_stream().cuda_stream
    fns["dnq_dsr1_a"].launch((M, 1), args, stream, block=256)
    return (q, scale_view), residual_out


def try_qk_rmsnorm_quant(q, q_weight, k, k_weight, eps):
    """((q_fp8, scale), k_out) like fused_qk_rmsnorm + per-1x128 quant of q, or None."""
    M = q.shape[0]
    if not (
        envs.SGLANG_ROCM_DSR1_NORM_QUANT_GFX942.get()
        and not torch.compiler.is_compiling()
        and 1 <= M <= MAX_M
        and q.shape == (M, Q_LORA)
        and k.shape == (M, KV_LORA)
        and q.stride() == (QKV_LD, 1)
        and k.stride() == (QKV_LD, 1)
        and k.data_ptr() == q.data_ptr() + Q_LORA * q.element_size()
        and q_weight.shape == (Q_LORA,)
        and k_weight.shape == (KV_LORA,)
        and _bf16(q, k, q_weight, k_weight)
        and q_weight.is_contiguous()
        and k_weight.is_contiguous()
    ):
        return None
    fns = _kernels(q.device)
    if not fns:
        return None
    q_out, scale, scale_view = _quant_out(M, Q_LORA, q.device)
    k_out = torch.empty(M, KV_LORA, dtype=torch.bfloat16, device=q.device)
    args = ArgsQKNorm(
        q_out.data_ptr(),
        scale.data_ptr(),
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
    fns["dnq_dsr1_b"].launch((M, 2), args, stream, block=256)
    return (q_out, scale_view), k_out
