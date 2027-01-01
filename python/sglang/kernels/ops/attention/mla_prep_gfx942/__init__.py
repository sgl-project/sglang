"""gfx942 DeepSeek MLA decode: rope + q/k concat + fp8 KV-cache write in one launch."""

import ctypes
import functools
import logging
import os

import torch

from sglang.kernels.jit.utils.hipcc import HipKernel, check_hip, hip_lib
from sglang.srt.environ import envs

_CO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mla_prep_gfx942.co")
logger = logging.getLogger(__name__)
_P, _L = ctypes.c_void_p, ctypes.c_longlong


class Args(ctypes.Structure):
    _fields_ = [
        ("qn", _P),
        ("sqn_b", _L),
        ("sqn_h", _L),
        ("qpe", _P),
        ("sqp_b", _L),
        ("sqp_h", _L),
        ("kn", _P),
        ("skn_b", _L),
        ("kpe", _P),
        ("skp_b", _L),
        ("pos", _P),
        ("loc", _P),
        ("cos", _P),
        ("sin", _P),
        ("qo", _P),
        ("kv", _P),
        ("skv", _L),
        ("B", ctypes.c_int),
    ]


@functools.cache
def _kernel(device):
    try:
        if (
            torch.version.hip is None
            or torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
            != "gfx942"
        ):
            return None
        mod = ctypes.c_void_p()
        with torch.cuda.device(device):
            check_hip(
                hip_lib().hipModuleLoad(ctypes.byref(mod), _CO.encode()),
                "hipModuleLoad",
            )
            return HipKernel(mod, "mla_prep_gfx942")
    except (OSError, RuntimeError) as e:
        logger.warning("mla_prep_gfx942 disabled: %s", e)
        return None


def layer_supported(attn):
    rope = attn.rotary_emb
    return (
        envs.SGLANG_ROCM_MLA_PREP_GFX942.get()
        and rope is not None
        and getattr(rope, "is_neox_style", True) is False
        and getattr(rope, "cos_cache", None) is not None
        and attn.kv_cache_dtype == "fp8_e4m3"
        and attn.num_local_heads == 16
        and attn.kv_lora_rank == 512
        and attn.qk_rope_head_dim == 64
        and attn.dcp_size == 1
        and _kernel(torch.cuda.current_device()) is not None
    )


def _supported(q_nope_out, q_pe, k_nope, k_pe, kv, cos, sin, positions, loc):
    bf16 = torch.bfloat16
    dev = q_nope_out.device
    return (
        q_nope_out.is_cuda
        and all(
            t.device == dev for t in (q_pe, k_nope, k_pe, kv, cos, sin, positions, loc)
        )
        and q_nope_out.dtype == bf16
        and q_pe.dtype == bf16
        and k_nope.dtype == bf16
        and k_pe.dtype == bf16
        and cos.dtype == bf16
        and sin.dtype == bf16
        and kv.dtype in (torch.uint8, torch.float8_e4m3fnuz)
        and q_nope_out.dim() == 3
        and q_nope_out.shape[1:] == (16, 512)
        and q_pe.shape == (q_nope_out.shape[0], 16, 64)
        and k_nope.shape == (q_nope_out.shape[0], 1, 512)
        and k_pe.shape == (q_nope_out.shape[0], 1, 64)
        and kv.shape[-1] == 576
        and kv.is_contiguous()
        and q_nope_out.stride(2) == 1
        and q_pe.stride(2) == 1
        and k_nope.stride(2) == 1
        and k_pe.stride(2) == 1
        and q_nope_out.stride(0) % 8 == 0
        and q_nope_out.stride(1) % 8 == 0
        and k_nope.stride(0) % 8 == 0
        and q_pe.stride(0) % 2 == 0
        and q_pe.stride(1) % 2 == 0
        and k_pe.stride(0) % 2 == 0
        and q_nope_out.data_ptr() % 16 == 0
        and k_nope.data_ptr() % 16 == 0
        and q_pe.data_ptr() % 4 == 0
        and k_pe.data_ptr() % 4 == 0
        and cos.is_contiguous()
        and sin.is_contiguous()
        and cos.shape == sin.shape
        and cos.shape[-1] == 32
        and positions.dtype == torch.int64
        and loc.dtype == torch.int64
        and positions.shape == (q_nope_out.shape[0],)
        and loc.shape == (q_nope_out.shape[0],)
        and loc.is_contiguous()
        and positions.is_contiguous()
        and not torch.compiler.is_compiling()
    )


def try_mla_prep(q_nope_out, q_pe, k_nope, k_pe, kv, cos, sin, positions, loc):
    """q = cat(q_nope_out, rope(q_pe)) and kv[loc] = fp8(cat(k_nope, rope(k_pe))), or None."""
    if not _supported(q_nope_out, q_pe, k_nope, k_pe, kv, cos, sin, positions, loc):
        return None
    fn = _kernel(q_nope_out.device)
    if fn is None:
        return None
    B = q_nope_out.shape[0]
    q = torch.empty((B, 16, 576), dtype=torch.bfloat16, device=q_nope_out.device)
    if B == 0:
        return q
    args = Args(
        q_nope_out.data_ptr(),
        q_nope_out.stride(0),
        q_nope_out.stride(1),
        q_pe.data_ptr(),
        q_pe.stride(0),
        q_pe.stride(1),
        k_nope.data_ptr(),
        k_nope.stride(0),
        k_pe.data_ptr(),
        k_pe.stride(0),
        positions.data_ptr(),
        loc.data_ptr(),
        cos.data_ptr(),
        sin.data_ptr(),
        q.data_ptr(),
        kv.data_ptr(),
        kv.stride(0),
        B,
    )
    fn.launch((17 * B + 3) // 4, args, torch.cuda.current_stream().cuda_stream, 256)
    return q
