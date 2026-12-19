"""gfx942 mHC post + pre and pre RMSNorm at hidden 4096, hc_mult 4, decode sizes."""

import ctypes
import functools
import logging
import os

import torch
from aiter.ops import mhc as _aiter_mhc

from sglang.kernels.jit.utils.hipcc import check_hip, hip_lib
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_DIR = os.path.dirname(os.path.abspath(__file__))
_H, _HC, _MIX = 4096, 4, 24
_PP_SPLIT, _PP_MAX_M = 32, 16
_PN_MAX_M, _PN_MAX_SPLIT = 64, 64
_aiter_pre_norm = _aiter_mhc.mhc_pre_big_fuse_rmsnorm


class _PostPreArgs(ctypes.Structure):
    _fields_ = [
        (n, ctypes.c_void_p)
        for n in ("out", "sqrsum", "nres", "x", "res", "fn", "post", "comb")
    ] + [("m", ctypes.c_int32), ("out_stride", ctypes.c_int32)]


class _PreNormArgs(ctypes.Structure):
    _fields_ = [
        (n, ctypes.c_void_p)
        for n in (
            "post_mix",
            "comb_mix",
            "out",
            "gout",
            "gsq",
            "scale",
            "base",
            "res",
            "nw",
        )
    ] + [
        ("m", ctypes.c_int32),
        ("n_splits", ctypes.c_int32),
        ("gout_stride", ctypes.c_int32),
        ("res_stride", ctypes.c_int32),
        ("rms_eps", ctypes.c_float),
        ("hc_pre_eps", ctypes.c_float),
        ("sk_eps", ctypes.c_float),
        ("norm_eps", ctypes.c_float),
        ("pmult", ctypes.c_float),
        ("iters", ctypes.c_int32),
    ]


@functools.cache
def _is_gfx942(device):
    return (
        torch.version.hip is not None
        and torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        == "gfx942"
    )


@functools.cache
def _kernel(co, name):
    try:
        mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
        path = os.path.join(_DIR, co)
        check_hip(hip_lib().hipModuleLoad(ctypes.byref(mod), path.encode()), co)
        check_hip(
            hip_lib().hipModuleGetFunction(ctypes.byref(fn), mod, name.encode()), name
        )
        return fn
    except (OSError, RuntimeError) as e:
        logger.warning("mhc_gfx942 %s disabled: %s", name, e)
        return None


def _launch(fn, grid, block, args, device):
    size = ctypes.c_size_t(ctypes.sizeof(args))
    extra = (ctypes.c_void_p * 5)(
        1,
        ctypes.cast(ctypes.byref(args), ctypes.c_void_p).value,
        2,
        ctypes.cast(ctypes.byref(size), ctypes.c_void_p).value,
        3,
    )
    u = ctypes.c_uint
    check_hip(
        hip_lib().hipModuleLaunchKernel(
            fn,
            u(grid[0]),
            u(grid[1]),
            u(grid[2]),
            u(block),
            u(1),
            u(1),
            u(0),
            ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream),
            None,
            ctypes.cast(extra, ctypes.c_void_p),
        ),
        "hipModuleLaunchKernel",
    )


@functools.cache
def _post_pre_config_ok(m):
    sk, _, _, tk = _aiter_mhc.get_mhc_fused_post_pre_config(m, _H)
    return sk == _PP_SPLIT and tk == 64


def post_pre_supported(layer_input, residual_in, post, comb_res_mix, fn, norm_weight):
    m = layer_input.shape[0] if layer_input.dim() == 2 else 0
    return (
        envs.SGLANG_ROCM_MHC_POST_PRE_GFX942.get()
        and norm_weight is not None
        and 1 <= m <= _PP_MAX_M
        and layer_input.shape == (m, _H)
        and residual_in.shape == (m, _HC, _H)
        and fn.shape == (_MIX, _HC * _H)
        and post.shape == (m, _HC)
        and comb_res_mix.shape == (m, _HC, _HC)
        and layer_input.dtype == torch.bfloat16
        and residual_in.dtype == torch.bfloat16
        and fn.dtype == torch.float32
        and post.dtype == torch.float32
        and comb_res_mix.dtype == torch.float32
        and layer_input.is_contiguous()
        and residual_in.is_contiguous()
        and fn.is_contiguous()
        and post.is_contiguous()
        and comb_res_mix.is_contiguous()
        and _is_gfx942(layer_input.device)
        and _post_pre_config_ok(m)
        and _kernel("post_pre.co", "glm_mhc_seamb_fpp_gfx942") is not None
    )


def mhc_fused_post_pre(
    layer_input,
    residual_in,
    post_layer_mix,
    comb_res_mix,
    fn,
    hc_scale,
    hc_base,
    rms_eps=1e-6,
    hc_pre_eps=1e-6,
    hc_sinkhorn_eps=1e-6,
    hc_post_mult_value=1.0,
    sinkhorn_repeat=20,
    norm_weight=None,
    norm_eps=1e-6,
    **kwargs,
):
    post = post_layer_mix.squeeze(-1) if post_layer_mix.dim() == 3 else post_layer_mix
    if kwargs or not post_pre_supported(
        layer_input, residual_in, post, comb_res_mix, fn, norm_weight
    ):
        return _aiter_mhc.mhc_fused_post_pre(
            layer_input,
            residual_in,
            post_layer_mix,
            comb_res_mix,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            norm_weight,
            norm_eps,
            **kwargs,
        )
    m, dev = layer_input.shape[0], layer_input.device
    gemm_out = torch.empty(_PP_SPLIT, m, 32, dtype=torch.float32, device=dev)
    sqrsum = torch.empty(_PP_SPLIT, m, dtype=torch.float32, device=dev)
    next_residual = torch.empty_like(residual_in)
    args = _PostPreArgs(
        gemm_out.data_ptr(),
        sqrsum.data_ptr(),
        next_residual.data_ptr(),
        layer_input.data_ptr(),
        residual_in.data_ptr(),
        fn.data_ptr(),
        post.data_ptr(),
        comb_res_mix.data_ptr(),
        m,
        32,
    )
    _launch(
        _kernel("post_pre.co", "glm_mhc_seamb_fpp_gfx942"),
        (1, 3, _PP_SPLIT),
        256,
        args,
        dev,
    )
    post_mix = torch.empty(m, _HC, 1, dtype=torch.float32, device=dev)
    comb_mix = torch.empty(m, _HC, _HC, dtype=torch.float32, device=dev)
    layer_input_out = torch.empty(m, _H, dtype=torch.bfloat16, device=dev)
    _aiter_mhc.mhc_pre_big_fuse_rmsnorm(
        post_mix,
        comb_mix,
        layer_input_out,
        gemm_out[:, :, :_MIX],
        sqrsum,
        hc_scale,
        hc_base,
        next_residual,
        norm_weight,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        norm_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        res_preshuffle=0,
    )
    return post_mix, comb_mix, layer_input_out, next_residual


def pre_norm_supported(
    post_mix,
    comb_mix,
    out,
    gemm_out_mul,
    gemm_out_sqrsum,
    hc_scale,
    hc_base,
    residual,
    norm_weight,
    sinkhorn_repeat,
    res_preshuffle,
):
    if not (
        envs.SGLANG_ROCM_MHC_PRE_NORM_GFX942.get()
        and not res_preshuffle
        and sinkhorn_repeat > 0
        and norm_weight is not None
        and residual.dim() == 3
        and gemm_out_mul.dim() == 3
    ):
        return False
    m, sk = residual.shape[0], gemm_out_mul.shape[0]
    f32, bf16 = torch.float32, torch.bfloat16
    return (
        1 <= m <= _PN_MAX_M
        and 1 <= sk <= _PN_MAX_SPLIT
        and residual.shape == (m, _HC, _H)
        and residual.dtype == bf16
        and residual.stride() == (_HC * _H, _H, 1)
        and gemm_out_mul.shape == (sk, m, _MIX)
        and gemm_out_mul.dtype == f32
        and gemm_out_mul.stride(2) == 1
        and gemm_out_mul.stride(1) % 4 == 0
        and gemm_out_mul.stride(1) >= _MIX
        and gemm_out_mul.stride(0) == m * gemm_out_mul.stride(1)
        and gemm_out_mul.data_ptr() % 16 == 0
        and gemm_out_sqrsum.shape == (sk, m)
        and gemm_out_sqrsum.dtype == f32
        and gemm_out_sqrsum.is_contiguous()
        and post_mix.numel() == m * _HC
        and post_mix.dtype == f32
        and post_mix.is_contiguous()
        and comb_mix.numel() == m * _HC * _HC
        and comb_mix.dtype == f32
        and comb_mix.is_contiguous()
        and out.shape == (m, _H)
        and out.dtype == bf16
        and out.is_contiguous()
        and hc_scale.numel() == 3
        and hc_scale.dtype == f32
        and hc_scale.is_contiguous()
        and hc_base.numel() == _MIX
        and hc_base.dtype == f32
        and hc_base.is_contiguous()
        and norm_weight.shape == (_H,)
        and norm_weight.dtype == bf16
        and norm_weight.is_contiguous()
        and _aiter_mhc.get_cu_num() * 4 > m
        and _is_gfx942(residual.device)
        and _kernel("pre_norm.co", "glm_mhc_bigfuse_gfx942") is not None
    )


def mhc_pre_big_fuse_rmsnorm(
    post_mix,
    comb_mix,
    out,
    gemm_out_mul,
    gemm_out_sqrsum,
    hc_scale,
    hc_base,
    residual,
    norm_weight,
    rms_eps=1e-6,
    hc_pre_eps=1e-6,
    hc_sinkhorn_eps=1e-6,
    norm_eps=1e-6,
    hc_post_mult_value=1.0,
    sinkhorn_repeat=20,
    res_preshuffle=0,
):
    if not pre_norm_supported(
        post_mix,
        comb_mix,
        out,
        gemm_out_mul,
        gemm_out_sqrsum,
        hc_scale,
        hc_base,
        residual,
        norm_weight,
        sinkhorn_repeat,
        res_preshuffle,
    ):
        return _aiter_pre_norm(
            post_mix,
            comb_mix,
            out,
            gemm_out_mul,
            gemm_out_sqrsum,
            hc_scale,
            hc_base,
            residual,
            norm_weight,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            norm_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            res_preshuffle,
        )
    m, sk = residual.shape[0], gemm_out_mul.shape[0]
    args = _PreNormArgs(
        post_mix.data_ptr(),
        comb_mix.data_ptr(),
        out.data_ptr(),
        gemm_out_mul.data_ptr(),
        gemm_out_sqrsum.data_ptr(),
        hc_scale.data_ptr(),
        hc_base.data_ptr(),
        residual.data_ptr(),
        norm_weight.data_ptr(),
        m,
        sk,
        gemm_out_mul.stride(1),
        residual.stride(0),
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        norm_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )
    _launch(
        _kernel("pre_norm.co", "glm_mhc_bigfuse_gfx942"),
        (2 * m, 1, 1),
        256,
        args,
        residual.device,
    )


def install():
    if not (torch.cuda.is_available() and _is_gfx942(torch.cuda.current_device())):
        return False
    _aiter_mhc.mhc_pre_big_fuse_rmsnorm = mhc_pre_big_fuse_rmsnorm
    return True
