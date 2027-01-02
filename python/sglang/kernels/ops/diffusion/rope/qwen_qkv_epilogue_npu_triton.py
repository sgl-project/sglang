# SPDX-License-Identifier: Apache-2.0
"""Persistent Ascend NPU Triton kernel for fused Qwen-Image QKV epilogue.

Fuses image and text per-head Q/K RMSNorm, interleaved complex RoPE, and
``[text, image]`` joint Q/K/V buffer packing from dense or strided packed-QKV
views in a single launch. ``joint_v`` is copied bit-exact.
"""

from __future__ import annotations

import functools
import math

import torch
from torch import Tensor
from torch.utils._python_dispatch import _get_current_dispatch_mode

try:
    import torch_npu
except ImportError:
    torch_npu = None

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

# Plain ND ACL storage formats safe for raw Triton pointer arithmetic.
_ACL_PLAIN_ND_FORMATS = frozenset({0, 2, 30})
_PLAIN_TENSORS = (Tensor, torch.nn.Parameter)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_HEAD_DIM = 128
_HALF_DIM = _HEAD_DIM // 2
_BLOCK_H = 8

_NPU_TRITON_READY = False
_WARMED_SPECS: set[tuple[torch.dtype, int]] = set()


def _has_npu_triton_backend() -> bool:
    global _NPU_TRITON_READY
    if _NPU_TRITON_READY:
        return True
    if triton is None or torch_npu is None:
        return False
    try:
        target = triton.runtime.driver.active.get_current_target()
    except Exception:
        return False
    if target.backend == "npu":
        _NPU_TRITON_READY = True
        return True
    return False


def _npu_device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.npu.current_device()


@functools.lru_cache(maxsize=8)
def _npu_vector_core_count(device_index: int) -> int:
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(device_index)
        nvc = int(props["num_vectorcore"])
        if nvc > 0:
            return nvc
    except Exception:
        pass
    return 40


def _is_plain_npu_nd(tensor: Tensor) -> bool:
    return torch_npu.get_npu_format(tensor) in _ACL_PLAIN_ND_FORMATS


def _valid_qkv_tensor(
    tensor: Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    expected_shape: tuple[int, int, int, int],
) -> bool:
    return (
        type(tensor) in _PLAIN_TENSORS
        and tensor.device == device
        and tensor.dtype == dtype
        and not (torch.is_grad_enabled() and tensor.requires_grad)
        and tensor.ndim == 4
        and tuple(tensor.shape) == expected_shape
        and tensor.numel() > 0
        and tensor.stride(-1) == 1
        and tensor.stride(-2) == _HEAD_DIM
        and _is_plain_npu_nd(tensor)
    )


def _valid_weight_tensor(
    tensor: Tensor, *, device: torch.device, dtype: torch.dtype
) -> bool:
    return (
        type(tensor) in _PLAIN_TENSORS
        and tensor.device == device
        and tensor.dtype == dtype
        and not (torch.is_grad_enabled() and tensor.requires_grad)
        and tensor.shape == (_HEAD_DIM,)
        and tensor.is_contiguous()
        and _is_plain_npu_nd(tensor)
    )


def _valid_cache_tensor(
    tensor: Tensor, *, device: torch.device, min_tokens: int
) -> bool:
    return (
        type(tensor) in _PLAIN_TENSORS
        and tensor.device == device
        and tensor.dtype == torch.float32
        and not (torch.is_grad_enabled() and tensor.requires_grad)
        and tensor.ndim == 2
        and tensor.shape[1] == _HEAD_DIM
        and tensor.shape[0] >= min_tokens
        and tensor.stride(-1) == 1
        and _is_plain_npu_nd(tensor)
    )


def _is_valid_eps(eps: float) -> bool:
    return (
        isinstance(eps, (int, float))
        and not isinstance(eps, bool)
        and math.isfinite(eps)
        and eps > 0.0
    )


def can_use_qwen_qkv_epilogue_npu(
    img_q: Tensor,
    img_k: Tensor,
    img_v: Tensor,
    txt_q: Tensor,
    txt_k: Tensor,
    txt_v: Tensor,
    img_q_weight: Tensor,
    img_k_weight: Tensor,
    txt_q_weight: Tensor,
    txt_k_weight: Tensor,
    img_cache: Tensor,
    txt_cache: Tensor,
    img_eps: float = 1e-6,
    txt_eps: float = 1e-6,
) -> bool:
    if torch.compiler.is_compiling():
        return False
    if not (_is_valid_eps(img_eps) and _is_valid_eps(txt_eps)):
        return False
    if type(img_q) not in _PLAIN_TENSORS or img_q.device.type != "npu":
        return False
    if not _has_npu_triton_backend():
        return False
    if _get_current_dispatch_mode() is not None:
        return False

    dtype = img_q.dtype
    if dtype not in _SUPPORTED_DTYPES:
        return False
    if img_q.ndim != 4 or img_q.shape[-1] != _HEAD_DIM or img_q.numel() == 0:
        return False

    device = img_q.device
    batch, s_img, heads, _ = img_q.shape
    if type(txt_q) not in _PLAIN_TENSORS or txt_q.ndim != 4 or txt_q.numel() == 0:
        return False
    s_txt = txt_q.shape[1]
    img_shape = (batch, s_img, heads, _HEAD_DIM)
    txt_shape = (batch, s_txt, heads, _HEAD_DIM)

    if not (
        _valid_qkv_tensor(img_q, device=device, dtype=dtype, expected_shape=img_shape)
        and _valid_qkv_tensor(
            img_k, device=device, dtype=dtype, expected_shape=img_shape
        )
        and _valid_qkv_tensor(
            img_v, device=device, dtype=dtype, expected_shape=img_shape
        )
        and _valid_qkv_tensor(
            txt_q, device=device, dtype=dtype, expected_shape=txt_shape
        )
        and _valid_qkv_tensor(
            txt_k, device=device, dtype=dtype, expected_shape=txt_shape
        )
        and _valid_qkv_tensor(
            txt_v, device=device, dtype=dtype, expected_shape=txt_shape
        )
    ):
        return False

    if not (
        _valid_weight_tensor(img_q_weight, device=device, dtype=dtype)
        and _valid_weight_tensor(img_k_weight, device=device, dtype=dtype)
        and _valid_weight_tensor(txt_q_weight, device=device, dtype=dtype)
        and _valid_weight_tensor(txt_k_weight, device=device, dtype=dtype)
    ):
        return False

    if not (
        _valid_cache_tensor(img_cache, device=device, min_tokens=s_img)
        and _valid_cache_tensor(txt_cache, device=device, min_tokens=s_txt)
    ):
        return False

    spec_key = (dtype, _BLOCK_H)
    if spec_key not in _WARMED_SPECS:
        with torch.npu.device(device):
            if torch.npu.is_current_stream_capturing():
                return False
    return True


if triton is not None:

    @triton.jit(
        do_not_specialize=[
            "batch",
            "s_txt",
            "s_img",
            "nheads",
            "head_tiles",
            "iq_b_stride",
            "iq_s_stride",
            "ik_b_stride",
            "ik_s_stride",
            "iv_b_stride",
            "iv_s_stride",
            "tq_b_stride",
            "tq_s_stride",
            "tk_b_stride",
            "tk_s_stride",
            "tv_b_stride",
            "tv_s_stride",
            "icache_stride",
            "tcache_stride",
            "j_b_stride",
            "j_s_stride",
            "num_programs",
        ]
    )
    def _qwen_qkv_epilogue_npu_kernel(
        jq_ptr,
        jk_ptr,
        jv_ptr,
        iq_ptr,
        ik_ptr,
        iv_ptr,
        tq_ptr,
        tk_ptr,
        tv_ptr,
        iqw_ptr,
        ikw_ptr,
        tqw_ptr,
        tkw_ptr,
        icache_ptr,
        tcache_ptr,
        batch,
        s_txt,
        s_img,
        nheads,
        head_tiles,
        iq_b_stride,
        iq_s_stride,
        ik_b_stride,
        ik_s_stride,
        iv_b_stride,
        iv_s_stride,
        tq_b_stride,
        tq_s_stride,
        tk_b_stride,
        tk_s_stride,
        tv_b_stride,
        tv_s_stride,
        icache_stride,
        tcache_stride,
        j_b_stride,
        j_s_stride,
        img_eps,
        txt_eps,
        num_programs,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Token-looped, head-tiled persistent kernel with separate txt/img loops.

        Two zero-branch persistent loops avoid runtime scf.if merges before
        tl.split(tl.reshape(...)), keeping Ascend bishengir lowering clean while
        broadcasting 1D cos/sin once per token across BLOCK_H heads.
        """
        pid = tl.program_id(0).to(tl.int64)
        n_progs = num_programs.to(tl.int64)
        b64 = batch.to(tl.int64)
        st64 = s_txt.to(tl.int64)
        si64 = s_img.to(tl.int64)
        ht64 = head_tiles.to(tl.int64)
        act_dtype = jq_ptr.dtype.element_ty

        offs_d = tl.arange(0, HEAD_DIM)
        half_d = tl.arange(0, HALF_DIM)
        offs_h = tl.arange(0, BLOCK_H)

        # Load even/odd weight elements directly to pair with load-time tl.split.
        iqw0 = tl.load(iqw_ptr + half_d * 2).to(tl.float32)
        iqw1 = tl.load(iqw_ptr + half_d * 2 + 1).to(tl.float32)
        ikw0 = tl.load(ikw_ptr + half_d * 2).to(tl.float32)
        ikw1 = tl.load(ikw_ptr + half_d * 2 + 1).to(tl.float32)
        tqw0 = tl.load(tqw_ptr + half_d * 2).to(tl.float32)
        tqw1 = tl.load(tqw_ptr + half_d * 2 + 1).to(tl.float32)
        tkw0 = tl.load(tkw_ptr + half_d * 2).to(tl.float32)
        tkw1 = tl.load(tkw_ptr + half_d * 2 + 1).to(tl.float32)

        # Loop 1: text prefix [0 .. s_txt)
        txt_work = b64 * st64 * ht64
        work = pid
        while work < txt_work:
            ht = work % ht64
            bt = work // ht64
            b = bt // st64
            tok = bt - b * st64

            h_idx = ht * BLOCK_H + offs_h
            h_mask = h_idx < nheads
            h_off = h_idx[:, None].to(tl.int64) * HEAD_DIM + offs_d[None, :]
            j_base = b * j_b_stride + tok * j_s_stride + h_off

            q = tl.load(
                tq_ptr + b * tq_b_stride + tok * tq_s_stride + h_off,
                mask=h_mask[:, None],
                other=0.0,
            )
            k = tl.load(
                tk_ptr + b * tk_b_stride + tok * tk_s_stride + h_off,
                mask=h_mask[:, None],
                other=0.0,
            )
            v = tl.load(
                tv_ptr + b * tv_b_stride + tok * tv_s_stride + h_off,
                mask=h_mask[:, None],
                other=0.0,
            )
            tl.store(jv_ptr + j_base, v, mask=h_mask[:, None])

            cs_off = tok * tcache_stride
            c = tl.load(tcache_ptr + cs_off + half_d).to(tl.float32)
            s = tl.load(tcache_ptr + cs_off + HALF_DIM + half_d).to(tl.float32)

            q0_raw, q1_raw = tl.split(
                tl.reshape(q.to(tl.float32), (BLOCK_H, HALF_DIM, 2))
            )
            qrstd = tl.rsqrt(
                (tl.sum(q0_raw * q0_raw, axis=1) + tl.sum(q1_raw * q1_raw, axis=1))
                * (1.0 / HEAD_DIM)
                + txt_eps
            )
            q0f = (q0_raw * qrstd[:, None] * tqw0[None, :]).to(act_dtype).to(tl.float32)
            q1f = (q1_raw * qrstd[:, None] * tqw1[None, :]).to(act_dtype).to(tl.float32)
            qo0 = (q0f * c[None, :] - q1f * s[None, :]).to(act_dtype)
            qo1 = (q1f * c[None, :] + q0f * s[None, :]).to(act_dtype)
            tl.store(jq_ptr + j_base, tl.interleave(qo0, qo1), mask=h_mask[:, None])

            k0_raw, k1_raw = tl.split(
                tl.reshape(k.to(tl.float32), (BLOCK_H, HALF_DIM, 2))
            )
            krstd = tl.rsqrt(
                (tl.sum(k0_raw * k0_raw, axis=1) + tl.sum(k1_raw * k1_raw, axis=1))
                * (1.0 / HEAD_DIM)
                + txt_eps
            )
            k0f = (k0_raw * krstd[:, None] * tkw0[None, :]).to(act_dtype).to(tl.float32)
            k1f = (k1_raw * krstd[:, None] * tkw1[None, :]).to(act_dtype).to(tl.float32)
            ko0 = (k0f * c[None, :] - k1f * s[None, :]).to(act_dtype)
            ko1 = (k1f * c[None, :] + k0f * s[None, :]).to(act_dtype)
            tl.store(jk_ptr + j_base, tl.interleave(ko0, ko1), mask=h_mask[:, None])

            work += n_progs

        # Loop 2: image suffix [s_txt .. s_txt + s_img)
        img_work = b64 * si64 * ht64
        work = pid
        while work < img_work:
            ht = work % ht64
            bt = work // ht64
            b = bt // si64
            tok = bt - b * si64

            h_idx = ht * BLOCK_H + offs_h
            h_mask = h_idx < nheads
            h_off = h_idx[:, None].to(tl.int64) * HEAD_DIM + offs_d[None, :]
            j_base = b * j_b_stride + (st64 + tok) * j_s_stride + h_off

            q = tl.load(
                iq_ptr + b * iq_b_stride + tok * iq_s_stride + h_off,
                mask=h_mask[:, None],
                other=0.0,
            )
            k = tl.load(
                ik_ptr + b * ik_b_stride + tok * ik_s_stride + h_off,
                mask=h_mask[:, None],
                other=0.0,
            )
            v = tl.load(
                iv_ptr + b * iv_b_stride + tok * iv_s_stride + h_off,
                mask=h_mask[:, None],
                other=0.0,
            )
            tl.store(jv_ptr + j_base, v, mask=h_mask[:, None])

            cs_off = tok * icache_stride
            c = tl.load(icache_ptr + cs_off + half_d).to(tl.float32)
            s = tl.load(icache_ptr + cs_off + HALF_DIM + half_d).to(tl.float32)

            q0_raw, q1_raw = tl.split(
                tl.reshape(q.to(tl.float32), (BLOCK_H, HALF_DIM, 2))
            )
            qrstd = tl.rsqrt(
                (tl.sum(q0_raw * q0_raw, axis=1) + tl.sum(q1_raw * q1_raw, axis=1))
                * (1.0 / HEAD_DIM)
                + img_eps
            )
            q0f = (q0_raw * qrstd[:, None] * iqw0[None, :]).to(act_dtype).to(tl.float32)
            q1f = (q1_raw * qrstd[:, None] * iqw1[None, :]).to(act_dtype).to(tl.float32)
            qo0 = (q0f * c[None, :] - q1f * s[None, :]).to(act_dtype)
            qo1 = (q1f * c[None, :] + q0f * s[None, :]).to(act_dtype)
            tl.store(jq_ptr + j_base, tl.interleave(qo0, qo1), mask=h_mask[:, None])

            k0_raw, k1_raw = tl.split(
                tl.reshape(k.to(tl.float32), (BLOCK_H, HALF_DIM, 2))
            )
            krstd = tl.rsqrt(
                (tl.sum(k0_raw * k0_raw, axis=1) + tl.sum(k1_raw * k1_raw, axis=1))
                * (1.0 / HEAD_DIM)
                + img_eps
            )
            k0f = (k0_raw * krstd[:, None] * ikw0[None, :]).to(act_dtype).to(tl.float32)
            k1f = (k1_raw * krstd[:, None] * ikw1[None, :]).to(act_dtype).to(tl.float32)
            ko0 = (k0f * c[None, :] - k1f * s[None, :]).to(act_dtype)
            ko1 = (k1f * c[None, :] + k0f * s[None, :]).to(act_dtype)
            tl.store(jk_ptr + j_base, tl.interleave(ko0, ko1), mask=h_mask[:, None])

            work += n_progs


def try_fused_qwen_qkv_epilogue_npu(
    img_q: Tensor,
    img_k: Tensor,
    img_v: Tensor,
    txt_q: Tensor,
    txt_k: Tensor,
    txt_v: Tensor,
    img_q_weight: Tensor,
    img_k_weight: Tensor,
    txt_q_weight: Tensor,
    txt_k_weight: Tensor,
    img_cache: Tensor,
    txt_cache: Tensor,
    img_eps: float,
    txt_eps: float,
) -> tuple[Tensor, Tensor, Tensor] | None:
    """Ascend NPU fused Qwen-Image QK RMSNorm + interleaved RoPE + joint QKV pack."""
    if not can_use_qwen_qkv_epilogue_npu(
        img_q,
        img_k,
        img_v,
        txt_q,
        txt_k,
        txt_v,
        img_q_weight,
        img_k_weight,
        txt_q_weight,
        txt_k_weight,
        img_cache,
        txt_cache,
        img_eps,
        txt_eps,
    ):
        return None

    batch, s_img, heads, _ = img_q.shape
    s_txt = txt_q.shape[1]
    head_tiles = triton.cdiv(heads, _BLOCK_H)
    max_work = batch * max(s_img, s_txt) * head_tiles
    num_cores = _npu_vector_core_count(_npu_device_index(img_q.device))
    grid = min(num_cores, max_work)

    joint_shape = (batch, s_txt + s_img, heads, _HEAD_DIM)
    joint_q = torch.empty(joint_shape, dtype=img_q.dtype, device=img_q.device)
    joint_k = torch.empty_like(joint_q)
    joint_v = torch.empty_like(joint_q)

    with torch.npu.device(img_q.device):
        _qwen_qkv_epilogue_npu_kernel[(grid,)](
            joint_q,
            joint_k,
            joint_v,
            img_q,
            img_k,
            img_v,
            txt_q,
            txt_k,
            txt_v,
            img_q_weight,
            img_k_weight,
            txt_q_weight,
            txt_k_weight,
            img_cache,
            txt_cache,
            batch,
            s_txt,
            s_img,
            heads,
            head_tiles,
            img_q.stride(0),
            img_q.stride(1),
            img_k.stride(0),
            img_k.stride(1),
            img_v.stride(0),
            img_v.stride(1),
            txt_q.stride(0),
            txt_q.stride(1),
            txt_k.stride(0),
            txt_k.stride(1),
            txt_v.stride(0),
            txt_v.stride(1),
            img_cache.stride(0),
            txt_cache.stride(0),
            joint_q.stride(0),
            joint_q.stride(1),
            float(img_eps),
            float(txt_eps),
            grid,
            HEAD_DIM=_HEAD_DIM,
            HALF_DIM=_HALF_DIM,
            BLOCK_H=_BLOCK_H,
        )
    _WARMED_SPECS.add((img_q.dtype, _BLOCK_H))
    return joint_q, joint_k, joint_v


__all__ = [
    "can_use_qwen_qkv_epilogue_npu",
    "try_fused_qwen_qkv_epilogue_npu",
]
