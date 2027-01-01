# SPDX-License-Identifier: Apache-2.0
"""Bit-exact Ascend NPU Triton kernel for fused HunyuanVideo image RoPE + QKV pack."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

try:
    import torch_npu
except ImportError:
    torch_npu = None

from torch.utils._python_dispatch import _get_current_dispatch_mode

# Plain ND ACL storage formats safe for raw Triton pointer arithmetic.
_ACL_PLAIN_ND_FORMATS = frozenset({0, 2, 30})
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_SUPPORTED_COS_SIN_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_MAX_HEAD_DIM = 128


def _is_plain_npu_nd(tensor: torch.Tensor) -> bool:
    if torch_npu is None:
        return False
    return torch_npu.get_npu_format(tensor) in _ACL_PLAIN_ND_FORMATS


@functools.lru_cache(maxsize=8)
def _npu_vector_core_count(device_index: int) -> int:
    props = torch.npu.get_device_properties(device_index)
    cube = getattr(props, "cube_core_num", 0)
    if cube and cube > 0:
        return int(cube) * 2
    return 40


def _pick_block_heads(num_heads: int) -> int:
    # Single-block per token eliminates redundant cos/sin loads; cap at 32 for UB.
    if num_heads <= 0:
        return 1
    bh = triton.next_power_of_2(num_heads)
    if bh > 32:
        return 16
    return bh


@triton.jit
def _hunyuan_qkv_rope_pack_npu_kernel(
    img_q_ptr,
    img_k_ptr,
    img_v_ptr,
    txt_q_ptr,
    txt_k_ptr,
    txt_v_ptr,
    cos_ptr,
    sin_ptr,
    out_q_ptr,
    out_k_ptr,
    out_v_ptr,
    batch_size,
    img_tokens,
    txt_tokens,
    num_heads,
    head_dim,
    stride_iqb,
    stride_iqs,
    stride_iqh,
    stride_ikb,
    stride_iks,
    stride_ikh,
    stride_ivb,
    stride_ivs,
    stride_ivh,
    stride_tqb,
    stride_tqs,
    stride_tqh,
    stride_tkb,
    stride_tks,
    stride_tkh,
    stride_tvb,
    stride_tvs,
    stride_tvh,
    stride_cos,
    stride_sin,
    num_programs,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    """Persistent Ascend NPU kernel: contiguous load + tl.split/tl.interleave RoPE + pack.

    Matches ``fallback_npu.apply_rotary_embedding_native`` bit-for-bit for 4D
    ``[B, S, H, D]`` BF16/FP16 tensors: ``cos`` and ``sin`` are cast to the
    activation dtype before per-op rounded ``x1 * cos - x2 * sin`` and
    ``x2 * cos + x1 * sin``.
    """
    pid = tl.program_id(0).to(tl.int64)
    total_tokens = img_tokens + txt_tokens
    head_blocks = tl.cdiv(num_heads, BLOCK_H)
    total_tasks = batch_size * total_tokens * head_blocks

    h_offs = tl.arange(0, BLOCK_H)
    d_offs = tl.arange(0, BLOCK_D)
    half_offs = tl.arange(0, BLOCK_HALF)
    d_mask = d_offs < head_dim
    half_mask = half_offs < (head_dim // 2)
    act_dtype = out_q_ptr.dtype.element_ty

    task = pid
    while task < total_tasks:
        hb = task % head_blocks
        tok_global = task // head_blocks
        b = tok_global // total_tokens
        seq = tok_global - b * total_tokens

        heads = hb * BLOCK_H + h_offs
        h_mask = heads < num_heads
        mask = h_mask[:, None] & d_mask[None, :]
        heads_i64 = heads[:, None].to(tl.int64)

        out_base = (
            b * total_tokens * num_heads * head_dim
            + seq * num_heads * head_dim
            + heads_i64 * head_dim
            + d_offs[None, :]
        )

        if seq < img_tokens:
            q_off = (
                b * stride_iqb
                + seq * stride_iqs
                + heads_i64 * stride_iqh
                + d_offs[None, :]
            )
            k_off = (
                b * stride_ikb
                + seq * stride_iks
                + heads_i64 * stride_ikh
                + d_offs[None, :]
            )
            v_off = (
                b * stride_ivb
                + seq * stride_ivs
                + heads_i64 * stride_ivh
                + d_offs[None, :]
            )

            q_raw = tl.load(img_q_ptr + q_off, mask=mask, other=0.0)
            k_raw = tl.load(img_k_ptr + k_off, mask=mask, other=0.0)
            v_raw = tl.load(img_v_ptr + v_off, mask=mask, other=0.0)

            # Match fallback_npu.apply_rotary_embedding_native:
            # cos/sin cast to x.dtype, then per-op rounded mul and add/sub.
            c = (
                tl.load(
                    cos_ptr + seq * stride_cos + half_offs, mask=half_mask, other=0.0
                )
                .to(act_dtype)
                .to(tl.float32)[None, :]
            )
            s = (
                tl.load(
                    sin_ptr + seq * stride_sin + half_offs, mask=half_mask, other=0.0
                )
                .to(act_dtype)
                .to(tl.float32)[None, :]
            )

            q0, q1 = tl.split(
                tl.reshape(q_raw.to(tl.float32), (BLOCK_H, BLOCK_HALF, 2))
            )
            k0, k1 = tl.split(
                tl.reshape(k_raw.to(tl.float32), (BLOCK_H, BLOCK_HALF, 2))
            )

            oq0 = (
                (q0 * c).to(act_dtype).to(tl.float32)
                - (q1 * s).to(act_dtype).to(tl.float32)
            ).to(act_dtype)
            oq1 = (
                (q1 * c).to(act_dtype).to(tl.float32)
                + (q0 * s).to(act_dtype).to(tl.float32)
            ).to(act_dtype)
            ok0 = (
                (k0 * c).to(act_dtype).to(tl.float32)
                - (k1 * s).to(act_dtype).to(tl.float32)
            ).to(act_dtype)
            ok1 = (
                (k1 * c).to(act_dtype).to(tl.float32)
                + (k0 * s).to(act_dtype).to(tl.float32)
            ).to(act_dtype)

            oq = tl.reshape(tl.interleave(oq0, oq1), (BLOCK_H, BLOCK_D))
            ok = tl.reshape(tl.interleave(ok0, ok1), (BLOCK_H, BLOCK_D))

            tl.store(out_q_ptr + out_base, oq, mask=mask)
            tl.store(out_k_ptr + out_base, ok, mask=mask)
            tl.store(out_v_ptr + out_base, v_raw, mask=mask)
        else:
            tseq = seq - img_tokens
            q_off = (
                b * stride_tqb
                + tseq * stride_tqs
                + heads_i64 * stride_tqh
                + d_offs[None, :]
            )
            k_off = (
                b * stride_tkb
                + tseq * stride_tks
                + heads_i64 * stride_tkh
                + d_offs[None, :]
            )
            v_off = (
                b * stride_tvb
                + tseq * stride_tvs
                + heads_i64 * stride_tvh
                + d_offs[None, :]
            )

            tl.store(
                out_q_ptr + out_base,
                tl.load(txt_q_ptr + q_off, mask=mask, other=0.0),
                mask=mask,
            )
            tl.store(
                out_k_ptr + out_base,
                tl.load(txt_k_ptr + k_off, mask=mask, other=0.0),
                mask=mask,
            )
            tl.store(
                out_v_ptr + out_base,
                tl.load(txt_v_ptr + v_off, mask=mask, other=0.0),
                mask=mask,
            )

        task += num_programs


def can_use_hunyuan_qkv_rope_pack_npu(
    img_q: torch.Tensor,
    img_k: torch.Tensor,
    img_v: torch.Tensor,
    txt_q: torch.Tensor,
    txt_k: torch.Tensor,
    txt_v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> bool:
    if torch_npu is None or torch.compiler.is_compiling():
        return False
    if _get_current_dispatch_mode() is not None:
        return False

    qkv = (img_q, img_k, img_v, txt_q, txt_k, txt_v)
    all_tensors = (*qkv, cos, sin)
    if any(type(t) is not torch.Tensor for t in all_tensors):
        return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in all_tensors):
        return False

    dev = img_q.device
    if dev.type != "npu" or any(t.device != dev for t in all_tensors):
        return False
    if img_q.dtype not in _SUPPORTED_DTYPES:
        return False
    if any(t.dtype != img_q.dtype for t in qkv):
        return False
    if (
        cos.dtype not in _SUPPORTED_COS_SIN_DTYPES
        or sin.dtype not in _SUPPORTED_COS_SIN_DTYPES
    ):
        return False

    if any(t.ndim != 4 for t in qkv):
        return False
    batch, img_tokens, num_heads, head_dim = img_q.shape
    txt_tokens = txt_q.shape[1]
    if batch <= 0 or img_tokens <= 0 or txt_tokens <= 0 or num_heads <= 0:
        return False
    if head_dim <= 0 or head_dim > _MAX_HEAD_DIM or head_dim % 2 != 0:
        return False

    expected_img = (batch, img_tokens, num_heads, head_dim)
    expected_txt = (batch, txt_tokens, num_heads, head_dim)
    if any(tuple(t.shape) != expected_img for t in (img_q, img_k, img_v)):
        return False
    if any(tuple(t.shape) != expected_txt for t in (txt_q, txt_k, txt_v)):
        return False
    if cos.ndim != 2 or sin.ndim != 2 or cos.shape != sin.shape:
        return False
    if cos.shape[0] < img_tokens or cos.shape[1] != head_dim // 2:
        return False

    if any(t.stride(-1) != 1 for t in all_tensors):
        return False
    if any(not _is_plain_npu_nd(t) for t in all_tensors):
        return False
    return True


def _launch_hunyuan_qkv_rope_pack_npu(
    img_q: torch.Tensor,
    img_k: torch.Tensor,
    img_v: torch.Tensor,
    txt_q: torch.Tensor,
    txt_k: torch.Tensor,
    txt_v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, img_tokens, num_heads, head_dim = img_q.shape
    txt_tokens = txt_q.shape[1]
    total_tokens = img_tokens + txt_tokens

    storage = torch.empty(
        (3, batch, total_tokens, num_heads, head_dim),
        device=img_q.device,
        dtype=img_q.dtype,
    )
    out_q, out_k, out_v = storage.unbind(dim=0)

    block_h = _pick_block_heads(num_heads)
    block_d = triton.next_power_of_2(head_dim)
    if block_d < 2:
        block_d = 2
    total_tasks = batch * total_tokens * triton.cdiv(num_heads, block_h)
    num_cores = _npu_vector_core_count(img_q.device.index or 0)
    grid = min(num_cores, total_tasks)

    with torch.npu.device(img_q.device):
        _hunyuan_qkv_rope_pack_npu_kernel[(grid,)](
            img_q,
            img_k,
            img_v,
            txt_q,
            txt_k,
            txt_v,
            cos,
            sin,
            out_q,
            out_k,
            out_v,
            batch,
            img_tokens,
            txt_tokens,
            num_heads,
            head_dim,
            img_q.stride(0),
            img_q.stride(1),
            img_q.stride(2),
            img_k.stride(0),
            img_k.stride(1),
            img_k.stride(2),
            img_v.stride(0),
            img_v.stride(1),
            img_v.stride(2),
            txt_q.stride(0),
            txt_q.stride(1),
            txt_q.stride(2),
            txt_k.stride(0),
            txt_k.stride(1),
            txt_k.stride(2),
            txt_v.stride(0),
            txt_v.stride(1),
            txt_v.stride(2),
            cos.stride(0),
            sin.stride(0),
            grid,
            BLOCK_H=block_h,
            BLOCK_D=block_d,
            BLOCK_HALF=block_d // 2,
        )
    return out_q, out_k, out_v


def hunyuan_qkv_rope_pack_npu(
    img_q: torch.Tensor,
    img_k: torch.Tensor,
    img_v: torch.Tensor,
    txt_q: torch.Tensor,
    txt_k: torch.Tensor,
    txt_v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not can_use_hunyuan_qkv_rope_pack_npu(
        img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin
    ):
        raise ValueError("Unsupported inputs for Ascend NPU hunyuan_qkv_rope_pack")
    return _launch_hunyuan_qkv_rope_pack_npu(
        img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin
    )


def try_hunyuan_qkv_rope_pack_npu(
    img_q: torch.Tensor,
    img_k: torch.Tensor,
    img_v: torch.Tensor,
    txt_q: torch.Tensor,
    txt_k: torch.Tensor,
    txt_v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if not can_use_hunyuan_qkv_rope_pack_npu(
        img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin
    ):
        return None
    return _launch_hunyuan_qkv_rope_pack_npu(
        img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin
    )


__all__ = [
    "can_use_hunyuan_qkv_rope_pack_npu",
    "hunyuan_qkv_rope_pack_npu",
    "try_hunyuan_qkv_rope_pack_npu",
]
