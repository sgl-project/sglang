# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU Triton kernel for FLUX.3 video VAE QK RMSNorm + rotate-half RoPE.

Fuses packed ``[B, T, H, W, 3, num_heads, 64]`` QKV unpacking, affine-free
head RMSNorm on Q and K, 3D rotate-half RoPE, and contiguous V copy into a
single persistent-grid Ascend NPU Triton launch.

Numerical note: On Ascend NPU, eager ``nn.RMSNorm`` dispatches to ``aclnnRmsNorm``,
whose internal reduction/rsqrt order can differ by 1 BF16/FP16 ULP from Triton's
FP32 reduction. Callers route this kernel under ``request_allows_lossless()``
rather than strict ``torch.equal`` gates.
"""

from __future__ import annotations

import importlib.util

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

try:
    import torch_npu
except ImportError:
    torch_npu = None

try:
    import triton  # type: ignore
    import triton.language as tl  # type: ignore
except ImportError:
    triton = None
    tl = None

# Plain row-major Ascend NPU storage formats safe for raw Triton pointer access
# (NCHW / ND / NCDHW).
_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})
_MAX_GRID_DIM = 65535
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)

_NPU_VECTORCORE_CACHE: dict[int, int] = {}
_ASCEND_TRITON_AVAILABLE: bool | None = None


def _has_ascend_triton() -> bool:
    """Return True only when the installed Triton runtime supports Ascend NPU."""
    global _ASCEND_TRITON_AVAILABLE
    if _ASCEND_TRITON_AVAILABLE is not None:
        return _ASCEND_TRITON_AVAILABLE
    if triton is None or hasattr(triton, "_children"):
        _ASCEND_TRITON_AVAILABLE = False
        return False
    try:
        from triton.runtime import driver

        target = driver.active.get_current_target()
        backend = getattr(target, "backend", None)
        if backend:
            _ASCEND_TRITON_AVAILABLE = backend == "npu"
            return _ASCEND_TRITON_AVAILABLE
    except (ImportError, RuntimeError, AttributeError, TypeError, ValueError):
        pass
    try:
        _ASCEND_TRITON_AVAILABLE = (
            importlib.util.find_spec("triton.backends.ascend") is not None
        )
    except (ImportError, ValueError, AttributeError):
        _ASCEND_TRITON_AVAILABLE = False
    return _ASCEND_TRITON_AVAILABLE


def _is_plain_npu_nd(*tensors: torch.Tensor) -> bool:
    if torch_npu is None or torch.compiler.is_compiling():
        return False
    for tensor in tensors:
        if (
            type(tensor) is not torch.Tensor
            or tensor.layout != torch.strided
            or tensor.is_meta
        ):
            return False
        if torch_npu.get_npu_format(tensor) not in _PLAIN_NPU_FORMATS:
            return False
    return True


def _npu_num_vectorcore(device_index: int) -> int:
    cached = _NPU_VECTORCORE_CACHE.get(device_index)
    if cached is not None:
        return cached
    try:
        from triton.runtime import driver

        props = driver.active.utils.get_device_properties(device_index)
        val = max(1, int(props.get("num_vectorcore", 40)))
        _NPU_VECTORCORE_CACHE[device_index] = val
        return val
    except (ImportError, RuntimeError, AttributeError, KeyError, TypeError, ValueError):
        return 40


def _pick_block_h(num_heads: int) -> int:
    if num_heads <= 1:
        return 1
    bh = min(16, triton.next_power_of_2(num_heads))
    # Avoid BLOCK_H == 2 with 2D axis=1 reductions on Ascend 950PR.
    return 4 if bh == 2 else bh


def _resolve_plan(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    if not (
        type(qkv) is torch.Tensor
        and type(cos) is torch.Tensor
        and type(sin) is torch.Tensor
    ):
        return None
    if qkv.device.type != "npu":
        return None
    if (
        torch_npu is None
        or torch.compiler.is_compiling()
        or _get_current_dispatch_mode() is not None
        or not _has_ascend_triton()
    ):
        return None
    if torch.is_grad_enabled() and (
        qkv.requires_grad or cos.requires_grad or sin.requires_grad
    ):
        return None
    if not (
        cos.device == qkv.device
        and sin.device == qkv.device
        and qkv.dtype in _SUPPORTED_DTYPES
        and cos.dtype == qkv.dtype
        and sin.dtype == qkv.dtype
        and qkv.ndim == 7
        and qkv.shape[4] == 3
        and qkv.shape[-1] == 64
        and qkv.shape[-2] > 0
        and qkv.numel() > 0
        and qkv.is_contiguous()
        and cos.is_contiguous()
        and sin.is_contiguous()
    ):
        return None
    # cos/sin are broadcast over batch (leading dim 1) or match batch explicitly.
    spatial_shape = qkv.shape[1:4]
    if not (
        cos.ndim == 6
        and sin.ndim == 6
        and cos.shape == sin.shape
        and cos.shape[0] in (1, qkv.shape[0])
        and cos.shape[1:4] == spatial_shape
        and cos.shape[4:] == (1, 64)
    ):
        return None
    if not _is_plain_npu_nd(qkv, cos, sin):
        return None

    batch_size = qkv.shape[0]
    spatial_tokens = qkv.shape[1] * qkv.shape[2] * qkv.shape[3]
    num_heads = qkv.shape[5]
    cache_batch_stride = spatial_tokens * 64 if cos.shape[0] > 1 else 0
    block_h = _pick_block_h(num_heads)
    return (batch_size, spatial_tokens, num_heads, cache_batch_stride, block_h)


if triton is not None and tl is not None:

    @triton.jit(
        do_not_specialize=[
            "batch_size",
            "spatial_tokens",
            "cache_batch_stride",
            "eps",
            "num_programs",
        ]
    )
    def _flux3_video_qknorm_rope_npu_kernel(
        X_ptr,
        C_ptr,
        S_ptr,
        Q_ptr,
        K_ptr,
        V_ptr,
        batch_size,
        spatial_tokens,
        cache_batch_stride,
        eps,
        num_programs,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        b64 = batch_size.to(tl.int64)
        st64 = spatial_tokens.to(tl.int64)
        cbs64 = cache_batch_stride.to(tl.int64)
        np64 = num_programs.to(tl.int64)
        dtype = Q_ptr.dtype.element_ty

        h_blocks = tl.cdiv(H, BLOCK_H)
        per_batch_tasks = st64 * h_blocks
        total_tasks = b64 * per_batch_tasks
        h_offs = tl.arange(0, BLOCK_H).to(tl.int64)
        d_half = tl.arange(0, 32).to(tl.int64)

        task = pid
        while task < total_tasks:
            b = task // per_batch_tasks
            rem = task - b * per_batch_tasks
            tok = rem // h_blocks
            hb = rem - tok * h_blocks

            heads = hb * BLOCK_H + h_offs
            h_mask = heads[:, None] < H
            global_tok = b * st64 + tok

            x_tok = X_ptr + global_tok * (3 * H * 64)
            out_tok = global_tok * (H * 64)
            q_row = Q_ptr + out_tok
            k_row = K_ptr + out_tok
            v_row = V_ptr + out_tok

            off_h = heads[:, None] * 64 + d_half[None, :]
            q1 = tl.load(x_tok + off_h, mask=h_mask, other=0.0).to(tl.float32)
            q2 = tl.load(x_tok + off_h + 32, mask=h_mask, other=0.0).to(tl.float32)
            k1 = tl.load(x_tok + H * 64 + off_h, mask=h_mask, other=0.0).to(tl.float32)
            k2 = tl.load(x_tok + H * 64 + off_h + 32, mask=h_mask, other=0.0).to(
                tl.float32
            )
            v1 = tl.load(x_tok + 2 * H * 64 + off_h, mask=h_mask, other=0.0)
            v2 = tl.load(x_tok + 2 * H * 64 + off_h + 32, mask=h_mask, other=0.0)

            eps_f32 = eps.to(tl.float32)
            q_rstd = tl.rsqrt((tl.sum(q1 * q1 + q2 * q2, axis=1) / 64.0) + eps_f32)[
                :, None
            ]
            k_rstd = tl.rsqrt((tl.sum(k1 * k1 + k2 * k2, axis=1) / 64.0) + eps_f32)[
                :, None
            ]
            q1 = (q1 * q_rstd).to(dtype).to(tl.float32)
            q2 = (q2 * q_rstd).to(dtype).to(tl.float32)
            k1 = (k1 * k_rstd).to(dtype).to(tl.float32)
            k2 = (k2 * k_rstd).to(dtype).to(tl.float32)

            c_base = b * cbs64 + tok * 64
            c1 = tl.load(C_ptr + c_base + d_half).to(tl.float32)[None, :]
            c2 = tl.load(C_ptr + c_base + 32 + d_half).to(tl.float32)[None, :]
            s1 = tl.load(S_ptr + c_base + d_half).to(tl.float32)[None, :]
            s2 = tl.load(S_ptr + c_base + 32 + d_half).to(tl.float32)[None, :]

            qo1 = (
                (q1 * c1).to(dtype).to(tl.float32) + (-q2 * s1).to(dtype).to(tl.float32)
            ).to(dtype)
            qo2 = (
                (q2 * c2).to(dtype).to(tl.float32) + (q1 * s2).to(dtype).to(tl.float32)
            ).to(dtype)
            ko1 = (
                (k1 * c1).to(dtype).to(tl.float32) + (-k2 * s1).to(dtype).to(tl.float32)
            ).to(dtype)
            ko2 = (
                (k2 * c2).to(dtype).to(tl.float32) + (k1 * s2).to(dtype).to(tl.float32)
            ).to(dtype)

            tl.store(q_row + off_h, qo1, mask=h_mask)
            tl.store(q_row + off_h + 32, qo2, mask=h_mask)
            tl.store(k_row + off_h, ko1, mask=h_mask)
            tl.store(k_row + off_h + 32, ko2, mask=h_mask)
            tl.store(v_row + off_h, v1, mask=h_mask)
            tl.store(v_row + off_h + 32, v2, mask=h_mask)
            task += np64


def _launch_flux3_video_qknorm_rope_npu(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    plan: tuple[int, int, int, int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, spatial_tokens, num_heads, cache_batch_stride, block_h = plan
    out_shape = (*qkv.shape[:4], num_heads, 64)
    q = torch.empty(out_shape, device=qkv.device, dtype=qkv.dtype)
    k = torch.empty(out_shape, device=qkv.device, dtype=qkv.dtype)
    v = torch.empty(out_shape, device=qkv.device, dtype=qkv.dtype)

    dev_idx = qkv.device.index or 0
    total_tasks = batch_size * spatial_tokens * triton.cdiv(num_heads, block_h)
    num_programs = min(_npu_num_vectorcore(dev_idx) * 4, total_tasks, _MAX_GRID_DIM)
    with torch.npu.device(qkv.device):
        _flux3_video_qknorm_rope_npu_kernel[(num_programs,)](
            qkv,
            cos,
            sin,
            q,
            k,
            v,
            batch_size,
            spatial_tokens,
            cache_batch_stride,
            float(eps),
            num_programs,
            H=num_heads,
            BLOCK_H=block_h,
            enable_fp_fusion=False,
        )
    return q, k, v


def can_use_flux3_video_qknorm_rope_npu(
    qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> bool:
    """Return True if ``flux3_video_qknorm_rope_npu`` supports these tensors."""
    return _resolve_plan(qkv, cos, sin) is not None


def try_flux3_video_qknorm_rope_npu(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Single-check Ascend NPU dispatch returning ``None`` when unsupported."""
    plan = _resolve_plan(qkv, cos, sin)
    if plan is None:
        return None
    return _launch_flux3_video_qknorm_rope_npu(qkv, cos, sin, eps, plan)


def flux3_video_qknorm_rope_npu(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ascend NPU fused FLUX.3 video VAE QK RMSNorm + rotate-half RoPE + V copy."""
    plan = _resolve_plan(qkv, cos, sin)
    if plan is None:
        raise ValueError("unsupported input for flux3_video_qknorm_rope_npu")
    return _launch_flux3_video_qknorm_rope_npu(qkv, cos, sin, eps, plan)


__all__ = [
    "can_use_flux3_video_qknorm_rope_npu",
    "flux3_video_qknorm_rope_npu",
    "try_flux3_video_qknorm_rope_npu",
]
