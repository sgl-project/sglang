# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU Triton-Ascend fused QKV/RoPE/Ulysses-pack kernel for MiniMax-H3.

The kernel is guarded by runtime detection of ``triton`` with the Ascend
backend and falls back cleanly when unavailable.
"""

from __future__ import annotations

import torch

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

try:
    import triton
    import triton.language as tl
    from triton.runtime import driver as _triton_driver

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - non-Triton environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _triton_driver = None
    _HAS_TRITON = False

# Only cache positive vector-core counts; transient driver failures must not
# permanently disable Triton kernels for the process lifetime.
_VECTORCORE_CACHE: dict[int, int] = {}


def _get_num_vectorcores(device_index: int) -> int:
    cached = _VECTORCORE_CACHE.get(device_index)
    if cached is not None:
        return cached
    if not _HAS_TRITON or _triton_driver is None:
        return 0
    try:
        props = _triton_driver.active.utils.get_device_properties(device_index)
        num_cores = max(0, int(props.get("num_vectorcore", 0)))
    except Exception as exc:
        logger.warning_once(
            "Failed to query Triton-Ascend vector cores on NPU %d (%s); "
            "falling back to non-Triton ops.",
            device_index,
            exc,
        )
        return 0
    if num_cores > 0:
        _VECTORCORE_CACHE[device_index] = num_cores
    else:
        logger.warning_once(
            "Triton-Ascend reported 0 vector cores on NPU %d; "
            "falling back to non-Triton ops.",
            device_index,
        )
    return num_cores


def _require_num_vectorcores(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.npu.current_device()
    num_cores = _get_num_vectorcores(idx)
    if num_cores <= 0:
        raise RuntimeError(
            f"Triton-Ascend vector cores are unavailable on device {device}."
        )
    return num_cores


def can_use_npu_triton(device: torch.device | None = None) -> bool:
    """Return True when Triton-Ascend can launch vector kernels on ``device``."""
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        return False
    if device is not None and device.type != "npu":
        return False
    if not _HAS_TRITON:
        logger.warning_once(
            "Triton-Ascend is not installed; falling back to PyTorch/torch_npu "
            "ops for MiniMax-H3 fused kernels."
        )
        return False
    idx = (
        device.index
        if device is not None and device.index is not None
        else torch.npu.current_device()
    )
    return _get_num_vectorcores(idx) > 0


if _HAS_TRITON:

    @triton.jit
    def _split_qkv_norm_rope_pack_2d_kernel(
        qkv_ptr,
        qw_ptr,
        kw_ptr,
        cos_sin_ptr,
        positions_ptr,
        packed_ptr,
        num_tokens,
        NUM_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        ROPE_DIM: tl.constexpr,
        ROPE_HALF: tl.constexpr,
        TAIL_DIM: tl.constexpr,
        WS: tl.constexpr,
        GROUPS: tl.constexpr,
        GH: tl.constexpr,
        EPS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        wg = WS * GROUPS
        total_tasks = num_tokens * wg

        gh_local = tl.arange(0, GH)
        half_lane = tl.arange(0, ROPE_HALF)
        second_lane = ROPE_HALF + half_lane
        tail_lane = tl.arange(0, TAIL_DIM)
        full_lane = tl.arange(0, HEAD_DIM)

        qw1 = tl.load(qw_ptr + half_lane).to(tl.float32)
        qw2 = tl.load(qw_ptr + second_lane).to(tl.float32)
        qwt = tl.load(qw_ptr + ROPE_DIM + tail_lane).to(tl.float32)
        kw1 = tl.load(kw_ptr + half_lane).to(tl.float32)
        kw2 = tl.load(kw_ptr + second_lane).to(tl.float32)
        kwt = tl.load(kw_ptr + ROPE_DIM + tail_lane).to(tl.float32)

        q_stride = NUM_HEADS * HEAD_DIM
        row_width = 3 * q_stride
        pack_gh_stride = 3 * HEAD_DIM
        pack_t_stride = GH * pack_gh_stride
        pack_ws_stride = num_tokens * pack_t_stride
        pack_g_stride = WS * pack_ws_stride

        for task in range(pid, total_tasks, num_progs):
            t = task // wg
            wg_idx = task % wg
            w_idx = wg_idx // GROUPS
            g_idx = wg_idx % GROUPS
            heads = wg_idx * GH + gh_local

            pos = tl.load(positions_ptr + t)
            cs_base = pos * ROPE_DIM
            cos = tl.load(cos_sin_ptr + cs_base + half_lane).to(tl.float32)
            sin = tl.load(cos_sin_ptr + cs_base + ROPE_HALF + half_lane).to(tl.float32)

            q_base = t * row_width + heads * HEAD_DIM
            k_base = q_base + q_stride
            v_base = k_base + q_stride
            out_base = (
                g_idx * pack_g_stride
                + w_idx * pack_ws_stride
                + t * pack_t_stride
                + gh_local * pack_gh_stride
            )

            q1 = tl.load(qkv_ptr + q_base[:, None] + half_lane[None, :]).to(tl.float32)
            q2 = tl.load(qkv_ptr + q_base[:, None] + second_lane[None, :]).to(
                tl.float32
            )
            qt = tl.load(qkv_ptr + q_base[:, None] + ROPE_DIM + tail_lane[None, :]).to(
                tl.float32
            )
            q_rstd = tl.rsqrt(
                (
                    tl.sum(q1 * q1, axis=1)
                    + tl.sum(q2 * q2, axis=1)
                    + tl.sum(qt * qt, axis=1)
                )
                / HEAD_DIM
                + EPS
            )
            qn1 = (q1 * q_rstd[:, None] * qw1[None, :]).to(tl.bfloat16).to(tl.float32)
            qn2 = (q2 * q_rstd[:, None] * qw2[None, :]).to(tl.bfloat16).to(tl.float32)
            tl.store(
                packed_ptr + out_base[:, None] + half_lane[None, :],
                (qn1 * cos[None, :] - qn2 * sin[None, :]).to(tl.bfloat16),
            )
            tl.store(
                packed_ptr + out_base[:, None] + second_lane[None, :],
                (qn2 * cos[None, :] + qn1 * sin[None, :]).to(tl.bfloat16),
            )
            tl.store(
                packed_ptr + out_base[:, None] + ROPE_DIM + tail_lane[None, :],
                (qt * q_rstd[:, None] * qwt[None, :]).to(tl.bfloat16),
            )

            k1 = tl.load(qkv_ptr + k_base[:, None] + half_lane[None, :]).to(tl.float32)
            k2 = tl.load(qkv_ptr + k_base[:, None] + second_lane[None, :]).to(
                tl.float32
            )
            kt = tl.load(qkv_ptr + k_base[:, None] + ROPE_DIM + tail_lane[None, :]).to(
                tl.float32
            )
            k_rstd = tl.rsqrt(
                (
                    tl.sum(k1 * k1, axis=1)
                    + tl.sum(k2 * k2, axis=1)
                    + tl.sum(kt * kt, axis=1)
                )
                / HEAD_DIM
                + EPS
            )
            kn1 = (k1 * k_rstd[:, None] * kw1[None, :]).to(tl.bfloat16).to(tl.float32)
            kn2 = (k2 * k_rstd[:, None] * kw2[None, :]).to(tl.bfloat16).to(tl.float32)
            tl.store(
                packed_ptr + out_base[:, None] + HEAD_DIM + half_lane[None, :],
                (kn1 * cos[None, :] - kn2 * sin[None, :]).to(tl.bfloat16),
            )
            tl.store(
                packed_ptr + out_base[:, None] + HEAD_DIM + second_lane[None, :],
                (kn2 * cos[None, :] + kn1 * sin[None, :]).to(tl.bfloat16),
            )
            tl.store(
                packed_ptr
                + out_base[:, None]
                + HEAD_DIM
                + ROPE_DIM
                + tail_lane[None, :],
                (kt * k_rstd[:, None] * kwt[None, :]).to(tl.bfloat16),
            )

            v_val = tl.load(qkv_ptr + v_base[:, None] + full_lane[None, :])
            tl.store(
                packed_ptr + out_base[:, None] + 2 * HEAD_DIM + full_lane[None, :],
                v_val,
            )


def can_use_npu_triton_split_qkv_norm_rope_pack(
    qkv: torch.Tensor,
    q_weight: torch.Tensor | None,
    k_weight: torch.Tensor | None,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    head_dim: int,
) -> bool:
    """Return True when inputs satisfy ``npu_triton_split_qkv_norm_rope_pack``."""
    return (
        qkv.device.type == "npu"
        and qkv.dtype == torch.bfloat16
        and qkv.is_contiguous()
        and head_dim == 128
        and cos_sin_cache.ndim == 2
        and cos_sin_cache.shape[-1] == 96
        and cos_sin_cache.is_contiguous()
        and cos_sin_cache.device == qkv.device
        and positions.ndim == 1
        and positions.shape[0] == qkv.shape[0]
        and positions.is_contiguous()
        and positions.device == qkv.device
        and q_weight is not None
        and k_weight is not None
        and q_weight.is_contiguous()
        and k_weight.is_contiguous()
        and can_use_npu_triton(qkv.device)
    )


def npu_triton_split_qkv_norm_rope_pack(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    rope_dim: int,
    world_size: int,
    groups: int,
    eps: float,
) -> torch.Tensor:
    """Fused QKV split + Q/K RMSNorm + partial NeoX RoPE -> Ulysses packed buf."""
    if qkv.dtype != torch.bfloat16 or not qkv.is_contiguous():
        raise ValueError(
            "npu_triton_split_qkv_norm_rope_pack requires contiguous bfloat16 qkv"
        )
    if not (
        q_weight.is_contiguous()
        and k_weight.is_contiguous()
        and cos_sin_cache.ndim == 2
        and cos_sin_cache.is_contiguous()
        and positions.ndim == 1
        and positions.is_contiguous()
        and positions.shape[0] == qkv.shape[0]
    ):
        raise ValueError(
            "npu_triton_split_qkv_norm_rope_pack requires contiguous weights, 2D cache, and 1D positions"
        )
    num_tokens = qkv.shape[0]
    gh = num_heads // (world_size * groups)
    packed = torch.empty(
        (groups, world_size, num_tokens, gh, 3 * head_dim),
        device=qkv.device,
        dtype=qkv.dtype,
    )
    if num_tokens == 0:
        return packed
    num_cores = _require_num_vectorcores(qkv.device)
    total_tasks = num_tokens * world_size * groups
    _split_qkv_norm_rope_pack_2d_kernel[(min(num_cores, total_tasks),)](
        qkv,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        packed,
        num_tokens,
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        ROPE_DIM=rope_dim,
        ROPE_HALF=rope_dim // 2,
        TAIL_DIM=head_dim - rope_dim,
        WS=world_size,
        GROUPS=groups,
        GH=gh,
        EPS=eps,
    )
    return packed


__all__ = [
    "can_use_npu_triton",
    "can_use_npu_triton_split_qkv_norm_rope_pack",
    "npu_triton_split_qkv_norm_rope_pack",
]
