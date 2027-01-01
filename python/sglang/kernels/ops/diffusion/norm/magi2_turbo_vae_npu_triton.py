# SPDX-License-Identifier: Apache-2.0
"""Fused 5D NCDHW channel-RMSNorm + activation + temporal replicate pad for Ascend NPU.

Targets ``Magi2TurboVAE`` (``[B, C, T, H, W]`` contiguous NCDHW tensors), fusing:
1. Optional per-channel ``conv_bias`` addition,
2. Affine-free per-channel RMSNorm in FP32,
3. Activation (``0=none``, ``1=silu``, ``2=relu``), and
4. Optional symmetric temporal replicate padding ``(pad_t, pad_t)`` directly into
   ``[B, C, T + 2 * pad_t, H, W]`` without allocating an intermediate unpadded
   tensor or running separate ``pad_time_replicate`` copies.
"""

from __future__ import annotations

from functools import lru_cache

import torch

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

_MAX_FUSED_CHANNELS = 512


@lru_cache(maxsize=16)
def _is_ascend_950(device_index: int) -> bool:
    if torch_npu is None or not torch.npu.is_available():
        return False
    return "950" in torch.npu.get_device_name(device_index)


if triton is not None:

    @triton.jit(do_not_specialize=["T", "T_OUT", "HW"])
    def _magi2_rmsnorm_act_pad_ncdhw_kernel(
        x_ptr,
        bias_ptr,
        out_ptr,
        T,
        T_OUT,
        HW,
        eps,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_P: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        ACT_MODE: tl.constexpr,  # 0=none, 1=silu, 2=relu
        PAD_T: tl.constexpr,
    ):
        pid_p = tl.program_id(0)
        pid_bt = tl.program_id(1)
        b = pid_bt // T
        t = pid_bt % T

        p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        c = tl.arange(0, BLOCK_C)
        p_mask = p < HW
        c_mask = c < C
        mask = c_mask[:, None] & p_mask[None, :]

        # Promote scalar runtime dims to int64 safely even when a dim equals 1.
        zero64 = tl.full((), 0, tl.int64)
        hw64 = zero64 + HW
        c_stride_in = (zero64 + T) * hw64
        in_base = (zero64 + b) * C * c_stride_in + (zero64 + t) * hw64
        in_offs = in_base + c[:, None].to(tl.int64) * c_stride_in + p[None, :]

        xv = tl.load(x_ptr + in_offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            bv = tl.load(bias_ptr + c, mask=c_mask, other=0.0).to(tl.float32)[:, None]
            xv = xv + bv

        var = tl.sum(xv * xv, axis=0) * (1.0 / C)
        y = xv * tl.rsqrt(var + eps)[None, :]
        if ACT_MODE == 1:
            y = y * tl.sigmoid(y)
        elif ACT_MODE == 2:
            y = tl.maximum(y, 0.0)
        y_out = y.to(out_ptr.dtype.element_ty)

        c_stride_out = (zero64 + T_OUT) * hw64
        out_b_base = (zero64 + b) * C * c_stride_out
        t_dst = zero64 + t + PAD_T
        dst_offs = (
            out_b_base
            + c[:, None].to(tl.int64) * c_stride_out
            + t_dst * hw64
            + p[None, :]
        )
        tl.store(out_ptr + dst_offs, y_out, mask=mask)

        if PAD_T > 0:
            if t == 0:
                for pt in tl.static_range(PAD_T):
                    pad_offs = (
                        out_b_base
                        + c[:, None].to(tl.int64) * c_stride_out
                        + tl.full((), pt, tl.int64) * hw64
                        + p[None, :]
                    )
                    tl.store(out_ptr + pad_offs, y_out, mask=mask)
            if t == T - 1:
                for pt in tl.static_range(PAD_T):
                    t_tail = zero64 + T + PAD_T + pt
                    pad_offs = (
                        out_b_base
                        + c[:, None].to(tl.int64) * c_stride_out
                        + t_tail * hw64
                        + p[None, :]
                    )
                    tl.store(out_ptr + pad_offs, y_out, mask=mask)


def can_use_magi2_rmsnorm_act_pad_npu(
    x: torch.Tensor,
    *,
    pad_t: int = 0,
    conv_bias: torch.Tensor | None = None,
) -> bool:
    """Return whether ``magi2_rmsnorm_act_pad_ncdhw_npu`` supports ``x``."""
    if triton is None or torch_npu is None:
        return False
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return False
    if x.device.type != "npu":
        return False
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if x.dim() != 5 or x.numel() == 0 or not x.is_contiguous():
        return False
    c = x.shape[1]
    if c <= 0 or c > _MAX_FUSED_CHANNELS:
        return False
    if pad_t < 0 or pad_t > 4:
        return False
    if conv_bias is not None:
        if (
            conv_bias.device != x.device
            or not conv_bias.is_contiguous()
            or conv_bias.numel() != c
        ):
            return False
    return True


def magi2_rmsnorm_act_pad_ncdhw_npu(
    x: torch.Tensor,
    *,
    eps: float = 1e-6,
    act_mode: int = 1,
    pad_t: int = 0,
    conv_bias: torch.Tensor | None = None,
    inplace: bool = False,
) -> torch.Tensor:
    """Run fused 5D NCDHW ``[optional bias] + RMSNorm + [none/silu/relu] + [pad_t]`` on NPU."""
    if triton is None or torch_npu is None:
        raise RuntimeError(
            "magi2_rmsnorm_act_pad_ncdhw_npu requires both triton and torch_npu"
        )
    if x.device.type != "npu":
        raise ValueError(f"Expected NPU tensor, got device={x.device}")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"Expected bf16/fp16/fp32 tensor, got dtype={x.dtype}")
    if x.dim() != 5 or not x.is_contiguous():
        raise ValueError(
            f"Expected contiguous 5D NCDHW tensor, got shape={tuple(x.shape)}"
        )
    if act_mode not in (0, 1, 2):
        raise ValueError(f"Unsupported act_mode={act_mode}; expected 0, 1, or 2")
    if pad_t < 0 or pad_t > 4:
        raise ValueError(f"Unsupported pad_t={pad_t}; expected 0 <= pad_t <= 4")
    if inplace and pad_t > 0:
        raise ValueError("inplace=True is incompatible with pad_t > 0")

    b, c, t, h, w = x.shape
    if c <= 0 or c > _MAX_FUSED_CHANNELS:
        raise ValueError(
            f"Unsupported channels={c}; expected 1 <= C <= {_MAX_FUSED_CHANNELS}"
        )
    if conv_bias is not None:
        if (
            conv_bias.device != x.device
            or not conv_bias.is_contiguous()
            or conv_bias.numel() != c
        ):
            raise ValueError(
                f"Expected contiguous conv_bias of numel={c} on {x.device}"
            )

    t_out = t + 2 * pad_t
    if inplace:
        out = x
    else:
        out = torch.empty((b, c, t_out, h, w), dtype=x.dtype, device=x.device)

    hw = h * w
    block_c = triton.next_power_of_2(c)
    dev_idx = x.device.index if x.device.index is not None else 0
    ub_budget = 32768 if _is_ascend_950(dev_idx) else 8192
    if x.dtype == torch.float32:
        ub_budget //= 2
    block_p = max(16, min(256, ub_budget // block_c))

    grid = (triton.cdiv(hw, block_p), b * t)
    _magi2_rmsnorm_act_pad_ncdhw_kernel[grid](
        x,
        conv_bias.reshape(-1) if conv_bias is not None else x,
        out,
        t,
        t_out,
        hw,
        float(eps),
        C=c,
        BLOCK_C=block_c,
        BLOCK_P=block_p,
        HAS_BIAS=(conv_bias is not None),
        ACT_MODE=act_mode,
        PAD_T=pad_t,
    )
    return out


__all__ = [
    "can_use_magi2_rmsnorm_act_pad_npu",
    "magi2_rmsnorm_act_pad_ncdhw_npu",
]
