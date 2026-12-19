# SPDX-License-Identifier: Apache-2.0
"""Ascend 910 A3 (arch22) fused Triton ops and CPU references for GLM-5.3-Flash (GLM5Next)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.utils import is_npu

_GLM5NEXT_A3_NUM_CORES = 40
_GLM5NEXT_DEFAULT_L2NORM_EPS = 1e-6


def _is_glm5next_a3_npu() -> bool:
    return is_npu() and not is_npu_arch35()


def is_glm5next_a3_kda_glue_fusion_enabled() -> bool:
    """Whether GLM-5.3-Flash A3 KDA Q/K L2Norm glue fusion is enabled on this NPU."""
    return envs.SGLANG_OPT_GLM5NEXT_A3_KDA_GLUE_FUSION.get() and _is_glm5next_a3_npu()


def is_glm5next_a3_kda_int8_allgather_enabled() -> bool:
    """Whether GLM-5.3-Flash A3 KDA pre-AllGather INT8 quant is enabled on this NPU."""
    return (
        envs.SGLANG_OPT_GLM5NEXT_A3_KDA_INT8_ALLGATHER.get() and _is_glm5next_a3_npu()
    )


def is_glm5next_a3_kda_gate_beta_fusion_enabled() -> bool:
    """Whether GLM-5.3-Flash A3 persistent KDA gate+beta fusion is enabled on this NPU."""
    return (
        envs.SGLANG_OPT_GLM5NEXT_A3_KDA_GATE_BETA_FUSION.get() and _is_glm5next_a3_npu()
    )


def is_glm5next_a3_o_norm_fusion_enabled() -> bool:
    """Whether GLM-5.3-Flash A3 persistent KDA o_norm fusion is enabled on this NPU."""
    return envs.SGLANG_OPT_GLM5NEXT_A3_O_NORM_FUSION.get() and _is_glm5next_a3_npu()


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


try:
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["total_rows", "num_heads"])
    def _glm5next_qk_l2norm_kernel(
        q_ptr,
        k_ptr,
        q_out_ptr,
        k_out_ptr,
        total_rows,
        num_heads,
        q_stride_t,
        q_stride_h,
        k_stride_t,
        k_stride_h,
        eps: tl.constexpr,
        D: tl.constexpr,
        BT: tl.constexpr,
        BD: tl.constexpr,
    ):
        """40-core persistent Q+K L2Norm handling arbitrary strided Q/K views."""
        pid = tl.program_id(0).to(tl.int64)
        grid = tl.num_programs(0).to(tl.int64)
        num_tiles = (total_rows + BT - 1) // BT
        o_d = tl.arange(0, BD)
        d_mask = o_d < D
        q_out_dtype = q_out_ptr.dtype.element_ty
        k_out_dtype = k_out_ptr.dtype.element_ty

        tile = pid
        while tile < num_tiles:
            o_r = tile * BT + tl.arange(0, BT)
            r_mask = o_r < total_rows
            t_idx = o_r // num_heads
            h_idx = o_r - t_idx * num_heads
            mask = r_mask[:, None] & d_mask[None, :]

            q_ptrs = (
                q_ptr
                + t_idx[:, None] * q_stride_t
                + h_idx[:, None] * q_stride_h
                + o_d[None, :]
            )
            q_val = tl.load(q_ptrs, mask=mask, other=0.0).to(tl.float32)
            q_var = tl.sum(q_val * q_val, axis=1)
            q_norm = q_val * tl.rsqrt(q_var + eps)[:, None]
            tl.store(
                q_out_ptr + o_r[:, None] * D + o_d[None, :],
                q_norm.to(q_out_dtype),
                mask=mask,
            )

            k_ptrs = (
                k_ptr
                + t_idx[:, None] * k_stride_t
                + h_idx[:, None] * k_stride_h
                + o_d[None, :]
            )
            k_val = tl.load(k_ptrs, mask=mask, other=0.0).to(tl.float32)
            k_var = tl.sum(k_val * k_val, axis=1)
            k_norm = k_val * tl.rsqrt(k_var + eps)[:, None]
            tl.store(
                k_out_ptr + o_r[:, None] * D + o_d[None, :],
                k_norm.to(k_out_dtype),
                mask=mask,
            )
            tile += grid

    @triton.jit(do_not_specialize=["T", "row_stride"])
    def _glm5next_qk_fused_split_l2norm_kernel(
        q_ptr,
        k_ptr,
        q_out_ptr,
        k_out_ptr,
        T,
        row_stride,
        eps: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        BT: tl.constexpr,
    ):
        """40-core persistent block_ptr Q+K L2Norm for contiguous [H*D] Q/K slices."""
        pid = tl.program_id(0)
        grid = tl.num_programs(0)
        HD: tl.constexpr = H * D
        num_t_tiles = (T + BT - 1) // BT
        q_out_dtype = q_out_ptr.dtype.element_ty
        k_out_dtype = k_out_ptr.dtype.element_ty

        tile = pid
        while tile < num_t_tiles:
            t_off = tile * BT
            qb = tl.make_block_ptr(
                base=q_ptr,
                shape=(T, HD),
                strides=(row_stride, 1),
                offsets=(t_off, 0),
                block_shape=(BT, HD),
                order=(1, 0),
            )
            kb = tl.make_block_ptr(
                base=k_ptr,
                shape=(T, HD),
                strides=(row_stride, 1),
                offsets=(t_off, 0),
                block_shape=(BT, HD),
                order=(1, 0),
            )
            qob = tl.make_block_ptr(
                base=q_out_ptr,
                shape=(T, HD),
                strides=(HD, 1),
                offsets=(t_off, 0),
                block_shape=(BT, HD),
                order=(1, 0),
            )
            kob = tl.make_block_ptr(
                base=k_out_ptr,
                shape=(T, HD),
                strides=(HD, 1),
                offsets=(t_off, 0),
                block_shape=(BT, HD),
                order=(1, 0),
            )

            qv = tl.load(qb, boundary_check=(0,)).to(tl.float32)
            qr = tl.reshape(qv, (BT * H, D))
            qr = qr * tl.rsqrt(tl.sum(qr * qr, axis=1) + eps)[:, None]
            tl.store(
                qob,
                tl.reshape(qr, (BT, HD)).to(q_out_dtype),
                boundary_check=(0,),
            )

            kv = tl.load(kb, boundary_check=(0,)).to(tl.float32)
            kr = tl.reshape(kv, (BT * H, D))
            kr = kr * tl.rsqrt(tl.sum(kr * kr, axis=1) + eps)[:, None]
            tl.store(
                kob,
                tl.reshape(kr, (BT, HD)).to(k_out_dtype),
                boundary_check=(0,),
            )
            tile += grid

    @triton.jit(do_not_specialize=["T"])
    def _glm5next_kda_gate_beta_kernel(
        g_ptr,
        a_ptr,
        bias_ptr,
        b_ptr,
        g_out_ptr,
        b_out_ptr,
        T,
        beta_sp: tl.constexpr,
        threshold: tl.constexpr,
        lower_bound: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        USE_LOWER_BOUND: tl.constexpr,
        BT: tl.constexpr,
    ):
        """40-core persistent KDA gate activation + beta sigmoid in FP32."""
        pid = tl.program_id(0)
        grid = tl.num_programs(0)
        HD: tl.constexpr = H * D
        num_t_tiles = (T + BT - 1) // BT
        o_h = tl.arange(0, H)
        exp_a = tl.exp(tl.load(a_ptr + o_h).to(tl.float32))
        exp_a_hd = tl.reshape(tl.broadcast_to(exp_a[:, None], (H, D)), (HD,))
        if HAS_BIAS:
            o_hd = tl.arange(0, HD)
            bias_hd = tl.load(bias_ptr + o_hd).to(tl.float32)

        tile = pid
        while tile < num_t_tiles:
            t_off = tile * BT
            gb = tl.make_block_ptr(
                base=g_ptr,
                shape=(T, HD),
                strides=(HD, 1),
                offsets=(t_off, 0),
                block_shape=(BT, HD),
                order=(1, 0),
            )
            gob = tl.make_block_ptr(
                base=g_out_ptr,
                shape=(T, HD),
                strides=(HD, 1),
                offsets=(t_off, 0),
                block_shape=(BT, HD),
                order=(1, 0),
            )
            gv = tl.load(gb, boundary_check=(0,)).to(tl.float32)
            if HAS_BIAS:
                gv = gv + bias_hd[None, :]
            if USE_LOWER_BOUND:
                ga = lower_bound * tl.sigmoid(exp_a_hd[None, :] * gv)
            else:
                scaled = gv * beta_sp
                sp = tl.where(
                    scaled > threshold,
                    gv,
                    tl.log(1.0 + tl.exp(scaled)) / beta_sp,
                )
                ga = -exp_a_hd[None, :] * sp
            tl.store(gob, ga.to(tl.float32), boundary_check=(0,))

            bb = tl.make_block_ptr(
                base=b_ptr,
                shape=(T, H),
                strides=(H, 1),
                offsets=(t_off, 0),
                block_shape=(BT, H),
                order=(1, 0),
            )
            bob = tl.make_block_ptr(
                base=b_out_ptr,
                shape=(T, H),
                strides=(H, 1),
                offsets=(t_off, 0),
                block_shape=(BT, H),
                order=(1, 0),
            )
            bv = tl.load(bb, boundary_check=(0,)).to(tl.float32)
            tl.store(bob, tl.sigmoid(bv), boundary_check=(0,))
            tile += grid

    @triton.jit(do_not_specialize=["T"])
    def _glm5next_rms_norm_gated_kernel(
        x_ptr,
        g_ptr,
        y_ptr,
        w_ptr,
        T,
        eps: tl.constexpr,
        D: tl.constexpr,
        BT: tl.constexpr,
        USE_SILU: tl.constexpr,
    ):
        """40-core persistent inference RMSNormGated without unused rstd output."""
        pid = tl.program_id(0)
        grid = tl.num_programs(0)
        num_tiles = (T + BT - 1) // BT
        o_d = tl.arange(0, D)
        w = tl.load(w_ptr + o_d).to(tl.float32)
        y_dtype = y_ptr.dtype.element_ty

        tile = pid
        while tile < num_tiles:
            t_off = tile * BT
            xb = tl.make_block_ptr(
                base=x_ptr,
                shape=(T, D),
                strides=(D, 1),
                offsets=(t_off, 0),
                block_shape=(BT, D),
                order=(1, 0),
            )
            gb = tl.make_block_ptr(
                base=g_ptr,
                shape=(T, D),
                strides=(D, 1),
                offsets=(t_off, 0),
                block_shape=(BT, D),
                order=(1, 0),
            )
            yb = tl.make_block_ptr(
                base=y_ptr,
                shape=(T, D),
                strides=(D, 1),
                offsets=(t_off, 0),
                block_shape=(BT, D),
                order=(1, 0),
            )
            x = tl.load(xb, boundary_check=(0,)).to(tl.float32)
            g = tl.load(gb, boundary_check=(0,)).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
            y = x * rstd[:, None] * w[None, :]
            sig = tl.sigmoid(g)
            if USE_SILU:
                y = y * g * sig
            else:
                y = y * sig
            tl.store(yb, y.to(y_dtype), boundary_check=(0,))
            tile += grid

    HAS_TRITON_GLM5NEXT_A3_FUSED_OPS = True
except Exception:
    HAS_TRITON_GLM5NEXT_A3_FUSED_OPS = False


def ref_glm5next_qk_l2norm(
    q: torch.Tensor,
    k: torch.Tensor,
    eps: float = _GLM5NEXT_DEFAULT_L2NORM_EPS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch reference for fused Q+K L2 normalization along the last dim."""
    qf = q.float()
    kf = k.float()
    q_norm = (qf / torch.sqrt(qf.square().sum(-1, keepdim=True) + eps)).to(q.dtype)
    k_norm = (kf / torch.sqrt(kf.square().sum(-1, keepdim=True) + eps)).to(k.dtype)
    return q_norm.contiguous(), k_norm.contiguous()


def _as_3d_token_head_dim(x: torch.Tensor) -> Optional[torch.Tensor]:
    """View [T, H, D] or [1, T, H, D] or contiguous [*batch, H, D] as 3D [T_total, H, D]."""
    if x.ndim == 3:
        return x
    if x.ndim == 4 and x.shape[0] == 1:
        return x.squeeze(0)
    if x.is_contiguous():
        return x.view(-1, x.shape[-2], x.shape[-1])
    return None


def _can_use_fused_split_l2norm(
    q_3d: torch.Tensor,
    k_3d: torch.Tensor,
) -> bool:
    num_heads = q_3d.shape[1]
    dim = q_3d.shape[2]
    return (
        _is_pow2(num_heads)
        and _is_pow2(dim)
        and num_heads * dim <= 1024
        and q_3d.stride(1) == dim
        and k_3d.stride(1) == dim
        and q_3d.stride(0) == k_3d.stride(0)
        and q_3d.stride(0) >= num_heads * dim
    )


def glm5next_qk_l2norm(
    q: torch.Tensor,
    k: torch.Tensor,
    eps: float = _GLM5NEXT_DEFAULT_L2NORM_EPS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fuse Q and K L2Norm into one 40-core persistent Triton launch (handles strided inputs)."""
    if q.shape != k.shape or q.ndim < 2:
        raise ValueError(
            f"Expected matching Q/K shapes with ndim >= 2, got {q.shape} and {k.shape}"
        )

    if q.numel() == 0:
        return (
            torch.empty(q.shape, dtype=q.dtype, device=q.device),
            torch.empty(k.shape, dtype=k.dtype, device=k.device),
        )

    q_3d = _as_3d_token_head_dim(q)
    k_3d = _as_3d_token_head_dim(k)
    dim = q.shape[-1]
    if (
        not HAS_TRITON_GLM5NEXT_A3_FUSED_OPS
        or q.device.type != "npu"
        or k.device != q.device
        or q_3d is None
        or k_3d is None
        or q_3d.stride(-1) != 1
        or k_3d.stride(-1) != 1
        or dim > 512
    ):
        return ref_glm5next_qk_l2norm(q, k, eps=eps)

    num_tokens, num_heads, _ = q_3d.shape
    q_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    k_out = torch.empty(k.shape, dtype=k.dtype, device=k.device)

    if _can_use_fused_split_l2norm(q_3d, k_3d):
        hd = num_heads * dim
        bt = 16 if hd >= 1024 else 32
        if num_tokens < 160:
            bt = 1
        num_t_tiles = triton.cdiv(num_tokens, bt)
        _glm5next_qk_fused_split_l2norm_kernel[
            (min(num_t_tiles, _GLM5NEXT_A3_NUM_CORES),)
        ](
            q_3d,
            k_3d,
            q_out,
            k_out,
            num_tokens,
            q_3d.stride(0),
            eps=eps,
            H=num_heads,
            D=dim,
            BT=bt,
        )
        return q_out, k_out

    total_rows = num_tokens * num_heads
    bt = 1 if total_rows <= 160 else 16
    num_tiles = triton.cdiv(total_rows, bt)
    bd = triton.next_power_of_2(dim)
    _glm5next_qk_l2norm_kernel[(min(num_tiles, _GLM5NEXT_A3_NUM_CORES),)](
        q_3d,
        k_3d,
        q_out,
        k_out,
        total_rows,
        num_heads,
        q_3d.stride(0),
        q_3d.stride(1),
        k_3d.stride(0),
        k_3d.stride(1),
        eps=eps,
        D=dim,
        BT=bt,
        BD=bd,
    )
    return q_out, k_out


def ref_glm5next_kda_gate_beta(
    gate: torch.Tensor,
    A_log: torch.Tensor,
    beta: torch.Tensor,
    head_dim: int,
    *,
    gate_bias: Optional[torch.Tensor] = None,
    beta_softplus: float = 1.0,
    threshold: float = 20.0,
    lower_bound: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch FP32 reference matching Ascend fused_kda_gate + beta.float().sigmoid()."""
    if gate.ndim == 3:
        gate_4d = gate.unflatten(-1, (-1, head_dim))
    elif gate.ndim == 4:
        gate_4d = gate
    else:
        raise ValueError(f"Expected 3D or 4D gate tensor, got {gate.shape}")
    heads = gate_4d.shape[-2]
    if A_log.numel() != heads:
        raise ValueError(
            f"A_log numel ({A_log.numel()}) does not match num_heads ({heads})"
        )
    gf = gate_4d.float()
    if gate_bias is not None:
        gf = gf + gate_bias.float().view(1, 1, heads, head_dim)
    exp_a = A_log.float().reshape(1, 1, heads, 1).exp()
    if lower_bound is not None:
        g_out = float(lower_bound) * torch.sigmoid(exp_a * gf)
    else:
        scaled = gf * beta_softplus
        softplus = torch.where(
            scaled > threshold,
            gf,
            torch.log1p(torch.exp(scaled.clamp_max(threshold))) / beta_softplus,
        )
        g_out = -exp_a * softplus
    b_out = beta.float().sigmoid()
    return g_out.contiguous(), b_out.contiguous()


def glm5next_kda_gate_beta(
    gate: torch.Tensor,
    A_log: torch.Tensor,
    beta: torch.Tensor,
    head_dim: int,
    *,
    gate_bias: Optional[torch.Tensor] = None,
    beta_softplus: float = 1.0,
    threshold: float = 20.0,
    lower_bound: Optional[float] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fuse Ascend KDA gate activation and beta sigmoid into one persistent Triton launch.

    Returns ``None`` when the input layout/shape is outside the fused kernel's
    supported envelope so callers can fall back to ``fused_kda_gate``.
    """
    if gate.ndim == 3:
        gate_4d = gate.unflatten(-1, (-1, head_dim))
    elif gate.ndim == 4:
        gate_4d = gate
    else:
        return None
    if gate_4d.shape[0] != 1 or beta.shape != gate_4d.shape[:3]:
        return None
    num_tokens = gate_4d.shape[1]
    num_heads = gate_4d.shape[2]
    if (
        gate_4d.shape[3] != head_dim
        or A_log.numel() != num_heads
        or (gate_bias is not None and gate_bias.numel() != num_heads * head_dim)
    ):
        return None
    if num_tokens == 0:
        return (
            torch.empty(gate_4d.shape, dtype=torch.float32, device=gate.device),
            torch.empty(beta.shape, dtype=torch.float32, device=beta.device),
        )
    if (
        not HAS_TRITON_GLM5NEXT_A3_FUSED_OPS
        or gate.device.type != "npu"
        or beta.device != gate.device
        or not gate_4d.is_contiguous()
        or not beta.is_contiguous()
        or not A_log.is_contiguous()
        or (gate_bias is not None and not gate_bias.is_contiguous())
        or not _is_pow2(num_heads)
        or not _is_pow2(head_dim)
        or num_heads * head_dim > 1024
    ):
        return None

    g_out = torch.empty(gate_4d.shape, dtype=torch.float32, device=gate.device)
    b_out = torch.empty(beta.shape, dtype=torch.float32, device=beta.device)
    hd = num_heads * head_dim
    bt = 8 if hd >= 1024 else 16
    if num_tokens < 160:
        bt = 1
    num_t_tiles = triton.cdiv(num_tokens, bt)
    _glm5next_kda_gate_beta_kernel[(min(num_t_tiles, _GLM5NEXT_A3_NUM_CORES),)](
        gate_4d,
        A_log,
        gate_bias if gate_bias is not None else A_log,
        beta,
        g_out,
        b_out,
        num_tokens,
        beta_sp=float(beta_softplus),
        threshold=float(threshold),
        lower_bound=float(lower_bound) if lower_bound is not None else 0.0,
        H=num_heads,
        D=head_dim,
        HAS_BIAS=gate_bias is not None,
        USE_LOWER_BOUND=lower_bound is not None,
        BT=bt,
    )
    return g_out, b_out


def ref_glm5next_rms_norm_gated(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-5,
    activation: str = "sigmoid",
) -> torch.Tensor:
    """Pure-PyTorch reference for inference RMSNormGated."""
    if activation not in ("sigmoid", "silu", "swish"):
        raise ValueError(f"Unsupported activation: {activation}")
    xf = x.float()
    gf = g.float()
    wf = weight.float()
    rstd = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    y = xf * rstd * wf
    sig = torch.sigmoid(gf)
    if activation == "sigmoid":
        y = y * sig
    else:
        y = y * gf * sig
    return y.to(x.dtype)


def glm5next_rms_norm_gated(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-5,
    activation: str = "sigmoid",
    inplace: bool = True,
) -> Optional[torch.Tensor]:
    """40-core persistent inference RMSNormGated without allocating rstd.

    Returns ``None`` when outside the fast path so callers fall back to
    ``FusedRMSNormGated``.
    """
    if (
        activation not in ("sigmoid", "silu", "swish")
        or x.shape != g.shape
        or x.ndim < 2
        or weight.ndim != 1
        or weight.shape[0] != x.shape[-1]
    ):
        return None
    dim = x.shape[-1]
    if x.numel() == 0:
        return x if inplace else torch.empty_like(x)
    if (
        not HAS_TRITON_GLM5NEXT_A3_FUSED_OPS
        or x.device.type != "npu"
        or g.device != x.device
        or weight.device != x.device
        or not x.is_contiguous()
        or not g.is_contiguous()
        or not weight.is_contiguous()
        or not _is_pow2(dim)
        or dim > 256
    ):
        return None

    total_rows = x.numel() // dim
    y = x if inplace else torch.empty_like(x)
    bt = 64 if dim <= 128 else 32
    if total_rows < 160:
        bt = 1
    num_tiles = triton.cdiv(total_rows, bt)
    _glm5next_rms_norm_gated_kernel[(min(num_tiles, _GLM5NEXT_A3_NUM_CORES),)](
        x,
        g,
        y,
        weight,
        total_rows,
        eps=float(eps),
        D=dim,
        BT=bt,
        USE_SILU=activation in ("silu", "swish"),
    )
    return y
