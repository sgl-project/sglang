# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Ascend NPU fused Triton NormScaleShift and ScaleResidualNormScaleShift."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    can_use_norm_scale_shift_npu,
    fused_norm_scale_shift_npu,
    fused_scale_residual_norm_scale_shift_npu,
)

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None

HAS_NPU = torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()
skip_no_npu = pytest.mark.skipif(not HAS_NPU, reason="Requires Ascend NPU")


def _reference_norm_scale_shift(
    *,
    residual: torch.Tensor | None,
    x: torch.Tensor,
    gate: torch.Tensor | int | None,
    shift: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    norm_type: str,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
    xf = x.float()
    if residual is not None:
        rf = residual.float()
        if isinstance(gate, int):
            res_f = rf + xf
        elif gate is None:
            res_f = rf + xf
        elif gate.dim() == 4:
            nf = gate.shape[1]
            fl = x.shape[1] // nf
            res_f = rf + (xf.unflatten(1, (nf, fl)) * gate.float()).flatten(1, 2)
        else:
            res_f = rf + xf * gate.float()
        inp = res_f
    else:
        res_f = None
        inp = xf

    if norm_type == "rms":
        rstd = torch.rsqrt(inp.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = inp * rstd
        if weight is not None:
            normed = normed * weight.float()
    else:
        normed = F.layer_norm(
            inp,
            (x.shape[-1],),
            weight.float() if weight is not None else None,
            bias.float() if bias is not None else None,
            eps=eps,
        )

    def _expand(p: torch.Tensor) -> torch.Tensor:
        pf = p.float()
        if pf.dim() == 4:
            nf = pf.shape[1]
            fl = x.shape[1] // nf
            return pf.expand(-1, -1, fl, -1).reshape(x.shape)
        if pf.dim() == 2 and pf.shape[0] == x.shape[0]:
            return pf.unsqueeze(1)
        return pf

    out = (normed * (1.0 + _expand(scale)) + _expand(shift)).to(x.dtype)
    if res_f is not None:
        return out, res_f.to(x.dtype)
    return out


def test_validation_guards_on_cpu():
    x = torch.randn(1, 16, 64, dtype=torch.bfloat16)
    s = torch.randn(1, 1, 64, dtype=torch.bfloat16)
    assert not can_use_norm_scale_shift_npu(
        x, s, s, None, None, norm_type="layer", residual=x, gate=1
    )
    if HAS_NPU:
        with pytest.raises(ValueError, match="NPU tensor"):
            fused_norm_scale_shift_npu(
                x=x,
                shift=s,
                scale=s,
                weight=None,
                bias=None,
                norm_type="layer",
                eps=1e-6,
            )


@skip_no_npu
@pytest.mark.parametrize("norm_type", ["layer", "rms"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 64, 1536),
        (2, 128, 2240),
        (1, 256, 3072),
        (1, 128, 4096),
        (1, 64, 5120),
        (1, 64, 6144),
    ],
)
@pytest.mark.parametrize("affine", [False, True])
def test_scale_residual_norm_scale_shift_shapes(norm_type, dtype, shape, affine):
    torch.manual_seed(42)
    b, seq_len, hidden = shape
    dev = torch.device("npu:0")
    residual = torch.randn(b, seq_len, hidden, device=dev, dtype=dtype)
    x = torch.randn(b, seq_len, hidden, device=dev, dtype=dtype)
    gate = torch.randn(b, 1, hidden, device=dev, dtype=dtype) * 0.25
    scale = torch.randn(b, 1, hidden, device=dev, dtype=dtype) * 0.1
    shift = torch.randn(b, 1, hidden, device=dev, dtype=dtype) * 0.1
    weight = torch.randn(hidden, device=dev, dtype=torch.float32) if affine else None
    bias = (
        torch.randn(hidden, device=dev, dtype=torch.float32)
        if (affine and norm_type == "layer")
        else None
    )

    with torch.no_grad():
        assert can_use_norm_scale_shift_npu(
            x,
            shift,
            scale,
            weight,
            bias,
            norm_type=norm_type,
            residual=residual,
            gate=gate,
        )
        out, res_out = fused_scale_residual_norm_scale_shift_npu(
            residual=residual,
            x=x,
            gate=gate,
            shift=shift,
            scale=scale,
            weight=weight,
            bias=bias,
            norm_type=norm_type,
            eps=1e-6,
        )
        ref_out, ref_res = _reference_norm_scale_shift(
            residual=residual,
            x=x,
            gate=gate,
            shift=shift,
            scale=scale,
            weight=weight,
            bias=bias,
            norm_type=norm_type,
            eps=1e-6,
        )

    atol = 3e-2 if dtype == torch.bfloat16 else 1e-2
    rtol = 2e-2 if dtype == torch.bfloat16 else 1e-2
    torch.testing.assert_close(res_out.float(), ref_res.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(out.float(), ref_out.float(), atol=atol, rtol=rtol)


@skip_no_npu
@pytest.mark.parametrize(
    "gate_kind", ["int1", "bcast1", "per_batch", "per_frame", "per_token"]
)
@pytest.mark.parametrize(
    "mod_kind", ["scalar", "bcast1", "per_batch", "per_frame", "per_token"]
)
def test_gate_and_modulation_broadcast_modes(gate_kind, mod_kind):
    torch.manual_seed(7)
    dev = torch.device("npu:0")
    b, num_frames, frame_len, hidden = 2, 4, 16, 1536
    seq_len = num_frames * frame_len
    residual = torch.randn(b, seq_len, hidden, device=dev, dtype=torch.bfloat16)
    x = torch.randn(b, seq_len, hidden, device=dev, dtype=torch.bfloat16)

    def _make(kind):
        if kind == "int1":
            return 1
        if kind == "scalar":
            return torch.tensor(0.15, device=dev, dtype=torch.bfloat16)
        if kind == "bcast1":
            return torch.randn(1, 1, hidden, device=dev, dtype=torch.bfloat16) * 0.2
        if kind == "per_batch":
            return torch.randn(b, 1, hidden, device=dev, dtype=torch.bfloat16) * 0.2
        if kind == "per_frame":
            return (
                torch.randn(b, num_frames, 1, hidden, device=dev, dtype=torch.bfloat16)
                * 0.2
            )
        return torch.randn(b, seq_len, hidden, device=dev, dtype=torch.bfloat16) * 0.2

    gate = _make(gate_kind)
    scale = _make(mod_kind)
    shift = _make(mod_kind)

    with torch.no_grad():
        assert can_use_norm_scale_shift_npu(
            x, shift, scale, None, None, norm_type="layer", residual=residual, gate=gate
        )
        out, res_out = fused_scale_residual_norm_scale_shift_npu(
            residual=residual,
            x=x,
            gate=gate,
            shift=shift,
            scale=scale,
            weight=None,
            bias=None,
            norm_type="layer",
            eps=1e-6,
        )
        ref_out, ref_res = _reference_norm_scale_shift(
            residual=residual,
            x=x,
            gate=gate,
            shift=shift,
            scale=scale,
            weight=None,
            bias=None,
            norm_type="layer",
            eps=1e-6,
        )
        out_nss = fused_norm_scale_shift_npu(
            x=x,
            shift=shift,
            scale=scale,
            weight=None,
            bias=None,
            norm_type="layer",
            eps=1e-6,
        )
        ref_nss = _reference_norm_scale_shift(
            residual=None,
            x=x,
            gate=None,
            shift=shift,
            scale=scale,
            weight=None,
            bias=None,
            norm_type="layer",
            eps=1e-6,
        )

    torch.testing.assert_close(res_out.float(), ref_res.float(), atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(out.float(), ref_out.float(), atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(out_nss.float(), ref_nss.float(), atol=3e-2, rtol=2e-2)


@skip_no_npu
def test_large_mean_offset_centered_variance_stability():
    """Verify centered variance stays accurate when input rows have a large mean offset."""
    torch.manual_seed(11)
    dev = torch.device("npu:0")
    x = torch.randn(1, 128, 6144, device=dev, dtype=torch.bfloat16) + 50.0
    scale = torch.randn(1, 1, 6144, device=dev, dtype=torch.bfloat16) * 0.1
    shift = torch.randn(1, 1, 6144, device=dev, dtype=torch.bfloat16) * 0.1
    with torch.no_grad():
        out = fused_norm_scale_shift_npu(
            x=x,
            shift=shift,
            scale=scale,
            weight=None,
            bias=None,
            norm_type="layer",
            eps=1e-6,
        )
        ref = _reference_norm_scale_shift(
            residual=None,
            x=x,
            gate=None,
            shift=shift,
            scale=scale,
            weight=None,
            bias=None,
            norm_type="layer",
            eps=1e-6,
        )
    torch.testing.assert_close(out.float(), ref.float(), atol=3e-2, rtol=2e-2)


@skip_no_npu
def test_guards_and_error_handling(monkeypatch):
    dev = torch.device("npu:0")
    x = torch.randn(1, 16, 256, device=dev, dtype=torch.bfloat16)
    s = torch.randn(1, 1, 256, device=dev, dtype=torch.bfloat16)

    with torch.enable_grad():
        assert not can_use_norm_scale_shift_npu(
            x, s, s, None, None, norm_type="layer", residual=x, gate=1
        )

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with torch.no_grad():
        assert not can_use_norm_scale_shift_npu(
            x, s, s, None, None, norm_type="layer", residual=x, gate=1
        )
    monkeypatch.undo()

    # Small standalone LayerNorm+3D modulation defers to native CANN path
    with torch.no_grad():
        assert not can_use_norm_scale_shift_npu(
            x, s, s, None, None, norm_type="layer", residual=None, gate=None
        )
        # Standalone RMSNorm is always eligible
        assert can_use_norm_scale_shift_npu(
            x, s, s, None, None, norm_type="rms", residual=None, gate=None
        )

    with pytest.raises(ValueError, match="norm_type"):
        fused_norm_scale_shift_npu(
            x=x, shift=s, scale=s, weight=None, bias=None, norm_type="group", eps=1e-6
        )
    with pytest.raises(ValueError, match="gate == 1"):
        fused_scale_residual_norm_scale_shift_npu(
            residual=x,
            x=x,
            gate=2,
            shift=s,
            scale=s,
            weight=None,
            bias=None,
            norm_type="layer",
            eps=1e-6,
        )
    with pytest.raises(ValueError, match="RMSNorm does not accept a bias"):
        fused_norm_scale_shift_npu(
            x=x,
            shift=s,
            scale=s,
            weight=torch.ones(256, device=dev),
            bias=torch.zeros(256, device=dev),
            norm_type="rms",
            eps=1e-6,
        )

    # 2D [L, D] parameters broadcast over the batch axis in PyTorch, not per-batch,
    # so rank-2 tensors with shape[0] > 1 must fall back instead of mis-indexing.
    x_2b = torch.randn(2, 2, 256, device=dev, dtype=torch.bfloat16)
    s_2d = torch.randn(2, 256, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        assert not can_use_norm_scale_shift_npu(
            x_2b, s_2d, s_2d, None, None, norm_type="layer", residual=x_2b, gate=1
        )
        assert not can_use_norm_scale_shift_npu(
            x_2b, s, s, None, None, norm_type="layer", residual=x_2b, gate=s_2d
        )
    with pytest.raises(ValueError, match="Unsupported scale shape"):
        fused_scale_residual_norm_scale_shift_npu(
            residual=x_2b,
            x=x_2b,
            gate=1,
            shift=s,
            scale=s_2d,
            weight=None,
            bias=None,
            norm_type="layer",
            eps=1e-6,
        )

    # Mixed-dtype gate (e.g. fp32 gate with bf16 x/residual) promotes the
    # returned residual to fp32 in the eager NPU path and must stay on fallback.
    gate_fp32 = torch.randn(1, 1, 256, device=dev, dtype=torch.float32)
    with torch.no_grad():
        assert not can_use_norm_scale_shift_npu(
            x, s, s, None, None, norm_type="layer", residual=x, gate=gate_fp32
        )
    with pytest.raises(ValueError, match="same dtype"):
        fused_scale_residual_norm_scale_shift_npu(
            residual=x,
            x=x,
            gate=gate_fp32,
            shift=s,
            scale=s,
            weight=None,
            bias=None,
            norm_type="layer",
            eps=1e-6,
        )
