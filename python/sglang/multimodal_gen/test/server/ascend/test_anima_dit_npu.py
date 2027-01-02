# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU Triton tests for Anima DiT QK RMSNorm+RoPE and gated residual LayerNorm."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None

from sglang.kernels.ops.diffusion import (
    anima_gated_resnorm_npu,
    anima_qk_rmsnorm_rope_npu,
    can_use_anima_gated_resnorm_npu,
    can_use_anima_qk_rmsnorm_rope_npu,
)
from sglang.kernels.ops.diffusion.rope import anima_dit_npu_triton as anima_npu

_HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()


def _make_anima_rope(seq_len: int, device: torch.device):
    angles = torch.randn(seq_len, 64, device=device, dtype=torch.float32)
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos().contiguous(), angles.sin().contiguous()


def _eager_rms_norm(
    x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    xf = x.float()
    return (
        xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()
    ).to(x.dtype)


def _eager_anima_rope(q, k, cos, sin):
    c = cos[None, :, None, :]
    s = sin[None, :, None, :]
    q1, q2 = q.chunk(2, dim=-1)
    k1, k2 = k.chunk(2, dim=-1)
    return (
        (q.float() * c + torch.cat((-q2, q1), -1).float() * s).to(q.dtype),
        (k.float() * c + torch.cat((-k2, k1), -1).float() * s).to(k.dtype),
    )


def _eager_anima_gresln(res, upd, gate, scale, shift, eps: float = 1e-6):
    res_out = res + gate * upd
    norm_x = F.layer_norm(res_out, (res.shape[-1],), None, None, eps)
    out = norm_x * (1 + scale) + shift
    return out, res_out


def test_anima_npu_registry_and_non_npu_guards():
    from sglang.kernels.registry import registry
    from sglang.kernels.spec import CapabilityRequirement, KernelBackend

    for op_name in (
        "diffusion.anima_qk_rmsnorm_rope_npu",
        "diffusion.anima_gated_resnorm_npu",
    ):
        specs = registry.get(op_name)
        assert len(specs) == 1, (
            f"Expected single registry entry for {op_name}, got {specs}"
        )
        assert specs[0].backend == KernelBackend.TRITON
        assert CapabilityRequirement.NPU in specs[0].capabilities

    q = torch.randn(1, 32, 4, 128, dtype=torch.bfloat16)
    w = torch.randn(128, dtype=torch.bfloat16)
    cos, sin = _make_anima_rope(32, torch.device("cpu"))
    assert not can_use_anima_qk_rmsnorm_rope_npu(q, q, w, w, cos, sin)

    r = torch.randn(1, 32, 2048, dtype=torch.bfloat16)
    m = torch.randn(1, 1, 2048, dtype=torch.bfloat16)
    assert not can_use_anima_gated_resnorm_npu(r, r, m, m, m, min_rows=1)


@pytest.mark.skipif(not _HAS_NPU, reason="Requires Ascend NPU")
@pytest.mark.parametrize(
    "b,s,h,dtype",
    [
        (1, 1, 16, torch.bfloat16),
        (1, 32, 1, torch.bfloat16),
        (1, 64, 4, torch.float16),
        (1, 128, 8, torch.bfloat16),
        (1, 256, 16, torch.bfloat16),
        (1, 256, 16, torch.float16),
        (2, 128, 16, torch.bfloat16),
        (1, 96, 12, torch.bfloat16),
    ],
)
@torch.inference_mode()
def test_anima_qk_rmsnorm_rope_npu_parity(b, s, h, dtype):
    torch.manual_seed(42)
    device = torch.device("npu")
    q = torch.randn(b, s, h, 128, device=device, dtype=dtype)
    k = torch.randn(b, s, h, 128, device=device, dtype=dtype)
    wq = torch.randn(128, device=device, dtype=dtype)
    wk = torch.randn(128, device=device, dtype=dtype)
    cos, sin = _make_anima_rope(s, device)

    ref_q, ref_k = _eager_anima_rope(
        _eager_rms_norm(q, wq, 1e-6), _eager_rms_norm(k, wk, 1e-6), cos, sin
    )
    out_q, out_k = anima_qk_rmsnorm_rope_npu(q, k, wq, wk, cos, sin, eps=1e-6)
    assert out_q.shape == ref_q.shape and out_q.dtype == ref_q.dtype
    assert out_k.shape == ref_k.shape and out_k.dtype == ref_k.dtype
    atol = 3e-2 if dtype == torch.bfloat16 else 5e-3
    rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out_q.cpu(), ref_q.cpu(), atol=atol, rtol=rtol)
    torch.testing.assert_close(out_k.cpu(), ref_k.cpu(), atol=atol, rtol=rtol)


@pytest.mark.skipif(not _HAS_NPU, reason="Requires Ascend NPU")
@pytest.mark.parametrize(
    "b,s,dtype,mod_shape",
    [
        (1, 1, torch.bfloat16, (1, 1, 2048)),
        (1, 64, torch.bfloat16, (1, 1, 2048)),
        (1, 128, torch.float16, (1, 1, 2048)),
        (2, 64, torch.bfloat16, (2, 1, 2048)),
        (2, 96, torch.float16, (2, 2048)),
        (1, 33, torch.bfloat16, (2048,)),
    ],
)
@torch.inference_mode()
def test_anima_gated_resnorm_npu_parity(b, s, dtype, mod_shape):
    torch.manual_seed(43)
    device = torch.device("npu")
    res = torch.randn(b, s, 2048, device=device, dtype=dtype)
    upd = torch.randn(b, s, 2048, device=device, dtype=dtype)
    # Chunked strided modulation views matching AnimaAdaLayerNorm
    mod3 = torch.randn(mod_shape[:-1] + (3 * 2048,), device=device, dtype=dtype) * 0.1
    shift, scale, gate = mod3.chunk(3, dim=-1)

    g_b = gate.view(b if gate.shape[0] == b else 1, 1, 2048) if gate.ndim != 1 else gate
    sc_b = (
        scale.view(b if scale.shape[0] == b else 1, 1, 2048)
        if scale.ndim != 1
        else scale
    )
    sh_b = (
        shift.view(b if shift.shape[0] == b else 1, 1, 2048)
        if shift.ndim != 1
        else shift
    )
    ref_out, ref_res = _eager_anima_gresln(res, upd, g_b, sc_b, sh_b, eps=1e-6)
    out, res_out = anima_gated_resnorm_npu(
        res, upd, gate, scale, shift, eps=1e-6, min_rows=1
    )

    assert torch.equal(res_out.cpu(), ref_res.cpu())
    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    rtol = atol
    torch.testing.assert_close(out.cpu(), ref_out.cpu(), atol=atol, rtol=rtol)


@pytest.mark.skipif(not _HAS_NPU, reason="Requires Ascend NPU")
@torch.inference_mode()
def test_anima_gated_resnorm_large_mean_fp64_stability():
    torch.manual_seed(99)
    device = torch.device("npu")
    res = (
        1000.0 + 0.01 * torch.randn(1, 32, 2048, device=device, dtype=torch.float32)
    ).to(torch.bfloat16)
    upd = torch.zeros_like(res)
    gate = torch.zeros(1, 1, 2048, device=device, dtype=torch.bfloat16)
    scale = torch.randn(1, 1, 2048, device=device, dtype=torch.bfloat16) * 0.1
    shift = torch.randn(1, 1, 2048, device=device, dtype=torch.bfloat16) * 0.1

    r64 = res.cpu().double()
    m64 = r64.mean(dim=-1, keepdim=True)
    v64 = ((r64 - m64) ** 2).mean(dim=-1, keepdim=True)
    n64 = ((r64 - m64) * torch.rsqrt(v64 + 1e-6)).to(torch.bfloat16).double()
    ref = (n64 * (1.0 + scale.cpu().double()) + shift.cpu().double()).to(torch.bfloat16)
    out, res_out = anima_gated_resnorm_npu(
        res, upd, gate, scale, shift, eps=1e-6, min_rows=1
    )
    assert torch.isfinite(out).all()
    assert torch.equal(res_out.cpu(), res.cpu())
    torch.testing.assert_close(out.cpu(), ref, atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(not _HAS_NPU, reason="Requires Ascend NPU")
def test_anima_npu_guards_and_capture_isolation():
    device = torch.device("npu")
    q = torch.randn(1, 32, 4, 128, device=device, dtype=torch.bfloat16)
    w = torch.randn(128, device=device, dtype=torch.bfloat16)
    cos, sin = _make_anima_rope(32, device)
    r = torch.randn(1, 32, 2048, device=device, dtype=torch.bfloat16)
    m = torch.randn(1, 1, 2048, device=device, dtype=torch.bfloat16)

    # Reject lazy-negative view
    assert not can_use_anima_qk_rmsnorm_rope_npu(torch._neg_view(q), q, w, w, cos, sin)
    assert not can_use_anima_gated_resnorm_npu(
        torch._neg_view(r), r, m, m, m, min_rows=1
    )

    # Reject requires_grad under grad enabled
    with torch.enable_grad():
        qg = q.detach().clone().requires_grad_(True)
        rg = r.detach().clone().requires_grad_(True)
        assert not can_use_anima_qk_rmsnorm_rope_npu(qg, q, w, w, cos, sin)
        assert not can_use_anima_gated_resnorm_npu(rg, r, m, m, m, min_rows=1)

    # Reject FRACTAL_NZ (29)
    with patch.object(anima_npu.torch_npu, "get_npu_format", return_value=29):
        assert not can_use_anima_qk_rmsnorm_rope_npu(q, q, w, w, cos, sin)
        assert not can_use_anima_gated_resnorm_npu(r, r, m, m, m, min_rows=1)

    # Cross-device ACLGraph capture isolation (1-NPU safe) for both ops
    saved_specs = set(anima_npu._WARMED_SPECS)
    try:
        with torch.inference_mode():
            anima_npu._WARMED_SPECS.clear()
            anima_qk_rmsnorm_rope_npu(q, q, w, w, cos, sin, eps=1e-6)
            anima_gated_resnorm_npu(r, r, m, m, m, eps=1e-6, min_rows=1)
            dev_idx = anima_npu._npu_device_index(q.device)
            warmed = list(anima_npu._WARMED_SPECS)
            assert len(warmed) == 2
            anima_npu._WARMED_SPECS.clear()
            for k in warmed:
                anima_npu._WARMED_SPECS.add((k[0], dev_idx + 1, *k[2:]))
            with patch.object(
                torch.npu, "is_current_stream_capturing", return_value=True
            ):
                assert not can_use_anima_qk_rmsnorm_rope_npu(q, q, w, w, cos, sin)
                assert not can_use_anima_gated_resnorm_npu(r, r, m, m, m, min_rows=1)
    finally:
        anima_npu._WARMED_SPECS.clear()
        anima_npu._WARMED_SPECS.update(saved_specs)


@pytest.mark.skipif(not _HAS_NPU, reason="Requires Ascend NPU")
@torch.inference_mode()
def test_anima_model_dispatch_gates_and_hooks():
    from sglang.kernels.ops import diffusion as diff_ops
    from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )
    from sglang.multimodal_gen.runtime.models.dits import anima as anima_dit

    torch.manual_seed(7)
    device = torch.device("npu")
    dtype = torch.bfloat16

    exact_batch = SimpleNamespace(sampling_params=SimpleNamespace(quality="exact"))
    lossless_batch = SimpleNamespace(
        sampling_params=SimpleNamespace(quality="lossless")
    )

    # 1) AnimaAttention._norm_rope dispatch
    q = torch.randn(1, 64, 4, 128, device=device, dtype=dtype)
    k = torch.randn(1, 64, 4, 128, device=device, dtype=dtype)
    cos, sin = _make_anima_rope(64, device)
    attn_obj = SimpleNamespace(
        norm_q=RMSNorm(128, eps=1e-6).to(device=device, dtype=dtype),
        norm_k=RMSNorm(128, eps=1e-6).to(device=device, dtype=dtype),
    )

    hits = {"qk": 0, "gres": 0}
    orig_qk = diff_ops.anima_qk_rmsnorm_rope_npu
    orig_gres = diff_ops.anima_gated_resnorm_npu

    def _spy_qk(*a, **kw):
        hits["qk"] += 1
        return orig_qk(*a, **kw)

    def _spy_gres(*a, **kw):
        hits["gres"] += 1
        return orig_gres(*a, **kw)

    with (
        patch.object(diff_ops, "anima_qk_rmsnorm_rope_npu", side_effect=_spy_qk),
        patch.object(diff_ops, "anima_gated_resnorm_npu", side_effect=_spy_gres),
        patch.object(anima_npu, "_A5_MIN_GRES_ROWS", 64),
        patch.object(anima_npu, "_A2_MIN_GRES_ROWS", 64),
    ):
        # Default quality="exact" must NOT hit NPU lossless kernel
        with set_forward_context(0, None, forward_batch=exact_batch):
            assert not anima_dit._anima_npu_lossless_fusions_enabled()
            ref_q, ref_k = anima_dit.AnimaAttention._norm_rope(attn_obj, q, k, cos, sin)
            assert hits["qk"] == 0

        # SGLANG_ENABLE_DETERMINISTIC_INFERENCE=1 must bypass even under quality="lossless"
        with (
            patch.dict(os.environ, {"SGLANG_ENABLE_DETERMINISTIC_INFERENCE": "1"}),
            set_forward_context(0, None, forward_batch=lossless_batch),
        ):
            assert not anima_dit._anima_npu_lossless_fusions_enabled()
            anima_dit.AnimaAttention._norm_rope(attn_obj, q, k, cos, sin)
            assert hits["qk"] == 0

        # quality="lossless" hits NPU kernel and matches reference
        with set_forward_context(0, None, forward_batch=lossless_batch):
            assert anima_dit._anima_npu_lossless_fusions_enabled()
            out_q, out_k = anima_dit.AnimaAttention._norm_rope(attn_obj, q, k, cos, sin)
            assert hits["qk"] == 1
            torch.testing.assert_close(out_q.cpu(), ref_q.cpu(), atol=3e-2, rtol=2e-2)
            torch.testing.assert_close(out_k.cpu(), ref_k.cpu(), atol=3e-2, rtol=2e-2)

        # Global forward hook must bypass NPU kernel
        handle = torch.nn.modules.module.register_module_forward_hook(
            lambda m, i, o: None
        )
        try:
            with set_forward_context(0, None, forward_batch=lossless_batch):
                anima_dit.AnimaAttention._norm_rope(attn_obj, q, k, cos, sin)
                assert hits["qk"] == 1
        finally:
            handle.remove()

        # 2) _residual_then_norm dispatch
        norm_mod = anima_dit.AnimaAdaLayerNorm(2048, 256, gated=True).to(
            device=device, dtype=dtype
        )
        norm_mod.eval()
        res = torch.randn(1, 64, 2048, device=device, dtype=dtype)
        upd = torch.randn(1, 64, 2048, device=device, dtype=dtype)
        gate = torch.randn(1, 1, 2048, device=device, dtype=dtype) * 0.1
        vals = (
            torch.randn(1, 1, 2048, device=device, dtype=dtype) * 0.1,
            torch.randn(1, 1, 2048, device=device, dtype=dtype) * 0.1,
            torch.randn(1, 1, 2048, device=device, dtype=dtype) * 0.1,
        )

        with set_forward_context(0, None, forward_batch=exact_batch):
            ref_x, ref_res, ref_ng = anima_dit._residual_then_norm(
                norm_mod, res, upd, gate, None, None, vals
            )
            assert hits["gres"] == 0

        with set_forward_context(0, None, forward_batch=lossless_batch):
            out_x, out_res, out_ng = anima_dit._residual_then_norm(
                norm_mod, res, upd, gate, None, None, vals
            )
            assert hits["gres"] == 1
            assert torch.equal(out_res.cpu(), ref_res.cpu())
            assert out_ng is ref_ng
            torch.testing.assert_close(out_x.cpu(), ref_x.cpu(), atol=2e-2, rtol=2e-2)

            # Also verify norm_out (gated=False) returns next_gate=None
            norm_out_mod = anima_dit.AnimaAdaLayerNorm(2048, 256, gated=False).to(
                device=device, dtype=dtype
            )
            norm_out_mod.eval()
            out_x2, out_res2, out_ng2 = anima_dit._residual_then_norm(
                norm_out_mod, res, upd, gate, None, None, vals[:2]
            )
            assert hits["gres"] == 2
            assert out_ng2 is None
            assert torch.equal(out_res2.cpu(), ref_res.cpu())
            torch.testing.assert_close(out_x2.cpu(), ref_x.cpu(), atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
