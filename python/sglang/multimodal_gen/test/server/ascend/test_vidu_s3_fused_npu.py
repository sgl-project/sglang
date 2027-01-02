# SPDX-License-Identifier: Apache-2.0
"""Black-box numerical parity, layout, and guard invariants for Ascend NPU VIDU_S3_FUSED_OPS kernels."""

from __future__ import annotations

import types
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    can_use_vidu_dense_residual_and_norm_npu,
    can_use_vidu_dense_rms_affine_npu,
    can_use_vidu_qkv_qk_rmsnorm_rope_npu,
    can_use_vidu_refiner_residual_and_norm_npu,
    vidu_dense_residual_and_norm,
    vidu_dense_rms_affine,
    vidu_qkv_qk_rmsnorm_rope,
    vidu_refiner_residual_and_norm,
)
from sglang.kernels.ops.diffusion.norm import vidu_s3_fused_npu_triton as npu_fused_mod

try:
    import torch_npu
except ImportError:
    torch_npu = None


def _has_npu() -> bool:
    return torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()


def _ref_refiner_residual_and_norm(upd, gate, res, next_scale, selector=None, eps=1e-6):
    u = upd.float()
    u_norm = u * torch.rsqrt(u.square().mean(-1, keepdim=True) + eps)
    if selector is not None:
        idx = selector.long() if selector.dtype == torch.bool else selector
        c = upd.shape[-1]
        t = idx.numel()
        m = upd.numel() // c
        row_idx = torch.arange(m, device=upd.device) % t
        sel = idx[row_idx]
        g = gate.reshape(-1, c)[sel].reshape_as(upd).float()
        ns = next_scale.reshape(-1, c)[sel].reshape_as(upd).float()
    else:
        g = gate.float()
        ns = next_scale.float()
    new_res = res + (u_norm * g).to(torch.bfloat16)
    nrf = new_res.float()
    out_norm = (nrf * torch.rsqrt(nrf.square().mean(-1, keepdim=True) + eps) * ns).to(
        torch.bfloat16
    )
    return new_res, out_norm


def _ref_dense_rms_affine(x, scale, residual=None, eps=1e-6):
    xf = x.float()
    normed = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(
        torch.bfloat16
    )
    delta = normed * scale.to(torch.bfloat16)
    return delta if residual is None else residual + delta


def _ref_dense_residual_and_norm(upd, gate, res, next_scale, eps=1e-6):
    new_res = _ref_dense_rms_affine(upd, gate, res, eps=eps)
    out_norm = _ref_dense_rms_affine(new_res, next_scale, None, eps=eps)
    return new_res, out_norm


def _ref_qkv_qk_rmsnorm_rope(
    qkv,
    qw,
    kw,
    cos,
    sin,
    widths,
    *,
    round_norm_before_rope: bool,
    identity=None,
    return_raw_k: bool = False,
    eps: float = 1e-6,
):
    q, k, v = qkv.unbind(dim=2)
    qf = q.float()
    qf = qf * torch.rsqrt(qf.square().mean(-1, keepdim=True) + eps) * qw.float()
    kf = k.float()
    kf = kf * torch.rsqrt(kf.square().mean(-1, keepdim=True) + eps) * kw.float()
    raw_k = None
    if round_norm_before_rope:
        qf = qf.to(torch.bfloat16).float()
        k_bf16 = kf.to(torch.bfloat16)
        if return_raw_k:
            raw_k = k_bf16
        kf = k_bf16.float()

    rot_w = sum(widths)

    def _rot(x):
        parts = x[..., :rot_w].split(widths, dim=-1)
        c_parts = cos[..., : rot_w // 2].split([w // 2 for w in widths], dim=-1)
        s_parts = sin[..., : rot_w // 2].split([w // 2 for w in widths], dim=-1)
        out = []
        for p, cp, sp in zip(parts, c_parts, s_parts):
            a, b = p.chunk(2, dim=-1)
            cp_ = cp.float().unsqueeze(1)
            sp_ = sp.float().unsqueeze(1)
            out.append(torch.cat([a * cp_ - b * sp_, b * cp_ + a * sp_], dim=-1))
        if rot_w < x.shape[-1]:
            out.append(x[..., rot_w:])
        y = torch.cat(out, dim=-1).to(torch.bfloat16)
        if identity is not None:
            y = y + identity.to(torch.bfloat16)
        return y

    oq, ok, ov = _rot(qf), _rot(kf), v.contiguous()
    if return_raw_k:
        return oq, ok, ov, raw_k
    return oq, ok, ov


def test_cpu_rejection_and_registry_capabilities():
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    w = torch.randn(128, dtype=torch.bfloat16)
    assert not can_use_vidu_refiner_residual_and_norm_npu(x, w, x, w)
    assert not can_use_vidu_dense_rms_affine_npu(x, w, x)
    assert not can_use_vidu_dense_residual_and_norm_npu(x, w, x, w)

    qkv = torch.randn(4, 4, 3, 64, dtype=torch.bfloat16)
    qw = torch.randn(64, dtype=torch.bfloat16)
    cos = torch.randn(4, 32, dtype=torch.float32)
    assert not can_use_vidu_qkv_qk_rmsnorm_rope_npu(
        qkv, qw, qw, cos, cos, (64,), round_norm_before_rope=False
    )

    from sglang.kernels.registry import registry
    from sglang.kernels.spec import CapabilityRequirement, KernelBackend

    for op_name in (
        "diffusion.vidu_refiner_residual_and_norm",
        "diffusion.vidu_dense_rms_affine",
        "diffusion.vidu_dense_residual_and_norm",
        "diffusion.vidu_qkv_qk_rmsnorm_rope",
    ):
        spec = registry.get_backend(op_name, KernelBackend.TRITON)
        assert spec is not None
        assert CapabilityRequirement.NPU in spec.capabilities
        assert CapabilityRequirement.CUDA in spec.capabilities


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("c", [128, 2048, 3072, 4096])
@pytest.mark.parametrize(
    "selector_kind", [None, "bool", "int32", "int64", "int32_neg", "int64_neg"]
)
def test_vidu_refiner_residual_and_norm_npu_parity(c: int, selector_kind):
    dev = torch.device("npu:0")
    torch.manual_seed(42)
    t = 17
    upd = torch.randn(2, t, c, device=dev, dtype=torch.bfloat16)
    res = torch.randn(2, t, c, device=dev, dtype=torch.bfloat16)
    if selector_kind is None:
        gate = torch.randn(c, device=dev, dtype=torch.float32)
        nscale = torch.randn(c, device=dev, dtype=torch.float32)
        sel = None
    elif selector_kind in ("int32_neg", "int64_neg"):
        gate = torch.randn(2, c, device=dev, dtype=torch.float32)
        nscale = torch.randn(3, c, device=dev, dtype=torch.float32)
        sel_vals = [(-2 if i % 3 == 0 else -1 if i % 3 == 1 else 0) for i in range(t)]
        sel_dtype = torch.int32 if selector_kind == "int32_neg" else torch.int64
        sel = torch.tensor(sel_vals, device=dev, dtype=sel_dtype)
    else:
        gate = torch.randn(2, c, device=dev, dtype=torch.float32)
        nscale = torch.randn(2, c, device=dev, dtype=torch.float32)
        sel = torch.randint(0, 2, (t,), device=dev, dtype=torch.int64)
        if selector_kind == "bool":
            sel = sel.bool()
        elif selector_kind == "int32":
            sel = sel.to(torch.int32)

    ref_r, ref_n = _ref_refiner_residual_and_norm(upd, gate, res, nscale, selector=sel)
    got_r, got_n = vidu_refiner_residual_and_norm(upd, gate, res, nscale, selector=sel)
    torch.testing.assert_close(got_r, ref_r, atol=6.25e-2, rtol=1.6e-2)
    torch.testing.assert_close(got_n, ref_n, atol=6.25e-2, rtol=1.6e-2)
    assert (
        F.cosine_similarity(got_n.float().flatten(), ref_n.float().flatten(), dim=0)
        > 0.9999
    )


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("c", [128, 2048, 3072, 4096])
@pytest.mark.parametrize("has_res", [False, True])
def test_vidu_dense_kernels_npu_parity(c: int, has_res: bool):
    dev = torch.device("npu:0")
    torch.manual_seed(42)
    x = torch.randn(33, c, device=dev, dtype=torch.bfloat16)
    scale = torch.randn(c, device=dev, dtype=torch.bfloat16)
    res = torch.randn(33, c, device=dev, dtype=torch.bfloat16) if has_res else None

    ref = _ref_dense_rms_affine(x, scale, res)
    got = vidu_dense_rms_affine(x, scale, res)
    torch.testing.assert_close(got, ref, atol=6.25e-2, rtol=1.6e-2)

    if has_res:
        nscale = torch.randn(c, device=dev, dtype=torch.bfloat16)
        ref_r, ref_n = _ref_dense_residual_and_norm(x, scale, res, nscale)
        got_r, got_n = vidu_dense_residual_and_norm(x, scale, res, nscale)
        torch.testing.assert_close(got_r, ref_r, atol=6.25e-2, rtol=1.6e-2)
        torch.testing.assert_close(got_n, ref_n, atol=6.25e-2, rtol=1.6e-2)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize(
    "dim,widths,broadcast,round_norm,has_id,ret_raw_k",
    [
        (128, (32, 48, 48), False, False, False, False),
        (128, (44, 42, 42), False, True, True, True),
        (128, (32, 32, 32), False, True, True, True),  # partial 3-axis RoPE
        (128, (128,), False, False, False, False),  # full 1-axis
        (128, (64,), True, True, True, True),  # partial 1-axis + broadcast
        (64, (16, 24, 24), False, False, False, False),
    ],
)
def test_vidu_qkv_qk_rmsnorm_rope_npu_parity(
    dim: int,
    widths: tuple[int, ...],
    broadcast: bool,
    round_norm: bool,
    has_id: bool,
    ret_raw_k: bool,
):
    dev = torch.device("npu:0")
    torch.manual_seed(42)
    tokens, heads = 37, 12
    qkv = torch.randn(tokens, heads, 3, dim, device=dev, dtype=torch.bfloat16)
    qw = torch.nn.Parameter(
        torch.randn(dim, device=dev, dtype=torch.bfloat16), requires_grad=False
    )
    kw = torch.nn.Parameter(
        torch.randn(dim, device=dev, dtype=torch.bfloat16), requires_grad=False
    )
    c_rows = 1 if broadcast else tokens
    cos = torch.randn(c_rows, sum(widths) // 2, device=dev, dtype=torch.float32)
    sin = torch.randn(c_rows, sum(widths) // 2, device=dev, dtype=torch.float32)
    ident = torch.randn(dim, device=dev, dtype=torch.bfloat16) if has_id else None

    # Test pre-allocated destination slice (matching Refiner/Mini KV buffer writes).
    buf_q = torch.empty(tokens + 4, heads, dim, device=dev, dtype=torch.bfloat16)
    buf_k = torch.empty_like(buf_q)
    buf_v = torch.empty_like(buf_q)
    ref = _ref_qkv_qk_rmsnorm_rope(
        qkv,
        qw,
        kw,
        cos,
        sin,
        widths,
        round_norm_before_rope=round_norm,
        identity=ident,
        return_raw_k=ret_raw_k,
    )
    got = vidu_qkv_qk_rmsnorm_rope(
        qkv,
        qw,
        kw,
        cos,
        sin,
        widths,
        round_norm_before_rope=round_norm,
        identity=ident,
        out_q=buf_q[2 : 2 + tokens],
        out_k=buf_k[2 : 2 + tokens],
        out_v=buf_v[2 : 2 + tokens],
        return_raw_k=ret_raw_k,
    )
    assert torch.equal(got[2], ref[2])
    torch.testing.assert_close(got[0], ref[0], atol=6.25e-2, rtol=1.6e-2)
    torch.testing.assert_close(got[1], ref[1], atol=6.25e-2, rtol=1.6e-2)
    if ret_raw_k:
        torch.testing.assert_close(got[3], ref[3], atol=6.25e-2, rtol=1.6e-2)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_large_rows_above_65535_and_guards():
    dev = torch.device("npu:0")
    torch.manual_seed(42)
    # 70000 > 65535 grid limit
    x = torch.randn(70000, 64, device=dev, dtype=torch.bfloat16)
    sc = torch.randn(64, device=dev, dtype=torch.bfloat16)
    got = vidu_dense_rms_affine(x, sc)
    ref = _ref_dense_rms_affine(x, sc)
    torch.testing.assert_close(got, ref, atol=6.25e-2, rtol=1.6e-2)

    # Empty tensor (m == 0 / tokens == 0) handling and non-contiguous qkv/cos/sin views.
    empty_x = torch.empty(0, 128, device=dev, dtype=torch.bfloat16)
    empty_res = torch.empty(0, 128, device=dev, dtype=torch.bfloat16)
    w128 = torch.randn(128, device=dev, dtype=torch.bfloat16)
    assert vidu_dense_rms_affine(empty_x, w128).shape == (0, 128)
    er, en = vidu_dense_residual_and_norm(empty_x, w128, empty_res, w128)
    assert er.shape == (0, 128) and en.shape == (0, 128)
    er2, en2 = vidu_refiner_residual_and_norm(
        empty_x, w128.float(), empty_res, w128.float()
    )
    assert er2.shape == (0, 128) and en2.shape == (0, 128)

    empty_qkv = torch.empty(0, 4, 3, 64, device=dev, dtype=torch.bfloat16)
    w64 = torch.randn(64, device=dev, dtype=torch.bfloat16)
    c_b = torch.randn(1, 32, device=dev, dtype=torch.float32)
    eq, ek, ev = vidu_qkv_qk_rmsnorm_rope(
        empty_qkv, w64, w64, c_b, c_b, (64,), round_norm_before_rope=False
    )
    assert eq.shape == (0, 4, 64) and ek.shape == (0, 4, 64) and ev.shape == (0, 4, 64)

    # Non-contiguous qkv (stride(-1)==1, padded head stride) + non-contiguous cos/sin.
    qkv_pad = torch.randn(19, 6, 4, 64, device=dev, dtype=torch.bfloat16)[:, :, :3, :]
    cos_nc = torch.randn(19, 64, device=dev, dtype=torch.float32)[:, ::2]
    sin_nc = torch.randn(19, 64, device=dev, dtype=torch.float32)[:, ::2]
    assert not qkv_pad.is_contiguous() and not cos_nc.is_contiguous()
    gq, gk, gv = vidu_qkv_qk_rmsnorm_rope(
        qkv_pad, w64, w64, cos_nc, sin_nc, (16, 24, 24), round_norm_before_rope=True
    )
    rq, rk, rv = _ref_qkv_qk_rmsnorm_rope(
        qkv_pad, w64, w64, cos_nc, sin_nc, (16, 24, 24), round_norm_before_rope=True
    )
    assert torch.equal(gv, rv)
    torch.testing.assert_close(gq, rq, atol=6.25e-2, rtol=1.6e-2)
    torch.testing.assert_close(gk, rk, atol=6.25e-2, rtol=1.6e-2)

    # Shape & dtype hygiene guards (FP32 dense scale, 3D gate_scale, 1-row bool selector, (c, 1) scale).
    s = torch.randn(8, 128, device=dev, dtype=torch.bfloat16)
    w = torch.randn(128, device=dev, dtype=torch.bfloat16)
    assert can_use_vidu_dense_rms_affine_npu(s, w)
    assert not can_use_vidu_dense_rms_affine_npu(s, w.float())
    assert not can_use_vidu_dense_rms_affine_npu(s, w.unsqueeze(-1))
    assert not can_use_vidu_dense_residual_and_norm_npu(s, w.float(), s, w)
    assert not can_use_vidu_refiner_residual_and_norm_npu(
        s,
        torch.randn(1, 128, device=dev, dtype=torch.float32),
        s,
        torch.randn(1, 128, device=dev, dtype=torch.float32),
        selector=torch.zeros(8, device=dev, dtype=torch.bool),
    )
    assert not can_use_vidu_refiner_residual_and_norm_npu(
        s,
        torch.randn(2, 2, 128, device=dev, dtype=torch.float32),
        s,
        torch.randn(2, 2, 128, device=dev, dtype=torch.float32),
        selector=torch.zeros(8, device=dev, dtype=torch.int64),
    )

    with torch.enable_grad():
        assert not can_use_vidu_dense_rms_affine_npu(s.clone().requires_grad_(True), w)
    with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
        assert not can_use_vidu_dense_rms_affine_npu(s, w)
        with pytest.raises(ValueError):
            vidu_dense_rms_affine(s, w)
    with mock.patch.object(
        npu_fused_mod, "_get_current_dispatch_mode", return_value=object()
    ):
        assert not can_use_vidu_dense_rms_affine_npu(s, w)
    with mock.patch.object(torch_npu, "get_npu_format", return_value=29):
        assert not can_use_vidu_dense_rms_affine_npu(s, w)

    orig_avail = npu_fused_mod._NPUBACKEND_AVAILABLE
    npu_fused_mod._NPUBACKEND_AVAILABLE = False
    try:
        fake_driver = types.SimpleNamespace(
            active=types.SimpleNamespace(
                get_current_target=lambda: types.SimpleNamespace(backend="cuda")
            )
        )
        with mock.patch.object(npu_fused_mod.triton.runtime, "driver", fake_driver):
            assert not can_use_vidu_dense_rms_affine_npu(s, w)
    finally:
        npu_fused_mod._NPUBACKEND_AVAILABLE = orig_avail


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
