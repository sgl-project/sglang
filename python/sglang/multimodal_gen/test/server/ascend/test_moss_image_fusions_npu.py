# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU tests for MOSSImage DiT fused Triton kernels."""

from __future__ import annotations

import sys
import types
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.diffusion import (
    can_defer_moss_gated_residual_npu,
    can_use_moss_gated_resnorm_npu,
    can_use_moss_norm_modulate_npu,
    can_use_moss_qk_rmsnorm_rope_npu,
    can_use_moss_situ_npu,
    moss_gated_resnorm_modulate_npu,
    moss_norm_modulate_npu,
    moss_qk_rmsnorm_rope_npu,
    moss_situ_softcap_mul_npu,
)
from sglang.kernels.ops.diffusion.norm import moss_image_fusions_npu_triton as npu_mod
from sglang.kernels.registry import registry
from sglang.kernels.spec import DeviceType, KernelBackend, PlatformInfo

HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()


def _ref_situ(hidden: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (
        25.0 * torch.tanh(hidden / 25.0)
    )


def _ref_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    return y.to(x.dtype) * weight


def _ref_norm_modulate(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    return _ref_rmsnorm(x, weight, eps) * (1.0 + scale[:, None]) + shift[:, None]


def _ref_gated_resnorm(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    updated = residual + update * gate[:, None]
    return _ref_norm_modulate(updated, weight, scale, shift, eps), updated


def _ref_qk_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, s = q.shape[:2]
    cos4 = cos.view(b, s, 1, -1)
    sin4 = sin.view(b, s, 1, -1)

    def _one(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        y = _ref_rmsnorm(x, w, eps)
        a, c = y.chunk(2, dim=-1)
        return y * cos4 + torch.cat((-c, a), dim=-1) * sin4

    return _one(q, qw), _one(k, kw)


def test_cpu_rejection_and_registry_capabilities():
    """All four NPU ops reject CPU tensors and register NPU-only capabilities."""
    x = torch.randn(1, 8, 3072, dtype=torch.bfloat16)
    m = torch.randn(1, 3072, dtype=torch.bfloat16)
    w = torch.randn(3072, dtype=torch.bfloat16)
    q = torch.randn(1, 8, 24, 128, dtype=torch.bfloat16)
    qw = torch.randn(128, dtype=torch.bfloat16)
    cs = torch.randn(8, 128, dtype=torch.bfloat16)

    assert not can_use_moss_situ_npu(x, x)
    assert not can_defer_moss_gated_residual_npu(x, x, m)
    assert not can_use_moss_gated_resnorm_npu(x, x, m, w, m, m)
    assert not can_use_moss_norm_modulate_npu(x, w, m, m)
    assert not can_use_moss_qk_rmsnorm_rope_npu(q, q, qw, qw, cs, cs)

    with pytest.raises(ValueError):
        moss_situ_softcap_mul_npu(x, x)
    with pytest.raises(ValueError):
        moss_gated_resnorm_modulate_npu(x, x, m, w, m, m)
    with pytest.raises(ValueError):
        moss_norm_modulate_npu(x, w, m, m)
    with pytest.raises(ValueError):
        moss_qk_rmsnorm_rope_npu(q, q, qw, qw, cs, cs)

    npu_plat = PlatformInfo(device_type=DeviceType.NPU)
    cuda_plat = PlatformInfo(
        device_type=DeviceType.CUDA, cuda_arch_major=9, cuda_arch_minor=0
    )
    for op_name, cuda_backend in (
        ("diffusion.moss_gated_resnorm_modulate", KernelBackend.JIT),
        ("diffusion.moss_norm_modulate", KernelBackend.JIT),
        ("diffusion.moss_qk_rmsnorm_rope", KernelBackend.JIT),
        ("diffusion.moss_situ_softcap_mul_npu", None),
    ):
        npu_specs = [s for s in registry.get(op_name) if s.is_available(npu_plat)]
        assert len(npu_specs) == 1
        assert npu_specs[0].backend == KernelBackend.TRITON
        cuda_specs = [s for s in registry.get(op_name) if s.is_available(cuda_plat)]
        if cuda_backend is None:
            assert cuda_specs == []
        else:
            assert len(cuda_specs) == 1
            assert cuda_specs[0].backend == cuda_backend


def test_moss_image_npu_deterministic_and_lossless_guards():
    """Model helper respects request_allows_lossless() and common.get_bool_env_var."""
    from sglang.multimodal_gen.runtime.models.dits import moss_image as moss_mod

    with (
        mock.patch.object(moss_mod, "request_allows_lossless", return_value=True),
        mock.patch.dict(
            "os.environ", {"SGLANG_ENABLE_DETERMINISTIC_INFERENCE": "0"}, clear=False
        ),
    ):
        assert moss_mod._npu_lossless_fusions_enabled()

    with (
        mock.patch.object(moss_mod, "request_allows_lossless", return_value=True),
        mock.patch.dict(
            "os.environ", {"SGLANG_ENABLE_DETERMINISTIC_INFERENCE": "1"}, clear=False
        ),
    ):
        assert not moss_mod._npu_lossless_fusions_enabled()

    with (
        mock.patch.object(moss_mod, "request_allows_lossless", return_value=False),
        mock.patch.dict(
            "os.environ", {"SGLANG_ENABLE_DETERMINISTIC_INFERENCE": "0"}, clear=False
        ),
    ):
        assert not moss_mod._npu_lossless_fusions_enabled()

    # Global forward hooks must suppress norm-module bypasses.
    assert not moss_mod._has_global_forward_hooks()
    h1 = torch.nn.modules.module.register_module_forward_pre_hook(lambda m, inp: None)
    try:
        assert moss_mod._has_global_forward_hooks()
    finally:
        h1.remove()
    h2 = torch.nn.modules.module.register_module_forward_hook(lambda m, inp, out: None)
    try:
        assert moss_mod._has_global_forward_hooks()
    finally:
        h2.remove()
    assert not moss_mod._has_global_forward_hooks()


@pytest.mark.skipif(not HAS_NPU, reason="Ascend NPU required")
@pytest.mark.parametrize(
    "batch,seq_len,dim,packed",
    [
        (1, 17, 128, False),
        (1, 65, 8192, True),
        (2, 33, 8192, True),
        (2, 19, 3072, False),
    ],
)
def test_moss_situ_npu_parity(batch: int, seq_len: int, dim: int, packed: bool):
    torch.manual_seed(42)
    dev = torch.device("npu")
    if packed:
        full = torch.randn(batch, seq_len, 2 * dim, device=dev, dtype=torch.bfloat16)
        hidden, gate = full.chunk(2, dim=-1)
    else:
        hidden = torch.randn(batch, seq_len, dim, device=dev, dtype=torch.bfloat16)
        gate = torch.randn(batch, seq_len, dim, device=dev, dtype=torch.bfloat16)

    got = moss_situ_softcap_mul_npu(hidden, gate)
    ref = _ref_situ(hidden, gate)
    assert got.is_contiguous()
    torch.testing.assert_close(got, ref, atol=1e-2, rtol=1.6e-2)
    same_sign = (got >= 0) == (ref >= 0)
    ulp_diff = (
        got.view(torch.uint16).to(torch.int32) - ref.view(torch.uint16).to(torch.int32)
    ).abs()
    assert (
        torch.where(same_sign, ulp_diff, torch.zeros_like(ulp_diff)).max().item() <= 1
    )


@pytest.mark.skipif(not HAS_NPU, reason="Ascend NPU required")
def test_moss_situ_npu_special_values():
    """Verify NaN propagation, zeros, subnormals, and extreme magnitudes."""
    dev = torch.device("npu")
    vals = torch.tensor(
        [
            0.0,
            -0.0,
            1e-6,
            -1e-6,
            1e-4,
            -1e-4,
            0.5,
            -0.5,
            4.0,
            -4.0,
            25.0,
            -25.0,
            100.0,
            -100.0,
            float("nan"),
            1.0,
        ],
        device=dev,
        dtype=torch.bfloat16,
    ).view(1, 1, 16)
    gate = torch.tensor(
        [
            0.0,
            1.0,
            -1e-6,
            1e-6,
            -1e-4,
            1e-4,
            -0.5,
            0.5,
            -4.0,
            4.0,
            -25.0,
            25.0,
            -100.0,
            100.0,
            1.0,
            float("nan"),
        ],
        device=dev,
        dtype=torch.bfloat16,
    ).view(1, 1, 16)
    got = moss_situ_softcap_mul_npu(vals, gate)
    ref = _ref_situ(vals, gate)
    assert torch.isnan(got[..., 14]).all() and torch.isnan(got[..., 15]).all()
    torch.testing.assert_close(got[..., :14], ref[..., :14], atol=1e-3, rtol=1e-2)


@pytest.mark.skipif(not HAS_NPU, reason="Ascend NPU required")
@pytest.mark.parametrize(
    "batch,seq_len,hidden,strided_mod",
    [
        (1, 17, 3072, False),
        (2, 65, 3072, True),
        (2, 33, 1536, True),
    ],
)
def test_moss_resnorm_and_norm_modulate_npu_parity(
    batch: int, seq_len: int, hidden: int, strided_mod: bool
):
    torch.manual_seed(42)
    dev = torch.device("npu")
    res = torch.randn(batch, seq_len, hidden, device=dev, dtype=torch.bfloat16)
    upd = torch.randn(batch, seq_len, hidden, device=dev, dtype=torch.bfloat16)
    w = torch.nn.Parameter(torch.randn(hidden, device=dev, dtype=torch.bfloat16))
    if strided_mod:
        # Matches modulation.unbind(1) in MOSSImage _Block (stride(0) = 6 * hidden).
        mod = torch.randn(batch, 6, hidden, device=dev, dtype=torch.bfloat16)
        shift, scale, gate, _, _, _ = mod.unbind(1)
    else:
        gate = torch.randn(batch, hidden, device=dev, dtype=torch.bfloat16)
        scale = torch.randn(batch, hidden, device=dev, dtype=torch.bfloat16)
        shift = torch.randn(batch, hidden, device=dev, dtype=torch.bfloat16)

    with torch.no_grad():
        got_o, got_r = moss_gated_resnorm_modulate_npu(res, upd, gate, w, scale, shift)
        ref_o, ref_r = _ref_gated_resnorm(res, upd, gate, w, scale, shift)
        assert torch.equal(got_r, ref_r)
        torch.testing.assert_close(got_o, ref_o, atol=6.25e-2, rtol=1.6e-2)

        got_nm = moss_norm_modulate_npu(res, w, scale, shift)
        ref_nm = _ref_norm_modulate(res, w, scale, shift)
        torch.testing.assert_close(got_nm, ref_nm, atol=6.25e-2, rtol=1.6e-2)


@pytest.mark.skipif(not HAS_NPU, reason="Ascend NPU required")
@pytest.mark.parametrize(
    "batch,seq_len,heads,strided_qkv",
    [
        (1, 17, 24, True),
        (2, 65, 24, True),
        (2, 33, 12, False),
    ],
)
def test_moss_qk_rmsnorm_rope_npu_parity(
    batch: int, seq_len: int, heads: int, strided_qkv: bool
):
    torch.manual_seed(42)
    dev = torch.device("npu")
    hd = 128
    if strided_qkv:
        qkv = torch.randn(
            batch, seq_len, 3 * heads * hd, device=dev, dtype=torch.bfloat16
        )
        q3, k3, _ = qkv.chunk(3, dim=-1)
        q = q3.unflatten(-1, (heads, hd))
        k = k3.unflatten(-1, (heads, hd))
    else:
        q = torch.randn(batch, seq_len, heads, hd, device=dev, dtype=torch.bfloat16)
        k = torch.randn(batch, seq_len, heads, hd, device=dev, dtype=torch.bfloat16)
    qw = torch.nn.Parameter(torch.randn(hd, device=dev, dtype=torch.bfloat16))
    kw = torch.nn.Parameter(torch.randn(hd, device=dev, dtype=torch.bfloat16))
    ang = torch.randn(batch * seq_len, hd // 2, device=dev, dtype=torch.float32)
    cos = (
        torch.cat([torch.cos(ang), torch.cos(ang)], dim=-1)
        .to(torch.bfloat16)
        .contiguous()
    )
    sin = (
        torch.cat([torch.sin(ang), torch.sin(ang)], dim=-1)
        .to(torch.bfloat16)
        .contiguous()
    )

    with torch.no_grad():
        got_q, got_k = moss_qk_rmsnorm_rope_npu(q, k, qw, kw, cos, sin)
        ref_q, ref_k = _ref_qk_rope(q, k, qw, kw, cos, sin)
        assert got_q.is_contiguous() and got_k.is_contiguous()
        torch.testing.assert_close(got_q, ref_q, atol=6.25e-2, rtol=1.6e-2)
        torch.testing.assert_close(got_k, ref_k, atol=6.25e-2, rtol=1.6e-2)


@pytest.mark.skipif(not HAS_NPU, reason="Ascend NPU required")
def test_moss_image_npu_guards():
    """Verify autograd, compile, eps, FRACTAL_NZ, and device-keyed ACLGraph guards."""
    dev = torch.device("npu")
    x = torch.randn(1, 16, 3072, device=dev, dtype=torch.bfloat16)
    m = torch.randn(1, 3072, device=dev, dtype=torch.bfloat16)
    w = torch.nn.Parameter(torch.randn(3072, device=dev, dtype=torch.bfloat16))
    q = torch.randn(1, 16, 24, 128, device=dev, dtype=torch.bfloat16)
    qw = torch.nn.Parameter(torch.randn(128, device=dev, dtype=torch.bfloat16))
    cs = torch.randn(16, 128, device=dev, dtype=torch.bfloat16)

    # nn.Parameter accepted under no_grad(), rejected under grad enabled
    with torch.no_grad():
        assert can_use_moss_norm_modulate_npu(x, w, m, m)
        assert can_use_moss_qk_rmsnorm_rope_npu(q, q, qw, qw, cs, cs)
    with torch.enable_grad():
        assert not can_use_moss_norm_modulate_npu(x, w, m, m)
        assert not can_use_moss_situ_npu(x.clone().requires_grad_(True), x)

    # torch.compile guard
    with torch.no_grad(), mock.patch("torch.compiler.is_compiling", return_value=True):
        assert not can_use_moss_situ_npu(x, x)
        assert not can_use_moss_gated_resnorm_npu(x, x, m, w, m, m)
        assert not can_use_moss_norm_modulate_npu(x, w, m, m)
        assert not can_use_moss_qk_rmsnorm_rope_npu(q, q, qw, qw, cs, cs)

    # Invalid eps rejected
    with torch.no_grad():
        for bad_eps in (0.0, -1e-6, float("nan"), float("inf"), True):
            assert not can_use_moss_norm_modulate_npu(x, w, m, m, eps=bad_eps)
            assert not can_use_moss_gated_resnorm_npu(x, x, m, w, m, m, eps=bad_eps)
            assert not can_use_moss_qk_rmsnorm_rope_npu(
                q, q, qw, qw, cs, cs, eps=bad_eps
            )

    # Lazy-negative views rejected (storage pointer holds unnegated values).
    with torch.no_grad():
        assert not can_use_moss_situ_npu(x._neg_view(), x)
        assert not can_use_moss_norm_modulate_npu(x, w.detach()._neg_view(), m, m)
        assert not can_use_moss_gated_resnorm_npu(x, x, m._neg_view(), w, m, m)
        assert not can_use_moss_qk_rmsnorm_rope_npu(
            q, q, qw.detach()._neg_view(), qw, cs, cs
        )

    # FRACTAL_NZ (format 29) rejected
    import torch_npu

    with (
        torch.no_grad(),
        mock.patch.object(torch_npu, "get_npu_format", return_value=29),
    ):
        assert not can_use_moss_situ_npu(x, x)
        assert not can_use_moss_norm_modulate_npu(x, w, m, m)
        assert not can_use_moss_qk_rmsnorm_rope_npu(q, q, qw, qw, cs, cs)

    # Device-keyed ACLGraph cold-capture guard (safe on 1-NPU runners).
    saved_warmed = set(npu_mod._WARMED_SPECS)
    try:
        npu_mod._WARMED_SPECS.clear()
        with torch.no_grad():
            with mock.patch.object(
                torch.npu, "is_current_stream_capturing", return_value=True
            ):
                assert not can_use_moss_norm_modulate_npu(x, w, m, m)
            _ = moss_norm_modulate_npu(x, w, m, m)
            with mock.patch.object(
                torch.npu, "is_current_stream_capturing", return_value=True
            ):
                assert can_use_moss_norm_modulate_npu(x, w, m, m)
            # Re-key warmed entry to another device index; real device must stay blocked.
            other_dev = (x.device.index or 0) + 1
            rekeyed = {(k[0], other_dev, *k[2:]) for k in npu_mod._WARMED_SPECS}
            npu_mod._WARMED_SPECS.clear()
            npu_mod._WARMED_SPECS.update(rekeyed)
            with mock.patch.object(
                torch.npu, "is_current_stream_capturing", return_value=True
            ):
                assert not can_use_moss_norm_modulate_npu(x, w, m, m)
    finally:
        npu_mod._WARMED_SPECS.clear()
        npu_mod._WARMED_SPECS.update(saved_warmed)

    # Non-NPU Triton driver rejected (positive-only cache)
    saved_ready = npu_mod._NPU_TRITON_READY
    try:
        npu_mod._NPU_TRITON_READY = False
        fake_driver = types.SimpleNamespace(
            active=types.SimpleNamespace(
                get_current_target=lambda: types.SimpleNamespace(backend="cuda")
            )
        )
        with (
            torch.no_grad(),
            mock.patch.object(npu_mod.triton.runtime, "driver", fake_driver),
        ):
            assert not can_use_moss_situ_npu(x, x)
            assert not npu_mod._NPU_TRITON_READY
    finally:
        npu_mod._NPU_TRITON_READY = saved_ready


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
