# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU tests for Z-Image fused Q/K ZImageRMSNorm + interleaved RoPE."""

from __future__ import annotations

import sys
import types
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.diffusion import (
    can_use_zimage_qk_rmsnorm_rope_npu,
    zimage_qk_rmsnorm_rope_npu,
)
from sglang.kernels.ops.diffusion.norm import zimage_qk_rmsnorm_npu_triton as npu_mod
from sglang.kernels.registry import registry
from sglang.kernels.spec import DeviceType, KernelBackend, PlatformInfo

HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()


def _ref_zimage_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    def _norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        y = xc * torch.rsqrt(xc.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (y * w).to(x.dtype)

    qn = _norm(q, qw)
    kn = _norm(k, kw)
    b, s = q.shape[:2]
    half = q.shape[-1] // 2
    if positions is not None:
        # Matches rotary_embedding/utils.py:196-202 + fallback_npu BF16 RoPE path.
        idx = positions.to(torch.long).reshape(b, s)
        cs = cos_sin_cache[idx].to(q.dtype)
        c = cs[..., :half].unsqueeze(2)
        sn = cs[..., half:].unsqueeze(2)

        def _rot(t: torch.Tensor) -> torch.Tensor:
            t0 = t[..., 0::2]
            t1 = t[..., 1::2]
            o0 = t0 * c - t1 * sn
            o1 = t1 * c + t0 * sn
            return torch.stack((o0, o1), dim=-1).flatten(-2)

        return _rot(qn), _rot(kn)

    # Matches RotaryEmbedding.forward_npu -> _apply_rotary_emb_complex (FP32).
    cs = cos_sin_cache[:s].unsqueeze(0).expand(b, s, -1)
    c = cs[..., :half].unsqueeze(2)
    sn = cs[..., half:].unsqueeze(2)

    def _rot_fp32(t: torch.Tensor) -> torch.Tensor:
        t0 = t[..., 0::2].float()
        t1 = t[..., 1::2].float()
        o0 = (t0 * c - t1 * sn).to(t.dtype)
        o1 = (t1 * c + t0 * sn).to(t.dtype)
        return torch.stack((o0, o1), dim=-1).flatten(-2)

    return _rot_fp32(qn), _rot_fp32(kn)


def test_cpu_rejection_and_registry_capabilities():
    """Z-Image NPU QK+RoPE rejects CPU tensors and registers NPU-only capability."""
    q = torch.randn(1, 8, 30, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 30, 128, dtype=torch.bfloat16)
    w = torch.randn(128, dtype=torch.bfloat16)
    cs = torch.randn(8, 128, dtype=torch.float32)

    assert not can_use_zimage_qk_rmsnorm_rope_npu(q, k, w, w, 128, cs)
    with pytest.raises(ValueError):
        zimage_qk_rmsnorm_rope_npu(q, k, w, w, 1e-5, cs)

    npu_specs = [
        s
        for s in registry.get("diffusion.zimage_qk_rmsnorm_rope_npu")
        if s.is_available(PlatformInfo(device_type=DeviceType.NPU))
    ]
    assert len(npu_specs) == 1
    assert npu_specs[0].backend == KernelBackend.TRITON
    cuda_specs = [
        s
        for s in registry.get("diffusion.zimage_qk_rmsnorm_rope_npu")
        if s.is_available(
            PlatformInfo(
                device_type=DeviceType.CUDA, cuda_arch_major=9, cuda_arch_minor=0
            )
        )
    ]
    assert cuda_specs == []


def test_zimage_npu_helper_rejects_non_zimage_norm_and_hooks():
    """Model helper rejects custom norm subclasses, mismatched eps, and hooks."""
    from sglang.multimodal_gen.runtime.models.dits.zimage import (
        ZImageRMSNorm,
        zimage_npu_qk_rmsnorm_rope,
    )

    q = torch.randn(1, 8, 30, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 30, 128, dtype=torch.bfloat16)
    cs = torch.randn(8, 128, dtype=torch.float32)
    nq = ZImageRMSNorm(128, eps=1e-5)
    nk = ZImageRMSNorm(128, eps=1e-5)
    nk_diff_eps = ZImageRMSNorm(128, eps=1e-6)

    class _SubNorm(ZImageRMSNorm):
        pass

    assert zimage_npu_qk_rmsnorm_rope(q, k, nq, nk_diff_eps, 128, cs) is None
    assert zimage_npu_qk_rmsnorm_rope(q, k, _SubNorm(128), nk, 128, cs) is None
    handle = nq.register_forward_hook(lambda m, inp, out: out)
    try:
        assert zimage_npu_qk_rmsnorm_rope(q, k, nq, nk, 128, cs) is None
    finally:
        handle.remove()

    from sglang.multimodal_gen.runtime.models.dits import zimage as zimage_mod

    with (
        mock.patch.object(zimage_mod, "request_allows_lossless", return_value=True),
        mock.patch.dict(
            "os.environ", {"SGLANG_ENABLE_DETERMINISTIC_INFERENCE": "0"}, clear=False
        ),
    ):
        assert zimage_mod._zimage_npu_lossless_fusions_enabled()
    with (
        mock.patch.object(zimage_mod, "request_allows_lossless", return_value=True),
        mock.patch.dict(
            "os.environ", {"SGLANG_ENABLE_DETERMINISTIC_INFERENCE": "1"}, clear=False
        ),
    ):
        assert not zimage_mod._zimage_npu_lossless_fusions_enabled()
    with (
        mock.patch.object(zimage_mod, "request_allows_lossless", return_value=False),
        mock.patch.dict(
            "os.environ", {"SGLANG_ENABLE_DETERMINISTIC_INFERENCE": "0"}, clear=False
        ),
    ):
        assert not zimage_mod._zimage_npu_lossless_fusions_enabled()


@pytest.mark.skipif(not HAS_NPU, reason="Ascend NPU required")
@pytest.mark.parametrize(
    "batch,seq_len,qh,kh,strided_qkv,use_pos",
    [
        (1, 17, 30, 30, True, False),
        (2, 65, 30, 30, True, False),
        (2, 33, 30, 6, True, False),
        (2, 41, 30, 30, True, True),
        (1, 19, 8, 4, False, True),
    ],
)
def test_zimage_qk_rmsnorm_rope_npu_parity(
    batch: int,
    seq_len: int,
    qh: int,
    kh: int,
    strided_qkv: bool,
    use_pos: bool,
):
    torch.manual_seed(42)
    dev = torch.device("npu")
    hd = 128
    eps = 1e-5
    if strided_qkv:
        qkv = torch.randn(
            batch, seq_len, (qh + 2 * kh) * hd, device=dev, dtype=torch.bfloat16
        )
        q3, k3, _ = qkv.split([qh * hd, kh * hd, kh * hd], dim=-1)
        q = q3.view(batch, seq_len, qh, hd)
        k = k3.view(batch, seq_len, kh, hd)
    else:
        q = torch.randn(batch, seq_len, qh, hd, device=dev, dtype=torch.bfloat16)
        k = torch.randn(batch, seq_len, kh, hd, device=dev, dtype=torch.bfloat16)

    qw = torch.nn.Parameter(torch.randn(hd, device=dev, dtype=torch.bfloat16))
    kw = torch.nn.Parameter(torch.randn(hd, device=dev, dtype=torch.bfloat16))
    cs_rows = batch * seq_len + 7 if use_pos else seq_len + 5
    angles = torch.randn(cs_rows, hd // 2, device=dev, dtype=torch.float32)
    cs = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()

    positions = None
    if use_pos:
        # Include both positive and negative indices to verify normalization.
        positions = torch.randint(
            -cs_rows, cs_rows, (batch * seq_len,), device=dev, dtype=torch.int64
        )

    with torch.no_grad():
        got_q, got_k = zimage_qk_rmsnorm_rope_npu(q, k, qw, kw, eps, cs, positions)
        ref_q, ref_k = _ref_zimage_qk_norm_rope(q, k, qw, kw, eps, cs, positions)
        assert got_q.is_contiguous() and got_k.is_contiguous()
        torch.testing.assert_close(got_q, ref_q, atol=6.25e-2, rtol=1.6e-2)
        torch.testing.assert_close(got_k, ref_k, atol=6.25e-2, rtol=1.6e-2)


@pytest.mark.skipif(not HAS_NPU, reason="Ascend NPU required")
def test_zimage_qk_rmsnorm_rope_npu_guards():
    """Verify autograd, compile, eps, FRACTAL_NZ, and device-keyed ACLGraph guards."""
    dev = torch.device("npu")
    q = torch.randn(1, 16, 30, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, 16, 30, 128, device=dev, dtype=torch.bfloat16)
    qw = torch.nn.Parameter(torch.randn(128, device=dev, dtype=torch.bfloat16))
    kw = torch.nn.Parameter(torch.randn(128, device=dev, dtype=torch.bfloat16))
    cs = torch.randn(16, 128, device=dev, dtype=torch.float32)

    with torch.no_grad():
        assert can_use_zimage_qk_rmsnorm_rope_npu(q, k, qw, kw, 128, cs)
        assert not can_use_zimage_qk_rmsnorm_rope_npu(q, k, qw, kw, 128, None)
        assert not can_use_zimage_qk_rmsnorm_rope_npu(q, k, qw, kw, 128, cs[:8])
        for bad_eps in (0.0, -1e-5, float("nan"), float("inf"), True):
            assert not can_use_zimage_qk_rmsnorm_rope_npu(
                q, k, qw, kw, 128, cs, eps=bad_eps
            )

    with torch.enable_grad():
        assert not can_use_zimage_qk_rmsnorm_rope_npu(q, k, qw, kw, 128, cs)

    with torch.no_grad(), mock.patch("torch.compiler.is_compiling", return_value=True):
        assert not can_use_zimage_qk_rmsnorm_rope_npu(q, k, qw, kw, 128, cs)

    # Lazy-negative views rejected (storage pointer holds unnegated values).
    with torch.no_grad():
        assert not can_use_zimage_qk_rmsnorm_rope_npu(
            q, k, qw.detach()._neg_view(), kw, 128, cs
        )
        assert not can_use_zimage_qk_rmsnorm_rope_npu(q._neg_view(), k, qw, kw, 128, cs)

    import torch_npu

    with (
        torch.no_grad(),
        mock.patch.object(torch_npu, "get_npu_format", return_value=29),
    ):
        assert not can_use_zimage_qk_rmsnorm_rope_npu(q, k, qw, kw, 128, cs)

    # Device-keyed + positions.dtype-keyed ACLGraph cold-capture guard (safe on 1-NPU).
    saved_warmed = set(npu_mod._WARMED_SPECS)
    try:
        npu_mod._WARMED_SPECS.clear()
        with torch.no_grad():
            with mock.patch.object(
                torch.npu, "is_current_stream_capturing", return_value=True
            ):
                assert not can_use_zimage_qk_rmsnorm_rope_npu(q, k, qw, kw, 128, cs)
            _ = zimage_qk_rmsnorm_rope_npu(q, k, qw, kw, 1e-5, cs)
            with mock.patch.object(
                torch.npu, "is_current_stream_capturing", return_value=True
            ):
                assert can_use_zimage_qk_rmsnorm_rope_npu(q, k, qw, kw, 128, cs)
            # int64 warmup must not unblock int32 capture (distinct Triton pointer spec).
            pos64 = torch.arange(16, device=dev, dtype=torch.int64)
            pos32 = torch.arange(16, device=dev, dtype=torch.int32)
            _ = zimage_qk_rmsnorm_rope_npu(q, k, qw, kw, 1e-5, cs, pos64)
            with mock.patch.object(
                torch.npu, "is_current_stream_capturing", return_value=True
            ):
                assert can_use_zimage_qk_rmsnorm_rope_npu(q, k, qw, kw, 128, cs, pos64)
                assert not can_use_zimage_qk_rmsnorm_rope_npu(
                    q, k, qw, kw, 128, cs, pos32
                )
            # Re-key warmed entry to another device index; real device must stay blocked.
            other_dev = (q.device.index or 0) + 1
            rekeyed = {(other_dev, *k[1:]) for k in npu_mod._WARMED_SPECS}
            npu_mod._WARMED_SPECS.clear()
            npu_mod._WARMED_SPECS.update(rekeyed)
            with mock.patch.object(
                torch.npu, "is_current_stream_capturing", return_value=True
            ):
                assert not can_use_zimage_qk_rmsnorm_rope_npu(q, k, qw, kw, 128, cs)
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
            assert not can_use_zimage_qk_rmsnorm_rope_npu(q, k, qw, kw, 128, cs)
            assert not npu_mod._NPU_TRITON_READY
    finally:
        npu_mod._NPU_TRITON_READY = saved_ready


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
