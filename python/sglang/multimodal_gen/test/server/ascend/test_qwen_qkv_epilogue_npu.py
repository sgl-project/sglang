# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU parity, layout, and guard tests for Qwen-Image QKV epilogue."""

from __future__ import annotations

import sys
import types
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    can_use_qwen_qkv_epilogue_npu,
    try_fused_qwen_qkv_epilogue,
    try_fused_qwen_qkv_epilogue_npu,
)
from sglang.kernels.ops.diffusion.rope import qwen_qkv_epilogue_npu_triton as npu_mod

try:
    import torch_npu
except ImportError:
    torch_npu = None


def _has_npu() -> bool:
    return torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()


def _ref_qwen_qkv_epilogue(
    img_q,
    img_k,
    img_v,
    txt_q,
    txt_k,
    txt_v,
    img_q_weight,
    img_k_weight,
    txt_q_weight,
    txt_k_weight,
    img_cache,
    txt_cache,
    img_eps,
    txt_eps,
):
    def _norm_rope(x, w, cache, eps):
        xc = x.contiguous()
        xf = xc.float()
        y = (
            xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * w.float()
        ).to(xc.dtype)
        half = xc.shape[-1] // 2
        c = cache[: xc.shape[1], :half].view(1, xc.shape[1], 1, half)
        s = cache[: xc.shape[1], half:].view(1, xc.shape[1], 1, half)
        y0 = y[..., 0::2].float()
        y1 = y[..., 1::2].float()
        o0 = (y0 * c - y1 * s).to(xc.dtype)
        o1 = (y1 * c + y0 * s).to(xc.dtype)
        return torch.stack((o0, o1), dim=-1).flatten(-2)

    iq_o = _norm_rope(img_q, img_q_weight, img_cache, img_eps)
    ik_o = _norm_rope(img_k, img_k_weight, img_cache, img_eps)
    tq_o = _norm_rope(txt_q, txt_q_weight, txt_cache, txt_eps)
    tk_o = _norm_rope(txt_k, txt_k_weight, txt_cache, txt_eps)
    return (
        torch.cat([tq_o, iq_o], dim=1),
        torch.cat([tk_o, ik_o], dim=1),
        torch.cat([txt_v.contiguous(), img_v.contiguous()], dim=1),
    )


def test_cpu_rejection_and_registry_capabilities():
    x = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
    w = torch.randn(128, dtype=torch.bfloat16)
    cache = torch.randn(8, 128, dtype=torch.float32)
    assert not can_use_qwen_qkv_epilogue_npu(x, x, x, x, x, x, w, w, w, w, cache, cache)
    assert (
        try_fused_qwen_qkv_epilogue_npu(
            x, x, x, x, x, x, w, w, w, w, cache, cache, 1e-6, 1e-6
        )
        is None
    )

    from sglang.kernels.registry import registry
    from sglang.kernels.spec import KernelBackend, PlatformInfo

    jit_spec = registry.get_backend("diffusion.qwen_qkv_epilogue", KernelBackend.JIT)
    triton_spec = registry.get_backend(
        "diffusion.qwen_qkv_epilogue", KernelBackend.TRITON
    )
    assert jit_spec is not None and jit_spec.is_available(PlatformInfo("cuda", 9, 0))
    assert not jit_spec.is_available(PlatformInfo("npu"))
    assert triton_spec is not None and triton_spec.is_available(PlatformInfo("npu"))
    assert not triton_spec.is_available(PlatformInfo("cuda", 9, 0))


def test_qwen_image_deterministic_env_guard_uses_common_helper():
    import pathlib

    qwen_path = (
        pathlib.Path(__file__).resolve().parents[3]
        / "runtime"
        / "models"
        / "dits"
        / "qwen_image.py"
    )
    src = qwen_path.read_text()
    assert "envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE" not in src
    assert 'get_bool_env_var("SGLANG_ENABLE_DETERMINISTIC_INFERENCE")' in src


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "batch,img_tokens,txt_tokens,heads",
    [
        (1, 17, 7, 1),
        (1, 17, 7, 3),
        (1, 17, 7, 4),
        (2, 65, 19, 24),
    ],
)
def test_qwen_qkv_epilogue_npu_parity_and_layouts(
    dtype, batch, img_tokens, txt_tokens, heads
):
    dev = torch.device("npu:0")
    head_dim = 128
    torch.manual_seed(42)

    img_qkv = [
        torch.randn(batch, img_tokens, heads, head_dim, device=dev, dtype=dtype)
        for _ in range(3)
    ]
    txt_qkv = [
        torch.randn(batch, txt_tokens, heads, head_dim, device=dev, dtype=dtype)
        for _ in range(3)
    ]
    weights = [
        torch.nn.Parameter(torch.randn(head_dim, device=dev, dtype=dtype))
        for _ in range(4)
    ]
    img_ang = torch.randn(
        img_tokens + 5, head_dim // 2, device=dev, dtype=torch.float32
    )
    txt_ang = torch.randn(
        txt_tokens + 3, head_dim // 2, device=dev, dtype=torch.float32
    )
    img_cache = torch.cat([img_ang.cos(), img_ang.sin()], dim=-1).contiguous()
    txt_cache = torch.cat([txt_ang.cos(), txt_ang.sin()], dim=-1).contiguous()

    expected = _ref_qwen_qkv_epilogue(
        *img_qkv, *txt_qkv, *weights, img_cache, txt_cache, 1e-6, 1e-5
    )

    img_packed = torch.cat([t.flatten(2) for t in img_qkv], dim=-1)
    txt_packed = torch.cat([t.flatten(2) for t in txt_qkv], dim=-1)
    img_views = [
        t.unflatten(-1, (heads, head_dim)) for t in img_packed.chunk(3, dim=-1)
    ]
    txt_views = [
        t.unflatten(-1, (heads, head_dim)) for t in txt_packed.chunk(3, dim=-1)
    ]

    atol = 6.25e-2 if dtype == torch.bfloat16 else 1.5e-2
    rtol = 1.6e-2 if dtype == torch.bfloat16 else 1e-2

    with torch.no_grad():
        for img_in, txt_in in (
            (img_qkv, txt_qkv),
            (img_views, txt_views),
            (img_qkv, txt_views),
            (img_views, txt_qkv),
        ):
            got = try_fused_qwen_qkv_epilogue(
                *img_in, *txt_in, *weights, img_cache, txt_cache, 1e-6, 1e-5
            )
            assert got is not None
            jq, jk, jv = got
            assert torch.equal(jv, expected[2])
            torch.testing.assert_close(jq, expected[0], atol=atol, rtol=rtol)
            torch.testing.assert_close(jk, expected[1], atol=atol, rtol=rtol)
            assert (
                F.cosine_similarity(
                    jq.float().flatten(), expected[0].float().flatten(), 0
                )
                > 0.99999
            )
            assert (
                F.cosine_similarity(
                    jk.float().flatten(), expected[1].float().flatten(), 0
                )
                > 0.99999
            )

        # Strided cos/sin cache views (stride(-1) == 1, stride(0) > head_dim)
        img_cache_strided = torch.cat([img_cache, img_cache], dim=-1)[:, :head_dim]
        txt_cache_strided = torch.cat([txt_cache, txt_cache], dim=-1)[:, :head_dim]
        assert (
            not img_cache_strided.is_contiguous()
            and not txt_cache_strided.is_contiguous()
        )
        got_strided = try_fused_qwen_qkv_epilogue(
            *img_views,
            *txt_views,
            *weights,
            img_cache_strided,
            txt_cache_strided,
            1e-6,
            1e-5,
        )
        assert got_strided is not None
        assert torch.equal(got_strided[2], expected[2])
        torch.testing.assert_close(got_strided[0], expected[0], atol=atol, rtol=rtol)
        torch.testing.assert_close(got_strided[1], expected[1], atol=atol, rtol=rtol)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_qwen_qkv_epilogue_npu_guards():
    dev = torch.device("npu:0")
    torch.manual_seed(42)
    x = torch.randn(1, 8, 4, 128, device=dev, dtype=torch.bfloat16)
    w = torch.randn(128, device=dev, dtype=torch.bfloat16)
    cache = torch.randn(8, 128, device=dev, dtype=torch.float32)

    # Unsupported head_dim
    x64 = torch.randn(1, 8, 4, 64, device=dev, dtype=torch.bfloat16)
    w64 = torch.randn(64, device=dev, dtype=torch.bfloat16)
    c64 = torch.randn(8, 64, device=dev, dtype=torch.float32)
    assert (
        try_fused_qwen_qkv_epilogue(
            x64, x64, x64, x64, x64, x64, w64, w64, w64, w64, c64, c64, 1e-6, 1e-6
        )
        is None
    )

    # Invalid eps guards (zero, negative, NaN, inf, bool)
    for bad_eps in (0.0, -1e-6, float("nan"), float("inf"), True):
        assert (
            try_fused_qwen_qkv_epilogue(
                x, x, x, x, x, x, w, w, w, w, cache, cache, bad_eps, 1e-6
            )
            is None
        )
        assert (
            try_fused_qwen_qkv_epilogue(
                x, x, x, x, x, x, w, w, w, w, cache, cache, 1e-6, bad_eps
            )
            is None
        )

    # torch.compile guard
    with mock.patch("torch.compiler.is_compiling", return_value=True):
        assert (
            try_fused_qwen_qkv_epilogue(
                x, x, x, x, x, x, w, w, w, w, cache, cache, 1e-6, 1e-6
            )
            is None
        )

    # Autograd guard: rejected with grad enabled, accepted under torch.no_grad()
    xg = x.clone().requires_grad_(True)
    assert (
        try_fused_qwen_qkv_epilogue(
            xg, x, x, x, x, x, w, w, w, w, cache, cache, 1e-6, 1e-6
        )
        is None
    )
    with torch.no_grad():
        assert can_use_qwen_qkv_epilogue_npu(
            xg, x, x, x, x, x, w, w, w, w, cache, cache
        )

    # Short cache guard
    short_cache = cache[:4]
    assert (
        try_fused_qwen_qkv_epilogue(
            x, x, x, x, x, x, w, w, w, w, short_cache, cache, 1e-6, 1e-6
        )
        is None
    )

    # Non-NPU Triton backend guard (positive-only cache)
    saved_ready = npu_mod._NPU_TRITON_READY
    try:
        npu_mod._NPU_TRITON_READY = False
        fake_driver = types.SimpleNamespace(
            active=types.SimpleNamespace(
                get_current_target=lambda: types.SimpleNamespace(backend="cuda")
            )
        )
        with mock.patch.object(npu_mod.triton.runtime, "driver", fake_driver):
            assert not can_use_qwen_qkv_epilogue_npu(
                x, x, x, x, x, x, w, w, w, w, cache, cache
            )
            assert not npu_mod._NPU_TRITON_READY
    finally:
        npu_mod._NPU_TRITON_READY = saved_ready

    # Cold ACLGraph capture guard before warmup, allowed after warmup
    saved_warmed = set(npu_mod._WARMED_SPECS)
    try:
        npu_mod._WARMED_SPECS.clear()
        with mock.patch.object(
            torch.npu, "is_current_stream_capturing", return_value=True
        ):
            assert not can_use_qwen_qkv_epilogue_npu(
                x, x, x, x, x, x, w, w, w, w, cache, cache
            )
        res = try_fused_qwen_qkv_epilogue(
            x, x, x, x, x, x, w, w, w, w, cache, cache, 1e-6, 1e-6
        )
        assert res is not None
        with mock.patch.object(
            torch.npu, "is_current_stream_capturing", return_value=True
        ):
            assert can_use_qwen_qkv_epilogue_npu(
                x, x, x, x, x, x, w, w, w, w, cache, cache
            )
    finally:
        npu_mod._WARMED_SPECS.clear()
        npu_mod._WARMED_SPECS.update(saved_warmed)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
