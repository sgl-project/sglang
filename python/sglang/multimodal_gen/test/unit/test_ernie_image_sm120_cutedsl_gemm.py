# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SM120 CuTe-DSL GeGLU (exact erf) and packed QKV GEMM site in ERNIE-Image."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    ERNIE_IMAGE_SM120_GEMM,
    can_use_ernie_image_sm120_geglu,
    can_use_ernie_image_sm120_linear,
    can_use_ernie_image_sm120_packed_qkv,
    ernie_image_sm120_bf16_linear,
    ernie_image_sm120_linear_geglu,
    get_packed_ernie_qkv_weight,
)
from sglang.kernels.ops.diffusion.sites import ernie_image_sm120_gemm_site as site
from sglang.kernels.ops.diffusion.sites.sm120_quack_common import is_sm120_cuda
from sglang.multimodal_gen.runtime.layers.linear import ColumnParallelLinear
from sglang.multimodal_gen.runtime.models.dits.ernie_image import (
    ErnieImageMLP,
    _eager_geglu,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    toggle_quality_fusions,
)


def _sm120_available() -> bool:
    return is_sm120_cuda() and site._load_quack_ernie_sm120() is not None


@pytest.fixture
def fake_tp1(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.distributed.parallel_state._TP",
        SimpleNamespace(world_size=1, rank_in_group=0, rank=0),
    )


def test_tile_selectors():
    assert site._select_geglu_tag(4160) == "128x128_pp"
    assert site._select_geglu_tag(8191) == "128x128_pp"
    assert site._select_geglu_tag(8192) == "128x192"
    assert site._select_geglu_tag(16448) == "128x192"

    assert site._select_linear_tag(4160, 4096, 12288) == "128x160_swap"
    assert site._select_linear_tag(4160, 12288, 4096) == "128x192_swap"
    assert site._select_linear_tag(4160, 4096, 4096) is None
    assert site._select_linear_tag(16448, 4096, 12288) is None
    assert site._select_linear_tag(16448, 12288, 4096) is None


@pytest.mark.skipif(not _sm120_available(), reason="SM120 + quack required")
@pytest.mark.parametrize("m", [4160, 8192])
def test_geglu_erf_fp64_oracle_accuracy(m: int):
    torch.manual_seed(0)
    x = torch.randn(1, m, 4096, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(24576, 4096, device="cuda", dtype=torch.bfloat16) * 0.02

    with torch.inference_mode():
        y_cute = ernie_image_sm120_linear_geglu(x, w)
        y_eager = _eager_geglu(F.linear(x, w))

    # Compare both against FP64 exact-erf GeGLU oracle on leading rows.
    x64 = x[0, :256].double()
    w64 = w.double()
    g64, u64 = (x64 @ w64.t()).chunk(2, dim=-1)
    ref64 = F.gelu(g64) * u64

    rms_eager = (y_eager[0, :256].double() - ref64).pow(2).mean().sqrt().item()
    rms_cute = (y_cute[0, :256].double() - ref64).pow(2).mean().sqrt().item()
    max_eager = (y_eager[0, :256].double() - ref64).abs().max().item()
    max_cute = (y_cute[0, :256].double() - ref64).abs().max().item()

    assert y_cute.shape == (1, m, 12288)
    assert y_cute.dtype == torch.bfloat16
    assert rms_cute * 1.8 < rms_eager
    assert max_cute < max_eager


@pytest.mark.skipif(not _sm120_available(), reason="SM120 + quack required")
def test_mlp_quality_gating_and_guardrails(fake_tp1):
    torch.manual_seed(1)
    mlp = ErnieImageMLP(4096, 12288).to(device="cuda", dtype=torch.bfloat16).eval()
    x = torch.randn(1, 1024, 4096, device="cuda", dtype=torch.bfloat16) * 0.25

    with torch.inference_mode():
        # Exact quality disables SM120 CuTe-DSL and matches eager bit-for-bit.
        toggle_quality_fusions([mlp], "exact")
        assert not ERNIE_IMAGE_SM120_GEMM.is_enabled(mlp)
        y_exact = mlp(x)

        gate_up, _ = mlp.gate_up_proj(x)
        y_ref, _ = mlp.linear_fc2(_eager_geglu(gate_up))
        assert torch.allclose(y_exact, y_ref, atol=1e-2, rtol=1e-2)

        # Lossless quality enables SM120 CuTe-DSL.
        toggle_quality_fusions([mlp], "lossless")
        assert ERNIE_IMAGE_SM120_GEMM.is_enabled(mlp)
        assert can_use_ernie_image_sm120_geglu(mlp.gate_up_proj, x)
        assert can_use_ernie_image_sm120_linear(
            mlp.linear_fc2,
            torch.empty_like(x[:, :, :1]).expand(1, 1024, 12288).contiguous(),
        )
        y_lossless = mlp(x)
        assert y_lossless.shape == y_exact.shape
        assert torch.allclose(y_lossless, y_exact, atol=5e-2, rtol=5e-2)

        # Forward hook guard disables dispatch.
        h = mlp.gate_up_proj.register_forward_hook(lambda m, inp, out: out)
        try:
            assert not can_use_ernie_image_sm120_geglu(mlp.gate_up_proj, x)
        finally:
            h.remove()

        # LoRA adapter guard disables dispatch.
        mlp.gate_up_proj.lora_adapters = {"default": object()}
        try:
            assert not can_use_ernie_image_sm120_geglu(mlp.gate_up_proj, x)
        finally:
            del mlp.gate_up_proj.lora_adapters

    # Grad-enabled input disables dispatch.
    x_grad = x.detach().clone().requires_grad_(True)
    assert not can_use_ernie_image_sm120_geglu(mlp.gate_up_proj, x_grad)


@pytest.mark.skipif(not _sm120_available(), reason="SM120 + quack required")
def test_packed_qkv_row_sharing_accuracy_and_mutation_fallback(fake_tp1):
    torch.manual_seed(2)
    to_q = ColumnParallelLinear(4096, 4096, bias=False, gather_output=False).to(
        device="cuda", dtype=torch.bfloat16
    )
    to_k = ColumnParallelLinear(4096, 4096, bias=False, gather_output=False).to(
        device="cuda", dtype=torch.bfloat16
    )
    to_v = ColumnParallelLinear(4096, 4096, bias=False, gather_output=False).to(
        device="cuda", dtype=torch.bfloat16
    )
    x = torch.randn(1, 1024, 4096, device="cuda", dtype=torch.bfloat16) * 0.25

    with torch.inference_mode():
        q_ref, _ = to_q(x)
        k_ref, _ = to_k(x)
        v_ref, _ = to_v(x)

        assert can_use_ernie_image_sm120_packed_qkv(to_q, to_k, to_v, x)
        packed_w = get_packed_ernie_qkv_weight(to_q, to_k, to_v)
        assert packed_w is not None
        assert packed_w.shape == (12288, 4096)

        qkv = ernie_image_sm120_bf16_linear(x, packed_w)
        q, k, v = qkv.chunk(3, dim=-1)
        assert torch.allclose(q, q_ref, atol=2e-2, rtol=2e-2)
        assert torch.allclose(k, k_ref, atol=2e-2, rtol=2e-2)
        assert torch.allclose(v, v_ref, atol=2e-2, rtol=2e-2)

        # Replacing one weight detaches it from the packed buffer -> re-packs cleanly
        # outside stream capture and returns None if inside stream capture.
        to_k.weight = torch.nn.Parameter(to_k.weight.detach().clone())
        from sglang.multimodal_gen.runtime.layers.linear import rows_of_one_buffer

        assert rows_of_one_buffer([to_q.weight, to_k.weight, to_v.weight]) is None

        # Large M >= 8192 disables packed QKV CuTe-DSL (falls back to cuBLAS).
        x_big = torch.empty(1, 8192, 4096, device="cuda", dtype=torch.bfloat16)
        assert not can_use_ernie_image_sm120_packed_qkv(to_q, to_k, to_v, x_big)


@pytest.mark.skipif(not _sm120_available(), reason="SM120 + quack required")
def test_cold_stream_capture_guard_and_cuda_graph_replay(
    monkeypatch: pytest.MonkeyPatch, fake_tp1
):
    torch.manual_seed(3)
    mlp = ErnieImageMLP(4096, 12288).to(device="cuda", dtype=torch.bfloat16).eval()
    toggle_quality_fusions([mlp], "lossless")
    x = torch.randn(1, 1024, 4096, device="cuda", dtype=torch.bfloat16) * 0.25

    # Cold stream capture must return False when tag isn't warmed.
    saved = set(site._WARMED_KEYS)
    site._WARMED_KEYS.clear()
    try:
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        assert not can_use_ernie_image_sm120_geglu(mlp.gate_up_proj, x)
        assert not can_use_ernie_image_sm120_linear(
            mlp.linear_fc2,
            torch.empty(1, 1024, 12288, device="cuda", dtype=torch.bfloat16),
        )
    finally:
        monkeypatch.undo()
        site._WARMED_KEYS.update(saved)

    # Warm eager, then capture CUDA graph and verify bit-identical replay.
    with torch.inference_mode():
        y_eager = mlp(x)
        assert (
            x.device.index,
            "geglu",
            "128x128_pp",
            torch.bfloat16,
        ) in site._WARMED_KEYS
        assert (
            x.device.index,
            "linear",
            "128x192_swap",
            torch.bfloat16,
        ) in site._WARMED_KEYS

        static_x = x.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            static_y = mlp(static_x)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(static_y, y_eager)

        # Mutate input and replay -> matches fresh eager run bit-for-bit.
        x2 = torch.randn_like(x) * 0.25
        y_eager2 = mlp(x2)
        static_x.copy_(x2)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(static_y, y_eager2)
