# SPDX-License-Identifier: Apache-2.0
"""Unit tests for HiDream-O1-Image SM120 CuTe-DSL SwiGLU and BF16 GEMMs."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    HIDREAM_O1_SM120_GEMM,
    can_use_hidream_o1_sm120_linear,
    can_use_hidream_o1_sm120_swiglu,
    hidream_o1_sm120_bf16_linear,
    hidream_o1_sm120_linear_swiglu,
)
from sglang.kernels.ops.diffusion.sites.hidream_o1_sm120_gemm_site import (
    _WARMED_KEYS,
    _is_sm12x_cuda,
    _load_quack_hidream_sm120,
    _select_linear_tag,
    _select_swiglu_tag,
)
from sglang.multimodal_gen.configs.models.dits.hidream_o1_image import (
    HiDreamO1ImageArchConfig,
)
from sglang.multimodal_gen.runtime.models.dits.hidream_o1_image import (
    HiDreamO1Attention,
    HiDreamO1MLP,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    toggle_quality_fusions,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

_IS_SM120_QUACK = _is_sm12x_cuda() and _load_quack_hidream_sm120() is not None
requires_sm12x = pytest.mark.skipif(
    not _IS_SM120_QUACK, reason="Requires Blackwell SM120 GPU with quack CuTe-DSL"
)


@pytest.fixture(autouse=True)
def _single_rank_tp(monkeypatch):
    fake_tp = SimpleNamespace(world_size=1, rank_in_group=0, rank=0)
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.distributed.parallel_state._TP", fake_tp
    )


def test_tile_selector_guardrails():
    # SwiGLU covers all production HiDream-O1 resolutions (1024..8320).
    assert _select_swiglu_tag(512, 4096, 12288) is None
    assert _select_swiglu_tag(1088, 4096, 12288) == "128x160"
    assert _select_swiglu_tag(2176, 4096, 12288) == "128x128"
    assert _select_swiglu_tag(4130, 4096, 12288) == "128x192"
    assert _select_swiglu_tag(8320, 4096, 12288) == "128x192"

    # Plain GEMM guardrails reject regressing shapes and pick winners.
    assert _select_linear_tag(1088, 12288, 4096) is None
    assert _select_linear_tag(3920, 12288, 4096) is None
    assert _select_linear_tag(4130, 12288, 4096) == "128x192_sw"
    assert _select_linear_tag(8320, 12288, 4096) is None

    assert _select_linear_tag(3630, 4096, 6144) == "128x192"
    assert _select_linear_tag(3920, 4096, 6144) is None
    assert _select_linear_tag(4130, 4096, 6144) == "128x160_sw"
    assert _select_linear_tag(4300, 4096, 6144) == "128x192_sw"

    assert _select_linear_tag(1088, 4096, 4096) is None
    assert _select_linear_tag(2176, 4096, 4096) == "128x192"
    assert _select_linear_tag(3630, 4096, 4096) == "128x160_sw"
    assert _select_linear_tag(4130, 4096, 4096) == "128x192"


@requires_sm12x
@torch.no_grad()
def test_swiglu_and_linear_fp64_oracle_accuracy():
    dev = torch.device("cuda")
    torch.manual_seed(0)
    m, k, n = 4130, 4096, 12288
    x = torch.randn(1, m, k, device=dev, dtype=torch.bfloat16) * 0.05
    w_gu = torch.randn(2 * n, k, device=dev, dtype=torch.bfloat16) * 0.05

    # Reference eager BF16 vs FP64 oracle on prefix rows.
    ref64 = F.silu(x[0, :256].double() @ w_gu[:n].double().t()) * (
        x[0, :256].double() @ w_gu[n:].double().t()
    )
    gu = F.linear(x, w_gu)
    g, u = gu.chunk(2, dim=-1)
    eager = F.silu(g) * u
    fused = hidream_o1_sm120_linear_swiglu(x, w_gu)
    assert fused.shape == (1, m, n)

    rms_eager = (eager[0, :256].double() - ref64).pow(2).mean().sqrt().item()
    rms_fused = (fused[0, :256].double() - ref64).pow(2).mean().sqrt().item()
    assert rms_fused < rms_eager * 0.65

    # Plain BF16 linear vs FP64 oracle.
    w_qkv = torch.randn(6144, k, device=dev, dtype=torch.bfloat16) * 0.05
    lin_ref64 = x[0, :256].double() @ w_qkv.double().t()
    lin_eager = F.linear(x, w_qkv)
    lin_fused = hidream_o1_sm120_bf16_linear(x, w_qkv)
    rms_lin_eager = (
        (lin_eager[0, :256].double() - lin_ref64).pow(2).mean().sqrt().item()
    )
    rms_lin_fused = (
        (lin_fused[0, :256].double() - lin_ref64).pow(2).mean().sqrt().item()
    )
    assert rms_lin_fused <= rms_lin_eager * 1.05 + 1e-6


@requires_sm12x
@torch.no_grad()
def test_hidream_mlp_and_attention_quality_gates_guards_and_cuda_graph():
    dev = torch.device("cuda")
    torch.manual_seed(42)
    mlp = (
        HiDreamO1MLP(hidden_size=4096, intermediate_size=12288, hidden_act="silu")
        .to(device=dev, dtype=torch.bfloat16)
        .eval()
    )
    for p in mlp.parameters():
        p.normal_(mean=0.0, std=0.02)

    x = torch.randn(1, 4130, 4096, device=dev, dtype=torch.bfloat16)
    assert not HIDREAM_O1_SM120_GEMM.is_enabled(mlp)
    exact_out = mlp(x)

    # toggle_quality_fusions enables for lossless and disables for exact.
    toggle_quality_fusions([mlp], "exact")
    assert not HIDREAM_O1_SM120_GEMM.is_enabled(mlp)
    assert torch.equal(mlp(x), exact_out)

    toggle_quality_fusions([mlp], "lossless")
    assert HIDREAM_O1_SM120_GEMM.is_enabled(mlp)
    try:
        assert can_use_hidream_o1_sm120_swiglu(mlp.gate_up_proj, mlp.act_fn, x)
        swiglu_calls = 0
        linear_calls = 0
        orig_sw = hidream_o1_sm120_linear_swiglu
        orig_lin = hidream_o1_sm120_bf16_linear

        def spy_sw(inp, w):
            nonlocal swiglu_calls
            swiglu_calls += 1
            return orig_sw(inp, w)

        def spy_lin(inp, w):
            nonlocal linear_calls
            linear_calls += 1
            return orig_lin(inp, w)

        with (
            patch(
                "sglang.multimodal_gen.runtime.models.dits.hidream_o1_image.hidream_o1_sm120_linear_swiglu",
                side_effect=spy_sw,
            ),
            patch(
                "sglang.multimodal_gen.runtime.models.dits.hidream_o1_image.hidream_o1_sm120_bf16_linear",
                side_effect=spy_lin,
            ),
        ):
            fused_out = mlp(x)
        assert swiglu_calls == 1
        assert linear_calls == 1
        torch.testing.assert_close(fused_out, exact_out, rtol=5e-2, atol=6e-2)

        # Hook, LoRA, grad, and cold stream-capture guards all disable safely.
        h = mlp.gate_up_proj.register_forward_hook(lambda _m, _i, out: out)
        try:
            assert not can_use_hidream_o1_sm120_swiglu(mlp.gate_up_proj, mlp.act_fn, x)
        finally:
            h.remove()
        mlp.down_proj.lora_adapters = {"dummy": object()}
        try:
            assert not can_use_hidream_o1_sm120_linear(
                mlp.down_proj,
                torch.empty(1, 4130, 12288, device=dev, dtype=torch.bfloat16),
            )
        finally:
            del mlp.down_proj.lora_adapters
        with torch.enable_grad():
            assert not can_use_hidream_o1_sm120_swiglu(mlp.gate_up_proj, mlp.act_fn, x)

        saved = set(_WARMED_KEYS)
        _WARMED_KEYS.clear()
        try:
            with patch("torch.cuda.is_current_stream_capturing", return_value=True):
                assert not can_use_hidream_o1_sm120_swiglu(
                    mlp.gate_up_proj, mlp.act_fn, x
                )
        finally:
            _WARMED_KEYS.update(saved)

        # CUDA graph capture + bit-exact replay determinism.
        x_buf = x.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_buf = mlp(x_buf)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(y_buf, fused_out)
    finally:
        toggle_quality_fusions([mlp], "exact")
    assert not HIDREAM_O1_SM120_GEMM.is_enabled(mlp)


@requires_sm12x
@torch.no_grad()
def test_hidream_attention_qkv_and_o_proj_dispatch():
    dev = torch.device("cuda")
    torch.manual_seed(7)
    cfg = HiDreamO1ImageArchConfig(num_hidden_layers=1)
    attn = (
        HiDreamO1Attention(cfg, {AttentionBackendEnum.TORCH_SDPA})
        .to(device=dev, dtype=torch.bfloat16)
        .eval()
    )
    for p in attn.parameters():
        p.normal_(mean=0.0, std=0.02)

    m = 4130
    x = torch.randn(1, m, 4096, device=dev, dtype=torch.bfloat16)
    cos = torch.ones(1, m, 128, device=dev, dtype=torch.bfloat16)
    sin = torch.zeros(1, m, 128, device=dev, dtype=torch.bfloat16)

    exact_out = attn(x, cos, sin, attention_mask=None, num_causal_tokens=34)
    toggle_quality_fusions([attn], "lossless")
    try:
        calls = []
        orig_lin = hidream_o1_sm120_bf16_linear

        def spy(inp, w):
            calls.append(tuple(w.shape))
            return orig_lin(inp, w)

        with patch(
            "sglang.multimodal_gen.runtime.models.dits.hidream_o1_image.hidream_o1_sm120_bf16_linear",
            side_effect=spy,
        ):
            fused_out = attn(x, cos, sin, attention_mask=None, num_causal_tokens=34)
        assert calls == [(6144, 4096), (4096, 4096)]
        torch.testing.assert_close(fused_out, exact_out, rtol=5e-2, atol=6e-2)
    finally:
        toggle_quality_fusions([attn], "exact")
