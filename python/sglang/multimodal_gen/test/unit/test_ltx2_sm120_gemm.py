# SPDX-License-Identifier: Apache-2.0
"""Unit tests for LTX-2 SM120 CuTe-DSL persistent BF16 GEMM+Bias and Linear+GELU."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    LTX2_SM120_GEMM,
    can_use_ltx2_sm120_linear,
    can_use_ltx2_sm120_linear_gelu,
    ltx2_sm120_bf16_linear,
    ltx2_sm120_linear_gelu_tanh,
)
from sglang.kernels.ops.diffusion.sites.ltx2_sm120_gemm_site import (
    _WARMED_KEYS,
    _load_quack_ltx2_sm120,
)
from sglang.kernels.ops.diffusion.sites.sm120_quack_common import is_sm120_cuda
from sglang.multimodal_gen.runtime.layers.lora.linear import wrap_with_lora_layer
from sglang.multimodal_gen.runtime.models.dits.ltx_2 import (
    LTX2Attention,
    LTX2FeedForward,
)

pytestmark = pytest.mark.usefixtures("single_process_model_parallel")


def _is_sm120_quack() -> bool:
    return is_sm120_cuda() and _load_quack_ltx2_sm120() is not None


requires_sm12x = pytest.mark.skipif(
    not _is_sm120_quack(), reason="SM120 CUDA GPU with quack required"
)


@requires_sm12x
@pytest.mark.parametrize(
    ("m", "k", "n"),
    [
        (6144, 4096, 4096),  # non-CFG proj4k (128x128_pp)
        (6144, 4096, 2048),  # non-CFG a2v.q (128x192_sw)
        (6144, 2048, 4096),  # non-CFG a2v.o (128x160_pp)
        (12288, 4096, 12288),  # CFG attn1.qkv (128x192)
        (12288, 4096, 4096),  # CFG attn1/2/kv (128x192_sw)
        (12288, 4096, 2048),  # CFG a2v.q (128x128_pp)
        (12288, 16384, 4096),  # CFG ff.proj_out (128x192_sw)
    ],
)
@torch.no_grad()
def test_ltx2_sm120_bf16_linear_fp64_oracle(m: int, k: int, n: int):
    torch.manual_seed(23)
    device = torch.device("cuda")
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device) * 0.1
    w = torch.randn(n, k, dtype=torch.bfloat16, device=device) * 0.05
    b = torch.randn(n, dtype=torch.bfloat16, device=device) * 1.2

    out = ltx2_sm120_bf16_linear(x, w, b)
    ref = F.linear(x, w, b)
    assert out.shape == (m, n)

    probe = torch.cat(
        (torch.arange(0, 64, device=device), torch.arange(m - 64, m, device=device))
    )
    y64 = x.index_select(0, probe).double() @ w.double().t() + b.double()
    rms_q = (out.index_select(0, probe).double() - y64).square().mean().sqrt().item()
    rms_r = (ref.index_select(0, probe).double() - y64).square().mean().sqrt().item()
    assert rms_q <= 1.05 * rms_r


@requires_sm12x
@pytest.mark.parametrize("m", [6144, 12288])
@torch.no_grad()
def test_ltx2_sm120_linear_gelu_fp64_oracle(m: int):
    torch.manual_seed(29)
    device = torch.device("cuda")
    k, n = 4096, 16384
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device) * 0.1
    w = torch.randn(n, k, dtype=torch.bfloat16, device=device) * 0.05
    b = torch.randn(n, dtype=torch.bfloat16, device=device) * 0.8

    out = ltx2_sm120_linear_gelu_tanh(x, w, b)
    ref = F.gelu(F.linear(x, w, b), approximate="tanh")
    assert out.shape == (m, n)

    probe = torch.cat(
        (torch.arange(0, 64, device=device), torch.arange(m - 64, m, device=device))
    )
    y64 = F.gelu(
        x.index_select(0, probe).double() @ w.double().t() + b.double(),
        approximate="tanh",
    )
    rms_q = (out.index_select(0, probe).double() - y64).square().mean().sqrt().item()
    rms_r = (ref.index_select(0, probe).double() - y64).square().mean().sqrt().item()
    assert rms_q <= 1.05 * rms_r


@requires_sm12x
@torch.no_grad()
def test_ltx2_ff_and_attn_mount_lora_hooks_and_cuda_graph():
    device = torch.device("cuda")
    ff = LTX2FeedForward(dim=2048, mult=4, bias=True).to(
        device=device, dtype=torch.bfloat16
    )
    for p in ff.parameters():
        p.normal_(mean=0.0, std=0.02)

    x_small = torch.randn(1, 1024, 2048, dtype=torch.bfloat16, device=device)
    x_cfg = torch.randn(2, 4096, 2048, dtype=torch.bfloat16, device=device)

    # Unmounted (quality="exact"): does not fire SM120 CuTe-DSL ops.
    assert not LTX2_SM120_GEMM.is_enabled(ff)
    with (
        patch(
            "sglang.multimodal_gen.runtime.models.dits.ltx_2.ltx2_sm120_linear_gelu_tanh",
            side_effect=AssertionError("must not fire when unmounted"),
        ),
        patch(
            "sglang.multimodal_gen.runtime.models.dits.ltx_2.ltx2_sm120_bf16_linear",
            side_effect=AssertionError("must not fire when unmounted"),
        ),
    ):
        exact_out = ff(x_cfg)

    # Small M rejected cleanly.
    assert not can_use_ltx2_sm120_linear_gelu(ff.proj_in, x_small)

    assert LTX2_SM120_GEMM.mount(ff)
    try:
        gelu_calls = 0
        lin_calls = 0
        orig_g = ltx2_sm120_linear_gelu_tanh
        orig_l = ltx2_sm120_bf16_linear

        def spy_g(inp, w, b):
            nonlocal gelu_calls
            gelu_calls += 1
            return orig_g(inp, w, b)

        def spy_l(inp, w, b):
            nonlocal lin_calls
            lin_calls += 1
            return orig_l(inp, w, b)

        with (
            patch(
                "sglang.multimodal_gen.runtime.models.dits.ltx_2.ltx2_sm120_linear_gelu_tanh",
                side_effect=spy_g,
            ),
            patch(
                "sglang.multimodal_gen.runtime.models.dits.ltx_2.ltx2_sm120_bf16_linear",
                side_effect=spy_l,
            ),
        ):
            fused_out = ff(x_cfg)
        assert gelu_calls == 1
        assert lin_calls == 1
        torch.testing.assert_close(fused_out, exact_out, rtol=2e-2, atol=2e-2)

        # Forward hook guard disables fusion safely.
        h = ff.proj_in.register_forward_hook(lambda _m, _i, out: out)
        try:
            assert not can_use_ltx2_sm120_linear_gelu(ff.proj_in, x_cfg)
        finally:
            h.remove()
        assert can_use_ltx2_sm120_linear_gelu(ff.proj_in, x_cfg)

        # CUDA graph capture + bit-exact replay determinism.
        x_buf = x_cfg.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_buf = ff(x_buf)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(y_buf, fused_out)

        # Active LoRA disables fast path; disabled LoRA re-enables.
        wrapper = wrap_with_lora_layer(ff.proj_in, lora_rank=4, lora_alpha=4)
        wrapper.set_lora_weights(
            torch.randn(4, 2048, device=device, dtype=torch.bfloat16) * 0.02,
            torch.randn(8192, 4, device=device, dtype=torch.bfloat16) * 0.02,
            merge_weights=False,
        )
        assert not can_use_ltx2_sm120_linear_gelu(wrapper, x_cfg)
        wrapper.disable_lora = True
        assert can_use_ltx2_sm120_linear_gelu(wrapper, x_cfg)

        # Cold stream-capture guard rejects un-warmed keys.
        saved = set(_WARMED_KEYS)
        _WARMED_KEYS.clear()
        try:
            with patch("torch.cuda.is_current_stream_capturing", return_value=True):
                assert not can_use_ltx2_sm120_linear_gelu(ff.proj_in, x_cfg)
        finally:
            _WARMED_KEYS.update(saved)
    finally:
        LTX2_SM120_GEMM.unmount(ff)

    # Verify LTX2Attention mounts and uses _run_linear cleanly.
    attn = LTX2Attention(query_dim=2048, heads=16, dim_head=128).to(
        device=device, dtype=torch.bfloat16
    )
    assert LTX2_SM120_GEMM.mount(attn)
    try:
        assert can_use_ltx2_sm120_linear(attn.to_q, x_cfg)
    finally:
        LTX2_SM120_GEMM.unmount(attn)
