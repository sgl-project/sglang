# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MOSS-Image SM120 CuTe-DSL fused Linear+SiTU and BF16 GEMMs."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    MOSS_IMAGE_SM120_GEMM,
    can_use_moss_linear_situ,
    can_use_moss_sm120_linear,
    moss_fused_linear_situ,
    moss_sm120_bf16_linear,
)
from sglang.kernels.ops.diffusion.sites.moss_image_gemm_site import (
    _WARMED_KEYS,
    _load_quack_moss_sm120,
)
from sglang.kernels.ops.diffusion.sites.sm120_quack_common import is_sm120_cuda
from sglang.multimodal_gen.runtime.layers.lora.linear import wrap_with_lora_layer
from sglang.multimodal_gen.runtime.models.dits.moss_image import (
    _Block,
    _situ_native,
)

pytestmark = pytest.mark.usefixtures("single_process_model_parallel")


def _is_sm120_quack() -> bool:
    return is_sm120_cuda() and _load_quack_moss_sm120() is not None


requires_sm12x = pytest.mark.skipif(
    not _is_sm120_quack(), reason="SM120 CUDA GPU with quack required"
)


@requires_sm12x
@pytest.mark.parametrize(
    ("m", "k", "n"),
    [
        (1027, 3072, 8192),  # odd M, 128x128 pingpong path
        (4160, 3072, 8192),  # single-branch 1024x1024 production shape
        (8320, 3072, 8192),  # paired-CFG 1024x1024 production shape (128x192 path)
    ],
)
@torch.no_grad()
def test_moss_fused_linear_situ_fp64_oracle(m: int, k: int, n: int):
    torch.manual_seed(11)
    device = torch.device("cuda")
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device) * 0.2
    w = torch.randn(2 * n, k, dtype=torch.bfloat16, device=device) * (k**-0.5)

    out_fused = moss_fused_linear_situ(x, w)
    h_ref, g_ref = F.linear(x, w).chunk(2, dim=-1)
    out_ref = _situ_native(h_ref, g_ref)

    assert out_fused.shape == (m, n)
    assert out_fused.dtype == torch.bfloat16

    probe_idx = torch.cat(
        (torch.arange(0, 64, device=device), torch.arange(m - 64, m, device=device))
    )
    mm64 = x.index_select(0, probe_idx).double() @ w.double().t()
    h64, g64 = mm64.chunk(2, dim=-1)
    y64 = (4.0 * torch.tanh(g64 / 4.0) * torch.sigmoid(g64)) * (
        25.0 * torch.tanh(h64 / 25.0)
    )

    err_fused = (out_fused.index_select(0, probe_idx).double() - y64).abs()
    err_ref = (out_ref.index_select(0, probe_idx).double() - y64).abs()
    rms_fused = err_fused.square().mean().sqrt().item()
    rms_ref = err_ref.square().mean().sqrt().item()
    max_fused = err_fused.max().item()
    max_ref = err_ref.max().item()

    # FP32-accumulator fusion must be strictly better than or equal to baseline.
    assert rms_fused <= 1.05 * rms_ref
    assert max_fused <= 1.05 * max_ref


@requires_sm12x
@pytest.mark.parametrize(
    ("m", "k", "n"),
    [
        (4160, 8192, 3072),  # ffn_down single-branch (128x192_swap)
        (8320, 8192, 3072),  # ffn_down paired-CFG (128x160)
        (4160, 3072, 9216),  # qkv single-branch (128x160_swap)
        (8320, 3072, 9216),  # qkv paired-CFG (128x192)
        (4160, 3072, 3072),  # o single-branch (128x192)
        (8320, 3072, 3072),  # o paired-CFG (128x160)
    ],
)
@torch.no_grad()
def test_moss_sm120_bf16_linear_fp64_oracle(m: int, k: int, n: int):
    torch.manual_seed(13)
    device = torch.device("cuda")
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device) * 0.1
    w = torch.randn(n, k, dtype=torch.bfloat16, device=device) * 0.05

    out_fused = moss_sm120_bf16_linear(x, w)
    out_ref = F.linear(x, w)
    assert out_fused.shape == (m, n)

    probe_idx = torch.cat(
        (torch.arange(0, 64, device=device), torch.arange(m - 64, m, device=device))
    )
    y64 = x.index_select(0, probe_idx).double() @ w.double().t()
    rms_fused = (
        (out_fused.index_select(0, probe_idx).double() - y64)
        .square()
        .mean()
        .sqrt()
        .item()
    )
    rms_ref = (
        (out_ref.index_select(0, probe_idx).double() - y64)
        .square()
        .mean()
        .sqrt()
        .item()
    )
    assert rms_fused <= 1.1 * rms_ref


@requires_sm12x
@torch.no_grad()
def test_moss_block_mount_guards_lora_hooks_and_cuda_graph():
    device = torch.device("cuda")
    block = _Block(dim=1024, ffn_dim=1024, heads=8).to(
        device=device, dtype=torch.bfloat16
    )
    for p in block.parameters():
        p.normal_(mean=0.0, std=0.02)

    x = torch.randn(1, 2048, 1024, dtype=torch.bfloat16, device=device)

    # Unmounted (quality="exact"): never invokes fused CuTe-DSL ops.
    assert not MOSS_IMAGE_SM120_GEMM.is_enabled(block)
    with (
        patch(
            "sglang.multimodal_gen.runtime.models.dits.moss_image.moss_fused_linear_situ",
            side_effect=AssertionError("must not fire when unmounted"),
        ),
        patch(
            "sglang.multimodal_gen.runtime.models.dits.moss_image.moss_sm120_bf16_linear",
            side_effect=AssertionError("must not fire when unmounted"),
        ),
    ):
        exact_ffn = block._ffn(x)
        exact_qkv = block._project_qkv(x, fuse_qkv=True)

    # Small-M, bias, non-BF16, and non-contiguous fallbacks.
    assert not can_use_moss_linear_situ(block.proj["ffn_up_gate"], x[:, :512])
    assert not can_use_moss_sm120_linear(block.proj["ffn_down"], x[:, :1024])
    assert not can_use_moss_linear_situ(
        block.proj["ffn_up_gate"], x.transpose(1, 2).transpose(1, 2)[:, ::2]
    )
    biased = nn.Linear(1024, 2048, bias=True, device=device, dtype=torch.bfloat16)
    assert not can_use_moss_linear_situ(biased, x)

    assert MOSS_IMAGE_SM120_GEMM.mount(block)
    try:
        situ_calls = 0
        lin_calls = 0
        orig_situ = moss_fused_linear_situ
        orig_lin = moss_sm120_bf16_linear

        def spy_situ(inp, w):
            nonlocal situ_calls
            situ_calls += 1
            return orig_situ(inp, w)

        def spy_lin(inp, w):
            nonlocal lin_calls
            lin_calls += 1
            return orig_lin(inp, w)

        with (
            patch(
                "sglang.multimodal_gen.runtime.models.dits.moss_image.moss_fused_linear_situ",
                side_effect=spy_situ,
            ),
            patch(
                "sglang.multimodal_gen.runtime.models.dits.moss_image.moss_sm120_bf16_linear",
                side_effect=spy_lin,
            ),
        ):
            fused_ffn = block._ffn(x)
            fused_qkv = block._project_qkv(x, fuse_qkv=True)
        assert situ_calls == 1
        assert lin_calls == 2
        torch.testing.assert_close(fused_ffn, exact_ffn, rtol=2e-2, atol=2e-2)
        for fq, eq in zip(fused_qkv, exact_qkv):
            torch.testing.assert_close(fq, eq, rtol=2e-2, atol=2e-2)

        # Forward hook guard disables fusion cleanly.
        h = block.proj["ffn_up_gate"].register_forward_hook(lambda _m, _i, out: out)
        try:
            assert not can_use_moss_linear_situ(block.proj["ffn_up_gate"], x)
        finally:
            h.remove()
        assert can_use_moss_linear_situ(block.proj["ffn_up_gate"], x)

        # CUDA graph capture + bit-exact replay determinism (before LoRA merge).
        x_buf = x.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_buf = block._ffn(x_buf)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(y_buf, fused_ffn)

        # Active LoRA disables fusion; disabled / merged LoRA re-enables it.
        wrapper = wrap_with_lora_layer(
            block.proj["ffn_up_gate"], lora_rank=4, lora_alpha=4
        )
        wrapper.set_lora_weights(
            torch.randn(4, 1024, device=device, dtype=torch.bfloat16) * 0.02,
            torch.randn(2048, 4, device=device, dtype=torch.bfloat16) * 0.02,
            merge_weights=False,
        )
        assert not can_use_moss_linear_situ(wrapper, x)
        wrapper.disable_lora = True
        assert can_use_moss_linear_situ(wrapper, x)
        wrapper.disable_lora = False
        wrapper.merge_lora_weights()
        assert can_use_moss_linear_situ(wrapper, x)

        # Cold stream capture guard rejects un-warmed keys.
        saved = set(_WARMED_KEYS)
        _WARMED_KEYS.clear()
        try:
            with patch("torch.cuda.is_current_stream_capturing", return_value=True):
                assert not can_use_moss_linear_situ(block.proj["ffn_up_gate"], x)
                assert not can_use_moss_sm120_linear(block.proj["ffn_down"], x)
        finally:
            _WARMED_KEYS.update(saved)
    finally:
        MOSS_IMAGE_SM120_GEMM.unmount(block)
