# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Hopper SM90 CuTe-DSL Linear+SiTU and paired FA3 for MOSS-Image."""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion import fused_situ_softcap_mul_bitexact
from sglang.kernels.ops.diffusion.sites import moss_image_sm90_site as site
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability() != (9, 0),
    reason="Hopper SM90 only",
)


def _req(quality: str) -> Req:
    return Req(sampling_params=SamplingParams(quality=quality))


def _make_fake_block() -> nn.Module:
    block = nn.Module()
    block.proj = nn.ModuleDict(
        {
            "ffn_up_gate": nn.Linear(3072, 16384, bias=False),
            "ffn_down": nn.Linear(8192, 3072, bias=False),
        }
    )
    with torch.no_grad():
        block.proj["ffn_up_gate"].weight.normal_(0.0, 0.025)
        block.proj["ffn_down"].weight.normal_(0.0, 0.025)
    return block.to(device="cuda", dtype=torch.bfloat16).eval()


@pytest.mark.parametrize("seq_len", [4096, 8240])
def test_sm90_cutedsl_situ_lower_fp32_error_and_exact_roundtrip(seq_len: int) -> None:
    if site._load_quack_sm90_situ() is None:
        pytest.skip("quack SM90 unavailable")
    torch.manual_seed(0)
    block = _make_fake_block()
    layers = nn.ModuleList([block])
    orig_weight = block.proj["ffn_up_gate"].weight.data.clone()
    x = torch.randn(1, seq_len, 3072, device="cuda", dtype=torch.bfloat16) * 0.2

    # Eager baseline and FP32 oracle.
    with torch.no_grad():
        ug_bf16 = block.proj["ffn_up_gate"](x)
        h_b, g_b = ug_bf16.chunk(2, dim=-1)
        out_base = fused_situ_softcap_mul_bitexact(h_b, g_b)

        ug_f = torch.nn.functional.linear(x.float(), orig_weight.float())
        h_f, g_f = ug_f.chunk(2, dim=-1)
        oracle = (4.0 * torch.tanh(g_f / 4.0) * torch.sigmoid(g_f)) * (
            25.0 * torch.tanh(h_f / 25.0)
        )

    # Switch to lossless -> interleaves in-place with zero extra weight storage.
    with torch.inference_mode(), set_forward_context(0, None, _req("lossless")):
        site.sync_moss_sm90_situ_weights(layers, x.device, seq_len)
        assert getattr(block, "_sm90_situ_interleaved", False) is True
        out_cand = site.try_moss_sm90_quack_situ(block, x)
        assert out_cand is not None

    rms_base = (out_base.float() - oracle).pow(2).mean().sqrt().item()
    rms_cand = (out_cand.float() - oracle).pow(2).mean().sqrt().item()
    max_base = (out_base.float() - oracle).abs().max().item()
    max_cand = (out_cand.float() - oracle).abs().max().item()
    assert rms_cand < rms_base
    assert max_cand < max_base

    # Switch back to exact -> restores original checkpoint bytes bit-for-bit.
    with torch.inference_mode(), set_forward_context(0, None, _req("exact")):
        site.sync_moss_sm90_situ_weights(layers, x.device, seq_len)
        assert getattr(block, "_sm90_situ_interleaved", False) is False
        assert site.try_moss_sm90_quack_situ(block, x) is None
        assert torch.equal(block.proj["ffn_up_gate"].weight.data, orig_weight)


def test_sm90_situ_skips_small_resolutions_and_hooks() -> None:
    if site._load_quack_sm90_situ() is None:
        pytest.skip("quack SM90 unavailable")
    block = _make_fake_block()
    layers = nn.ModuleList([block])
    x_small = torch.randn(1, 256, 3072, device="cuda", dtype=torch.bfloat16)

    with torch.inference_mode(), set_forward_context(0, None, _req("lossless")):
        site.sync_moss_sm90_situ_weights(layers, x_small.device, 256)
        assert getattr(block, "_sm90_situ_interleaved", False) is False
        assert site.try_moss_sm90_quack_situ(block, x_small) is None

    handle = block.proj["ffn_up_gate"].register_forward_hook(lambda m, i, o: o)
    try:
        x_big = torch.randn(1, 4096, 3072, device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode(), set_forward_context(0, None, _req("lossless")):
            site.sync_moss_sm90_situ_weights(layers, x_big.device, 4096)
            assert getattr(block, "_sm90_situ_interleaved", False) is False
            assert site.try_moss_sm90_quack_situ(block, x_big) is None
    finally:
        handle.remove()


def test_sm90_paired_fa3_bitexact_and_gating() -> None:
    if site._load_sgl_fa3_varlen() is None:
        pytest.skip("sgl_fa3 varlen unavailable")
    from sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn import (
        FlashAttentionImpl,
    )

    torch.manual_seed(1)
    scale = 128**-0.5
    impl = FlashAttentionImpl(
        num_heads=24, head_size=128, causal=False, softmax_scale=scale
    )
    fake_attn = types.SimpleNamespace(attn_impl=impl)

    # Below 16384 threshold -> returns None cleanly.
    q_s = torch.randn(1, 8240, 24, 128, device="cuda", dtype=torch.bfloat16) * 0.1
    v_s = torch.randn(1, 8240, 3072, device="cuda", dtype=torch.bfloat16) * 0.1
    with torch.inference_mode(), set_forward_context(0, None, _req("lossless")):
        assert (
            site.try_moss_sm90_paired_fa3_attention(fake_attn, q_s, q_s, v_s, 4120, 24)
            is None
        )

    # Large paired sequence (>= 16384) -> 100% bit-exact vs 2x FlashAttentionImpl + cat.
    n_pos, n_neg = 8200, 8200
    total = n_pos + n_neg
    q = torch.randn(1, total, 24, 128, device="cuda", dtype=torch.bfloat16) * 0.1
    k = torch.randn(1, total, 24, 128, device="cuda", dtype=torch.bfloat16) * 0.1
    v_pair = torch.randn(1, total, 3072, device="cuda", dtype=torch.bfloat16) * 0.1
    v4 = v_pair.unflatten(-1, (24, 128))
    with torch.inference_mode(), set_forward_context(0, None, _req("exact")):
        assert (
            site.try_moss_sm90_paired_fa3_attention(fake_attn, q, k, v_pair, n_pos, 24)
            is None
        )
    with torch.inference_mode(), set_forward_context(0, None, _req("lossless")):
        out_cand = site.try_moss_sm90_paired_fa3_attention(
            fake_attn, q, k, v_pair, n_pos, 24
        )
        assert out_cand is not None
        out_ref = torch.cat(
            (
                impl.forward(q[:, :n_pos], k[:, :n_pos], v4[:, :n_pos], None).flatten(
                    2
                ),
                impl.forward(q[:, n_pos:], k[:, n_pos:], v4[:, n_pos:], None).flatten(
                    2
                ),
            ),
            dim=1,
        )
    assert torch.equal(out_cand, out_ref)
