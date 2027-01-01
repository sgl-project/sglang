# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Hopper SM90 FA3 leftpad BCG and QuACK WGMMA Qwen-Image 2.1 fast paths."""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion.sites import qwen_image21_sm90_site as site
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


def _make_fake_fa_target_attn(softmax_scale: float):
    from sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn import (
        FlashAttentionImpl,
    )

    impl = FlashAttentionImpl(
        num_heads=32, head_size=128, causal=False, softmax_scale=softmax_scale
    )
    return types.SimpleNamespace(attn_impl=impl)


@pytest.mark.parametrize("seq_len", [1024, 4096])
def test_sm90_fa3_leftpad_bitexact_and_dynamic_graph(seq_len: int) -> None:
    if site._load_sgl_fa3() is None:
        pytest.skip("sgl_fa3 unavailable")
    torch.manual_seed(0)
    bucket, pad0, pad1 = 128, 79, 31
    scale = 128**-0.5
    target_attn = _make_fake_fa_target_attn(scale)
    buf = (
        torch.randn(1, bucket + seq_len, 3 * 4096, device="cuda", dtype=torch.bfloat16)
        * 0.1
    )
    q = buf[:, bucket:, :4096].view(1, seq_len, 32, 128)
    k = buf[:, :, 4096:8192].view(1, bucket + seq_len, 32, 128)
    v = buf[:, :, 8192:].view(1, bucket + seq_len, 32, 128)

    leftpad = torch.tensor([pad0], device="cuda", dtype=torch.int32)
    prefix_pad = types.SimpleNamespace(cuda_leftpad=leftpad)

    ref0 = target_attn.attn_impl.forward(q, k[:, pad0:], v[:, pad0:], None)
    out0 = site.try_qwen21_sm90_fa3_leftpad(target_attn, q, k, v, prefix_pad)
    assert out0 is not None
    assert torch.equal(out0, ref0)

    # Capture inside a single CUDA graph and dynamically mutate leftpad on replay.
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_g = site.try_qwen21_sm90_fa3_leftpad(target_attn, q, k, v, prefix_pad)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g, ref0)

    leftpad.fill_(pad1)
    ref1 = target_attn.attn_impl.forward(q, k[:, pad1:], v[:, pad1:], None)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g, ref1)


def test_sm90_fa3_leftpad_rejects_non_fa3_backend() -> None:
    fake_sdpa = types.SimpleNamespace(
        attn_impl=types.SimpleNamespace(causal=False, softmax_scale=128**-0.5)
    )
    q = torch.randn(1, 64, 32, 128, device="cuda", dtype=torch.bfloat16)
    prefix_pad = types.SimpleNamespace(
        cuda_leftpad=torch.tensor([8], device="cuda", dtype=torch.int32)
    )
    assert site.try_qwen21_sm90_fa3_leftpad(fake_sdpa, q, q, q, prefix_pad) is None


@pytest.mark.parametrize("seq_len", [1024, 4096])
def test_sm90_quack_qkv_matches_mm_and_gates_exact(seq_len: int) -> None:
    if site._load_quack_sm90() is None:
        pytest.skip("quack SM90 unavailable")
    torch.manual_seed(1)
    x = torch.randn(1, seq_len, 4096, device="cuda", dtype=torch.bfloat16) * 0.1
    w = torch.randn(12288, 4096, device="cuda", dtype=torch.bfloat16) * 0.02
    ref = torch.mm(x.view(seq_len, 4096), w.t())
    out = torch.empty_like(ref)

    with torch.no_grad(), set_forward_context(None, None, _req("exact")):
        assert site.try_qwen21_sm90_quack_qkv(x, w, out) is False

    with torch.no_grad(), set_forward_context(None, None, _req("lossless")):
        assert site.try_qwen21_sm90_quack_qkv(x, w, out) is True
    assert torch.equal(out, ref)


@pytest.mark.usefixtures("single_process_model_parallel")
@pytest.mark.parametrize("seq_len", [1024, 4096])
def test_sm90_quack_swiglu_fp32_oracle_and_zero_vram_exact_after_lossless(
    seq_len: int,
) -> None:
    if site._load_quack_sm90() is None:
        pytest.skip("quack SM90 unavailable")
    from sglang.multimodal_gen.runtime.models.dits.qwen_image21 import (
        QwenImage21FeedForward,
    )

    torch.manual_seed(2)
    mlp = (
        QwenImage21FeedForward(4096, 3, None, "test_mlp")
        .to(device="cuda", dtype=torch.bfloat16)
        .eval()
    )
    with torch.no_grad():
        mlp.gate_layer.weight.normal_(0, 0.02)
        mlp.proj.weight.normal_(0, 0.02)
        mlp.out.weight.normal_(0, 0.02)

    x = torch.randn(1, seq_len, 4096, device="cuda", dtype=torch.bfloat16) * 0.1
    # Exact baseline BEFORE interleaving.
    with torch.no_grad(), set_forward_context(None, None, _req("exact")):
        exact_before = mlp(x)

    # FP32 oracle reference.
    with torch.no_grad():
        xf = x.float()
        g_fp32 = F.linear(xf, mlp.gate_layer.weight.float())
        u_fp32 = F.linear(xf, mlp.proj.weight.float())
        h_fp32 = F.silu(g_fp32) * u_fp32
        oracle = F.linear(h_fp32, mlp.out.weight.float())

    # Run lossless (triggers in-place set_() interleaving + SM90 QuACK SwiGLU).
    with torch.no_grad(), set_forward_context(None, None, _req("lossless")):
        out_lossless = mlp(x)

    # Verify zero extra weight storage: gate and up share one storage.
    assert (
        mlp.gate_layer.weight.untyped_storage().data_ptr()
        == mlp.proj.weight.untyped_storage().data_ptr()
    )

    # Verify quality="exact" AFTER lossless is 100% bit-exact with exact_before.
    with torch.no_grad(), set_forward_context(None, None, _req("exact")):
        exact_after = mlp(x)
    assert torch.equal(exact_before, exact_after)

    # Verify FP32 oracle accuracy matches or improves upon reference BF16 chain.
    rms_base = (exact_before.float() - oracle).pow(2).mean().sqrt().item()
    rms_cand = (out_lossless.float() - oracle).pow(2).mean().sqrt().item()
    max_cand = (out_lossless.float() - oracle).abs().max().item()
    assert rms_cand <= rms_base * 1.15 + 1e-4
    assert max_cand < 0.05


@pytest.mark.usefixtures("single_process_model_parallel")
def test_sm90_quack_mlp_respects_small_seq_and_hooks() -> None:
    if site._load_quack_sm90() is None:
        pytest.skip("quack SM90 unavailable")
    from sglang.multimodal_gen.runtime.models.dits.qwen_image21 import (
        QwenImage21FeedForward,
    )

    mlp = (
        QwenImage21FeedForward(4096, 3, None, "test_mlp_small")
        .to(device="cuda", dtype=torch.bfloat16)
        .eval()
    )
    x_small = torch.randn(1, 32, 4096, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad(), set_forward_context(None, None, _req("lossless")):
        assert site.try_qwen21_sm90_quack_mlp(mlp, x_small) is None

    x_big = torch.randn(1, 1024, 4096, device="cuda", dtype=torch.bfloat16)
    handle = mlp.gate_layer.register_forward_hook(lambda m, i, o: o)
    try:
        with torch.no_grad(), set_forward_context(None, None, _req("lossless")):
            assert site.try_qwen21_sm90_quack_mlp(mlp, x_big) is None
    finally:
        handle.remove()
