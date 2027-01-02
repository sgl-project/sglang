# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the CUDA-graphed GLM-Image AR fast decoder and kernels."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.multimodal_gen.runtime.models import glm_image_ar_fast as ar_fast
from sglang.multimodal_gen.runtime.platforms import current_platform


def _cuda_ar_available() -> bool:
    if not current_platform.is_cuda() or not current_arch().is_sm(9, 0):
        return False
    try:
        import flashinfer  # noqa: F401
        import sgl_fa3

        if not sgl_fa3.is_fa3_supported():
            return False
    except Exception:
        return False
    return ar_fast._get_cuda_ext(torch.device("cuda")) is not None


def _rmsnorm_ref(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * (xf * inv_rms).to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


@pytest.mark.skipif(not _cuda_ar_available(), reason="needs CUDA SM90 with sgl_fa3")
@torch.no_grad()
def test_bf16_gemv_and_qkv_and_swiglu_match_fp32_reference():
    torch.manual_seed(0)
    ext = ar_fast._get_cuda_ext(torch.device("cuda"))
    dtype = torch.bfloat16
    device = torch.device("cuda")

    # 1. Plain GEMV with and without bias
    x = torch.randn(1, 4096, device=device, dtype=dtype)
    W = torch.randn(512, 4096, device=device, dtype=dtype) * 0.02
    b = torch.randn(512, device=device, dtype=dtype) * 0.05
    y = torch.empty(1, 512, device=device, dtype=dtype)
    ext.bf16_gemv_out(x, W, b, y)
    y_ref = F.linear(x.float(), W.float(), b.float())
    assert (y.float() - y_ref).abs().max().item() < 0.02

    ext.bf16_gemv_out(x, W, None, y)
    y_ref_nb = F.linear(x.float(), W.float())
    assert (y.float() - y_ref_nb).abs().max().item() < 0.02

    # 2. Zero-copy 3-pointer QKV GEMV
    Wq = torch.randn(512, 4096, device=device, dtype=dtype) * 0.02
    bq = torch.randn(512, device=device, dtype=dtype) * 0.05
    Wk = torch.randn(128, 4096, device=device, dtype=dtype) * 0.02
    bk = torch.randn(128, device=device, dtype=dtype) * 0.05
    Wv = torch.randn(128, 4096, device=device, dtype=dtype) * 0.02
    bv = torch.randn(128, device=device, dtype=dtype) * 0.05
    y_qkv = torch.empty(1, 768, device=device, dtype=dtype)
    ext.bf16_qkv_gemv_out(x, Wq, bq, Wk, bk, Wv, bv, y_qkv)
    ref_qkv = torch.cat(
        [
            F.linear(x.float(), Wq.float(), bq.float()),
            F.linear(x.float(), Wk.float(), bk.float()),
            F.linear(x.float(), Wv.float(), bv.float()),
        ],
        dim=-1,
    )
    assert (y_qkv.float() - ref_qkv).abs().max().item() < 0.02

    # 3. Fused gate_up + SwiGLU GEMV
    Wgu = torch.randn(1024, 4096, device=device, dtype=dtype) * 0.02
    y_act = torch.empty(1, 512, device=device, dtype=dtype)
    ext.bf16_gemv_swiglu_out(x, Wgu, y_act)
    g, u = F.linear(x.float(), Wgu.float()).chunk(2, dim=-1)
    act_ref = F.silu(g) * u
    assert (y_act.float() - act_ref).abs().max().item() < 0.02


@pytest.mark.skipif(not _cuda_ar_available(), reason="needs CUDA SM90 with sgl_fa3")
@pytest.mark.parametrize("hidden_size", [512, 4096])
@torch.no_grad()
def test_fused_norms_mrope_and_advance_match_reference(hidden_size: int):
    torch.manual_seed(1)
    ext = ar_fast._get_cuda_ext(torch.device("cuda"))
    dtype = torch.bfloat16
    device = torch.device("cuda")
    eps = 1e-5

    # 1. Fused embed + RMSNorm
    emb = torch.randn(32, hidden_size, device=device, dtype=dtype)
    w0 = torch.randn(hidden_size, device=device, dtype=dtype)
    tok = torch.tensor([7], dtype=torch.long, device=device)
    res = torch.empty(1, hidden_size, device=device, dtype=dtype)
    x_out = torch.empty(1, hidden_size, device=device, dtype=dtype)
    ext.fused_embed_rmsnorm(tok, emb, w0, res, x_out, eps)
    assert torch.equal(res, emb[7:8])
    x_ref = _rmsnorm_ref(emb[7:8], w0, eps)
    assert (x_out.float() - x_ref.float()).abs().max().item() < 0.02

    # 2. Fused post-RMSNorm + residual add + pre-RMSNorm (fast 4096 & general 512 paths)
    x_in = torch.randn(1, hidden_size, device=device, dtype=dtype)
    res_orig = res.clone()
    w_post = torch.randn(hidden_size, device=device, dtype=dtype)
    w_pre = torch.randn(hidden_size, device=device, dtype=dtype)
    ext.fused_post_norm_add_pre_norm(x_in, res, w_post, w_pre, x_out, eps)

    # Compare against exact FP32 reference (BF16 ULP is 1/128 ~= 0.78% relative).
    x_in_f = x_in.float()
    post_f = (
        x_in_f
        * torch.rsqrt(x_in_f.pow(2).mean(-1, keepdim=True) + eps)
        * w_post.float()
    )
    res_f = res_orig.float() + post_f
    x_pre_f = (
        res_f * torch.rsqrt(res_f.pow(2).mean(-1, keepdim=True) + eps) * w_pre.float()
    )
    torch.testing.assert_close(res.float(), res_f, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(x_out.float(), x_pre_f, rtol=2.5e-2, atol=2.5e-2)

    # 3. Fused partial-rotary MRoPE + KV cache write
    Hq, Hkv, D, rot_dim = 8, 2, 128, 64
    qkv = torch.randn(1, (Hq + 2 * Hkv) * D, device=device, dtype=dtype)
    cos_t = torch.randn(16, rot_dim, device=device, dtype=dtype)
    sin_t = torch.randn(16, rot_dim, device=device, dtype=dtype)
    step_idx = torch.tensor([5], dtype=torch.int32, device=device)
    cache_pos = torch.tensor([9], dtype=torch.int32, device=device)
    q_out = torch.empty(1, 1, Hq, D, device=device, dtype=dtype)
    kc = torch.zeros(1, 32, Hkv, D, device=device, dtype=dtype)
    vc = torch.zeros(1, 32, Hkv, D, device=device, dtype=dtype)
    ext.fused_mrope_kv_write(
        qkv, cos_t, sin_t, step_idx, cache_pos, q_out, kc, vc, Hq, Hkv, D, rot_dim
    )
    q_raw = qkv[:, : Hq * D].view(1, 1, Hq, D)
    k_raw = qkv[:, Hq * D : (Hq + Hkv) * D].view(1, 1, Hkv, D)
    v_raw = qkv[:, (Hq + Hkv) * D :].view(1, 1, Hkv, D)
    c = cos_t[5].view(1, 1, 1, rot_dim)
    s = sin_t[5].view(1, 1, 1, rot_dim)
    q_ref = torch.cat(
        [
            q_raw[..., :rot_dim] * c + _rotate_half(q_raw[..., :rot_dim]) * s,
            q_raw[..., rot_dim:],
        ],
        dim=-1,
    )
    k_ref = torch.cat(
        [
            k_raw[..., :rot_dim] * c + _rotate_half(k_raw[..., :rot_dim]) * s,
            k_raw[..., rot_dim:],
        ],
        dim=-1,
    )
    torch.testing.assert_close(q_out.float(), q_ref.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(kc[:, 9:10].float(), k_ref.float(), rtol=2e-2, atol=2e-2)
    assert torch.equal(vc[:, 9:10], v_raw)

    # 4. Record token & advance GPU counters
    sampled = torch.tensor([123], dtype=torch.int32, device=device)
    next_tok = torch.zeros(1, dtype=torch.long, device=device)
    out_ids = torch.zeros(16, dtype=torch.long, device=device)
    seqlens = torch.tensor([10], dtype=torch.int32, device=device)
    offset = torch.tensor([6], dtype=torch.int64, device=device)
    ext.record_token_and_advance(
        sampled, next_tok, out_ids, step_idx, cache_pos, seqlens, offset
    )
    assert next_tok.item() == 123
    assert out_ids[6].item() == 123
    assert step_idx.item() == 6
    assert cache_pos.item() == 10
    assert seqlens.item() == 11
    assert offset.item() == 7


@pytest.mark.skipif(not _cuda_ar_available(), reason="needs CUDA SM90 with sgl_fa3")
@torch.no_grad()
def test_mini_glm_image_ar_model_parity_determinism_and_guards():
    from transformers.models.glm_image.configuration_glm_image import (
        GlmImageConfig,
        GlmImageTextConfig,
        GlmImageVisionConfig,
        GlmImageVQVAEConfig,
    )
    from transformers.models.glm_image.modeling_glm_image import (
        GlmImageForConditionalGeneration,
    )

    torch.manual_seed(42)
    text_cfg = GlmImageTextConfig(
        vocab_size=256,
        vision_vocab_size=128,
        pad_token_id=0,
        eos_token_id=101,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        attention_bias=True,
        rope_parameters={
            "rope_theta": 10000,
            "rope_type": "default",
            "mrope_section": [8, 12, 12],
            "partial_rotary_factor": 0.5,
        },
    )
    vis_cfg = GlmImageVisionConfig(
        depth=1, hidden_size=64, intermediate_size=128, num_heads=2, image_size=64
    )
    vq_cfg = GlmImageVQVAEConfig(embed_dim=64, latent_channels=64, num_embeddings=32)
    cfg = GlmImageConfig(
        text_config=text_cfg,
        vision_config=vis_cfg,
        vq_config=vq_cfg,
        image_start_token_id=100,
        image_end_token_id=101,
        image_token_id=102,
    )
    model = (
        GlmImageForConditionalGeneration(cfg)
        .to(device="cuda", dtype=torch.bfloat16)
        .eval()
    )
    model.generation_config.do_sample = True
    model.generation_config.temperature = 0.9
    model.generation_config.top_p = 0.75
    model.generation_config.top_k = 128
    model.generation_config.eos_token_id = 101

    inputs = {
        "input_ids": torch.tensor(
            [[1, 2, 3, 4, 5, 6]], dtype=torch.long, device="cuda"
        ),
        "attention_mask": torch.ones((1, 6), dtype=torch.long, device="cuda"),
    }

    # Quality="exact" MUST bypass fast decoder cleanly.
    assert (
        ar_fast.maybe_generate_prior_tokens_fast(
            model, inputs, max_new_tokens=12, quality="exact"
        )
        is None
    )

    # Unsupported top_k < vocab_size MUST fall back cleanly.
    model.generation_config.top_k = 16
    assert (
        ar_fast.maybe_generate_prior_tokens_fast(
            model, inputs, max_new_tokens=12, quality="lossless"
        )
        is None
    )
    model.generation_config.top_k = 128

    # Forward hook MUST fall back cleanly.
    handle = model.model.language_model.layers[0].register_forward_hook(
        lambda m, inp, out: out
    )
    try:
        assert (
            ar_fast.maybe_generate_prior_tokens_fast(
                model, inputs, max_new_tokens=12, quality="lossless"
            )
            is None
        )
    finally:
        handle.remove()

    # Deterministic generation under quality="lossless" with fixed seed.
    torch.manual_seed(123)
    out1 = ar_fast.maybe_generate_prior_tokens_fast(
        model, inputs, max_new_tokens=16, quality="lossless"
    )
    torch.manual_seed(123)
    out2 = ar_fast.maybe_generate_prior_tokens_fast(
        model, inputs, max_new_tokens=16, quality="lossless"
    )
    assert out1 is not None and out2 is not None
    assert torch.equal(out1, out2)
    assert 1 <= out1.numel() <= 16

    # Distinct seed produces distinct stream (prob > 1 - 1e-20).
    torch.manual_seed(999)
    out3 = ar_fast.maybe_generate_prior_tokens_fast(
        model, inputs, max_new_tokens=16, quality="lossless"
    )
    assert out3 is not None
    assert not torch.equal(out1, out3)

    # Weight-pointer invalidation after CPU round-trip works cleanly.
    model.cpu()
    model.cuda()
    torch.manual_seed(123)
    out4 = ar_fast.maybe_generate_prior_tokens_fast(
        model, inputs, max_new_tokens=16, quality="lossless"
    )
    assert out4 is not None and torch.equal(out1, out4)


def test_exact_quality_bypasses_fast_ar_in_stage():
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.glm_image import (
        GlmImageAR,
    )

    class _Inputs(dict):
        def to(self, device):
            return self

    class _Proc:
        def apply_chat_template(self, *args, **kwargs):
            return _Inputs(
                {
                    "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
                    "image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
                }
            )

    vl = MagicMock()
    vl.generate.return_value = torch.tensor([[1, 2, 3, 10, 11, 12, 13, 16385]])
    stage = GlmImageAR(processor=_Proc(), vision_language_encoder=vl)
    stage._active_request_quality = "exact"
    prior, _, _ = stage.generate_prior_tokens(
        prompt="test",
        height=64,
        width=64,
        server_args=SimpleNamespace(srt_encoder_url=None),
    )
    assert vl.generate.called
    assert prior.shape == (1, 16)


@pytest.mark.parametrize(
    ("sm", "expected_backend"),
    [((9, 0), "sm90"), ((12, 0), "sm120"), ((10, 0), "eager")],
)
def test_stage_dispatches_sm90_and_sm120_without_collision(
    sm: tuple[int, int], expected_backend: str
):
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages import (
        glm_image as glm_stage,
    )

    class _Inputs(dict):
        def to(self, device):
            return self

    class _Proc:
        def apply_chat_template(self, *args, **kwargs):
            return _Inputs(
                {
                    "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
                    "image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
                }
            )

    class _FakeArch:
        def is_sm(self, major: int, minor: int | None = None) -> bool:
            return sm[0] == major and (minor is None or sm[1] == minor)

    vl = MagicMock()
    vl.generate.return_value = torch.tensor([[1, 2, 3, 10, 11, 12, 13, 16385]])
    sm90_mock = MagicMock(return_value=torch.tensor([10, 11, 12, 13, 16385]))
    sm120_mock = MagicMock(return_value=torch.tensor([10, 11, 12, 13, 16385]))
    stage = glm_stage.GlmImageAR(processor=_Proc(), vision_language_encoder=vl)
    stage._active_request_quality = "lossless"

    with (
        patch.object(glm_stage.current_platform, "is_cuda", return_value=True),
        patch.object(glm_stage, "current_arch", return_value=_FakeArch()),
        patch.object(glm_stage, "maybe_generate_prior_tokens_fast", sm90_mock),
        patch.object(glm_stage, "try_generate_glm_image_ar_sm120", sm120_mock),
    ):
        prior, _, _ = stage.generate_prior_tokens(
            prompt="test",
            height=64,
            width=64,
            server_args=SimpleNamespace(srt_encoder_url=None),
        )

    assert prior.shape == (1, 16)
    assert sm90_mock.called is (expected_backend == "sm90")
    assert sm120_mock.called is (expected_backend == "sm120")
    assert vl.generate.called is (expected_backend == "eager")
