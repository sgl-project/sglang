# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from sglang.multimodal_gen.runtime.models.encoders.t5 import T5Attention
from sglang.multimodal_gen.runtime.platforms import current_platform


@pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform.is_cuda()),
    reason="requires CUDA",
)
@pytest.mark.parametrize("length", [1, 257, 512])
def test_masked_relative_bias_matches_embedding_and_fill(length):
    from sglang.kernels.ops.diffusion.attention.umt5_relative_bias import (
        masked_relative_bias,
    )

    torch.manual_seed(3)
    mask = torch.randint(0, 2, (2, length * 2), device="cuda")[:, ::2]
    mask[0] = 0
    weight = torch.randn(32, 64, dtype=torch.bfloat16, device="cuda")
    positions = torch.arange(length, device="cuda")
    distances = positions[None, :] - positions[:, None]
    full_buckets = T5Attention._relative_position_bucket(distances)
    offsets = torch.arange(1 - length, length, device="cuda")
    compact_buckets = T5Attention._relative_position_bucket(offsets)
    expected = weight[full_buckets].permute(2, 0, 1).repeat(2, 1, 1, 1)
    expected.masked_fill_(mask[:, None, None, :] == 0, torch.finfo(weight.dtype).min)
    torch.testing.assert_close(
        masked_relative_bias(weight, compact_buckets, mask), expected, rtol=0, atol=0
    )


@pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform.is_cuda()),
    reason="requires CUDA",
)
@pytest.mark.parametrize("tp_size", [2, 4])
def test_masked_relative_bias_tp_head_slice_exact(tp_size):
    from sglang.kernels.ops.diffusion.attention.umt5_relative_bias import (
        masked_relative_bias,
    )

    torch.manual_seed(7)
    length = 512
    total_heads = 64
    local_heads = total_heads // tp_size
    mask = torch.randint(0, 2, (2, length), device="cuda")
    mask[:, 0] = 1
    weight = torch.randn(32, total_heads, dtype=torch.bfloat16, device="cuda")
    offsets = torch.arange(1 - length, length, device="cuda")
    buckets = T5Attention._relative_position_bucket(offsets)
    full = masked_relative_bias(weight, buckets, mask)
    for rank in range(tp_size):
        actual = masked_relative_bias(
            weight,
            buckets,
            mask,
            head_offset=rank * local_heads,
            num_heads=local_heads,
        )
        expected = full[:, rank * local_heads : (rank + 1) * local_heads]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform.is_cuda()),
    reason="requires CUDA",
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_t5_layer_norm_triton_matches_eager_and_handles_edge_cases(dtype):
    from sglang.multimodal_gen.runtime.models.encoders.t5 import T5LayerNorm

    torch.manual_seed(11)
    ln = T5LayerNorm(4096, eps=1e-6).to(device="cuda", dtype=dtype)
    with torch.no_grad():
        ln.weight.copy_(torch.randn_like(ln.weight))

    x = torch.randn(2, 512, 4096, device="cuda", dtype=dtype)
    with torch.no_grad():
        actual = ln(x)
        # Reference eager formula
        ref = x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + ln.eps)
        ref = ln.weight * ref.to(dtype)
        oracle = (
            x.double()
            * torch.rsqrt(x.double().pow(2).mean(dim=-1, keepdim=True) + ln.eps)
            * ln.weight.double()
        )
    if dtype == torch.bfloat16:
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    else:
        rms_ref = (ref.double() - oracle).pow(2).mean().sqrt().item()
        rms_act = (actual.double() - oracle).pow(2).mean().sqrt().item()
        assert rms_act <= 1.05 * rms_ref
        torch.testing.assert_close(actual, ref, rtol=2e-3, atol=2e-3)

    # Non-contiguous input parity
    x_nc = x.transpose(0, 1)
    with torch.no_grad():
        actual_nc = ln(x_nc)
        ref_nc = x_nc * torch.rsqrt(
            x_nc.float().pow(2).mean(dim=-1, keepdim=True) + ln.eps
        )
        ref_nc = ln.weight * ref_nc.to(dtype)
    if dtype == torch.bfloat16:
        torch.testing.assert_close(actual_nc, ref_nc, rtol=0, atol=0)
    else:
        torch.testing.assert_close(actual_nc, ref_nc, rtol=2e-3, atol=2e-3)

    # NaN / Inf propagation parity
    x_edge = x[:1, :4].clone()
    x_edge[0, 0, 0] = float("nan")
    x_edge[0, 1, 0] = float("inf")
    with torch.no_grad():
        out_edge = ln(x_edge)
    assert torch.isnan(out_edge[0, 0]).all()
    assert torch.isnan(out_edge[0, 1, 0])


@pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform.is_cuda()),
    reason="requires CUDA",
)
def test_t5_multihead_attention_sdpa_beats_or_matches_fp64_oracle():
    import torch.nn.functional as F

    from sglang.multimodal_gen.runtime.models.encoders.t5 import T5MultiHeadAttention

    torch.manual_seed(13)
    B, S, H, C = 2, 512, 32, 64
    q = torch.randn(B, S, H, C, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, S, H, C, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, S, H, C, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(B, H, S, S, device="cuda", dtype=torch.bfloat16) * 0.5
    bias[:, :, :, 120:] = torch.finfo(torch.bfloat16).min

    # FP64 oracle
    attn64 = F.softmax(
        torch.einsum("binc,bjnc->bnij", q.double(), k.double()) + bias.double(),
        dim=-1,
    )
    oracle = torch.einsum("bnij,bjnc->binc", attn64, v.double()).reshape(B, S, H * C)

    # Eager reference
    attn_e = torch.einsum("binc,bjnc->bnij", q, k) + bias
    attn_e = F.softmax(attn_e.float(), dim=-1).type_as(attn_e)
    eager = torch.einsum("bnij,bjnc->binc", attn_e, v).reshape(B, S, H * C)

    with torch.no_grad():
        actual = T5MultiHeadAttention()(q, k, v, bias)

    rms_eager = (eager.double() - oracle).pow(2).mean().sqrt().item()
    rms_actual = (actual.double() - oracle).pow(2).mean().sqrt().item()
    max_eager = (eager.double() - oracle).abs().max().item()
    max_actual = (actual.double() - oracle).abs().max().item()
    assert rms_actual <= 1.5 * rms_eager
    assert max_actual <= 1.5 * max_eager


@pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform.is_cuda()),
    reason="requires CUDA",
)
def test_t5_dense_gated_act_merged_gate_up_proj_loads_and_matches_fp64_oracle():
    import math

    from sglang.multimodal_gen.configs.models.encoders.t5 import T5ArchConfig, T5Config
    from sglang.multimodal_gen.runtime.loader.weight_utils import load_stacked_weight
    from sglang.multimodal_gen.runtime.models.encoders.t5 import T5DenseGatedActDense

    cfg = T5Config(
        arch_config=T5ArchConfig(
            d_model=256,
            d_ff=512,
            feed_forward_proj="gated-gelu",
        )
    )
    from types import SimpleNamespace
    from unittest.mock import patch

    dummy_tp = SimpleNamespace(world_size=1, rank_in_group=0, all_reduce=lambda t: t)
    torch.manual_seed(17)
    with patch(
        "sglang.multimodal_gen.runtime.models.encoders.t5.get_folding_tp_group",
        return_value=dummy_tp,
    ):
        ffn = T5DenseGatedActDense(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    w0 = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16) * 0.05
    w1 = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16) * 0.05
    wo = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16) * 0.05

    params_dict = dict(ffn.named_parameters())
    for name, tensor in (
        ("DenseReluDense.wi_0.weight", w0),
        ("DenseReluDense.wi_1.weight", w1),
        ("DenseReluDense.wo.weight", wo),
    ):
        # Strip prefix to match local module params_dict
        local_name = name.removeprefix("DenseReluDense.")
        loaded = load_stacked_weight(
            f".{local_name}",
            tensor,
            {f".{k}": v for k, v in params_dict.items()},
            cfg.arch_config.stacked_params_mapping,
        )
        assert loaded is not None

    x = torch.randn(2, 128, 256, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        actual = ffn(x)

    c = math.sqrt(2.0 / math.pi)
    h0 = torch.nn.functional.linear(x.double(), w0.double())
    h1 = torch.nn.functional.linear(x.double(), w1.double())
    oracle = torch.nn.functional.linear(
        0.5 * h0 * (1.0 + torch.tanh(c * (h0 + 0.044715 * h0.pow(3)))) * h1,
        wo.double(),
    )
    h0_e = torch.nn.functional.linear(x, w0)
    h1_e = torch.nn.functional.linear(x, w1)
    eager = torch.nn.functional.linear(
        0.5 * h0_e * (1.0 + torch.tanh(c * (h0_e + 0.044715 * h0_e.pow(3)))) * h1_e,
        wo,
    )
    rms_eager = (eager.double() - oracle).pow(2).mean().sqrt().item()
    rms_actual = (actual.double() - oracle).pow(2).mean().sqrt().item()
    assert rms_actual <= 1.5 * rms_eager


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_t5_multi_head_attention_seq_len_1_fallback():
    from sglang.multimodal_gen.runtime.models.encoders.t5 import T5MultiHeadAttention

    mha = T5MultiHeadAttention()
    q = torch.randn(2, 1, 8, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 1, 8, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(2, 1, 8, 64, device="cuda", dtype=torch.bfloat16)
    bias = torch.zeros(2, 8, 1, 1, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        out = mha(q, k, v, attn_bias=bias)
    assert out.shape == (2, 1, 512)
    assert torch.isfinite(out).all()
    assert not mha._cudnn_sdpa_failed


def test_t5_postprocess_text_vectorized_matches_slice_pad():
    from sglang.multimodal_gen.configs.models.encoders import BaseEncoderOutput
    from sglang.multimodal_gen.configs.pipeline_configs.wan import t5_postprocess_text

    torch.manual_seed(0)
    hidden = torch.randn(2, 98, 64, dtype=torch.bfloat16)
    mask = torch.zeros(2, 98, dtype=torch.long)
    mask[0, :37] = 1
    mask[1, :98] = 1
    out = t5_postprocess_text(
        BaseEncoderOutput(last_hidden_state=hidden, attention_mask=mask), {}
    )
    assert out.prompt_embeds.shape == (2, 512, 64)
    assert out.prompt_seq_lens == [37, 98]
    assert torch.equal(out.prompt_embeds[0, :37], hidden[0, :37])
    assert torch.equal(
        out.prompt_embeds[0, 37:], torch.zeros(512 - 37, 64, dtype=torch.bfloat16)
    )
    assert torch.equal(out.prompt_embeds[1, :98], hidden[1, :98])
    assert torch.equal(
        out.prompt_embeds[1, 98:], torch.zeros(512 - 98, 64, dtype=torch.bfloat16)
    )
    assert (
        out.prompt_embeds_mask[0, :37].all()
        and not out.prompt_embeds_mask[0, 37:].any()
    )
    assert (
        out.prompt_embeds_mask[1, :98].all()
        and not out.prompt_embeds_mask[1, 98:].any()
    )


def test_text_encoding_stage_batches_cfg_when_cache_disabled():
    from types import SimpleNamespace
    from unittest import mock

    from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
    from sglang.multimodal_gen.runtime.models.encoders.base import TextEncoder
    from sglang.multimodal_gen.runtime.pipelines_core.stages.text_encoding import (
        TextEncodingStage,
    )

    class DummyEncoder(TextEncoder):
        supports_dp_encode = True

        def __init__(self):
            torch.nn.Module.__init__(self)

        def forward(self, *args, **kwargs):
            return None

    stage = TextEncodingStage(text_encoders=[DummyEncoder()], tokenizers=[object()])
    calls = []

    def fake_encode(texts, server_args, **kwargs):
        calls.append(texts)
        bsz = len(texts) if isinstance(texts, list) else 1
        emb = torch.arange(bsz * 4 * 8, dtype=torch.float32).reshape(bsz, 4, 8)
        msk = torch.ones(bsz, 4, dtype=torch.long)
        em = torch.ones(bsz, 4, dtype=torch.bool)
        sl = [4] * bsz
        return ([emb], [msk], [], [em], [sl])

    cfg = PipelineConfig()
    cfg.text_encoder_configs = (object(),)
    cfg.postprocess_text_funcs = (lambda o, _: o,)
    server_args = SimpleNamespace(disable_conditioning_cache=True, pipeline_config=cfg)
    batch = SimpleNamespace(
        prompt="a sunny meadow",
        negative_prompt="blurry",
        do_classifier_free_guidance=True,
        max_sequence_length=None,
        prompt_embeds=[],
        negative_prompt_embeds=[],
        pooled_embeds=[],
        neg_pooled_embeds=[],
        prompt_attention_mask=None,
        negative_attention_mask=None,
        prompt_embeds_mask=[],
        negative_prompt_embeds_mask=[],
        prompt_seq_lens=[],
        negative_prompt_seq_lens=[],
    )

    with mock.patch.object(stage, "encode_text", side_effect=fake_encode):
        stage.forward(batch, server_args)

    assert calls == [["a sunny meadow", "blurry"]]
    assert batch.prompt_embeds[0].shape == (1, 4, 8)
    assert batch.negative_prompt_embeds[0].shape == (1, 4, 8)
    assert torch.equal(
        batch.prompt_embeds[0][0], torch.arange(32, dtype=torch.float32).reshape(4, 8)
    )
    assert torch.equal(
        batch.negative_prompt_embeds[0][0],
        torch.arange(32, 64, dtype=torch.float32).reshape(4, 8),
    )

    # Conditioning cache enabled: must keep separate positive + cached negative calls
    calls.clear()
    server_args.disable_conditioning_cache = False
    batch.prompt_embeds = []
    batch.negative_prompt_embeds = []
    with (
        mock.patch.object(stage, "encode_text", side_effect=fake_encode),
        mock.patch.object(
            stage,
            "get_or_compute_negative_text_embedding",
            side_effect=lambda b, s, idx: fake_encode(b.negative_prompt, s),
        ),
    ):
        stage.forward(batch, server_args)
    assert calls == ["a sunny meadow", "blurry"]
