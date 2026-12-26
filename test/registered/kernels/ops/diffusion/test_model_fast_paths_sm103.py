"""SM103-only model fast paths split out of ``test_model_fast_paths.py``.

These run on the B300 lane; the other model wrappers there run on H100.
"""

import sys
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import try_flux2_token_cat_nvfp4
from sglang.multimodal_gen.runtime.layers.attention.backends import sdpa as sdpa_backend
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import VaeFastPathGate
from sglang.multimodal_gen.runtime.models.vaes.qwen_image21_vae_cuda_opt import (
    FusedUpsample2xConv,
)
from sglang.multimodal_gen.runtime.models.vaes.weight_fold import register_weight_fold
from sglang.test.ci.ci_register import register_cuda_ci

# These tests import diffusion extras and only need a single B300.
register_cuda_ci(est_time=10, stage="base-b-diffusion-unit", runner_config="1-gpu-b300")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="These fast paths require Blackwell SM103",
)


@torch.no_grad()
def test_packed_dynamic_cudnn_sdpa_runs_each_segment_alone():
    # mixed lengths: dynamic cuDNN never batches them, and every segment must
    # match its own call bitwise
    lengths = [64, 0, 64, 32, 784, 32, 64]
    bounds = [0]
    for length in lengths:
        bounds.append(bounds[-1] + length)
    q, k, v = torch.randn(3, bounds[-1], 16, 80, device="cuda", dtype=torch.bfloat16)
    attention = sdpa_backend.DynamicCudnnSDPAImpl(
        16, 80, causal=False, softmax_scale=80**-0.5
    )
    previous = torch.backends.cuda.cudnn_sdp_enabled()
    torch.backends.cuda.enable_cudnn_sdp(False)
    try:
        expected = torch.cat(
            [
                attention.forward(q[a:b][None], k[a:b][None], v[a:b][None], None)[0]
                for a, b in zip(bounds[:-1], bounds[1:])
                if a != b
            ]
        )
        with (
            patch.object(sdpa_backend, "torch_varlen_attn", None),
            patch.object(attention, "forward", wraps=attention.forward) as forward,
        ):
            actual = attention.forward_varlen(
                q,
                k,
                v,
                cu_seqlens=torch.tensor(bounds, device="cuda", dtype=torch.int32),
                max_seqlen=max(lengths),
                cu_seqlens_host=tuple(bounds),
            )
    finally:
        torch.backends.cuda.enable_cudnn_sdp(previous)
    assert forward.call_count == sum(n > 0 for n in lengths)
    assert torch.equal(actual, expected)


@torch.no_grad()
def test_anima_gated_residual_norm_matches_eager_and_observes_hooks():
    from unittest.mock import patch

    import sglang.multimodal_gen.runtime.models.dits.anima as anima

    torch.manual_seed(41)
    hidden = 2048
    norm = anima.AnimaAdaLayerNorm(hidden, rank=16).cuda().bfloat16().eval()
    residual = torch.randn(1, 37, hidden, device="cuda", dtype=torch.bfloat16)
    update = torch.randn_like(residual)
    gate, shift, scale, next_gate = torch.randn(
        1, 1, 4 * hidden, device="cuda", dtype=residual.dtype
    ).chunk(4, dim=-1)
    values = (shift, scale, next_gate)
    expected_residual = residual + gate * update
    expected, _ = norm(expected_residual, None, None, values=values)
    args = (norm, residual, update, gate, None, None, values)
    with patch.object(
        anima, "try_anima_gated_resnorm", wraps=anima.try_anima_gated_resnorm
    ) as fused:
        actual, result, returned_gate = anima._residual_then_norm(*args)
        fused.assert_called_once()
        assert torch.equal(actual, expected)
        assert torch.equal(result, expected_residual)
        assert returned_gate is next_gate

        def zero_norm(_module, _args, out):
            return torch.zeros_like(out)

        with norm.norm.register_forward_hook(zero_norm):
            actual, _, _ = anima._residual_then_norm(*args)
            hooked, _ = norm(expected_residual, None, None, values=values)
            assert torch.equal(actual, hooked)
            fused.assert_called_once()

    # A contiguous but misaligned residual must fall back for this call only.
    storage = torch.empty(
        residual.numel() + 1, device=residual.device, dtype=residual.dtype
    )
    unaligned = storage[1:].view_as(residual).copy_(residual)
    assert (
        anima.try_anima_gated_resnorm(
            unaligned, update, gate, scale, shift, norm.norm.eps
        )
        is None
    )
    actual, result, _ = anima._residual_then_norm(
        norm, unaligned, update, gate, None, None, values
    )
    assert torch.equal(result, expected_residual) and torch.equal(actual, expected)
    with patch.object(
        anima, "try_anima_gated_resnorm", wraps=anima.try_anima_gated_resnorm
    ) as fused:
        actual, _, _ = anima._residual_then_norm(*args)
        fused.assert_called_once()
        assert torch.equal(actual, expected)


@torch.inference_mode()
def test_anima_erf_gelu_cold_capture_falls_back(monkeypatch):
    from sglang.kernels.ops.diffusion.activation import gelu_erf_lookup_triton as gelu
    from sglang.multimodal_gen.runtime.models.dits import anima

    gate = anima.BitExactFusionGate("cold GELU", per_signature=True)
    monkeypatch.setattr(anima, "_ANIMA_GELU", gate)
    monkeypatch.setattr(gelu, "_TABLES", {})
    x = torch.randn((1, 4096, 8192), device="cuda", dtype=torch.bfloat16)
    F.gelu(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = anima._ffn_gelu(x)
    x.normal_()
    graph.replay()
    assert not gate.verified and not gelu._TABLES
    assert torch.equal(out.view(torch.int16), F.gelu(x).view(torch.int16))


@torch.inference_mode()
def test_anima_erf_gelu_uses_all_bf16_encodings(monkeypatch):
    from sglang.multimodal_gen.runtime.models.dits import anima

    gate = anima.BitExactFusionGate("test GELU", per_signature=True)
    monkeypatch.setattr(anima, "_ANIMA_GELU", gate)
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).short()
    x = bits.view(torch.bfloat16).repeat(512).view(1, 4096, 8192)
    expected = F.gelu(x)
    actual = anima._ffn_gelu(x)
    assert gate.is_verified((x.device, x.shape))
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    for other in (x[:, :1], x.transpose(1, 2), x._neg_view(), x.half()):
        assert anima.try_gelu_erf_lookup(other) is None
    tail = x.new_empty(x.numel() + 1)
    assert anima.try_gelu_erf_lookup(tail) is None

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = anima._ffn_gelu(x)
    x.normal_()
    graph.replay()
    assert torch.equal(out.view(torch.int16), F.gelu(x).view(torch.int16))


def test_flux2_token_cat_nvfp4_matches_flashinfer():
    import flashinfer

    torch.manual_seed(20260830)
    attention = torch.randn(1, 17, 6144, device="cuda", dtype=torch.bfloat16)
    mlp = torch.randn(1, 17, 18432, device="cuda", dtype=torch.bfloat16)
    global_scale = torch.tensor(0.625, device="cuda", dtype=torch.float32)

    expected_fp4, expected_scales = flashinfer.fp4_quantize(
        torch.cat([attention, mlp], dim=-1).view(-1, 24576), global_scale
    )
    actual = try_flux2_token_cat_nvfp4(attention, mlp, global_scale)

    assert actual is not None
    actual_fp4, actual_scales = actual
    assert torch.equal(actual_fp4, expected_fp4)
    assert torch.equal(
        actual_scales.view(torch.uint8), expected_scales.view(torch.uint8)
    )


@pytest.mark.parametrize("heads,tokens", [(8, 37), (16, 257), (16, 513)])
@torch.inference_mode()
def test_anima_rmsnorm_and_rotary_rounding(heads, tokens):
    from sglang.kernels.ops.diffusion import prepare_rmsnorm_rope_rotate_half_fp32
    from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
    from sglang.multimodal_gen.runtime.models.dits.anima import _anima_rope_eager

    generator = torch.Generator(device="cuda").manual_seed(1101)
    shape = (2, tokens, heads, 128)
    q, k = [
        torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
        for _ in range(2)
    ]
    q[..., 0] = -0.0
    k[..., 64] = -0.0
    norms = [RMSNorm(128, eps=1e-6).to(device="cuda", dtype=q.dtype) for _ in range(2)]
    for norm in norms:
        norm.weight.normal_(generator=generator)
    theta = torch.randn(tokens, 128, generator=generator, device="cuda")
    cos, sin = theta.cos(), theta.sin()
    reference = _anima_rope_eager(norms[0](q), norms[1](k), cos, sin)
    wq, wk = (norm.weight for norm in norms)
    launch = prepare_rmsnorm_rope_rotate_half_fp32(q, k, wq, wk, cos, sin, 1e-6)
    assert launch is not None
    result = launch()
    assert (
        prepare_rmsnorm_rope_rotate_half_fp32(q, k, wq[:-1], wk, cos, sin, 1e-6) is None
    )
    for actual, expected in zip(result, reference):
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@torch.inference_mode()
def test_anima_rotary_preserves_rmsnorm_forward_hook(monkeypatch):
    from types import SimpleNamespace

    import sglang.multimodal_gen.runtime.models.dits.anima as anima
    from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm

    q = torch.ones(1, 7, 8, 128, device="cuda", dtype=torch.bfloat16)
    k = -q
    q_norm, k_norm = [
        RMSNorm(128, eps=1e-6).to(device="cuda", dtype=q.dtype) for _ in range(2)
    ]
    site = SimpleNamespace(norm_q=q_norm, norm_k=k_norm)
    cos = torch.ones(7, 128, device="cuda")
    sin = torch.zeros_like(cos)
    calls = []

    gate = anima.BitExactFusionGate("Anima test", per_signature=True)
    monkeypatch.setattr(anima, "_ANIMA_NORM_ROPE", gate)
    anima.AnimaAttention._norm_rope(site, q, k, cos, sin)
    assert gate.verified and not gate.disabled

    def modify_q(module, args, output):
        calls.append("q")
        return output + 1

    with k_norm.register_forward_hook(lambda *args: calls.append("k")):
        with q_norm.register_forward_hook(modify_q):
            actual = anima.AnimaAttention._norm_rope(site, q, k, cos, sin)
    expected = anima._anima_rope_eager(q_norm(q) + 1, k_norm(k), cos, sin)
    assert calls == ["k", "q"]
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))

    site.norm_k = torch.nn.Identity()
    actual = anima.AnimaAttention._norm_rope(site, q, k, cos, sin)
    expected = anima._anima_rope_eager(q_norm(q), k, cos, sin)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))


@torch.no_grad()
def test_qwen21_high_upsample_view_and_weight_lifetime():
    gate = VaeFastPathGate()
    gate.enabled = gate.high = True
    conv = torch.nn.Conv2d(288, 288, 3, padding=1, device="cuda", dtype=torch.bfloat16)
    chain = torch.nn.Sequential(torch.nn.Upsample(scale_factor=2, mode="nearest"), conv)
    wrapper = FusedUpsample2xConv(chain, gate).to(memory_format=torch.channels_last)
    x = torch.randn((1, 288, 512, 512), device="cuda", dtype=torch.bfloat16).contiguous(
        memory_format=torch.channels_last
    )
    cropped = wrapper.forward_no_bias(x)
    padded = wrapper._sgl_folded
    assert padded.shape == (288, 320, 4, 4)
    assert cropped.shape == (1, 288, 1024, 1024)
    assert cropped.stride(1) == 1 and cropped.stride(3) == 320
    reference = F.conv_transpose2d(x, padded, stride=2, padding=1)
    assert torch.equal(cropped, reference[:, :288])
    del cropped, reference
    gate.high = False
    native = wrapper.forward_no_bias(x)
    assert wrapper._sgl_folded.shape == (288, 288, 4, 4)
    assert torch.equal(
        native, F.conv_transpose2d(x, wrapper._sgl_folded, stride=2, padding=1)
    )
    del native
    conv.weight.zero_()
    gate.high = True
    assert torch.count_nonzero(wrapper.forward_no_bias(x)).item() == 0
    assert wrapper.state_dict().keys() == {"1.weight", "1.bias"}


@torch.inference_mode()
def test_flux2_high_vae_softmax_workspace():
    from sglang.kernels.ops.diffusion.attention.flux2_vae import (
        _tile_online_softmax_bf16,
    )

    cols = 4096
    rows = 3
    logits_0 = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    logits_1 = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    probs_0 = torch.empty((rows, cols), device="cuda", dtype=torch.bfloat16)
    probs_1 = torch.empty((rows, cols), device="cuda", dtype=torch.bfloat16)
    m_buf = torch.empty((rows,), device="cuda", dtype=torch.float32)
    l_buf = torch.empty((rows,), device="cuda", dtype=torch.float32)
    alpha_buf = torch.empty((rows,), device="cuda", dtype=torch.float32)
    scale = 512**-0.5

    _tile_online_softmax_bf16[(rows,)](
        logits_0,
        probs_0,
        m_buf,
        l_buf,
        alpha_buf,
        cols,
        logits_0.stride(0),
        probs_0.stride(0),
        scale=scale,
        BLOCK_N=cols,
        FIRST_TILE=True,
        num_warps=8,
    )
    _tile_online_softmax_bf16[(rows,)](
        logits_1,
        probs_1,
        m_buf,
        l_buf,
        alpha_buf,
        cols,
        logits_1.stride(0),
        probs_1.stride(0),
        scale=scale,
        BLOCK_N=cols,
        FIRST_TILE=False,
        num_warps=8,
    )
    combined = torch.cat([logits_0, logits_1], dim=-1)
    expected = (combined * scale).softmax(-1)
    actual = (
        torch.cat(
            [probs_0.float() * alpha_buf[:, None], probs_1.float()],
            dim=-1,
        )
        / l_buf[:, None]
    )
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-4)


@torch.inference_mode()
def test_flux2_high_vae_full_context_attention(monkeypatch):
    from unittest.mock import Mock

    from diffusers.models.attention_processor import Attention

    from sglang.kernels.ops.diffusion.attention import flux2_vae
    from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
        register_vae_fast_path_gate,
        use_vae_fast_path,
    )
    from sglang.multimodal_gen.runtime.models.vaes.flux2_vae_cuda_opt import (
        _attn_fast_forward,
    )

    attention = Attention(query_dim=512, heads=1, dim_head=512, bias=True)
    attention = attention.to(device="cuda", dtype=torch.bfloat16).eval()
    gate = VaeFastPathGate()
    attention._sgl_gate = gate
    register_weight_fold(attention)
    attention._sgl_wide_attention = False
    register_vae_fast_path_gate(attention, gate)
    kernel = Mock(wraps=flux2_vae.try_flux2_vae_attention)
    monkeypatch.setattr(flux2_vae, "try_flux2_vae_attention", kernel)
    x = torch.randn(1, 512, 256, 256, device="cuda", dtype=torch.bfloat16)
    x = x.contiguous(memory_format=torch.channels_last)
    with use_vae_fast_path(attention, True):
        reference = _attn_fast_forward(attention, x)
    kernel.assert_not_called()
    attention._sgl_wide_attention = True
    with use_vae_fast_path(attention, True, high=True):
        # 32x32 = 1024 tokens is below _MIN_TOKENS=4096 and stays on SDPA.
        _attn_fast_forward(attention, x[:, :, :32, :32])
        kernel.assert_not_called()
        actual = _attn_fast_forward(attention, x)
        kernel.assert_called_once()
        error = (actual.float() - reference.float()).norm() / reference.float().norm()
        assert error.item() < 0.01

        # An unavailable workspace must preserve the original SDPA output.
        empty = torch.empty

        def limited_empty(shape, *args, **kwargs):
            if shape == (4096, 4096) and kwargs.get("dtype") == torch.float32:
                raise torch.OutOfMemoryError("insufficient score workspace")
            return empty(shape, *args, **kwargs)

        with monkeypatch.context() as limited:
            limited.setattr(torch, "empty", limited_empty)
            assert torch.equal(_attn_fast_forward(attention, x), reference)
        assert kernel.call_count == 2
    assert not gate.high


@torch.inference_mode()
def test_anima_modulation_reuse_respects_weight_epoch_and_budget():
    from unittest.mock import patch

    import sglang.multimodal_gen.runtime.models.dits.anima as anima
    from sglang.multimodal_gen.runtime.cache.conditioning import (
        ConditioningCache,
        invalidate_conditioning_caches,
    )

    torch.manual_seed(17)
    owner = torch.nn.Module().eval()
    owner._unquantized = True
    owner.norms = (
        torch.nn.ModuleList(
            [
                anima.AnimaAdaLayerNorm(2048, rank=16, gated=gated)
                for gated in (True, False)
            ]
        )
        .cuda()
        .bfloat16()
        .eval()
    )
    for weight in owner.norms.parameters():
        weight.normal_(std=0.025)
    embedded = torch.randn(1, 2048, dtype=torch.bfloat16, device="cuda")
    temb = torch.randn_like(embedded).repeat(1, 3)
    lookup = anima.AnimaTransformer3DModel._shared_step_modulations
    size = 5 * embedded.nbytes
    cache = ConditioningCache(max_bytes=size, max_entries=1)

    def check(time, embedding=embedded):
        result = lookup(owner, owner.norms, embedding, time)
        expected = [n.project_modulation(embedding, time) for n in owner.norms]
        assert len(result) == len(expected)
        for cached, projected in zip(result, expected, strict=True):
            assert len(cached) == len(projected)
            assert all(
                torch.equal(a, b) for a, b in zip(cached, projected, strict=True)
            )
        return result[0][0]

    with patch.object(anima, "get_world_size", return_value=1), cache.scope():
        original = check(temb)
        assert torch.equal(original, check(temb.clone()))
        assert (cache.misses, cache.hits) == (1, 1)
        check(temb + 1)
        assert torch.equal(original, check(temb))
        assert cache.stats()["evictions"] == 2
        changed = embedded.clone()
        changed[0, -1] += 1
        check(temb, changed)
        assert (cache.misses, cache.hits) == (4, 1)
        assert torch.equal(original, check(temb, embedded.clone()))
        assert (cache.misses, cache.hits) == (5, 1)
        assert lookup(owner, owner.norms, embedded, temb.float()) is None
        strided = torch.stack((temb, temb), dim=-1)[..., 0]
        assert lookup(owner, owner.norms, embedded, strided) is None
        invalidate_conditioning_caches([owner])
        owner.norms[0].linear_2.weight.zero_()
        assert not torch.equal(original, check(temb))
        with owner.norms[0].linear_2.register_forward_hook(lambda *args: None):
            assert lookup(owner, owner.norms, embedded, temb) is None
        with ConditioningCache(max_bytes=size - 1).scope():
            assert lookup(owner, owner.norms, embedded, temb) is None


@torch.inference_mode()
def test_sana_text_residual_replays_and_preserves_strides():
    from sglang.kernels.kda_kernels import residual_gate_add_jit as rga
    from sglang.kernels.ops.diffusion import add_transposed_residual

    x = torch.randn(1, 2240, 8199, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    y = torch.randn(x.shape, device=x.device, dtype=x.dtype)

    def check(actual, a, b):
        expected = a + b
        assert expected.stride() == actual.stride()
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))

    with patch.object(
        rga, "_residual_gate_add_transposed", wraps=rga._residual_gate_add_transposed
    ) as impl:
        check(add_transposed_residual(x, y), x, y)
        assert impl.call_count == 1
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = add_transposed_residual(x, y)
        for _ in range(2):
            x.normal_()
            y.normal_()
            x[:, 0] = -0.0
            y[:, 0] = -0.0
            x[:, 1] = float("inf")
            y[:, 1] = -float("inf")
            graph.replay()
            check(out, x, y)
        impl.reset_mock()
        for a, b in [
            (x.contiguous(), y),
            (x, y[..., 0:1]),
            (x[:, :-1], y[:, :-1]),
            (x, torch._neg_view(y)),
        ]:
            check(add_transposed_residual(a, b), a, b)
        impl.assert_not_called()


@torch.no_grad()
def test_sana_packed_value_cast_replay():
    from sglang.kernels.ops.diffusion import try_unpack_sana_value
    from sglang.multimodal_gen.runtime.models.dits.sana_video import _value_fp32

    n = 8199
    qkv = torch.randn(1, n, 3, 20, 112, device="cuda", dtype=torch.bfloat16)
    value = qkv[:, :, 2].permute(0, 2, 3, 1)

    def check(actual):
        ref = value.float()
        assert actual.dtype == torch.float32 and actual.stride() == ref.stride()
        assert torch.equal(actual.view(torch.int32), ref.view(torch.int32))

    check(try_unpack_sana_value(value))
    check(_value_fp32(value))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = try_unpack_sana_value(value)
    qkv.normal_()
    # Every BF16 bit pattern, including negative zero, subnormals and NaNs.
    codes = torch.arange(32 * 2240, device="cuda", dtype=torch.int32).to(torch.int16)
    qkv[:, :32, 2].view(torch.int16).copy_(codes.view(1, 32, 20, 112))
    graph.replay()
    check(result)

    assert try_unpack_sana_value(value.contiguous()) is None
    assert try_unpack_sana_value(value[..., :64]) is None
    assert try_unpack_sana_value(value[:, :, :, ::2]) is None
    assert try_unpack_sana_value(value.float()) is None
    assert try_unpack_sana_value(torch._neg_view(value)) is None
    with torch.enable_grad():
        assert try_unpack_sana_value(value) is None
        check(_value_fp32(value))


@torch.inference_mode()
def test_sana_context_scale_replay():
    from sglang.kernels.ops.diffusion import try_sana_context_scale
    from sglang.multimodal_gen.runtime.models.dits import sana_video

    n = 8199
    ctx = torch.randn(1, 20, 112, n, device="cuda", dtype=torch.float32)
    scale = torch.randn(1, 20, 1, n, device="cuda", dtype=torch.bfloat16)

    def check(out):
        ref = torch.mul(ctx, scale, out=torch.empty_like(ctx, dtype=torch.bfloat16))
        assert out.stride() == ref.stride()
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16))

    check(try_sana_context_scale(ctx, scale))
    assert try_sana_context_scale(ctx[..., :-1], scale[..., :-1]) is None
    assert try_sana_context_scale(ctx, scale[..., ::2]) is None
    assert try_sana_context_scale(ctx, torch._neg_view(scale)) is None
    # Include a signed zero, subnormal, rounding ties and non-finite values.
    edge = torch.tensor(
        [
            -2147483648,
            0x00010000,
            0x3F808000,
            0x3F818000,
            0x7F7FFFFF,
            0x7F800000,
            0x7FA12345,
        ],
        device="cuda",
        dtype=torch.int32,
    ).view(torch.float32)
    g = torch.cuda.CUDAGraph()
    with patch.object(torch, "mul", side_effect=AssertionError):
        with torch.cuda.graph(g):
            out = sana_video._normalize_attention_output(ctx, scale, torch.bfloat16)
    for _ in range(2):
        ctx.normal_()
        scale.normal_()
        ctx[..., : edge.numel()] = edge
        scale[..., : edge.numel()] = 1
        g.replay()
        check(out)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
