"""Numerical contracts of the LingBot-VLA-2.0 Base action operators."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@pytest.mark.skipif(
    torch.version.cuda is None or not torch.cuda.is_available(),
    reason="the Base release normalization uses NVIDIA PTX",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("width", "modulate"), [(128, False), (768, True), (768, False), (2560, False)]
)
def test_base_release_normalization(dtype, width, modulate):
    from sglang.kernels.ops.diffusion import lingbot_vla_rmsnorm

    generator = torch.Generator(device="cuda").manual_seed(160)
    hidden = torch.randn(2, 51, width, generator=generator, device="cuda", dtype=dtype)
    weight = torch.randn(width, generator=generator, device="cuda", dtype=dtype)
    # Replay the release's FP32 addition order independently of Triton.
    vec = 1 if width == 128 else 4
    chunks = hidden.float().square().reshape(2, 51, -1, 32, vec).unbind(2)
    lanes = chunks[0]
    for chunk in chunks[1:]:
        lanes = lanes + chunk
    components = lanes.unbind(-1)
    lanes = components[0]
    for component in components[1:]:
        lanes = lanes + component
    for _ in range(5):
        lanes = lanes[..., ::2] + lanes[..., 1::2]
    normalized = hidden.float() * torch.rsqrt(lanes * (1.0 / width) + 1e-6)
    gamma = beta = None
    if modulate:
        gamma, beta = torch.randn(
            2, 2, width, generator=generator, device="cuda", dtype=dtype
        ).unbind(0)
        expected = (
            (1 + gamma.float()[:, None]) * (weight * normalized) + beta.float()[:, None]
        ).to(dtype)
    else:
        expected = weight * normalized.to(dtype)
    torch.testing.assert_close(
        lingbot_vla_rmsnorm(hidden, weight, 1e-6, gamma, beta), expected, atol=0, rtol=0
    )


@pytest.mark.skipif(
    torch.version.cuda is None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() < (8, 0),
    reason="Base grouped experts require an SM80 or newer NVIDIA GPU",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_base_release_routing(dtype):
    from sglang.kernels.ops.diffusion import lingbot_vla_routed_experts

    generator = torch.Generator(device="cuda").manual_seed(160)

    def random(*shape):
        return torch.randn(shape, generator=generator, device="cuda", dtype=dtype)

    # Replay the four selected routes individually, including uneven expert
    # populations, to validate token/slot alignment and FP32 accumulation order.
    hidden = random(128, 51).T
    selected = random(51, 7).float().topk(4, dim=-1).indices
    probabilities = random(51, 4).float().softmax(-1).to(dtype)
    gate, up, down = random(7, 64, 128), random(7, 64, 128), random(7, 128, 64)
    all_routes = lingbot_vla_routed_experts(
        hidden, probabilities, selected, gate, up, down
    )
    expected = torch.zeros_like(hidden, dtype=torch.float32)
    for slot in range(4):
        expected += lingbot_vla_routed_experts(
            hidden,
            probabilities[:, slot : slot + 1].contiguous(),
            selected[:, slot : slot + 1].contiguous(),
            gate,
            up,
            down,
        )
    torch.testing.assert_close(all_routes, expected, atol=0, rtol=0)

    # Moving the weight past down changes the final BF16 value from 4 to 4.03125.
    hidden = torch.zeros_like(hidden[:1])
    hidden[0, 0] = 1
    gate.zero_()
    up.zero_()
    down.zero_()
    gate[0, :2, 0] = 32
    up[0, :2, 0] = torch.tensor([1.25, 1.5], device=hidden.device) / 32
    down[0, 0, :2] = 0.5
    selected = torch.arange(4, device=hidden.device)[None]
    probabilities = hidden.new_tensor([[2.921875, 1.078125, 0, 0]])
    actual = lingbot_vla_routed_experts(hidden, probabilities, selected, gate, up, down)
    middle = (torch.tensor([1.25, 1.5], device=hidden.device) * 2.921875).to(dtype)
    expected = torch.zeros_like(actual)
    expected[0, 0] = middle.float().sum() * 0.5
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or torch.cuda.get_device_capability() != (9, 0),
    reason="LingBot BF16 Hopper path",
)


@_sm90
@pytest.mark.parametrize("tokens", [51, 204])
def test_sm90_topk_ties_and_weights(tokens):
    from sglang.kernels.ops.diffusion import lingbot_vla_sm90_router

    torch.manual_seed(53)
    logits = torch.randn(tokens, 32, device="cuda")
    logits[: tokens // 2].round_()
    logits[0].zero_()
    for bias in (
        torch.zeros(32, device="cuda"),
        torch.randn(32, device="cuda", dtype=torch.bfloat16),
    ):
        ids, weights = lingbot_vla_sm90_router(logits, bias, 4.0)
        p = logits.sigmoid()
        expected = (p + bias).topk(4, dim=-1).indices
        w = p.gather(1, expected)
        a, b, c, d = w.unbind(-1)
        ref = (w / (((a + b) + (c + d))[:, None] + 1e-20) * 4).bfloat16()
        assert torch.equal(ids, expected.int())
        assert torch.equal(weights.view(torch.int16), ref.view(torch.int16))


@_sm90
def test_sm90_swiglu_rounds_before_multiply():
    from sglang.kernels.ops.diffusion import lingbot_vla_silu_mul

    torch.manual_seed(17)
    x = torch.randn(51, 1408, device="cuda", dtype=torch.bfloat16)
    g, u = x.chunk(2, -1)
    ref = torch.nn.functional.silu(g) * u
    assert torch.equal(
        lingbot_vla_silu_mul(x, round_silu=True).view(torch.int16),
        ref.view(torch.int16),
    )


def _reference_gqa(q, k, v, mask):
    k = k.repeat_interleave(4, dim=2).transpose(1, 2)
    v = v.repeat_interleave(4, dim=2).transpose(1, 2)
    x = (q.transpose(1, 2) @ k.transpose(-1, -2)) * (128**-0.5)
    p = x.masked_fill(~mask[:, None], -2.3819763e38).softmax(-1)
    return (p @ v).transpose(1, 2).flatten(2).bfloat16()


@_sm90
@pytest.mark.parametrize("n", [131, 286])
def test_sm90_prefix_masked_rows(n):
    from sglang.kernels.ops.diffusion import lingbot_vla_sm90_prefix_attention

    torch.manual_seed(45)
    q, k, v = [torch.randn(2, n, h, 128, device="cuda") for h in (32, 8, 8)]
    mask = (torch.rand(2, n, n, device="cuda") > 0.25).tril()
    mask[:, 4] = False
    ref = _reference_gqa(q, k, v, mask)
    y = lingbot_vla_sm90_prefix_attention(q, k, v, mask)
    assert torch.equal(y.view(torch.int16), ref.view(torch.int16))


@_sm90
@pytest.mark.parametrize("batch,prefix", [(1, 286), (4, 155)])
def test_sm90_action_cache_reuse(batch, prefix):
    from sglang.kernels.ops.diffusion import lingbot_vla_sm90_action_attention

    torch.manual_seed(63)
    n = 51
    t = prefix + n
    k, v = [torch.randn(batch * 8, t, 128, device="cuda") for _ in range(2)]
    k0, v0 = k[:, :prefix].clone(), v[:, :prefix].clone()
    mask = torch.rand(batch, n, t, device="cuda") > 0.2
    mask[:, 0, prefix + 1 :] = False
    cos, sin = [torch.randn(batch, n, 128, device="cuda") for _ in range(2)]

    def rotate(x):
        left, right = x.chunk(2, -1)
        return x * cos[:, :, None] + torch.cat((-right, left), dim=-1) * sin[:, :, None]

    for _ in range(2):
        x = torch.randn(batch, n, 6144, dtype=torch.bfloat16, device="cuda")
        q, ks, vs = x.float().view(batch, n, 48, 128).split([32, 8, 8], 2)
        y = lingbot_vla_sm90_action_attention(x, k, v, mask, cos, sin)
        for out, old, tail in ((k, k0, rotate(ks)), (v, v0, vs)):
            assert torch.equal(out[:, :prefix], old)
            assert torch.equal(
                out[:, prefix:], tail.transpose(1, 2).reshape(batch * 8, n, 128)
            )
        keys, values = [a.view(batch, 8, t, 128).transpose(1, 2) for a in (k, v)]
        ref = _reference_gqa(rotate(q), keys, values, mask)
        assert torch.equal(y.view(torch.int16), ref.view(torch.int16))


@_sm90
def test_sm90_qk_rounding_strided_heads():
    from sglang.kernels.ops.diffusion import (
        lingbot_vla_qkv_qknorm_rope,
        lingbot_vla_rmsnorm,
    )

    torch.manual_seed(23)
    x = torch.randn(2, 131, 6144, device="cuda", dtype=torch.bfloat16)
    qw, kw = [torch.randn(128, device="cuda", dtype=x.dtype) for _ in range(2)]
    cos, sin = [torch.randn(2, 131, 128, device="cuda") for _ in range(2)]
    out = cos.new_empty(2, 32, 131, 128).transpose(1, 2)
    q, k, v = lingbot_vla_qkv_qknorm_rope(
        x,
        qw,
        kw,
        cos,
        sin,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        round_norm=True,
        q_out=out,
    )
    q0, k0, v0 = x.view(2, 131, 48, 128).split((32, 8, 8), 2)
    for actual, base, weight in ((q, q0, qw), (k, k0, kw)):
        y = lingbot_vla_rmsnorm(base, weight, 1e-6).float()
        left, right = y.chunk(2, -1)
        ref = y * cos[:, :, None] + torch.cat((-right, left), dim=-1) * sin[:, :, None]
        assert torch.equal(actual.view(torch.int32), ref.view(torch.int32))
    assert torch.equal(v, v0.float())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
