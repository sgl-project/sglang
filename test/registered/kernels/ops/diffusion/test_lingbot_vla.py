"""Numerical contracts of the LingBot-VLA-2.0 Base action operators."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-large")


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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
