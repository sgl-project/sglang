# SPDX-License-Identifier: Apache-2.0
"""Pi0.5 RTC guidance: schedules, direct correction, and the sample_actions loop."""

from types import SimpleNamespace

import pytest
import torch

from sglang.multimodal_gen.runtime.models.vlas import pi05_policy
from sglang.multimodal_gen.runtime.models.vlas.pi05_policy import Pi05PolicyModel
from sglang.multimodal_gen.runtime.vla.pi05_rtc import (
    Pi05RTCGuidance,
    rtc_guidance_weight,
    rtc_guided_velocity,
    rtc_prefix_weights,
)

H, A = 8, 3


def toy_velocity(x, t):
    # Nonlinear in x, so the denoiser Jacobian is not the identity.
    return 0.7 * torch.tanh(1.3 * x) - 0.2 * x.roll(1, dims=1) + 0.1 * t


@pytest.mark.parametrize(
    "delay,horizon,total,expected",
    [
        (2, 5, 8, [1, 1, 0.75, 0.5, 0.25, 0, 0, 0]),
        (0, 3, 5, [0.75, 0.5, 0.25, 0, 0]),
        (3, 3, 5, [1, 1, 1, 0, 0]),
        (4, 3, 5, [1, 1, 1, 0, 0]),
        (0, 0, 4, [0, 0, 0, 0]),
        (2, 9, 4, [1, 1, 2 / 3, 1 / 3]),
    ],
)
def test_linear_prefix_weights(delay, horizon, total, expected):
    torch.testing.assert_close(
        rtc_prefix_weights(delay, horizon, total),
        torch.tensor(expected, dtype=torch.float32),
    )


@pytest.mark.parametrize("bad", [-1, 1.0, True, None])
def test_prefix_weights_reject_non_integers(bad):
    with pytest.raises(ValueError):
        rtc_prefix_weights(bad, 3, 5)


def reference_guidance_weight(time, max_weight):
    # LeRobot's tensor expression, kept independent of the helper's float math.
    tau = torch.as_tensor(1 - time)
    sq = (1 - tau) ** 2
    inv_r2 = (sq + tau**2) / sq
    c = torch.nan_to_num((1 - tau) / tau, posinf=max_weight)
    weight = torch.nan_to_num(c * inv_r2, posinf=max_weight)
    return torch.minimum(weight, torch.as_tensor(max_weight)).item()


@pytest.mark.parametrize("time", [1.0, 0.9, 0.5, 0.2, 0.1, 0.0])
def test_guidance_weight_matches_reference_expression(time):
    assert rtc_guidance_weight(time, 10.0) == pytest.approx(
        reference_guidance_weight(time, 10.0), rel=1e-6, abs=1e-6
    )


def test_direct_correction_equals_reference_order_autograd():
    # LeRobot computes v before x_t requires grad, so autograd only sees
    # x1 = x_t - t * v with v constant and returns the weighted error.
    torch.manual_seed(0)
    x = torch.randn(1, H, A)
    target = torch.randn(1, H, A)
    weights = rtc_prefix_weights(2, 5, H)[None, :, None].expand(1, H, A)
    t = 0.6
    v = toy_velocity(x, t)
    leaf = x.clone().requires_grad_(True)
    x1 = leaf - t * v
    err = (target - x1) * weights
    (grad,) = torch.autograd.grad(x1, leaf, err.detach())
    expected = v - 4.0 * grad
    actual = rtc_guided_velocity(x, v, t, target, weights, 4.0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_direct_correction_is_not_the_full_denoiser_vjp():
    torch.manual_seed(1)
    x = torch.randn(1, H, A)
    target = torch.randn(1, H, A)
    weights = rtc_prefix_weights(2, 5, H)[None, :, None].expand(1, H, A)
    t = 0.6
    leaf = x.clone().requires_grad_(True)
    v = toy_velocity(leaf, t)
    x1 = leaf - t * v
    err = (target - x1) * weights
    (full,) = torch.autograd.grad(x1, leaf, err.detach())
    direct = rtc_guided_velocity(x, v.detach(), t, target, weights, 1.0)
    # Full VJP adds -t * J^T err; it vanishes only for a linear-identity denoiser.
    assert (v.detach() - full - direct).abs().max() > 1e-3


def test_zero_strength_and_matching_target_leave_velocity_unchanged():
    torch.manual_seed(2)
    x, v = torch.randn(1, H, A), torch.randn(1, H, A)
    weights = torch.ones(1, H, A)
    target = torch.randn(1, H, A)
    assert torch.equal(rtc_guided_velocity(x, v, 0.5, target, weights, 0.0), v)
    torch.testing.assert_close(
        rtc_guided_velocity(x, v, 0.5, x - 0.5 * v, weights, 10.0), v
    )


def test_prepare_zero_pads_like_lerobot():
    guide = Pi05RTCGuidance(torch.ones(1, 4, 2, dtype=torch.float64), 1)
    x = torch.zeros(1, H, A)
    target, weights = guide.prepare(x)
    assert target.dtype == weights.dtype == torch.float32
    assert torch.equal(target[0, :4, :2], torch.ones(4, 2))
    assert target[0, 4:].abs().sum() == 0 and target[0, :, 2].abs().sum() == 0
    for column in range(A):
        torch.testing.assert_close(weights[0, :, column], rtc_prefix_weights(1, 4, H))


@pytest.mark.parametrize(
    "actions,delay,weight",
    [
        (torch.ones(4, 2), 0, 10.0),
        (torch.ones(1, 0, 2), 0, 10.0),
        (torch.ones(1, 3, 0), 0, 10.0),
        (torch.tensor([[[0.0, float("nan")]]]), 0, 10.0),
        (torch.ones(1, 3, 2), 4, 10.0),
        (torch.ones(1, 3, 2), -1, 10.0),
        (torch.ones(1, 3, 2), True, 10.0),
        (torch.ones(1, 3, 2), 1, 0.0),
        (torch.ones(1, 3, 2), 1, float("inf")),
    ],
)
def test_invalid_guidance_is_rejected(actions, delay, weight):
    with pytest.raises(ValueError):
        Pi05RTCGuidance(actions, delay, weight)


@pytest.mark.parametrize("shape", [(2, 4, 2), (1, H + 1, 2), (1, 4, A + 1)])
def test_guidance_larger_than_policy_shape_is_rejected(shape):
    with pytest.raises(ValueError):
        Pi05RTCGuidance(torch.ones(shape), 0).prepare(torch.zeros(1, H, A))


class FakePolicy:
    def __init__(self, batch_size=1):
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(action_horizon=H, action_dim=A)
        self.graph_runner = SimpleNamespace(enabled=True)
        self.loop_graph_runner = SimpleNamespace(enabled=False)
        self.core_model = SimpleNamespace(prepare_denoise_layout=lambda *a, **kw: None)
        self.graph_flags = []
        self.sp = False

    # The real method: it returns PREFIX unchanged, as for any prefix it cannot compact.
    _compact_action_prefix = Pi05PolicyModel._compact_action_prefix

    def _offload_action_expert_between_requests(self):
        return False

    def _can_use_action_sequence_parallel(self, prefix_context, horizon):
        return self.sp

    def denoise_step(self, prefix_context, x_t, timestep, **kwargs):
        self.graph_flags.append(kwargs["use_cuda_graph"])
        return toy_velocity(x_t, timestep[:, None, None])


class StaticBufferPolicy(FakePolicy):
    """Mimics VLADenoiseGraphRunner replay: inputs are copied into fixed
    buffers and every step returns the same output tensor, overwritten in place."""

    def __init__(self):
        super().__init__()
        self.static_x_t = torch.zeros(1, H, A)
        self.static_output = torch.zeros(1, H, A)

    def denoise_step(self, prefix_context, x_t, timestep, **kwargs):
        self.graph_flags.append(kwargs["use_cuda_graph"])
        if not kwargs["use_cuda_graph"]:
            return toy_velocity(x_t, timestep[:, None, None])
        self.static_x_t.copy_(x_t)
        self.static_output.copy_(toy_velocity(self.static_x_t, timestep[:, None, None]))
        return self.static_output


PREFIX = SimpleNamespace(
    layout={},
    past_key_values=None,
    prefix_pad_masks=torch.ones(1, 4, dtype=torch.bool),
)


def sample(policy, noise, steps=10, **kwargs):
    observation = SimpleNamespace(batch_size=noise.shape[0])
    return Pi05PolicyModel.sample_actions(
        policy, observation, PREFIX, noise=noise, num_steps=steps, **kwargs
    )


def independent_loop(noise, steps, guide=None):
    x = noise.clone()
    target = weights = None
    if guide is not None:
        target, weights = guide.prepare(x)
    for t in torch.linspace(1.0, 1.0 / steps, steps).tolist():
        v = toy_velocity(x, torch.tensor([t])[:, None, None])
        if guide is not None:
            v = rtc_guided_velocity(
                x, v, t, target, weights, rtc_guidance_weight(t, 10.0)
            )
        x = x + (-1.0 / steps) * v
    return x


def test_sample_actions_without_guidance_is_unchanged():
    noise = torch.randn(1, H, A, generator=torch.Generator().manual_seed(3))
    policy = FakePolicy()
    out = sample(policy, noise)
    torch.testing.assert_close(out, independent_loop(noise, 10), rtol=0, atol=1e-6)
    assert all(policy.graph_flags)


@pytest.mark.parametrize("delay,rows", [(0, 5), (2, 5), (5, 5), (4, 5), (2, H)])
def test_sample_actions_with_guidance_matches_independent_loop(delay, rows):
    gen = torch.Generator().manual_seed(4)
    noise = torch.randn(1, H, A, generator=gen)
    guide = Pi05RTCGuidance(torch.randn(1, rows, A, generator=gen), delay)
    policy = FakePolicy()
    policy.loop_graph_runner.enabled = True
    out = sample(policy, noise, rtc_guidance=guide)
    torch.testing.assert_close(
        out, independent_loop(noise, 10, guide), rtol=0, atol=1e-6
    )
    assert torch.isfinite(out).all()
    assert policy.graph_flags == [True] * 10


@pytest.mark.parametrize("use_cuda_graph", [True, False])
def test_guidance_with_static_graph_output_matches_independent_loop(use_cuda_graph):
    gen = torch.Generator().manual_seed(8)
    noise = torch.randn(1, H, A, generator=gen)
    guide = Pi05RTCGuidance(torch.randn(1, 5, A, generator=gen), 2)
    policy = StaticBufferPolicy()
    out = sample(policy, noise, rtc_guidance=guide, use_cuda_graph=use_cuda_graph)
    torch.testing.assert_close(
        out, independent_loop(noise, 10, guide), rtol=0, atol=1e-6
    )
    assert policy.graph_flags == [use_cuda_graph] * 10
    # The result must not alias a buffer the next replay overwrites.
    assert out.data_ptr() not in (
        policy.static_x_t.data_ptr(),
        policy.static_output.data_ptr(),
    )


def test_guidance_pulls_overlap_toward_previous_chunk():
    gen = torch.Generator().manual_seed(5)
    noise = torch.randn(1, H, A, generator=gen)
    previous = torch.randn(1, 5, A, generator=gen)
    plain = sample(FakePolicy(), noise)
    guided = sample(FakePolicy(), noise, rtc_guidance=Pi05RTCGuidance(previous, 2))
    gap = lambda out: (out[:, :2] - previous[:, :2]).abs().mean()  # noqa: E731
    assert gap(guided) < 0.5 * gap(plain)
    # Rows past the execution horizon have zero weight; they change only through
    # the denoiser coupling, not through guidance.
    assert not torch.equal(guided[:, :5], plain[:, :5])


def test_sample_actions_runs_under_inference_mode():
    noise = torch.randn(1, H, A, generator=torch.Generator().manual_seed(6))
    guide = Pi05RTCGuidance(torch.zeros(1, 4, A), 2)
    with torch.inference_mode():
        out = sample(FakePolicy(), noise, rtc_guidance=guide)
    assert torch.isfinite(out).all()


def test_unsupported_paths_are_rejected(monkeypatch):
    guide = Pi05RTCGuidance(torch.zeros(2, 4, A), 2)
    with pytest.raises(ValueError, match="one observation"):
        sample(FakePolicy(), torch.zeros(2, H, A), rtc_guidance=guide)
    single = Pi05RTCGuidance(torch.zeros(1, 4, A), 2)
    monkeypatch.setattr(pi05_policy, "get_vla_split_group", lambda: object())
    with pytest.raises(ValueError, match="split"):
        sample(FakePolicy(), torch.zeros(1, H, A), rtc_guidance=single)
    monkeypatch.setattr(pi05_policy, "get_vla_split_group", lambda: None)
    policy = FakePolicy()
    policy.sp = True
    with pytest.raises(ValueError, match="sequence parallelism"):
        sample(policy, torch.zeros(1, H, A), rtc_guidance=single)


def test_noise_and_guidance_inputs_are_not_mutated():
    gen = torch.Generator().manual_seed(7)
    noise = torch.randn(1, H, A, generator=gen)
    guide = Pi05RTCGuidance(torch.randn(1, 5, A, generator=gen), 2)
    noise_before, guide_before = noise.clone(), guide.actions.clone()
    sample(FakePolicy(), noise, rtc_guidance=guide)
    assert torch.equal(noise, noise_before)
    assert torch.equal(guide.actions, guide_before)
