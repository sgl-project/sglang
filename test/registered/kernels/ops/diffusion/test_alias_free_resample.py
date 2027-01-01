# SPDX-License-Identifier: Apache-2.0
"""Fused replicate-pad depthwise resampling for the alias-free activations.

``UpSample1d``/``LowPassFilter1d`` run a Kaiser-sinc depthwise filter over a
replicate-padded signal. CUDA cuDNN evaluates both as one ascending-tap FP32
FMA chain; the fused Triton kernels replay that order and fold the replicate
padding into the tap loop, so the pad pass and the separate ``mul_``/crop
passes disappear. Every forward verifies the first call per signature against
the eager chain and falls back to it on a mismatch.
"""

import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    can_use_alias_free_depthwise_resample,
    conv1d_depthwise_replicate_pad_fma,
    conv_transpose1d_depthwise_replicate_pad_fma,
)
from sglang.multimodal_gen.runtime.models.vaes import alias_free
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.skipif(
        torch.version.hip is not None,
        reason="kernel replays the CUDA cuDNN FP32 FMA order",
    ),
]


def _bits_equal(actual, expected):
    return actual.shape == expected.shape and torch.equal(
        actual.contiguous().view(torch.int32),
        expected.contiguous().view(torch.int32),
    )


def _eager_lowpass(x, weight, stride, pad_left, pad_right):
    channels = x.shape[1]
    padded = F.pad(x, (pad_left, pad_right), mode="replicate")
    return F.conv1d(
        padded,
        weight.expand(channels, -1, -1),
        stride=stride,
        groups=channels,
    )


def _eager_upsample(x, weight, ratio, pad_in, pad_left, pad_right):
    channels = x.shape[1]
    y = F.pad(x, (pad_in, pad_in), mode="replicate")
    y = F.conv_transpose1d(
        y,
        weight.expand(channels, -1, -1),
        stride=ratio,
        groups=channels,
    )
    y.mul_(ratio)
    return y[..., pad_left : y.shape[-1] - pad_right]


def _placement(weight_kind, channels, cutoff, half_width):
    weight = alias_free.kaiser_sinc_filter1d(cutoff, half_width, 12).cuda()
    if weight_kind == "per_channel":
        weight = weight.expand(channels, -1, -1).contiguous()
    return weight


def _fresh_gates(monkeypatch):
    monkeypatch.setattr(alias_free, "_UPSAMPLE_GATE", _new_gate("test up"))
    monkeypatch.setattr(alias_free, "_LOWPASS_GATE", _new_gate("test lowpass"))


def _new_gate(name):
    from sglang.kernels.ops.diffusion import BitExactFusionGate

    return BitExactFusionGate(name, per_signature=True)


@pytest.mark.parametrize("shape", [(1, 8, 17), (1, 64, 1000), (2, 16, 4096)])
@pytest.mark.parametrize("weight_kind", ["shared", "per_channel"])
def test_lowpass_kernel_replays_eager_conv_bits(shape, weight_kind):
    torch.manual_seed(0)
    x = torch.randn(shape, device="cuda", dtype=torch.float32)
    weight = _placement(weight_kind, shape[1], 0.25, 0.3)
    with torch.no_grad():
        assert can_use_alias_free_depthwise_resample(x, weight)
        actual = conv1d_depthwise_replicate_pad_fma(
            x, weight, stride=2, pad_left=5, pad_right=6
        )
    expected = _eager_lowpass(x, weight, 2, 5, 6)
    assert _bits_equal(actual, expected)


@pytest.mark.parametrize("shape", [(1, 8, 7), (1, 64, 1000), (2, 16, 2049)])
@pytest.mark.parametrize("weight_kind", ["shared", "per_channel"])
def test_upsample_kernel_replays_eager_conv_transpose_bits(shape, weight_kind):
    torch.manual_seed(1)
    x = torch.randn(shape, device="cuda", dtype=torch.float32)
    weight = _placement(weight_kind, shape[1], 0.25, 0.3)
    with torch.no_grad():
        assert can_use_alias_free_depthwise_resample(x, weight)
        actual = conv_transpose1d_depthwise_replicate_pad_fma(
            x, weight, ratio=2, pad_in=5, pad_left=15, pad_right=15
        )
    expected = _eager_upsample(x, weight, 2, 5, 15, 15)
    assert _bits_equal(actual, expected)


def test_activation1d_verifies_each_signature_and_stays_bit_exact(monkeypatch):
    _fresh_gates(monkeypatch)
    torch.manual_seed(2)
    activation = alias_free.Activation1d(nn.Identity(), 2, 2).cuda()
    up_weight = activation.upsample.filter
    down_weight = activation.downsample.lowpass.filter
    shapes = [(1, 32, 512), (1, 16, 5000)]
    with torch.no_grad():
        for shape in shapes:
            x = torch.randn(shape, device="cuda", dtype=torch.float32)
            actual = activation(x)
            expected = _eager_lowpass(
                _eager_upsample(x, up_weight, 2, 5, 15, 15),
                down_weight,
                2,
                5,
                6,
            )
            assert _bits_equal(actual, expected)
            assert _bits_equal(activation(x), expected)
    assert not alias_free._UPSAMPLE_GATE.disabled
    assert not alias_free._LOWPASS_GATE.disabled
    assert len(alias_free._UPSAMPLE_GATE.verified_sigs) == len(shapes)
    assert len(alias_free._LOWPASS_GATE.verified_sigs) == len(shapes)


def test_mismatch_falls_back_to_eager_and_disables_the_gate(monkeypatch):
    from sglang.kernels.ops import diffusion

    _fresh_gates(monkeypatch)
    real = conv_transpose1d_depthwise_replicate_pad_fma

    def wrong_bits(*args, **kwargs):
        return real(*args, **kwargs).add(1.0)

    monkeypatch.setattr(
        diffusion, "conv_transpose1d_depthwise_replicate_pad_fma", wrong_bits
    )
    torch.manual_seed(3)
    upsample = alias_free.UpSample1d(2, 12).cuda()
    x = torch.randn(1, 16, 128, device="cuda", dtype=torch.float32)
    with torch.no_grad():
        actual = upsample(x)
    expected = _eager_upsample(x, upsample.filter, 2, 5, 15, 15)
    assert _bits_equal(actual, expected)
    assert alias_free._UPSAMPLE_GATE.disabled
    assert not alias_free._UPSAMPLE_GATE.verified_sigs

    monkeypatch.setattr(diffusion, "conv_transpose1d_depthwise_replicate_pad_fma", real)
    with torch.no_grad():
        assert _bits_equal(upsample(x), expected)
    assert alias_free._UPSAMPLE_GATE.disabled


def test_guard_rejects_inputs_outside_the_cuda_fp32_no_grad_path():
    x = torch.randn(1, 4, 64, device="cuda", dtype=torch.float32)
    weight = torch.randn(1, 1, 12, device="cuda", dtype=torch.float32)
    with torch.no_grad():
        assert can_use_alias_free_depthwise_resample(x, weight)
        assert not can_use_alias_free_depthwise_resample(x.cpu(), weight.cpu())
        assert not can_use_alias_free_depthwise_resample(x.double(), weight.double())
        assert not can_use_alias_free_depthwise_resample(
            x.bfloat16(), weight.bfloat16()
        )
        assert not can_use_alias_free_depthwise_resample(x[:, :, ::2], weight)
        assert not can_use_alias_free_depthwise_resample(x.reshape(1, 4, 64, 1), weight)
        assert not can_use_alias_free_depthwise_resample(x[:, :, :0], weight)
        assert not can_use_alias_free_depthwise_resample(x, weight[:, :0])
        assert not can_use_alias_free_depthwise_resample(x, weight.repeat(1, 2, 1))
        assert not can_use_alias_free_depthwise_resample(
            x, torch.randn(3, 1, 12, device="cuda")
        )
        assert can_use_alias_free_depthwise_resample(
            x, torch.randn(4, 1, 12, device="cuda")
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            assert not can_use_alias_free_depthwise_resample(x, weight)
    # Grad tracking is enabled here, so the guard must keep the eager chain.
    assert torch.is_grad_enabled()
    assert not can_use_alias_free_depthwise_resample(x, weight)


def test_kernel_validation_rejects_non_fp32_and_bad_geometry():
    x = torch.randn(1, 4, 64, device="cuda", dtype=torch.float32)
    weight = torch.randn(1, 1, 12, device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError):
        conv1d_depthwise_replicate_pad_fma(
            x.double(), weight, stride=2, pad_left=5, pad_right=6
        )
    with pytest.raises(ValueError):
        conv1d_depthwise_replicate_pad_fma(x, weight, stride=0, pad_left=5, pad_right=6)
    with pytest.raises(ValueError):
        conv_transpose1d_depthwise_replicate_pad_fma(
            x, weight.permute(2, 1, 0), ratio=2, pad_in=5, pad_left=15, pad_right=15
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
