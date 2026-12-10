# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from torch.nn import functional as F


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA"
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_kandinsky_channel_norm_rounds_like_native(dtype):
    from sglang.kernels.ops.diffusion.norm.channel_rmsnorm_preserve_reduction import (
        channel_rmsnorm_preserve_reduction,
    )

    x = torch.arange(2 * 32 * 4 * 8, device="cuda").reshape(2, 32, 1, 4, 8)
    x = ((x % 19 - 9).to(dtype) / 3).contiguous()
    x[:, :, :, 0, 0] = -0.0
    x[:, 0, :, 1, 0] = float("nan")
    x[:, 0, :, 2, 0] = float("inf")
    x[:, 1, :, 3, 0] = -float("inf")
    gamma = (torch.arange(32, device="cuda") % 7 - 3).to(dtype).view(32, 1, 1, 1)
    scale = 32**0.5
    ref = F.normalize(x.float(), dim=1).to(dtype) * scale * gamma + 0.0
    actual = channel_rmsnorm_preserve_reduction(x, gamma, scale, propagate_nan=True)
    assert torch.equal(actual.isnan(), ref.isnan())
    non_nan = ~ref.isnan()
    assert torch.equal(
        actual[non_nan].view(torch.int16), ref[non_nan].view(torch.int16)
    )

    # Existing callers omit the keyword. The same finite values and signed zero
    # must continue to match across both modes.
    x.nan_to_num_(0.0, posinf=1.0, neginf=-1.0)
    legacy = channel_rmsnorm_preserve_reduction(x, gamma, scale)
    strict = channel_rmsnorm_preserve_reduction(x, gamma, scale, propagate_nan=True)
    assert torch.equal(legacy.view(torch.int16), strict.view(torch.int16))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA"
)
@pytest.mark.parametrize("case", ["grad", "strided", "learned_bias"])
def test_kandinsky_keeps_reference_for_unsupported_norms(case, monkeypatch):
    from sglang.kernels.ops.diffusion.norm import (
        channel_rmsnorm_preserve_reduction as ops,
    )
    from sglang.multimodal_gen.runtime.models.vaes.kandinsky6_sr_vae import _K6RMSNorm

    layer = _K6RMSNorm(16, images=False, bias=case == "learned_bias").to(
        device="cuda", dtype=torch.bfloat16
    )
    data = torch.randn((1, 16, 1, 4, 8), device="cuda", dtype=torch.bfloat16)
    if case == "strided":
        data = data.transpose(-1, -2)
    calls = []

    def unexpected(*args, **kwargs):
        calls.append(True)
        raise AssertionError("fallback case launched the fused channel norm")

    monkeypatch.setattr(ops, "channel_rmsnorm_preserve_reduction", unexpected)
    with torch.set_grad_enabled(case == "grad"):
        actual = layer(data)
        expected = (
            F.normalize(data.float(), dim=1).to(data.dtype) * layer.scale * layer.gamma
            + layer.bias
        )
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert not calls
