import sys

import pytest
import torch

from sglang.srt.hardware_backend.musa.kernels.topk import topk_sigmoid, topk_softmax
from sglang.srt.utils import get_device
from sglang.test.ci.ci_register import register_musa_ci

register_musa_ci(est_time=30, suite="nightly-test-1-gpu-musa", nightly=True)


@pytest.mark.parametrize("route", [topk_softmax, topk_sigmoid])
@pytest.mark.parametrize("with_bias", [False, True])
def test_strided_routing(route, with_bias):
    """Strided inputs must route like their dense copies and leave output padding intact."""
    device = get_device()
    tokens, experts, k = 8, 64, 4
    rng = torch.Generator().manual_seed(0)
    logits = torch.randn(tokens, 2 * experts + 1, generator=rng).to(device)[:, 1::2]
    bias = (
        torch.randn(2 * experts, generator=rng).to(device)[::2] if with_bias else None
    )

    expected_weights = torch.empty((tokens, k), device=device, dtype=torch.float32)
    expected_ids = torch.empty((tokens, k), device=device, dtype=torch.int32)
    route(
        expected_weights,
        expected_ids,
        logits.contiguous(),
        correction_bias=bias.contiguous() if with_bias else None,
    )

    weights = torch.full((tokens, 2 * k), -1.0, device=device)
    ids = torch.full((k, tokens + 1), -1, dtype=torch.int32, device=device)
    route(weights[:, 1::2], ids[:, 1:].T, logits, correction_bias=bias)

    torch.testing.assert_close(weights[:, 1::2], expected_weights)
    torch.testing.assert_close(ids[:, 1:].T, expected_ids)
    assert (weights[:, ::2] == -1).all()
    assert (ids[:, 0] == -1).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
