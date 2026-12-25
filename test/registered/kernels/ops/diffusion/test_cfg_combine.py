"""CFG combine ``neg + cfg_scale * (pos - neg)`` fused into one kernel."""

import sys

import pytest
import torch

from sglang.kernels.ops.diffusion import can_use_cfg_combine, cfg_combine
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SCALES = (0.7, 3.0, 4.1, 7.5, 0.123456789, 1.0, -2.5)


def _bits_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    return torch.equal(
        actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16)
    )


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "shape", [(1, 16, 21, 60, 104), (1, 16, 128, 128), (4, 3, 5, 7), (1, 1, 1, 1)]
)
def test_cfg_combine_bitwise_equal(dtype, shape):
    pos = torch.randn(*shape, device="cuda", dtype=dtype)
    neg = torch.randn_like(pos)
    for cfg_scale in _SCALES:
        expected = neg + cfg_scale * (pos - neg)
        actual = cfg_combine(pos, neg, cfg_scale)
        assert _bits_equal(actual, expected), (dtype, shape, cfg_scale)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_cfg_combine_adversarial_values(dtype):
    specials = [0.0, -0.0, 0.5, 1.0, -1.0, 1.5, 2.0, 1e-30, 1e30, -1e30, 1.0000001]
    col = torch.tensor(specials, device="cuda", dtype=dtype)
    pos = col.unsqueeze(0).repeat(64, 1).contiguous()
    neg = torch.randn_like(pos)
    for cfg_scale in _SCALES:
        expected = neg + cfg_scale * (pos - neg)
        actual = cfg_combine(pos, neg, cfg_scale)
        assert _bits_equal(actual, expected), (dtype, cfg_scale)


def test_cfg_combine_out_argument():
    pos = torch.randn(4, 8, 16, 16, device="cuda", dtype=torch.bfloat16)
    neg = torch.randn_like(pos)
    out = torch.empty_like(pos)
    result = cfg_combine(pos, neg, 3.0, out=out)
    assert result.data_ptr() == out.data_ptr()
    assert _bits_equal(result, neg + 3.0 * (pos - neg))


def test_cfg_combine_predicate_rejects():
    pos = torch.randn(4, 8, 16, 16, device="cuda", dtype=torch.bfloat16)
    neg = torch.randn_like(pos)
    assert can_use_cfg_combine(pos, neg, 3.0)
    assert not can_use_cfg_combine(pos.cpu(), neg.cpu(), 3.0)
    assert not can_use_cfg_combine(pos.transpose(2, 3), neg.transpose(2, 3), 3.0)
    assert not can_use_cfg_combine(pos, neg, float("nan"))
    assert not can_use_cfg_combine(pos, neg.float(), 3.0)
    assert not can_use_cfg_combine(pos, neg[:2], 3.0)
    assert not can_use_cfg_combine(pos.requires_grad_(), neg, 3.0)
    with pytest.raises(ValueError):
        cfg_combine(pos.cpu(), neg.cpu(), 3.0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
