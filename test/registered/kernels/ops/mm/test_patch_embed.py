import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.mm.patch_embed import patch_embed
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 3, 32, 32), (2, 3, 48, 64)])
def test_patch_embed_matches_conv2d(dtype, shape):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=dtype)
    weight = torch.randn(16, shape[1], 16, 16, dtype=dtype)
    bias = torch.randn(16, dtype=dtype)

    actual = patch_embed(x, weight, bias)
    expected = F.conv2d(x, weight, bias, stride=16).permute(0, 2, 3, 1)

    assert actual.dtype == dtype
    assert actual.shape == expected.shape
    torch.testing.assert_close(
        actual,
        expected,
        rtol=2e-2 if dtype == torch.bfloat16 else 1e-4,
        atol=5e-1 if dtype == torch.bfloat16 else 2e-4,
    )


def test_patch_embed_accepts_non_contiguous_input():
    x = torch.randn(1, 3, 32, 64).transpose(2, 3)
    weight = torch.randn(8, 3, 16, 16)
    actual = patch_embed(x, weight)
    expected = F.conv2d(x.contiguous(), weight, stride=16).permute(0, 2, 3, 1)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-4)


def test_patch_embed_rejects_unsupported_shapes():
    x = torch.randn(1, 3, 30, 32)
    weight = torch.randn(8, 3, 16, 16)
    with pytest.raises(ValueError, match="spatial size"):
        patch_embed(x, weight)
    with pytest.raises(ValueError, match="weight must be"):
        patch_embed(torch.randn(1, 4, 32, 32), weight)
