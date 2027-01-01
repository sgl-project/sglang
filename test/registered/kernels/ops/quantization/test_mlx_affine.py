"""Compare the MPS packed operators with explicit Torch affine dequantization."""

import importlib.util
import sys
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.quantization.mlx_affine import (
    affine_int4_embedding,
    affine_int4_linear,
)
from sglang.test.ci.ci_register import register_mps_ci

register_mps_ci(est_time=3, suite="extra-unit-test-mps")

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available() or importlib.util.find_spec("mlx") is None,
    reason="requires Torch MPS and MLX",
)


@pytest.fixture
def weights():
    generator = torch.Generator().manual_seed(428)
    # Eight consecutive inputs per uint32, least significant nibble first.
    words = torch.randint(2**32, (32, 16), generator=generator)
    words[0, 0] = 0xFEDCBA98
    scales = torch.randint(-7, 8, (32, 2), generator=generator).bfloat16() / 32
    biases = torch.randint(-8, 8, (32, 2), generator=generator).bfloat16() / 4
    # This offset is lost if converted to a centered BF16 zero point.
    words[0, 1] = 0
    scales[0, 0], biases[0, 0] = 1, 1 / 512
    codes = ((words[..., None] >> (4 * torch.arange(8))) & 15).reshape(32, 2, 64)
    dense = (codes * scales.float()[..., None] + biases.float()[..., None]).flatten(1)
    return (words.to("mps", torch.uint32), scales.to("mps"), biases.to("mps")), dense


@pytest.mark.parametrize("shape", [(1, 128), (2, 7, 128), (0, 128)])
def test_linear(weights, shape):
    import mlx.core as mx

    packed, dense = weights
    x = torch.randn(shape, generator=torch.Generator().manual_seed(43)).bfloat16()
    reference = F.linear(x.float(), dense).bfloat16()
    with patch.object(mx, "quantized_matmul", wraps=mx.quantized_matmul) as matmul:
        actual = affine_int4_linear(x.to("mps"), *packed)
    matmul.assert_called_once()
    _, weight, scales, biases = matmul.call_args.args
    assert weight.dtype == mx.uint32 and weight[0, 0].item() == 0xFEDCBA98
    assert scales.dtype == biases.dtype == mx.bfloat16
    assert actual.device.type == "mps"
    torch.testing.assert_close(actual.cpu(), reference, atol=0.04, rtol=0.01)


@pytest.mark.parametrize(
    "ids",
    [
        torch.tensor(3),
        torch.tensor([[31, 0], [31, 7]], dtype=torch.int32),
        torch.empty((2, 0), dtype=torch.int64),
    ],
)
def test_embedding(weights, ids):
    import mlx.core as mx

    packed, dense = weights
    with patch.object(mx, "dequantize", wraps=mx.dequantize) as dequantize:
        actual = affine_int4_embedding(ids.to("mps"), *packed)
    dequantize.assert_called_once()
    assert dequantize.call_args.args[0].shape == (ids.numel(), 16)
    assert actual.device.type == "mps"
    torch.testing.assert_close(
        actual.cpu(), F.embedding(ids, dense).bfloat16(), atol=0, rtol=0
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
