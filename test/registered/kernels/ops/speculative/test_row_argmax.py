import sys

import pytest
import torch

from sglang.kernels.ops.speculative.row_argmax import div_argmax
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.mark.parametrize("rows", (1, 32, 256))
@pytest.mark.parametrize("vocab", (32_000, 151_936, 262_144))
def test_div_argmax(rows, vocab):
    rng = torch.Generator(device="cuda").manual_seed(381)
    x = torch.randn((rows, vocab), device="cuda", generator=rng)
    divisor = torch.rand(x.shape, device="cuda", generator=rng) + 0.01
    torch.testing.assert_close(div_argmax(x, divisor), (x / divisor).argmax(-1))


@pytest.mark.parametrize("divisor_min", (None, 0.125))
@pytest.mark.parametrize("ignore_nan", (False, True))
def test_div_argmax_ties_and_nans(divisor_min, ignore_nan):
    x = torch.zeros((4, 32_000), device="cuda")
    divisor = torch.ones_like(x)
    x[0, 4] = x[0, 8192] = 3
    x[1, 8193] = x[1, 16_385] = torch.nan
    x[1, 8192] = 1
    x[2, 204] = 1
    divisor[2, 204] = 0.01
    x[2, 8195] = 9
    divisor[2, 16_384] = torch.nan
    x[3].fill_(torch.nan)

    d = divisor if divisor_min is None else divisor.clamp_min(divisor_min)
    ratios = x / d
    if ignore_nan:
        ratios = ratios.masked_fill(ratios.isnan(), -torch.inf)
    torch.testing.assert_close(
        div_argmax(x, divisor, divisor_min=divisor_min, ignore_nan=ignore_nan),
        ratios.argmax(-1),
    )


def test_div_argmax_large_contiguous_fp32():
    rows, vocab = 8196, 262_144
    # Two full FP32 inputs, plus headroom. Chunk only the Torch reference.
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 2 * rows * vocab * 4 + (2 << 30):
        pytest.skip("insufficient device memory for two large FP32 inputs")

    rng = torch.Generator(device="cuda").manual_seed(512)
    x = torch.randn((rows, vocab), device="cuda", generator=rng)
    divisor = torch.empty_like(x).uniform_(0.01, 1.0, generator=rng)
    expected = torch.cat(
        [(a / b).argmax(-1) for a, b in zip(x.split(128), divisor.split(128))]
    )
    assert x.is_contiguous() and divisor.is_contiguous()
    torch.testing.assert_close(div_argmax(x, divisor), expected)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
