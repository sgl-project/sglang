"""mxfp4_quant_rows (the wide tile for contiguous inputs with a width that is a multiple of 512, the row-block kernel
otherwise) is bitwise aiter's dynamic_mxfp4_quant, unshuffled."""

import sys

import pytest
import torch
from aiter.utility.fp4_utils import dynamic_mxfp4_quant

from sglang.kernels.ops.quantization import mxfp4_quant_rows as mqr
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _rows(m, n):
    # Magnitudes spanning the E8M0 range, all-zero blocks, signed zeros and FP4 saturation.
    x = torch.randn(m, n, device="cuda") * torch.logspace(-30, 30, n, device="cuda")
    x[0, :64] = 0
    x[-1, 32:64] = -0.0
    return x.to(torch.bfloat16)


def _assert_bitwise_aiter(x):
    fp4, bs = mqr.mxfp4_quant_rows(x)
    ref_fp4, ref_bs = dynamic_mxfp4_quant(x)
    assert torch.equal(fp4.view(torch.uint8), ref_fp4.view(torch.uint8))
    assert torch.equal(bs.view(torch.uint8), ref_bs.view(torch.uint8))


@pytest.mark.parametrize("n", [512, 1024, 2048, 4096, 8192])
@pytest.mark.parametrize("m", [1, 15, 16, 17, 1712, 4097])
def test_wide_tile_is_bitwise_aiter(m, n):
    torch.manual_seed(m)
    _assert_bitwise_aiter(_rows(m, n))


def test_wide_tile_is_bitwise_aiter_at_16k_rows():
    torch.manual_seed(0)
    _assert_bitwise_aiter(_rows(16384, 4096))


@pytest.mark.parametrize("strided", [True, False])
def test_row_block_kernel_inputs_are_bitwise_aiter(strided):
    # The wide tile assumes row stride N: a column slice, and a width not a multiple of 512, keep the row-block kernel.
    torch.manual_seed(int(strided))
    x = _rows(1712, 4608)
    _assert_bitwise_aiter(x[:, :4096] if strided else x[:, :4128].contiguous())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
