from __future__ import annotations

import sys

import pytest
import torch

from sglang.kernels.ops.gemm.mxfp8_quant_dual import (
    can_use_mxfp8_quant_dual,
    is_supported_arch,
    mxfp8_quant_dual,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_requires_sm100 = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_supported_arch(),
    reason="mxfp8_quant_dual requires SM100 or SM103",
)


@_requires_sm100
@pytest.mark.parametrize("m,k", [(64, 6144), (513, 6144), (4096, 6144)])
def test_mxfp8_quant_dual_bit_exact(m, k):
    from flashinfer import mxfp8_quantize

    g = torch.Generator(device="cuda").manual_seed(4040 + m * 17 + k)
    x = (torch.randn(m, k, device="cuda", generator=g) * 2.5).to(torch.bfloat16)
    assert can_use_mxfp8_quant_dual(x)

    q_lin_ref, sf_lin_ref = mxfp8_quantize(x, False, 32)
    q_swz_ref, sf_swz_ref = mxfp8_quantize(x, True, 32)
    q_got, sf_lin_got, sf_swz_got = mxfp8_quant_dual(x)
    torch.cuda.synchronize()

    assert torch.equal(q_got.view(torch.uint8), q_lin_ref.view(torch.uint8))
    assert torch.equal(q_got.view(torch.uint8), q_swz_ref.view(torch.uint8))
    assert torch.equal(
        sf_lin_got.view(torch.uint8).reshape(-1),
        sf_lin_ref.view(torch.uint8).reshape(-1),
    )
    assert torch.equal(
        sf_swz_got.view(torch.uint8).reshape(-1),
        sf_swz_ref.view(torch.uint8).reshape(-1),
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
