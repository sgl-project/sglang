import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.mark.parametrize("clamp", [10.0, 7.5, 3.0])
@pytest.mark.parametrize("rows", [1, 7, 64, 3000])
def test_clamped_relu2_matches_eager_bit_for_bit(rows, clamp):
    from sglang.kernels.ops.activation.clamped_relu2 import (
        clamped_relu2,
        clamped_relu2_reference,
    )

    torch.manual_seed(0)
    x = (torch.randn(rows, 4096, device="cuda") * 20).bfloat16()
    assert torch.equal(clamped_relu2(x, clamp), clamped_relu2_reference(x, clamp))


def test_clamped_relu2_falls_back_off_the_fast_path():
    from sglang.kernels.ops.activation.clamped_relu2 import (
        clamped_relu2,
        clamped_relu2_reference,
    )

    torch.manual_seed(0)
    base = torch.randn(33, 200, device="cuda") * 20
    for x in (base.bfloat16()[:, 8:136], base.half(), base):
        assert torch.equal(clamped_relu2(x, 10.0), clamped_relu2_reference(x, 10.0))


def test_clamped_relu2_empty_input():
    from sglang.kernels.ops.activation.clamped_relu2 import clamped_relu2

    x = torch.empty(0, 128, device="cuda", dtype=torch.bfloat16)
    assert clamped_relu2(x, 10.0).shape == x.shape


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
