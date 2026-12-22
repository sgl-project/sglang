import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.mark.parametrize("rows", [1, 7, 33, 3000])
def test_clamp_max_bound_matches_eager_on_strided_rows(rows):
    from sglang.kernels.ops.elementwise.clamp_max_bound import (
        clamp_max_bound,
        clamp_max_bound_reference,
    )

    torch.manual_seed(0)
    proj = (torch.randn(rows, 200, device="cuda") * 4).bfloat16()
    a = proj[:, 8:136]
    bound = torch.randn(128, device="cuda") * 2
    assert torch.equal(clamp_max_bound(a, bound), clamp_max_bound_reference(a, bound))


def test_clamp_max_bound_falls_back_off_the_fast_path():
    from sglang.kernels.ops.elementwise.clamp_max_bound import (
        clamp_max_bound,
        clamp_max_bound_reference,
    )

    torch.manual_seed(0)
    bound = torch.randn(64, device="cuda")
    for a in (
        torch.randn(5, 64, device="cuda").half(),
        torch.randn(64, 5, device="cuda").bfloat16().t(),
    ):
        assert torch.equal(
            clamp_max_bound(a, bound), clamp_max_bound_reference(a, bound)
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
