"""Inkling decode dense GEMV: bf16 accuracy, row count, and gfx115 dispatch."""

import pytest
import torch

from sglang.kernels.ops.gemm import inkling_gemv_gfx1151 as gemv
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci

# backend-specific: this split-K schedule is tuned and measured on gfx1151
register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_hip(),
    reason="Requires a ROCm GPU",
)


@pytest.mark.parametrize("m", [1, 2, 3])
@pytest.mark.parametrize("n,k", [(8600, 2304), (2304, 3072)])
def test_gemv_matches_torch_and_repeats(n, k, m):
    torch.manual_seed(n + k + m)
    weight = (torch.randn(n, k, device="cuda") * 0.02).bfloat16()
    x = (torch.randn(m, k, device="cuda") * 0.02).bfloat16()
    out = gemv.gemv(x, weight)
    ref = torch.nn.functional.linear(x, weight)
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-4, rtol=0.01)
    assert torch.equal(out, gemv.gemv(x, weight))


def test_applies_shape_dtype_and_disable(monkeypatch):
    x = torch.randn(1, 2304, device="cuda", dtype=torch.bfloat16)
    weight = torch.empty(8600, 2304, device="cuda", dtype=torch.bfloat16)
    monkeypatch.setattr(gemv, "use_gfx115_kernels", lambda: True)
    assert gemv.applies(x, weight)
    assert gemv.applies(x.repeat(3, 1), weight)
    assert not gemv.applies(x.repeat(4, 1), weight)
    assert not gemv.applies(x.float(), weight)
    assert not gemv.applies(x, weight.float())
    assert not gemv.applies(x, weight[:-1])
    monkeypatch.setattr(gemv, "use_gfx115_kernels", lambda: False)
    assert not gemv.applies(x, weight)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
