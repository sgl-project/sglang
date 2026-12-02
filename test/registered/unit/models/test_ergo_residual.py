import sys

import pytest
import torch

from sglang.srt.models.ergo import ErgoResidual
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def test_refresh_coefficients_preserves_buffer_addresses():
    module = ErgoResidual(hidden_size=8)
    branch_ptr = module.branch_coefficient.data_ptr()
    residual_ptr = module.residual_coefficient.data_ptr()

    for fill_value in (-2.0, 0.0, 0.75, 4.0, 25.0):
        module.scale.data.fill_(fill_value)
        module.refresh_coefficients()

        assert module.branch_coefficient.data_ptr() == branch_ptr
        assert module.residual_coefficient.data_ptr() == residual_ptr
        assert module._buffers["branch_coefficient"] is module.branch_coefficient
        assert module._buffers["residual_coefficient"] is module.residual_coefficient


def test_refresh_coefficients_numerical_correctness():
    scales = torch.tensor(
        [-10.0, -1.0, 0.0, 0.5, 1.0, 5.0, 20.0, 50.0], dtype=torch.float32
    )
    module = ErgoResidual(hidden_size=scales.numel())
    module.scale.data.copy_(scales)
    module.refresh_coefficients()

    scales_f64 = scales.to(torch.float64)
    expected_branch = torch.sigmoid(scales_f64).to(torch.float32)
    # 1 - sigmoid(x)^2 = sigmoid(-x) * (1 + sigmoid(x)) avoids large-x cancellation.
    expected_residual = torch.sqrt(
        torch.sigmoid(-scales_f64) * (1.0 + torch.sigmoid(scales_f64))
    ).to(torch.float32)

    assert torch.isfinite(module.branch_coefficient).all()
    assert torch.isfinite(module.residual_coefficient).all()
    torch.testing.assert_close(module.branch_coefficient, expected_branch)
    torch.testing.assert_close(module.residual_coefficient, expected_residual)
    torch.testing.assert_close(
        module.branch_coefficient.square() + module.residual_coefficient.square(),
        torch.ones_like(scales),
    )

    branch = torch.linspace(-1.0, 1.0, steps=scales.numel(), dtype=torch.float32)
    residual = torch.linspace(2.0, -2.0, steps=scales.numel(), dtype=torch.float32)
    torch.testing.assert_close(
        module(branch, residual),
        expected_branch * branch + expected_residual * residual,
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
