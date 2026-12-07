# SPDX-License-Identifier: Apache-2.0
import sys

import pytest
import torch

from sglang.kernels.ops.diffusion.activation.magi2_swiglu7_jit import try_magi2_swiglu7
from sglang.kernels.ops.diffusion.norm.magi2_residual_rmsnorm_jit import (
    try_magi2_residual_rmsnorm,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
    Magi2ModalityRMSNorm,
    swiglu7_interleaved,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    torch.version.cuda is None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (9, 0),
    reason="MAGI-2 BF16 refiner fusions require Hopper",
)


def _assert_equal_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == torch.bfloat16
    torch.testing.assert_close(
        actual.contiguous().view(torch.int16),
        expected.contiguous().view(torch.int16),
        atol=0,
        rtol=0,
    )


@torch.inference_mode()
@pytest.mark.parametrize("rows,width", [(0, 14), (3, 34), (4097, 21840)])
def test_magi2_swiglu7(rows, width):
    torch.manual_seed(42)
    x = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
    if rows:
        x[0, :12] = torch.tensor(
            [-7.03125, -7, -7, 7.03125, -0.0, 0, 0, -0.0, 7, 7, 7.03125, -7.03125],
            device=x.device,
            dtype=x.dtype,
        )
    out = try_magi2_swiglu7(x)
    assert out is not None
    _assert_equal_bits(out, swiglu7_interleaved(x))
    assert try_magi2_swiglu7(x[:, ::2]) is None


def _make_norm(width, rows, modalities, weight_dtype, eps=1e-6):
    norm = Magi2ModalityRMSNorm(width, num_modality=modalities, eps=eps).to(
        device="cuda", dtype=weight_dtype
    )
    norm.weight.uniform_(-2, 2)
    ids = torch.arange(rows, device="cuda") % modalities if modalities > 1 else None
    return norm, ids


@torch.inference_mode()
@pytest.mark.parametrize("rows,modalities", [(17, 1), (257, 3)])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_magi2_residual_rmsnorm(rows, modalities, weight_dtype):
    torch.manual_seed(42)
    x = torch.randn(rows, 4096, device="cuda", dtype=torch.bfloat16)
    delta = torch.randn_like(x)
    x[::3, ::4] *= 256
    delta[::5, ::2] *= 0.00390625
    delta[0].copy_(-x[0])
    norm, ids = _make_norm(4096, rows, modalities, weight_dtype)
    result = try_magi2_residual_rmsnorm(x, delta, norm.weight, ids, norm.eps)
    assert result is not None
    residual, normalized = result
    reference = x + delta
    _assert_equal_bits(residual, reference)
    _assert_equal_bits(normalized, norm(reference, ids))
    assert (
        try_magi2_residual_rmsnorm(x[:, ::2], delta, norm.weight, ids, norm.eps) is None
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
