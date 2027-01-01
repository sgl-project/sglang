# SPDX-License-Identifier: Apache-2.0
import sys

import pytest
import torch

from sglang.kernels.ops.diffusion.activation.magi2_swiglu7_jit import try_magi2_swiglu7
from sglang.kernels.ops.diffusion.common.magi2_cuda import REFINER_CUDA_CAPS
from sglang.kernels.ops.diffusion.norm.magi2_residual_rmsnorm_jit import (
    try_magi2_residual_rmsnorm,
)
from sglang.kernels.ops.diffusion.rope.magi2_qk_norm_rope_jit import (
    try_magi2_qk_norm_rope,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
    Magi2ModalityRMSNorm,
    apply_partial_rope,
    swiglu7_interleaved,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    torch.version.cuda is None
    or torch.version.hip is not None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in REFINER_CUDA_CAPS,
    reason="MAGI-2 BF16 refiner fusions require Hopper or Blackwell (SM90+)",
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


@torch.inference_mode()
@pytest.mark.parametrize("rows,modalities", [(17, 1), (257, 3)])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_magi2_qk_norm_rope(rows, modalities, weight_dtype):
    torch.manual_seed(42)
    qkv = torch.randn(rows, 6144, device="cuda", dtype=torch.bfloat16)
    qkv[::3, ::4] *= 256
    qkv[::5, ::3] *= 0.00390625
    qkv[0].zero_()
    angles = torch.randn(rows, 48, device=qkv.device)
    sin, cos = angles.sin(), angles.cos()
    rope = torch.cat((sin, cos), dim=-1)
    q_norm, ids = _make_norm(128, rows, modalities, weight_dtype)
    k_norm, _ = _make_norm(128, rows, modalities, weight_dtype, eps=1e-5)
    result = try_magi2_qk_norm_rope(
        qkv, rope, q_norm.weight, k_norm.weight, ids, q_norm.eps, k_norm.eps
    )
    assert result is not None
    q, k, _ = qkv.split((4096, 1024, 1024), dim=-1)
    _assert_equal_bits(
        result[0], apply_partial_rope(q_norm(q.view(rows, 32, 128), ids), cos, sin)
    )
    _assert_equal_bits(
        result[1], apply_partial_rope(k_norm(k.view(rows, 8, 128), ids), cos, sin)
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
