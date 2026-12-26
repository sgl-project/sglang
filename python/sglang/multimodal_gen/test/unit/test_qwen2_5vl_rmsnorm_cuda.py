# SPDX-License-Identifier: Apache-2.0
"""Bit-exactness of the fused Qwen2.5-VL encoder RMSNorm fast path."""

import pytest
import torch

import sglang.multimodal_gen.runtime.models.encoders.qwen2_5vl as qwen2_5vl
from sglang.kernels.ops.diffusion import BitExactFusionGate
from sglang.multimodal_gen.runtime.models.encoders.qwen2_5vl import _EncoderRMSNorm
from sglang.srt.layers.layernorm import RMSNorm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture(autouse=True)
def gate(monkeypatch):
    fresh = BitExactFusionGate("test Qwen2.5-VL encoder RMSNorm", per_signature=True)
    monkeypatch.setattr(qwen2_5vl, "_ENCODER_RMSNORM_FUSION", fresh)
    return fresh


@pytest.mark.parametrize("dim", [3584, 2048])
@pytest.mark.parametrize(
    ("batch", "seq", "eps"),
    [(1, 64, 1e-6), (2, 33, 1e-6), (1, 8, 1e-6), (2, 16, 1e-5)],
)
def test_encoder_rmsnorm_matches_native_bitwise(gate, dim, batch, seq, eps):
    torch.manual_seed(0)
    x = torch.randn(batch, seq, dim, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0

    reference = RMSNorm(dim, eps=eps, cast_x_before_out_mul=True, force_native=True)
    reference = reference.cuda()
    reference.weight.data = weight.clone()
    fused = _EncoderRMSNorm(
        dim, eps=eps, cast_x_before_out_mul=True, force_native=True
    ).cuda()
    fused.weight.data = weight.clone()

    expected = reference.forward_native(x)
    actual = fused(x)

    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    sig = (
        x.device.index,
        x.dtype,
        x.shape[-1],
        x.numel() // x.shape[-1] >= 16,
        x.numel() >= 2**29,
        fused.variance_epsilon,
    )
    assert gate.is_verified(sig)
    assert not gate.disabled


def test_encoder_rmsnorm_keeps_eager_path_for_non_bf16(gate):
    torch.manual_seed(0)
    x = torch.randn(1, 16, 3584, device="cuda", dtype=torch.float32)
    norm = _EncoderRMSNorm(
        3584, eps=1e-6, cast_x_before_out_mul=True, force_native=True
    ).cuda()
    norm.weight.data = torch.randn(3584, device="cuda", dtype=torch.float32) * 0.1 + 1.0

    expected = RMSNorm.forward_native(norm, x)
    assert torch.equal(norm(x).view(torch.int32), expected.view(torch.int32))
    assert not gate.verified
