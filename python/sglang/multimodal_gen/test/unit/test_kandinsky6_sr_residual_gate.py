# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from sglang.kernels.ops.diffusion import BitExactFusionGate, residual_gate_fp32
from sglang.multimodal_gen.runtime.models.dits import kandinsky6_sr

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires NVIDIA CUDA",
)


def _make_inputs(
    tokens=128, hidden=256, update_dtype=torch.bfloat16, gate_dtype=torch.bfloat16
):
    torch.manual_seed(0)
    residual = torch.randn(1, tokens, hidden, device="cuda", dtype=torch.float32)
    update = torch.randn(1, tokens, hidden, device="cuda", dtype=update_dtype)
    modulation = torch.randn(1, 1, 6 * hidden, device="cuda", dtype=gate_dtype)
    attn_params = torch.chunk(modulation, 2, dim=-1)[0]
    gate = torch.chunk(attn_params, 3, dim=-1)[2]
    return residual, update, gate


@pytest.mark.parametrize("update_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("gate_dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_residual_gate_fp32_fp32_residual_with_half_update(update_dtype, gate_dtype):
    residual, update, gate = _make_inputs(
        update_dtype=update_dtype, gate_dtype=gate_dtype
    )
    expected = residual + gate.float() * update.float()
    actual = residual_gate_fp32(residual, update, gate)
    assert actual.dtype == torch.float32
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))

    # half-precision residuals still require a matching update dtype and fall
    # back to the eager formula otherwise
    half = residual.to(update_dtype)
    mixed = residual_gate_fp32(half, residual, gate)
    expected_mixed = (half.float() + gate.float() * residual.float()).to(update_dtype)
    assert torch.equal(mixed.view(torch.int16), expected_mixed.view(torch.int16))


@torch.inference_mode()
def test_kandinsky6_sr_residual_gate_verifies_and_matches_eager(monkeypatch):
    gate_obj = BitExactFusionGate("test SR residual gate", per_signature=True)
    monkeypatch.setattr(kandinsky6_sr, "_SR_RESIDUAL_GATE", gate_obj)
    residual, update, gate = _make_inputs()
    expected = residual + gate.float() * update.float()
    actual = kandinsky6_sr._residual_gate(residual, update, gate)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert gate_obj.verified_sigs and not gate_obj.disabled

    # a second call with the same signature skips verification
    again = kandinsky6_sr._residual_gate(residual, update, gate)
    assert torch.equal(again.view(torch.int32), expected.view(torch.int32))
