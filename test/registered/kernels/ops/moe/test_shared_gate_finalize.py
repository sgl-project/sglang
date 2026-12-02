"""Shared-expert sigmoid/gate/add preserves eager BF16 rounding."""

from unittest.mock import patch

import pytest
import torch

from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cuda_ci,
    register_ppu_ci,
)

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-large")
# backend-specific: PPU Triton BF16 sigmoid/product rounding in MegaMoE finalization.
register_ppu_ci(est_time=5, suite="extra-test-1-gpu-ppu")
register_amd_ci(est_time=5, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@cuda
@pytest.mark.parametrize("rows", [0, 1, 2, 8, 21, 32, 64])
def test_shared_gate_finalize_bf16_rounding(rows):
    from sglang.kernels.ops.moe.shared_gate_finalize import sigmoid_gate_mul_add_bf16

    main, shared = [
        torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16) for _ in range(2)
    ]
    gate = torch.randn(rows, 1, device="cuda", dtype=torch.bfloat16)
    ref = main + torch.sigmoid(gate) * shared
    actual = sigmoid_gate_mul_add_bf16(main.clone(), shared, gate)
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)


@cuda
def test_every_finite_bf16_gate_preserves_eager_rounding():
    """Random gates miss sigmoid rounding midpoints and underflow boundaries."""
    from sglang.kernels.ops.moe.shared_gate_finalize import sigmoid_gate_mul_add_bf16

    bits = torch.arange(-(1 << 15), 1 << 15, device="cuda", dtype=torch.int32)
    gates = bits.to(torch.int16).view(torch.bfloat16)
    gate = gates[torch.isfinite(gates)].reshape(-1, 1).contiguous()
    main = torch.tensor(
        [0.0, -1.0, 1.0, 12.0], device="cuda", dtype=torch.bfloat16
    ).repeat(gate.shape[0], 1)
    shared = torch.tensor(
        [1.0, 1.0, -0.03125, -17.0], device="cuda", dtype=torch.bfloat16
    ).repeat(gate.shape[0], 1)
    expected = main + torch.sigmoid(gate) * shared
    actual = sigmoid_gate_mul_add_bf16(main, shared, gate)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@cuda
@pytest.mark.parametrize("overlap", ["gate", "shared_left", "shared_right"])
def test_overlapping_output_uses_eager_snapshot_semantics(overlap):
    """Contiguity does not prevent cross-program read/write alias races."""
    from sglang.kernels.ops.moe import shared_gate_finalize as op

    storage = torch.arange(2049, device="cuda", dtype=torch.float32).to(torch.bfloat16)
    main = storage[:2048].view(1, -1)
    shared = torch.full_like(main, 0.25)
    gate = torch.full((1, 1), -0.5, device="cuda", dtype=torch.bfloat16)
    if overlap == "gate":
        gate = main[:, :1]
    elif overlap == "shared_left":
        shared = storage[1:].view(1, -1)
    else:
        main, shared = storage[1:].view(1, -1), main
    expected = main.clone() + torch.sigmoid(gate.clone()) * shared.clone()
    with patch.object(op, "_sigmoid_gate_mul_add_bf16_kernel") as kernel:
        kernel.__getitem__.side_effect = AssertionError("unsafe alias kernel launch")
        actual = op.sigmoid_gate_mul_add_bf16(main, shared, gate)
    assert actual is main
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
