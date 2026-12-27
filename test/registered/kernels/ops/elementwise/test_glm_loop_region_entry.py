"""Bit-exact unit tests for fused GLM LoopLM region-entry kernel."""

import sys

import pytest
import torch
from torch import nn

from sglang.kernels.ops.elementwise.glm_loop_region_entry import (
    can_use_glm_loop_region_entry,
    glm_loop_region_entry,
)
from sglang.srt.models.glm_loop import blend_cycle_output, damp_beta
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    torch.version.cuda is None
    or getattr(torch.version, "hip", None) is not None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 9,
    reason="glm_loop_region_entry requires CUDA SM90+",
)


@pytest.mark.parametrize("has_residual", [False, True])
@pytest.mark.parametrize(
    "do_blend,do_gate",
    [
        (False, True),  # cycle 0 entry
        (True, True),  # cycle 1.. entry
        (True, False),  # coda entry
    ],
)
@pytest.mark.parametrize("rows", [1, 4, 16, 32])
def test_glm_loop_region_entry_bit_exact(has_residual, do_blend, do_gate, rows):
    hidden_size = 6144
    gen = torch.Generator(device="cuda").manual_seed(
        rows * 31 + int(has_residual) * 7 + int(do_blend) * 3 + int(do_gate)
    )
    hidden = torch.randn(
        (rows, hidden_size), generator=gen, device="cuda", dtype=torch.bfloat16
    )
    residual = (
        torch.randn(
            (rows, hidden_size), generator=gen, device="cuda", dtype=torch.bfloat16
        )
        if has_residual
        else None
    )
    cycle_input = (
        torch.randn(
            (rows, hidden_size), generator=gen, device="cuda", dtype=torch.bfloat16
        )
        if do_blend
        else None
    )
    beta_in = (
        torch.rand((rows, 1), generator=gen, device="cuda", dtype=torch.bfloat16)
        if do_blend
        else None
    )
    gate = None
    gate_w = None
    gate_b = None
    if do_gate:
        gate = nn.Linear(hidden_size, 1, bias=True, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            gate.weight.normal_(0, 0.1, generator=gen)
            gate.bias.normal_(0, 0.2, generator=gen)
        gate_w = gate.weight
        gate_b = gate.bias

    assert can_use_glm_loop_region_entry(
        hidden, residual, cycle_input, beta_in, gate_w, gate_b
    )
    next_hidden, cycle_input_out, beta_out = glm_loop_region_entry(
        hidden,
        residual=residual,
        cycle_input=cycle_input,
        beta_in=beta_in,
        gate_w=gate_w,
        gate_b=gate_b,
    )

    ref = hidden + residual if residual is not None else hidden
    if do_blend:
        ref = blend_cycle_output(ref, cycle_input, beta_in)
    if do_gate:
        ref_beta = damp_beta(gate, ref)
        ref_cycle_input = ref
        ref_next_hidden = ref.clone()
        assert cycle_input_out is not None and beta_out is not None
        assert next_hidden.data_ptr() != cycle_input_out.data_ptr()
        assert torch.equal(next_hidden, ref_next_hidden)
        assert torch.equal(cycle_input_out, ref_cycle_input)
        torch.testing.assert_close(beta_out, ref_beta, rtol=0, atol=1e-2)
    else:
        assert cycle_input_out is None and beta_out is None
        assert torch.equal(next_hidden, ref)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
