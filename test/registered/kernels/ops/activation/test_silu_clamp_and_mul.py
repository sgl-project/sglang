import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.activation.silu_clamp_and_mul import (
    apply_head_sigmoid_gate,
    silu_clamp_and_mul,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@pytest.mark.parametrize("rows", [0, 1, 32, 128, 2048])
@pytest.mark.parametrize("dim", [192, 1536, 1728])
def test_silu_clamp_and_mul_matches_reference(rows, dim):
    torch.manual_seed(0)
    x = torch.randn((rows, 2 * dim), device="cuda", dtype=torch.bfloat16) * 3.0
    out = silu_clamp_and_mul(x, 7.0)
    gate, up = x.float().chunk(2, dim=-1)
    ref = (F.silu(gate).clamp(max=7.0) * up.clamp(min=-7.0, max=7.0)).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)

    buf = torch.empty((rows, dim), device="cuda", dtype=torch.bfloat16)
    out_buf = silu_clamp_and_mul(x, 7.0, out=buf)
    assert out_buf.data_ptr() == buf.data_ptr()
    torch.testing.assert_close(out_buf, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("rows", [0, 1, 32, 128, 2048])
def test_apply_head_sigmoid_gate_matches_reference(rows):
    torch.manual_seed(0)
    x = torch.randn((rows, 8 * 192), device="cuda", dtype=torch.bfloat16)
    gate = torch.randn((rows, 1928), device="cuda", dtype=torch.bfloat16)[:, 1920:]
    out = apply_head_sigmoid_gate(x, gate, num_heads=8, head_dim=192)
    ref = (
        (x.float().view(-1, 8, 192) * gate.float().sigmoid().unsqueeze(-1))
        .to(torch.bfloat16)
        .flatten(1)
    )
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
