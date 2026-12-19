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


def test_silu_clamp_and_mul_propagates_nan_and_neg_inf():
    x = torch.tensor(
        [
            [float("nan"), 1.0],
            [1.0, float("nan")],
            [float("-inf"), 1.0],
        ],
        device="cuda",
        dtype=torch.bfloat16,
    )
    out = silu_clamp_and_mul(x, 7.0)
    assert torch.isnan(out).all()


@pytest.mark.parametrize("rows", [0, 1, 32, 128, 512, 2048])
def test_apply_head_sigmoid_gate_matches_reference(rows):
    torch.manual_seed(0)
    x = torch.randn((rows, 16 * 192), device="cuda", dtype=torch.bfloat16)
    gate = torch.randn((rows, 1936), device="cuda", dtype=torch.bfloat16)[:, 1920:]
    out = apply_head_sigmoid_gate(x, gate, num_heads=16, head_dim=192)
    ref = (x.view(-1, 16, 192) * gate.sigmoid().unsqueeze(-1)).flatten(1)
    assert torch.equal(out, ref)


def test_non_contiguous_inputs_are_rejected():
    x = torch.randn((4, 16), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="stride"):
        silu_clamp_and_mul(x[:, ::2], 7.0)

    buf = torch.full((4, 16), 3.0, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="stride"):
        silu_clamp_and_mul(x, 7.0, out=buf[:, ::2])
    assert torch.all(buf[:, 1::2] == 3.0)

    overlap = torch.empty((1, 8), device="cuda", dtype=torch.bfloat16).expand(4, 8)
    with pytest.raises(ValueError, match="non-overlapping"):
        silu_clamp_and_mul(x, 7.0, out=overlap)

    attn_out = torch.randn((4, 8 * 192), device="cuda", dtype=torch.bfloat16)
    gate = torch.randn((4, 16), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="stride"):
        apply_head_sigmoid_gate(attn_out, gate[:, ::2], num_heads=8, head_dim=192)
    with pytest.raises(ValueError, match="stride"):
        apply_head_sigmoid_gate(
            torch.randn((4, 8 * 384), device="cuda", dtype=torch.bfloat16)[:, ::2],
            gate[:, :8],
            num_heads=8,
            head_dim=192,
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
