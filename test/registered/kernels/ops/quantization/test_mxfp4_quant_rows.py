# SPDX-License-Identifier: Apache-2.0
"""mxfp4_quant_rows, the per-32 E8M0 ("even") MXFP4 quant of the muse-spark a4w4 MoE input."""

import pytest
import torch

from sglang.srt.utils import is_hip

if not is_hip():
    pytest.skip(
        "mxfp4_quant_rows returns aiter fp4x2/e8m0 views", allow_module_level=True
    )

from sglang.kernels.ops.quantization.mxfp4_quant_rows import (  # noqa: E402
    mxfp4_quant_rows,
)
from sglang.test.ci.ci_register import register_amd_ci  # noqa: E402

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd-mi35x")

_E2M1_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _reference(x: torch.Tensor):
    """OCP MX rounding by value: scale exponent floor(log2(amax rounded up at the
    third mantissa bit)) - 2, then each element to the nearest e2m1 value, ties to the
    even code, saturating at 6."""
    x = x.float().cpu()
    m, n = x.shape
    groups = x.view(m, n // 32, 32)
    amax_bits = groups.abs().amax(-1, keepdim=True).view(torch.int32).to(torch.int64)
    amax = ((amax_bits + 0x200000) & 0xFF800000).to(torch.int32).view(torch.float32)
    exp = (torch.log2(amax).floor() - 2).clamp(-127, 127)
    scaled = groups * torch.exp2(-exp)
    dist = (scaled.abs().clamp(max=6.0).unsqueeze(-1) - _E2M1_GRID).abs()
    nearest = dist == dist.min(-1, keepdim=True).values
    even_first = nearest.int() * (2 + (torch.arange(8) % 2 == 0).int())
    code = even_first.argmax(-1).to(torch.uint8) | ((scaled < 0).to(torch.uint8) << 3)
    code = code.view(m, n)
    return code[:, 0::2] | (code[:, 1::2] << 4), (exp.view(m, -1) + 127).to(torch.uint8)


@pytest.mark.parametrize("num_tokens", [1, 129])
@torch.inference_mode()
def test_mxfp4_quant_rows_compiles_and_matches_reference(num_tokens):
    """The scale column offset is the program id, a scalar; indexing it with [None, :]
    stopped compiling once Triton rejected slice indices beyond a tensor's rank (3.9),
    which killed the muse-spark server on its first MoE forward. Shape is the model's
    hidden size; 129 rows cover a partial row block."""
    torch.manual_seed(num_tokens)
    x = (torch.randn(num_tokens, 8192, device="cuda") * 3).to(torch.bfloat16)

    q, scale = mxfp4_quant_rows(x)

    q_ref, scale_ref = _reference(x)
    assert torch.equal(q.view(torch.uint8).cpu(), q_ref)
    assert torch.equal(scale.view(torch.uint8).cpu(), scale_ref)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
