"""Per-tensor FP8 E4M3 quantization of the Muse extend query (``muse_extend_gfx1250.quantize_q_fp8``): bit for bit
the torch chain it replaces, ``descale = (q.abs().amax().float() / 448).clamp_min(1e-12)`` and
``(q.float() / descale).to(fp8)``, for strided rows, row counts around the 64-row absmax partials and an all-zero
query (the descale floor)."""

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd-mi35x")

if not torch.cuda.is_available() or not torch.version.hip:
    pytest.skip("ROCm only", allow_module_level=True)

from sglang.kernels.ops.attention.muse_extend_gfx1250 import (  # noqa: E402
    quantize_q_fp8,
)


def _reference(q: torch.Tensor, heads: int):
    descale = (q.abs().amax().float() / 448).clamp_min(1e-12)
    out = (q.float() / descale).to(torch.float8_e4m3fn)
    return out.view(q.shape[0], heads, -1), descale.view(1)


@pytest.mark.parametrize(
    "rows,width,heads,strided,zero",
    [
        (1, 512, 8, False, False),
        (63, 512, 8, False, False),
        (65, 512, 8, True, False),
        (444, 512, 8, True, False),
        (16384, 512, 8, True, False),
        (2049, 1024, 16, False, False),
        (5, 512, 8, False, True),
    ],
)
def test_matches_torch_bitwise(rows, width, heads, strided, zero):
    g = torch.Generator(device="cuda").manual_seed(rows + width)
    base = torch.randn(
        rows, 2 * width if strided else width, device="cuda", generator=g
    )
    q = (base * 3).to(torch.bfloat16)[:, :width]
    if zero:
        q.zero_()
    out, descale = quantize_q_fp8(q, heads)
    ref, ref_descale = _reference(q, heads)
    assert torch.equal(descale, ref_descale)
    assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8))
