"""XPU wo_a front end: one Triton launch does the inverse RoPE and the MXFP8
quantization that apply_rotary_emb_triton + xpu_mxfp8_quantize did per group."""

import sys

import pytest
import torch

from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci

register_xpu_ci(est_time=10, suite="extra-test-1-gpu-xpu")

pytestmark = pytest.mark.skipif(not is_xpu(), reason="XPU required")

DEVICE = "xpu"
HEAD_DIM, ROPE_DIM = 512, 64


def _unfused_operands(o, freqs_cis, positions):
    """The previous XPU path: in-place inverse RoPE, then quantize each group."""
    from sglang.kernels.ops.attention.dsv4.rope import apply_rotary_emb_triton
    from sglang.srt.layers.quantization.fp8_utils import xpu_mxfp8_quantize

    rotated = o.clone()
    heads = rotated.view(o.shape[0], -1, HEAD_DIM)
    apply_rotary_emb_triton(
        heads[..., -ROPE_DIM:], freqs_cis, positions=positions, inverse=True
    )
    return [
        xpu_mxfp8_quantize(rotated[:, g, :].contiguous()) for g in range(o.shape[1])
    ]


# heads_per_program > 1 walks several heads' MXFP8 blocks in one tile.
@pytest.mark.parametrize("heads_per_program", [1, 4, 8])
@pytest.mark.parametrize("tokens,groups,heads_per_group", [(1, 2, 2), (333, 2, 8)])
def test_fused_operands_match_unfused_path(
    tokens, groups, heads_per_group, heads_per_program
):
    from sglang.kernels.ops.attention.dsv4.wo_a_xpu import (
        inv_rope_mxfp8_quantize_grouped,
    )

    g = torch.Generator().manual_seed(tokens)
    k = heads_per_group * HEAD_DIM
    # Attention output sliced out of a wider head dimension, as the TP slice is.
    full = torch.randn(tokens, groups + 1, k, generator=g).bfloat16().to(DEVICE)
    o = full[:, 1:, :]
    o[0, 0, :64] = 0
    freqs_cis = torch.polar(
        torch.ones(4096, ROPE_DIM // 2), torch.randn(4096, ROPE_DIM // 2, generator=g)
    ).to(DEVICE)
    positions = torch.randint(0, 4096, (tokens,), generator=g).to(DEVICE)
    before = o.clone()

    codes, scales = inv_rope_mxfp8_quantize_grouped(
        o,
        freqs_cis,
        positions,
        head_dim=HEAD_DIM,
        rope_dim=ROPE_DIM,
        heads_per_program=heads_per_program,
    )

    assert torch.equal(o, before), "the input must stay un-rotated"
    for group, (want_codes, want_scales) in enumerate(
        _unfused_operands(o, freqs_cis, positions)
    ):
        # The sgl-kernel quantizer takes ceil(log2()) of a float log2; the fused
        # kernel's exact bit version can differ when amax / 448 is a hair above
        # a power of two, moving that block's scale (and codes) by one step.
        same_scale = scales[group].view(torch.uint8) == want_scales.view(torch.uint8)
        assert same_scale.float().mean().item() > 0.999
        same_codes = codes[group].view(torch.uint8) == want_codes.view(torch.uint8)
        block_ok = same_scale.repeat_interleave(32, dim=-1)
        assert same_codes[block_ok].float().mean().item() > 0.9999


def test_hw_convert_stays_within_one_code():
    """hw_convert (fp32 -> fp16 -> e4m3 in hardware) keeps every scale and moves a
    code by at most one step, on fewer than 1% of values, from the bit-exact path."""
    from sglang.kernels.ops.attention.dsv4.wo_a_xpu import (
        inv_rope_mxfp8_quantize_grouped,
    )

    g = torch.Generator().manual_seed(7)
    tokens, groups, heads_per_group = 333, 2, 8
    o = torch.randn(tokens, groups, heads_per_group * HEAD_DIM, generator=g)
    o = o.bfloat16().to(DEVICE)
    freqs_cis = torch.polar(
        torch.ones(4096, ROPE_DIM // 2), torch.randn(4096, ROPE_DIM // 2, generator=g)
    ).to(DEVICE)
    positions = torch.randint(0, 4096, (tokens,), generator=g).to(DEVICE)
    args = (o, freqs_cis, positions)
    kw = dict(head_dim=HEAD_DIM, rope_dim=ROPE_DIM)
    codes, scales = inv_rope_mxfp8_quantize_grouped(*args, **kw)
    hw_codes, hw_scales = inv_rope_mxfp8_quantize_grouped(*args, hw_convert=True, **kw)
    assert torch.equal(hw_scales.view(torch.uint8), scales.view(torch.uint8))
    delta = (hw_codes.view(torch.uint8).int() - codes.view(torch.uint8).int()).abs()
    assert int(delta.max()) <= 1 and (delta > 0).float().mean().item() < 0.01


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
