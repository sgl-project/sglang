"""XPU runs the Engram device-table gather and the gate as Triton kernels (not the
torch fallbacks); both must reproduce the torch lookup and gate."""

import sys

import pytest
import torch

from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci

register_xpu_ci(est_time=10, suite="extra-test-1-gpu-xpu")

pytestmark = pytest.mark.skipif(not is_xpu(), reason="XPU required")

DEVICE = "xpu"


def test_gather_matches_torch_lookup_on_a_row_shard():
    """Raw device pointers address an XPU table; ids outside this rank's shard
    come out as zero rows, which the TP all-reduce sums."""
    from sglang.kernels.ops.embeddings.engram_gather import engram_gather

    g = torch.Generator().manual_seed(0)
    rows, dim, block, row_lo = 300, 512, 32, 1000
    weight = (torch.randn(rows, dim, generator=g) * 4).to(torch.float8_e4m3fn)
    exps = torch.randint(100, 150, (rows, dim // block), generator=g)
    exps[0, 0] = 0  # e8m0 0 is 2**-127, not zero
    scale = exps.to(torch.uint8).view(torch.float8_e8m0fnu)
    ids = torch.randint(row_lo - 50, row_lo + rows + 50, (4097,), generator=g)

    out = torch.empty(ids.numel(), dim, dtype=torch.bfloat16, device=DEVICE)
    weight_d, scale_d = weight.to(DEVICE), scale.to(DEVICE)
    engram_gather(
        weight_d.data_ptr(),
        scale_d.data_ptr(),
        ids.to(DEVICE),
        out,
        dim,
        block,
        row_lo=row_lo,
        row_hi=row_lo + rows,
    )

    local = ids - row_lo
    owned = (local >= 0) & (local < rows)
    local = local.masked_fill(~owned, 0)
    rows_f = weight[local].float().unflatten(-1, (-1, block))
    want = (rows_f * scale[local].float().unsqueeze(-1)).flatten(-2).bfloat16()
    want = want.masked_fill(~owned[:, None], 0)
    assert torch.equal(out.cpu(), want)


def test_gate_matches_torch_fallback():
    from sglang.srt.layers import engram

    g = torch.Generator().manual_seed(0)
    tokens, hc, dim, image_id = 257, 4, 1024, 7
    x = torch.randn(tokens, hc, dim, generator=g).bfloat16()
    x[3] = 0  # a zero dot product: the gate's signed square root at +-0
    kv = torch.randn(tokens, (hc + 1) * dim, generator=g).bfloat16()
    q_weight = torch.rand(hc, dim, generator=g) + 0.5
    k_weight = torch.rand(hc, dim, generator=g) + 0.5
    input_ids = torch.randint(0, 10, (tokens,), generator=g)
    args = (q_weight, k_weight, 1e-6, 1e-6)

    want = engram.engram_gate(x, kv, *args, input_ids, image_id)  # CPU: torch path
    got = engram.engram_gate(
        x.to(DEVICE),
        kv.to(DEVICE),
        *(a.to(DEVICE) for a in args[:2]),
        *args[2:],
        input_ids.to(DEVICE),
        image_id,
    ).cpu()
    # fp32 sums in another order: at most one bf16 rounding step apart.
    torch.testing.assert_close(got, want, rtol=2**-7, atol=1e-6)
    image_rows = input_ids == image_id
    assert torch.equal(got[image_rows], x[image_rows])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
