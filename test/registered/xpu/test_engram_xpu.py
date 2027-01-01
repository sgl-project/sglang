"""XPU runs the Engram device-table gather and the gate as Triton kernels (not the
torch fallbacks); both must reproduce the torch lookup and gate.

The Engram column lookup (each TP rank reads only its hash columns, then
all-gather) must equal the zero-fill + all-reduce lookup it replaces on XPU.
Ranks are simulated in one process on CPU tensors."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.arg_groups.engram_config import EngramConfig, EngramLookup
from sglang.srt.layers import engram
from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=15, suite="extra-test-1-gpu-xpu")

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


DIM, BLOCK = 64, 32


def _rank_tables(bounds, tp_size, seed=0):
    """One EngramEmbedding per simulated rank, loaded from one random table."""
    g = torch.Generator().manual_seed(seed)
    rows = bounds[-1]
    codes = torch.randint(0, 256, (rows, DIM), generator=g, dtype=torch.uint8)
    codes = torch.where((codes & 0x7F) == 0x7F, codes - 1, codes)  # no e4m3 NaN
    weight = codes.view(torch.float8_e4m3fn)
    exps = torch.randint(110, 140, (rows, DIM // BLOCK), generator=g)
    scale = exps.to(torch.uint8).view(torch.float8_e8m0fnu)
    tables = []
    for rank in range(tp_size):
        parallel = SimpleNamespace(tp_size=tp_size, tp_rank=rank, tp_group=None)
        # The lookup the XPU server resolves (no published exec config here).
        config = EngramConfig(lookup=EngramLookup.ALL_REDUCE)
        with (
            patch.object(engram, "get_parallel", return_value=parallel),
            patch.object(engram, "resolve_engram_config", return_value=config),
        ):
            table = engram.EngramEmbedding(rows, DIM, 1, column_bounds=bounds)
        table._load_rows(table.weight, weight)
        table._load_rows(table.scale, scale)
        tables.append(table)
    return tables


def _random_ids(bounds, tokens, seed=1):
    g = torch.Generator().manual_seed(seed)
    lo = torch.tensor(bounds[:-1])
    width = torch.tensor(bounds[1:]) - lo
    return lo + (torch.rand(tokens, len(lo), generator=g) * width).long()


class TestEngramColumnLookup(CustomTestCase):
    def test_column_gather_equals_zero_fill_all_reduce(self):
        # 6 hash columns of different prime sizes over 3 ranks: 2 columns each.
        bounds = (0, 101, 204, 311, 420, 533, 642)
        tables = _rank_tables(bounds, tp_size=3)
        ids = _random_ids(bounds, tokens=17)

        reduced = sum(t._owned_rows(ids).float() for t in tables).bfloat16()

        locals_ = []

        def fake_all_gather(local, dim):
            locals_.append(local)
            return local

        with patch.object(engram, "tensor_model_parallel_all_gather", fake_all_gather):
            for t in tables:
                t._column_lookup(ids)
        gathered = torch.cat(locals_, dim=1)

        self.assertEqual([t.column_shard for t in tables], [(0, 2), (2, 4), (4, 6)])
        self.assertEqual(tuple(gathered.shape), (17, 6, DIM))
        torch.testing.assert_close(gathered, reduced, rtol=0, atol=0)

    def test_uneven_columns_keep_the_all_reduce(self):
        """5 columns over 2 ranks: rows are split evenly, not on column bounds,
        so a column straddles two ranks and the column lookup must stay off."""
        bounds = (0, 101, 204, 311, 420, 533)
        tables = _rank_tables(bounds, tp_size=2)
        self.assertEqual([t.column_shard for t in tables], [None, None])
        self.assertFalse(
            tables[0]._gathers_columns(torch.zeros(1, 5, dtype=torch.int64))
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
