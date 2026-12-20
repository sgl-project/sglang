"""The Engram column lookup (each TP rank reads only its hash columns, then
all-gather) must equal the zero-fill + all-reduce lookup it replaces on XPU. CPU
only: ranks are simulated in one process."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.engram_config import EngramConfig, EngramLookup
from sglang.srt.layers import engram
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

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
    unittest.main()
