"""QSA prefill filtered top-k on gfx950: every row's blocks are the exact top-512 of the relu head-sum scores (ties at
the 512th score take the lowest columns, ascending, -1 padded) at the served Qwen QSA prefill shapes, on every path:
rows the threshold filter proves, rows the fallback redoes, short, padded and clamped rows."""

import ast
import inspect
import textwrap
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=180, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

TOPK = 512
# (rows, width, requests): the Qwen QSA prefill calls that take the path at 8k and 16k chunked prefill on MI355X,
# and its smallest and widest accepted shapes.
SERVED_SHAPES = [
    (16384, 24656, 1),
    (16384, 47328, 1),
    (16352, 48800, 2),
    (16325, 29556, 2),
    (8192, 18960, 1),
    (8064, 53784, 2),
    (8192, 42192, 1),
    (7168, 16384, 1),
    (8192, 65536, 1),
]


def _batch(rows, width, requests, *, q_range, k_range, seed, integer=True):
    """Causal prefill rows of `requests` requests packed in one key tensor: the last row of each request sees
    `width` keys, each earlier row 1 key fewer per 4 rows."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    per_req = [rows // requests + (i < rows % requests) for i in range(requests)]
    starts, ends, key_count = [], [], 0
    for n in per_req:
        row = torch.arange(n, device="cuda")
        starts.append(torch.full((n,), key_count, device="cuda"))
        ends.append(key_count + torch.clamp(width - (n - 1 - row) // 4, min=1))
        key_count += width
    starts = torch.cat(starts).to(torch.int32)
    ends = torch.cat(ends).to(torch.int32)
    if integer:
        # Integer-valued bf16 operands: every fp32 dot product and sum is exact in any order.
        q = torch.randint(
            -q_range, q_range + 1, (rows, 4, 128), generator=gen, device="cuda"
        )
        keys = torch.randint(
            -k_range, k_range + 1, (key_count, 1, 128), generator=gen, device="cuda"
        )
    else:
        q = torch.randn((rows, 4, 128), generator=gen, device="cuda")
        keys = torch.randn((key_count, 1, 128), generator=gen, device="cuda")
    return q.to(torch.bfloat16), keys.to(torch.bfloat16), starts, ends


def _scores(q, keys, starts, ends, width, row_chunk=512):
    """fp32 [rows, width]: sum over heads (in head order) of relu(q . k) for the row's keys, -1 past the row."""
    rows, nkeys = q.shape[0], keys.shape[0]
    out = torch.full((rows, width), -1.0, device="cuda")
    col = torch.arange(width, device="cuda")
    for r0 in range(0, rows, row_chunk):
        r1 = min(r0 + row_chunk, rows)
        for s in torch.unique(starts[r0:r1]).tolist():
            sel = (starts[r0:r1] == s).nonzero().flatten() + r0
            k = keys[s : min(s + width, nkeys), 0].float()
            h = torch.relu(torch.einsum("rhd,kd->rhk", q[sel].float(), k))
            sc = ((h[:, 0] + h[:, 1]) + h[:, 2]) + h[:, 3]
            length = (torch.clamp(ends[sel], max=nkeys) - s).clamp(min=0)
            sc = torch.where(col[None, : k.shape[0]] < length[:, None], sc, -1.0)
            out[sel, : k.shape[0]] = sc
    return out


def _reference_blocks(scores, row_chunk=1024):
    """Exact top-512 columns per row, ties taking the lowest columns, ascending, -1 padded."""
    rows = scores.shape[0]
    out = torch.empty((rows, TOPK), dtype=torch.int32, device="cuda")
    for r0 in range(0, rows, row_chunk):
        sc = scores[r0 : r0 + row_chunk]
        vals, idx = torch.sort(sc, dim=1, descending=True, stable=True)
        vals, idx = vals[:, :TOPK], idx[:, :TOPK]
        idx = torch.where(vals >= 0, idx, torch.iinfo(torch.int32).max)
        idx = torch.sort(idx, dim=1).values
        out[r0 : r0 + row_chunk] = torch.where(
            idx == torch.iinfo(torch.int32).max, -1, idx
        ).to(torch.int32)
    return out


def _near_tie_rows(blocks, ref, scores, rel=1e-5):
    """Rows where blocks and ref differ in a column whose score is not within `rel` of the row's 512th score."""
    bad = []
    for r in (blocks != ref).any(dim=1).nonzero().flatten().tolist():
        kth = torch.sort(scores[r], descending=True).values[TOPK - 1]
        a, b = set(blocks[r].tolist()) - {-1}, set(ref[r].tolist()) - {-1}
        diff = torch.tensor(sorted(a ^ b), device="cuda")
        if (torch.abs(scores[r, diff] - kth) > rel * kth.abs().clamp(min=1.0)).any():
            bad.append(r)
    return bad


@unittest.skipUnless(is_gfx95_supported(), "gfx950 (MI35x) only")
class TestQsaPrefillFilteredTopkGfx950(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.kernels.ops.attention import qsa_filtered_topk_gfx950 as ftk

        cls.ftk = ftk
        assert ftk.available(), "the gfx950 build failed"

    def _run(self, q, keys, starts, ends, width):
        blocks = self.ftk.qsa_prefill_filtered_topk(q, keys, starts, ends, width)
        self.assertIsNotNone(blocks)
        return blocks

    def test_served_shapes_exact(self):
        for rows, width, requests in SERVED_SHAPES:
            with self.subTest(rows=rows, width=width, requests=requests):
                q, keys, starts, ends = _batch(
                    rows, width, requests, q_range=8, k_range=64, seed=rows + width
                )
                blocks = self._run(q, keys, starts, ends, width)
                ref = _reference_blocks(_scores(q, keys, starts, ends, width))
                self.assertEqual(int((blocks != ref).any(dim=1).sum()), 0)
                # The filter proves the rows itself (< 1% go to the fallback, which the ties case exercises).
                _, flag = self.ftk.filtered_blocks(q, keys, starts, ends, width)
                self.assertLess(int(flag.sum()), rows // 100)

    def test_ties_short_padded_and_clamped_rows(self):
        rows, width = 8192, 20000
        # Keys in [-2, 2]: integer scores with many ties at the 512th place.
        q, keys, starts, ends = _batch(rows, width, 1, q_range=2, k_range=2, seed=1)
        # Rows with a zero query score every key 0: the threshold is 0, every key is a candidate, so the row has
        # more than 2048 candidates and its key splits overflow; these rows must go to the fallback.
        all_ties = torch.tensor([4096, 6000, rows - 2], device="cuda")
        q[all_ties] = 0
        lengths = torch.tensor(
            [0, -5, 1, 300, 511, 512, 513, 1000, 1023, 1024, 2048, 2049, 4095, 4096],
            device="cuda",
        )
        ends[: lengths.numel()] = starts[: lengths.numel()] + lengths.to(torch.int32)
        ends[-1] = keys.shape[0] + 100  # past the last key: cut at the key count
        blocks, flag = self.ftk.filtered_blocks(q, keys, starts, ends, width)
        self.assertTrue(bool((flag[all_ties] == 1).all()))
        # The filter proves almost every other row.
        self.assertLess(int(flag.sum()), rows // 100)
        ref = _reference_blocks(_scores(q, keys, starts, ends, width))
        # Negative control: the flagged rows are wrong until the fallback rewrites them.
        self.assertGreater(int((blocks != ref).any(dim=1).sum()), 0)
        self.ftk.exact_fallback(q, keys, starts, ends, width, flag, blocks)
        self.assertEqual(int((blocks != ref).any(dim=1).sum()), 0)
        self.assertTrue(bool((blocks[:2] == -1).all()))  # empty and padded rows
        self.assertEqual(blocks[2].tolist(), [0] + [-1] * (TOPK - 1))

    def test_filtered_equals_exhaustive_on_float_inputs(self):
        for rows, width, requests in SERVED_SHAPES[:4]:
            with self.subTest(rows=rows, width=width):
                q, keys, starts, ends = _batch(
                    rows, width, requests, q_range=0, k_range=0, seed=7, integer=False
                )
                blocks = self._run(q, keys, starts, ends, width)
                # Same scores (the scorer's), so the filtered selection is the exhaustive one bit for bit.
                forced = self.ftk.exact_fallback(
                    q, keys, starts, ends, width, torch.zeros(rows, dtype=torch.int32, device="cuda"),
                    torch.empty_like(blocks), force=True,
                )  # fmt: skip
                self.assertTrue(torch.equal(blocks, forced))
                # Against fp32 torch scores (another summation order): only near-ties may differ.
                scores = _scores(q, keys, starts, ends, width)
                self.assertEqual(
                    _near_tie_rows(blocks, _reference_blocks(scores), scores), []
                )

    def test_run_to_run_identical(self):
        q, keys, starts, ends = _batch(16384, 47328, 1, q_range=2, k_range=2, seed=3)
        first = self._run(q, keys, starts, ends, 47328)
        for _ in range(3):
            self.assertTrue(torch.equal(self._run(q, keys, starts, ends, 47328), first))

    def test_more_rows_than_one_pass(self):
        rows, width = self.ftk.MAX_ROWS_PER_PASS + 1000, 16384
        q, keys, starts, ends = _batch(rows, width, 3, q_range=8, k_range=64, seed=5)
        blocks = self._run(q, keys, starts, ends, width)
        ref = _reference_blocks(_scores(q, keys, starts, ends, width))
        self.assertEqual(int((blocks != ref).any(dim=1).sum()), 0)

    def test_select_expands_like_the_stock_path(self):
        from sglang.srt.layers.attention.qsa import prefill_filtered_topk as pft
        from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices

        rows, width = 8192, 18960
        q, keys, starts, ends = _batch(rows, width, 1, q_range=8, k_range=64, seed=9)
        positions = (ends - starts).to(torch.int64) * 4 - 1
        seq_lens = positions + 1
        ref = expand_qsa_block_indices(
            _reference_blocks(_scores(q, keys, starts, ends, width)), positions, seq_lens, compress_ratio=4,
            token_topk=2048,
        )  # fmt: skip
        with mock.patch.object(pft, "_ftk", self.ftk):
            out = pft.select(
                q,
                keys,
                starts,
                ends,
                positions,
                seq_lens,
                width,
                block_topk=512,
                token_topk=2048,
                compress_ratio=4,
            )
            self.assertTrue(torch.equal(out, ref))
            # Below the measured bounds the stock loop runs.
            small = pft.select(
                q[: pft.MIN_ROWS - 1], keys, starts[: pft.MIN_ROWS - 1], ends[: pft.MIN_ROWS - 1],
                positions[: pft.MIN_ROWS - 1], seq_lens[: pft.MIN_ROWS - 1], width, block_topk=512,
                token_topk=2048, compress_ratio=4,
            )  # fmt: skip
            self.assertIsNone(small)

    def test_indexer_routes_only_non_cp_expanded_relative_calls(self):
        """select_prefill_tokens takes the filtered top-k when armed for relative, expanded calls, and never for
        context-parallel prefill (filtered_topk=False, passed by forward_cuda_cp) or deferred expansion."""
        from sglang.srt.layers.attention.qsa import prefill_filtered_topk as pft
        from sglang.srt.layers.attention.qsa import qsa_indexer

        class _StockLoop(Exception):
            pass

        indexer = SimpleNamespace(block_topk=512, token_topk=2048, compress_ratio=4)
        rows = 8
        q = torch.zeros((rows, 4, 128), dtype=torch.bfloat16, device="cuda")
        keys = torch.zeros((64, 1, 128), dtype=torch.bfloat16, device="cuda")
        starts = torch.zeros(rows, dtype=torch.int32, device="cuda")
        ends = torch.full((rows,), 64, dtype=torch.int32, device="cuda")
        positions = torch.full((rows,), 255, dtype=torch.int64, device="cuda")
        args = (indexer, q, keys, starts, ends, positions, positions + 1)
        picked = torch.zeros((rows, 2051), dtype=torch.int32, device="cuda")
        with (
            mock.patch.object(qsa_indexer, "HAS_TILELANG", True),
            mock.patch.object(pft, "armed", True),
            mock.patch.object(pft, "select", return_value=picked) as select,
            mock.patch.object(
                qsa_indexer, "_qsa_prefill_row_chunk_size", side_effect=_StockLoop
            ),
        ):
            self.assertIs(
                qsa_indexer.QSAIndexer.select_prefill_tokens(*args, max_row_keys=64),
                picked,
            )
            select.assert_called_once()
            select.reset_mock()
            for kwargs in ({"filtered_topk": False}, {"defer_expansion": True}):
                with self.subTest(**kwargs), self.assertRaises(_StockLoop):
                    qsa_indexer.QSAIndexer.select_prefill_tokens(
                        *args, max_row_keys=64, **kwargs
                    )
                select.assert_not_called()
        # The CP caller passes filtered_topk=False.
        cp = ast.parse(
            textwrap.dedent(inspect.getsource(qsa_indexer.QSAIndexer.forward_cuda_cp))
        )
        calls = [
            n for n in ast.walk(cp)
            if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "select_prefill_tokens"
        ]  # fmt: skip
        self.assertTrue(calls)
        for call in calls:
            flags = {k.arg: k.value for k in call.keywords}
            self.assertIsInstance(flags.get("filtered_topk"), ast.Constant)
            self.assertIs(flags["filtered_topk"].value, False)

    def test_prepare_arms_on_gfx950(self):
        from sglang.srt.layers.attention.qsa import prefill_filtered_topk as pft

        with (
            mock.patch.object(pft, "_ENABLED", True),
            mock.patch.object(pft, "_ftk", None),
            mock.patch.object(pft, "armed", False),
        ):
            pft.prepare(torch.device("cuda"))
            self.assertTrue(pft.armed)


class TestQsaPrefillFilteredTopkSwitch(CustomTestCase):
    def test_off_switch_never_arms(self):
        from sglang.srt.layers.attention.qsa import prefill_filtered_topk as pft

        with (
            mock.patch.object(pft, "_ENABLED", False),
            mock.patch.object(pft, "armed", False),
        ):
            pft.prepare(torch.device("cpu"))
            self.assertFalse(pft.armed)


if __name__ == "__main__":
    unittest.main()
