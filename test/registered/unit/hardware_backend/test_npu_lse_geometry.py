"""The LSE path replaces an explicit mask with FIA's sparse modes.

The contract under test is the alignment: the query block ends at the same
position as the gathered KV run, so right-aligned causal (3) and band (4,
``next_tokens=0``) cover exactly the keys the explicit ``[query_len, seq_len]``
mask allowed -- including prefixes past the sliding window, where the gather is
trimmed instead of growing the mask.
"""

import unittest

from sglang.srt.hardware_backend.npu.attention.lse_geometry import (
    lse_attention_geometry,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _span(lo, hi):
    return (lo, hi) if lo <= hi else None


def _allowed(seq_len, query_len, window):
    """Per-row allowed KV spans, relative to ``kv_start``.

    The first list is what the returned sparse mode expresses, the second the
    explicit mask it replaces: keys at or before the query position, and no
    further back than the window.
    """
    prefix, kv_start, _sparse_mode, pre_tokens = lse_attention_geometry(
        seq_len=seq_len, query_len=query_len, window=window
    )
    kv_len = seq_len - kv_start
    diagonal = kv_len - query_len
    sparse_rows = []
    for i in range(query_len):
        upper = i + diagonal
        lower = upper - pre_tokens if pre_tokens is not None else 0
        sparse_rows.append(_span(max(0, lower), min(kv_len - 1, upper)))
    has_window = window is not None and window >= 0
    explicit_rows = []
    for pos in range(prefix, seq_len):
        lower = max(kv_start, pos - window) if has_window else kv_start
        explicit_rows.append(_span(lower - kv_start, min(seq_len - 1, pos) - kv_start))
    return sparse_rows, explicit_rows, kv_len


class TestLseAttentionGeometry(CustomTestCase):
    def test_sparse_modes_reproduce_the_explicit_mask(self):
        cases = [
            (37, 37, -1),        # full prefill
            (37, 37, None),      # no window at all
            (500, 1, -1),        # decode row, full attention
            (500, 1, 4096),      # decode row, window larger than the context
            (12, 12, 4),         # tiny window, whole chunk sliding
            (5000, 100, 4096),   # prefix crosses the window
            (4097, 1, 4096),     # one token past the window edge
            (5000, 4096, 4096),  # chunk longer than the window
            (9000, 2048, 4096),  # trimmed gather, chunked prefill
            (300, 200, 128),     # window smaller than both prefix and chunk
        ]
        for seq_len, query_len, window in cases:
            with self.subTest(seq_len=seq_len, query_len=query_len, window=window):
                sparse_rows, explicit_rows, _ = _allowed(seq_len, query_len, window)
                self.assertEqual(sparse_rows, explicit_rows)

    def test_gather_stays_within_chunk_plus_window(self):
        for seq_len, query_len, window in ((9000, 2048, 4096), (5000, 100, 4096)):
            _, _, kv_len = _allowed(seq_len, query_len, window)
            self.assertLessEqual(kv_len, query_len + window)

    def test_query_longer_than_the_sequence_is_rejected(self):
        with self.assertRaises(ValueError):
            lse_attention_geometry(seq_len=10, query_len=11, window=-1)


if __name__ == "__main__":
    unittest.main()
