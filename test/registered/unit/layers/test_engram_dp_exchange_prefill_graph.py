"""A prefill graph that captures the Engram DP exchange lookup must not replay
on a step where a DP rank is idle. CPU only."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.srt.layers.engram as engram_module
from sglang.srt.arg_groups.engram_config import EngramLookup
from sglang.srt.layers.engram import EngramEmbedding
from sglang.srt.runtime_context import get_flags
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

DIM = 4


def _make_embedding(lookup):
    emb = EngramEmbedding.__new__(EngramEmbedding)
    # nn.Module.__setattr__ needs the module dicts; skip __init__ and set them.
    torch.nn.Module.__init__(emb)
    emb.lookup = lookup
    emb._column_exchange_phase = None
    emb.dim = DIM
    return emb


class TestEngramDPExchangeInPrefillGraph(CustomTestCase):
    def _lookup(self, lookup, sizes, capturing):
        emb = _make_embedding(lookup)
        indices = torch.zeros((sizes[0], 2), dtype=torch.int64)
        rows = torch.zeros((indices.numel(), DIM))
        parallel = SimpleNamespace(tp_group=mock.Mock())
        with (
            mock.patch.object(emb, "_dp_sizes", return_value=sizes),
            mock.patch.object(emb, "_dp_all_to_all_lookup", return_value=rows),
            mock.patch.object(emb, "_dp_reduce_scatter_lookup", return_value=rows),
            mock.patch.object(engram_module, "get_parallel", return_value=parallel),
            get_flags().dp.override(
                capturing_prefill_graph=capturing,
                prefill_graph_has_dp_gather=False,
            ),
        ):
            emb._dp_sharded_lookup(indices, forward_batch=SimpleNamespace())
            noted = get_flags().dp.prefill_graph_has_dp_gather
        parallel.tp_group.all_gatherv.assert_called_once()
        return noted

    def test_captured_exchange_marks_the_graph(self):
        """Without the mark, the prefill runner let one rank replay the graph's
        fixed-size exchange while an idle rank ran it eagerly with [0, n] sizes,
        and both ranks hung."""
        for lookup in (EngramLookup.ALL_TO_ALL, EngramLookup.REDUCE_SCATTER):
            with self.subTest(lookup=lookup):
                self.assertTrue(self._lookup(lookup, [8, 8], capturing=True))

    def test_eager_exchange_leaves_the_flag_alone(self):
        for lookup in (EngramLookup.ALL_TO_ALL, EngramLookup.REDUCE_SCATTER):
            with self.subTest(lookup=lookup):
                self.assertFalse(self._lookup(lookup, [0, 8], capturing=False))


if __name__ == "__main__":
    unittest.main()
