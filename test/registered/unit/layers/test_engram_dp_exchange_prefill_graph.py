"""A prefill graph that captures the Engram DP exchange lookup must not replay
on a step where a DP rank is idle. CPU only."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.srt.layers.engram as engram_module
from sglang.srt.arg_groups.engram_config import EngramConfig, EngramLookup
from sglang.srt.layers.engram import EngramEmbedding
from sglang.srt.runtime_context import get_flags
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

DIM = 128


def _make_embedding(lookup, tp_size=4):
    bounds = tuple(range(0, 12 * 8 + 1, 8))
    with published_topology(tp_size=tp_size, engram_config=EngramConfig(lookup=lookup)):
        return EngramEmbedding(bounds[-1], DIM, 0, bounds)


def _rows(ids):
    return ids.unsqueeze(-1).float() + torch.arange(DIM) * 0.01


def _token_major(recv, world):
    return torch.cat(recv.chunk(world, dim=0), dim=1)


class TestEngramDPExchangeInPrefillGraph(CustomTestCase):
    def _lookup(self, lookup, sizes, capturing):
        tp_size = len(sizes)
        emb = _make_embedding(lookup, tp_size=tp_size)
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
        if lookup == EngramLookup.ALL_TO_ALL and tp_size >= 4:
            parallel.tp_group.all_gatherv.assert_not_called()
        else:
            parallel.tp_group.all_gatherv.assert_called_once()
        return noted

    def test_captured_exchange_marks_the_graph(self):
        """Without the mark, the prefill runner let one rank replay the graph's
        fixed-size exchange while an idle rank ran it eagerly with [0, n] sizes,
        and both ranks hung."""
        for lookup in (EngramLookup.ALL_TO_ALL, EngramLookup.REDUCE_SCATTER):
            with self.subTest(lookup=lookup):
                self.assertTrue(self._lookup(lookup, [8] * 4, capturing=True))

    def test_eager_exchange_leaves_the_flag_alone(self):
        for lookup in (EngramLookup.ALL_TO_ALL, EngramLookup.REDUCE_SCATTER):
            with self.subTest(lookup=lookup):
                self.assertFalse(self._lookup(lookup, [0, 8, 0, 8], capturing=False))

    def test_tp2_still_gathers_ids(self):
        self.assertTrue(self._lookup(EngramLookup.ALL_TO_ALL, [8, 8], capturing=True))

    def test_tp4_exchanges_owned_columns(self):
        emb = _make_embedding(EngramLookup.ALL_TO_ALL)
        for sizes in ([4, 4, 4, 4], [5, 2, 1, 3], [4, 0, 0, 0], [0, 4, 0, 2]):
            ids = torch.arange(sum(sizes) * 12, dtype=torch.int32).view(-1, 12)
            for rank, local in enumerate(ids.split(sizes)):
                for gathered in (False, True):
                    with self.subTest(sizes=sizes, rank=rank, gathered=gathered):
                        self._check_exchange(emb, sizes, ids, rank, local, gathered)

    def _check_exchange(self, emb, sizes, ids, rank, local, gathered):
        # Each of the four ranks owns three adjacent columns for every token.
        owned = ids[:, 3 * rank : 3 * (rank + 1)]
        packed = torch.cat(local.chunk(4, dim=1))
        local_sizes = [sizes[rank]] * 4
        transfers = []
        if not gathered:
            transfers.append((packed, owned, local_sizes, sizes))
        transfers.append(
            (_rows(owned).flatten(1), _rows(packed).flatten(1), sizes, local_sizes)
        )

        def exchange(
            recv, send, output_split_sizes=None, input_split_sizes=None, group=None
        ):
            expected, incoming, send_sizes, recv_sizes = transfers.pop(0)
            if len(set(sizes)) == 1:
                self.assertIsNone(group)
                expected, incoming = expected.flatten(), incoming.flatten()
            else:
                self.assertIs(group, tp_group.device_group)
                self.assertEqual(input_split_sizes, send_sizes)
                self.assertEqual(output_split_sizes, recv_sizes)
            torch.testing.assert_close(send, expected, rtol=0, atol=0)
            self.assertEqual(recv.shape, incoming.shape)
            recv.copy_(incoming)

        tp_group = SimpleNamespace(
            device_group=object(), rank_in_group=rank, all_to_all_single=exchange
        )
        parallel = SimpleNamespace(tp_group=tp_group, tp_rank=rank, attn_dp_rank=rank)
        with (
            mock.patch.object(engram_module, "get_parallel", return_value=parallel),
            mock.patch.object(
                engram_module, "engram_rows_to_token_major", _token_major
            ),
            mock.patch.object(emb, "_owned_rows", _rows),
            mock.patch.object(torch.distributed, "all_to_all_single", exchange),
        ):
            indices = ids if gathered else local.view(-1, 3, 4)
            out = emb._dp_all_to_all_lookup(indices, sizes, ids_gathered=gathered)
        self.assertFalse(transfers)
        torch.testing.assert_close(out, _rows(local).flatten(1), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
