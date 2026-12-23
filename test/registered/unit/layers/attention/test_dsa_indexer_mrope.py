import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    enable_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    enable_tc_piecewise_cuda_graph,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_GRAPH_SCOPES = (
    ("breakable", enable_breakable_cuda_graph),
    ("tc_piecewise", enable_tc_piecewise_cuda_graph),
)


def _make_indexer():
    calls = 0

    def cos_sin_rows(value):
        nonlocal calls
        calls += 1
        return value.t().float().clone()

    indexer = SimpleNamespace(
        skip_rope=False,
        rotary_emb=SimpleNamespace(cos_sin_rows=cos_sin_rows),
    )
    return indexer, lambda: calls


def _storage_alias(owner: torch.Tensor) -> torch.Tensor:
    return torch.empty(0, dtype=owner.dtype).set_(
        owner.untyped_storage(), 0, owner.size(), owner.stride()
    )


class TestDSAIndexerMRoPE(unittest.TestCase):
    def test_mrope_positions_stay_on_the_fused_path(self):
        """A rotary that builds rows for [3, tokens] positions keeps the fused indexer."""
        mrope, _ = _make_indexer()
        text_only = SimpleNamespace(rotary_emb=SimpleNamespace())
        flat, sections = torch.arange(4), torch.arange(4).repeat(3, 1)

        self.assertTrue(Indexer._fuses_rope_at(mrope, flat))
        self.assertTrue(Indexer._fuses_rope_at(mrope, sections))
        self.assertTrue(Indexer._fuses_rope_at(text_only, flat))
        self.assertFalse(Indexer._fuses_rope_at(text_only, sections))

    def test_graph_replay_refreshes_rows_without_caching_on_alias(self):
        expected = torch.arange(8192, 8196).repeat(3, 1).t().float()

        for name, graph_scope in _GRAPH_SCOPES:
            with self.subTest(scope=name):
                owner = torch.arange(4).repeat(3, 1)
                positions = _storage_alias(owner)
                indexer, get_calls = _make_indexer()

                with (
                    patch("torch.cuda.is_current_stream_capturing", return_value=False),
                    graph_scope(),
                ):
                    alias_version = positions._version
                    Indexer._fused_rope_args(indexer, positions)
                    self.assertFalse(hasattr(positions, "_dsa_indexer_rope_rows"))
                    owner.add_(8192)
                    self.assertEqual(positions._version, alias_version)
                    rows, pos_indices = Indexer._fused_rope_args(indexer, positions)
                    self.assertFalse(hasattr(positions, "_dsa_indexer_rope_rows"))

                self.assertEqual(get_calls(), 2)
                torch.testing.assert_close(rows, expected, rtol=0, atol=0)
                torch.testing.assert_close(pos_indices, torch.arange(4), rtol=0, atol=0)

    def test_eager_cache_hit_and_version_bump_invalidation(self):
        owner = torch.arange(4).repeat(3, 1)
        indexer, get_calls = _make_indexer()

        with patch("torch.cuda.is_current_stream_capturing", return_value=False):
            rows1, idx1 = Indexer._fused_rope_args(indexer, owner)
            rows2, idx2 = Indexer._fused_rope_args(indexer, owner)
            self.assertEqual(get_calls(), 1)
            self.assertIs(rows2, rows1)
            self.assertIs(idx2, idx1)

            owner.add_(8192)
            rows3, _ = Indexer._fused_rope_args(indexer, owner)
            self.assertEqual(get_calls(), 2)

        expected = torch.arange(8192, 8196).repeat(3, 1).t().float()
        torch.testing.assert_close(rows3, expected, rtol=0, atol=0)

    def test_cross_scope_eager_graph_eager_does_not_pollute_cache(self):
        expected_initial = torch.arange(4).repeat(3, 1).t().float()
        expected_mutated = torch.arange(8192, 8196).repeat(3, 1).t().float()

        for name, graph_scope in _GRAPH_SCOPES:
            with self.subTest(scope=name):
                owner = torch.arange(4).repeat(3, 1)
                indexer, get_calls = _make_indexer()

                with patch(
                    "torch.cuda.is_current_stream_capturing", return_value=False
                ):
                    eager_rows, _ = Indexer._fused_rope_args(indexer, owner)
                    self.assertEqual(get_calls(), 1)
                    cached_entry = owner._dsa_indexer_rope_rows

                    with graph_scope():
                        graph_rows, _ = Indexer._fused_rope_args(indexer, owner)
                    self.assertEqual(get_calls(), 2)
                    self.assertIs(owner._dsa_indexer_rope_rows, cached_entry)
                    torch.testing.assert_close(
                        graph_rows, expected_initial, rtol=0, atol=0
                    )

                    eager_rows_unchanged, _ = Indexer._fused_rope_args(indexer, owner)
                    self.assertEqual(get_calls(), 2)
                    self.assertIs(eager_rows_unchanged, eager_rows)

                    with graph_scope():
                        owner.add_(8192)
                        graph_rows_mutated, _ = Indexer._fused_rope_args(indexer, owner)
                    self.assertEqual(get_calls(), 3)
                    self.assertIs(owner._dsa_indexer_rope_rows, cached_entry)
                    torch.testing.assert_close(
                        graph_rows_mutated, expected_mutated, rtol=0, atol=0
                    )

                    eager_rows_mutated, _ = Indexer._fused_rope_args(indexer, owner)
                    self.assertEqual(get_calls(), 4)
                    self.assertIsNot(owner._dsa_indexer_rope_rows, cached_entry)
                    torch.testing.assert_close(
                        eager_rows_mutated, expected_mutated, rtol=0, atol=0
                    )


if __name__ == "__main__":
    unittest.main()
