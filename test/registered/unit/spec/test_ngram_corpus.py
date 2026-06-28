import json
import os
import tempfile
import unittest
import uuid

import numpy as np

from sglang.srt.speculative.cpp_ngram.external_corpus import (
    iter_external_corpus_chunks,
)
from sglang.srt.speculative.cpp_ngram.ngram_corpus import NgramCorpus
from sglang.test.ci.ci_register import register_cpu_ci, register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_xpu_ci(
    est_time=20,
    suite="extra-test-1-gpu-xpu",
    disabled="XPU image lacks apache-tvm-ffi (NgramCorpus JIT dependency)",
)


def _make_corpus(match_type="BFS", **kwargs):
    external_corpus_documents = kwargs.pop("external_corpus_documents", None)
    defaults = dict(
        max_trie_depth=12,
        min_bfs_breadth=1,
        max_bfs_breadth=8,
        draft_token_num=8,
        capacity=100000,
        external_sam_budget=0,
        external_corpus_max_tokens=10000000,
    )
    defaults.update(kwargs)
    defaults["match_type"] = match_type
    corpus = NgramCorpus(**defaults)
    if external_corpus_documents is not None:
        from sglang.srt.speculative.cpp_ngram.external_corpus import SEPARATOR_TOKEN

        chunks = []
        has_prev = False
        for doc in external_corpus_documents:
            if has_prev:
                chunks.append([SEPARATOR_TOKEN] + list(doc))
            else:
                chunks.append(list(doc))
            has_prev = True
        loaded_token_count = corpus.load_external_corpus_named("test_corpus", chunks)
        corpus.commit_external_corpus_load("test_corpus", loaded_token_count)
    return corpus


def _batch_get(
    corpus: NgramCorpus,
    batch_tokens: list[list[int]],
):
    return corpus.batch_get(
        req_ids=[uuid.uuid4().hex for _ in range(len(batch_tokens))],
        batch_tokens=batch_tokens,
        total_lens=[len(tokens) for tokens in batch_tokens],
    )


def _batch_get_with_state(
    corpus: NgramCorpus,
    req_id: str,
    current_tokens: list[int],
    total_len: int,
):
    return corpus.batch_get([req_id], [current_tokens], [total_len])


class _IntTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):
        del add_special_tokens
        return [int(piece) for piece in text.split()]


SEED_SEQUENCES = [
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    [1, 2, 3, 44, 55, 66, 77, 88, 99, 100],
]

QUERY_SEQUENCES = [[1, 2, 3], [3, 44], [3, 6, 999]]

EXPECTED_BFS_IDS = [
    [3, 4, 44, 5, 55, 6, 66, 77],
    [44, 55, 66, 77, 88, 99, 100, 0],
    [999, 0, 0, 0, 0, 0, 0, 0],
]

EXPECTED_PROB_IDS = [
    [3, 44, 4, 55, 5, 66, 6, 7],
    [44, 55, 66, 77, 88, 99, 100, 0],
    [999, 0, 0, 0, 0, 0, 0, 0],
]

EXPECTED_BFS_MASKS = [
    [
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0, 0, 0],
        [1, 1, 0, 1, 0, 0, 0, 0],
        [1, 0, 1, 0, 1, 0, 0, 0],
        [1, 1, 0, 1, 0, 1, 0, 0],
        [1, 0, 1, 0, 1, 0, 1, 0],
        [1, 0, 1, 0, 1, 0, 1, 1],
    ],
    [
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 0],
        [1, 0, 0, 0, 0, 0, 0, 1],
    ],
    [
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0, 0, 0],
        [1, 0, 0, 1, 0, 0, 0, 0],
        [1, 0, 0, 0, 1, 0, 0, 0],
        [1, 0, 0, 0, 0, 1, 0, 0],
        [1, 0, 0, 0, 0, 0, 1, 0],
        [1, 0, 0, 0, 0, 0, 0, 1],
    ],
]

EXPECTED_PROB_MASKS = [
    [
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0, 0, 0],
        [1, 1, 0, 1, 0, 0, 0, 0],
        [1, 0, 1, 0, 1, 0, 0, 0],
        [1, 1, 0, 1, 0, 1, 0, 0],
        [1, 0, 1, 0, 1, 0, 1, 0],
        [1, 0, 1, 0, 1, 0, 1, 1],
    ],
    [
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 0],
        [1, 0, 0, 0, 0, 0, 0, 1],
    ],
    [
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0, 0, 0],
        [1, 0, 0, 1, 0, 0, 0, 0],
        [1, 0, 0, 0, 1, 0, 0, 0],
        [1, 0, 0, 0, 0, 1, 0, 0],
        [1, 0, 0, 0, 0, 0, 1, 0],
        [1, 0, 0, 0, 0, 0, 0, 1],
    ],
]


class TestNgramCorpusBFS(CustomTestCase):
    """Golden-output tests for BFS matching mode."""

    @classmethod
    def setUpClass(cls):
        cls.corpus = _make_corpus("BFS")
        cls.corpus.batch_put(SEED_SEQUENCES)
        cls.corpus.synchronize()
        ids, masks = _batch_get(cls.corpus, QUERY_SEQUENCES)
        draft = 8
        cls.ids = ids.reshape(-1, draft)
        cls.masks = masks.reshape(-1, draft, draft)

    def test_token_ids(self):
        np.testing.assert_array_equal(self.ids.tolist(), EXPECTED_BFS_IDS)

    def test_masks(self):
        np.testing.assert_array_equal(self.masks.tolist(), EXPECTED_BFS_MASKS)


class TestNgramCorpusProb(CustomTestCase):
    """Golden-output tests for Prob matching mode."""

    @classmethod
    def setUpClass(cls):
        cls.corpus = _make_corpus("PROB")
        cls.corpus.batch_put(SEED_SEQUENCES)
        cls.corpus.synchronize()
        ids, masks = _batch_get(cls.corpus, QUERY_SEQUENCES)
        cls.ids = ids.reshape(-1, 8)
        cls.masks = masks.reshape(-1, 8, 8)

    def test_token_ids(self):
        np.testing.assert_array_equal(self.ids.tolist(), EXPECTED_PROB_IDS)

    def test_masks(self):
        np.testing.assert_array_equal(self.masks.tolist(), EXPECTED_PROB_MASKS)


class TestNgramCorpusNoMatch(CustomTestCase):
    """Verify behavior when query has no match in the corpus."""

    def test_unmatched_query(self):
        corpus = _make_corpus("BFS")
        corpus.batch_put([[10, 20, 30, 40, 50]])
        corpus.synchronize()

        ids, masks = _batch_get(corpus, [[999, 888, 777]])
        ids_list = ids.tolist()
        self.assertEqual(ids_list[0], 777, "First token should be last context token")
        self.assertTrue(
            all(t == 0 for t in ids_list[1:]),
            "No draft tokens expected when nothing matches",
        )


class TestNgramCorpusSqueeze(CustomTestCase):
    """Verify cache eviction under memory pressure."""

    def test_eviction_preserves_recent(self):
        corpus = _make_corpus("BFS", capacity=500, max_trie_depth=6)

        old_seq = list(range(1000, 1050))
        corpus.batch_put([old_seq])
        corpus.synchronize()

        recent_seq = list(range(2000, 2050))
        corpus.batch_put([recent_seq])
        corpus.synchronize()

        ids, _ = _batch_get(corpus, [[2000, 2001, 2002]])
        ids_list = ids.tolist()
        self.assertEqual(ids_list[0], 2002, "Last context token should be first")
        self.assertIn(2003, ids_list, "Recent sequence should still be matchable")


class TestNgramCorpusLeafPaths(CustomTestCase):
    """Verify the leaf_paths_from_mask utility."""

    def test_simple_tree(self):
        corpus = _make_corpus("BFS")
        tokens = [3, 4, 44, 5, 55]
        mask = [
            [1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [1, 0, 1, 0, 0],
            [1, 1, 0, 1, 0],
            [1, 0, 1, 0, 1],
        ]
        paths = corpus.leaf_paths_from_mask(tokens, mask)

        for path in paths:
            self.assertIn(3, path, "Root token should be in every path")

        self.assertEqual(len(paths), 2, "Two leaf paths expected for a binary tree")


class TestNgramCorpusBatchConsistency(CustomTestCase):
    """Verify batch queries produce same results as individual queries."""

    def test_batch_vs_individual(self):
        corpus = _make_corpus("BFS")
        corpus.batch_put(SEED_SEQUENCES)
        corpus.synchronize()

        batch_ids, batch_masks = _batch_get(corpus, QUERY_SEQUENCES)
        draft = 8
        batch_ids = batch_ids.reshape(-1, draft)
        batch_masks = batch_masks.reshape(-1, draft, draft)

        for i, query in enumerate(QUERY_SEQUENCES):
            single_ids, single_masks = _batch_get(corpus, [query])
            single_ids = single_ids.reshape(-1, draft)
            single_masks = single_masks.reshape(-1, draft, draft)

            np.testing.assert_array_equal(
                batch_ids[i],
                single_ids[0],
                err_msg=f"Token mismatch for query {i}",
            )
            np.testing.assert_array_equal(
                batch_masks[i],
                single_masks[0],
                err_msg=f"Mask mismatch for query {i}",
            )


class TestFrequencyBoosting(CustomTestCase):
    """Verify that repeated insertions change Prob-mode selection."""

    def test_repeated_insert_promotes_token(self):
        corpus = _make_corpus(
            "PROB",
            draft_token_num=2,
            max_bfs_breadth=1,
            min_bfs_breadth=1,
            max_trie_depth=5,
        )
        corpus.batch_put([[1, 2, 3, 10, 11]])
        corpus.synchronize()

        for _ in range(10):
            corpus.batch_put([[1, 2, 3, 20, 21]])
        corpus.synchronize()

        ids, _ = _batch_get(corpus, [[1, 2, 3]])
        ids_list = ids.tolist()

        self.assertEqual(
            ids_list[1],
            20,
            f"Token 20 should be selected over 10 after frequency boost, got {ids_list}",
        )


class TestRecencyOrdering(CustomTestCase):
    """Verify that BFS mode respects LRU recency."""

    def test_most_recent_insert_selected(self):
        corpus = _make_corpus(
            "BFS",
            draft_token_num=2,
            max_bfs_breadth=1,
            min_bfs_breadth=1,
            max_trie_depth=5,
        )
        corpus.batch_put([[1, 2, 3, 10, 11]])
        corpus.synchronize()
        corpus.batch_put([[1, 2, 3, 20, 21]])
        corpus.synchronize()

        ids, _ = _batch_get(corpus, [[1, 2, 3]])
        ids_list = ids.tolist()
        self.assertEqual(
            ids_list[1],
            20,
            f"Token 20 (recent) should be selected over 10 (old), got {ids_list}",
        )


class TestLongContext(CustomTestCase):
    """Verify behavior when query context exceeds max_trie_depth."""

    def test_matches_longest_stored_suffix(self):
        corpus = _make_corpus("BFS", max_trie_depth=6, draft_token_num=4)
        corpus.batch_put([[1, 2, 3, 4, 5, 6, 7]])
        corpus.batch_put([[99, 3, 4, 5, 6, 8]])
        corpus.synchronize()

        ids, _ = _batch_get(corpus, [[2, 3, 4, 5, 6]])
        ids_list = ids.tolist()
        self.assertIn(
            7, ids_list, "Longest stored suffix should contribute a continuation"
        )
        self.assertIn(
            8,
            ids_list,
            "Shorter matching suffixes should still contribute continuations",
        )


class TestResetAndReinsert(CustomTestCase):
    """Verify that reset followed by new inserts works correctly."""

    def test_reset_then_reinsert(self):
        corpus = _make_corpus("BFS")
        corpus.batch_put([[1, 2, 3, 4, 5]])
        corpus.synchronize()

        corpus.reset()

        corpus.batch_put([[10, 20, 30, 40, 50]])
        corpus.synchronize()

        ids_old, _ = _batch_get(corpus, [[1, 2, 3]])
        ids_old_list = ids_old.tolist()
        self.assertTrue(
            all(t == 0 for t in ids_old_list[1:]),
            f"Old data should not match after reset+reinsert, got {ids_old_list}",
        )

        ids_new, _ = _batch_get(corpus, [[10, 20, 30]])
        ids_new_list = ids_new.tolist()
        self.assertEqual(ids_new_list[0], 30)
        self.assertIn(40, ids_new_list, "New data should match after reset+reinsert")


class TestSqueezeEvictsOld(CustomTestCase):
    """Verify that squeeze actually evicts old data, not just preserves recent."""

    def test_old_data_evicted(self):
        corpus = _make_corpus("BFS", capacity=150, max_trie_depth=6)

        old_seq = list(range(5000, 5030))
        corpus.batch_put([old_seq])
        corpus.synchronize()

        ids_before, _ = _batch_get(corpus, [[5000, 5001, 5002]])
        self.assertIn(
            5003,
            ids_before.tolist(),
            "Old data should match before eviction",
        )

        for i in range(5):
            new_seq = list(range(6000 + i * 30, 6000 + i * 30 + 30))
            corpus.batch_put([new_seq])
            corpus.synchronize()

        ids_after, _ = _batch_get(corpus, [[5000, 5001, 5002]])
        ids_after_list = ids_after.tolist()
        self.assertNotIn(
            5003,
            ids_after_list,
            f"Old data should be evicted after pressure, got {ids_after_list}",
        )


class TestNgramCorpusIncremental(CustomTestCase):
    """Verify the incremental matching path matches the stateless path."""

    def _assert_incremental_matches_stateless(self, match_type: str):
        corpus = _make_corpus(match_type, max_trie_depth=4, draft_token_num=4)
        corpus.batch_put([[1, 2, 3, 4, 5, 6], [9, 3, 4, 7, 8]])
        corpus.synchronize()

        req_id = f"req-{match_type.lower()}"

        steps = [
            [1, 2, 3],
            [1, 2, 3, 4],
            [1, 2, 3, 4, 5, 6],
        ]
        for full_sequence in steps:
            current_tail = full_sequence[-4:]
            inc_ids, inc_masks = _batch_get_with_state(
                corpus,
                req_id,
                current_tail,
                len(full_sequence),
            )
            full_ids, full_masks = _batch_get(corpus, [current_tail])
            np.testing.assert_array_equal(inc_ids, full_ids)
            np.testing.assert_array_equal(inc_masks, full_masks)

    def test_incremental_matches_stateless_bfs(self):
        self._assert_incremental_matches_stateless("BFS")

    def test_incremental_matches_stateless_prob(self):
        self._assert_incremental_matches_stateless("PROB")

    def test_leaf_anchor_becomes_expandable(self):
        corpus = _make_corpus("BFS", max_trie_depth=4, draft_token_num=4)
        corpus.batch_put([[1, 2, 3]])
        corpus.synchronize()

        req_id = "leaf-anchor"
        ids_before, _ = _batch_get_with_state(corpus, req_id, [2, 3], 2)
        self.assertTrue(
            all(t == 0 for t in ids_before.tolist()[1:]),
            f"Expected only the last token before extension, got {ids_before.tolist()}",
        )

        corpus.batch_put([[9, 2, 3, 4]])
        corpus.synchronize()

        inc_ids, inc_masks = _batch_get_with_state(corpus, req_id, [2, 3], 2)
        full_ids, full_masks = _batch_get(corpus, [[2, 3]])
        np.testing.assert_array_equal(inc_ids, full_ids)
        np.testing.assert_array_equal(inc_masks, full_masks)
        self.assertIn(
            4,
            inc_ids.tolist(),
            f"Expected token 4 after extension, got {inc_ids.tolist()}",
        )

    def test_temporary_lookup_does_not_register_req_state(self):
        corpus = _make_corpus("BFS", max_trie_depth=4, draft_token_num=4)
        corpus.batch_put([[1, 2, 3, 4, 5, 6], [9, 3, 4, 7, 8]])
        corpus.synchronize()

        req_id = "real-req"
        _batch_get_with_state(corpus, req_id, [1, 2, 3], 3)
        state_map_before = dict(corpus._req_id_to_state_id)

        temp_ids, temp_masks = corpus.batch_get_temporary([[3, 4]], [99])
        self.assertEqual(corpus._req_id_to_state_id, state_map_before)

        expected_ids, expected_masks = _batch_get(corpus, [[3, 4]])

        np.testing.assert_array_equal(temp_ids, expected_ids)
        np.testing.assert_array_equal(temp_masks, expected_masks)

        inc_ids, inc_masks = _batch_get_with_state(corpus, req_id, [1, 2, 3, 4], 4)
        full_ids, full_masks = _batch_get(corpus, [[1, 2, 3, 4]])
        np.testing.assert_array_equal(inc_ids, full_ids)
        np.testing.assert_array_equal(inc_masks, full_masks)

    def test_root_candidates_temporary_returns_direct_children(self):
        corpus = _make_corpus("BFS", max_trie_depth=4, draft_token_num=4)
        corpus.batch_put([[1, 2, 3, 4, 5], [9, 2, 3, 7, 8]])
        corpus.synchronize()

        req_id = "real-req"
        _batch_get_with_state(corpus, req_id, [1, 2, 3], 3)
        state_map_before = dict(corpus._req_id_to_state_id)

        candidates = corpus.batch_get_root_candidates_temporary([[2, 3]], [2], 2)

        self.assertEqual(corpus._req_id_to_state_id, state_map_before)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(set(candidates[0]), {4, 7})

    def test_root_candidates_prefer_width_before_depth(self):
        corpus = _make_corpus("BFS", max_trie_depth=6, draft_token_num=4)
        corpus.batch_put(
            [
                [1, 2, 3, 10, 11, 12],
                [1, 2, 3, 20],
                [1, 2, 3, 30],
            ]
        )
        corpus.synchronize()

        candidates = corpus.batch_get_root_candidates_temporary([[1, 2, 3]], [3], 3)

        self.assertEqual(len(candidates), 1)
        self.assertEqual(set(candidates[0]), {10, 20, 30})
        self.assertNotIn(11, candidates[0])

    def test_root_candidates_fill_from_deep_continuation(self):
        corpus = _make_corpus("BFS", max_trie_depth=6, draft_token_num=4)
        corpus.batch_put([[1, 2, 3, 10, 11, 12]])
        corpus.synchronize()

        candidates = corpus.batch_get_root_candidates_temporary([[1, 2, 3]], [3], 3)

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0][0], 10)
        self.assertEqual(set(candidates[0]), {10, 11, 12})

    def test_stale_state_rebuilds_after_eviction(self):
        corpus = _make_corpus("BFS", capacity=150, max_trie_depth=6, draft_token_num=4)
        corpus.batch_put([list(range(5000, 5030))])
        corpus.synchronize()

        req_id = "evicted"
        _batch_get_with_state(corpus, req_id, [5000, 5001, 5002], 3)

        for i in range(5):
            new_seq = list(range(6000 + i * 30, 6000 + i * 30 + 30))
            corpus.batch_put([new_seq])
            corpus.synchronize()

        inc_ids, inc_masks = _batch_get_with_state(
            corpus, req_id, [5000, 5001, 5002], 3
        )
        full_ids, full_masks = _batch_get(corpus, [[5000, 5001, 5002]])
        np.testing.assert_array_equal(inc_ids, full_ids)
        np.testing.assert_array_equal(inc_masks, full_masks)


class TestNgramCorpusPrecomputeConsistency(CustomTestCase):
    """Verify precomputed draft trees match fresh batch_get trees."""

    @staticmethod
    def _make_branchy_corpus(
        draft_token_num: int,
        max_trie_depth: int,
    ) -> tuple[NgramCorpus, list[int]]:
        corpus = _make_corpus(
            "BFS",
            max_trie_depth=max_trie_depth,
            draft_token_num=draft_token_num,
            min_bfs_breadth=1,
            max_bfs_breadth=2,
            capacity=500000,
        )
        prefix = [101, 102, 103]
        rows = []
        for root_token in range(2000, 2020):
            for branch_token in range(3000, 3012):
                rows.append(
                    prefix
                    + [
                        root_token,
                        branch_token,
                        root_token + branch_token,
                        branch_token + 100000,
                    ]
                )
        corpus.batch_put(rows)
        corpus.synchronize()
        return corpus, prefix

    @staticmethod
    def _path_cols(tree_mask: np.ndarray, node: int) -> list[int]:
        return [int(x) for x in np.nonzero(tree_mask[node])[0].tolist()]

    def _first_precomputed_bonus(
        self,
        corpus: NgramCorpus,
        base_tokens: list[int],
        base_total_len: int,
        req_draft: np.ndarray,
        req_mask: np.ndarray,
        node: int,
        path_cols: list[int],
        bonus_topk: int,
        max_trie_depth: int,
        fail_on_missing: bool = True,
    ):
        path_draft_tokens = [int(req_draft[col]) for col in path_cols if col != 0]
        check_tokens = (base_tokens + path_draft_tokens)[-max_trie_depth:]
        check_total_len = base_total_len + len(path_draft_tokens)
        candidates = corpus.batch_get_root_candidates_temporary(
            [check_tokens],
            [check_total_len],
            bonus_topk + len(req_draft),
        )[0]
        current_child_tokens = set(
            corpus.direct_child_tokens(req_draft, req_mask, node)
        )
        seen = set()
        for candidate in candidates:
            if candidate in current_child_tokens or candidate in seen:
                continue
            seen.add(candidate)
            return int(candidate), path_draft_tokens
        if not fail_on_missing:
            return None
        self.fail(
            f"Expected residual bonus candidate for node={node}, "
            f"path_cols={path_cols}, candidates={candidates}, "
            f"current_child_tokens={sorted(current_child_tokens)}"
        )

    def _find_non_root_precompute_case(
        self,
        corpus: NgramCorpus,
        base_tokens: list[int],
        base_total_len: int,
        req_draft: np.ndarray,
        req_mask: np.ndarray,
        bonus_topk: int,
        max_trie_depth: int,
    ) -> tuple[list[int], int, list[int]]:
        for node in range(1, len(req_draft)):
            if req_mask[node, node] == 0:
                continue
            path_cols = self._path_cols(req_mask, node)
            if not path_cols or path_cols[0] != 0:
                continue
            result = self._first_precomputed_bonus(
                corpus,
                base_tokens,
                base_total_len,
                req_draft,
                req_mask,
                node,
                path_cols,
                bonus_topk,
                max_trie_depth,
                fail_on_missing=False,
            )
            if result is None:
                continue
            bonus_token, path_draft_tokens = result
            return path_cols, bonus_token, path_draft_tokens
        self.fail(
            "Expected at least one non-root precompute path with a bonus candidate"
        )

    @staticmethod
    def _fill_accept_payload(
        req_idx: int,
        draft_token_num: int,
        req_draft: np.ndarray,
        path_cols: list[int],
        bonus_token: int,
        accept_tokens: np.ndarray,
        accept_lens: np.ndarray,
        accept_index: np.ndarray,
    ) -> None:
        accept_lens[req_idx] = len(path_cols)
        for slot, col in enumerate(path_cols):
            accept_index[req_idx, slot] = req_idx * draft_token_num + col
            if slot + 1 < len(path_cols):
                accept_tokens[req_idx, slot] = int(req_draft[path_cols[slot + 1]])
            else:
                accept_tokens[req_idx, slot] = bonus_token

    def test_precomputed_hit_tree_matches_fresh_batch_get(self):
        draft_token_num = 8
        max_trie_depth = 8
        bonus_topk = 3
        corpus, prefix = self._make_branchy_corpus(draft_token_num, max_trie_depth)

        bs = 2
        req_ids = ["precompute-root", "precompute-non-root"]
        base_tokens = [prefix[:] for _ in range(bs)]
        base_total_lens = [len(prefix)] * bs
        current_drafts, current_masks = corpus.batch_get(
            req_ids, base_tokens, base_total_lens
        )
        current_drafts_2d = current_drafts.reshape(bs, draft_token_num)
        current_masks_3d = current_masks.reshape(bs, draft_token_num, draft_token_num)

        root_path_cols = [0]
        root_bonus, root_path_tokens = self._first_precomputed_bonus(
            corpus,
            base_tokens[0],
            base_total_lens[0],
            current_drafts_2d[0],
            current_masks_3d[0],
            node=0,
            path_cols=root_path_cols,
            bonus_topk=bonus_topk,
            max_trie_depth=max_trie_depth,
        )
        non_root_path_cols, non_root_bonus, non_root_path_tokens = (
            self._find_non_root_precompute_case(
                corpus,
                base_tokens[1],
                base_total_lens[1],
                current_drafts_2d[1],
                current_masks_3d[1],
                bonus_topk,
                max_trie_depth,
            )
        )

        stats = corpus.precompute_drafts(
            req_ids,
            base_tokens,
            base_total_lens,
            current_drafts,
            current_masks,
            bonus_topk,
            max_trie_depth,
        )
        self.assertGreaterEqual(stats[2], bs)

        accept_tokens = np.zeros((bs, draft_token_num), dtype=np.int32)
        accept_lens = np.zeros(bs, dtype=np.int64)
        accept_index = np.full((bs, draft_token_num), -1, dtype=np.int64)
        self._fill_accept_payload(
            0,
            draft_token_num,
            current_drafts_2d[0],
            root_path_cols,
            root_bonus,
            accept_tokens,
            accept_lens,
            accept_index,
        )
        self._fill_accept_payload(
            1,
            draft_token_num,
            current_drafts_2d[1],
            non_root_path_cols,
            non_root_bonus,
            accept_tokens,
            accept_lens,
            accept_index,
        )

        fallback_tokens = [
            (base_tokens[0] + root_path_tokens + [root_bonus])[-max_trie_depth:],
            (base_tokens[1] + non_root_path_tokens + [non_root_bonus])[
                -max_trie_depth:
            ],
        ]
        fallback_total_lens = [
            base_total_lens[0] + len(root_path_tokens) + 1,
            base_total_lens[1] + len(non_root_path_tokens) + 1,
        ]

        (
            precomputed_tokens,
            precomputed_masks,
            bonus_hits,
            cache_hits,
            hit_stats,
        ) = corpus.select_precomputed_drafts(
            req_ids,
            accept_tokens.reshape(-1),
            accept_lens,
            accept_index.reshape(-1),
            fallback_tokens,
            fallback_total_lens,
        )
        self.assertEqual(hit_stats, (bs, bs, bs, bs))
        self.assertEqual(bonus_hits, [1, 1])
        self.assertEqual(cache_hits, [1, 1])

        fresh_tokens, fresh_masks = corpus.batch_get_temporary(
            fallback_tokens,
            fallback_total_lens,
        )
        debug_context = (
            f"root_path={root_path_cols}, root_bonus={root_bonus}, "
            f"non_root_path={non_root_path_cols}, non_root_bonus={non_root_bonus}, "
            f"fallback_tokens={fallback_tokens}, fallback_total_lens={fallback_total_lens}"
        )
        np.testing.assert_array_equal(
            precomputed_tokens.reshape(bs, draft_token_num),
            fresh_tokens.reshape(bs, draft_token_num),
            err_msg=debug_context,
        )
        np.testing.assert_array_equal(
            precomputed_masks.reshape(bs, draft_token_num, draft_token_num),
            fresh_masks.reshape(bs, draft_token_num, draft_token_num),
            err_msg=debug_context,
        )


class TestNgramCorpusExternalSam(CustomTestCase):
    """Verify external SAM loading and fixed-budget composition."""

    def test_external_corpus_iterator_streams_documents(self):
        corpus = _make_corpus(
            "BFS",
            draft_token_num=4,
            external_sam_budget=3,
            external_corpus_max_tokens=8,
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write(json.dumps("1 2 3 4 5"))
            f.write("\n")
            f.write(json.dumps("8 9"))
            f.write("\n")
            path = f.name
        self.addCleanup(os.remove, path)

        loaded_token_count = corpus.load_external_corpus_named(
            path,
            iter_external_corpus_chunks(path, _IntTokenizer(), max_tokens=8),
        )
        corpus.commit_external_corpus_load(path, loaded_token_count)
        # 5 doc tokens + 1 separator + 2 doc tokens = 8
        self.assertEqual(loaded_token_count, 8)

        ids, _ = _batch_get(corpus, [[1, 2, 3]])
        ids_list = ids.tolist()
        self.assertEqual(ids_list[0], 3)
        self.assertEqual(ids_list[1:3], [4, 5])

    def test_external_corpus_iterator_rejects_oversized_corpus(self):
        corpus = _make_corpus(
            "BFS",
            external_sam_budget=2,
            external_corpus_max_tokens=4,
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write(json.dumps("1 2 3"))
            f.write("\n")
            f.write(json.dumps("4 5"))
            f.write("\n")
            path = f.name
        self.addCleanup(os.remove, path)

        with self.assertRaisesRegex(ValueError, "token limit"):
            corpus.load_external_corpus_named(
                path,
                iter_external_corpus_chunks(path, _IntTokenizer(), max_tokens=4),
            )

    def test_external_sam_respects_document_boundaries(self):
        corpus = _make_corpus(
            "BFS",
            draft_token_num=4,
            external_sam_budget=3,
            external_corpus_documents=[[1, 2, 3], [4, 5, 6]],
        )

        ids, _ = _batch_get(corpus, [[2, 3]])
        ids_list = ids.tolist()
        self.assertEqual(ids_list[0], 3)
        self.assertTrue(all(token == 0 for token in ids_list[1:]), ids_list)

    def test_external_sam_adds_distinct_root_branch(self):
        corpus = _make_corpus(
            "BFS",
            draft_token_num=6,
            external_sam_budget=2,
            external_corpus_documents=[[1, 2, 3, 20, 21]],
        )
        corpus.batch_put([[1, 2, 3, 10, 11]])
        corpus.synchronize()

        ids, masks = _batch_get(corpus, [[1, 2, 3]])
        leaf_paths = corpus.leaf_paths_from_mask(
            ids.tolist(), masks.reshape(6, 6).tolist()
        )
        self.assertIn([3, 10, 11], leaf_paths)
        self.assertIn([3, 20, 21], leaf_paths)

    def test_external_sam_prob_prefers_frequent_continuation(self):
        corpus = _make_corpus(
            "PROB",
            draft_token_num=2,
            min_bfs_breadth=1,
            max_bfs_breadth=1,
            external_sam_budget=1,
            external_corpus_documents=[
                [1, 2, 3, 10],
                [1, 2, 3, 20],
                [1, 2, 3, 20],
                [1, 2, 3, 20],
            ],
        )

        ids, _ = _batch_get(corpus, [[1, 2, 3]])
        self.assertEqual(ids.tolist(), [3, 20])


class TestNgramCorpusMatchBenchmark(CustomTestCase):
    """Benchmark incremental advance vs full rebuild in match()."""

    def test_incremental_faster_than_rebuild(self):
        """Incremental advance (O(D) per token) should be faster than rebuild (O(D^2))."""
        import time

        max_trie_depth = 18
        draft_token_num = 8
        corpus = _make_corpus(
            "BFS",
            max_trie_depth=max_trie_depth,
            draft_token_num=draft_token_num,
            capacity=500000,
        )

        # Seed the trie with diverse sequences so suffix matching is non-trivial.
        seed_data = [list(range(i, i + 50)) for i in range(0, 5000, 50)]
        corpus.batch_put(seed_data)
        corpus.synchronize()

        num_steps = 500
        base_seq = list(range(1, max_trie_depth + 1))

        # --- Incremental path: same req_id, total_len grows by 1 each step ---
        req_id = "bench-incremental"
        # Warm up the state with the initial context.
        _batch_get_with_state(corpus, req_id, base_seq, len(base_seq))

        start = time.perf_counter()
        for step in range(num_steps):
            total_len = len(base_seq) + step + 1
            new_token = (step + max_trie_depth + 1) % 5000
            tail = (base_seq + [new_token])[-max_trie_depth:]
            base_seq = tail
            _batch_get_with_state(corpus, req_id, tail, total_len)
        incremental_us = (time.perf_counter() - start) / num_steps * 1e6

        # --- Rebuild path: unique req_id each call forces fresh state ---
        base_seq = list(range(1, max_trie_depth + 1))
        start = time.perf_counter()
        for step in range(num_steps):
            new_token = (step + max_trie_depth + 1) % 5000
            tail = (base_seq + [new_token])[-max_trie_depth:]
            base_seq = tail
            _batch_get(corpus, [tail])
        rebuild_us = (time.perf_counter() - start) / num_steps * 1e6

        print(
            f"\n  Incremental: {incremental_us:.1f} us/step"
            f"\n  Rebuild:     {rebuild_us:.1f} us/step"
            f"\n  Speedup:     {rebuild_us / incremental_us:.2f}x"
        )

        # The incremental path should be at least as fast; allow a small margin
        # for noise. With D=12 the theoretical speedup is ~12x (D^2/D).
        self.assertLess(
            incremental_us,
            rebuild_us * 1.1,
            f"Incremental ({incremental_us:.1f} us) should not be slower than "
            f"rebuild ({rebuild_us:.1f} us)",
        )


@unittest.skipUnless(
    os.getenv("RUN_NGRAM_PRECOMPUTE_PERF_TEST") == "1",
    "Set RUN_NGRAM_PRECOMPUTE_PERF_TEST=1 to run the manual ngram precompute perf test.",
)
class TestNgramCorpusPrecomputePerf(CustomTestCase):
    """Manual timing for batch_get vs C++ precomputed draft selection."""

    @staticmethod
    def _parse_int_list_env(name: str, default: list[int]) -> list[int]:
        raw = os.getenv(name)
        if not raw:
            return default
        return [int(piece.strip()) for piece in raw.split(",") if piece.strip()]

    @staticmethod
    def _avg_ms(fn, repeats: int):
        import time

        last = None
        start = time.perf_counter()
        for _ in range(repeats):
            last = fn()
        return (time.perf_counter() - start) * 1000.0 / repeats, last

    @staticmethod
    def _make_perf_corpus(draft_token_num: int, max_trie_depth: int):
        corpus = _make_corpus(
            "BFS",
            max_trie_depth=max_trie_depth,
            draft_token_num=draft_token_num,
            min_bfs_breadth=1,
            max_bfs_breadth=draft_token_num,
            capacity=2000000,
        )
        prefix = [101, 102, 103]
        rows = []
        for round_idx in range(32):
            for child in range(2000, 2080):
                rows.append(
                    prefix
                    + [
                        child,
                        child + 100000,
                        child + 200000,
                        round_idx,
                    ]
                )
        corpus.batch_put(rows)
        corpus.synchronize()
        return corpus

    def _root_residual_bonus_tokens(
        self,
        corpus: NgramCorpus,
        base_tokens: list[list[int]],
        total_lens: list[int],
        draft_tokens: np.ndarray,
        tree_mask: np.ndarray,
        draft_token_num: int,
    ) -> list[int]:
        candidates_per_req = corpus.batch_get_root_candidates_temporary(
            base_tokens,
            total_lens,
            draft_token_num * 2,
        )
        drafts_2d = draft_tokens.reshape(len(base_tokens), draft_token_num)
        masks_3d = tree_mask.reshape(len(base_tokens), draft_token_num, draft_token_num)
        bonus_tokens = []
        for i, candidates in enumerate(candidates_per_req):
            direct_children = set(
                corpus.direct_child_tokens(drafts_2d[i], masks_3d[i], parent=0)
            )
            residual = next(
                (token for token in candidates if token not in direct_children),
                None,
            )
            self.assertIsNotNone(
                residual,
                "Perf corpus should expose residual root candidates for cache hits",
            )
            bonus_tokens.append(int(residual))
        return bonus_tokens

    @staticmethod
    def _build_select_payload(
        base_tokens: list[list[int]],
        total_lens: list[int],
        root_bonus_tokens: list[int],
        hit_count: int,
        draft_token_num: int,
        max_trie_depth: int,
    ):
        bs = len(base_tokens)
        accept_tokens = np.zeros((bs, draft_token_num), dtype=np.int32)
        accept_lens = np.ones(bs, dtype=np.int64)
        accept_index = np.full((bs, draft_token_num), -1, dtype=np.int64)
        fallback_tokens = []
        fallback_total_lens = []
        for i in range(bs):
            if i < hit_count:
                bonus_token = root_bonus_tokens[i]
            else:
                bonus_token = 900000000 + i
            accept_tokens[i, 0] = bonus_token
            accept_index[i, 0] = i * draft_token_num
            fallback_tokens.append((base_tokens[i] + [bonus_token])[-max_trie_depth:])
            fallback_total_lens.append(total_lens[i] + 1)

        return (
            accept_tokens.reshape(-1),
            accept_lens,
            accept_index.reshape(-1),
            fallback_tokens,
            fallback_total_lens,
        )

    def test_batch_get_vs_precomputed_select_perf(self):
        draft_token_num = int(os.getenv("NGRAM_PRECOMPUTE_PERF_DRAFT_NUM", "12"))
        max_trie_depth = int(os.getenv("NGRAM_PRECOMPUTE_PERF_MAX_DEPTH", "18"))
        repeats = int(os.getenv("NGRAM_PRECOMPUTE_PERF_REPEATS", "20"))
        precompute_repeats = int(os.getenv("NGRAM_PRECOMPUTE_PERF_PRE_REPEATS", "5"))
        batch_sizes = self._parse_int_list_env(
            "NGRAM_PRECOMPUTE_PERF_BATCH_SIZES",
            [1, 8, 32, 128],
        )

        corpus = self._make_perf_corpus(draft_token_num, max_trie_depth)
        prefix = [101, 102, 103]

        print(
            "\nNgram precompute perf "
            f"(draft={draft_token_num}, max_depth={max_trie_depth}, "
            f"select_repeats={repeats}, precompute_repeats={precompute_repeats})"
        )
        for bs in batch_sizes:
            req_ids = [f"precompute-perf-bs{bs}-{i}" for i in range(bs)]
            base_tokens = [prefix[:] for _ in range(bs)]
            total_lens = [len(prefix)] * bs

            batch_get_ms, batch_result = self._avg_ms(
                lambda: corpus.batch_get(req_ids, base_tokens, total_lens),
                repeats,
            )
            draft_tokens, tree_mask = batch_result
            root_bonus_tokens = self._root_residual_bonus_tokens(
                corpus,
                base_tokens,
                total_lens,
                draft_tokens,
                tree_mask,
                draft_token_num,
            )

            precompute_ms, precompute_stats = self._avg_ms(
                lambda: corpus.precompute_drafts(
                    req_ids,
                    base_tokens,
                    total_lens,
                    draft_tokens,
                    tree_mask,
                    draft_token_num,
                    max_trie_depth,
                ),
                precompute_repeats,
            )

            hit_counts = sorted({0, bs // 2, bs})
            select_parts = []
            for hit_count in hit_counts:
                (
                    accept_tokens,
                    accept_lens,
                    accept_index,
                    fallback_tokens,
                    fallback_total_lens,
                ) = self._build_select_payload(
                    base_tokens,
                    total_lens,
                    root_bonus_tokens,
                    hit_count,
                    draft_token_num,
                    max_trie_depth,
                )
                select_ms, select_result = self._avg_ms(
                    lambda: corpus.select_precomputed_drafts(
                        req_ids,
                        accept_tokens,
                        accept_lens,
                        accept_index,
                        fallback_tokens,
                        fallback_total_lens,
                    ),
                    repeats,
                )
                out_tokens, out_mask, _, _, stats = select_result
                self.assertEqual(out_tokens.shape[0], bs * draft_token_num)
                self.assertEqual(
                    out_mask.shape[0], bs * draft_token_num * draft_token_num
                )
                self.assertEqual(stats[2], hit_count)
                select_parts.append(
                    f"hit={hit_count}/{bs}: {select_ms:.3f} ms "
                    f"(bonus={stats[0]}/{stats[1]}, cache={stats[2]}/{stats[3]})"
                )

            print(
                f"  bs={bs:4d} batch_get={batch_get_ms:.3f} ms "
                f"precompute={precompute_ms:.3f} ms "
                f"(paths={precompute_stats[0]}, phase2={precompute_stats[1]}, "
                f"cache={precompute_stats[2]}) | " + " | ".join(select_parts)
            )


class TestNgramCorpusMultiSam(CustomTestCase):
    """Verify multi-SAM add/remove/list and budget splitting."""

    def test_multi_sam_candidates(self):
        corpus = _make_corpus("BFS", draft_token_num=6, external_sam_budget=4)
        loaded_token_count = corpus.load_external_corpus_named("a", [[1, 2, 3, 10, 11]])
        corpus.commit_external_corpus_load("a", loaded_token_count)
        loaded_token_count = corpus.load_external_corpus_named("b", [[1, 2, 3, 20, 21]])
        corpus.commit_external_corpus_load("b", loaded_token_count)

        ids, masks = _batch_get(corpus, [[1, 2, 3]])
        leaf_paths = corpus.leaf_paths_from_mask(
            ids.tolist(), masks.reshape(6, 6).tolist()
        )
        # Both SAMs should contribute candidates
        self.assertIn([3, 10, 11], leaf_paths)
        self.assertIn([3, 20, 21], leaf_paths)

    def test_remove_reduces_candidates(self):
        corpus = _make_corpus("BFS", draft_token_num=6, external_sam_budget=4)
        loaded_token_count = corpus.load_external_corpus_named("a", [[1, 2, 3, 10, 11]])
        corpus.commit_external_corpus_load("a", loaded_token_count)
        loaded_token_count = corpus.load_external_corpus_named("b", [[1, 2, 3, 20, 21]])
        corpus.commit_external_corpus_load("b", loaded_token_count)

        corpus.remove_external_corpus("b")

        ids, masks = _batch_get(corpus, [[1, 2, 3]])
        leaf_paths = corpus.leaf_paths_from_mask(
            ids.tolist(), masks.reshape(6, 6).tolist()
        )
        self.assertIn([3, 10, 11], leaf_paths)
        self.assertNotIn([3, 20, 21], leaf_paths)

    def test_remove_frees_token_budget(self):
        """Removing a corpus should free its tokens from the total budget."""
        corpus = _make_corpus(
            "BFS",
            draft_token_num=4,
            external_sam_budget=3,
            external_corpus_max_tokens=10,
        )
        loaded_token_count = corpus.load_external_corpus_named("a", [[1, 2, 3, 4, 5]])
        corpus.commit_external_corpus_load("a", loaded_token_count)
        loaded_token_count = corpus.load_external_corpus_named(
            "b", [[10, 20, 30, 40, 50]]
        )
        corpus.commit_external_corpus_load("b", loaded_token_count)
        self.assertEqual(corpus.remaining_token_budget, 0)

        corpus.remove_external_corpus("a")
        self.assertEqual(corpus.remaining_token_budget, 5)

        # Now there's room for a new corpus.
        loaded_token_count = corpus.load_external_corpus_named("c", [[100, 200, 300]])
        corpus.commit_external_corpus_load("c", loaded_token_count)
        self.assertEqual(sorted(corpus.list_external_corpora().keys()), ["b", "c"])

    def test_duplicate_corpus_id_is_rejected(self):
        """Adding a duplicate corpus_id should fail without replacing the original corpus."""
        corpus = _make_corpus(
            "BFS",
            draft_token_num=4,
            external_sam_budget=3,
            external_corpus_max_tokens=10,
        )
        loaded_token_count = corpus.load_external_corpus_named("a", [[1, 2, 3, 4, 5]])
        corpus.commit_external_corpus_load("a", loaded_token_count)
        with self.assertRaisesRegex(ValueError, "already exists"):
            corpus.load_external_corpus_named("a", [[10, 20, 30]])

        self.assertEqual(corpus.remaining_token_budget, 5)
        self.assertEqual(list(corpus.list_external_corpora().keys()), ["a"])

        # The original corpus must still be usable for matching.
        ids, masks = _batch_get(corpus, [[1, 2, 3]])
        leaf_paths = corpus.leaf_paths_from_mask(
            ids.tolist(), masks.reshape(4, 4).tolist()
        )
        self.assertTrue(
            any(4 in path or 5 in path for path in leaf_paths),
            f"Expected tokens from corpus 'a' in {leaf_paths}",
        )

    def test_error_on_load_preserves_existing_corpora(self):
        """A failed load must not wipe previously loaded corpora (staging-only cleanup)."""
        corpus = _make_corpus(
            "BFS",
            draft_token_num=4,
            external_sam_budget=3,
            external_corpus_max_tokens=10,
        )
        loaded_token_count = corpus.load_external_corpus_named("a", [[1, 2, 3, 4, 5]])
        corpus.commit_external_corpus_load("a", loaded_token_count)

        # Force an error by exceeding the budget.
        with self.assertRaises(ValueError):
            corpus.load_external_corpus_named("b", [[10, 20, 30, 40, 50, 60]])

        self.assertEqual(list(corpus.list_external_corpora().keys()), ["a"])
        self.assertEqual(corpus.remaining_token_budget, 5)

        # "a" must still be usable for matching.
        ids, masks = _batch_get(corpus, [[1, 2, 3]])
        leaf_paths = corpus.leaf_paths_from_mask(
            ids.tolist(), masks.reshape(4, 4).tolist()
        )
        # Should still find continuations from corpus "a".
        self.assertTrue(
            any(4 in path or 5 in path for path in leaf_paths),
            f"Expected tokens from corpus 'a' in {leaf_paths}",
        )


if __name__ == "__main__":
    unittest.main(verbosity=3)
