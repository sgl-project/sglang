import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from sglang.srt.mem_cache.allocation import alloc_for_spec_decode
from sglang.srt.mem_cache.allocation_sizing import (
    decode_alloc_targets,
    get_req_to_token_row_width,
)
from sglang.srt.runtime_context import get_schedule, get_spec, reset_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_registry import _REGISTRY, CustomSpecAlgo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import setup_allocator_context

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# (algorithm, num_steps, topk, num_draft_tokens); None is non-speculative decode.
_DECODE_CONFIGS = [
    (None, None, None, None),
    ("EAGLE", 3, 1, 4),
    ("EAGLE", 5, 8, 64),
    ("NGRAM", 1, 8, 16),
    ("UNO", 1, 1, 8),
]


class TestRowHoldsDecodeAllocation(CustomTestCase):
    def setUp(self):
        super().setUp()
        setup_allocator_context()
        self.addCleanup(reset_context)

    def test_decode_allocation_fits_the_row(self):
        for algorithm, steps, topk, draft in _DECODE_CONFIGS:
            for page_size in (1, 16, 64):
                with (
                    self.subTest(
                        algorithm=algorithm,
                        steps=steps,
                        topk=topk,
                        draft=draft,
                        page_size=page_size,
                    ),
                    get_spec().override(
                        speculative_algorithm=algorithm,
                        speculative_num_steps=steps,
                        speculative_eagle_topk=topk,
                        speculative_num_draft_tokens=draft,
                    ),
                    get_schedule().override(page_size=page_size),
                ):
                    # A request at the context length, at every page phase of it.
                    context_lens = range(1000, 1000 + page_size)
                    reqs = [
                        SimpleNamespace(
                            kv=SimpleNamespace(
                                kv_committed_len=context_len,
                                kv_allocated_len=context_len,
                            )
                        )
                        for context_len in context_lens
                    ]
                    _, target_lens, _ = decode_alloc_targets(reqs, page_size=page_size)
                    for context_len, target_len in zip(context_lens, target_lens):
                        self.assertLessEqual(
                            target_len, get_req_to_token_row_width(context_len)
                        )


class TestAlgorithmRowHeadroom(CustomTestCase):
    """A plugin algorithm that writes further past the committed length than
    the decode allocation runs ahead raises the row's headroom
    (``req_to_token_extra_len``); the default headroom is the floor."""

    def setUp(self):
        super().setUp()
        setup_allocator_context()
        self.addCleanup(reset_context)
        saved = dict(_REGISTRY)
        self.addCleanup(lambda: (_REGISTRY.clear(), _REGISTRY.update(saved)))
        seen = self.seen_page_sizes = []

        class _WideDraft(CustomSpecAlgo):
            extra = 0

            def req_to_token_extra_len(self, page_size: int) -> int:
                seen.append(page_size)
                return self.extra

        @SpeculativeAlgorithm.register("MY_WIDE_DRAFT", spec_class=_WideDraft)
        def _factory(server_args):
            return MagicMock

        self.algo = SpeculativeAlgorithm.from_string("MY_WIDE_DRAFT")

    def _row_width(self, context_len: int, *, extra: int, page_size: int = 1) -> int:
        self.algo.extra = extra
        with (
            get_spec().override(
                speculative_algorithm="MY_WIDE_DRAFT",
                speculative_num_steps=3,
                speculative_eagle_topk=1,
                speculative_num_draft_tokens=4,
            ),
            get_schedule().override(page_size=page_size),
        ):
            return get_req_to_token_row_width(context_len)

    def test_algorithm_raises_the_headroom_but_never_lowers_it(self):
        default = self._row_width(1000, extra=0)
        self.assertGreater(default, 1000)
        self.assertEqual(self._row_width(1000, extra=1), default)
        self.assertEqual(self._row_width(1000, extra=default - 1000), default)
        self.assertEqual(self._row_width(1000, extra=500), 1500)

    def test_algorithm_is_asked_with_the_allocation_page_size(self):
        self._row_width(1000, extra=0, page_size=16)
        self.assertEqual(self.seen_page_sizes[-1], 16)

    def test_builtins_keep_the_default_headroom(self):
        with (
            get_spec().override(
                speculative_algorithm="EAGLE",
                speculative_num_steps=3,
                speculative_eagle_topk=1,
                speculative_num_draft_tokens=4,
            ),
            get_schedule().override(page_size=1),
        ):
            # Twice one decode step's write (the overlap commit lag).
            self.assertEqual(get_req_to_token_row_width(1000), 1000 + 2 * 4)


class TestSpecDecodeAllocationRowGuard(CustomTestCase):
    def _alloc(self, tree_cache, req_to_token, *, nxt_kv_len: int, num_needed: int):
        alloc_for_spec_decode(
            tree_cache,
            SimpleNamespace(req_to_token=req_to_token, row_width=req_to_token.shape[1]),
            reqs=[SimpleNamespace(kv=MagicMock())],
            req_pool_indices=torch.tensor([0]),
            cur_kv_lens=torch.tensor([0]),
            cur_kv_lens_cpu=torch.tensor([0]),
            nxt_kv_lens=torch.tensor([nxt_kv_len]),
            nxt_kv_lens_cpu=torch.tensor([nxt_kv_len]),
            num_needed_tokens=num_needed,
        )

    def test_allocation_past_the_row_raises_before_allocating(self):
        tree_cache = MagicMock()
        req_to_token = torch.zeros((2, 8), dtype=torch.int32)
        # Filling the row exactly is legal.
        self._alloc(tree_cache, req_to_token, nxt_kv_len=8, num_needed=0)
        with self.assertRaisesRegex(RuntimeError, "row width"):
            self._alloc(tree_cache, req_to_token, nxt_kv_len=9, num_needed=9)
        self.assertEqual(tree_cache.mock_calls, [])
        self.assertEqual(int(req_to_token.count_nonzero()), 0)


if __name__ == "__main__":
    unittest.main()
