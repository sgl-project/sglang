"""Linker option draft_tail_tokens: draft KV kept in the store for the last
window of a prompt only (the store and direct-linker side; the owned-load side
is in test_unified_cache_linker_owned.py)."""

import json
import tempfile
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    MooncakeDirectLinker,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.srt.mem_cache.unified_cache.draft_store_tail import (
    DraftStoreTail,
    check_draft_tail_tokens,
    draft_sliding_window,
)
from sglang.srt.mem_cache.unified_cache.linker_config import parse_linker_load_options
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE = 2
KEYS = ["a", "b", "c"]


def _store(present, kv_pages=3):
    """A MooncakeStore whose pool objects are the names in ``present``."""
    store = MooncakeStore.__new__(MooncakeStore)
    store.use_probe_key = False
    store.mem_pool_host = SimpleNamespace(kv_buffer=object())
    store.tail_pools = (PoolName.DRAFT,)
    store.asked = []
    store.batch_exists = lambda keys, extra_info=None: kv_pages
    store._get_hybrid_page_component_keys = lambda keys, transfer: (
        [f"{key}_{transfer.name}" for key in keys],
        1,
    )
    store._tag_keys = lambda keys: keys
    store.request_context = lambda **kwargs: nullcontext()
    store._request_context_from_extra_info = lambda extra_info: {}

    def exist(keys, prepared, pages, probe):
        store.asked.extend(keys)
        return [int(key in present) for key in keys]

    store._batch_exist_pool_pages = exist
    return store


def _draft(tail_from):
    return PoolTransfer(
        name=PoolName.DRAFT,
        keys=list(KEYS),
        hit_policy=PoolHitPolicy.ALL_PAGES,
        tail_from=tail_from,
    )


class TestDraftStoreTail(CustomTestCase):
    def test_tail_window_in_pages(self):
        tail = DraftStoreTail(4096, 128)
        self.assertEqual(tail.first_page(1000), 0)
        self.assertEqual(tail.first_page(4096 + 127), 0)
        self.assertEqual(tail.first_page(4096 + 128), 1)
        # A span of 10 pages starting at token 1280 (page 10), prompt 10,000:
        # the window starts in page 46, past the span.
        self.assertEqual(tail.tail_from(10000, 1280, 10), 10)
        self.assertEqual(tail.tail_from(6000, 1280, 10), 4)
        self.assertEqual(tail.tail_from(3000, 1280, 10), 0)
        # No prompt length: every page needs its draft KV.
        self.assertEqual(tail.tail_from(None, 1280, 10), 0)

    def test_pages_read_without_draft_are_remembered_until_computed(self):
        tail = DraftStoreTail(4096, 128)
        tail.mark_loaded([7, 8, 9], 2)
        self.assertEqual(tail.missing, {7, 8})
        self.assertEqual(tail.first_missing([9, 8, 7]), 1)
        self.assertIsNone(tail.first_missing([9, 10]))
        tail.mark_computed([8])
        tail.mark_loaded([7], 0)
        self.assertEqual(tail.missing, set())

    def test_draft_window_is_read_from_the_draft_config(self):
        with tempfile.TemporaryDirectory() as path:
            self.assertIsNone(draft_sliding_window(path))
            with open(f"{path}/config.json", "w") as f:
                json.dump({"text_config": {"sliding_window": 4096}}, f)
            self.assertEqual(draft_sliding_window(path), 4096)
        self.assertIsNone(draft_sliding_window(None))

    def test_tail_is_checked_against_the_configured_draft_model(self):
        with tempfile.TemporaryDirectory() as path:
            with open(f"{path}/config.json", "w") as f:
                json.dump({"text_config": {"sliding_window": 4096}}, f)
            with get_context().override_server_args(speculative_draft_model_path=path):
                self.assertEqual(check_draft_tail_tokens(4096), 4096)
                with self.assertRaisesRegex(ValueError, "sliding window of 4096"):
                    check_draft_tail_tokens(2048)
        # No window to compare with: said in the log, not passed over silently.
        with get_context().override_server_args(speculative_draft_model_path=None):
            with self.assertLogs(level="WARNING") as logs:
                self.assertIsNone(check_draft_tail_tokens(4096))
        self.assertIn("not checked", logs.output[0])

    def test_switch_is_validated(self):
        _, _, _, backend = parse_linker_load_options(
            {"load_mode": "owned", "draft_tail_tokens": 4096}
        )
        self.assertEqual(backend, {"draft_tail_tokens": 4096})
        for mode in ({}, {"load_mode": "prefetch"}, {"load_mode": "layer_wise"}):
            with self.assertRaisesRegex(ValueError, "needs load_mode 'owned'"):
                parse_linker_load_options({**mode, "draft_tail_tokens": 4096})
        for bad in (True, -1, "4096"):
            with self.assertRaisesRegex(ValueError, "non-negative integer"):
                parse_linker_load_options(
                    {"load_mode": "owned", "draft_tail_tokens": bad}
                )
        # Off: the option leaves the other modes alone.
        parse_linker_load_options({"load_mode": "prefetch", "draft_tail_tokens": 0})


class TestDraftTailLookup(CustomTestCase):
    """batch_exists_v2 asks a tail-only pool about its tail pages only."""

    def test_hit_needs_the_draft_of_tail_pages_only(self):
        store = _store({"b_draft", "c_draft"})
        result = store.batch_exists_v2(KEYS, [_draft(1)])
        self.assertEqual(result.restorable_prefix_pages, [1, 2, 3])
        # The draft of the page before the tail was not asked about.
        self.assertEqual(store.asked, ["b_draft", "c_draft"])

    def test_a_window_that_reaches_further_back_cannot_use_the_hit(self):
        store = _store({"b_draft", "c_draft"})
        self.assertEqual(
            store.batch_exists_v2(KEYS, [_draft(0)]).restorable_prefix_pages, []
        )
        # No tail on the query: every page's draft is required.
        self.assertEqual(
            store.batch_exists_v2(KEYS, [_draft(None)]).restorable_prefix_pages, []
        )

    def test_a_missing_tail_page_cuts_the_hit_back_to_it(self):
        store = _store({"b_draft"})
        self.assertEqual(
            store.batch_exists_v2(KEYS, [_draft(1)]).restorable_prefix_pages, [1, 2]
        )

    def test_tail_past_the_pages_asks_nothing(self):
        store = _store(set())
        self.assertEqual(
            store.batch_exists_v2(KEYS, [_draft(5)]).restorable_prefix_pages,
            [1, 2, 3],
        )
        self.assertEqual(store.asked, [])

    def test_other_pools_are_asked_about_every_page(self):
        store = _store({"a_draft", "b_draft", "c_draft"})
        store.tail_pools = ()
        store.batch_exists_v2(KEYS, [_draft(2)])
        self.assertEqual(store.asked, ["a_draft", "b_draft", "c_draft"])


class TestDraftTailTransfers(CustomTestCase):
    """Reads and writes carry a tail-only pool's tail pages only."""

    def _linker(self, on=True):
        linker = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
        linker.draft_tail = DraftStoreTail(2 * PAGE, PAGE) if on else None
        linker.storage = SimpleNamespace(tail_pools=(PoolName.DRAFT,) if on else ())
        return linker

    def _transfers(self, tail_from):
        rows = torch.arange(len(KEYS) * PAGE)
        return [
            PoolTransfer(name=PoolName.KV, keys=list(KEYS), host_indices=rows),
            PoolTransfer(
                name=PoolName.DRAFT,
                keys=list(KEYS),
                host_indices=rows + 100,
                tail_from=tail_from,
            ),
        ]

    def test_draft_transfer_is_cut_to_its_tail(self):
        kv, draft = self._linker()._tail_only(self._transfers(1))
        self.assertEqual(kv.keys, KEYS)
        self.assertEqual(draft.keys, ["b", "c"])
        self.assertEqual(draft.host_indices.tolist(), [102, 103, 104, 105])
        self.assertEqual(draft.tail_from, 0)

    def test_no_draft_transfer_when_the_tail_starts_past_the_pages(self):
        kept = self._linker()._tail_only(self._transfers(3))
        self.assertEqual([t.name for t in kept], [PoolName.KV])

    def test_read_or_write_without_a_tail_is_refused(self):
        with self.assertRaisesRegex(ValueError, "has no tail"):
            self._linker()._tail_only(self._transfers(None))

    def test_off_leaves_the_transfers_alone(self):
        transfers = self._transfers(None)
        self.assertIs(self._linker(on=False)._tail_only(transfers), transfers)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
