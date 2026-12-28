"""A static pool's storage tells the KV pool which request rows it handed out, at the
next forward.

The pool resets what it keeps per request row there: after the previous owner's
last forward, which may still be in flight when the row changes hands, and before
the new owner's first. A retraction backup tells the pool the requests whose pages
it is about to copy.
"""

import unittest
from types import SimpleNamespace

from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.common import backup_kv_cache
from sglang.srt.mem_cache.memory_pool import KVCache, ReqToTokenPool
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage, kv_storage_of
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Pool:
    """Keeps the rows the storage told the KV pool about, call by call."""

    def __init__(self):
        self.told = []

    def reset_request_rows(self, rows):
        self.told.append(list(rows))

    def prepare_backup(self, reqs):
        self.told.append(list(reqs))


def _table():
    return ReqToTokenPool(size=4, row_width=8, device="cpu", enable_memory_saver=False)


def _storage():
    pool = _Pool()
    allocator = SimpleNamespace(storage=None, state=None, get_kvcache=lambda: pool)
    return StaticKVStorage(_table(), allocator), allocator, pool


def _req(rid):
    return FakeReq(rid=rid, kv=ReqKvInfo())


class TestStaticStorageRowResets(CustomTestCase):
    def test_handed_out_rows_are_reset_at_the_next_forward_and_once(self):
        storage, _, pool = _storage()
        rows = storage.acquire([_req("first"), _req("second")])
        self.assertEqual(pool.told, [], "nothing happens before a forward")

        storage.reset_new_rows()
        self.assertEqual(pool.told, [sorted(rows)])
        storage.reset_new_rows()
        self.assertEqual(len(pool.told), 1)

    def test_a_reused_row_is_reset_again_for_its_new_request(self):
        """A request finishes or is aborted and its row goes to another one: the
        pool hears of the row again, at the forward after the hand-out."""
        storage, _, pool = _storage()
        first, kept, second = _req("first"), _req("kept"), _req("second")
        row, _ = storage.acquire([first, kept])
        storage.reset_new_rows()
        storage.release_row(first)
        self.assertEqual(len(pool.told), 1, "a release resets nothing")
        self.assertEqual(storage.acquire([second]), [row])

        storage.reset_new_rows()
        self.assertEqual(pool.told[1:], [[row]])

    def test_pending_resets_survive_a_storage_over_another_request_table(self):
        """`kv_storage_of` builds a new storage when the request table changes
        and keeps what the old one had pending."""
        storage, allocator, pool = _storage()
        allocator._static_kv_storage = storage
        (row,) = storage.acquire([_req("waiting")])

        swapped = kv_storage_of(_table(), allocator)
        self.assertIsNot(swapped, storage)
        swapped.reset_new_rows()
        self.assertEqual(pool.told, [[row]])

    def test_a_pool_without_request_row_state_ignores_the_call(self):
        self.assertIsNone(KVCache.reset_request_rows(object(), [1, 2]))


class TestRetractionBackup(CustomTestCase):
    def test_a_pending_result_prevents_either_snapshot(self):
        pool = _Pool()
        allocator = SimpleNamespace(state=None, get_kvcache=lambda: pool)
        req = _req("pending")
        req.inflight_steps = 1
        for backend in ("cpu_tensor", "host_pool"):
            with (
                self.subTest(backend=backend),
                self.assertRaisesRegex(AssertionError, "pending result"),
            ):
                backup_kv_cache(req, None, _table(), allocator, backend)

    def test_a_host_pool_backup_tells_the_pool_before_it_copies_the_pages(self):
        pool, calls = _Pool(), []
        pool.prepare_backup = lambda reqs: calls.append(list(reqs))
        allocator = SimpleNamespace(state=None, get_kvcache=lambda: pool)
        cache = SimpleNamespace(
            backup_kv_cache=lambda backed_up: calls.append("copy") or "backup"
        )
        req = _req("retracted")
        req.seqlen = 9
        self.assertTrue(backup_kv_cache(req, cache, _table(), allocator, "host_pool"))
        self.assertEqual(calls, [[req], "copy"])
        self.assertEqual(req.kv.retraction_backup, "backup")
        # No other backend copies pages.
        self.assertFalse(backup_kv_cache(req, cache, _table(), allocator, "none"))
        self.assertEqual(len(calls), 2)

    def test_a_pool_without_request_row_state_ignores_the_call(self):
        self.assertIsNone(KVCache.prepare_backup(object(), [_req("any")]))


if __name__ == "__main__":
    unittest.main()
