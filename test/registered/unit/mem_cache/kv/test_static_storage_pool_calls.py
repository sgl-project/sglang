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


class TestStaticStorageBatchAcquire(CustomTestCase):
    """Verify fast-path batch acquire preserves ordering, rollback, and aliasing safety."""

    def test_sizes_fresh_reuse_and_mixed_batches(self):
        for size in (0, 1, 128, 512):
            pool = _Pool()
            table = ReqToTokenPool(
                size=max(16, size * 2),
                row_width=4,
                device="cpu",
                enable_memory_saver=False,
            )
            allocator = SimpleNamespace(
                storage=None, state=None, get_kvcache=lambda: pool
            )
            storage = StaticKVStorage(table, allocator)
            reqs = [_req(f"r{i}") for i in range(size)]
            rows = storage.acquire(reqs)
            expected = (
                list(range(table.size - size + 1, table.size + 1)) if size else []
            )
            self.assertEqual(rows, expected)
            storage.reset_new_rows()
            if size:
                self.assertEqual(pool.told, [sorted(rows)])
            else:
                self.assertEqual(pool.told, [])
            for req in reqs:
                req.kv.kv_allocated_len = 4
            reused = storage.acquire(reqs)
            self.assertEqual(reused, rows)
            storage.reset_new_rows()
            self.assertEqual(len(pool.told), 1 if size else 0)
            if size >= 2:
                fresh = [_req("f0")]
                mixed = [reqs[0], fresh[0], reqs[-1]]
                gen_before = table.req_generation[reqs[0].kv.req_pool_idx].item()
                m_rows = storage.acquire(mixed)
                self.assertEqual(m_rows[0], reqs[0].kv.req_pool_idx)
                self.assertEqual(m_rows[2], reqs[-1].kv.req_pool_idx)
                self.assertEqual(
                    table.req_generation[reqs[0].kv.req_pool_idx].item(), gen_before
                )
                storage.reset_new_rows()
                self.assertEqual(pool.told[-1], [m_rows[1]])

    def test_oom_rollback_callback_alias_invalid_reuse_and_subclass_override(self):
        from sglang.srt.mem_cache.kv.state_storage import (
            StateSlotsExhausted,
            StateStorage,
        )

        seen = []
        pool = _Pool()
        table = ReqToTokenPool(
            size=4, row_width=4, device="cpu", enable_memory_saver=False
        )
        table._on_alloc_rows = seen.append
        table.enable_mamba_extra_buffer = False
        allocator = SimpleNamespace(storage=None, state=None, get_kvcache=lambda: pool)
        storage = StaticKVStorage(table, allocator)

        # Single-request _on_alloc_rows callback aliasing guard.
        r_single = _req("single")
        rows1 = storage.acquire([r_single])
        snap1 = list(seen[-1])
        rows1[0] = -888
        self.assertEqual(seen[-1], snap1)
        storage.reset_new_rows()

        r0, r1 = _req("r0"), _req("r1")
        rows = storage.acquire([r0, r1])
        snapshot = list(seen[-1])
        rows[0] = -999
        self.assertEqual(seen[-1], snapshot)
        storage.reset_new_rows()

        # Real StateStorage exhaustion: rollback fresh row, keep reused row, no mark.
        r0.kv.kv_allocated_len = 4
        r2 = _req("r2")
        free_before = list(table.free_slots)
        told_before = len(pool.told)
        real_state = StateStorage.empty("mamba")
        real_state.pool = SimpleNamespace(size=0, replayssm_write_pos=None)
        real_state.slots = SimpleNamespace(
            alloc=lambda n: None, available_size=lambda: 0
        )
        storage._allocator.state = real_state
        with self.assertRaises(StateSlotsExhausted):
            storage.acquire([r0, r2])
        storage._allocator.state = None
        storage.reset_new_rows()
        self.assertIsNotNone(r0.kv.req_pool_idx)
        self.assertIsNone(r2.kv.req_pool_idx)
        self.assertEqual(sorted(table.free_slots), sorted(free_before))
        self.assertEqual(len(pool.told), told_before)

        # Single and mixed invalid reuse assertions.
        bad = _req("bad")
        bad.kv.req_pool_idx = 1
        with self.assertRaisesRegex(AssertionError, "reused row"):
            table.alloc([bad])
        bad_mix = _req("bad_mix")
        bad_mix.kv.req_pool_idx = 2
        with self.assertRaisesRegex(AssertionError, "reused row"):
            storage.acquire([r0, bad_mix])

        # Mixed capacity shortage returns None without partial bindings.
        small = ReqToTokenPool(
            size=2, row_width=4, device="cpu", enable_memory_saver=False
        )
        small_st = StaticKVStorage(
            small,
            SimpleNamespace(storage=None, state=None, get_kvcache=lambda: _Pool()),
        )
        held = _req("h")
        small_st.acquire([held])
        held.kv.kv_allocated_len = 4
        f1, f2 = _req("f1"), _req("f2")
        self.assertIsNone(small_st.acquire([held, f1, f2]))
        self.assertIsNone(f1.kv.req_pool_idx)
        self.assertIsNone(f2.kv.req_pool_idx)

        # Subclass override takes fallback path.
        called = []

        class _SubTable(ReqToTokenPool):
            def alloc(self, reqs):
                called.append(len(reqs))
                return super().alloc(reqs)

        sub = _SubTable(size=4, row_width=4, device="cpu", enable_memory_saver=False)
        sub_storage = StaticKVStorage(
            sub, SimpleNamespace(storage=None, state=None, get_kvcache=lambda: _Pool())
        )
        sub_storage.acquire([_req("s0")])
        self.assertEqual(called, [1])

        # Instance override rejecting allocation takes fallback path.
        table.alloc = lambda reqs: None
        f_rej = _req("rej")
        self.assertIsNone(storage.acquire([f_rej]))
        self.assertIsNone(f_rej.kv.req_pool_idx)

        # Instance-only / mock alloc returning row IDs without mutating req.kv.
        mock_calls = []
        mock_pool = _Pool()
        duck = SimpleNamespace(
            alloc=lambda reqs: (mock_calls.append(len(reqs)), [1] if reqs else [])[1]
        )
        duck_st = StaticKVStorage(
            duck,
            SimpleNamespace(storage=None, state=None, get_kvcache=lambda: mock_pool),
        )
        self.assertEqual(duck_st.acquire([]), [])
        mr = _req("mr")
        self.assertEqual(duck_st.acquire([mr]), [1])
        self.assertIsNone(mr.kv.req_pool_idx)
        duck_st.reset_new_rows()
        self.assertEqual(mock_calls, [0, 1])
        self.assertEqual(mock_pool.told, [[1]])


if __name__ == "__main__":
    unittest.main()
