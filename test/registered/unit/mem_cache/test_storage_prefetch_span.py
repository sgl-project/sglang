"""An L3 prefetch span must stop where the match key stops.

The trailing ``window_reprefill_tail_tokens()`` are re-prefilled, so the matcher
never consumes them. A prefetch reaching past that endpoint ends on a page
whose node carries no SWA host value: admission rejects the boundary and the
already-transferred span is dropped.
"""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.mem_cache.common import _req_radix_key, storage_prefetch_end
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _req(n):
    return SimpleNamespace(
        full_untruncated_fill_ids=array("q", range(n)),
        extra_key=None,
        cache_salt=None,
        media_prefix_identity=None,
        _user_cache_salt=None,
    )


class TestStoragePrefetchEnd(unittest.TestCase):
    def test_tail_caps_the_span(self):
        cache = SimpleNamespace(window_reprefill_tail_tokens=lambda req: 4)
        for salt in (None, "tenant-a"):
            with self.subTest(request_cache_salt=salt):
                req = _req(40)
                req.extra_key = "adapter-a"
                req.cache_salt = "sglang-mm-v1:internal"
                req._user_cache_salt = salt
                key = _req_radix_key(cache, req, req.full_untruncated_fill_ids, 39)
                self.assertIs(key.token_ids, req.full_untruncated_fill_ids)
                self.assertEqual(key.extra_key, req.extra_key)
                self.assertEqual(key.cache_salt, req.cache_salt)
                self.assertEqual(key.request_cache_salt, salt)
                self.assertFalse(key.is_bigram)
                self.assertEqual(key.limit, 36)
                self.assertEqual(storage_prefetch_end(cache, req, 39), 36)

    def test_boundary_case_stops_one_page_below_the_old_span(self):
        # L = 8216 -> L mod 256 = 24: the reported failure window [1, 127].
        # The old span floored (L - 1) to 8192; the key-driven span must floor
        # the capped end (8088) to 7936, the page the matcher can consume.
        cache = SimpleNamespace(window_reprefill_tail_tokens=lambda req: 128)
        req = _req(8216)
        end = storage_prefetch_end(cache, req, len(req.full_untruncated_fill_ids) - 1)
        self.assertEqual(end // 256 * 256, 8192 - 256)


class TestStoragePrefetchStart(unittest.TestCase):
    def _prefetch(self, *, policy="write_back", window=True, buffer=False, mamba=False):
        from sglang.srt.managers import scheduler

        memory = SimpleNamespace(
            hicache_host_memory_mode="buffer_only" if buffer else "cache",
            hicache_write_policy=policy,
            hicache_storage_prefetch_retry_max_attempts=1,
        )
        for module in ("managers.scheduler", "mem_cache.common"):
            patcher = patch(f"sglang.srt.{module}.get_memory", return_value=memory)
            patcher.start()
            self.addCleanup(patcher.stop)
        req = _req(833)
        req.init_next_round_input = Mock()
        req._compute_max_prefix_len = lambda n: n - 1
        req.rid = req.cache_request_handle = "test"
        req.kv_hints = None
        req.storage_prefetch_retry_attempts = 0
        req.matched_window_host_hit_lengths = {"swa": 64} if window else {}
        req.prefix_len = 192 if buffer else 0
        host_len = 64 if mamba else 128
        req.host_hit_length = 0 if buffer else host_len
        req.last_node = 1 if buffer else 0
        req.last_host_node = 0 if buffer else 2
        cache = SimpleNamespace(
            is_mamba_enabled=mamba,
            is_root=lambda node: node == 0,
            is_backuped=lambda node: not buffer,
            buffer_pipeline=None,
            hicache_storage_pass_prefix_keys=False,
            get_last_hash_value=lambda node: f"hash-{node}",
            window_reprefill_tail_tokens=lambda req: 0,
            tree_core=Mock(),
            prefetch_from_storage=Mock(),
        )
        cache.tree_core.collect_path_info.return_value = (
            (SimpleNamespace(path_end=192), SimpleNamespace(path_end=192 + host_len)),
        )
        sched = SimpleNamespace(
            enable_unified_cache_external_linker=False,
            enable_hicache_storage=True,
            tree_cache=cache,
            _retry_storage_prefetch=Mock(),
        )
        scheduler.Scheduler._prefetch_kvcache(sched, req)
        return sched, req

    def test_mixed_window_hit_starts_after_anchor(self):
        # The first 192 FULL tokens are device-only but lack the window.
        # Only the next 128 FULL tokens have to be loaded from host.
        sched, req = self._prefetch()
        call = sched.tree_cache.prefetch_from_storage.call_args
        self.assertEqual(call.args[1:4], (2, array("q", range(320, 832)), "hash-2"))
        self.assertEqual(call.kwargs["matched_prefix_tokens"], array("q", range(320)))
        self.assertEqual(req.storage_prefetch_last_match_len, 320)
        self.assertEqual(req.host_hit_length, 128)

    def test_mamba_hit_without_sliding_window(self):
        # A Mamba checkpoint can also end beyond device-only FULL pages.
        sched, req = self._prefetch(window=False, mamba=True)
        call = sched.tree_cache.prefetch_from_storage.call_args
        self.assertEqual(call.args[1:4], (2, array("q", range(256, 832)), "hash-2"))
        self.assertEqual(call.kwargs["matched_prefix_tokens"], array("q", range(256)))
        self.assertEqual(req.storage_prefetch_last_match_len, 256)
        self.assertEqual(req.host_hit_length, 64)

    def test_retry_compares_anchor_depths(self):
        from sglang.srt.managers.scheduler import Scheduler

        sched, req = self._prefetch()
        req.host_hit_length = 64
        self.assertFalse(Scheduler._prefetch_after_device_hit_loss(sched, req))
        req.last_host_node = req.last_node = 0
        req.host_hit_length = 0
        self.assertTrue(Scheduler._prefetch_after_device_hit_loss(sched, req))
        sched._retry_storage_prefetch.assert_called_once_with(req)

    def test_contiguous_and_buffer_hits_skip_path_walk(self):
        for opts, start in [
            ({"policy": "write_through"}, 128),
            ({"window": False}, 128),
            ({"buffer": True}, 192),
        ]:
            with self.subTest(opts=opts):
                sched, req = self._prefetch(**opts)
                sched.tree_cache.tree_core.collect_path_info.assert_not_called()
                self.assertEqual(req.storage_prefetch_last_match_len, start)


if __name__ == "__main__":
    unittest.main()
