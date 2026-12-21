"""An L3 prefetch span must stop where the match key stops.

The trailing ``window_reprefill_tail_tokens()`` are re-prefilled, so the matcher
never consumes them. A prefetch reaching past that endpoint ends on a page
whose node carries no SWA host value: admission rejects the boundary and the
already-transferred span is dropped.
"""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import sglang.srt.managers.scheduler as scheduler_module
from sglang.srt.managers.scheduler import Scheduler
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


class TestStorageLookupFromUnbackedDeviceAnchor(unittest.TestCase):
    """Cache-mode admission issues the L3 lookup from a device anchor that has
    no host copy only under write_back with the flag on; write-through drops a
    refill under such an anchor, so the lookup would only waste the fetch."""

    def _issues_lookup(self, *, write_policy, enabled, has_hash_value):
        cache = MagicMock()
        cache.is_root.return_value = False
        cache.is_backuped.return_value = False
        cache.get_last_hash_value.return_value = "h" if has_hash_value else None
        cache.hicache_storage_pass_prefix_keys = False
        req = MagicMock(prefix_len=4, host_hit_length=0)
        req.full_untruncated_fill_ids = array("q", range(8))
        scheduler = SimpleNamespace(
            enable_unified_cache_external_linker=False,
            enable_hicache_storage=True,
            enable_lmcache=False,
            tree_cache=cache,
        )
        memory = SimpleNamespace(
            hicache_host_memory_mode="cache",
            hicache_write_policy=write_policy,
            enable_hicache_write_back_device_anchor_lookup=enabled,
        )
        with (
            patch.object(scheduler_module, "get_memory", return_value=memory),
            patch.object(scheduler_module, "storage_prefetch_end", return_value=8),
        ):
            Scheduler._prefetch_kvcache(scheduler, req)
        return cache.prefetch_from_storage.called

    def test_lookup_needs_write_back_the_flag_and_a_hash_chain(self):
        for write_policy, enabled, has_hash_value, issued in (
            ("write_back", True, True, True),
            ("write_back", False, True, False),
            ("write_through", True, True, False),
            ("write_back", True, False, False),
        ):
            with self.subTest(
                write_policy=write_policy,
                enabled=enabled,
                has_hash_value=has_hash_value,
            ):
                self.assertEqual(
                    self._issues_lookup(
                        write_policy=write_policy,
                        enabled=enabled,
                        has_hash_value=has_hash_value,
                    ),
                    issued,
                )


if __name__ == "__main__":
    unittest.main()
