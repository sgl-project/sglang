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
from sglang.srt.environ import envs
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.common import storage_prefetch_end
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _req(n):
    return SimpleNamespace(
        full_untruncated_fill_ids=array("q", range(n)),
        extra_key=None,
        cache_salt=None,
    )


class TestStoragePrefetchEnd(unittest.TestCase):
    def test_no_reprefill_tail_keeps_max_prefix_len(self):
        cache = SimpleNamespace(window_reprefill_tail_tokens=lambda req: 0)
        self.assertEqual(storage_prefetch_end(cache, _req(40), 39), 39)

    def test_tail_caps_the_span(self):
        cache = SimpleNamespace(window_reprefill_tail_tokens=lambda req: 4)
        self.assertEqual(storage_prefetch_end(cache, _req(40), 39), 36)

    def test_smaller_max_prefix_len_wins(self):
        cache = SimpleNamespace(window_reprefill_tail_tokens=lambda req: 4)
        self.assertEqual(storage_prefetch_end(cache, _req(40), 30), 30)

    def test_tail_longer_than_prompt(self):
        cache = SimpleNamespace(window_reprefill_tail_tokens=lambda req: 64)
        self.assertEqual(storage_prefetch_end(cache, _req(40), 39), 0)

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
    no host copy only under write_back with the opt-in; write-through drops a
    refill under such an anchor, so the lookup would only waste the fetch."""

    def _issues_lookup(self, *, write_policy, opted_in, has_hash_value=True):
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
            hicache_host_memory_mode="cache", hicache_write_policy=write_policy
        )
        flag = envs.SGLANG_ENABLE_HICACHE_WRITE_BACK_DEVICE_ANCHOR_LOOKUP
        with (
            patch.object(scheduler_module, "get_memory", return_value=memory),
            patch.object(scheduler_module, "storage_prefetch_end", return_value=8),
            flag.override(opted_in),
        ):
            Scheduler._prefetch_kvcache(scheduler, req)
        return cache.prefetch_from_storage.called

    def test_write_back_opt_in_issues_the_lookup(self):
        self.assertTrue(self._issues_lookup(write_policy="write_back", opted_in=True))

    def test_without_the_opt_in_no_lookup(self):
        self.assertFalse(self._issues_lookup(write_policy="write_back", opted_in=False))

    def test_write_through_never_looks_up(self):
        self.assertFalse(
            self._issues_lookup(write_policy="write_through", opted_in=True)
        )

    def test_anchor_without_a_hash_chain_never_looks_up(self):
        self.assertFalse(
            self._issues_lookup(
                write_policy="write_back", opted_in=True, has_hash_value=False
            )
        )


if __name__ == "__main__":
    unittest.main()
