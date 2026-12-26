"""Regression tests for sglang#58886: matched_prefix_len under SWA + HiCache.

When an ancestor node holds Full KV on device only (unbacked) and SWA on host
only while a descendant holds both Full KV and SWA on host only:
  - ``device_prefix_len`` stops before the host-only SWA ancestor (e.g. 0),
  - ``host_hit_length`` counts only Full-KV host tokens on the descendant
    (e.g. 128), while
  - ``best_match_node`` / ``last_host_node`` sits at depth 320.

Callers that anchor L3 storage prefetch or compute SWA/Mamba boundaries must
use ``matched_prefix_len`` (320) instead of ``device_prefix_len + host_hit_length``
(128).
"""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.disaggregation.decode_hicache_mixin import (
    DecodeHiCachePreallocMixin,
    DecodeHiCacheTransferMixin,
    DecodePrefixMatch,
    HiCacheRestoreResult,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler import Scheduler, _storage_prefetch_anchor
from sglang.srt.mem_cache.base_prefix_cache import (
    MatchPrefixParams,
    MatchResult,
    zero_match_result,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.mem_cache.kv.plan import TREE_TOKEN, TREE_WINDOW, TreeSlot
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_cache.components.full import FullComponent
from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _build_swa_hicache_tree(page_size: int = 64, sliding_window_size: int = 256):
    full_slot = TreeSlot(component="FULL", family=TREE_TOKEN)
    swa_slot = TreeSlot(
        component="SWA",
        family=TREE_WINDOW,
        window=sliding_window_size,
    )
    allocator = SimpleNamespace(
        device=torch.device("cpu"),
        has_window_pool=True,
    )
    params = CacheInitParams(
        disable=False,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=allocator,
        page_size=page_size,
        tree_slots=(full_slot, swa_slot),
    )
    fake_cache = SimpleNamespace(
        enable_hicache=True,
        enable_session_radix_cache=False,
    )
    full = FullComponent(cache=fake_cache, params=params, slot=full_slot)
    swa = SWAComponent(cache=fake_cache, params=params, slot=swa_slot)
    tree = UnifiedTreeCore(
        params=params,
        components={ComponentType.FULL: full, ComponentType.SWA: swa},
    )
    tree.enable_hicache = True
    tree.has_swa_host_pool = True
    return tree, swa


def _make_req(tokens: list[int]) -> Req:
    req = Req(
        rid="rid-58886",
        origin_input_text="",
        origin_input_ids=list(tokens),
        sampling_params=SamplingParams(max_new_tokens=1),
    )
    req.fill_ids = array("q", tokens)
    req.full_untruncated_fill_ids = array("q", tokens)
    return req


class TestHiCacheSWAMatchedPrefixLen(unittest.TestCase):
    def test_tree_core_reports_exact_matched_prefix_len_across_swa_host_only_gap(self):
        tree, _ = _build_swa_hicache_tree(page_size=64, sliding_window_size=256)
        root = tree.root_node

        # Node A (0..192): Full on device only (unbacked), SWA on host only.
        a = tree._add_new_node(
            root,
            RadixKey(list(range(192))),
            torch.arange(192, dtype=torch.int64),
        )
        a.component_data[ComponentType.SWA].host_value = torch.arange(
            1000, 1192, dtype=torch.int64
        )
        tree.host_lru_lists[ComponentType.SWA].insert_mru(a)

        # Node B (192..320): Full on host only (evicted + backed up), SWA on host only.
        b = tree._add_new_node(
            a,
            RadixKey(list(range(192, 320))),
            torch.arange(192, 320, dtype=torch.int64),
        )
        b.component_data[ComponentType.FULL].value = None
        b.component_data[ComponentType.FULL].host_value = torch.arange(
            2000, 2128, dtype=torch.int64
        )
        b.component_data[ComponentType.SWA].host_value = torch.arange(
            1192, 1320, dtype=torch.int64
        )
        tree.host_lru_lists[ComponentType.SWA].insert_mru(b)

        result = tree.match_prefix(
            MatchPrefixParams(key=RadixKey(list(range(320))))
        )
        self.assertEqual(result.device_prefix_len, 0)
        self.assertEqual(result.last_device_node, root.id)
        self.assertEqual(result.last_host_node, b.id)
        self.assertEqual(result.best_match_node, b.id)
        self.assertEqual(result.host_hit_length, 128)
        self.assertEqual(result.matched_prefix_len, 320)
        self.assertEqual(result.resolved_matched_prefix_len, 320)
        self.assertEqual(result.full_kv_hit_length, 320)
        self.assertIsNone(result.swa_branching_seqlen)

        # Adding a Full-only child C (320..384) without SWA should report
        # swa_branching_seqlen = 384 while keeping matched_prefix_len = 320.
        tree._add_new_node(
            b,
            RadixKey(list(range(320, 384))),
            torch.arange(320, 384, dtype=torch.int64),
        )
        result_with_tail = tree.match_prefix(
            MatchPrefixParams(key=RadixKey(list(range(384))))
        )
        self.assertEqual(result_with_tail.device_prefix_len, 0)
        self.assertEqual(result_with_tail.host_hit_length, 128)
        self.assertEqual(result_with_tail.matched_prefix_len, 320)
        self.assertEqual(result_with_tail.full_kv_hit_length, 384)
        self.assertEqual(result_with_tail.swa_branching_seqlen, 384)

    def test_zero_match_result_and_resolved_fallback(self):
        synthetic = MatchResult(
            device_prefix_len=64,
            last_device_node=1,
            last_host_node=2,
            best_match_node=2,
            host_hit_length=128,
        )
        self.assertIsNone(synthetic.matched_prefix_len)
        self.assertEqual(synthetic.resolved_matched_prefix_len, 192)

        fake_cache = SimpleNamespace(
            supports_prefix_sharing=lambda: True,
            root_node_handle=lambda extra_key=None: 0,
        )
        zeroed = zero_match_result(
            fake_cache,
            synthetic._replace(matched_prefix_len=320),
        )
        self.assertIsNone(zeroed.matched_prefix_len)
        self.assertEqual(zeroed.resolved_matched_prefix_len, 0)

    def test_scheduler_prefetch_slices_from_matched_prefix_len(self):
        tokens = list(range(512))
        req = _make_req(tokens)
        root_id, node_b_id = 0, 2

        match_result = MatchResult(
            device_prefix_len=0,
            last_device_node=root_id,
            last_host_node=node_b_id,
            best_match_node=node_b_id,
            host_hit_length=128,
            matched_prefix_len=320,
            full_kv_hit_length=320,
        )

        tree_cache = MagicMock()
        tree_cache.page_size = 64
        tree_cache.supports_prefix_sharing.return_value = True
        tree_cache.window_reprefill_tail_tokens.return_value = 0
        tree_cache.match_prefix.return_value = match_result
        tree_cache.is_root.side_effect = lambda nid: nid == root_id
        tree_cache.is_backuped.side_effect = lambda nid: nid == node_b_id
        tree_cache.get_last_hash_value.return_value = "hash-at-320"
        tree_cache.hicache_storage_pass_prefix_keys = False
        tree_cache.buffer_pipeline = None
        tree_cache.tree_core = SimpleNamespace(is_eagle=False)
        tree_cache.prefetch_from_storage.return_value = True

        # match_kv_cache populates req.matched_prefix_len = 320 while keeping
        # req.prefix_len = 0 and req.host_hit_length = 128.
        match_kv_cache(req, tree_cache, tokens)
        self.assertEqual(req.prefix_len, 0)
        self.assertEqual(req.host_hit_length, 128)
        self.assertEqual(req.matched_prefix_len, 320)
        self.assertEqual(req.num_matched_prefix_tokens, 320)

        # Plain SimpleNamespace stub without binding extra helper methods
        # (mirrors existing unbound Scheduler._prefetch_kvcache tests).
        scheduler = SimpleNamespace(
            enable_unified_cache_external_linker=False,
            enable_hicache_storage=True,
            enable_lmcache=False,
            tree_cache=tree_cache,
            _retry_storage_prefetch=MagicMock(),
        )

        memory_cfg = SimpleNamespace(
            hicache_host_memory_mode="cache",
            hicache_storage_prefetch_retry_max_attempts=3,
        )
        with (
            patch(
                "sglang.srt.managers.scheduler.get_memory",
                return_value=memory_cfg,
            ),
            patch.object(req, "init_next_round_input", return_value=None),
        ):
            Scheduler._prefetch_kvcache(scheduler, req)

            tree_cache.prefetch_from_storage.assert_called_once()
            call_args = tree_cache.prefetch_from_storage.call_args
            self.assertEqual(call_args.args[1], node_b_id)
            self.assertEqual(list(call_args.args[2]), tokens[320:511])
            self.assertEqual(
                list(call_args.kwargs["matched_prefix_tokens"]), tokens[:320]
            )
            self.assertEqual(req.storage_prefetch_last_match_len, 320)

            # Should NOT falsely treat (prefix_len + host_hit_length == 128 < 320)
            # as a device hit loss.
            self.assertFalse(Scheduler._prefetch_after_device_hit_loss(scheduler, req))
            scheduler._retry_storage_prefetch.assert_not_called()

            # Dropping matched_prefix_len below 320 DOES trigger reissue.
            req.matched_prefix_len = 192
            self.assertTrue(Scheduler._prefetch_after_device_hit_loss(scheduler, req))
            scheduler._retry_storage_prefetch.assert_called_once_with(req)

            # Buffer-only mode re-anchoring to last_node uses req.prefix_len.
            memory_cfg.hicache_host_memory_mode = "buffer_only"
            req.last_host_node = root_id
            req.last_node = 7
            req.prefix_len = 256
            req.matched_prefix_len = 0
            self.assertEqual(
                _storage_prefetch_anchor(tree_cache, req, buffer_mode=True),
                (7, 256),
            )

    def test_decode_hicache_mixin_uses_matched_prefix_len_for_l3_queries_and_prefetch(
        self,
    ):
        tokens = list(range(512))
        req = _make_req(tokens)
        root_id, node_b_id = 0, 2

        result = MatchResult(
            device_prefix_len=0,
            last_device_node=root_id,
            last_host_node=node_b_id,
            best_match_node=node_b_id,
            host_hit_length=128,
            matched_prefix_len=320,
            full_kv_hit_length=320,
        )

        tree_cache = MagicMock()
        tree_cache.enable_storage = True
        tree_cache.prefix_device_indices.return_value = torch.empty(0, dtype=torch.int64)
        tree_cache.is_backuped.side_effect = lambda nid: nid == node_b_id
        tree_cache.is_root.side_effect = lambda nid: nid == root_id
        tree_cache.get_last_hash_value.return_value = "hash-at-320"
        tree_cache.hicache_storage_pass_prefix_keys = False
        tree_cache.forwards_kv_hint_actions.return_value = False
        tree_cache.query_storage_hit_length.return_value = 128
        tree_cache.prefetch_from_storage.return_value = True
        tree_cache.has_ongoing_prefetch.return_value = True

        mixin = SimpleNamespace(
            tree_cache=tree_cache,
            scheduler=SimpleNamespace(enable_decode_hicache=True),
        )
        pm: DecodePrefixMatch = DecodeHiCachePreallocMixin._build_decode_prefix_match(
            mixin, req, result, max_prefix_len=511
        )
        query_args = tree_cache.query_storage_hit_length.call_args.args
        self.assertEqual(query_args[0], node_b_id)
        self.assertEqual(query_args[1], tokens[320:511])
        self.assertEqual(pm.l1_prefix_len, 0)
        self.assertEqual(pm.l2_host_hit_length, 128)
        self.assertEqual(pm.resolved_l1_l2_matched_len, 320)
        self.assertEqual(pm.l3_storage_hit_length, 128)
        self.assertEqual(pm.decode_prefix_len, 448)
        self.assertTrue(pm.needs_local_restore)

        DecodeHiCachePreallocMixin._start_hicache_prefetch(mixin, req, pm)
        prefetch_call = tree_cache.prefetch_from_storage.call_args
        self.assertEqual(prefetch_call.args[1], node_b_id)
        self.assertEqual(prefetch_call.args[2], tokens[320:])
        self.assertEqual(prefetch_call.kwargs["matched_prefix_tokens"], tokens[:320])
        self.assertEqual(prefetch_call.kwargs["storage_hit_end"], 448)

        # When both L2 Full and L3 storage hits are 0 (e.g. Full is on device
        # and only SWA/Mamba is on host), decode_prefix_len must stay at L1 so
        # no redundant local restore is triggered.
        full_on_device_pm = DecodePrefixMatch(
            prefix_indices=torch.arange(192, dtype=torch.int64),
            l2_host_hit_length=0,
            l3_storage_hit_length=0,
            last_device_node=1,
            l1_l2_matched_len=320,
        )
        self.assertEqual(full_on_device_pm.decode_prefix_len, 192)
        self.assertFalse(full_on_device_pm.needs_local_restore)

    def test_decode_hicache_queue_load_back_validates_restored_path_length(self):
        tokens = list(range(512))
        req = _make_req(tokens)
        req.last_node = 0
        req.load_back_refusals = 0
        root_id, node_b_id = 0, 2

        rematch = MatchResult(
            device_prefix_len=0,
            last_device_node=root_id,
            last_host_node=node_b_id,
            best_match_node=node_b_id,
            host_hit_length=128,
            matched_prefix_len=320,
            full_kv_hit_length=320,
        )
        pm = DecodePrefixMatch(
            prefix_indices=torch.empty(0, dtype=torch.int64),
            l2_host_hit_length=128,
            l3_storage_hit_length=0,
            last_device_node=root_id,
            l1_l2_matched_len=320,
        )

        tree_cache = MagicMock()
        tree_cache.tree_core = SimpleNamespace(is_eagle=False)
        tree_cache.window_reprefill_tail_tokens.return_value = 0
        tree_cache.match_prefix.return_value = rematch
        # init_load_back reports only B's 128 Full host tokens loaded, while
        # the restored path covers all 320 tokens (A's 192 device + B's 128).
        tree_cache.init_load_back.return_value = (128, node_b_id)
        tree_cache.path_device_indices.return_value = torch.arange(
            320, dtype=torch.int64
        )
        tree_cache.lock.return_value = "lock-b"

        transfer_mixin = SimpleNamespace(tree_cache=tree_cache)
        dr = SimpleNamespace(
            req=req,
            prefix_match=pm,
            hicache_restore_status=HiCacheRestoreResult.PENDING,
            hicache_restored_kv_indices=None,
            hicache_restore_lock=None,
        )
        self.assertTrue(
            DecodeHiCacheTransferMixin._try_hicache_queue_load_back(transfer_mixin, dr)
        )
        self.assertEqual(len(dr.hicache_restored_kv_indices), 320)
        self.assertEqual(dr.hicache_restore_lock, "lock-b")
        self.assertEqual(req.last_node, root_id)

        # Short restored path fails cleanly instead of publishing truncated KV.
        tree_cache.path_device_indices.return_value = torch.arange(
            128, dtype=torch.int64
        )
        dr_short = SimpleNamespace(
            req=req,
            prefix_match=pm,
            hicache_restore_status=HiCacheRestoreResult.PENDING,
            hicache_restored_kv_indices=None,
            hicache_restore_lock=None,
        )
        with self.assertLogs(
            "sglang.srt.disaggregation.decode_hicache_mixin", level="WARNING"
        ):
            self.assertFalse(
                DecodeHiCacheTransferMixin._try_hicache_queue_load_back(
                    transfer_mixin, dr_short
                )
            )
        self.assertEqual(
            dr_short.hicache_restore_status, HiCacheRestoreResult.FAILED
        )


if __name__ == "__main__":
    unittest.main()
