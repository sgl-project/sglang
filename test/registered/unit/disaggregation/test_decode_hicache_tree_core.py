"""Unit tests for decode HiCache TreeCore interactions."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.disaggregation.decode_hicache_mixin import (
    DecodeHiCachePreallocMixin,
    DecodeHiCacheTransferMixin,
    DecodePrefixMatch,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransferResult,
    SidecarPoolSpec,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import BASE_COMPONENT_TYPE
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.srt.multimodal.modality import Modality
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class TestDecodeHiCacheTreeCore(CustomTestCase):
    def test_appended_image_uses_prefills_storage_pages_only_for_same_prefix(self):
        page = 4

        def request(colors, salt):
            ids, items = array("q", [7] * page), []
            for color in colors:
                start = len(ids)
                item = MultimodalDataItem(
                    modality=Modality.IMAGE,
                    feature=torch.tensor([color]),
                    offsets=[(start, start + 7)],
                )
                item.set_pad_value()
                ids.extend(item.padding_sequence(8))
                ids.extend([8] * page)
                items.append(item)
            req = Req("mm", None, ids, SamplingParams(), cache_salt=salt)
            req.extend_image_inputs(MultimodalInputs(mm_items=items))
            return req

        def storage_keys(req):
            return get_storage_hash_str(
                RadixKey.from_req(req, req.origin_input_ids), page_size=page
            )

        source = request([1], "team-a")
        stored = set(storage_keys(source))

        def batch_exists(keys, info):
            return next((i for i, k in enumerate(keys) if k not in stored), len(keys))

        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.tree_core = SimpleNamespace(enable_storage=True, is_eagle=False)
        cache.tree_components = (BASE_COMPONENT_TYPE,)
        cache.host_memory_mode = "cache"
        cache.sidecar_pool_specs = []
        cache.page_size = cache.prefetch_threshold = page
        cache._all_reduce_attn_groups = Mock()
        cache.prefix_device_indices = lambda req: torch.arange(page)
        cache.hicache_storage_pass_prefix_keys = False
        cache.is_backuped = lambda node: True
        controller = HybridCacheController.__new__(HybridCacheController)
        controller.page_size = page
        controller.prefetch_rate_limited = lambda: False
        controller.storage_backend = SimpleNamespace(batch_exists=batch_exists)
        cache.cache_controller = controller
        harness = SimpleNamespace(
            tree_cache=cache, scheduler=SimpleNamespace(enable_decode_hicache=True)
        )
        match = SimpleNamespace(host_hit_length=0, last_device_node=1, last_host_node=1)
        for colors, tenant, expected in (
            ([1, 2], "team-a", len(source.origin_input_ids) - page),
            ([2], "team-a", 0),
            ([1, 2], "team-b", 0),
        ):
            with self.subTest(colors=colors, tenant=tenant):
                decode = request(colors, tenant)
                # The harness already owns one local page. Seed the next lookup
                # from the decode request, not from a saved prefill request.
                cache.get_last_hash_value = lambda node: storage_keys(decode)[0]
                result = DecodeHiCachePreallocMixin._build_decode_prefix_match(
                    harness, decode, match
                )
                self.assertEqual(result.l3_storage_hit_length, expected)

        # A target-only prefix without the hidden rows cannot seed the draft.
        cache.sidecar_pool_specs = [
            SidecarPoolSpec(PoolName.PD_MTP_HIDDEN, PoolName.KV)
        ]
        controller.storage_backend.batch_exists_v2 = Mock(
            return_value=PoolTransferResult(
                kv_hit_pages=0, extra_pool_hit_pages={PoolName.PD_MTP_HIDDEN: 0}
            )
        )
        decode = request([1, 2], "team-a")
        cache.get_last_hash_value = lambda node: storage_keys(decode)[0]
        result = DecodeHiCachePreallocMixin._build_decode_prefix_match(
            harness, decode, match
        )
        self.assertEqual(result.l3_storage_hit_length, 0)
        query = controller.storage_backend.batch_exists_v2
        query.assert_called_once()
        self.assertEqual(
            [t.name for t in query.call_args.args[1]], [PoolName.PD_MTP_HIDDEN]
        )

        # A recurrent state may exist at one and three pages locally but at
        # one and two on the peer. Only the one-page prefix is restorable.
        cache.sidecar_pool_specs = [
            SidecarPoolSpec(PoolName.MAMBA, PoolName.KV, PoolHitPolicy.TRAILING_PAGES)
        ]
        query.return_value = PoolTransferResult(
            3, {PoolName.MAMBA: 3}, restorable_prefix_pages=[1, 3]
        )

        def intersect(hits, op):
            self.assertEqual(op, torch.distributed.ReduceOp.MIN)
            self.assertEqual(hits.tolist(), [1, 1, 0, 1])
            hits[3] = 0

        cache._all_reduce_attn_groups.side_effect = intersect
        self.assertEqual(cache.query_storage_hit_length(1, list(range(3 * page))), page)

    def test_stale_prefetch_anchor_degrades_to_l2(self):
        tree_cache = SimpleNamespace(
            tree_core=SimpleNamespace(is_eagle=False),
            hicache_storage_pass_prefix_keys=True,
            ongoing_prefetch={},
            get_last_hash_value=Mock(side_effect=KeyError(22)),
            get_prefix_hash_values=Mock(),
            prefetch_from_storage=Mock(),
        )
        harness = SimpleNamespace(tree_cache=tree_cache)
        req = SimpleNamespace(
            rid="req-0",
            cache_request_handle=CacheRequestHandle("req-0", 0),
            origin_input_ids=[0, 1, 2, 3, 4, 5],
            extra_key=None,
            cache_salt=None,
        )
        prefix_match = DecodePrefixMatch(
            prefix_indices=torch.tensor([10, 11]),
            l2_host_hit_length=2,
            l3_storage_hit_length=2,
            last_device_node=11,
            last_host_node=22,
        )

        DecodeHiCachePreallocMixin._start_hicache_prefetch(harness, req, prefix_match)

        self.assertEqual(prefix_match.l3_storage_hit_length, 0)
        self.assertFalse(prefix_match.prefetch_registered)
        tree_cache.get_prefix_hash_values.assert_not_called()
        tree_cache.prefetch_from_storage.assert_not_called()

    def test_restored_indices_read_off_the_restored_path(self):
        restored_path = torch.tensor([10, 11, 12, 13, 14])
        rematch = SimpleNamespace(
            device_prefix_len=2,
            last_device_node="rematched",
            best_match_node="restored",
            host_hit_length=2,
        )
        last_node_during_load = []

        def init_load_back(params):
            last_node_during_load.append(req.last_node)
            return 2, "restored"

        tree_cache = SimpleNamespace(
            tree_core=SimpleNamespace(is_eagle=False),
            match_prefix=Mock(return_value=rematch),
            init_load_back=Mock(side_effect=init_load_back),
            path_device_indices=Mock(return_value=restored_path),
            lock=Mock(return_value="restore-lock"),
        )
        harness = SimpleNamespace(tree_cache=tree_cache)
        req = SimpleNamespace(
            rid="req-0",
            cache_request_handle=CacheRequestHandle("req-0", 0),
            origin_input_ids=[0, 1, 2, 3, 4, 5],
            last_node="prealloc",
        )
        prefix_match = DecodePrefixMatch(
            prefix_indices=torch.tensor([10, 11]),
            l2_host_hit_length=2,
            l3_storage_hit_length=0,
            last_device_node="prealloc",
        )
        decode_req = SimpleNamespace(req=req, prefix_match=prefix_match)

        with patch(
            "sglang.srt.disaggregation.decode_hicache_mixin._req_radix_key",
            return_value="key",
        ):
            queued = DecodeHiCacheTransferMixin._try_hicache_queue_load_back(
                harness, decode_req
            )

        self.assertTrue(queued)
        # init_load_back reads the rematched device boundary off req.last_node;
        # the request keeps its own node afterwards.
        self.assertEqual(last_node_during_load, ["rematched"])
        self.assertEqual(req.last_node, "prealloc")
        tree_cache.path_device_indices.assert_called_once_with("restored")
        self.assertEqual(decode_req.hicache_restored_kv_indices.tolist(), [12, 13])
        tree_cache.lock.assert_called_once_with("restored")


if __name__ == "__main__":
    unittest.main()
