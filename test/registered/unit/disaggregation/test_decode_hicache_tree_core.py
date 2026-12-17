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
    HiCacheRestoreResult,
)
from sglang.srt.managers.kv_hints import KvHintAction, KvHintsEnvelope
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
)
from sglang.srt.mem_cache.events import KVCacheEventRecorder, KvEventLoraNames
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.srt.multimodal.modality import Modality
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


_MASK = (1 << 64) - 1
_LORA_ID = "a" * 32
_HINT = KvHintsEnvelope(
    protocol_version="0.1",
    message_id="decode-probe",
    actions=[
        KvHintAction(action_id="fetch", action_type="kv.fetch", action_version="1.0")
    ],
)


def _lora_names(extra_key):
    names = KvEventLoraNames()
    if extra_key is not None:
        names.register(SimpleNamespace(extra_key=extra_key, lora_id=_LORA_ID), "lora")
    return names


class _Backend(HiCacheStorage):
    """A storage backend whose L3 lookups go to ``batch_exists``."""

    def __init__(self, batch_exists, consumes_kv_hints=None):
        self.batch_exists = batch_exists
        self._consumes_kv_hints = consumes_kv_hints

    def consumes_kv_hints(self) -> bool:
        if self._consumes_kv_hints is None:
            return super().consumes_kv_hints()
        return self._consumes_kv_hints

    def _unused(self, *args, **kwargs):
        raise NotImplementedError

    get = batch_get = set = batch_set = exists = _unused


def _decode_probe(page_size, kv_events, batch_exists, consumes_kv_hints=True):
    """A decode-side cache whose L3 lookups go to ``batch_exists``."""
    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    cache.tree_core = SimpleNamespace(
        enable_storage=True, is_eagle=False, kv_events=kv_events
    )
    cache.page_size = cache.prefetch_threshold = page_size
    cache._all_reduce_attn_groups = Mock()
    cache.prefix_device_indices = lambda req: torch.arange(page_size)
    cache.hicache_storage_pass_prefix_keys = False
    cache.is_backuped = lambda node: True

    controller = HybridCacheController.__new__(HybridCacheController)
    controller.page_size = page_size
    controller.prefetch_rate_limited = lambda: False
    controller.storage_backend = _Backend(batch_exists, consumes_kv_hints)
    cache.cache_controller = controller
    harness = SimpleNamespace(
        tree_cache=cache, scheduler=SimpleNamespace(enable_decode_hicache=True)
    )
    match = SimpleNamespace(host_hit_length=0, last_device_node=1, last_host_node=1)
    return cache, lambda req: DecodeHiCachePreallocMixin._build_decode_prefix_match(
        harness, req, match
    )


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

        recorder = KVCacheEventRecorder(enabled=False, page_size=page)
        cache, probe = _decode_probe(
            page, recorder, batch_exists, consumes_kv_hints=False
        )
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
                self.assertEqual(probe(decode).l3_storage_hit_length, expected)

    def test_decode_probe_binds_published_ids_on_a_nonpublishing_rank(self):
        """A rank that publishes no events binds hinted keys to the published IDs."""
        page_size = 4
        tokens = array("q", range(3 * page_size))
        cases = [
            (dynamo_format, salt, extra_key)
            for dynamo_format in (True, False)
            for salt, extra_key in (
                ("tenant", None),
                (None, "user-" + _LORA_ID),
                ("tenant", "user-" + _LORA_ID),
            )
        ]
        for dynamo_format, salt, extra_key in cases:
            with self.subTest(dynamo_format=dynamo_format, salt=salt, lora=extra_key):
                key = RadixKey(tokens, extra_key=extra_key, cache_salt=salt)
                keys = get_storage_hash_str(key, page_size=page_size)
                publisher = KVCacheEventRecorder(
                    enabled=True,
                    page_size=page_size,
                    dynamo_format=dynamo_format,
                    lora_names=_lora_names(extra_key),
                )
                publisher.record_store(
                    SimpleNamespace(
                        key=key, parent=None, hash_value=keys, event_hash_value=None
                    )
                )
                event_ids = publisher.take()[0].block_hashes[1:]
                expected = {k: v & _MASK for k, v in zip(keys[1:], event_ids)}

                def batch_exists(page_keys, info):
                    fields = info.extra_info
                    if fields.get("kv_hints") != _HINT:
                        return 0
                    binding = fields.get("storage_key_to_event_hash", {})
                    return sum(
                        page in binding and binding[page] == expected[page]
                        for page in page_keys
                    )

                follower = KVCacheEventRecorder(
                    enabled=False,
                    page_size=page_size,
                    dynamo_format=dynamo_format,
                    lora_names=_lora_names(extra_key),
                )
                cache, probe = _decode_probe(page_size, follower, batch_exists)
                req = SimpleNamespace(
                    origin_input_ids=tokens,
                    extra_key=extra_key,
                    cache_salt=salt,
                    _user_cache_salt=salt,
                    kv_hints=_HINT,
                )
                cache.get_last_hash_value = lambda node: keys[0]
                self.assertEqual(probe(req).l3_storage_hit_length, 2 * page_size)

                cache.get_last_hash_value = lambda node: "00" * 32
                self.assertEqual(probe(req).l3_storage_hit_length, 0)

    def _write_back_match(self, *, storage=True, l3_hit=4):
        # Six FULL tokens are on the host. Two more are device-only,
        # but the joint device prefix ends before them.
        req = Req("mixed", None, array("q", range(14)), SamplingParams())
        req.last_node, req.last_host_node = 1, 2
        req.prefix_len, req.host_hit_length = 0, 6
        result = SimpleNamespace(
            last_device_node=1, last_host_node=2, host_hit_length=6
        )
        cache = Mock(is_mamba_enabled=True, hicache_storage_pass_prefix_keys=False)
        cache.prefix_device_indices.return_value = torch.empty(0, dtype=torch.int64)
        cache.is_root.return_value = False
        cache.tree_core.collect_path_info.return_value = [[SimpleNamespace(path_end=8)]]
        cache.get_last_hash_value.return_value = "hash-8"
        cache.enable_storage = storage
        cache.query_storage_hit_length.return_value = l3_hit
        harness = SimpleNamespace(
            tree_cache=cache, scheduler=SimpleNamespace(enable_decode_hicache=True)
        )
        mixin = DecodeHiCachePreallocMixin
        with patch(
            "sglang.srt.mem_cache.common.get_memory",
            return_value=SimpleNamespace(
                hicache_write_policy="write_back", hicache_host_memory_mode="cache"
            ),
        ):
            pm = mixin._build_decode_prefix_match(
                harness, req, result, max_prefix_len=12
            )
        return harness, req, pm

    def test_write_back_local_match_without_storage_hit(self):
        # The Mamba checkpoints are at 4 and 8. Rematching only the six
        # host-backed FULL tokens would stop at 4 and abort the restore.
        for storage in (False, True):
            with self.subTest(storage=storage):
                harness, req, pm = self._write_back_match(storage=storage, l3_hit=0)
                cache = harness.tree_cache
                self.assertEqual(
                    cache.query_storage_hit_length.call_count, int(storage)
                )
                self.assertEqual(pm.l2_host_hit_length, 6)
                self.assertEqual(pm.decode_prefix_len, 8)
                self.assertEqual(pm.restore_token_count, 8)

    def test_write_back_query_and_prefetch_share_the_host_anchor(self):
        harness, req, pm = self._write_back_match()
        cache = harness.tree_cache
        mixin = DecodeHiCachePreallocMixin
        self.assertEqual(
            cache.query_storage_hit_length.call_args.args[:3],
            (2, req.origin_input_ids[8:12], "hash-8"),
        )
        mixin._start_hicache_prefetch(harness, req, pm)
        call = cache.prefetch_from_storage.call_args
        self.assertEqual(call.args[1:4], (2, req.origin_input_ids[8:], "hash-8"))
        self.assertEqual(call.kwargs["matched_prefix_tokens"], req.origin_input_ids[:8])
        self.assertEqual(call.kwargs["storage_hit_end"], 12)
        self.assertEqual(pm.decode_prefix_len, 12)
        self.assertEqual(pm.l2_host_hit_length, 6)
        cache.tree_core.collect_path_info.assert_called_once_with([2])

        # A declined prefetch must not promise the storage span to prefill.
        cache.prefetch_from_storage.return_value = False
        cache.has_ongoing_prefetch.return_value = False
        mixin._start_hicache_prefetch(harness, req, pm)
        self.assertEqual(pm.decode_prefix_len, 8)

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
            _user_cache_salt=None,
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
            load_back_refusals=0,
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

    def test_load_back_distinguishes_refusal_from_deferral(self):
        for prior_refusals in (0, 1):
            for refused in (False, True):
                with self.subTest(prior_refusals=prior_refusals, refused=refused):
                    rematch = SimpleNamespace(
                        device_prefix_len=2,
                        last_device_node="rematched",
                        best_match_node="anchor",
                        host_hit_length=0,
                    )
                    req = SimpleNamespace(
                        rid="req-0",
                        cache_request_handle=CacheRequestHandle("req-0", 0),
                        origin_input_ids=[0, 1, 2, 3, 4, 5],
                        last_node="prealloc",
                        load_back_refusals=prior_refusals,
                    )

                    def init_load_back(params):
                        if refused:
                            params.req.load_back_refusals += 1
                        return None

                    tree_cache = SimpleNamespace(
                        tree_core=SimpleNamespace(is_eagle=False),
                        match_prefix=Mock(return_value=rematch),
                        init_load_back=Mock(side_effect=init_load_back),
                        path_device_indices=Mock(),
                        lock=Mock(),
                    )
                    harness = SimpleNamespace(tree_cache=tree_cache)
                    prefix_match = DecodePrefixMatch(
                        prefix_indices=torch.tensor([10, 11]),
                        l2_host_hit_length=2,
                        l3_storage_hit_length=0,
                        last_device_node="prealloc",
                    )
                    decode_req = SimpleNamespace(
                        req=req,
                        prefix_match=prefix_match,
                        hicache_restore_status=HiCacheRestoreResult.PENDING,
                        hicache_restore_lock=None,
                    )

                    with patch(
                        "sglang.srt.disaggregation.decode_hicache_mixin._req_radix_key",
                        return_value="key",
                    ):
                        queued = (
                            DecodeHiCacheTransferMixin._try_hicache_queue_load_back(
                                harness, decode_req
                            )
                        )

                    self.assertFalse(queued)
                    self.assertEqual(
                        decode_req.hicache_restore_status,
                        HiCacheRestoreResult.FAILED
                        if refused
                        else HiCacheRestoreResult.PENDING,
                    )
                    self.assertIsNone(decode_req.hicache_restore_lock)
                    self.assertEqual(req.last_node, "prealloc")
                    tree_cache.path_device_indices.assert_not_called()
                    tree_cache.lock.assert_not_called()

    def test_deferred_load_back_preserves_l3_span_until_queued(self):
        """Deferred restores must retain L3 attribution when a retry succeeds."""
        rematch = SimpleNamespace(
            device_prefix_len=2,
            last_device_node="rematched",
            best_match_node="anchor",
            host_hit_length=2,
        )
        storage_spans = {CacheRequestHandle("req-0", 0): (2, 2)}
        tree_cache = SimpleNamespace(
            tree_core=SimpleNamespace(is_eagle=False),
            match_prefix=Mock(return_value=rematch),
            init_load_back=Mock(side_effect=[None, None, (2, "restored")]),
            check_prefetch_progress=Mock(return_value=True),
            pop_prefetch_loaded_span=Mock(
                side_effect=lambda handle: storage_spans.pop(handle, (0, None))
            ),
            path_device_indices=Mock(return_value=torch.tensor([10, 11, 12, 13])),
            lock=Mock(return_value="restore-lock"),
        )
        harness = SimpleNamespace(tree_cache=tree_cache)
        req = SimpleNamespace(
            rid="req-0",
            cache_request_handle=CacheRequestHandle("req-0", 0),
            origin_input_ids=[0, 1, 2, 3, 4, 5],
            last_node="prealloc",
            load_back_refusals=0,
            storage_hit_length=0,
            storage_hit_start=None,
        )
        prefix_match = DecodePrefixMatch(
            prefix_indices=torch.tensor([10, 11]),
            l2_host_hit_length=0,
            l3_storage_hit_length=2,
            last_device_node="prealloc",
        )
        decode_req = SimpleNamespace(
            req=req,
            prefix_match=prefix_match,
            hicache_restore_status=HiCacheRestoreResult.PENDING,
            hicache_restore_lock=None,
        )

        with patch(
            "sglang.srt.disaggregation.decode_hicache_mixin._req_radix_key",
            return_value="key",
        ):
            for _ in range(2):
                self.assertFalse(
                    DecodeHiCacheTransferMixin._try_hicache_queue_load_back(
                        harness, decode_req
                    )
                )
                self.assertEqual(
                    decode_req.hicache_restore_status, HiCacheRestoreResult.PENDING
                )
                self.assertIsNone(decode_req.hicache_restore_lock)
                self.assertEqual(req.last_node, "prealloc")
                tree_cache.lock.assert_not_called()

            self.assertTrue(
                DecodeHiCacheTransferMixin._try_hicache_queue_load_back(
                    harness, decode_req
                )
            )

        self.assertEqual((req.storage_hit_length, req.storage_hit_start), (2, 2))
        self.assertEqual(prefix_match.decode_prefix_len, 4)
        self.assertEqual(decode_req.hicache_restored_kv_indices.tolist(), [12, 13])
        self.assertEqual(decode_req.hicache_restore_lock, "restore-lock")
        self.assertEqual(req.last_node, "prealloc")
        tree_cache.pop_prefetch_loaded_span.assert_called_once_with(
            req.cache_request_handle
        )


if __name__ == "__main__":
    unittest.main()
