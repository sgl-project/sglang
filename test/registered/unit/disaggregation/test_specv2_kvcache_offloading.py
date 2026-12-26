"""
Unit tests for _release_finished_req in DecodeKVCacheOffloadManager.

Verifies that over-allocated KV cache slots (from speculative decoding v2)
are correctly freed when a request finishes, preventing GPU memory leaks.

Requires: torch, sglang (run in an environment with sglang installed)
"""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from weakref import WeakKeyDictionary as WeakKeyDict

import torch

from sglang.srt.disaggregation.decode_kvcache_offload_manager import (
    DecodeKVCacheOffloadManager,
    OffloadedState,
)
from sglang.srt.managers.cache_controller import HiCacheAck
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.hicache_storage import PoolName, SidecarPoolSpec
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.utils import get_hash_str, get_storage_hash_str
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import release_only_retirer
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


def _make_mock_req(
    req_pool_idx: int,
    kv_committed_len: int,
    kv_allocated_len: int,
    prefix_len: int = 0,
    rid: int = 0,
    origin_len: int = 0,
):
    """Create a mock Req with the KV cache state needed for testing."""
    req = MagicMock(rid=rid, owner_list=None, kv_rotation_base=None)
    req.extra_key = None  # base traffic: storage hashes chain from tokens alone
    req.cache_salt = None
    req.origin_input_ids = list(range(origin_len))
    req.kv = ReqKvInfo(
        req_pool_idx=req_pool_idx,
        kv_committed_len=kv_committed_len,
        kv_allocated_len=kv_allocated_len,
    )
    req.prefix_len = prefix_len
    req.owned_kv_len = lambda: req.kv.kv_committed_len
    req.exit_via = None
    return req


class _RecordingAllocator(BaseTokenToKVPoolAllocator):
    """Single-pool double. Subclassing the base routes free_full / free_segment /
    free_segments into free(), so a new free API cannot slip past the recorder."""

    def __init__(self, page_size: int):
        super().__init__(
            size=1024,
            page_size=page_size,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        self.freed = []

    def clear(self):
        self.freed = []

    def alloc(self, need_size: int):
        raise NotImplementedError

    def free(self, free_index: torch.Tensor):
        self.freed.append(free_index.clone())


def _make_manager(pool_size: int, page_size: int = 1):
    """Create a DecodeKVCacheOffloadManager with mock pools for testing."""
    # Build a real req_to_token tensor so indexing works
    req_to_token = torch.arange(pool_size, dtype=torch.int64).unsqueeze(0)

    req_to_token_pool = MagicMock()
    req_to_token_pool.req_to_token = req_to_token

    allocator = _RecordingAllocator(page_size)
    freed_indices = allocator.freed

    tree_cache = MagicMock()
    tree_cache.protected_size_ = 0
    tree_cache.req_to_token_pool = req_to_token_pool
    tree_cache.token_to_kv_pool_allocator = allocator
    tree_cache.logical_page_size = allocator.page_size
    tree_cache.free_kv_row = lambda owner, ranges, **kwargs: (
        BasePrefixCache.free_kv_row(tree_cache, owner, ranges, **kwargs)
    )
    tree_cache.claim_kv_row.return_value = False

    # Bypass __init__ entirely and set attributes directly
    manager = object.__new__(DecodeKVCacheOffloadManager)
    manager.req_to_token_pool = req_to_token_pool
    manager.token_to_kv_pool_allocator = allocator
    manager.kv_cache = MagicMock()
    manager._unified_window = False
    manager.page_size = page_size
    manager.tree_cache = tree_cache
    manager.offloaded_state = WeakKeyDict()
    manager.ongoing_offload = {}
    manager.ongoing_backup = {}
    manager.offload_inflight = WeakKeyDict()
    manager.offloading_reqs = IndexedReqList(ListKind.PD_OFFLOADING)
    manager.request_retirer = release_only_retirer(tree_cache)

    return manager, freed_indices


class _FinishedEvent:
    def synchronize(self):
        pass


class TestReleaseFinishedReq(unittest.TestCase):
    """Tests for _release_finished_req overallocation cleanup."""

    def setUp(self):
        super().setUp()
        # The release reads the published spec and serving config.
        enter_scope(self, published_topology())

    def test_decode_offload_hash_chain_matches_prefill(self):
        """Decode pages must keep the prefill namespace across offload chunks."""
        manager, _ = _make_manager(pool_size=8, page_size=2)
        manager.cache_controller = MagicMock(get_hash_str=get_hash_str)
        tokens = [1, 2, 3, 4, 5, 6]
        for extra_key, cache_salt in [
            (None, None),
            ("lora-a", None),
            (None, "tenant-a"),
            ("lora-a", "tenant-a"),
        ]:
            with self.subTest(extra_key=extra_key, cache_salt=cache_salt):
                namespace = dict(extra_key=extra_key, cache_salt=cache_salt)
                req = SimpleNamespace(**namespace)
                prefix = manager._compute_prefix_hash(req, tokens[:4])
                tail = manager._compute_prefix_hash(req, tokens[4:], prefix[-1])
                self.assertEqual(
                    prefix + tail,
                    get_storage_hash_str(RadixKey(tokens, **namespace), page_size=2),
                )

    def test_reused_rid_does_not_share_offload_lifecycle(self):
        manager, _ = _make_manager(pool_size=32, page_size=4)
        manager.cache_controller = MagicMock()
        manager.cache_controller.get_hash_str.return_value = "prefill_hash"
        manager.cache_controller.write.return_value = torch.arange(
            4, 8, dtype=torch.int64
        )
        manager.decode_host_mem_pool = MagicMock()
        manager.request_counter = 0
        manager.offload_stride = 4

        old_req = _make_mock_req(
            req_pool_idx=0, kv_committed_len=20, kv_allocated_len=20, rid="reused"
        )
        new_req = _make_mock_req(
            req_pool_idx=0, kv_committed_len=20, kv_allocated_len=20, rid="reused"
        )
        for req in (old_req, new_req):
            req.origin_input_ids = [0, 1, 2, 3]
            req.output_ids = [4, 5, 6, 7, 8]
            req.finished.return_value = False

        self.assertTrue(manager.offload_kv_cache(old_req))
        old_req.finished.return_value = True
        manager.finalize_release_on_finish(old_req)

        # A completed request leaves the API before its asynchronous D2H copy
        # necessarily finishes, so a caller can reuse the same rid here.
        self.assertTrue(manager.offload_kv_cache(new_req))
        self.assertIsNot(old_req, new_req)
        self.assertIn(old_req, manager.offloaded_state)
        self.assertIn(new_req, manager.offloaded_state)
        self.assertEqual(manager.offload_inflight[old_req], 1)
        self.assertEqual(manager.offload_inflight[new_req], 1)

        manager.cache_controller.ack_write_queue = [
            HiCacheAck(None, _FinishedEvent(), [1])
        ]
        manager._trigger_backup = MagicMock(return_value="old_last_hash")
        manager._check_offload_progress(1)

        self.assertNotIn(old_req, manager.offloaded_state)
        self.assertNotIn(old_req, manager.offload_inflight)
        self.assertIn(new_req, manager.offloaded_state)
        self.assertEqual(manager.offloaded_state[new_req].inc_len, 4)
        self.assertEqual(manager.offload_inflight[new_req], 1)
        self.assertIn(2, manager.ongoing_offload)

    def test_finished_offload_ack_waits_for_other_inflight_writes(self):
        manager, freed = _make_manager(pool_size=32)
        req = _make_mock_req(
            req_pool_idx=0, kv_committed_len=20, kv_allocated_len=20, rid=3
        )
        req.finished.return_value = True
        manager.offloaded_state[req] = OffloadedState(inc_len=8)
        manager.offload_inflight[req] = 2
        manager.ongoing_offload[8] = (
            req,
            torch.arange(4, 8, dtype=torch.int64),
            [10, 11, 12, 13],
            0.0,
            [],
        )
        manager.cache_controller = MagicMock()
        manager.cache_controller.ack_write_queue = [
            HiCacheAck(None, _FinishedEvent(), [8])
        ]
        manager._trigger_backup = MagicMock(return_value="last_hash")
        manager.finalize_release_on_finish(req)

        manager._check_offload_progress(1)

        self.assertEqual(freed, [])
        manager.req_to_token_pool.free.assert_not_called()
        self.assertEqual(manager.offload_inflight[req], 1)
        self.assertIn(req, manager.offloading_reqs)

    def test_finished_request_releases_all_committed_slots_after_last_offload_ack(
        self,
    ):
        manager, freed = _make_manager(pool_size=32)
        req = _make_mock_req(
            req_pool_idx=0,
            kv_committed_len=20,
            kv_allocated_len=20,
            rid=4,
            origin_len=4,
        )
        req.finished.return_value = True
        manager.offloaded_state[req] = OffloadedState(inc_len=8)
        manager.offload_inflight[req] = 1
        manager.ongoing_offload[9] = (
            req,
            torch.arange(8, 12, dtype=torch.int64),
            [14, 15, 16, 17],
            0.0,
            [],
        )
        manager.cache_controller = MagicMock()
        manager.cache_controller.ack_write_queue = [
            HiCacheAck(None, _FinishedEvent(), [9])
        ]
        manager._trigger_backup = MagicMock(return_value="last_hash")
        manager.finalize_release_on_finish(req)

        manager._check_offload_progress(1)

        self.assertNotIn(req, manager.offloading_reqs)
        self.assertEqual(len(freed), 1)
        self.assertTrue(torch.equal(freed[0], torch.arange(0, 20, dtype=torch.int64)))
        manager.req_to_token_pool.free.assert_called_once_with(req)
        self.assertNotIn(req, manager.offloaded_state)
        self.assertNotIn(req, manager.offload_inflight)


class TestUncommittedAbortOffload(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())

    def test_abort_waits_for_existing_offload_before_reusing_slots(self):
        """An abort must not recycle slots while a previous D2H copy reads them."""
        for inflight in (False, True):
            with self.subTest(inflight=inflight):
                manager, freed = _make_manager(pool_size=32)
                req = _make_mock_req(0, 20, 20)
                req.multimodal_inputs = None
                req.finished.return_value = True
                manager.req_to_token_pool.free.side_effect = lambda req: setattr(
                    req.kv, "req_pool_idx", None
                )
                processor = SimpleNamespace(decode_offload_manager=manager)
                processor._release_finished_req = partial(
                    SchedulerBatchResultProcessor._release_finished_req, processor
                )
                if inflight:
                    manager.offload_inflight[req] = 1
                    manager.ongoing_offload[1] = (req, torch.arange(4), [1], 0.0, [])
                    manager.cache_controller = MagicMock()
                    manager.cache_controller.ack_write_queue = [
                        HiCacheAck(None, _FinishedEvent(), [1])
                    ]
                    manager._trigger_backup = MagicMock(return_value="hash")

                with get_context().override_server_args(
                    disaggregation_decode_enable_offload_kvcache=True,
                    enable_hisparse=False,
                ):
                    SchedulerBatchResultProcessor._release_uncommitted_abort(
                        processor, req
                    )

                if inflight:
                    self.assertEqual(freed, [])
                    self.assertEqual(req.kv.req_pool_idx, 0)
                    manager._check_offload_progress(1)
                self.assertEqual(len(freed), 1)
                self.assertTrue(torch.equal(freed[0], torch.arange(20)))
                self.assertIsNone(req.kv.req_pool_idx)


class TestDecodeOffloadHybridFence(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())

    def test_sidecar_indexer_transfer_keys_and_shared_host_free(self):
        """KV-derived sidecars (e.g. DSA indexer) receive KV page hashes and
        are not double-freed when the anchor host slot is released."""
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            StorageOperation as HybridStorageOperation,
        )

        manager, _ = _make_manager(pool_size=16, page_size=4)
        manager.backup_failed_pages = 0
        manager._sidecars = (
            SidecarPoolSpec(
                pool_name=PoolName.INDEXER,
                indices_from_pool=PoolName.KV,
            ),
        )
        manager.decode_host_mem_pool = MagicMock()
        manager.cache_controller = MagicMock(get_hash_str=get_hash_str)
        manager.cache_controller.write_storage.return_value = 7

        indices = torch.arange(4, 12, dtype=torch.int64)
        device_indices, transfers = manager._resolve_offload_transfers(indices)
        self.assertTrue(torch.equal(device_indices, indices))
        self.assertEqual(len(transfers), 1)
        self.assertEqual(transfers[0].name, PoolName.INDEXER)
        self.assertEqual(transfers[0].indices_from_pool, PoolName.KV)

        req = _make_mock_req(0, 12, 12, rid=11)
        host_indices = torch.arange(8, dtype=torch.int64)
        transfers[0].host_indices = host_indices
        last_hash = manager._trigger_backup(
            req, host_indices, list(range(8)), 0.0, None, transfers
        )
        expected_hashes = get_storage_hash_str(RadixKey(list(range(8))), page_size=4)
        self.assertEqual(last_hash, expected_hashes[-1])
        self.assertEqual(transfers[0].keys, expected_hashes)
        manager.cache_controller.write_storage.assert_called_once()
        self.assertEqual(
            manager.cache_controller.write_storage.call_args.kwargs["extra_pools"],
            transfers,
        )

        op = HybridStorageOperation(
            host_indices=host_indices,
            token_ids=list(range(8)),
            hash_value=expected_hashes,
            pool_transfers=transfers,
        )
        op.id = 7
        op.completed_tokens = 8
        manager.cache_controller.ack_backup_queue.get.return_value = op
        manager._check_backup_progress(1)
        self.assertEqual(manager.backup_failed_pages, 0)
        manager.decode_host_mem_pool.get_pool.assert_not_called()
        manager.decode_host_mem_pool.free.assert_called_once_with(host_indices)

    def test_maybe_init_decode_offload_manager_wires_write_fence_and_mtp_pools(self):
        """Scheduler wires forward_stream as write_fence_stream and uses
        get_schedule().launches_before_result for forward_on_fence_stream."""
        from sglang.srt.managers.cache_controller import HiCacheController

        cases = [
            (False, 1, True),
            (True, 1, False),
            (False, 2, False),
        ]
        for disable_overlap, pp_size, expected_forward_on_fence in cases:
            with self.subTest(
                disable_overlap_schedule=disable_overlap,
                pp_size=pp_size,
            ):
                forward_stream = object()
                draft_pools = (object(),)
                fake_cc = HiCacheController.__new__(HiCacheController)
                fake_cc.write_fence_stream = None
                fake_cc.forward_on_fence_stream = False
                fake_manager = SimpleNamespace(cache_controller=fake_cc)

                sched = Scheduler.__new__(Scheduler)
                self.assertFalse(hasattr(sched, "enable_overlap"))
                sched.req_to_token_pool = object()
                sched.token_to_kv_pool_allocator = object()
                sched.dp_tp_cpu_group = object()
                sched.tree_cache = object()
                sched.request_retirer = object()
                sched.tp_worker = SimpleNamespace(
                    model_runner=SimpleNamespace(
                        forward_stream=forward_stream,
                        mtp_draft_device_pools=draft_pools,
                        kv_offload_fenced_on_forward_stream=False,
                    )
                )

                with (
                    get_context().override_server_args(
                        disable_overlap_schedule=disable_overlap,
                        pp_size=pp_size,
                    ),
                    patch(
                        "sglang.srt.managers.scheduler.decode_offloads_kvcache",
                        return_value=True,
                    ),
                    patch(
                        "sglang.srt.managers.scheduler.DecodeKVCacheOffloadManager",
                        return_value=fake_manager,
                    ) as mock_cls,
                ):
                    sched.maybe_init_decode_offload_manager()

                mock_cls.assert_called_once_with(
                    req_to_token_pool=sched.req_to_token_pool,
                    token_to_kv_pool_allocator=sched.token_to_kv_pool_allocator,
                    tp_group=sched.dp_tp_cpu_group,
                    tree_cache=sched.tree_cache,
                    request_retirer=sched.request_retirer,
                    mtp_draft_device_pools=draft_pools,
                )
                self.assertIs(fake_cc.write_fence_stream, forward_stream)
                self.assertIs(
                    fake_cc.forward_on_fence_stream, expected_forward_on_fence
                )
                self.assertFalse(
                    sched.tp_worker.model_runner.kv_offload_fenced_on_forward_stream
                )

    def test_build_hicache_draft_plan_enabled_for_decode_offload(self):
        """Decode offload without HiCache still builds packed MTP draft pools."""
        from sglang.srt.speculative.base_spec_worker import (
            BaseSpecWorker,
            HiCacheDraftMode,
        )
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        draft_pool = SimpleNamespace(
            layer_router=SimpleNamespace(part_view=lambda _p: None)
        )
        target_pool = SimpleNamespace(
            layer_router=SimpleNamespace(part_view=lambda _p: None)
        )
        draft_runner = SimpleNamespace(
            token_to_kv_pool=draft_pool,
            runner_ids=SimpleNamespace(is_fused_draft=False),
            model_config=SimpleNamespace(num_nextn_predict_layers=1),
        )
        target_runner = SimpleNamespace(
            spec_algorithm=SpeculativeAlgorithm.EAGLE,
            token_to_kv_pool=target_pool,
            mtp_draft_device_pools=(),
            mtp_draft_mamba_pools=(),
        )
        worker = SimpleNamespace(
            target_worker=SimpleNamespace(model_runner=target_runner),
            _draft_model_runners=lambda: [draft_runner],
        )
        with (
            get_context().override_server_args(
                enable_hierarchical_cache=False,
                enable_unified_cache_external_linker=False,
                disaggregation_decode_retraction_backup=None,
                disaggregation_decode_enable_offload_kvcache=True,
            ),
            patch(
                "sglang.srt.speculative.base_spec_worker._packed_swa_rows_match_target",
                return_value=True,
            ),
            patch(
                "sglang.srt.speculative.base_spec_worker._check_hicache_draft_dcp_layout"
            ),
        ):
            plan = BaseSpecWorker._build_hicache_draft_plan(worker)

        self.assertEqual(plan.mode, HiCacheDraftMode.PACKED)
        self.assertEqual(target_runner.mtp_draft_device_pools, (draft_pool,))

    def test_build_hicache_draft_plan_skips_unwired_sidecar_for_decode_offload_only(
        self,
    ):
        """Decode offload without full HiCache must not claim an unwired SIDECAR plan."""
        from sglang.srt.speculative.base_spec_worker import (
            BaseSpecWorker,
            HiCacheDraftMode,
        )
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        draft_runner = SimpleNamespace(
            token_to_kv_pool=object(),
            runner_ids=SimpleNamespace(is_fused_draft=False),
            model_config=SimpleNamespace(num_nextn_predict_layers=0),
        )
        target_runner = SimpleNamespace(
            spec_algorithm=SpeculativeAlgorithm.EAGLE3,
            token_to_kv_pool=object(),
            mtp_draft_device_pools=(),
            mtp_draft_mamba_pools=(),
        )
        worker = SimpleNamespace(
            target_worker=SimpleNamespace(model_runner=target_runner),
            _draft_model_runners=lambda: [draft_runner],
        )
        with get_context().override_server_args(
            enable_hierarchical_cache=False,
            enable_unified_cache_external_linker=False,
            disaggregation_decode_retraction_backup=None,
            disaggregation_decode_enable_offload_kvcache=True,
        ):
            plan = BaseSpecWorker._build_hicache_draft_plan(worker)

        self.assertEqual(plan.mode, HiCacheDraftMode.NONE)
        self.assertEqual(target_runner.mtp_draft_device_pools, ())

    def test_build_hicache_draft_plan_skips_mamba_draft_state_for_decode_offload_only(
        self,
    ):
        """Decode offload without full HiCache clears packed draft pools when
        a draft runner carries a separate Mamba state pool."""
        from sglang.srt.speculative.base_spec_worker import (
            BaseSpecWorker,
            HiCacheDraftMode,
        )
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        target_mamba_pool = object()
        draft_mamba_pool = object()
        draft_pool = SimpleNamespace(
            layer_router=SimpleNamespace(part_view=lambda _p: draft_mamba_pool)
        )
        target_pool = SimpleNamespace(
            layer_router=SimpleNamespace(part_view=lambda _p: target_mamba_pool)
        )
        draft_runner = SimpleNamespace(
            token_to_kv_pool=draft_pool,
            runner_ids=SimpleNamespace(is_fused_draft=False),
            model_config=SimpleNamespace(num_nextn_predict_layers=1),
        )
        target_runner = SimpleNamespace(
            spec_algorithm=SpeculativeAlgorithm.EAGLE,
            token_to_kv_pool=target_pool,
            mtp_draft_device_pools=(),
            mtp_draft_mamba_pools=(),
        )
        worker = SimpleNamespace(
            target_worker=SimpleNamespace(model_runner=target_runner),
            _draft_model_runners=lambda: [draft_runner],
        )
        with (
            get_context().override_server_args(
                enable_hierarchical_cache=False,
                enable_unified_cache_external_linker=False,
                disaggregation_decode_retraction_backup=None,
                disaggregation_decode_enable_offload_kvcache=True,
            ),
            patch(
                "sglang.srt.speculative.base_spec_worker._packed_swa_rows_match_target",
                return_value=True,
            ),
            patch(
                "sglang.srt.speculative.base_spec_worker._check_hicache_draft_dcp_layout"
            ),
        ):
            plan = BaseSpecWorker._build_hicache_draft_plan(worker)

        self.assertEqual(plan.mode, HiCacheDraftMode.NONE)
        self.assertEqual(target_runner.mtp_draft_device_pools, ())
        self.assertEqual(target_runner.mtp_draft_mamba_pools, ())

    def test_decode_offload_rejects_mamba_static_and_unified_state(self):
        """Decode offload must fail fast on non-MHA/MLA static pools and on
        unified KVStorage or req_to_token_pool carrying recurrent/Mamba state."""
        from sglang.srt.mem_cache.kv.storage import KVStorage
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool

        non_mha_pool = SimpleNamespace(
            layer_router=SimpleNamespace(sub_pool=lambda _k: None)
        )
        mla_pool = object.__new__(MLATokenToKVPool)
        mla_pool.layer_router = SimpleNamespace(sub_pool=lambda _k: None)

        stateful_storage = KVStorage.__new__(KVStorage)
        stateful_storage.sub_pools = lambda: [
            SimpleNamespace(holds_state=False),
            SimpleNamespace(holds_state=True),
        ]
        stateless_storage = KVStorage.__new__(KVStorage)
        stateless_storage.sub_pools = lambda: [SimpleNamespace(holds_state=False)]

        cases = [
            (
                "static_non_mha_mla",
                SimpleNamespace(holds_state_slots=False),
                SimpleNamespace(
                    page_size=64,
                    hands_out_virtual_ids=False,
                    storage=None,
                    get_kvcache=lambda: non_mha_pool,
                ),
            ),
            (
                "unified_storage_with_state_subpool",
                SimpleNamespace(holds_state_slots=False),
                SimpleNamespace(
                    page_size=64,
                    hands_out_virtual_ids=True,
                    storage=stateful_storage,
                    get_kvcache=lambda: non_mha_pool,
                ),
            ),
            (
                "req_pool_holds_state_slots_static",
                SimpleNamespace(holds_state_slots=True),
                SimpleNamespace(
                    page_size=64,
                    hands_out_virtual_ids=False,
                    storage=None,
                    get_kvcache=lambda: mla_pool,
                ),
            ),
            (
                "req_pool_holds_state_slots_unified",
                SimpleNamespace(holds_state_slots=True),
                SimpleNamespace(
                    page_size=64,
                    hands_out_virtual_ids=True,
                    storage=stateless_storage,
                    get_kvcache=lambda: non_mha_pool,
                ),
            ),
        ]
        with (
            get_context().override_server_args(page_size=64),
            patch("torch.distributed.get_world_size", return_value=1),
        ):
            for name, req_pool, allocator in cases:
                with self.subTest(case=name):
                    with self.assertRaisesRegex(
                        ValueError, "Unsupported KV cache type for decode offload"
                    ):
                        DecodeKVCacheOffloadManager(
                            req_to_token_pool=req_pool,
                            token_to_kv_pool_allocator=allocator,
                            tp_group=MagicMock(),
                            tree_cache=MagicMock(),
                            request_retirer=MagicMock(),
                        )

    def test_has_pending_work_and_release_host_resources_detaches_storage(self):
        """has_pending_work tracks backup/queues and shutdown detaches before destroy."""
        manager, _ = _make_manager(pool_size=16, page_size=4)
        events = []
        cc = MagicMock()
        cc.write_queue = []
        cc.ack_write_queue = []
        cc.ack_backup_queue.qsize.return_value = 0
        cc.detach_storage_backend.side_effect = lambda: events.append("detach")
        manager.cache_controller = cc
        manager.decode_host_mem_pool = MagicMock()
        manager.decode_host_mem_pool.destroy.side_effect = lambda: events.append(
            "destroy"
        )

        self.assertFalse(manager.has_pending_work())
        manager.ongoing_backup[1] = (1, None, 0.0, ())
        self.assertTrue(manager.has_pending_work())
        manager.ongoing_backup.clear()
        cc.ack_backup_queue.qsize.return_value = 1
        self.assertTrue(manager.has_pending_work())

        manager.release_host_resources()
        self.assertEqual(events, ["detach", "destroy"])

    def test_paused_engine_drains_pending_decode_offload(self):
        """in_place pause drains pending decode offload work via real
        Scheduler.is_fully_idle and yields the GIL to backup worker threads."""
        import queue
        from collections import deque

        from sglang.srt.disaggregation.utils import DisaggregationMode
        from sglang.srt.managers.scheduler_components.pause_state import PauseState
        from sglang.srt.managers.scheduler_components.request_list import KeyedReqList
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            StorageOperation as HybridStorageOperation,
        )

        manager, _ = _make_manager(pool_size=16, page_size=4)
        manager.tp_world_size = 1
        manager.tp_group = None
        manager.backup_failed_pages = 0
        manager.decode_host_mem_pool = MagicMock()
        ack_backup_q: queue.Queue = queue.Queue()
        manager.cache_controller = SimpleNamespace(
            write_queue=[],
            ack_write_queue=[],
            ack_backup_queue=ack_backup_q,
        )

        host_indices = torch.arange(8, dtype=torch.int64)
        manager.ongoing_backup[12] = ("req-12", host_indices, 0.0, ())

        sched = Scheduler.__new__(Scheduler)
        sched.pause_state = PauseState()
        sched.running_batch = SimpleNamespace(is_empty=lambda: True)
        sched.last_batch = None
        sched.result_queue = deque()
        sched.waiting_queue = IndexedReqList(ListKind.WAITING)
        sched.grammar_manager = SimpleNamespace(
            grammar_queue=IndexedReqList(ListKind.GRAMMAR)
        )
        sched.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        sched.running_reqs = KeyedReqList(ListKind.DECODING)
        sched.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        sched.disagg_prefill_bootstrap_queue = None
        sched.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        sched.disagg_decode_prealloc_queue = None
        sched.disagg_decode_transfer_queue = None
        sched.hisparse_coordinator = None
        sched.dllm_config = None
        sched.uocr_runtime = None
        sched.request_receiver = SimpleNamespace(has_pending=lambda: False)
        sched.deferred_responses = SimpleNamespace(
            has_pending=lambda: False,
            stream_released=MagicMock(),
            request_lists=lambda: {},
        )
        sched.enable_hierarchical_cache = False
        sched.enable_lmcache = False
        sched.enable_unified_cache_external_linker = False
        sched.decode_offload_manager = manager
        sched.metrics_reporter = SimpleNamespace(
            record_scheduler_idle=MagicMock(),
            record_scheduler_active=MagicMock(),
        )
        sched.kv_events_publisher = SimpleNamespace(publish_kv_events=MagicMock())

        with get_context().override_server_args(disaggregation_mode="decode"):
            self.assertEqual(sched.disaggregation_mode, DisaggregationMode.DECODE)
            # Before backup ack arrives, real is_fully_idle() is False and paused poll yields GIL.
            self.assertFalse(sched.is_fully_idle())
            with patch("sglang.srt.managers.scheduler.time.sleep") as mock_sleep:
                sched._record_scheduler_state_for_paused_engine()
            mock_sleep.assert_called_once_with(0)
            self.assertFalse(sched.is_fully_idle())
            sched.metrics_reporter.record_scheduler_active.assert_called_once()
            sched.metrics_reporter.record_scheduler_idle.assert_not_called()

            # Once the backup ack arrives, the paused poll drains it and is_fully_idle() settles to True.
            op = HybridStorageOperation(
                host_indices=host_indices, token_ids=list(range(8))
            )
            op.id = 12
            op.completed_tokens = 8
            ack_backup_q.put(op)

            with patch("sglang.srt.managers.scheduler.time.sleep") as mock_sleep:
                sched._record_scheduler_state_for_paused_engine()
            mock_sleep.assert_called_once_with(0)
            self.assertFalse(manager.has_pending_work())
            self.assertTrue(sched.is_fully_idle())
            sched.metrics_reporter.record_scheduler_idle.assert_called_once()
            manager.decode_host_mem_pool.free.assert_called_once_with(host_indices)

    def test_pp_idle_waits_for_pending_decode_offload(self):
        """SchedulerPPMixin.event_loop_pp_disagg_decode keeps on_idle gated while
        decode offload has pending backup work, then calls on_idle once drained."""
        import queue

        from sglang.srt.managers.scheduler_components.pause_state import PauseState
        from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            StorageOperation as HybridStorageOperation,
        )

        class _StopLoop(Exception):
            pass

        manager, _ = _make_manager(pool_size=16, page_size=4)
        manager.tp_world_size = 1
        manager.tp_group = None
        manager.backup_failed_pages = 0
        manager.decode_host_mem_pool = MagicMock()
        ack_backup_q: queue.Queue = queue.Queue()
        manager.cache_controller = SimpleNamespace(
            write_queue=[],
            ack_write_queue=[],
            ack_backup_queue=ack_backup_q,
        )
        host_indices = torch.arange(8, dtype=torch.int64)
        manager.ongoing_backup[21] = ("req-21", host_indices, 0.0, ())

        sched = Scheduler.__new__(Scheduler)
        sched.init_pp_loop_state = MagicMock()
        sched.pp_loop_size = 1
        sched.running_mbs = [SimpleNamespace(batch_is_full=False)]
        sched.mbs = [None]
        sched.last_mbs = [None]
        sched.mb_metadata = [None]
        sched.pp_group = SimpleNamespace(is_first_rank=False, is_last_rank=True)
        sched.pause_state = PauseState()
        sched.waiting_queue = IndexedReqList(ListKind.WAITING)
        sched.disagg_decode_transfer_queue = SimpleNamespace(queue=[])
        sched.disagg_decode_prealloc_queue = SimpleNamespace(queue=[])
        sched.decode_offload_manager = manager
        sched.invariant_checker = MagicMock()
        sched._pp_mark_capacity_digest = MagicMock()
        sched._pp_ingest_requests = MagicMock(return_value=[])
        sched._pp_check_capacity_digest = MagicMock()
        sched._pp_pd_get_retract_ids = MagicMock(return_value=None)
        sched._pp_pd_get_prealloc_ids = MagicMock(return_value=None)
        sched._pp_pd_get_decode_transferred_ids = MagicMock(return_value=None)
        sched._pp_commit_comm_work = MagicMock()
        sched.get_next_disagg_decode_batch_to_run = MagicMock(
            side_effect=lambda running_batch: SimpleNamespace(
                running_batch=running_batch, batch_to_run=None
            )
        )
        sched._flush_staging_scatters = MagicMock()
        sched._pp_commit_proxy_send_work = MagicMock()
        sched._pp_commit_send_output_work_and_preprocess_output_tensors = MagicMock(
            return_value=(None, None, None)
        )
        sched._pp_pd_send_consensus_bootstrapped_ids = MagicMock(
            return_value=([], None)
        )
        sched._pp_pd_send_consensus_release_ids = MagicMock(return_value=([], None))
        sched._pp_answer_verdict_requests = MagicMock()
        sched._pp_finish_flush = MagicMock()

        idle_calls_per_pass = []
        sched.on_idle = MagicMock(side_effect=lambda: idle_calls_per_pass.append(True))

        pass_count = 0

        def on_iter():
            nonlocal pass_count
            pass_count += 1
            if pass_count == 2:
                # Pass 1 finished without calling on_idle; enqueue ack for pass 2.
                self.assertEqual(len(idle_calls_per_pass), 0)
                op = HybridStorageOperation(
                    host_indices=host_indices, token_ids=list(range(8))
                )
                op.id = 21
                op.completed_tokens = 8
                ack_backup_q.put(op)
            elif pass_count == 3:
                raise _StopLoop

        sched.increment_scheduler_iterations = MagicMock(side_effect=on_iter)
        pp_view = SimpleNamespace(
            pp_size=2,
            pp_async_batch_depth=0,
            pp_rank=1,
            attn_tp_rank=0,
            attn_cp_rank=0,
        )

        with (
            get_context().override_server_args(
                disaggregation_decode_enable_offload_kvcache=True,
                pp_size=2,
            ),
            patch(
                "sglang.srt.managers.scheduler_pp_mixin.get_parallel",
                return_value=pp_view,
            ),
            self.assertRaises(_StopLoop),
        ):
            SchedulerPPMixin.event_loop_pp_disagg_decode.__wrapped__(sched)

        self.assertFalse(manager.has_pending_work())
        sched.on_idle.assert_called_once()
        manager.decode_host_mem_pool.free.assert_called_once_with(host_indices)

    def test_check_backup_progress_logs_and_counts_incomplete_backup(self):
        """Incomplete storage backup still frees host slots while tracking failed pages."""
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            StorageOperation as HybridStorageOperation,
        )

        manager, _ = _make_manager(pool_size=32, page_size=4)
        manager.decode_host_mem_pool = MagicMock()
        manager.cache_controller = MagicMock()
        manager.backup_failed_pages = 0
        host_indices = torch.arange(16, dtype=torch.int64)  # 4 pages
        manager.ongoing_backup[5] = ("req-5", host_indices, 0.0, ())
        op = HybridStorageOperation(
            host_indices=host_indices, token_ids=list(range(16))
        )
        op.id = 5
        op.completed_tokens = 8  # only 2 of 4 pages backed
        manager.cache_controller.ack_backup_queue.get.return_value = op
        with self.assertLogs(
            "sglang.srt.disaggregation.decode_kvcache_offload_manager",
            level="WARNING",
        ):
            manager._check_backup_progress(1)

        self.assertEqual(manager.backup_failed_pages, 2)
        manager.decode_host_mem_pool.free.assert_called_once_with(host_indices)

    def test_init_auto_sizes_host_pool_and_respects_dcp_page_size(self):
        """DecodeKVCacheOffloadManager runs real auto_size_hicache and
        prepare_host_pool_config, propagates enable_metrics, and uses
        allocator.page_size when DCP is enabled."""
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
        from sglang.srt.mem_cache.pool_host import base as pool_host_base
        from sglang.srt.runtime_context import get_memory

        kv_pool = MHATokenToKVPool(
            size=128,
            page_size=4,
            dtype=torch.float16,
            head_num=2,
            head_dim=4,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        req_pool = SimpleNamespace(holds_state_slots=False)

        # Case 1: real auto_size_hicache shrinks default hicache_ratio under tight budget
        # and propagates enable_metrics=True to HiCacheController.
        rank_budget = 6_000
        host_free = pool_host_base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 4 * rank_budget
        allocator_plain = SimpleNamespace(
            page_size=4,
            hands_out_virtual_ids=False,
            storage=None,
            get_kvcache=lambda: kv_pool,
        )
        with (
            get_context().override_server_args(
                enable_metrics=True,
                hicache_storage_backend="file",
                hicache_storage_backend_extra_config=None,
                served_model_name="test-model",
                page_size=4,
                hicache_ratio=2.0,
                hicache_size=0,
                hicache_host_memory_fraction=0.5,
            ),
            patch("torch.distributed.get_world_size", return_value=1),
            patch.object(pool_host_base, "ranks_per_host", return_value=4),
            patch.object(
                pool_host_base, "available_host_memory_bytes", return_value=host_free
            ),
            patch(
                "sglang.srt.disaggregation.decode_kvcache_offload_manager.build_kv_host_pool",
                return_value=MagicMock(),
            ) as mock_build_host,
            patch(
                "sglang.srt.disaggregation.decode_kvcache_offload_manager.HiCacheController",
                return_value=MagicMock(),
            ) as mock_cc_cls,
        ):
            mgr = DecodeKVCacheOffloadManager(
                req_to_token_pool=req_pool,
                token_to_kv_pool_allocator=allocator_plain,
                tp_group=MagicMock(),
                tree_cache=MagicMock(),
                request_retirer=MagicMock(),
            )
            auto_sized_ratio = get_memory().hicache_ratio

        self.assertLess(auto_sized_ratio, 2.0)
        self.assertGreater(auto_sized_ratio, 0.0)
        self.assertEqual(mgr.page_size, 4)
        self.assertEqual(mock_build_host.call_args.kwargs["page_size"], 4)
        self.assertTrue(mock_cc_cls.call_args.kwargs["enable_storage_metrics"])
        self.assertEqual(mgr.backup_failed_pages, 0)

        # Case 2: DCP enabled -> allocator.page_size (page_size * attn_dcp_size) wins
        # over get_schedule().page_size and reaches prepare_host_pool_config / host pool.
        allocator_dcp = SimpleNamespace(
            page_size=8,
            hands_out_virtual_ids=False,
            storage=None,
            get_kvcache=lambda: kv_pool,
        )
        with (
            get_context().override_server_args(
                enable_metrics=True,
                hicache_storage_backend="file",
                hicache_storage_backend_extra_config=None,
                served_model_name="test-model",
                page_size=4,
                tp_size=2,
                dcp_size=2,
                hicache_ratio=2.0,
                hicache_size=0,
                hicache_host_memory_fraction=None,
            ),
            patch("torch.distributed.get_world_size", return_value=1),
            patch(
                "sglang.srt.disaggregation.decode_kvcache_offload_manager.build_kv_host_pool",
                return_value=MagicMock(),
            ) as mock_build_host_dcp,
            patch(
                "sglang.srt.disaggregation.decode_kvcache_offload_manager.HiCacheController",
                return_value=MagicMock(),
            ) as mock_cc_dcp,
        ):
            mgr_dcp = DecodeKVCacheOffloadManager(
                req_to_token_pool=req_pool,
                token_to_kv_pool_allocator=allocator_dcp,
                tp_group=MagicMock(),
                tree_cache=MagicMock(),
                request_retirer=MagicMock(),
            )

        self.assertEqual(mgr_dcp.page_size, 8)
        self.assertEqual(mock_build_host_dcp.call_args.kwargs["page_size"], 8)
        self.assertEqual(mock_cc_dcp.call_args.kwargs["page_size"], 8)

    def test_hybrid_backup_chunks_large_sidecar_and_clamps_completed_tokens(self):
        """ALL_PAGES sidecar backups exceeding STORAGE_BATCH_SIZE chunk cleanly
        for tuple prefix_keys, prefix_keys=None (decode offload), and backup_skip=True.
        """
        import threading
        from unittest.mock import PropertyMock

        from sglang.srt.mem_cache.hicache_storage import (
            STORAGE_BATCH_SIZE,
            PoolHitPolicy,
            PoolTransfer,
        )
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            HybridCacheController,
        )
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            StorageOperation as HybridStorageOperation,
        )

        total_pages = STORAGE_BATCH_SIZE + 5
        page_size = 4
        hashes = [f"h{i}" for i in range(total_pages)]
        host_indices = torch.arange(total_pages * page_size, dtype=torch.int64)

        cases = [
            (
                "tuple_prefix_writer_partial",
                ("p0",),
                False,
                False,
                (STORAGE_BATCH_SIZE + 2) * page_size,
            ),
            (
                "none_prefix_writer_partial",
                None,
                False,
                False,
                (STORAGE_BATCH_SIZE + 2) * page_size,
            ),
            ("none_prefix_skip_partial", None, True, False, 0),
            ("none_prefix_skip_full", None, True, True, total_pages * page_size),
        ]

        for name, prefix_keys, backup_skip, succeed_all, expected_tokens in cases:
            with self.subTest(case=name):
                transfer = PoolTransfer(
                    name=PoolName.INDEXER,
                    indices_from_pool=PoolName.KV,
                    hit_policy=PoolHitPolicy.ALL_PAGES,
                )
                op = HybridStorageOperation(
                    host_indices=host_indices,
                    token_ids=list(range(total_pages * page_size)),
                    hash_value=hashes,
                    prefix_keys=prefix_keys,
                    pool_transfers=[transfer],
                )

                seen_calls = []

                def fake_batch_set_v2(transfers, extra_info=None):
                    t = transfers[0]
                    seen_calls.append(
                        (
                            len(t.keys),
                            int(t.host_indices.numel()),
                            extra_info.prefix_keys,
                        )
                    )
                    if len(seen_calls) == 1 or succeed_all:
                        return {t.name: [True] * len(t.keys)}
                    # Fail the 3rd page of the second chunk -> total 128 + 2 = 130 pages
                    return {t.name: [True, True, False, True, True]}

                cc = object.__new__(HybridCacheController)
                cc.storage_stop_event = threading.Event()
                cc.page_size = page_size
                cc.should_backup = lambda _t: True
                cc.storage_backend = SimpleNamespace(batch_set_v2=fake_batch_set_v2)
                cc.page_set_func = lambda batch_hashes, _idx, _extra: True

                with patch.object(
                    HybridCacheController,
                    "backup_skip",
                    new_callable=PropertyMock,
                    return_value=backup_skip,
                ):
                    if succeed_all:
                        HybridCacheController._page_backup_with_stable_layout(cc, op)
                    else:
                        with self.assertLogs(
                            "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller",
                            level="WARNING",
                        ):
                            HybridCacheController._page_backup_with_stable_layout(
                                cc, op
                            )

                self.assertEqual(len(seen_calls), 2)
                self.assertEqual(seen_calls[0][0], STORAGE_BATCH_SIZE)
                self.assertEqual(seen_calls[0][1], STORAGE_BATCH_SIZE * page_size)
                self.assertEqual(seen_calls[1][0], 5)
                self.assertEqual(seen_calls[1][1], 5 * page_size)
                if prefix_keys is None:
                    self.assertIsNone(seen_calls[0][2])
                    self.assertIsNone(seen_calls[1][2])
                else:
                    self.assertEqual(list(seen_calls[0][2]), ["p0"])
                    self.assertEqual(
                        seen_calls[1][2], ["p0"] + hashes[:STORAGE_BATCH_SIZE]
                    )
                self.assertEqual(op.completed_tokens, expected_tokens)


if __name__ == "__main__":
    unittest.main()
