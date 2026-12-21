"""CPU tests for the request-owned Ascend DSA selective KV restore state."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from sglang.srt.hardware_backend.npu.attention import (
    selective_kv_restore as restore_module,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestSelectiveKVRestore(CustomTestCase):
    def setUp(self):
        self.events = []
        self.host_pool = SimpleNamespace(
            layer_num=3, load_main_rows_for_layers=self.copy_group
        )
        entry = SimpleNamespace(host_pool=self.host_pool, device_pool=None)
        self.controller = SimpleNamespace(
            mem_pool_host=SimpleNamespace(anchor_entry=entry),
            l2_transfer_engine=SimpleNamespace(
                submit_host_to_device=self.load_component
            ),
        )
        events = patch.object(
            restore_module,
            "_make_device_event",
            side_effect=lambda _: self.event("row"),
        )
        events.start()
        self.addCleanup(events.stop)

    def event(self, component):
        return SimpleNamespace(
            wait=lambda: self.events.append((component, "wait")),
            record=lambda: self.events.append((component, "record")),
            synchronize=lambda: self.events.append((component, "sync")),
        )

    def load_component(self, transfers, *, transfer_layer_id_max):
        (transfer,) = transfers
        component = transfer.host_pool.component
        self.events.append(
            (
                component,
                transfer.host_indices.tolist(),
                transfer.device_indices.tolist(),
            )
        )
        return SimpleNamespace(finish_event=self.event(component), timing_enabled=False)

    def copy_group(self, host, device, layers):
        self.events.append(("copy", host.tolist(), device.tolist(), list(layers)))
        return len(host) * len(layers) * 8

    def restore_group(self, state, layer, topk):
        restore_module.restore_selected_main_kv(
            layer,
            topk,
            SimpleNamespace(
                selective_kv_restores=[state], extend_seq_lens_cpu=[topk.shape[0]]
            ),
        )

    def state(self, device_slots, tag, groups=None, prefix_start=4, host_rows=None):
        return restore_module.SelectiveKVRestore(
            self.controller,
            {0: range(2), 2: range(2, 3)} if groups is None else groups,
            prefix_start=prefix_start,
            host_rows=torch.tensor(
                [11, 12, 13, 14] if host_rows is None else host_rows,
                dtype=torch.int64,
            ),
            device_slots=torch.tensor(device_slots, dtype=torch.int64),
            release_host=lambda: self.events.append(("release", tag)),
        )

    def test_load_back_transfers_hands_the_host_lock_to_the_request(self):
        from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
        from sglang.srt.mem_cache.base_prefix_cache import InitLoadBackParams
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.common import discard_unadmitted_restore
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.test.tree_slots import tree_slots_of

        # Exercise native admission and capacity checking with a four-row FULL hit.
        kv_pool = MHATokenToKVPool(
            size=8,
            page_size=2,
            dtype=torch.float16,
            head_num=1,
            head_dim=8,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        allocator = TokenToKVPoolAllocator(
            size=8,
            dtype=torch.float16,
            device="cpu",
            kvcache=kv_pool,
            need_sort=False,
        )
        req_pool = ReqToTokenPool(
            size=2, row_width=8, device="cpu", enable_memory_saver=False
        )
        cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=req_pool,
                token_to_kv_pool_allocator=allocator,
                page_size=2,
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )
        cache.cache_controller = self.controller
        cache.linker = cache.buffer_pipeline = None
        cache.load_back_threshold = 2
        cache._components_tuple = ()
        cache.selective_restore_groups = {0: range(3)}
        cache.ongoing_selective_restores = set()
        cache.queued_backups = cache.ongoing_write_through = (
            cache.ongoing_load_back
        ) = {}
        cache.ongoing_backup = cache.ongoing_prefetch = {}
        cache.slot_id = lambda _: "full"
        cache._build_sidecar_transfers = lambda *args: []
        cache._mamba_host_only_checkpoint = lambda: False
        slots = torch.arange(4)
        cache.token_to_kv_pool_allocator = SimpleNamespace(
            pools_share_memory=False,
            owner_available_size=lambda: 4,
            alloc=Mock(return_value=slots),
            free=Mock(),
        )
        cache.tree_core = SimpleNamespace(
            enable_storage=False,
            page_size=2,
            is_full_device_evicted=lambda node: True,
            build_load_back_spec=Mock(
                return_value=(SimpleNamespace(host_indices=slots), {})
            ),
        )
        cache.inc_lock_ref = cache.inc_host_lock_ref = Mock(
            return_value=SimpleNamespace(delta=0, to_dec_params=lambda: "pin")
        )
        cache.dec_lock_ref, cache.dec_host_lock_ref = Mock(), Mock()
        req = SimpleNamespace(
            kv=SimpleNamespace(holds_kv=False),
            rid="req",
            last_node=1,
            prefix_len=2,
            skip_radix_cache_insert=False,
            session=None,
            selective_kv_restore=None,
        )
        params = InitLoadBackParams(2, 4, req=req, allow_selective=True)

        self.assertEqual(cache.init_load_back(params), (4, req.last_node))
        cache.tree_core.build_load_back_spec.assert_called_once()
        cache.dec_lock_ref.assert_called_once_with(2, "pin")
        cache.dec_host_lock_ref.assert_not_called()
        self.assertTrue(cache.load_back_is_cache_owned())
        self.assertTrue(cache.transfers_in_flight())
        req.host_loaded_length = 4
        req.prefix_len += req.host_loaded_length
        discard_unadmitted_restore(req, cache)
        discard_unadmitted_restore(req, cache)
        self.assertIsNone(req.selective_kv_restore)
        self.assertEqual((req.prefix_len, req.host_loaded_length), (2, 0))
        cache.token_to_kv_pool_allocator.free.assert_called_once_with(slots)
        self.assertFalse(cache.transfers_in_flight())
        cache.dec_host_lock_ref.assert_called_once_with(2, "pin")

        cache.token_to_kv_pool_allocator.free.reset_mock()
        with (
            patch.object(
                self.controller.l2_transfer_engine,
                "submit_host_to_device",
                side_effect=RuntimeError("transfer failed"),
            ),
            self.assertRaisesRegex(RuntimeError, "transfer failed"),
        ):
            cache.init_load_back(params)
        cache.token_to_kv_pool_allocator.free.assert_called_once_with(slots)
        self.assertIsNone(req.selective_kv_restore)
        self.assertEqual(cache.dec_lock_ref.call_count, 2)
        self.assertEqual(cache.dec_host_lock_ref.call_count, 2)

    def test_anchor_groups_cover_shared_index_spans(self):
        groups = restore_module.anchor_groups(7, lambda i: i not in {0, 2, 5})
        self.assertEqual(
            {key: list(value) for key, value in groups.items()},
            {0: [0, 1], 2: [2, 3, 4], 5: [5, 6]},
        )
        with self.assertRaises(ValueError):
            restore_module.anchor_groups(3, lambda i: i == 0)

    def test_packed_rows_keep_their_bytes_across_pages(self):
        from sglang.srt.mem_cache.selective_kv_staging import SelectiveKVStaging

        generator = torch.Generator().manual_seed(73)
        host = torch.randint(
            256, (2, 3, 2, 1, 656), dtype=torch.uint8, generator=generator
        )
        for dtype in (torch.int8, torch.float8_e4m3fn, torch.bfloat16):
            with self.subTest(dtype=dtype):
                device = torch.zeros((3, 2, 2, 1, 656), dtype=torch.uint8)
                expected = device.clone()
                # Host row 3 moves to slot 0 and row 0 to slot 2 in layer 1.
                expected[1, 0, 0] = host[1, 1, 1]
                expected[1, 1, 0] = host[0, 1, 0]
                staging = SelectiveKVStaging(host.view(dtype), device.view(dtype), 2, 3)
                staging.copy(torch.tensor([3, 0]), torch.tensor([0, 2]), [1])
                self.assertTrue(torch.equal(device, expected))

    def test_each_layer_loads_its_query_union_and_completes_history_for_decode(self):
        groups = restore_module.anchor_groups(2, lambda _: False)
        state = self.state([100, 101, 102, 103], "req", groups=groups)
        # L1 ends at position 3, L2 covers 4..7, and position 8 is new.
        for layer, indices in enumerate(
            ([[3, 4, 5], [5, -1, 8]], [[5, 7, 3], [7, -1, 8]])
        ):
            topk = torch.tensor(indices)
            original = topk.clone()
            self.restore_group(state, layer, topk)
            torch.testing.assert_close(topk, original)

        def rows_copied():
            rows = set()
            for event in self.events:
                if event[0] == "copy":
                    _, sources, slots, layers = event
                    for layer in layers:
                        rows.update(
                            (layer, row, slot) for row, slot in zip(sources, slots)
                        )
            return rows

        self.assertEqual(
            rows_copied(),
            {(0, 11, 100), (0, 12, 101), (1, 12, 101), (1, 14, 103)},
        )
        state.materialize()
        self.assertEqual(
            rows_copied(),
            {(layer, 11 + i, 100 + i) for layer in groups for i in range(4)},
        )

    def test_shared_host_prefix_keeps_request_slots_separate_in_mixed_batch(self):
        first = self.state([100, 101, 102, 103], "first")
        second = self.state([200, 201, 202, 203], "second")
        first.wait_for_index()
        second.wait_for_index()
        batch = SimpleNamespace(
            selective_kv_restores=[first, None, second],
            extend_seq_lens_cpu=[2, 1, 1],
        )
        topk = torch.tensor([[4, -1], [4, 6], [4, 7], [5, 7]])
        restore_module.restore_selected_main_kv(0, topk, batch)
        copies = [entry for entry in self.events if entry[0] == "copy"]
        self.assertEqual(
            copies,
            [
                ("copy", [11, 13], [100, 102], [0, 1]),
                ("copy", [12, 14], [201, 203], [0, 1]),
            ],
        )
        restore_module.restore_selected_main_kv(2, topk, batch)
        self.assertIn(("copy", [11, 13], [100, 102], [2]), self.events)
        first.release()
        second.release()
        first.release()
        self.assertEqual(self.events.count(("release", "first")), 1)
        self.assertEqual(self.events.count(("release", "second")), 1)

    def test_tp_local_topk_crosses_requests_and_ignores_padding(self):
        from sglang.srt.layers.attention.dsa.dsa_token_shard_layout import (
            plan_dsa_token_shard,
        )

        # TP4 splits seven queries into pairs. Rank 1 straddles two requests,
        # rank 3 has only one query, and its padding names a valid host row.
        lengths = [3, 2, 2]
        for rank, topk, expected in (
            (1, [[4], [5]], [(11, 100), (12, 201)]),
            (3, [[6], [7]], [(13, 302)]),
            (
                None,
                [[4], [4], [4], [5], [5], [6], [6], [7]],
                [(11, 100), (12, 201), (13, 302)],
            ),
        ):
            with self.subTest(rank=rank):
                self.events.clear()
                states = [self.state(range(i, i + 4), i) for i in (100, 200, 300)]
                batch = SimpleNamespace(
                    selective_kv_restores=states,
                    extend_seq_lens_cpu=lengths,
                    npu_indexer_topk_is_local=rank is not None,
                )
                if rank is not None:
                    batch.npu_dsa_token_shard_plan = plan_dsa_token_shard(
                        lengths, [11, 10, 10], 4, rank
                    )
                restore_module.restore_selected_main_kv(0, torch.tensor(topk), batch)
                self.assertEqual(
                    [e for e in self.events if e[0] == "copy"],
                    [("copy", [row], [slot], [0, 1]) for row, slot in expected],
                )
                for state in states:
                    self.assertFalse(state.materialized)
                    state.release()

    def test_batch_queues_before_sync_and_releases_all_on_failure(self):
        for failure in (None, "enqueue_materialize", "finish_materialize"):
            with self.subTest(failure=failure):
                self.events.clear()
                reqs = [
                    SimpleNamespace(
                        selective_kv_restore=self.state(range(i, i + 4), i),
                        skip_radix_cache_insert=False,
                    )
                    for i in (100, 200, 300)
                ]
                if failure:
                    with (
                        patch.object(
                            reqs[1].selective_kv_restore,
                            failure,
                            side_effect=RuntimeError("copy failed"),
                        ),
                        self.assertRaisesRegex(RuntimeError, "copy failed"),
                    ):
                        restore_module.materialize_selective_kv_restores(reqs)
                else:
                    restore_module.materialize_selective_kv_restores(reqs)
                    first_sync = self.events.index(("index", "sync"))
                    self.assertIn(
                        ("copy", [11, 12, 13, 14], [300, 301, 302, 303], [2]),
                        self.events[:first_sync],
                    )
                for req, tag in zip(reqs, (100, 200, 300)):
                    self.assertEqual(self.events.count(("release", tag)), 1)
                    self.assertIsNone(req.selective_kv_restore)
                    completed = failure is None or (
                        failure == "finish_materialize" and tag == 100
                    )
                    self.assertEqual(req.skip_radix_cache_insert, not completed)

    def test_metrics_count_only_transferred_payload_once(self):
        self.host_pool.page_size = 2
        self.host_pool.index_k_buffer = torch.empty((2, 1, 2, 1, 8), dtype=torch.int8)
        self.host_pool.index_k_scale_buffer = torch.empty((2, 1, 2, 1, 1))
        metrics = Mock()
        state = restore_module.SelectiveKVRestore(
            self.controller,
            {0: range(2)},
            4,
            torch.arange(4),
            torch.arange(4),
            lambda: None,
            metrics=metrics,
        )
        start = Mock()
        start.elapsed_time.return_value = 2.0
        with patch(
            "sglang.srt.mem_cache.l2_transfer.make_timing_event_pair",
            return_value=(start, self.event("row"), True),
        ):
            self.restore_group(state, 0, torch.tensor([[4, 4]]))
            state.release()
            state.release()
        metrics.increment_load_back_num_tokens.assert_called_once_with(
            num_tokens=4, pool="kv"
        )
        # Index plus scales for all four tokens, one main row on two layers.
        metrics.increment_load_back_num_bytes.assert_called_once_with(
            4 * (8 + 4) + 2 * 8
        )
        metrics.observe_load_back_duration.assert_called_once_with(0.002)

    def test_partial_pages_skip_checkpoint_and_are_freed_after_host_release(self):
        from sglang.srt.mem_cache import common

        state = self.state([100, 101, 102, 103], "req")
        req = SimpleNamespace(
            selective_kv_restore=state,
            finished_len=None,
            finished=lambda: False,
            skip_radix_cache_insert=False,
            extend_end=8,
            prefix_len=4,
            lock="tree-lock",
            kv_rotation_base=None,
            owned_kv_len=lambda: 8,
            refresh_fill_ids=lambda: self.events.append("refresh"),
        )
        req.kv = SimpleNamespace(
            holds_kv=True,
            is_kv_released=False,
            cache_protected_len=4,
            req_pool_idx=0,
            kv_committed_len=8,
            kv_allocated_len=8,
            mark_kv_released=lambda: self.events.append("released"),
        )
        tree = SimpleNamespace(
            supports_mamba=lambda: False,
            fences_loads_behind_forward=True,
            logical_page_size=2,
            checkpoint=lambda *a, **k: self.events.append("publish"),
            claim_kv_row=lambda req: False,
            free_kv_row=lambda kv, spans, *, rotation_base: self.events.append(
                ("free", spans)
            ),
            unlock=lambda lock: self.events.append("unlock-tree"),
            on_release=lambda req, checkpointed: self.assertFalse(checkpointed),
            req_to_token_pool=SimpleNamespace(free=lambda req: None),
            token_to_kv_pool_allocator=SimpleNamespace(
                page_size=2, storage=SimpleNamespace(release_row=lambda req: None)
            ),
        )
        self.restore_group(state, 0, torch.tensor([[4, 4, -1]]))
        with patch.object(common, "get_disagg") as disagg:
            disagg.return_value.disaggregation_decode_radix_cache_prompt_only = False
            common.checkpoint_kv_cache(req, tree)
        self.assertEqual(req.prefix_len, 8)
        self.assertNotIn("publish", self.events)
        with (
            patch.object(common, "_release_overallocated_kv_indices"),
            patch.object(
                common,
                "kv_storage_of",
                return_value=SimpleNamespace(release_row=lambda req: None),
            ),
            patch.object(
                common,
                "get_spec",
                return_value=SimpleNamespace(speculative_algorithm=None),
            ),
            patch.object(
                common,
                "get_serving",
                return_value=SimpleNamespace(strip_thinking_cache=False),
            ),
        ):
            common.release_kv_cache(req, tree, checkpoint=True)
        self.assertNotIn("publish", self.events)
        self.assertIsNone(req.selective_kv_restore)
        self.assertLess(
            self.events.index(("release", "req")), self.events.index(("free", [(4, 8)]))
        )
        self.assertLess(
            self.events.index(("row", "sync")), self.events.index(("release", "req"))
        )
        self.assertEqual(self.events[-1], "released")

    def test_retraction_materializes_before_backing_up_request_pages(self):
        from sglang.srt.mem_cache import common

        state = self.state([100, 101, 102, 103], "req")
        req = SimpleNamespace(selective_kv_restore=state)
        saved = []
        req.offload_kv_cache = lambda *args: saved.append(state.materialized)
        with patch.object(common, "retraction_needs_rebootstrap", return_value=False):
            self.assertTrue(
                common.backup_kv_cache(
                    req, None, None, SimpleNamespace(state=None), "cpu_tensor"
                )
            )
        self.assertEqual(saved, [True])
        self.assertIsNone(req.selective_kv_restore)


if __name__ == "__main__":
    unittest.main()
