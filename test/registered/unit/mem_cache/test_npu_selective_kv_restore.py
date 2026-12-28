"""CPU tests for the request-owned Ascend DSA selective KV restore state."""

import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu.attention import (
    selective_kv_restore as restore_module,
)
from sglang.srt.mem_cache.common import materialize_selective_kv_restores
from sglang.srt.mem_cache.selective_kv_staging import GroupTransfer, SelectiveKVStaging
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestSelectiveKVRestore(CustomTestCase):
    def setUp(self):
        self.events = []
        self.host_pool = SimpleNamespace(
            layer_num=3,
            load_main_rows_for_layers=self.copy_group,
            submit_main_group=self.submit_group,
        )
        entry = SimpleNamespace(host_pool=self.host_pool, device_pool=None)
        self.controller = SimpleNamespace(
            mem_pool_host=SimpleNamespace(anchor_entry=entry),
            l2_transfer_engine=SimpleNamespace(
                host_to_device_stream=torch.cpu.Stream(),
                submit_host_to_device=self.load_component,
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

    def submit_group(self, host, device, layers, stream, *, timing):
        module = SimpleNamespace(Event=lambda: self.event("row"))
        group = GroupTransfer(layers, stream, module, 8, timing)
        if group.timing:
            group.timing[0].record()
        self.copy_group(host, device, layers)
        for layer in layers:
            group.record(layer)
        return group

    def test_component_loader_binds_the_submitted_component(self):
        from sglang.srt.mem_cache.pool_host import mla

        pool = Mock()
        host, device = torch.tensor([128]), torch.tensor([256])
        with patch.object(mla, "TransferDirection", create=True) as direction:
            for component in ("index", "main"):
                source = mla.MLAComponentSource(pool, component)
                load = source.make_host_to_device_layer_loader()
                load(None, host, device, 0, "kernel_ascend", is_draft=False)
                pool._transfer_selective_pool_pages.assert_called_with(
                    host, device, direction.H2D, component
                )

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

    def test_private_restore_pins_all_sources_until_the_last_read(self):
        from array import array

        from sglang.srt.environ import envs
        from sglang.srt.mem_cache.base_prefix_cache import (
            InitLoadBackParams,
            InsertParams,
        )
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.common import discard_unadmitted_restore
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.test.tree_slots import tree_slots_of

        full = ComponentType.FULL
        cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=None,
                token_to_kv_pool_allocator=None,
                page_size=2,
                tree_slots=tree_slots_of((full,)),
                tree_core_backend="python",
            )
        )
        cache.cache_controller = self.controller
        cache.load_back_threshold = 2
        cache.selective_restore_groups = {0: range(1)}
        cache.is_write_back = True
        slots = torch.arange(4)
        allocator = cache.token_to_kv_pool_allocator = SimpleNamespace(
            pools_share_memory=False,
            hands_out_virtual_ids=False,
            owner_available_size=lambda: 8,
            alloc=Mock(return_value=slots),
            free=Mock(),
        )
        core = cache.tree_core
        core.set_hicache_enabled()

        def drain(result):
            self.assertFalse(result.cache_actions)
            result.device_frees.clear()
            freed = result.host_frees.pop(full, [])
            return torch.cat(freed).tolist() if freed else []

        # Two host-only nodes, each contributing a page to A's private load.
        nodes = []
        for length in (2, 4):
            step = core.begin_insert(
                InsertParams(
                    key=RadixKey(array("q", range(length))),
                    value=torch.arange(2, 2 + length),
                )
            )
            while step.result is None:
                step = core.resume_insert()
            core.end_insert()
            nodes.append(step.result.last_device_node)
        parent, child = nodes
        for node in nodes:
            rows, _ = core.build_backup_spec(node)
            core.commit_backup(node, rows + 10, {})
            core.mark_write_through_pending([node], node)
            core.finish_write_through([node], node)
        for node in reversed(nodes):
            drain(core.demote(node))

        req = SimpleNamespace(
            kv=SimpleNamespace(holds_kv=False, mamba_pool_idx=None),
            rid="A",
            last_node=core.root_node.id,
            prefix_len=0,
            skip_radix_cache_insert=False,
            session=None,
            selective_kv_restore=None,
        )
        params = InitLoadBackParams(child, 4, req=req, allow_selective=True)
        with (
            patch.object(
                self.controller.l2_transfer_engine,
                "submit_host_to_device",
                side_effect=RuntimeError("transfer failed"),
            ),
            self.assertRaisesRegex(RuntimeError, "transfer failed"),
        ):
            cache.init_load_back(params)
        allocator.free.assert_called_once_with(slots)
        self.assertFalse(cache.transfers_in_flight())
        allocator.free.reset_mock()
        self.assertEqual(cache.init_load_back(params), (4, req.last_node))
        req.host_loaded_length = req.prefix_len = 4
        discard_unadmitted_restore(req, cache)
        discard_unadmitted_restore(req, cache)
        allocator.free.assert_called_once_with(slots)
        self.assertEqual((req.prefix_len, req.host_loaded_length), (0, 0))

        self.assertEqual(cache.init_load_back(params), (4, req.last_node))
        self.assertTrue(cache.transfers_in_flight())
        state = req.selective_kv_restore
        self.restore_group(state, 0, torch.tensor([[0, 2]]))
        # B loads the parent normally. Its ACK makes the duplicate a candidate
        # for reclaim even though A's leaf remains pinned.
        self.controller.load = Mock(return_value=torch.arange(6, 8))
        self.controller.ack_load_queue = [
            SimpleNamespace(finish_event=Mock(), node_ids=[parent])
        ]
        self.assertTrue(cache.load_back(parent))
        cache.loading_check(finish_count=1)
        with envs.SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM.override(False):
            self.assertEqual(drain(core.drive_host_eviction(full, 4)), [])
            materialize_selective_kv_restores([req])
            self.assertFalse(cache.transfers_in_flight())
            self.assertCountEqual(
                drain(core.drive_host_eviction(full, 4)), state.host_rows.tolist()
            )

    def test_anchor_groups_cover_shared_index_spans(self):
        groups = restore_module.anchor_groups(7, lambda i: i not in {0, 2, 5})
        self.assertEqual(
            {key: list(value) for key, value in groups.items()},
            {0: [0, 1], 2: [2, 3, 4], 5: [5, 6]},
        )
        with self.assertRaises(ValueError):
            restore_module.anchor_groups(3, lambda i: i == 0)

    def test_packed_rows_keep_their_bytes_across_pages(self):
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
                self.addCleanup(staging.close)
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
        self.assertIs(first._group, second._group)
        for layer in (0, 1):
            for state in (first, second):
                state.wait_for_layer(layer)
        restore_module.restore_selected_main_kv(2, topk, batch)
        self.assertEqual(
            [entry for entry in self.events if entry[0] == "copy"],
            [
                ("copy", [11, 13, 12, 14], [100, 102, 201, 203], [0, 1]),
                ("copy", [11, 13, 12, 14], [100, 102, 201, 203], [2]),
            ],
        )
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
                    [
                        (
                            "copy",
                            [row for row, _ in expected],
                            [slot for _, slot in expected],
                            [0, 1],
                        )
                    ],
                )
                for state in states:
                    self.assertFalse(state.materialized)
                    state.release()

    def test_group_publishes_each_layer_after_all_its_chunks(self):
        host = torch.arange(3 * 4 * 2 * 8, dtype=torch.uint8).view(3, 4, 2, 1, 8)
        device = torch.zeros_like(host.transpose(0, 1).contiguous())
        staging = SelectiveKVStaging(host, device, 2, 4, chunk_size=2)
        self.addCleanup(staging.close)
        sources = torch.tensor([4, 0, 1, 5, 3])
        slots = torch.tensor([2, 4, 0, 5, 1])
        expected = torch.zeros_like(device)
        for src, dest in zip(sources.tolist(), slots.tolist()):
            expected[:, dest // 2, dest % 2] = host[src // 2, :, src % 2]
        second_layer, resume = Event(), Event()
        copy = staging._copy_chunk

        def gated_copy(layer, rows, indices):
            if layer == 1:
                second_layer.set()
                if not resume.wait(10):
                    raise RuntimeError("Timed out waiting to resume group")
            copy(layer, rows, indices)

        with (
            patch.object(staging, "_copy_chunk", gated_copy),
            patch.object(
                staging, "_upload_indices", wraps=staging._upload_indices
            ) as upload,
        ):
            try:
                group = staging.submit_group(
                    sources, slots, range(4), torch.cpu.Stream(), timing=False
                )
                self.assertTrue(second_layer.wait(5))
                self.assertTrue(group.ready[0].done())
                self.assertFalse(group.ready[1].done())
                group.wait(0)
                self.assertTrue(torch.equal(device[0], expected[0]))
                self.assertFalse(device[1:].any())
            finally:
                resume.set()
            group.wait(3)
            self.assertEqual(upload.call_count, 3)
            self.assertTrue(torch.equal(device, expected))

    def test_group_failure_drains_before_bulk_fallback(self):
        host = torch.ones((2, 3, 2, 1, 8), dtype=torch.uint8)
        device = torch.zeros((3, 2, 2, 1, 8), dtype=torch.uint8)
        staging = SelectiveKVStaging(host, device, 2, 3)
        self.addCleanup(staging.close)
        self.host_pool.submit_main_group = staging.submit_group
        state = self.state(range(4), "req", groups={0: range(3)}, host_rows=range(4))
        stream = self.controller.l2_transfer_engine.host_to_device_stream
        copy = staging._copy_chunk

        def fail(layer, rows, indices):
            if layer == 1:
                raise RuntimeError("scatter failed")
            copy(layer, rows, indices)

        with (
            patch.object(staging, "_copy_chunk", fail),
            patch.object(
                stream,
                "synchronize",
                create=True,  # torch.cpu.Stream has no device work to synchronize.
                side_effect=lambda: self.events.append(("h2d", "sync")),
            ),
        ):
            self.restore_group(state, 0, torch.tensor([[4, 6]]))
            state.wait_for_layer(0)
            self.assertFalse(state.materialized)
            with self.assertLogs(restore_module.logger, level="ERROR"):
                state.wait_for_layer(1)
        self.assertTrue(state.materialized)
        self.assertEqual(
            self.events[-4:],
            [
                ("h2d", "sync"),
                ("main", [0, 1, 2, 3], [0, 1, 2, 3]),
                ("main", "sync"),
                ("release", "req"),
            ],
        )

    def test_early_decode_waits_for_group_and_only_fills_missing_rows(self):
        state = self.state(range(4), "req", groups={0: range(3)})
        self.restore_group(state, 0, torch.tensor([[-1, 3, 8]]))
        self.assertIsNone(state._group)
        self.restore_group(state, 0, torch.tensor([[4, 6]]))
        state.wait_for_layer(0)
        state.materialize()
        self.assertEqual(
            [entry for entry in self.events if entry[0] == "copy"],
            [
                ("copy", [11, 13], [0, 2], [0, 1, 2]),
                ("copy", [12, 14], [1, 3], [0, 1, 2]),
            ],
        )
        self.assertEqual(self.events.count(("row", "wait")), 2)
        self.assertEqual(self.events[-1], ("release", "req"))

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
                        materialize_selective_kv_restores(reqs)
                else:
                    materialize_selective_kv_restores(reqs)
                    first_sync = self.events.index(("row", "sync"))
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


if __name__ == "__main__":
    unittest.main()
