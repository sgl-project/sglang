# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SCALA integration guards that survive the unified engine: allocator
quarantine epochs, scheduler reclamation bubbles, graph preflight, and the
server-args fail-closed configuration."""

import ast
import unittest
from array import array
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

from sglang.srt import server_args as server_args_module
from sglang.srt.arg_groups import cuda_graph_hook, overrides, pipeline
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.scala.decode_state_machine import (
    SCALA_STATE_CONSUMED,
    SCALA_STATE_READY,
    SCALA_STATE_TRANSITIONS,
)


class _ScalaAllocator:
    """An allocator double the shared hooks see as SCALA: its class is
    registered with the allocator base and it carries a ledger."""

    scala_ledger = object()
    page_size = 4

    def __init__(self, *, available=0, quarantined=0):
        self.available = available
        self.scala_quarantined_size = quarantined

    def available_size(self):
        return self.available


BaseTokenToKVPoolAllocator.register(_ScalaAllocator)


class TestScalaIntegrationGuards(unittest.TestCase):
    def test_server_args_has_no_scala_policy_implementation(self):
        source = Path(server_args_module.__file__).read_text()
        tree = ast.parse(source)

        direct_reads = sorted(
            (node.lineno, node.attr)
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and isinstance(node.ctx, ast.Load)
            and node.attr in {"enable_scala", "scala_resident_layers"}
        )
        self.assertEqual(direct_reads, [])

        direct_model_imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module is not None:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            direct_model_imports.extend(
                (node.lineno, name)
                for name in names
                if name == "sglang.srt.scala" or name.startswith("sglang.srt.scala.")
            )
        direct_model_imports.sort()
        self.assertEqual(direct_model_imports, [])
        self.assertNotIn("SCALA requires", source)
        self.assertNotIn("SCALA does not support", source)
        self.assertNotIn("SCALA supports only", source)

        # The resolution steps reach the policy only through its entry points:
        # one bare call each, on the record, and one read of the flag.
        expected_sites = {
            pipeline: (
                ["apply_scala_prefill_buckets", "validate_scala_final_configuration"],
                [],
            ),
            cuda_graph_hook: (["configure_scala_cuda_graph"], []),
            overrides: ([], ["cfg.enable_scala"]),
        }
        for module, (entry_points, flag_reads) in expected_sites.items():
            with self.subTest(module=module.__name__):
                source = Path(module.__file__).read_text()
                tree = ast.parse(source)
                self.assertNotIn("SCALA requires", source)
                self.assertNotIn("SCALA does not support", source)
                self.assertNotIn("SCALA supports only", source)

                imported = []
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.module is not None:
                        names = [(node.module, alias.name) for alias in node.names]
                    elif isinstance(node, ast.Import):
                        names = [(alias.name, None) for alias in node.names]
                    else:
                        continue
                    imported.extend(
                        (module_name, name)
                        for module_name, name in names
                        if "scala" in module_name or (name and "scala" in name)
                    )
                self.assertEqual(
                    sorted(imported),
                    sorted(
                        ("sglang.srt.scala_server_args", name) for name in entry_points
                    ),
                )

                bare_calls = [
                    statement.value
                    for statement in ast.walk(tree)
                    if isinstance(statement, ast.Expr)
                    and isinstance(statement.value, ast.Call)
                ]
                for name in entry_points:
                    references = [
                        node
                        for node in ast.walk(tree)
                        if isinstance(node, ast.Name) and node.id == name
                    ]
                    self.assertEqual(len(references), 1, name)
                    (site,) = [
                        node for node in bare_calls if node.func is references[0]
                    ]
                    self.assertEqual(
                        [ast.unparse(arg) for arg in site.args], ["server_args"]
                    )
                    self.assertEqual(site.keywords, [])

                self.assertEqual(
                    [
                        ast.unparse(node)
                        for node in ast.walk(tree)
                        if isinstance(node, ast.Attribute)
                        and isinstance(node.ctx, ast.Load)
                        and node.attr in {"enable_scala", "scala_resident_layers"}
                    ],
                    flag_reads,
                )

    def test_unified_radix_free_uses_host_physical_page_ids(self):
        """A request row is freed in ranges; SCALA pairs them with exact page owners."""
        from sglang.srt.scala.tree_cache import ScalaUnifiedRadixCache

        allocator = Mock(spec=BaseTokenToKVPoolAllocator)
        allocator.scala_ledger = object()
        allocator.page_size = 64
        kv_indices = torch.arange(64, 80, dtype=torch.int64)
        req_to_token = torch.zeros((1, 128), dtype=torch.int64)
        req_to_token[0, 64:80] = kv_indices
        cache = ScalaUnifiedRadixCache.__new__(ScalaUnifiedRadixCache)
        cache.tree_core = SimpleNamespace(page_size=64)
        cache.token_to_kv_pool_allocator = allocator
        cache.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
        kv = SimpleNamespace(
            req_pool_idx=0, scala_kv_pages=[11, 7, 23], restore_done_event=None
        )

        cache.free_kv_row(kv, [(64, 80)])

        allocator.free_segments.assert_not_called()
        allocator.free.assert_called_once()
        (freed,) = allocator.free.call_args.args
        self.assertTrue(torch.equal(freed, kv_indices))
        self.assertEqual(allocator.free.call_args.kwargs, {"host_page_ids": (7,)})

    def test_rope_fused_store_is_native_only(self):
        from sglang.srt.layers import radix_attention

        fused = "sglang.srt.layers.attention.fused_set_kv_buffer"
        attention = radix_attention.RadixAttention(
            num_heads=2, head_dim=4, scaling=0.5, num_kv_heads=1, layer_id=7
        )
        q, k, v = torch.zeros(1, 8), torch.zeros(1, 4), torch.zeros(1, 4)
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        for runtime in (None, Mock()):
            rope = Mock(return_value=(q, k))
            attention.set_rope(rope)
            with (
                patch.object(radix_attention, "get_runtime", return_value=runtime),
                patch.object(radix_attention, "padded_extend_real_tokens", return_value=None),
                patch.object(radix_attention, "get_attn_backend") as backend,
                patch(f"{fused}.enable_fused_set_kv_buffer", return_value=True),
                patch(f"{fused}.create_fused_set_kv_buffer_arg") as create,
            ):
                attention.forward(q, k, v, batch, positions=torch.zeros(1))
            self.assertEqual(create.call_count, int(runtime is None))
            self.assertEqual(
                "fused_set_kv_buffer_arg" in rope.call_args.kwargs, runtime is None
            )
            self.assertIs(backend.return_value.forward.call_args.args[5], runtime is not None)

    def test_radix_attention_is_the_common_state_consumer_hook(self):
        from sglang.srt.layers.radix_attention import RadixAttention

        attention = RadixAttention(
            num_heads=2,
            head_dim=4,
            scaling=0.5,
            num_kv_heads=1,
            layer_id=7,
        )
        forward_batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        output = object()
        runtime = SimpleNamespace(
            begin_state_consumer=Mock(), end_state_consumer=Mock()
        )
        with (
            patch(
                "sglang.srt.layers.radix_attention.get_runtime",
                return_value=runtime,
            ),
            patch.object(attention, "_forward_impl", return_value=output),
        ):
            self.assertIs(attention.forward(None, None, None, forward_batch), output)
        runtime.begin_state_consumer.assert_called_once_with(7, decode=True)
        runtime.end_state_consumer.assert_called_once_with(7, decode=True)

        # Disabled SCALA returns the native attention result without invoking
        # any state consumer or changing forward inputs/configuration.
        native_output = object()
        with (
            patch(
                "sglang.srt.layers.radix_attention.get_runtime",
                return_value=None,
            ),
            patch.object(attention, "_forward_impl", return_value=native_output),
        ):
            self.assertIs(
                attention.forward(None, None, None, forward_batch), native_output
            )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_paged_allocator_quarantines_free_for_two_overlap_epochs(self):
        from sglang.srt.scala.allocator import ScalaPagedTokenToKVPoolAllocator

        for need_sort in (False, True):
            with self.subTest(need_sort=need_sort):
                allocator = ScalaPagedTokenToKVPoolAllocator(
                    size=12,
                    page_size=4,
                    dtype=torch.bfloat16,
                    device="cuda",
                    kvcache=None,
                    need_sort=need_sort,
                )
                first = allocator.alloc(8)
                self.assertEqual(allocator.take_scala_allocated_pages(), (1, 2))

                allocator.free_group_begin()
                allocator.free(first[:4], host_page_ids=(1,))
                allocator.free_group_end()
                self.assertEqual(allocator.scala_quarantined_page_count, 1)
                self.assertEqual(allocator.available_size(), 4)

                # The only immediately reusable page is the never-allocated 3.
                untouched = allocator.alloc(4)
                self.assertEqual(untouched.cpu().tolist(), [12, 13, 14, 15])
                self.assertEqual(allocator.take_scala_allocated_pages(), (3,))

                # Result U-1 was processed after U launched: page 1 advances to
                # the older epoch but remains invisible to U+1 allocation.
                allocator.retire_scala_pages(has_inflight_consumer=True)
                self.assertEqual(allocator.available_size(), 0)
                self.assertIsNone(allocator.alloc(4))

                # Processing U retires the last consumer. Page 1 is now the
                # only page available for U+2 and is published exactly once.
                allocator.retire_scala_pages(has_inflight_consumer=True)
                self.assertEqual(allocator.available_size(), 4)
                reused = allocator.alloc(4)
                self.assertEqual(reused.cpu().tolist(), [4, 5, 6, 7])
                self.assertEqual(allocator.take_scala_allocated_pages(), (1,))
                self.assertEqual(allocator.scala_quarantined_page_count, 0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_paged_allocator_rejects_duplicate_retirement_in_either_epoch(self):
        from sglang.srt.scala.allocator import ScalaPagedTokenToKVPoolAllocator

        allocator = ScalaPagedTokenToKVPoolAllocator(
            size=12,
            page_size=4,
            dtype=torch.bfloat16,
            device="cuda",
            kvcache=None,
            need_sort=False,
        )
        first = allocator.alloc(8)
        self.assertEqual(allocator.take_scala_allocated_pages(), (1, 2))

        allocator.free(first[:4], host_page_ids=(1,))
        with self.assertRaisesRegex(RuntimeError, "more than once"):
            allocator.free(first[:4], host_page_ids=(1,))

        allocator.retire_scala_pages(has_inflight_consumer=True)
        with self.assertRaisesRegex(RuntimeError, "more than once"):
            allocator.free(first[:4], host_page_ids=(1,))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_no_forward_retirement_releases_both_epochs_once(self):
        from sglang.srt.scala.allocator import ScalaPagedTokenToKVPoolAllocator

        allocator = ScalaPagedTokenToKVPoolAllocator(
            size=16,
            page_size=4,
            dtype=torch.bfloat16,
            device="cuda",
            kvcache=None,
            need_sort=False,
        )
        allocated = allocator.alloc(12)
        self.assertEqual(allocator.take_scala_allocated_pages(), (1, 2, 3))
        allocator.free(allocated[:4], host_page_ids=(1,))
        allocator.retire_scala_pages(has_inflight_consumer=True)
        allocator.free(allocated[4:8], host_page_ids=(2,))

        allocator.retire_scala_pages(has_inflight_consumer=False)
        self.assertEqual(allocator.scala_quarantined_page_count, 0)
        self.assertEqual(allocator.scala_quarantined_size, 0)
        self.assertEqual(allocator.available_size(), 12)
        self.assertEqual(
            allocator.alloc(12).cpu().tolist(),
            [*range(4, 12), *range(16, 20)],
        )
        self.assertEqual(allocator.take_scala_allocated_pages(), (1, 2, 4))

    def test_retraction_stops_at_one_safe_reclamation_bubble(self):
        from sglang.srt.managers.schedule_batch import ScheduleBatch, retract_decode

        allocator = _ScalaAllocator()
        reqs = [
            SimpleNamespace(
                rid=f"r{index}",
                output_ids=[1],
                origin_input_ids=[1, 2],
                priority=None,
                to_finish=None,
                beam_group=None,
            )
            for index in range(3)
        ]
        batch = SimpleNamespace(
            reqs=reqs,
            spec_algorithm=None,
            token_to_kv_pool_allocator=allocator,
            new_tokens_required_next_decode=lambda selected_indices=None: 4,
            check_decode_mem=lambda selected_indices=None: False,
            filter_batch=Mock(),
        )

        def release_req(_req, *, evict_for_req_count, offload_kv):
            allocator.scala_quarantined_size += allocator.page_size
            return True

        batch.release_req = release_req
        batch.needs_decode_mem_scala_retire = MethodType(
            ScheduleBatch.needs_decode_mem_scala_retire, batch
        )
        with (
            patch(
                "sglang.srt.managers.schedule_batch.decode_retraction_order",
                return_value=list(range(len(batch.reqs))),
            ),
            patch(
                "sglang.srt.managers.schedule_batch.NewTokenRatioTracker.estimate_new_token_ratio_after_retract",
                return_value=0.5,
            ),
        ):
            retracted, ratio, aborted = retract_decode(
                batch=batch, request_retirer=Mock(retract=batch.release_req)
            )
        self.assertEqual([req.rid for req in retracted], ["r2"])
        self.assertEqual(ratio, 0.5)
        self.assertEqual(aborted, [])
        batch.filter_batch.assert_called_once_with(keep_indices=[0, 1])
        self.assertTrue(batch.needs_decode_mem_scala_retire(selected_indices=[0, 1]))

    def test_prefill_admission_defers_quarantined_scala_pages(self):
        from sglang.srt.mem_cache.base_prefix_cache import InsertParams
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.unified_cache.components import ComponentType
        from sglang.srt.scala.allocator import ScalaPagedTokenToKVPoolAllocator
        from sglang.srt.scala.prefill_budget import ScalaPrefillBudget
        from sglang.srt.scala.tree_cache import ScalaUnifiedRadixCache
        from sglang.test.tree_slots import tree_slots_of

        # Two pages of four tokens: one free, one held by an evictable leaf.
        allocator = ScalaPagedTokenToKVPoolAllocator(
            size=8,
            page_size=4,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        allocator.scala_ledger = object()
        cache = ScalaUnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=None,
                token_to_kv_pool_allocator=allocator,
                page_size=4,
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )
        leaf_rows = allocator.alloc(4)
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", [1, 2, 3, 4])),
                value=leaf_rows,
                scala_pages=allocator.take_scala_allocated_pages(),
            )
        )
        self.assertEqual(allocator.available_size(), 4)
        cache._evict = Mock(wraps=cache._evict)
        budget = ScalaPrefillBudget(allocator, cache)

        self.assertFalse(budget.reserve_pages(prefix_len=0, seq_len=8))
        self.assertTrue(budget.reclaim_pending)
        cache._evict.assert_called_once()
        # Only the shortfall is evicted (8 required - 4 free).
        self.assertEqual(cache._evict.call_args.args[0].num_tokens, 4)

    def test_prefill_admission_keeps_safe_scala_batch_bounded(self):
        from sglang.srt.scala.prefill_budget import ScalaPrefillBudget

        allocator = SimpleNamespace(
            scala_ledger=object(),
            available_size=Mock(return_value=8),
            scala_quarantined_size=0,
            page_size=4,
        )
        budget = object.__new__(ScalaPrefillBudget)
        budget.allocator = allocator
        budget.tree_cache = SimpleNamespace(evict=Mock())

        self.assertTrue(budget.reserve_pages(prefix_len=0, seq_len=8))
        self.assertFalse(budget.reserve_pages(prefix_len=0, seq_len=4))
        self.assertFalse(budget.reclaim_pending)
        budget.tree_cache.evict.assert_not_called()

    def test_retraction_does_not_bubble_when_current_capacity_is_enough(self):
        from sglang.srt.managers.schedule_batch import ScheduleBatch, retract_decode

        allocator = _ScalaAllocator(available=4, quarantined=4)
        reqs = [
            SimpleNamespace(
                rid=f"r{index}",
                output_ids=[1],
                origin_input_ids=[1],
                priority=None,
                to_finish=None,
                beam_group=None,
            )
            for index in range(2)
        ]
        batch = SimpleNamespace(
            reqs=reqs,
            spec_algorithm=None,
            token_to_kv_pool_allocator=allocator,
            new_tokens_required_next_decode=lambda selected_indices=None: (
                4 * len(selected_indices)
            ),
            check_decode_mem=lambda selected_indices=None: len(selected_indices) <= 1,
            release_req=Mock(return_value=True),
            filter_batch=Mock(),
        )
        batch.needs_decode_mem_scala_retire = MethodType(
            ScheduleBatch.needs_decode_mem_scala_retire, batch
        )
        with (
            patch(
                "sglang.srt.managers.schedule_batch.decode_retraction_order",
                return_value=list(range(len(batch.reqs))),
            ),
            patch(
                "sglang.srt.managers.schedule_batch.NewTokenRatioTracker.estimate_new_token_ratio_after_retract",
                return_value=0.5,
            ),
        ):
            retracted, _, aborted = retract_decode(
                batch=batch, request_retirer=Mock(retract=batch.release_req)
            )
        self.assertEqual([req.rid for req in retracted], ["r1"])
        self.assertEqual(aborted, [])
        batch.filter_batch.assert_called_once_with(keep_indices=[0])
        self.assertFalse(batch.needs_decode_mem_scala_retire(selected_indices=[0]))

    def test_eviction_quarantine_stops_next_retraction(self):
        from sglang.srt.managers.schedule_batch import ScheduleBatch, retract_decode

        allocator = _ScalaAllocator()
        reqs = [
            SimpleNamespace(
                rid=f"r{index}",
                output_ids=[1],
                origin_input_ids=[1],
                priority=None,
                to_finish=None,
                beam_group=None,
            )
            for index in range(3)
        ]

        def check_decode_mem(selected_indices=None):
            allocator.scala_quarantined_size = 4
            return False

        batch = SimpleNamespace(
            reqs=reqs,
            spec_algorithm=None,
            token_to_kv_pool_allocator=allocator,
            new_tokens_required_next_decode=lambda selected_indices=None: 4,
            check_decode_mem=check_decode_mem,
            release_req=Mock(return_value=True),
            filter_batch=Mock(),
        )
        batch.needs_decode_mem_scala_retire = MethodType(
            ScheduleBatch.needs_decode_mem_scala_retire, batch
        )
        with (
            patch(
                "sglang.srt.managers.schedule_batch.decode_retraction_order",
                return_value=list(range(len(batch.reqs))),
            ),
            patch(
                "sglang.srt.managers.schedule_batch.NewTokenRatioTracker.estimate_new_token_ratio_after_retract",
                return_value=0.5,
            ),
        ):
            retracted, _, aborted = retract_decode(
                batch=batch, request_retirer=Mock(retract=batch.release_req)
            )
        self.assertEqual([req.rid for req in retracted], ["r2"])
        self.assertEqual(aborted, [])
        batch.filter_batch.assert_called_once_with(keep_indices=[0, 1])
        self.assertTrue(batch.needs_decode_mem_scala_retire(selected_indices=[0, 1]))

    def test_single_request_eviction_quarantine_bubbles_instead_of_aborting(self):
        from sglang.srt.managers.schedule_batch import ScheduleBatch, retract_decode

        allocator = _ScalaAllocator()
        req = SimpleNamespace(
            rid="last",
            output_ids=[1],
            origin_input_ids=[1],
            priority=None,
            to_finish=None,
            beam_group=None,
        )

        def check_decode_mem(selected_indices=None):
            allocator.scala_quarantined_size = 4
            return False

        batch = SimpleNamespace(
            reqs=[req],
            spec_algorithm=None,
            token_to_kv_pool_allocator=allocator,
            new_tokens_required_next_decode=lambda selected_indices=None: 4,
            check_decode_mem=check_decode_mem,
            release_req=Mock(return_value=True),
            filter_batch=Mock(),
        )
        batch.needs_decode_mem_scala_retire = MethodType(
            ScheduleBatch.needs_decode_mem_scala_retire, batch
        )
        with (
            patch(
                "sglang.srt.managers.schedule_batch.decode_retraction_order",
                return_value=list(range(len(batch.reqs))),
            ),
            patch(
                "sglang.srt.managers.schedule_batch.NewTokenRatioTracker.estimate_new_token_ratio_after_retract",
                return_value=0.5,
            ),
        ):
            retracted, _, aborted = retract_decode(
                batch=batch, request_retirer=Mock(retract=batch.release_req)
            )
        self.assertEqual(retracted, [])
        self.assertEqual(aborted, [])
        batch.filter_batch.assert_called_once_with(keep_indices=[0])
        self.assertTrue(batch.needs_decode_mem_scala_retire(selected_indices=[0]))
        batch.release_req.assert_not_called()

    def test_no_forward_retires_scala_before_full_idle_guard(self):
        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.scheduler_components.deferred_responses import (
            DeferredResponses,
        )
        from sglang.srt.managers.scheduler_components.request_receiver import (
            SchedulerRequestReceiver,
        )

        order = Mock()
        order.is_fully_idle.return_value = False
        allocator = _ScalaAllocator()
        allocator.retire_scala_pages = order.retire_scala_pages
        # A stalled scheduler, as in upstream's test_scheduler_on_idle_load.py:
        # no batch to run, yet not fully idle.
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.deferred_responses = DeferredResponses(
            output_streamer=None,
            request_retirer=None,
            send_abort=None,
        )
        scheduler.scheduler_stage_metrics = None
        scheduler.enable_hicache_storage = False
        scheduler.enable_unified_cache_external_linker = False
        scheduler.enable_lmcache = False
        scheduler.maybe_send_health_check_signal = MagicMock()
        scheduler.is_fully_idle = order.is_fully_idle
        scheduler.publish_load_snapshot = MagicMock(return_value=None)
        scheduler.load_publisher = MagicMock()
        scheduler.load_inquirer = MagicMock()
        scheduler.metrics_reporter = MagicMock()
        scheduler.dp_attn_adapter = MagicMock()
        scheduler.request_receiver = object.__new__(SchedulerRequestReceiver)
        scheduler._last_stall_publish_ts = float("-inf")
        scheduler.token_to_kv_pool_allocator = allocator

        with patch(
            "sglang.srt.managers.scheduler.current_disaggregation_mode",
            return_value=DisaggregationMode.NULL,
        ):
            Scheduler.on_idle(scheduler)

        allocator.retire_scala_pages.assert_called_once_with(
            has_inflight_consumer=False
        )
        self.assertEqual(
            order.mock_calls,
            [
                call.retire_scala_pages(has_inflight_consumer=False),
                call.is_fully_idle(),
            ],
        )

    def test_retraction_bubble_reopens_full_batch_for_requeued_request(self):
        from sglang.srt.managers.scheduler import Scheduler

        retracted = SimpleNamespace(
            rid="retracted", origin_input_ids=[1, 2], output_ids=[3]
        )

        class Batch:
            batch_is_full = True
            is_prefill_only = False

            def __init__(self):
                self.reqs = [SimpleNamespace(rid="keep"), retracted]
                self.retraction_done = False

            def batch_size(self):
                return len(self.reqs)

            def filter_batch(self, reqs_to_exclude=None):
                return None

            def is_empty(self):
                return not self.reqs

            def check_decode_mem(self):
                return False

            def needs_decode_mem_scala_retire(self):
                return self.retraction_done

            def retract_decode(self, _request_retirer):
                self.reqs.pop()
                self.retraction_done = True
                return [retracted], 0.5, []

        batch = Batch()
        scheduler = SimpleNamespace(
            forward_ct=1,
            uocr_runtime=None,
            decode_offload_manager=None,
            token_to_kv_pool_allocator=_ScalaAllocator(quarantined=4),
            tree_cache=SimpleNamespace(
                token_to_kv_pool_allocator=SimpleNamespace(state_slots=None)
            ),
            new_token_ratio_tracker=SimpleNamespace(current=1.0),
            metrics_reporter=SimpleNamespace(
                num_retracted_reqs=0, enable_metrics=False
            ),
            request_retirer=Mock(),
            _reqs_finishing_inflight=lambda batch: [],
            _add_request_to_queue=Mock(),
        )

        with patch(
            "sglang.srt.managers.scheduler.retract_decode",
            side_effect=lambda batch, request_retirer: batch.retract_decode(request_retirer),
        ):
            self.assertIsNone(Scheduler.update_running_batch(scheduler, batch))
        self.assertFalse(batch.batch_is_full)
        scheduler._add_request_to_queue.assert_called_once_with(
            retracted, is_retracted=True
        )

    def test_scala_graph_preflight_fails_before_transfer_submission(self):
        from sglang.srt.scala.engine import ScalaEngine

        runtime = SimpleNamespace(begin_unit=Mock())
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_decode_or_idle=lambda: True, is_extend=lambda: False
            )
        )
        with self.assertRaisesRegex(RuntimeError, "full-model CUDA graph"):
            ScalaEngine.begin_unit_checked(
                runtime,
                batch,
                decode_can_run_graph=False,
                prefill_can_run_graph=False,
            )
        runtime.begin_unit.assert_not_called()

        self.assertIs(
            ScalaEngine.begin_unit_checked(
                runtime,
                batch,
                decode_can_run_graph=True,
                prefill_can_run_graph=False,
            ),
            runtime,
        )
        runtime.begin_unit.assert_called_once_with(batch)

        runtime.begin_unit.reset_mock()
        prefill_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_decode_or_idle=lambda: False, is_extend=lambda: True
            ),
            input_ids=torch.zeros(3, dtype=torch.int64),
            batch_size=1,
            extend_prefix_lens_cpu=[64],
            extend_seq_lens_cpu=[3],
            return_logprob=False,
        )
        with self.assertRaisesRegex(RuntimeError, "breakable CUDA graph"):
            ScalaEngine.begin_unit_checked(
                runtime,
                prefill_batch,
                decode_can_run_graph=False,
                prefill_can_run_graph=False,
            )
        runtime.begin_unit.assert_not_called()
        self.assertIs(
            ScalaEngine.begin_unit_checked(
                runtime,
                prefill_batch,
                decode_can_run_graph=False,
                prefill_can_run_graph=True,
            ),
            runtime,
        )
        runtime.begin_unit.assert_called_once_with(prefill_batch)

        runtime.begin_unit.reset_mock()
        runtime.requires_prefill_graph = False
        self.assertIs(
            ScalaEngine.begin_unit_checked(
                runtime,
                prefill_batch,
                decode_can_run_graph=False,
                prefill_can_run_graph=False,
            ),
            runtime,
        )
        runtime.begin_unit.assert_called_once_with(prefill_batch)

    def test_scala_final_graph_configuration_fails_closed(self):
        from sglang.srt.scala_server_args import validate_scala_final_configuration

        enabled = SimpleNamespace(
            enable_scala=True,
            scala_resident_layers=None,
            disable_cuda_graph=False,
            disable_decode_cuda_graph=False,
            disable_prefill_cuda_graph=False,
            disable_cuda_graph_padding=True,
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(backend=Backend.FULL, bs=[1, 2, 3], max_bs=3),
                prefill=SimpleNamespace(
                    backend=Backend.BREAKABLE,
                    bs=[2, 4096],
                    max_seq_len=None,
                    max_context_size=None,
                ),
            ),
            debug_cuda_graph=False,
            elastic_ep_backend=None,
            disaggregation_mode="null",
            disaggregation_enable_kv_checksum=False,
            disaggregation_decode_enable_offload_kvcache=False,
            disaggregation_decode_retraction_backup=None,
            enable_pd_role_switch=False,
            max_running_requests=3,
            enable_two_batch_overlap=False,
            lora_paths=[],
            enable_lora=False,
            dllm_algorithm=None,
            enable_hierarchical_cache=False,
            enable_lmcache=False,
            enable_flexkv=False,
            enable_unified_memory=False,
            enable_unified_cache_external_linker=False,
            enable_hisparse=False,
            enable_kv_cache_sharding=False,
            enable_nvidia_megakernel=False,
            enable_amd_monokernel=False,
            enable_paged_experts=False,
            enable_streaming_session=False,
            radix_cache_backend="scala",
            page_size=64,
            tp_size=1,
            pp_size=1,
            dcp_size=1,
            attn_cp_size=1,
            attn_dp_size=1,
            enable_prefill_cp=False,
            enable_deterministic_inference=False,
            chunked_prefill_size=4096,
            enable_mixed_chunk=False,
            _model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    model_type="qwen3", architectures=("Qwen3ForCausalLM",)
                )
            ),
        )
        validate_scala_final_configuration(enabled)

        enabled.cuda_graph_config.decode.backend = Backend.DISABLED
        with self.assertRaisesRegex(ValueError, "full decode"):
            validate_scala_final_configuration(enabled)
        enabled.cuda_graph_config.decode.backend = Backend.FULL
        enabled.cuda_graph_config.prefill.backend = Backend.DISABLED
        with self.assertRaisesRegex(ValueError, "breakable prefill"):
            validate_scala_final_configuration(enabled)
        enabled.cuda_graph_config.prefill.backend = Backend.BREAKABLE
        enabled.disable_prefill_cuda_graph = True
        with self.assertRaisesRegex(ValueError, "prefill CUDA graphs"):
            validate_scala_final_configuration(enabled)
        enabled.disable_prefill_cuda_graph = False
        enabled.cuda_graph_config.decode.bs = [1, 3]
        with self.assertRaisesRegex(ValueError, "every decode"):
            validate_scala_final_configuration(enabled)

        enabled.cuda_graph_config.decode.bs = [1, 2, 3]
        enabled.max_running_requests = 4
        with self.assertRaisesRegex(ValueError, "coverage ends"):
            validate_scala_final_configuration(enabled)
        enabled.max_running_requests = 3
        enabled.enable_two_batch_overlap = True
        with self.assertRaisesRegex(ValueError, "two-batch overlap"):
            validate_scala_final_configuration(enabled)
        enabled.enable_two_batch_overlap = False
        enabled.enable_lora = True
        with self.assertRaisesRegex(ValueError, "LoRA graph variants"):
            validate_scala_final_configuration(enabled)
        enabled.enable_lora = False
        enabled.dllm_algorithm = "dream"
        with self.assertRaisesRegex(ValueError, "diffusion decode"):
            validate_scala_final_configuration(enabled)
        enabled.dllm_algorithm = None
        enabled.enable_hierarchical_cache = True
        with self.assertRaisesRegex(ValueError, "external KV cache"):
            validate_scala_final_configuration(enabled)

    def test_scala_auto_resolved_runtime_capacity_fails_closed(self):
        from sglang.srt.scala.build import build_scala_engine
        from sglang.srt.scala_server_args import validate_scala_final_configuration

        common = dict(
            hf_config=SimpleNamespace(
                model_type="qwen3", architectures=("Qwen3ForCausalLM",)
            ),
            token_to_kv_pool=object(),
            req_to_token_pool=object(),
            ledger=object(),
            max_running_requests=4,
        )
        with self.assertRaisesRegex(RuntimeError, "exact effective"):
            build_scala_engine(capture_batch_sizes=[1, 2, 4], **common)
        with self.assertRaisesRegex(RuntimeError, "membership ledger"):
            build_scala_engine(
                capture_batch_sizes=[1, 2, 3, 4], **{**common, "ledger": None}
            )
        # Capacity accepted: selection then rejects the non-SCALA pool.
        with self.assertRaisesRegex(RuntimeError, "SCALA dense KV pool"):
            build_scala_engine(capture_batch_sizes=[1, 2, 3, 4], **common)

        # Disabled SCALA must not inspect or mutate any native graph fields.
        validate_scala_final_configuration(
            SimpleNamespace(enable_scala=False, scala_resident_layers=None)
        )

    def test_arena_state_is_a_strict_two_state_alternation(self):
        """The arena handshake must be a 2-cycle, not a longer chain.

        Safety across tokens rests on strict alternation: the word carries no
        token number, so a wait for READY is only unambiguous because the value
        immediately before it was CONSUMED and only the transfer stream writes
        READY. A third state would mean a wait could observe a value written two
        steps ago, and any state that is written but never waited on carries no
        ordering while still looking load-bearing.
        """
        self.assertEqual(
            SCALA_STATE_TRANSITIONS,
            (
                (SCALA_STATE_CONSUMED, SCALA_STATE_READY),
                (SCALA_STATE_READY, SCALA_STATE_CONSUMED),
            ),
        )
        states = {
            state for transition in SCALA_STATE_TRANSITIONS for state in transition
        }
        self.assertEqual(states, {SCALA_STATE_CONSUMED, SCALA_STATE_READY})
        # Every state is both a source and a destination exactly once.
        self.assertEqual(
            sorted(source for source, _ in SCALA_STATE_TRANSITIONS),
            sorted(destination for _, destination in SCALA_STATE_TRANSITIONS),
        )

    def test_scala_disables_post_capture_kv_sizing(self):
        args = SimpleNamespace(enable_scala=True)
        self.assertFalse(overrides.post_capture_kv_sizing_planned(args))


if __name__ == "__main__":
    unittest.main()
