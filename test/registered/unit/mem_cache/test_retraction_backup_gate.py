"""Host-pool retraction backups that return before their copies end: the startup
gate, the allocators' answers, the copy calls and their indices, and the teardown."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.managers.cache_controller import CacheOperation
from sglang.srt.mem_cache import tree_cache_builder, unified_radix_cache
from sglang.srt.mem_cache.allocator.swa import (
    PureSWATokenToKVPoolAllocator,
    SWATokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.common import RetractionBackup
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.kv.plan import TREE_WINDOW
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.tree_cache_builder import configure_retraction_backup_fence
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context, get_disagg
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Event:
    def __init__(self, calls, name):
        self.calls, self.name = calls, name

    def synchronize(self):
        self.calls.append(("wait", self.name))

    def query(self):
        return False


class TestRetractionBackupGate(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    @mock.patch.object(tree_cache_builder, "is_hip", return_value=False)
    @mock.patch.object(tree_cache_builder, "uses_ssm_state", return_value=False)
    def test_canary_retraction_backend(self, _uses_ssm_state, _is_hip):
        """On a decode worker eligible for host_pool, only cpu_tensor can
        preserve canary labels. An explicit opt-out must stay disabled."""
        pool = mock.Mock(spec=MHATokenToKVPool)
        pool._mha_buffer_info.return_value.scales = None
        worker = mock.Mock(is_hybrid_swa=False)
        worker.get_memory_pool.return_value = (
            None,
            SimpleNamespace(get_kvcache=lambda: pool),
            None,
        )

        for mode, requested, expected in (
            ("none", None, "host_pool"),
            ("none", "host_pool", "host_pool"),
            ("log", None, "cpu_tensor"),
            ("raise", None, "cpu_tensor"),
            ("log", "cpu_tensor", "cpu_tensor"),
            ("log", "none", "none"),
            ("log", "host_pool", None),
            ("raise", "host_pool", None),
        ):
            with (
                self.subTest(mode=mode, requested=requested),
                get_context().override_server_args(
                    disaggregation_mode="decode",
                    disaggregation_decode_retraction_backup=requested,
                    kv_canary=mode,
                ),
            ):
                if expected is None:
                    with self.assertRaisesRegex(ValueError, "host_pool.*canary"):
                        tree_cache_builder.resolve_decode_retraction_backend(
                            tp_worker=worker
                        )
                    continue
                actual = tree_cache_builder.resolve_decode_retraction_backend(
                    tp_worker=worker
                )
                self.assertEqual(actual, expected)
                self.assertEqual(
                    get_disagg().disaggregation_decode_retraction_backup, expected
                )

    def test_backup_skips_the_host_wait_only_where_every_condition_holds(self):
        """The overlap scheduler, page reuse behind the forward stream and host
        pools that need no host wait let a backup return before its copies end."""
        for name, overrides, nonblocking in (
            ("all hold", {}, True),
            ("no overlap", {"enable_overlap": False}, False),
            ("reuse off the forward stream", {"reuse": False}, False),
            ("a host pool needs the wait", {"needs_wait": True}, False),
        ):
            with self.subTest(name):
                options = dict(enable_overlap=True, reuse=True, needs_wait=False)
                options.update(overrides)
                cache = SimpleNamespace(
                    cache_controller=SimpleNamespace(write_fence_stream=None),
                    host_pool_group=SimpleNamespace(
                        entries=[
                            SimpleNamespace(
                                host_pool=SimpleNamespace(backup_needs_host_wait=False)
                            ),
                            SimpleNamespace(
                                host_pool=SimpleNamespace(
                                    backup_needs_host_wait=options["needs_wait"]
                                )
                            ),
                        ]
                    ),
                    nonblocking_retraction_backup=False,
                )
                allocator = SimpleNamespace(
                    frees_follow_forward_stream=options["reuse"]
                )
                with (
                    get_context().override_server_args(
                        disable_overlap_schedule=not options["enable_overlap"]
                    ),
                    get_disagg().override(
                        disaggregation_decode_retraction_backup="host_pool"
                    ),
                ):
                    configure_retraction_backup_fence(
                        tree_cache=cache,
                        allocator=allocator,
                        forward_stream="forward",
                        enable_hierarchical_cache=False,
                    )
                self.assertEqual(cache.cache_controller.write_fence_stream, "forward")
                self.assertEqual(cache.nonblocking_retraction_backup, nonblocking)

    def test_swa_allocator_answers_for_both_pools_without_a_ring(self):
        """The plain SWA allocator reuses pages behind the forward stream when both
        its pools do and it has no request ring; a subclass answers for itself."""

        class Subclass(SWATokenToKVPoolAllocator):
            pass

        def swa(full, window, ring=False, cls=SWATokenToKVPoolAllocator):
            allocator = object.__new__(cls)
            allocator.full_attn_allocator = SimpleNamespace(
                frees_follow_forward_stream=full
            )
            allocator.swa_attn_allocator = SimpleNamespace(
                frees_follow_forward_stream=window
            )
            allocator._swa_req_ring = ring
            return allocator.frees_follow_forward_stream

        self.assertTrue(swa(True, True))
        self.assertFalse(swa(True, False))
        self.assertFalse(swa(False, True))
        self.assertFalse(swa(True, True, ring=True))
        self.assertFalse(swa(True, True, cls=Subclass))

    def test_swa_allocator_frees_at_once_when_either_pool_does(self):
        """Non-ring hybrid SWA allocators (and their subclasses) free at once;
        ring mode and pure SWA delegate to their backing pools instead."""

        class Subclass(SWATokenToKVPoolAllocator):
            pass

        def swa(full, window, ring=False, cls=SWATokenToKVPoolAllocator):
            allocator = object.__new__(cls)
            allocator.full_attn_allocator = SimpleNamespace(frees_act_at_once=full)
            allocator.swa_attn_allocator = SimpleNamespace(frees_act_at_once=window)
            allocator._swa_req_ring = ring
            return allocator.frees_act_at_once

        for full, window in (
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ):
            with self.subTest(full=full, window=window):
                self.assertTrue(swa(full, window))
        for window in (False, True):
            with self.subTest(cls="Pure", window=window):
                self.assertEqual(
                    swa(window, window, cls=PureSWATokenToKVPoolAllocator), window
                )
        self.assertFalse(swa(False, False, ring=True))
        self.assertTrue(swa(False, False, cls=Subclass))

    def _cache(self, nonblocking, submit, frees_act_at_once=False):
        calls = []
        cache = object.__new__(UnifiedRadixCache)
        cache.tree_core = SimpleNamespace(page_size=4)
        cache.nonblocking_retraction_backup = nonblocking
        cache.token_to_kv_pool_allocator = SimpleNamespace(
            frees_act_at_once=frees_act_at_once
        )
        cache._backup_copy_events = []
        cache.cache_controller = SimpleNamespace(
            write_fence_stream=SimpleNamespace(
                wait_event=lambda event: calls.append(("fence waits", event.name))
            )
        )
        cache._submit_backup_copy = lambda operation, after_stream=None: submit(
            calls, operation, after_stream
        )
        return cache, calls

    @staticmethod
    def _operation(tokens):
        return CacheOperation(torch.arange(tokens), torch.arange(tokens), node_id=-1)

    def test_copies_queue_the_last_page_behind_the_fence(self):
        """The earlier pages copy at once and the page step N writes behind the
        fence; the host waits for both, or the fence does."""

        def submit(calls, operation, after_stream):
            name = "last page" if after_stream is not None else "earlier pages"
            calls.append(("copy", name, len(operation.device_indices)))
            return SimpleNamespace(finish_event=_Event(calls, name))

        for nonblocking in (False, True):
            with self.subTest(nonblocking=nonblocking):
                cache, calls = self._cache(nonblocking, submit)
                events = cache._copy_retraction_backup(
                    self._operation(12), num_tokens=10
                )
                copies = [("copy", "earlier pages", 8), ("copy", "last page", 4)]
                if nonblocking:
                    waits = [
                        ("fence waits", "earlier pages"),
                        ("fence waits", "last page"),
                    ]
                    self.assertEqual(
                        [event.name for event in events], ["earlier pages", "last page"]
                    )
                    self.assertEqual(cache._backup_copy_events, list(events))
                else:
                    waits = [("wait", "earlier pages"), ("wait", "last page")]
                    self.assertEqual(events, ())
                self.assertEqual(calls, copies + waits)

    def test_frees_that_act_at_once_also_wait_for_the_copies(self):
        """Where frees act on the freeing stream at once, that stream waits for a
        non-blocking backup's copies too."""

        def submit(calls, operation, after_stream):
            name = "last page" if after_stream is not None else "earlier pages"
            return SimpleNamespace(finish_event=_Event(calls, name))

        for frees_act_at_once in (False, True):
            with self.subTest(frees_act_at_once=frees_act_at_once):
                cache, calls = self._cache(True, submit, frees_act_at_once)
                freeing_stream = SimpleNamespace(
                    wait_event=lambda event: calls.append(
                        ("freeing stream waits", event.name)
                    )
                )
                with mock.patch.object(
                    unified_radix_cache,
                    "device_module",
                    SimpleNamespace(current_stream=lambda: freeing_stream),
                ):
                    cache._copy_retraction_backup(self._operation(12), num_tokens=10)
                waits = [
                    ("fence waits", "earlier pages"),
                    ("fence waits", "last page"),
                ]
                if frees_act_at_once:
                    waits += [
                        ("freeing stream waits", "earlier pages"),
                        ("freeing stream waits", "last page"),
                    ]
                self.assertEqual(calls, waits)

    def test_a_failed_submission_waits_for_the_copy_already_queued(self):
        """When the last page's submission fails, the host waits for the earlier
        pages' copy before the caller frees the host slots."""

        def submit(calls, operation, after_stream):
            if after_stream is not None:
                raise RuntimeError("submission failed")
            return SimpleNamespace(finish_event=_Event(calls, "earlier pages"))

        cache, calls = self._cache(True, submit)
        with self.assertRaises(RuntimeError):
            cache._copy_retraction_backup(self._operation(12), num_tokens=10)
        self.assertEqual(calls, [("wait", "earlier pages")])
        self.assertEqual(cache._backup_copy_events, [])

    def test_backup_indices_are_a_copy_of_the_table_row(self):
        """A page-aligned backup's KV and window indices keep naming the request's
        pages after its table row is reused, whatever the table's dtype."""
        for dtype in (torch.int32, torch.int64):
            with self.subTest(dtype=dtype):
                table = torch.arange(100, 132, dtype=dtype).reshape(2, 16)
                row = table[1].tolist()
                window = SimpleNamespace(
                    slot=SimpleNamespace(family=TREE_WINDOW, window=4),
                    storage_and_sub_pool=lambda: (
                        SimpleNamespace(window_ids=lambda sub_pool, ids: ids),
                        None,
                    ),
                    component_type="window",
                    pool_name=PoolName.SWA,
                )
                cache = object.__new__(UnifiedRadixCache)
                cache.tree_core = SimpleNamespace(page_size=4)
                cache.req_to_token_pool = SimpleNamespace(req_to_token=table)
                cache._components_tuple = (window,)
                cache.token_to_kv_pool_allocator = SimpleNamespace(
                    hands_out_virtual_ids=True
                )
                cache.sidecar_pool_specs = []
                req = SimpleNamespace(
                    seqlen=9, kv=SimpleNamespace(req_pool_idx=1), rid="r"
                )
                full_indices, (window_transfer,) = cache._retraction_device_transfers(
                    req
                )
                table[1].fill_(-1)
                self.assertEqual(full_indices.tolist(), row[:8])
                self.assertEqual(window_transfer.device_indices.tolist(), row[4:8])

    def test_teardown_waits_for_restores_and_backups_before_unregistering(self):
        """Releasing the host pools first waits for every restore and backup copy
        still in flight, and returns no host slots to the pools it unregisters."""
        calls = []
        cache = object.__new__(UnifiedRadixCache)
        cache.linker = None
        cache.host_pool_group = SimpleNamespace(
            destroy=lambda: calls.append(("destroy",))
        )
        cache._pending_restore_backups = [
            (
                _Event(calls, f"restore {i}"),
                RetractionBackup(host_indices=torch.arange(4)),
            )
            for i in range(2)
        ]
        cache._backup_copy_events = [_Event(calls, f"backup {i}") for i in range(2)]
        cache.release_host_resources()
        self.assertEqual(calls[-1], ("destroy",))
        self.assertCountEqual(
            calls[:-1],
            [
                ("wait", "restore 0"),
                ("wait", "restore 1"),
                ("wait", "backup 0"),
                ("wait", "backup 1"),
            ],
        )
        # A second call frees nothing either.
        cache.release_host_resources()
        self.assertEqual(calls[-1], ("destroy",))

    def test_hisparse_allocator_reports_frees_act_at_once(self):
        """The HiSparse allocators free at once: free() clears the
        full-to-hisparse mapping immediately."""
        from sglang.srt.mem_cache.allocator.hisparse import (
            DeepSeekV4HiSparseTokenToKVPoolAllocator,
            HiSparseAllocatorBase,
            HiSparseTokenToKVPoolAllocator,
        )

        self.assertTrue(HiSparseAllocatorBase.frees_act_at_once)
        self.assertTrue(HiSparseTokenToKVPoolAllocator.frees_act_at_once)
        self.assertTrue(
            object.__new__(DeepSeekV4HiSparseTokenToKVPoolAllocator).frees_act_at_once
        )

    def test_write_back_stream_fence_orders_freeing_stream_for_swa_and_hisparse(self):
        """The fence write-back orders the freeing stream for allocators whose
        frees act at once, and skips it for a pure allocator that answers no."""
        from sglang.srt.mem_cache.allocator.hisparse import (
            HiSparseTokenToKVPoolAllocator,
        )

        def swa(cls):
            allocator = object.__new__(cls)
            allocator.full_attn_allocator = SimpleNamespace(frees_act_at_once=False)
            allocator.swa_attn_allocator = SimpleNamespace(frees_act_at_once=False)
            allocator._swa_req_ring = False
            return allocator

        def calls_for(allocator):
            calls = []
            freeing_stream = SimpleNamespace(
                wait_event=lambda event: calls.append(
                    ("freeing stream waits", event.name)
                )
            )
            fence_stream = SimpleNamespace(
                wait_event=lambda event: calls.append(("fence waits", event.name))
            )
            cache = object.__new__(UnifiedRadixCache)
            cache.token_to_kv_pool_allocator = allocator
            cache.ongoing_write_through = []
            cache._fenced_write_acks = []
            cache._log_fenced_write_acks = lambda: None
            cache.cache_controller = SimpleNamespace(
                forward_on_fence_stream=True,
                start_writing=lambda: None,
                write_fence_stream=fence_stream,
                ack_write_queue=[
                    SimpleNamespace(
                        finish_event=SimpleNamespace(name="write"), node_ids=[]
                    )
                ],
            )
            with mock.patch.object(
                unified_radix_cache,
                "device_module",
                SimpleNamespace(current_stream=lambda: freeing_stream),
            ):
                cache._fence_write_back_on_streams()
            return calls

        ordered = [("freeing stream waits", "write"), ("fence waits", "write")]
        self.assertEqual(calls_for(swa(SWATokenToKVPoolAllocator)), ordered)
        self.assertEqual(
            calls_for(object.__new__(HiSparseTokenToKVPoolAllocator)), ordered
        )
        self.assertEqual(
            calls_for(swa(PureSWATokenToKVPoolAllocator)), [("fence waits", "write")]
        )


if __name__ == "__main__":
    unittest.main()
