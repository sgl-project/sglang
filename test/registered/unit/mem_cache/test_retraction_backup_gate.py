"""Host-pool retraction backups that return before their copies end: the startup
gate, the allocators' answers, the copy calls and their indices, and the teardown."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.mem_cache import tree_cache_builder, unified_radix_cache
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import RetractionBackup
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.kv.plan import TREE_WINDOW
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.memory_pool_host import LogicalHostPool
from sglang.srt.mem_cache.pool_host import HostPoolGroup, PoolEntry
from sglang.srt.mem_cache.tree_cache_builder import configure_retraction_backup_fence
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context, get_disagg
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of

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
        """The SWA allocator's frees act at once when either pool's do."""
        for full, window in ((False, False), (True, False), (False, True)):
            with self.subTest(full=full, window=window):
                allocator = object.__new__(SWATokenToKVPoolAllocator)
                allocator.full_attn_allocator = SimpleNamespace(frees_act_at_once=full)
                allocator.swa_attn_allocator = SimpleNamespace(frees_act_at_once=window)
                self.assertEqual(allocator.frees_act_at_once, full or window)

    def _cache(self, nonblocking, submit, frees_act_at_once=False):
        calls = []
        cache = UnifiedRadixCache(
            CacheInitParams(
                disable=True,
                req_to_token_pool=None,
                token_to_kv_pool_allocator=None,
                page_size=4,
                tree_slots=tree_slots_of((ComponentType.FULL,)),
                tree_core_backend="python",
            )
        )
        cache.req_to_token_pool = SimpleNamespace(req_to_token=torch.arange(12)[None])
        pool = LogicalHostPool(size=12, page_size=4)
        cache.host_pool_group = HostPoolGroup(
            [PoolEntry(PoolName.KV, pool, None, lambda layer: layer)]
        )
        cache.nonblocking_retraction_backup = nonblocking
        cache.token_to_kv_pool_allocator = SimpleNamespace(
            frees_act_at_once=frees_act_at_once
        )
        cache.cache_controller = SimpleNamespace(
            allocate_host_transfers=lambda ids, extras, reclaim: (
                pool.alloc(len(ids)),
                None,
            ),
            write_fence_stream=SimpleNamespace(
                wait_event=lambda event: calls.append(("fence waits", event.name))
            ),
        )
        cache._submit_backup_copy = lambda operation, after_stream=None: submit(
            calls, operation, after_stream
        )
        return cache, calls

    @staticmethod
    def _backup(cache):
        req = SimpleNamespace(seqlen=11, kv=SimpleNamespace(req_pool_idx=0))
        return cache.backup_kv_cache(req)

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
                events = self._backup(cache).copy_events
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
                    self._backup(cache)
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
        with self.assertRaisesRegex(RuntimeError, "submission failed"):
            self._backup(cache)
        self.assertEqual(cache.host_pool_group.available_size(), 12)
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


if __name__ == "__main__":
    unittest.main()
