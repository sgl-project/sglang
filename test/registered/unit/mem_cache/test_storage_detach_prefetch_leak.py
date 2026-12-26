"""Regression tests for HiCache storage detach leaking unread prefetch host pages.

Verifies that ``StorageAttachment.detach()`` and ``shutdown()`` drain terminal
prefetch acks only *after* storage workers have joined:
- runtime detach after an aborted prefetch before a tick drains its terminal
  ack frees the unread tail (KV-only, KV+SWA, and buffer_only);
- control with a tick before detach frees the tail cleanly;
- process shutdown with a still-tracked prefetch frees all host slots without
  inserting tree nodes during shutdown;
- a refused detach (worker join timeout) leaves queued prefetch acks intact and
  a subsequent retry frees all host slots cleanly.
"""

import json
import tempfile
import time
import unittest
from array import array
from contextlib import ExitStack
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.managers import cache_controller as cc_mod
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    CacheRequestOutcome,
)
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.pool_host.base import HostKVCache
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType as CT
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.srt.runtime_context import get_parallel
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.srt.utils.device import is_pin_memory_available
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache import fixtures
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
    drop_hicache_atexit_pin,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

_PS = 4


def _slots(tensor) -> set[int]:
    return set() if tensor is None else set(int(x) for x in tensor.tolist())


class _DetachHarness:
    """Minimal real UnifiedRadixCache + HiCacheFile harness on CPU."""

    def __init__(
        self,
        *,
        swa: bool = False,
        kv_size: int = 2048,
        policy: str = "timeout",
        slow_s: float = 0.05,
        mode: str = "cache",
    ):
        self._stack = ExitStack()
        self._tmpdir = self._stack.enter_context(tempfile.TemporaryDirectory())
        self._stack.enter_context(patch.object(fixtures, "get_device", lambda: "cpu"))
        if not is_pin_memory_available():
            orig_init = HostKVCache.__init__

            def _unpinned_init(pool_self, *args, **kwargs):
                kwargs["pin_memory"] = False
                orig_init(pool_self, *args, **kwargs)

            self._stack.enter_context(
                patch.object(HostKVCache, "__init__", _unpinned_init)
            )

        self._stack.enter_context(
            get_parallel().override(
                tp_rank=0,
                tp_size=1,
                pp_rank=0,
                pp_size=1,
                attn_tp_rank=0,
                attn_cp_rank=0,
            )
        )
        self._stack.enter_context(
            envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(self._tmpdir)
        )

        cfg = CacheConfig(
            page_size=_PS,
            num_layers=4,
            full_attention_layer_ids=(0, 2) if swa else (0, 1, 2, 3),
            components=(CT.FULL, CT.SWA) if swa else (CT.FULL,),
            sliding_window_size=8 if swa else None,
            kv_size=kv_size,
            max_context_len=4096,
            head_dim=4,
        )
        self.cache, self.alloc, self.rtp = build_fixture(
            cfg, tree_core_backend="python"
        )
        extra = json.dumps({"prefetch_threshold": _PS})
        args = ServerArgs(
            model_path="dummy",
            page_size=_PS,
            hicache_ratio=2.0,
            hicache_io_backend="kernel",
            hicache_storage_backend="file",
            hicache_storage_backend_extra_config=extra,
            hicache_storage_prefetch_policy=policy,
            hicache_host_memory_mode=mode,
        )
        set_global_server_args_for_scheduler(args)
        self.cache.init_hicache(args, self.cache.cache_init_params)
        drop_hicache_atexit_pin(self.cache)
        self.cc = self.cache.cache_controller
        self.pools = {e.name: e.host_pool for e in self.cc.mem_pool_host.entries}
        self._slow_s = slow_s
        self._req_seq = 0

        if slow_s > 0 and self.cc.storage_backend is not None:
            real_get = self.cc.storage_backend.batch_get

            def _slow_get(*a, **k):
                if self._slow_s > 0:
                    time.sleep(self._slow_s)
                return real_get(*a, **k)

            self.cc.storage_backend.batch_get = _slow_get

        self.initial_free = self.free_counts()

    def store(self, seed: int, pages: int) -> list[int]:
        tokens = [seed * 100000 + i for i in range(pages * _PS)]
        backend = self.cc.storage_backend
        keys = get_storage_hash_str(RadixKey(array("q", tokens)), None, page_size=_PS)
        for name, pool in self.pools.items():
            page = pool.get_dummy_flat_data_page()
            scoped = [
                backend._log_key(name, k) if name != PoolName.KV else k for k in keys
            ]
            backend.batch_set(scoped, [page] * len(keys))
        return tokens

    def start_prefetch(self, tokens: list[int]):
        self._req_seq += 1
        handle = CacheRequestHandle(f"req-{self._req_seq}", 0)
        root = self.cache.root_node_handle()
        self.cache.prefetch_from_storage(
            handle,
            root,
            array("q", tokens),
            self.cache.get_last_hash_value(root),
            None,
        )
        info = self.cache.ongoing_prefetch.get(handle)
        assert info is not None, "prefetch was not issued"
        return handle, info.operation

    def tick(self) -> None:
        self.cache.check_hicache_events()

    def wait_until(self, cond, *, tick: bool = False, timeout_s: float = 20.0) -> None:
        deadline = time.monotonic() + timeout_s
        while not cond():
            if time.monotonic() >= deadline:
                raise TimeoutError("condition not met before timeout")
            if tick:
                self.tick()
            else:
                time.sleep(0.0005)

    def wait_reading(self, op) -> None:
        self.wait_until(lambda: op.host_indices is not None, tick=True)

    def abort(self, handle: CacheRequestHandle) -> None:
        self.cache.finish(handle, CacheRequestOutcome.ABORT)

    def has_terminal_ack(self, op) -> bool:
        return any(
            a.operation is op and a.completed_req
            for a in list(self.cc.ack_prefetch_queue.queue)
        )

    def detach(self) -> tuple[bool, str]:
        return self.cache.detach_storage_backend()

    def free_counts(self) -> dict[PoolName, int]:
        return {name: pool.available_size() for name, pool in self.pools.items()}

    def lost_slots(self) -> dict[PoolName, set[int]]:
        owned = {name: set() for name in self.pools}
        core = self.cache.tree_core
        for node in core._node_arena.values():
            if node is core.root_node:
                continue
            for ct in self.cache.tree_components:
                name = (
                    PoolName.KV
                    if ct == CT.FULL
                    else self.cache.components[ct].pool_name
                )
                owned[name] |= _slots(node.component_data[ct].host_value)
        for info in self.cache.ongoing_prefetch.values():
            owned[PoolName.KV] |= _slots(info.host_indices)
            for xfers in info.comp_xfers.values():
                for xfer in xfers:
                    owned[xfer.name] |= _slots(xfer.host_indices)
        for tensor in list(self.cc.host_mem_release_queue.queue):
            owned[PoolName.KV] |= _slots(tensor)
        for name, q in self.cc.extra_host_mem_release_queues.items():
            for tensor in list(q.queue):
                owned[name] |= _slots(tensor)
        used = {
            name: {i for i, flag in enumerate(pool.slot_used.tolist()) if flag}
            for name, pool in self.pools.items()
        }
        assert not any(owned[n] - used[n] for n in used), "owned slot is already free"
        return {name: used[name] - owned[name] for name in used}

    def close(self) -> None:
        self._slow_s = 0.0
        try:
            self.cache.release_host_resources()
        finally:
            self._stack.close()


class TestStorageDetachPrefetchLeak(CustomTestCase):
    def test_runtime_detach_after_aborted_prefetch_does_not_leak_host_slots(self):
        """Detaching after an aborted prefetch before a tick drains its terminal
        ack must release the unread tail across cache/buffer_only and KV/SWA."""
        cases = [
            ("kv_cache", dict(swa=False, mode="cache")),
            ("kv_swa_cache", dict(swa=True, mode="cache")),
            ("kv_buffer_only", dict(swa=False, mode="buffer_only")),
        ]
        for label, kw in cases:
            with self.subTest(case=label):
                h = _DetachHarness(slow_s=0.05, **kw)
                try:
                    handle, op = h.start_prefetch(h.store(1, pages=64))
                    h.wait_reading(op)
                    h.abort(handle)
                    h.wait_until(lambda: h.has_terminal_ack(op))

                    self.assertFalse(h.cache.transfers_in_flight())
                    ok, msg = h.detach()
                    self.assertTrue(ok, msg)

                    for ct in reversed(h.cache.tree_components):
                        h.cache.evict_host(10**6, ct)
                    h.cache.sanity_check()
                    lost = {k: len(v) for k, v in h.lost_slots().items()}
                    self.assertEqual(
                        lost,
                        {k: 0 for k in h.pools},
                        f"{label}: leaked host slots on detach: {lost}",
                    )
                    self.assertEqual(h.free_counts(), h.initial_free)
                finally:
                    h.close()

    def test_runtime_detach_control_with_tick_before_detach_has_no_leak(self):
        """Control: draining the terminal ack with one tick before detach never
        leaks host slots."""
        h = _DetachHarness(slow_s=0.05)
        try:
            handle, op = h.start_prefetch(h.store(1, pages=64))
            h.wait_reading(op)
            h.abort(handle)
            h.wait_until(lambda: h.has_terminal_ack(op))
            h.tick()

            ok, msg = h.detach()
            self.assertTrue(ok, msg)
            h.cache.evict_host(10**6, CT.FULL)
            h.cache.sanity_check()
            self.assertEqual(h.free_counts(), h.initial_free)
        finally:
            h.close()

    def test_shutdown_with_tracked_prefetch_does_not_leak_or_insert_nodes(self):
        """Process-exit shutdown() with a still-tracked prefetch must free all
        host slots and must not insert completed prefetches into the tree."""
        for swa in (False, True):
            for state in ("reading", "partial_undrained", "done_undrained"):
                with self.subTest(swa=swa, state=state):
                    h = _DetachHarness(swa=swa, slow_s=0.15)
                    try:
                        _, op = h.start_prefetch(h.store(1, pages=200))
                        h.wait_reading(op)
                        if state == "done_undrained":
                            h.wait_until(lambda: h.has_terminal_ack(op))
                        elif state == "partial_undrained":
                            h.wait_until(lambda: h.cc.ack_prefetch_queue.qsize() > 0)

                        h.cache.shutdown()
                        self.assertFalse(h.cache.enable_storage)
                        self.assertEqual(h.cache.ongoing_prefetch, {})
                        inserted_nodes = len(h.cache.tree_core._node_arena) - 1
                        self.assertEqual(
                            inserted_nodes,
                            0,
                            f"shutdown unexpectedly inserted {inserted_nodes} nodes",
                        )
                        h.cache.sanity_check()
                        for ct in reversed(h.cache.tree_components):
                            h.cache.evict_host(10**6, ct)
                        lost = {k: len(v) for k, v in h.lost_slots().items()}
                        self.assertEqual(lost, {k: 0 for k in h.pools})
                        self.assertEqual(h.free_counts(), h.initial_free)
                    finally:
                        h.close()

    def test_refused_detach_keeps_queued_acks_and_retry_does_not_leak(self):
        """When detach fails because workers did not stop within the join bound,
        pre-join drain must leave queued prefetch acks intact; retrying detach
        after workers stop must succeed without leaking host slots."""
        h = _DetachHarness(slow_s=0.4)
        try:
            handle, op = h.start_prefetch(h.store(1, pages=200))
            h.wait_reading(op)
            h.wait_until(lambda: h.cc.ack_prefetch_queue.qsize() > 0)
            h.abort(handle)
            acks_before = h.cc.ack_prefetch_queue.qsize()

            with patch.object(cc_mod, "STORAGE_STOP_JOIN_S", 0.05):
                ok, _ = h.detach()
            self.assertFalse(ok)
            self.assertGreaterEqual(
                h.cc.ack_prefetch_queue.qsize(),
                acks_before,
                "pre-join drain must not consume prefetch acks before workers stop",
            )

            ok2, msg2 = h.detach()
            self.assertTrue(ok2, msg2)
            h.cache.evict_host(10**6, CT.FULL)
            h.cache.sanity_check()
            lost = {k: len(v) for k, v in h.lost_slots().items()}
            self.assertEqual(lost, {k: 0 for k in h.pools})
            self.assertEqual(h.free_counts(), h.initial_free)
        finally:
            h.close()


if __name__ == "__main__":
    unittest.main()
