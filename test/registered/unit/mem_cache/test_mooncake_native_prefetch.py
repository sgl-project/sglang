"""Exercise native Mooncake prefetch scheduling with simulated host addresses."""

import os
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace as NS
from unittest.mock import patch

from sglang.srt.mem_cache.storage.mooncake_store import native_prefetch
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

FLAG = "SGLANG_MOONCAKE_PREFETCH"
WINDOW = "SGLANG_MOONCAKE_PREFETCH_WINDOW"


class Slots(list):
    device = NS(type="cpu")
    ndim = 1

    def tolist(self):
        return list(self)

    def __getitem__(self, key):
        v = super().__getitem__(key)
        return Slots(v) if isinstance(key, slice) else v


class Store:
    dcp_size = 1
    unified_suffixes = None
    enable_group_semantics = False

    def request_context(self, **fields):
        return nullcontext()

    def _request_context_from_extra_info(self, info):
        return info.extra_info

    def __init__(self):
        self.config = NS(
            standalone_storage=False,
            protocol="rdma",
            global_segment_size=0,
            enable_ssd_offload=False,
        )
        self.enable_storage_metrics = False
        self.is_mla_backend = True
        self.mem_pool_host = NS(page_size=64, layout="page_first", kv_buffer=100)
        self.registered_pools = {
            "indexer": NS(page_size=64, layout="page_first", kv_buffer=20000)
        }
        self.calls = []
        self.short = None
        self.raise_at = None
        self.busy = 0

    def _iter_host_pool_buffers(self, pool):
        return [
            NS(
                device=NS(type="cpu"),
                is_contiguous=lambda: True,
                data_ptr=lambda: pool.kv_buffer,
                numel=lambda: 4096 * 8,
                element_size=lambda: 1,
            )
        ]

    def _tag_keys(self, keys):
        return ["tag_" + x for x in keys]

    def _batch_preprocess(self, h, idx):
        return (
            [x + "k" for x in h],
            [100 + i // 64 * 8 for i in idx[::64]],
            [8] * len(h),
        )

    def _get_hybrid_page_component_keys(self, h, tr):
        return [x + "i" for x in h], 1

    def _build_pool_buffer_meta(self, pool, idx, h, m, exist):
        return [pool.kv_buffer + i // 64 * 8 for i in idx[::64]], [8] * len(h)

    def _get_batch_zero_copy_impl(self, keys, ptr, n):
        self.calls.append(keys)
        self.busy += 1
        try:
            if self.raise_at in keys:
                raise OSError("synthetic read failure")
            time.sleep(0.001)
            return [size if key != self.short else 1 for key, size in zip(keys, n)]
        finally:
            self.busy -= 1


class TestNativeMooncakePrefetch(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(WINDOW, None)
        os.environ.pop("SGLANG_MOONCAKE_PREFETCH_SSD", None)
        os.environ.pop("SGLANG_MOONCAKE_PREFETCH_TRACE", None)
        self.store = Store()
        self.acks = []
        self.stop = threading.Event()
        self.c = NS(
            storage_backend_type="mooncake",
            _mooncake_readers=None,
            storage_backend=self.store,
            page_get_func=1,
            _page_get_zero_copy=1,
            page_size=64,
            storage_stop_event=self.stop,
            prefetch_sync_queue=NS(put=self.ack),
        )
        self.tr = [NS(name="indexer", indices_from_pool="kv", hit_policy="all_pages")]
        self.op = NS(
            host_indices=Slots(range(512 * 64)),
            hash_value=list(map(str, range(512))),
            is_terminated=self.stop.is_set,
            request_id="sample",
            pool_transfers=self.tr,
        )

    def tearDown(self):
        if self.c._mooncake_readers is not None:
            self.c._mooncake_readers.close()

    def ack(self, a):
        self.assertEqual(self.store.busy, 0)
        self.acks.append(a.completed_tokens // 64)

    def try_read(self):
        return native_prefetch.try_read(
            self.c,
            self.op,
            batch_pages=128,
            ack_cls=NS,
            make_extra_info=lambda op: NS(extra_info={"request_id": op.request_id}),
        )

    def call(self, mode="parallel"):
        with patch.dict(os.environ, {FLAG: mode}):
            return self.try_read()

    def test_worker_context(self):
        active = threading.local()
        seen = []

        @contextmanager
        def context(**kwargs):
            self.assertFalse(hasattr(active, "rid"))
            active.rid = kwargs["request_id"]
            try:
                yield
            finally:
                del active.rid

        def read(keys, ptr, sizes):
            seen.append(active.rid)
            return sizes

        self.store.request_context = context
        self.store._get_batch_zero_copy_impl = read
        self.assertEqual(self.call(), 512)
        self.op.request_id = "next"
        self.assertEqual(self.call(), 512)
        self.assertEqual(seen, ["sample"] * 4 + ["next"] * 4)

    def test_reuse_across_prefetch_lengths(self):
        """A short first prefetch must not cap or replace the controller's workers."""
        os.environ[WINDOW] = "4"
        workers = set()

        def read(keys, ptr, sizes):
            workers.add(threading.current_thread())
            barrier.wait()
            return sizes

        self.store._get_batch_zero_copy_impl = read
        for batches in (2, 4, 4):
            barrier = threading.Barrier(batches, timeout=3)
            self.length(128 * batches)
            self.assertEqual(self.call(), 128 * batches)
            self.assertEqual(len(workers), batches)
            self.assertTrue(all(t.is_alive() for t in workers))

        self.c._mooncake_readers.close()
        self.assertFalse(any(t.is_alive() for t in workers))

    def test_failed_submit_drains_untracked_write(self):
        """An enqueued read without a returned Future must finish before any ACK."""
        started = threading.Event()
        closing = threading.Event()
        release = threading.Event()

        class FailingExecutor(ThreadPoolExecutor):
            def submit(self, *args, **kwargs):
                super().submit(*args, **kwargs)
                started.wait(3)
                raise RuntimeError("failed after enqueue")

            def shutdown(self, **kwargs):
                closing.set()
                super().shutdown(**kwargs)

        def read(keys, ptr, sizes):
            started.set()
            release.wait(5)
            return sizes

        with (
            patch.object(native_prefetch, "ThreadPoolExecutor", FailingExecutor),
            patch.object(self.store, "_get_batch_zero_copy_impl", read),
            self.assertLogs(native_prefetch.logger, level="ERROR"),
            ThreadPoolExecutor(1) as caller,
        ):
            result = caller.submit(self.call)
            try:
                self.assertTrue(closing.wait(3))
                self.assertTrue(started.is_set())
                self.assertFalse(result.done())
                self.assertEqual(self.acks, [])
            finally:
                release.set()
            self.assertEqual(result.result(timeout=3), 0)
        self.assertEqual(self.acks, [0] * 4)
        self.assertEqual(self.call(), 512)

    def test_unsupported_paths_fall_back_before_io(self):
        for obj, name, value in [
            (self.store, "unified_suffixes", ["single"]),
            (self.store, "dcp_size", 2),
            (self.tr[0], "name", "swa"),
            (self.tr[0], "indices_from_pool", None),
            (self.tr[0], "hit_policy", "trailing_pages"),
            (self.op, "pool_transfers", self.tr * 2),
            (self.c, "page_get_func", 2),
        ]:
            with self.subTest(name=name), patch.object(obj, name, value):
                self.assertIsNone(self.call())
        with patch.dict(os.environ, {WINDOW: "3"}):
            self.assertIsNone(self.call())
        self.assertFalse(self.store.calls or self.acks)
        self.assertIsNone(self.c._mooncake_readers)

    def test_full(self):
        self.assertEqual(self.call(), 512)
        self.assertEqual(self.acks, [128, 256, 384, 512])
        self.assertEqual(sorted(len(x) for x in self.store.calls), [256] * 4)
        self.assertTrue(all(x[0][:-1] == x[128][:-1] for x in self.store.calls))

    def test_short_index(self):
        self.store.short = "tag_170i"
        self.assertEqual(self.call(), 170)
        self.assertEqual(self.acks, [128, 170, 170, 170])

    def test_short_primary(self):
        self.store.short = "tag_127k"
        self.assertEqual(self.call("priority"), 127)
        self.assertEqual(self.acks, [127] * 4)
        self.assertEqual(len(self.store.calls), 1)

    def test_truncated_result(self):
        self.store._get_batch_zero_copy_impl = lambda a, b, c: c[:-1]
        with self.assertLogs(native_prefetch.logger, level="ERROR"):
            self.assertEqual(self.call(), 0)
        self.assertEqual(self.acks, [0] * 4)

    def length(self, pages):
        self.op.hash_value = list(map(str, range(pages)))
        self.op.host_indices = Slots(range(pages * 64))

    def test_other_lengths(self):
        for pages in (0, 128, 255, 2049):
            self.length(pages)
            self.assertIsNone(self.call())
        self.assertFalse(self.acks or self.store.calls)

    def test_matrix_and_tails(self):
        for pages in (256, 512, 513, 768, 1024, 1961, 2048):
            self.length(pages)
            for window in ("2", "4", "8"):
                with self.subTest(pages=pages, window=window):
                    self.acks.clear()
                    self.store.calls.clear()
                    os.environ[WINDOW] = window
                    self.assertEqual(self.call(), pages)
                    self.assertEqual(self.acks, list(range(128, pages, 128)) + [pages])
                    objects = [key for batch in self.store.calls for key in batch]
                    self.assertCountEqual(
                        objects,
                        [f"tag_{page}{kind}" for page in range(pages) for kind in "ki"],
                    )

    def test_window_config(self):
        for invalid in ("", "0", "1", "3", "16", "2.0", "auto"):
            os.environ[WINDOW] = invalid
            self.assertIsNone(self.call())
        self.assertFalse(self.acks or self.store.calls)
        os.environ.pop(WINDOW)
        os.environ["SGLANG_MOONCAKE_PREFETCH_TRACE"] = "1"
        for window in (None, 2, 8, 4):
            if window:
                os.environ[WINDOW] = str(window)
            with self.assertLogs(native_prefetch.logger, level="INFO") as captured:
                self.assertEqual(self.call(), 512)
            self.assertIn(f"window={window or 4}", captured.output[-1])

    def test_refill_when_head_blocked(self):
        # Hold batch 0. The second worker must keep consuming the remaining
        # batches. Blocking on index 0 or waiting for all W rejects this test.
        self.length(1024)
        os.environ[WINDOW] = "2"
        finished = threading.Event()
        held = threading.Event()
        real = self.store._get_batch_zero_copy_impl

        def read(keys, ptr, sizes):
            if keys[0] == "tag_0k":
                held.set()
                self.assertTrue(finished.wait(3))
            else:
                self.assertTrue(held.wait(3))
                if keys[0] == "tag_896k":
                    self.assertEqual(self.acks, [])
                    finished.set()
            return real(keys, ptr, sizes)

        self.store._get_batch_zero_copy_impl = read
        self.assertEqual(self.call(), 1024)
        self.assertEqual(self.acks, list(range(128, 1025, 128)))

    def test_bounded_outstanding_submissions(self):
        self.length(2048)
        for width in (2, 4, 8):
            os.environ[WINDOW] = str(width)
            barrier = threading.Barrier(width, timeout=3)
            submitted = []
            peak = 0

            class CheckedExecutor(ThreadPoolExecutor):
                def submit(self, *args, **kw):
                    nonlocal peak
                    peak = max(peak, 1 + sum(not f.done() for f in submitted))
                    f = super().submit(*args, **kw)
                    submitted.append(f)
                    return f

            def read(keys, ptr, sizes):
                if int(keys[0][4:-1]) < width * 128:
                    barrier.wait()
                return sizes

            self.store._get_batch_zero_copy_impl = read
            with patch.object(native_prefetch, "ThreadPoolExecutor", CheckedExecutor):
                self.assertEqual(self.call(), 2048)
            self.assertTrue(all(f.done() for f in submitted))
            self.assertEqual((len(submitted), peak), (16, width))

    def test_short_read_finishes_before_head(self):
        self.length(2048)
        os.environ[WINDOW] = "2"
        later_done = threading.Event()

        class SignaledExecutor(ThreadPoolExecutor):
            def submit(self, fn, store, task, stopped, context):
                f = super().submit(fn, store, task, stopped, context)
                if task[0][0] == "tag_128k":
                    f.add_done_callback(lambda _: later_done.set())
                return f

        def read(keys, ptr, sizes):
            self.store.calls.append(keys)
            if keys[0] == "tag_0k":
                self.assertTrue(later_done.wait(3))
                return sizes
            self.assertEqual(keys[0], "tag_128k")
            result = list(sizes)
            result[128 + 51] = 0
            return result

        self.store._get_batch_zero_copy_impl = read
        with patch.object(native_prefetch, "ThreadPoolExecutor", SignaledExecutor):
            self.assertEqual(self.call(), 179)
        self.assertEqual(self.acks, [128] + [179] * 15)
        self.assertEqual(len(self.store.calls), 2)

    def test_verified_metrics_only(self):
        self.store.enable_storage_metrics = True
        self.store.prefetch_pgs = []
        self.store.prefetch_bandwidth = []
        self.store.short = "tag_126i"
        self.assertEqual(self.call("priority"), 126)
        self.assertEqual(self.store.prefetch_pgs, [126])
        self.assertEqual(len(self.store.prefetch_bandwidth), 1)

    def test_drain_inflight_on_cancel(self):
        self.length(2048)
        os.environ[WINDOW] = "2"
        first_active = threading.Event()
        release = threading.Event()

        def read(keys, ptr, sizes):
            self.store.calls.append(keys)
            if keys[0] == "tag_0k":
                first_active.set()
                self.assertTrue(release.wait(3))
            else:
                self.assertTrue(first_active.wait(3))
                self.stop.set()
            return sizes

        self.store._get_batch_zero_copy_impl = read
        with ThreadPoolExecutor(1) as callers:
            result = callers.submit(self.call)
            try:
                self.assertTrue(self.stop.wait(3))
                self.assertFalse(result.done())
                self.assertEqual(self.acks, [])
            finally:
                release.set()
            self.assertEqual(result.result(timeout=3), 0)
        self.assertEqual(self.acks, [0] * 16)
        self.assertEqual(len(self.store.calls), 2)

    def test_no_flag(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(self.try_read())
        self.assertFalse(self.acks or self.store.calls)

    def test_partial_tail(self):
        self.op.host_indices = self.op.host_indices[: 299 * 64]
        self.op.hash_value = self.op.hash_value[:299]
        self.assertEqual(self.call("priority"), 299)
        self.assertEqual(self.acks, [128, 256, 299])

    def test_failure(self):
        self.store.raise_at = "tag_270k"
        with self.assertLogs(native_prefetch.logger, level="ERROR"):
            self.assertEqual(self.call(), 256)
        self.assertEqual(self.acks, [128, 256, 256, 256])

    def test_stopped(self):
        self.stop.set()
        self.assertEqual(self.call(), 0)
        self.assertEqual(self.acks, [0] * 4)
        self.assertFalse(self.store.calls)

    def test_stopped_inflight(self):
        fn = self.store._get_batch_zero_copy_impl

        def stop(*a):
            self.stop.set()
            return fn(*a)

        self.store._get_batch_zero_copy_impl = stop
        self.assertEqual(self.call(), 0)
        self.assertEqual(self.acks, [0] * 4)

    def test_fallback(self):
        self.assertIsNone(self.call("off"))
        self.store.config.standalone_storage = True
        self.assertIsNone(self.call())
        self.store.config.standalone_storage = False
        self.c.storage_backend_type = "other"
        self.assertIsNone(self.call())
        self.c.storage_backend_type = "mooncake"
        self.op.host_indices[64] = 0
        self.assertIsNone(self.call())
        self.assertFalse(self.store.calls or self.acks)

    def test_direct_only(self):
        for field, value in (
            ("protocol", "tcp"),
            ("global_segment_size", 1024),
            ("enable_ssd_offload", True),
        ):
            with patch.object(self.store.config, field, value):
                self.assertIsNone(self.call())
        self.store.enable_group_semantics = True
        self.assertIsNone(self.call())
        self.assertFalse(self.store.calls)

    def test_client_offload_opt_in(self):
        self.store.config.enable_ssd_offload = True
        self.assertIsNone(self.call())
        self.assertFalse(self.store.calls)
        with patch.dict(os.environ, {"SGLANG_MOONCAKE_PREFETCH_SSD": "1"}):
            # Unknown or malformed settings must keep the regular path.
            del self.store.config.enable_ssd_offload
            self.assertIsNone(self.call())
            self.store.config.enable_ssd_offload = "false"
            self.assertIsNone(self.call())
            self.assertFalse(self.store.calls)
            self.store.config.enable_ssd_offload = True
            self.assertEqual(self.call(), 512)
        self.assertEqual(self.acks, [128, 256, 384, 512])

    def test_later_success_does_not_inflate_metrics(self):
        self.store.enable_storage_metrics = True
        self.store.prefetch_pgs = []
        self.store.prefetch_bandwidth = []
        second_read = threading.Event()

        def read(keys, ptr, sizes):
            if keys[0] == "tag_0k":
                if not second_read.wait(3):
                    raise TimeoutError("second batch did not run")
                result = list(sizes)
                result[128 + 10] = 0
                return result
            second_read.set()
            return sizes

        self.store._get_batch_zero_copy_impl = read
        self.assertEqual(self.call(), 10)
        self.assertEqual(self.store.prefetch_pgs, [10])
        self.assertEqual(len(self.store.prefetch_bandwidth), 1)
        self.assertEqual(self.acks, [10] * 4)

    def test_overlapping(self):
        self.store.registered_pools["indexer"].kv_buffer = 100
        self.assertIsNone(self.call())
        self.assertFalse(self.store.calls or self.acks)

    def test_unregistered(self):
        self.op.host_indices[0] = 9999 * 64
        self.assertIsNone(self.call())
        self.assertFalse(self.store.calls or self.acks)


if __name__ == "__main__":
    unittest.main()
