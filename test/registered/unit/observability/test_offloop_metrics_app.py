"""Pure-CPU unit tests for the off-loop Prometheus /metrics ASGI app."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import asyncio
import gzip
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from typing import Dict, List, Optional, Tuple

from prometheus_client import CollectorRegistry, Gauge, make_asgi_app, multiprocess
from prometheus_client.core import GaugeMetricFamily

from sglang.srt.observability.offloop_metrics_app import OffloopMetricsApp


async def _call_asgi(
    app,
    *,
    method: str = "GET",
    query_string: bytes = b"",
    headers: Optional[List[Tuple[bytes, bytes]]] = None,
) -> Tuple[int, Dict[bytes, bytes], bytes]:
    scope = {
        "type": "http",
        "method": method,
        "path": "/metrics",
        "query_string": query_string,
        "headers": headers or [],
    }
    sent: List[dict] = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg):
        sent.append(msg)

    await app(scope, receive, send)
    status = sent[0]["status"]
    resp_headers = {k.lower(): v for k, v in sent[0]["headers"]}
    body = b"".join(m.get("body", b"") for m in sent[1:])
    return status, resp_headers, body


class _GatedCollector:
    """Thread-safe collector that blocks until the test releases it."""

    def __init__(self):
        self.calls = 0
        self.entered = threading.Event()
        self.release = threading.Event()
        self.released_in_time: List[bool] = []
        self._lock = threading.Lock()

    def describe(self):
        return []

    def collect(self):
        self.entered.set()
        # Only an event loop that is still running can set `release`.
        released = self.release.wait(timeout=2.0)
        with self._lock:
            self.calls += 1
            self.released_in_time.append(released)
        g = GaugeMetricFamily("sglang_test_gated_gauge", "Test gated gauge")
        g.add_metric([], 1.0)
        yield g


class TestOffloopMetricsApp(unittest.TestCase):
    def test_parity_with_real_multiprocess_make_asgi_app(self):
        with tempfile.TemporaryDirectory() as mp_dir:
            # Populate a real multiprocess .db file from a child process.
            env = os.environ.copy()
            env["PROMETHEUS_MULTIPROC_DIR"] = mp_dir
            code = (
                "from prometheus_client import Gauge\n"
                "g = Gauge('sglang:test_queue_reqs', 'Queued reqs', "
                "['model'], multiprocess_mode='mostrecent')\n"
                "g.labels(model='m1').set(42)\n"
                "h = Gauge('sglang:test_other', 'Other', multiprocess_mode='mostrecent')\n"
                "h.set(7)\n"
            )
            subprocess.run([sys.executable, "-c", code], env=env, check=True)

            reg_ref = CollectorRegistry()
            multiprocess.MultiProcessCollector(reg_ref, path=mp_dir)
            ref_app = make_asgi_app(registry=reg_ref)

            reg_new = CollectorRegistry()
            multiprocess.MultiProcessCollector(reg_new, path=mp_dir)
            new_app = OffloopMetricsApp(registry=reg_new)

            async def _run():
                cases = [
                    ("GET", [], b""),
                    (
                        "GET",
                        [(b"accept", b"application/openmetrics-text; version=1.0.0")],
                        b"",
                    ),
                    ("GET", [(b"accept-encoding", b"gzip")], b""),
                    ("GET", [(b"accept-encoding", b"gzip;q=0")], b""),
                    ("POST", [], b""),
                    ("HEAD", [], b""),
                ]
                for method, hdrs, qs in cases:
                    s1, h1, b1 = await _call_asgi(
                        ref_app, method=method, query_string=qs, headers=hdrs
                    )
                    s2, h2, b2 = await _call_asgi(
                        new_app, method=method, query_string=qs, headers=hdrs
                    )
                    self.assertEqual(s1, s2)
                    self.assertEqual(h1.get(b"content-type"), h2.get(b"content-type"))
                    self.assertEqual(
                        h1.get(b"content-encoding"), h2.get(b"content-encoding")
                    )
                    if h1.get(b"content-encoding") == b"gzip":
                        self.assertEqual(gzip.decompress(b1), gzip.decompress(b2))
                    else:
                        self.assertEqual(b1, b2)

            asyncio.run(_run())

    def test_sequential_scrapes_are_always_fresh(self):
        reg = CollectorRegistry()
        g = Gauge("sglang_test_fresh", "Freshness", registry=reg)
        app = OffloopMetricsApp(registry=reg)

        async def _run():
            for value in (1, 2, 3):
                g.set(value)
                _, _, body = await _call_asgi(app)
                self.assertIn(f"sglang_test_fresh {value}.0".encode(), body)
            self.assertEqual(app.collections, 3)

        asyncio.run(_run())

    def test_concurrent_scrapes_share_one_collection_off_loop(self):
        collector = _GatedCollector()
        reg = CollectorRegistry()
        reg.register(collector)
        app = OffloopMetricsApp(registry=reg)

        async def _run():
            t_cancel = asyncio.create_task(_call_asgi(app))
            waiters = [asyncio.create_task(_call_asgi(app)) for _ in range(11)]
            self.assertTrue(await asyncio.to_thread(collector.entered.wait, 2.0))
            # A cancelled client must not cancel the shared collection.
            t_cancel.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await t_cancel
            collector.release.set()
            results = await asyncio.gather(*waiters)

            # The loop stayed responsive while the thread was collecting.
            self.assertEqual(collector.released_in_time, [True])
            self.assertEqual(app.collections, 1)
            for status, _, body in results:
                self.assertEqual(status, 200)
                self.assertIn(b"sglang_test_gated_gauge 1.0", body)
            await asyncio.sleep(0)
            self.assertEqual(app._state.inflight, {})
            self.assertEqual(app._state.waiters, {})

        asyncio.run(_run())

    def test_queued_collection_is_skipped_when_all_clients_leave(self):
        collector = _GatedCollector()
        reg = CollectorRegistry()
        reg.register(collector)
        app = OffloopMetricsApp(registry=reg)

        async def _run():
            t_a = asyncio.create_task(_call_asgi(app))
            self.assertTrue(await asyncio.to_thread(collector.entered.wait, 2.0))
            # Different key, queued behind the running collection.
            t_b = asyncio.create_task(
                _call_asgi(app, headers=[(b"accept-encoding", b"gzip")])
            )
            await asyncio.sleep(0)
            t_b.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await t_b
            collector.release.set()
            status, _, _ = await t_a
            self.assertEqual(status, 200)
            for _ in range(3):
                await asyncio.sleep(0)
            self.assertEqual(collector.calls, 1)
            self.assertEqual(app._state.inflight, {})

            # The skipped key recovers on the next scrape.
            status, _, _ = await _call_asgi(
                app, headers=[(b"accept-encoding", b"gzip")]
            )
            self.assertEqual(status, 200)
            self.assertEqual(collector.calls, 2)

        asyncio.run(_run())

    def test_app_survives_cancelled_tasks_and_event_loop_changes(self):
        reg = CollectorRegistry()
        Gauge("sglang_test_loops", "Loops", registry=reg).set(5)
        app = OffloopMetricsApp(registry=reg)

        async def _cancel_before_start():
            task = asyncio.create_task(_call_asgi(app))
            await asyncio.sleep(0)
            # Cancel the shared task before its coroutine ever runs.
            inflight = next(iter(app._state.inflight.values()))
            inflight.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            status, _, body = await _call_asgi(app)
            self.assertEqual(status, 200)
            self.assertIn(b"sglang_test_loops 5.0", body)

        async def _scrape():
            status, _, body = await _call_asgi(app)
            self.assertEqual(status, 200)
            self.assertIn(b"sglang_test_loops 5.0", body)

        asyncio.run(_cancel_before_start())
        asyncio.run(_scrape())

    def test_distinct_keys_collect_one_at_a_time(self):
        active = 0
        max_active = 0
        lock = threading.Lock()
        first_entered = threading.Event()
        release = threading.Event()

        class _ConcurrencyTrackingCollector:
            def describe(self):
                for name in ("metric_a", "metric_b", "metric_c"):
                    yield GaugeMetricFamily(name, "Tracked")

            def collect(self):
                nonlocal active, max_active
                with lock:
                    active += 1
                    max_active = max(max_active, active)
                first_entered.set()
                release.wait(timeout=2.0)
                try:
                    for name in ("metric_a", "metric_b", "metric_c"):
                        yield GaugeMetricFamily(name, "Tracked", value=1.0)
                finally:
                    with lock:
                        active -= 1

        reg = CollectorRegistry()
        reg.register(_ConcurrencyTrackingCollector())
        app = OffloopMetricsApp(registry=reg)

        async def _run():
            tasks = [
                asyncio.create_task(_call_asgi(app, query_string=qs))
                for qs in (
                    b"name[]=metric_a",
                    b"name[]=metric_b",
                    b"name[]=metric_c",
                    # Same canonical key as the first one: shares its collection.
                    b"name[]=metric_a&name[]=metric_a",
                )
            ]
            self.assertTrue(await asyncio.to_thread(first_entered.wait, 2.0))
            await asyncio.sleep(0.02)
            release.set()
            results = await asyncio.gather(*tasks)

            for status, _, _ in results:
                self.assertEqual(status, 200)
            self.assertIn(b"metric_b 1.0", results[1][2])
            self.assertNotIn(b"metric_b", results[0][2])
            self.assertEqual(results[0][2], results[3][2])
            self.assertEqual(max_active, 1)
            self.assertEqual(app.collections, 3)
            await asyncio.sleep(0)
            self.assertEqual(app._state.inflight, {})

        asyncio.run(_run())

    def test_collection_error_propagates_and_does_not_stick(self):
        class _FlakyCollector:
            def __init__(self):
                self.fail = True

            def describe(self):
                return []

            def collect(self):
                if self.fail:
                    raise RuntimeError("boom")
                yield GaugeMetricFamily("sglang_test_recovered", "Recovered", value=1)

        collector = _FlakyCollector()
        reg = CollectorRegistry()
        reg.register(collector)
        app = OffloopMetricsApp(registry=reg)

        async def _run():
            with self.assertRaises(RuntimeError):
                await _call_asgi(app)
            collector.fail = False
            status, _, body = await _call_asgi(app)
            self.assertEqual(status, 200)
            self.assertIn(b"sglang_test_recovered 1.0", body)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
