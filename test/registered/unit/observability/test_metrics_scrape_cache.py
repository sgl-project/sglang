"""Pure-CPU unit tests for off-loop Prometheus /metrics caching and coalescing."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import asyncio
import gzip
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from typing import Dict, List, Optional, Tuple

from prometheus_client import CollectorRegistry, Gauge, make_asgi_app, multiprocess
from prometheus_client.core import GaugeMetricFamily

from sglang.srt.observability.metrics_scrape_cache import CachedMetricsApp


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


class _SlowCollector:
    """Thread-safe collector that sleeps to exercise off-loop coalescing."""

    def __init__(self, delay_s: float = 0.08):
        self.delay_s = delay_s
        self.calls = 0
        self._lock = threading.Lock()
        self.value = 1.0

    def describe(self):
        return []

    def collect(self):
        time.sleep(self.delay_s)
        with self._lock:
            self.calls += 1
            val = self.value
        g = GaugeMetricFamily("sglang_test_slow_gauge", "Test slow gauge")
        g.add_metric([], val)
        yield g


class TestCachedMetricsApp(unittest.TestCase):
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
            )
            subprocess.run([sys.executable, "-c", code], env=env, check=True)

            reg_ref = CollectorRegistry()
            multiprocess.MultiProcessCollector(reg_ref, path=mp_dir)
            ref_app = make_asgi_app(registry=reg_ref)

            reg_cached = CollectorRegistry()
            multiprocess.MultiProcessCollector(reg_cached, path=mp_dir)
            cached_app = CachedMetricsApp(registry=reg_cached, cache_ttl_ms=100.0)

            async def _run():
                cases = [
                    ([], b""),
                    (
                        [(b"accept", b"application/openmetrics-text; version=1.0.0")],
                        b"",
                    ),
                    ([(b"accept-encoding", b"gzip")], b""),
                    ([(b"accept-encoding", b"gzip;q=0")], b""),
                ]
                for hdrs, qs in cases:
                    s1, h1, b1 = await _call_asgi(
                        ref_app, query_string=qs, headers=hdrs
                    )
                    s2, h2, b2 = await _call_asgi(
                        cached_app, query_string=qs, headers=hdrs
                    )
                    self.assertEqual(s1, 200)
                    self.assertEqual(s2, 200)
                    self.assertEqual(h1.get(b"content-type"), h2.get(b"content-type"))
                    self.assertEqual(
                        h1.get(b"content-encoding"), h2.get(b"content-encoding")
                    )
                    if h1.get(b"content-encoding") == b"gzip":
                        self.assertEqual(gzip.decompress(b1), gzip.decompress(b2))
                    else:
                        self.assertEqual(b1, b2)

            asyncio.run(_run())

    def test_ttl_cache_expiry_canonical_query_and_lru_eviction(self):
        now = [100.0]
        reg = CollectorRegistry()
        g = Gauge("sglang_test_ttl", "TTL test", registry=reg)
        g.set(1)
        app = CachedMetricsApp(
            registry=reg,
            cache_ttl_ms=100.0,
            max_cache_entries=2,
            clock=lambda: now[0],
        )

        async def _run():
            _, _, b1 = await _call_asgi(app, query_string=b"name[]=b&name[]=a")
            self.assertEqual(app.scrapes, 1)
            self.assertEqual(app.cache_hits, 0)

            # Reordered name[] hits the same canonical cache entry.
            now[0] = 100.05
            _, _, b2 = await _call_asgi(app, query_string=b"name[]=a&name[]=b")
            self.assertEqual(b1, b2)
            self.assertEqual(app.scrapes, 1)
            self.assertEqual(app.cache_hits, 1)

            # After TTL expires, fresh value is collected.
            g.set(9)
            now[0] = 100.15
            _, _, b3 = await _call_asgi(app, query_string=b"")
            self.assertIn(b"sglang_test_ttl 9.0", b3)
            self.assertEqual(app.scrapes, 2)

            # LRU cap enforced at 2 entries.
            await _call_asgi(app, headers=[(b"accept", b"text/plain")])
            await _call_asgi(
                app,
                headers=[(b"accept", b"application/openmetrics-text; version=1.0.0")],
            )
            self.assertLessEqual(len(app._cache), 2)

        asyncio.run(_run())

    def test_single_flight_coalescing_shield_and_non_blocking_loop(self):
        collector = _SlowCollector(delay_s=0.08)
        reg = CollectorRegistry()
        reg.register(collector)
        app = CachedMetricsApp(registry=reg, cache_ttl_ms=100.0)

        async def _run():
            ticks = 0

            async def ticker():
                nonlocal ticks
                for _ in range(5):
                    await asyncio.sleep(0.01)
                    ticks += 1

            t_tick = asyncio.create_task(ticker())
            t_cancel = asyncio.create_task(_call_asgi(app))
            waiters = [asyncio.create_task(_call_asgi(app)) for _ in range(11)]
            await asyncio.sleep(0.015)
            t_cancel.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await t_cancel

            results = await asyncio.gather(*waiters)
            await t_tick

            # Event loop kept ticking while the thread collected metrics.
            self.assertEqual(ticks, 5)
            # All 12 concurrent cold requests coalesced into a single collect().
            self.assertEqual(collector.calls, 1)
            self.assertEqual(app.scrapes, 1)
            for status, _, body in results:
                self.assertEqual(status, 200)
                self.assertIn(b"sglang_test_slow_gauge 1.0", body)

        asyncio.run(_run())

    def test_http_methods_head_options_and_405(self):
        reg = CollectorRegistry()
        Gauge("sglang_test_methods", "Methods", registry=reg).set(7)
        app = CachedMetricsApp(registry=reg, cache_ttl_ms=100.0)

        async def _run():
            s, h, b = await _call_asgi(app, method="HEAD")
            self.assertEqual(s, 200)
            self.assertEqual(b, b"")
            self.assertIn(b"content-type", h)

            s, h, b = await _call_asgi(app, method="OPTIONS")
            self.assertEqual(s, 200)
            self.assertIn(b"GET", h[b"allow"])
            self.assertEqual(b, b"")

            s, _, _ = await _call_asgi(app, method="POST")
            self.assertEqual(s, 405)

        asyncio.run(_run())

    def test_distinct_inflight_misses_are_bounded_and_serialized(self):
        import threading

        active = 0
        max_active = 0
        lock = threading.Lock()
        first_entered = threading.Event()
        release = threading.Event()

        class _ConcurrencyTrackingCollector:
            def describe(self):
                for name in ("metric_a", "metric_b", "metric_c"):
                    yield GaugeMetricFamily(name, "Bounded")

            def collect(self):
                nonlocal active, max_active
                with lock:
                    active += 1
                    max_active = max(max_active, active)
                first_entered.set()
                release.wait(timeout=2.0)
                try:
                    for name in ("metric_a", "metric_b", "metric_c"):
                        yield GaugeMetricFamily(name, "Bounded", value=1.0)
                finally:
                    with lock:
                        active -= 1

        reg = CollectorRegistry()
        reg.register(_ConcurrencyTrackingCollector())
        app = CachedMetricsApp(
            registry=reg,
            cache_ttl_ms=100.0,
            max_concurrent_scrapes=1,
            max_inflight_keys=2,
        )

        async def _run():
            # Two distinct keys enter in-flight (serialized to 1 worker thread),
            # a duplicate of key 1 coalesces, and a 3rd distinct key gets 503.
            t1 = asyncio.create_task(_call_asgi(app, query_string=b"name[]=metric_a"))
            t2 = asyncio.create_task(_call_asgi(app, query_string=b"name[]=metric_b"))
            t1_dup = asyncio.create_task(
                _call_asgi(app, query_string=b"name[]=metric_a")
            )
            await asyncio.to_thread(first_entered.wait, 2.0)
            # Yield once so t2 and t1_dup register in _inflight before key 3 probes.
            await asyncio.sleep(0)
            s3, h3, _ = await _call_asgi(app, query_string=b"name[]=metric_c")
            release.set()
            (s1, _, _), (s2, _, _), (s1_dup, _, _) = await asyncio.gather(
                t1, t2, t1_dup
            )
            self.assertEqual(s1, 200)
            self.assertEqual(s2, 200)
            self.assertEqual(s1_dup, 200)
            self.assertEqual(s3, 503)
            self.assertEqual(h3.get(b"retry-after"), b"1")
            self.assertEqual(max_active, 1)
            self.assertEqual(app.scrapes, 2)
            self.assertEqual(len(app._inflight), 0)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
