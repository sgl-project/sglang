"""/metrics rendered in a helper process, checked against prometheus_client."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import asyncio
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry, make_asgi_app, multiprocess
from starlette.routing import Mount

from sglang.srt.entrypoints.server_utils import add_prometheus_middleware
from sglang.srt.observability import prometheus_exposition
from sglang.srt.observability.prometheus_exposition import (
    PrometheusExpositionProcess,
    make_offloaded_metrics_app,
)
from sglang.test.test_utils import CustomTestCase

# Written by a separate process, as the scheduler and tokenizer processes do.
_WRITER = """
from prometheus_client import Counter, Gauge, Histogram
c = Counter("sglang:demo_requests", "Requests.", ["model", "phase"])
c.labels("m", "prefill").inc(3)
c.labels("m", "decode").inc(7)
Gauge("sglang:demo_running", "Running.", ["model"], multiprocess_mode="livesum").labels("m").set(4)
h = Histogram("sglang:demo_latency_seconds", "Latency.", ["model"], buckets=(0.01, 0.1, 1.0))
for v in (0.005, 0.05, 0.5, 5.0):
    h.labels("m").observe(v)
"""

# Loaded into the helper through PYTHONPATH: writes to stdout at interpreter start
# and on every request, as a chatty sitecustomize would.
_NOISY_SITECUSTOMIZE = """
import json, sys
print("sitecustomize says hi", flush=True)
_loads = json.loads
def loads(*args, **kwargs):
    sys.stdout.write("parsing a request\\n")
    sys.stdout.flush()
    return _loads(*args, **kwargs)
json.loads = loads
"""

# Before each render the helper logs it and sleeps for the seconds in a file, so a
# test can slow it down (an outage) and bring it back.
_LOGGED_SLOW_RENDER = """
    with open(os.environ["TEST_RENDER_LOG"], "a") as log:
        log.write("render\\n")
    with open(os.environ["TEST_RENDER_DELAY"]) as delay:
        __import__("time").sleep(float(delay.read()))
"""

# A regression that hangs (e.g. an exchange without a deadline) fails, not stalls CI.
_TEST_DEADLINE_S = 30


def _run(coro):
    async def bounded():
        return await asyncio.wait_for(coro, _TEST_DEADLINE_S)

    return asyncio.run(bounded())


_REQUESTS = [
    ("/metrics", {}),
    ("/metrics", {"Accept": "application/openmetrics-text; version=1.0.0"}),
    ("/metrics", {"Accept-Encoding": "gzip"}),
    ("/metrics?name[]=sglang:demo_running", {}),
]


class TestPrometheusExposition(CustomTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        env = mock.patch.dict(os.environ, {"PROMETHEUS_MULTIPROC_DIR": self.dir})
        env.start()
        self.addCleanup(env.stop)
        subprocess.run([sys.executable, "-c", _WRITER], check=True)

    def test_responses_match_make_asgi_app(self):
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry, path=self.dir)
        # The route as it was before the offload.
        expected_app = FastAPI()
        expected_app.routes.append(Mount("/metrics", make_asgi_app(registry=registry)))
        app = FastAPI()
        renderer = add_prometheus_middleware(app)
        with TestClient(app) as client, TestClient(expected_app) as expected_client:
            for url, headers in _REQUESTS:
                with self.subTest(url=url, headers=headers):
                    got = client.get(url, headers=headers)
                    want = expected_client.get(url, headers=headers)
                    self.assertEqual(got.status_code, 200)
                    self.assertEqual(
                        got.headers.get("content-type"),
                        want.headers.get("content-type"),
                    )
                    self.assertEqual(
                        got.headers.get("content-encoding"),
                        want.headers.get("content-encoding"),
                    )
                    self.assertEqual(got.content, want.content)
            # The samples really came from the writer process.
            body = client.get("/metrics").text
            self.assertIn(
                'sglang:demo_requests_total{model="m",phase="decode"} 7.0', body
            )
            self.assertIn('sglang:demo_running{model="m"} 4.0', body)
            # httpx decodes the body; the header shows it was sent compressed.
            gz = client.get("/metrics", headers={"Accept-Encoding": "gzip"})
            self.assertEqual(gz.headers.get("content-encoding"), "gzip")
            self.assertEqual(gz.text, body)
            # As the server's lifespan does on shutdown.
            client.portal.call(renderer.aclose)

    def test_event_loop_runs_while_rendering(self):
        async def run():
            renderer = PrometheusExpositionProcess()
            task = asyncio.create_task(renderer.render("", "", {}))
            # One loop iteration runs the task until it first yields; rendering
            # inline would finish the whole response within it.
            await asyncio.sleep(0)
            pending_after_start = not task.done()
            status, _, body = await task
            await renderer.aclose()
            return status, body, pending_after_start

        status, body, pending_after_start = _run(run())
        self.assertEqual(status, "200 OK")
        self.assertIn(b"sglang:demo_requests_total", body)
        self.assertTrue(pending_after_start)

    def test_dead_helper_is_replaced(self):
        async def run():
            renderer = PrometheusExpositionProcess()
            first = await renderer.render("", "", {})
            reaped = renderer._helper.proc
            reaped.kill()
            await reaped.wait()
            after_reaped = await renderer.render("", "", {})
            # Dies mid-exchange: this request fails, the next one recovers. Stopped
            # first so it is alive when the request checks it, whatever the loop's
            # child reaping does.
            dying = renderer._helper.proc
            self.assertIsNot(dying, reaped)
            os.kill(dying.pid, signal.SIGSTOP)
            in_flight = asyncio.create_task(renderer.render("", "", {}))
            for _ in range(10):  # until the request waits on the reply
                await asyncio.sleep(0)
            dying.kill()
            with self.assertLogs(prometheus_exposition.logger, "WARNING"):
                with self.assertRaises(
                    (asyncio.IncompleteReadError, BrokenPipeError, ConnectionResetError)
                ):
                    await in_flight
            recovered = await renderer.render("", "", {})
            self.assertIsNot(renderer._helper.proc, dying)
            await renderer.aclose()
            return first, after_reaped, recovered

        first, after_reaped, recovered = _run(run())
        self.assertEqual(after_reaped, first)
        self.assertEqual(recovered, first)

    def test_silent_helper_times_out_and_is_replaced(self):
        async def run():
            renderer = PrometheusExpositionProcess()
            first = await renderer.render("", "", {})
            stopped = renderer._helper.proc
            os.kill(stopped.pid, signal.SIGSTOP)  # alive but silent
            renders = [
                asyncio.create_task(renderer.render("", "", {})) for _ in range(3)
            ]
            with self.assertLogs(prometheus_exposition.logger, "WARNING"):
                results = await asyncio.gather(*renders, return_exceptions=True)
            # The stopped helper was killed, not left holding the lock.
            self.assertIsNotNone(await stopped.wait())
            self.assertIsNot(renderer._helper.proc, stopped)
            await renderer.aclose()
            return first, results

        with mock.patch.object(prometheus_exposition, "_EXCHANGE_TIMEOUT_S", 1.0):
            first, results = _run(run())
        self.assertIsInstance(results[0], asyncio.TimeoutError)
        self.assertEqual(results[1:], [first, first])

    def test_retries_against_a_silent_helper_do_not_pile_up(self):
        async def run():
            renderer = PrometheusExpositionProcess()
            first = await renderer.render("", "", {})
            stopped = renderer._helper.proc
            os.kill(stopped.pid, signal.SIGSTOP)  # alive but silent
            others = asyncio.all_tasks()
            in_flight = []
            with self.assertLogs(prometheus_exposition.logger, "WARNING"):
                # A scraper that gives up on each request well before the exchange
                # deadline and retries, as Prometheus does against a slow target.
                for _ in range(5):
                    with self.assertRaises(asyncio.TimeoutError):
                        await asyncio.wait_for(renderer.render("", "", {}), 0.05)
                    in_flight.append(len(asyncio.all_tasks() - others))
                # The exchange that owns the pipe hits its deadline and is replaced.
                recovered = await renderer.render("", "", {})
            self.assertIsNotNone(await stopped.wait())
            await renderer.aclose()
            return first, in_flight, recovered

        with mock.patch.object(prometheus_exposition, "_EXCHANGE_TIMEOUT_S", 1.0):
            first, in_flight, recovered = _run(run())
        # Only the first request's exchange holds the pipe; the retries that gave
        # up while waiting for it left nothing behind.
        self.assertEqual(in_flight, [1] * 5)
        self.assertEqual(recovered, first)

    def test_helper_output_does_not_desync_replies(self):
        site = tempfile.TemporaryDirectory()
        self.addCleanup(site.cleanup)
        with open(os.path.join(site.name, "sitecustomize.py"), "w") as f:
            f.write(_NOISY_SITECUSTOMIZE)

        async def run():
            renderer = PrometheusExpositionProcess()
            renders = [await renderer.render("", "", {}) for _ in range(3)]
            helper = renderer._helper.proc
            await renderer.aclose()
            return renders, helper

        expected = _run(run())[0][0]
        with mock.patch.dict(os.environ, {"PYTHONPATH": site.name}):
            renders, helper = _run(run())
        self.assertEqual(renders, [expected] * 3)
        self.assertEqual(helper.returncode, 0)

    def test_cancelled_caller_keeps_the_helper(self):
        async def run():
            renderer = PrometheusExpositionProcess()
            first = await renderer.render("", "", {})
            helper = renderer._helper.proc
            # Stopped so the cancel lands while the exchange waits on the reply.
            os.kill(helper.pid, signal.SIGSTOP)
            caller = asyncio.create_task(renderer.render("", "", {}))
            for _ in range(10):  # until the request waits on the reply
                await asyncio.sleep(0)
            caller.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await caller
            os.kill(helper.pid, signal.SIGCONT)
            after_cancel = await renderer.render("", "", {})
            kept = renderer._helper.proc is helper
            await renderer.aclose()
            return first, after_cancel, kept

        first, after_cancel, kept = _run(run())
        self.assertEqual(after_cancel, first)
        self.assertTrue(kept)

    def test_each_event_loop_gets_its_own_helper(self):
        renderer = PrometheusExpositionProcess()
        first_loop, second_loop = asyncio.new_event_loop(), asyncio.new_event_loop()
        self.addCleanup(first_loop.close)
        self.addCleanup(second_loop.close)

        async def render():
            return await renderer.render("", "", {}), renderer._helper

        first, first_helper = first_loop.run_until_complete(
            asyncio.wait_for(render(), _TEST_DEADLINE_S)
        )
        second, second_helper = second_loop.run_until_complete(
            asyncio.wait_for(render(), _TEST_DEADLINE_S)
        )
        third, third_helper = second_loop.run_until_complete(
            asyncio.wait_for(render(), _TEST_DEADLINE_S)
        )
        # The second loop started its own helper and left the first one alone.
        self.assertEqual([second, third], [first, first])
        self.assertIsNot(second_helper, first_helper)
        self.assertIs(third_helper, second_helper)
        self.assertIsNone(first_helper.proc.returncode)
        second_loop.run_until_complete(renderer.aclose())
        self.assertEqual(second_helper.proc.returncode, 0)
        self.assertIsNone(renderer._helper)

        async def close_first():
            first_helper.proc.stdin.close()
            await first_helper.proc.wait()
            first_helper.transport.close()

        first_loop.run_until_complete(close_first())

    def test_app_skips_disconnected_client_and_fails_closed(self):
        class FailingRenderer:
            async def render(self, accept, accept_encoding, params):
                raise RuntimeError("helper gone")

        def call(app, message):
            sent = []

            async def receive():
                return message

            async def send(m):
                sent.append(m)

            scope = {"type": "http", "headers": [], "query_string": b""}
            _run(app(scope, receive, send))
            return sent

        renderer = PrometheusExpositionProcess()
        disconnect = {"type": "http.disconnect"}
        self.assertEqual(call(make_offloaded_metrics_app(renderer), disconnect), [])
        self.assertIsNone(renderer._helper)  # nothing was rendered
        sent = call(
            make_offloaded_metrics_app(FailingRenderer()),
            {"type": "http.request", "body": b"", "more_body": False},
        )
        self.assertEqual(sent[0]["status"], 503)
        self.assertIn(b"helper gone", sent[1]["body"])

    def test_clients_that_left_during_an_outage_are_not_served(self):
        log, delay = (os.path.join(self.dir, name) for name in ("log", "delay"))
        with open(delay, "w") as f:
            f.write("0")
        request = {"type": "http.request", "body": b"", "more_body": False}
        scope = {"type": "http", "headers": [], "query_string": b""}

        async def run():
            renderer = PrometheusExpositionProcess()
            app = make_offloaded_metrics_app(renderer)
            left = asyncio.Event()

            def client(leaves):
                # As uvicorn does: the request, then http.disconnect once the client
                # is gone; the handler itself is never cancelled.
                messages, sent = [request], []

                async def receive():
                    if messages:
                        return messages.pop()
                    await (left if leaves else asyncio.Event()).wait()
                    return {"type": "http.disconnect"}

                async def send(message):
                    sent.append(message)

                return sent, asyncio.create_task(app(scope, receive, send))

            await renderer.render("", "", {})  # the helper is up
            with open(delay, "w") as f:
                f.write("0.5")  # the outage
            abandoned = [client(leaves=True)]
            await asyncio.sleep(0.1)  # its render owns the pipe
            abandoned += [client(leaves=True) for _ in range(4)]
            await asyncio.sleep(0.1)  # the others wait for the pipe
            left.set()  # their scraper timed out
            with open(delay, "w") as f:
                f.write("0")  # the helper is back
            live_sent, live = client(leaves=False)
            await asyncio.gather(*(task for _, task in abandoned))
            await live
            await renderer.aclose()
            with open(log) as f:
                renders = len(f.readlines())
            return [sent for sent, _ in abandoned], live_sent, renders

        with (
            mock.patch.object(
                prometheus_exposition,
                "_HELPER_SOURCE",
                prometheus_exposition._HELPER_SOURCE.replace(
                    "    status, headers, body = _bake_output(",
                    _LOGGED_SLOW_RENDER.lstrip("\n")
                    + "    status, headers, body = _bake_output(",
                ),
            ),
            mock.patch.dict(
                os.environ, {"TEST_RENDER_LOG": log, "TEST_RENDER_DELAY": delay}
            ),
        ):
            abandoned_sent, live_sent, renders = _run(run())
        self.assertEqual(abandoned_sent, [[]] * 5)
        self.assertEqual(live_sent[0]["status"], 200)
        self.assertIn(b"sglang:demo_requests_total", live_sent[1]["body"])
        # The warm-up render, the exchange that owned the pipe when its client left,
        # and the live client; none for the clients that left while waiting.
        self.assertEqual(renders, 3)

    def test_missing_multiproc_dir_fails_at_startup(self):
        with mock.patch.dict(os.environ):
            del os.environ["PROMETHEUS_MULTIPROC_DIR"]
            with self.assertRaises(ValueError):
                PrometheusExpositionProcess()
        with mock.patch.dict(
            os.environ, {"PROMETHEUS_MULTIPROC_DIR": os.path.join(self.dir, "nope")}
        ):
            with self.assertRaises(ValueError):
                PrometheusExpositionProcess()

    def test_ignores_empty_and_truncated_header_worker_files(self):
        # A worker killed or scraped before writing the 4-byte mmap header leaves
        # a 0..3-byte *.db file that causes upstream MultiProcessCollector to raise
        # ValueError / struct.error on every scrape.
        empty_db = os.path.join(self.dir, "counter_1234.db")
        short_db = os.path.join(self.dir, "gauge_liveall_5678.db")
        non_db = os.path.join(self.dir, "notes.txt")
        with open(empty_db, "wb") as f:
            f.write(b"")
        with open(short_db, "wb") as f:
            f.write(b"\x00\x00\x00")
        with open(non_db, "wb") as f:
            f.write(b"not-a-db")

        valid_files = prometheus_exposition._valid_multiprocess_db_files(self.dir)
        self.assertNotIn(empty_db, valid_files)
        self.assertNotIn(short_db, valid_files)
        self.assertNotIn(non_db, valid_files)
        self.assertGreaterEqual(len(valid_files), 1)
        self.assertEqual(
            prometheus_exposition._valid_multiprocess_db_files(
                os.path.join(self.dir, "missing")
            ),
            [],
        )
        vanished_entry = mock.MagicMock()
        vanished_entry.name = "gauge_live_9999.db"
        vanished_entry.stat.side_effect = FileNotFoundError
        scandir_cm = mock.MagicMock()
        scandir_cm.__enter__.return_value = [vanished_entry]
        with mock.patch("os.scandir", return_value=scandir_cm):
            self.assertEqual(
                prometheus_exposition._valid_multiprocess_db_files(self.dir), []
            )

        app = FastAPI()
        renderer = add_prometheus_middleware(app)
        with TestClient(app) as client:
            first = client.get("/metrics")
            helper_pid = renderer._helper.proc.pid
            second = client.get("/metrics")
            self.assertEqual(first.status_code, 200)
            self.assertEqual(second.status_code, 200)
            self.assertEqual(renderer._helper.proc.pid, helper_pid)
            self.assertIn(
                'sglang:demo_requests_total{model="m",phase="decode"} 7.0',
                first.text,
            )
            self.assertIn('sglang:demo_running{model="m"} 4.0', first.text)
            client.portal.call(renderer.aclose)


if __name__ == "__main__":
    unittest.main()
