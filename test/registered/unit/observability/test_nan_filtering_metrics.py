"""The /metrics replies must not contain NaN samples: some gauges carry NaN
as a "no data" sentinel, and JSON-based scrapers reject it. The real
exposition helper (and the mounted route) is scraped against multiprocess
files a writer child process produced."""

import asyncio
import gzip
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from sglang.srt.observability.prometheus_exposition import (
    PrometheusExpositionProcess,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

# Multiprocess files as the scheduler would write them, NaN sentinel included.
_WRITER = """
import os

assert os.environ["PROMETHEUS_MULTIPROC_DIR"]
from prometheus_client import Gauge, Histogram

fwd_occupancy = Gauge(
    "sglang:fwd_occupancy",
    "Forward pass GPU occupancy percentage.",
    ["model_name"],
    multiprocess_mode="mostrecent",
)
fwd_occupancy.labels(model_name="test-model").set(float("nan"))

gen_throughput = Gauge("sglang:gen_throughput", "token/s", ["model_name"])
gen_throughput.labels(model_name="test-model").set(123.4)

all_nan = Gauge("sglang:all_nan_gauge", "desc", [], multiprocess_mode="mostrecent")
all_nan.set(float("nan"))

ttft = Histogram("sglang:time_to_first_token", "ttft", ["model_name"])
ttft.labels(model_name="test-model").observe(0.42)
ttft.labels(model_name="test-model").observe(0.17)
ttft.labels(model_name="test-model").observe(float("nan"))
"""


def _scrape(accept="", accept_encoding="", params=None):
    """One render through a fresh helper process, closed afterwards."""

    async def run():
        renderer = PrometheusExpositionProcess()
        try:
            return await renderer.render(accept, accept_encoding, params or {})
        finally:
            await renderer.aclose()

    return asyncio.run(run())


class TestNanFilteredMetricsExposition(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls._old_multiproc_dir = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
        cls._multiproc_dir = tempfile.mkdtemp(prefix="sglang_nan_filter_test_")
        # The writer must see the env var before importing prometheus_client.
        os.environ["PROMETHEUS_MULTIPROC_DIR"] = cls._multiproc_dir
        subprocess.run(
            [sys.executable, "-c", _WRITER],
            check=True,
            env=os.environ.copy(),
        )

    @classmethod
    def tearDownClass(cls):
        if cls._old_multiproc_dir is None:
            os.environ.pop("PROMETHEUS_MULTIPROC_DIR", None)
        else:
            os.environ["PROMETHEUS_MULTIPROC_DIR"] = cls._old_multiproc_dir
        if hasattr(cls, "_multiproc_dir"):
            for entry in pathlib.Path(cls._multiproc_dir).glob("*.db"):
                entry.unlink(missing_ok=True)
            pathlib.Path(cls._multiproc_dir).rmdir()

    def test_nan_samples_dropped_finite_samples_kept(self):
        _, _, body = _scrape()
        text = body.decode()
        self.assertNotIn("NaN", text)
        # Default-mode gauges keep their per-writer pid label.
        self.assertRegex(
            text, r'sglang:gen_throughput\{model_name="test-model",pid="\d+"\} 123\.4'
        )
        # Both all-NaN families are omitted entirely, header comments included.
        self.assertNotIn("fwd_occupancy", text)
        self.assertNotIn("all_nan_gauge", text)
        # Only the NaN _sum line disappears; the multiprocess count comes from
        # the +Inf bucket, which a NaN observation never enters (hence 2, not 3).
        self.assertIn(
            'sglang:time_to_first_token_count{model_name="test-model"} 2.0', text
        )
        self.assertNotIn("time_to_first_token_sum", text)
        # +Inf bucket bounds are legal values and must survive the filter.
        self.assertIn('le="+Inf"', text)

    def test_gzip_scrape_still_filtered(self):
        _, headers, body = _scrape(accept_encoding="gzip")
        content_encoding = dict(headers).get("Content-Encoding")
        self.assertEqual(content_encoding, "gzip")
        self.assertNotIn("NaN", gzip.decompress(body).decode())

    def test_restricted_scrape_of_nan_gauge_is_empty(self):
        _, _, body = _scrape(params={"name[]": ["sglang:all_nan_gauge"]})
        self.assertEqual(body.decode().strip(), "")

    def test_mounted_route_serves_filtered_metrics(self):
        """The full stack: real middleware, Starlette mount, uvicorn, HTTP."""
        import requests
        import uvicorn
        from starlette.applications import Starlette

        from sglang.srt.entrypoints.server_utils import add_prometheus_middleware

        app = Starlette(routes=[])
        renderer = add_prometheus_middleware(app)
        server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
        )
        threading.Thread(target=server.run, daemon=True).start()
        for _ in range(600):
            if server.started:
                break
            time.sleep(0.05)
        if not server.started:
            self.fail("metrics test server failed to start")
        try:
            port = server.servers[0].sockets[0].getsockname()[1]
            response = requests.get(f"http://127.0.0.1:{port}/metrics", timeout=10)
            self.assertEqual(response.status_code, 200)
            self.assertNotIn("NaN", response.text)
            self.assertIn("gen_throughput", response.text)
        finally:
            server.should_exit = True
            # aclose is a no-op here (the helper belongs to uvicorn's loop);
            # its pipe closes at process exit.
            asyncio.run(renderer.aclose())


if __name__ == "__main__":
    unittest.main()
