"""The OCR benchmark distinguishes document text from request failures."""

import asyncio
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestOCRSampleStatus(CustomTestCase):
    def test_scores_error_prefixed_ocr_text_and_excludes_http_failure(self):
        script = Path(__file__).resolve().parents[4] / "benchmark/ocr/bench_sglang.py"
        benchmark = runpy.run_path(str(script))
        process_sample = benchmark["process_sample"]

        async def run_samples(sample):
            async def success(_request):
                return web.json_response(
                    {"choices": [{"message": {"content": "ERROR: pump offline"}}]}
                )

            async def unavailable(_request):
                return web.json_response({"error": "unavailable"}, status=503)

            app = web.Application()
            app.router.add_post("/success", success)
            app.router.add_post("/unavailable", unavailable)
            async with TestServer(app) as server:
                args = benchmark["BenchArgs"](save_raw_outputs=True)
                async with aiohttp.ClientSession() as session:
                    return [
                        await process_sample(
                            asyncio.Semaphore(1),
                            session,
                            str(server.make_url(path)),
                            args,
                            "ocr",
                            sample,
                        )
                        for path in ("/success", "/unavailable")
                    ]

        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "page.pdf"
            pdf.write_bytes(b"placeholder; only PDF rendering is replaced")
            sample = {
                "pdf_rel": pdf.name,
                "pdf_path": str(pdf),
                "page": 1,
                "tests": [{"type": "present", "text": "ERROR: pump offline"}],
            }
            with patch.dict(
                process_sample.__globals__, pdf_page_to_base64_png=lambda *a, **kw: ""
            ):
                success, failure = asyncio.run(run_samples(sample))

        self.assertIn("HTTP 503", failure["error"])
        self.assertEqual(failure["total"], 0)
        self.assertEqual(success.get("ocr_output"), "ERROR: pump offline", success)
        self.assertEqual((success["passed"], success["total"]), (1, 1))
        totals = benchmark["aggregate_results"]("test", [success, failure])
        self.assertEqual((totals["total_tests"], totals["error_samples"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
