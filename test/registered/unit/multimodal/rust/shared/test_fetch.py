"""Model-independent parity tests for Rust multimodal source loading.

Covers ``fetch_bytes`` in ``rust/sglang-mm/src/common/fetch.rs`` (via the
``_core.common.fetch_bytes`` binding), against the Python reference
``sglang.srt.multimodal.media_io.get_image_bytes``.
"""

import base64
import http.server
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from sglang.srt.multimodal.media_io import (
    configure_media_url_security,
    get_image_bytes,
    media_url_security_config,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _mm_rust_utils import load_core  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

CORE = load_core()
FETCH = CORE and CORE.common.fetch_bytes


@unittest.skipUnless(FETCH, "sglang-mm fetch binding not built")
class TestRustMediaSourceLoading(CustomTestCase):
    DATA = b"rust-mm-source"

    def test_inline_sources(self):
        encoded = base64.b64encode(self.DATA).decode()
        for source in (encoded, f"data:application/octet-stream;base64,{encoded}"):
            with self.subTest(source=source[:8]):
                self.assertEqual(bytes(FETCH(source)), get_image_bytes(source))

    def test_file_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "local image.png"
            path.write_bytes(self.DATA)
            for source in (str(path), path.as_uri()):
                with self.subTest(source=source[:7]):
                    self.assertEqual(bytes(FETCH(source)), get_image_bytes(source))

    def test_allowed_domains_disable_local_sources(self):
        self.addCleanup(configure_media_url_security, *media_url_security_config())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "local image.png"
            path.write_bytes(self.DATA)
            configure_media_url_security(allowed_media_domains=["example.com"])
            for loader in (FETCH, get_image_bytes):
                for source in (str(path), path.as_uri()):
                    with self.subTest(loader=loader, source=source[:7]):
                        with self.assertRaisesRegex(
                            ValueError,
                            "Local media access is disabled when allowed_media_domains is configured",
                        ):
                            loader(source)

    def test_http_source(self):
        data = self.DATA

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(configure_media_url_security, *media_url_security_config())
        try:
            configure_media_url_security([server.server_address[0]])
            url = f"http://127.0.0.1:{server.server_port}/image"
            self.assertEqual(bytes(FETCH(url)), get_image_bytes(url))
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_local_switch_and_size_are_identical(self):
        self.addCleanup(configure_media_url_security, *media_url_security_config())
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "ordinary image.png"
            path.write_bytes(b"x" * (1 << 20))
            for loader in (FETCH, get_image_bytes):
                configure_media_url_security(allow_local_files=False)
                with self.assertRaises(ValueError):
                    loader(path.as_uri())
                configure_media_url_security(max_file_size_mb=1)
                self.assertEqual(len(loader(path.as_uri())), 1 << 20)
            with path.open("ab") as output:
                output.write(b"x")
            for loader in (FETCH, get_image_bytes):
                with self.assertRaises(ValueError):
                    loader(path.as_uri())

    def test_invalid_sources_fail(self):
        for source in ("not base64!", "/definitely/missing/image.png"):
            with self.subTest(source=source):
                with self.assertRaises(ValueError):
                    FETCH(source)


if __name__ == "__main__":
    unittest.main()
