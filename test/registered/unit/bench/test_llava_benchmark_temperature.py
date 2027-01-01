"""The LLaVA benchmark forwards its CLI sampling temperature."""

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class TestLlavaBenchmarkTemperature(CustomTestCase):
    def test_serial_and_batched_cli_forward_temperature(self):
        script = (
            Path(__file__).resolve().parents[4]
            / "benchmark/llava_bench/bench_sglang.py"
        )
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def respond(self, body):
                content = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

            def do_GET(self):
                if self.path == "/get_model_info":
                    self.respond({"model_path": "fixture"})
                else:
                    self.send_error(404)

            def do_POST(self):
                if self.path != "/generate":
                    self.send_error(404)
                    return
                payload = json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                )
                if "image_data" in payload:
                    requests.append(payload["sampling_params"])
                self.respond({"text": "answer", "meta_info": {}})

            def log_message(self, *_args):
                pass

        with (
            ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server,
            tempfile.TemporaryDirectory() as temp,
        ):
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            root = Path(temp)
            Image.new("RGB", (2, 2)).save(root / "image.png")
            (root / "questions.jsonl").write_text(
                json.dumps(
                    {"question_id": 1, "text": "What is shown?", "image": "image.png"}
                )
                + "\n"
            )
            try:
                for parallel, temperature in ((1, 0.25), (2, 0.75)):
                    with self.subTest(parallel=parallel):
                        requests.clear()
                        cmd = [
                            sys.executable,
                            str(script),
                            "--image-folder",
                            ".",
                            "--parallel",
                            str(parallel),
                            "--port",
                            str(server.server_port),
                            "--temperature",
                            str(temperature),
                            "--max-tokens",
                            "9",
                        ]
                        result = subprocess.run(
                            cmd, cwd=root, capture_output=True, text=True, timeout=30
                        )
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertEqual(len(requests), 1)
                        self.assertEqual(requests[0]["temperature"], temperature)
                        self.assertEqual(requests[0]["max_new_tokens"], 9)
                        self.assertEqual(
                            json.loads((root / "answers.jsonl").read_text())["text"],
                            "answer",
                        )
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
