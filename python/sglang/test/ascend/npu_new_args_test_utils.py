"""Shared helpers for the Ascend NPU tests of the new server args.

Only launch settings and small request/assertion utilities live here; the
behaviour under test stays in the individual test files.
"""

import base64
import io
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import requests
from PIL import Image

from sglang.srt.utils import kill_process_tree
from sglang.test.ascend.test_ascend_utils import (
    QWEN2_5_VL_3B_INSTRUCT_WEIGHTS_PATH,
    QWEN3_0_6B_WEIGHTS_PATH,
)
from sglang.test.ascend.test_npu_rl_utils import _is_ascend_950
from sglang.test.server_fixtures.disaggregation_fixture import assert_process_healthy

# Common Ascend PD launch arguments. `--disaggregation-decode-allocation-policy
# early` is passed explicitly because it is the only policy Ascend supports.
NPU_PD_ARGS = [
    "--device",
    "npu",
    "--attention-backend",
    "ascend",
    "--sampling-backend",
    "pytorch",
    "--mem-fraction-static",
    "0.2",
    "--context-length",
    "2048",
    "--max-total-tokens",
    "4096",
    "--max-running-requests",
    "8",
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
    "--disaggregation-decode-allocation-policy",
    "early",
]

# Common single-NPU VLM launch arguments.
NPU_VLM_ARGS = (
    "--attention-backend ascend --dtype bfloat16 --context-length 4096 "
    "--max-running-requests 4 --mem-fraction-static 0.7 "
    "--disable-decode-cuda-graph --disable-prefill-cuda-graph"
).split()

def _resolve_model(model_path, repo_id, required_files):
    """Return a usable model directory, downloading the checkpoint when needed.

    CI images pre-provision the checkpoints under `MODEL_WEIGHTS_DIR`. Hosts
    that do not have them (e.g. the A5 runners) get the model downloaded into
    the modelscope cache instead, so the server never falls back to the broken
    "local path as repo id" download inside `handle_modelscope_paths`.
    """
    if all(os.path.isfile(os.path.join(model_path, f)) for f in required_files):
        return model_path
    from modelscope import snapshot_download

    return snapshot_download(repo_id)


QWEN3_0_6B = _resolve_model(
    QWEN3_0_6B_WEIGHTS_PATH,
    "Qwen/Qwen3-0.6B",
    ("config.json", "model.safetensors", "tokenizer.json"),
)
QWEN2_5_VL_3B = _resolve_model(
    QWEN2_5_VL_3B_INSTRUCT_WEIGHTS_PATH,
    "Qwen/Qwen2.5-VL-3B-Instruct",
    ("config.json", "tokenizer.json"),
)

# The Ascend 950 (A5) series only provides FIA attention ops; the AscendC
# `flash_attention_qlens`/`paged_attention` ops used otherwise support arch22 (A3)
# only. Keep the default attention path on A3 so nightly still covers it.
NPU_SERVER_ENV = {"ASCEND_USE_FIA": "1"} if _is_ascend_950() else {}


class NpuPDServerMixin:
    """Ascend launch settings for PDDisaggregationServerBase subclasses."""

    use_rdma = False
    model = QWEN3_0_6B
    prefill_env_extra: dict = {}
    decode_env_extra: dict = {}
    request_timeout = 180

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.transfer_backend = ["--disaggregation-transfer-backend", "ascend"]
        cls.rdma_devices = []
        transfer_env = {
            **NPU_SERVER_ENV,
            "ASCEND_MF_STORE_URL": (
                f"tcp://{cls.base_host}:{int(cls.bootstrap_port) + 1}"
            ),
            "ASCEND_MF_TRANSFER_PROTOCOL": "sdma",
        }
        cls.extra_prefill_env = {**transfer_env, **cls.prefill_env_extra}
        cls.extra_decode_env = {**transfer_env, **cls.decode_env_extra}
        cls.launch_all()

    def get_server_info(self, url):
        response = requests.get(url + "/get_server_info", timeout=60)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def generate(self, text, max_new_tokens=16, url=None):
        return requests.post(
            (url or self.lb_url) + "/generate",
            json={
                "text": text,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": max_new_tokens,
                    "ignore_eos": True,
                },
            },
            timeout=self.request_timeout,
        )

    def assert_engines_healthy(self):
        assert_process_healthy(self, "prefill", self.process_prefill, self.prefill_url)
        assert_process_healthy(self, "decode", self.process_decode, self.decode_url)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def launch_server_expecting_failure(args, env=None, wait=600):
    """Start `sglang.launch_server` and return `(returncode, output)`.

    `returncode` is None when the server was still running after `wait` seconds,
    which means the argument combination under test was not rejected.
    """
    process = subprocess.Popen(
        [sys.executable, "-m", "sglang.launch_server", *args],
        env={**os.environ, **NPU_SERVER_ENV, **(env or {})},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        output, _ = process.communicate(timeout=wait)
        return process.returncode, output
    except subprocess.TimeoutExpired:
        kill_process_tree(process.pid)
        output, _ = process.communicate()
        return None, output


def png_bytes(color=(255, 0, 0), size=(64, 64)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def png_data_url(color=(0, 0, 255), size=(448, 448)):
    return "data:image/png;base64," + base64.b64encode(png_bytes(color, size)).decode()


class _MediaHandler(BaseHTTPRequestHandler):
    png = png_bytes()

    def do_GET(self):
        if self.path.startswith("/fast.png"):
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(self.png)))
            self.end_headers()
            self.wfile.write(self.png)
        elif self.path.startswith("/slow.png"):
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(self.png)))
            self.end_headers()
            for index in range(len(self.png)):
                self.wfile.write(self.png[index : index + 1])
                self.wfile.flush()
                time.sleep(0.2)
        else:
            self.send_error(404)

    def log_message(self, *args):
        pass


class LocalMediaServer:
    """Loopback HTTP server serving `/fast.png` and a slow `/slow.png`."""

    def __init__(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MediaHandler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self):
        self.thread.start()
        return f"http://127.0.0.1:{self.httpd.server_port}"

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def chat_with_image(
    base_url,
    model,
    image_url,
    text="Name the main color of the image.",
    max_tokens=8,
    timeout=180,
):
    return requests.post(
        base_url + "/v1/chat/completions",
        json={
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url}},
                        {"type": "text", "text": text},
                    ],
                }
            ],
            "temperature": 0,
            "max_tokens": max_tokens,
        },
        timeout=timeout,
    )
