import http.client
import json
import os
import socket
import threading
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import openai
import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.mmmu_vlm_kit import MMMUMixin
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
)
from sglang.test.test_utils import (
    DEFAULT_SMALL_VLM_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    popen_launch_server,
    terminate_and_kill_process_tree,
)
from sglang.test.vlm_utils import (
    IMAGE_MAN_IRONING_URL,
    IMAGE_SGL_LOGO_URL,
)

# Omni model for local testing; override via env var EPD_OMNI_MODEL
KIMI_VL_MODEL = "moonshotai/Kimi-VL-A3B-Instruct"


register_cuda_ci(est_time=208, stage="extra-b", runner_config="4-gpu-h100")


class _EncoderProxy(ThreadingHTTPServer):
    def __init__(self, encoder_url):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.failure = None

        class Handler(BaseHTTPRequestHandler):
            def do_POST(handler):
                body = handler.rfile.read(int(handler.headers.get("Content-Length", 0)))
                if handler.path in ("/encode", "/scheduler_receive_url"):
                    if handler.path == (self.failure[0] if self.failure else "/encode"):
                        self.entered.set()
                    if not self.release.wait(timeout=60):
                        handler.send_error(504)
                        return
                    if self.failure is not None:
                        path, status = self.failure
                        # Keep both halves of a failed handoff off the real encoder.
                        handler.send_response(status if handler.path == path else 200)
                        handler.send_header("Content-Type", "application/json")
                        handler.end_headers()
                        handler.wfile.write(b'{"message":"injected encoder failure"}')
                        return

                with requests.Session() as session:
                    session.trust_env = False
                    response = session.request(
                        handler.command,
                        encoder_url + handler.path,
                        data=body,
                        headers={"Content-Type": "application/json"},
                        timeout=90,
                    )
                handler.send_response(response.status_code)
                if "Content-Type" in response.headers:
                    handler.send_header(
                        "Content-Type", response.headers["Content-Type"]
                    )
                handler.end_headers()
                handler.wfile.write(response.content)

            do_GET = do_POST

        super().__init__(("127.0.0.1", 0), Handler)


class TestEPDDisaggregationKimiVL(PDDisaggregationServerBase):
    """Regression test for Kimi-VL two-dimensional image grids in E/PD mode."""

    model = KIMI_VL_MODEL
    policy = "early"
    model_args = [
        "--context-length=8192",
        "--dtype=bfloat16",
        "--mem-fraction-static=0.40",
    ]

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.process_encode = None
        cls.encode_port = f"{int(cls.lb_port) + 307}"
        cls.encode_url = f"http://{cls.base_host}:{cls.encode_port}"

        cls.start_encode()
        cls.proxy = _EncoderProxy(cls.encode_url)
        cls.addClassCleanup(cls.proxy.server_close)
        threading.Thread(target=cls.proxy.serve_forever, daemon=True).start()
        cls.addClassCleanup(cls.proxy.shutdown)
        cls.pd_args = [
            "--disaggregation-decode-allocation-policy",
            cls.policy,
            "--enable-metrics",
        ]
        prefill_thread = threading.Thread(target=cls.start_prefill)
        decode_thread = threading.Thread(target=cls.start_decode)
        prefill_thread.start()
        decode_thread.start()
        prefill_thread.join()
        decode_thread.join()

        cls.wait_server_ready(cls.encode_url + "/health", process=cls.process_encode)
        cls.wait_server_ready(cls.prefill_url + "/health", process=cls.process_prefill)
        cls.wait_server_ready(cls.decode_url + "/health", process=cls.process_decode)
        cls.launch_lb()

    @classmethod
    def start_encode(cls):
        encode_args = [
            "--trust-remote-code",
            "--encoder-only",
            "--encoder-transfer-backend",
            "zmq_to_scheduler",
            "--tp",
            "1",
            "--base-gpu-id",
            "0",
            "--port",
            cls.encode_port,
            *cls.model_args,
        ]
        cls.process_encode = popen_launch_server(
            cls.model,
            base_url=cls.encode_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=encode_args,
        )

    @classmethod
    def start_prefill(cls):
        prefill_args = [
            "--trust-remote-code",
            "--language-only",
            "--encoder-urls",
            f"http://127.0.0.1:{cls.proxy.server_port}",
            "--encoder-transfer-backend",
            "zmq_to_scheduler",
            "--disaggregation-mode",
            "prefill",
            *cls.pd_args,
            "--disaggregation-bootstrap-port",
            cls.bootstrap_port,
            "--tp",
            "1",
            "--base-gpu-id",
            "1",
            "--port",
            cls.prefill_port,
            *cls.model_args,
        ]
        prefill_args += cls.transfer_backend + cls.rdma_devices_for(range(1, 2))
        cls.process_prefill = popen_launch_server(
            cls.model,
            base_url=cls.prefill_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=prefill_args,
        )

    @classmethod
    def start_decode(cls):
        decode_args = [
            "--trust-remote-code",
            "--disaggregation-mode",
            "decode",
            *cls.pd_args,
            "--disaggregation-bootstrap-port",
            cls.bootstrap_port,
            "--tp",
            "1",
            "--base-gpu-id",
            "2",
            "--port",
            cls.decode_port,
            *cls.model_args,
        ]
        decode_args += cls.transfer_backend + cls.rdma_devices_for(range(2, 3))
        cls.process_decode = popen_launch_server(
            cls.model,
            base_url=cls.decode_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=decode_args,
        )

    @classmethod
    def tearDownClass(cls):
        try:
            super().tearDownClass()
        finally:
            if cls.process_encode:
                try:
                    terminate_and_kill_process_tree(cls.process_encode)
                except Exception as e:
                    print(f"Error killing encode process: {e}")

    def _chat_payload(self):
        return dict(
            model="default",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": IMAGE_MAN_IRONING_URL},
                            "modalities": "multi-images",
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": IMAGE_SGL_LOGO_URL},
                            "modalities": "multi-images",
                        },
                        {
                            "type": "text",
                            "text": "Describe each image separately.",
                        },
                    ],
                },
            ],
            temperature=0,
            max_tokens=128,
        )

    def _load(self, url):
        response = requests.get(url + "/v1/loads?include=core,disagg,queues", timeout=5)
        response.raise_for_status()
        (load,) = response.json()["loads"]
        return load

    def _wait_load(self, url, condition):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            load = self._load(url)
            if condition(load):
                return
            time.sleep(0.1)
        self.fail(f"Unexpected load at {url}: {load}")

    def _hold_encoder(self):
        self.proxy.entered.clear()
        self.proxy.release.clear()

    def _check_decode_wait(self):
        self.assertTrue(self.proxy.entered.wait(timeout=30))
        self._wait_load(
            self.decode_url,
            lambda load: load["disaggregation"]["decode_prealloc_queue_reqs"] > 0,
        )
        for _ in range(5):
            load = self._load(self.decode_url)
            self.assertGreater(
                load["disaggregation"]["decode_prealloc_queue_reqs"], 0, load
            )
            self.assertEqual(load["queues"]["prealloc_ready"], 0, load)
            self.assertEqual(load["num_used_tokens"], 0, load)
            time.sleep(0.1)

    def test_multi_image_chat_completion(self):
        with (
            openai.Client(
                api_key="sk-123456",
                base_url=f"{self.lb_url}/v1",
                timeout=90,
                max_retries=0,
            ) as client,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            self._hold_encoder()
            try:
                future = pool.submit(
                    client.chat.completions.create, **self._chat_payload()
                )
                if self.policy == "early":
                    self.assertTrue(self.proxy.entered.wait(timeout=30))
                    self._wait_load(
                        self.decode_url, lambda load: load["num_used_tokens"] > 0
                    )
                else:
                    self._check_decode_wait()
            finally:
                self.proxy.release.set()
            response = future.result(timeout=90)

        self.assertEqual(response.choices[0].message.role, "assistant")
        text = response.choices[0].message.content
        self.assertIsInstance(text, str)
        self.assertGreater(len(text), 0)

        text_lower = text.lower()
        self.assertTrue(
            any(
                word in text_lower
                for word in ("man", "person", "car", "vehicle", "suv", "iron")
            ),
            f"First image was not described correctly: {text}",
        )
        self.assertTrue(
            any(
                word in text_lower
                for word in ("logo", "sglang", "graphic", "stylized", "letter")
            ),
            f"Second image was not described correctly: {text}",
        )

        for name, process in (
            ("encoder", self.process_encode),
            ("prefill", self.process_prefill),
            ("decode", self.process_decode),
            ("router", self.process_lb),
        ):
            self.assertIsNone(
                process.poll(),
                f"{name} process exited with code {process.returncode}",
            )


class TestEPDPrefillCompleteKimiVL(TestEPDDisaggregationKimiVL):
    policy = "prefill_complete"

    def _wait_idle_decode(self):
        self._wait_load(
            self.decode_url,
            lambda load: (
                load["disaggregation"]["decode_prealloc_queue_reqs"] == 0
                and load["queues"]["prealloc_ready"] == 0
                and load["num_used_tokens"] == 0
            ),
        )

    def _wait_idle_prefill(self):
        self._wait_load(
            self.prefill_url,
            lambda load: (
                load["disaggregation"]["prefill_bootstrap_queue_reqs"] == 0
                and load["disaggregation"]["prefill_inflight_queue_reqs"] == 0
                and load["num_used_tokens"] == 0
            ),
        )

    def test_encoder_failure_reaches_decode(self):
        # Pair the workers directly so a router cancellation cannot mask a lost failure.
        for path, injected, expected in (
            ("/scheduler_receive_url", 504, 502),
            ("/encode", 400, 400),
        ):
            with self.subTest(path=path), ThreadPoolExecutor(max_workers=2) as pool:
                payload = dict(
                    self._chat_payload(),
                    model=self.model,
                    bootstrap_host=self.base_host,
                    bootstrap_port=int(self.bootstrap_port),
                    bootstrap_room=uuid.uuid4().int & ((1 << 63) - 1),
                )
                self.proxy.entered.clear()
                self.proxy.failure = (path, injected)
                try:
                    futures = [
                        pool.submit(
                            requests.post,
                            url + "/v1/chat/completions",
                            json=payload,
                            timeout=30,
                        )
                        for url in (self.prefill_url, self.decode_url)
                    ]
                    for future in futures:
                        response = future.result()
                        self.assertEqual(response.status_code, expected, response.text)
                    self.assertTrue(self.proxy.entered.is_set(), path)
                finally:
                    self.proxy.failure = None
                self._wait_idle_decode()
                self._wait_idle_prefill()

    def test_mid_wait_cancellation(self):
        conn = http.client.HTTPConnection(
            self.lb_url.removeprefix("http://"), timeout=90
        )
        self._hold_encoder()
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps(dict(self._chat_payload(), stream=True)),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer sk-123456",
                },
            )
            self._check_decode_wait()
            conn.sock.shutdown(socket.SHUT_RDWR)
            conn.close()
            self._wait_idle_decode()
        finally:
            self.proxy.release.set()
            conn.close()
        self._wait_idle_prefill()
        response = requests.post(
            self.lb_url + "/v1/chat/completions", json=self._chat_payload(), timeout=90
        )
        self.assertEqual(response.status_code, 200, response.text)


class TestEPDDisaggregationMultiEncoders(MMMUMixin, PDDisaggregationServerBase):
    """
    Test EPD disaggregation with multiple encode servers for load balancing.
    Both encode servers run on GPU 0 (different ports) for testing load distribution.
    """

    # Qwen2.5-VL-3B-Instruct scores ~0.40 on the 50-sample MMMU subset.
    accuracy = 0.40
    mmmu_args = ["--limit", "50"]

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.model = DEFAULT_SMALL_VLM_MODEL_NAME_FOR_TEST
        cls.base_url = cls.lb_url  # MMMUMixin reads this for OPENAI_API_BASE
        cls.encode_port1 = f"{int(cls.lb_port) + 300}"
        cls.encode_port2 = f"{int(cls.lb_port) + 301}"
        cls.encode_url1 = f"http://{cls.base_host}:{cls.encode_port1}"
        cls.encode_url2 = f"http://{cls.base_host}:{cls.encode_port2}"

        print(
            f"Setting up EPD (multiple encoders): encode1={cls.encode_port1}, "
            f"encode2={cls.encode_port2}, prefill={cls.prefill_port}, decode={cls.decode_port}"
        )

        # Start two encode servers on GPU 0/1
        encode1_thread = threading.Thread(
            target=cls.start_encode_server, args=(cls.encode_port1, 0)
        )
        encode2_thread = threading.Thread(
            target=cls.start_encode_server, args=(cls.encode_port2, 1)
        )
        encode1_thread.start()
        encode2_thread.start()
        encode1_thread.join()
        encode2_thread.join()

        prefill_thread = threading.Thread(target=cls.start_prefill)
        decode_thread = threading.Thread(target=cls.start_decode)
        prefill_thread.start()
        decode_thread.start()
        prefill_thread.join()
        decode_thread.join()

        cls.wait_server_ready(cls.encode_url1 + "/health", process=cls.process_encode1)
        cls.wait_server_ready(cls.encode_url2 + "/health", process=cls.process_encode2)
        cls.wait_server_ready(cls.prefill_url + "/health", process=cls.process_prefill)
        cls.wait_server_ready(cls.decode_url + "/health", process=cls.process_decode)

        cls.launch_lb()

        # Set OpenAI API key and base URL environment variables. Needed for lmms-eval to work.
        cls.api_key = "sk-123456"
        os.environ["OPENAI_API_KEY"] = cls.api_key
        os.environ["OPENAI_API_BASE"] = f"{cls.lb_url}/v1"

    @classmethod
    def start_encode_server(cls, port, gpu_id):
        """Start an encode server on specific port and GPU"""
        encode_args = [
            "--trust-remote-code",
            "--encoder-only",
            "--encoder-transfer-backend",
            "zmq_to_scheduler",
            "--tp",
            "1",
            "--port",
            port,
            "--enable-prefix-mm-cache",
        ]
        # Only set base-gpu-id if not using GPU 0
        if gpu_id != 0:
            encode_args.extend(["--base-gpu-id", str(gpu_id)])

        process = popen_launch_server(
            cls.model,
            base_url=f"http://{cls.base_host}:{port}",
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=encode_args,
        )
        if port == cls.encode_port1:
            cls.process_encode1 = process
        else:
            cls.process_encode2 = process

    @classmethod
    def start_prefill(cls):
        """Start prefill server with multiple encode URLs"""
        prefill_args = [
            "--trust-remote-code",
            "--language-only",
            "--encoder-urls",
            cls.encode_url1,
            cls.encode_url2,
            "--encoder-transfer-backend",
            "zmq_to_scheduler",
            "--disaggregation-mode",
            "prefill",
            "--disaggregation-bootstrap-port",
            cls.bootstrap_port,
            "--tp",
            "1",
            "--base-gpu-id",
            "2",
            "--port",
            cls.prefill_port,
        ]
        prefill_args += cls.transfer_backend + cls.rdma_devices_for(range(2, 3))
        cls.process_prefill = popen_launch_server(
            cls.model,
            base_url=cls.prefill_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=prefill_args,
        )

    @classmethod
    def start_decode(cls):
        """Start decode server"""
        decode_args = [
            "--trust-remote-code",
            "--disaggregation-mode",
            "decode",
            "--disaggregation-bootstrap-port",
            cls.bootstrap_port,
            "--tp",
            "1",
            "--base-gpu-id",
            "3",
            "--port",
            cls.decode_port,
        ]
        decode_args += cls.transfer_backend + cls.rdma_devices_for(range(3, 4))
        cls.process_decode = popen_launch_server(
            cls.model,
            base_url=cls.decode_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=decode_args,
        )

    @classmethod
    def tearDownClass(cls):
        """Clean up all processes"""
        for process in [
            cls.process_lb,
            cls.process_decode,
            cls.process_prefill,
            cls.process_encode1,
            cls.process_encode2,
        ]:
            if process:
                try:
                    kill_process_tree(process.pid)
                except Exception as e:
                    print(f"Error killing process: {e}")


if __name__ == "__main__":
    unittest.main()
