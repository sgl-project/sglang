import http.client
import json
import os
import socket
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import openai
import requests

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


register_cuda_ci(est_time=242, stage="extra-b", runner_config="4-gpu-h100")


class TestEPDDisaggregationKimiVL(PDDisaggregationServerBase):
    """Regression test for Kimi-VL two-dimensional image grids in E/PD mode."""

    model = KIMI_VL_MODEL
    pd_args = []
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
            cls.encode_url,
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

    def test_multi_image_chat_completion(self):
        client = openai.Client(
            api_key="sk-123456", base_url=f"{self.lb_url}/v1", timeout=90, max_retries=0
        )
        response = client.chat.completions.create(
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


class _ControllableEncoderProxy:
    """HTTP proxy in front of Encoder so tests can deterministically hold or fail /encode."""

    def __init__(self, target_url: str):
        self.target_url = target_url.rstrip("/")
        self.hold_gate = threading.Event()
        self.hold_gate.set()
        self.entered = threading.Event()
        self.inject_error_status = None
        self.inject_path_prefix = "/scheduler_receive_url"
        self._session = requests.Session()
        self._session.trust_env = False
        proxy = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                self._forward()

            def do_POST(self):
                if self.path.startswith(
                    ("/scheduler_receive_url", "/encode", "/generate")
                ):
                    proxy.entered.set()
                    proxy.hold_gate.wait(timeout=30)
                    if proxy.inject_error_status is not None and self.path.startswith(
                        proxy.inject_path_prefix
                    ):
                        body = b'{"error": "injected encoder failure"}'
                        self.send_response(proxy.inject_error_status)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(body)
                        return
                self._forward()

            def _forward(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length > 0 else None
                headers = {
                    k: v
                    for k, v in self.headers.items()
                    if k.lower() not in ("host", "content-length", "connection")
                }
                resp = proxy._session.request(
                    self.command,
                    f"{proxy.target_url}{self.path}",
                    headers=headers,
                    data=body,
                    timeout=90,
                )
                self.send_response(resp.status_code)
                for k, v in resp.headers.items():
                    if k.lower() not in (
                        "transfer-encoding",
                        "content-encoding",
                        "connection",
                        "content-length",
                    ):
                        self.send_header(k, v)
                self.send_header("Content-Length", str(len(resp.content)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(resp.content)

            def log_message(self, format, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def reset(self):
        self.inject_error_status = None
        self.inject_path_prefix = "/scheduler_receive_url"
        self.entered.clear()
        self.hold_gate.set()

    def close(self):
        self.hold_gate.set()
        self._server.shutdown()
        self._server.server_close()
        self._session.close()


class _ControllableEncoderMixin:
    encoder_proxy: _ControllableEncoderProxy = None

    @classmethod
    def start_encode(cls):
        super().start_encode()
        cls.encoder_proxy = _ControllableEncoderProxy(cls.encode_url)

    @classmethod
    def start_prefill(cls):
        # Wait until start_encode creates encoder_proxy.
        deadline = time.monotonic() + 30
        while cls.encoder_proxy is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert cls.encoder_proxy is not None
        orig_encode_url = cls.encode_url
        cls.encode_url = cls.encoder_proxy.url
        try:
            super().start_prefill()
        finally:
            cls.encode_url = orig_encode_url

    @classmethod
    def tearDownClass(cls):
        try:
            super().tearDownClass()
        finally:
            if cls.encoder_proxy is not None:
                cls.encoder_proxy.close()
                cls.encoder_proxy = None

    def _get_load(self, url: str) -> dict:
        resp = requests.get(url + "/v1/loads?include=core,disagg,queues", timeout=5)
        resp.raise_for_status()
        (load,) = resp.json()["loads"]
        return load

    def _wait_idle_decode(self, timeout: float = 15.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            d_load = self._get_load(self.decode_url)
            if (
                d_load["disaggregation"]["decode_prealloc_queue_reqs"] == 0
                and d_load["queues"]["prealloc_ready"] == 0
                and d_load["num_used_tokens"] == 0
            ):
                return
            time.sleep(0.1)
        self.fail(f"Decode queues/KV did not drain: {self._get_load(self.decode_url)}")

    def _wait_idle_both_sides(self, timeout: float = 15.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            d_load = self._get_load(self.decode_url)
            p_load = self._get_load(self.prefill_url)
            if (
                d_load["disaggregation"]["decode_prealloc_queue_reqs"] == 0
                and d_load["queues"]["prealloc_ready"] == 0
                and d_load["num_used_tokens"] == 0
                and p_load["disaggregation"]["prefill_bootstrap_queue_reqs"] == 0
                and p_load["disaggregation"]["prefill_inflight_queue_reqs"] == 0
                and p_load["num_used_tokens"] == 0
            ):
                return
            time.sleep(0.1)
        self.fail(
            f"Queues/KV did not drain: decode={self._get_load(self.decode_url)}, prefill={self._get_load(self.prefill_url)}"
        )

    def _chat_payload(self, stream: bool = False) -> dict:
        return {
            "model": "default",
            "messages": [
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
                        {"type": "text", "text": "Describe each image separately."},
                    ],
                }
            ],
            "temperature": 0,
            "max_tokens": 64,
            "stream": stream,
        }


class TestEPDPrefillCompleteKimiVL(
    _ControllableEncoderMixin, TestEPDDisaggregationKimiVL
):
    """Run multi-image EPD with deferred decode KV reservation and controllable encoder."""

    pd_args = [
        "--disaggregation-decode-allocation-policy",
        "prefill_complete",
        "--enable-metrics",
    ]

    def setUp(self):
        super().setUp()
        self.encoder_proxy.reset()

    def test_multi_image_chat_completion(self):
        # Hold encoder so Prefill actively waits on embedding while Decode is queued.
        self.encoder_proxy.hold_gate.clear()
        with ThreadPoolExecutor(max_workers=1) as executor:
            try:
                future = executor.submit(super().test_multi_image_chat_completion)
                self.assertTrue(
                    self.encoder_proxy.entered.wait(timeout=30),
                    "Prefill never sent /encode to Encoder",
                )
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline:
                    if future.done():
                        future.result()
                        self.fail("Request finished while encoder was held")
                    d_load = self._get_load(self.decode_url)
                    if d_load["disaggregation"]["decode_prealloc_queue_reqs"] > 0:
                        break
                    time.sleep(0.05)
                else:
                    self.fail("Decode never queued request while waiting on encoder")

                # Continuously sample while encoder is held: Decode KV must stay 0.
                for _ in range(5):
                    d_load = self._get_load(self.decode_url)
                    p_load = self._get_load(self.prefill_url)
                    self.assertGreater(
                        d_load["disaggregation"]["decode_prealloc_queue_reqs"],
                        0,
                        d_load,
                    )
                    self.assertEqual(d_load["queues"]["prealloc_ready"], 0, d_load)
                    self.assertEqual(d_load["num_used_tokens"], 0, d_load)
                    self.assertEqual(p_load["num_used_tokens"], 0, p_load)
                    time.sleep(0.1)
            finally:
                self.encoder_proxy.hold_gate.set()
            future.result(timeout=90)

    def test_encoder_timeout_cleans_both_sides(self):
        # 504 on /scheduler_receive_url maps to 502 (ApiError::PrefillFailed) in router;
        # 400 on /encode is preserved as 400 client error (not masked as 500).
        for path_prefix, injected, expected in (
            ("/scheduler_receive_url", 504, 502),
            ("/encode", 400, 400),
        ):
            self.encoder_proxy.inject_path_prefix = path_prefix
            self.encoder_proxy.inject_error_status = injected
            resp = requests.post(
                f"{self.lb_url}/v1/chat/completions",
                json=self._chat_payload(),
                headers={"Authorization": "Bearer sk-123456"},
                timeout=30,
            )
            self.assertEqual(resp.status_code, expected, resp.text)
            self._wait_idle_both_sides()
        self.encoder_proxy.reset()
        ok = requests.post(
            f"{self.lb_url}/v1/chat/completions",
            json=self._chat_payload(),
            headers={"Authorization": "Bearer sk-123456"},
            timeout=90,
        )
        self.assertEqual(ok.status_code, 200, ok.text)

    def test_mid_wait_cancellation_cleans_decode_immediately_and_prefill_drains(self):
        baseline_prefill_tokens = self._get_load(self.prefill_url)[
            "total_prefill_uncached_tokens"
        ]
        self.encoder_proxy.hold_gate.clear()
        lb_host_port = self.lb_url.removeprefix("http://")
        conn = http.client.HTTPConnection(lb_host_port, timeout=90)
        payload = json.dumps(self._chat_payload(stream=True)).encode("utf-8")
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer sk-123456",
            },
        )
        try:
            self.assertTrue(
                self.encoder_proxy.entered.wait(timeout=30),
                "Prefill never entered encoder wait before cancel",
            )
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                d_load = self._get_load(self.decode_url)
                if d_load["disaggregation"]["decode_prealloc_queue_reqs"] > 0:
                    break
                time.sleep(0.05)
            else:
                self.fail("Decode never queued request while waiting on encoder")

            # Deliberately sever the client TCP socket while both sides are waiting.
            # Router keeps Prefill running on disconnect, while Decode aborts its
            # queued preallocation immediately even with the encoder gate still closed.
            if conn.sock is not None:
                try:
                    conn.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            conn.close()
            self._wait_idle_decode()
            self.encoder_proxy.hold_gate.set()
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                p_load = self._get_load(self.prefill_url)
                if p_load["total_prefill_uncached_tokens"] > baseline_prefill_tokens:
                    break
                time.sleep(0.1)
            else:
                self.fail(
                    "Prefill never progressed past embedding wait after gate opened"
                )
            self._wait_idle_both_sides()
        finally:
            self.encoder_proxy.hold_gate.set()
            conn.close()

        ok = requests.post(
            f"{self.lb_url}/v1/chat/completions",
            json=self._chat_payload(),
            headers={"Authorization": "Bearer sk-123456"},
            timeout=90,
        )
        self.assertEqual(ok.status_code, 200, ok.text)


class TestEPDEarlyControllableKimiVL(
    _ControllableEncoderMixin, TestEPDDisaggregationKimiVL
):
    """Control case: under `early` policy, Decode reserves KV while Encoder is held."""

    pd_args = [
        "--disaggregation-decode-allocation-policy",
        "early",
        "--enable-metrics",
    ]

    def setUp(self):
        super().setUp()
        self.encoder_proxy.reset()

    def test_early_reserves_decode_kv_while_waiting_for_encoder(self):
        self.encoder_proxy.hold_gate.clear()
        with ThreadPoolExecutor(max_workers=1) as executor:
            try:
                future = executor.submit(
                    requests.post,
                    f"{self.lb_url}/v1/chat/completions",
                    json=self._chat_payload(),
                    headers={"Authorization": "Bearer sk-123456"},
                    timeout=90,
                )
                self.assertTrue(
                    self.encoder_proxy.entered.wait(timeout=30),
                    "Prefill never sent /encode to Encoder",
                )
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline:
                    d_load = self._get_load(self.decode_url)
                    if d_load["num_used_tokens"] > 0:
                        self.assertGreater(d_load["num_used_tokens"], 0, d_load)
                        break
                    time.sleep(0.05)
                else:
                    self.fail(
                        f"Expected early policy to reserve decode KV while waiting on encoder: {self._get_load(self.decode_url)}"
                    )
            finally:
                self.encoder_proxy.hold_gate.set()
            resp = future.result(timeout=90)
            self.assertEqual(resp.status_code, 200, resp.text)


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
                    terminate_and_kill_process_tree(process)
                except Exception as e:
                    print(f"Error killing process: {e}")


if __name__ == "__main__":
    unittest.main()
