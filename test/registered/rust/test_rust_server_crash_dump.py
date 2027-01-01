"""The Rust server's request records, crash dump and request dumps through the
real pyo3 boundary: a real `Server` built from `ServerArgs(request_log=...,
crash_dump=True)`, requests completed through the real ingress and egress calls,
no model."""

import base64
import dataclasses
import glob
import importlib
import json
import os
import pickle
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import numpy as np
import requests

from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.observability.request_dump import generate_body, load_request_dump
from sglang.srt.rust_server import config as rust_config
from sglang.srt.rust_server import server as server_module
from sglang.srt.rust_server.config import request_log_settings
from sglang.srt.rust_server.server import RustServer
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase, is_rust_server_built

# Where the Rust server extension is built; the test needs no GPU.
register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _server_args(ext, port: int, is_multimodal: bool = False, **overrides):
    kwargs = dict(
        model_path="rust-server-test",
        served_model_name="rust-server-test",
        tokenizer_path="",
        public_tokenizer_path="",
        revision=None,
        load_format=None,
        weight_version=None,
        hicache_storage_backend=None,
        hicache_storage_backend_extra_config=None,
        hicache_storage_prefetch_policy=None,
        hicache_write_policy=None,
        host="127.0.0.1",
        port=port,
        http2=None,
        tls=None,
        plaintext_listener_routes=ext.PlaintextListenerRoutes.All,
        grpc_port=None,
        native_shutdown_enabled=False,
        ownership_fencing=False,
        grpc_response_timeout_secs=300,
        api_key=None,
        admin_api_key=None,
        log_level="warning",
        log_level_http=None,
        chat_template=None,
        default_chat_template_kwargs="{}",
        tool_call_parser=None,
        reasoning_parser=None,
        stream_response_default_include_usage=False,
        enable_cache_report=False,
        tokenizer_worker_num=1,
        detokenizer_worker_num=1,
        tokenizer_backend="huggingface",
        skip_tokenizer_init=True,
        skip_server_warmup=True,
        vlm_warmup_image_base64=None,
        vlm_warmup_prompt=None,
        gc_threshold=None,
        custom_warmups_pending=False,
        default_priority_value=None,
        enable_request_header_overrides=False,
        enable_request_decompression=False,
        mm_family_admission_high_water=0.0,
        mm_queue_capacity=0,
        mm_queue_full_shed=False,
        health_generate_headers={},
        incremental_streaming_output=False,
        disaggregation_mode=ext.DisaggregationMode.Null,
        model_config=ext.ModelConfig(
            context_len=100000,
            vocab_size=1000,
            is_multimodal=is_multimodal,
            default_sampling_params=ext.DefaultSamplingParams(),
            model_type=None,
            architectures=None,
        ),
        preferred_sampling_params=None,
        default_max_new_tokens=128,
        lora_ids={},
        enable_strict_thinking=False,
        limit_mm_data_per_request=[],
        allowed_media_domains=[],
        allow_private_media_hosts=False,
        allow_local_media_files=True,
        media_max_file_bytes=64 << 20,
        media_url_timeout=None,
        allow_auto_truncate=False,
        external_encoder_handoff=False,
        enable_return_hidden_states=False,
        return_hidden_states_mode=None,
        num_reserved_tokens=0,
        tokenizer_model_max_length=-1,
        version="test",
        max_total_num_tokens=100000,
        max_req_len=100000,
        max_req_input_len=99994,
        deployment_info="{}",
        launch_server_info="{}",
        launch_model_info="{}",
        load_snapshot_path=None,
        load_snapshot_dp_size=0,
        load_snapshot_dp_rank=0,
        accelerator=None,
        num_accelerators=0,
        metrics=None,
        request_log=ext.RequestLogConfig(**request_log_settings(1, GenerateReqInput)),
        runtime_logging=None,
        crash_dump=True,
        server_added_custom_params=[],
    )
    kwargs.update(overrides)
    return ext.ServerArgs(**kwargs)


@unittest.skipUnless(is_rust_server_built(), "embedded rust server extension not built")
class TestRustServerCrashDumpBoundary(CustomTestCase):
    def test_a_completed_request_reaches_the_dump(self):
        ext = importlib.import_module("sglang.srt.rust_extensions._server")
        port = _free_port()
        server = ext.Server(_server_args(ext, port))
        try:
            # With the warmup skipped, the first scheduler message is the
            # post-startup FreezeGCReq; take it so the test sees its request.
            self.assertTrue(server.wait_request(timeout_ms=15000))
            (freeze_gc,) = server.recv_requests(1)
            self.assertEqual(msgspec.msgpack.decode(freeze_gc.header)[0], "FreezeGCReq")
            bridge = RustServer(server, http_port=port)
            bridge.server_args = SimpleNamespace(
                watermark_config=None, resolved_dict=dict
            )
            self.assertEqual(
                json.loads(server.crash_dump_snapshot()),
                {"bodies": {}, "finished": [], "unfinished": []},
            )
            payload = {
                "rid": "boundary",
                "input_ids": [1, 2, 3],
                "sampling_params": {"max_new_tokens": 1},
            }
            with requests.Session() as http, ThreadPoolExecutor(1) as client:
                http.trust_env = False
                response = client.submit(
                    http.post,
                    f"http://127.0.0.1:{port}/generate",
                    json=payload,
                    headers={"x-sgl-routing-key": "k"},
                    timeout=20,
                )
                self.assertTrue(server.wait_request(timeout_ms=15000))
                (ingress,) = server.recv_requests(1)
                admitted = bridge._admit(ingress.header, dict(ingress.buffers))
                in_flight = json.loads(server.crash_dump_snapshot())
                self.assertEqual(
                    [r["rid"] for r in in_flight["unfinished"]], ["boundary"]
                )
                header = msgspec.msgpack.encode(
                    [
                        [admitted.rid],
                        [{"type": "length", "length": 1}],
                        [len(admitted.input_ids)],
                        [1],
                        [0],
                        [0],
                    ]
                )
                self.assertTrue(
                    server.push_decode_result_batch(
                        header, [np.array([2], dtype="<i8").tobytes()]
                    )
                )
                self.assertEqual(response.result(timeout=5).status_code, 200)

            snapshot = json.loads(server.crash_dump_snapshot())
            (finished,) = snapshot["finished"]
            self.assertEqual(finished["rid"], "boundary")
            self.assertEqual(snapshot["bodies"][str(finished["body"])], payload)
            self.assertEqual(finished["out"]["output_ids"], [2])

            with (
                tempfile.TemporaryDirectory() as folder,
                patch.object(
                    server_module,
                    "get_observability",
                    return_value=SimpleNamespace(crash_dump_folder=folder),
                ),
            ):
                bridge.dump_requests_before_crash()
                (path,) = glob.glob(os.path.join(folder, "*", "crash_dump_*.pkl"))
                with open(path, "rb") as f:
                    ((obj, out, _, _),) = pickle.load(f)["requests"]
            self.assertIsInstance(obj, GenerateReqInput)
            self.assertEqual(obj.rid, "boundary")
            self.assertEqual(obj.input_ids, (1, 2, 3))
            self.assertEqual(out["meta_info"]["id"], "boundary")
        finally:
            server.shutdown()


@unittest.skipUnless(is_rust_server_built(), "embedded rust server extension not built")
class TestRustServerRequestDumpBoundary(CustomTestCase):
    """``configure_logging.py`` against a real `Server`: the request dumps it
    turns on, read back and replayed as the replay script does."""

    def setUp(self):
        ext = importlib.import_module("sglang.srt.rust_extensions._server")
        self.url = f"http://127.0.0.1:{(port := _free_port())}"
        observability = SimpleNamespace(
            log_requests=False,
            log_requests_level=2,
            log_requests_format="text",
            log_requests_target=None,
        )
        with patch.object(rust_config, "get_observability", return_value=observability):
            logging_args = rust_config._request_logging(ext, GenerateReqInput, 0)
        self.server = ext.Server(
            _server_args(
                ext, port, is_multimodal=True, admin_api_key="admin", **logging_args
            )
        )
        self.addCleanup(self.server.shutdown)
        self.assertTrue(self.server.wait_request(timeout_ms=15000))
        self.server.recv_requests(1)  # the post-startup FreezeGCReq
        self.processed = []
        self.server.start_python_mm_workers(self._process_media, 1)
        self.bridge = RustServer(self.server, http_port=port)
        self.bridge.server_args = SimpleNamespace(
            watermark_config=None, resolved_dict=lambda: {"model_path": "m"}
        )
        self.dump_thread = self.bridge._write_request_dumps()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def _process_media(self, input_ids, images, videos, audios):
        self.processed.append((images, videos, audios))
        return input_ids, b"payload"

    def _configure(self, *flags):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "sglang.srt.managers.configure_logging",
                "--url",
                self.url,
                "--admin-api-key",
                "admin",
                *flags,
            ],
            check=True,
        )

    def _generate(self, body):
        """Send ``body``, finish each of its requests with one token and return
        the response."""
        num_requests = len(body["rid"]) if isinstance(body["rid"], list) else 1
        with requests.Session() as http, ThreadPoolExecutor(1) as client:
            http.trust_env = False
            response = client.submit(
                http.post, f"{self.url}/generate", json=body, timeout=20
            )
            while num_requests:
                self.assertTrue(
                    self.server.wait_request(timeout_ms=15000),
                    response.done() and response.result().text,
                )
                for ingress in self.server.recv_requests(num_requests):
                    num_requests -= 1
                    rid = msgspec.msgpack.decode(ingress.header)[1]
                    header = msgspec.msgpack.encode(
                        [[rid], [{"type": "length", "length": 1}], [3], [1], [0], [0]]
                    )
                    self.server.push_decode_result_batch(
                        header, [np.array([2], dtype="<i8").tobytes()]
                    )
            self.assertEqual(response.result(timeout=5).status_code, 200)
            return response.result().json()

    def _dumped(self, num_files):
        deadline = time.monotonic() + 15
        while len(paths := sorted(self.folder.glob("dumps/*"))) < num_files or any(
            path.suffix == ".tmp" for path in paths
        ):
            self.assertLess(time.monotonic(), deadline, paths)
            time.sleep(0.01)
        self.assertEqual(len(paths), num_files)
        return paths

    def test_dumps_replay_with_their_media(self):
        image, video = self.folder / "image.png", self.folder / "video.mp4"
        image.write_bytes(b"image bytes")
        video.write_bytes(b"video bytes")
        inline = "data:image/png;base64," + base64.b64encode(b"inline").decode()
        single = {
            "rid": "single",
            "input_ids": [1, 2, 300],
            "priority": -70000,
            "bootstrap_room": 2**62,
            "image_data": [str(image), None, inline],
            "video_data": {"url": f"file://{video}", "fps": 2.0},
            "sampling_params": {"temperature": 0.5, "max_new_tokens": 1},
            "return_logprob": True,
            "conversation_id": "c\u00e9\u4e2d",
            "watermark": {"enabled": False, "key": 7},
        }
        batch = {
            "rid": ["a", "b"],
            "input_ids": [[1], [2, 3]],
            "image_data": [[str(image)], None],
            "sampling_params": [{"max_new_tokens": 1}, {"max_new_tokens": 2}],
            "extra_key": ["x", ""],
        }
        self._generate(single | {"rid": "before"})
        self._configure(
            "--dump-requests-folder",
            str(self.folder / "dumps"),
            "--dump-requests-threshold",
            "3",
        )
        self.processed.clear()
        responses = {
            response["meta_info"]["id"]: response
            for response in [self._generate(single), *self._generate(batch)]
        }
        (path,) = self._dumped(1)

        with open(path, "rb") as f:
            dump = pickle.load(f)
        self.assertEqual(dump["server_args"], {"model_path": "m"})
        requests_by_rid = {record[0].rid: record for record in dump["requests"]}
        self.assertEqual(requests_by_rid.keys(), {"single", "a", "b"})
        # What the crash dump rebuilds with Python's own normalization, but for
        # the media, which a request dump holds in full, and the output, which is
        # the client's response.
        snapshot = json.loads(self.server.crash_dump_snapshot())
        rebuilt = server_module._CrashDumpRequests(GenerateReqInput, snapshot["bodies"])
        sent = lambda b: (
            "data:application/octet-stream;base64," + (base64.b64encode(b).decode())
        )
        media = {
            "single": {
                "image_data": [sent(b"image bytes"), None, inline],
                "video_data": [{"url": sent(b"video bytes"), "fps": 2.0}],
                "watermark": {"enabled": False, "key": "<redacted>"},
            },
            "a": {"image_data": [sent(b"image bytes")]},
            "b": {},
        }
        for record in snapshot["finished"][1:]:
            expected = rebuilt.record(record, finished=False)
            request, out, created, finished = requests_by_rid[record["rid"]]
            self.assertIs(type(request), GenerateReqInput)
            self.assertEqual(
                dataclasses.asdict(request),
                dataclasses.asdict(expected[0]) | media[record["rid"]],
            )
            self.assertEqual(out, responses[record["rid"]])
            self.assertAlmostEqual(created, expected[2], delta=1)
            self.assertAlmostEqual(finished, expected[3], delta=1)

        # Gone from where they were, the media still reach the processor.
        image.unlink()
        video.unlink()
        first, self.processed = self.processed, []
        for request, *_ in load_request_dump(path):
            self._generate(generate_body(request))
        self.assertEqual(self.processed, first)
        self.assertEqual(first[0], ([b"image bytes", b"inline"], [b"video bytes"], []))
        self._dumped(2)

        self._configure("--dump-requests-folder", "")
        for _ in range(3):
            self._generate({"rid": "after", "input_ids": [1]})
        self.server.shutdown()
        self.dump_thread.join(timeout=5)
        self.assertFalse(self.dump_thread.is_alive())
        self._dumped(2)


if __name__ == "__main__":
    unittest.main()
