"""Unit tests for multi-DP generated-shared-prefix warmup in benchmark/hicache/bench_serving.py."""

import asyncio
import copy
import importlib.util
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_REPO_ROOT = Path(__file__).resolve().parents[4]
_HICACHE_DIR = _REPO_ROOT / "benchmark" / "hicache"


def _load_hicache_bench_serving():
    """Load benchmark/hicache/bench_serving.py without requiring optional video deps."""
    mod_name = "_test_hicache_bench_serving"
    if mod_name in sys.modules:
        return sys.modules[mod_name]

    # benchmark/hicache/data_processing.py imports nextqa -> av, which is optional
    # in minimal CPU CI images. Stub data_processing only if missing.
    injected_stub = False
    if "data_processing" not in sys.modules:
        try:
            sys.path.insert(0, str(_HICACHE_DIR))
            import data_processing  # noqa: F401
        except Exception:
            stub = types.ModuleType("data_processing")
            stub.MsgContent = object
            stub.SampleOutput = list
            stub.get_dataset = lambda *_a, **_kw: []
            sys.modules["data_processing"] = stub
            injected_stub = True
        finally:
            if str(_HICACHE_DIR) in sys.path:
                sys.path.remove(str(_HICACHE_DIR))

    spec = importlib.util.spec_from_file_location(
        mod_name, _HICACHE_DIR / "bench_serving.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        if injected_stub:
            sys.modules.pop("data_processing", None)
    return module


bench_serving = _load_hicache_bench_serving()


class _FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


class _MultiDpStubHandler(BaseHTTPRequestHandler):
    """Simulates a multi-DP SGLang server with independent per-rank prefix caches.

    Unpinned requests always route to rank 0 (adversarial skewed routing) so a
    warmup that fails to pass ``routed_dp_rank`` leaves ranks 1..dp_size-1 cold.
    """

    def do_GET(self):  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/server_info":
            self.server.server_info_calls.append(dict(self.headers))
            if self.server.server_info_status != 200:
                self.send_response(self.server.server_info_status)
                self.end_headers()
                return
            payload = json.dumps(self.server.server_info_payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/flush_cache":
            params = parse_qs(parsed.query)
            with self.server.lock:
                self.server.events.append(("flush", params))
                for rank_cache in self.server.rank_caches.values():
                    rank_cache.clear()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"Cache flushed.\n")
            return

        if parsed.path == "/v1/chat/completions":
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            routed_rank = body.get("routed_dp_rank")
            rank = routed_rank if routed_rank is not None else 0

            if rank == self.server.fail_rank:
                self.send_response(500)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(f"simulated failure on rank {rank}".encode())
                return

            content = body["messages"][0]["content"]
            with self.server.lock:
                rank_cache = self.server.rank_caches.setdefault(rank, set())
                hit = any(content.startswith(cached) for cached in rank_cache)
                rank_cache.add(content)
                self.server.events.append(
                    (
                        "chat",
                        {
                            "rank": rank,
                            "routed_dp_rank": routed_rank,
                            "content": content,
                            "max_tokens": body.get("max_tokens"),
                            "hit": hit,
                        },
                    )
                )

            # Match current SGLang SSE format: token chunks omit "usage",
            # followed by a dedicated usage chunk and [DONE].
            chunks = [
                {
                    "choices": [
                        {"index": 0, "delta": {"role": "assistant", "content": ""}}
                    ]
                },
                {"choices": [{"index": 0, "delta": {"content": "ok"}}]},
                {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 1}},
            ]
            payload = b"".join(
                f"data: {json.dumps(chunk)}\n\n".encode() for chunk in chunks
            )
            payload += b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(payload)
            return

        self.send_response(404)
        self.end_headers()

    def log_message(self, fmt, *args):
        pass


class TestGspSharedPrefixExtraction(CustomTestCase):
    def test_multi_prompt_groups_extract_common_system_prefix_only(self):
        groups = [
            [
                ("sys0 part1\n\nsys0 part2\n\nquestion A", 20, 16),
                ("sys0 part1\n\nsys0 part2\n\nquestion B", 21, 16),
            ],
            [
                ("sys1\n\ncat question", 15, 32),
                ("sys1\n\ncar question", 15, 32),
            ],
        ]
        prefixes = bench_serving.extract_gsp_shared_prefixes(groups)
        self.assertEqual(
            prefixes,
            [
                ("sys0 part1\n\nsys0 part2\n\n", 20, 1),
                ("sys1\n\n", 15, 1),
            ],
        )

    def test_single_prompt_group_and_non_string_passthrough(self):
        mm_content = [{"type": "text", "text": "describe"}]
        groups = [
            [("single_sys\n\nonly question", 12, 8)],
            [("plain prompt without separator", 9, 8)],
            [(mm_content, 10, 8)],
            [],
        ]
        prefixes = bench_serving.extract_gsp_shared_prefixes(groups)
        self.assertEqual(
            prefixes,
            [
                ("single_sys\n\n", 12, 1),
                ("plain prompt without separator", 9, 1),
                (mm_content, 10, 1),
            ],
        )


class TestGetSglangDpSize(CustomTestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _MultiDpStubHandler)
        self.server.lock = threading.Lock()
        self.server.events = []
        self.server.rank_caches = {}
        self.server.server_info_calls = []
        self.server.server_info_status = 200
        self.server.server_info_payload = {}
        self.server.fail_rank = None
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def test_prefers_internal_states_length(self):
        self.server.server_info_payload = {
            "dp_size": 2,
            "internal_states": [{}, {}, {}, {}],
        }
        self.assertEqual(bench_serving.get_sglang_dp_size(self.base_url), 4)

    def test_falls_back_to_dp_size_and_attn_dp_size(self):
        self.server.server_info_payload = {"dp_size": 1, "attn_dp_size": 4}
        self.assertEqual(bench_serving.get_sglang_dp_size(self.base_url), 4)

        self.server.server_info_payload = {"dp_size": 3}
        self.assertEqual(bench_serving.get_sglang_dp_size(self.base_url), 3)

    def test_defaults_to_1_on_error_or_non_200(self):
        self.server.server_info_status = 404
        self.assertEqual(bench_serving.get_sglang_dp_size(self.base_url), 1)
        self.assertEqual(
            bench_serving.get_sglang_dp_size("http://127.0.0.1:1", timeout=0.2), 1
        )

    def test_forwards_openai_api_key_header(self):
        self.server.server_info_payload = {"dp_size": 2}
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-token"}):
            self.assertEqual(bench_serving.get_sglang_dp_size(self.base_url), 2)
        self.assertEqual(
            self.server.server_info_calls[-1].get("Authorization"),
            "Bearer sk-test-token",
        )


class TestMultiDpGspWarmup(CustomTestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _MultiDpStubHandler)
        self.server.lock = threading.Lock()
        self.server.events = []
        self.server.rank_caches = {i: set() for i in range(4)}
        self.server.server_info_calls = []
        self.server.server_info_status = 200
        self.server.server_info_payload = {
            "dp_size": 4,
            "internal_states": [{}, {}, {}, {}],
        }
        self.server.fail_rank = None
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)

    def _run_benchmark(
        self,
        input_requests,
        *,
        backend="sglang",
        dataset_name="generated-shared-prefix",
        dp_size=None,
        extra_request_body=None,
        max_concurrency=4,
    ):
        bench_serving.args = Namespace(
            backend=backend,
            dataset_name=dataset_name,
            num_prompts=sum(len(g) for g in input_requests),
            fixed_output_len=None,
            random_input_len=64,
            random_output_len=16,
            random_range_ratio=0.0,
            enable_multiturn=False,
            enable_shared_prefix=False,
            disable_stream=False,
            disable_ignore_eos=False,
            admin_api_key=None,
            dp_size=dp_size,
            output_file=os.path.join(self.tmpdir.name, "out.jsonl"),
        )
        extra = {} if extra_request_body is None else extra_request_body
        with patch.object(bench_serving.time, "sleep", return_value=None):
            return asyncio.run(
                bench_serving.benchmark(
                    backend=backend,
                    api_url=f"{self.base_url}/v1/chat/completions",
                    base_url=self.base_url,
                    model_id="dummy-model",
                    tokenizer=_FakeTokenizer(),
                    input_requests=input_requests,
                    request_rate=float("inf"),
                    max_concurrency=max_concurrency,
                    disable_tqdm=True,
                    lora_name=None,
                    extra_request_body=extra,
                    profile=False,
                    enable_shared_prefix=False,
                    dp_size=dp_size,
                )
            )

    def _sample_gsp_requests(self):
        return [
            [("SYS_ALPHA\n\nq0", 10, 4), ("SYS_ALPHA\n\nq1", 10, 4)],
            [("SYS_BETA\n\nq2", 10, 4), ("SYS_BETA\n\nq3", 10, 4)],
        ]

    def test_multi_dp_gsp_warms_every_rank_after_flush(self):
        requests_data = self._sample_gsp_requests()
        extra_body = {"temperature": 0.0}
        extra_before = copy.deepcopy(extra_body)

        caches_at_measurement_start = {}
        orig_get_requests = bench_serving.get_requests

        async def capture_then_yield(q, rate, n):
            with self.server.lock:
                for r, c in self.server.rank_caches.items():
                    caches_at_measurement_start[r] = set(c)
            async for item in orig_get_requests(q, rate, n):
                yield item

        with patch.object(
            bench_serving, "get_requests", side_effect=capture_then_yield
        ):
            result = self._run_benchmark(requests_data, extra_request_body=extra_body)

        self.assertEqual(result["completed"], 4)
        self.assertEqual(extra_body, extra_before)

        # Verify event ordering: initial single test -> flush(timeout=30) -> per-rank warmup -> measured run.
        flush_indices = [
            i for i, (kind, _) in enumerate(self.server.events) if kind == "flush"
        ]
        self.assertEqual(flush_indices, [1])
        self.assertEqual(self.server.events[1][1], {"timeout": ["30"]})

        # Warmup phase: 4 ranks x 2 groups = 8 pinned requests right after flush.
        warmup_chats = [
            ev[1] for ev in self.server.events[2 : 2 + 8] if ev[0] == "chat"
        ]
        self.assertEqual(len(warmup_chats), 8)
        for rank in range(4):
            rank_msgs = [c for c in warmup_chats if c["routed_dp_rank"] == rank]
            self.assertEqual(
                [c["content"] for c in rank_msgs],
                ["SYS_ALPHA\n\n", "SYS_BETA\n\n"],
            )
            self.assertTrue(all(c["max_tokens"] == 1 for c in rank_msgs))

        # Every DP rank must hold both shared prefixes BEFORE measurement starts.
        for rank in range(4):
            self.assertEqual(
                caches_at_measurement_start[rank],
                {"SYS_ALPHA\n\n", "SYS_BETA\n\n"},
            )

    def test_multi_dp_gsp_explicit_dp_size_override(self):
        result = self._run_benchmark(self._sample_gsp_requests(), dp_size=2)
        self.assertEqual(result["completed"], 4)
        # /server_info should not be queried when --dp-size is explicitly given.
        self.assertEqual(len(self.server.server_info_calls), 0)
        routed_ranks = {
            ev[1]["routed_dp_rank"]
            for ev in self.server.events
            if ev[0] == "chat" and ev[1]["routed_dp_rank"] is not None
        }
        self.assertEqual(routed_ranks, {0, 1})

    def test_single_dp_gsp_behaviour_unchanged(self):
        self.server.server_info_payload = {"dp_size": 1, "internal_states": [{}]}
        result = self._run_benchmark(self._sample_gsp_requests())
        self.assertEqual(result["completed"], 4)
        # Single-DP: 1 initial test + flush (no timeout override) + 4 measured requests, zero routed_dp_rank.
        self.assertEqual(self.server.events[1], ("flush", {}))
        chats = [ev[1] for ev in self.server.events if ev[0] == "chat"]
        self.assertEqual(len(chats), 5)
        self.assertTrue(all(c["routed_dp_rank"] is None for c in chats))

    def test_non_gsp_dataset_on_multi_dp_unchanged(self):
        random_reqs = [[("prompt 0", 4, 2)], [("prompt 1", 4, 2)]]
        result = self._run_benchmark(random_reqs, dataset_name="random")
        self.assertEqual(result["completed"], 2)
        self.assertEqual(len(self.server.server_info_calls), 0)
        self.assertEqual(self.server.events[1], ("flush", {}))
        chats = [ev[1] for ev in self.server.events if ev[0] == "chat"]
        self.assertEqual(len(chats), 3)
        self.assertTrue(all(c["routed_dp_rank"] is None for c in chats))

    def test_non_sglang_backend_unchanged(self):
        result = self._run_benchmark(self._sample_gsp_requests(), backend="vllm")
        self.assertEqual(result["completed"], 4)
        self.assertEqual(len(self.server.server_info_calls), 0)
        self.assertFalse(any(ev[0] == "flush" for ev in self.server.events))
        chats = [ev[1] for ev in self.server.events if ev[0] == "chat"]
        self.assertEqual(len(chats), 5)
        self.assertTrue(all(c["routed_dp_rank"] is None for c in chats))

    def test_user_pinned_routed_dp_rank_skips_multi_dp_fanout(self):
        result = self._run_benchmark(
            self._sample_gsp_requests(), extra_request_body={"routed_dp_rank": 2}
        )
        self.assertEqual(result["completed"], 4)
        self.assertEqual(len(self.server.server_info_calls), 0)
        chats = [ev[1] for ev in self.server.events if ev[0] == "chat"]
        self.assertEqual(len(chats), 5)
        self.assertTrue(all(c["routed_dp_rank"] == 2 for c in chats))

    def test_warmup_failure_on_any_rank_raises_clear_error(self):
        self.server.fail_rank = 2
        with self.assertRaises(ValueError) as ctx:
            self._run_benchmark(self._sample_gsp_requests())
        self.assertIn("DP rank 2", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
