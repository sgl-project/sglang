import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import counters
import run_ab
import stream_client as client


STOP = {"type": "stop", "matched": 2}


def event(ids, t, reason=None, inputs=None):
    inputs = [11] if inputs is None else inputs
    return {
        "received_ns": t,
        "data": json.dumps(
            {
                "output_ids": ids,
                "prompt_token_ids": inputs,
                "meta_info": {
                    "prompt_tokens": len(inputs),
                    "completion_tokens": len(ids),
                    "finish_reason": reason,
                },
            }
        ),
    }


def row(*events):
    return {
        "id": 7,
        "input_ids": [11],
        "start_ns": 0,
        "end_ns": 1_000_000_000,
        "sse": [*events, {"received_ns": 900, "data": "[DONE]"}],
    }


class StreamTests(unittest.TestCase):
    def test_itl_and_throughput(self):
        r = row(
            event([8], 1_000_000),
            event([8, 9], 3_000_000),
            event([8, 9, 2], 7_000_000, STOP),
        )
        client.decode_events(r)
        self.assertEqual(r["itl_ms"], [2, 4])
        stats = client.timing([r, r])
        self.assertEqual(stats["itl_p50_ms"], 2)
        self.assertEqual(stats["itl_p95_ms"], 4)
        self.assertEqual(stats["tokens_per_s"], 6)

    def test_chunk_and_transport_coalescence(self):
        for replies in ([event([8, 9], 10)], [event([8], 10), event([8, 9], 10)]):
            r = row(*replies, event([8, 9, 10], 20), event([8, 9, 10, 2], 30, STOP))
            client.decode_events(r)
            self.assertEqual(r["token_arrival_ns"], [None, None, 20, 30])
            s = client.timing([r])
            self.assertEqual(s["observed_intervals"], 1)
            self.assertEqual(s["possible_intervals"], 3)
            self.assertIsNone(s["itl_p95_ms"])
            self.assertAlmostEqual(s["observed_itl_p95_ms"], 0.00001)

    def test_invalid_and_partial_streams(self):
        early = row(
            event([7], 10),
            {"data": json.dumps({"error": "aborted"}), "received_ns": 20},
        )
        for r in (
            early,
            row(event([1], 10), event([9, 2], 20, STOP)),
            row(event([2], 20, STOP, [12])),
            row(event([1], 10)),
            row(event([2], 20, {"type": "abort"})),
        ):
            with self.assertRaises(ValueError):
                client.decode_events(r)
        self.assertEqual(early["output_ids"], [7])
        missing = row(event([2], 20, STOP))
        missing["sse"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            client.decode_events(missing)

    def test_first_divergence_includes_length_and_reason(self):
        a = {"id": 0, "input_ids": [9], "output_ids": [6, 2], "finish_reason": STOP}
        self.assertIsNone(client.first_difference([a], [a]))
        for ids, step in (([5, 2], 0), ([6], 1), ([6, 2, 1], 2)):
            d = client.first_difference([a], [{**a, "output_ids": ids}])
            self.assertEqual(
                (d["id"], d["field"], d["token_index_0based"]), (0, "output_ids", step)
            )
        self.assertEqual(
            client.first_difference([a], [{**a, "finish_reason": {"type": "length"}}])[
                "field"
            ],
            "finish_reason",
        )


class NativeWireTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_over_loopback(self):
        seen = []

        async def tokenize(request):
            self.assertEqual(
                await request.json(), {"prompt": "q", "add_special_tokens": True}
            )
            return web.json_response(
                {"count": 1, "tokens": [11], "max_model_len": 1024}
            )

        async def generate(request):
            body = await request.json()
            seen.append(body["input_ids"])
            self.assertTrue(body["return_prompt_token_ids"] and body["stream"])
            self.assertEqual(body["sampling_params"]["stream_interval"], 1)
            if body["input_ids"] == [99]:
                return web.Response(status=503, text="injected failure")
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            wire = (
                "data: "
                + event([1], 0)["data"]
                + "\r\n\r\ndata: "
                + event([1, 2], 0, STOP)["data"]
                + "\n\ndata: [DONE]\n\n"
            ).encode()
            await resp.write(wire[:3])
            await resp.write(wire[3:])
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/tokenize", tokenize)
        app.router.add_post("/generate", generate)
        async with TestClient(TestServer(app)) as session:
            ids = await client.tokenize(session, "q")
            inputs = [{"id": i, "input_ids": [99] if i == 4 else ids} for i in range(5)]
            result = await client.workload(session, inputs, {"stream_interval": 1}, 2)
        self.assertEqual(seen, [r["input_ids"] for r in inputs])
        self.assertEqual(result[0]["output_ids"], [1, 2])
        self.assertEqual(result[0]["finish_reason"], STOP)
        self.assertIn("503", result[4]["error"])
        self.assertIn("injected failure", result[4]["error"])

    async def test_sse_split_frame_and_trailing_bytes(self):
        class Content:
            async def iter_any(self):
                for block in (b"da", b"ta: {}\r", b"\n\r\ndata: [DONE]\n\nbad"):
                    yield block

        raw = []
        with self.assertRaisesRegex(ValueError, "truncated"):
            await client.read_events(Content(), raw)
        self.assertEqual([e.get("data") for e in raw], ["{}", "[DONE]", None])
        self.assertEqual(raw[-1]["trailing_hex"], b"bad".hex())


def state(**overrides):
    layer = {
        **dict.fromkeys(counters.COUNTERS + counters.GAUGES, 0),
        "budget_bytes": 12,
        "resident_bytes": 8,
        "staging_bytes": 4,
        "page_bytes": 2,
        "prefetch_unused_bytes": 0,
        **overrides,
    }
    worker = {
        "pid": 23,
        "read_bytes": 40,
        "major_faults": 2,
        **dict.fromkeys(counters.WORKER_PEAKS, 100),
    }
    return {
        "internal_states": [
            {"paged_experts": {"layers": {"1": layer}, "worker": worker}}
        ]
    }


class CountersTests(unittest.TestCase):
    def test_deltas_and_peak(self):
        first = state(requested_pages=20, ready_hits=5, demand_misses=15)
        last = state(
            requested_pages=30,
            ready_hits=8,
            demand_misses=22,
            prefetch_used=4,
            prefetch_unused=1,
            prefetch_submitted=6,
            prefetch_unused_bytes=2,
            prefetch_pending=1,
            prefetch_occupied_bytes=2,
        )
        data = counters.interval(first, last, "next-layer")
        self.assertEqual(data["allocated_cache_bytes"], 12)
        self.assertEqual(data["worker_io_delta"], {"read_bytes": 0, "major_faults": 0})
        self.assertEqual(data["worker_lifetime_peaks"]["rss_peak_bytes"], 100)
        self.assertEqual(data["ready_hit_rate"], 0.3)
        self.assertEqual(data["prefetch_accuracy_resolved"], 0.8)
        self.assertEqual(data["total_delta"]["prefetch_unused_bytes"], 2)
        self.assertEqual(data["prefetch_pending_after"], 1)

    def test_bad_snapshots(self):
        for a, b, mode in (
            (state(), state(prefetch_submitted=1, prefetch_pending=1), "on-demand"),
            (state(), state(d2d_bytes=2), "on-demand"),
            (state(), state(requested_pages=1), "next-layer"),
            (state(), state(prefetch_submitted=2, prefetch_used=1), "next-layer"),
            (state(requested_pages=4, demand_misses=4), state(), "next-layer"),
            (state(), state(inflight_bytes=14), "next-layer"),
            (state(), state(budget_bytes=20), "next-layer"),
        ):
            with self.assertRaises(ValueError):
                counters.interval(a, b, mode)
        missing = state()
        del counters.page_state(missing)["worker"]["read_bytes"]
        self.assertIsNone(
            counters.interval(missing, state(), "on-demand")["worker_io_delta"][
                "read_bytes"
            ]
        )


class EvidenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_protected_profile_and_redacted_diagnostics(self):
        token = "private-profile-test-token"
        auth = "Bearer " + token

        async def protected(request):
            if request.headers.get("Authorization") != auth:
                return web.Response(status=403)
            return web.Response(
                text=auth, status=200 if request.path == "/start_profile" else 500
            )

        app = web.Application()
        app.router.add_post("/start_profile", protected)
        app.router.add_post("/stop_profile", protected)
        async with TestServer(app) as host:
            async with run_ab.aiohttp.ClientSession(
                str(host.make_url("/")), headers={"Authorization": auth}
            ) as session:
                self.assertEqual(
                    await run_ab.endpoint(session, "POST", "/start_profile"),
                    "Bearer <redacted>",
                )
                with self.assertRaisesRegex(
                    RuntimeError, "HTTP 500: Bearer <redacted>"
                ) as failure:
                    await run_ab.endpoint(session, "POST", "/stop_profile")
                self.assertNotIn(token, str(failure.exception))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "server.log"
            with run_ab.server_log(path, token) as pipe:
                pipe.write(b"get env SGLANG_ADMIN_API_KEY = private-")
                pipe.flush()
                pipe.write(b"profile-test-token\\ntrailing " + token.encode())
            self.assertEqual(
                path.read_text(),
                "get env SGLANG_ADMIN_API_KEY = <redacted>\\ntrailing <redacted>",
            )

    async def test_trace_missing_failed_and_success(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            folder = Path(tmp)
            capture = folder / "traces" / "rank-0"
            capture.mkdir(parents=True)
            with self.assertRaises(TimeoutError):
                await run_ab.trace_artifacts(folder, timeout=0)
            status = capture / "sglang_analysis.json"
            status.write_text(json.dumps({"state": "failed"}))
            with self.assertRaisesRegex(RuntimeError, "analysis failed"):
                await run_ab.trace_artifacts(folder, timeout=0)
            output = capture / "ASCEND_PROFILER_OUTPUT"
            output.mkdir()
            (output / "trace_view.json").write_text("[]")
            status.write_text(json.dumps({"state": "succeeded"}))
            self.assertEqual(
                await run_ab.trace_artifacts(folder, timeout=0),
                {"traces/rank-0/ASCEND_PROFILER_OUTPUT/trace_view.json": 2},
            )

    def test_resolved_graph_and_worker_identity(self):
        args = SimpleNamespace(
            model=Path("/model"),
            resident=32,
            staging=2,
            seed=42,
            max_total_tokens=1024,
            max_running_requests=2,
            port=32100,
        )
        argv = run_ab.server_command(args, "on-demand")
        for flag, value in [
            ("--max-total-tokens", "1024"),
            ("--max-running-requests", "2"),
            ("--moe-runner-backend", "auto"),
        ]:
            self.assertEqual(argv[argv.index(flag) + 1], value)
        info = {
            **run_ab.expected_args(args, "on-demand"),
            "incremental_streaming_output": False,
            "paged_experts_enable_disk": False,
            "cuda_graph_config": {
                p: {"backend": "disabled"} for p in ("prefill", "decode")
            },
        }
        run_ab.check_config(info, args, "on-demand")
        info["cuda_graph_config"]["prefill"]["backend"] = "full"
        with self.assertRaisesRegex(ValueError, "prefill graph"):
            run_ab.check_config(info, args, "on-demand")
        restarted = state()
        counters.page_state(restarted)["worker"]["pid"] += 1
        with self.assertRaisesRegex(ValueError, "worker restarted"):
            counters.interval(state(), restarted, "on-demand")


class ScheduleTests(unittest.IsolatedAsyncioTestCase):
    async def test_three_rounds_paired_and_failure_retained(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            args = SimpleNamespace(
                out=Path(tmp) / "run", rounds=3, concurrency=[1, 4], profile=False
            )
            order = []

            async def arm(args, prompts, canonical, mode, c, folder):
                order.append((c, mode))
                metrics = {
                    "budget_bytes_by_layer": {"1": 10},
                    "tokens_per_s": 5,
                    "itl_p50_ms": 5,
                    "itl_p95_ms": 8,
                    "checks": {"mock": mode == "on-demand"},
                }
                return metrics, [
                    {
                        "id": 1,
                        "input_ids": [11],
                        "output_ids": [3 if mode == "next-layer" else 4],
                        "finish_reason": STOP,
                    }
                ]

            with patch.object(run_ab, "run_arm", arm), patch.object(
                run_ab, "provenance"
            ), patch.object(run_ab, "read_dataset", return_value=[]):
                with self.assertRaisesRegex(ValueError, "divergence"):
                    await run_ab.run(args)
                with self.assertRaises(FileExistsError):
                    await run_ab.run(args)
            forward = [(c, mode) for c in (1, 4) for mode in run_ab.MODES]
            reverse = [(c, mode) for c in (1, 4) for mode in reversed(run_ab.MODES)]
            self.assertEqual(order, forward + reverse + forward)
            summary = json.loads((args.out / "summary.json").read_text())
            self.assertEqual(len(summary["runs"]), 12)
            self.assertTrue(summary["complete"])
            self.assertFalse(summary["timing_checks_passed"])
            self.assertEqual(len(summary["timing_check_failures"]), 6)
            self.assertEqual(summary["first_divergence"]["token_index_0based"], 0)
            self.assertEqual(
                len(summary["variability"]["c1-on-demand"]["tokens_per_s"]["values"]), 3
            )
            self.assertTrue((args.out / "failure.txt").is_file())


if __name__ == "__main__":
    unittest.main()
