"""Recovery ordering and fail-closed checks with the existing HTTP schemas."""

import io
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from sglang_activation_monitor_sidecar import recover as recovery

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class Endpoints:
    def __init__(self):
        self.calls, self.requests = [], []
        self.info = {
            "frontend": "python",
            "disaggregation_mode": "null",
            "dp_size": 1,
            "attn_dp_size": 1,
            "pp_size": 1,
            "tokenizer_worker_num": 1,
            "enable_hierarchical_cache": False,
            "disable_radix_cache": False,
            "hicache_storage_backend": None,
            "activation_monitor_sidecar_probes": [{"name": "probe"}],
        }
        self.live = {"hicache_storage_backend": None}
        self.health = ["old", "new"]
        self.busy = [True, False]
        self.mutate = lambda generated, scores, index: None
        self.flush_error = False
        self.values = {}

    def engine(self, path, body=None):
        self.calls.append((path, body))
        if path == "/server_info":
            return self.info
        if path == "/hicache/storage-backend":
            return self.live
        if path == "/flush_cache?timeout=1":
            if self.flush_error:
                raise RuntimeError("flush failed")
            busy = self.busy.pop(0) if len(self.busy) > 1 else self.busy[0]
            if busy:
                raise HTTPError(
                    "url",
                    400,
                    "busy",
                    {},
                    io.BytesIO(b"Timed out waiting for idle state."),
                )
        if path == "/generate":
            index = len(self.requests)
            self.requests.append(body)
            generated = {
                "output_ids": list(range(8)),
                "meta_info": {
                    "id": body["rid"],
                    "completion_tokens": 8,
                    "cached_tokens": index * 64,
                },
            }
            scores = {
                "rid": body["rid"],
                "scorer_instance_id": "new",
                "complete": True,
                "status": "completed",
                "reason": None,
                "monitors": {
                    "probe": {
                        "outputs": [{"name": "risk", "score_type": "logit"}],
                        "scores": [[float(i)] for i in range(8)],
                        "valid": [True] * 8,
                    }
                },
            }
            self.mutate(generated, scores, index)
            self.values[body["rid"]] = scores
            return generated

    def scorer(self, path):
        self.calls.append((path, None))
        if path == "/health":
            value = self.health.pop(0) if len(self.health) > 1 else self.health[0]
            if isinstance(value, Exception):
                raise value
            return {"status": "ok", "scorer_instance_id": value}
        return self.values[path.rsplit("/", 1)[-1]]

    def run(self, **kwargs):
        with patch.object(recovery.time, "sleep"):
            return recovery.recover(
                self.engine,
                self.scorer,
                previous_instance_id="old",
                ingress_paused=True,
                **kwargs,
            )


class TestRecovery(unittest.TestCase):
    def test_http_adapter_uses_existing_bearer_auth_and_json_post(self):
        reply = io.BytesIO(b'{"status":"ok"}')
        reply.headers = {"Content-Type": "application/json"}
        with patch.object(recovery, "urlopen", return_value=reply) as open_url:
            self.assertEqual(
                recovery.request(
                    "http://engine/",
                    "/pause_generation",
                    {"mode": "abort"},
                    key="example",
                ),
                {"status": "ok"},
            )
        sent = open_url.call_args.args[0]
        self.assertEqual(sent.full_url, "http://engine/pause_generation")
        self.assertEqual(sent.get_method(), "POST")
        self.assertEqual(sent.get_header("Authorization"), "Bearer example")
        self.assertEqual(sent.data, b'{"mode": "abort"}')

    def test_recover_dispatch_does_not_require_monitor_or_load_weights(self):
        from sglang_activation_monitor_sidecar.__main__ import main

        with patch.object(recovery, "main") as recover_main:
            main(["recover", "--help"])
        recover_main.assert_called_once_with(["--help"])

    def test_abort_restart_flush_and_real_warm_canary(self):
        endpoints = Endpoints()
        result = endpoints.run()
        self.assertEqual(result["scorer_instance_id"], "new")
        self.assertEqual(result["previous_undelivered_scores"], "lost")
        self.assertEqual(result["cached_tokens"], [0, 64])
        self.assertEqual(result["max_score_diff"], {"probe": 0.0})
        self.assertEqual(result["warm_hit_check"], "passed")
        paths = [p for p, _ in endpoints.calls]
        self.assertLess(paths.index("/pause_generation"), paths.index("/health"))
        self.assertLess(paths.index("/health"), paths.index("/flush_cache?timeout=1"))
        self.assertLess(
            paths.index("/flush_cache?timeout=1"), paths.index("/continue_generation")
        )
        self.assertEqual(paths.count("/flush_cache?timeout=1"), 2)
        self.assertEqual(paths.count("/pause_generation"), 1)
        self.assertEqual(endpoints.requests[0]["text"], endpoints.requests[1]["text"])
        self.assertNotEqual(endpoints.requests[0]["rid"], endpoints.requests[1]["rid"])

    def test_fail_open_drains_before_abort_barrier(self):
        endpoints = Endpoints()
        endpoints.run(policy="fail-open")
        paths = [p for p, _ in endpoints.calls]
        self.assertEqual(
            paths[1:4], ["/flush_cache?timeout=1"] * 2 + ["/pause_generation"]
        )

    def test_fail_open_does_not_retry_unrelated_http_400(self):
        endpoints = Endpoints()

        def engine(path, body=None):
            if path == "/flush_cache?timeout=1":
                raise HTTPError(
                    "url", 400, "invalid", {}, io.BytesIO(b"invalid request")
                )
            return endpoints.engine(path, body)

        with self.assertRaises(HTTPError):
            recovery.recover(
                engine,
                endpoints.scorer,
                previous_instance_id="old",
                ingress_paused=True,
                policy="fail-open",
            )
        self.assertEqual(endpoints.calls[-1], ("/pause_generation", {"mode": "abort"}))

    def test_distinct_api_and_admin_keys_are_routed_to_correct_endpoints(self):
        endpoints = Endpoints()
        keys = []

        def request(base, path, body=None, *, key=None):
            keys.append((base, path, key))
            return (
                endpoints.engine(path, body)
                if base == "http://engine"
                else endpoints.scorer(path)
            )

        with (
            patch.object(recovery, "request", side_effect=request),
            patch.dict(
                recovery.os.environ,
                {"SGLANG_API_KEY": "api", "SGLANG_ADMIN_API_KEY": "admin"},
            ),
            patch.object(recovery.time, "sleep"),
            patch("builtins.print"),
        ):
            recovery.main(
                [
                    "--engine-url",
                    "http://engine",
                    "--scorer-url",
                    "http://scorer",
                    "--previous-instance-id",
                    "old",
                    "--ingress-paused",
                    "--policy",
                    "fail-open",
                    "--max-score-diff",
                    "0",
                ]
            )
        for base, path, key in keys:
            if base == "http://scorer":
                self.assertIsNone(key)
            elif path in ("/server_info", "/generate"):
                self.assertEqual(key, "api")
            else:
                self.assertEqual(key, "admin")

    def test_external_gate_required_before_any_rpc(self):
        endpoints = Endpoints()
        with self.assertRaisesRegex(ValueError, "external ingress"):
            recovery.recover(
                endpoints.engine, endpoints.scorer, previous_instance_id="old"
            )
        self.assertEqual(endpoints.calls, [])

    def test_pd_l3_and_multi_engine_refused_before_mutations(self):
        for key, value in (
            ("disaggregation_mode", "decode"),
            ("hicache_storage_backend", "mooncake"),
            ("dp_size", 2),
            ("attn_dp_size", 2),
            ("pp_size", 2),
            ("tokenizer_worker_num", 2),
            ("frontend", "rust"),
        ):
            with self.subTest(key=key):
                endpoints = Endpoints()
                endpoints.info[key] = value
                with self.assertRaises(ValueError):
                    endpoints.run()
                self.assertTrue(all(body is None for _, body in endpoints.calls))

    def test_live_l3_attachment_and_unknown_state_refused(self):
        for live in ({}, {"hicache_storage_backend": "file"}):
            endpoints = Endpoints()
            endpoints.info["enable_hierarchical_cache"] = True
            endpoints.live = live
            with self.assertRaisesRegex(ValueError, "L3"):
                endpoints.run()
            self.assertTrue(all(body is None for _, body in endpoints.calls))

    def test_l2_without_storage_backend_allowed(self):
        endpoints = Endpoints()
        endpoints.info["enable_hierarchical_cache"] = True
        endpoints.run()
        self.assertIn(("/hicache/storage-backend", None), endpoints.calls)

    def test_restart_wait_retries_unreachable_and_unready(self):
        endpoints = Endpoints()
        endpoints.health = [
            URLError("starting"),
            ConnectionResetError("restarting"),
            HTTPError("url", 503, "starting", {}, None),
            "new",
        ]
        endpoints.run()

    def test_same_instance_times_out_and_stays_paused(self):
        endpoints = Endpoints()
        endpoints.health = ["old"]
        with patch.object(recovery.time, "monotonic", side_effect=[0, 0, 2]):
            with self.assertRaises(TimeoutError):
                endpoints.run(timeout=1)
        self.assertEqual(endpoints.calls[-1], ("/pause_generation", {"mode": "abort"}))
        self.assertNotIn("/continue_generation", [p for p, _ in endpoints.calls])

    def test_flush_failure_never_resumes(self):
        endpoints = Endpoints()
        endpoints.flush_error = True
        with self.assertRaisesRegex(RuntimeError, "flush failed"):
            endpoints.run()
        self.assertNotIn("/continue_generation", [p for p, _ in endpoints.calls])

    def assert_canary_rejected(self, mutate):
        endpoints = Endpoints()
        endpoints.mutate = mutate
        with self.assertRaises((ValueError, TypeError)):
            endpoints.run()
        self.assertEqual(endpoints.calls[-1], ("/pause_generation", {"mode": "abort"}))

    def test_no_warm_hit_or_not_cold_rejected(self):
        for cached in (0, 64):
            self.assert_canary_rejected(
                lambda g, s, i: g["meta_info"].update(cached_tokens=cached)
            )

    def test_changed_output_tokens_rejected(self):
        self.assert_canary_rejected(lambda g, s, i: g["output_ids"].__setitem__(0, i))

    def test_missing_invalid_nonfinite_or_wrong_width_scores_rejected(self):
        for field, value in (
            ("valid", [False] * 8),
            ("scores", [[0.0]] * 7),
            ("scores", [[float("nan")]] * 8),
            ("scores", [[float("inf")]] * 8),
            ("scores", [[0.0, 1.0]] * 8),
            ("scores", [None] * 8),
            ("outputs", []),
        ):
            with self.subTest(field=field, value=value):
                self.assert_canary_rejected(
                    lambda g, s, i: s["monitors"]["probe"].update({field: value})
                )

    def test_wrong_instance_missing_probe_or_partial_status_rejected(self):
        for changes in (
            {"scorer_instance_id": "third"},
            {"monitors": {}},
            {"status": "partial"},
        ):
            self.assert_canary_rejected(lambda g, s, i: s.update(changes))

    def test_changed_output_schema_rejected(self):
        self.assert_canary_rejected(
            lambda g, s, i: (
                s["monitors"]["probe"].update(outputs=[{"name": "other"}])
                if i
                else None
            )
        )

    def test_score_differences_reported_and_only_rejected_with_explicit_limit(self):
        for difference, limit in ((1e-6, None), (0.6, None), (0.6, 0.6), (0.6, 0.5)):
            with self.subTest(difference=difference, limit=limit):
                endpoints = Endpoints()
                endpoints.mutate = lambda g, s, i: s["monitors"]["probe"]["scores"][
                    0
                ].__setitem__(0, i * difference)
                if limit is not None and difference > limit:
                    with self.assertRaisesRegex(ValueError, "exceeds"):
                        endpoints.run(max_score_diff=limit)
                    self.assertEqual(
                        endpoints.calls[-1], ("/pause_generation", {"mode": "abort"})
                    )
                else:
                    result = endpoints.run(max_score_diff=limit)
                    self.assertEqual(result["max_score_diff"], {"probe": difference})

    def test_radix_disabled_skips_warm_hit_only(self):
        endpoints = Endpoints()
        endpoints.info["disable_radix_cache"] = True
        endpoints.mutate = lambda g, s, i: g["meta_info"].update(cached_tokens=0)
        result = endpoints.run()
        self.assertEqual(result["cached_tokens"], [0, 0])
        self.assertEqual(result["warm_hit_check"], "skipped_radix_cache_disabled")
        endpoints = Endpoints()
        endpoints.info["disable_radix_cache"] = True
        endpoints.mutate = lambda g, s, i: g["meta_info"].update(cached_tokens=64)
        with self.assertRaises(ValueError):
            endpoints.run()

    def test_second_restart_rejected(self):
        endpoints = Endpoints()
        endpoints.health = ["new", "third"]
        with self.assertRaisesRegex(ValueError, "changed again"):
            endpoints.run()
        self.assertEqual(endpoints.calls[-1], ("/pause_generation", {"mode": "abort"}))

    def test_nonfinite_or_negative_configuration_rejected(self):
        for kwargs in (
            {"timeout": 0},
            {"timeout": float("inf")},
            {"max_score_diff": -1},
            {"max_score_diff": float("nan")},
            {"max_score_diff": float("inf")},
        ):
            with self.assertRaises(ValueError):
                Endpoints().run(**kwargs)


if __name__ == "__main__":
    unittest.main()
