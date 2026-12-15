"""CPU-only regressions for encoder load sample lifetime and HTTP feedback."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from sglang.srt.disaggregation.encoder import http_server
from sglang.srt.disaggregation.encoder.affinity import DEFAULT_FEEDBACK_TTL
from sglang.srt.disaggregation.encoder.load import (
    EncoderLoad,
    fresh_queue_wait_ms,
    load_headers,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


class TestEncoderLoad(CustomTestCase):
    def test_recent_completed_wait_expires_without_expiring_pending(self):
        now = [0.0]
        load = EncoderLoad(clock=lambda: now[0])
        self.assertEqual(load.snapshot(), {"pending": 0, "queue_wait_ms": 0.0})
        with load.track_request():
            load.observe_queue_wait(1.2)
            now[0] = DEFAULT_FEEDBACK_TTL - 0.01
            self.assertEqual(load.snapshot(), {"pending": 1, "queue_wait_ms": 1200.0})
        self.assertEqual(load.snapshot()["queue_wait_ms"], 1200.0)
        with load.track_request():
            now[0] = DEFAULT_FEEDBACK_TTL
            snapshot = load.snapshot()
            self.assertEqual(snapshot, {"pending": 1, "queue_wait_ms": 0.0})
            self.assertEqual(
                load_headers(snapshot),
                {
                    "X-SGLang-Encoder-Pending": "1",
                    "X-SGLang-Encoder-Queue-Wait-Ms": "0.0",
                },
            )
            load.observe_queue_wait(0.025)
            self.assertEqual(load.snapshot(), {"pending": 1, "queue_wait_ms": 25.0})
        self.assertEqual(load.snapshot()["pending"], 0)

    def test_invalid_or_unpublished_samples_are_not_returned(self):
        for value, timestamp, now in (
            (1200.0, -1.0, 0.0),
            (1200.0, 11.0, 10.0),
            (math.inf, 10.0, 10.0),
            (math.nan, 10.0, 10.0),
            (1200.0, math.nan, 10.0),
        ):
            with self.subTest(value=value, timestamp=timestamp):
                self.assertEqual(fresh_queue_wait_ms(value, timestamp, now), 0.0)

    def test_encode_reports_load_only_in_two_response_headers(self):
        load = EncoderLoad(clock=lambda: 1.0)
        load.observe_queue_wait(0.025)
        request = {
            "req_id": "load",
            "modality": "image",
            "mm_items": ["image"],
            "num_parts": 1,
            "part_idx": 0,
        }
        with (
            patch.object(
                http_server,
                "get_serving",
                return_value=SimpleNamespace(admin_api_key=None),
            ),
            patch.object(http_server, "encoder_scheduler", SimpleNamespace(load=load)),
            patch.object(
                http_server, "execute_encode_pipeline", return_value={"ok": True}
            ),
            TestClient(http_server.app) as client,
            load.track_request(),
        ):
            response = client.post("/encode", json=request)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"ok": True})
            self.assertEqual(
                {
                    k: v
                    for k, v in response.headers.items()
                    if k.startswith("x-sglang-encoder-")
                },
                {
                    "x-sglang-encoder-pending": "1",
                    "x-sglang-encoder-queue-wait-ms": "25.0",
                },
            )
            self.assertEqual(client.get("/encoder_load").status_code, 404)


if __name__ == "__main__":
    unittest.main()
