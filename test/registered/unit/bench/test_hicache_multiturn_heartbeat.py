"""Regression for HiCache's inter-round request in OpenAI mode."""

import queue
import random
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

_BENCHMARK = (
    Path(__file__).resolve().parents[4] / "benchmark/hicache/bench_multiturn.py"
)


class TestHiCacheMultiturnHeartbeat(CustomTestCase):
    def test_round_barrier_sends_valid_openai_heartbeat(self):
        """A completed turn must not silently send native JSON to the chat route."""
        ns = runpy.run_path(str(_BENCHMARK))
        workload = ns["WorkloadGenerator"]
        cli = [
            str(_BENCHMARK),
            "--api-format",
            "openai",
            "--model",
            "served-model",
            "--num-clients",
            "1",
            "--num-rounds",
            "2",
            "--request-length",
            "16",
            "--output-length",
            "8",
            "--disable-random-sample",
            "--enable-round-barrier",
            "--seed",
            "7",
        ]
        with patch.object(sys, "argv", cli):
            args = ns["parse_args"]()
        rnd_state = random.getstate()
        np_state = np.random.get_state()
        self.addCleanup(random.setstate, rnd_state)
        self.addCleanup(np.random.set_state, np_state)
        random.seed(args.seed)
        np.random.seed(args.seed)
        tokenizer = SimpleNamespace(vocab_size=1000, decode=lambda ids: "sample")
        with patch.dict(
            workload.__init__.__globals__, {"get_tokenizer": lambda _: tokenizer}
        ):
            gen = workload(args)
        self.addCleanup(gen.pbar.close)
        client_id, _ = gen.ready_queue.pop()

        class FiniteResponseQueue(queue.Queue):
            def get(self, block=True, timeout=None):
                try:
                    return super().get(block=False)
                except queue.Empty:
                    gen.pbar.n = gen.pbar.total
                    raise

        gen.response_queue = FiniteResponseQueue()
        gen.response_queue.put(
            (
                client_id,
                SimpleNamespace(
                    success=True,
                    generated_text="model result",
                    ttft=0.1,
                    tpot=None,
                    itl=[],
                    latency=0.2,
                    prompt_len=16,
                    cached_tokens=0,
                    generated_len=1,
                ),
            )
        )
        app = FastAPI()
        completed = []

        @app.post("/v1/chat/completions")
        def complete(body: ChatCompletionRequest):
            completed.append(body.model)
            return {"ok": True}

        statuses = []
        with TestClient(app) as client:

            def post(url, json, timeout):
                result = client.post(url, json=json)
                statuses.append(result.status_code)
                return result

            with (
                patch.object(ns["requests"], "post", side_effect=post),
                patch.object(ns["time"], "sleep"),
            ):
                gen.response_handler()

        self.assertEqual(statuses, [200])
        self.assertEqual(completed, ["served-model"])
        follow_up_client, _ = gen.ready_queue.pop()
        self.assertEqual(follow_up_client, client_id)


if __name__ == "__main__":
    unittest.main()
