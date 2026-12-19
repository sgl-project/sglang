"""Pure full-attention pools preserve outputs and cached prefixes."""

import json
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

import requests

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=240, stage="extra-a", runner_config="1-gpu-small")


class TestUnifiedFullAttention(CustomTestCase):
    def _generate(self, suffix=()):
        response = requests.post(
            DEFAULT_URL_FOR_TEST + "/generate",
            json={
                "input_ids": [100 + i % 500 for i in range(256)] + list(suffix),
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": 16,
                    "ignore_eos": True,
                },
                "return_logprob": True,
            },
            timeout=120,
        )
        response.raise_for_status()
        return response.json()

    def _wait_for_reclaimed(self, since):
        """Wait for a fresh snapshot with no live requests or non-evictable KV."""
        deadline = time.monotonic() + 30
        while True:
            response = requests.get(DEFAULT_URL_FOR_TEST + "/v1/loads", timeout=30)
            response.raise_for_status()
            load = response.json()["loads"][0]
            if load["timestamp"] >= since and all(
                load[field] == 0
                for field in ("num_running_reqs", "num_waiting_reqs", "num_used_tokens")
            ):
                return
            self.assertLess(
                time.monotonic(), deadline, f"KV retirement pending: {load}"
            )
            time.sleep(0.05)

    def _flush_and_check_reclaimed(self):
        since = time.time()
        deadline = time.monotonic() + 30
        while True:
            response = requests.post(DEFAULT_URL_FOR_TEST + "/flush_cache", timeout=30)
            if response.status_code == 200:
                break
            self.assertLess(time.monotonic(), deadline, response.text)
            time.sleep(0.05)
        self._wait_for_reclaimed(since)

    def _pressure_and_reuse(self):
        """Evicted and cancelled KV must remain reusable across repeated cycles."""
        outputs = []
        for cycle in range(3):
            self._flush_and_check_reclaimed()
            cold = self._generate()
            for index in range(10):
                response = requests.post(
                    DEFAULT_URL_FOR_TEST + "/generate",
                    json={
                        "input_ids": [1000 + cycle * 20 + index] * 512,
                        "sampling_params": {"temperature": 0, "max_new_tokens": 4},
                    },
                    timeout=120,
                )
                response.raise_for_status()
            reused = self._generate()
            self.assertEqual(reused["meta_info"]["cached_tokens"], 0)
            self.assertEqual(cold["output_ids"], reused["output_ids"])
            outputs.extend((cold, reused))
            rid = f"full-attention-cancel-{cycle}"
            with requests.post(
                DEFAULT_URL_FOR_TEST + "/generate",
                json={
                    "rid": rid,
                    "input_ids": [100 + i % 500 for i in range(512)],
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": 1024,
                        "ignore_eos": True,
                    },
                    "stream": True,
                },
                stream=True,
                timeout=120,
            ) as response:
                response.raise_for_status()
                events = response.iter_lines(chunk_size=1)
                for line in events:
                    if line.startswith(b"data: ") and line != b"data: [DONE]":
                        event = json.loads(line[6:])
                        self.assertIsNone(event["meta_info"]["finish_reason"])
                        break
                else:
                    self.fail("No active generation event before cancellation")
                cancelled_since = time.time()
                aborted = requests.post(
                    DEFAULT_URL_FOR_TEST + "/abort_request",
                    json={"rid": rid},
                    timeout=30,
                )
                aborted.raise_for_status()
                for line in events:
                    if line.startswith(b"data: ") and line != b"data: [DONE]":
                        reason = json.loads(line[6:])["meta_info"]["finish_reason"]
                        if reason is not None:
                            self.assertEqual(reason["type"], "abort")
                            break
                else:
                    self.fail("Cancellation did not produce an abort result")
            self._wait_for_reclaimed(cancelled_since)
            recovered = self._generate()
            self.assertGreater(recovered["meta_info"]["cached_tokens"], 0)
            self.assertEqual(cold["output_ids"], recovered["output_ids"])
            outputs.append(recovered)
        self._flush_and_check_reclaimed()
        return outputs

    def _run_pool(self, model, unified):
        args = [
            "--attention-backend",
            "triton",
            "--max-total-tokens",
            "4096",
            "--context-length",
            "2048",
            "--max-running-requests",
            "8",
            "--random-seed",
            "42",
            "--cuda-graph-max-bs-decode",
            "8",
            "--cuda-graph-backend-prefill",
            "disabled",
        ]
        if unified:
            args.append("--enable-unified-memory")
        process = None
        try:
            process = popen_launch_server(
                model,
                DEFAULT_URL_FOR_TEST,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                other_args=args,
            )
            info = requests.get(DEFAULT_URL_FOR_TEST + "/server_info", timeout=30)
            info.raise_for_status()
            self.assertEqual(info.json()["max_total_num_tokens"], 4096)
            cold = self._generate()
            warm = self._generate()
            self.assertGreater(warm["meta_info"]["cached_tokens"], 0)
            self.assertEqual(cold["output_ids"], warm["output_ids"])
            with ThreadPoolExecutor(max_workers=4) as executor:
                branches = list(
                    executor.map(self._generate, ([501 + i] for i in range(4)))
                )
            response = requests.post(DEFAULT_URL_FOR_TEST + "/flush_cache", timeout=30)
            response.raise_for_status()
            recovered = self._generate()
            self.assertEqual(cold["output_ids"], recovered["output_ids"])
            return [cold, warm, *branches, recovered, *self._pressure_and_reuse()]
        finally:
            if process is not None:
                terminate_and_kill_process_tree(process)

    def test_fixed_pool_parity(self):
        # The MLA fixture uses full-size latent rows but random weights, not an accuracy model.
        for model in (
            DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
            "vllm/tiny-random-DeepseekV2ForCausalLM",
        ):
            with self.subTest(model=model):
                fixed = self._run_pool(model=model, unified=False)
                unified = self._run_pool(model=model, unified=True)
                for expected, actual in zip(fixed, unified):
                    self.assertEqual(expected["output_ids"], actual["output_ids"])
                    for left, right in zip(
                        expected["meta_info"]["output_token_logprobs"],
                        actual["meta_info"]["output_token_logprobs"],
                    ):
                        self.assertAlmostEqual(left[0], right[0], delta=0.02)


if __name__ == "__main__":
    unittest.main()
