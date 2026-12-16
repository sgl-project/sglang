"""Single-GPU integration tests for Adaptive Speculative Decoding with NGRAM.

Covers:
- Overlap mode (Spec V2 default) and non-overlap mode (--disable-overlap-schedule)
- CUDA graphs enabled across multi-tier switches (including steps == 0 bypass)
- Corpus warmness across 0 -> nonzero transitions
- Exact greedy token parity vs non-speculative decode
- /server_info and Prometheus gauge reporting
"""

import json
import os
import tempfile
import unittest

import requests

from sglang.srt.utils import is_hip, kill_process_tree
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST_QWEN,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=180, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=240, suite="extra-a-test-1-gpu-large-amd")

HIGH_ACCEPT_PROMPT = (
    "Repeat the following sentence verbatim 20 times without changing a single word:\n"
    "The quick brown fox jumps over the lazy dog near the quiet river bank.\n"
    "The quick brown fox jumps over the lazy dog near the quiet river bank.\n"
)

LOW_ACCEPT_PROMPT = (
    "Compose an original poem with unusual imagery about deep-sea bioluminescent "
    "creatures discovering an ancient sunken clockwork observatory. Avoid repeating phrases."
)

WARM_CORPUS_PROMPT = (
    "Repeat the following code identifier list verbatim 15 times:\n"
    "alpha_omega_7731 beta_sigma_9942 gamma_delta_4418 epsilon_zeta_8825\n"
    "alpha_omega_7731 beta_sigma_9942 gamma_delta_4418 epsilon_zeta_8825\n"
)

PARITY_PROMPTS = [
    "Count from 1 to 40 separated by commas: 1, 2, 3,",
    HIGH_ACCEPT_PROMPT,
    "Write a Python function `def fib(n):` that returns the nth Fibonacci number using iteration.",
]

MAX_SWITCH_ATTEMPTS = 5


def _generate(base_url: str, prompt, max_new_tokens: int = 64) -> dict:
    is_batch = isinstance(prompt, list)
    sampling = {
        "temperature": 0,
        "max_new_tokens": max_new_tokens,
        "ignore_eos": True,
    }
    payload = {
        "text": prompt,
        "sampling_params": [sampling] * len(prompt) if is_batch else sampling,
    }
    resp = requests.post(base_url + "/generate", json=payload, timeout=180)
    if resp.status_code != 200:
        raise AssertionError(f"/generate failed ({resp.status_code}): {resp.text}")
    return resp.json()


def _get_internal_state(base_url: str) -> dict:
    resp = requests.get(base_url + "/server_info", timeout=30)
    if resp.status_code != 200:
        raise AssertionError(f"/server_info failed ({resp.status_code}): {resp.text}")
    return resp.json()["internal_states"][0]


def _scrape_metric(base_url: str, name: str) -> float | None:
    text = requests.get(base_url + "/metrics", timeout=30).text
    for line in text.splitlines():
        if line.startswith("#") or not line.startswith(name):
            continue
        rest = line[len(name) :]
        if rest and rest[0] not in "{ ":
            continue
        return float(line.rsplit(" ", 1)[1])
    return None


class _AdaptiveNgramServerMixin:
    model = DEFAULT_SMALL_MODEL_NAME_FOR_TEST_QWEN
    base_url = DEFAULT_URL_FOR_TEST
    attention_backend = "triton"
    extra_server_args: list[str] = []

    @classmethod
    def _launch(cls, other_args: list[str]):
        cls.server_log = tempfile.NamedTemporaryFile("w", suffix=".log", delete=False)
        try:
            cls.process = popen_launch_server(
                cls.model,
                cls.base_url,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                other_args=other_args,
                return_stdout_stderr=(cls.server_log, cls.server_log),
            )
        except Exception:
            cls.server_log.close()
            os.unlink(cls.server_log.name)
            raise

    @classmethod
    def _stop(cls):
        if hasattr(cls, "process") and cls.process is not None:
            kill_process_tree(cls.process.pid)
            cls.process = None
        if hasattr(cls, "server_log") and cls.server_log is not None:
            cls.server_log.close()
            if os.path.exists(cls.server_log.name):
                os.unlink(cls.server_log.name)
            cls.server_log = None


class TestAdaptiveNgramOverlapServer(_AdaptiveNgramServerMixin, CustomTestCase):
    """Adaptive NGRAM in default overlap (V2) mode with CUDA graphs enabled."""

    @classmethod
    def setUpClass(cls):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(
                {
                    "1": {
                        "candidate_steps": [1, 3, 7],
                        "ema_alpha": 1.0,
                        "warmup_batches": 1,
                        "update_interval": 1,
                        "up_hysteresis": 0.0,
                        "down_hysteresis": 0.0,
                    },
                    "8": {
                        "candidate_steps": [0],
                        "warmup_batches": 0,
                    },
                },
                f,
            )
            cls.adaptive_config_path = f.name

        try:
            cls._launch(
                [
                    "--trust-remote-code",
                    "--dtype",
                    "bfloat16",
                    "--attention-backend",
                    cls.attention_backend,
                    "--cuda-graph-max-bs-decode",
                    "16",
                    "--max-running-requests",
                    "32",
                    "--speculative-algorithm",
                    "NGRAM",
                    "--speculative-num-steps",
                    "3",
                    "--speculative-adaptive",
                    "--speculative-adaptive-config",
                    cls.adaptive_config_path,
                    "--enable-metrics",
                    "--decode-log-interval",
                    "1",
                    "--skip-server-warmup",
                    "--mem-fraction-static",
                    "0.7",
                    *cls.extra_server_args,
                ]
            )
        except Exception:
            os.unlink(cls.adaptive_config_path)
            raise

    @classmethod
    def tearDownClass(cls):
        cls._stop()
        if os.path.exists(cls.adaptive_config_path):
            os.unlink(cls.adaptive_config_path)

    def _drive_upshift(self, target_steps: int) -> dict:
        state = _get_internal_state(self.base_url)
        for _ in range(MAX_SWITCH_ATTEMPTS):
            _generate(self.base_url, HIGH_ACCEPT_PROMPT, max_new_tokens=96)
            state = _get_internal_state(self.base_url)
            if state["speculative_num_steps"] >= target_steps:
                return state
        return state

    def _drive_downshift(self) -> bool:
        log_start = os.path.getsize(self.server_log.name)
        for _ in range(MAX_SWITCH_ATTEMPTS):
            _generate(self.base_url, LOW_ACCEPT_PROMPT, max_new_tokens=96)
            with open(self.server_log.name) as f:
                f.seek(log_start)
                content = f.read()
                if "steps 7 ->" in content or "steps 3 -> 1" in content:
                    return True
        return False

    def test_upshift_downshift_and_metrics(self):
        state = self._drive_upshift(target_steps=7)
        self.assertEqual(
            state["speculative_num_steps"], 7, f"Never upshifted to 7: {state}"
        )
        self.assertEqual(state["speculative_num_draft_tokens"], 8)

        steps_gauge = _scrape_metric(self.base_url, "sglang:spec_num_steps")
        draft_gauge = _scrape_metric(self.base_url, "sglang:spec_num_draft_tokens")
        self.assertIn(steps_gauge, {1.0, 3.0, 7.0})
        self.assertIn(draft_gauge, {2.0, 4.0, 8.0})

        self.assertTrue(self._drive_downshift(), "Never downshifted on low-accept text")

        # Upshift again to ensure repeated round-trips remain stable.
        state = self._drive_upshift(target_steps=7)
        self.assertEqual(state["speculative_num_steps"], 7)

    def test_zero_step_bypass_keeps_corpus_warm(self):
        # Phase 1: BS=1 runs speculative decode.
        res1 = _generate(self.base_url, HIGH_ACCEPT_PROMPT, max_new_tokens=64)
        self.assertGreater(
            _get_internal_state(self.base_url)["speculative_num_steps"], 0
        )
        self.assertGreater(res1["meta_info"].get("spec_accept_rate", 0.0), 0.0)

        # Phase 2: BS=10 routes into slot "8" -> steps=0 (plain-decode bypass).
        # Generates tokens for a novel pattern while at steps=0 to warm the trie.
        res_batch = _generate(
            self.base_url, [WARM_CORPUS_PROMPT] * 10, max_new_tokens=64
        )
        self.assertEqual(len(res_batch), 10)
        state_zero = _get_internal_state(self.base_url)
        self.assertEqual(
            state_zero["speculative_num_steps"],
            0,
            f"Expected BS>=8 to activate steps=0, got {state_zero}",
        )
        self.assertEqual(state_zero["speculative_num_draft_tokens"], 1)

        # Phase 3: BS=1 transitions 0 -> nonzero and immediately benefits from the
        # warm corpus populated during Phase 2.
        res3 = _generate(self.base_url, WARM_CORPUS_PROMPT, max_new_tokens=64)
        state_back = _get_internal_state(self.base_url)
        self.assertGreater(
            state_back["speculative_num_steps"],
            0,
            f"Expected BS=1 to return to steps>0, got {state_back}",
        )
        self.assertGreater(
            res3["meta_info"].get("spec_accept_rate", 0.0),
            0.3,
            f"Expected warm corpus acceptance after 0 -> nonzero switch: {res3['meta_info']}",
        )


class TestAdaptiveNgramParityAndNoOverlap(CustomTestCase):
    """Exact greedy parity vs non-speculative decode in both overlap and non-overlap modes."""

    model = DEFAULT_SMALL_MODEL_NAME_FOR_TEST_QWEN
    base_url = DEFAULT_URL_FOR_TEST

    def _run_server_and_collect(self, extra_args: list[str], adaptive_cfg: dict | None):
        cfg_path = None
        if adaptive_cfg is not None:
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                json.dump(adaptive_cfg, f)
                cfg_path = f.name

        args = [
            "--trust-remote-code",
            "--dtype",
            "bfloat16",
            "--attention-backend",
            "triton" if is_hip() else "flashinfer",
            "--cuda-graph-max-bs-decode",
            "16",
            "--max-running-requests",
            "32",
            "--skip-server-warmup",
            "--mem-fraction-static",
            "0.7",
            *extra_args,
        ]
        if cfg_path is not None:
            args.extend(["--speculative-adaptive-config", cfg_path])

        proc = popen_launch_server(
            self.model,
            self.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=args,
        )
        try:
            outputs = []
            # Single-request prompts (BS=1) + batch prompt (BS=6 -> triggers steps=0).
            for prompt in PARITY_PROMPTS:
                outputs.append(_generate(self.base_url, prompt, max_new_tokens=48)["text"])
            batch_res = _generate(
                self.base_url, [PARITY_PROMPTS[0]] * 6, max_new_tokens=48
            )
            outputs.append([r["text"] for r in batch_res])
            # Post-zero-step single prompt (transitions 0 -> nonzero).
            outputs.append(
                _generate(self.base_url, PARITY_PROMPTS[1], max_new_tokens=48)["text"]
            )
            final_state = _get_internal_state(self.base_url)
            return outputs, final_state
        finally:
            kill_process_tree(proc.pid)
            if cfg_path is not None and os.path.exists(cfg_path):
                os.unlink(cfg_path)

    def test_greedy_parity_overlap_and_no_overlap(self):
        adaptive_cfg = {
            "1": {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 1,
                "update_interval": 1,
                "up_hysteresis": 0.0,
                "down_hysteresis": 0.0,
            },
            "4": {"candidate_steps": [0], "warmup_batches": 0},
        }

        baseline_outputs, _ = self._run_server_and_collect([], adaptive_cfg=None)

        ngram_args = [
            "--speculative-algorithm",
            "NGRAM",
            "--speculative-num-draft-tokens",
            "4",
            "--speculative-adaptive",
        ]
        overlap_outputs, overlap_state = self._run_server_and_collect(
            ngram_args, adaptive_cfg=adaptive_cfg
        )
        self.assertEqual(overlap_outputs, baseline_outputs)
        self.assertGreater(overlap_state["speculative_num_steps"], 0)

        no_overlap_outputs, no_overlap_state = self._run_server_and_collect(
            ngram_args + ["--disable-overlap-schedule"], adaptive_cfg=adaptive_cfg
        )
        self.assertEqual(no_overlap_outputs, baseline_outputs)
        self.assertGreater(no_overlap_state["speculative_num_steps"], 0)


if __name__ == "__main__":
    unittest.main()
