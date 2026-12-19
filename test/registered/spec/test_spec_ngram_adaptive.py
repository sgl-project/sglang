"""Single-GPU integration tests for Adaptive Speculative Decoding with NGRAM."""

import contextlib
import json
import os
import tempfile
import unittest

import requests
import torch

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

# Deterministic continuation is not verbatim in the prompt so cold vs warm
# NgramCorpus acceptance distinguishes whether steps==0 warmed the trie.
WARM_CORPUS_PROMPT = (
    "List the squares of the integers from 11 to 40, one per line in the exact "
    "format 'n^2 = result', with no introduction or commentary:\n"
)

PARITY_PROMPTS = [
    "Continue counting strictly by 1 without spaces or commentary: 1,2,3,4,5,6,7,8,9,10,",
    HIGH_ACCEPT_PROMPT,
    "List the multiples of 10 from 10 to 300 separated by commas: 10, 20, 30,",
]

MAX_SWITCH_ATTEMPTS = 5


def _select_dtype() -> str:
    if is_hip() or (
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    ):
        return "bfloat16"
    return "float16"


def _generate(base_url: str, prompt, max_new_tokens: int = 64):
    sampling = {
        "temperature": 0,
        "max_new_tokens": max_new_tokens,
        "ignore_eos": True,
    }
    payload = {
        "text": prompt,
        "sampling_params": [sampling] * len(prompt)
        if isinstance(prompt, list)
        else sampling,
    }
    resp = requests.post(base_url + "/generate", json=payload, timeout=180)
    assert resp.status_code == 200, (
        f"/generate failed ({resp.status_code}): {resp.text}"
    )
    return resp.json()


def _get_internal_state(base_url: str) -> dict:
    resp = requests.get(base_url + "/server_info", timeout=30)
    assert resp.status_code == 200, (
        f"/server_info failed ({resp.status_code}): {resp.text}"
    )
    return resp.json()["internal_states"][0]


def _scrape_metric(base_url: str, name: str) -> float | None:
    for line in requests.get(base_url + "/metrics", timeout=30).text.splitlines():
        if line.startswith("#") or not line.startswith(name):
            continue
        rest = line[len(name) :]
        if not rest or rest[0] in "{ ":
            return float(line.rsplit(" ", 1)[1])
    return None


@contextlib.contextmanager
def _launch_server(
    extra_args: list[str],
    adaptive_cfg: dict | None = None,
    *,
    capture_log: bool = False,
):
    cfg_path = None
    log_file = None
    proc = None
    try:
        if adaptive_cfg is not None:
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                json.dump(adaptive_cfg, f)
                cfg_path = f.name
        if capture_log:
            log_file = tempfile.NamedTemporaryFile("w", suffix=".log", delete=False)

        args = [
            "--trust-remote-code",
            "--dtype",
            _select_dtype(),
            "--attention-backend",
            "triton",
            "--mem-fraction-static",
            "0.7",
            "--cuda-graph-max-bs-decode",
            "16",
            "--max-running-requests",
            "32",
            "--skip-server-warmup",
            *extra_args,
        ]
        if cfg_path is not None:
            args.extend(["--speculative-adaptive-config", cfg_path])

        proc = popen_launch_server(
            DEFAULT_SMALL_MODEL_NAME_FOR_TEST_QWEN,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=args,
            return_stdout_stderr=(log_file, log_file) if log_file is not None else None,
        )
        yield DEFAULT_URL_FOR_TEST, log_file.name if log_file is not None else None
    finally:
        if proc is not None:
            kill_process_tree(proc.pid)
        if log_file is not None:
            log_file.close()
            if os.path.exists(log_file.name):
                os.unlink(log_file.name)
        if cfg_path is not None and os.path.exists(cfg_path):
            os.unlink(cfg_path)


class TestAdaptiveNgramServer(CustomTestCase):
    """Adaptive NGRAM in overlap (V2) mode with CUDA graphs enabled."""

    @classmethod
    def setUpClass(cls):
        cls._ctx = _launch_server(
            [
                "--speculative-algorithm",
                "NGRAM",
                "--speculative-num-steps",
                "3",
                "--speculative-adaptive",
                "--enable-metrics",
                "--decode-log-interval",
                "1",
            ],
            adaptive_cfg={
                "1": {
                    "candidate_steps": [1, 3, 7],
                    "ema_alpha": 1.0,
                    "warmup_batches": 1,
                    "update_interval": 1,
                    "up_hysteresis": 0.0,
                    "down_hysteresis": 0.0,
                },
                "8": {"candidate_steps": [0], "warmup_batches": 0},
            },
            capture_log=True,
        )
        cls.base_url, cls.log_path = cls._ctx.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._ctx.__exit__(None, None, None)

    def _drive_upshift(self, target_steps: int) -> dict:
        state = _get_internal_state(self.base_url)
        for _ in range(MAX_SWITCH_ATTEMPTS):
            _generate(self.base_url, HIGH_ACCEPT_PROMPT, max_new_tokens=96)
            state = _get_internal_state(self.base_url)
            if state["speculative_num_steps"] >= target_steps:
                return state
        return state

    def _drive_downshift(self) -> bool:
        log_start = os.path.getsize(self.log_path)
        for _ in range(MAX_SWITCH_ATTEMPTS):
            _generate(self.base_url, LOW_ACCEPT_PROMPT, max_new_tokens=96)
            with open(self.log_path) as f:
                f.seek(log_start)
                content = f.read()
                if "steps 7 ->" in content or "steps 3 -> 1" in content:
                    return True
        return False

    def test_upshift_downshift_and_metrics(self):
        state = self._drive_upshift(target_steps=7)
        self.assertEqual(state["speculative_num_steps"], 7, f"No upshift: {state}")
        self.assertEqual(state["speculative_num_draft_tokens"], 8)
        self.assertIn(
            _scrape_metric(self.base_url, "sglang:spec_num_steps"), {1.0, 3.0, 7.0}
        )
        self.assertIn(
            _scrape_metric(self.base_url, "sglang:spec_num_draft_tokens"),
            {2.0, 4.0, 8.0},
        )
        self.assertTrue(self._drive_downshift(), "Never downshifted on low-accept text")
        self.assertEqual(
            self._drive_upshift(target_steps=7)["speculative_num_steps"], 7
        )

    def test_zero_step_bypass_keeps_corpus_warm(self):
        def _flush():
            resp = requests.post(
                self.base_url + "/flush_cache", params={"timeout": 5.0}, timeout=30
            )
            self.assertEqual(resp.status_code, 200, resp.text)

        # Cold BS=1 baseline
        _flush()
        res_cold = _generate(self.base_url, WARM_CORPUS_PROMPT, max_new_tokens=96)
        self.assertGreater(
            _get_internal_state(self.base_url)["speculative_num_steps"], 0
        )
        cold_rate = res_cold["meta_info"].get("spec_accept_rate", 0.0)

        # Flush, then BS=10 -> slot "8" -> steps=0 bypass must still warm NgramCorpus
        _flush()
        res_batch = _generate(
            self.base_url, [WARM_CORPUS_PROMPT] * 10, max_new_tokens=96
        )
        self.assertEqual(len(res_batch), 10)
        state_zero = _get_internal_state(self.base_url)
        self.assertEqual(state_zero["speculative_num_steps"], 0)
        self.assertEqual(state_zero["speculative_num_draft_tokens"], 1)

        # BS=1 transitions 0 -> nonzero with warm corpus acceptance and exact parity
        res_warm = _generate(self.base_url, WARM_CORPUS_PROMPT, max_new_tokens=96)
        self.assertGreater(
            _get_internal_state(self.base_url)["speculative_num_steps"], 0
        )
        warm_rate = res_warm["meta_info"].get("spec_accept_rate", 0.0)
        self.assertGreater(warm_rate, cold_rate + 0.15)
        self.assertGreater(warm_rate, 0.35)
        self.assertEqual(res_warm["text"], res_cold["text"])


class TestAdaptiveNgramParity(CustomTestCase):
    """Exact greedy parity vs non-speculative decode (including non-overlap mode)."""

    def _collect_outputs(self, base_url: str):
        outputs = [
            _generate(base_url, p, max_new_tokens=48)["text"] for p in PARITY_PROMPTS
        ]
        batch_res = _generate(base_url, [PARITY_PROMPTS[0]] * 6, max_new_tokens=48)
        outputs.append([r["text"] for r in batch_res])
        outputs.append(
            _generate(base_url, PARITY_PROMPTS[1], max_new_tokens=48)["text"]
        )
        return outputs, _get_internal_state(base_url)

    def test_greedy_parity_vs_non_spec_baseline(self):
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
        with _launch_server([]) as (base_url, _):
            baseline_outputs, _ = self._collect_outputs(base_url)
        with _launch_server(
            [
                "--speculative-algorithm",
                "NGRAM",
                "--speculative-num-draft-tokens",
                "4",
                "--speculative-adaptive",
                "--disable-overlap-schedule",
            ],
            adaptive_cfg=adaptive_cfg,
        ) as (base_url, _):
            ngram_outputs, final_state = self._collect_outputs(base_url)

        self.assertEqual(ngram_outputs, baseline_outputs)
        self.assertGreater(final_state["speculative_num_steps"], 0)


if __name__ == "__main__":
    unittest.main()
