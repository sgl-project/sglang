"""Canary cases whose kernels need Blackwell.

Pool families the canary serves: an HND pool, which trtllm_mha reads, and a DSA
pool. Each runs clean under ``--kv-canary raise`` with every covered byte
fingerprinted, with dummy weights and the token oracle; a byte flipped in a DSA
token's rows is reported."""

from __future__ import annotations

import io
import os
import re
import tempfile
import time
import unittest
from pathlib import Path

import requests

from sglang.srt.kv_canary.perturb.config import TargetGroupKind
from sglang.srt.utils import is_sm100_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kv_canary import read_fence_probe
from sglang.test.kv_canary.e2e_base import CapturedServerE2EBase
from sglang.test.mock_model.perturb_e2e_base import MockModelPerturbE2EBase
from sglang.test.mock_model.utils import (
    MOCK_DSA_MODEL_ARGS,
    MOCK_DSA_MODEL_PATH,
    MOCK_MODEL_PATH,
    MockModelBenchResult,
    mock_model_server_env,
    run_mock_model_bench_server_traffic,
)
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=800, stage="extra-b", runner_config="4-gpu-b200")

# Fingerprint every byte of the rows the labels cover.
_ALL_REAL_DATA = ("--kv-canary-real-data", "all")
_PROTECTED_TOKENS = re.compile(
    r"\[canary\] runner=target step=\d+ protected_tokens=(\d+)"
)
_PREFILL_GRAPH = re.compile(r"Prefill batch.*?cuda graph: (True|False)")


def _assert_rows_were_checked(result: MockModelBenchResult) -> None:
    counts = [int(count) for count in _PROTECTED_TOKENS.findall(result.log_text)]
    if not counts or max(counts) == 0:
        raise AssertionError(f"The canary checked no rows.\n{result.log_tail()}")


@unittest.skipUnless(is_sm100_supported(), "trtllm_mha and DSA need SM100 kernels")
class TestE2EFamiliesB200(CustomTestCase):
    def test_hnd_pool_runs_clean(self) -> None:
        """A token's K is one segment per head of its page."""
        _assert_rows_were_checked(
            run_mock_model_bench_server_traffic(
                extra_server_args=[
                    "--attention-backend",
                    "trtllm_mha",
                    *_ALL_REAL_DATA,
                ],
                extra_env={"SGLANG_USE_HND_KVCACHE": "1"},
            )
        )

    def test_dsa_pool_runs_clean(self) -> None:
        """A token's latent row and its index key, folded into one fingerprint."""
        _assert_rows_were_checked(
            run_mock_model_bench_server_traffic(
                model_path=MOCK_DSA_MODEL_PATH,
                extra_server_args=[*MOCK_DSA_MODEL_ARGS, *_ALL_REAL_DATA],
            )
        )


@unittest.skipUnless(is_sm100_supported(), "DSA needs SM100 kernels")
class TestPerturbRealKvUsedDsa(MockModelPerturbE2EBase):
    """A byte flipped in a cached DSA token's latent row or index key is
    reported when the token is read again."""

    model_path = MOCK_DSA_MODEL_PATH
    extra_server_args = ("--skip-server-warmup", *MOCK_DSA_MODEL_ARGS, *_ALL_REAL_DATA)
    extra_env = {
        "SGLANG_KV_CANARY_PERTURB_REAL_KV_USED_PROB": "0.1",
        "SGLANG_KV_CANARY_PERTURB_TARGET_GROUP": str(TargetGroupKind.FULL),
        "SGLANG_KV_CANARY_PERTURB_WARMUP_STEPS": "0",
    }

    def test_a_flipped_byte_is_reported(self) -> None:
        self.send_parallel_requests(n=4, timeout=120.0)
        self.assert_log_contains("kv_canary perturb real_kv_used: group=FULL")
        self.assert_per_forward_violation_reported(
            fail_reason="verify_real_kv_hash", target_group=TargetGroupKind.FULL
        )


@unittest.skipUnless(is_sm100_supported(), "trtllm_mha needs SM100 kernels")
class TestTrtllmMhaPrefillGraphReadFence(CapturedServerE2EBase):
    """Breakable prefill CUDA graphs on TRT-LLM MHA under ``--kv-canary raise`` with
    the read-fence probe giving away request rows at the pre-replay event."""

    @classmethod
    def setUpClass(cls) -> None:
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.arm_file = Path(directory.name) / "armed"
        env = mock_model_server_env(token_check_enabled=True)
        env["SGLANG_KV_CANARY_STATS_PRINT_EVERY_N_STEPS"] = "1"
        env["SGLANG_TEST_READ_FENCE_PROBE_ARM_FILE"] = str(cls.arm_file)
        env["PYTHONPATH"] = os.pathsep.join(
            path
            for path in (read_fence_probe.INJECT_DIR, os.environ.get("PYTHONPATH"))
            if path
        )
        cls._stdout_buf = io.StringIO()
        cls._stderr_buf = io.StringIO()
        cls.process = popen_launch_server(
            MOCK_MODEL_PATH,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--sampling-backend",
                "token_oracle",
                "--kv-canary",
                "raise",
                "--attention-backend",
                "trtllm_mha",
                "--cuda-graph-backend-prefill",
                "breakable",
                "--cuda-graph-bs-prefill",
                "256",
                "512",
                "1024",
            ],
            env=env,
            return_stdout_stderr=(cls._stdout_buf, cls._stderr_buf),
        )

    def _generate(self, input_ids: list[int], **request) -> dict:
        response = requests.post(
            self.base_url + "/generate",
            json={"input_ids": input_ids, **request},
            timeout=120,
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["meta_info"]

    def _run_pass(self, *, arm_cached_extension: bool = False) -> dict:
        response = requests.post(
            self.base_url + "/flush_cache", params={"timeout": 30}, timeout=60
        )
        self.assertEqual(response.status_code, 200, response.text)
        prompt = list(range(1000, 1700))
        extended = prompt + list(range(2000, 2150))
        self._generate(prompt, sampling_params={"max_new_tokens": 16})
        if arm_cached_extension:
            self.arm_file.touch()
        try:
            meta_info = self._generate(
                extended,
                sampling_params={"max_new_tokens": 0},
                return_logprob=True,
                logprob_start_len=len(prompt),
            )
        finally:
            self.arm_file.unlink(missing_ok=True)
        # Reuse the cached prefix and drain the delayed statistics.
        self._generate(extended, sampling_params={"max_new_tokens": 16})
        return meta_info

    def test_prefill_publishes_before_replay_and_runs_clean(self) -> None:
        reference = self._run_pass(arm_cached_extension=False)
        self.assertNotIn(read_fence_probe.MARKER, self._captured_log_text())
        given_away = self._run_pass(arm_cached_extension=True)
        deadline = time.monotonic() + 10
        while not read_fence_probe.check_cached_extension(self._captured_log_text()):
            if time.monotonic() >= deadline:
                self.fail(
                    f"Missing probe or target statistics\n{self._captured_log_text()[-2000:]}"
                )
            time.sleep(0.1)

        self.assertGreater(given_away["cached_tokens"], 0)
        self.assertEqual(reference["cached_tokens"], given_away["cached_tokens"])
        ref_lps = [tuple(lp[:2]) for lp in reference["input_token_logprobs"]]
        probed_lps = [tuple(lp[:2]) for lp in given_away["input_token_logprobs"]]
        self.assertGreaterEqual(sum(lp is not None for lp, _ in ref_lps), 100)
        self.assertEqual(ref_lps, probed_lps)

        self.assert_log_contains(
            "Prefill shared-read-done fastpath active (TRTLLMHAAttnBackend)"
        )
        log = self._captured_log_text()
        graphs = _PREFILL_GRAPH.findall(log)
        self.assertGreaterEqual(len(graphs), 6, log[-2000:])  # Three prefills per pass.
        self.assertEqual(set(graphs), {"True"}, log[-2000:])


if __name__ == "__main__":
    unittest.main()
