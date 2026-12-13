"""Canary cases whose kernels need Blackwell.

TRT-LLM MHA reads its request table before a full prefill CUDA graph replays,
and says so: with the canary on, a prefill publishes its read-done event before
the replay, once the canary has resolved the batch's rows.

Pool families the canary serves: an HND pool, which trtllm_mha reads, and a DSA
pool. Each runs clean under ``--kv-canary raise`` with every covered byte
fingerprinted, with dummy weights and the token oracle; a byte flipped in a DSA
token's rows is reported."""

from __future__ import annotations

import io
import os
import re
import shutil
import tempfile
import unittest
from typing import ClassVar, Optional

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

register_cuda_ci(est_time=920, stage="extra-b", runner_config="4-gpu-b200")

# A periodic canary stats line, with or without its runner's name.
_CANARY_STATS = re.compile(
    r"\[canary\] (?:runner=\S+ )?step=\d+ protected_tokens=(\d+) "
    r"sweep_passes=\d+ violations=(\d+)"
)
_PREFILL_GRAPH = re.compile(r"Prefill batch.*?cuda graph: (True|False)")
# Fingerprint every byte of the rows the labels cover.
_ALL_REAL_DATA = ("--kv-canary-real-data", "all")
_PROTECTED_TOKENS = re.compile(
    r"\[canary\] runner=target step=\d+ protected_tokens=(\d+)"
)


def _assert_rows_were_checked(result: MockModelBenchResult) -> None:
    counts = [int(count) for count in _PROTECTED_TOKENS.findall(result.log_text)]
    if not counts or max(counts) == 0:
        raise AssertionError(f"The canary checked no rows.\n{result.log_tail()}")


@unittest.skipUnless(is_sm100_supported(), "trtllm_mha needs SM100 kernels")
class TestTrtllmMhaFullPrefillGraphReadFence(CapturedServerE2EBase):
    """Full prefill CUDA graphs on TRT-LLM MHA, under ``--kv-canary raise`` with
    the token check on, and the mock model's real weights: with dummy ones
    attention barely moves the logits, so a prefill that read the wrong pages
    returned the same logprobs. The same requests run twice on one server,
    each pass from an empty cache: a prompt, which decodes; the same prompt
    extended, a radix prefix hit read for its input logprobs; and the extended
    prompt again, which decodes, so the canary reads out what the prefills
    before it found (it reads its violation log a step late). The first pass
    runs as it is; in the second, ``read_fence_probe`` gives each prefill's
    request rows away at its read-done event. The event is published before
    the replay, every prefill replays a graph, the canary checks rows and
    reports none, and the extended prompt's input logprobs are identical in
    both passes. (The mock's token-oracle sampler computes no output logprobs,
    and a decode step asked for them fails, so the compared request is
    prefill-only.)

    Red if TRT-LLM MHA stops building the metadata a full prefill graph replays
    (the capture fails and the server does not start) or stops declaring its
    pre-replay read end (no fastpath line); if the event is recorded before the
    canary resolves (the canary finds the rows given away, and the server
    raises); if attention reads the request table after the event, as a page
    table rebuilt after it would (the logprobs differ); or if the prefills stop
    replaying a graph or the canary stops checking them."""

    _arm_dir: ClassVar[Optional[str]] = None

    @classmethod
    def _arm_file(cls) -> str:
        return os.path.join(cls._arm_dir, "armed")

    @classmethod
    def setUpClass(cls) -> None:
        cls._arm_dir = tempfile.mkdtemp(prefix="read_fence_probe_")
        env = os.environ.copy()
        env.update(mock_model_server_env())
        env["SGLANG_KV_CANARY_ENABLE_VERIFY_TOKEN_ASSERT"] = "1"
        env["SGLANG_KV_CANARY_STATS_PRINT_EVERY_N_STEPS"] = "1"
        env["SGLANG_TEST_READ_FENCE_PROBE_ARM_FILE"] = cls._arm_file()
        env["PYTHONPATH"] = os.pathsep.join(
            path
            for path in (read_fence_probe.INJECT_DIR, env.get("PYTHONPATH"))
            if path
        )
        cls._stdout_buf = io.StringIO()
        cls._stderr_buf = io.StringIO()
        cls.process = popen_launch_server(
            MOCK_MODEL_PATH,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            # The mock model's server arguments, real weights instead of dummy.
            other_args=[
                "--sampling-backend",
                "token_oracle",
                "--kv-canary",
                "raise",
                "--attention-backend",
                "trtllm_mha",
                "--cuda-graph-backend-prefill",
                "full",
            ],
            env=env,
            return_stdout_stderr=(cls._stdout_buf, cls._stderr_buf),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        super().tearDownClass()
        if cls._arm_dir is not None:
            shutil.rmtree(cls._arm_dir, ignore_errors=True)

    def _generate(self, input_ids: list[int], **request) -> dict:
        response = requests.post(
            self.base_url + "/generate",
            json={"input_ids": input_ids, **request},
            timeout=120,
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["meta_info"]

    def _run_pass(self) -> dict:
        """From an empty cache: the prompt; the prompt extended, whose meta info
        this returns; the extended prompt again, which decodes."""
        response = requests.post(
            self.base_url + "/flush_cache", params={"timeout": 30}, timeout=60
        )
        self.assertEqual(response.status_code, 200, response.text)
        prompt = list(range(1000, 1700))
        extended = prompt + list(range(2000, 2150))
        self._generate(prompt, sampling_params={"max_new_tokens": 16})
        meta_info = self._generate(
            extended,
            sampling_params={"max_new_tokens": 0},
            return_logprob=True,
            logprob_start_len=len(prompt),
        )
        self._generate(extended, sampling_params={"max_new_tokens": 16})
        return meta_info

    def test_prefill_publishes_before_replay_and_runs_clean(self) -> None:
        reference = self._run_pass()
        # The probe has not touched a row yet: the reference is undisturbed.
        self.assertNotIn(read_fence_probe.MARKER, self._captured_log_text())
        open(self._arm_file(), "w").close()
        try:
            given_away = self._run_pass()
        finally:
            os.remove(self._arm_file())
        self.assert_log_contains(read_fence_probe.MARKER)

        self.assertGreater(given_away["cached_tokens"], 0)
        self.assertEqual(reference["cached_tokens"], given_away["cached_tokens"])
        ref_lps = [tuple(lp[:2]) for lp in reference["input_token_logprobs"]]
        probed_lps = [tuple(lp[:2]) for lp in given_away["input_token_logprobs"]]
        self.assertEqual(len(ref_lps), len(probed_lps))
        # Logprobs the replayed prefill computed, enough for a match to count.
        self.assertGreaterEqual(sum(lp is not None for lp, _ in ref_lps), 100)
        differ = [i for i, (a, b) in enumerate(zip(ref_lps, probed_lps)) if a != b]
        self.assertFalse(
            differ,
            f"{len(differ)} of {len(ref_lps)} input logprobs differ with the rows "
            f"given away, first at {differ[:3]}: "
            f"{[(ref_lps[i], probed_lps[i]) for i in differ[:3]]}",
        )

        self.assert_log_contains(
            "Prefill shared-read-done fastpath active (TRTLLMHAAttnBackend)"
        )
        log = self._captured_log_text()
        graphs = _PREFILL_GRAPH.findall(log)
        self.assertGreaterEqual(len(graphs), 6, log[-2000:])
        self.assertEqual(set(graphs), {"True"}, log[-2000:])
        stats = [(int(rows), int(found)) for rows, found in _CANARY_STATS.findall(log)]
        self.assertTrue(stats, log[-2000:])
        self.assertGreater(max(rows for rows, _ in stats), 0)
        self.assertEqual(sum(found for _, found in stats), 0)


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


if __name__ == "__main__":
    unittest.main()
