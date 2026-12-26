from __future__ import annotations

import time
import unittest
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import ClassVar, Dict, List

import requests

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kv_canary.violation_log_utils import (
    assert_no_violation_in_log,
    token_counts_by_runner,
)
from sglang.test.mock_model.utils import (
    MOCK_MLA_MODEL_ARGS,
    MOCK_MLA_MODEL_PATH,
    MOCK_MODEL_PATH,
    mock_model_server_args,
    mock_model_server_env,
)
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
)

register_cuda_ci(est_time=160, stage="extra-a", runner_config="2-gpu-large")
register_amd_ci(
    est_time=165,
    stage="extra-a",
    runner_config="2-gpu-large-amd",
    disabled="Static KV canary excludes ROCm in the first release (#57766)",
)

# Keep decode graph replay enabled so the tests exercise captured canary checks.
_NUM_PROMPTS = 32
_INPUT_LEN = 6144
_OUTPUT_LEN = 1024


def _send_parallel_requests(
    base_url: str,
    *,
    n: int,
    max_new_tokens: int,
    timeout: float = 60.0,
    max_workers: int = 16,
) -> List[Dict[str, object]]:
    """Fire N /generate requests concurrently; return raw response dicts."""

    def _one(i: int) -> Dict[str, object]:
        payload = {
            "input_ids": _make_input_ids(seed=i, length=_INPUT_LEN),
            "sampling_params": {"max_new_tokens": max_new_tokens, "temperature": 0.0},
        }
        try:
            resp = requests.post(base_url + "/generate", json=payload, timeout=timeout)
            return {"index": i, "status_code": resp.status_code, "text": resp.text}
        except requests.exceptions.RequestException as exc:
            return {"index": i, "error": repr(exc)}

    results: List[Dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_one, i) for i in range(n)]
        for fut in as_completed(futures):
            results.append(fut.result())
    results.sort(key=lambda r: r["index"])
    return results


def _make_input_ids(*, seed: int, length: int) -> List[int]:
    return [((seed + i) % 2048) + 1 for i in range(length)]


class _MockModelPDBase(PDDisaggregationServerBase):
    """PD fixture for mock-model + canary e2e tests."""

    capture_per_side_logs = True
    model: ClassVar[str] = MOCK_MODEL_PATH
    extra_prefill_args: ClassVar[List[str]] = mock_model_server_args(
        "--skip-server-warmup"
    )
    extra_decode_args: ClassVar[List[str]] = mock_model_server_args(
        "--skip-server-warmup"
    )
    extra_prefill_env: ClassVar[Dict[str, str]] = {
        **mock_model_server_env(),
        "SGLANG_KV_CANARY_STATS_PRINT_EVERY_N_STEPS": "1",
    }
    extra_decode_env: ClassVar[Dict[str, str]] = mock_model_server_env()

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.launch_all()

    def assert_clean_transfer(self) -> None:
        results = _send_parallel_requests(
            self.lb_url,
            n=_NUM_PROMPTS,
            max_new_tokens=_OUTPUT_LEN,
            timeout=240.0,
            max_workers=_NUM_PROMPTS,
        )
        for result in results:
            self.assertEqual(result.get("status_code"), 200, result)

        time.sleep(2)
        for side, process, stdout, stderr in (
            (
                "prefill",
                self.process_prefill,
                self._prefill_stdout_buf,
                self._prefill_stderr_buf,
            ),
            (
                "decode",
                self.process_decode,
                self._decode_stdout_buf,
                self._decode_stderr_buf,
            ),
        ):
            self.assertIsNone(process.poll(), f"{side} server died")
            log = stdout.getvalue() + stderr.getvalue()
            assert_no_violation_in_log(log)
            # Even with warmup skipped, the health probe can protect a token.
            counter = "write_tokens" if side == "prefill" else "verify_tokens"
            counts = token_counts_by_runner(log, counter=counter).get("target", [])
            self.assertTrue(
                len(counts) >= 2 and counts[-1] > counts[0],
                f"{side} target {counter} did not increase: {counts}",
            )


class TestPdTransferCanaryClean(_MockModelPDBase, unittest.TestCase):
    """PD standard scenario + baseline canary (input-check, no real-KV checksum); no violation expected."""

    def test_pd_transfer_canary_clean(self) -> None:
        self.assert_clean_transfer()


class TestPdTransferCanaryCleanMla(TestPdTransferCanaryClean):
    """An MLA pool's label band rides PD as its own state component."""

    model: ClassVar[str] = MOCK_MLA_MODEL_PATH
    extra_prefill_args: ClassVar[List[str]] = mock_model_server_args(
        "--skip-server-warmup", *MOCK_MLA_MODEL_ARGS
    )
    # At its default memory fraction a PD decode leaves this two-layer model too
    # little room for its own warmup, with the canary off as well.
    extra_decode_args: ClassVar[List[str]] = mock_model_server_args(
        "--skip-server-warmup", *MOCK_MLA_MODEL_ARGS, "--mem-fraction-static", "0.8"
    )


@unittest.skipIf(
    is_hip(),
    "ROCm: PD full-real-data KV checksum intermittently trips a "
    "verify_real_kv_hash canary violation on the decode-side transferred prefix "
    "(see https://github.com/sgl-project/sglang/issues/28971).",
)
class TestPdTransferChecksumFullRealData(_MockModelPDBase, unittest.TestCase):
    """--kv-canary-real-data=all + sweep every step, no perturb, no violation."""

    extra_prefill_args: ClassVar[List[str]] = mock_model_server_args(
        "--skip-server-warmup",
        "--kv-canary-real-data",
        "all",
        "--kv-canary-sweep-interval",
        "1",
    )
    extra_decode_args: ClassVar[List[str]] = mock_model_server_args(
        "--skip-server-warmup",
        "--kv-canary-real-data",
        "all",
        "--kv-canary-sweep-interval",
        "1",
        "--disaggregation-decode-enable-radix-cache",
    )

    def test_pd_transfer_checksum_full_real_data(self) -> None:
        self.assert_clean_transfer()


if __name__ == "__main__":
    unittest.main()
