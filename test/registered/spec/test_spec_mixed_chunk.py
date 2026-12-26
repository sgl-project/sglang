"""Mixed chunk prefill x speculative decoding, overlap scheduler (fast base-b guard).

One cell per supported algorithm (DFLASH, DSPARK). Inside a mixed
step every running request degrades to a 1-token extend of its pending
bonus token and drafting resumes the next decode step; under overlap the
tail state is late-bound at forward entry. Regression guards for the
bring-up failure modes: tail rows dropped from attention metadata (the
spec seq_lens convention zeroed the tail's qo len - a hard crash on
flashinfer, silent kv-span truncation elsewhere), unwritten relay rows
read as tail inputs, and stale schedule-time tail state under overlap.
Chunked prefill is set small so prompts span multiple chunks and
mixing actually engages.

Full 200-question GSM8K accuracy runs live in
test_spec_mixed_chunk_accuracy.py (extra-a).
"""

import unittest
from concurrent.futures import ThreadPoolExecutor

import requests

from sglang.srt.environ import envs
from sglang.srt.utils import is_sm100_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.sampling_penalty_kit import PenalizedEOSMixin
from sglang.test.test_utils import (
    DEFAULT_DRAFT_MODEL_DFLASH,
    DEFAULT_TARGET_MODEL_DFLASH,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=120, stage="base-b", runner_config="1-gpu-large")

DSPARK_TARGET_MODEL = "Qwen/Qwen3-14B"
DSPARK_DRAFT_MODEL = "deepseek-ai/dspark_qwen3_14b_block7"


class DFlashMixedChunkBase:
    """Shared DFLASH + mixed-chunk server fixture (imported by extra-a accuracy test)."""

    model = DEFAULT_TARGET_MODEL_DFLASH
    process = None

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        # The dflash draft config derives a shorter context than the target.
        with envs.SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN.override(True):
            cls.process = popen_launch_server(
                cls.model,
                cls.base_url,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                other_args=[
                    "--trust-remote-code",
                    "--speculative-algorithm",
                    "DFLASH",
                    "--speculative-draft-model-path",
                    DEFAULT_DRAFT_MODEL_DFLASH,
                    "--enable-mixed-chunk",
                    "--chunked-prefill-size",
                    "128",
                    "--mem-fraction-static",
                    "0.7",
                ],
            )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process)


class DSparkMixedChunkBase:
    """Shared DSPARK + mixed-chunk server fixture (imported by extra-a accuracy test)."""

    model = DSPARK_TARGET_MODEL
    process = None

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--trust-remote-code",
                "--attention-backend",
                "trtllm_mha" if is_sm100_supported() else "fa3",
                "--speculative-draft-attention-backend",
                "fa4" if is_sm100_supported() else "fa3",
                "--speculative-algorithm",
                "DSPARK",
                "--speculative-draft-model-path",
                DSPARK_DRAFT_MODEL,
                "--enable-mixed-chunk",
                "--chunked-prefill-size",
                "128",
                "--cuda-graph-max-bs-decode",
                "4",
                "--mem-fraction-static",
                "0.7",
                "--page-size",
                "1",
                "--cuda-graph-backend-prefill=disabled",
            ],
        )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process)


class MixedChunkSmokeMixin:
    """Fast deterministic mixed-chunk prefill+decode check with accept-length guard."""

    smoke_accept_length_thres = 1.5

    def test_mixed_chunk_concurrent_decode(self):
        requests.get(self.base_url + "/flush_cache", timeout=30)
        long_filler = "The quick brown fox jumps over the lazy dog. " * 35
        cases = [
            (
                "Continue the number sequence: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,",
                "11",
                48,
            ),
            (
                "Continue the number sequence: 10, 20, 30, 40, 50, 60,",
                "70",
                48,
            ),
            (
                f"Case A: {long_filler}\n"
                "Question: What is the capital of France?\nAnswer: Paris\n"
                "Question: What is the capital of Japan?\nAnswer:",
                "Tokyo",
                32,
            ),
            (
                f"Case B: {long_filler}\n"
                "Question: What is 2 + 2?\nAnswer: 4\n"
                "Question: What is 7 * 8?\nAnswer:",
                "56",
                32,
            ),
        ]

        def run_case(case):
            prompt, expected, max_new_tokens = case
            response = requests.post(
                self.base_url + "/generate",
                json={
                    "text": prompt,
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": max_new_tokens,
                    },
                },
                timeout=120,
            )
            response.raise_for_status()
            data = response.json()
            self.assertIn(expected, data["text"], data)
            meta = data["meta_info"]
            verify_ct = meta.get("spec_verify_ct", 0)
            self.assertGreater(meta["completion_tokens"], 0, data)
            self.assertGreater(verify_ct, 0, data)
            return meta["completion_tokens"], verify_ct

        with ThreadPoolExecutor(max_workers=len(cases)) as pool:
            results = list(pool.map(run_case, cases))

        total_tokens = sum(t for t, _ in results)
        total_verifies = sum(v for _, v in results)
        avg_accept = total_tokens / total_verifies
        print(f"mixed_chunk smoke avg_spec_accept_length={avg_accept:.4f}")
        self.assertGreater(avg_accept, self.smoke_accept_length_thres)


class TestDFlashMixedChunk(
    DFlashMixedChunkBase, MixedChunkSmokeMixin, PenalizedEOSMixin, CustomTestCase
):
    pass


class TestDSparkMixedChunk(
    DSparkMixedChunkBase, MixedChunkSmokeMixin, PenalizedEOSMixin, CustomTestCase
):
    pass


if __name__ == "__main__":
    unittest.main()
