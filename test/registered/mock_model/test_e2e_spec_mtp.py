"""Multi-token prediction (MTP) drafts under ``--kv-canary raise``, with dummy
weights and the token oracle. Each draft runner checks its own pool, so every
draft forward of every draft step must run inside that runner's bracket."""

from __future__ import annotations

import re
import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.mock_model.utils import (
    MOCK_MTP_MODEL_ARGS,
    MOCK_MTP_MODEL_PATH,
    MOCK_NEXTN_MODEL_ARGS,
    MOCK_NEXTN_MODEL_PATH,
    MockModelBenchResult,
    run_mock_model_bench_server_traffic,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=600, stage="extra-a", runner_config="1-gpu-large")

# Both models' cookbook setting: three draft steps of one token each.
_THREE_DRAFT_STEPS = (
    "--speculative-algorithm",
    "EAGLE",
    "--speculative-num-steps",
    "3",
    "--speculative-eagle-topk",
    "1",
    "--speculative-num-draft-tokens",
    "4",
)
# Pool sizing does not count the MTP steps' window pools, which on the two
# cut layers hold more KV than the target's own pool.
_MTP_POOL_CAP = ("--max-total-tokens", "300000")
_MTP_RUNNERS = ("target", "draft_step_0", "draft_step_1", "draft_step_2")


def _protected_tokens(result: MockModelBenchResult, *, runner: str) -> int:
    """The rows the runner's canary has checked, from its last periodic stats line."""
    counts = re.findall(
        rf"\[canary\] runner={runner} step=\d+ protected_tokens=(\d+)",
        result.log_text,
    )
    return int(counts[-1]) if counts else 0


class TestE2ESpeculativeMtp(CustomTestCase):
    def _assert_checked(self, result: MockModelBenchResult, *, runners) -> None:
        for runner in runners:
            self.assertGreater(_protected_tokens(result, runner=runner), 0, runner)

    def test_multi_layer_eagle_runs_clean(self) -> None:
        """MiMo-V2's three MTP layers draft one step each, on runners with
        their own window pools; the draft extends replay CUDA graphs."""
        result = run_mock_model_bench_server_traffic(
            model_path=MOCK_MTP_MODEL_PATH,
            extra_server_args=[
                *MOCK_MTP_MODEL_ARGS,
                *_THREE_DRAFT_STEPS,
                "--enable-multi-layer-eagle",
                *_MTP_POOL_CAP,
            ],
            input_check_enabled=False,
        )
        self._assert_checked(result, runners=_MTP_RUNNERS)

    def test_multi_layer_eagle_eager_rows_hold_the_next_token(self) -> None:
        """Eager draft extends, whose rows the token check compares with the
        request's tokens: step k's row p holds token p + k + 1, except the
        draft's own guesses at each window's end, which no forward writes
        again and whose labels record the token unknown. Prompts of 2,048
        tokens prefill whole: with chunked prefill the gate refuses the token
        check, since multi-layer EAGLE's last draft rows of a non-final chunk
        do not read the prompt past it yet (EAGLE's do since #26329)."""
        result = run_mock_model_bench_server_traffic(
            model_path=MOCK_MTP_MODEL_PATH,
            extra_server_args=[
                *MOCK_MTP_MODEL_ARGS,
                *_THREE_DRAFT_STEPS,
                "--enable-multi-layer-eagle",
                *_MTP_POOL_CAP,
                "--disable-decode-cuda-graph",
                "--chunked-prefill-size",
                "-1",
            ],
            input_check_enabled=False,
            token_check_enabled=True,
            num_prompts=8,
            random_input_len=2048,
            random_output_len=512,
        )
        self._assert_checked(result, runners=_MTP_RUNNERS)

    def test_nextn_draft_on_mla_runs_clean(self) -> None:
        """DeepSeek-V3's NextN layer drafts all three steps over its own MLA
        pool."""
        result = run_mock_model_bench_server_traffic(
            model_path=MOCK_NEXTN_MODEL_PATH,
            extra_server_args=[*MOCK_NEXTN_MODEL_ARGS, *_THREE_DRAFT_STEPS],
            input_check_enabled=False,
        )
        self._assert_checked(result, runners=("target", "draft"))


if __name__ == "__main__":
    unittest.main()
