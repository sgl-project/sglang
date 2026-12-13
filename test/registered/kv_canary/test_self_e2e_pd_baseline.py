from __future__ import annotations

import json
import statistics
import unittest
import uuid

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kv_canary.pd_fixture import _SHORT_PROMPT_BODY, CanaryPDFixture
from sglang.test.kv_canary.utils import post_parallel_generate

register_cuda_ci(est_time=220, stage="extra-a", runner_config="2-gpu-large")
register_amd_ci(est_time=270, stage="extra-a", runner_config="2-gpu-large-amd")


class TestPDBaselineMha(CanaryPDFixture):
    model_mode = "mha"

    def test_clean_pd_run_produces_no_canary_violation_on_either_side(self) -> None:
        self.send_parallel_short_requests(n=4)
        self.assert_no_violation(side="prefill")
        self.assert_no_violation(side="decode")


class TestPDBaselineSwa(CanaryPDFixture):
    model_mode = "swa"

    def test_clean_pd_run_produces_no_canary_violation_on_either_side(self) -> None:
        self.send_parallel_short_requests(n=4)
        self.assert_no_violation(side="prefill")
        self.assert_no_violation(side="decode")


# At its default memory fraction a PD decode leaves the one-layer hybrid too
# little room beside its recurrent state, with the canary off as well.
_HYBRID_PD_ARGS = (*CanaryPDFixture.extra_server_args, "--mem-fraction-static", "0.8")


class TestPDBaselineHybridLinear(CanaryPDFixture):
    """The full-attention band rides PD beside the hybrid's state components. The
    prefill's warmup sends an image, whose forward rewrites its input ids in place."""

    model_mode = "hybrid_linear"
    extra_server_args = _HYBRID_PD_ARGS

    def test_clean_pd_run_produces_no_canary_violation_on_either_side(self) -> None:
        self.send_parallel_short_requests(n=4)
        self.assert_no_violation(side="prefill")
        self.assert_no_violation(side="decode")


class TestPDBaselineEagle(CanaryPDFixture):
    """An EAGLE draft's label rows ride after the target's in one component, and
    the decode's draft forwards check them; a fake-transfer warmup request has
    its draft rows stamped as the prefill's draft would write them."""

    model_mode = "eagle_mock"

    def test_clean_pd_run_produces_no_canary_violation_on_either_side(self) -> None:
        self.send_parallel_short_requests(n=4)
        self.assert_no_violation(side="prefill")
        self.assert_no_violation(side="decode")


class TestPDRetractionMha(CanaryPDFixture):
    model_mode = "mha"
    extra_decode_env = {"SGLANG_TEST_RETRACT": "true"}

    def test_retracted_requests_resume_without_canary_violation(self) -> None:
        """A PD decode retraction backs KV up and restores it into new slots; the
        labels of those slots must follow, or the next forward reports the prefix."""
        results = self.send_parallel_short_requests(n=4, distinct_prompts=True)
        num_retractions = sum(
            json.loads(result["body"])["meta_info"]["num_retractions"]
            for result in results
        )
        self.assertGreater(num_retractions, 0)
        self.assert_no_violation(side="decode")


class TestPDRetractionHybridLinear(TestPDRetractionMha):
    """The hybrid's backup wraps its KV sub-pool's copy, which carries the labels."""

    model_mode = "hybrid_linear"
    extra_server_args = _HYBRID_PD_ARGS


class TestPDRetractionEagle(CanaryPDFixture):
    """An EAGLE draft keeps its own KV pool on the target's slots. A PD decode
    retraction backs it up beside the target's and restores both into the
    request's new slots, and the canary's labels follow each pool: restored
    requests report nothing on either band, and draft as well as requests no
    retraction touched."""

    model_mode = "eagle_mock"
    extra_decode_env = {"SGLANG_TEST_RETRACT": "true"}

    _MAX_NEW_TOKENS = 128
    # A retracted request's acceptance length against its unretracted run.
    _ACCEPT_LENGTH_TOLERANCE = 0.05

    def _generate(self, prompts: list[str]) -> list[dict]:
        results = post_parallel_generate(
            url=self.lb_url + "/generate",
            prompts=prompts,
            max_new_tokens=self._MAX_NEW_TOKENS,
            timeout=120.0,
            ignore_eos=True,
        )
        for result in results:
            self.assertEqual(result.get("status_code"), 200, result)
        return [json.loads(result["body"])["meta_info"] for result in results]

    def test_retracted_requests_resume_with_their_draft_kv(self) -> None:
        nonce = uuid.uuid4().hex[:8]
        prompts = [f"{i} {nonce} {_SHORT_PROMPT_BODY}" for i in range(4)]
        # retract_decode always keeps one request, so a request alone never
        # retracts: each prompt's control run.
        control = [self._generate([prompt])[0] for prompt in prompts]
        self.assertEqual([info["num_retractions"] for info in control], [0] * 4)
        retracted = self._generate(prompts)
        num_retractions = [info["num_retractions"] for info in retracted]
        self.assertGreater(sum(num_retractions), 0)
        self.assert_no_violation(side="decode")

        pairs = [
            (info["spec_accept_length"], unretracted["spec_accept_length"])
            for info, unretracted in zip(retracted, control)
            if info["num_retractions"] > 0
        ]
        print(
            f"[TestPDRetractionEagle] num_retractions={num_retractions} "
            f"accept_length (retracted, control)={pairs}"
        )
        retracted_mean = statistics.mean(length for length, _ in pairs)
        control_mean = statistics.mean(length for _, length in pairs)
        self.assertGreaterEqual(
            retracted_mean, control_mean * (1 - self._ACCEPT_LENGTH_TOLERANCE)
        )


if __name__ == "__main__":
    unittest.main()
