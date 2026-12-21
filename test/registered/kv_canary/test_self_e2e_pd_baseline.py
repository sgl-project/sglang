from __future__ import annotations

import json
import unittest

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kv_canary.pd_fixture import CanaryPDFixture

register_cuda_ci(est_time=220, stage="extra-a", runner_config="2-gpu-large")
register_amd_ci(
    est_time=270,
    stage="extra-a",
    runner_config="2-gpu-large-amd",
    disabled="Static KV canary excludes ROCm in the first release (#57766)",
)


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


class TestPDRetractionEagle(TestPDRetractionMha):
    """Restore both the target and the draft with their original labels."""

    model_mode = "eagle_mock"


if __name__ == "__main__":
    unittest.main()
