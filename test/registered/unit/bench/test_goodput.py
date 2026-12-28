"""Regression tests for goodput TPOT SLOs when streaming usage is not reported."""

import inspect
import unittest

from sglang.benchmark.goodput import calculate_goodput
from sglang.benchmark.traffic_requests import RequestFuncOutput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

TPOT_SLO_MS = 10.0


class _WordTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


def _output(
    *,
    output_len,
    reported,
    text,
    ttft=0.100,
    latency=0.180,
    success=True,
    extra_texts=(),
):
    return RequestFuncOutput(
        generated_text=text,
        success=success,
        latency=latency,
        ttft=ttft,
        output_len=output_len,
        output_len_reported=reported,
        extra_generated_texts=list(extra_texts),
    )


def _goodput(outputs, slos, tokenizer=None):
    kwargs = {}
    # Keep the pre-fix signature callable so the failures below are behavioral.
    if "tokenizer" in inspect.signature(calculate_goodput).parameters:
        kwargs["tokenizer"] = tokenizer
    return calculate_goodput(outputs, slos, 1.0, **kwargs)


class TestGoodputUnreportedOutputLen(CustomTestCase):
    def test_unreported_usage_with_high_cap_does_not_pass_tpot_slo(self):
        # Three tokens at 100/140/180 ms: TPOT (180 - 100) / (3 - 1) = 40 ms.
        # The requested cap of 100 would give 80 / 99 < 1 ms and pass 10 ms.
        out = _output(output_len=100, reported=False, text="one two three")
        result = _goodput([out], {"tpot": TPOT_SLO_MS}, _WordTokenizer())
        self.assertEqual(result.slo_attainment, 0.0)
        self.assertEqual(result.slo_attainment_by_metric["tpot"], 0.0)

    def test_reported_usage_uses_reported_count(self):
        out = _output(output_len=3, reported=True, text="one two three")
        result = _goodput([out], {"tpot": TPOT_SLO_MS}, _WordTokenizer())
        self.assertEqual(result.slo_attainment_by_metric["tpot"], 0.0)

    def test_reported_usage_is_authoritative_over_retokenization(self):
        # Server reports 100 tokens; the text alone would retokenize to 3.
        out = _output(output_len=100, reported=True, text="one two three")
        result = _goodput([out], {"tpot": TPOT_SLO_MS}, _WordTokenizer())
        self.assertEqual(result.slo_attainment_by_metric["tpot"], 1.0)

    def test_retokenized_fallback_can_still_meet_tpot_slo(self):
        # (0.116 - 0.100) / (3 - 1) = 8 ms <= 10 ms.
        out = _output(
            output_len=100, reported=False, text="one two three", latency=0.116
        )
        result = _goodput([out], {"tpot": TPOT_SLO_MS}, _WordTokenizer())
        self.assertEqual(result.slo_attainment_by_metric["tpot"], 1.0)

    def test_retokenized_fallback_counts_extra_generated_texts(self):
        # "one" plus "two three four" is 4 tokens: 80 / 3 = 26.7 ms > 10 ms.
        out = _output(
            output_len=100,
            reported=False,
            text="one",
            extra_texts=["two three four"],
        )
        result = _goodput([out], {"tpot": TPOT_SLO_MS}, _WordTokenizer())
        self.assertEqual(result.slo_attainment_by_metric["tpot"], 0.0)

    def test_undetermined_length_without_tokenizer_does_not_pass_tpot_slo(self):
        out = _output(output_len=100, reported=False, text="one two three")
        result = _goodput([out], {"tpot": TPOT_SLO_MS})
        self.assertEqual(result.slo_attainment, 0.0)
        self.assertEqual(result.slo_attainment_by_metric["tpot"], 0.0)

    def test_undetermined_length_with_empty_text_does_not_pass_tpot_slo(self):
        out = _output(output_len=100, reported=False, text="")
        result = _goodput([out], {"tpot": TPOT_SLO_MS, "e2el": 500.0}, _WordTokenizer())
        self.assertEqual(result.slo_attainment, 0.0)
        self.assertEqual(result.slo_attainment_by_metric["tpot"], 0.0)
        # Other latency SLOs are still evaluated for that request.
        self.assertEqual(result.slo_attainment_by_metric["e2el"], 1.0)

    def test_undetermined_length_does_not_affect_non_tpot_slos(self):
        out = _output(output_len=100, reported=False, text="")
        result = _goodput([out], {"ttft": 150.0, "e2el": 500.0}, _WordTokenizer())
        self.assertEqual(result.slo_attainment, 1.0)

    def test_normal_reported_usage_meeting_tpot_slo(self):
        # (0.116 - 0.100) / (3 - 1) = 8 ms <= 10 ms.
        out = _output(output_len=3, reported=True, text="one two three", latency=0.116)
        result = _goodput([out], {"tpot": TPOT_SLO_MS}, _WordTokenizer())
        self.assertEqual(result.slo_attainment, 1.0)
        self.assertEqual(result.request_goodput, 1.0)

    def test_single_token_reported_response_keeps_zero_tpot(self):
        out = _output(output_len=1, reported=True, text="one")
        result = _goodput([out], {"tpot": TPOT_SLO_MS}, _WordTokenizer())
        self.assertEqual(result.slo_attainment_by_metric["tpot"], 1.0)

    def test_failed_request_is_not_good(self):
        out = _output(output_len=3, reported=True, text="one two three", success=False)
        result = _goodput([out], {"tpot": TPOT_SLO_MS}, _WordTokenizer())
        self.assertEqual(result.slo_attainment, 0.0)


if __name__ == "__main__":
    unittest.main()
