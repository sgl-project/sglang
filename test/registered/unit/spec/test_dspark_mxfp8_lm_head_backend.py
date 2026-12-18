"""Pick a FlashInfer mm_mxfp8 backend the device has for the draft lm_head shape.

Shapes are real per-rank lm_head slices: DeepSeek-V4-Flash (129280 x 4096) at
TP1/TP4, and Inkling-2-Mini (201024 x 2304), whose padded vocab is 64 mod 128.
"""

import unittest

from sglang.srt.models.dspark import _mxfp8_lm_head_backend
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDSparkMxfp8LmHeadBackend(CustomTestCase):
    def test_sm12x_never_gets_cute_dsl(self):
        """FlashInfer's mm_mxfp8 rejects cute-dsl on SM12x, so a launch with
        --speculative-dspark-lm-head-dtype mxfp8 must not route there."""
        with override_platform(is_sm120=True):
            for rows, hidden in [(129280, 4096), (32320, 4096), (201024, 2304)]:
                self.assertEqual(
                    _mxfp8_lm_head_backend(num_rows=rows, hidden_size=hidden),
                    "auto",
                )
            self.assertIsNone(_mxfp8_lm_head_backend(num_rows=1024, hidden_size=2080))

    def test_sm10x_keeps_cute_dsl_and_its_row_alignment(self):
        """cute-dsl needs the vocab slice to be a multiple of 128 rows."""
        with override_platform(is_sm120=False):
            self.assertEqual(
                _mxfp8_lm_head_backend(num_rows=129280, hidden_size=4096), "cute-dsl"
            )
            self.assertIsNone(_mxfp8_lm_head_backend(num_rows=32320, hidden_size=4096))
            self.assertIsNone(_mxfp8_lm_head_backend(num_rows=201024, hidden_size=2304))


if __name__ == "__main__":
    unittest.main()
