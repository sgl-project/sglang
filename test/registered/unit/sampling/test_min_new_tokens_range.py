import unittest

from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(2, "base-a-test-cpu")


class TestMinimumLengthRange(CustomTestCase):
    def test_penalty_table_bound(self):
        for maximum in (None, 2**32):
            for minimum in (2**31, 1.5, True):
                with self.subTest(minimum=minimum, maximum=maximum):
                    params = SamplingParams(
                        min_new_tokens=minimum, max_new_tokens=maximum
                    )
                    with self.assertRaisesRegex(ValueError, "min_new_tokens"):
                        params.verify(32000)

    def test_representable_minimum(self):
        for minimum in (0, 2**31 - 1):
            SamplingParams(min_new_tokens=minimum, max_new_tokens=None).verify(32000)
        with self.assertRaisesRegex(ValueError, "min_new_tokens"):
            SamplingParams(min_new_tokens=3, max_new_tokens=2).verify(32000)


if __name__ == "__main__":
    unittest.main()
