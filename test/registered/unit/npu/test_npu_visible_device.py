"""Unit tests for Ascend visible-device parsing helpers."""

import unittest

from sglang.test.ascend.visible_device_utils import parse_visible_device_index
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestParseVisibleDeviceIndex(CustomTestCase):
    def test_numeric_first_entry(self):
        self.assertEqual(parse_visible_device_index("3,4,5,6"), 3)
        self.assertEqual(parse_visible_device_index("12,13"), 12)

    def test_numeric_first_digit_legacy(self):
        # Accuracy/perf utils historically used only the first digit so that
        # ports on existing clusters stay unchanged.
        self.assertEqual(
            parse_visible_device_index("3,4", first_char_for_numeric=True), 3
        )
        self.assertEqual(
            parse_visible_device_index("12,13", first_char_for_numeric=True), 1
        )

    def test_device_name_uses_trailing_digits(self):
        # Offline clusters inject names like Ascend1980-10 instead of numeric
        # IDs; parsing must not raise ValueError at import time.
        self.assertEqual(parse_visible_device_index("Ascend1980-10,Ascend1980-11"), 10)
        self.assertEqual(
            parse_visible_device_index(
                "Ascend1980-10,Ascend1980-11", first_char_for_numeric=True
            ),
            10,
        )

    def test_missing_or_malformed_value_falls_back_to_zero(self):
        for value in ("", None, "  ", "Ascend", "Ascend-abc"):
            self.assertEqual(parse_visible_device_index(value), 0)


if __name__ == "__main__":
    unittest.main()
