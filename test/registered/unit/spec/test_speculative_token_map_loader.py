"""--speculative-token-map files must hold whole-number token ids before the int64 cast."""

import tempfile
import unittest
from pathlib import Path

import torch

from sglang.srt.speculative.spec_utils import load_token_map
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestSpeculativeTokenMapLoader(unittest.TestCase):
    def _load(self, value):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "map.pt"
            torch.save(value, path)
            return load_token_map(str(path))

    def test_integer_maps_load_as_int64(self):
        for value in ([3, 1, 2], torch.tensor([3, 1, 2], dtype=torch.int32)):
            with self.subTest(value=value):
                ids = self._load(value)
                self.assertEqual(ids.dtype, torch.int64)
                self.assertEqual(ids.tolist(), [3, 1, 2])

    def test_whole_number_float_maps_load_with_a_warning(self):
        for value, expected in (
            (torch.tensor([0.0, 1.0, 2.0]), [0, 1, 2]),
            ([0.0, 65535.0], [0, 65535]),
        ):
            with (
                self.subTest(value=value),
                self.assertLogs(
                    "sglang.srt.speculative.spec_utils", level="WARNING"
                ) as logs,
            ):
                self.assertEqual(self._load(value).tolist(), expected)
            self.assertIn("stores token ids as", logs.output[0])

    def test_non_integer_values_are_rejected_not_truncated(self):
        for value in (
            [0.9, 1.9, 2.9],
            # Would round to the whole number 65536.0 in a float32 tensor.
            [65535.999, 1],
            # A bool among integer ids would become 1.
            [3, True],
            [float("nan")],
            torch.tensor([0.0, 1.5]),
            torch.tensor([0.0, float("nan")]),
            torch.tensor([True, False]),
            {"ids": [1, 2]},
        ):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "token ids must be integers"),
            ):
                self._load(value)


if __name__ == "__main__":
    unittest.main()
