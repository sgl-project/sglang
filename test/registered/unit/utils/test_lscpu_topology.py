"""CPU groups from lscpu: CBB blocks come from the L3 column only."""

import unittest
from unittest.mock import patch

from sglang.srt.utils.device import parse_lscpu_topology
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

_HEADER = (
    "# The following is the parsable format, which can be fed to other\n"
    "# programs. Each different item in every column has an unique ID\n"
    "# starting usually from zero.\n"
)


class TestParseLscpuTopology(CustomTestCase):
    def _parse(self, output: str):
        with patch(
            "sglang.srt.utils.device.subprocess.check_output", return_value=output
        ):
            return parse_lscpu_topology()

    def test_l3_column_gives_the_block(self):
        output = _HEADER + (
            "# CPU,Core,Socket,Node,,L1d,L1i,L2,L3\n"
            "0,0,0,0,,0,0,0,0\n"
            "1,1,0,0,,1,1,1,1\n"
        )
        self.assertEqual(self._parse(output), [[0, 0, 0, 0, 0], [1, 1, 0, 0, 1]])

    def test_no_l3_column_is_one_block(self):
        """Some hosts list caches only to a per-CPU L2; reading that as the L3 made
        every CPU its own block and split host memory across them."""
        output = _HEADER + (
            "# CPU,Core,Socket,Node,,L1d,L1i,L2\n"
            "0,0,0,0,,0,0,0\n"
            "1,0,0,0,,1,1,1\n"
            "2,1,0,0,,2,2,2\n"
        )
        self.assertEqual(
            self._parse(output),
            [[0, 0, 0, 0, 0], [1, 0, 0, 0, 0], [2, 1, 0, 0, 0]],
        )


if __name__ == "__main__":
    unittest.main()
