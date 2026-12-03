"""MI35x fixed-length benchmark: one server configuration at one concurrency
per run, measured at 1K/1K, 8K/1K and 70K/300.

The configurations are the blocks of ``fixed_length_bench_mi35x.yaml``; the
run's is FIXED_LENGTH_BENCH_CONFIG at FIXED_LENGTH_BENCH_CONC. See
``sglang.test.amd.fixed_length_bench_common``.

Registry: nightly-perf-test-8-gpu-amd-mi35x-fixed-length-bench suite
"""

import unittest
from pathlib import Path

from sglang.test.amd.fixed_length_bench_common import CONC, CONFIG, run_cell
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(
    est_time=10800,
    suite="nightly-perf-test-8-gpu-amd-mi35x-fixed-length-bench",
    nightly=True,
)

CONFIGS = Path(__file__).parent / "fixed_length_bench_mi35x.yaml"


# Not CustomTestCase: its CI retry would rerun a failed cell and report the
# second attempt's numbers as a pass.
@unittest.skipUnless(CONFIG, "FIXED_LENGTH_BENCH_CONFIG is not set")
class TestFixedLengthBenchMI35x(unittest.TestCase):
    def test_fixed_length_bench_cell(self):
        run_cell(self, configs_path=CONFIGS, name=CONFIG, conc=CONC)


if __name__ == "__main__":
    unittest.main()
