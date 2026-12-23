# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Stage-1 split budget for the gfx950 MLA decode geometry.

Stage-1 launches `batch * head_tiles * kv_splits` workgroups, and crossing the
bucket's budget costs a step rather than a proportional slice: at batch 24 on a 68k
context, 21 splits measured 358 us against 528 us for 22. Which is also why the
budget is divided down with floor and not round -- `round(512/12) = 43` would put
batch 12 at 516 blocks, just over.

The budget lives with the geometry rather than as a global constant, since halving
`num_warps` moved the cliff from 512 blocks to 1024. These tests pin the two
together, so retuning one without the other, or rounding the division up, fails here
instead of costing 50% at one batch size.

    python -m pytest test/registered/unit/layers/attention/test_mla_decode_geometry.py -v
"""

import unittest

from sglang.kernels.ops.attention import decode_attention as da
from sglang.kernels.ops.attention.decode_attention import (
    _keep_scheduler_splits,
    _mla_bucket,
    _mla_kv_splits,
    _mla_split_budget,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=7, stage="nightly", runner_config="cpu-intel-ut")

# gfx950 full-GPU. Passed in rather than read from the device so this stays a CPU test.
CORE_COUNT = 256

# The batch sizes cuda-graph capture walks, and the split count separately
# measured as optimal at each on a 68k context (head_tiles == 1, i.e. K3 at tp 8).
MEASURED_OPTIMUM = {
    1: 112,
    2: 112,
    3: 85,
    4: 64,
    5: 51,
    6: 85,
    7: 73,
    8: 64,
    10: 51,
    12: 42,
    14: 36,
    16: 32,
    20: 25,
    24: 21,
    28: 36,
    32: 32,
}

MAX_KV_SPLITS = 256


class TestMlaDecodeGeometry(unittest.TestCase):
    def test_never_crosses_the_budget(self):
        for head_tiles in (1, 2):
            for batch in range(1, 1025):
                splits = _mla_kv_splits(batch, head_tiles, MAX_KV_SPLITS, CORE_COUNT)
                budget = _mla_split_budget(_mla_bucket(batch).num_warps, CORE_COUNT)
                with self.subTest(batch=batch, head_tiles=head_tiles):
                    if batch * head_tiles <= budget:
                        self.assertLessEqual(batch * head_tiles * splits, budget)
                    else:
                        # already past the budget, so 1 is the floor
                        self.assertEqual(splits, 1)


class TestKeepSchedulerSplits(unittest.TestCase):
    """Which configs decline the batch-wide count.

    Through override_server_args, so the flags resolve the way a launched server
    resolves them; poking the cached decision keeps passing after they move namespace.
    """

    def _publish(self, **fields):
        override = get_context().override_server_args(**fields)
        override.install()
        self.addCleanup(override.restore)
        # resolved once per process, so clear it at both ends
        da._KEEP_SCHEDULER_SPLITS = None
        self.addCleanup(setattr, da, "_KEEP_SCHEDULER_SPLITS", None)

    def test_deterministic_inference_keeps_the_scheduler_splits(self):
        self._publish(enable_deterministic_inference=True)
        self.assertTrue(_keep_scheduler_splits())


if __name__ == "__main__":
    unittest.main()
