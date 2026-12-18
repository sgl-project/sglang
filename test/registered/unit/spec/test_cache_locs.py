import unittest

import torch

from sglang.kernels.ops.speculative.cache_locs import fill_front_out_cache_loc_func
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class TestSpeculativeCacheLocs(CustomTestCase):
    def test_fill_front_out_cache_loc_empty_batch(self):
        num_front = torch.empty(0, dtype=torch.int32)
        out_cache_loc = torch.empty(0, dtype=torch.int64)
        front_out_cache_loc = torch.empty_like(out_cache_loc)

        self.assertIsNone(
            fill_front_out_cache_loc_func(num_front, out_cache_loc, front_out_cache_loc)
        )
        torch.testing.assert_close(front_out_cache_loc, out_cache_loc)


if __name__ == "__main__":
    unittest.main()
