"""``kda_gfx950_prefill.extend`` must hand the kernel the batch's own indices."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from sglang.kernels.ops.attention.linear import kda_gfx950_prefill
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

H, D = 2, 128


class _KernelSpy:
    """Stand-in for ``attention.kda_prefill_gfx950`` that records the indices it is given."""

    def __init__(self):
        self.calls = []

    def __call__(self, q, k, v, g, beta, A_log, dt_bias, ssm_states, *args, **kwargs):
        cache_indices, query_start_loc = args[:2]
        self.calls.append((cache_indices.tolist(), query_start_loc.tolist()))
        return torch.empty_like(v)


def _extend(cache_indices, query_start_loc):
    q = torch.zeros(1, 4, H, D, dtype=torch.bfloat16)
    return kda_gfx950_prefill.extend(
        q,
        q.clone(),
        q.clone(),
        q.clone(),
        torch.zeros(1, 4, H, dtype=torch.bfloat16),
        ssm_states=torch.zeros(8, H, D, D, dtype=torch.float32),
        cache_indices=cache_indices,
        query_start_loc=query_start_loc,
        A_log=torch.zeros(H, dtype=torch.float32),
        dt_bias=torch.zeros(H * D, dtype=torch.float32),
        lower_bound=-5.0,
        beta_is_raw=True,
    )


class TestKdaGfx950PrefillIndices(CustomTestCase):
    def test_reused_index_storage_passes_current_values(self):
        """A batch's int64 indices can land in the previous batch's storage with the
        same address, shape and version counter (a caching-allocator reuse); an int32
        copy cached on those keys hands the kernel the previous batch's SSM slots."""
        slots = np.array([1, 2], dtype=np.int64)
        starts = np.array([0, 3, 4], dtype=np.int64)
        # numpy writes reuse the storage without bumping torch's version counter
        cache_indices, query_start_loc = (
            torch.from_numpy(slots),
            torch.from_numpy(starts),
        )
        spy = _KernelSpy()
        with (
            patch.object(kda_gfx950_prefill, "available", return_value=True),
            patch.object(kda_gfx950_prefill, "get_kernel", return_value=spy),
        ):
            _extend(cache_indices, query_start_loc)
            slots[:] = [5, 6]
            starts[:] = [0, 1, 4]
            _extend(cache_indices, query_start_loc)
        self.assertEqual(spy.calls, [([1, 2], [0, 3, 4]), ([5, 6], [0, 1, 4])])


if __name__ == "__main__":
    unittest.main()
