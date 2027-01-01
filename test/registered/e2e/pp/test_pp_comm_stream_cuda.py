"""The PP communication-overlap stream on CUDA.

``SGLANG_PP_COMM_OVERLAP`` draws its stream through ``create_pp_comm_stream``,
which skips pool slots the scheduler already holds by comparing ``stream_id``.
On ``torch.cuda.Stream`` that identifier must exist and name the same pool slot
as ``cuda_stream``.
"""

import unittest

import torch

from sglang.srt.managers.utils import create_pp_comm_stream
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-b", runner_config="1-gpu-small-amd")


def _priority_zero_pool() -> list:
    """One stream per slot of the priority-0 pool, in the order the pool hands them out."""
    pool = []
    for _ in range(256):
        stream = torch.cuda.Stream(priority=0)
        if pool and stream.cuda_stream == pool[0].cuda_stream:
            return pool
        pool.append(stream)
    raise AssertionError("the CUDA stream pool never wrapped around")


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class TestPPCommStreamCUDA(CustomTestCase):
    def test_comm_stream_takes_the_only_free_pool_slot(self):
        pool = _priority_zero_pool()
        held, free = pool[:-1], pool[-1]
        stream = create_pp_comm_stream(
            device="cuda:0", device_module=torch.cuda, avoid_streams=held
        )
        self.assertEqual(stream.cuda_stream, free.cuda_stream)


if __name__ == "__main__":
    unittest.main()
