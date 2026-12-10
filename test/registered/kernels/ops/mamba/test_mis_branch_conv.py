import unittest

import torch

from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn
from sglang.kernels.ops.mamba.mis_branch_conv import mis_branch_causal_conv1d
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=8, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0),
    "MIS branch convolution uses Hopper",
)
class TestMISBranchConv(CustomTestCase):
    def test_siblings_use_the_query_not_the_previous_candidate(self):
        torch.manual_seed(42)
        opts = dict(device="cuda", dtype=torch.float16)
        channels = 256
        x = torch.randn(26, 2, channels, **opts)[:, 0]
        weight = torch.randn(channels, 4, **opts)
        bias = torch.randn(channels, **opts)
        blocks = torch.tensor(
            [
                [2, 0, 16, 0, 2, 1],
                [18, 16, 1, 0, 18, 0],
                [19, 17, 1, 0, 2, 1],
                [20, 18, 1, 20, 20, 1],
                [21, 19, 5, 20, 20, 1],
            ],
            device="cuda",
            dtype=torch.int32,
        )
        cache = torch.zeros(4, channels, 3, device="cuda", dtype=torch.bfloat16)
        cache[:2, :, 1:] = x[:2].T
        expected = causal_conv1d_fn(
            x[2:].contiguous().T,
            weight,
            bias,
            conv_states=cache,
            query_start_loc=torch.tensor(
                [0, 17, 18, 19, 24], device="cuda", dtype=torch.int32
            ),
            seq_lens_cpu=[17, 1, 1, 5],
            cache_indices=torch.arange(4, device="cuda"),
            has_initial_state=torch.ones(4, device="cuda", dtype=torch.bool),
            activation="silu",
        ).T
        actual = mis_branch_causal_conv1d(
            x,
            weight,
            bias,
            block_table=blocks,
            output_rows=24,
            cache_dtype=cache.dtype,
            activation="silu",
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
