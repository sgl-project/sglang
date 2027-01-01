"""Bit-exactness of the fused value+scale row gather.

The oracle is plain torch advanced indexing, which is the whole contract:
``out[i] = src[dst2src_map[i]]`` for both tensors.

Comparisons are made on integer views. The values are fp8 and a random byte
pattern is a NaN often enough that `torch.equal` on the float view would report a
difference where the bytes agree -- and bytes are exactly what this kernel
promises to preserve.
"""

import itertools
import sys

import pytest
import torch

from sglang.kernels.jit.utils import get_ci_test_range
from sglang.kernels.ops.moe.shuffle_rows_with_scales import shuffle_rows_with_scales
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")

GROUP_SIZE = 128

# Include an unaligned scale row (896 / 128 = 7) and repeated source rows.
CASES = get_ci_test_range(
    [
        (k, src, dst)
        for k, (src, dst) in itertools.product(
            [512, 896, 2560, 7168], [(1, 8), (17, 136), (64, 512)]
        )
    ],
    [
        (896, 1, 8),
        (7168, 1, 8),
        (2560, 17, 136),
        (7168, 64, 512),
    ],
)


def _inputs(k, num_src_rows, num_dst_rows, seed):
    torch.manual_seed(seed)
    q = torch.randint(0, 256, (num_src_rows, k), dtype=torch.uint8, device="cuda").view(
        torch.float8_e4m3fn
    )
    scale = torch.randn(
        (num_src_rows, k // GROUP_SIZE), dtype=torch.float32, device="cuda"
    )
    # Duplicate source rows are the normal case here: a token is replicated once
    # per expert it routes to.
    dst2src = torch.randint(
        0, num_src_rows, (num_dst_rows,), dtype=torch.int32, device="cuda"
    )
    return q, scale, dst2src


def _assert_same_bytes(got, ref, what):
    assert torch.equal(got.view(torch.int8), ref.view(torch.int8)), (
        f"{what} bytes differ"
    )


@pytest.mark.parametrize("k,num_src_rows,num_dst_rows", CASES)
def test_matches_torch_gather(k, num_src_rows, num_dst_rows):
    q, scale, dst2src = _inputs(k, num_src_rows, num_dst_rows, seed=0)

    got_q, got_scale = shuffle_rows_with_scales(q, scale, dst2src, num_dst_rows)

    idx = dst2src.long()
    _assert_same_bytes(got_q, q[idx], "values")
    _assert_same_bytes(got_scale, scale[idx], "scales")


def test_empty_destination_does_not_launch():
    """Zero rows takes the short circuit instead of a zero-sized grid."""
    q, scale, dst2src = _inputs(512, 4, 0, seed=2)

    got_q, got_scale = shuffle_rows_with_scales(q, scale, dst2src, 0)

    assert got_q.shape == (0, 512)
    assert got_scale.shape == (0, 512 // GROUP_SIZE)
    assert got_q.dtype == q.dtype and got_scale.dtype == scale.dtype


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
