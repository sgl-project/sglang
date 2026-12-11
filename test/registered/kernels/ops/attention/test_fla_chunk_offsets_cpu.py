from unittest import mock

import torch

from sglang.kernels.ops.attention.fla.index import prepare_chunk_offsets
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def test_chunk_offsets_construct_zero_on_input_device():
    cu_seqlens = torch.tensor([0, 1, 65, 65, 194], dtype=torch.int32)
    with mock.patch.object(
        torch.Tensor,
        "new_tensor",
        side_effect=AssertionError("host-backed scalar construction was used"),
    ):
        actual = prepare_chunk_offsets(cu_seqlens, 64)

    expected = torch.tensor([0, 1, 2, 2, 5], dtype=torch.int32)
    assert torch.equal(actual, expected)
