import pytest
import torch

from sglang.kernels.ops.quantization.moe_fp8_packet import (
    pack_moe_fp8,
    unpack_moe_fp8,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kernels.moe_fp8_packet import pack_reference, row_bytes

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=60, stage="base-a-jit-kernel-unit", runner_config="amd")


def _inputs(rows, hidden, topk, column_major):
    q = torch.randint(0, 256, (rows, hidden), device="cuda", dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    # Arbitrary bits (signed zeros, infinities, NaNs) must survive unchanged.
    scale = torch.randint(
        -(2**31), 2**31 - 1, (rows, hidden // 128), device="cuda", dtype=torch.int32
    ).view(torch.float32)
    if column_major:
        scale = scale.t().contiguous().t()
    weights = torch.randn((rows, topk), device="cuda", dtype=torch.float32)
    ids = torch.randint(-1, 289, (rows, topk), device="cuda", dtype=torch.int32)
    return q, scale, weights, ids


@pytest.mark.parametrize("rows", [3, 129])
@pytest.mark.parametrize("hidden,topk", [(128, 1), (4096, 9)])
@pytest.mark.parametrize("column_major", [False, True])
def test_packet_exact_wire_and_roundtrip(rows, hidden, topk, column_major):
    inputs = _inputs(rows, hidden, topk, column_major)
    packet = pack_moe_fp8(*inputs)
    assert torch.equal(packet, pack_reference(*inputs))
    restored = unpack_moe_fp8(packet, hidden, topk)
    for actual, expected in zip(restored, inputs):
        assert torch.equal(row_bytes(actual), row_bytes(expected))
    assert restored[1].is_contiguous()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
