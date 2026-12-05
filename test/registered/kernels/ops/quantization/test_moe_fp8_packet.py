"""Guard the bit-exact wire contract, strided scales and padding."""

import pytest
import torch

from sglang.kernels.ops.quantization.moe_fp8_packet import (
    pack_moe_fp8,
    unpack_moe_fp8,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.moe_fp8_packet import pack_reference, unpack_reference

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def _inputs(rows, hidden, topk, column_major):
    q = torch.randint(0, 256, (rows, hidden), device="cuda", dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    # Arbitrary float bits include signed zeros, infinities and NaNs. The packet
    # must preserve bits, not approximate or canonicalize floating values.
    scale = torch.randint(
        -(2**31), 2**31 - 1, (rows, hidden // 128), device="cuda", dtype=torch.int32
    ).view(torch.float32)
    if column_major:
        scale = scale.t().contiguous().t()
    weights = torch.randn((rows, topk), device="cuda", dtype=torch.float32)
    ids = torch.randint(-1, 289, (rows, topk), device="cuda", dtype=torch.int32)
    return q, scale, weights, ids


def _bytes(tensor):
    # Explicit dense storage also fixes one-element TMA strides.
    dense = torch.empty(tensor.numel(), device=tensor.device, dtype=tensor.dtype)
    dense.copy_(tensor.reshape(-1))
    return dense.view(torch.uint8).reshape(tensor.shape[0], -1)


@pytest.mark.parametrize("rows", [1, 3, 129, 1024])
@pytest.mark.parametrize("hidden,topk", [(128, 1), (512, 9), (4096, 9)])
@pytest.mark.parametrize("column_major", [False, True])
def test_packet_exact_wire_and_roundtrip(rows, hidden, topk, column_major):
    inputs = _inputs(rows, hidden, topk, column_major)
    packet = pack_moe_fp8(*inputs)
    assert torch.equal(packet, pack_reference(*inputs))
    restored = unpack_moe_fp8(packet, hidden, topk)
    reference_restored = unpack_reference(packet, hidden, topk)
    for actual, reference, expected in zip(restored, reference_restored, inputs):
        assert torch.equal(_bytes(actual), _bytes(expected))
        assert torch.equal(_bytes(actual), _bytes(reference))
    assert restored[1].is_contiguous()


def test_rank_major_gather_preserves_token_and_router_order():
    shards = [_inputs(129, 512, 9, True) for _ in range(4)]
    gathered = torch.cat([pack_moe_fp8(*shard) for shard in shards])
    actual = unpack_moe_fp8(gathered, 512, 9)
    for index, tensor in enumerate(actual):
        expected = torch.cat([shard[index] for shard in shards])
        assert torch.equal(_bytes(tensor), _bytes(expected))


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
