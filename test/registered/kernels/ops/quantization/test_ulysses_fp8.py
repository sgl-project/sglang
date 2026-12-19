# SPDX-License-Identifier: Apache-2.0
"""E4M3 records for a Ulysses all-to-all: layout and rounding.

Each row is quantized by the same arithmetic whatever rank it goes to, so the
records split by head (or token), moved through a simulated all-to-all and read
back must equal the rows quantized in place and moved by torch.
"""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_SUPPORTED = (
    torch.cuda.is_available()
    and torch.version.hip is None
    and torch.cuda.get_device_capability() >= (8, 9)
)
# A marker, not pytest.skip(): the suite runs this file as a script.
pytestmark = pytest.mark.skipif(not _SUPPORTED, reason="CUDA SM89+ E4M3 records")

if _SUPPORTED:
    from sglang.kernels.ops.quantization.ulysses_fp8 import (
        SPLIT_HEADS,
        SPLIT_TOKENS,
        dequantize_records,
        quantize_records,
        record_bytes,
    )


def _round_trip(tensors):
    """Quantize and read back each row in place (no split)."""
    batch, tokens, heads, dim = tensors[0].shape
    records = torch.empty(
        batch * tokens * heads * record_bytes(len(tensors), dim),
        dtype=torch.uint8,
        device="cuda",
    )
    quantize_records(tuple(tensors), records)
    outputs = tuple(
        torch.empty_like(x, memory_format=torch.contiguous_format) for x in tensors
    )
    dequantize_records(records, outputs)
    return outputs


def _all_to_all(records, world):
    """Rank p's block p of every rank's records, as a [world (source), ...] stack."""
    return torch.stack([torch.stack([r[p] for r in records]) for p in range(world)])


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("dim", [64, 72, 128])
@torch.inference_mode()
def test_input_exchange_layout(world, batch, dim):
    torch.manual_seed(world * 100 + batch * 10 + dim)
    tokens, heads = 37, 4 * world
    full = torch.randn(batch, tokens * world, 3 * heads, dim, device="cuda").to(
        torch.bfloat16
    )
    full[:, 3, 1] = 0  # an all-zero row
    q, k, v = full.split(heads, dim=2)  # strided views, one stride set
    shards = [
        tuple(x[:, r * tokens : (r + 1) * tokens] for x in (q, k, v))
        for r in range(world)
    ]
    local_heads = heads // world
    size = record_bytes(3, dim)
    sent = []
    for shard in shards:
        records = torch.empty(
            (world, batch * tokens, local_heads, size), dtype=torch.uint8, device="cuda"
        )
        quantize_records(shard, records, world=world, split=SPLIT_HEADS)
        sent.append(records)
    received = _all_to_all(sent, world)  # [rank, source, B*S, Hl, R]
    expected = _round_trip((q, k, v))
    for rank in range(world):
        gathered = (
            received[rank]
            .view(world, batch, tokens, local_heads, size)
            .permute(1, 0, 2, 3, 4)
            .reshape(-1)
        )
        outputs = tuple(
            torch.empty(
                (batch, world * tokens, local_heads, dim),
                dtype=torch.bfloat16,
                device="cuda",
            )
            for _ in range(3)
        )
        dequantize_records(gathered, outputs)
        heads_of_rank = slice(rank * local_heads, (rank + 1) * local_heads)
        for got, want in zip(outputs, expected):
            assert torch.equal(got, want[:, :, heads_of_rank])


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("batch", [1, 2])
@torch.inference_mode()
def test_output_exchange_layout(world, batch):
    torch.manual_seed(world + batch)
    tokens, local_heads, dim = 23, 3, 128
    outputs = [
        torch.randn(batch, tokens * world, local_heads, dim, device="cuda").to(
            torch.float16
        )
        for _ in range(world)
    ]
    size = record_bytes(1, dim)
    sent = []
    for out in outputs:
        records = torch.empty(
            (world, batch * tokens, local_heads, size), dtype=torch.uint8, device="cuda"
        )
        quantize_records((out,), records, world=world, split=SPLIT_TOKENS)
        sent.append(records)
    received = _all_to_all(sent, world)
    for rank in range(world):
        result = torch.empty(
            (batch, tokens, world * local_heads, dim),
            dtype=torch.float16,
            device="cuda",
        )
        dequantize_records(
            received[rank].reshape(-1), (result,), world=world, split=SPLIT_HEADS
        )
        rows = slice(rank * tokens, (rank + 1) * tokens)
        want = torch.cat([_round_trip((o,))[0][:, rows] for o in outputs], dim=2)
        assert torch.equal(result, want)


@torch.inference_mode()
def test_rounding_error_is_one_e4m3_step():
    torch.manual_seed(0)
    x = torch.randn(1, 4096, 8, 128, device="cuda").to(torch.bfloat16)
    x[0, 7] *= 1e-3  # rows of very different magnitude keep their own scale
    (y,) = _round_trip((x,))
    relative = (y.float() - x.float()).abs() / x.float().abs().amax(-1, keepdim=True)
    # E4M3 keeps 3 mantissa bits: at most half a step of the row's largest binade
    assert relative.max() <= 2**-4 + 2**-8
    rms = (y.float() - x.float()).pow(2).mean().sqrt() / x.float().pow(2).mean().sqrt()
    assert rms < 0.03, rms
    assert torch.equal(_round_trip((torch.zeros_like(x),))[0], torch.zeros_like(x))
    # Rows whose amax / 448 flushes to 0 under FTZ clamp to the 1e-12 scale floor.
    tiny = torch.zeros(1, 2, 2, 128, device="cuda", dtype=torch.bfloat16)
    tiny[0, 0, 0, 0] = 1e-37
    tiny[0, 1, 0, 0] = -torch.finfo(torch.bfloat16).smallest_normal
    records = torch.empty(4 * record_bytes(1, 128), dtype=torch.uint8, device="cuda")
    quantize_records((tiny,), records)
    scales = records.view(torch.float32).view(4, -1)[:, -1]
    assert torch.equal(scales, torch.full_like(scales, 1e-12))
    tiny_out = torch.empty_like(tiny)
    dequantize_records(records, (tiny_out,))
    assert torch.isfinite(tiny_out).all()
    assert (tiny_out.float() - tiny.float()).abs().max() < 1e-30


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
