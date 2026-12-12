"""write_ctx_kv_fp8 (every DFLASH draft layer's context KV in one launch) against
the per-layer cast-on-write it replaces, byte for byte."""

import sys

import pytest
import torch

from sglang.kernels.ops.kvcache.mla_buffer import set_mla_kv_buffer_triton_fp8_quant
from sglang.kernels.ops.speculative.dflash_mla_ctx import write_ctx_kv_fp8
from sglang.test.ci.ci_register import register_amd_ci

# backend-specific: only the ROCm cast-on-write draft pool takes this kernel
register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")

LAYERS, RANK, ROPE, CACHE_ROWS = 5, 512, 64, 8192


@pytest.mark.parametrize("batch", [1, 2, 6, 16, 24])
# a verify block of 6 rows, and one more row than that
@pytest.mark.parametrize("window", [6, 7])
# a DCP-sharded pool stores loc on rank loc % world, row loc // world
@pytest.mark.parametrize("world,rank", [(1, 0), (8, 0), (8, 5)])
def test_write_matches_per_layer_cast_on_write(batch, window, world, rank):
    gen = torch.Generator(device="cuda").manual_seed(batch + window)
    rows = batch * window

    def bf16(*shape, scale=1.0):
        return (torch.randn(*shape, device="cuda", generator=gen) * scale).to(
            torch.bfloat16
        )

    expected = [
        torch.randint(
            0,
            255,
            (CACHE_ROWS, 1, RANK + ROPE),
            dtype=torch.uint8,
            device="cuda",
            generator=gen,
        )
        for _ in range(LAYERS)
    ]
    actual = [buffer.clone() for buffer in expected]
    k_nope = bf16(LAYERS, rows, RANK, scale=3.0)
    k_pe = bf16(rows, LAYERS, ROPE)
    loc_2d = (
        torch.randperm(CACHE_ROWS - 1, device="cuda", generator=gen)[:rows] + 1
    ).view(batch, window)
    # ragged committed prefixes, with an empty and a full one when the batch allows
    commit_lens = torch.randint(
        0, window + 1, (batch,), dtype=torch.int32, device="cuda", generator=gen
    )
    commit_lens[0] = window
    commit_lens[-1] = 0 if batch > 1 else window

    # the unfused path: rows past the committed prefix go to the reserved slot 0
    offsets = torch.arange(window, device="cuda")
    loc = torch.where(offsets < commit_lens[:, None], loc_2d, 0).reshape(-1)
    per_layer_pe = k_pe.transpose(0, 1).contiguous()
    for layer in range(LAYERS):
        set_mla_kv_buffer_triton_fp8_quant(
            expected[layer],
            loc,
            k_nope[layer].unsqueeze(1),
            per_layer_pe[layer].unsqueeze(1),
            torch.float8_e4m3fn,
            dcp_world_size=world,
            dcp_rank=rank,
        )

    buffer_ptrs = torch.tensor(
        [buffer.data_ptr() for buffer in actual], dtype=torch.int64, device="cuda"
    )
    write_ctx_kv_fp8(
        buffer_ptrs,
        actual[0].stride(0),
        k_nope,
        k_pe.transpose(0, 1),
        loc_2d,
        commit_lens,
        dcp_world_size=world,
        dcp_rank=rank,
    )
    for layer in range(LAYERS):
        assert torch.equal(expected[layer], actual[layer]), f"layer {layer}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
