"""In-place overlapping KV-cache moves must read all source rows before writing."""

import sys

import pytest
import torch
import triton
from sglang.kernels.ops.kvcache.cache_move import copy_all_layer_kv_cache_func
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.mark.parametrize(
    "num_locs,tile,num_warps,row_bytes",
    [
        (64, 128, 4, 2048),
        (255, 32, 4, 2053),
        (256, 32, 8, 2048),
    ],
    ids=["n64-prod-tile128-4w", "n255-unaligned-4w", "n256-aligned-8w"],
)
@pytest.mark.parametrize(
    "mode",
    ["reverse", "eagle", "cycle", "right", "left"],
)
def test_copy_all_layer_kv_cache_in_place_overlap(
    num_locs, tile, num_warps, row_bytes, mode
):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("NVIDIA CUDA required")

    buffers = 8
    rows = 2 * num_locs + 4
    r = torch.arange(rows, device="cuda", dtype=torch.int64)[None, :, None]
    b = torch.arange(row_bytes, device="cuda", dtype=torch.int64)[None, None, :]
    k = torch.arange(buffers, device="cuda", dtype=torch.int64)[:, None, None]
    initial = (((r >> (8 * (b % 4))) ^ (17 * b + 29 * k)) & 255).to(torch.uint8)
    pool = initial.clone()

    idx = torch.arange(num_locs, dtype=torch.int32, device="cuda")
    if mode == "reverse":
        src, tgt = idx, idx.flip(0)
    elif mode == "eagle":
        src, tgt = 2 * idx, idx
    elif mode == "cycle":
        src, tgt = idx, (idx + 1) % num_locs
    elif mode == "right":
        src, tgt = idx, idx + 1
    else:
        src, tgt = idx + 1, idx

    expected = initial.clone()
    expected[:, tgt.long(), :] = initial[:, src.long(), :]

    data_ptrs = torch.tensor(
        [pool[i].data_ptr() for i in range(buffers)],
        dtype=torch.uint64,
        device="cuda",
    )
    strides = torch.full((buffers,), row_bytes, dtype=torch.int64, device="cuda")
    config = {
        "bytes_per_tile": tile,
        "byte_tiles": triton.cdiv(row_bytes, tile),
        "num_warps": num_warps,
    }

    for _ in range(20):
        pool.copy_(initial)
        copy_all_layer_kv_cache_func(
            data_ptrs,
            strides,
            tgt,
            src,
            num_locs,
            triton.next_power_of_2(num_locs),
            config,
        )
        assert torch.equal(pool, expected)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
