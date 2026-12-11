"""quantize_k_cache_store (quantize an fp8_ds_mla row straight into the cache)
against quantize_k_cache_separate followed by the row scatter, byte for byte."""

import sys

import pytest
import torch

from sglang.kernels.ops.kvcache.mla_buffer import _set_mla_kv_buffer_impl
from sglang.kernels.ops.quantization.dsa_quant_k_cache import (
    quantize_k_cache_separate,
    quantize_k_cache_store,
)
from sglang.test.ci.ci_register import register_amd_ci

# backend-specific: MLATokenToKVPool takes quantize_k_cache_store on ROCm only
register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

DEVICE = "cuda"
NOPE, CACHE_ROWS = 512, 4096
# Kimi-K3.1 decode / verify: 1 to 24 requests of 6 rows
ROW_COUNTS = (6, 12, 36, 96, 144)


def _latents(rows: int, rope: int, seed: int):
    """Graph-padded rows (loc 0) and strided latent views, as a layer passes them."""
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    padded = rows + 3
    latent = (
        torch.randn(padded, NOPE + rope + 32, device=DEVICE, generator=gen) * 3
    ).to(torch.bfloat16)
    k_nope = latent[:, :NOPE].unsqueeze(1)
    k_rope = latent[:, NOPE : NOPE + rope].unsqueeze(1)
    return k_nope, k_rope, gen


def _random_bytes(gen, *shape):
    return torch.randint(0, 255, shape, dtype=torch.uint8, device=DEVICE, generator=gen)


@pytest.mark.parametrize("rope", [64, 0])
@pytest.mark.parametrize("scale_ue8m0", [False, True])
@pytest.mark.parametrize("world", [1, 8])
@pytest.mark.parametrize("rows", ROW_COUNTS)
def test_store_matches_quantize_then_scatter(rope, scale_ue8m0, world, rows):
    k_nope, k_rope, gen = _latents(rows, rope, seed=rows + world + rope)
    loc = torch.zeros(rows + 3, dtype=torch.int64, device=DEVICE)
    slots = torch.randperm(CACHE_ROWS * world - world, device=DEVICE, generator=gen)
    loc[:rows] = slots[:rows] + world
    cache = _random_bytes(gen, CACHE_ROWS, 1, NOPE + 16 + 2 * rope)
    quantized = quantize_k_cache_separate(k_nope, k_rope, scale_ue8m0=scale_ue8m0)
    for rank in range(world):
        expected, actual = cache.clone(), cache.clone()
        if rope:
            _set_mla_kv_buffer_impl(
                expected,
                loc,
                *quantized,
                reserved_skip_index=0,
                dcp_world_size=world,
                dcp_rank=rank,
            )
        else:
            # The unfused no-RoPE scatter has no DCP owner rule; quantize_k_cache_store
            # applies it, so the reference applies it here.
            own = (loc % world == rank) & (loc != 0)
            expected[loc[own] // world, 0] = quantized[0].reshape(rows + 3, -1)[own]
        quantize_k_cache_store(
            actual,
            loc,
            k_nope,
            k_rope,
            scale_ue8m0=scale_ue8m0,
            dcp_world_size=world,
            dcp_rank=rank,
        )
        assert torch.equal(expected, actual), f"rank {rank}"


@pytest.mark.parametrize("scale_ue8m0", [False, True])
@pytest.mark.parametrize("rows", ROW_COUNTS)
def test_store_into_paged_rows_matches_quantize_then_scatter(scale_ue8m0, rows):
    rope, pages, page_size, gap = 64, 16, 64, 64
    row_bytes = NOPE + 16 + 2 * rope
    k_nope, k_rope, gen = _latents(rows, rope, seed=rows)
    loc = torch.zeros(rows + 3, dtype=torch.int64, device=DEVICE)
    slots = torch.randperm(pages * page_size - 1, device=DEVICE, generator=gen)
    loc[:rows] = slots[:rows] + 1
    page_stride = page_size * row_bytes + gap
    arena = _random_bytes(gen, pages * page_stride)

    def paged(raw):
        return raw.as_strided(
            (pages, page_size, 1, row_bytes), (page_stride, row_bytes, row_bytes, 1)
        )

    expected, actual = arena.clone(), arena.clone()
    k_nope_q, rest = quantize_k_cache_separate(k_nope, k_rope, scale_ue8m0=scale_ue8m0)
    packed = torch.cat(
        [k_nope_q.reshape(rows + 3, -1), rest.reshape(rows + 3, -1)], dim=-1
    )
    paged(expected)[loc[:rows] // page_size, loc[:rows] % page_size, 0] = packed[:rows]
    quantize_k_cache_store(paged(actual), loc, k_nope, k_rope, scale_ue8m0=scale_ue8m0)
    # the rows, and no byte between pages
    assert torch.equal(expected, actual)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
