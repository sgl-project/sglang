"""KV-cache move kernels address slots past 2 GiB from the pool start.

Each per-layer pool here is just over 2 GiB, so the last slots start past int32
byte offsets. The kernels must widen slot and stride offsets to int64 even when
the locations or strides they are given are int32, and write the target rows in
place. The MLA scale writer also skips negative padding locations.
"""

import sys

import pytest
import torch
import triton

from sglang.kernels.ops.kvcache.cache_move import (
    copy_all_layer_kv_cache_func,
    set_kv_buffer_prefix_valid_tiled,
    set_kv_buffer_prefix_valid_tiled_fp8,
)
from sglang.kernels.ops.kvcache.mla_buffer import set_mla_kv_scale_buffer_triton
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

ROW_BYTES = 2048
INT32_MAX = 2**31 - 1
FIRST_SLOT_PAST_INT32 = INT32_MAX // ROW_BYTES + 1  # 1048576
NUM_SLOTS = FIRST_SLOT_PAST_INT32 + 16
# A low slot, the last slot below 2 GiB, and slots past it.
BOUNDARY_SLOTS = (3, FIRST_SLOT_PAST_INT32 - 1, FIRST_SLOT_PAST_INT32, NUM_SLOTS - 1)
SENTINEL = 0xA5
# K and V rows share one pool row: [K half | V half].
HALF_BYTES = ROW_BYTES // 2
HEADS = 8
HEAD_BYTES = HALF_BYTES // HEADS


@pytest.fixture(scope="module")
def raw_pool():
    """A guard row followed by the pool; a write at slot -1 lands in the guard row."""
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("CUDA required")
    pool_bytes = (NUM_SLOTS + 1) * ROW_BYTES
    if torch.cuda.mem_get_info()[0] < pool_bytes + (512 << 20):
        pytest.skip("Needs a GPU with ~2.6 GiB free")
    raw = torch.empty((NUM_SLOTS + 1, ROW_BYTES), dtype=torch.uint8, device="cuda")
    yield raw
    del raw
    torch.cuda.empty_cache()


def _boundary_loc(padding: bool = False) -> torch.Tensor:
    slots = [*BOUNDARY_SLOTS, -1] if padding else list(BOUNDARY_SLOTS)
    return torch.tensor(slots, dtype=torch.int32, device="cuda")


def _assert_guard_untouched(raw: torch.Tensor):
    assert torch.all(raw[0] == SENTINEL), "slot -1 was written before the pool"


def _kv_pages(raw: torch.Tensor, page: int, dtype: torch.dtype):
    """K and V caches as HND pages [pages, heads, page, head]; page 1 is slot rows."""
    pages = raw[1:].view(NUM_SLOTS // page, 2, HEADS, page, HEAD_BYTES).view(dtype)
    return pages[:, 0], pages[:, 1]


def _slot_row(cache: torch.Tensor, slot: int, page: int) -> torch.Tensor:
    return cache[slot // page, :, slot % page, :].reshape(-1)


@pytest.mark.parametrize("page", [1, 16])
def test_prefix_valid_tiled_past_int32(raw_pool, page):
    raw_pool.fill_(SENTINEL)
    k_cache, v_cache = _kv_pages(raw_pool, page, torch.uint8)
    loc = _boundary_loc()
    n = loc.numel()
    src_k = torch.randint(0, 256, (n, HALF_BYTES), dtype=torch.uint8, device="cuda")
    src_v = torch.randint(0, 256, (n, HALF_BYTES), dtype=torch.uint8, device="cuda")
    commit_lens = torch.tensor([n], dtype=torch.int32, device="cuda")
    tile = 128

    set_kv_buffer_prefix_valid_tiled[(1, n, triton.cdiv(HALF_BYTES, tile))](
        src_k,
        src_v,
        k_cache,
        v_cache,
        loc.view(1, n),
        commit_lens,
        src_k.stride(0),
        src_v.stride(0),
        k_cache.stride(0),
        v_cache.stride(0),
        n,
        ROW_BYTES=HALF_BYTES,
        BYTES_PER_TILE=tile,
        PAGE=page,
        HEAD_BYTES=HEAD_BYTES,
        num_warps=4,
        num_stages=2,
    )
    torch.cuda.synchronize()

    for i, slot in enumerate(BOUNDARY_SLOTS):
        torch.testing.assert_close(_slot_row(k_cache, slot, page), src_k[i])
        torch.testing.assert_close(_slot_row(v_cache, slot, page), src_v[i])


@pytest.mark.parametrize("page", [1, 16])
def test_prefix_valid_tiled_fp8_past_int32(raw_pool, page):
    raw_pool.fill_(SENTINEL)
    fp8 = torch.float8_e4m3fn
    k_cache, v_cache = _kv_pages(raw_pool, page, fp8)
    loc = _boundary_loc()
    n = loc.numel()
    src_k = torch.randn((n, HALF_BYTES), dtype=torch.bfloat16, device="cuda")
    src_v = torch.randn((n, HALF_BYTES), dtype=torch.bfloat16, device="cuda")
    commit_lens = torch.tensor([n], dtype=torch.int32, device="cuda")
    tile = 64

    set_kv_buffer_prefix_valid_tiled_fp8[(1, n, triton.cdiv(HALF_BYTES, tile))](
        src_k,
        src_v,
        k_cache,
        v_cache,
        loc.view(1, n),
        commit_lens,
        1.0,
        1.0,
        src_k.stride(0),
        src_v.stride(0),
        k_cache.stride(0),
        v_cache.stride(0),
        n,
        ROW_ELEMS=HALF_BYTES,
        ELEMS_PER_TILE=tile,
        FP8_MAX=torch.finfo(fp8).max,
        PAGE=page,
        HEAD_ELEMS=HEAD_BYTES,
        num_warps=4,
        num_stages=2,
    )
    torch.cuda.synchronize()

    for i, slot in enumerate(BOUNDARY_SLOTS):
        for cache, src in ((k_cache, src_k), (v_cache, src_v)):
            torch.testing.assert_close(
                _slot_row(cache, slot, page).view(torch.uint8),
                src[i].to(fp8).view(torch.uint8),
            )


def test_copy_all_layer_kv_cache_past_int32(raw_pool):
    pool = raw_pool[1:]
    pool.random_(0, 256)
    src = torch.tensor(BOUNDARY_SLOTS, dtype=torch.int32, device="cuda")
    # Each low slot copies above 2 GiB and each high slot copies below it.
    tgt = torch.tensor(
        [FIRST_SLOT_PAST_INT32 + 1, 4, FIRST_SLOT_PAST_INT32 - 2, NUM_SLOTS - 2],
        dtype=torch.int32,
        device="cuda",
    )
    expected = pool[src.long()].clone()
    data_ptrs = torch.tensor([pool.data_ptr()], dtype=torch.uint64, device="cuda")
    strides = torch.tensor([ROW_BYTES], dtype=torch.int32, device="cuda")
    config = {"bytes_per_tile": 512, "byte_tiles": ROW_BYTES // 512, "num_warps": 4}

    copy_all_layer_kv_cache_func(
        data_ptrs, strides, tgt, src, src.numel(), src.numel(), config
    )
    # An empty move is a no-op rather than a zero-width tl.arange.
    copy_all_layer_kv_cache_func(data_ptrs, strides, tgt[:0], src[:0], 0, 0, config)
    torch.cuda.synchronize()

    torch.testing.assert_close(pool[tgt.long()], expected)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="CUDA required",
)
def test_chunked_move_takes_no_memory():
    """A pool move larger than one launch takes no GPU memory, since the KV pool may
    have left none, and reads every source row before a later chunk overwrites it."""
    pool = MHATokenToKVPool(
        size=1024,
        page_size=1,
        dtype=torch.bfloat16,
        head_num=2,
        head_dim=64,
        layer_num=2,
        device="cuda",
        enable_memory_saver=False,
        enable_alt_stream=False,
        enable_kv_cache_copy=True,
    )
    buffers = [*pool.k_buffer, *pool.v_buffer]
    for buf in buffers:
        buf.copy_(torch.randn_like(buf))
    # Rows 201-300 are both read and written, always in different chunks.
    tgt = torch.arange(1, 301, device="cuda")
    src = tgt + 200
    expected = [buf[src] for buf in buffers]

    torch.cuda.synchronize()
    free_before = torch.cuda.mem_get_info()[0]
    pool.move_kv_cache(tgt, src)
    torch.cuda.synchronize()
    taken = free_before - torch.cuda.mem_get_info()[0]

    assert taken < 64 << 20, f"the move took {taken >> 20} MiB of GPU memory"
    for buf, rows in zip(buffers, expected):
        torch.testing.assert_close(buf[tgt], rows, rtol=0, atol=0)


def test_set_mla_kv_scale_buffer_past_int32(raw_pool):
    raw_pool.fill_(SENTINEL)
    kv_buffer = raw_pool[1:].view(NUM_SLOTS, 1, ROW_BYTES)
    loc = _boundary_loc(padding=True)
    n = loc.numel()
    rope_dim = 32
    nope = torch.randint(
        0, 256, (n, 1, ROW_BYTES - rope_dim), dtype=torch.uint8, device="cuda"
    )
    rope = torch.randint(0, 256, (n, 1, rope_dim), dtype=torch.uint8, device="cuda")

    set_mla_kv_scale_buffer_triton(kv_buffer, loc, nope, rope)
    torch.cuda.synchronize()

    for i, slot in enumerate(BOUNDARY_SLOTS):
        torch.testing.assert_close(
            kv_buffer[slot, 0], torch.cat((nope[i, 0], rope[i, 0]))
        )
    _assert_guard_untouched(raw_pool)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
