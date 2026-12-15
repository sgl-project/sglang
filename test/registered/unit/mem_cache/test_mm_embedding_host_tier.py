"""SGLANG_VLM_HOST_CACHE_SIZE_MB: the multimodal embedding cache's pinned host tier.

Every comparison is bitwise (torch.equal on uint8 views), never allclose.

    python -m pytest test/registered/unit/mem_cache/test_mm_embedding_host_tier.py -v
"""

import sys
from dataclasses import dataclass

import pytest
import torch

from sglang.srt.mem_cache.multimodal_cache import (
    EmbeddingResult,
    MultiModalStaticCache,
    _HostTier,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

# Odd sizes, 1-D / 2-D / 3-D, one element, a wide row, an int dtype.
CASES = [
    ((7, 13), torch.bfloat16),
    ((1, 1), torch.float16),
    ((3, 5, 2), torch.float32),
    ((129, 4608), torch.bfloat16),
    ((1001,), torch.float16),
    ((2, 3, 7), torch.int32),
]


def _emb(shape, dtype, seed: int) -> EmbeddingResult:
    g = torch.Generator().manual_seed(seed)
    if dtype.is_floating_point:
        t = torch.randn(shape, generator=g).to(dtype)
    else:
        t = torch.randint(-(2**20), 2**20, shape, generator=g, dtype=dtype)
    return EmbeddingResult(embedding=t.cuda())


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


def _ring_copy(tier: _HostTier, key) -> torch.Tensor:
    start, n = tier.index[key][:2]
    return tier.buf[start : start + n]


def test_off_by_default():
    assert MultiModalStaticCache(1 << 20).host_tier is None
    assert MultiModalStaticCache(1 << 20, 0).host_tier is None
    assert MultiModalStaticCache(0, 4096).host_tier is None  # never evicts
    cache = MultiModalStaticCache(1 << 20, 4096)
    assert cache.host_tier.buf.numel() == 4096


@cuda
def test_spill_leaves_the_device_lru_unchanged_and_copies_bitwise():
    embs = [(i, _emb(s, d, i)) for i, (s, d) in enumerate(CASES * 3)]
    max_size = 2 * 129 * 4608 * 2 + 4096
    off = MultiModalStaticCache(max_size)
    on = MultiModalStaticCache(max_size, 64 << 20)
    for key, e in embs:
        assert off.set(key, e) == on.set(key, e)
        assert list(off.mm_cache) == list(on.mm_cache)
        assert off.current_size == on.current_size
        for k in (0, key - 1):
            if k in off.mm_cache:  # a hit: same entry, same LRU move
                assert off.get_single(k) is on.get_single(k)
    torch.cuda.synchronize()
    evicted = [k for k, _ in embs if k not in on.mm_cache]
    assert evicted and sorted(on.host_tier.index) == evicted
    for key, e in embs:
        if key in on.host_tier.index:
            assert torch.equal(_ring_copy(on.host_tier, key), _bytes(e.embedding))


@cuda
def test_ring_wraps_and_overwrites_the_oldest_copies():
    tier = _HostTier(4096)
    embs = {k: _emb((750,), torch.float16, k) for k in range(5)}  # 1500 B each
    for k in range(4):
        tier.spill(k, embs[k])
    # Offsets: 0 at 0, 1 at 1536; 2 wraps to 0 (drops 0); 3 at 1536 (drops 1).
    assert [(k, tier.index[k][0]) for k in tier.index] == [(2, 0), (3, 1536)]
    tier.spill(3, embs[4])  # a re-spilled key replaces its old copy: wraps, drops 2
    torch.cuda.synchronize()
    assert [(k, tier.index[k][0]) for k in tier.index] == [(3, 0)]
    assert torch.equal(_ring_copy(tier, 3), _bytes(embs[4].embedding))


@cuda
def test_spill_waits_for_the_callers_stream():
    cache = MultiModalStaticCache(4096, 1 << 20)
    e = _emb((1024,), torch.float32, 0)  # 4096 B: the next set evicts it
    cache.set(0, e)
    torch.cuda._sleep(100_000_000)  # the last write below is still queued at the spill
    e.embedding.fill_(3.0)
    cache.set(1, _emb((1024,), torch.float32, 1))
    torch.cuda.synchronize()
    filled = _bytes(torch.full((1024,), 3.0))
    assert torch.equal(_ring_copy(cache.host_tier, 0), filled)


@dataclass(kw_only=True)
class _TaggedResult(EmbeddingResult):
    tag: int = 0


_SPECIAL_BITS = {
    torch.float32: (
        torch.uint32,
        (
            0,
            0x80000000,
            0x00000001,
            0x80000001,
            0x7F800000,
            0xFF800000,
            0x7FC00101,
            0xFFC00203,
        ),
    ),
    torch.float16: (
        torch.uint16,
        (0, 0x8000, 0x0001, 0x8001, 0x7C00, 0xFC00, 0x7E01, 0xFE23),
    ),
    torch.bfloat16: (
        torch.uint16,
        (0, 0x8000, 0x0001, 0x8001, 0x7F80, 0xFF80, 0x7FC1, 0xFFE3),
    ),
}


@cuda
@pytest.mark.parametrize("dtype", _SPECIAL_BITS)
def test_one_eviction_batch_copies_only_eligible_special_values(dtype):
    storage_type, words = _SPECIAL_BITS[dtype]
    bits = torch.tensor(words, dtype=storage_type)
    values = bits.view(dtype).cuda()
    plain = EmbeddingResult(embedding=values)
    tagged = _TaggedResult(embedding=values.clone())
    size = 2 * values.numel() * values.element_size()
    replacement = EmbeddingResult(
        embedding=torch.empty(2 * values.numel(), dtype=dtype, device=values.device)
    )
    off = MultiModalStaticCache(size)
    on = MultiModalStaticCache(size, 4096)

    for cache in (off, on):
        assert cache.set("plain", plain)
        assert cache.set("tagged", tagged)
        assert cache.set("replacement", replacement)
        assert list(cache.mm_cache) == ["replacement"]

    torch.cuda.synchronize()
    assert list(on.host_tier.index) == ["plain"]
    assert torch.equal(_ring_copy(on.host_tier, "plain"), bits.view(torch.uint8))


@cuda
def test_spill_skips_what_it_cannot_copy_whole():
    tier = _HostTier(4096)
    tier.spill("subclass", _TaggedResult(embedding=torch.ones(4, device="cuda")))
    tier.spill("cpu", EmbeddingResult(embedding=torch.ones(4)))
    tier.spill("too_big", EmbeddingResult(embedding=torch.ones(2048, device="cuda")))
    tier.spill("empty", EmbeddingResult(embedding=torch.ones(0, device="cuda")))
    tier.spill("strided", EmbeddingResult(embedding=torch.ones(8, 4, device="cuda").T))
    assert not tier.index


@cuda
def test_host_readback_returns_a_compact_cpu_copy():
    tier = _HostTier(1 << 20)
    entry = _emb((17, 13), torch.bfloat16, 41)
    assert tier.spill(b"key", entry)

    restored = tier.get(b"key")
    assert restored is not None
    assert restored.device.type == "cpu"
    assert restored.is_pinned()
    assert restored.shape == entry.embedding.shape
    assert restored.dtype == entry.embedding.dtype
    assert (
        restored.untyped_storage().nbytes()
        == restored.numel() * restored.element_size()
    )
    assert torch.equal(_bytes(restored), _bytes(entry.embedding))


@cuda
def test_host_readback_is_not_aliased_by_ring_reuse():
    tier = _HostTier(4096)
    first = _emb((750,), torch.float16, 1)  # 1500 B
    second = _emb((750,), torch.float16, 2)
    assert tier.spill(b"first", first)
    restored = tier.get(b"first")
    expected = restored.clone()

    assert tier.spill(b"second", second)
    assert tier.spill(b"third", second)
    assert tier.spill(b"fourth", second)  # wraps over the first copy
    assert torch.equal(restored, expected)


@cuda
def test_oversized_device_entry_spills_directly_to_host():
    entry = _emb((129, 4608), torch.bfloat16, 3)
    cache = MultiModalStaticCache(1024, entry.embedding.numel() * 2)
    assert cache.set(b"large", entry)
    assert not cache.mm_cache
    assert cache.current_size == 0
    assert cache.has(b"large")

    restored = cache.get_single(b"large")
    assert restored is not None
    assert restored.embedding.device.type == "cpu"
    assert torch.equal(_bytes(restored.embedding), _bytes(entry.embedding))


@cuda
def test_resetting_host_key_does_not_create_device_duplicate():
    cache = MultiModalStaticCache(1024, 4 << 20)
    large = _emb((129, 4608), torch.bfloat16, 5)
    small = _emb((4, 4), torch.bfloat16, 6)
    assert cache.set(b"key", large)
    assert cache.set(b"key", small)
    assert b"key" in cache.host_tier.index
    assert b"key" not in cache.mm_cache


@cuda
def test_free_removes_both_tiers_even_if_both_are_present():
    cache = MultiModalStaticCache(4096, 4 << 20)
    large = _emb((129, 4608), torch.bfloat16, 7)
    small = _emb((4, 4), torch.bfloat16, 8)
    assert cache.set(b"key", large)
    cache.mm_cache[b"key"] = small
    cache.current_size += small.embedding.untyped_storage().nbytes()
    assert b"key" in cache.mm_cache
    assert b"key" in cache.host_tier.index

    assert cache.free(b"key", None)
    assert b"key" not in cache.mm_cache
    assert b"key" not in cache.host_tier.index


@cuda
def test_oversized_set_does_not_read_back_for_immediate_use(monkeypatch):
    cache = MultiModalStaticCache(1024, 4 << 20)
    entry = _emb((129, 4608), torch.bfloat16, 9)

    def fail_get(_key):
        raise AssertionError("immediate use must keep the original device tensor")

    monkeypatch.setattr(cache.host_tier, "get", fail_get)
    assert cache.set(b"large", entry)
    assert cache.get_single(b"large", allow_host=False) is None


@cuda
def test_host_ring_too_small_rejects_oversized_entry():
    entry = _emb((129, 4608), torch.bfloat16, 10)
    cache = MultiModalStaticCache(1024, 1024)
    assert not cache.set(b"large", entry)
    assert not cache.has(b"large")


@cuda
def test_combined_hash_reads_back_from_host():
    entry = _emb((129, 4608), torch.bfloat16, 11)
    cache = MultiModalStaticCache(1024, 4 << 20)
    combined = cache.combine_hashes([b"a", b"b"])
    assert cache.set(combined, entry)
    restored = cache.get([b"a", b"b"])
    assert restored is not None
    assert restored.embedding.device.type == "cpu"
    assert torch.equal(_bytes(restored.embedding), _bytes(entry.embedding))


@cuda
def test_clear_discards_pending_spill():
    cache = MultiModalStaticCache(1024, 4 << 20)
    entry = _emb((129, 4608), torch.bfloat16, 12)
    assert cache.set(b"large", entry)
    cache.clear()
    torch.cuda.synchronize()
    assert not cache.host_tier.index
    assert cache.get_single(b"large") is None


@cuda
def test_non_cuda_or_noncontiguous_oversized_entry_is_rejected():
    cpu_cache = MultiModalStaticCache(1024, 4 << 20)
    cpu_entry = EmbeddingResult(embedding=torch.ones(1024, 1024))
    assert not cpu_cache.set(b"cpu", cpu_entry)

    cuda_cache = MultiModalStaticCache(64, 4 << 20)
    strided = EmbeddingResult(embedding=torch.ones(8, 4, device="cuda").T)
    assert not cuda_cache.set(b"strided", strided)


@cuda
def test_host_entries_participate_in_has_free_and_clear():
    cache = MultiModalStaticCache(1024, 4 << 20)
    entry = _emb((129, 4608), torch.bfloat16, 4)
    assert cache.set(b"large", entry)
    assert cache.has(b"large")
    assert len(cache) == 1
    assert cache.free(b"large", None)
    assert not cache.has(b"large")
    assert len(cache) == 0
    assert cache.get_single(b"large") is None

    assert cache.set(b"large", entry)
    cache.clear()
    assert not cache.has(b"large")
    assert not cache.host_tier.index
    assert len(cache) == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
