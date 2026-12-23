# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sglang.multimodal_gen.runtime.vla.prefix_cache import (
    PrefixContext,
    VLADensePrefixCache,
    VLAPrefixCacheManager,
)


def _context() -> PrefixContext:
    return PrefixContext(
        past_key_values=("kv",),
        prefix_pad_masks=torch.ones(1, 3, dtype=torch.bool),
        prefix_len=3,
    )


def test_pi05_prefix_cache_full_hit_returns_context():
    manager = VLAPrefixCacheManager(max_entries=4)
    key = "a"
    context = _context()

    manager.put(key, context)
    cached = manager.get(key)

    assert cached is context
    assert context.cache_key_digest == key


def test_pi05_prefix_cache_different_key_misses():
    manager = VLAPrefixCacheManager(max_entries=4)
    manager.put("a", _context())

    assert manager.get("b") is None


def test_pi05_prefix_cache_zero_capacity_does_not_retain_context():
    manager = VLAPrefixCacheManager(max_entries=0)
    context = _context()

    manager.put("a", context)

    assert manager.get("a") is None
    assert context.cache_key_digest is None


def test_pi05_prefix_cache_evicts_least_recently_used_entry():
    manager = VLAPrefixCacheManager(max_entries=2)
    context_a = _context()
    context_b = _context()
    context_c = _context()
    manager.put("a", context_a)
    manager.put("b", context_b)
    assert manager.get("a") is context_a

    manager.put("c", context_c)

    assert manager.get("a") is context_a
    assert manager.get("b") is None
    assert manager.get("c") is context_c


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
@pytest.mark.parametrize("tokens", [1, 8])
@pytest.mark.parametrize("layout", ["rotated", "shared_qkv", "shared_kv"])
def test_dense_prefix_cache_retains_only_kv(device, tokens, layout):
    # Model a fused projection, including the contiguous single-token V view.
    width = 4
    q_width = 0 if layout == "shared_kv" else 8 * width
    projection = torch.arange(
        tokens * (q_width + 2 * width), dtype=torch.bfloat16, device=device
    ).view(1, tokens, -1)
    _, k, v = projection.split([q_width, width, width], dim=-1)
    k, v = k.unsqueeze(1), v.unsqueeze(1)
    if layout == "rotated":
        k = k + 1

    cache = VLADensePrefixCache()
    out_k, out_v = cache.update(k, v, 0)
    assert out_k is k and out_v is v
    cached_k, cached_v = cache.get_prefix(0)
    assert torch.equal(cached_k, k) and torch.equal(cached_v, v)
    storages = {
        t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
        for t in (cached_k, cached_v)
    }
    assert sum(storages.values()) == k.nbytes + v.nbytes
    assert (cached_k is k) == (layout != "shared_qkv")
    assert (cached_v is v) == (layout == "shared_kv")


def test_dense_prefix_cache_keeps_overlapping_views():
    # Materializing both views would grow the allocation from four to six rows.
    storage = torch.randn(1, 1, 4, 8)
    k, v = storage[:, :, :3], storage[:, :, 1:]
    cache = VLADensePrefixCache()
    cache.update(k, v, 0)
    cached_k, cached_v = cache.get_prefix(0)
    assert cached_k is k and cached_v is v


def test_dense_prefix_cache_keeps_full_storage_views():
    k = torch.randn(1, 1, 3, 4)
    v = torch.randn(1, 1, 4, 3).transpose(-1, -2)
    assert not v.is_contiguous()
    cache = VLADensePrefixCache()
    cache.update(k, v, 0)
    assert cache.get_prefix(0)[1] is v


def test_dense_prefix_cache_append_and_read_only_reuse():
    k = torch.randn(1, 1, 3, 4)
    v = torch.randn(1, 1, 8, 4)[:, :, -3:]
    assert v.is_contiguous()
    cache = VLADensePrefixCache()
    cache.update(k, v, 0)
    cached_v = cache.get_prefix(0)[1]
    assert cached_v.untyped_storage().nbytes() == v.nbytes

    suffix = torch.randn(1, 1, 1, 4)
    reader = VLADensePrefixCache(cache, read_only=True)
    for target in (reader, cache):
        out_k, out_v = target.update(suffix, suffix, 0)
        assert torch.equal(out_k, torch.cat([k, suffix], dim=-2))
        assert torch.equal(out_v, torch.cat([v, suffix], dim=-2))
    assert reader.get_prefix(0)[1] is cached_v
    assert cache.get_prefix(0)[1] is out_v
