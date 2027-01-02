import sys
from types import SimpleNamespace

import pytest
import sgl_kernel  # noqa: F401
import torch

from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    CPUFP8KVCacheMethod,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=14, suite="extra-test-cpu-intel")

torch.manual_seed(42)

DEVICE = "cpu"
CACHE_SIZE = 4096

# for fp8 KV stored as uint8, e.g. float8_e4m3fn and float8_e5m2
DTYPES = [torch.float16, torch.bfloat16, torch.uint8]
DTYPE_IDS = ["float16", "bfloat16", "uint8"]


def _store_cache_cpu(k, v, k_cache, v_cache, indices):
    row_dim = k.size(1) * k.size(2)
    torch.ops.sgl_kernel.store_cache_cpu(k, v, k_cache, v_cache, indices, row_dim)


def _random_tensor(shape, dtype):
    """FP8 KV is stored as uint8; randn is not implemented for Byte."""
    if dtype == torch.uint8:
        return torch.randint(0, 256, shape, dtype=torch.uint8, device=DEVICE)
    return torch.randn(shape, dtype=dtype, device=DEVICE)


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("num_heads", [1, 8, 16, 32])
@pytest.mark.parametrize("batch_size", [1, 7, 133])
def test_store_cache(batch_size, num_heads, head_dim, dtype):
    shape = (batch_size, num_heads, head_dim)
    cache_shape = (CACHE_SIZE, num_heads, head_dim)
    k = _random_tensor(shape, dtype)
    v = _random_tensor(shape, dtype)
    k_cache = _random_tensor(cache_shape, dtype)
    v_cache = _random_tensor(cache_shape, dtype)
    indices = torch.randperm(CACHE_SIZE, device=DEVICE, dtype=torch.int64)[:batch_size]

    k_cache_ref = k_cache.clone()
    v_cache_ref = v_cache.clone()
    k_cache_ref[indices] = k
    v_cache_ref[indices] = v

    _store_cache_cpu(k, v, k_cache, v_cache, indices)

    assert torch.equal(k_cache, k_cache_ref)
    assert torch.equal(v_cache, v_cache_ref)


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("num_heads", [1, 8])
@pytest.mark.parametrize("batch_size", [11])
def test_store_cache_int32_indices(batch_size, num_heads, head_dim, dtype):
    shape = (batch_size, num_heads, head_dim)
    cache_shape = (CACHE_SIZE, num_heads, head_dim)
    k = _random_tensor(shape, dtype)
    v = _random_tensor(shape, dtype)
    k_cache = _random_tensor(cache_shape, dtype)
    v_cache = _random_tensor(cache_shape, dtype)
    indices = torch.randperm(CACHE_SIZE, device=DEVICE, dtype=torch.int64)[
        :batch_size
    ].to(torch.int32)

    k_cache_ref = k_cache.clone()
    v_cache_ref = v_cache.clone()
    k_cache_ref[indices.long()] = k
    v_cache_ref[indices.long()] = v

    _store_cache_cpu(k, v, k_cache, v_cache, indices)

    assert torch.equal(k_cache, k_cache_ref)
    assert torch.equal(v_cache, v_cache_ref)


@pytest.mark.parametrize(
    ("k_scale", "v_scale"),
    [(None, None), (0.5, 0.25)],
    ids=["unit-scale-default", "non-unit-static-scale"],
)
def test_mha_fp8_e4m3_pool_decode_numerics(k_scale, v_scale):
    seq_len = 16
    num_heads = 2
    head_dim = 64
    num_kv_splits = 8
    sm_scale = head_dim**-0.5
    pool = MHATokenToKVPool(
        size=seq_len,
        page_size=1,
        dtype=torch.float8_e4m3fn,
        head_num=num_heads,
        head_dim=head_dim,
        layer_num=1,
        device=DEVICE,
        enable_memory_saver=False,
        quant_method=CPUFP8KVCacheMethod(),
    )
    layer = SimpleNamespace(layer_id=0)
    loc = torch.arange(seq_len, dtype=torch.int64, device=DEVICE)
    cache_k = torch.randn(
        (seq_len, num_heads, head_dim), dtype=torch.bfloat16, device=DEVICE
    )
    cache_v = torch.randn(
        (seq_len, num_heads, head_dim), dtype=torch.bfloat16, device=DEVICE
    )
    pool.set_kv_buffer(layer, loc, cache_k, cache_v, k_scale=k_scale, v_scale=v_scale)

    effective_k_scale = 1.0 if k_scale is None else k_scale
    effective_v_scale = 1.0 if v_scale is None else v_scale
    k_dequant = (pool.get_key_buffer(0).float() * effective_k_scale).to(torch.bfloat16)
    v_dequant = (pool.get_value_buffer(0).float() * effective_v_scale).to(
        torch.bfloat16
    )
    query = torch.randn((1, num_heads, head_dim), dtype=torch.bfloat16, device=DEVICE)
    output = torch.empty_like(query)
    req_to_token = loc.to(torch.int32).unsqueeze(0)
    req_pool_indices = torch.zeros(1, dtype=torch.int64, device=DEVICE)
    seq_lens = torch.full((1,), seq_len, dtype=torch.int64, device=DEVICE)
    attn_logits = torch.empty(
        (1, num_heads, num_kv_splits, head_dim + 1),
        dtype=torch.float32,
        device=DEVICE,
    )

    torch.ops.sgl_kernel.decode_attention_cpu(
        query,
        pool.get_key_buffer(0),
        pool.get_value_buffer(0),
        effective_k_scale,
        effective_v_scale,
        output,
        None,
        None,
        None,
        attn_logits,
        req_to_token,
        req_pool_indices,
        seq_lens,
        sm_scale,
        0.0,
        False,
        0,
        None,
        None,
    )

    output_ref = (
        torch.nn.functional.scaled_dot_product_attention(
            query.movedim(0, 1).unsqueeze(0),
            k_dequant[:seq_len].movedim(0, 1).unsqueeze(0),
            v_dequant[:seq_len].movedim(0, 1).unsqueeze(0),
            scale=sm_scale,
        )
        .squeeze(0)
        .movedim(1, 0)
    )
    torch.testing.assert_close(output, output_ref, atol=3e-2, rtol=1e-6)


def test_store_and_gather_fp4_index_k_cpu():
    torch.manual_seed(0)
    num_tokens = 12
    page_size = 4
    num_pages = 8
    x = torch.randn(num_tokens, 128, dtype=torch.bfloat16) * 0.5
    cache = torch.zeros(num_pages, page_size * 68, dtype=torch.uint8)
    slots = torch.tensor([0, 1, 2, 3, 5, 6, 9, 10, 14, 15, 20, 25], dtype=torch.long)

    torch.ops.sgl_kernel.store_fp4_index_k_cpu(x, cache, slots, page_size)
    out = torch.ops.sgl_kernel.gather_dequant_fp4_index_k_cpu(cache, slots, page_size)
    assert out.shape == x.shape
    assert out.dtype == torch.bfloat16
    cos_sim = torch.nn.functional.cosine_similarity(x.float(), out.float(), dim=-1)
    assert (cos_sim > 0.95).all()


@pytest.mark.parametrize("layout", [1, 2, 4, 5])
def test_store_paged_kv_and_rope_fake_quant_cpu(layout):
    torch.manual_seed(1)
    num_tokens = 6
    page_size = 4
    num_pages = 4
    row_bytes = page_size * (288 if layout in (2, 5) else 528)
    cache = torch.zeros(num_pages, row_bytes, dtype=torch.uint8)
    kv = torch.randn(num_tokens, 512, dtype=torch.bfloat16)
    indices = torch.arange(num_tokens, dtype=torch.long)

    torch.ops.sgl_kernel.store_paged_kv_cpu(kv, cache, indices, page_size, layout, None)
    assert cache.any()

    freqs = torch.view_as_complex(
        torch.stack([torch.ones(num_tokens, 32), torch.zeros(num_tokens, 32)], dim=-1)
    )
    fq = torch.ops.sgl_kernel.rope_fake_quant_fp4_cpu(kv, freqs, 64, True, None)
    assert fq.shape == kv.shape
    cos_sim = torch.nn.functional.cosine_similarity(kv.float(), fq.float(), dim=-1)
    assert (cos_sim > 0.95).all()


@pytest.mark.parametrize("layout", [1, 2, 4, 5])
def test_rmsnorm_rope_store_kv_cpu(layout):
    torch.manual_seed(2)
    B, H = 4, 4
    page_size = 4
    num_pages = 4
    row_bytes = page_size * (288 if layout in (2, 5) else 528)
    cache = torch.zeros(num_pages, row_bytes, dtype=torch.uint8)
    kv = torch.randn(B, 512, dtype=torch.bfloat16)
    kv_weight = torch.randn(512, dtype=torch.float32) * 0.5 + 1.0
    angles = torch.randn(16, 32, dtype=torch.float32)
    freqs_cis = torch.polar(torch.ones_like(angles), angles)
    positions = torch.tensor([0, 3, 7, 11], dtype=torch.long)
    out_loc = torch.tensor([0, 1, -1, 5], dtype=torch.long)
    q = torch.randn(B, H, 512, dtype=torch.bfloat16)
    q_ref = q.clone()

    torch.ops.sgl_kernel.rmsnorm_rope_store_kv_cpu(
        kv, kv_weight, 1e-6, freqs_cis, positions, out_loc, cache, page_size, layout, q
    )
    assert cache.any()

    # Verify q was roped in-place for all tokens, including out_loc == -1.
    f_real = torch.view_as_real(freqs_cis).flatten(-2)[positions]
    c = f_real[:, 0::2].unsqueeze(1)
    s = f_real[:, 1::2].unsqueeze(1)
    q_tail = q_ref[..., -64:].float()
    x, y = q_tail[..., 0::2], q_tail[..., 1::2]
    q_rot = torch.stack([x * c - y * s, y * c + x * s], dim=-1).flatten(-2).to(q.dtype)
    q_ref[..., -64:] = q_rot
    torch.testing.assert_close(q, q_ref, rtol=1e-2, atol=1e-2)


def test_kvcache_cpu_compile_fake_ops():
    from sglang.srt.model_executor.cpu_graph_runner import (
        register_fake_ops,
        register_inductor_fallback_ops,
    )

    register_fake_ops(1)
    register_inductor_fallback_ops()

    @torch.compile(fullgraph=True)
    def compiled_ops(x_idx, idx_cache, slots, kv, kv_w, freqs, pos, kv_cache):
        torch.ops.sgl_kernel.store_fp4_index_k_cpu(x_idx, idx_cache, slots, 4)
        gathered = torch.ops.sgl_kernel.gather_dequant_fp4_index_k_cpu(
            idx_cache, slots, 4
        )
        torch.ops.sgl_kernel.store_paged_kv_cpu(kv, kv_cache, slots, 4, 1, None)
        torch.ops.sgl_kernel.rmsnorm_rope_store_kv_cpu(
            kv, kv_w, 1e-6, freqs, pos, slots, kv_cache, 4, 1, None
        )
        fq = torch.ops.sgl_kernel.rope_fake_quant_fp4_cpu(kv, freqs, 64, True, pos)
        return gathered, fq

    x_idx = torch.randn(4, 128, dtype=torch.bfloat16)
    idx_cache = torch.zeros(4, 4 * 68, dtype=torch.uint8)
    slots = torch.arange(4, dtype=torch.long)
    kv = torch.randn(4, 512, dtype=torch.bfloat16)
    kv_w = torch.ones(512, dtype=torch.float32)
    freqs = torch.ones(8, 64, dtype=torch.float32)
    pos = torch.arange(4, dtype=torch.long)
    kv_cache = torch.zeros(4, 4 * 528, dtype=torch.uint8)

    gathered, fq = compiled_ops(
        x_idx, idx_cache, slots, kv, kv_w, freqs, pos, kv_cache
    )
    assert gathered.shape == (4, 128) and gathered.dtype == torch.bfloat16
    assert fq.shape == (4, 512) and fq.dtype == torch.bfloat16


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
