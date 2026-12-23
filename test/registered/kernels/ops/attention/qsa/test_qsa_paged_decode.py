"""Unit tests for the paged QSA sparse-decode kernel.

``sparse_gqa_paged_decode_triton`` resolves each row's selected positions against
``req_to_token`` and reads K/V straight out of the pool, so no packed copy is
built per decode step. ``_decode_launch_config`` spreads one row's reduction over
several programs whenever there are fewer rows than the device can fill, and the
reference below is the dense torch computation over the same selected slots.
"""

import sys

import pytest
import torch

from sglang.srt.layers.attention.qsa import sparse_attn as sparse_attn_module
from sglang.srt.layers.attention.qsa.sparse_attn import (
    _decode_launch_config,
    qwen_sparse_valid_counts_triton,
    sparse_gqa_paged_decode_triton,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-small")

HEAD_DIM = 256
TOPK = 2051  # Qwen3.8-Flash-Next: 512 compressed blocks x ratio 4 + 3
POOL_ROWS = 8192


def _dense_reference(
    q, k_pool, v_pool, req_to_token, req_indices, indices, kv_lens, scale
):
    """Softmax over the selected slots, computed densely in fp32."""
    batch = q.shape[0]
    num_kv_heads = k_pool.shape[1]
    group = q.shape[1] // num_kv_heads
    out = torch.zeros_like(q, dtype=torch.float32)
    for row in range(batch):
        positions = indices[row, : int(kv_lens[row])].long()
        kept = positions >= 0
        slots = req_to_token[int(req_indices[row]), positions.clamp(min=0)].long()
        k = k_pool[slots[kept]].float()
        v = v_pool[slots[kept]].float()
        q_row = q[row].float().reshape(num_kv_heads, group, HEAD_DIM)
        scores = torch.einsum("hgd,mhd->hgm", q_row, k) * scale
        probabilities = torch.softmax(scores, dim=-1)
        out[row] = torch.einsum("hgm,mhd->hgd", probabilities, v).reshape(-1, HEAD_DIM)
    return out


def _make_inputs(batch, kv_lens, num_kv_heads, group, pool_dtype, device):
    generator = torch.Generator(device=device).manual_seed(0)
    q = torch.randn(
        batch, num_kv_heads * group, HEAD_DIM, generator=generator, device=device
    ).bfloat16()
    # An FP8 pool is the SM89+ case: Q stays bf16 and the kernel casts the rows.
    k_pool = (
        torch.randn(
            POOL_ROWS, num_kv_heads, HEAD_DIM, generator=generator, device=device
        )
        .bfloat16()
        .to(pool_dtype)
    )
    v_pool = (
        torch.randn(
            POOL_ROWS, num_kv_heads, HEAD_DIM, generator=generator, device=device
        )
        .bfloat16()
        .to(pool_dtype)
    )
    # Distinct slots per request, so a wrong req_to_token row cannot match.
    req_to_token = torch.randint(
        0, POOL_ROWS, (batch, 2600), generator=generator, device=device
    ).to(torch.int32)
    req_indices = torch.arange(batch, device=device, dtype=torch.int32)
    sequence_lens = torch.tensor(kv_lens, dtype=torch.int32, device=device)
    # The leading ``kv_len`` positions are the selected ones, then -1 padding.
    indices = torch.full((batch, TOPK), -1, dtype=torch.int32, device=device)
    for row in range(batch):
        indices[row, : int(kv_lens[row])] = torch.arange(
            int(kv_lens[row]), device=device, dtype=torch.int32
        )
    return q, k_pool, v_pool, req_to_token, req_indices, sequence_lens, indices


@pytest.mark.parametrize("pool_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("batch", [1, 4, 8, 32])
@pytest.mark.parametrize("kv_len", [192, 2048])
@pytest.mark.parametrize("num_kv_heads,group", [(2, 8), (1, 3)])
def test_paged_decode_matches_dense_reference(
    pool_dtype, batch, kv_len, num_kv_heads, group
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if pool_dtype == torch.float8_e4m3fn and torch.cuda.get_device_capability() < (
        8,
        9,
    ):
        pytest.skip("FP8 KV pool requires SM89+")
    device = torch.device("cuda")
    # Vary the per-row length: slot resolution and the row loop both key off it.
    kv_lens = [kv_len] * batch
    kv_lens[0] = max(1, kv_len // 3)
    q, k_pool, v_pool, req_to_token, req_indices, sequence_lens, indices = _make_inputs(
        batch, kv_lens, num_kv_heads, group, pool_dtype, device
    )
    counts = torch.empty(batch, dtype=torch.int32, device=device)
    qwen_sparse_valid_counts_triton(sequence_lens, indices, counts, batch, TOPK)
    assert counts.tolist() == [min(length, TOPK) for length in kv_lens]

    scale = HEAD_DIM**-0.5
    out = sparse_gqa_paged_decode_triton(
        q,
        k_pool,
        v_pool,
        req_to_token,
        req_indices,
        indices,
        counts,
        scale,
    )
    reference = _dense_reference(
        q, k_pool, v_pool, req_to_token, req_indices, indices, counts, scale
    )
    assert out.shape == q.shape and out.dtype == q.dtype
    # bf16 Q with an FP8 pool is the widest gap: e4m3 keeps three mantissa bits.
    atol = 1e-2 if pool_dtype == torch.bfloat16 else 5e-2
    torch.testing.assert_close(out.float(), reference, atol=atol, rtol=atol)


@pytest.mark.parametrize(
    "rows,expected",
    [
        (0, (8, 64)),  # an empty decode batch must not divide by zero
        (1, (8, 64)),
        (2, (8, 64)),
        (8, (8, 64)),
        (16, (4, 64)),
        (32, (2, 64)),
        (64, (1, 128)),
        (128, (1, 128)),
        (256, (1, 128)),
    ],
)
def test_decode_launch_config(rows, expected, monkeypatch):
    monkeypatch.setattr(
        sparse_attn_module, "is_batch_invariant_mode_enabled", lambda: False
    )
    monkeypatch.setattr(
        sparse_attn_module, "_cuda_shared_memory_optin", lambda device_index: None
    )
    num_splits, block_n, num_warps, num_stages = _decode_launch_config(rows)
    assert (num_splits, block_n) == expected
    assert (num_warps, num_stages) == (4, 2)


def test_decode_launch_config_stays_within_split_bounds(monkeypatch):
    monkeypatch.setattr(
        sparse_attn_module, "is_batch_invariant_mode_enabled", lambda: False
    )
    splits = [
        _decode_launch_config(rows, shared_memory_limit=None)[0]
        for rows in range(1, 257)
    ]
    assert all(1 <= value <= 8 for value in splits)
    # Rows are the parallel dimension: more rows never need more splits.
    assert splits == sorted(splits, reverse=True)


def test_decode_launch_config_sm86_large_batch(monkeypatch):
    monkeypatch.setattr(
        sparse_attn_module, "is_batch_invariant_mode_enabled", lambda: False
    )
    # RTX 3080 / A10 / L4 class opt-in limit.  The 128x2 launch needs 143360 B;
    # the 64x2 fallback measured 76032 B on A100 / Triton 3.8.
    num_splits, block_n, _, num_stages = _decode_launch_config(
        64, shared_memory_limit=101376
    )
    assert (num_splits, block_n, num_stages) == (1, 64, 2)
    assert (
        sparse_attn_module._decode_shared_memory_estimate(
            block_n, num_stages, HEAD_DIM, 16
        )
        <= 101376
    )


@pytest.mark.parametrize("limit", [101376, 65536, 49152, 32768, 24576])
def test_decode_launch_config_never_exceeds_shared_memory(monkeypatch, limit):
    monkeypatch.setattr(
        sparse_attn_module, "is_batch_invariant_mode_enabled", lambda: False
    )
    for rows in (1, 2, 8, 16, 32, 64, 128):
        num_splits, block_n, _, num_stages = _decode_launch_config(
            rows, shared_memory_limit=limit
        )
        assert 1 <= num_splits <= 8
        required = sparse_attn_module._decode_shared_memory_estimate(
            block_n, num_stages, HEAD_DIM, 16
        )
        assert required <= limit, (rows, block_n, num_stages, required, limit)


def test_decode_launch_config_deterministic_is_row_invariant(monkeypatch):
    monkeypatch.setattr(
        sparse_attn_module, "is_batch_invariant_mode_enabled", lambda: True
    )
    configs = {
        rows: _decode_launch_config(rows, shared_memory_limit=101376)
        for rows in (1, 2, 4, 8, 16, 32, 64, 128, 256)
    }
    assert len(set(configs.values())) == 1
    assert configs[1] == (1, 64, 4, 2)


def test_decode_launch_config_rejects_impossible_head(monkeypatch):
    monkeypatch.setattr(
        sparse_attn_module, "is_batch_invariant_mode_enabled", lambda: False
    )
    with pytest.raises(RuntimeError, match="No shared-memory configuration"):
        _decode_launch_config(64, head_dim=1024, block_m=16, shared_memory_limit=16384)


def _run_paged_decode(q, k_pool, v_pool, req_to_token, req_indices, indices, kv_lens):
    counts = torch.empty(q.shape[0], dtype=torch.int32, device=q.device)
    qwen_sparse_valid_counts_triton(
        kv_lens, indices, counts, q.shape[0], indices.shape[1]
    )
    return sparse_gqa_paged_decode_triton(
        q,
        k_pool,
        v_pool,
        req_to_token,
        req_indices,
        indices,
        counts,
        HEAD_DIM**-0.5,
    )


def _make_batch_invariance_inputs(batch, kv_len=2048):
    num_kv_heads, group = 1, 8
    q, k_pool, v_pool, req_to_token, req_indices, sequence_lens, indices = _make_inputs(
        batch,
        [kv_len] * batch,
        num_kv_heads,
        group,
        torch.bfloat16,
        torch.device("cuda"),
    )
    # _make_inputs deliberately varies row 0's length.  This test compares the
    # same full-length row in isolation and inside a batch.
    sequence_lens.fill_(kv_len)
    for row in range(batch):
        indices[row, :kv_len] = torch.arange(kv_len, device="cuda", dtype=torch.int32)
    return q, k_pool, v_pool, req_to_token, req_indices, sequence_lens, indices


def test_paged_decode_deterministic_batch_invariance(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setattr(
        sparse_attn_module, "is_batch_invariant_mode_enabled", lambda: True
    )
    batch = 32
    q, k_pool, v_pool, req_to_token, req_indices, sequence_lens, indices = (
        _make_batch_invariance_inputs(batch)
    )
    combined = _run_paged_decode(
        q, k_pool, v_pool, req_to_token, req_indices, indices, sequence_lens
    )
    first_req = req_to_token[:1]
    single = _run_paged_decode(
        q[:1],
        k_pool,
        v_pool,
        first_req,
        req_indices[:1],
        indices[:1],
        sequence_lens[:1],
    )
    torch.testing.assert_close(combined[:1], single, rtol=0, atol=0)
    assert torch.equal(combined[:1], single)


def test_paged_decode_sm86_shared_memory_fallback(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.get_device_capability() >= (9, 0):
        pytest.skip("SM86 resource path is emulated on pre-Hopper only")
    monkeypatch.setattr(
        sparse_attn_module, "is_batch_invariant_mode_enabled", lambda: False
    )
    monkeypatch.setattr(
        sparse_attn_module,
        "_cuda_shared_memory_optin",
        lambda device_index: 101376,
    )
    original_launch_config = sparse_attn_module._decode_launch_config
    launch_configs = []

    def record_launch_config(*args, **kwargs):
        config = original_launch_config(*args, **kwargs)
        launch_configs.append((args, config))
        return config

    monkeypatch.setattr(
        sparse_attn_module, "_decode_launch_config", record_launch_config
    )
    # One KV head means batch 64 gives 64 rows: the launcher first prefers
    # BLOCK_N=128, rejects its 143360-byte estimate, then falls back to 64.
    # Batch 32 already prefers 64 and would not exercise that transition.
    batch, kv_len = 64, 2048
    q, k_pool, v_pool, req_to_token, req_indices, sequence_lens, indices = (
        _make_batch_invariance_inputs(batch, kv_len)
    )
    out = _run_paged_decode(
        q, k_pool, v_pool, req_to_token, req_indices, indices, sequence_lens
    )
    assert any(
        args and args[0] == 64 and config[1] == 64 and config[3] == 2
        for args, config in launch_configs
    ), launch_configs
    reference = _dense_reference(
        q,
        k_pool,
        v_pool,
        req_to_token,
        req_indices,
        indices,
        sequence_lens,
        HEAD_DIM**-0.5,
    )
    torch.testing.assert_close(out.float(), reference, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
