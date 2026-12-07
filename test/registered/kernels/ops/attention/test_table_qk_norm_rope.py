import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.qk_norm_rope import qk_norm_rope
from sglang.kernels.ops.attention.rope import apply_rope_inplace
from sglang.kernels.ops.attention.rotary_triton import triton_mrope_fused
from sglang.kernels.ops.attention.table_qk_norm_rope import table_qk_norm_rope_
from sglang.kernels.ops.layernorm.norm import fused_inplace_qknorm
from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


def separate(qkv, positions, qw, kw, cache, hq, hk, d, eps):
    q, k, _ = qkv.split([hq * d, hk * d, hk * d], dim=-1)
    q, k = q.view(qkv.shape[0], hq, d), k.view(qkv.shape[0], hk, d)
    fused_inplace_qknorm(q, k, qw, kw, eps)
    apply_rope_inplace(q, k, cache, positions, is_neox=True)


def assert_same_bits(actual, expected):
    # NaN payload bits are not part of the contract; signed zero is.
    nan = torch.isnan(expected)
    assert torch.equal(torch.isnan(actual), nan)
    assert torch.equal(actual.view(torch.int16)[~nan], expected.view(torch.int16)[~nan])


def inputs(d, batch, hq, hk, seed, padded=False, position_dtype=torch.int64):
    torch.manual_seed(seed)
    width = (hq + 2 * hk) * d
    storage = torch.randn(
        batch, width + 16 * padded, device="cuda", dtype=torch.bfloat16
    )
    x = storage[:, 8:-8] if padded else storage
    qw = (1 + torch.randn(d, device="cuda") * 0.2).bfloat16()
    kw = (1 + torch.randn(d, device="cuda") * 0.2).bfloat16()
    inv_freq = 1 / (10000 ** (torch.arange(0, d, 2, device="cuda").float() / d))
    angles = torch.arange(131072, device="cuda").float()[:, None] * inv_freq[None, :]
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1)
    positions = ((torch.arange(batch, device="cuda") * 7919 + seed) % 131072).to(
        position_dtype
    )
    return storage, x, positions, qw, kw, cache


@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize(
    "batch,hq,hk,padded,pos_dtype",
    [
        (0, 8, 2, False, torch.int64),
        (1, 32, 8, False, torch.int64),
        (4, 8, 2, True, torch.int32),
        (32, 32, 8, False, torch.int64),
        (129, 8, 2, True, torch.int64),
        (257, 7, 1, True, torch.int64),
    ],
)
def test_cuda_sequence_is_bit_exact(d, batch, hq, hk, padded, pos_dtype):
    """Replacing CUDA norm then RoPE must preserve their bytes and untouched V/padding."""
    storage, x, pos, qw, kw, cache = inputs(d, batch, hq, hk, 19, padded, pos_dtype)
    before = storage.clone()
    expected = x.clone()
    # The table operator's empty-input guard is a no-op; the CUDA reference
    # launcher itself does not accept an empty grid.
    if batch:
        separate(expected, pos, qw, kw, cache, hq, hk, d, 1e-6)
    table_qk_norm_rope_(x, pos, qw, kw, cache, hq, hk, d, 1e-6, match_cuda=True)
    assert_same_bits(x, expected)
    if padded:
        assert_same_bits(storage[:, :8], before[:, :8])
        assert_same_bits(storage[:, -8:], before[:, -8:])


@pytest.mark.parametrize("d,section", [(64, [16, 8, 8]), (128, [24, 20, 20])])
@pytest.mark.parametrize("layout", ["sections", "interleaved", "interleaved_glm"])
@pytest.mark.parametrize(
    "batch,hq,hk", [(1, 32, 8), (32, 8, 1), (129, 12, 2), (257, 64, 8)]
)
def test_bf16_mrope_matches_triton_mrope(d, section, batch, hq, hk, layout):
    """A BF16 table with per-axis positions must reproduce the split MRoPE path."""
    _, x, pos, qw, kw, cache = inputs(d, batch, hq, hk, 29)
    cache = cache.bfloat16()
    # Distinct axes, as in prefill or precomputed spatial decode positions.
    positions = torch.stack([pos, (pos + 7) % len(cache), (pos * 3) % len(cache)])
    interleaved, glm = layout != "sections", layout == "interleaved_glm"
    axis_map = MRotaryEmbedding._build_axis_map(
        SimpleNamespace(
            mrope_section=section,
            rotary_dim=d,
            mrope_interleaved=interleaved,
            mrope_interleaved_glm=glm,
            cos_sin_cache=cache,
        )
    )
    expected = x.clone()
    q, k, _ = expected.split([hq * d, hk * d, hk * d], dim=-1)
    fused_inplace_qknorm(q.view(batch, hq, d), k.view(batch, hk, d), qw, kw, 1e-6)
    triton_mrope_fused(
        q,
        k,
        cache,
        positions,
        section,
        d,
        d,
        interleaved,
        glm,
        True,
        axis_map if glm else None,
    )
    table_qk_norm_rope_(
        x,
        positions,
        qw,
        kw,
        cache,
        hq,
        hk,
        d,
        1e-6,
        match_cuda=True,
        axis_map=axis_map,
    )
    assert_same_bits(x, expected)


@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("eps", [1e-6, 1e-5])
def test_extreme_values_and_rounding(d, eps):
    """Reduction ordering and rounding must survive small/large magnitudes and NaNs."""
    _, x, pos, qw, kw, cache = inputs(d, 128, 32, 8, 23)
    magnitudes = torch.logspace(-20, 20, 128, device="cuda")
    x.copy_((x.float() * magnitudes[:, None]).bfloat16())
    x[0].zero_()
    x[1].fill_(-0.0)
    x[2, 0] = float("inf")
    x[3, d] = float("nan")
    x[4, 0] = -float("inf")
    expected = x.clone()
    separate(expected, pos, qw, kw, cache, 32, 8, d, eps)
    table_qk_norm_rope_(x, pos, qw, kw, cache, 32, 8, d, eps, match_cuda=True)
    assert_same_bits(x, expected)


@pytest.mark.parametrize("d", [64, 128, 256])
def test_inplace_repeated_large_grid(d):
    """Repeated launches catch unsynchronized reads/stores across warps."""
    _, x, pos, qw, kw, cache = inputs(d, 513, 32, 8, 19)
    torch.manual_seed(20261023)
    x.normal_()
    qw.copy_((0.1 + 10 * torch.rand(d, device="cuda")).bfloat16())
    kw.copy_((0.1 + 10 * torch.rand(d, device="cuda")).bfloat16())
    pos.random_(0, len(cache))
    expected = x.clone()
    separate(expected, pos, qw, kw, cache, 32, 8, d, 1e-6)
    for _ in range(10):
        actual = x.clone()
        table_qk_norm_rope_(actual, pos, qw, kw, cache, 32, 8, d, 1e-6, match_cuda=True)
        assert_same_bits(actual, expected)


@pytest.mark.parametrize(
    "d,dtype,batch",
    [
        (64, torch.bfloat16, 17),
        (128, torch.bfloat16, 17),
        (256, torch.bfloat16, 17),
        (64, torch.float16, 17),
        (128, torch.float16, 17),
        (256, torch.float16, 17),
        (128, torch.bfloat16, 0),
    ],
)
def test_hybrid_ownership_and_native_parity(d, dtype, batch):
    """Only packed K may change; contiguous Q must match separate CUDA norm/RoPE."""
    storage, x, pos, qw, kw, cache = inputs(d, batch, 7, 2, 19, padded=True)
    storage = storage.to(dtype)
    x = storage[:, 8:-8]
    qw, kw = qw.to(dtype), kw.to(dtype)
    before = storage.clone()
    expected = x.clone()
    if batch:
        separate(expected, pos, qw, kw, cache, 7, 2, d, 1e-6)
    q, k, v = x.split([7 * d, 2 * d, 2 * d], dim=-1)
    out = qk_norm_rope(q, k, qw, kw, cache, pos, d, 1e-6)
    assert out.is_contiguous()
    if batch:
        assert out.untyped_storage().data_ptr() != storage.untyped_storage().data_ptr()
    assert_same_bits(out, expected[:, : 7 * d])
    assert_same_bits(k, expected[:, 7 * d : 9 * d])
    assert_same_bits(q, before[:, 8 : 8 + 7 * d])
    assert_same_bits(v, before[:, 8 + 9 * d : -8])
    assert_same_bits(storage[:, :8], before[:, :8])
    assert_same_bits(storage[:, -8:], before[:, -8:])


@pytest.mark.parametrize(
    "batch,hq,hk,padded",
    [(1, 32, 8, False), (8, 32, 8, True), (32, 32, 8, False), (129, 16, 4, False)],
)
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("use_q_out", [False, True])
def test_table_rope_direct_kv_matches_native_writer(
    batch, hq, hk, padded, index_dtype, use_q_out
):
    from sglang.kernels.ops.kvcache.kvcache import store_cache

    _, x, pos, qw, kw, cache = inputs(128, batch, hq, hk, 109, padded, index_dtype)
    before = x.clone()
    expected = x.clone()
    capacity = batch + 16
    slots = torch.randperm(capacity - 1, device="cuda")[:batch] + 1
    slots = slots.to(index_dtype)
    slots[-1] = 0  # reserved graph padding must not be written
    kc = torch.randn(capacity, hk, 128, device="cuda", dtype=torch.bfloat16)
    vc = torch.randn_like(kc)
    expected_k, expected_v = kc.clone(), vc.clone()
    q_out = x.new_empty(batch, hq * 128) if use_q_out else None
    table_qk_norm_rope_(
        expected, pos, qw, kw, cache, hq, hk, 128, 1e-6, match_cuda=True
    )
    _, k, v = expected.split([hq * 128, hk * 128, hk * 128], dim=-1)
    store_cache(
        k, v, expected_k.view(capacity, -1), expected_v.view(capacity, -1), slots.long()
    )
    table_qk_norm_rope_(
        x,
        pos,
        qw,
        kw,
        cache,
        hq,
        hk,
        128,
        1e-6,
        match_cuda=True,
        q_out=q_out,
        kv_cache=(kc, vc),
        slot_mapping=slots,
    )
    actual_q = x[:, : hq * 128]
    if use_q_out:
        assert_same_bits(actual_q, before[:, : hq * 128])
        actual_q = q_out
    assert_same_bits(actual_q, expected[:, : hq * 128])
    assert_same_bits(x[:, hq * 128 :], before[:, hq * 128 :])
    assert_same_bits(kc, expected_k)
    assert_same_bits(vc, expected_v)


def test_table_rope_direct_kv_graph_replay():
    _, x, pos, qw, kw, cache = inputs(128, 8, 32, 8, 111)
    slots = torch.arange(8, device="cuda", dtype=torch.int64)
    kc = torch.randn(32, 8, 128, device="cuda", dtype=torch.bfloat16)
    vc = torch.randn_like(kc)

    def call():
        table_qk_norm_rope_(
            x,
            pos,
            qw,
            kw,
            cache,
            32,
            8,
            128,
            1e-6,
            match_cuda=True,
            kv_cache=(kc, vc),
            slot_mapping=slots,
        )

    call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    for _ in range(3):
        x.normal_()
        pos.random_(131072)
        slots.copy_(torch.randperm(32, device="cuda")[:8])
        slots[-1] = -1
        ref = x.clone()
        table_qk_norm_rope_(ref, pos, qw, kw, cache, 32, 8, 128, 1e-6, match_cuda=True)
        ek, ev = kc.clone(), vc.clone()
        _, k, v = ref.split([32 * 128, 8 * 128, 8 * 128], dim=-1)
        keep = slots > 0
        ek[slots[keep]] = k.view(8, 8, 128)[keep]
        ev[slots[keep]] = v.view(8, 8, 128)[keep]
        graph.replay()
        assert_same_bits(x[:, : 32 * 128], ref[:, : 32 * 128])
        assert_same_bits(kc, ek)
        assert_same_bits(vc, ev)


@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("batch,hq,hk", [(1, 32, 8), (16, 8, 1), (129, 7, 2)])
@pytest.mark.parametrize(
    "match_cuda,use_kv_out", [(False, False), (False, True), (True, False)]
)
def test_out_buffers_match_inplace(d, batch, hq, hk, match_cuda, use_kv_out):
    """``q_out`` / ``kv_out`` must hold the in-place bytes and leave their ``qkv`` columns untouched."""
    _, x, pos, qw, kw, cache = inputs(d, batch, hq, hk, 31, padded=True)
    before = x.clone()
    expected = x.clone()
    table_qk_norm_rope_(
        expected, pos, qw, kw, cache, hq, hk, d, 1e-6, match_cuda=match_cuda
    )
    q_out = x.new_empty(batch, hq * d)
    kv_out = (x.new_empty(batch, hk * d), x.new_empty(batch, hk * d))
    table_qk_norm_rope_(
        x,
        pos,
        qw,
        kw,
        cache,
        hq,
        hk,
        d,
        1e-6,
        match_cuda=match_cuda,
        kv_out=kv_out if use_kv_out else None,
        q_out=q_out,
    )
    q_cols, kv_cols = slice(0, hq * d), slice(hq * d, None)
    assert_same_bits(q_out, expected[:, q_cols])
    assert_same_bits(x[:, q_cols], before[:, q_cols])
    if use_kv_out:
        assert_same_bits(torch.cat(kv_out, dim=-1), expected[:, kv_cols])
        assert_same_bits(x[:, kv_cols], before[:, kv_cols])
    else:
        assert_same_bits(x[:, kv_cols], expected[:, kv_cols])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
