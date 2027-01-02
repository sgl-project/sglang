import pytest
import torch

from sglang.kernels.ops.kvcache.fused_fp8_qkv_kv_cache import fused_fp8_qkv_kv_cache
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
# This test needs native e4m3 on gfx950.
register_amd_ci(est_time=20, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

FP8 = torch.float8_e4m3fn


def _ref_quant(x_f32: torch.Tensor, inv_scale: float) -> torch.Tensor:
    y = (x_f32 * inv_scale).clamp(-448.0, 448.0)
    return y.to(FP8)


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1).view(torch.uint8)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "hq,hkv,head_dim", [(8, 1, 128), (8, 8, 128), (4, 2, 64), (64, 2, 128)]
)
# One block per token and no branch on the token count: 1 keeps q contiguous in
# the fused layout, 7 is odd, 4096 is a large grid.
@pytest.mark.parametrize("num_tokens", [1, 7, 4096])
@pytest.mark.parametrize("scale", [None, 0.5, 2.0])
@pytest.mark.parametrize("fused_qkv", [False, True])
@pytest.mark.parametrize("quantize_q", [True, False])
def test_fused_fp8_qkv_kv_cache(
    dtype, hq, hkv, head_dim, num_tokens, scale, fused_qkv, quantize_q
):
    idx_dtype = torch.int64
    torch.manual_seed(0)
    device = "cuda"
    q_dim = hq * head_dim
    kv_dim = hkv * head_dim
    total_slots = num_tokens + 4

    if fused_qkv:
        qkv = torch.randn(num_tokens, q_dim + 2 * kv_dim, dtype=dtype, device=device)
        q = qkv[:, :q_dim]
        k = qkv[:, q_dim : q_dim + kv_dim].view(num_tokens, hkv, head_dim)
        v = qkv[:, q_dim + kv_dim :].view(num_tokens, hkv, head_dim)
        if num_tokens > 1:
            assert not q.is_contiguous()
    else:
        q = torch.randn(num_tokens, q_dim, dtype=dtype, device=device)
        k = torch.randn(num_tokens, hkv, head_dim, dtype=dtype, device=device)
        v = torch.randn(num_tokens, hkv, head_dim, dtype=dtype, device=device)
    k_cache = torch.zeros(total_slots, hkv, head_dim, dtype=FP8, device=device)
    v_cache = torch.zeros(total_slots, hkv, head_dim, dtype=FP8, device=device)

    # Slot 0 is the reserved CUDA-graph padding slot, which the op skips.
    cache_loc = torch.randperm(total_slots - 1, device=device)[:num_tokens] + 1
    cache_loc = cache_loc.to(idx_dtype)

    if scale is None:
        k_scale = v_scale = None
        inv_k = inv_v = 1.0
    else:
        k_scale = torch.tensor(scale, dtype=torch.float32, device=device)
        v_scale = torch.tensor(scale * 1.5, dtype=torch.float32, device=device)
        inv_k = 1.0 / float(k_scale)
        inv_v = 1.0 / float(v_scale)

    q_out = fused_fp8_qkv_kv_cache(
        q if quantize_q else None, k, v, k_cache, v_cache, cache_loc, k_scale, v_scale
    )

    if quantize_q:
        q_ref = q.to(FP8)
        torch.testing.assert_close(_bytes(q_out), _bytes(q_ref), rtol=0, atol=0)
    else:
        assert q_out is None

    k_ref = _ref_quant(k.reshape(num_tokens, kv_dim).float(), inv_k)
    v_ref = _ref_quant(v.reshape(num_tokens, kv_dim).float(), inv_v)
    loc = cache_loc.long()
    torch.testing.assert_close(
        _bytes(k_cache.reshape(total_slots, kv_dim)[loc]), _bytes(k_ref), rtol=0, atol=0
    )
    torch.testing.assert_close(
        _bytes(v_cache.reshape(total_slots, kv_dim)[loc]), _bytes(v_ref), rtol=0, atol=0
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "hkv,head_dim,extra", [(8, 128, 1024), (2, 64, 128), (1, 128, 32)]
)
@pytest.mark.parametrize("num_tokens", [1, 7, 64])
def test_fused_fp8_qkv_kv_cache_strided_cache(num_tokens, dtype, hkv, head_dim, extra):
    """Caches that are strided views (slot stride > kv_dim), like the unified
    pool's per-layer views: rows land at ``slot * stride(0)`` and bytes outside
    the view are never touched."""
    torch.manual_seed(0)
    device = "cuda"
    kv_dim = hkv * head_dim
    total_slots = num_tokens + 4
    slot_stride = kv_dim + extra  # fp8: elements == bytes
    backing_k = torch.zeros(total_slots, slot_stride, dtype=FP8, device=device)
    backing_v = torch.zeros_like(backing_k)
    k_cache = backing_k[:, :kv_dim].view(total_slots, hkv, head_dim)
    v_cache = backing_v[:, extra:].view(total_slots, hkv, head_dim)
    assert not k_cache.is_contiguous() and k_cache.stride(0) == slot_stride

    k = torch.randn(num_tokens, hkv, head_dim, dtype=dtype, device=device)
    v = torch.randn(num_tokens, hkv, head_dim, dtype=dtype, device=device)
    # Slot 0 is the reserved CUDA-graph padding slot, which the op skips.
    cache_loc = torch.randperm(total_slots - 1, device=device)[:num_tokens] + 1

    assert fused_fp8_qkv_kv_cache(None, k, v, k_cache, v_cache, cache_loc) is None

    loc = cache_loc.long()
    k_ref = _ref_quant(k.reshape(num_tokens, kv_dim).float(), 1.0)
    v_ref = _ref_quant(v.reshape(num_tokens, kv_dim).float(), 1.0)
    torch.testing.assert_close(
        _bytes(k_cache.reshape(total_slots, kv_dim)[loc]), _bytes(k_ref), rtol=0, atol=0
    )
    torch.testing.assert_close(
        _bytes(v_cache.reshape(total_slots, kv_dim)[loc]), _bytes(v_ref), rtol=0, atol=0
    )
    untouched = torch.ones(total_slots, dtype=torch.bool, device=device)
    untouched[loc] = False
    assert (backing_k[:, kv_dim:].view(torch.uint8) == 0).all()
    assert (backing_v[:, :extra].view(torch.uint8) == 0).all()
    assert (backing_k[untouched].view(torch.uint8) == 0).all()
    assert (backing_v[untouched].view(torch.uint8) == 0).all()


# Reserved CUDA-graph padding slot regression. Padded page-table entries point
# at slot 0 and carry NaN activations; the op must leave slot 0 bit-identical
# instead of quantising that payload into it.
PAGE = 64  # HND page size, and the slot grouping of the NHD pool below.
PAGES = 2
NUM_SLOTS = PAGES * PAGE
NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM = 4, 2, 128
Q_DIM, KV_DIM = NUM_Q_HEADS * HEAD_DIM, NUM_KV_HEADS * HEAD_DIM
# Two of the four lanes are padded (loc 0); slot 96 exercises the HND page math.
LOCS = [0, 5, 0, 96]
# Unique slots: the opt-out test asserts what each slot ends up holding.
UNIQUE_LOCS = [0, 5, 6, 96]
NUM_TOKENS = len(LOCS)


def _sentinel(shape, device) -> torch.Tensor:
    """A distinct non-zero finite byte everywhere, so any write shows up.

    Finite by construction: a NaN payload quantised into the skipped slot can
    never coincide with the untouched bytes.
    """
    numel = 1
    for size in shape:
        numel *= size
    values = (torch.arange(numel, device=device, dtype=torch.int32) % 251 + 1) * 0.25
    return values.to(FP8).view(shape)


def _caches(hnd, device):
    """(k_cache, v_cache) over the same NUM_SLOTS slots, prefilled with the sentinel."""
    shape = (
        (PAGES, NUM_KV_HEADS, PAGE, HEAD_DIM)
        if hnd
        else (NUM_SLOTS, NUM_KV_HEADS, HEAD_DIM)
    )
    return _sentinel(shape, device), _sentinel(shape, device)


def _slot_rows(cache: torch.Tensor) -> torch.Tensor:
    """[NUM_SLOTS, NUM_KV_HEADS, HEAD_DIM] in slot order, for either pool layout."""
    if cache.dim() == 4:  # HND [pages, heads, page_size, head_dim]
        return cache.permute(0, 2, 1, 3).reshape(NUM_SLOTS, NUM_KV_HEADS, HEAD_DIM)
    return cache


def _slot0_bytes(cache: torch.Tensor) -> torch.Tensor:
    return _bytes(_slot_rows(cache)[0]).clone()


def _inputs(dtype, idx_dtype, locs, padded_nan):
    torch.manual_seed(0)
    q = torch.randn(NUM_TOKENS, Q_DIM, dtype=dtype, device="cuda")
    k = torch.randn(NUM_TOKENS, NUM_KV_HEADS, HEAD_DIM, dtype=dtype, device="cuda")
    v = torch.randn(NUM_TOKENS, NUM_KV_HEADS, HEAD_DIM, dtype=dtype, device="cuda")
    cache_loc = torch.tensor(locs, dtype=idx_dtype, device="cuda")
    padded = cache_loc.long() == 0
    if padded_nan:
        k[padded] = float("nan")
        v[padded] = float("nan")
    return q, k, v, cache_loc, padded


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("hnd", [False, True])
@pytest.mark.parametrize("quantize_q", [True, False])
def test_fused_fp8_qkv_kv_cache_skips_reserved_slot(dtype, idx_dtype, hnd, quantize_q):
    """Padded lanes (loc 0) must not quantise their NaN payload into slot 0.

    Attention reads slot 0 back for padded page-table entries, so the reserved
    slot keeps its exact bytes while every other lane is written normally.
    """
    q, k, v, cache_loc, padded = _inputs(dtype, idx_dtype, LOCS, padded_nan=True)
    k_cache, v_cache = _caches(hnd, "cuda")
    k_before = _bytes(_slot_rows(k_cache)).clone()
    v_before = _bytes(_slot_rows(v_cache)).clone()
    slot0_k, slot0_v = _slot0_bytes(k_cache), _slot0_bytes(v_cache)

    q_out = fused_fp8_qkv_kv_cache(
        q if quantize_q else None, k, v, k_cache, v_cache, cache_loc
    )

    assert torch.equal(_slot0_bytes(k_cache), slot0_k), "reserved K slot 0 written"
    assert torch.equal(_slot0_bytes(v_cache), slot0_v), "reserved V slot 0 written"

    loc = cache_loc.long()
    touched = torch.zeros(NUM_SLOTS, dtype=torch.bool, device="cuda")
    touched[loc] = True
    for before, cache in ((k_before, k_cache), (v_before, v_cache)):
        torch.testing.assert_close(
            _bytes(_slot_rows(cache)).view(NUM_SLOTS, KV_DIM)[~touched],
            before.view(NUM_SLOTS, KV_DIM)[~touched],
            rtol=0,
            atol=0,
        )

    k_ref = _ref_quant(k.reshape(NUM_TOKENS, KV_DIM).float(), 1.0)
    v_ref = _ref_quant(v.reshape(NUM_TOKENS, KV_DIM).float(), 1.0)
    for ref, cache in ((k_ref, k_cache), (v_ref, v_cache)):
        # Only the non-padded lanes are compared: the padded ones must not land.
        torch.testing.assert_close(
            _bytes(_slot_rows(cache)[loc[~padded]]),
            _bytes(ref[~padded]),
            rtol=0,
            atol=0,
        )

    if quantize_q:
        # Q is indexed by token, not by slot, so the skip must not touch it --
        # padded lanes included.
        torch.testing.assert_close(_bytes(q_out), _bytes(q.to(FP8)), rtol=0, atol=0)
    else:
        assert q_out is None


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("hnd", [False, True])
def test_fused_fp8_qkv_kv_cache_reserved_skip_index_opt_out(dtype, idx_dtype, hnd):
    """reserved_skip_index=-1 disables the skip: slot 0 is written like any other."""
    q, k, v, cache_loc, _ = _inputs(dtype, idx_dtype, UNIQUE_LOCS, padded_nan=False)
    k_cache, v_cache = _caches(hnd, "cuda")
    slot0_k, slot0_v = _slot0_bytes(k_cache), _slot0_bytes(v_cache)

    q_skip = fused_fp8_qkv_kv_cache(q, k, v, k_cache, v_cache, cache_loc)
    assert torch.equal(_slot0_bytes(k_cache), slot0_k)
    assert torch.equal(_slot0_bytes(v_cache), slot0_v)

    k_all, v_all = _caches(hnd, "cuda")
    q_all = fused_fp8_qkv_kv_cache(
        q, k, v, k_all, v_all, cache_loc, reserved_skip_index=-1
    )

    # The skip is KV-only: Q output is byte-identical either way.
    torch.testing.assert_close(_bytes(q_all), _bytes(q_skip), rtol=0, atol=0)
    assert not torch.equal(_slot0_bytes(k_all), slot0_k), "opt-out skipped K slot 0"
    assert not torch.equal(_slot0_bytes(v_all), slot0_v), "opt-out skipped V slot 0"

    loc = cache_loc.long()
    k_ref = _ref_quant(k.reshape(NUM_TOKENS, KV_DIM).float(), 1.0)
    v_ref = _ref_quant(v.reshape(NUM_TOKENS, KV_DIM).float(), 1.0)
    torch.testing.assert_close(
        _bytes(_slot_rows(k_all)[loc]), _bytes(k_ref), rtol=0, atol=0
    )
    torch.testing.assert_close(
        _bytes(_slot_rows(v_all)[loc]), _bytes(v_ref), rtol=0, atol=0
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
