"""Unit tests for MXFP8 KV-cache and quantization Triton kernels (issue #57605).

Covers:
1. Non-power-of-two D // 32 head dimensions in quant_store_kv_mxfp8.
2. Negative sentinel slots (loc < 0) and reserved slot 0 skipping in
   quant_store_kv_mxfp8, store_sf_interleaved, and store_sf_token_major.
3. 64-bit pointer offset arithmetic when element offsets exceed 2^31 - 1.
4. Wide K grids (K // 32 > 65535) in to_mxfp8 and empty-dimension early returns.
5. FP32 reference accuracy across standard and edge-case shapes.
"""

import gc

import pytest
import torch

from sglang.kernels.ops.kvcache.mxfp8_interleave_sf import (
    store_sf_interleaved,
    store_sf_token_major,
)
from sglang.kernels.ops.kvcache.mxfp8_quant_store_kv import quant_store_kv_mxfp8
from sglang.kernels.ops.quantization.mxfp8_quant import to_mxfp8
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="MXFP8 Triton kernels require CUDA",
)


def _ref_to_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch FP32 reference matching _mxfp8_quant_kernel."""
    orig_shape = x.shape
    k = orig_shape[-1]
    x_blk = x.float().reshape(-1, k // 32, 32)
    amax = x_blk.abs().amax(dim=-1).clamp(min=1e-30)
    scale_biased = (torch.ceil(torch.log2(amax / 448.0)) + 127.0).clamp(0.0, 254.0)
    descale = torch.exp2(scale_biased - 127.0)
    xq = (x_blk / descale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (
        xq.reshape(orig_shape),
        scale_biased.to(torch.uint8).reshape(*orig_shape[:-1], k // 32),
    )


def _require_free_vram_gb(gb: float) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < gb * (1024**3):
        pytest.skip(f"Need >= {gb:.1f} GiB free VRAM, have {free_bytes / 1024**3:.1f} GiB")


@pytest.mark.parametrize(
    "shape",
    [
        (1, 32),
        (65, 128),
        (4, 17, 192),
        (128, 256),
        (3, 5, 320),
    ],
)
def test_to_mxfp8_matches_fp32_reference(shape):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 3.0
    got = to_mxfp8(x)
    ref_data, ref_scale = _ref_to_mxfp8(x)

    assert got.data.shape == shape
    assert got.scale.shape == (*shape[:-1], shape[-1] // 32)
    assert got.data.dtype == torch.float8_e4m3fn
    assert got.scale.dtype == torch.uint8
    assert torch.equal(got.scale, ref_scale)
    assert torch.equal(got.data.view(torch.uint8), ref_data.view(torch.uint8))


@pytest.mark.parametrize("head_dim", [64, 96, 128, 192, 256, 320, 576])
@pytest.mark.parametrize("interleaved", [True, False])
def test_quant_store_kv_mxfp8_pow2_and_non_pow2_d(head_dim, interleaved):
    torch.manual_seed(1)
    t_len, nkv, page_size = 5, 3, 128
    num_pages = 2
    num_slots = num_pages * page_size
    sf_dim = head_dim // 32

    k = torch.randn(t_len, nkv, head_dim, dtype=torch.bfloat16, device="cuda") * 2.0
    v = torch.randn(t_len, nkv, head_dim, dtype=torch.bfloat16, device="cuda") * 2.0
    loc = torch.tensor([1, 33, 127, 128, 205], dtype=torch.int64, device="cuda")

    kc = torch.zeros(num_slots, nkv, head_dim, dtype=torch.float8_e4m3fn, device="cuda")
    vc = torch.zeros_like(kc)
    if interleaved:
        sfk = torch.zeros(
            num_pages, nkv, 32, page_size // 32, sf_dim, dtype=torch.uint8, device="cuda"
        )
    else:
        sfk = torch.zeros(num_slots, nkv, sf_dim, dtype=torch.uint8, device="cuda")
    sfv = torch.zeros_like(sfk)

    quant_store_kv_mxfp8(k, v, loc, kc, vc, sfk, sfv, page_size=page_size)

    ref_kq, ref_ks = _ref_to_mxfp8(k)
    ref_vq, ref_vs = _ref_to_mxfp8(v)

    for i, slot in enumerate(loc.tolist()):
        assert torch.equal(kc[slot].view(torch.uint8), ref_kq[i].view(torch.uint8))
        assert torch.equal(vc[slot].view(torch.uint8), ref_vq[i].view(torch.uint8))
        if interleaved:
            page, po = divmod(slot, page_size)
            assert torch.equal(sfk[page, :, po % 32, po // 32, :], ref_ks[i])
            assert torch.equal(sfv[page, :, po % 32, po // 32, :], ref_vs[i])
        else:
            assert torch.equal(sfk[slot], ref_ks[i])
            assert torch.equal(sfv[slot], ref_vs[i])

    # Unwritten slots (including slot 0) remain zero
    unwritten = set(range(num_slots)) - set(loc.tolist())
    unwritten_idx = torch.tensor(sorted(unwritten), dtype=torch.int64, device="cuda")
    assert int(kc[unwritten_idx].view(torch.uint8).sum()) == 0
    assert int(vc[unwritten_idx].view(torch.uint8).sum()) == 0


@pytest.mark.parametrize("interleaved", [True, False])
def test_quant_store_kv_mxfp8_skips_negative_and_zero_slots(interleaved):
    torch.manual_seed(2)
    t_len, nkv, head_dim, page_size = 5, 2, 128, 128
    sf_dim = head_dim // 32

    k = torch.randn(t_len, nkv, head_dim, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(t_len, nkv, head_dim, dtype=torch.bfloat16, device="cuda")
    loc = torch.tensor([-1, 0, -42, 3, 19], dtype=torch.int64, device="cuda")

    kc = torch.zeros(page_size, nkv, head_dim, dtype=torch.float8_e4m3fn, device="cuda")
    vc = torch.zeros_like(kc)
    if interleaved:
        sfk = torch.zeros(1, nkv, 32, 4, sf_dim, dtype=torch.uint8, device="cuda")
    else:
        sfk = torch.zeros(page_size, nkv, sf_dim, dtype=torch.uint8, device="cuda")
    sfv = torch.zeros_like(sfk)

    quant_store_kv_mxfp8(k, v, loc, kc, vc, sfk, sfv, page_size=page_size)
    torch.cuda.synchronize()

    ref_kq, ref_ks = _ref_to_mxfp8(k)
    ref_vq, ref_vs = _ref_to_mxfp8(v)

    # Valid slots written accurately
    for i, slot in [(3, 3), (4, 19)]:
        assert torch.equal(kc[slot].view(torch.uint8), ref_kq[i].view(torch.uint8))
        assert torch.equal(vc[slot].view(torch.uint8), ref_vq[i].view(torch.uint8))
        if interleaved:
            assert torch.equal(sfk[0, :, slot % 32, slot // 32, :], ref_ks[i])
            assert torch.equal(sfv[0, :, slot % 32, slot // 32, :], ref_vs[i])
        else:
            assert torch.equal(sfk[slot], ref_ks[i])
            assert torch.equal(sfv[slot], ref_vs[i])

    # Slot 0 remains untouched
    assert int(kc[0].view(torch.uint8).sum()) == 0
    assert int(vc[0].view(torch.uint8).sum()) == 0
    if interleaved:
        assert int(sfk[0, :, 0, 0, :].sum()) == 0
        assert int(sfv[0, :, 0, 0, :].sum()) == 0
    else:
        assert int(sfk[0].sum()) == 0
        assert int(sfv[0].sum()) == 0


@pytest.mark.parametrize("loc_dtype", [torch.int64, torch.int32])
def test_store_sf_interleaved_skips_negative_and_zero_slots(loc_dtype):
    sf_in = torch.arange(5 * 2 * 4, dtype=torch.uint8, device="cuda").reshape(5, 2, 4) + 1
    sf_out = torch.zeros(2, 2, 32, 4, 4, dtype=torch.uint8, device="cuda")
    loc = torch.tensor([-1, 0, -129, 3, 130], dtype=loc_dtype, device="cuda")

    store_sf_interleaved(sf_in, sf_out, loc, page_size=128)
    torch.cuda.synchronize()

    # Valid writes: token 3 -> slot 3 (page 0, po 3), token 4 -> slot 130 (page 1, po 2)
    assert torch.equal(sf_out[0, :, 3, 0, :], sf_in[3])
    assert torch.equal(sf_out[1, :, 2, 0, :], sf_in[4])
    # Slot 0 untouched and total non-zero bytes match exactly the 2 valid tokens
    assert int(sf_out[0, :, 0, 0, :].sum()) == 0
    assert int(sf_out.sum()) == int(sf_in[3].sum()) + int(sf_in[4].sum())


@pytest.mark.parametrize("loc_dtype", [torch.int64, torch.int32])
def test_store_sf_token_major_skips_negative_and_zero_slots(loc_dtype):
    sf_in = torch.arange(5 * 3 * 4, dtype=torch.uint8, device="cuda").reshape(5, 3, 4) + 1
    sf_out = torch.zeros(16, 3, 4, dtype=torch.uint8, device="cuda")
    loc = torch.tensor([-1, 0, -7, 2, 11], dtype=loc_dtype, device="cuda")

    store_sf_token_major(sf_in, sf_out, loc)
    torch.cuda.synchronize()

    assert torch.equal(sf_out[2], sf_in[3])
    assert torch.equal(sf_out[11], sf_in[4])
    assert int(sf_out[0].sum()) == 0
    assert int(sf_out.sum()) == int(sf_in[3].sum()) + int(sf_in[4].sum())


def test_to_mxfp8_wide_k_exceeds_grid_y_limit():
    # K // 32 = 65536 exceeds CUDA grid.y limit (65535)
    torch.manual_seed(4)
    x = torch.randn(2, 65536 * 32, dtype=torch.bfloat16, device="cuda")
    got = to_mxfp8(x)
    torch.cuda.synchronize()

    # Verify head, middle, and tail slices against FP32 reference
    for sl in [slice(0, 128), slice(65535 * 32, 65536 * 32)]:
        ref_d, ref_s = _ref_to_mxfp8(x[:, sl])
        blk_sl = slice(sl.start // 32, sl.stop // 32)
        assert torch.equal(got.scale[:, blk_sl], ref_s)
        assert torch.equal(got.data[:, sl].view(torch.uint8), ref_d.view(torch.uint8))


def test_empty_tensor_early_returns():
    # to_mxfp8 empty M and empty K
    for shape in [(0, 128), (4, 0), (0, 0), (2, 0, 64), (2, 3, 0)]:
        x = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
        out = to_mxfp8(x)
        assert out.data.shape == shape
        assert out.data.dtype == torch.float8_e4m3fn
        assert out.scale.shape == (*shape[:-1], shape[-1] // 32)
        assert out.scale.dtype == torch.uint8

    # quant_store_kv_mxfp8 empty T, NKV, D
    for t_len, nkv, head_dim in [(0, 2, 128), (2, 0, 128), (2, 2, 0)]:
        k = torch.empty(t_len, nkv, head_dim, dtype=torch.bfloat16, device="cuda")
        v = torch.empty_like(k)
        loc = torch.empty(t_len, dtype=torch.int64, device="cuda")
        kc = torch.empty(128, nkv, head_dim, dtype=torch.float8_e4m3fn, device="cuda")
        vc = torch.empty_like(kc)
        sfk_il = torch.empty(1, nkv, 32, 4, head_dim // 32, dtype=torch.uint8, device="cuda")
        sfv_il = torch.empty_like(sfk_il)
        quant_store_kv_mxfp8(k, v, loc, kc, vc, sfk_il, sfv_il, page_size=128)
        sfk_tm = torch.empty(128, nkv, head_dim // 32, dtype=torch.uint8, device="cuda")
        sfv_tm = torch.empty_like(sfk_tm)
        quant_store_kv_mxfp8(k, v, loc, kc, vc, sfk_tm, sfv_tm, page_size=128)

    # store_sf_interleaved empty T, nheads
    for t_len, nheads in [(0, 2), (2, 0)]:
        sf_in = torch.empty(t_len, nheads, 4, dtype=torch.uint8, device="cuda")
        sf_out = torch.empty(1, nheads, 32, 4, 4, dtype=torch.uint8, device="cuda")
        loc = torch.empty(t_len, dtype=torch.int64, device="cuda")
        store_sf_interleaved(sf_in, sf_out, loc, page_size=128)

    # store_sf_token_major empty T, nheads
    for t_len, nheads in [(0, 2), (2, 0)]:
        sf_in = torch.empty(t_len, nheads, 4, dtype=torch.uint8, device="cuda")
        sf_out = torch.empty(16, nheads, 4, dtype=torch.uint8, device="cuda")
        loc = torch.empty(t_len, dtype=torch.int64, device="cuda")
        store_sf_token_major(sf_in, sf_out, loc)

    torch.cuda.synchronize()


def test_to_mxfp8_int64_offset_above_2_31():
    # M * K = 262145 * 8192 = 2,147,491,840 > 2^31 - 1
    _require_free_vram_gb(8.0)
    x = torch.zeros(262145, 8192, dtype=torch.bfloat16, device="cuda")
    x[-1, :32] = 1.0
    out = to_mxfp8(x)
    torch.cuda.synchronize()

    ref_d, ref_s = _ref_to_mxfp8(x[-1:, :32])
    assert torch.equal(out.scale[-1:, :1], ref_s)
    assert torch.equal(out.data[-1:, :32].view(torch.uint8), ref_d.view(torch.uint8))
    del x, out
    torch.cuda.empty_cache()


def test_quant_store_kv_mxfp8_int64_offset_above_2_31():
    # T * NKV * D = 1048577 * 16 * 128 > 2^31 - 1
    _require_free_vram_gb(10.0)
    t_len, nkv, head_dim = 1048577, 16, 128
    k = torch.zeros(t_len, nkv, head_dim, dtype=torch.bfloat16, device="cuda")
    v = torch.zeros(t_len, nkv, head_dim, dtype=torch.bfloat16, device="cuda")
    k[-1, 0, :32] = 2.0
    v[-1, 0, :32] = -4.0
    loc = torch.zeros(t_len, dtype=torch.int64, device="cuda")
    loc[-1] = 1
    kc = torch.zeros(128, nkv, head_dim, dtype=torch.float8_e4m3fn, device="cuda")
    vc = torch.zeros_like(kc)
    sfk = torch.zeros(1, nkv, 32, 4, 4, dtype=torch.uint8, device="cuda")
    sfv = torch.zeros_like(sfk)

    quant_store_kv_mxfp8(k, v, loc, kc, vc, sfk, sfv, page_size=128)
    torch.cuda.synchronize()

    ref_kq, ref_ks = _ref_to_mxfp8(k[-1:])
    ref_vq, ref_vs = _ref_to_mxfp8(v[-1:])
    assert torch.equal(kc[1].view(torch.uint8), ref_kq[0].view(torch.uint8))
    assert torch.equal(vc[1].view(torch.uint8), ref_vq[0].view(torch.uint8))
    assert torch.equal(sfk[0, :, 1, 0, :], ref_ks[0])
    assert torch.equal(sfv[0, :, 1, 0, :], ref_vs[0])
    del k, v, loc, kc, vc, sfk, sfv
    torch.cuda.empty_cache()


def test_store_sf_interleaved_int64_offset_above_2_31():
    # page_idx * page_stride > 2^31 - 1 with int32 loc
    _require_free_vram_gb(10.0)
    num_pages, nheads = 1048577, 16
    sf_out = torch.zeros(num_pages, nheads, 32, 4, 4, dtype=torch.uint8, device="cuda")
    sf_in = torch.full((1, nheads, 4), 130, dtype=torch.uint8, device="cuda")
    loc = torch.tensor([(num_pages - 1) * 128 + 3], dtype=torch.int32, device="cuda")

    store_sf_interleaved(sf_in, sf_out, loc, page_size=128)
    torch.cuda.synchronize()

    assert torch.equal(sf_out[num_pages - 1, :, 3, 0, :], sf_in[0])
    del sf_out, sf_in, loc
    torch.cuda.empty_cache()


def test_store_sf_token_major_int64_offset_above_2_31():
    # T * S0 = 134217729 * 16 = 2,147,483,664 > 2^31 - 1
    _require_free_vram_gb(4.0)
    t_len, nheads = 134217729, 4
    sf_in = torch.zeros(t_len, nheads, 4, dtype=torch.uint8, device="cuda")
    sf_in[-1] = 131
    sf_out = torch.zeros(16, nheads, 4, dtype=torch.uint8, device="cuda")
    loc = torch.zeros(t_len, dtype=torch.int32, device="cuda")
    loc[-1] = 5

    store_sf_token_major(sf_in, sf_out, loc)
    torch.cuda.synchronize()

    assert torch.equal(sf_out[5], sf_in[-1])
    del sf_in, sf_out, loc
    torch.cuda.empty_cache()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
