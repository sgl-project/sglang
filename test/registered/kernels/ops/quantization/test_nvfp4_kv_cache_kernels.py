"""Unit tests for NVFP4 KV-cache Triton store and native-scale move kernels."""

import sys

import pytest
import torch

from sglang.srt.layers.quantization.nvfp4_kv_cache import (
    move_nvfp4_native_scales,
    store_nvfp4_kv_cache,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.nvfp4_kv_reference import nvfp4_v_scale_swizzle_indices

register_cuda_ci(
    est_time=15,
    stage="base-b-kernel-unit",
    runner_config="1-gpu-small",
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for Triton kernels"
)


def _pack_logical_v_scales(
    logical_v: torch.Tensor, pages: int, page_size: int
) -> torch.Tensor:
    heads, scale_dim = logical_v.shape[1], logical_v.shape[2]
    tokens = torch.arange(page_size, device=logical_v.device)[:, None]
    scales = torch.arange(scale_dim, device=logical_v.device)[None, :]
    sw_t, sw_s = nvfp4_v_scale_swizzle_indices(tokens, scales, scale_dim)
    v_scale = torch.zeros(
        (pages, heads, page_size, scale_dim),
        dtype=logical_v.dtype,
        device=logical_v.device,
    )
    for page in range(pages):
        for head in range(heads):
            v_scale[page, head, sw_t, sw_s] = logical_v[
                page * page_size : (page + 1) * page_size, head
            ]
    return v_scale


def _unpack_logical_v_scales(v_scale: torch.Tensor) -> torch.Tensor:
    pages, heads, page_size, scale_dim = v_scale.shape
    tokens = torch.arange(page_size, device=v_scale.device)[:, None]
    scales = torch.arange(scale_dim, device=v_scale.device)[None, :]
    sw_t, sw_s = nvfp4_v_scale_swizzle_indices(tokens, scales, scale_dim)
    logical_v = torch.empty(
        (pages * page_size, heads, scale_dim),
        dtype=v_scale.dtype,
        device=v_scale.device,
    )
    for page in range(pages):
        for head in range(heads):
            logical_v[page * page_size : (page + 1) * page_size, head] = v_scale[
                page, head, sw_t, sw_s
            ]
    return logical_v


@pytest.mark.parametrize("pattern", ["shift_left", "shift_right", "cyclic"])
@torch.inference_mode()
def test_move_nvfp4_native_scales_overlapping_moves(pattern: str):
    torch.manual_seed(0)
    device = torch.device("cuda")
    pages, heads, page_size, scale_dim = 64, 8, 16, 8
    total_slots = pages * page_size

    k_scale = torch.randint(
        1, 250, (pages, heads, page_size, scale_dim), dtype=torch.uint8, device=device
    )
    logical_v = torch.randint(
        1, 250, (total_slots, heads, scale_dim), dtype=torch.uint8, device=device
    )
    v_scale = _pack_logical_v_scales(logical_v, pages, page_size)

    if pattern == "shift_left":
        src = torch.arange(1, total_slots, dtype=torch.int64, device=device)
        tgt = torch.arange(0, total_slots - 1, dtype=torch.int64, device=device)
    elif pattern == "shift_right":
        src = torch.arange(0, total_slots - 1, dtype=torch.int64, device=device)
        tgt = torch.arange(1, total_slots, dtype=torch.int64, device=device)
    else:
        src = torch.roll(
            torch.arange(total_slots, dtype=torch.int64, device=device), shifts=7
        )
        tgt = torch.arange(total_slots, dtype=torch.int64, device=device)

    expected_k = k_scale.clone()
    expected_k[tgt // page_size, :, tgt % page_size, :] = k_scale[
        src // page_size, :, src % page_size, :
    ]
    expected_v = logical_v.clone()
    expected_v[tgt] = logical_v[src]

    for _ in range(5):
        ks, vs = k_scale.clone(), v_scale.clone()
        move_nvfp4_native_scales(ks, vs, tgt, src)
        torch.cuda.synchronize()
        torch.testing.assert_close(ks, expected_k, rtol=0, atol=0)
        torch.testing.assert_close(
            _unpack_logical_v_scales(vs), expected_v, rtol=0, atol=0
        )


@torch.inference_mode()
def test_store_and_move_skip_negative_sentinel_slots():
    device = torch.device("cuda")
    heads, packed_dim, page_size, scale_dim = 4, 64, 16, 8

    k_backing = torch.full(
        (32, heads, packed_dim), 0xAA, dtype=torch.uint8, device=device
    )
    v_backing = torch.full_like(k_backing, 0xBB)
    ks_lin_backing = torch.full(
        (32, heads, scale_dim), 0xEE, dtype=torch.uint8, device=device
    )
    vs_lin_backing = torch.full_like(ks_lin_backing, 0xFF)
    ks_nat_backing = torch.full(
        (3, heads, page_size, scale_dim), 0xCC, dtype=torch.uint8, device=device
    )
    vs_nat_backing = torch.full_like(ks_nat_backing, 0xDD)

    k_src = torch.full((2, heads, packed_dim), 0x11, dtype=torch.uint8, device=device)
    v_src = torch.full_like(k_src, 0x22)
    ks_src = torch.full((2, heads, scale_dim), 0x33, dtype=torch.uint8, device=device)
    vs_src = torch.full_like(ks_src, 0x44)
    loc = torch.tensor([0, -1], dtype=torch.int64, device=device)

    store_nvfp4_kv_cache(
        k_src,
        v_src,
        ks_src,
        vs_src,
        loc,
        k_backing[16:],
        v_backing[16:],
        ks_lin_backing[16:],
        vs_lin_backing[16:],
        ks_nat_backing[1:],
        vs_nat_backing[1:],
        page_size,
    )
    torch.cuda.synchronize()

    assert torch.equal(k_backing[:16], torch.full_like(k_backing[:16], 0xAA))
    assert torch.equal(v_backing[:16], torch.full_like(v_backing[:16], 0xBB))
    assert torch.equal(ks_lin_backing[:16], torch.full_like(ks_lin_backing[:16], 0xEE))
    assert torch.equal(vs_lin_backing[:16], torch.full_like(vs_lin_backing[:16], 0xFF))
    assert torch.equal(ks_nat_backing[:1], torch.full_like(ks_nat_backing[:1], 0xCC))
    assert torch.equal(vs_nat_backing[:1], torch.full_like(vs_nat_backing[:1], 0xDD))
    assert torch.equal(k_backing[16], torch.full_like(k_backing[16], 0x11))
    assert torch.equal(v_backing[16], torch.full_like(v_backing[16], 0x22))
    assert torch.equal(ks_lin_backing[16], torch.full_like(ks_lin_backing[16], 0x33))
    assert torch.equal(vs_lin_backing[16], torch.full_like(vs_lin_backing[16], 0x44))

    ks_mv = torch.full(
        (3, heads, page_size, scale_dim), 0x55, dtype=torch.uint8, device=device
    )
    vs_mv = torch.full_like(ks_mv, 0x66)
    ks_mv[1, :, 0, :] = 0x77
    vs_mv[1, :, 0, :] = 0x88
    move_nvfp4_native_scales(
        ks_mv[1:],
        vs_mv[1:],
        torch.tensor([1, -1, 2], dtype=torch.int64, device=device),
        torch.tensor([0, 0, -1], dtype=torch.int64, device=device),
    )
    torch.cuda.synchronize()

    assert torch.equal(ks_mv[:1], torch.full_like(ks_mv[:1], 0x55))
    assert torch.equal(vs_mv[:1], torch.full_like(vs_mv[:1], 0x66))
    assert torch.equal(ks_mv[1, :, 1, :], torch.full_like(ks_mv[1, :, 1, :], 0x77))
    assert torch.equal(ks_mv[1, :, 2, :], torch.full_like(ks_mv[1, :, 2, :], 0x55))


@torch.inference_mode()
def test_store_and_move_respect_non_contiguous_strides():
    torch.manual_seed(1)
    device = torch.device("cuda")
    heads, packed_dim, page_size, scale_dim = 4, 64, 16, 8

    qkv_k = torch.randint(
        1, 250, (8, 2 * heads, packed_dim), dtype=torch.uint8, device=device
    )
    qkv_s = torch.randint(
        1, 250, (8, 2 * heads, scale_dim), dtype=torch.uint8, device=device
    )
    loc_tbl = torch.zeros((8, 3), dtype=torch.int64, device=device)
    loc_tbl[:, 0] = torch.arange(8, dtype=torch.int64, device=device)

    dst_data = torch.zeros(
        (page_size, 2 * heads, packed_dim), dtype=torch.uint8, device=device
    )
    dst_lin = torch.zeros(
        (page_size, 2 * heads, scale_dim), dtype=torch.uint8, device=device
    )
    ksn_a = torch.zeros(
        (1, heads, page_size, scale_dim), dtype=torch.uint8, device=device
    )
    vsn_a = torch.zeros_like(ksn_a)

    store_nvfp4_kv_cache(
        qkv_k[:, :heads, :],
        qkv_k[:, heads:, :],
        qkv_s[:, :heads, :],
        qkv_s[:, heads:, :],
        loc_tbl[:, 0],
        dst_data[:, :heads, :],
        dst_data[:, heads:, :],
        dst_lin[:, :heads, :],
        dst_lin[:, heads:, :],
        ksn_a,
        vsn_a,
        page_size,
    )

    kd_ref = torch.zeros(
        (page_size, heads, packed_dim), dtype=torch.uint8, device=device
    )
    vd_ref = torch.zeros_like(kd_ref)
    ksl_ref = torch.zeros(
        (page_size, heads, scale_dim), dtype=torch.uint8, device=device
    )
    vsl_ref = torch.zeros_like(ksl_ref)
    ksn_ref = torch.zeros_like(ksn_a)
    vsn_ref = torch.zeros_like(vsn_a)
    store_nvfp4_kv_cache(
        qkv_k[:, :heads, :].contiguous(),
        qkv_k[:, heads:, :].contiguous(),
        qkv_s[:, :heads, :].contiguous(),
        qkv_s[:, heads:, :].contiguous(),
        loc_tbl[:, 0].contiguous(),
        kd_ref,
        vd_ref,
        ksl_ref,
        vsl_ref,
        ksn_ref,
        vsn_ref,
        page_size,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(dst_data[:, :heads, :], kd_ref, rtol=0, atol=0)
    torch.testing.assert_close(dst_data[:, heads:, :], vd_ref, rtol=0, atol=0)
    torch.testing.assert_close(dst_lin[:, :heads, :], ksl_ref, rtol=0, atol=0)
    torch.testing.assert_close(dst_lin[:, heads:, :], vsl_ref, rtol=0, atol=0)
    torch.testing.assert_close(ksn_a, ksn_ref, rtol=0, atol=0)
    torch.testing.assert_close(vsn_a, vsn_ref, rtol=0, atol=0)

    mv_tbl = torch.zeros((4, 3), dtype=torch.int64, device=device)
    mv_tbl[:, 0] = torch.tensor([1, 5, 17, 23], dtype=torch.int64, device=device)
    mv_tbl[:, 1] = torch.tensor([2, 6, 18, 24], dtype=torch.int64, device=device)
    ks_m = torch.randint(
        1, 250, (2, heads, page_size, scale_dim), dtype=torch.uint8, device=device
    )
    vs_m = torch.randint(
        1, 250, (2, heads, page_size, scale_dim), dtype=torch.uint8, device=device
    )
    ks_a, vs_a = ks_m.clone(), vs_m.clone()
    ks_b, vs_b = ks_m.clone(), vs_m.clone()
    move_nvfp4_native_scales(ks_a, vs_a, mv_tbl[:, 1], mv_tbl[:, 0])
    move_nvfp4_native_scales(
        ks_b, vs_b, mv_tbl[:, 1].contiguous(), mv_tbl[:, 0].contiguous()
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(ks_a, ks_b, rtol=0, atol=0)
    torch.testing.assert_close(vs_a, vs_b, rtol=0, atol=0)


@torch.inference_mode()
def test_nvfp4_kv_cache_validation_and_empty_batch():
    device = torch.device("cuda")
    loc1 = torch.tensor([0], dtype=torch.int64, device=device)
    loc2 = torch.tensor([0, 1], dtype=torch.int64, device=device)

    with pytest.raises(ValueError, match="head_dim divisible by 64"):
        bad = torch.zeros((1, 2, 16, 2), dtype=torch.uint8, device=device)
        move_nvfp4_native_scales(bad, torch.zeros_like(bad), loc1, loc1)

    with pytest.raises(ValueError, match="page_size divisible by 4"):
        bad = torch.zeros((1, 2, 2, 8), dtype=torch.uint8, device=device)
        move_nvfp4_native_scales(bad, torch.zeros_like(bad), loc1, loc1)

    with pytest.raises(ValueError, match="matching lengths"):
        ok = torch.zeros((1, 2, 16, 8), dtype=torch.uint8, device=device)
        move_nvfp4_native_scales(ok, torch.zeros_like(ok), loc2, loc1)

    with pytest.raises(ValueError, match="contiguous"):
        non_contig = torch.zeros((4, 2, 16, 8), dtype=torch.uint8, device=device)[::2]
        move_nvfp4_native_scales(non_contig, non_contig.clone(), loc1, loc1)

    # Empty batch early return in store_nvfp4_kv_cache
    store_nvfp4_kv_cache(
        torch.empty((0, 4, 64), dtype=torch.uint8, device=device),
        torch.empty((0, 4, 64), dtype=torch.uint8, device=device),
        torch.empty((0, 4, 8), dtype=torch.uint8, device=device),
        torch.empty((0, 4, 8), dtype=torch.uint8, device=device),
        torch.empty((0,), dtype=torch.int64, device=device),
        torch.zeros((16, 4, 64), dtype=torch.uint8, device=device),
        torch.zeros((16, 4, 64), dtype=torch.uint8, device=device),
        None,
        None,
        torch.zeros((1, 4, 16, 8), dtype=torch.uint8, device=device),
        torch.zeros((1, 4, 16, 8), dtype=torch.uint8, device=device),
        16,
    )
    torch.cuda.synchronize()


@torch.inference_mode()
def test_store_nvfp4_kv_cache_int64_indexing_above_int32_max():
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 6 * (1024**3):
        pytest.skip("Requires >= 6 GiB free GPU memory for >2^31 element indexing test")

    device = torch.device("cuda")
    num_tokens, num_heads, packed_dim, scale_dim, page_size = 131074, 128, 128, 16, 16
    k_big = torch.zeros(
        (num_tokens, num_heads, packed_dim), dtype=torch.uint8, device=device
    )
    v_big = torch.zeros_like(k_big)
    ks_big = torch.zeros(
        (num_tokens, num_heads, scale_dim), dtype=torch.uint8, device=device
    )
    vs_big = torch.zeros_like(ks_big)
    k_big[-1, -1, :] = 0x5A
    v_big[-1, -1, :] = 0xA5
    ks_big[-1, -1, :] = 0x3C
    vs_big[-1, -1, :] = 0xC3

    loc = torch.full((num_tokens,), -1, dtype=torch.int64, device=device)
    loc[-1] = 3
    kd = torch.zeros(
        (page_size, num_heads, packed_dim), dtype=torch.uint8, device=device
    )
    vd = torch.zeros_like(kd)
    ksn = torch.zeros(
        (1, num_heads, page_size, scale_dim), dtype=torch.uint8, device=device
    )
    vsn = torch.zeros_like(ksn)

    store_nvfp4_kv_cache(
        k_big, v_big, ks_big, vs_big, loc, kd, vd, None, None, ksn, vsn, page_size
    )
    torch.cuda.synchronize()

    assert torch.equal(
        kd[3, -1, :], torch.full((packed_dim,), 0x5A, dtype=torch.uint8, device=device)
    )
    assert torch.equal(
        vd[3, -1, :], torch.full((packed_dim,), 0xA5, dtype=torch.uint8, device=device)
    )
    assert torch.equal(
        ksn[0, -1, 3, :],
        torch.full((scale_dim,), 0x3C, dtype=torch.uint8, device=device),
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
