"""Regression tests for MXFP8 KV cache and quantization Triton kernels.

Covers four edge-case failure classes across quant_store_kv_mxfp8,
store_sf_interleaved, store_sf_token_major, and to_mxfp8:
1. Non-power-of-two head dimensions (D=96, 192, 320, 576 -> SF=D//32 non-pow2).
2. Negative sentinel slots (e.g., loc=-1) and reserved slot 0 skipping.
3. int32 offset overflow (> 2^31 elements) in pointer arithmetic.
4. Empty tensors (T=0, M=0, nheads=0) and wide K exceeding CUDA grid.y=65535.
"""

import sys

import pytest
import torch
import triton

from sglang.kernels.ops.kvcache.mxfp8_interleave_sf import (
    store_sf_interleaved,
    store_sf_token_major,
)
from sglang.kernels.ops.kvcache.mxfp8_quant_store_kv import quant_store_kv_mxfp8
from sglang.kernels.ops.quantization.mxfp8_quant import _mxfp8_quant_kernel, to_mxfp8
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA device required for MXFP8 Triton kernel tests",
)


def _ref_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    orig_shape = x.shape
    num_blocks = orig_shape[-1] // 32
    xb = x.to(torch.float32).reshape(*orig_shape[:-1], num_blocks, 32)
    amax = torch.clamp(xb.abs().amax(dim=-1), min=1e-30)
    scale_biased = torch.clamp(torch.ceil(torch.log2(amax / 448.0)) + 127.0, 0.0, 254.0)
    descale = torch.exp2(scale_biased - 127.0)
    xq = torch.clamp(xb / descale.unsqueeze(-1), -448.0, 448.0).to(torch.float8_e4m3fn)
    return xq.reshape(orig_shape), scale_biased.to(torch.uint8).reshape(
        *orig_shape[:-1], num_blocks
    )


@pytest.mark.parametrize("head_dim", [96, 128, 192, 320, 576])
@pytest.mark.parametrize("interleaved", [False, True])
def test_quant_store_kv_mxfp8_non_power_of_2_head_dim(head_dim: int, interleaved: bool):
    torch.manual_seed(0)
    T, NKV, page_size = 6, 4, 128
    sf_dim = head_dim // 32
    num_pages = 3
    total_slots = num_pages * page_size

    k = torch.randn(T, NKV, head_dim, dtype=torch.bfloat16, device="cuda") * 0.75
    v = torch.randn(T, NKV, head_dim, dtype=torch.bfloat16, device="cuda") * 0.75
    loc = torch.tensor([1, 31, 32, 127, 128, 259], dtype=torch.int64, device="cuda")

    k_cache = torch.zeros(
        total_slots, NKV, head_dim, dtype=torch.float8_e4m3fn, device="cuda"
    )
    v_cache = torch.zeros_like(k_cache)
    if interleaved:
        sfk = torch.zeros(
            num_pages,
            NKV,
            32,
            page_size // 32,
            sf_dim,
            dtype=torch.uint8,
            device="cuda",
        )
        sfv = torch.zeros_like(sfk)
    else:
        sfk = torch.zeros(total_slots, NKV, sf_dim, dtype=torch.uint8, device="cuda")
        sfv = torch.zeros_like(sfk)

    quant_store_kv_mxfp8(k, v, loc, k_cache, v_cache, sfk, sfv, page_size=page_size)

    ref_kq, ref_ks = _ref_mxfp8(k)
    ref_vq, ref_vs = _ref_mxfp8(v)

    for idx, slot in enumerate(loc.tolist()):
        assert torch.equal(
            k_cache[slot].view(torch.uint8), ref_kq[idx].view(torch.uint8)
        )
        assert torch.equal(
            v_cache[slot].view(torch.uint8), ref_vq[idx].view(torch.uint8)
        )
        if interleaved:
            pg, po = slot // page_size, slot % page_size
            got_ks = sfk[pg, :, po % 32, po // 32, :]
            got_vs = sfv[pg, :, po % 32, po // 32, :]
        else:
            got_ks = sfk[slot]
            got_vs = sfv[slot]
        assert torch.equal(got_ks, ref_ks[idx])
        assert torch.equal(got_vs, ref_vs[idx])


def test_mxfp8_kv_kernels_skip_negative_and_zero_slots():
    torch.manual_seed(1)
    T, NKV, D, page_size = 5, 4, 128, 128
    sf_dim = D // 32
    num_pages = 3
    total_slots = num_pages * page_size

    k = torch.randn(T, NKV, D, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(T, NKV, D, dtype=torch.bfloat16, device="cuda")
    k[[0, 1, 3]] = float("nan")
    v[[0, 1, 3]] = float("nan")
    loc = torch.tensor([-1, 0, 7, -5, 131], dtype=torch.int64, device="cuda")

    # 1. quant_store_kv_mxfp8 (interleaved & token-major) with guard prefix buffer
    for interleaved in (True, False):
        k_backing = torch.zeros(
            total_slots + 16, NKV, D, dtype=torch.float8_e4m3fn, device="cuda"
        )
        v_backing = torch.zeros_like(k_backing)
        k_cache = k_backing[16:]
        v_cache = v_backing[16:]
        if interleaved:
            sfk = torch.zeros(
                num_pages,
                NKV,
                32,
                page_size // 32,
                sf_dim,
                dtype=torch.uint8,
                device="cuda",
            )
            sfv = torch.zeros_like(sfk)
        else:
            sfk_backing = torch.zeros(
                total_slots + 16, NKV, sf_dim, dtype=torch.uint8, device="cuda"
            )
            sfv_backing = torch.zeros_like(sfk_backing)
            sfk = sfk_backing[16:]
            sfv = sfv_backing[16:]

        quant_store_kv_mxfp8(k, v, loc, k_cache, v_cache, sfk, sfv, page_size=page_size)

        # Prefix guard and slot 0 must stay untouched
        assert int(k_backing[:17].view(torch.uint8).sum()) == 0
        assert int(v_backing[:17].view(torch.uint8).sum()) == 0
        if not interleaved:
            assert int(sfk_backing[:17].sum()) == 0
            assert int(sfv_backing[:17].sum()) == 0
        else:
            assert int(sfk[0, :, 0, 0, :].sum()) == 0
            assert int(sfv[0, :, 0, 0, :].sum()) == 0

        ref_kq, _ = _ref_mxfp8(k[[2, 4]])
        assert torch.equal(k_cache[7].view(torch.uint8), ref_kq[0].view(torch.uint8))
        assert torch.equal(k_cache[131].view(torch.uint8), ref_kq[1].view(torch.uint8))

    # 2. store_sf_interleaved
    sf_in = torch.randint(1, 200, (T, NKV, 4), dtype=torch.uint8, device="cuda")
    sf_out = torch.zeros(num_pages, NKV, 32, 4, 4, dtype=torch.uint8, device="cuda")
    store_sf_interleaved(sf_in, sf_out, loc, page_size=128)
    assert int(sf_out[0, :, 0, 0, :].sum()) == 0
    assert torch.equal(sf_out[0, :, 7, 0, :], sf_in[2])
    assert torch.equal(sf_out[1, :, 3, 0, :], sf_in[4])

    # 3. store_sf_token_major with prefix guard
    tm_backing = torch.zeros(total_slots + 16, NKV, 4, dtype=torch.uint8, device="cuda")
    tm_out = tm_backing[16:]
    store_sf_token_major(sf_in, tm_out, loc)
    assert int(tm_backing[:17].sum()) == 0
    assert torch.equal(tm_out[7], sf_in[2])
    assert torch.equal(tm_out[131], sf_in[4])


def test_mxfp8_kernels_empty_inputs():
    k_empty = torch.empty(0, 4, 128, dtype=torch.bfloat16, device="cuda")
    v_empty = torch.empty_like(k_empty)
    loc_empty = torch.empty(0, dtype=torch.int64, device="cuda")
    k_cache = torch.zeros(128, 4, 128, dtype=torch.float8_e4m3fn, device="cuda")
    v_cache = torch.zeros_like(k_cache)
    sfk = torch.zeros(1, 4, 32, 4, 4, dtype=torch.uint8, device="cuda")
    sfv = torch.zeros_like(sfk)

    quant_store_kv_mxfp8(k_empty, v_empty, loc_empty, k_cache, v_cache, sfk, sfv)

    sf_in_empty = torch.empty(0, 4, 4, dtype=torch.uint8, device="cuda")
    store_sf_interleaved(sf_in_empty, sfk, loc_empty)

    sf_tm_out = torch.zeros(128, 4, 4, dtype=torch.uint8, device="cuda")
    store_sf_token_major(sf_in_empty, sf_tm_out, loc_empty)

    x_empty = torch.empty(0, 128, dtype=torch.bfloat16, device="cuda")
    out_empty = to_mxfp8(x_empty)
    assert out_empty.data.shape == (0, 128)
    assert out_empty.scale.shape == (0, 4)

    x_zero_k = torch.empty(4, 0, dtype=torch.bfloat16, device="cuda")
    out_zero_k = to_mxfp8(x_zero_k)
    assert out_zero_k.data.shape == (4, 0)
    assert out_zero_k.scale.shape == (4, 0)


def test_to_mxfp8_wide_k_exceeding_grid_y_limit():
    torch.manual_seed(2)
    M = 2
    K = 65536 * 32  # K // 32 = 65536 > CUDA grid.y max (65535)
    x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.5
    out = to_mxfp8(x)

    assert out.data.shape == (M, K)
    assert out.scale.shape == (M, K // 32)

    # Verify head and tail blocks beyond the 65535th K-block
    for start_blk in (0, 65534, 65535):
        s_col = start_blk * 32
        e_col = s_col + 32
        ref_q, ref_s = _ref_mxfp8(x[:, s_col:e_col])
        assert torch.equal(
            out.data[:, s_col:e_col].view(torch.uint8), ref_q.view(torch.uint8)
        )
        assert torch.equal(out.scale[:, start_blk : start_blk + 1], ref_s)


def test_mxfp8_quant_kernel_legacy_2d_grid_compat():
    """Ensure external callers launching _mxfp8_quant_kernel with a 2D grid still work."""
    torch.manual_seed(3)
    M, K = 70, 160
    x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
    xq = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty((M, K // 32), dtype=torch.uint8, device="cuda")
    block_m = 64
    _mxfp8_quant_kernel[(triton.cdiv(M, block_m), K // 32)](
        x,
        xq,
        scales,
        M,
        K,
        x.stride(0),
        x.stride(1),
        xq.stride(0),
        xq.stride(1),
        scales.stride(0),
        scales.stride(1),
        BLOCK_M=block_m,
    )
    ref_q, ref_s = _ref_mxfp8(x)
    assert torch.equal(xq.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(scales, ref_s)


def test_mxfp8_kernels_int64_indexing_above_2pow31():
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 12 * (1024**3):
        pytest.skip(
            f"Need >=12 GiB free VRAM for >2^31 int64 indexing test (got {free_bytes / 1e9:.1f} GB)"
        )

    # 1. to_mxfp8 with M * K > 2^31
    M, K = 262145, 8192
    x = torch.zeros(M, K, dtype=torch.bfloat16, device="cuda")
    x[-1, :64] = torch.linspace(-2.0, 2.0, 64, dtype=torch.bfloat16, device="cuda")
    out = to_mxfp8(x)
    ref_q, ref_s = _ref_mxfp8(x[-1:, :64])
    assert torch.equal(out.data[-1:, :64].view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(out.scale[-1:, :2], ref_s)
    del x, out
    torch.cuda.empty_cache()

    # 2. quant_store_kv_mxfp8 with T * NKV * D > 2^31
    T, NKV, D = 1048577, 16, 128
    k = torch.zeros(T, NKV, D, dtype=torch.bfloat16, device="cuda")
    v = torch.zeros(T, NKV, D, dtype=torch.bfloat16, device="cuda")
    k[-1, 0, :32] = torch.linspace(-1.0, 1.0, 32, dtype=torch.bfloat16, device="cuda")
    v[-1, 0, :32] = torch.linspace(0.5, 2.0, 32, dtype=torch.bfloat16, device="cuda")
    loc = torch.zeros(T, dtype=torch.int64, device="cuda")
    loc[-1] = 1
    k_cache = torch.zeros(128, NKV, D, dtype=torch.float8_e4m3fn, device="cuda")
    v_cache = torch.zeros_like(k_cache)
    sfk = torch.zeros(1, NKV, 32, 4, 4, dtype=torch.uint8, device="cuda")
    sfv = torch.zeros_like(sfk)
    quant_store_kv_mxfp8(k, v, loc, k_cache, v_cache, sfk, sfv, page_size=128)
    ref_kq, ref_ks = _ref_mxfp8(k[-1:, 0:1, :32])
    assert torch.equal(
        k_cache[1, 0:1, :32].view(torch.uint8), ref_kq[0].view(torch.uint8)
    )
    assert torch.equal(sfk[0, 0, 1, 0, :1], ref_ks[0, 0, :1])
    del k, v, loc, k_cache, v_cache, sfk, sfv
    torch.cuda.empty_cache()

    # 3. store_sf_interleaved with page_idx * page_stride > 2^31 and int32 loc
    num_pages, nheads = 1048577, 16
    sf_out = torch.zeros(num_pages, nheads, 32, 4, 4, dtype=torch.uint8, device="cuda")
    sf_in = torch.full((1, nheads, 4), 127, dtype=torch.uint8, device="cuda")
    loc_i32 = torch.tensor(
        [(num_pages - 1) * 128 + 3], dtype=torch.int32, device="cuda"
    )
    store_sf_interleaved(sf_in, sf_out, loc_i32, page_size=128)
    assert torch.equal(sf_out[num_pages - 1, :, 3, 0, :], sf_in[0])
    del sf_out, sf_in, loc_i32
    torch.cuda.empty_cache()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
