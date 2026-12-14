from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.kvcache.dsv4_main_kv_store import (
    NopeFp8RopeBf16Pack,
    SetKAndS,
    _set_k_and_s_triton,
    fp8_dtype,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

NOPE_DIM = 448
ROPE_DIM = 64
SCALE_DIM = 7
PADDED_SCALE_DIM = SCALE_DIM + 1
NOPE_ROPE_BYTES = NOPE_DIM + ROPE_DIM * 2


def _make_pack(
    num_tokens: int,
    *,
    device: str = "cuda",
    strided: bool = False,
) -> NopeFp8RopeBf16Pack:
    if strided:
        k_nope = torch.randint(
            0, 256, (num_tokens, NOPE_DIM + 64), dtype=torch.uint8, device=device
        )[:, :NOPE_DIM].view(fp8_dtype)
        k_rope = torch.randn(
            (num_tokens, ROPE_DIM + 16), dtype=torch.bfloat16, device=device
        )[:, :ROPE_DIM]
        scale = torch.randint(
            0, 256, (num_tokens, SCALE_DIM + 5), dtype=torch.uint8, device=device
        )[:, :SCALE_DIM]
    else:
        k_nope = torch.randint(
            0, 256, (num_tokens, NOPE_DIM), dtype=torch.uint8, device=device
        ).view(fp8_dtype)
        k_rope = torch.randn(
            (num_tokens, ROPE_DIM), dtype=torch.bfloat16, device=device
        )
        scale = torch.randint(
            0, 256, (num_tokens, SCALE_DIM), dtype=torch.uint8, device=device
        )
    return NopeFp8RopeBf16Pack(k_nope, k_rope, scale)


def _reference_store(
    buf: torch.Tensor,
    loc: torch.Tensor,
    pack: NopeFp8RopeBf16Pack,
    page_size: int,
) -> torch.Tensor:
    out = buf.clone().cpu()
    k_nope_u8 = pack.k_nope_fp8.view(torch.uint8).cpu()
    k_rope_u8 = pack.k_rope_bf16.contiguous().view(torch.uint8).cpu()
    scale_u8 = pack.scale_k_nope_ue8m0.cpu()
    s_base = page_size * NOPE_ROPE_BYTES

    for i, slot in enumerate(loc.tolist()):
        if slot < 0:
            continue
        page = slot // page_size
        offset = slot % page_size
        data_start = offset * NOPE_ROPE_BYTES
        out[page, data_start : data_start + NOPE_DIM] = k_nope_u8[i]
        out[page, data_start + NOPE_DIM : data_start + NOPE_ROPE_BYTES] = k_rope_u8[i]
        scale_start = s_base + offset * PADDED_SCALE_DIM
        out[page, scale_start : scale_start + SCALE_DIM] = scale_u8[i]
    return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("page_size", [16, 64, 256])
@pytest.mark.parametrize("loc_dtype", [torch.int32, torch.int64])
def test_dsv4_main_kv_store_matches_reference(
    page_size: int, loc_dtype: torch.dtype
) -> None:
    torch.manual_seed(page_size)
    num_pages = 6
    bpp = KVLayout.V4.page_bytes(page_size)
    num_tokens = 37
    buf = torch.full((num_pages, bpp), 0xA5, dtype=torch.uint8, device="cuda")
    loc = torch.randperm(num_pages * page_size, device="cuda")[:num_tokens].to(
        loc_dtype
    )
    pack = _make_pack(num_tokens)
    expected = _reference_store(buf, loc, pack, page_size)

    _set_k_and_s_triton(buf, loc, pack, page_size)
    torch.testing.assert_close(buf.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dsv4_main_kv_store_strided_and_single_page_views() -> None:
    torch.manual_seed(7)
    page_size = 64
    num_pages = 5
    bpp = KVLayout.V4.page_bytes(page_size)
    num_tokens = 23

    buf_backing = torch.full(
        (num_pages, bpp + 64), 0x5A, dtype=torch.uint8, device="cuda"
    )
    buf = buf_backing[:, :bpp]
    trailing_before = buf_backing[:, bpp:].clone()

    loc_backing = torch.full((num_tokens * 2,), -99, dtype=torch.int32, device="cuda")
    loc_backing[::2] = torch.randperm(num_pages * page_size, device="cuda")[
        :num_tokens
    ].to(torch.int32)
    loc = loc_backing[::2]

    pack = _make_pack(num_tokens, strided=True)
    expected = _reference_store(buf, loc, pack, page_size)

    _set_k_and_s_triton(buf, loc, pack, page_size)
    torch.testing.assert_close(buf.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(buf_backing[:, bpp:], trailing_before, rtol=0, atol=0)

    # Single-page view with stride(0) < width (still contiguous in PyTorch).
    single_raw = torch.full((bpp,), 0x6C, dtype=torch.uint8, device="cuda")
    single_buf = single_raw.unfold(0, bpp, 576)
    single_loc = torch.tensor([0, page_size - 1], dtype=torch.int32, device="cuda")
    single_pack = _make_pack(2)
    single_expected = _reference_store(single_buf, single_loc, single_pack, page_size)
    _set_k_and_s_triton(single_buf, single_loc, single_pack, page_size)
    torch.testing.assert_close(single_buf.cpu(), single_expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dsv4_main_kv_store_skips_negative_loc() -> None:
    torch.manual_seed(11)
    page_size = 64
    bpp = KVLayout.V4.page_bytes(page_size)
    slab = torch.full((6, bpp), 0xC3, dtype=torch.uint8, device="cuda")
    leading_guard = slab[:2].clone()
    trailing_guard = slab[-1].clone()
    buf = slab[2:-1]

    loc = torch.tensor(
        [-1, 5, -2 * page_size, page_size + 3, -page_size],
        dtype=torch.int32,
        device="cuda",
    )
    pack = _make_pack(loc.numel())
    expected = _reference_store(buf, loc, pack, page_size)

    _set_k_and_s_triton(buf, loc, pack, page_size)
    torch.cuda.synchronize()
    torch.testing.assert_close(slab[:2], leading_guard, rtol=0, atol=0)
    torch.testing.assert_close(slab[-1], trailing_guard, rtol=0, atol=0)
    torch.testing.assert_close(buf.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dsv4_main_kv_store_cuda_graph_with_negative_loc() -> None:
    torch.manual_seed(17)
    page_size = 64
    num_pages = 4
    bpp = KVLayout.V4.page_bytes(page_size)
    buf = torch.full((num_pages, bpp), 0x77, dtype=torch.uint8, device="cuda")
    loc = torch.tensor([3, -1, page_size + 5, -1], dtype=torch.int32, device="cuda")
    pack = _make_pack(4)
    pool = SimpleNamespace(page_size=page_size)

    SetKAndS.execute(pool, buf, loc, pack)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        SetKAndS.execute(pool, buf, loc, pack)

    buf.fill_(0x77)
    loc.copy_(
        torch.tensor([-1, 2 * page_size + 9, -1, 11], dtype=torch.int32, device="cuda")
    )
    expected = _reference_store(buf, loc, pack, page_size)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(buf.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dsv4_main_kv_store_int64_page_offsets() -> None:
    free_bytes, _ = torch.cuda.mem_get_info()
    page_size = 256
    bpp = KVLayout.V4.page_bytes(page_size)
    num_pages = (1 << 31) // bpp + 16
    if free_bytes < num_pages * bpp + (512 << 20):
        pytest.skip("Insufficient free GPU memory for >2 GiB KV buffer test")

    buf = torch.zeros((num_pages, bpp), dtype=torch.uint8, device="cuda")
    target_page = num_pages - 1
    target_offset = 13
    loc = torch.tensor(
        [target_page * page_size + target_offset], dtype=torch.int32, device="cuda"
    )
    pack = _make_pack(1)

    _set_k_and_s_triton(buf, loc, pack, page_size)
    torch.cuda.synchronize()

    page_slice = buf[target_page].cpu()
    data_start = target_offset * NOPE_ROPE_BYTES
    torch.testing.assert_close(
        page_slice[data_start : data_start + NOPE_DIM],
        pack.k_nope_fp8.view(torch.uint8)[0].cpu(),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        page_slice[data_start + NOPE_DIM : data_start + NOPE_ROPE_BYTES],
        pack.k_rope_bf16.view(torch.uint8)[0].cpu(),
        rtol=0,
        atol=0,
    )
    scale_start = page_size * NOPE_ROPE_BYTES + target_offset * PADDED_SCALE_DIM
    torch.testing.assert_close(
        page_slice[scale_start : scale_start + SCALE_DIM],
        pack.scale_k_nope_ue8m0[0].cpu(),
        rtol=0,
        atol=0,
    )
    assert int(page_slice[scale_start + SCALE_DIM].item()) == 0
    assert int(buf[0].sum().item()) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dsv4_main_kv_store_empty_batch_and_validation() -> None:
    page_size = 64
    bpp = KVLayout.V4.page_bytes(page_size)
    buf = torch.full((2, bpp), 0x33, dtype=torch.uint8, device="cuda")
    buf_before = buf.clone()

    empty_loc = torch.empty((0,), dtype=torch.int32, device="cuda")
    empty_pack = _make_pack(0)
    _set_k_and_s_triton(buf, empty_loc, empty_pack, page_size)
    torch.testing.assert_close(buf, buf_before, rtol=0, atol=0)

    with pytest.raises(AssertionError):
        _set_k_and_s_triton(buf, empty_loc, empty_pack, 0)
    with pytest.raises(AssertionError):
        _set_k_and_s_triton(buf, empty_loc, empty_pack, -16)

    odd_buf = torch.zeros((2, bpp + 1), dtype=torch.uint8, device="cuda")
    with pytest.raises(AssertionError):
        _set_k_and_s_triton(odd_buf, empty_loc, empty_pack, page_size)

    small_buf = torch.zeros((2, page_size * 584 - 2), dtype=torch.uint8, device="cuda")
    with pytest.raises(AssertionError):
        _set_k_and_s_triton(small_buf, empty_loc, empty_pack, page_size)

    odd_offset_buf = torch.zeros((2, bpp + 4), dtype=torch.uint8, device="cuda")[
        :, 1 : bpp + 1
    ]
    with pytest.raises(RuntimeError):
        _set_k_and_s_triton(odd_offset_buf, empty_loc, empty_pack, page_size)

    bad_nope = (
        torch.zeros((NOPE_DIM, 4), dtype=torch.uint8, device="cuda").t().view(fp8_dtype)
    )
    good_pack = _make_pack(4)
    loc4 = torch.arange(4, dtype=torch.int32, device="cuda")
    with pytest.raises(AssertionError):
        _set_k_and_s_triton(
            buf,
            loc4,
            NopeFp8RopeBf16Pack(
                bad_nope, good_pack.k_rope_bf16, good_pack.scale_k_nope_ue8m0
            ),
            page_size,
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
