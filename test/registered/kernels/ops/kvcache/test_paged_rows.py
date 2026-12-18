"""Token t's row of a KV buffer sits at (t // P) * page_stride + (t % P) * row_stride,
in elements; a buffer whose pages are packed is addressed as t * row_stride."""

import pytest
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.kvcache.paged_rows import (
    PagedRows,
    flat_row_view,
    head_offset,
    heads_fit_int32,
    kernel_page_size,
    page_and_row_stride,
    paged_row_offset,
    paged_rows,
    rows_fit_int32,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

_DEVICE = "cuda"


@triton.jit
def _row_offsets_kernel(
    loc_ptr, out_ptr, page_stride, row_stride, PAGE_SIZE: tl.constexpr
):
    i = tl.program_id(0)
    # In its tensor's dtype, as a kernel loads a slot from an index stream.
    loc = tl.load(loc_ptr + i)
    tl.store(out_ptr + i, paged_row_offset(loc, page_stride, row_stride, PAGE_SIZE))


def _row_offsets(view: torch.Tensor, tokens: list[int]) -> list[int]:
    """Offsets of the tokens' rows from the start of the view's storage."""
    page_size, page_stride, row_stride = paged_rows(view).kernel_args()
    loc = torch.tensor(tokens, dtype=torch.int64, device=_DEVICE)
    out = torch.empty_like(loc)
    _row_offsets_kernel[(len(tokens),)](
        loc, out, page_stride, row_stride, PAGE_SIZE=page_size
    )
    return [view.storage_offset() + offset for offset in out.tolist()]


# One layer at page size 4 with a 16-byte K row and a 32-byte V row, in uint8, so
# that elements are bytes. A (page, token)-major entry is 96 bytes (K at 0, V at
# 16); a (page, layer)-major page is 320 bytes (K rows from 0, V rows from 64).
_PAGES, _P = 6, 4


def _token_major():
    arena = torch.zeros(_PAGES * _P, 96, dtype=torch.uint8, device=_DEVICE)
    return arena[:, 0:16].view(-1, 1, 16), arena[:, 16:48].view(-1, 1, 32)


def _layer_major():
    arena = torch.zeros(_PAGES, 320, dtype=torch.uint8, device=_DEVICE)
    return (
        arena[:, 0:64].view(_PAGES, _P, 1, 16),
        arena[:, 64:192].view(_PAGES, _P, 1, 32),
    )


@pytest.mark.parametrize(
    "layout, k_offsets, v_offsets",
    [
        (_token_major, [288, 384, 576, 2112], [304, 400, 592, 2128]),
        (_layer_major, [48, 320, 352, 1632], [160, 384, 448, 1728]),
    ],
)
def test_rows_sit_at_their_type_address(layout, k_offsets, v_offsets):
    # Tokens 3 and 4 straddle a page; token 22 is slot 2 of physical page 5.
    k, v = layout()
    assert _row_offsets(k, [3, 4, 6, 22]) == k_offsets
    assert _row_offsets(v, [3, 4, 6, 22]) == v_offsets


@pytest.mark.parametrize("seed", range(8))
def test_random_paged_views_gather_the_torch_rows(seed):
    gen = torch.Generator().manual_seed(seed)

    def pick(options):
        return options[int(torch.randint(len(options), (1,), generator=gen))]

    page_size = pick([1, 2, 4, 16, 64])
    row = pick([8, 24, 64])
    row_stride = row + pick([0, 8, 40])
    # A zero gap packs the pages: the kernel then takes the flat path.
    page_stride = page_size * row_stride + pick([0, 8, 1000])
    pages, base = 5, pick([0, 16, 136])
    arena = torch.randn(
        base + pages * page_stride, generator=gen, dtype=torch.float32
    ).to(device=_DEVICE, dtype=torch.bfloat16)
    view = torch.as_strided(
        arena, (pages, page_size, 1, row), (page_stride, row_stride, row, 1), base
    )
    tokens = torch.randperm(pages * page_size, generator=gen)[:32].tolist()
    for token, offset in zip(tokens, _row_offsets(view, tokens)):
        expected = view[token // page_size, token % page_size, 0]
        assert torch.equal(arena[offset : offset + row], expected)


# (PAGE_SIZE, page_stride, row_stride, slots) in elements, the strides small
# enough for 32 bits. Packed: slot 65,535's row starts just below 2**31, 65,536's
# at it. Paged: page 28,926's first row starts just below 2**31, its last row and
# page 28,927 above it.
_OFFSETS_AROUND_2_31 = {
    "packed": (1, 0, 32768, [0, 65535, 65536, 65537, 2**31 - 1]),
    "paged": (16, 16 * 4608 + 512, 4608, [462816, 462831, 462832, 2**31 - 1]),
}


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("pages", sorted(_OFFSETS_AROUND_2_31))
def test_row_offsets_stay_exact_past_2_31_elements(pages, dtype):
    """Regression: an int32 slot (EAGLE builds int32 index streams) times a
    32-bit stride wrapped before the pointer add; slot 65,536 at a row stride
    of 32,768 addressed element -2**31."""
    page_size, page_stride, row_stride, slots = _OFFSETS_AROUND_2_31[pages]
    loc = torch.tensor(slots, dtype=dtype, device=_DEVICE)
    out = torch.empty(len(slots), dtype=torch.int64, device=_DEVICE)
    _row_offsets_kernel[(len(slots),)](
        loc, out, page_stride, row_stride, PAGE_SIZE=page_size
    )
    if page_size == 1:
        expected = [slot * row_stride for slot in slots]
    else:
        expected = [
            (slot // page_size) * page_stride + (slot % page_size) * row_stride
            for slot in slots
        ]
    assert out.tolist() == expected


@triton.jit
def _element_offsets_kernel(
    loc_ptr,
    head_ptr,
    out_ptr,
    page_stride,
    row_stride,
    head_stride,
    PAGE_SIZE: tl.constexpr,
):
    i = tl.program_id(0)
    row = paged_row_offset(tl.load(loc_ptr + i), page_stride, row_stride, PAGE_SIZE)
    tl.store(out_ptr + i, row + head_offset(tl.load(head_ptr + i), head_stride))


def test_head_offsets_stay_exact_past_2_31_elements():
    """A reader's KV head offset stays exact past 2**31 elements: in this legal
    strided view head 2 starts at element 2**31, which a 32-bit product wraps."""
    view = torch.empty_strided((1, 2, 3, 16), (32, 16, 2**30, 1), device="meta")
    # The verify kernels read such a view on their wide path, heads included.
    assert not rows_fit_int32(view)
    assert not heads_fit_int32(view)
    page_size, page_stride, row_stride = paged_rows(view).kernel_args()
    tokens, heads = [0, 1, 0, 1], [1, 1, 2, 2]
    out = torch.empty(len(tokens), dtype=torch.int64, device=_DEVICE)
    _element_offsets_kernel[(len(tokens),)](
        torch.tensor(tokens, dtype=torch.int32, device=_DEVICE),
        torch.tensor(heads, dtype=torch.int32, device=_DEVICE),
        out,
        page_stride,
        row_stride,
        view.stride(-2),
        PAGE_SIZE=page_size,
    )
    assert out.tolist() == [t * 16 + h * 2**30 for t, h in zip(tokens, heads)]


@triton.jit
def _head_offsets_block_kernel(out_ptr, HEAD_STRIDE: tl.constexpr, HEADS: tl.constexpr):
    heads = tl.arange(0, HEADS)
    tl.store(out_ptr + heads, head_offset(heads, HEAD_STRIDE))


def test_head_offsets_of_a_block_at_a_constexpr_stride():
    """The stores hand `head_offset` a block of heads and a compile-time stride;
    at a stride of 2**30, heads 2 and 3 sit at and past element 2**31."""
    out = torch.empty(4, dtype=torch.int64, device=_DEVICE)
    _head_offsets_block_kernel[(1,)](out, HEAD_STRIDE=2**30, HEADS=4)
    assert out.tolist() == [head * 2**30 for head in range(4)]


def test_layout_of_flat_packed_and_paged_buffers():
    flat = torch.zeros(24, 1, 96, dtype=torch.uint8)
    assert paged_rows(flat) == PagedRows(1, 96, 96)
    packed = flat.view(6, 4, 1, 96)
    assert paged_rows(packed).kernel_args() == (1, 0, 96)
    assert flat_row_view(packed).data_ptr() == flat.data_ptr()
    assert flat_row_view(packed).shape == (24, 96)
    paged = torch.zeros(6, 320, dtype=torch.uint8)[:, 64:192].view(6, 4, 1, 32)
    assert paged_rows(paged).kernel_args() == (4, 320, 32)
    with pytest.raises(AssertionError):
        flat_row_view(paged)


def test_one_kernel_page_size_reads_packed_and_paged_buffers():
    # A packed K read beside a paged V steps P of its rows per kernel page.
    flat_k = torch.zeros(24, 1, 16, dtype=torch.uint8)
    paged_v = torch.zeros(6, 320, dtype=torch.uint8)[:, 64:192].view(6, 4, 1, 32)
    assert kernel_page_size(flat_k, flat_k) == 1
    assert kernel_page_size(flat_k, paged_v) == 4
    assert page_and_row_stride(flat_k, 4) == (64, 16)
    assert page_and_row_stride(paged_v, 4) == (320, 32)
    other = torch.zeros(3, 640, dtype=torch.uint8)[:, :512].view(3, 8, 1, 64)
    with pytest.raises(ValueError):
        kernel_page_size(paged_v, other)


def test_rows_fit_int32_bounds_the_last_element_not_the_count():
    """A verify kernel keeps an int32 slot in 32 bits only for caches whose last
    element, plus a padded head dim, sits below element 2**31; a strided or
    paged cache reaches further than its element count."""

    def cache(shape, stride):
        return torch.empty_strided(shape, stride, dtype=torch.bfloat16, device="meta")

    # Flat [slots, 8, 128]: 2**31 elements leave no room for padded lanes.
    flat = cache((2**21 - 1, 8, 128), (1024, 128, 1))
    assert rows_fit_int32(flat)
    assert not rows_fit_int32(cache((2**21, 8, 128), (1024, 128, 1)))
    # Columns of 2080-element entries: about 2**30 elements, reaching 2**31.
    assert rows_fit_int32(cache((1032444, 8, 128), (2080, 128, 1)))
    assert not rows_fit_int32(cache((1032445, 8, 128), (2080, 128, 1)))
    # Layer-major regions of 16 rows, pages 32,832 elements apart.
    assert rows_fit_int32(cache((65408, 16, 8, 128), (32832, 1024, 128, 1)))
    paged = cache((65409, 16, 8, 128), (32832, 1024, 128, 1))
    assert not rows_fit_int32(paged)
    # Every cache a kernel reads must fit.
    assert not rows_fit_int32(flat, paged)


def test_heads_fit_int32_bounds_the_last_head_and_its_padded_columns():
    """The split-KV verify kernel keeps its head offset in 32 bits on its wide
    path only where the last head's offset, plus twice the head dim (no less
    than the head dim padded to a power of two), sits below element 2**31."""

    def view(head_stride):
        return torch.empty_strided(
            (1, 2, 3, 16), (32, 16, head_stride, 1), device="meta"
        )

    assert heads_fit_int32(view(2**30 - 17))
    assert not heads_fit_int32(view(2**30 - 16))
    # Pages past 2**31 elements whose heads sit close together.
    paged = torch.empty_strided(
        (65409, 16, 8, 128), (32832, 1024, 128, 1), dtype=torch.bfloat16, device="meta"
    )
    assert not rows_fit_int32(paged)
    assert heads_fit_int32(paged)
    assert not heads_fit_int32(paged, view(2**30 - 16))
