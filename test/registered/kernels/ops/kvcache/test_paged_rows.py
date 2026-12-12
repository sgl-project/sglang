"""A kernel forms a KV row's element offset in int64 whatever its slot's integer
type, and keeps it in 32 bits only where `rows_fit_int32` shows that every
offset into the buffer fits."""

import pytest
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.kvcache.paged_rows import paged_row_offset, rows_fit_int32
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
