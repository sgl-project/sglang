"""Addressing a KV buffer's rows by token id: one row per token, in pages.

A ``[slots, row]`` or ``[slots, heads, dim]`` buffer is a flat run of rows. A
``[pages, page_size, heads, dim]`` buffer keeps token ``t``'s row at

    (t // page_size) * page_stride + (t % page_size) * row_stride

with both strides in elements of the buffer's dtype. When its pages are packed
(``page_stride == page_size * row_stride``) that is ``t * row_stride``, so a
kernel takes the flat path and compiles to the same code as for a flat buffer.
"""

from typing import NamedTuple

import torch
import triton
import triton.language as tl


class PagedRows(NamedTuple):
    page_size: int
    page_stride: int
    row_stride: int

    @property
    def packed(self) -> bool:
        return (
            self.page_size == 1 or self.page_stride == self.page_size * self.row_stride
        )

    def kernel_args(self) -> tuple[int, int, int]:
        """``(PAGE_SIZE, page_stride, row_stride)`` for `paged_row_offset`."""
        if self.packed:
            return 1, 0, self.row_stride
        return self.page_size, self.page_stride, self.row_stride


def paged_rows(buffer: torch.Tensor) -> PagedRows:
    """How ``buffer`` lays out its rows; see the module docstring."""
    if buffer.dim() in (2, 3):
        return PagedRows(1, buffer.stride(0), buffer.stride(0))
    if buffer.dim() != 4:
        raise ValueError(
            "a KV buffer is [slots, row], [slots, heads, dim] or "
            f"[pages, page_size, heads, dim]; got shape {tuple(buffer.shape)}"
        )
    page_size = buffer.shape[1]
    # A one-row page steps its rows by pages.
    row_stride = buffer.stride(0) if page_size == 1 else buffer.stride(1)
    return PagedRows(page_size, buffer.stride(0), row_stride)


def kernel_page_size(*buffers: torch.Tensor) -> int:
    """The one ``PAGE_SIZE`` of a kernel reading all of ``buffers``: 1, its flat
    path, unless some buffer's pages are not packed."""
    sizes = {
        layout.page_size for layout in map(paged_rows, buffers) if not layout.packed
    }
    if len(sizes) > 1:
        raise ValueError(f"one kernel reads pages of sizes {sorted(sizes)}")
    return sizes.pop() if sizes else 1


def page_and_row_stride(buffer: torch.Tensor, page_size: int) -> tuple[int, int]:
    """``buffer``'s ``(page_stride, row_stride)`` for `paged_row_offset` with the
    ``PAGE_SIZE`` of `kernel_page_size`."""
    layout = paged_rows(buffer)
    if layout.packed:
        # Packed rows step by row_stride, so a kernel page of them spans page_size rows.
        return page_size * layout.row_stride, layout.row_stride
    assert layout.page_size == page_size, (layout.page_size, page_size)
    return layout.page_stride, layout.row_stride


def row_index(buffer: torch.Tensor, loc: torch.Tensor):
    """An index that selects token rows ``loc`` of ``buffer``, to read or assign."""
    if buffer.dim() != 4:
        return loc
    page_size = buffer.shape[1]
    return loc // page_size, loc % page_size


def flat_row_view(buffer: torch.Tensor) -> torch.Tensor:
    """A buffer with packed pages as ``[tokens, row]``, aliasing it."""
    assert paged_rows(buffer).packed, (
        f"pages a page stride apart are not one run of rows; got shape "
        f"{tuple(buffer.shape)} strides {buffer.stride()}"
    )
    if buffer.dim() == 4:
        buffer = buffer.view(-1, *buffer.shape[2:])
    return buffer if buffer.dim() == 2 else buffer.view(buffer.shape[0], -1)


def rows_fit_int32(*buffers: torch.Tensor) -> bool:
    """Whether every offset a kernel forms inside each buffer fits int32: the
    buffer's last element, plus one span of its last dim for lanes a kernel pads
    to a power of two, lies below element 2**31. An offset's terms are not
    negative, so its partial sums fit too, and `paged_row_offset` may keep an
    int32 slot in 32 bits (``ROWS_I32``)."""
    return all(
        sum((size - 1) * stride for size, stride in zip(b.shape, b.stride()))
        + b.shape[-1]
        < 2**31
        for b in buffers
    )


def heads_fit_int32(*buffers: torch.Tensor) -> bool:
    """Whether a head offset inside each buffer's row fits int32 with its
    columns: the last head's offset, plus a last-dim span padded to a power of
    two, lies below element 2**31. `head_offset` may then stay 32-bit
    (``NARROW``) while the row offset is int64."""
    return all(
        (b.shape[-2] - 1) * b.stride(-2) + 2 * b.shape[-1] < 2**31 for b in buffers
    )


@triton.jit
def paged_row_offset(
    loc,
    page_stride,
    row_stride,
    PAGE_SIZE: tl.constexpr,
    ROWS_I32: tl.constexpr = False,
):
    """Element offset of token ``loc``'s row; see the module docstring. It is
    int64 whatever ``loc``'s integer type, unless ``ROWS_I32``, which a caller
    sets only where `rows_fit_int32` holds for the buffer."""
    if not ROWS_I32:
        # A slot and a stride can each fit 32 bits while their product does not.
        loc = loc.to(tl.int64)
    if PAGE_SIZE == 1:
        return loc * row_stride
    return (loc // PAGE_SIZE) * page_stride + (loc % PAGE_SIZE) * row_stride


@triton.jit
def head_offset(head, head_stride, NARROW: tl.constexpr = False):
    """Element offset of KV head ``head`` within a row. It is int64 unless
    ``NARROW``, which a caller sets only where `rows_fit_int32` or
    `heads_fit_int32` holds for the buffer."""
    if not NARROW:
        # A strided view's head stride can carry the product past 2**31 on its own.
        head = head.to(tl.int64)
    return head * head_stride
