"""Row geometry of a HiSparse device pool under paged residency (SGLANG_HISPARSE_PAGED).

Paging works in rows and pages of rows: a row is what one top-k entry selects (one
token on DSA, one compressed entry on DeepSeek-V4's ratio-4 layers), a page is the
unit that is allocated, evicted and redirected. A pool describes its rows with a
`HiSparsePagedGeometry`; the paging manager reads nothing else of the pool's layout.

Device-pool protocol (duck-typed; `_hs_va` None means paged residency is off):
  _hs_va: the ElasticFamily of the pool's address range (host_row0, host_rows, layer_num,
    unified_view, host_region).
  _hs_el: the range's limits (k_min, k_max, row, kv, pinned, band_max, E, ik). A pool
    without a band lent from the index keys sets ik=None, E=0, band_max=0,
    k_min=k_max=size, pinned=True and dev_max_page.
  hs_paged_geometry() -> HiSparsePagedGeometry
  hs_layer_ptrs() -> per pool layer, the base address of each of its tensors
  hs_paged_warmup(): loads, while device memory has room, the kernels paging launches later
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

# Row-cache copy kernels: "linear" rows are row_stride contiguous bytes; "dsv4_split"
# rows are DeepSeek-V4 C4 slots, 576 value bytes at off*576 and 8 scale bytes at
# 64*576 + off*8 inside a 64-slot page of page_bytes.
ROW_COPY_KINDS = ("linear", "dsv4_split")
# A DeepSeek-V4 ratio-4 slot: its value bytes (448 nope fp8 + 64 rope bf16) at
# slot * 576 of its page, its scale bytes (7 ue8m0 + 1 pad) after all the values.
DSV4_VALUE_BYTES = 576
DSV4_SCALE_BYTES = 8


@dataclass(frozen=True)
class HiSparsePagedGeometry:
    # Rows per page: the unit of allocation, eviction and redirection.
    page_rows: int
    # Bytes between consecutive rows in address arithmetic (row r of a layer starts at
    # base + r * row_stride; a padded page is page_rows * row_stride bytes).
    row_stride: int
    # Tokens per row: 1 on DSA, 4 on DeepSeek-V4 ratio-4 layers.
    compress_ratio: int
    # The row cache's copy kernel (ROW_COPY_KINDS).
    row_copy: str
    # Tensors per pool layer that move together (MiniMax: K and V).
    tensors_per_layer: int = 1
    # The row cache needs the shared-index prefetch groups (DSA keeps that gate).
    rowcache_needs_prefetch: bool = True

    def __post_init__(self):
        if self.row_copy not in ROW_COPY_KINDS:
            raise ValueError(f"unknown row-cache copy kind {self.row_copy!r}")
        if self.page_rows <= 0 or self.row_stride <= 0 or self.compress_ratio <= 0:
            raise ValueError(f"invalid HiSparse paged geometry {self}")

    @property
    def page_bytes(self) -> int:
        return self.page_rows * self.row_stride


def logical_rows(
    req_to_token: torch.Tensor,
    rid: int,
    start: int,
    end: int,
    step: int,
    ratio: int,
) -> torch.Tensor:
    """Logical row locations of a request's row positions [start, end) with stride `step`.

    ratio 1: req_to_token[rid, start:end:step], unchanged.
    ratio r: the row of position p holds tokens [r*p, r*p + r); every one of them maps to
    the row's logical location loc // r, so the first token's is used (it exists whenever
    any token of the row was allocated).
    """
    if ratio == 1:
        return req_to_token[rid, start:end:step]
    return req_to_token[rid, ratio * start : ratio * end : ratio * step] // ratio
