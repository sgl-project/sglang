"""Addressing a sparse-MLA KV cache the way trtllm-gen addresses it: by row.

trtllm-gen's sparse MLA builds its K descriptor over the KV cache as a flat
``(INT_MAX, head_dim)`` tensor with a hard-coded row stride of ``head_dim``
(`flashinfer/data/include/flashinfer/trtllm/fmha/kernelParams.h`, the
``isSparseMla()`` branch), so it never reads the tensor's own strides: its
sparse index is a row id from the base pointer, not a slot id.

On a static pool a slot is one row, so every slot id is already a row id. A
unified pool keeps all of a token's layers in one entry, so a layer's rows lie
``rows_per_slot`` rows apart: the slot id scales by that factor, and the layer's
offset inside the entry rides in the base pointer.
`test/manual/kernels/attention/check_trtllm_sparse_mla_rows.py` measures both
forms on the kernel.
"""

from __future__ import annotations

from typing import Optional

import torch


class SparseRowCache:
    """One layer's sparse-MLA KV cache in the form trtllm-gen reads.

    ``paged`` is the kernel's ``kv_cache`` argument, ``rows_2d`` is the same
    contiguous-row view as ``[rows, kv_cache_dim]``, and ``row_ids`` maps the
    slot ids a page table carries into the row ids it reads. Supports:
      * contiguous ``[slots, (1,) row]`` static pools (identity mapping);
      * strided ``[slots, (1,) row]`` token-major unified pools
        (``slot * rows_per_slot``);
      * paged ``[pages, buf_page_size, 1, row]`` layer-major composite unified
        pools (``(slot // buf_page_size) * rows_per_page + slot % buf_page_size``).

    The declared shape only tells the kernel its page size; the kernel reads a
    row id past it all the same, so construction bounds the layer's last row by
    both ``INT32_MAX`` and the underlying storage.
    """

    def __init__(self, per_layer_kv: torch.Tensor, *, page_size: int):
        assert per_layer_kv.dim() in (2, 3, 4) and per_layer_kv.stride(-1) == 1, (
            "a sparse-MLA KV cache is [slots, (1,) row] or "
            "[pages, page_size, 1, row] of contiguous rows; got "
            f"shape {tuple(per_layer_kv.shape)}, stride {per_layer_kv.stride()}"
        )
        self.kv_cache_dim = per_layer_kv.shape[-1]
        if per_layer_kv.dim() == 4:
            num_pages, buf_page_size, heads, _ = per_layer_kv.shape
            assert heads == 1 and per_layer_kv.stride(1) == self.kv_cache_dim, (
                "a paged sparse-MLA KV cache is [pages, page_size, 1, row] "
                "with contiguous rows within each page; got "
                f"shape {tuple(per_layer_kv.shape)}, stride {per_layer_kv.stride()}"
            )
            page_stride_elems = per_layer_kv.stride(0)
            assert page_stride_elems % self.kv_cache_dim == 0, (
                f"page stride {page_stride_elems} is not a whole number of "
                f"{self.kv_cache_dim}-element rows: trtllm-gen addresses the cache "
                "in rows, so a layer's pages must land on row boundaries"
            )
            self.buf_page_size = buf_page_size
            self.rows_per_page = page_stride_elems // self.kv_cache_dim
            assert self.rows_per_page >= buf_page_size, (
                f"page stride {self.rows_per_page} rows is smaller than "
                f"page_size {buf_page_size}"
            )
            if self.rows_per_page == buf_page_size:
                self.rows_per_slot = 1
                self._identity = True
                self.rows_2d = per_layer_kv.reshape(-1, self.kv_cache_dim)
                self.paged = self.rows_2d.view(-1, 1, page_size, self.kv_cache_dim)
                return
            self.rows_per_slot = 0
            self._identity = False
            last_row = (num_pages - 1) * self.rows_per_page + (buf_page_size - 1)
        else:
            slot_stride = per_layer_kv.stride(0)
            assert slot_stride % self.kv_cache_dim == 0, (
                f"slot stride {slot_stride} is not a whole number of "
                f"{self.kv_cache_dim}-element rows: trtllm-gen addresses the cache "
                "in rows, so a layer's rows must land on row boundaries"
            )
            self.buf_page_size = 1
            self.rows_per_page = 0
            self.rows_per_slot = slot_stride // self.kv_cache_dim
            if self.rows_per_slot == 1:
                self._identity = True
                self.rows_2d = per_layer_kv.view(-1, self.kv_cache_dim)
                self.paged = per_layer_kv.view(-1, 1, page_size, self.kv_cache_dim)
                return
            self._identity = False
            num_slots = per_layer_kv.shape[0]
            last_row = (num_slots - 1) * self.rows_per_slot

        assert last_row < 2**31, (
            f"row {last_row} exceeds the int32 bound (2^31) that sparse MLA "
            "row indices assume"
        )
        offset = per_layer_kv.storage_offset()
        stored = per_layer_kv.untyped_storage().size() // per_layer_kv.element_size()
        assert offset + (last_row + 1) * self.kv_cache_dim <= stored, (
            f"row {last_row} runs past the {stored}-element storage from offset "
            f"{offset}"
        )
        pages = max((last_row + 1) // page_size, 1)
        page_stride = page_size * self.kv_cache_dim
        self.rows_2d = torch.as_strided(
            per_layer_kv,
            size=(last_row + 1, self.kv_cache_dim),
            stride=(self.kv_cache_dim, 1),
            storage_offset=offset,
        )
        self.paged = torch.as_strided(
            per_layer_kv,
            size=(pages, 1, page_size, self.kv_cache_dim),
            stride=(page_stride, page_stride, self.kv_cache_dim, 1),
            storage_offset=offset,
        )

    def row_ids(self, slots: torch.Tensor) -> torch.Tensor:
        """``slots`` in row units, keeping the negative empty-slot sentinel."""
        if self._identity:
            return slots
        if self.rows_per_page > 0:
            safe = slots.clamp(min=0)
            mapped = (safe // self.buf_page_size) * self.rows_per_page + (
                safe % self.buf_page_size
            )
            return torch.where(slots < 0, slots, mapped)
        return torch.where(slots < 0, slots, slots * self.rows_per_slot)


def sparse_row_cache(
    per_layer_kv: torch.Tensor, *, page_size: int, cached: Optional[dict] = None
) -> SparseRowCache:
    """``per_layer_kv``'s row-addressed form, kept in ``cached`` when given: a
    pool hands out the same per-layer view every forward."""
    if cached is None:
        return SparseRowCache(per_layer_kv, page_size=page_size)
    key = (
        per_layer_kv.data_ptr(),
        tuple(per_layer_kv.shape),
        tuple(per_layer_kv.stride()),
        page_size,
    )
    found = cached.get(key)
    if found is None:
        found = cached[key] = SparseRowCache(per_layer_kv, page_size=page_size)
    return found
