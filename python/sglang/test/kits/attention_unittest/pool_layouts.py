"""K and V rows of a static MHA pool, in each layout a reader may be handed.

The pool-layout axis of the attention kits:

- ``flat``: the static pool as it is, one ``[slots, heads, dim]`` buffer per layer.
- ``hnd``: the static pool's head-major pages (SGLANG_USE_HND_KVCACHE),
  ``[pages, heads, page_size, dim]``.
- ``token_major``: each layer's K and V rows are columns of one entry per token,
  as in a (page, token)-major unit, so each row is a whole entry apart.
- ``layer_major``: each page holds a region of another part, then per layer a
  region of ``page_size`` K rows and one of ``page_size`` V rows, as in a
  (page, layer)-major unit. These rows have no flat view (`paged_kv_only`).

In the last two, bytes outside the rows are NaN, so a reader that strays out of
a row poisons its output.
"""

import torch

from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

POOL_LAYOUTS = ("flat", "hnd", "token_major", "layer_major")
_PLACED = ("token_major", "layer_major")

# Elements that end each entry or page: strides that are not a sum of rows,
# still multiples of 16 bytes for 2-byte dtypes.
_PAD = 8


def make_mha_pool(pool_layout: str, **kwargs) -> MHATokenToKVPool:
    """A static MHA pool, built with ``kwargs``, keeping its rows in ``pool_layout``."""
    if pool_layout == "flat":
        return MHATokenToKVPool(**kwargs)
    if pool_layout == "hnd":
        return MHATokenToKVPool(kv_cache_layout="hnd", **kwargs)
    return PlacedMHATokenToKVPool(pool_layout=pool_layout, **kwargs)


class PlacedMHATokenToKVPool(MHATokenToKVPool):
    """A static MHA pool whose rows sit in one arena in a placed ``pool_layout``."""

    def __init__(self, *args, pool_layout: str, **kwargs):
        if pool_layout not in _PLACED:
            raise ValueError(f"not a placed pool layout: {pool_layout!r}")
        self.pool_layout = pool_layout
        super().__init__(*args, **kwargs)

    @property
    def paged_kv_only(self) -> bool:
        return self.pool_layout == "layer_major"

    def _create_buffers_normal(self):
        assert not self.use_hnd and self.kv_cache_layout == "nhd"
        rows = self.size + self.page_size
        heads = self.head_num
        k_row, v_row = heads * self.head_dim, heads * self.v_head_dim
        if self.pool_layout == "token_major":
            entry = self.layer_num * (k_row + v_row) + _PAD
            arena = self._nan_arena(rows * entry)
            self.k_buffer, self.v_buffer = (
                [
                    arena.as_strided(
                        (rows, heads, dim),
                        (entry, dim, 1),
                        layer * (k_row + v_row) + at,
                    )
                    for layer in range(self.layer_num)
                ]
                for dim, at in ((self.head_dim, 0), (self.v_head_dim, k_row))
            )
        else:
            page_size = self.page_size
            pages = rows // page_size
            # Another part's region leads the page, so no layer starts at 0.
            lead = page_size * k_row
            layer_span = page_size * (k_row + v_row)
            page = lead + self.layer_num * layer_span + _PAD
            arena = self._nan_arena(pages * page)
            self.k_buffer, self.v_buffer = (
                [
                    arena.as_strided(
                        (pages, page_size, heads, dim),
                        (page, heads * dim, dim, 1),
                        lead + layer * layer_span + at,
                    )
                    for layer in range(self.layer_num)
                ]
                for dim, at in (
                    (self.head_dim, 0),
                    (self.v_head_dim, page_size * k_row),
                )
            )
        for buffer in (*self.k_buffer, *self.v_buffer):
            buffer.zero_()

    def _nan_arena(self, numel: int) -> torch.Tensor:
        arena = torch.empty(numel, dtype=self.store_dtype, device=self.device)
        arena.view(torch.uint8).fill_(0xFF)  # NaN in every float format
        return arena

    def _kv_tokens_per_row(self) -> int:
        return self.page_size if self.pool_layout == "layer_major" else 1

    def get_key_buffer(self, layer_id: int):
        self._check_flat_rows()
        return super().get_key_buffer(layer_id)

    def get_value_buffer(self, layer_id: int):
        self._check_flat_rows()
        return super().get_value_buffer(layer_id)

    def get_paged_key_buffer(self, layer_id: int) -> torch.Tensor:
        assert self.paged_kv_only
        return self._typed(self.k_buffer[layer_id - self.start_layer])

    def get_paged_value_buffer(self, layer_id: int) -> torch.Tensor:
        assert self.paged_kv_only
        return self._typed(self.v_buffer[layer_id - self.start_layer])

    def _typed(self, buffer: torch.Tensor) -> torch.Tensor:
        return buffer if self.store_dtype == self.dtype else buffer.view(self.dtype)

    def _check_flat_rows(self) -> None:
        # Not an AssertionError: the fixture skips a backend whose construction
        # raises one.
        if self.paged_kv_only:
            raise RuntimeError(
                "layer-major rows have no flat view; read them through KVLayer.kv_rows"
            )
