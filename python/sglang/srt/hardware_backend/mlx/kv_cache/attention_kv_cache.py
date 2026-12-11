"""Attention KV cache adapters for the MLX backend."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mlx.core as mx
from mlx_lm.models.base import create_causal_mask

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sglang.srt.hardware_backend.mlx.kv_cache.attention_kv_pool import (
        MlxAttentionKVPool,
    )


def make_attention_mask(N, offset, return_array=False, window_size=None):
    """Mirror mlx_lm ``cache.create_attention_mask`` for cache shims.

    Containers delegate mask creation to ``cache.make_mask`` whenever the
    cache exposes it, so the shims must honor ``window_size`` (sliding-window
    layers pass it, including for N == 1) or windowed models silently fall
    back to full attention.
    """
    if window_size is not None and offset + N > window_size:
        return create_causal_mask(N, offset, window_size=window_size)
    # Either no window, or a window that cannot bind: the lowest query position
    # is ``offset``, so ``offset + N <= window_size`` puts every causally
    # visible key inside the band and the banded mask is elementwise identical
    # to a plain causal one (the same shortcut mlx_lm's RotatingKVCache takes).
    # Worth the branch because a materialised mask forces
    # mx.fast.scaled_dot_product_attention off its fused causal path: ~2x
    # slower per layer, plus an N x (offset + N) allocation.
    if N == 1:
        return None
    if return_array:
        return create_causal_mask(N, offset)
    return "causal"


class AttentionOffsetCache:
    """Data-free shim satisfying mlx-lm's cache protocol.

    Provides ``make_mask`` and ``state`` without storing actual K/V.
    """

    def __init__(self, offset: int = 0):
        self.offset = offset

    @property
    def state(self):
        return ()  # Empty — safe for mx.eval unpacking

    def make_mask(self, N, return_array=False, window_size=None, **kwargs):
        return make_attention_mask(
            N, self.offset, return_array=return_array, window_size=window_size
        )

    def update_and_fetch(self, keys, values):
        raise RuntimeError("AttentionOffsetCache should not store data")


_DEFAULT_MAX_SEQ_LEN = 4096
_SUPPORTED_QUANT_BITS = (4, 8)


def _validate_quant_params(quant_bits: int | None, quant_group_size: int) -> None:
    if quant_bits is None:
        return
    if quant_bits not in _SUPPORTED_QUANT_BITS:
        raise ValueError(
            f"Unsupported MLX KV quant_bits={quant_bits!r}; "
            f"expected one of {_SUPPORTED_QUANT_BITS}."
        )
    if quant_group_size <= 0:
        raise ValueError(f"quant_group_size must be positive, got {quant_group_size}.")


def _is_quantized_kv(value) -> bool:
    return isinstance(value, (tuple, list)) and len(value) == 3


def _quantize_kv_pair(keys, values, bits: int, group_size: int):
    if _is_quantized_kv(keys):
        return tuple(keys), tuple(values)
    return (
        tuple(mx.quantize(keys, group_size=group_size, bits=bits)),
        tuple(mx.quantize(values, group_size=group_size, bits=bits)),
    )


def _alloc_quant_kv_pair(
    batch_size: int,
    n_kv_heads: int,
    seq_len: int,
    head_dim: int,
    dtype: mx.Dtype,
    bits: int,
    group_size: int,
):
    if head_dim % group_size != 0:
        raise ValueError(
            f"head_dim={head_dim} must be divisible by group_size={group_size}."
        )
    el_per_int = 32 // bits
    packed_dim = head_dim // el_per_int
    num_groups = head_dim // group_size

    def _alloc_one():
        return (
            mx.zeros((batch_size, n_kv_heads, seq_len, packed_dim), dtype=mx.uint32),
            mx.zeros((batch_size, n_kv_heads, seq_len, num_groups), dtype=dtype),
            mx.zeros((batch_size, n_kv_heads, seq_len, num_groups), dtype=dtype),
        )

    return _alloc_one(), _alloc_one()


class ContiguousAttentionKVCache:
    """Pre-allocated attention KV buffer for one request and one layer.

    Shape ``(1, n_kv_heads, max_seq_len, head_dim)`` (or 3-tuple of packed
    ``uint32``, ``scales``, ``biases`` when quantized).  Slice assignment
    instead of ``mx.concatenate``.  Lazy-allocated on first write.
    """

    __slots__ = (
        "keys",
        "values",
        "offset",
        "max_seq_len",
        "_initial_max_seq_len",
        "_materialized_offset",
        "_pool_ref",
        "_quant_bits",
        "_quant_group_size",
        "bits",
        "group_size",
    )

    def __init__(
        self,
        n_kv_heads: int | None = None,
        head_dim: int | None = None,
        max_seq_len: int = _DEFAULT_MAX_SEQ_LEN,
        dtype: mx.Dtype | None = None,
        quant_bits: int | None = None,
        quant_group_size: int = 64,
    ):
        _validate_quant_params(quant_bits, quant_group_size)
        self._quant_bits = quant_bits
        self._quant_group_size = quant_group_size
        # CRITICAL: mlx_lm dispatches on hasattr(cache, "bits"); never set
        # .bits or .group_size on unquantized cache instances.
        if quant_bits is not None:
            self.bits = quant_bits
            self.group_size = quant_group_size

        if n_kv_heads is not None and head_dim is not None and dtype is not None:
            if quant_bits is not None:
                self.keys, self.values = _alloc_quant_kv_pair(
                    1,
                    n_kv_heads,
                    max_seq_len,
                    head_dim,
                    dtype,
                    quant_bits,
                    quant_group_size,
                )
            else:
                self.keys = mx.zeros(
                    (1, n_kv_heads, max_seq_len, head_dim), dtype=dtype
                )
                self.values = mx.zeros(
                    (1, n_kv_heads, max_seq_len, head_dim), dtype=dtype
                )
        else:
            self.keys = None
            self.values = None
        self.offset = 0
        self.max_seq_len = max_seq_len
        self._initial_max_seq_len = max_seq_len
        self._materialized_offset = 0
        self._pool_ref: (
            tuple[MlxAttentionKVPool, int, int, int, mx.Dtype, list[int]] | None
        ) = None

    def make_mask(self, N, return_array=False, window_size=None, **kwargs):
        return make_attention_mask(
            N, self.offset, return_array=return_array, window_size=window_size
        )

    def _allocate(self, keys) -> None:
        """Allocate buffers matching the first key tensor (or quantized 3-tuple)."""
        if self._quant_bits is not None:
            if _is_quantized_kv(keys):
                q_arr, s_arr, _ = keys
                B, n_kv_heads, _, packed_dim = q_arr.shape
                num_groups = s_arr.shape[3]
                dtype = s_arr.dtype

                def _alloc_from_shapes():
                    return (
                        mx.zeros(
                            (B, n_kv_heads, self.max_seq_len, packed_dim),
                            dtype=mx.uint32,
                        ),
                        mx.zeros(
                            (B, n_kv_heads, self.max_seq_len, num_groups), dtype=dtype
                        ),
                        mx.zeros(
                            (B, n_kv_heads, self.max_seq_len, num_groups), dtype=dtype
                        ),
                    )

                self.keys, self.values = _alloc_from_shapes(), _alloc_from_shapes()
            else:
                B, n_kv_heads, _, head_dim = keys.shape
                self.keys, self.values = _alloc_quant_kv_pair(
                    B,
                    n_kv_heads,
                    self.max_seq_len,
                    head_dim,
                    keys.dtype,
                    self._quant_bits,
                    self._quant_group_size,
                )
            return

        B, n_kv_heads, _, head_dim = keys.shape
        self.keys = mx.zeros(
            (B, n_kv_heads, self.max_seq_len, head_dim), dtype=keys.dtype
        )
        self.values = mx.zeros(
            (B, n_kv_heads, self.max_seq_len, head_dim), dtype=keys.dtype
        )

    @property
    def state(self):
        """Arrays for ``mx.eval`` unpacking."""
        if self.keys is None:
            return ()
        return (self.keys, self.values)

    def _grow(self, required: int) -> None:
        """Double the buffer until it can hold *required* tokens."""
        new_max = self.max_seq_len
        while new_max < required:
            new_max *= 2
        valid = self._materialized_offset
        if self._quant_bits is not None:
            new_k = tuple(
                mx.zeros(
                    (arr.shape[0], arr.shape[1], new_max, arr.shape[3]), dtype=arr.dtype
                )
                for arr in self.keys
            )
            new_v = tuple(
                mx.zeros(
                    (arr.shape[0], arr.shape[1], new_max, arr.shape[3]), dtype=arr.dtype
                )
                for arr in self.values
            )
            if valid > 0:
                for idx in range(3):
                    new_k[idx][:, :, :valid, :] = self.keys[idx][:, :, :valid, :]
                    new_v[idx][:, :, :valid, :] = self.values[idx][:, :, :valid, :]
            self.keys = new_k
            self.values = new_v
            self.max_seq_len = new_max
            return

        B, n_kv_heads, _, head_dim = self.keys.shape
        new_k = mx.zeros((B, n_kv_heads, new_max, head_dim), dtype=self.keys.dtype)
        new_v = mx.zeros((B, n_kv_heads, new_max, head_dim), dtype=self.values.dtype)
        if valid > 0:
            new_k[:, :, :valid, :] = self.keys[:, :, :valid, :]
            new_v[:, :, :valid, :] = self.values[:, :, :valid, :]
        self.keys = new_k
        self.values = new_v
        self.max_seq_len = new_max

    def bind_pooled_slots(
        self,
        pool: MlxAttentionKVPool,
        full_pool_idx: int,
        slot_ids: Sequence[int],
        n_kv_heads: int,
        head_dim: int,
        dtype: mx.Dtype,
    ) -> None:
        """Bind this cache directly to shared pool slots without keeping contiguous KV."""
        pool_quant_bits = (
            pool.quant_bits if getattr(pool, "is_quantized", False) else None
        )
        if self._quant_bits != pool_quant_bits:
            raise ValueError(
                f"ContiguousAttentionKVCache quant_bits={self._quant_bits!r} "
                f"does not match pool quant_bits={pool_quant_bits!r}."
            )
        if self._quant_bits is not None:
            pool_group_size = getattr(pool, "quant_group_size", 64)
            if self._quant_group_size != pool_group_size:
                raise ValueError(
                    f"ContiguousAttentionKVCache quant_group_size="
                    f"{self._quant_group_size} does not match pool "
                    f"quant_group_size={pool_group_size}."
                )
        slots = list(slot_ids)
        self.keys = None
        self.values = None
        self.max_seq_len = self._initial_max_seq_len
        self._materialized_offset = 0
        self.offset = len(slots)
        self._pool_ref = (pool, full_pool_idx, n_kv_heads, head_dim, dtype, slots)

    def record_pooled_token(
        self,
        pool: MlxAttentionKVPool,
        full_pool_idx: int,
        slot: int,
        n_kv_heads: int,
        head_dim: int,
        dtype: mx.Dtype,
    ) -> None:
        """Record a token written directly to the shared KV pool without copying."""
        if self._pool_ref is None:
            self._pool_ref = (pool, full_pool_idx, n_kv_heads, head_dim, dtype, [slot])
        else:
            self._pool_ref[5].append(slot)
        self.offset += 1

    def _materialize_pooled_tokens(self) -> None:
        """Hydrate contiguous buffers from pending pooled decode slots if needed."""
        if self._materialized_offset >= self.offset:
            return
        if self._pool_ref is None:
            raise RuntimeError(
                "ContiguousAttentionKVCache offset ahead of materialized tokens without pool ref"
            )
        pool, full_pool_idx, n_kv_heads, head_dim, dtype, pending_slots = self._pool_ref
        if not pending_slots:
            return
        if self.keys is None:
            self.max_seq_len = max(self.max_seq_len, self.offset)
            if self._quant_bits is not None:
                self.keys, self.values = _alloc_quant_kv_pair(
                    1,
                    n_kv_heads,
                    self.max_seq_len,
                    head_dim,
                    dtype,
                    self._quant_bits,
                    self._quant_group_size,
                )
            else:
                self.keys = mx.zeros(
                    (1, n_kv_heads, self.max_seq_len, head_dim), dtype=dtype
                )
                self.values = mx.zeros(
                    (1, n_kv_heads, self.max_seq_len, head_dim), dtype=dtype
                )
        elif self.offset > self.max_seq_len:
            self._grow(self.offset)
        k_p, v_p = pool.get_kv(full_pool_idx, mx.array(pending_slots, dtype=mx.int32))
        start = self._materialized_offset
        end = start + len(pending_slots)
        if self._quant_bits is not None:
            for idx in range(3):
                self.keys[idx][:, :, start:end, :] = k_p[idx].transpose(1, 0, 2)[None]
                self.values[idx][:, :, start:end, :] = v_p[idx].transpose(1, 0, 2)[None]
        else:
            self.keys[:, :, start:end, :] = k_p.transpose(1, 0, 2)[None]
            self.values[:, :, start:end, :] = v_p.transpose(1, 0, 2)[None]
        pending_slots.clear()
        self._materialized_offset = end

    def update_and_fetch(self, keys, values):
        """Append K/V and return all valid K/V up to current offset."""
        self._materialize_pooled_tokens()
        if self._quant_bits is not None:
            keys, values = _quantize_kv_pair(
                keys, values, self._quant_bits, self._quant_group_size
            )
            if self.keys is None:
                self._allocate(keys)
            S = keys[0].shape[2]
            end = self.offset + S
            if end > self.max_seq_len:
                self._grow(end)
            for idx in range(3):
                self.keys[idx][:, :, self.offset : end, :] = keys[idx]
                self.values[idx][:, :, self.offset : end, :] = values[idx]
            self.offset = end
            self._materialized_offset = end
            return (
                tuple(arr[:, :, :end, :] for arr in self.keys),
                tuple(arr[:, :, :end, :] for arr in self.values),
            )

        if self.keys is None:
            self._allocate(keys)
        S = keys.shape[2]
        end = self.offset + S
        if end > self.max_seq_len:
            self._grow(end)
        self.keys[:, :, self.offset : end, :] = keys
        self.values[:, :, self.offset : end, :] = values
        self.offset = end
        self._materialized_offset = end
        return self.keys[:, :, :end, :], self.values[:, :, :end, :]

    def write_token(self, k, v) -> None:
        """Write one token. k, v shape: (1, n_kv_heads, 1, head_dim) or quantized tuple."""
        self._materialize_pooled_tokens()
        if self._quant_bits is not None:
            k, v = _quantize_kv_pair(k, v, self._quant_bits, self._quant_group_size)
            if self.keys is None:
                self._allocate(k)
            end = self.offset + 1
            if end > self.max_seq_len:
                self._grow(end)
            for idx in range(3):
                self.keys[idx][:, :, self.offset : end, :] = k[idx]
                self.values[idx][:, :, self.offset : end, :] = v[idx]
            self.offset = end
            self._materialized_offset = end
            return

        if self.keys is None:
            self._allocate(k)
        end = self.offset + 1
        if end > self.max_seq_len:
            self._grow(end)
        self.keys[:, :, self.offset : end, :] = k
        self.values[:, :, self.offset : end, :] = v
        self.offset = end
        self._materialized_offset = end

    def get_kv(self, window: int | None = None):
        """Return valid K/V: (1, n_kv_heads, min(offset, window), ...).

        ``window`` keeps only the trailing window a sliding-window layer can
        attend to; slicing it here costs one op instead of two.
        """
        self._materialize_pooled_tokens()
        if self.keys is None and self._pool_ref is not None:
            _, _, n_kv_heads, head_dim, dtype, _ = self._pool_ref
            if self._quant_bits is not None:
                return _alloc_quant_kv_pair(
                    1,
                    n_kv_heads,
                    0,
                    head_dim,
                    dtype,
                    self._quant_bits,
                    self._quant_group_size,
                )
            empty = mx.zeros((1, n_kv_heads, 0, head_dim), dtype=dtype)
            return empty, empty
        start = 0 if window is None else max(0, self.offset - window)
        if self._quant_bits is not None:
            return (
                tuple(arr[:, :, start : self.offset, :] for arr in self.keys),
                tuple(arr[:, :, start : self.offset, :] for arr in self.values),
            )
        return (
            self.keys[:, :, start : self.offset, :],
            self.values[:, :, start : self.offset, :],
        )

    def reset(self) -> None:
        """Reset for reuse, keeping allocated buffers unless grown past initial size."""
        self.offset = 0
        self._materialized_offset = 0
        self._pool_ref = None
        if self.max_seq_len > self._initial_max_seq_len:
            self.keys = None
            self.values = None
            self.max_seq_len = self._initial_max_seq_len


class WindowedAttentionKVCache:
    """Sliding-window attention KV buffer for one request and one layer.

    Holds the trailing ``window`` tokens plus the in-flight chunk, in
    temporal order, instead of the full sequence.  ``offset`` stays
    absolute (RoPE positions, decode bookkeeping); the dropped prefix
    shows up only in the shorter arrays returned by
    ``update_and_fetch``/``get_kv`` and in the mask offset ``make_mask``
    clamps to, so mask width always equals returned key length.
    """

    __slots__ = (
        "keys",
        "values",
        "offset",
        "window",
        "_local",
        "_quant_bits",
        "_quant_group_size",
        "bits",
        "group_size",
    )

    def __init__(
        self,
        window: int,
        quant_bits: int | None = None,
        quant_group_size: int = 64,
    ):
        _validate_quant_params(quant_bits, quant_group_size)
        self.window = window
        self.keys = None
        self.values = None
        self.offset = 0  # absolute: every token ever written
        self._local = 0  # tokens currently in the buffer
        self._quant_bits = quant_bits
        self._quant_group_size = quant_group_size
        if quant_bits is not None:
            self.bits = quant_bits
            self.group_size = quant_group_size

    @property
    def state(self):
        """Arrays for ``mx.eval`` unpacking."""
        if self.keys is None:
            return ()
        return (self.keys, self.values)

    def reset(self) -> None:
        """Reset for reuse, keeping allocated buffers."""
        self.offset = 0
        self._local = 0

    def make_mask(self, N, return_array=False, window_size=None, **kwargs):
        kept = min(self._local, self.window)
        if window_size is None and self.offset > kept:
            raise RuntimeError(
                "WindowedAttentionKVCache holds only the trailing window and "
                "cannot serve a full-context attention mask"
            )
        # No N == 1 shortcut here: mlx_lm's banded mask is
        # ``linds < rinds + window_size`` (strict), so a window of W admits
        # exactly W keys, while this buffer returns W + 1 once ``kept ==
        # window`` -- the trailing window plus the token just written.
        return make_attention_mask(
            N, kept, return_array=return_array, window_size=window_size
        )

    def _append(self, keys, values) -> tuple[int, int]:
        """Append a chunk in place; return the (start, end) span it serves.

        Split out of ``update_and_fetch`` so the decode path can skip building
        the two return slices, which it discards in favour of ``get_kv``.
        """
        if self._quant_bits is not None:
            keys, values = _quantize_kv_pair(
                keys, values, self._quant_bits, self._quant_group_size
            )
            S = keys[0].shape[2]
            kept = min(self._local, self.window)
            capacity = self.window + max(S, self.window)
            held = self.keys[0].shape[2] if self.keys is not None else 0
            if self._local + S > held or held > capacity:
                new_k = tuple(
                    mx.zeros(
                        (arr.shape[0], arr.shape[1], capacity, arr.shape[3]),
                        dtype=arr.dtype,
                    )
                    for arr in keys
                )
                new_v = tuple(
                    mx.zeros(
                        (arr.shape[0], arr.shape[1], capacity, arr.shape[3]),
                        dtype=arr.dtype,
                    )
                    for arr in values
                )
                if kept:
                    src = slice(self._local - kept, self._local)
                    for idx in range(3):
                        new_k[idx][:, :, :kept, :] = self.keys[idx][:, :, src, :]
                        new_v[idx][:, :, :kept, :] = self.values[idx][:, :, src, :]
                self.keys, self.values, self._local = new_k, new_v, kept
            start, end = self._local - kept, self._local + S
            for idx in range(3):
                self.keys[idx][:, :, self._local : end, :] = keys[idx]
                self.values[idx][:, :, self._local : end, :] = values[idx]
            self._local = end
            self.offset += S
            return start, end

        S = keys.shape[2]
        kept = min(self._local, self.window)
        capacity = self.window + max(S, self.window)
        held = self.keys.shape[2] if self.keys is not None else 0
        if self._local + S > held or held > capacity:
            # Compact the trailing window into a right-sized buffer: this
            # allocates on the first write, drops history when the buffer
            # fills (amortised O(1) per decode token), and shrinks back to
            # 2 * window once an oversized prefill chunk is behind us.
            B, n_kv_heads, _, head_dim = keys.shape
            new_k = mx.zeros((B, n_kv_heads, capacity, head_dim), dtype=keys.dtype)
            new_v = mx.zeros((B, n_kv_heads, capacity, head_dim), dtype=keys.dtype)
            if kept:
                src = slice(self._local - kept, self._local)
                new_k[:, :, :kept, :] = self.keys[:, :, src, :]
                new_v[:, :, :kept, :] = self.values[:, :, src, :]
            self.keys, self.values, self._local = new_k, new_v, kept
        start, end = self._local - kept, self._local + S
        self.keys[:, :, self._local : end, :] = keys
        self.values[:, :, self._local : end, :] = values
        self._local = end
        self.offset += S
        return start, end

    def update_and_fetch(self, keys, values):
        """Append a chunk and return the kept trailing window plus the chunk.

        The kept prefix is ``min(local, window)``, matching what
        ``make_mask`` clamps to earlier in the same forward pass.
        """
        start, end = self._append(keys, values)
        if self._quant_bits is not None:
            return (
                tuple(arr[:, :, start:end, :] for arr in self.keys),
                tuple(arr[:, :, start:end, :] for arr in self.values),
            )
        return self.keys[:, :, start:end, :], self.values[:, :, start:end, :]

    def write_token(self, k, v) -> None:
        """Write one token. k, v shape: (1, n_kv_heads, 1, head_dim) or quantized tuple."""
        self._append(k, v)

    def get_kv(self, window: int | None = None):
        """Return buffered trailing K/V: (1, n_kv_heads, kept, ...).

        ``window`` mirrors :meth:`ContiguousAttentionKVCache.get_kv`, but the
        slice is buffer-relative: this buffer holds at most ``2 * window``
        tokens, so the trailing window starts from ``_local``, not ``offset``.
        """
        start = 0 if window is None else max(0, self._local - window)
        if self._quant_bits is not None:
            return (
                tuple(arr[:, :, start : self._local, :] for arr in self.keys),
                tuple(arr[:, :, start : self._local, :] for arr in self.values),
            )
        return (
            self.keys[:, :, start : self._local, :],
            self.values[:, :, start : self._local, :],
        )


class PoolBackedAttentionKVCache:
    """Lazily gathers cached attention KV from the shared pool during forward.

    Each ``update_and_fetch`` gathers this layer's prefix from the pool
    on demand, keeping operations in the lazy compute graph.  Convert to
    ``ContiguousAttentionKVCache`` via ``to_contiguous`` after the forward pass.
    """

    __slots__ = (
        "_pool",
        "_layer_idx",
        "_slots",
        "offset",
        "_full_keys",
        "_full_values",
        "_new_keys",
        "_new_values",
        "_quant_bits",
        "_quant_group_size",
        "bits",
        "group_size",
    )

    def __init__(
        self,
        pool: MlxAttentionKVPool,
        layer_idx: int,
        slots: mx.array,
        prefix_len: int,
    ):
        self._pool = pool
        self._layer_idx = layer_idx
        self._slots = slots
        self.offset = prefix_len
        self._full_keys = None
        self._full_values = None
        self._new_keys = None
        self._new_values = None
        self._quant_bits = (
            pool.quant_bits if getattr(pool, "is_quantized", False) else None
        )
        self._quant_group_size = getattr(pool, "quant_group_size", 64)
        if self._quant_bits is not None:
            self.bits = self._quant_bits
            self.group_size = self._quant_group_size

    @property
    def keys(self):
        return self._full_keys

    @property
    def values(self):
        return self._full_values

    @property
    def state(self):
        if self._full_keys is not None:
            return (self._full_keys, self._full_values)
        return ()

    def make_mask(self, N, return_array=False, window_size=None, **kwargs):
        return make_attention_mask(
            N, self.offset, return_array=return_array, window_size=window_size
        )

    def update_and_fetch(self, keys, values):
        """Gather cached prefix from pool, concatenate with new K/V."""
        if self._quant_bits is not None:
            S = keys[0].shape[2] if _is_quantized_kv(keys) else keys.shape[2]
            q_keys, q_values = _quantize_kv_pair(
                keys, values, self._quant_bits, self._quant_group_size
            )
            if self.offset > 0:
                k_cached, v_cached = self._pool.get_kv(
                    self._layer_idx, self._slots[: self.offset]
                )
                k_all = tuple(
                    mx.concatenate([kc.transpose(1, 0, 2)[None], kq], axis=2)
                    for kc, kq in zip(k_cached, q_keys)
                )
                v_all = tuple(
                    mx.concatenate([vc.transpose(1, 0, 2)[None], vq], axis=2)
                    for vc, vq in zip(v_cached, q_values)
                )
            else:
                k_all = q_keys
                v_all = q_values

            self.offset += S
            self._full_keys = k_all
            self._full_values = v_all
            self._new_keys = q_keys
            self._new_values = q_values
            return k_all, v_all

        S = keys.shape[2]

        if self.offset > 0:
            k_cached, v_cached = self._pool.get_kv(
                self._layer_idx, self._slots[: self.offset]
            )
            # Pool layout (S, n_kv_heads, head_dim) → cache (1, n_kv_heads, S, head_dim)
            k_cached = k_cached.transpose(1, 0, 2)[None]
            v_cached = v_cached.transpose(1, 0, 2)[None]
            k_all = mx.concatenate([k_cached, keys], axis=2)
            v_all = mx.concatenate([v_cached, values], axis=2)
        else:
            k_all = keys
            v_all = values

        self.offset += S
        self._full_keys = k_all
        self._full_values = v_all
        self._new_keys = keys
        self._new_values = values
        return k_all, v_all

    def to_contiguous(self, max_seq_len: int = 4096) -> ContiguousAttentionKVCache:
        """Convert to contiguous attention KV reusing forward-pass arrays."""
        cache = ContiguousAttentionKVCache(
            max_seq_len=max_seq_len,
            quant_bits=self._quant_bits,
            quant_group_size=self._quant_group_size,
        )
        if self._full_keys is not None:
            cache.update_and_fetch(self._full_keys, self._full_values)
        return cache
