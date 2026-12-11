"""Attention KV cache adapters for the MLX backend."""

from __future__ import annotations

from dataclasses import dataclass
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


def _seq_len_of_kv(keys) -> int:
    return keys[0].shape[2] if _is_quantized_kv(keys) else keys.shape[2]


def _quantize_kv_pair(keys, values, bits: int, group_size: int):
    if _is_quantized_kv(keys):
        return tuple(keys), tuple(values)
    return (
        tuple(mx.quantize(keys, group_size=group_size, bits=bits)),
        tuple(mx.quantize(values, group_size=group_size, bits=bits)),
    )


def _maybe_quantize_kv(keys, values, quant_bits: int | None, quant_group_size: int):
    if quant_bits is None:
        return keys, values
    return _quantize_kv_pair(keys, values, quant_bits, quant_group_size)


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


def _alloc_kv_pair(
    batch_size: int,
    n_kv_heads: int,
    seq_len: int,
    head_dim: int,
    dtype: mx.Dtype,
    quant_bits: int | None = None,
    quant_group_size: int = 64,
):
    if quant_bits is not None:
        return _alloc_quant_kv_pair(
            batch_size,
            n_kv_heads,
            seq_len,
            head_dim,
            dtype,
            quant_bits,
            quant_group_size,
        )
    shape = (batch_size, n_kv_heads, seq_len, head_dim)
    return mx.zeros(shape, dtype=dtype), mx.zeros(shape, dtype=dtype)


def _alloc_kv_pair_like(sample_keys, seq_len: int):
    if _is_quantized_kv(sample_keys):

        def _alloc_one():
            return tuple(
                mx.zeros(
                    (arr.shape[0], arr.shape[1], seq_len, arr.shape[3]), dtype=arr.dtype
                )
                for arr in sample_keys
            )

        return _alloc_one(), _alloc_one()

    B, n_kv_heads, _, head_dim = sample_keys.shape
    shape = (B, n_kv_heads, seq_len, head_dim)
    return mx.zeros(shape, dtype=sample_keys.dtype), mx.zeros(
        shape, dtype=sample_keys.dtype
    )


def _slice_kv_pair(keys, values, start: int, end: int):
    if _is_quantized_kv(keys):
        return (
            tuple(arr[:, :, start:end, :] for arr in keys),
            tuple(arr[:, :, start:end, :] for arr in values),
        )
    return keys[:, :, start:end, :], values[:, :, start:end, :]


def _assign_kv_slice(
    dst_k,
    dst_v,
    dst_start: int,
    dst_end: int,
    src_k,
    src_v,
    src_slice: slice | None = None,
) -> None:
    if _is_quantized_kv(dst_k):
        for idx in range(3):
            dst_k[idx][:, :, dst_start:dst_end, :] = (
                src_k[idx] if src_slice is None else src_k[idx][:, :, src_slice, :]
            )
            dst_v[idx][:, :, dst_start:dst_end, :] = (
                src_v[idx] if src_slice is None else src_v[idx][:, :, src_slice, :]
            )
        return
    dst_k[:, :, dst_start:dst_end, :] = (
        src_k if src_slice is None else src_k[:, :, src_slice, :]
    )
    dst_v[:, :, dst_start:dst_end, :] = (
        src_v if src_slice is None else src_v[:, :, src_slice, :]
    )


@dataclass(slots=True)
class _PoolBinding:
    """Deferred binding from a contiguous cache entry to shared pool slots."""

    pool: MlxAttentionKVPool
    full_pool_idx: int
    n_kv_heads: int
    head_dim: int
    dtype: mx.Dtype
    pending_slots: list[int]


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
        "_has_unpooled_writes",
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
            self.keys, self.values = _alloc_kv_pair(
                1,
                n_kv_heads,
                max_seq_len,
                head_dim,
                dtype,
                quant_bits,
                quant_group_size,
            )
        else:
            self.keys = None
            self.values = None
        self.offset = 0
        self.max_seq_len = max_seq_len
        self._initial_max_seq_len = max_seq_len
        self._materialized_offset = 0
        self._has_unpooled_writes = False
        self._pool_ref: _PoolBinding | None = None

    @property
    def is_pool_backed_for_decode(self) -> bool:
        """Whether this cache can safely participate in zero-copy paged decode."""
        return (
            self.keys is None
            and self._pool_ref is not None
            and not self._has_unpooled_writes
        )

    def make_mask(self, N, return_array=False, window_size=None, **kwargs):
        return make_attention_mask(
            N, self.offset, return_array=return_array, window_size=window_size
        )

    def _allocate(self, keys) -> None:
        """Allocate buffers matching the first key tensor (or quantized 3-tuple)."""
        if self._quant_bits is not None and not _is_quantized_kv(keys):
            B, n_kv_heads, _, head_dim = keys.shape
            self.keys, self.values = _alloc_kv_pair(
                B,
                n_kv_heads,
                self.max_seq_len,
                head_dim,
                keys.dtype,
                self._quant_bits,
                self._quant_group_size,
            )
            return
        self.keys, self.values = _alloc_kv_pair_like(keys, self.max_seq_len)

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
        new_k, new_v = _alloc_kv_pair_like(self.keys, new_max)
        if valid > 0:
            _assign_kv_slice(
                new_k, new_v, 0, valid, self.keys, self.values, slice(0, valid)
            )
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
        self._has_unpooled_writes = False
        self.offset = len(slots)
        self._pool_ref = _PoolBinding(
            pool=pool,
            full_pool_idx=full_pool_idx,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            pending_slots=slots,
        )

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
            self._pool_ref = _PoolBinding(
                pool=pool,
                full_pool_idx=full_pool_idx,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                dtype=dtype,
                pending_slots=[slot],
            )
        else:
            self._pool_ref.pending_slots.append(slot)
        self.offset += 1

    def _materialize_pooled_tokens(self) -> None:
        """Hydrate contiguous buffers from pending pooled decode slots if needed."""
        if self._materialized_offset >= self.offset:
            return
        if self._pool_ref is None:
            raise RuntimeError(
                "ContiguousAttentionKVCache offset ahead of materialized tokens without pool ref"
            )
        binding = self._pool_ref
        if not binding.pending_slots:
            return
        if self.keys is None:
            self.max_seq_len = max(self.max_seq_len, self.offset)
            self.keys, self.values = _alloc_kv_pair(
                1,
                binding.n_kv_heads,
                self.max_seq_len,
                binding.head_dim,
                binding.dtype,
                self._quant_bits,
                self._quant_group_size,
            )
        elif self.offset > self.max_seq_len:
            self._grow(self.offset)
        k_p, v_p = binding.pool.get_kv(
            binding.full_pool_idx, mx.array(binding.pending_slots, dtype=mx.int32)
        )
        start = self._materialized_offset
        end = start + len(binding.pending_slots)
        if self._quant_bits is not None:
            src_k = tuple(arr.transpose(1, 0, 2)[None] for arr in k_p)
            src_v = tuple(arr.transpose(1, 0, 2)[None] for arr in v_p)
        else:
            src_k = k_p.transpose(1, 0, 2)[None]
            src_v = v_p.transpose(1, 0, 2)[None]
        _assign_kv_slice(self.keys, self.values, start, end, src_k, src_v)
        binding.pending_slots.clear()
        self._materialized_offset = end

    def _append_kv(self, keys, values) -> int:
        self._materialize_pooled_tokens()
        self._has_unpooled_writes = True
        keys, values = _maybe_quantize_kv(
            keys, values, self._quant_bits, self._quant_group_size
        )
        if self.keys is None:
            self._allocate(keys)
        end = self.offset + _seq_len_of_kv(keys)
        if end > self.max_seq_len:
            self._grow(end)
        _assign_kv_slice(self.keys, self.values, self.offset, end, keys, values)
        self.offset = end
        self._materialized_offset = end
        return end

    def update_and_fetch(self, keys, values):
        """Append K/V and return all valid K/V up to current offset."""
        end = self._append_kv(keys, values)
        return _slice_kv_pair(self.keys, self.values, 0, end)

    def write_token(self, k, v) -> None:
        """Write one token. k, v shape: (1, n_kv_heads, 1, head_dim) or quantized tuple."""
        self._append_kv(k, v)

    def get_kv(self, window: int | None = None):
        """Return valid K/V: (1, n_kv_heads, min(offset, window), ...).

        ``window`` keeps only the trailing window a sliding-window layer can
        attend to; slicing it here costs one op instead of two.
        """
        self._materialize_pooled_tokens()
        if self.keys is None and self._pool_ref is not None:
            binding = self._pool_ref
            return _alloc_kv_pair(
                1,
                binding.n_kv_heads,
                0,
                binding.head_dim,
                binding.dtype,
                self._quant_bits,
                self._quant_group_size,
            )
        start = 0 if window is None else max(0, self.offset - window)
        return _slice_kv_pair(self.keys, self.values, start, self.offset)

    def reset(self) -> None:
        """Reset for reuse, keeping allocated buffers unless grown past initial size."""
        self.offset = 0
        self._materialized_offset = 0
        self._has_unpooled_writes = False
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
        """Reset for reuse, reclaiming oversized buffers from large prefill chunks."""
        self.offset = 0
        self._local = 0
        if self.keys is not None and _seq_len_of_kv(self.keys) > 2 * self.window:
            self.keys = None
            self.values = None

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
        keys, values = _maybe_quantize_kv(
            keys, values, self._quant_bits, self._quant_group_size
        )
        S = _seq_len_of_kv(keys)
        kept = min(self._local, self.window)
        capacity = self.window + max(S, self.window)
        held = _seq_len_of_kv(self.keys) if self.keys is not None else 0
        if self._local + S > held or held > capacity:
            # Compact the trailing window into a right-sized buffer: this
            # allocates on the first write, drops history when the buffer
            # fills (amortised O(1) per decode token), and shrinks back to
            # 2 * window once an oversized prefill chunk is behind us.
            new_k, new_v = _alloc_kv_pair_like(keys, capacity)
            if kept:
                src = slice(self._local - kept, self._local)
                _assign_kv_slice(new_k, new_v, 0, kept, self.keys, self.values, src)
            self.keys, self.values, self._local = new_k, new_v, kept
        start, end = self._local - kept, self._local + S
        _assign_kv_slice(self.keys, self.values, self._local, end, keys, values)
        self._local = end
        self.offset += S
        return start, end

    def update_and_fetch(self, keys, values):
        """Append a chunk and return the kept trailing window plus the chunk.

        The kept prefix is ``min(local, window)``, matching what
        ``make_mask`` clamps to earlier in the same forward pass.
        """
        start, end = self._append(keys, values)
        return _slice_kv_pair(self.keys, self.values, start, end)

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
        return _slice_kv_pair(self.keys, self.values, start, self._local)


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
