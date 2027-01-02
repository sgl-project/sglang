"""Python entry points for the sgl_kernel Metal extension."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import mlx.core as mx

_METALLIB_NAME = "_metal.metallib"

try:
    from . import _metal

    _metallib_path = Path(_metal.__file__).resolve().parent / _METALLIB_NAME
    if not _metallib_path.is_file():
        raise ImportError(
            f"{_METALLIB_NAME} not found next to the native Metal extension "
            f"at {_metallib_path}"
        )
    _metal.register_library(str(_metallib_path))
except ImportError as _exc:  # pragma: no cover - import guarded at call time
    _metal = None
    _IMPORT_ERROR: Exception | None = _exc
else:
    _IMPORT_ERROR = None

# Python wrappers for the compiled `_metal.*` entry points go below. Wrappers
# validate input shapes/dtypes and then invoke AOT C++ entry points. They do
# not force `mx.eval`, so MLX can keep these calls inside its lazy graph.


def rope_pool_fused(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    positions: mx.array,
    slots: mx.array,
    k_pool: mx.array,
    v_pool: mx.array,
    *,
    head_dim: int,
    num_qo_heads: int,
    num_kv_heads: int,
    rope_base: float,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Apply NeoX RoPE to Q/K and scatter K/V into the MLX KV pool.

    Args:
        q: Query tensor with shape `[num_tokens, num_qo_heads, head_dim]`.
        k: Key tensor with shape `[num_tokens, num_kv_heads, head_dim]`.
        v: Value tensor with shape `[num_tokens, num_kv_heads, head_dim]`.
        positions: int32 positions with shape `[num_tokens]`.
        slots: int32 KV-pool slots with shape `[num_tokens]`; values `< 0`
            skip the pool write for that token.
        k_pool: Existing K pool with shape `[pool_size, num_kv_heads, head_dim]`.
        v_pool: Existing V pool with shape `[pool_size, num_kv_heads, head_dim]`.

    Returns:
        `(q_rot, k_rot, k_pool_new, v_pool_new)`.
    """
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("rope_pool_fused expects q/k/v to be 3-D")
    if positions.ndim != 1 or slots.ndim != 1:
        raise ValueError("rope_pool_fused expects positions/slots to be 1-D")
    if k_pool.ndim != 3 or v_pool.ndim != 3:
        raise ValueError("rope_pool_fused expects pool tensors to be 3-D")
    q_shape = tuple(q.shape)
    k_shape = tuple(k.shape)
    v_shape = tuple(v.shape)
    positions_shape = tuple(positions.shape)
    slots_shape = tuple(slots.shape)
    k_pool_shape = tuple(k_pool.shape)
    v_pool_shape = tuple(v_pool.shape)

    if q_shape != (q_shape[0], num_qo_heads, head_dim):
        raise ValueError(
            f"q shape must be [num_tokens, num_qo_heads, head_dim], got {q.shape}"
        )
    if k_shape != (q_shape[0], num_kv_heads, head_dim):
        raise ValueError(
            f"k shape must be [num_tokens, num_kv_heads, head_dim], got {k.shape}"
        )
    if v_shape != k_shape:
        raise ValueError(f"v shape must match k shape, got {v.shape} vs {k.shape}")
    if positions_shape != (q_shape[0],) or slots_shape != (q_shape[0],):
        raise ValueError("positions/slots must have one entry per token")
    if k_pool_shape[1:] != (num_kv_heads, head_dim):
        raise ValueError(f"k_pool has incompatible shape {k_pool.shape}")
    if v_pool_shape != k_pool_shape:
        raise ValueError(
            f"v_pool shape must match k_pool shape, got {v_pool.shape} vs {k_pool.shape}"
        )
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("q/k/v dtypes must match")
    if k_pool.dtype != q.dtype or v_pool.dtype != q.dtype:
        raise ValueError("pool dtypes must match q/k/v dtype")

    return _metal.rope_pool_fused(
        q,
        k,
        v,
        positions,
        slots,
        k_pool,
        v_pool,
        head_dim,
        num_qo_heads,
        num_kv_heads,
        float(rope_base),
    )


_SUPPORTED_PAGED_DECODE_HEAD_DIMS = (64, 128, 256)


def _validate_paged_decode_common(
    q: mx.array,
    k_pool: mx.array,
    v_pool: mx.array,
    page_table: mx.array,
    seq_lens: mx.array,
    sinks: mx.array | None,
    *,
    head_dim: int,
    num_qo_heads: int,
    num_kv_heads: int,
) -> tuple[mx.array, mx.array, mx.array, mx.array | None]:
    import mlx.core as mx

    if head_dim not in _SUPPORTED_PAGED_DECODE_HEAD_DIMS:
        raise ValueError(
            f"paged_decode_attn supports head_dim in {_SUPPORTED_PAGED_DECODE_HEAD_DIMS}, got {head_dim}"
        )
    if num_qo_heads <= 0 or num_kv_heads <= 0 or num_qo_heads % num_kv_heads != 0:
        raise ValueError(
            "paged_decode_attn requires num_qo_heads > 0, num_kv_heads > 0, "
            f"and num_qo_heads % num_kv_heads == 0, got {num_qo_heads} vs {num_kv_heads}"
        )
    if q.ndim != 3 or k_pool.ndim != 3 or v_pool.ndim != 3:
        raise ValueError("paged_decode_attn expects q, k_pool, v_pool to be 3-D")
    if page_table.ndim != 2 or seq_lens.ndim != 1:
        raise ValueError(
            "paged_decode_attn expects page_table to be 2-D and seq_lens to be 1-D"
        )
    batch_size = q.shape[0]
    if tuple(q.shape) != (batch_size, num_qo_heads, head_dim):
        raise ValueError(
            f"q shape must be [batch, {num_qo_heads}, {head_dim}], got {q.shape}"
        )
    if tuple(k_pool.shape[1:]) != (num_kv_heads, head_dim):
        raise ValueError(f"k_pool has incompatible shape {k_pool.shape}")
    if tuple(v_pool.shape) != tuple(k_pool.shape):
        raise ValueError(
            f"v_pool shape must match k_pool shape, got {v_pool.shape} vs {k_pool.shape}"
        )
    if page_table.shape[0] != batch_size or seq_lens.shape[0] != batch_size:
        raise ValueError("page_table and seq_lens batch dims must match q")
    if k_pool.dtype != q.dtype or v_pool.dtype != q.dtype:
        raise ValueError("k_pool and v_pool dtypes must match q")
    if page_table.dtype != mx.int32:
        page_table = page_table.astype(mx.int32)
    if seq_lens.dtype != mx.int32:
        seq_lens = seq_lens.astype(mx.int32)
    sinks_f32 = None
    if sinks is not None:
        if sinks.ndim != 1 or sinks.shape[0] != num_qo_heads:
            raise ValueError(
                f"sinks must have shape [{num_qo_heads}], got {sinks.shape}"
            )
        sinks_f32 = mx.contiguous(
            sinks.astype(mx.float32) if sinks.dtype != mx.float32 else sinks
        )
    return (
        mx.contiguous(q),
        mx.contiguous(page_table),
        mx.contiguous(seq_lens),
        sinks_f32,
    )


def paged_decode_attn(
    q: mx.array,
    k_pool: mx.array,
    v_pool: mx.array,
    page_table: mx.array,
    seq_lens: mx.array,
    *,
    head_dim: int,
    num_qo_heads: int,
    num_kv_heads: int,
    scale: float,
    sinks: mx.array | None = None,
) -> mx.array:
    """Compute paged decode attention directly from ``MlxAttentionKVPool``.

    Args:
        q: Query tensor with shape ``[batch, num_qo_heads, head_dim]``.
        k_pool: K pool with shape ``[pool_size, num_kv_heads, head_dim]``.
        v_pool: V pool with shape ``[pool_size, num_kv_heads, head_dim]``.
        page_table: int32 slot table with shape ``[batch, max_seq_len]``.
        seq_lens: int32 valid sequence lengths with shape ``[batch]``.
        scale: Attention softmax scale.
        sinks: Optional 1-D attention sink logits with shape ``[num_qo_heads]``.

    Returns:
        Attention output with shape ``[batch, num_qo_heads, head_dim]``.
    """
    q_c, page_table_c, seq_lens_c, sinks_f32 = _validate_paged_decode_common(
        q,
        k_pool,
        v_pool,
        page_table,
        seq_lens,
        sinks,
        head_dim=head_dim,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
    )
    return _metal.paged_decode_attn(
        q_c,
        k_pool,
        v_pool,
        page_table_c,
        seq_lens_c,
        sinks_f32,
        head_dim,
        num_qo_heads,
        num_kv_heads,
        float(scale),
    )


def paged_decode_attn_write_kv(
    q: mx.array,
    k_new: mx.array,
    v_new: mx.array,
    k_pool: mx.array,
    v_pool: mx.array,
    page_table: mx.array,
    seq_lens: mx.array,
    write_slots: mx.array,
    *,
    head_dim: int,
    num_qo_heads: int,
    num_kv_heads: int,
    scale: float,
    sinks: mx.array | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Scatter current-step K/V into the pool and compute paged decode attention.

    Returns:
        ``(attn_out, k_pool_new, v_pool_new)``.
    """
    import mlx.core as mx

    q_c, page_table_c, seq_lens_c, sinks_f32 = _validate_paged_decode_common(
        q,
        k_pool,
        v_pool,
        page_table,
        seq_lens,
        sinks,
        head_dim=head_dim,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
    )
    batch_size = q_c.shape[0]
    if k_new.ndim != 3 or v_new.ndim != 3 or write_slots.ndim != 1:
        raise ValueError(
            "paged_decode_attn_write_kv expects k_new/v_new 3-D and write_slots 1-D"
        )
    if tuple(k_new.shape) != (batch_size, num_kv_heads, head_dim):
        raise ValueError(
            f"k_new shape must be [batch, {num_kv_heads}, {head_dim}], got {k_new.shape}"
        )
    if tuple(v_new.shape) != tuple(k_new.shape):
        raise ValueError(
            f"v_new shape must match k_new shape, got {v_new.shape} vs {k_new.shape}"
        )
    if write_slots.shape[0] != batch_size:
        raise ValueError("write_slots must have one entry per batch request")
    if k_new.dtype != q_c.dtype or v_new.dtype != q_c.dtype:
        raise ValueError("k_new and v_new dtypes must match q")
    if write_slots.dtype != mx.int32:
        write_slots = write_slots.astype(mx.int32)

    return _metal.paged_decode_attn_write_kv(
        q_c,
        mx.contiguous(k_new),
        mx.contiguous(v_new),
        k_pool,
        v_pool,
        page_table_c,
        seq_lens_c,
        mx.contiguous(write_slots),
        sinks_f32,
        head_dim,
        num_qo_heads,
        num_kv_heads,
        float(scale),
    )
