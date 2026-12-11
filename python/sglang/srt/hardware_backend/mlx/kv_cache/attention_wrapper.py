"""Batched decode attention wrapper for MLX backend."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import quantized_scaled_dot_product_attention

from sglang.srt.hardware_backend.mlx.aot import (
    MlxAOTKernelContext,
    MlxAOTKernelSet,
    MlxAOTRoPEContext,
)
from sglang.srt.hardware_backend.mlx.kv_cache.attention_contract import (
    get_attention_scale,
    get_head_dim,
    get_num_heads,
    get_num_kv_heads,
)
from sglang.srt.hardware_backend.mlx.kv_cache.attention_kv_cache import (
    ContiguousAttentionKVCache,
    WindowedAttentionKVCache,
)

_thread_local = threading.local()


# TODO: Move from threading to multiprocessing or asyncio
@dataclass
class BatchedDecodeContext:
    """Context set before batched decode, read by attention wrappers."""

    batch_size: int
    seq_lens: list[int]  # per-request token count before the new token
    # attention_layer_caches[cache_idx][req_idx], dense over attention layers.
    # Windowed caches hold only trailing-window KV, so read them through
    # write_token/get_kv, never by slicing .keys at an absolute offset.
    attention_layer_caches: list[
        list[ContiguousAttentionKVCache | WindowedAttentionKVCache]
    ]
    attention_pool_index_by_layer: dict[int, int] = field(default_factory=dict)
    # Dense index into the shared pool's buffers; full-attention layers only.
    full_kv_pool_index_by_layer: dict[int, int] = field(default_factory=dict)

    # Optional AOT kernel state. Keep kernel-specific fields out of the regular
    # MLX decode path so future AOT kernels can be added without growing this
    # context one field at a time.
    aot: MlxAOTKernelContext = field(default_factory=MlxAOTKernelContext)

    # Derived tensors/metadata, shared across all layers in one forward pass.
    offsets: mx.array = field(init=False)
    max_len: int = field(init=False)
    valid_lens: mx.array = field(init=False)
    needs_padding: bool = field(init=False)
    pad_sizes: list[int] = field(init=False)
    positions: Optional[mx.array] = field(init=False)
    # Padding metadata memo, keyed by window size: it depends only on
    # ``seq_lens`` and the window, so every layer sharing a window reuses
    # one entry instead of rebuilding it.
    _padding_by_window: dict = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        seq_lens = self.seq_lens
        max_seq_len = max(seq_lens)
        self.offsets = mx.array(seq_lens, dtype=mx.int32)
        self.max_len = max_seq_len + 1
        self.valid_lens = self.offsets + 1
        self.needs_padding = min(seq_lens) < max_seq_len
        self.pad_sizes = [max_seq_len - s for s in seq_lens]
        self.positions = mx.arange(self.max_len) if self.needs_padding else None
        if not self.attention_pool_index_by_layer:
            self.attention_pool_index_by_layer = {
                idx: idx for idx in range(len(self.attention_layer_caches))
            }
        if (
            self.aot.rope is not None or self.aot.paged_decode is not None
        ) and not self.full_kv_pool_index_by_layer:
            # The fused pool kernels address pool buffers by full-attention index;
            # defaulting to the cache index would write/read the wrong buffer
            # whenever sliding-window layers are interleaved.
            raise ValueError(
                "BatchedDecodeContext requires full_kv_pool_index_by_layer "
                "when an AOT pool kernel is active"
            )

    def decode_padding(
        self, window: int | None
    ) -> tuple[list[int], Optional[mx.array]]:
        """Right-pad sizes and the keep-mask for one decode step.

        Requests are padded to a common KV width so they can be batched into
        one SDPA call.  Without a window that width is ``max_len``; a
        sliding-window layer only reads the trailing ``window`` keys, so its
        width is ``max(min(seq_len + 1, window))`` instead -- which is why the
        context's full-length metadata cannot be reused for it.

        The mask is boolean (``True`` keeps the key), broadcast-shaped
        ``(B, 1, 1, width)``, and ``None`` when no request needs padding.
        """
        cached = self._padding_by_window.get(window, None)
        if cached is not None:
            return cached

        if window is None:
            pad_sizes = self.pad_sizes
            keep = (
                self.positions[None, :] < self.valid_lens[:, None]
                if self.needs_padding
                else None
            )
        else:
            eff_lens = [min(n + 1, window) for n in self.seq_lens]
            max_eff = max(eff_lens)
            pad_sizes = [max_eff - n for n in eff_lens]
            keep = (
                mx.arange(max_eff)[None, :]
                < mx.array(eff_lens, dtype=mx.int32)[:, None]
                if min(eff_lens) < max_eff
                else None
            )

        result = (pad_sizes, None if keep is None else keep[:, None, None, :])
        self._padding_by_window[window] = result
        return result

    @classmethod
    def from_decode(
        cls,
        *,
        caches: list[list[Any]],
        req_ids: list[str],
        aot_kernels: MlxAOTKernelSet,
        kv_pool: Any | None,
        req_pool_idx: dict[str, int],
        req_to_token_pool: Any | None,
        attention_layer_indices: list[int] | None = None,
        attention_pool_index_by_layer: dict[int, int] | None = None,
        full_kv_pool_index_by_layer: dict[int, int] | None = None,
        req_owned_lens: dict[str, int] | None = None,
        req_synced_offset: dict[str, int] | None = None,
    ) -> BatchedDecodeContext:
        batch_size = len(req_ids)
        if attention_layer_indices is None:
            attention_layer_indices = list(range(len(caches[0])))
        # Any attention layer will do: ``offset`` is the ABSOLUTE sequence
        # position on every cache, even a windowed one storing far fewer tokens.
        seq_lens = [
            caches[i][attention_layer_indices[0]].offset for i in range(batch_size)
        ]
        attention_layer_caches = [
            [caches[i][layer_idx] for i in range(batch_size)]
            for layer_idx in attention_layer_indices
        ]
        return cls(
            batch_size=batch_size,
            seq_lens=seq_lens,
            attention_layer_caches=attention_layer_caches,
            attention_pool_index_by_layer=attention_pool_index_by_layer or {},
            full_kv_pool_index_by_layer=full_kv_pool_index_by_layer or {},
            aot=MlxAOTKernelContext.from_decode(
                aot_kernels=aot_kernels,
                kv_pool=kv_pool,
                req_ids=req_ids,
                req_pool_idx=req_pool_idx,
                req_to_token_pool=req_to_token_pool,
                layer_caches=attention_layer_caches,
                req_owned_lens=req_owned_lens,
                req_synced_offset=req_synced_offset,
            ),
        )


def set_context(ctx: Optional[BatchedDecodeContext]) -> None:
    _thread_local.batched_ctx = ctx


def get_context() -> Optional[BatchedDecodeContext]:
    return getattr(_thread_local, "batched_ctx", None)


def clear_context() -> None:
    _thread_local.batched_ctx = None


def _pad_kv_zeros(kv: Any, n_kv_heads: int, head_dim: int, pad: int) -> Any:
    if isinstance(kv, tuple):
        return tuple(
            mx.concatenate(
                [arr, mx.zeros((1, n_kv_heads, pad, arr.shape[3]), dtype=arr.dtype)],
                axis=2,
            )
            for arr in kv
        )
    return mx.concatenate(
        [kv, mx.zeros((1, n_kv_heads, pad, head_dim), dtype=kv.dtype)],
        axis=2,
    )


def _concat_kv_batch(items: list[Any], is_quantized: bool) -> Any:
    if is_quantized:
        return tuple(
            mx.concatenate([item[idx] for item in items], axis=0) for idx in range(3)
        )
    return mx.concatenate(items, axis=0)


def _apply_gate_and_o_proj(
    inner: nn.Module, output: mx.array, gate: mx.array | None
) -> mx.array:
    if gate is not None:
        output = output * mx.sigmoid(gate)
    return inner.o_proj(output)


class MLXAttentionWrapper(nn.Module):
    """Wraps an mlx-lm Attention for batched decode (BS>1).

    When ``BatchedDecodeContext`` is set, performs per-request RoPE,
    cache writes, and batched SDPA.  Otherwise delegates to inner module.

    ``window_size`` marks a sliding-window layer: the wrapper attends to
    the trailing window of the cached keys only, which is numerically
    identical to a rotating cache.  Both cache kinds keep KV in temporal
    order and report absolute offsets, so the same trailing-window slice
    works whether the cache holds full history or only the window.
    """

    def __init__(
        self, inner: nn.Module, layer_idx: int, window_size: int | None = None
    ):
        super().__init__()
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_layer_idx", layer_idx)
        object.__setattr__(self, "_window_size", window_size)
        # Resolved once at patch time (weights are loaded before patching and
        # the inner module is never swapped afterwards), keeping the decode
        # hot path free of attribute scans and failing fast on a bad module.
        scale = get_attention_scale(inner)
        if scale is None:
            raise RuntimeError(
                f"Cannot determine attention scale for {type(inner).__name__}"
            )
        n_heads = get_num_heads(inner)
        n_kv_heads = get_num_kv_heads(inner)
        if n_heads is None or n_kv_heads is None:
            raise RuntimeError(
                f"Cannot determine attention head counts for {type(inner).__name__}"
            )
        object.__setattr__(self, "_scale", scale)
        object.__setattr__(self, "_n_heads", n_heads)
        object.__setattr__(self, "_n_kv_heads", n_kv_heads)
        # None for modules that expose head_dim only through a projection
        # shape; _batched_decode falls back to the runtime K shape.
        object.__setattr__(self, "_head_dim", get_head_dim(inner))
        object.__setattr__(self, "_has_q_norm", hasattr(inner, "q_norm"))
        object.__setattr__(self, "_has_k_norm", hasattr(inner, "k_norm"))
        # Only pass sinks when the module has them: the kwarg requires a
        # recent mlx and must not constrain models without sinks.
        sinks = getattr(inner, "sinks", None)
        object.__setattr__(self, "_sinks", sinks)
        object.__setattr__(
            self, "_sink_kwargs", {} if sinks is None else {"sinks": sinks}
        )
        sinks_f32 = None
        if sinks is not None and sinks.ndim == 1 and sinks.shape[0] == n_heads:
            sinks_f32 = mx.contiguous(
                sinks.astype(mx.float32) if sinks.dtype != mx.float32 else sinks
            )
        object.__setattr__(self, "_sinks_f32", sinks_f32)

    def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
        ctx = get_context()
        if ctx is None:
            return self._inner(x, mask=mask, cache=cache)
        return self._batched_decode(x, ctx)

    def _batched_decode(self, x: mx.array, ctx: BatchedDecodeContext) -> mx.array:
        inner = self._inner
        layer_idx = self._layer_idx
        B = ctx.batch_size
        n_heads = self._n_heads
        n_kv_heads = self._n_kv_heads

        q_proj_output = inner.q_proj(x)
        keys = inner.k_proj(x)
        values = inner.v_proj(x)

        head_dim = self._head_dim
        if head_dim is None:
            head_dim = keys.shape[-1] // n_kv_heads

        q_width = n_heads * head_dim
        gate = None
        if q_proj_output.shape[-1] == q_width:
            queries = q_proj_output.reshape(B, 1, n_heads, head_dim)
        elif q_proj_output.shape[-1] == 2 * q_width:
            queries, gate = mx.split(
                q_proj_output.reshape(B, 1, n_heads, 2 * head_dim), 2, axis=-1
            )
            gate = gate.reshape(B, 1, q_width)
        else:
            raise RuntimeError(
                f"Unexpected q_proj output shape {q_proj_output.shape} for "
                f"{type(inner).__name__}"
            )

        keys = keys.reshape(B, 1, n_kv_heads, head_dim)
        values = values.reshape(B, 1, n_kv_heads, head_dim)

        if self._has_q_norm:
            queries = inner.q_norm(queries)
        if self._has_k_norm:
            keys = inner.k_norm(keys)

        queries = queries.transpose(0, 2, 1, 3)
        keys = keys.transpose(0, 2, 1, 3)
        values = values.transpose(0, 2, 1, 3)

        # Vectorized RoPE with per-batch offsets (cached on the context).
        offsets = ctx.offsets
        cache_idx = ctx.attention_pool_index_by_layer[layer_idx]
        window = self._window_size
        layer_caches = ctx.attention_layer_caches[cache_idx]
        is_quantized = bool(layer_caches) and hasattr(layer_caches[0], "bits")

        rope_scattered_pool = False
        if (
            ctx.aot.rope is not None
            and window is None
            and not is_quantized
            and not getattr(ctx.aot.rope.kv_pool, "is_quantized", False)
        ):
            # AOT path: real .metallib RoPE + fused scatter into this layer's
            # pool buffer.
            queries, keys = self._rope_custom_aot(
                queries,
                keys,
                values,
                offsets,
                ctx.full_kv_pool_index_by_layer[layer_idx],
                ctx.aot.rope,
            )
            rope_scattered_pool = ctx.aot.rope.new_token_slots is not None
        else:
            # Fallback: MLX's built-in mx.fast.rope. Used when the AOT kernel
            # isn't built, the model uses an unsupported RoPE variant, KV is
            # quantized (float-only pool scatter), or the layer is sliding-window
            # (windowed KV never enters the pool).
            queries = inner.rope(queries, offset=offsets)
            keys = inner.rope(keys, offset=offsets)

        paged_ctx = ctx.aot.paged_decode
        pool_is_quantized = (
            bool(getattr(paged_ctx.kv_pool, "is_quantized", False))
            if paged_ctx is not None
            else False
        )
        pool_quant_bits = (
            getattr(paged_ctx.kv_pool, "quant_bits", None)
            if pool_is_quantized
            else None
        )
        pool_quant_group_size = (
            getattr(paged_ctx.kv_pool, "quant_group_size", 64)
            if pool_is_quantized
            else 64
        )
        can_paged_decode = (
            paged_ctx is not None
            and window is None
            and head_dim == paged_ctx.kernel.head_dim
            and n_heads == paged_ctx.kernel.num_qo_heads
            and n_kv_heads == paged_ctx.kernel.num_kv_heads
            and keys.dtype in (mx.float16, mx.bfloat16, mx.float32)
            and queries.dtype == keys.dtype
            and (self._sinks is None or self._sinks_f32 is not None)
            and all(
                isinstance(c, ContiguousAttentionKVCache)
                and not getattr(c, "_has_unpooled_writes", False)
                for c in layer_caches
            )
            and (
                (
                    pool_is_quantized
                    and is_quantized
                    and not rope_scattered_pool
                    and paged_ctx.kernel.supports_quantized
                    and pool_quant_bits in (4, 8)
                    and pool_quant_group_size == 64
                    and paged_ctx.kv_pool.dtype == keys.dtype
                    and all(
                        getattr(c, "bits", None) == pool_quant_bits
                        and getattr(c, "group_size", None) == pool_quant_group_size
                        for c in layer_caches
                    )
                )
                if pool_is_quantized
                else not is_quantized
            )
        )
        if can_paged_decode:
            full_pool_idx = ctx.full_kv_pool_index_by_layer[layer_idx]
            q_flat = queries[:, :, 0, :]
            if pool_is_quantized:
                (
                    attn_flat,
                    k_q_new,
                    k_s_new,
                    k_b_new,
                    v_q_new,
                    v_s_new,
                    v_b_new,
                ) = paged_ctx.kernel.paged_decode_attn_quant_write_kv(
                    q_flat,
                    keys[:, :, 0, :],
                    values[:, :, 0, :],
                    paged_ctx.kv_pool.k_buffer[full_pool_idx],
                    paged_ctx.kv_pool.k_scales[full_pool_idx],
                    paged_ctx.kv_pool.k_biases[full_pool_idx],
                    paged_ctx.kv_pool.v_buffer[full_pool_idx],
                    paged_ctx.kv_pool.v_scales[full_pool_idx],
                    paged_ctx.kv_pool.v_biases[full_pool_idx],
                    paged_ctx.page_table,
                    ctx.valid_lens,
                    paged_ctx.new_token_slots,
                    head_dim=head_dim,
                    num_qo_heads=n_heads,
                    num_kv_heads=n_kv_heads,
                    scale=self._scale,
                    bits=pool_quant_bits,
                    group_size=pool_quant_group_size,
                    sinks=self._sinks_f32,
                )
                paged_ctx.kv_pool.rebind_layer_buffers(
                    full_pool_idx,
                    k_q_new,
                    v_q_new,
                    k_scales=k_s_new,
                    k_biases=k_b_new,
                    v_scales=v_s_new,
                    v_biases=v_b_new,
                )
            else:
                k_pool = paged_ctx.kv_pool.k_buffer[full_pool_idx]
                v_pool = paged_ctx.kv_pool.v_buffer[full_pool_idx]
                if rope_scattered_pool:
                    attn_flat = paged_ctx.kernel.paged_decode_attn(
                        q_flat,
                        k_pool,
                        v_pool,
                        paged_ctx.page_table,
                        ctx.valid_lens,
                        head_dim=head_dim,
                        num_qo_heads=n_heads,
                        num_kv_heads=n_kv_heads,
                        scale=self._scale,
                        sinks=self._sinks_f32,
                    )
                else:
                    attn_flat, k_pool_new, v_pool_new = (
                        paged_ctx.kernel.paged_decode_attn_write_kv(
                            q_flat,
                            keys[:, :, 0, :],
                            values[:, :, 0, :],
                            k_pool,
                            v_pool,
                            paged_ctx.page_table,
                            ctx.valid_lens,
                            paged_ctx.new_token_slots,
                            head_dim=head_dim,
                            num_qo_heads=n_heads,
                            num_kv_heads=n_kv_heads,
                            scale=self._scale,
                            sinks=self._sinks_f32,
                        )
                    )
                    paged_ctx.kv_pool.rebind_layer_buffers(
                        full_pool_idx, k_pool_new, v_pool_new
                    )

            slot_list = paged_ctx.new_token_slots_list
            for i in range(B):
                layer_caches[i].record_pooled_token(
                    paged_ctx.kv_pool,
                    full_pool_idx,
                    slot_list[i],
                    n_kv_heads,
                    head_dim,
                    keys.dtype,
                )

            return _apply_gate_and_o_proj(inner, attn_flat.reshape(B, 1, -1), gate)

        output = self._padded_batched_sdpa(
            queries,
            keys,
            values,
            layer_caches,
            ctx,
            n_kv_heads,
            head_dim,
            is_quantized,
        )
        return _apply_gate_and_o_proj(inner, output, gate)

    def _padded_batched_sdpa(
        self,
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        layer_caches: list[ContiguousAttentionKVCache | WindowedAttentionKVCache],
        ctx: BatchedDecodeContext,
        n_kv_heads: int,
        head_dim: int,
        is_quantized: bool,
    ) -> mx.array:
        """Write per-request KV, right-pad to common width, and run SDPA."""
        if is_quantized and self._sinks is not None:
            raise ValueError("Quantized SDPA does not support attention sinks.")

        B = ctx.batch_size
        window = self._window_size
        # A sliding-window layer reads only the trailing ``window`` keys, so its
        # padded width differs from the unwindowed one.  Both are memoised on
        # the context and shared by every layer of their kind.
        pad_sizes, attn_mask = ctx.decode_padding(window)

        bits = layer_caches[0].bits if is_quantized else None
        group_size = layer_caches[0].group_size if is_quantized else None
        all_k = []
        all_v = []

        # TODO: replace per-request loop with native batched/ragged
        # attention once mx.fast.scaled_dot_product_attention supports
        # variable-length sequences.
        for i in range(B):
            if is_quantized and (
                getattr(layer_caches[i], "bits", None) != bits
                or getattr(layer_caches[i], "group_size", None) != group_size
            ):
                raise ValueError(
                    "Batched decode requires uniform KV quantization parameters across requests."
                )
            layer_caches[i].write_token(keys[i : i + 1], values[i : i + 1])
            k_all, v_all = layer_caches[i].get_kv(window)
            pad = pad_sizes[i]
            if pad > 0:
                k_all = _pad_kv_zeros(k_all, n_kv_heads, head_dim, pad)
                v_all = _pad_kv_zeros(v_all, n_kv_heads, head_dim, pad)
            all_k.append(k_all)
            all_v.append(v_all)

        keys_b = _concat_kv_batch(all_k, is_quantized)
        values_b = _concat_kv_batch(all_v, is_quantized)

        if is_quantized:
            output = quantized_scaled_dot_product_attention(
                queries,
                keys_b,
                values_b,
                scale=self._scale,
                mask=attn_mask,
                group_size=group_size,
                bits=bits,
            )
        else:
            output = mx.fast.scaled_dot_product_attention(
                queries,
                keys_b,
                values_b,
                scale=self._scale,
                mask=attn_mask,
                **self._sink_kwargs,
            )

        return output.transpose(0, 2, 1, 3).reshape(B, 1, -1)

    @staticmethod
    def _rope_custom_aot(
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        positions: mx.array,
        full_pool_idx: int,
        rope_ctx: MlxAOTRoPEContext,
    ) -> tuple[mx.array, mx.array]:
        """AOT path: rotate Q/K and scatter K/V into the shared pool.

        The kernel call does RoPE on Q/K and scatters
        rotated K + (untouched) V into ``kv_pool`` buffer ``full_pool_idx``
        at ``new_token_slots``.

        If ``new_token_slots`` is None, slot=-1 sentinel is used (no pool
        write, RoPE-only mode). Returns rotated (queries, keys) in the
        original 4-D attention layout. ``values`` is unchanged by RoPE.
        """
        # (B, n_heads, 1, head_dim) -> (B, n_heads, head_dim) for kernel
        q_flat = queries[:, :, 0, :]
        k_flat = keys[:, :, 0, :]
        v_flat = values[:, :, 0, :]
        B = q_flat.shape[0]

        if rope_ctx.new_token_slots is None:
            slots = mx.full((B,), -1, dtype=mx.int32)
        else:
            slots = rope_ctx.new_token_slots.astype(mx.int32)

        k_pool = rope_ctx.kv_pool.k_buffer[full_pool_idx]
        v_pool = rope_ctx.kv_pool.v_buffer[full_pool_idx]

        q_rot, k_rot, k_pool_new, v_pool_new = rope_ctx.kernel.rope_pool_fused(
            q_flat,
            k_flat,
            v_flat,
            positions,
            slots,
            k_pool,
            v_pool,
            head_dim=rope_ctx.kernel.config["head_dim"],
            num_qo_heads=rope_ctx.kernel.config["num_qo_heads"],
            num_kv_heads=rope_ctx.kernel.config["num_kv_heads"],
            rope_base=rope_ctx.kernel.base,
        )
        # Rebind pool buffers (zero-copy donation result).
        rope_ctx.kv_pool.rebind_layer_buffers(full_pool_idx, k_pool_new, v_pool_new)

        # (B, n_heads, head_dim) -> (B, n_heads, 1, head_dim) for SDPA path
        return q_rot[:, :, None, :], k_rot[:, :, None, :]
