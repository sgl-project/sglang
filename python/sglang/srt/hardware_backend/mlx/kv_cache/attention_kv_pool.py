"""Flat attention KV pool for the MLX backend.

Each layer buffer has shape ``(pool_size, n_kv_heads, head_dim)``.
The pool stores full-attention layers only and stays intentionally
uniform: every stored layer must share the same KV shape and
full-context KV semantics.  Sliding-window layers keep window-bounded
per-request caches instead; heterogeneous KV shapes need per-layer pools.

Slot 0 is reserved as padding (1-based indexing).
"""

import logging
from typing import Any

import mlx.core as mx

logger = logging.getLogger(__name__)

_SUPPORTED_KV_QUANT_BITS = (4, 8)


class MlxAttentionKVPool:
    """Pre-allocated attention KV pool indexed by integer slot IDs."""

    def __init__(
        self,
        pool_size: int,
        num_layers: int,
        n_kv_heads: int,
        head_dim: int,
        dtype: mx.Dtype = mx.float16,
        quant_bits: int | None = None,
        quant_group_size: int = 64,
    ):
        if quant_bits is not None:
            if quant_bits not in _SUPPORTED_KV_QUANT_BITS:
                raise ValueError(
                    f"Unsupported MLX KV quant_bits={quant_bits!r}; "
                    f"expected one of {_SUPPORTED_KV_QUANT_BITS}."
                )
            if quant_group_size <= 0 or head_dim % quant_group_size != 0:
                raise ValueError(
                    f"head_dim={head_dim} must be divisible by "
                    f"quant_group_size={quant_group_size}."
                )

        self.pool_size = pool_size
        self.num_layers = num_layers
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.quant_bits = quant_bits
        self.quant_group_size = quant_group_size

        self.k_scales: list[mx.array] = []
        self.k_biases: list[mx.array] = []
        self.v_scales: list[mx.array] = []
        self.v_biases: list[mx.array] = []
        self._allocate_buffers()

        bytes_per_slot = (
            self.bytes_per_layer_slot(
                n_kv_heads,
                head_dim,
                dtype,
                quant_bits=quant_bits,
                quant_group_size=quant_group_size,
            )
            * num_layers
        )
        mem_mb = (pool_size * bytes_per_slot) / (1024 * 1024)
        quant_desc = (
            f", quant={quant_bits}bit/gs{quant_group_size}"
            if quant_bits is not None
            else ""
        )
        logger.info(
            f"MlxAttentionKVPool: {pool_size} slots x {num_layers} layers "
            f"x {n_kv_heads} heads x {head_dim} dim, "
            f"dtype={dtype}{quant_desc}, ~{mem_mb:.1f} MB"
        )

    @property
    def is_quantized(self) -> bool:
        return self.quant_bits is not None

    @staticmethod
    def bytes_per_layer_slot(
        n_kv_heads: int,
        head_dim: int,
        dtype: mx.Dtype,
        quant_bits: int | None = None,
        quant_group_size: int = 64,
    ) -> int:
        """Exact byte footprint of one slot in one full-attention layer (K + V)."""
        if quant_bits is None:
            return 2 * n_kv_heads * head_dim * dtype.size
        if quant_bits not in _SUPPORTED_KV_QUANT_BITS:
            raise ValueError(
                f"Unsupported MLX KV quant_bits={quant_bits!r}; "
                f"expected one of {_SUPPORTED_KV_QUANT_BITS}."
            )
        if quant_group_size <= 0 or head_dim % quant_group_size != 0:
            raise ValueError(
                f"head_dim={head_dim} must be divisible by "
                f"quant_group_size={quant_group_size}."
            )
        el_per_int = 32 // quant_bits
        packed_dim = head_dim // el_per_int
        num_groups = head_dim // quant_group_size
        per_tensor_per_head = packed_dim * 4 + 2 * num_groups * dtype.size
        return 2 * n_kv_heads * per_tensor_per_head

    def _allocate_buffers(self) -> None:
        if self.quant_bits is None:
            shape = (self.pool_size, self.n_kv_heads, self.head_dim)
            self.k_buffer = [
                mx.zeros(shape, dtype=self.dtype) for _ in range(self.num_layers)
            ]
            self.v_buffer = [
                mx.zeros(shape, dtype=self.dtype) for _ in range(self.num_layers)
            ]
            self.k_scales = []
            self.k_biases = []
            self.v_scales = []
            self.v_biases = []
            return

        el_per_int = 32 // self.quant_bits
        packed_shape = (self.pool_size, self.n_kv_heads, self.head_dim // el_per_int)
        meta_shape = (
            self.pool_size,
            self.n_kv_heads,
            self.head_dim // self.quant_group_size,
        )
        self.k_buffer = [
            mx.zeros(packed_shape, dtype=mx.uint32) for _ in range(self.num_layers)
        ]
        self.v_buffer = [
            mx.zeros(packed_shape, dtype=mx.uint32) for _ in range(self.num_layers)
        ]
        self.k_scales = [
            mx.zeros(meta_shape, dtype=self.dtype) for _ in range(self.num_layers)
        ]
        self.k_biases = [
            mx.zeros(meta_shape, dtype=self.dtype) for _ in range(self.num_layers)
        ]
        self.v_scales = [
            mx.zeros(meta_shape, dtype=self.dtype) for _ in range(self.num_layers)
        ]
        self.v_biases = [
            mx.zeros(meta_shape, dtype=self.dtype) for _ in range(self.num_layers)
        ]

    def set_kv(self, layer_id: int, slots: mx.array, k: Any, v: Any) -> None:
        """Scatter K/V (or quantized 3-tuples) into *slots* for one layer."""
        if self.quant_bits is not None:
            k_q, k_s, k_b = k
            v_q, v_s, v_b = v
            self.k_buffer[layer_id][slots] = k_q
            self.k_scales[layer_id][slots] = k_s
            self.k_biases[layer_id][slots] = k_b
            self.v_buffer[layer_id][slots] = v_q
            self.v_scales[layer_id][slots] = v_s
            self.v_biases[layer_id][slots] = v_b
            return
        self.k_buffer[layer_id][slots] = k
        self.v_buffer[layer_id][slots] = v

    def get_kv(self, layer_id: int, slots: mx.array) -> tuple[Any, Any]:
        """Gather K/V (or quantized 3-tuples) from *slots* for one layer."""
        if self.quant_bits is not None:
            return (
                (
                    self.k_buffer[layer_id][slots],
                    self.k_scales[layer_id][slots],
                    self.k_biases[layer_id][slots],
                ),
                (
                    self.v_buffer[layer_id][slots],
                    self.v_scales[layer_id][slots],
                    self.v_biases[layer_id][slots],
                ),
            )
        return self.k_buffer[layer_id][slots], self.v_buffer[layer_id][slots]

    def set_kv_all_layers(self, slots: mx.array, k_all: Any, v_all: Any) -> None:
        """Scatter K/V across all layers without re-quantization."""
        if (
            self.quant_bits is not None
            and isinstance(k_all, (tuple, list))
            and len(k_all) == 3
            and isinstance(k_all[0], mx.array)
        ):
            for i in range(self.num_layers):
                self.set_kv(
                    i,
                    slots,
                    (k_all[0][i], k_all[1][i], k_all[2][i]),
                    (v_all[0][i], v_all[1][i], v_all[2][i]),
                )
            return
        for i in range(self.num_layers):
            self.set_kv(i, slots, k_all[i], v_all[i])

    def rebind_layer_buffers(
        self,
        full_pool_idx: int,
        k_buf: mx.array,
        v_buf: mx.array,
        k_scales: mx.array | None = None,
        k_biases: mx.array | None = None,
        v_scales: mx.array | None = None,
        v_biases: mx.array | None = None,
    ) -> None:
        """Rebind donated output buffers for *full_pool_idx* after an in-place kernel."""
        self.k_buffer[full_pool_idx] = k_buf
        self.v_buffer[full_pool_idx] = v_buf
        if self.quant_bits is not None:
            if (
                k_scales is None
                or k_biases is None
                or v_scales is None
                or v_biases is None
            ):
                raise ValueError(
                    "Quantized KV pool requires k_scales, k_biases, "
                    "v_scales, and v_biases when rebinding layer buffers."
                )
            self.k_scales[full_pool_idx] = k_scales
            self.k_biases[full_pool_idx] = k_biases
            self.v_scales[full_pool_idx] = v_scales
            self.v_biases[full_pool_idx] = v_biases

    def all_buffers(self) -> list[mx.array]:
        """Return all buffer arrays (for ``mx.eval``)."""
        if self.quant_bits is not None:
            return (
                self.k_buffer
                + self.v_buffer
                + self.k_scales
                + self.k_biases
                + self.v_scales
                + self.v_biases
            )
        return self.k_buffer + self.v_buffer

    def clear(self) -> None:
        """Zero all buffers."""
        self._allocate_buffers()
