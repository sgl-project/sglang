# SPDX-License-Identifier: Apache-2.0
"""VAR-Q adapter for the shared segmented causal KV-cache lifecycle."""

from __future__ import annotations

from functools import cache
from typing import cast

import torch

from sglang.multimodal_gen.configs.quantization.varq_kv import VARQKVQuantArgs
from sglang.multimodal_gen.runtime.layers.kvcache.qvg_packed_cache import (
    QVGPackedCausalKVCache,
)


@cache
def _varq_functions():
    try:
        from VAR_Q import dequantize_tensor, quantize_tensor
    except ImportError as e:
        raise ImportError(
            "VAR-Q KV-cache quantization requires the optional VAR_Q package; "
            "install it and add it to PYTHONPATH before enabling --kv-cache-varq."
        ) from e
    return quantize_tensor, dequantize_tensor


class VARQPackedCausalKVCache(QVGPackedCausalKVCache):
    """Shared lifecycle with VAR-Q's BLHc codec; pinned sinks stay rejected
    because eviction cannot preserve their range."""

    _cache_label = "VAR-Q"

    def __init__(self, *, batch_size: int, quant_args, **kwargs):
        super().__init__(batch_size=batch_size, quant_args=quant_args, **kwargs)
        grouped = (
            quant_args.compression_ratio != 1.0
            or quant_args.max_scale_seq_len is not None
        )
        if batch_size > 1 and grouped:
            # The pinned codec's grouped CUDA dequant writes non-contiguous
            # batch slices; fail here instead of inside the kernel.
            raise ValueError(
                "VAR-Q grouped scales (compression_ratio != 1 or "
                "max_scale_seq_len set) support batch_size 1 only; use the "
                "default grouping for batch_size > 1"
            )

    def _packed_nbytes(self, packed: dict | None) -> int:
        if not packed:
            return 0
        return sum(
            value.numel() * value.element_size()
            for value in (packed.get("packed"), packed.get("scale"))
            if isinstance(value, torch.Tensor)
        )

    def _pack_tensor(self, tensor: torch.Tensor, role: str) -> dict:
        quantize_tensor, _ = _varq_functions()
        q = cast(VARQKVQuantArgs, self.q)
        if q.bits is None:
            raise RuntimeError("VAR-Q packed cache constructed with quantization off")
        return quantize_tensor(
            tensor,
            kv_role=role,
            quant_bits=int(q.bits),
            qkv_format="BLHc",
            quant_method=q.quant_method,
            pack_to_int32=q.pack_to_int32,
            dequant_dtype=self.dtype,
            compression_ratio=q.compression_ratio,
            max_scale_seq_len=q.max_scale_seq_len,
        )

    def _dequant(self, packed: dict) -> torch.Tensor:
        _, dequantize_tensor = _varq_functions()
        return dequantize_tensor(**packed, dequant_dtype=self.dtype)

    def _decoded_slice(self, decoded: torch.Tensor, i0: int, i1: int) -> torch.Tensor:
        return decoded[:, i0:i1]
