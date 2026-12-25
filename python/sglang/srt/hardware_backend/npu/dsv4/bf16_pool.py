"""Ascend 950 DeepSeek-V4 PA_ND pools for unquantized rollouts."""

import logging

import torch

from sglang.srt.hardware_backend.npu.attention.dsv4_bf16 import write_rows
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import NPUDSV4KVLayout
from sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool import (
    DSV4NPUTokenToKVPool,
    NPUDeepSeekV4IndexerPool,
    NPUDeepSeekV4SingleKVPool,
)

logger = logging.getLogger(__name__)
_LAYOUT = NPUDSV4KVLayout.V4_FULL_BF16


class _BF16KVPool(NPUDeepSeekV4SingleKVPool):
    def get_bytes_per_token(self):
        return (self.qk_nope_head_dim + self.qk_rope_head_dim) * torch.bfloat16.itemsize


class _BF16IndexerPool(NPUDeepSeekV4IndexerPool):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, use_fp4_indexer=False, **kwargs)

    def _npu_index_row_dims(self):
        return _LAYOUT.indexer_kv_info(self.index_head_dim)

    @property
    def index_key_bytes_per_token(self):
        return self.index_head_dim * torch.bfloat16.itemsize

    def get_bytes_per_token(self):
        return self.index_key_bytes_per_token

    def set_index_k_scale(self, layer_id, loc, index_k, index_k_scale):
        if index_k_scale is not None:
            raise ValueError("BF16 index K does not use scales")
        write_rows(self.index_k_buffer[layer_id], loc, index_k)


class BF16TokenToKVPool(DSV4NPUTokenToKVPool):
    _v4_kv_pool_cls = _BF16KVPool
    _v4_indexer_pool_cls = _BF16IndexerPool

    def _window_kv_layout(self):
        return _LAYOUT

    def compressed_kv_layout(self, compress_ratio):
        if compress_ratio not in (4, 128):
            raise ValueError(f"Unsupported BF16 compression ratio {compress_ratio}")
        return _LAYOUT

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pools = {"SWA": self.swa_kv_pool.kv_buffer}
        for ratio, pool in self.kv_pools.items():
            if pool is not None:
                pools[f"C{ratio}"] = pool.kv_buffer
        indexer = self.index_pools.get(4)
        if indexer is not None:
            if any(s.numel() for s in indexer.index_scale_buffer):
                raise ValueError("Unexpected C4 index scales for BF16")
            pools["C4.index_K"] = indexer.index_k_buffer
        for name, buffers in pools.items():
            if not buffers:
                continue
            if any(t.dtype != torch.bfloat16 for t in buffers):
                raise TypeError(f"Non-BF16 {name} storage")
            logger.info(
                "DSV4 BF16 %s device=%s dtype=%s shape=%s buffers=%d",
                name,
                buffers[0].device,
                buffers[0].dtype,
                tuple(buffers[0].shape),
                len(buffers),
            )

    def set_swa_buffer(self, layer_id, loc, cache, cp_gathered_full=False):
        write_rows(self.get_swa_buffer(layer_id), loc, cache)

    def set_compress_buffer(
        self, layer_id, loc, kv, kv_scale, from_indexer, cp_gathered_full=False
    ):
        if kv_scale is not None:
            raise ValueError("BF16 compressed KV does not use scales")
        write_rows(self.get_compress_buffer(layer_id, from_indexer), loc, kv)
