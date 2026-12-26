from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE

if TYPE_CHECKING:
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool


def hy4_flash_indexpool_ring_spec(
    kvc: KVCacheConfigurator,
) -> tuple[tuple[int, ...], bool]:
    if kvc.is_draft_worker:
        return (), False
    text_config = getattr(kvc.model_config, "hf_text_config", None)
    if not getattr(text_config, "use_compressed_indexer", False):
        return (), False
    from sglang.srt.configs.hy_v4_flash import SPARSE_ATTENTION

    layer_types = getattr(text_config, "layer_types", None) or ()
    layer_ids = tuple(
        layer_id
        for layer_id in range(kvc.layer_info.start_layer, kvc.layer_info.end_layer)
        if layer_id < len(layer_types) and layer_types[layer_id] == SPARSE_ATTENTION
    )
    has_mrope = bool(
        kvc.model_config.is_multimodal
        and getattr(text_config, "mrope_section", None) is not None
    )
    return layer_ids, has_mrope


def indexpool_ring_rows(req_to_token_rows: int) -> int:
    # Match the model fallback: one spare row, then the masked-scatter sink.
    return req_to_token_rows + 2


def indexpool_bytes_per_row(
    num_layers: int, index_head_dim: int, has_mrope: bool
) -> int:
    from sglang.srt.configs.hy_v4_flash import INDEXPOOL_RING_SIZE

    return INDEXPOOL_RING_SIZE * (
        num_layers * index_head_dim * torch.bfloat16.itemsize
        + (3 * torch.int32.itemsize if has_mrope else 0)
    )


class IndexPoolRing:
    """Open IndexPool tails follow request rows across retraction and PD transfer."""

    def __init__(
        self,
        pool: DSATokenToKVPool,
        *,
        layer_ids: tuple[int, ...],
        has_mrope: bool,
        req_to_token_rows: int | None,
    ):
        if req_to_token_rows is None:
            raise ValueError(
                "DSATokenToKVPool with IndexPool ring requires max_running_requests"
            )
        from sglang.srt.configs.hy_v4_flash import INDEXPOOL_RING_SIZE

        rows = indexpool_ring_rows(req_to_token_rows)
        with pool.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            with (
                torch.cuda.use_mem_pool(pool.custom_mem_pool)
                if pool.custom_mem_pool
                else nullcontext()
            ):
                # PD wire order is ascending global layer ID, then optional XYZ.
                self.raw_keys = {
                    int(layer_id): torch.zeros(
                        (rows, INDEXPOOL_RING_SIZE, pool.index_head_dim),
                        dtype=torch.bfloat16,
                        device=pool.device,
                    )
                    for layer_id in sorted(layer_ids)
                }
                self.mrope_xyz = (
                    torch.zeros(
                        (rows, INDEXPOOL_RING_SIZE, 3),
                        dtype=torch.int32,
                        device=pool.device,
                    )
                    if has_mrope
                    else None
                )

    @property
    def nbytes(self) -> int:
        size = sum(buf.nbytes for buf in self.raw_keys.values())
        if self.mrope_xyz is not None:
            size += self.mrope_xyz.nbytes
        return size

    def request_row_buf_infos(self) -> tuple[list[int], list[int], list[int]]:
        buffers = list(self.raw_keys.values())
        if self.mrope_xyz is not None:
            buffers.append(self.mrope_xyz)
        return (
            [buf.data_ptr() for buf in buffers],
            [buf.nbytes for buf in buffers],
            [buf[0].nbytes for buf in buffers],
        )

    def cpu_copy(self, req_pool_index: int) -> dict:
        raw = {
            layer_id: buf[req_pool_index].to("cpu", non_blocking=True, copy=True)
            for layer_id, buf in self.raw_keys.items()
        }
        saved = {"indexpool_raw_keys": raw}
        if self.mrope_xyz is not None:
            saved["indexpool_mrope_xyz"] = self.mrope_xyz[req_pool_index].to(
                "cpu", non_blocking=True, copy=True
            )
        return saved

    def load_cpu_copy(self, saved: dict, req_pool_index: int) -> None:
        raw = saved.get("indexpool_raw_keys")
        if raw is None:
            return
        for layer_id, key in raw.items():
            buf = self.raw_keys.get(layer_id)
            if buf is not None:
                buf[req_pool_index] = key.to(buf.device, non_blocking=True)
        xyz = saved.get("indexpool_mrope_xyz")
        if self.mrope_xyz is not None and xyz is not None:
            self.mrope_xyz[req_pool_index] = xyz.to(
                self.mrope_xyz.device, non_blocking=True
            )
