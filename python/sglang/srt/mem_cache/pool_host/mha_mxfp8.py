"""Host (L2) pool for the MXFP8 block-scaled MHA KV cache.

The fp8 payload rides the regular MHA host pool; this subclass adds the
per-page UE8M0 scale blocks, which the device pool keeps in the FA4
interleaved layout (num_pages, head, 32, page_size // 32, sf_dim). A page's
scales are one contiguous block, so they move as whole-page rows of
`n_heads * page_size * sf_dim` bytes with the same staged JIT kernels the
payload uses, just at page granularity (page_size=1 in kernel terms).
"""

from __future__ import annotations

from typing import Sequence

import torch

from sglang.kernels.ops.kvcache.hicache import (
    can_use_write_back_jit_kernel,
)
from sglang.kernels.ops.kvcache.hicache import (
    transfer_hicache_all_layer_mla_staged_lf_pf as jit_transfer_hicache_all_layer_mla_staged_lf_pf,
)
from sglang.kernels.ops.kvcache.hicache import (
    transfer_hicache_one_layer_mla as jit_transfer_hicache_one_layer_mla,
)
from sglang.srt.mem_cache.device_pool_info import KVScaleLayout, MHABufferInfo
from sglang.srt.mem_cache.pool_host.common import (
    ALLOC_MEMORY_FUNCS,
    _cuda_host_unregister,
)
from sglang.srt.mem_cache.pool_host.mha import (
    MHATokenToKVPoolHost,
    _is_cuda,
    _is_hip,
    mha_bytes_per_token,
)


class MHATokenToKVPoolMXFP8Host(MHATokenToKVPoolHost):
    def __init__(
        self,
        buffer_info: MHABufferInfo,
        host_to_device_ratio: float,
        host_size: int,
        page_size: int,
        layout: str,
        pin_memory: bool = True,
        device: str = "cpu",
        allocator_type: str = "default",
        *,
        device_capacity_tokens: int,
        start_layer: int,
        end_layer: int,
        draft_buffer_infos: Sequence[MHABufferInfo] = (),
        write_back_staging: tuple[torch.Tensor, torch.Tensor] | None = None,
        pool_label: str = "kv",
        host_token_capacity: int | None = None,
        io_backend: str = "kernel",
    ):
        if layout != "page_first":
            raise NotImplementedError(
                f"MXFP8 KV host pool supports only the page_first layout, got {layout!r}."
            )
        if draft_buffer_infos:
            raise NotImplementedError(
                "MXFP8 KV host pool does not pack MTP draft KV layers."
            )
        interleaved = (
            buffer_info.scales is not None
            and buffer_info.scales.layout == KVScaleLayout.MXFP8_INTERLEAVED
        )
        if not interleaved:
            raise NotImplementedError(
                "MXFP8 KV host pool requires the interleaved (page_size=128) scale layout."
            )
        k_scales = buffer_info.scales.k
        v_scales = buffer_info.scales.v
        # HostKVCache calls get_size_per_token during base initialization.
        self.k_sf_page_bytes = k_scales[0][0].numel()
        self.v_sf_page_bytes = v_scales[0][0].numel()
        self.k_scale_host: torch.Tensor | None = None
        self.v_scale_host: torch.Tensor | None = None
        super().__init__(
            buffer_info,
            host_to_device_ratio,
            host_size,
            page_size,
            layout,
            pin_memory,
            device,
            allocator_type,
            device_capacity_tokens=device_capacity_tokens,
            start_layer=start_layer,
            end_layer=end_layer,
            write_back_staging=write_back_staging,
            pool_label=pool_label,
            host_token_capacity=host_token_capacity,
            io_backend=io_backend,
        )
        if self.page_size != buffer_info.page_size:
            raise ValueError(
                "MXFP8 KV host pool moves scales per page, so the host page size "
                f"({self.page_size}) must equal the device page size "
                f"({buffer_info.page_size})."
            )
        if not self.can_use_write_back_jit or not all(
            can_use_write_back_jit_kernel(element_size=size)
            for size in (self.k_sf_page_bytes, self.v_sf_page_bytes)
        ):
            raise NotImplementedError(
                "MXFP8 KV host pool needs the staged JIT write-back kernel "
                "(io_backend='kernel', page_first layout, CUDA or HIP)."
            )
        self._init_scale_buffers(k_scales, v_scales)

    def get_size_per_token(self):
        payload = super().get_size_per_token()
        scales = (self.k_sf_page_bytes + self.v_sf_page_bytes) // self.page_size
        return payload + scales * self.layer_num

    @staticmethod
    def _mxfp8_mapping_lengths(
        *,
        payload_bytes: int,
        page_num: int,
        layer_num: int,
        k_sf_page_bytes: int,
        v_sf_page_bytes: int,
    ) -> list[int]:
        return [
            payload_bytes,
            page_num * layer_num * k_sf_page_bytes,
            page_num * layer_num * v_sf_page_bytes,
        ]

    def get_mapping_lengths(self) -> list[int]:
        return self._mxfp8_mapping_lengths(
            payload_bytes=self.size * super().get_size_per_token(),
            page_num=self.page_num,
            layer_num=self.layer_num,
            k_sf_page_bytes=self.k_sf_page_bytes,
            v_sf_page_bytes=self.v_sf_page_bytes,
        )

    @classmethod
    def mapping_lengths_for_buffer_info(
        cls,
        buffer_info: MHABufferInfo,
        *,
        page_num: int,
        page_size: int,
        draft_layer_num: int = 0,
    ) -> list[int]:
        layer_num = len(buffer_info.buffers.k) + draft_layer_num
        if (
            layer_num <= 0
            or buffer_info.scales is None
            or not buffer_info.scales.k
            or not buffer_info.scales.v
        ):
            return []
        return cls._mxfp8_mapping_lengths(
            payload_bytes=page_num
            * page_size
            * mha_bytes_per_token(buffer_info, layer_num),
            page_num=page_num,
            layer_num=layer_num,
            k_sf_page_bytes=buffer_info.scales.k[0][0].numel(),
            v_sf_page_bytes=buffer_info.scales.v[0][0].numel(),
        )

    def _init_scale_buffers(self, k_scales, v_scales):
        alloc_func = ALLOC_MEMORY_FUNCS[self._transfer_device.type]
        # Host: page-first like the payload, one contiguous scale block per
        # (page, layer) so a page's layers are a single memcpy span.
        self.k_scale_host = alloc_func(
            (self.page_num, self.layer_num, self.k_sf_page_bytes),
            dtype=torch.uint8,
            device=self.device,
            pin_memory=self.pin_memory,
            allocator=self.allocator,
        )
        self.v_scale_host = alloc_func(
            (self.page_num, self.layer_num, self.v_sf_page_bytes),
            dtype=torch.uint8,
            device=self.device,
            pin_memory=self.pin_memory,
            allocator=self.allocator,
        )
        # [page, layer, bytes] -> per-layer strided [page, bytes] views for H2D.
        self.k_scale_host_layers = list(self.k_scale_host.transpose(0, 1))
        self.v_scale_host_layers = list(self.v_scale_host.transpose(0, 1))

        # Device: each layer's interleaved scale tensor as [page, bytes] rows.
        self.k_scale_device_rows = [
            buf.view(torch.uint8).reshape(buf.shape[0], -1) for buf in k_scales
        ]
        self.v_scale_device_rows = [
            buf.view(torch.uint8).reshape(buf.shape[0], -1) for buf in v_scales
        ]
        self.k_scale_device_ptrs = torch.tensor(
            [rows.data_ptr() for rows in self.k_scale_device_rows],
            dtype=torch.uint64,
            device=self._transfer_device,
        )
        self.v_scale_device_ptrs = torch.tensor(
            [rows.data_ptr() for rows in self.v_scale_device_rows],
            dtype=torch.uint64,
            device=self._transfer_device,
        )
        self.k_scale_staging = torch.empty(
            (self.staging_page_capacity, self.layer_num, self.k_sf_page_bytes),
            dtype=torch.uint8,
            device=self._transfer_device,
        )
        self.v_scale_staging = torch.empty(
            (self.staging_page_capacity, self.layer_num, self.v_sf_page_bytes),
            dtype=torch.uint8,
            device=self._transfer_device,
        )

    def _page_ids(self, indices: torch.Tensor) -> torch.Tensor:
        """Page-aligned token indices -> one page id per page, same device."""
        return indices[:: self.page_size] // self.page_size

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        super().backup_from_device_all_layer(
            device_pool, host_indices, device_indices, io_backend
        )
        if io_backend != "kernel":
            raise NotImplementedError(
                f"MXFP8 KV host pool supports only io_backend='kernel', got {io_backend!r}."
            )
        device_pages = self._page_ids(device_indices)
        host_pages = self._page_ids(host_indices)
        if host_pages.is_cuda:
            host_pages = host_pages.cpu()
        for ptr_src, staging, dst in (
            (self.k_scale_device_ptrs, self.k_scale_staging, self.k_scale_host),
            (self.v_scale_device_ptrs, self.v_scale_staging, self.v_scale_host),
        ):
            jit_transfer_hicache_all_layer_mla_staged_lf_pf(
                ptr_src=ptr_src,
                src_indices=device_pages,
                dst_indices=host_pages,
                staging=staging,
                dst=dst,
                page_size=1,
            )

    def load_to_device_per_layer(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft: bool = False,
    ):
        super().load_to_device_per_layer(
            device_pool,
            host_indices,
            device_indices,
            layer_id,
            io_backend,
            is_draft=is_draft,
        )
        if is_draft:
            raise NotImplementedError("MXFP8 KV host pool has no draft layers.")
        if io_backend != "kernel":
            raise NotImplementedError(
                f"MXFP8 KV host pool supports only io_backend='kernel', got {io_backend!r}."
            )
        if not 0 <= layer_id < self.target_layer_num:
            return
        host_layer_id = layer_id
        device_pages = self._page_ids(device_indices)
        host_pages = self._page_ids(host_indices)
        for dst_rows, src_rows, sf_page_bytes in (
            (
                self.k_scale_device_rows[layer_id],
                self.k_scale_host_layers[host_layer_id],
                self.k_sf_page_bytes,
            ),
            (
                self.v_scale_device_rows[layer_id],
                self.v_scale_host_layers[host_layer_id],
                self.v_sf_page_bytes,
            ),
        ):
            jit_transfer_hicache_one_layer_mla(
                cache_dst=dst_rows,
                indices_dst=device_pages,
                cache_src=src_rows,
                indices_src=host_pages,
                element_dim=sf_page_bytes,
            )

    def destroy(self):
        for buf in (self.k_scale_host, self.v_scale_host):
            if buf is not None and self.pin_memory and (_is_cuda or _is_hip):
                _cuda_host_unregister(buf)
        self.k_scale_host = None
        self.v_scale_host = None
        super().destroy()

    def _storage_pages_unsupported(self) -> NotImplementedError:
        return NotImplementedError(
            "MXFP8 KV host pool does not expose flat storage (L3) pages: a "
            "page's UE8M0 scales live outside kv_buffer, so it is stored as a "
            "multi-buffer object (get_page_buffer_meta)."
        )

    def get_data_page(self, index, flat: bool = True) -> torch.Tensor:
        raise self._storage_pages_unsupported()

    def get_dummy_flat_data_page(self) -> torch.Tensor:
        raise self._storage_pages_unsupported()

    def set_from_flat_data_page(self, index: int, data_page: torch.Tensor) -> None:
        raise self._storage_pages_unsupported()

    def get_hybrid_pool_buffer(self):
        return [self.kv_buffer, self.k_scale_host, self.v_scale_host]

    def get_page_buffer_meta(self, indices):
        """A page's K and V storage objects, each its payload followed by the
        page's scales over all layers: one multi-buffer object under the
        payload's key."""
        payload_ptrs, payload_sizes = super().get_page_buffer_meta(indices)
        pages = self._page_ids(indices).tolist()
        assert len(payload_ptrs) == 2 * len(pages)
        k_scale_bytes = self.layer_num * self.k_sf_page_bytes
        v_scale_bytes = self.layer_num * self.v_sf_page_bytes
        k_scale_ptr = self.k_scale_host.data_ptr()
        v_scale_ptr = self.v_scale_host.data_ptr()
        ptrs, sizes = [], []
        for i, page in enumerate(pages):
            ptrs.append([payload_ptrs[2 * i], k_scale_ptr + page * k_scale_bytes])
            ptrs.append([payload_ptrs[2 * i + 1], v_scale_ptr + page * v_scale_bytes])
            sizes.append([payload_sizes[2 * i], k_scale_bytes])
            sizes.append([payload_sizes[2 * i + 1], v_scale_bytes])
        return ptrs, sizes

    def get_split_heads_page_buffer_meta(
        self, indices: torch.Tensor, split_factor: int
    ):
        raise self._storage_pages_unsupported()


class NPUModelSlimMXFP8KDynamicVPerChannelHost(MHATokenToKVPoolHost):
    """L2 host pool for ModelSlim QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL.

    Pages carry K/V and dynamic K scales. Static V scales come from the weights.
    """

    def get_size_per_token(self):
        k_scale_bytes = self.layer_num * self.head_num * (self.head_dim // 32)
        return super().get_size_per_token() + k_scale_bytes

    @staticmethod
    def _modelslim_mapping_lengths(
        *,
        host_tokens: int,
        payload_bytes: int,
        layer_num: int,
        head_num: int,
        head_dim: int,
    ) -> list[int]:
        return [
            payload_bytes,
            host_tokens * layer_num * head_num * (head_dim // 32),
        ]

    def get_mapping_lengths(self) -> list[int]:
        return self._modelslim_mapping_lengths(
            host_tokens=self.size,
            payload_bytes=self.size * super().get_size_per_token(),
            layer_num=self.layer_num,
            head_num=self.head_num,
            head_dim=self.head_dim,
        )

    @classmethod
    def mapping_lengths_for_buffer_info(
        cls,
        buffer_info: MHABufferInfo,
        *,
        page_num: int,
        page_size: int,
        draft_layer_num: int = 0,
    ) -> list[int]:
        layer_num = len(buffer_info.buffers.k) + draft_layer_num
        if layer_num <= 0:
            return []
        host_tokens = page_num * page_size
        return cls._modelslim_mapping_lengths(
            host_tokens=host_tokens,
            payload_bytes=host_tokens * mha_bytes_per_token(buffer_info, layer_num),
            layer_num=layer_num,
            head_num=buffer_info.head_num,
            head_dim=buffer_info.head_dim,
        )

    def init_kv_buffer(self):
        if self.layout != "page_first_direct":
            raise NotImplementedError(
                "ModelSlim MXFP8 HiCache requires page_first_direct."
            )
        kv_buffer = super().init_kv_buffer()
        self.k_scale_host = ALLOC_MEMORY_FUNCS[self._transfer_device.type](
            (*kv_buffer.shape[1:-1], self.head_dim // 32),
            dtype=torch.uint8,
            device=self.device,
            pin_memory=self.pin_memory,
            allocator=self.allocator,
        )
        # The exchange op reads V's head dimension even for K-only transfers.
        self._empty_host_v = self.k_scale_host.new_empty((0,) * 5)
        self._empty_device_v = torch.empty_like(
            self._empty_host_v, device=self._transfer_device
        )
        return kv_buffer

    def _npu_transfer_buffers(self):
        yield from super()._npu_transfer_buffers()
        layer_start = 0
        for info in self._buffer_infos:
            k_scale = info.scales.k.flatten(-2)
            layer_end = layer_start + k_scale.shape[0]
            yield (
                k_scale,
                self._empty_device_v,
                self.k_scale_host[:, layer_start:layer_end],
                self._empty_host_v,
            )
            layer_start = layer_end

    def destroy(self):
        self.k_scale_host = None
        super().destroy()
