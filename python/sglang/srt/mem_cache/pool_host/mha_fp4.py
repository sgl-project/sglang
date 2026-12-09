"""Host (L2) pool for token-scaled FP4 MHA KV caches."""

from __future__ import annotations

import hashlib
from typing import Sequence

import torch

from sglang.kernels.ops.kvcache.hicache import (
    TMA_STAGE_BYTES,
    can_use_hicache_jit_kernel,
    can_use_write_back_jit_kernel,
)
from sglang.kernels.ops.kvcache.hicache import (
    transfer_hicache_all_layer_mla as jit_transfer_hicache_all_layer_mla,
)
from sglang.kernels.ops.kvcache.hicache import (
    transfer_hicache_all_layer_mla_staged_lf_pf as jit_transfer_hicache_all_layer_mla_staged_lf_pf,
)
from sglang.kernels.ops.kvcache.hicache import (
    transfer_hicache_one_layer_mla as jit_transfer_hicache_one_layer_mla,
)
from sglang.srt.mem_cache.device_pool_info import KVScaleLayout, MHABufferInfo
from sglang.srt.mem_cache.pool_host._kvcacheio import require_kvcacheio_ops
from sglang.srt.mem_cache.pool_host.common import (
    ALLOC_MEMORY_FUNCS,
    _cuda_host_unregister,
    make_kernel_ptr_table,
)
from sglang.srt.mem_cache.pool_host.mha import (
    MHATokenToKVPoolHost,
    _is_cuda,
    _is_hip,
    _is_xpu,
)

if _is_cuda or _is_hip:
    from sgl_kernel.kvcacheio import (
        transfer_kv_all_layer_direct_lf_pf,
        transfer_kv_all_layer_mla,
        transfer_kv_all_layer_mla_lf_pf,
        transfer_kv_direct,
        transfer_kv_per_layer_direct_pf_lf,
        transfer_kv_per_layer_mla,
        transfer_kv_per_layer_mla_pf_lf,
    )
elif _is_xpu:
    from sglang.srt.mem_cache.pool_host._kvcacheio import (
        transfer_kv_all_layer_direct_lf_pf,
        transfer_kv_all_layer_mla,
        transfer_kv_all_layer_mla_lf_pf,
        transfer_kv_direct,
        transfer_kv_per_layer_direct_pf_lf,
        transfer_kv_per_layer_mla,
        transfer_kv_per_layer_mla_pf_lf,
    )

_SUPPORTED_FP4_LAYOUTS = ("page_first", "page_first_direct", "layer_first")


def _extract_token_scales(
    infos: Sequence[MHABufferInfo],
) -> tuple[list[torch.Tensor], list[torch.Tensor], int, int]:
    """Validate and flatten per-token scale buffers across target and draft infos."""
    k_scales: list[torch.Tensor] = []
    v_scales: list[torch.Tensor] = []
    for info in infos:
        if info.scales is None or info.scales.layout != KVScaleLayout.TOKEN:
            raise ValueError(
                "FP4 KV host pool requires KVScaleLayout.TOKEN scale buffers "
                f"for every layer group, got {info.scales!r}."
            )
        k_scales.extend(info.scales.k)
        v_scales.extend(info.scales.v)
    if not k_scales:
        return k_scales, v_scales, 0, 0
    k_sf_token_bytes = int(k_scales[0][0].numel() * k_scales[0].element_size())
    v_sf_token_bytes = int(v_scales[0][0].numel() * v_scales[0].element_size())
    for layer_idx, (kb, vb) in enumerate(zip(k_scales, v_scales, strict=True)):
        kb_bytes = int(kb[0].numel() * kb.element_size())
        vb_bytes = int(vb[0].numel() * vb.element_size())
        if kb_bytes != k_sf_token_bytes or vb_bytes != v_sf_token_bytes:
            raise ValueError(
                f"FP4 KV host pool scale width mismatch at layer {layer_idx}: "
                f"got ({kb_bytes}, {vb_bytes}) bytes/token, "
                f"expected ({k_sf_token_bytes}, {v_sf_token_bytes})."
            )
    return k_scales, v_scales, k_sf_token_bytes, v_sf_token_bytes


class MHATokenToKVPoolFP4Host(MHATokenToKVPoolHost):
    """L2/L3 host mirror for FP4 MHA KV pools with per-token block scales."""

    _accepts_token_scales = True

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
        head_group_num: int = 1,
        page_unified_layout=None,
        host_token_capacity: int | None = None,
        io_backend: str = "kernel",
    ):
        if _is_xpu:
            # The packed K/V payload moves through the base pool's transfers.
            require_kvcacheio_ops(
                pool=type(self).__name__,
                layout=layout,
                ops=MHATokenToKVPoolHost._kvcacheio_ops,
            )
        if layout not in _SUPPORTED_FP4_LAYOUTS:
            raise NotImplementedError(
                f"{pool_label}: FP4 KV host pool supports layouts {_SUPPORTED_FP4_LAYOUTS}, "
                f"got {layout!r}."
            )
        if page_size != buffer_info.page_size:
            raise ValueError(
                f"{pool_label}: FP4 KV host pool requires host page_size ({page_size}) "
                f"to equal device page_size ({buffer_info.page_size})."
            )
        infos = (buffer_info, *draft_buffer_infos)
        k_scales, v_scales, self.k_sf_token_bytes, self.v_sf_token_bytes = (
            _extract_token_scales(infos)
        )
        self.k_sf_page_bytes = page_size * self.k_sf_token_bytes
        self.v_sf_page_bytes = page_size * self.v_sf_token_bytes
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
            draft_buffer_infos=draft_buffer_infos,
            write_back_staging=write_back_staging,
            pool_label=pool_label,
            head_group_num=head_group_num,
            page_unified_layout=page_unified_layout,
            host_token_capacity=host_token_capacity,
            io_backend=io_backend,
        )
        self._init_scale_buffers(k_scales, v_scales)
        recipes = tuple(
            info.scales.recipe if info.scales is not None else None for info in infos
        )
        recipe = recipes[0]
        if draft_buffer_infos and any(recipes):
            # Hash the ordered recipe tuple to keep storage filenames bounded
            # even with multiple packed drafts and long served model names.
            digest = hashlib.sha256(
                "|".join(item or "unknown" for item in recipes).encode()
            ).hexdigest()[:12]
            recipe = f"{recipes[0] or 'unknown'}_d{digest}"
        if recipe:
            self.storage_format_tag = (
                f"{self.storage_format_tag}_{recipe}"
                if self.storage_format_tag
                else recipe
            )

    def get_size_per_token(self) -> int:
        payload = super().get_size_per_token()
        return (
            payload + (self.k_sf_token_bytes + self.v_sf_token_bytes) * self.layer_num
        )

    def get_mapping_lengths(self) -> list[int]:
        lengths = [self.size * super().get_size_per_token()]
        if self.layer_num > 0:
            if self.k_sf_page_bytes > 0:
                lengths.append(self.page_num * self.layer_num * self.k_sf_page_bytes)
            if self.v_sf_page_bytes > 0:
                lengths.append(self.page_num * self.layer_num * self.v_sf_page_bytes)
        return lengths

    def _reshape_device_scale_pages(
        self, buffers: Sequence[torch.Tensor], page_bytes: int
    ) -> list[torch.Tensor]:
        rows: list[torch.Tensor] = []
        for buf in buffers:
            if not buf.is_contiguous():
                raise ValueError(
                    f"FP4 KV host pool requires contiguous device scale buffers, "
                    f"got shape={tuple(buf.shape)}, strides={buf.stride()}."
                )
            n_pages = int(buf.shape[0]) // self.page_size
            whole_tokens = n_pages * self.page_size
            rows.append(
                buf[:whole_tokens].view(torch.uint8).reshape(n_pages, page_bytes)
            )
        return rows

    def _init_scale_buffers(
        self, k_scales: Sequence[torch.Tensor], v_scales: Sequence[torch.Tensor]
    ) -> None:
        self.k_scale_host_layers: list[torch.Tensor] = []
        self.v_scale_host_layers: list[torch.Tensor] = []
        self.k_scale_device_rows: list[torch.Tensor] = []
        self.v_scale_device_rows: list[torch.Tensor] = []
        self.k_scale_host_ptrs = None
        self.v_scale_host_ptrs = None
        self.k_scale_device_ptrs = None
        self.v_scale_device_ptrs = None
        self.k_scale_staging = None
        self.v_scale_staging = None
        self.can_use_scale_jit = False
        self.scale_can_use_write_back_jit = False
        if self.layer_num == 0 or not k_scales:
            return

        alloc_func = ALLOC_MEMORY_FUNCS[self._transfer_device.type]
        if self.layout == "layer_first":
            k_shape = (self.layer_num, self.page_num, self.k_sf_page_bytes)
            v_shape = (self.layer_num, self.page_num, self.v_sf_page_bytes)
            reg_k = None
            reg_v = None
        else:
            k_shape = (self.page_num, self.layer_num, self.k_sf_page_bytes)
            v_shape = (self.page_num, self.layer_num, self.v_sf_page_bytes)
            reg_k = self.layer_num * self.k_sf_page_bytes
            reg_v = self.layer_num * self.v_sf_page_bytes

        self.k_scale_host = alloc_func(
            k_shape,
            dtype=torch.uint8,
            device=self.device,
            pin_memory=self.pin_memory,
            allocator=self.allocator,
            registration_granularity_bytes=reg_k,
        )
        self.v_scale_host = alloc_func(
            v_shape,
            dtype=torch.uint8,
            device=self.device,
            pin_memory=self.pin_memory,
            allocator=self.allocator,
            registration_granularity_bytes=reg_v,
        )
        if self.layout == "layer_first":
            self.k_scale_host_layers = [
                self.k_scale_host[i] for i in range(self.layer_num)
            ]
            self.v_scale_host_layers = [
                self.v_scale_host[i] for i in range(self.layer_num)
            ]
        else:
            self.k_scale_host_layers = list(self.k_scale_host.transpose(0, 1))
            self.v_scale_host_layers = list(self.v_scale_host.transpose(0, 1))

        self.k_scale_device_rows = self._reshape_device_scale_pages(
            k_scales, self.k_sf_page_bytes
        )
        self.v_scale_device_rows = self._reshape_device_scale_pages(
            v_scales, self.v_sf_page_bytes
        )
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
        self.k_scale_host_ptrs = make_kernel_ptr_table(
            self.k_scale_host_layers,
            self._transfer_device,
            host_memory_registered=self.pin_memory,
        )
        self.v_scale_host_ptrs = make_kernel_ptr_table(
            self.v_scale_host_layers,
            self._transfer_device,
            host_memory_registered=self.pin_memory,
        )
        self.can_use_scale_jit = (
            self.io_backend == "kernel"
            and (_is_cuda or _is_hip)
            and all(
                size <= TMA_STAGE_BYTES
                and can_use_hicache_jit_kernel(element_size=size)
                for size in (self.k_sf_page_bytes, self.v_sf_page_bytes)
            )
        )
        if (
            self.io_backend == "kernel"
            and self.layout == "page_first"
            and self.can_use_write_back_jit
            and all(
                can_use_write_back_jit_kernel(element_size=size)
                for size in (self.k_sf_page_bytes, self.v_sf_page_bytes)
            )
        ):
            self.scale_can_use_write_back_jit = True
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

    if _is_xpu:
        _kvcacheio_ops = {
            "kernel": {
                "layer_first": (
                    "transfer_kv_per_layer_mla",
                    "transfer_kv_all_layer_mla",
                ),
                "page_first": (
                    "transfer_kv_per_layer_mla_pf_lf",
                    "transfer_kv_all_layer_mla_lf_pf",
                ),
            },
            "direct": {
                "layer_first": ("transfer_kv_direct",),
                "page_first_direct": (
                    "transfer_kv_per_layer_direct_pf_lf",
                    "transfer_kv_all_layer_direct_lf_pf",
                ),
            },
        }

    def _scale_page_ids(
        self, host_indices: torch.Tensor, device_indices: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            host_indices.numel() != device_indices.numel()
            or host_indices.numel() % self.page_size != 0
        ):
            raise ValueError(
                f"FP4 KV host pool expects matching page-aligned indices for "
                f"page_size={self.page_size}, got host={host_indices.numel()}, "
                f"device={device_indices.numel()}."
            )
        return self._page_ids(host_indices), self._page_ids(device_indices)

    def _device_scale_page_ids(
        self, host_pages: torch.Tensor, device_pages: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not host_pages.is_cuda:
            host_pages = host_pages.to(self._transfer_device, non_blocking=True)
        if not device_pages.is_cuda:
            device_pages = device_pages.to(self._transfer_device, non_blocking=True)
        return host_pages, device_pages

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        super().backup_from_device_all_layer(
            device_pool, host_indices, device_indices, io_backend
        )
        if (
            self.layer_num == 0
            or self.k_scale_host is None
            or host_indices.numel() == 0
        ):
            return
        host_pages, device_pages = self._scale_page_ids(host_indices, device_indices)
        if io_backend == "kernel":
            if self.layout == "page_first":
                if self.scale_can_use_write_back_jit:
                    host_pages_cpu = (
                        host_pages.cpu() if host_pages.is_cuda else host_pages
                    )
                    for ptr_src, staging, dst in (
                        (
                            self.k_scale_device_ptrs,
                            self.k_scale_staging,
                            self.k_scale_host,
                        ),
                        (
                            self.v_scale_device_ptrs,
                            self.v_scale_staging,
                            self.v_scale_host,
                        ),
                    ):
                        jit_transfer_hicache_all_layer_mla_staged_lf_pf(
                            ptr_src=ptr_src,
                            src_indices=device_pages,
                            dst_indices=host_pages_cpu,
                            staging=staging,
                            dst=dst,
                            page_size=1,
                        )
                else:
                    host_pages_dev, device_pages_dev = self._device_scale_page_ids(
                        host_pages, device_pages
                    )
                    for src_layers, dst_host, sf_bytes in (
                        (
                            self.k_scale_device_ptrs,
                            self.k_scale_host,
                            self.k_sf_page_bytes,
                        ),
                        (
                            self.v_scale_device_ptrs,
                            self.v_scale_host,
                            self.v_sf_page_bytes,
                        ),
                    ):
                        transfer_kv_all_layer_mla_lf_pf(
                            src_layers=src_layers,
                            dst=dst_host,
                            src_indices=device_pages_dev,
                            dst_indices=host_pages_dev,
                            item_size=sf_bytes,
                            dst_layout_dim=self.layer_num * sf_bytes,
                            num_layers=self.layer_num,
                        )
            elif self.layout == "layer_first":
                host_pages_dev, device_pages_dev = self._device_scale_page_ids(
                    host_pages, device_pages
                )
                if self.can_use_scale_jit:
                    for src_ptrs, dst_ptrs, sf_bytes in (
                        (
                            self.k_scale_device_ptrs,
                            self.k_scale_host_ptrs,
                            self.k_sf_page_bytes,
                        ),
                        (
                            self.v_scale_device_ptrs,
                            self.v_scale_host_ptrs,
                            self.v_sf_page_bytes,
                        ),
                    ):
                        jit_transfer_hicache_all_layer_mla(
                            ptr_dst=dst_ptrs,
                            indices_dst=host_pages_dev,
                            ptr_src=src_ptrs,
                            indices_src=device_pages_dev,
                            cache_src_stride_bytes=sf_bytes,
                            cache_dst_stride_bytes=sf_bytes,
                            element_size=sf_bytes,
                        )
                else:
                    for src_ptrs, dst_ptrs, sf_bytes in (
                        (
                            self.k_scale_device_ptrs,
                            self.k_scale_host_ptrs,
                            self.k_sf_page_bytes,
                        ),
                        (
                            self.v_scale_device_ptrs,
                            self.v_scale_host_ptrs,
                            self.v_sf_page_bytes,
                        ),
                    ):
                        transfer_kv_all_layer_mla(
                            src_layers=src_ptrs,
                            dst_layers=dst_ptrs,
                            src_indices=device_pages_dev,
                            dst_indices=host_pages_dev,
                            item_size=sf_bytes,
                            num_layers=self.layer_num,
                        )
            else:
                raise ValueError(f"Unsupported layout for FP4 kernel IO: {self.layout}")
        elif io_backend == "direct":
            if self.layout == "layer_first":
                for src_layers, dst_layers in (
                    (self.k_scale_device_rows, self.k_scale_host_layers),
                    (self.v_scale_device_rows, self.v_scale_host_layers),
                ):
                    transfer_kv_direct(
                        src_layers=src_layers,
                        dst_layers=dst_layers,
                        src_indices=device_pages,
                        dst_indices=host_pages,
                        page_size=1,
                    )
            elif self.layout == "page_first_direct":
                for src_rows, dst_host in (
                    (self.k_scale_device_rows, self.k_scale_host),
                    (self.v_scale_device_rows, self.v_scale_host),
                ):
                    transfer_kv_all_layer_direct_lf_pf(
                        src_ptrs=src_rows,
                        dst_ptrs=[dst_host.unsqueeze(-2)],
                        src_indices=device_pages,
                        dst_indices=host_pages,
                        page_size=1,
                    )
            else:
                raise ValueError(f"Unsupported layout for FP4 direct IO: {self.layout}")
        else:
            raise ValueError(f"Unsupported IO backend: {io_backend}")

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
        if not is_draft and not 0 <= layer_id < self.target_layer_num:
            return
        if (
            self.k_scale_host is None
            or not 0 <= layer_id < len(self.k_scale_device_rows)
            or host_indices.numel() == 0
        ):
            return
        host_layer_id = layer_id
        host_pages, device_pages = self._scale_page_ids(host_indices, device_indices)
        specs = (
            (
                self.k_scale_device_rows[layer_id],
                self.k_scale_host,
                self.k_scale_host_layers[host_layer_id],
                self.k_sf_page_bytes,
            ),
            (
                self.v_scale_device_rows[layer_id],
                self.v_scale_host,
                self.v_scale_host_layers[host_layer_id],
                self.v_sf_page_bytes,
            ),
        )
        if io_backend == "kernel":
            host_pages_dev, device_pages_dev = self._device_scale_page_ids(
                host_pages, device_pages
            )
            for dst_rows, src_host, src_layer, sf_bytes in specs:
                if self.can_use_scale_jit:
                    jit_transfer_hicache_one_layer_mla(
                        cache_dst=dst_rows,
                        indices_dst=device_pages_dev,
                        cache_src=src_layer,
                        indices_src=host_pages_dev,
                        element_dim=sf_bytes,
                    )
                elif self.layout == "page_first":
                    transfer_kv_per_layer_mla_pf_lf(
                        src=src_host,
                        dst=dst_rows,
                        src_indices=host_pages_dev,
                        dst_indices=device_pages_dev,
                        layer_id=host_layer_id,
                        item_size=sf_bytes,
                        src_layout_dim=self.layer_num * sf_bytes,
                    )
                elif self.layout == "layer_first":
                    transfer_kv_per_layer_mla(
                        src=src_layer,
                        dst=dst_rows,
                        src_indices=host_pages_dev,
                        dst_indices=device_pages_dev,
                        item_size=sf_bytes,
                    )
                else:
                    raise ValueError(
                        f"Unsupported layout for FP4 kernel IO: {self.layout}"
                    )
        elif io_backend == "direct":
            for dst_rows, src_host, src_layer, _ in specs:
                if self.layout == "page_first_direct":
                    transfer_kv_per_layer_direct_pf_lf(
                        src_ptrs=[src_host.unsqueeze(-2)],
                        dst_ptrs=[dst_rows],
                        src_indices=host_pages,
                        dst_indices=device_pages,
                        layer_id=host_layer_id,
                        page_size=1,
                    )
                elif self.layout == "layer_first":
                    transfer_kv_direct(
                        src_layers=[src_layer],
                        dst_layers=[dst_rows],
                        src_indices=host_pages,
                        dst_indices=device_pages,
                        page_size=1,
                    )
                else:
                    raise ValueError(
                        f"Unsupported layout for FP4 direct IO: {self.layout}"
                    )
        else:
            raise ValueError(f"Unsupported IO backend: {io_backend}")

    def destroy(self):
        for buf in (self.k_scale_host, self.v_scale_host):
            if buf is not None and self.pin_memory and (_is_cuda or _is_hip):
                _cuda_host_unregister(buf)
        self.k_scale_host = None
        self.v_scale_host = None
        self.k_scale_host_layers = []
        self.v_scale_host_layers = []
        self.k_scale_host_ptrs = None
        self.v_scale_host_ptrs = None
        self.k_scale_device_ptrs = None
        self.v_scale_device_ptrs = None
        self.k_scale_staging = None
        self.v_scale_staging = None
        super().destroy()

    def is_stride_page_aligned(self, page_size_bytes: int = 4096) -> bool:
        if not super().is_stride_page_aligned(page_size_bytes):
            return False
        if self.k_scale_host is None or self.v_scale_host is None:
            return True
        k_stride = self.layer_num * self.k_sf_page_bytes
        v_stride = self.layer_num * self.v_sf_page_bytes
        return (
            self.k_scale_host.data_ptr() % page_size_bytes == 0
            and self.v_scale_host.data_ptr() % page_size_bytes == 0
            and k_stride % page_size_bytes == 0
            and v_stride % page_size_bytes == 0
        )

    def _storage_pages_unsupported(self) -> NotImplementedError:
        return NotImplementedError(
            "FP4 KV host pool does not expose flat storage (L3) pages: a page's "
            "block scales live outside kv_buffer, so it is stored as a "
            "multi-buffer object (get_page_buffer_meta)."
        )

    def get_data_page(self, index, flat: bool = True) -> torch.Tensor:
        raise self._storage_pages_unsupported()

    def get_dummy_flat_data_page(self) -> torch.Tensor:
        raise self._storage_pages_unsupported()

    def set_from_flat_data_page(self, index: int, data_page: torch.Tensor) -> None:
        raise self._storage_pages_unsupported()

    def get_hybrid_pool_buffer(self):
        if self.k_scale_host is None:
            return [self.kv_buffer]
        return [self.kv_buffer, self.k_scale_host, self.v_scale_host]

    def get_page_buffer_meta(self, indices):
        """Return multi-buffer storage descriptors bundling each page's payload + scales."""
        payload_ptrs, payload_sizes = super().get_page_buffer_meta(indices)
        if self.k_scale_host is None:
            return payload_ptrs, payload_sizes
        pages = self._page_ids(indices).tolist()
        k_scale_ptr = self.k_scale_host.data_ptr()
        v_scale_ptr = self.v_scale_host.data_ptr()
        ptrs, sizes = [], []
        if self.layout == "layer_first":
            assert len(payload_ptrs) == 2 * self.layer_num * len(pages)
            for i, page in enumerate(pages):
                for layer_id in range(self.layer_num):
                    idx = i * self.layer_num + layer_id
                    layer_page_offset_k = (
                        layer_id * self.page_num + page
                    ) * self.k_sf_page_bytes
                    layer_page_offset_v = (
                        layer_id * self.page_num + page
                    ) * self.v_sf_page_bytes
                    ptrs.append(
                        [payload_ptrs[2 * idx], k_scale_ptr + layer_page_offset_k]
                    )
                    ptrs.append(
                        [payload_ptrs[2 * idx + 1], v_scale_ptr + layer_page_offset_v]
                    )
                    sizes.append([payload_sizes[2 * idx], self.k_sf_page_bytes])
                    sizes.append([payload_sizes[2 * idx + 1], self.v_sf_page_bytes])
        else:
            assert len(payload_ptrs) == 2 * len(pages)
            k_scale_bytes = self.layer_num * self.k_sf_page_bytes
            v_scale_bytes = self.layer_num * self.v_sf_page_bytes
            for i, page in enumerate(pages):
                ptrs.append([payload_ptrs[2 * i], k_scale_ptr + page * k_scale_bytes])
                ptrs.append(
                    [payload_ptrs[2 * i + 1], v_scale_ptr + page * v_scale_bytes]
                )
                sizes.append([payload_sizes[2 * i], k_scale_bytes])
                sizes.append([payload_sizes[2 * i + 1], v_scale_bytes])
        return ptrs, sizes

    def get_split_heads_page_buffer_meta(
        self, indices: torch.Tensor, split_factor: int
    ):
        raise self._storage_pages_unsupported()
