from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from functools import partial
from typing import Optional

import msgspec
import torch

from sglang.kernels.ops.kvcache.hicache import (
    can_use_write_back_jit_kernel,
)
from sglang.kernels.ops.kvcache.hicache import (
    transfer_hicache_all_layer_mla_staged_lf_pf as jit_transfer_hicache_all_layer_mla_staged_lf_pf,
)
from sglang.kernels.ops.kvcache.hicache import (
    transfer_page_rows,
    warmup_page_row_transfer,
)
from sglang.kernels.ops.kvcache.hisparse import transfer_cache_dsv4_mla
from sglang.srt.mem_cache.pool_host._kvcacheio import (
    MLA_PAGE_UNIFIED_KVCACHEIO_OPS,
    require_kvcacheio_ops,
    unavailable_stub,
)
from sglang.srt.platforms import current_platform
from sglang.srt.utils import is_cuda, is_hip, is_npu, is_xpu

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_npu = is_npu()
_is_xpu = is_xpu()
_dsv4_mla_unavailable_reason: Optional[str] = None
if _is_xpu:
    try:
        from sgl_kernel import transfer_cache_dsv4_mla
    except ImportError as e:
        # Only DSV4 needs this op; a wheel without it must not break scheduler import.
        _dsv4_mla_unavailable_reason = (
            f"sgl_kernel.transfer_cache_dsv4_mla failed to import ({e}); XPU "
            "takes it from the out-of-tree sgl-kernel-xpu wheel"
        )
        transfer_cache_dsv4_mla = unavailable_stub(
            "transfer_cache_dsv4_mla", _dsv4_mla_unavailable_reason
        )
else:
    from sglang.kernels.ops.kvcache.hisparse import transfer_cache_dsv4_mla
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

if _is_npu:
    from sgl_kernel_npu.operators.mem_cache import (
        transfer_kv_all_layer_kv_split,
        transfer_kv_all_layer_kv_split_lf_pf,
        transfer_kv_per_layer_kv_split,
        transfer_kv_per_layer_kv_split_pf_lf,
    )

logger = logging.getLogger(__name__)


from sglang.srt.mem_cache.deepseek_v4_buffer_info import DSV4StateBufferInfo
from sglang.srt.mem_cache.pool_host import HostKVCache
from sglang.srt.mem_cache.pool_host.base import (
    _WRITE_BACK_STAGING_PAGE_CHUNK,
    HostToDeviceLayerLoader,
    host_memory_preflight,
    synchronized,
)
from sglang.srt.mem_cache.pool_host.common import (
    ALLOC_MEMORY_FUNCS,
    get_allocator_from_storage,
    make_kernel_ptr_table,
)
from sglang.srt.mem_cache.pool_host.hisparse import HiSparseHostPoolMixin

# Below this many bytes per layer a page-row copy takes less GPU time than the CPU
# spends submitting a launch per layer (~100 us on a Grace host), so all layers go in one.
_PAGE_ROW_WHOLE_LOAD_MAX_LAYER_BYTES = 4 << 20


class _PageRowLoader(msgspec.Struct, frozen=True):
    """Loads page rows of a host pool's layers with ``transfer_page_rows``.

    It spreads each page row over a CTA, where the MLA per-layer kernel gives a
    whole page row to one warp and is latency-bound on these multi-KB rows.
    """

    host_table: torch.Tensor  # CUDA uint64 [layers], host row-0 addresses
    device_table: torch.Tensor  # CUDA uint64 [layers], device row-0 addresses
    host_stride: int
    row_bytes: int
    # One-layer views of both tables, sliced once: a slice per launch costs CPU.
    layer_tables: list[tuple[torch.Tensor, torch.Tensor]]

    def loads_whole(self, num_pages: int) -> bool:
        return num_pages * self.row_bytes <= _PAGE_ROW_WHOLE_LOAD_MAX_LAYER_BYTES

    def load_layer(self, layer_id: int, host_rows, device_rows) -> None:
        self._load(*self.layer_tables[layer_id], host_rows, device_rows)

    def load_layers(self, layers: range, host_rows, device_rows) -> None:
        self._load(
            self.host_table[layers.start : layers.stop],
            self.device_table[layers.start : layers.stop],
            host_rows,
            device_rows,
        )

    def _load(self, host_table, device_table, host_rows, device_rows) -> None:
        transfer_page_rows(
            host_table,
            device_table,
            host_rows,
            device_rows,
            host_stride=self.host_stride,
            device_stride=self.row_bytes,
            row_bytes=self.row_bytes,
            load=True,
        )


def _page_row_loader(
    kv_buffer,
    layout: str,
    device_layers: list[torch.Tensor],
    row_bytes: int,
    pin_memory: bool,
    io_backend: str,
) -> Optional[_PageRowLoader]:
    """None where ``transfer_page_rows`` cannot serve the pool: off CUDA, unpinned
    host memory, unpacked device pages, or rows off 128-byte alignment."""
    if (
        io_backend != "kernel"
        or not _is_cuda
        or not pin_memory
        or not device_layers
        or device_layers[0].device.type != "cuda"
        or layout not in ("layer_first", "page_first", "page_unified")
    ):
        return None
    if any(
        not t.is_contiguous() or t.stride(0) * t.element_size() != row_bytes
        for t in device_layers
    ):
        return None
    device = device_layers[0].device
    num_layers = len(device_layers)
    if layout == "layer_first":
        host = make_kernel_ptr_table(kv_buffer, device, host_memory_registered=True)
        host = host.view(torch.int64)
        host_stride = row_bytes
    else:
        base = make_kernel_ptr_table([kv_buffer], device, host_memory_registered=True)
        layers = torch.arange(num_layers, device=device, dtype=torch.int64)
        host = base.view(torch.int64) + layers * row_bytes
        host_stride = num_layers * row_bytes
    device_ptrs = [t.data_ptr() for t in device_layers]
    if any(x % 128 for x in (*host.tolist(), *device_ptrs, host_stride, row_bytes)):
        return None
    try:
        warmup_page_row_transfer(load_only=True)
    except Exception as exc:
        logger.warning("Falling back to the MLA page transfer: %s", exc)
        return None
    host = host.view(torch.uint64)
    dev = torch.tensor(device_ptrs, dtype=torch.uint64, device=device)
    return _PageRowLoader(
        host_table=host,
        device_table=dev,
        host_stride=host_stride,
        row_bytes=row_bytes,
        layer_tables=[(host[i : i + 1], dev[i : i + 1]) for i in range(num_layers)],
    )


# ---- V4 Compressed KV Host Pools ----


class LogicalHostPool:
    """Pure-logical anchor pool for V4 HiCache.

    The pool manages page-aligned token slots but holds no KV tensor. V4
    compressed side pools use these logical FULL indices as stable page anchors.
    """

    shared_allocation_domain = None
    stores_page_envelope = False
    storage_format_tag = None

    def __init__(self, size: int, page_size: int, layout: str = "layer_first"):
        if size % page_size != 0:
            raise ValueError(
                "LogicalHostPool size must be page-aligned, "
                f"got size={size}, page_size={page_size}"
            )
        self.size = size
        # Stands in for a host pool (and group anchor); DCP never widens it.
        self.logical_size = size
        self.page_size = page_size
        self.device = "cpu"
        self.layout = layout
        self.dtype = torch.uint8
        self.layer_num = 0
        self.start_layer = 0
        self.end_layer = 0
        self.kv_buffer = None
        # No backing tensor to pin, but storage backends read this like any host pool.
        self.pin_memory = False
        self.size_per_token = 0
        self.allocator = None
        self.can_use_write_back_jit = True
        self.lock = threading.RLock()
        self.clear()

    @synchronized
    def clear(self):
        self.free_slots = torch.arange(self.size, dtype=torch.int64)
        # Match HostKVCache's lazy release path: defer large free-list merges
        # until an allocation needs the released slots.
        self.release_slots = []
        self.num_release_slots = 0

    def destroy(self) -> None:
        """Logical anchors own no backing buffers or registrations to release."""
        return None

    def available_size(self):
        return len(self.free_slots) + self.num_release_slots

    def _merge_release_slots(self):
        if self.num_release_slots == 0:
            return

        if len(self.free_slots) == 0 and len(self.release_slots) == 1:
            self.free_slots = self.release_slots[0]
        else:
            self.free_slots = torch.cat([self.free_slots, *self.release_slots])

        self.release_slots = []
        self.num_release_slots = 0

    @synchronized
    def alloc(self, need_size: int) -> Optional[torch.Tensor]:
        if need_size % self.page_size != 0:
            raise ValueError(
                "LogicalHostPool allocation must be page-aligned, "
                f"got need_size={need_size}, page_size={self.page_size}"
            )
        if need_size > self.available_size():
            return None

        if need_size > len(self.free_slots):
            self._merge_release_slots()

        select_index = self.free_slots[:need_size]
        self.free_slots = self.free_slots[need_size:]
        return select_index

    @synchronized
    def free(self, indices: torch.Tensor) -> int:
        if len(indices) % self.page_size != 0:
            raise ValueError(
                "LogicalHostPool free must be page-aligned, "
                f"got len(indices)={len(indices)}, page_size={self.page_size}"
            )
        indices_cpu = indices.to(dtype=torch.int64, device="cpu").flatten()
        if indices_cpu.numel() == 0:
            return 0

        self.release_slots.append(indices_cpu)
        self.num_release_slots += len(indices_cpu)
        return len(indices)

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        pass

    def prepare_transfer_indices(self, host_indices, device_indices, io_backend):
        return host_indices, device_indices

    def backup_from_device_all_layer_physical(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        pass

    def can_load_to_device_layers(self, host_indices, device_indices) -> bool:
        return False

    def make_host_to_device_layer_loader(self) -> HostToDeviceLayerLoader:
        return self.load_to_device_per_layer_physical

    def load_to_device_per_layer_physical(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft: bool = False,
    ):
        pass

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
        pass

    def get_data_page(self, index, flat=True):
        return torch.empty(0, dtype=torch.uint8)

    def get_dummy_flat_data_page(self):
        return torch.empty(0, dtype=torch.uint8)

    def set_from_flat_data_page(self, index, data_page):
        pass

    def get_page_buffer_meta(self, indices):
        return None

    def get_page_buffer_element_size(self, split_factor: int = 1):
        return None

    def get_ksize_per_token(self):
        return 0


class _PageRowHostPool(HostKVCache):
    page_row_loader: Optional[_PageRowLoader]

    def can_load_to_device_layers(self, host_indices, device_indices) -> bool:
        if (
            self.page_row_loader is None
            or host_indices is None
            or device_indices is None
        ):
            return False
        slots = host_indices.numel()
        return (
            slots > 0
            and slots == device_indices.numel()
            and slots % self.page_size == 0
            and self.page_row_loader.loads_whole(slots // self.page_size)
        )

    def load_to_device_layers_physical(
        self, host_indices, device_indices, layers: range
    ):
        self.page_row_loader.load_layers(
            layers,
            self._to_page_indices(host_indices),
            self._to_page_indices(device_indices),
        )


class DeepSeekV4PagedHostPool(HiSparseHostPoolMixin, _PageRowHostPool):
    """Host mirror for a DeepSeek V4 paged KV/indexer sub-pool."""

    def __init__(
        self,
        pool_name: str,
        device_buffers: list[torch.Tensor],
        item_bytes: int,
        num_host_pages: int,
        slot_page_size: int,
        layout: str = "layer_first",
        device: str = "cpu",
        pin_memory: bool = True,
        allocator_type: str = "default",
        page_aligned_only: bool = False,
        io_backend: str = "kernel",
    ):
        if _is_xpu:
            require_kvcacheio_ops(
                pool=type(self).__name__, layout=layout, ops=self._kvcacheio_ops
            )
            # Token-granular transfers go through transfer_cache_dsv4_mla whatever
            # the io backend and layout, so it is checked here, not in the table.
            if not page_aligned_only and _dsv4_mla_unavailable_reason is not None:
                raise ValueError(
                    f"HiCache cannot build the {type(self).__name__} host pool here: "
                    f"{_dsv4_mla_unavailable_reason}. Launch without HiCache "
                    "(--enable-hierarchical-cache)."
                )
        self.pool_name = pool_name
        self.layer_num = len(device_buffers)
        self.item_bytes = item_bytes
        # The token-granular copy below addresses the fused DSv4 C4 row. Neither
        # the FP4 indexer, whose page rows group their slots, nor unified_kv,
        # whose page row is a flat run of tokens, has that layout, so those may
        # only move whole pages.
        self.page_aligned_only = page_aligned_only
        self.num_host_pages = num_host_pages
        self.slot_page_size = slot_page_size
        self.dtype = torch.uint8
        self.device = device
        self.pin_memory = pin_memory
        self.allocator = get_allocator_from_storage(allocator_type)
        self.page_size = slot_page_size
        self.size = num_host_pages * slot_page_size
        self.layout = layout
        self.size_per_token = item_bytes
        self.start_layer = 0
        self.end_layer = self.layer_num
        self.lock = threading.RLock()

        self.device_buffers = device_buffers
        self.gpu_device = device_buffers[0].device if device_buffers else device

        if layout == "layer_first":
            mapping_lengths = [num_host_pages * self.item_bytes] * self.layer_num
        else:
            mapping_lengths = [num_host_pages * self.layer_num * self.item_bytes]
        allocation_bytes, available_bytes = host_memory_preflight(
            mapping_lengths,
            allocator=self.allocator,
            device=self.gpu_device,
        )
        if allocation_bytes > available_bytes:
            raise ValueError(
                f"Not enough host memory for V4 paged pool {pool_name}. "
                f"Requesting {allocation_bytes / 1e9:.2f} GB but only have "
                f"{available_bytes / 1e9:.2f} GB free."
            )

        # ALLOC_MEMORY_FUNCS is keyed by device *type* string ("npu"/"musa"/...),
        # not torch.device objects; a torch.device key silently falls back to
        # cudaHostRegister, which fails on NPU. Resolve the alloc func by type str.
        _alloc_key = (
            self.gpu_device.type
            if isinstance(self.gpu_device, torch.device)
            else str(self.gpu_device)
        )
        alloc_func = ALLOC_MEMORY_FUNCS[_alloc_key]
        self.data_refs = []
        if self.layout == "layer_first":
            self.kv_buffer = [
                alloc_func(
                    (num_host_pages, self.item_bytes),
                    dtype=self.dtype,
                    device=self.device,
                    pin_memory=self.pin_memory,
                    allocator=self.allocator,
                )
                for _ in range(self.layer_num)
            ]
            self.data_refs = [self.kv_buffer[i] for i in range(self.layer_num)]
        elif self.layout in ("page_first", "page_unified"):
            self.kv_buffer = alloc_func(
                (num_host_pages, self.layer_num, self.item_bytes),
                dtype=self.dtype,
                device=self.device,
                pin_memory=self.pin_memory,
                allocator=self.allocator,
                registration_granularity_bytes=self.layer_num * self.item_bytes,
            )
        elif self.layout == "page_first_direct":
            self.kv_buffer = alloc_func(
                (num_host_pages, self.layer_num, 1, self.item_bytes),
                dtype=self.dtype,
                device=self.device,
                pin_memory=self.pin_memory,
                allocator=self.allocator,
                registration_granularity_bytes=self.layer_num * self.item_bytes,
            )
        else:
            raise ValueError(f"Unsupported layout: {self.layout}")

        logger.info(
            "Allocating %.2f GB host memory for V4 paged pool '%s' "
            "(layers=%d, pages=%d, item_bytes=%d, layout=%s).",
            allocation_bytes / 1e9,
            self.pool_name,
            self.layer_num,
            num_host_pages,
            self.item_bytes,
            self.layout,
        )

        self.device_ptrs = torch.tensor(
            [x.data_ptr() for x in self.device_buffers],
            dtype=torch.uint64,
            device=self.gpu_device,
        )
        self.data_ptrs = (
            make_kernel_ptr_table(
                self.data_refs,
                self.gpu_device,
                host_memory_registered=self.pin_memory,
            )
            if self.data_refs
            else None
        )
        self.page_row_loader = _page_row_loader(
            self.kv_buffer,
            self.layout,
            self.device_buffers,
            self.item_bytes,
            self.pin_memory,
            io_backend,
        )
        self.can_use_jit = False
        self.can_use_write_back_jit = False
        # Only Ascend paged buffers have the [pages, slots, 1, dim] shape.
        self._ascend_dev_views = []
        self._ascend_host_views = []
        if (
            _is_npu
            and self.layout in ("layer_first", "page_first")
            and all(buf.ndim == 4 for buf in device_buffers)
        ):
            self._ascend_dev_views = [buf.unsqueeze(0) for buf in device_buffers]
            self._ascend_host_views = [
                self._host_page_view(i) for i in range(self.layer_num)
            ]
            self._ascend_empty_device = torch.empty(0, device=self.gpu_device)
            self._ascend_empty_host = torch.empty(0, device="cpu")
        self._init_write_back_staging_buffers()
        self.clear()

    def destroy(self) -> None:
        self._ascend_host_views.clear()
        self._ascend_dev_views.clear()
        super().destroy()

    def _init_write_back_staging_buffers(self):
        self.staging_buffer = None
        if (
            self.layout not in ("page_first", "page_unified")
            or not current_platform.capabilities.hicache_device_kernels
        ):
            return

        self.can_use_write_back_jit = _is_cuda and can_use_write_back_jit_kernel(
            element_size=self.item_bytes * self.dtype.itemsize,
        )
        staging_page_capacity = min(self.num_host_pages, _WRITE_BACK_STAGING_PAGE_CHUNK)
        self.staging_buffer = torch.empty(
            (staging_page_capacity, self.layer_num, self.item_bytes),
            dtype=self.dtype,
            device=self.gpu_device,
        )

    def _host_page_view(self, l: int) -> torch.Tensor:
        """View a host layer in the layout required by its Ascend copy op."""
        device_buffer = self.device_buffers[l]
        page_shape = (device_buffer.shape[1], 1, device_buffer.shape[-1])
        if self.layout == "layer_first":
            layer_buffer = self.kv_buffer[l]
            shape = (1, self.num_host_pages, *page_shape)
        elif self.layout == "page_first":
            layer_buffer = self.kv_buffer[:, l, :]
            shape = (self.num_host_pages, 1, *page_shape)
        else:
            raise ValueError(
                f"{self.pool_name} _host_page_view: kernel_ascend requires "
                "page_first or layer_first layout, "
                f"got {self.layout!r}"
            )
        return layer_buffer.view(device_buffer.dtype).view(shape)

    def get_contiguous_buf_infos(self):
        """Return per-layer page-row buffers for PD direct-to-host transfer."""
        data_ptrs = [tensor.data_ptr() for tensor in self.data_refs]
        data_lens = [self.kv_buffer[i].nbytes for i in range(self.layer_num)]
        item_lens = [self.item_bytes * self.dtype.itemsize] * self.layer_num
        return data_ptrs, data_lens, item_lens

    def _to_page_indices(self, indices: torch.Tensor) -> torch.Tensor:
        return indices.reshape(-1, self.slot_page_size)[:, 0] // self.slot_page_size

    @staticmethod
    def _expand_rows(rows: torch.Tensor, slots_per_page: int) -> torch.Tensor:
        """Expand physical page rows into Ascend token slots."""
        offsets = torch.arange(slots_per_page, dtype=rows.dtype, device=rows.device)
        return (rows[:, None] * slots_per_page + offsets).reshape(-1)

    def _unaligned_transfer_error(
        self, host_indices: torch.Tensor, device_indices: torch.Tensor
    ) -> ValueError:
        return ValueError(
            f"{self.pool_name} expects page-aligned indices: got "
            f"{host_indices.numel()} host and {device_indices.numel()} device "
            f"indices for page size {self.slot_page_size}."
        )

    def _has_transfer_indices(
        self, host_indices: torch.Tensor | None, device_indices: torch.Tensor | None
    ) -> bool:
        if host_indices is None or device_indices is None:
            return False
        if host_indices.numel() != device_indices.numel():
            raise ValueError(
                f"{self.pool_name} transfer index size mismatch: "
                f"host={host_indices.numel()}, device={device_indices.numel()}"
            )
        return host_indices.numel() > 0

    def get_size_per_token(self):
        return self.item_bytes

    def get_ksize_per_token(self):
        return self.item_bytes

    def init_kv_buffer(self):
        return self.kv_buffer

    def get_hybrid_pool_buffer(self):
        return self.kv_buffer if isinstance(self.kv_buffer, list) else [self.kv_buffer]

    def clear(self):
        self.free_slots = torch.arange(self.size, dtype=torch.int64)
        self.release_slots = []
        self.num_release_slots = 0

    def available_size(self):
        return len(self.free_slots) + self.num_release_slots

    @synchronized
    def alloc(self, need_size: int) -> Optional[torch.Tensor]:
        need_size = (
            (need_size + self.slot_page_size - 1) // self.slot_page_size
        ) * self.slot_page_size
        if need_size > self.available_size():
            return None

        if need_size > len(self.free_slots):
            self._merge_release_slots()

        select_index = self.free_slots[:need_size]
        self.free_slots = self.free_slots[need_size:]
        return select_index

    @synchronized
    def free(self, indices: torch.Tensor) -> int:
        indices_cpu = indices.cpu()
        if indices_cpu.numel() == 0:
            return 0

        self.release_slots.append(indices_cpu)
        self.num_release_slots += len(indices_cpu)
        return len(indices)

    if _is_xpu:
        # {io_backend: {layout: kvcacheio ops}} the transfer methods below call,
        # checked at construction; keep in step with their branches.
        _kvcacheio_ops = MLA_PAGE_UNIFIED_KVCACHEIO_OPS

    def backup_tokens_from_device_all_layer(self, host_indices, device_indices):
        """Copy individual tokens; the page path below would copy whole pages."""
        if not self._has_transfer_indices(host_indices, device_indices):
            return
        # Token-granular DSV4 C4 copy needs this helper because a token is
        # not one contiguous byte range in the paged row:
        # [value0..value63][scale0..scale63].
        if self.page_aligned_only or self.layout == "page_unified":
            raise self._unaligned_transfer_error(host_indices, device_indices)
        transfer_cache_dsv4_mla(
            src_ptrs=self.device_ptrs,
            dst_ptrs=self.data_ptrs,
            src_indices=device_indices.to(dtype=torch.int64),
            dst_indices=host_indices.to(dtype=torch.int64),
        )

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        if not self._has_transfer_indices(host_indices, device_indices):
            return
        if (
            host_indices.numel() % self.slot_page_size != 0
            or device_indices.numel() % self.slot_page_size != 0
        ):
            self.backup_tokens_from_device_all_layer(host_indices, device_indices)
            return
        # Whole C4 pages can use the normal HiCache page-row copy below.
        host_rows = self._to_page_indices(host_indices)
        device_rows = self._to_page_indices(device_indices)
        if io_backend == "kernel" and self.layout == "layer_first":
            transfer_kv_all_layer_mla(
                src_layers=self.device_ptrs,
                dst_layers=self.data_ptrs,
                src_indices=device_rows,
                dst_indices=host_rows,
                item_size=self.item_bytes,
                num_layers=self.layer_num,
            )
        elif io_backend == "kernel" and self.layout in ("page_first", "page_unified"):
            if self.can_use_write_back_jit:
                jit_transfer_hicache_all_layer_mla_staged_lf_pf(
                    ptr_src=self.device_ptrs,
                    src_indices=device_rows,
                    dst_indices=host_rows,
                    staging=self.staging_buffer,
                    dst=self.kv_buffer,
                    page_size=1,
                    element_size=self.item_bytes,
                )
            else:
                transfer_kv_all_layer_mla_lf_pf(
                    src_layers=self.device_ptrs,
                    dst=self.kv_buffer,
                    src_indices=device_rows,
                    dst_indices=host_rows,
                    item_size=self.item_bytes,
                    dst_layout_dim=self.layer_num * self.item_bytes,
                    num_layers=self.layer_num,
                )
        elif io_backend == "direct" and self.layout == "layer_first":
            transfer_kv_direct(
                src_layers=self.device_buffers,
                dst_layers=self.data_refs,
                src_indices=device_rows,
                dst_indices=host_rows,
                page_size=1,
            )
        elif io_backend == "direct" and self.layout == "page_first_direct":
            transfer_kv_all_layer_direct_lf_pf(
                src_ptrs=self.device_buffers,
                dst_ptrs=[self.kv_buffer],
                src_indices=device_rows,
                dst_indices=host_rows,
                page_size=1,
            )
        elif io_backend == "kernel_ascend" and self._ascend_dev_views:
            # HiCache keeps KV-derived pools in the FULL logical coordinate
            # space. Ascend consumes one full page's slots, so translate the
            # already resolved page rows only at this backend boundary.
            page_slots = int(self.device_buffers[0].shape[1])
            page_device_indices = self._expand_rows(device_rows, page_slots)
            page_host_indices = self._expand_rows(host_rows, page_slots)
            for l in range(self.layer_num):
                dev_view = self._ascend_dev_views[l]
                host_view = self._ascend_host_views[l]
                if self.layout == "layer_first":
                    transfer_kv_all_layer_kv_split(
                        device_indices=page_device_indices,
                        host_indices=page_host_indices,
                        device_k=dev_view,
                        host_k=host_view,
                        device_v=self._ascend_empty_device,
                        host_v=self._ascend_empty_host,
                        page_size=page_slots,
                        impl="auto",
                    )
                else:
                    transfer_kv_all_layer_kv_split_lf_pf(
                        device_indices=page_device_indices,
                        host_indices=page_host_indices,
                        device_k=dev_view,
                        host_k=host_view,
                        device_v=self._ascend_empty_device,
                        host_v=self._ascend_empty_host,
                        page_size=page_slots,
                        host_layer_start=0,
                        impl="auto",
                    )

        else:
            raise ValueError(
                f"Unsupported V4 paged host layout/backend: {self.layout}/{io_backend}"
            )

    def make_host_to_device_layer_loader(self) -> HostToDeviceLayerLoader:
        if not self._ascend_dev_views:
            return super().make_host_to_device_layer_loader()

        load_page: Callable[[int], None] | None = None

        def load(
            device_pool,
            host_indices,
            device_indices,
            layer_id,
            io_backend,
            *,
            is_draft: bool = False,
        ) -> None:
            nonlocal load_page
            if load_page is None:
                if (
                    io_backend != "kernel_ascend"
                    or not self._has_transfer_indices(host_indices, device_indices)
                    or host_indices.numel() % self.slot_page_size
                ):
                    return self.load_to_device_per_layer_physical(
                        device_pool,
                        host_indices,
                        device_indices,
                        layer_id,
                        io_backend,
                        is_draft=is_draft,
                    )
                # All mapped layers share physical rows, but their widths can differ.
                load_page = partial(
                    self._load_h2d_layer_ascend,
                    self._to_page_indices(host_indices),
                    self._to_page_indices(device_indices),
                    {},
                )
            load_page(layer_id)

        return load

    def _load_h2d_layer_ascend(
        self,
        host_rows: torch.Tensor,
        device_rows: torch.Tensor,
        page_slot_cache: dict[int, tuple[torch.Tensor, torch.Tensor]],
        layer_id: int,
    ) -> None:
        page_slots = self.device_buffers[layer_id].shape[1]
        if page_slots not in page_slot_cache:
            page_slot_cache[page_slots] = (
                self._expand_rows(device_rows, page_slots),
                self._expand_rows(host_rows, page_slots),
            )
        page_device_indices, page_host_indices = page_slot_cache[page_slots]
        copy = (
            transfer_kv_per_layer_kv_split
            if self.layout == "layer_first"
            else transfer_kv_per_layer_kv_split_pf_lf
        )
        copy(
            device_indices=page_device_indices,
            host_indices=page_host_indices,
            device_k=self._ascend_dev_views[layer_id],
            host_k=self._ascend_host_views[layer_id],
            device_v=self._ascend_empty_device,
            host_v=self._ascend_empty_host,
            page_size=page_slots,
            device_layer_id=0,
            host_layer_id=0,
            impl="auto",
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
        if not self._has_transfer_indices(host_indices, device_indices):
            return
        if (
            host_indices.numel() % self.slot_page_size != 0
            or device_indices.numel() % self.slot_page_size != 0
        ):
            # Same DSV4 C4 layout issue as backup: this is token-granular
            # preload, so it cannot use the normal HiCache page-row copy.
            if self.page_aligned_only or self.layout == "page_unified":
                raise self._unaligned_transfer_error(host_indices, device_indices)
            transfer_cache_dsv4_mla(
                src_ptrs=self.data_ptrs[layer_id : layer_id + 1],
                dst_ptrs=self.device_ptrs[layer_id : layer_id + 1],
                src_indices=host_indices.to(dtype=torch.int64),
                dst_indices=device_indices.to(dtype=torch.int64),
            )
            return
        host_rows = self._to_page_indices(host_indices)
        device_rows = self._to_page_indices(device_indices)

        if io_backend == "kernel" and self.page_row_loader is not None:
            self.page_row_loader.load_layer(layer_id, host_rows, device_rows)
        elif io_backend == "kernel" and self.layout == "layer_first":
            transfer_kv_per_layer_mla(
                src=self.data_refs[layer_id],
                dst=self.device_buffers[layer_id],
                src_indices=host_rows,
                dst_indices=device_rows,
                item_size=self.item_bytes,
            )
        elif io_backend == "kernel" and self.layout in ("page_first", "page_unified"):
            transfer_kv_per_layer_mla_pf_lf(
                src=self.kv_buffer,
                dst=self.device_buffers[layer_id],
                src_indices=host_rows,
                dst_indices=device_rows,
                layer_id=layer_id,
                item_size=self.item_bytes,
                src_layout_dim=self.layer_num * self.item_bytes,
            )
        elif io_backend == "direct" and self.layout == "layer_first":
            transfer_kv_direct(
                src_layers=[self.data_refs[layer_id]],
                dst_layers=[self.device_buffers[layer_id]],
                src_indices=host_rows,
                dst_indices=device_rows,
                page_size=1,
            )
        elif io_backend == "direct" and self.layout == "page_first_direct":
            transfer_kv_per_layer_direct_pf_lf(
                src_ptrs=[self.kv_buffer],
                dst_ptrs=[self.device_buffers[layer_id]],
                src_indices=host_rows,
                dst_indices=device_rows,
                layer_id=layer_id,
                page_size=1,
            )
        elif io_backend == "kernel_ascend" and self._ascend_dev_views:
            self._load_h2d_layer_ascend(host_rows, device_rows, {}, layer_id)
        else:
            raise ValueError(
                f"Unsupported V4 paged host layout/backend: {self.layout}/{io_backend}"
            )

    def get_data_page(self, index, flat=True):
        index = int(index) // self.slot_page_size
        if self.layout == "layer_first":
            data_page = torch.stack(
                [self.kv_buffer[i][index] for i in range(self.layer_num)]
            )
        elif self.layout in ["page_first", "page_first_direct", "page_unified"]:
            data_page = self.kv_buffer[index]
        else:
            raise ValueError(f"Unsupported layout: {self.layout}")
        return data_page.flatten() if flat else data_page

    def get_dummy_flat_data_page(self):
        return torch.zeros(
            (self.layer_num, self.item_bytes),
            dtype=self.dtype,
            device=self.device,
            pin_memory=self.pin_memory,
        ).flatten()

    def set_from_flat_data_page(self, index, data_page):
        index = int(index) // self.slot_page_size
        if self.layout == "layer_first":
            data = data_page.view(self.dtype).reshape(self.layer_num, self.item_bytes)
            for i in range(self.layer_num):
                self.kv_buffer[i][index].copy_(data[i])
        elif self.layout in ("page_first", "page_unified"):
            self.kv_buffer[index].copy_(
                data_page.view(self.dtype).reshape(self.layer_num, self.item_bytes)
            )
        elif self.layout == "page_first_direct":
            self.kv_buffer[index].copy_(
                data_page.view(self.dtype).reshape(self.layer_num, 1, self.item_bytes)
            )
        else:
            raise ValueError(f"Unsupported layout: {self.layout}")

    def get_page_buffer_meta(self, indices):
        ptr_list = []
        rows = self._to_page_indices(indices).tolist()
        if self.layout == "layer_first":
            for row in rows:
                page_index = int(row)
                for layer_id in range(self.layer_num):
                    ptr = (
                        self.kv_buffer[layer_id].data_ptr()
                        + page_index * self.item_bytes * self.dtype.itemsize
                    )
                    ptr_list.append(ptr)
            element_size = self.item_bytes * self.dtype.itemsize
            return ptr_list, [element_size] * len(ptr_list)
        if self.layout in ["page_first", "page_first_direct"]:
            page_bytes = self.layer_num * self.item_bytes * self.dtype.itemsize
            for row in rows:
                ptr_list.append(self.kv_buffer[int(row)].data_ptr())
            return ptr_list, [page_bytes] * len(ptr_list)
        raise ValueError(f"Unsupported layout: {self.layout}")

    def is_stride_page_aligned(self, page_size_bytes: int = 4096) -> bool:
        if self.layout not in ["page_first", "page_first_direct"]:
            return False
        page_bytes = self.layer_num * self.item_bytes * self.dtype.itemsize
        return (
            self.kv_buffer.data_ptr() % page_size_bytes == 0
            and page_bytes % page_size_bytes == 0
        )


class DeepSeekV4StateHostPool(_PageRowHostPool):
    """Host pool for V4 CompressStatePool page rows."""

    def __init__(
        self,
        pool_name: str,
        state_infos: list[DSV4StateBufferInfo],
        num_host_pages: int,
        swa_page_size: int,
        layout: str = "layer_first",
        device: str = "cpu",
        pin_memory: bool = True,
        allocator_type: str = "default",
        io_backend: str = "kernel",
    ):
        if _is_xpu:
            require_kvcacheio_ops(
                pool=type(self).__name__, layout=layout, ops=self._kvcacheio_ops
            )

        self.pool_name = pool_name
        self.state_infos = tuple(state_infos)
        self.layer_num = len(state_infos)
        self.num_host_pages = num_host_pages
        self.swa_page_size = swa_page_size
        self.dtype = torch.uint8
        self.device = device
        self.pin_memory = pin_memory
        self.allocator = get_allocator_from_storage(allocator_type)
        self.page_size = swa_page_size
        self.size = num_host_pages * swa_page_size
        self.layout = layout
        self.start_layer = 0
        self.end_layer = self.layer_num
        self.lock = threading.RLock()

        self.ring_size = 0
        self.state_page_bytes = 0
        self.device_page_views = []
        self.gpu_device = device
        self._bind_state_buffers()
        self.size_per_token = self.state_page_bytes

        if layout == "layer_first":
            mapping_lengths = [num_host_pages * self.state_page_bytes] * self.layer_num
        else:
            mapping_lengths = [num_host_pages * self.layer_num * self.state_page_bytes]
        allocation_bytes, available_bytes = host_memory_preflight(
            mapping_lengths,
            allocator=self.allocator,
            device=self.gpu_device,
        )
        if allocation_bytes > available_bytes:
            raise ValueError(
                f"Not enough host memory for V4 state pool {pool_name}. "
                f"Requesting {allocation_bytes / 1e9:.2f} GB but only have "
                f"{available_bytes / 1e9:.2f} GB free."
            )

        # ALLOC_MEMORY_FUNCS is keyed by device *type* string ("npu"/"musa"/...),
        # not torch.device objects; resolve the key the same way PagedHostPool does.
        _state_alloc_key = (
            self.gpu_device.type
            if isinstance(self.gpu_device, torch.device)
            else str(self.gpu_device)
        )
        alloc_func = ALLOC_MEMORY_FUNCS[_state_alloc_key]
        self.data_refs = []
        if self.layout == "layer_first":
            self.kv_buffer = [
                alloc_func(
                    (num_host_pages, self.state_page_bytes),
                    dtype=self.dtype,
                    device=self.device,
                    pin_memory=self.pin_memory,
                    allocator=self.allocator,
                )
                for _ in range(self.layer_num)
            ]
            self.data_refs = [self.kv_buffer[i] for i in range(self.layer_num)]
        elif self.layout in ("page_first", "page_unified"):
            self.kv_buffer = alloc_func(
                (num_host_pages, self.layer_num, self.state_page_bytes),
                dtype=self.dtype,
                device=self.device,
                pin_memory=self.pin_memory,
                allocator=self.allocator,
                registration_granularity_bytes=(self.layer_num * self.state_page_bytes),
            )
        elif self.layout == "page_first_direct":
            self.kv_buffer = alloc_func(
                (num_host_pages, self.layer_num, 1, self.state_page_bytes),
                dtype=self.dtype,
                device=self.device,
                pin_memory=self.pin_memory,
                allocator=self.allocator,
                registration_granularity_bytes=(self.layer_num * self.state_page_bytes),
            )
        else:
            raise ValueError(f"Unsupported layout: {self.layout}")
        logger.info(
            "Allocating %.2f GB host memory for V4 state pool '%s' "
            "(layers=%d, pages=%d, state_page_bytes=%d, layout=%s).",
            allocation_bytes / 1e9,
            self.pool_name,
            self.layer_num,
            num_host_pages,
            self.state_page_bytes,
            self.layout,
        )
        self.device_ptrs = torch.tensor(
            [x.data_ptr() for x in self.device_page_views],
            dtype=torch.uint64,
            device=self.gpu_device,
        )
        self.data_ptrs = (
            make_kernel_ptr_table(
                self.data_refs,
                self.gpu_device,
                host_memory_registered=self.pin_memory,
            )
            if self.data_refs
            else None
        )
        self.page_row_loader = _page_row_loader(
            self.kv_buffer,
            self.layout,
            self.device_page_views,
            self.state_page_bytes,
            self.pin_memory,
            io_backend,
        )
        self.can_use_jit = False
        self.can_use_write_back_jit = False
        self._init_write_back_staging_buffers()

    def _bind_state_buffers(self) -> None:
        expected_ring_size = None
        expected_state_page_bytes = None
        for info in self.state_infos:
            ring_size = info.ring_size
            state_page_bytes = info.pages.shape[1]
            if expected_ring_size is None:
                expected_ring_size = ring_size
                expected_state_page_bytes = state_page_bytes
                self.gpu_device = info.pages.device
            elif (
                expected_ring_size != ring_size
                or expected_state_page_bytes != state_page_bytes
            ):
                raise ValueError(
                    f"{self.pool_name} state pools must share ring size and slot bytes"
                )

            self.device_page_views.append(info.pages)

        self.ring_size = expected_ring_size or 0
        self.state_page_bytes = expected_state_page_bytes or 0

    def _init_write_back_staging_buffers(self):
        self.staging_buffer = None
        if (
            self.layout not in ("page_first", "page_unified")
            or not current_platform.capabilities.hicache_device_kernels
        ):
            return

        self.can_use_write_back_jit = _is_cuda and can_use_write_back_jit_kernel(
            element_size=self.state_page_bytes * self.dtype.itemsize,
        )
        staging_page_capacity = min(self.num_host_pages, _WRITE_BACK_STAGING_PAGE_CHUNK)
        self.staging_buffer = torch.empty(
            (staging_page_capacity, self.layer_num, self.state_page_bytes),
            dtype=self.dtype,
            device=self.gpu_device,
        )

    def _to_page_indices(self, indices: torch.Tensor) -> torch.Tensor:
        if indices.numel() % self.swa_page_size != 0:
            raise ValueError(
                f"{self.pool_name} transfer indices must be SWA-page-aligned, "
                f"got numel={indices.numel()}, swa_page_size={self.swa_page_size}"
            )
        return indices.reshape(-1, self.swa_page_size)[:, 0] // self.swa_page_size

    def _ring_op_indices(self, rows: torch.Tensor) -> torch.Tensor:
        """Expand each SWA page row into ``ring_size`` operator indices.

        For example, row ``r`` maps to ``r * ring_size + arange(ring_size)``."""
        ar = torch.arange(self.ring_size, device=rows.device, dtype=rows.dtype)
        return (rows.reshape(-1, 1) * self.ring_size + ar).reshape(-1)

    def _state_host_page_view(self, l: int) -> torch.Tensor:
        """View one host state layer for the selected Ascend copy op."""
        dtype = self.state_infos[l].dtype
        last_dim = self.state_page_bytes // self.ring_size // dtype.itemsize
        if self.layout == "layer_first":
            layer_buffer = self.kv_buffer[l]
            shape = (1, self.num_host_pages, self.ring_size, 1, last_dim)
        elif self.layout == "page_first":
            layer_buffer = self.kv_buffer[:, l, :]
            shape = (self.num_host_pages, 1, self.ring_size, 1, last_dim)
        else:
            raise ValueError(
                f"{self.pool_name} _state_host_page_view: kernel_ascend requires "
                "page_first or layer_first layout, "
                f"got {self.layout!r}"
            )
        return layer_buffer.view(dtype).view(shape)

    def get_size_per_token(self):
        return self.state_page_bytes

    def get_ksize_per_token(self):
        return self.state_page_bytes

    def init_kv_buffer(self):
        return self.kv_buffer

    def get_hybrid_pool_buffer(self):
        return self.kv_buffer if isinstance(self.kv_buffer, list) else [self.kv_buffer]

    def clear(self):
        pass

    def available_size(self):
        raise NotImplementedError(
            f"{self.pool_name} reuses SWA transfer indices and has no allocator"
        )

    @synchronized
    def alloc(self, need_size: int) -> Optional[torch.Tensor]:
        raise NotImplementedError(
            f"{self.pool_name} reuses SWA transfer indices and has no allocator"
        )

    @synchronized
    def free(self, indices: torch.Tensor) -> int:
        raise NotImplementedError(
            f"{self.pool_name} reuses SWA transfer indices and has no free list"
        )

    if _is_xpu:
        # {io_backend: {layout: kvcacheio ops}} the transfer methods below call,
        # checked at construction; keep in step with their branches.
        _kvcacheio_ops = MLA_PAGE_UNIFIED_KVCACHEIO_OPS

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        if host_indices is None or device_indices is None:
            return
        host_rows = self._to_page_indices(host_indices)
        device_rows = self._to_page_indices(device_indices)
        if io_backend == "kernel" and self.layout == "layer_first":
            assert self.data_ptrs is not None
            transfer_kv_all_layer_mla(
                src_layers=self.device_ptrs,
                dst_layers=self.data_ptrs,
                src_indices=device_rows,
                dst_indices=host_rows,
                item_size=self.state_page_bytes,
                num_layers=self.layer_num,
            )
        elif io_backend == "kernel" and self.layout in ("page_first", "page_unified"):
            if self.can_use_write_back_jit:
                jit_transfer_hicache_all_layer_mla_staged_lf_pf(
                    ptr_src=self.device_ptrs,
                    src_indices=device_rows,
                    dst_indices=host_rows,
                    staging=self.staging_buffer,
                    dst=self.kv_buffer,
                    page_size=1,
                    element_size=self.state_page_bytes,
                )
            else:
                transfer_kv_all_layer_mla_lf_pf(
                    src_layers=self.device_ptrs,
                    dst=self.kv_buffer,
                    src_indices=device_rows,
                    dst_indices=host_rows,
                    item_size=self.state_page_bytes,
                    dst_layout_dim=self.layer_num * self.state_page_bytes,
                    num_layers=self.layer_num,
                )
        elif io_backend == "direct" and self.layout == "layer_first":
            transfer_kv_direct(
                src_layers=self.device_page_views,
                dst_layers=self.data_refs,
                src_indices=device_rows,
                dst_indices=host_rows,
                page_size=1,
            )
        elif io_backend == "direct" and self.layout == "page_first_direct":
            transfer_kv_all_layer_direct_lf_pf(
                src_ptrs=self.device_page_views,
                dst_ptrs=[self.kv_buffer],
                src_indices=device_rows,
                dst_indices=host_rows,
                page_size=1,
            )
        elif io_backend == "kernel_ascend":
            # Ascend copies ring_size state slots for each page-aligned SWA row.
            # _ring_op_indices expands device and host rows into operator indices.
            dev_op_indices = self._ring_op_indices(device_rows)
            host_op_indices = self._ring_op_indices(host_rows)
            for l in range(self.layer_num):
                num_dev_pages = self.device_page_views[l].shape[0]
                host_view = self._state_host_page_view(l)
                state_dtype = self.state_infos[l].dtype
                last_dim = (
                    self.state_page_bytes // self.ring_size // state_dtype.itemsize
                )
                dev_view = (
                    self.device_page_views[l]
                    .view(state_dtype)
                    .view(num_dev_pages, self.ring_size, 1, last_dim)
                    .unsqueeze(0)
                )
                if self.layout == "layer_first":
                    transfer_kv_all_layer_kv_split(
                        device_indices=dev_op_indices,
                        host_indices=host_op_indices,
                        device_k=dev_view,
                        host_k=host_view,
                        device_v=torch.empty(0, device=dev_view.device),
                        host_v=torch.empty(0, device="cpu"),
                        page_size=self.ring_size,
                        impl="auto",
                    )
                else:
                    transfer_kv_all_layer_kv_split_lf_pf(
                        device_indices=dev_op_indices,
                        host_indices=host_op_indices,
                        device_k=dev_view,
                        host_k=host_view,
                        device_v=torch.empty(0, device=dev_view.device),
                        host_v=torch.empty(0, device="cpu"),
                        page_size=self.ring_size,
                        host_layer_start=0,
                        impl="auto",
                    )
        else:
            raise ValueError(
                f"Unsupported V4 state host layout/backend: {self.layout}/{io_backend}"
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
        if host_indices is None or device_indices is None:
            return
        host_rows = self._to_page_indices(host_indices)
        device_rows = self._to_page_indices(device_indices)
        if io_backend == "kernel" and self.page_row_loader is not None:
            self.page_row_loader.load_layer(layer_id, host_rows, device_rows)
        elif io_backend == "kernel" and self.layout == "layer_first":
            transfer_kv_per_layer_mla(
                src=self.data_refs[layer_id],
                dst=self.device_page_views[layer_id],
                src_indices=host_rows,
                dst_indices=device_rows,
                item_size=self.state_page_bytes,
            )
        elif io_backend == "kernel" and self.layout in ("page_first", "page_unified"):
            transfer_kv_per_layer_mla_pf_lf(
                src=self.kv_buffer,
                dst=self.device_page_views[layer_id],
                src_indices=host_rows,
                dst_indices=device_rows,
                layer_id=layer_id,
                item_size=self.state_page_bytes,
                src_layout_dim=self.layer_num * self.state_page_bytes,
            )
        elif io_backend == "direct" and self.layout == "layer_first":
            transfer_kv_direct(
                src_layers=[self.data_refs[layer_id]],
                dst_layers=[self.device_page_views[layer_id]],
                src_indices=host_rows,
                dst_indices=device_rows,
                page_size=1,
            )
        elif io_backend == "direct" and self.layout == "page_first_direct":
            transfer_kv_per_layer_direct_pf_lf(
                src_ptrs=[self.kv_buffer],
                dst_ptrs=[self.device_page_views[layer_id]],
                src_indices=host_rows,
                dst_indices=device_rows,
                layer_id=layer_id,
                page_size=1,
            )
        elif io_backend == "kernel_ascend":
            # NPU whole-page H2D via Ascend dim-exchange op, for layer_id only.
            # See backup_from_device_all_layer: indices must be ring-row indices
            # (ring_size entries per SWA page), not raw SWA locs.
            R = self.ring_size
            dev_op_indices = self._ring_op_indices(device_rows)
            host_op_indices = self._ring_op_indices(host_rows)
            num_dev_pages = self.device_page_views[layer_id].shape[0]
            host_view = self._state_host_page_view(layer_id)
            state_dtype = self.state_infos[layer_id].dtype
            last_dim = self.state_page_bytes // R // state_dtype.itemsize
            dev_view = (
                self.device_page_views[layer_id]
                .view(state_dtype)
                .view(num_dev_pages, R, 1, last_dim)
                .unsqueeze(0)
            )
            if self.layout == "layer_first":
                transfer_kv_per_layer_kv_split(
                    device_indices=dev_op_indices,
                    host_indices=host_op_indices,
                    device_k=dev_view,
                    host_k=host_view,
                    device_v=torch.empty(0, device=dev_view.device),
                    host_v=torch.empty(0, device="cpu"),
                    page_size=R,
                    device_layer_id=0,
                    host_layer_id=0,
                    impl="auto",
                )
            else:
                transfer_kv_per_layer_kv_split_pf_lf(
                    device_indices=dev_op_indices,
                    host_indices=host_op_indices,
                    device_k=dev_view,
                    host_k=host_view,
                    device_v=torch.empty(0, device=dev_view.device),
                    host_v=torch.empty(0, device="cpu"),
                    page_size=R,
                    device_layer_id=0,
                    host_layer_id=0,
                    impl="auto",
                )

        else:
            raise ValueError(
                f"Unsupported V4 state host layout/backend: {self.layout}/{io_backend}"
            )

    def get_data_page(self, index, flat=True):
        index = int(index) // self.swa_page_size
        if self.layout == "layer_first":
            data_page = torch.stack(
                [self.kv_buffer[i][index] for i in range(self.layer_num)]
            )
        elif self.layout in ["page_first", "page_first_direct", "page_unified"]:
            data_page = self.kv_buffer[index]
        else:
            raise ValueError(f"Unsupported layout: {self.layout}")
        return data_page.flatten() if flat else data_page

    def get_dummy_flat_data_page(self):
        return torch.zeros(
            (self.layer_num, self.state_page_bytes),
            dtype=self.dtype,
            device=self.device,
            pin_memory=self.pin_memory,
        ).flatten()

    def set_from_flat_data_page(self, index, data_page):
        index = int(index) // self.swa_page_size
        if self.layout == "layer_first":
            data = data_page.view(self.dtype).reshape(
                self.layer_num, self.state_page_bytes
            )
            for i in range(self.layer_num):
                self.kv_buffer[i][index].copy_(data[i])
        elif self.layout in ("page_first", "page_unified"):
            self.kv_buffer[index].copy_(
                data_page.view(self.dtype).reshape(
                    self.layer_num, self.state_page_bytes
                )
            )
        elif self.layout == "page_first_direct":
            self.kv_buffer[index].copy_(
                data_page.view(self.dtype).reshape(
                    self.layer_num, 1, self.state_page_bytes
                )
            )
        else:
            raise ValueError(f"Unsupported layout: {self.layout}")

    def get_page_buffer_meta(self, indices):
        ptr_list = []
        rows = self._to_page_indices(indices).tolist()
        if self.layout == "layer_first":
            for row in rows:
                page_index = int(row)
                for layer_id in range(self.layer_num):
                    ptr = (
                        self.kv_buffer[layer_id].data_ptr()
                        + page_index * self.state_page_bytes * self.dtype.itemsize
                    )
                    ptr_list.append(ptr)
            element_size = self.state_page_bytes * self.dtype.itemsize
            return ptr_list, [element_size] * len(ptr_list)
        if self.layout in ["page_first", "page_first_direct"]:
            page_bytes = self.layer_num * self.state_page_bytes * self.dtype.itemsize
            for row in rows:
                ptr_list.append(self.kv_buffer[int(row)].data_ptr())
            return ptr_list, [page_bytes] * len(ptr_list)
        raise ValueError(f"Unsupported layout: {self.layout}")

    def is_stride_page_aligned(self, page_size_bytes: int = 4096) -> bool:
        if self.layout not in ["page_first", "page_first_direct"]:
            return False
        page_bytes = self.layer_num * self.state_page_bytes * self.dtype.itemsize
        return (
            self.kv_buffer.data_ptr() % page_size_bytes == 0
            and page_bytes % page_size_bytes == 0
        )
