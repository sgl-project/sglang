from __future__ import annotations

import logging
import threading
from typing import Optional, Sequence

import numpy as np
import torch

from sglang.srt.mem_cache.device_pool_info import MambaStateBufferInfo
from sglang.srt.mem_cache.pool_host._kvcacheio import require_kvcacheio_ops
from sglang.srt.mem_cache.pool_host.base import (
    HostKVCache,
    host_memory_preflight,
    sync_fixed_hicache_size,
    synchronized,
)
from sglang.srt.mem_cache.pool_host.common import (
    ALLOC_MEMORY_FUNCS,
    get_allocator_from_storage,
)
from sglang.srt.mem_cache.pool_host.page_unified import (
    MambaPageUnifiedLayout,
    build_mamba_page_unified_layout,
)
from sglang.srt.utils import is_cuda, is_hip, is_npu, is_xpu

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_npu = is_npu()
_is_xpu = is_xpu()
# XPU ops only when no CUDA/ROCm backend is present, matching the imports below.
_use_xpu_mamba_ops = _is_xpu and not (_is_cuda or _is_hip)
transfer_mamba_tiles = None
if _is_cuda or _is_hip:
    from sgl_kernel.kvcacheio import (
        transfer_kv_all_layer_direct_lf_pf,
        transfer_kv_per_layer_direct_pf_lf,
    )

    from sglang.kernels.ops.mamba.transfer_mamba import (
        transfer_kv_mamba_lf_pf,
        transfer_kv_mamba_pf_lf,
        transfer_mamba_tiles,
    )
elif _is_xpu:
    from sglang.srt.mem_cache.pool_host._kvcacheio import (
        transfer_kv_all_layer_direct_lf_pf,
        transfer_kv_mamba_lf_pf,
        transfer_kv_mamba_pf_lf,
        transfer_kv_per_layer_direct_pf_lf,
    )
if _is_npu:
    from sgl_kernel_npu.operators.data_move import (
        transfer_kv_all_layer_direct_lf_pf,
        transfer_kv_per_layer_direct_pf_lf,
    )

logger = logging.getLogger(__name__)


# Caps the XPU slot-stacking buffer at ~1% of a 24 GB Arc Pro B60, inside the
# device headroom mem-fraction-static leaves; arbitrary, not measured.
_XPU_STACK_CHUNK_BYTES = 256 << 20


class MambaPoolHost(HostKVCache):
    mtp_draft_buffer_infos: tuple[MambaStateBufferInfo, ...] = ()

    if _is_xpu:
        # {io_backend: {layout: kvcacheio ops}} the transfer methods below call,
        # checked at construction; keep in step with their branches.
        _kvcacheio_ops = {
            "kernel": {
                "page_first": ("transfer_kv_mamba_pf_lf", "transfer_kv_mamba_lf_pf"),
            },
            "direct": {
                "page_first_direct": (
                    "transfer_kv_per_layer_direct_pf_lf",
                    "transfer_kv_all_layer_direct_lf_pf",
                ),
            },
        }

    # Class-level defaults so a model without side state, and the test stubs that
    # skip __init__, still read an empty pair rather than raising.
    slot_state_device_tensors: tuple = ()
    slot_state_buffers: tuple = ()
    # Per side state: its device pointer for the Mamba transfer kernel, or None (blocking copy).
    slot_state_device_ptrs: tuple = ()
    page_unified_layout: Optional[MambaPageUnifiedLayout] = None

    def __init__(
        self,
        buffer_info: MambaStateBufferInfo,
        host_to_device_ratio: float,
        host_size: int,
        *,
        device_capacity: int,
        pin_memory: bool = True,
        device: str = "cpu",
        allocator_type: str = "default",
        layout: str = "layer_first",
        mtp_draft_buffer_infos: Sequence[MambaStateBufferInfo] = (),
        page_unified_layout: Optional[MambaPageUnifiedLayout] = None,
    ):
        buffer_info.validate()
        self.buffer_info = buffer_info
        self.device_pool = None
        self._buffer_device = buffer_info.temporal.device
        self.mtp_draft_buffer_infos = tuple(mtp_draft_buffer_infos)
        self.page_size = 1

        assert layout in [
            "page_first",
            "page_first_direct",
            "page_unified",
        ], f"Unsupported layout: {layout}"
        if _is_xpu:
            require_kvcacheio_ops(
                pool=type(self).__name__, layout=layout, ops=self._kvcacheio_ops
            )

        self.layout = layout
        self.pin_memory = pin_memory
        self.device = device
        self.allocator = get_allocator_from_storage(allocator_type)
        self.num_mamba_layers = buffer_info.temporal.shape[0] + len(
            self.mtp_draft_buffer_infos
        )

        buffer_infos = (buffer_info, *self.mtp_draft_buffer_infos)
        for draft_info in self.mtp_draft_buffer_infos:
            draft_info.validate()
            assert draft_info.temporal.shape[0] == 1
            assert len(draft_info.conv) == len(buffer_info.conv)
            for target, draft in zip(
                (*buffer_info.conv, buffer_info.temporal),
                (*draft_info.conv, draft_info.temporal),
                strict=True,
            ):
                assert target.shape[1:] == draft.shape[1:]
                assert target.dtype == draft.dtype
                assert target.device == draft.device

        self.temporal_device_layers = [
            layer for info in buffer_infos for layer in info.temporal.unbind(0)
        ]
        self.conv_device_layers = [
            [layer for info in buffer_infos for layer in info.conv[i].unbind(0)]
            for i in range(len(buffer_info.conv))
        ]

        self.conv_state_shapes = [
            conv_state.shape[2:] for conv_state in self.buffer_info.conv
        ]
        self.temporal_state_shape = self.buffer_info.temporal.shape[2:]
        self.temporal_state_elem_size = int(np.prod(self.temporal_state_shape))
        self.conv_state_elem_sizes = [
            int(np.prod(conv_shape)) for conv_shape in self.conv_state_shapes
        ]
        self.conv_dtype = self.buffer_info.conv[0].dtype
        self.temporal_dtype = self.buffer_info.temporal.dtype
        self.dtype = self.conv_dtype
        # Registered side states share the checkpoint slot with conv/temporal,
        # so a host round trip that skips them leaves the previous occupant's rows.
        self.slot_state_device_tensors = [
            buf for info in buffer_infos for buf in info.extra_checkpoint_buffers
        ]
        self.slot_state_buffers = []
        self.size_per_token = self.get_size_per_token()
        if layout == "page_unified":
            self._init_page_unified(page_unified_layout)

        if host_size > 0:
            self.size = sync_fixed_hicache_size(
                int(host_size * 1e9 // self.size_per_token), host_size
            )
        else:
            self.size = int(device_capacity * host_to_device_ratio)

        self.page_num = self.size // self.page_size + 1
        self.size = self.page_num * self.page_size

        if self.size <= device_capacity:
            logger.warning(
                "HiCache host KV pool (%d tokens) is smaller than the device pool (%d tokens);"
                "L2 cache effectiveness is reduced."
                "Consider increasing --hicache-ratio (or --hicache-size) for higher L2 cache hit rate.",
                self.size,
                device_capacity,
            )

        allocation_bytes, available_bytes = host_memory_preflight(
            self.get_mapping_lengths(),
            self.allocator,
            self._buffer_device,
        )
        from sglang.srt.mem_cache.pool_host.rocm_budget import clamp_mamba_pool

        allocation_bytes, available_bytes = clamp_mamba_pool(
            self, host_size, allocation_bytes, available_bytes
        )
        if allocation_bytes > available_bytes:
            raise ValueError(
                f"Not enough host memory available. Requesting "
                f"{allocation_bytes / 1e9:.2f} GB but only have "
                f"{available_bytes / 1e9:.2f} GB free. Please reduce the "
                f"size of the hierarchical cache."
            )
        logger.info(
            "Allocating %.2f GB host memory for hierarchical Mamba cache (%d state slots, layout=%s).",
            allocation_bytes / 1e9,
            self.size,
            self.layout,
        )

        self.temporal_device_ptrs = torch.tensor(
            [layer.data_ptr() for layer in self.temporal_device_layers],
            dtype=torch.uint64,
            device=self._buffer_device,
        )
        self.conv_device_ptrs = [
            torch.tensor(
                [layer.data_ptr() for layer in layers],
                dtype=torch.uint64,
                device=self._buffer_device,
            )
            for layers in self.conv_device_layers
        ]

        self.kv_buffer = self.init_kv_buffer()
        self._init_slot_state_device_ptrs()
        self._init_write_back_staging_buffers()
        self.lock = threading.RLock()
        self.clear()

    def _init_page_unified(self, layout: Optional[MambaPageUnifiedLayout]) -> None:
        """Resolve the layout and its tile table, rows sorted by layer so a
        per-layer load is one slice."""
        if (
            transfer_mamba_tiles is None
            or self.mtp_draft_buffer_infos
            or self.slot_state_device_tensors
        ):
            raise NotImplementedError(
                "page_unified Mamba state needs the CUDA/ROCm transfer kernel "
                "and does not carry draft layers or side states."
            )
        num_layers = self.num_mamba_layers
        states = [self.buffer_info.temporal] if self.temporal_state_elem_size else []
        states += list(self.buffer_info.conv)
        if layout is None:
            from sglang.srt.mem_cache.hicache_key_scheme import resolve_head_group_num
            from sglang.srt.runtime_context import get_parallel

            heads = states[0].shape[2] if self.temporal_state_elem_size else 0
            layout = build_mamba_page_unified_layout(
                self.buffer_info,
                layer_num=num_layers,
                attn_tp_size=get_parallel().attn_tp_size,
                group_num=resolve_head_group_num(heads, axis="state"),
            )
        if layout.bytes_per_page != self.size_per_token:
            raise ValueError(f"{layout} does not hold {self.size_per_token} bytes.")
        sources = [state[layer] for state in states for layer in range(num_layers)]
        strides = [source.stride(0) * source.element_size() for source in sources]
        if any(
            not s[0].is_contiguous() or s.data_ptr() % 16 or stride % 16
            for s, stride in zip(sources, strides)
        ):
            raise ValueError("page_unified Mamba state slots must be 16-byte aligned.")
        # Each tile stays within one contiguous run. Host offsets are
        # absolute within a slot, even when loading a single layer.
        tile_bytes = 2048  # kTileLanes * kTileUnroll * sizeof(uint4)
        ptrs = [source.data_ptr() for source in sources]
        table = []
        for part, layer, d, h, length in sorted(layout.pieces(), key=lambda p: p[1]):
            source = part * num_layers + layer
            for offset in range(0, length, tile_bytes):
                vectors = min(tile_bytes, length - offset) // 16
                table.append(
                    (ptrs[source] + d + offset, strides[source], h + offset, vectors)
                )
        self.page_unified_layout = layout
        self._tiles = torch.tensor(
            table, dtype=torch.uint64, device=self._buffer_device
        ).reshape(-1, 4)
        self._layer_tiles = self._tiles.chunk(num_layers, dim=0) if num_layers else ()

    def _transfer_tiles(
        self, host_indices, device_indices, *, layer_id, to_host, io_backend
    ) -> None:
        if io_backend != "kernel":
            raise NotImplementedError(
                f"page_unified Mamba state needs io_backend kernel, not {io_backend}."
            )
        if device_indices.numel() == 0:
            return
        tiles = self._tiles if layer_id is None else self._layer_tiles[layer_id]
        device = tiles.device
        transfer_mamba_tiles(
            tiles=tiles,
            host=self.unified_buffer,
            host_indices=host_indices.to(device, torch.int64, non_blocking=True),
            device_indices=device_indices.to(device, torch.int64, non_blocking=True),
            to_host=to_host,
        )

    def init_kv_buffer(self):
        _host_alloc = ALLOC_MEMORY_FUNCS[self._buffer_device.type]

        def alloc_func(dims, *, dtype, device, pin_memory, allocator):
            # conv-only linear attention has no ssm state: mmap can't map the
            # 0-element temporal buffer, so hand back a plain empty tensor.
            if np.prod(dims) == 0:
                return torch.empty(dims, dtype=dtype, device=device)
            return _host_alloc(
                dims,
                dtype=dtype,
                device=device,
                pin_memory=pin_memory,
                allocator=allocator,
                registration_granularity_bytes=(
                    int(np.prod(dims[1:])) * dtype.itemsize
                ),
            )

        if self.layout == "page_unified":
            # One byte row per slot, in MambaPageUnifiedLayout order.
            self.unified_buffer = alloc_func(
                (self.size, self.page_unified_layout.bytes_per_page),
                dtype=torch.uint8,
                device=self.device,
                pin_memory=self.pin_memory,
                allocator=self.allocator,
            )
            self.temporal_buffer = None
            self.conv_buffer = []
            return [self.unified_buffer]
        if self.layout in ["page_first", "page_first_direct"]:
            # page-first: (page_num, num_layers, 1, *shape) — per-page data is contiguous
            temporal_dims = (
                self.size,
                self.num_mamba_layers,
                1,
            ) + self.temporal_state_shape
            self.temporal_buffer = alloc_func(
                temporal_dims,
                dtype=self.temporal_dtype,
                device=self.device,
                pin_memory=self.pin_memory,
                allocator=self.allocator,
            )
            self.conv_buffer = []
            for conv_shape in self.conv_state_shapes:
                conv_dims = (self.size, self.num_mamba_layers, 1) + conv_shape
                self.conv_buffer.append(
                    alloc_func(
                        conv_dims,
                        dtype=self.conv_dtype,
                        device=self.device,
                        pin_memory=self.pin_memory,
                        allocator=self.allocator,
                    )
                )
        else:
            # layer-first: (num_layers, size, *shape)
            temporal_dims = (
                self.num_mamba_layers,
                self.size,
            ) + self.temporal_state_shape
            self.temporal_buffer = alloc_func(
                temporal_dims,
                dtype=self.temporal_dtype,
                device=self.device,
                pin_memory=self.pin_memory,
                allocator=self.allocator,
            )
            self.conv_buffer = []
            for conv_shape in self.conv_state_shapes:
                conv_dims = (self.num_mamba_layers, self.size) + conv_shape
                self.conv_buffer.append(
                    alloc_func(
                        conv_dims,
                        dtype=self.conv_dtype,
                        device=self.device,
                        pin_memory=self.pin_memory,
                        allocator=self.allocator,
                    )
                )
        # Side state keeps its own dtype and its own slot axis (axis 0 of the
        # per-layer view the device pool yields).
        self.slot_state_buffers = [
            alloc_func(
                (self.size,) + tuple(state.shape[1:]),
                dtype=state.dtype,
                device=self.device,
                pin_memory=self.pin_memory,
                allocator=self.allocator,
            )
            for state in self.slot_state_device_tensors
        ]
        # destroy() unregisters via kv_buffer; without this list the pinned
        # registrations leak past the buffers' mmap. 0-element buffers
        # (conv-only models' temporal state) were never registered.
        return [
            buf
            for buf in (
                self.temporal_buffer,
                *self.conv_buffer,
                *self.slot_state_buffers,
            )
            if buf.numel() > 0
        ]

    def _init_write_back_staging_buffers(self):
        self.temporal_staging_buffer = None
        self.conv_staging_buffers = [None] * len(self.conv_buffer)
        # Must be True: HostPoolGroup computes can_use_write_back_jit as AND of
        # all pools. When True, start_writing() keeps indices on CPU, which MLA's
        # staged write-back kernel requires. MambaPoolHost's own backup path does
        # not check this flag — it routes by layout + io_backend instead.
        self.can_use_write_back_jit = True
        self._temporal_can_use_jit = False
        self._conv_can_use_jit = [False] * len(self.conv_buffer)

    def get_hybrid_pool_buffer(self):
        # Expose all mamba host tensors that need Mooncake buffer registration.
        if self.layout == "page_unified":
            return [self.unified_buffer]
        return [self.temporal_buffer, *self.conv_buffer, *self.slot_state_buffers]

    def _iter_page_tensors(self, index: int):
        if self.layout == "page_unified":
            yield self.unified_buffer[index]
            return
        if self.layout in ["page_first", "page_first_direct"]:
            yield self.temporal_buffer[index]
            for conv_buf in self.conv_buffer:
                yield conv_buf[index]
        else:
            yield self.temporal_buffer[:, index : index + self.page_size]
            for conv_buf in self.conv_buffer:
                yield conv_buf[:, index : index + self.page_size]
        for state_buf in self.slot_state_buffers:
            yield state_buf[index : index + self.page_size]

    @staticmethod
    def _flatten_tensor_bytes(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.contiguous().view(torch.uint8).reshape(-1)

    @synchronized
    def clear(self):
        self.free_slots = torch.arange(self.size, dtype=torch.int64)
        self.release_slots = []
        self.num_release_slots = 0

    def available_size(self):
        return len(self.free_slots) + self.num_release_slots

    @synchronized
    def alloc(self, need_size: int) -> Optional[torch.Tensor]:
        assert need_size % self.page_size == 0, (
            "The requested size should be a multiple of the page size."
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
        indices_cpu = indices.cpu()
        if indices_cpu.numel() == 0:
            return 0

        self.release_slots.append(indices_cpu)
        self.num_release_slots += len(indices_cpu)
        return len(indices)

    def get_size_per_token(self):
        conv_total_size = sum(
            conv_elem_size * self.conv_dtype.itemsize
            for conv_elem_size in self.conv_state_elem_sizes
        )
        temporal_size = self.temporal_state_elem_size * self.temporal_dtype.itemsize
        # Side-state rows are per-slot, not per-layer: each entry is already a
        # single layer's view, so its own row size is added once.
        side_size = sum(
            state[0].numel() * state.element_size()
            for state in self.slot_state_device_tensors
        )
        return (conv_total_size + temporal_size) * self.num_mamba_layers + side_size

    def get_ksize_per_token(self):
        return self.get_size_per_token()

    def get_mapping_lengths(self) -> list[int]:
        if self.page_unified_layout is not None:
            return [self.size * self.page_unified_layout.bytes_per_page]
        token_layer_bytes = self.size * self.num_mamba_layers
        return [
            token_layer_bytes
            * self.temporal_state_elem_size
            * self.temporal_dtype.itemsize,
            *(
                token_layer_bytes * elem_size * self.conv_dtype.itemsize
                for elem_size in self.conv_state_elem_sizes
            ),
            *(
                self.size * state[0].numel() * state.element_size()
                for state in self.slot_state_device_tensors
            ),
        ]

    @staticmethod
    def _item_size_per_index(tensor: torch.Tensor) -> int:
        if tensor.shape[0] == 0:
            return 0
        return int(tensor[0].numel() * tensor.element_size())

    @staticmethod
    def _slots_are_strided(tensor: torch.Tensor) -> bool:
        """Whether slot stride differs from the slot size transfer kernels expect."""
        return (
            tensor.dim() >= 1
            and tensor.shape[0] > 0
            and tensor.stride(0) != tensor[0].numel()
        )

    @staticmethod
    def _copy_tensor_pf_lf(
        src: torch.Tensor,
        dst: torch.Tensor,
        src_indices: torch.Tensor,
        dst_indices: torch.Tensor,
        layer_id: int,
        num_layers: int,
        io_backend: str,
    ) -> None:
        if src_indices.numel() == 0:
            return
        if MambaPoolHost._slots_are_strided(dst):
            # Transfer into contiguous staging, then scatter into the strided view.
            staged = torch.empty(
                (dst_indices.numel(), *dst.shape[1:]),
                dtype=dst.dtype,
                device=dst.device,
            )
            MambaPoolHost._copy_tensor_pf_lf(
                src,
                staged,
                src_indices,
                torch.arange(staged.shape[0], device=staged.device),
                layer_id,
                num_layers,
                io_backend,
            )
            dst.index_copy_(0, dst_indices.to(dst.device), staged)
            return
        if io_backend == "kernel":
            item_size = MambaPoolHost._item_size_per_index(dst)
            # The Mamba transfer kernel wants both index tensors on the device;
            # host_indices may be on CPU (kept there by start_writing when
            # can_use_write_back_jit is True on the HostPoolGroup).
            if src_indices.device != dst_indices.device:
                src_indices = src_indices.to(dst_indices.device, non_blocking=True)
            transfer_kv_mamba_pf_lf(
                src=src,
                dst=dst,
                src_indices=src_indices,
                dst_indices=dst_indices,
                layer_id=layer_id,
                item_size=item_size,
                src_layout_dim=item_size * num_layers,
            )
        elif io_backend == "direct":
            transfer_kv_per_layer_direct_pf_lf(
                src_ptrs=[src],
                dst_ptrs=[dst],
                src_indices=src_indices,
                dst_indices=dst_indices,
                layer_id=layer_id,
                page_size=1,
            )
        elif io_backend == "kernel_ascend":
            # Keep the indices host-resident: the AIV backend validates them
            # on the CPU without an NPU-to-CPU sync and uploads them with the
            # submission. auto selects the fused AIV kernel (the host pool is
            # DVA-registered via the npu_host_memory backend and each batch
            # writes a destination slot at most once); aclrt remains an
            # explicit fallback.
            src_indices = src_indices.to(dtype=torch.int64)
            dst_indices = dst_indices.to(dtype=torch.int64)
            transfer_kv_per_layer_direct_pf_lf(
                src=src,
                dst=dst,
                src_indices=src_indices,
                dst_indices=dst_indices,
                layer_id=layer_id,
                impl="auto",
            )
        else:
            raise ValueError(f"Unsupported io_backend: {io_backend}")

    @staticmethod
    def _copy_tensor_all_layers_lf_pf(
        src_layers: torch.Tensor | Sequence[torch.Tensor],
        dst: torch.Tensor,
        src_indices: torch.Tensor,
        dst_indices: torch.Tensor,
        num_layers: int,
        io_backend: str,
        src_ptrs: torch.Tensor,
        staging: Optional[torch.Tensor] = None,
        can_use_jit: bool = False,
    ) -> None:
        if src_indices.numel() == 0:
            return
        if (
            _use_xpu_mamba_ops
            and io_backend == "kernel"
            and (
                not isinstance(src_layers, torch.Tensor)
                or MambaPoolHost._slots_are_strided(src_layers[0])
            )
        ):
            # The XPU op takes one contiguous layer-first tensor; draft layers are
            # separate allocations and unified slots strided, so stack in chunks.
            first = src_layers[0]
            src_indices = src_indices.to(first.device)
            layer_count = len(src_layers)
            slot_numel = first[0].numel()
            slot_bytes = layer_count * MambaPoolHost._item_size_per_index(first)
            chunk = min(
                src_indices.numel(),
                max(1, _XPU_STACK_CHUNK_BYTES // max(1, slot_bytes)),
            )
            # Reused by every chunk: a chunk's gather queues behind the previous
            # chunk's kernel on the same stream, so peak stays at one chunk.
            buffer = torch.empty(
                layer_count * chunk * slot_numel, dtype=first.dtype, device=first.device
            )
            for start in range(0, src_indices.numel(), chunk):
                chunk_indices = src_indices[start : start + chunk]
                n = chunk_indices.numel()
                stacked = buffer[: layer_count * n * slot_numel].view(
                    layer_count, n, *first.shape[1:]
                )
                for i, layer in enumerate(src_layers):
                    torch.index_select(layer, 0, chunk_indices, out=stacked[i])
                MambaPoolHost._copy_tensor_all_layers_lf_pf(
                    stacked,
                    dst,
                    torch.arange(n, device=stacked.device),
                    dst_indices[start : start + chunk],
                    num_layers,
                    io_backend,
                    src_ptrs,
                    staging=staging,
                    can_use_jit=can_use_jit,
                )
            return
        if MambaPoolHost._slots_are_strided(src_layers[0]):
            # Stage contiguous slots per layer and pass the staging buffer's pointers.
            staged = torch.stack(
                [
                    src_layers[i].index_select(0, src_indices.to(src_layers.device))
                    for i in range(num_layers)
                ]
            )
            staged_ptrs = torch.tensor(
                [staged[i].data_ptr() for i in range(num_layers)],
                dtype=torch.uint64,
                device=staged.device,
            )
            MambaPoolHost._copy_tensor_all_layers_lf_pf(
                staged,
                dst,
                torch.arange(staged.shape[1], device=staged.device),
                dst_indices,
                num_layers,
                io_backend,
                staged_ptrs,
                staging=staging,
                can_use_jit=can_use_jit,
            )
            return
        if io_backend == "kernel":
            item_size = MambaPoolHost._item_size_per_index(src_layers[0])
            if _use_xpu_mamba_ops:
                transfer_kv_mamba_lf_pf(
                    src_layers=src_layers,
                    dst=dst,
                    src_indices=src_indices,
                    dst_indices=dst_indices,
                    item_size=item_size,
                    dst_layout_dim=item_size * num_layers,
                    num_layers=num_layers,
                )
                return
            transfer_kv_mamba_lf_pf(
                src_ptrs=src_ptrs,
                dst=dst,
                src_indices=src_indices,
                dst_indices=dst_indices,
                item_size=item_size,
                dst_layout_dim=item_size * num_layers,
                num_layers=num_layers,
            )
        elif io_backend == "direct":
            src_ptrs = [src_layers[i] for i in range(num_layers)]
            transfer_kv_all_layer_direct_lf_pf(
                src_ptrs=src_ptrs,
                dst_ptrs=[dst],
                src_indices=src_indices,
                dst_indices=dst_indices,
                page_size=1,
            )
        elif io_backend == "kernel_ascend":
            if isinstance(src_layers, torch.Tensor):
                device_states, host_states = [src_layers], [dst]
            else:
                # One component per layer; the AIV backend splits component
                # lists larger than its per-submission limit across
                # consecutive submissions.
                device_states = [layer.unsqueeze(0) for layer in src_layers]
                host_states = [dst.narrow(1, i, 1) for i in range(len(src_layers))]
            # Keep the indices host-resident: the AIV backend validates them
            # on the CPU without an NPU-to-CPU sync and uploads them with the
            # submission. auto selects the fused AIV kernel; aclrt remains an
            # explicit fallback.
            src_indices = src_indices.to(dtype=torch.int64)
            dst_indices = dst_indices.to(dtype=torch.int64)
            transfer_kv_all_layer_direct_lf_pf(
                device_states=device_states,
                host_states=host_states,
                device_indices=src_indices,
                host_indices=dst_indices,
                impl="auto",
            )
        else:
            raise ValueError(f"Unsupported io_backend: {io_backend}")

    def load_to_device_per_layer(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend="kernel",
        *,
        is_draft: bool = False,
    ):
        if self.page_unified_layout is not None:
            self._transfer_tiles(
                host_indices,
                device_indices,
                layer_id=layer_id,
                to_host=False,
                io_backend=io_backend,
            )
            return
        temporal_layers = (
            self.temporal_device_layers
            if self.mtp_draft_buffer_infos
            else self.buffer_info.temporal
        )
        conv_layers = (
            self.conv_device_layers
            if self.mtp_draft_buffer_infos
            else self.buffer_info.conv
        )

        # Side state is not per-layer, so it rides on the first layer's call --
        # before that layer's completion event, which is what every reader of a
        # restored slot waits on.
        if layer_id == 0:
            self._transfer_slot_states(
                host_indices, device_indices, to_device=True, io_backend=io_backend
            )
        # no ssm state on conv-only models: nothing to transfer
        if self.temporal_state_elem_size > 0:
            self._copy_tensor_pf_lf(
                src=self.temporal_buffer,
                dst=temporal_layers[layer_id],
                src_indices=host_indices,
                dst_indices=device_indices,
                layer_id=layer_id,
                num_layers=self.num_mamba_layers,
                io_backend=io_backend,
            )
        for conv_idx in range(len(self.conv_state_shapes)):
            self._copy_tensor_pf_lf(
                src=self.conv_buffer[conv_idx],
                dst=conv_layers[conv_idx][layer_id],
                src_indices=host_indices,
                dst_indices=device_indices,
                layer_id=layer_id,
                num_layers=self.num_mamba_layers,
                io_backend=io_backend,
            )

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend="kernel"
    ):
        if self.page_unified_layout is not None:
            self._transfer_tiles(
                host_indices,
                device_indices,
                layer_id=None,
                to_host=True,
                io_backend=io_backend,
            )
            return
        temporal_layers = (
            self.temporal_device_layers
            if self.mtp_draft_buffer_infos
            else self.buffer_info.temporal
        )
        conv_layers = (
            self.conv_device_layers
            if self.mtp_draft_buffer_infos
            else self.buffer_info.conv
        )
        if io_backend == "kernel" and host_indices.device != device_indices.device:
            # The mamba JIT kernel wants both index tensors on the device;
            # the staged MHA/MLA write path hands us CPU host indices.
            # Convert once here rather than per conv/temporal tensor.
            host_indices = host_indices.to(device_indices.device, non_blocking=True)
        # no ssm state on conv-only models: a 0-size batched memcpy errors
        if self.temporal_state_elem_size > 0:
            self._copy_tensor_all_layers_lf_pf(
                src_layers=temporal_layers,
                dst=self.temporal_buffer,
                src_indices=device_indices,
                dst_indices=host_indices,
                num_layers=self.num_mamba_layers,
                io_backend=io_backend,
                staging=self.temporal_staging_buffer,
                can_use_jit=self._temporal_can_use_jit,
                src_ptrs=self.temporal_device_ptrs,
            )
        for conv_idx in range(len(self.conv_state_shapes)):
            self._copy_tensor_all_layers_lf_pf(
                src_layers=conv_layers[conv_idx],
                dst=self.conv_buffer[conv_idx],
                src_indices=device_indices,
                dst_indices=host_indices,
                num_layers=self.num_mamba_layers,
                io_backend=io_backend,
                staging=self.conv_staging_buffers[conv_idx],
                can_use_jit=self._conv_can_use_jit[conv_idx],
                src_ptrs=self.conv_device_ptrs[conv_idx],
            )
        self._transfer_slot_states(
            host_indices, device_indices, to_device=False, io_backend=io_backend
        )

    def _init_slot_state_device_ptrs(self):
        self.slot_state_device_ptrs = [
            (
                torch.tensor(
                    [state.data_ptr()], dtype=torch.uint64, device=state.device
                )
                if self._slot_rows_fit_kernel(state, host_buf)
                else None
            )
            for state, host_buf in zip(
                self.slot_state_device_tensors, self.slot_state_buffers
            )
        ]

    def _transfer_slot_states(
        self, host_indices, device_indices, *, to_device, io_backend="kernel"
    ):
        """Copy the registered side-state rows for these slots, one leg or the
        other. With the kernel backend, rows the Mamba transfer kernel can move are
        copied on the current stream, ahead of the completion event that the
        conv/temporal rows of the same slots ride on; any other side state or
        backend takes a blocking copy."""
        if not self.slot_state_device_tensors:
            return
        kernel_indices = None
        for state, host_buf, state_ptr in zip(
            self.slot_state_device_tensors,
            self.slot_state_buffers,
            self.slot_state_device_ptrs or [None] * len(self.slot_state_buffers),
        ):
            if state_ptr is not None and io_backend == "kernel":
                if kernel_indices is None:
                    kernel_indices = [
                        self._kernel_slot_indices(indices, state.device)
                        for indices in (device_indices, host_indices)
                    ]
                dev_idx, host_idx = kernel_indices
                row_bytes = state.stride(0) * state.element_size()
                if to_device:
                    transfer_kv_mamba_pf_lf(
                        src=host_buf,
                        dst=state,
                        src_indices=host_idx,
                        dst_indices=dev_idx,
                        layer_id=0,
                        item_size=row_bytes,
                        src_layout_dim=row_bytes,
                    )
                else:
                    transfer_kv_mamba_lf_pf(
                        src_ptrs=state_ptr,
                        dst=host_buf,
                        src_indices=dev_idx,
                        dst_indices=host_idx,
                        item_size=row_bytes,
                        dst_layout_dim=row_bytes,
                        num_layers=1,
                    )
                continue
            dev_idx = device_indices.reshape(-1).to(
                device=state.device, dtype=torch.long
            )
            host_idx = host_indices.reshape(-1).to(
                device=host_buf.device, dtype=torch.long
            )
            if to_device:
                values = host_buf.index_select(0, host_idx)
                state.index_copy_(0, dev_idx, values.to(state.device))
            else:
                values = state.index_select(0, dev_idx)
                host_buf.index_copy_(0, host_idx, values.to(host_buf.device))

    @staticmethod
    def _slot_rows_fit_kernel(state: torch.Tensor, host_buf: torch.Tensor) -> bool:
        # The kernel moves whole 16-byte words between contiguous rows; the host
        # buffer must be pinned so the device can address it.
        row_bytes = state.stride(0) * state.element_size()
        return (
            _is_cuda
            and state.is_cuda
            and state.is_contiguous()
            and host_buf.is_contiguous()
            and host_buf.is_pinned()
            and host_buf.dtype == state.dtype
            and host_buf.shape[1:] == state.shape[1:]
            and row_bytes > 0
            and row_bytes % 16 == 0
            and state.data_ptr() % 16 == 0
            and host_buf.data_ptr() % 16 == 0
        )

    @staticmethod
    def _kernel_slot_indices(indices: torch.Tensor, device) -> torch.Tensor:
        indices = indices.reshape(-1).to(dtype=torch.int64)
        if indices.device.type == "cpu":
            # A pageable H2D copy can wait on the stream's queued work; pinned does not.
            indices = indices.pin_memory()
        return indices.to(device=device, non_blocking=True)

    def get_data_page(self, index, flat: bool = True) -> torch.Tensor:
        if self.layout == "page_unified":
            return self.unified_buffer[index]
        data_page = torch.cat(
            [
                self._flatten_tensor_bytes(tensor)
                for tensor in self._iter_page_tensors(index)
            ]
        )
        return data_page.flatten() if flat else data_page

    def get_dummy_flat_data_page(self) -> torch.Tensor:
        return torch.zeros(
            self.page_size * self.size_per_token,
            dtype=torch.uint8,
            device=self.device,
            pin_memory=self.pin_memory,
        )

    def set_from_flat_data_page(
        self,
        index: int,
        data_page: torch.Tensor,
    ) -> None:
        flat_bytes = data_page.contiguous().view(torch.uint8).reshape(-1)
        expected = self.page_size * self.size_per_token
        if self.slot_state_device_tensors and flat_bytes.numel() != expected:
            # A page stored by a build without the side state is shorter; say so
            # instead of failing inside a reshape halfway through the restore.
            raise ValueError(
                f"Mamba state page has {flat_bytes.numel()} bytes, expected "
                f"{expected}: the page predates registered slot side states."
            )
        start = 0
        for tensor in self._iter_page_tensors(index):
            num_bytes = tensor.numel() * tensor.element_size()
            tensor_bytes = flat_bytes[start : start + num_bytes]
            start += num_bytes
            if tensor_bytes.storage_offset() % tensor.element_size():
                # With side state the page holds components of different element
                # sizes, so a later component can begin at a byte offset its own
                # dtype cannot be viewed at. A contiguous copy re-bases it at 0.
                tensor_bytes = tensor_bytes.clone()
            restored = tensor_bytes.view(dtype=tensor.dtype).reshape(tensor.shape)
            tensor.copy_(restored)

    def get_page_buffer_meta(self, indices):
        """Meta data for zero-copy storage I/O.

        Only page-first layouts are supported for mamba storage zero-copy because
        each page slot in temporal/conv buffers is directly addressable.
        """
        if self.slot_state_device_tensors:
            raise NotImplementedError(
                "Mamba storage zero-copy does not carry registered slot side "
                "states; use a whole-page storage backend."
            )
        assert len(indices) % self.page_size == 0
        if self.layout not in ["page_first", "page_first_direct"]:
            raise ValueError(
                f"Mamba storage zero-copy requires page_first layout, got {self.layout}"
            )
        indices = indices.tolist()
        ptr_list = []
        element_size_list = []

        # Compute base pointers once; each page pointer is offset from these bases.
        temporal_base_ptr = self.temporal_buffer.data_ptr()
        conv_base_ptrs = [buf.data_ptr() for buf in self.conv_buffer]
        # Component sizes are constant across pages, so precompute once as well.
        temporal_element_size = (
            self.page_size
            * self.num_mamba_layers
            * self.temporal_dtype.itemsize
            * self.temporal_state_elem_size
        )
        conv_element_sizes = [
            (
                self.page_size
                * self.num_mamba_layers
                * self.conv_dtype.itemsize
                * self.conv_state_elem_sizes[i]
            )
            for i in range(len(self.conv_state_shapes))
        ]

        for i in range(0, len(indices), self.page_size):
            # Emit component pointers in stable order: temporal first (dropped
            # for conv-only models with no ssm state), then conv_0..conv_n.
            # _get_hybrid_page_component_keys drops the temporal key under the
            # same condition, keeping keys and buffers aligned.
            if self.temporal_state_elem_size > 0:
                temporal_ptr = (
                    temporal_base_ptr
                    + indices[i]
                    * self.num_mamba_layers
                    * self.temporal_state_elem_size
                    * self.temporal_dtype.itemsize
                )
                ptr_list.append(temporal_ptr)
                element_size_list.append(temporal_element_size)
            for j in range(len(self.conv_buffer)):
                conv_ptr = (
                    conv_base_ptrs[j]
                    + indices[i]
                    * self.num_mamba_layers
                    * self.conv_state_elem_sizes[j]
                    * self.conv_dtype.itemsize
                )
                ptr_list.append(conv_ptr)
                element_size_list.append(conv_element_sizes[j])
        return ptr_list, element_size_list

    def is_stride_page_aligned(self, page_size_bytes: int = 4096) -> bool:
        if self.slot_state_device_tensors:
            # Side-state rows are a second, differently-strided buffer: a page is
            # no longer one contiguous slice, so no zero-copy claim is made.
            return False
        if self.layout not in ["page_first", "page_first_direct"]:
            return False
        temporal_stride = (
            self.num_mamba_layers
            * self.temporal_state_elem_size
            * self.temporal_dtype.itemsize
        )
        if self.temporal_buffer.data_ptr() % page_size_bytes != 0:
            return False
        if temporal_stride % page_size_bytes != 0:
            return False
        for buf, elem_size in zip(self.conv_buffer, self.conv_state_elem_sizes):
            conv_stride = self.num_mamba_layers * elem_size * self.conv_dtype.itemsize
            if buf.data_ptr() % page_size_bytes != 0:
                return False
            if conv_stride % page_size_bytes != 0:
                return False
        return True
