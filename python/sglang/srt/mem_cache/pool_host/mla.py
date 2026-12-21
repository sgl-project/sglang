from __future__ import annotations

import logging
from typing import Optional, Sequence

import msgspec
import torch

from sglang.kernels.ops.kvcache.hicache import (
    can_use_hicache_jit_kernel,
    can_use_write_back_jit_kernel,
)
from sglang.kernels.ops.kvcache.hicache import (
    transfer_hicache_all_layer_mla as jit_transfer_hicache_all_layer_mla,
)
from sglang.kernels.ops.kvcache.hicache import (
    transfer_hicache_all_layer_mla_staged_lf_page_unified as jit_transfer_hicache_all_layer_mla_staged_lf_page_unified,
)
from sglang.kernels.ops.kvcache.hicache import (
    transfer_hicache_all_layer_mla_staged_lf_pf as jit_transfer_hicache_all_layer_mla_staged_lf_pf,
)
from sglang.kernels.ops.kvcache.hicache import (
    transfer_hicache_one_layer_mla as jit_transfer_hicache_one_layer_mla,
)
from sglang.kernels.ops.kvcache.hicache import (
    transfer_hicache_one_layer_mla_page_unified_lf as jit_transfer_hicache_one_layer_mla_page_unified_lf,
)
from sglang.srt.layers.dcp.layout import maybe_dcp_kernel_indices
from sglang.srt.mem_cache.device_pool_info import MLABufferInfo, MLASplitBuffers
from sglang.srt.mem_cache.pool_host._kvcacheio import (
    MLA_KVCACHEIO_OPS,
    require_kvcacheio_ops,
)
from sglang.srt.mem_cache.pool_host.base import (
    _WRITE_BACK_STAGING_PAGE_CHUNK,
    HostKVCache,
)
from sglang.srt.mem_cache.pool_host.common import (
    ALLOC_MEMORY_FUNCS,
    make_kernel_ptr_table,
)
from sglang.srt.mem_cache.pool_host.hisparse import HiSparseHostPoolMixin
from sglang.srt.mem_cache.pool_host.npu_memfabric import (
    alloc_with_memfabric,
    ascendc_io_enabled,
    ensure_memfabric_capacity,
    memfabric_host_memory_enabled,
    to_device_no_sync,
    track_pinned_staging,
)
from sglang.srt.mem_cache.pool_host.page_unified import PageUnifiedLayout
from sglang.srt.mem_cache.pool_host.pagewise_l2 import (
    chunk_pages,
    copy_page_runs_to_stage,
    copy_stage_to_host_pages,
    layer_runs,
    pagewise_enabled,
)
from sglang.srt.platforms import current_platform
from sglang.srt.utils import is_cuda, is_hip, is_mps, is_npu, is_xpu

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_npu = is_npu()
_is_xpu = is_xpu()
_is_mps = is_mps()
_HAS_TRITON = False
if _is_cuda:
    try:
        import triton
        import triton.language as tl

        _HAS_TRITON = True
    except ImportError:
        pass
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
    from sgl_kernel_npu.kvcacheio import TransferDirection, transfer_kv_dim_exchange

logger = logging.getLogger(__name__)

if _HAS_TRITON:

    @triton.jit
    def _mla_paged_stage_transfer_i64_kernel(
        stage_ptr,
        dev_ptrs_ptr,
        idx_ptr,
        n_tokens,
        stage_page_stride,
        stage_layer_stride,
        stage_tok_stride,
        dev_row_stride,
        PAGE_SIZE: tl.constexpr,
        ROW_ELEMS: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
        IS_LOAD: tl.constexpr,
    ):
        """Fused multi-layer scatter (IS_LOAD=True: stage -> device KV buffers) or
        gather (IS_LOAD=False: device KV buffers -> stage) for page-major staging
        tensor [n_pages, nseg, page_size, row_i64] in a single kernel launch."""
        pid_t = tl.program_id(0)
        pid_l = tl.program_id(1)

        t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        t_valid = t < n_tokens
        t64 = t.to(tl.int64)
        page = t64 // PAGE_SIZE
        off_in_page = t64 % PAGE_SIZE

        dev_row = tl.load(idx_ptr + t64, mask=t_valid, other=0).to(tl.int64)
        dev_base = tl.load(dev_ptrs_ptr + pid_l).to(tl.pointer_type(tl.int64))

        stage_row_base = (
            page * stage_page_stride
            + pid_l.to(tl.int64) * stage_layer_stride
            + off_in_page * stage_tok_stride
        )
        dev_row_base = dev_row * dev_row_stride

        for c_start in tl.static_range(0, ROW_ELEMS, BLOCK_C):
            c = c_start + tl.arange(0, BLOCK_C)
            c_valid = c < ROW_ELEMS
            mask = t_valid[:, None] & c_valid[None, :]
            c64 = c.to(tl.int64)
            if IS_LOAD:
                vals = tl.load(
                    stage_ptr + stage_row_base[:, None] + c64[None, :],
                    mask=mask,
                    other=0,
                )
                tl.store(
                    dev_base + dev_row_base[:, None] + c64[None, :],
                    vals,
                    mask=mask,
                )
            else:
                vals = tl.load(
                    dev_base + dev_row_base[:, None] + c64[None, :],
                    mask=mask,
                    other=0,
                )
                tl.store(
                    stage_ptr + stage_row_base[:, None] + c64[None, :],
                    vals,
                    mask=mask,
                )


class MLAHostAllocation(msgspec.Struct, frozen=True, kw_only=True):
    """Allocator-only geometry; it carries no device buffers or transfer promise."""

    dtype: torch.dtype
    kv_lora_rank: int
    qk_rope_head_dim: int
    kv_cache_dim: int
    size_per_token: int
    draft_layer_num: int = 0
    packed_fp8: bool = False


class MLATokenToKVPoolHost(HiSparseHostPoolMixin, HostKVCache):
    """Host mirror built by the assembler or HiSparse from captured MLA buffers.

    Capacity and reserved CP rows remain caller policy. Transfer methods retain
    the shared HostKVCache signature but use the captured tensors and slot map.
    """

    def __init__(
        self,
        buffer_info: MLABufferInfo | MLAHostAllocation,
        host_to_device_ratio: float,
        host_size: int,
        page_size: int,
        layout: str,
        pin_memory: bool = True,
        device: str = "cpu",
        allocator_type: str = "default",
        override_kv_cache_dim: Optional[int] = None,
        draft_buffer_infos: Sequence[MLABufferInfo] = (),
        dcp_size: int = 1,
        dcp_rank: int = 0,
        *,
        device_capacity_tokens: int,
        start_layer: int,
        end_layer: int,
        target_layer_num: int,
        layer_shard_enabled: bool = False,
        pool_label: str = "kv",
        write_back_staging: torch.Tensor | None = None,
        page_unified_layout: PageUnifiedLayout | None = None,
        host_token_capacity: int | None = None,
    ):
        self._is_dummy = isinstance(buffer_info, MLAHostAllocation)
        self.override_kv_cache_dim = override_kv_cache_dim
        if _is_xpu and not self._is_dummy:
            require_kvcacheio_ops(
                pool=type(self).__name__, layout=layout, ops=self._kvcacheio_ops
            )
        self.dtype = buffer_info.dtype
        self.layout = layout
        self.page_unified_layout = page_unified_layout
        self.kv_lora_rank = buffer_info.kv_lora_rank
        self.qk_rope_head_dim = buffer_info.qk_rope_head_dim
        # Existing builders explicitly resolve packed row width before construction.
        self.kv_cache_dim = override_kv_cache_dim or (
            buffer_info.kv_cache_dim
            if self._is_dummy
            else self.kv_lora_rank + self.qk_rope_head_dim
        )
        self.dsa_kv_cache_store_fp8 = buffer_info.packed_fp8
        self.target_layer_num = target_layer_num
        self.layer_num = target_layer_num + (
            buffer_info.draft_layer_num if self._is_dummy else len(draft_buffer_infos)
        )
        self._layer_shard_enabled = layer_shard_enabled
        self._native_buffers = None
        if self._is_dummy:
            if draft_buffer_infos:
                raise ValueError(
                    "Allocator-only MLA does not accept physical draft buffers"
                )
            self._size_per_token = buffer_info.size_per_token
        else:
            infos = (buffer_info, *draft_buffer_infos)
            for index, info in enumerate(infos):
                info.validate()
                if info.scales is not None:
                    role = "target" if index == 0 else f"draft[{index - 1}]"
                    raise ValueError(
                        f"MLA host cache does not support {role} FP4 KV: "
                        "packed payload and separate block scales cannot be restored"
                    )
                if index and (
                    (info.kv_cache_dim, info.dtype)
                    != (buffer_info.kv_cache_dim, buffer_info.dtype)
                    or type(info.buffers) is not type(buffer_info.buffers)
                ):
                    raise ValueError(
                        f"packed draft KV row {(info.kv_cache_dim, info.dtype)} differs "
                        f"from target KV row {(buffer_info.kv_cache_dim, buffer_info.dtype)}"
                    )
                if index and len(info.layer_indices) != 1:
                    raise ValueError(
                        f"MLA packed draft[{index - 1}] must contain one layer, got {info.layer_indices}"
                    )
            self._transfer_device = buffer_info.device
            self._device_layer_num = buffer_info.device_layer_num
            self._target_layer_indices = buffer_info.layer_indices
            self._draft_layer_num = len(draft_buffer_infos)
            slots = (
                *buffer_info.layer_indices,
                *range(
                    self._device_layer_num,
                    self._device_layer_num + self._draft_layer_num,
                ),
            )
            self._buffer_index_by_layer = {layer: i for i, layer in enumerate(slots)}
            self._host_layer_by_controller = dict(
                zip(buffer_info.layer_indices, range(len(buffer_info.layer_indices)))
            )
            self._host_layer_by_controller.update(
                {
                    self._device_layer_num + i: target_layer_num + i
                    for i in range(self._draft_layer_num)
                }
            )
            self._size_per_token = (
                self.kv_cache_dim * self.dtype.itemsize * self.layer_num
            )
            if isinstance(buffer_info.buffers, MLASplitBuffers):
                self._native_buffers = buffer_info.buffers
                self._native_infos = infos
                native = self._native_buffers
                index_layers = len(native.index_layer_indices)
                if layout == "page_first_kv_split" and native.index_k is not None:
                    self._size_per_token += (
                        native.index_width * self.dtype.itemsize * index_layers
                    )
                    if native.index_scales is not None:
                        self._size_per_token += 4 * index_layers
                self.device_kv_buffers = ()
                self.device_data_ptrs = None
            else:
                self.device_kv_buffers = tuple(
                    tensor for info in infos for tensor in info.buffers
                )
                self.device_data_ptrs = (
                    torch.cat([info.data_ptrs for info in infos])
                    if draft_buffer_infos
                    else buffer_info.data_ptrs
                )
        super().__init__(
            dtype=self.dtype,
            device_capacity_tokens=device_capacity_tokens,
            size_per_token=self.get_size_per_token(),
            start_layer=start_layer,
            end_layer=end_layer,
            host_to_device_ratio=host_to_device_ratio,
            host_size=host_size,
            page_size=page_size,
            layout=layout,
            pin_memory=pin_memory,
            device=device,
            allocator_type=allocator_type,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
            pool_label=pool_label,
            host_token_capacity=host_token_capacity,
            is_dummy=self._is_dummy,
        )
        if self._is_dummy:
            self.token_stride_size = self.kv_cache_dim * self.dtype.itemsize
            self.layout_dim = self.token_stride_size * self.layer_num
            self.can_use_jit = False
            self.staging_page_capacity = 0
            self.staging_token_capacity = 0
            self.staging_buffer = None
            self.kv_buffer = None
            self.data_refs = None
            self.data_ptrs = None
            logger.info(
                "MLATokenToKVPoolHost dummy mode: allocator-only, size=%d tokens, "
                "saving %.2f GB host memory",
                self.size,
                self.size * self.size_per_token / 1e9,
            )
            return

        self._initialize_transfer_views(write_back_staging)

    def _initialize_transfer_views(self, write_back_staging=None) -> None:
        # The JIT HiCache kernels also build with hipcc (ROCm): the PTX-only
        # helpers in hicache.cuh are guarded by USE_ROCM and the staged
        # write-back kernel has a ROCm path, so enable them on HIP too. This
        # keeps the ROCm write-back path consistent with CUDA.
        self.can_use_jit = (_is_cuda or _is_hip) and can_use_hicache_jit_kernel(
            page_size=self.page_size,
            element_size=self.kv_cache_dim * self.dtype.itemsize,
        )

        if self.layout == "page_unified":
            # Transfers address the fused page buffer directly.
            self.data_refs = []
        elif self.layout in ("page_first", "page_first_kv_split"):
            # Transpose [page, layer, ...] -> [layer, page, ...] to get per-layer views
            # This swaps strides without copying data.  For page_first_kv_split,
            # kv_buffer is the k_buffer with the same page-major dims.
            transposed = self.kv_buffer.transpose(0, 1)
            self.data_refs = [transposed[i] for i in range(self.layer_num)]
        else:
            self.data_refs = [self.kv_buffer[i] for i in range(self.layer_num)]
        self.data_ptrs = (
            make_kernel_ptr_table(
                self.data_refs,
                self._transfer_device,
                host_memory_registered=self.pin_memory,
            )
            if self.data_refs
            else None
        )
        if self._native_buffers is None:
            self._init_device_row_stride(self.device_kv_buffers)
        self._init_pagewise_dev_ptrs()
        self._init_write_back_staging_buffers(write_back_staging)

    def _init_pagewise_dev_ptrs(self) -> None:
        self._host_layer_dev_ptrs = None
        self._host_layer_dev_bufs = None
        self._host_layer_dev_ptrs_aligned8 = False
        if (
            not _is_cuda
            or self._is_dummy
            or self._layer_shard_enabled
            or self._native_buffers is not None
            or not self.device_kv_buffers
            or len(self.device_kv_buffers) != self.layer_num
        ):
            return
        ptrs = [0] * self.layer_num
        bufs = [None] * self.layer_num
        seen = 0
        for ctrl_layer, host_layer in self._host_layer_by_controller.items():
            buf_idx = self._buffer_index_by_layer[ctrl_layer]
            buf = self.device_kv_buffers[buf_idx]
            ptrs[host_layer] = buf.data_ptr()
            bufs[host_layer] = buf
            seen += 1
        if seen != self.layer_num or any(p == 0 for p in ptrs):
            return
        self._host_layer_dev_ptrs = torch.tensor(
            ptrs, dtype=torch.int64, device=self._transfer_device
        )
        self._host_layer_dev_bufs = tuple(bufs)
        self._host_layer_dev_ptrs_aligned8 = all(p % 8 == 0 for p in ptrs)

    def get_contiguous_buf_infos(self):
        """Return (data_ptrs, data_lens, item_lens) in the same format as device pool,
        for registering host memory with the disaggregation transfer engine."""
        if self._is_dummy:
            return [], [], []
        if self.layout == "page_unified":
            return (
                [self.kv_buffer.data_ptr()],
                [self.kv_buffer.nbytes],
                [self.page_unified_layout.bytes_per_page],
            )
        data_ptrs = [tensor.data_ptr() for tensor in self.data_refs]
        if self.layout == "page_first_kv_split":
            # data_refs are per-layer views of the k_buffer (page-major), so
            # take the per-layer slab size instead of kv_buffer[i] (a page slab).
            data_lens = [x.nbytes for x in self.data_refs]
        else:
            data_lens = [self.kv_buffer[i].nbytes for i in range(self.layer_num)]
        item_lens = [self.token_stride_size * self.page_size] * self.layer_num
        return data_ptrs, data_lens, item_lens

    def get_size_per_token(self):
        return self._size_per_token

    def get_ksize_per_token(self):
        return self.get_size_per_token()

    def init_kv_buffer(self):
        if self.layout == "layer_first":
            dims = (
                self.layer_num,
                self.size,
                1,
                self.kv_cache_dim,
            )
        elif self.layout == "page_first":
            dims = (
                self.size,
                self.layer_num,
                1,
                self.kv_cache_dim,
            )
        elif self.layout == "page_first_direct":
            dims = (
                self.page_num,
                self.layer_num,
                self.page_size,
                1,
                self.kv_cache_dim,
            )
        elif self.layout == "page_unified":
            # Same bytes as page_first_direct -- MLA is rank-replicated, so the
            # grid never cuts a head axis and there is nothing to permute. It
            # is still its own layout so the L3 namespace, the transfer arms
            # and the MHA side all name one thing.
            self.page_unified_layout = self.page_unified_layout or PageUnifiedLayout(
                page_size=self.page_size,
                layer_num=self.layer_num,
                head_num=1,
                head_group_num=1,
                head_dim=self.kv_cache_dim,
                itemsize=self.dtype.itemsize,
                is_mla=True,
            )
            dims = self.page_unified_layout.page_dims(self.page_num)
        # Ascend-specific: Aligns with NPUMLATokenToKVPool layout
        # Separately allocate k_buffer and v_buffer for easier data transfer.
        elif self.layout == "page_first_kv_split":
            base_dims = (self.page_num, self.layer_num, self.page_size, 1)
            # Indexer buffers only exist for physical Indexer layers, which can
            # be a subset of all layers (e.g. GLM 5.2: 21 of 78).  The device
            # pool packs them as (num_indexer_layers, page, ...); mirror that
            # layer count here so transfer_kv_dim_exchange's layer check
            # (device dim0 == host dim1) holds.
            native = self._native_buffers
            num_indexer_layers = len(native.index_layer_indices)
            indexer_dims = (self.page_num, num_indexer_layers, self.page_size, 1)
            alloc_func = ALLOC_MEMORY_FUNCS[self._transfer_device.type]
            if self.dsa_kv_cache_store_fp8:
                # FP8 DSA packs latent+RoPE+scale into the device k_buffer;
                # mirror the packed width so the 2D memcpy row width matches.
                k_width = native.k_width
            else:
                k_width = self.kv_lora_rank
            if _is_npu and memfabric_host_memory_enabled():
                # Memfabric-mapped host DRAM (single switch): required by the
                # AIV sparse-copy IO path and usable by the legacy memcpy2d
                # path unchanged.  Size the GB-aligned reserve with the
                # combined bytes of all buffers allocated below.
                total_bytes = (
                    self.page_num
                    * self.page_size
                    * self.layer_num
                    * (k_width + self.qk_rope_head_dim)
                    * self.dtype.itemsize
                )
                if native.index_k is not None:
                    total_bytes += (
                        self.page_num
                        * self.page_size
                        * num_indexer_layers
                        * native.index_width
                        * self.dtype.itemsize
                    )
                if native.index_scales is not None:
                    # FP32 scale mirror
                    total_bytes += (
                        self.page_num * self.page_size * num_indexer_layers * 4
                    )
                ensure_memfabric_capacity(total_bytes, torch.npu.current_device())
                alloc_func = alloc_with_memfabric
            self.k_buffer = alloc_func(
                (*base_dims, k_width),
                dtype=self.dtype,
                device=self.device,
                pin_memory=self.pin_memory,
                allocator=self.allocator,
            )
            self.v_buffer = alloc_func(
                (*base_dims, self.qk_rope_head_dim),
                dtype=self.dtype,
                device=self.device,
                pin_memory=self.pin_memory,
                allocator=self.allocator,
            )
            self.index_k_buffer = None
            if native.index_k is not None:
                self.index_k_buffer = alloc_func(
                    (*indexer_dims, native.index_width),
                    dtype=self.dtype,
                    device=self.device,
                    pin_memory=self.pin_memory,
                    allocator=self.allocator,
                )
            # Host-side mirror of the NPU quantized-Indexer FP32 scale cache
            # (see NPUMLATokenToKVPool.index_k_scale_buffer). Only present when
            # the device pool carries one (FP8 DSA + npu_quant_lightning_indexer).
            self.index_k_scale_buffer = None
            if native.index_scales is not None:
                self.index_k_scale_buffer = alloc_func(
                    (*indexer_dims, 1),
                    dtype=torch.float32,
                    device=self.device,
                    pin_memory=self.pin_memory,
                    allocator=self.allocator,
                )
            # Return k_buffer to preserve original kv_buffer and data_refs init logic,
            # though Ascend doesn't use these parameters.
            return self.k_buffer
        else:
            raise ValueError(f"Unsupported layout: {self.layout}")
        self.token_stride_size = self.kv_cache_dim * self.dtype.itemsize
        self.layout_dim = self.token_stride_size * self.layer_num

        alloc_func = ALLOC_MEMORY_FUNCS[self._transfer_device.type]
        buffer = alloc_func(
            dims,
            dtype=self.dtype,
            device=self.device,
            pin_memory=self.pin_memory,
            allocator=self.allocator,
            registration_granularity_bytes=(
                self.page_size * self.layout_dim
                if self.layout in ("page_first", "page_first_direct", "page_unified")
                else None
            ),
        )
        return buffer

    def _init_write_back_staging_buffers(self, write_back_staging=None):
        self.staging_page_capacity = 0
        self.staging_token_capacity = 0
        self.staging_buffer = None
        self.can_use_write_back_jit = False
        if not current_platform.capabilities.hicache_device_kernels:
            return
        if self.layout == "page_unified":
            self._require_packed_device_rows("page_unified staged write-back")
            self._init_page_unified_staging(write_back_staging)
            return
        # The staged kernel reads whole device pages, so it needs packed rows.
        if (
            self.layout != "page_first"
            or self._layer_shard_enabled
            or not self.device_rows_packed
        ):
            return

        # The staged write-back JIT kernel builds with hipcc and has a ROCm
        # path, so enable it on HIP too (consistent with the CUDA path).
        self.can_use_write_back_jit = (
            _is_cuda or _is_hip
        ) and can_use_write_back_jit_kernel(
            element_size=self.kv_cache_dim * self.dtype.itemsize,
        )
        if not self.can_use_write_back_jit:
            return

        self.staging_page_capacity = min(self.page_num, _WRITE_BACK_STAGING_PAGE_CHUNK)
        self.staging_token_capacity = self.staging_page_capacity * self.page_size
        self.staging_buffer = torch.empty(
            (
                self.staging_token_capacity,
                self.layer_num,
                1,
                self.kv_cache_dim,
            ),
            dtype=self.dtype,
            device=self._transfer_device,
        )

    def _indexer_slot_range_for_layer(self, buffers, device_layer_id):
        if not buffers.index_layer_indices or self.index_k_buffer is None:
            return 0, -1
        for slot, layer in enumerate(buffers.index_layer_indices):
            if layer == device_layer_id:
                return slot, 1
        return 0, 0

    def _transfer_ascendc_sparse_copy(
        self,
        buffers,
        host_indices,
        device_indices,
        direction: TransferDirection,
        layer_start: int = 0,
        layer_num: int = -1,
        index_k_layer_start: int = 0,
        index_k_layer_num: int = -1,
    ) -> None:
        """One-shot KV transfer via the Memfabric acc_offload fused AIV kernel.

        Sends a compact metadata array (per-component layout pitches and
        layer ranges) plus the device-resident token indices to the acc_offload
        ``kv_exchange_copy`` kernel, which derives every (page, layer, split)
        block address on the device: no (src, dst, len) entry table is built
        on the host and the indices never round-trip through the CPU, so the
        transfer launch does not synchronize the load stream.

        The layer range arguments restrict the transfer to a single layer
        (per-layer H2D pipelining); the defaults transfer everything (used by
        the one-shot D2H backup path).

        The kernel de-references host pool pointers directly, so the host
        pool must be Memfabric-mapped.
        """
        device = buffers.k.device
        # The kernel reads the token indices directly from device memory.
        # Upload without a stream sync: a plain .to(device) from pageable
        # memory synchronizes the stream and would serialize the pipeline.
        if host_indices.device.type != "npu":
            host_indices = to_device_no_sync(host_indices, device)
        if device_indices.device.type != "npu":
            device_indices = to_device_no_sync(device_indices, device)
        # The kernel runs on the current (load) stream while the indices were
        # allocated on another stream; keep them alive until the copy retires.
        stream = torch.npu.current_stream()
        host_indices.record_stream(stream)
        device_indices.record_stream(stream)

        comps = self._build_ascendc_component_meta(
            buffers,
            layer_start,
            layer_num,
            index_k_layer_start,
            index_k_layer_num,
        )

        num_pages = host_indices.numel() // self.page_size
        direction_value = (
            direction.value
            if isinstance(direction, TransferDirection)
            else int(direction)
        )

        vals = [
            len(comps),
            num_pages,
            self.page_size,
            direction_value,
            device_indices.data_ptr(),
            host_indices.data_ptr(),
            0,  # host_layout_mode: 0 = page-first
            0,
        ]
        for comp in comps:
            vals.extend(comp)

        self._launch_ascendc_kv_exchange(vals, device)

    @staticmethod
    def _ascendc_comp_meta(dev_t, host_t, lo, hi):
        """Build the 9-int metadata tuple for one KV component."""
        itemsize = dev_t.dtype.itemsize
        width = 1
        for dim in dev_t.shape[2:]:
            width *= dim
        # host: [page, layer, page_size, 1, width]
        host_page_stride = host_t.stride(0) * itemsize
        host_layer_stride = host_t.stride(1) * itemsize
        return (
            dev_t.data_ptr(),
            host_t.data_ptr(),
            # device is always layer-first
            dev_t.stride(0) * itemsize,
            dev_t.stride(1) * itemsize,
            host_page_stride,
            host_layer_stride,
            width * itemsize,
            lo,
            hi,
        )

    def _build_ascendc_component_meta(
        self,
        buffers,
        layer_start: int,
        layer_num: int,
        index_k_layer_start: int,
        index_k_layer_num: int,
    ) -> list:
        """Assemble the per-component metadata list for kv_exchange_copy."""
        k_lo = layer_start
        k_hi = buffers.k.shape[0] if layer_num < 0 else k_lo + layer_num
        # Both pools must share the layer index space (same limitation as the
        # legacy memcpy2d exchange op); catches e.g. MTP draft pools, whose
        # host rows live past the main pool's layers.
        host_layer_num = self.k_buffer.shape[1]
        device_layer_num = buffers.k.shape[0]
        if k_hi > host_layer_num or k_hi > device_layer_num:
            raise RuntimeError(
                f"AscendC kv_exchange layer range [{k_lo}, {k_hi}) exceeds the "
                f"pool layer space (device={device_layer_num}, "
                f"host={host_layer_num})"
            )

        comp_meta = self._ascendc_comp_meta
        comps = [comp_meta(buffers.k, self.k_buffer, k_lo, k_hi)]
        # FP8 DSA packs V into the device k_buffer; the device v_buffer is
        # empty and must be skipped.
        if buffers.v.numel() > 0 and self.v_buffer.numel() > 0:
            comps.append(comp_meta(buffers.v, self.v_buffer, k_lo, k_hi))

        device_index_k = buffers.index_k
        if self.index_k_buffer is not None and device_index_k is not None:
            if index_k_layer_num < 0:
                ik_lo, ik_hi = 0, self.index_k_buffer.shape[1]
            else:
                ik_lo = index_k_layer_start
                ik_hi = index_k_layer_start + index_k_layer_num
            if ik_hi > ik_lo:
                comps.append(
                    comp_meta(device_index_k, self.index_k_buffer, ik_lo, ik_hi)
                )
                device_scale = buffers.index_scales
                if self.index_k_scale_buffer is not None and device_scale is not None:
                    comps.append(
                        comp_meta(
                            device_scale,
                            self.index_k_scale_buffer,
                            ik_lo,
                            ik_hi,
                        )
                    )
        if len(comps) > 4:
            raise RuntimeError(
                f"AscendC kv_exchange supports at most 4 components, got {len(comps)}"
            )
        return comps

    @staticmethod
    def _rewrite_host_base_to_dva(vals: list) -> list:
        """Convert host VAs to device VAs for AIV de-referencing."""
        from memfabric_hybrid import offload

        _KV_EXCHANGE_META_HEADER = 8
        _KV_EXCHANGE_META_STRIDE = 9
        _KV_EXCHANGE_MAX_COMPONENTS = 4
        _KV_EXCHANGE_HOST_BASE_OFFSET = 1

        num_components = int(vals[0])
        if num_components < 0 or num_components > _KV_EXCHANGE_MAX_COMPONENTS:
            raise ValueError(
                f"kv_exchange: invalid num_components {num_components} in meta"
            )
        for c in range(num_components):
            idx = (
                _KV_EXCHANGE_META_HEADER
                + _KV_EXCHANGE_META_STRIDE * c
                + _KV_EXCHANGE_HOST_BASE_OFFSET
            )
            host_base = int(vals[idx])
            if host_base == 0:
                continue
            dva = offload.get_dva(host_base)
            if dva == 0:
                raise ValueError(
                    f"kv_exchange: get_dva failed for host_base 0x{host_base:x}"
                )
            if dva != host_base:
                vals[idx] = dva
        return vals

    def _launch_ascendc_kv_exchange(self, vals: list, device) -> None:
        """Rewrite host bases to DVAs and launch the AIV sparse-copy kernel."""
        from memfabric_hybrid import offload

        vals = self._rewrite_host_base_to_dva(vals)
        pinned_meta = torch.tensor(vals, dtype=torch.int64, pin_memory=True)
        meta = torch.empty(pinned_meta.shape, dtype=torch.int64, device=device)
        meta.copy_(pinned_meta, non_blocking=True)
        track_pinned_staging(pinned_meta)
        ret = offload.kv_exchange_copy(meta, device)
        if ret != 0:
            raise RuntimeError(f"offload.kv_exchange_copy failed with code {ret}")

    if _is_xpu:
        # {io_backend: {layout: kvcacheio ops}} the transfer methods below call,
        # checked at construction; keep in step with their branches.
        _kvcacheio_ops = MLA_KVCACHEIO_OPS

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
        assert not self._is_dummy, "load on a dummy (non-src MLA) host pool"
        if not is_draft and layer_id not in self._target_layer_indices:
            return
        host_indices = maybe_dcp_kernel_indices(
            host_indices, self.dcp_size, self.dcp_rank
        )
        device_indices = maybe_dcp_kernel_indices(
            device_indices, self.dcp_size, self.dcp_rank
        )
        # Draft transfer IDs follow all target device layers, while host rows
        # follow only this rank's target layers.
        host_layer_id = self._host_layer_by_controller[layer_id]
        if io_backend != "kernel_ascend":
            device_buffer = self.device_kv_buffers[
                self._buffer_index_by_layer[layer_id]
            ]

        if io_backend == "kernel":
            if self.layout == "layer_first":
                if self.can_use_jit:
                    jit_transfer_hicache_one_layer_mla(
                        page_size=self.page_size,
                        cache_dst=device_buffer,
                        cache_src=self.kv_buffer[host_layer_id],
                        indices_dst=device_indices,
                        indices_src=host_indices,
                        element_dim=self.kv_cache_dim,
                    )
                else:
                    self._require_packed_device_rows("transfer_kv_per_layer_mla")
                    transfer_kv_per_layer_mla(
                        src=self.kv_buffer[host_layer_id],
                        dst=device_buffer,
                        src_indices=host_indices,
                        dst_indices=device_indices,
                        item_size=self.token_stride_size,
                    )
            elif self.layout == "page_first":
                if self.can_use_jit:
                    jit_transfer_hicache_one_layer_mla(
                        page_size=self.page_size,
                        cache_dst=device_buffer,
                        cache_src=self.data_refs[host_layer_id],
                        indices_dst=device_indices,
                        indices_src=host_indices,
                        element_dim=self.kv_cache_dim,
                    )
                else:
                    self._require_packed_device_rows("transfer_kv_per_layer_mla_pf_lf")
                    transfer_kv_per_layer_mla_pf_lf(
                        src=self.kv_buffer,
                        dst=device_buffer,
                        src_indices=host_indices,
                        dst_indices=device_indices,
                        layer_id=host_layer_id,
                        item_size=self.token_stride_size,
                        src_layout_dim=self.layout_dim,
                    )
            elif self.layout == "page_unified":
                jit_transfer_hicache_one_layer_mla_page_unified_lf(
                    device_buffer,
                    self.kv_buffer,
                    host_indices,
                    device_indices,
                    host_layer_id,
                )
            else:
                raise ValueError(f"Unsupported layout: {self.layout}")
        elif io_backend == "direct":
            if self.layout == "layer_first":
                transfer_kv_direct(
                    src_layers=[self.kv_buffer[host_layer_id]],
                    dst_layers=[device_buffer],
                    src_indices=host_indices,
                    dst_indices=device_indices,
                    page_size=self.page_size,
                )
            elif self.layout == "page_first_direct":
                self._require_packed_device_rows("transfer_kv_per_layer_direct_pf_lf")
                transfer_kv_per_layer_direct_pf_lf(
                    src_ptrs=[self.kv_buffer],
                    dst_ptrs=[device_buffer],
                    src_indices=host_indices,
                    dst_indices=device_indices,
                    layer_id=host_layer_id,
                    page_size=self.page_size,
                )
            else:
                raise ValueError(f"Unsupported layout: {self.layout}")
        elif io_backend == "kernel_ascend":
            info_index = layer_id - self._device_layer_num + 1 if is_draft else 0
            native = self._native_infos[info_index].native_buffers()
            device_layer_id = 0 if is_draft else layer_id
            if self.layout == "page_first_kv_split":
                if _is_npu and ascendc_io_enabled():
                    # The per-layer complete(i) event recorded by the caller lets
                    # later layers' DMA overlap the current layer's compute.
                    ik_start, ik_num = self._indexer_slot_range_for_layer(
                        native, device_layer_id
                    )
                    self._transfer_ascendc_sparse_copy(
                        native,
                        host_indices,
                        device_indices,
                        TransferDirection.H2D,
                        layer_start=device_layer_id,
                        layer_num=1,
                        index_k_layer_start=ik_start,
                        index_k_layer_num=ik_num,
                    )
                    return
                # transfer_kv_dim_exchange transfers all layers in one call;
                # only invoke it on the first owned layer to avoid duplicate
                # work on subsequent per-layer iterations.
                if device_layer_id != 0:
                    return
                for (
                    native,
                    host_k,
                    host_v,
                    host_index_k,
                    host_index_k_scale,
                ) in self._npu_transfer_pool_slices():
                    transfer_kv_dim_exchange(
                        device_indices=device_indices,
                        host_indices=host_indices,
                        device_k=native.k,
                        host_k=host_k,
                        device_v=native.v,
                        host_v=host_v,
                        device_index_k=native.index_k,
                        host_index_k=host_index_k,
                        device_index_k_scale=native.index_scales,
                        host_index_k_scale=host_index_k_scale,
                        page_size=self.page_size,
                        direction=TransferDirection.H2D,
                    )
            else:
                raise ValueError(f"Unsupported layout: {self.layout}")
        else:
            raise ValueError(f"Unsupported IO backend: {io_backend}")

    def pagewise_load_ok(self, io_backend) -> bool:
        return (
            _is_cuda
            and io_backend == "direct"
            and self.layout == "page_first_direct"
            and not self._is_dummy
            and not self._layer_shard_enabled
            and self.dcp_size == 1
            and self._native_buffers is None
            and self.kv_buffer is not None
            and self.kv_buffer.is_contiguous()
            and getattr(self, "_host_layer_dev_ptrs", None) is not None
            and self.device_rows_packed
            and self.kv_buffer.stride(1) * self.kv_buffer.element_size()
            == self.page_size * self.device_row_stride_bytes
        )

    def prepare_transfer_indices(self, host_indices, device_indices, io_backend):
        if pagewise_enabled() and self.pagewise_load_ok(io_backend):
            if device_indices.device != self._transfer_device:
                device_indices = device_indices.pin_memory().to(
                    self._transfer_device, non_blocking=True
                )
        return host_indices, device_indices

    def _transfer_stage_device_rows(
        self,
        stage: torch.Tensor,
        device_indices: torch.Tensor,
        first_host_layer: int,
        nseg: int,
        *,
        is_load: bool,
    ) -> None:
        n, _, units, row_bytes = stage.shape
        n_tokens = n * units
        if n_tokens == 0 or nseg == 0:
            return
        if not device_indices.is_contiguous():
            device_indices = device_indices.contiguous()
        dev_row_stride_bytes = self.device_row_stride_bytes
        if (
            _HAS_TRITON
            and self._host_layer_dev_ptrs is not None
            and self._host_layer_dev_ptrs_aligned8
            and row_bytes % 8 == 0
            and dev_row_stride_bytes % 8 == 0
            and stage.data_ptr() % 8 == 0
        ):
            stage_i64 = stage.view(torch.int64)
            row_i64 = row_bytes // 8
            block_t = 4
            block_c = min(256, triton.next_power_of_2(row_i64))
            grid = (triton.cdiv(n_tokens, block_t), nseg)
            _mla_paged_stage_transfer_i64_kernel[grid](
                stage_i64,
                self._host_layer_dev_ptrs[first_host_layer : first_host_layer + nseg],
                device_indices,
                n_tokens,
                stage_i64.stride(0),
                stage_i64.stride(1),
                stage_i64.stride(2),
                dev_row_stride_bytes // 8,
                PAGE_SIZE=units,
                ROW_ELEMS=row_i64,
                BLOCK_T=block_t,
                BLOCK_C=block_c,
                IS_LOAD=is_load,
                num_warps=4,
            )
            return
        for k in range(nseg):
            dev_u8 = self._host_layer_dev_bufs[first_host_layer + k].view(torch.uint8)
            dev_rows = dev_u8.view(dev_u8.shape[0], -1)
            if is_load:
                dev_rows.index_copy_(
                    0, device_indices, stage[:, k].reshape(n_tokens, row_bytes)
                )
            else:
                stage[:, k].copy_(
                    dev_rows.index_select(0, device_indices).view(n, units, row_bytes)
                )

    def load_to_device_layers_pagewise(
        self, device_pool, host_indices, device_indices, layer_ids, *, is_draft=False
    ):
        """Page-wise H2D load for consecutive host layers via a GPU staging buffer
        and a single fused multi-layer scatter kernel (no device_indices.cpu() sync)."""
        assert not self._is_dummy, "load on a dummy (non-src MLA) host pool"
        ids = [l for l in layer_ids if is_draft or l in self._target_layer_indices]
        if not ids or host_indices.numel() == 0:
            return
        units = self.page_size
        if host_indices.device.type != "cpu":
            host_indices = host_indices.cpu()
        if device_indices.device != self._transfer_device:
            device_indices = device_indices.to(self._transfer_device, non_blocking=True)
        assert host_indices.numel() % units == 0, (
            f"page-wise MLA load requires page-aligned indices, got {host_indices.numel()} % {units}"
        )
        host_pages = host_indices[::units] // units
        buf = self.kv_buffer
        layer_bytes = buf.stride(1) * buf.element_size()
        row_bytes = layer_bytes // units
        host_layers = [self._host_layer_by_controller[l] for l in ids]
        if not getattr(self, "_pagewise_logged", False):
            self._pagewise_logged = True
            logger.info(
                "HiCache FP8 MLA page-wise L2 path active: layout=%s, layers=%d, "
                "row_bytes=%d, page_size=%d, triton=%s",
                self.layout,
                self.layer_num,
                row_bytes,
                units,
                _HAS_TRITON
                and self._host_layer_dev_ptrs_aligned8
                and row_bytes % 8 == 0,
            )
        for first, nseg, _ in layer_runs(host_layers):
            step = chunk_pages(nseg * layer_bytes)
            for start in range(0, host_pages.numel(), step):
                pages = host_pages[start : start + step]
                n = pages.numel()
                d = device_indices[start * units : (start + n) * units]
                stage = torch.empty(
                    (n, nseg, units, row_bytes), dtype=torch.uint8, device=d.device
                )
                copy_page_runs_to_stage(buf, pages, first, nseg, stage)
                self._transfer_stage_device_rows(stage, d, first, nseg, is_load=True)
                del (
                    stage
                )  # free before the next chunk's stage, so the peak stays one stage

    def _backup_pagewise(self, host_indices, device_indices) -> None:
        """Page-wise D2H write-back: gather every layer into a GPU stage in one
        fused kernel launch, then copy whole contiguous pages to host DRAM."""
        if host_indices.numel() == 0:
            return
        units = self.page_size
        if host_indices.device.type != "cpu":
            host_indices = host_indices.cpu()
        if device_indices.device != self._transfer_device:
            device_indices = device_indices.to(self._transfer_device, non_blocking=True)
        assert host_indices.numel() % units == 0, (
            f"page-wise MLA backup requires page-aligned indices, got {host_indices.numel()} % {units}"
        )
        host_pages = host_indices[::units] // units
        buf = self.kv_buffer
        layer_bytes = buf.stride(1) * buf.element_size()
        row_bytes = layer_bytes // units
        layers = self.layer_num
        step = chunk_pages(layers * layer_bytes)
        for start in range(0, host_pages.numel(), step):
            pages = host_pages[start : start + step]
            n = pages.numel()
            d = device_indices[start * units : (start + n) * units]
            stage = torch.empty(
                (n, layers, units, row_bytes), dtype=torch.uint8, device=d.device
            )
            self._transfer_stage_device_rows(stage, d, 0, layers, is_load=False)
            copy_stage_to_host_pages(stage, buf, pages)
            del stage

    def _backup_from_device_per_layer(
        self,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft: bool = False,
    ):
        assert not self._is_dummy, "backup on a dummy (non-src MLA) host pool"
        if io_backend not in ("kernel", "direct"):
            raise ValueError(
                f"Layer-sharded HiCache backup does not support IO backend: {io_backend}"
            )
        # Indices arrive already translated by backup_from_device_all_layer.
        # Draft transfer IDs follow all target device layers, while host rows
        # follow only this rank's target layers.
        host_layer_id = self._host_layer_by_controller[layer_id]
        device_buffer = self.device_kv_buffers[self._buffer_index_by_layer[layer_id]]

        if io_backend == "kernel":
            if self.layout == "layer_first":
                if self.can_use_jit:
                    jit_transfer_hicache_one_layer_mla(
                        page_size=self.page_size,
                        cache_dst=self.kv_buffer[host_layer_id],
                        cache_src=device_buffer,
                        indices_dst=host_indices,
                        indices_src=device_indices,
                        element_dim=self.kv_cache_dim,
                    )
                else:
                    self._require_packed_device_rows("transfer_kv_per_layer_mla")
                    transfer_kv_per_layer_mla(
                        src=device_buffer,
                        dst=self.kv_buffer[host_layer_id],
                        src_indices=device_indices,
                        dst_indices=host_indices,
                        item_size=self.token_stride_size,
                    )
            elif self.layout == "page_first":
                if self.can_use_jit:
                    jit_transfer_hicache_one_layer_mla(
                        page_size=self.page_size,
                        cache_dst=self.data_refs[host_layer_id],
                        cache_src=device_buffer,
                        indices_dst=host_indices,
                        indices_src=device_indices,
                        element_dim=self.kv_cache_dim,
                    )
                else:
                    raise ValueError(
                        "Layer-sharded MLA HiCache backup with page_first layout "
                        "requires the JIT one-layer kernel."
                    )
            else:
                raise ValueError(
                    f"Layer-sharded HiCache backup does not support layout: {self.layout}"
                )
        elif io_backend == "direct":
            if self.layout == "layer_first":
                transfer_kv_direct(
                    src_layers=[device_buffer],
                    dst_layers=[self.kv_buffer[host_layer_id]],
                    src_indices=device_indices,
                    dst_indices=host_indices,
                    page_size=self.page_size,
                )
            else:
                raise ValueError(
                    "Layer-sharded direct HiCache backup only supports "
                    f"layer_first layout, got {self.layout}"
                )

    def _npu_transfer_pool_slices(self):
        """Per-pool host tensor slices for transfer_kv_dim_exchange.

        The exchange op requires device dim0 == host dim1, and the target and
        MTP draft device pools are separate allocations, so each pool must be
        exchanged against its own [layer_start, layer_end) slice of the packed
        host layer dim (mirrors the MHA host pool's _npu_transfer_buffers).
        Indexer buffers exist only for the target pool: the host index_k_buffer
        is sized by the target's num_indexer_layers, so drafts transfer K/V
        only.  Draft pools whose component width/dtype does not match the host
        mirror (e.g. an unquantized NEXTN draft beside an FP8 DSA target) are
        skipped: the memcpy2d row width is derived from the device operand and
        would silently corrupt the packed host rows.
        """
        layer_start = 0
        for i, info in enumerate(self._native_infos):
            native = info.native_buffers()
            layer_end = layer_start + native.k.shape[0]
            is_target = i == 0
            if not is_target:
                if native.index_k is not None:
                    self._warn_draft_indexer_skipped(native)
                if not self._npu_draft_pool_compatible(native):
                    layer_start = layer_end
                    continue
            yield (
                native,
                self.k_buffer[:, layer_start:layer_end],
                self.v_buffer[:, layer_start:layer_end],
                self.index_k_buffer if is_target else None,
                self.index_k_scale_buffer if is_target else None,
            )
            layer_start = layer_end

    def _warn_draft_indexer_skipped(self, native):
        if getattr(self, "_draft_indexer_skip_warned", False):
            return
        self._draft_indexer_skip_warned = True
        logger.warning(
            "NPU HiCache kernel_ascend IO: MTP draft pool %s carries an "
            "index_k_buffer but the host MLA pool allocates indexer rows "
            "only for the target pool; draft indexer KV is not backed up.",
            type(native).__name__,
        )

    def _npu_draft_pool_compatible(self, native) -> bool:
        device_k = native.k
        device_v = native.v
        mismatch = None
        if (
            device_k.shape[-1] != self.k_buffer.shape[-1]
            or device_k.dtype != self.k_buffer.dtype
        ):
            mismatch = ("k_buffer", device_k, self.k_buffer)
        elif (
            device_v is not None
            and device_v.numel() > 0
            and self.v_buffer.numel() > 0
            and (
                device_v.shape[-1] != self.v_buffer.shape[-1]
                or device_v.dtype != self.v_buffer.dtype
            )
        ):
            mismatch = ("v_buffer", device_v, self.v_buffer)
        if mismatch is None:
            return True
        name, dev_t, host_t = mismatch
        if not getattr(self, "_draft_kv_skip_warned", False):
            self._draft_kv_skip_warned = True
            logger.warning(
                "NPU HiCache kernel_ascend IO: skipping MTP draft pool whose "
                "%s (%s, %s) does not match the host %s (%s, %s); "
                "its KV is not transferred.",
                name,
                tuple(dev_t.shape),
                dev_t.dtype,
                name,
                tuple(host_t.shape),
                host_t.dtype,
            )
        return False

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        assert not self._is_dummy, "backup on a dummy (non-src MLA) host pool"
        if pagewise_enabled() and self.pagewise_load_ok(io_backend):
            self._backup_pagewise(host_indices, device_indices)
            return
        host_indices = maybe_dcp_kernel_indices(
            host_indices, self.dcp_size, self.dcp_rank
        )
        device_indices = maybe_dcp_kernel_indices(
            device_indices, self.dcp_size, self.dcp_rank
        )
        if self._layer_shard_enabled:
            for layer_id in self._target_layer_indices:
                self._backup_from_device_per_layer(
                    host_indices, device_indices, layer_id, io_backend
                )
            for draft_layer_id in range(self._draft_layer_num):
                self._backup_from_device_per_layer(
                    host_indices,
                    device_indices,
                    self._device_layer_num + draft_layer_id,
                    io_backend,
                    is_draft=True,
                )
            return

        if io_backend == "kernel_ascend":
            # NPU pools use contiguous multi-layer tensors and intentionally do
            # not build the CUDA-style data_ptrs array.
            device_data_ptrs, device_kv_buffers = None, None
        else:
            device_data_ptrs = self.device_data_ptrs
            device_kv_buffers = self.device_kv_buffers

        if io_backend == "kernel":
            if self.layout == "layer_first":
                if self.can_use_jit:
                    jit_transfer_hicache_all_layer_mla(
                        page_size=self.page_size,
                        ptr_dst=self.data_ptrs,
                        indices_dst=host_indices,
                        ptr_src=device_data_ptrs,
                        indices_src=device_indices,
                        cache_dst_stride_bytes=self.token_stride_size,
                        cache_src_stride_bytes=self.device_row_stride_bytes,
                        element_size=self.kv_cache_dim * self.dtype.itemsize,
                    )
                else:
                    self._require_packed_device_rows("transfer_kv_all_layer_mla")
                    transfer_kv_all_layer_mla(
                        src_layers=device_data_ptrs,
                        dst_layers=self.data_ptrs,
                        src_indices=device_indices,
                        dst_indices=host_indices,
                        item_size=self.token_stride_size,
                        num_layers=self.layer_num,
                    )
            elif self.layout == "page_first":
                if self.can_use_write_back_jit:
                    jit_transfer_hicache_all_layer_mla_staged_lf_pf(
                        ptr_src=device_data_ptrs,
                        src_indices=device_indices,
                        dst_indices=host_indices,
                        staging=self.staging_buffer,
                        dst=self.kv_buffer,
                        page_size=self.page_size,
                    )
                elif self.can_use_jit and not self.device_rows_packed:
                    # The per-layer host views of page_first rows sit
                    # `layout_dim` apart, which the all-layer kernel can step.
                    jit_transfer_hicache_all_layer_mla(
                        page_size=self.page_size,
                        ptr_dst=self.data_ptrs,
                        indices_dst=host_indices,
                        ptr_src=device_data_ptrs,
                        indices_src=device_indices,
                        cache_dst_stride_bytes=self.layout_dim,
                        cache_src_stride_bytes=self.device_row_stride_bytes,
                        element_size=self.kv_cache_dim * self.dtype.itemsize,
                    )
                else:
                    self._require_packed_device_rows("transfer_kv_all_layer_mla_lf_pf")
                    transfer_kv_all_layer_mla_lf_pf(
                        src_layers=device_data_ptrs,
                        dst=self.kv_buffer,
                        src_indices=device_indices,
                        dst_indices=host_indices,
                        item_size=self.token_stride_size,
                        dst_layout_dim=self.layout_dim,
                        num_layers=self.layer_num,
                    )
            elif self.layout == "page_unified":
                jit_transfer_hicache_all_layer_mla_staged_lf_page_unified(
                    device_data_ptrs,
                    self._page_ids(device_indices),
                    self._page_ids(host_indices),
                    self.staging_buffer,
                    self.kv_buffer,
                )
            else:
                raise ValueError(f"Unsupported layout: {self.layout}")
        elif io_backend == "direct":
            if self.layout == "layer_first":
                transfer_kv_direct(
                    src_layers=device_kv_buffers,
                    dst_layers=self.data_refs,
                    src_indices=device_indices,
                    dst_indices=host_indices,
                    page_size=self.page_size,
                )
            elif self.layout == "page_first_direct":
                self._require_packed_device_rows("transfer_kv_all_layer_direct_lf_pf")
                transfer_kv_all_layer_direct_lf_pf(
                    src_ptrs=device_kv_buffers,
                    dst_ptrs=[self.kv_buffer],
                    src_indices=device_indices,
                    dst_indices=host_indices,
                    page_size=self.page_size,
                )
            else:
                raise ValueError(f"Unsupported layout: {self.layout}")
        elif io_backend == "kernel_ascend":
            native = self._native_infos[0].native_buffers()
            if self.layout == "page_first_kv_split":
                if _is_npu and ascendc_io_enabled():
                    self._transfer_ascendc_sparse_copy(
                        native,
                        host_indices,
                        device_indices,
                        TransferDirection.D2H,
                    )
                    return
                for (
                    native,
                    host_k,
                    host_v,
                    host_index_k,
                    host_index_k_scale,
                ) in self._npu_transfer_pool_slices():
                    transfer_kv_dim_exchange(
                        device_indices=device_indices,
                        host_indices=host_indices,
                        device_k=native.k,
                        host_k=host_k,
                        device_v=native.v,
                        host_v=host_v,
                        device_index_k=native.index_k,
                        host_index_k=host_index_k,
                        device_index_k_scale=native.index_scales,
                        host_index_k_scale=host_index_k_scale,
                        page_size=self.page_size,
                        direction=TransferDirection.D2H,
                    )
            else:
                raise ValueError(f"Unsupported layout: {self.layout}")
        else:
            raise ValueError(f"Unsupported IO backend: {io_backend}")

    def get_data_page(self, index, flat: bool = True) -> torch.Tensor:
        index = self._storage_page_index(index)
        if self.layout == "page_unified":
            page_id = index // self.page_size
            data_page = self.kv_buffer[page_id : page_id + 1]
        elif self.layout == "layer_first":
            data_page = self.kv_buffer[:, index : index + self.page_size, :, :]
        elif self.layout == "page_first":
            data_page = self.kv_buffer[index : index + self.page_size, :, :, :]
        elif self.layout == "page_first_direct":
            real_index = index // self.page_size
            data_page = self.kv_buffer[real_index : real_index + 1, :, :, :, :]
        else:
            raise ValueError(f"Unsupported layout: {self.layout}")
        if flat:
            data_page = data_page.flatten()
        return data_page

    def get_dummy_flat_data_page(self) -> torch.Tensor:
        return torch.zeros(
            (
                self.layer_num,
                self.page_size,
                1,
                self.kv_cache_dim,
            ),
            dtype=self.dtype,
            device=self.device,
            pin_memory=self.pin_memory,
        ).flatten()

    def set_from_flat_data_page(self, index: int, data_page: torch.Tensor) -> None:
        index = self._storage_page_index(index)
        if self.layout == "page_unified":
            page_id = index // self.page_size
            self.kv_buffer[page_id : page_id + 1] = data_page.reshape(
                self.page_unified_layout.page_dims(1)
            )
        elif self.layout == "layer_first":
            self.kv_buffer[:, index : index + self.page_size, :, :] = data_page.reshape(
                self.layer_num,
                self.page_size,
                1,
                self.kv_cache_dim,
            )
        elif self.layout == "page_first":
            self.kv_buffer[index : index + self.page_size, :, :, :] = data_page.reshape(
                self.page_size,
                self.layer_num,
                1,
                self.kv_cache_dim,
            )
        elif self.layout == "page_first_direct":
            real_index = index // self.page_size
            self.kv_buffer[real_index : real_index + 1, :, :, :, :] = data_page.reshape(
                1,
                self.layer_num,
                self.page_size,
                1,
                self.kv_cache_dim,
            )
        else:
            raise ValueError(f"Unsupported layout: {self.layout}")

    def get_page_buffer_meta(self, indices):
        """Return local buffer pointers and byte sizes for logical storage pages."""
        if self.dcp_size > 1 and self.layout == "page_first_kv_split":
            raise NotImplementedError(
                "DCP L3 zero-copy storage does not support split KV buffers."
            )
        assert len(indices) % self.logical_page_size == 0
        ptr_list = []
        kv_buffer_data_ptr = self.kv_buffer.data_ptr()
        indices = indices.tolist()
        if self.layout == "page_first_kv_split":
            k_buffer_data_ptr = self.k_buffer.data_ptr()
            v_buffer_data_ptr = self.v_buffer.data_ptr()
            index_k_buffer = getattr(self, "index_k_buffer", None)
            index_k_buffer_data_ptr = (
                index_k_buffer.data_ptr() if index_k_buffer is not None else None
            )
            scale_buffer = getattr(self, "index_k_scale_buffer", None)
            scale_buffer_data_ptr = (
                scale_buffer.data_ptr() if scale_buffer is not None else None
            )
            # k row width mirrors the device pool (packed dim for FP8 DSA).
            k_width = self.k_buffer.shape[-1]
            k_item_size = self.k_buffer.element_size()
            # Indexer buffers cover only physical Indexer layers, which can be
            # a subset of all layers (e.g. GLM 5.2: 21 of 78).
            num_indexer_layers = (
                index_k_buffer.shape[1] if index_k_buffer is not None else 0
            )
            index_k_width = (
                index_k_buffer.shape[-1] if index_k_buffer is not None else 0
            )
            index_k_item_size = (
                index_k_buffer.element_size() if index_k_buffer is not None else 0
            )
            # FP8 DSA packs V into k_buffer; the device v_buffer is empty and
            # never transferred, so the host v mirror holds no valid data and
            # must not be persisted to storage.
            skip_v = getattr(self, "dsa_kv_cache_store_fp8", False)
            for index in range(0, len(indices), self.page_size):
                k_ptr = (
                    k_buffer_data_ptr
                    + indices[index] * self.layer_num * k_width * k_item_size
                )
                ptr_list.append(k_ptr)
                if not skip_v:
                    v_ptr = (
                        v_buffer_data_ptr
                        + indices[index]
                        * self.layer_num
                        * self.qk_rope_head_dim
                        * self.dtype.itemsize
                    )
                    ptr_list.append(v_ptr)
                if index_k_buffer_data_ptr is not None:
                    # Host index_k layout is (page_num, num_indexer_layers,
                    # page_size, 1, index_head_dim).
                    ptr_list.append(
                        index_k_buffer_data_ptr
                        + indices[index]
                        * num_indexer_layers
                        * index_k_width
                        * index_k_item_size
                    )
                if scale_buffer_data_ptr is not None:
                    # Host scale layout is (page_num, num_indexer_layers,
                    # page_size, 1, 1) FP32: one scale value per token per
                    # indexer layer.
                    ptr_list.append(
                        scale_buffer_data_ptr + indices[index] * num_indexer_layers * 4
                    )
            k_element_size = self.layer_num * k_item_size * self.page_size * k_width
            v_element_size = (
                self.layer_num
                * self.dtype.itemsize
                * self.page_size
                * self.qk_rope_head_dim
            )
            index_k_element_size = (
                num_indexer_layers * index_k_item_size * self.page_size * index_k_width
            )
            scale_element_size = num_indexer_layers * 4 * self.page_size
            element_size_list = []
            for _ in range(0, len(indices), self.page_size):
                element_size_list.append(k_element_size)
                if not skip_v:
                    element_size_list.append(v_element_size)
                if index_k_buffer_data_ptr is not None:
                    element_size_list.append(index_k_element_size)
                if scale_buffer_data_ptr is not None:
                    element_size_list.append(scale_element_size)
            return ptr_list, element_size_list
        # Each logical page maps to one physical page in this rank's buffer.
        page_starts = [
            self._storage_page_index(index)
            for index in indices[:: self.logical_page_size]
        ]
        if self.layout == "layer_first":
            for index in page_starts:
                for layer_id in range(self.layer_num):
                    k_ptr = (
                        kv_buffer_data_ptr
                        + index * self.kv_cache_dim * self.dtype.itemsize
                        + layer_id * self.size * self.kv_cache_dim * self.dtype.itemsize
                    )
                    ptr_list.append(k_ptr)
            element_size = self.dtype.itemsize * self.page_size * self.kv_cache_dim
            element_size_list = [element_size] * len(ptr_list)
        elif self.layout in ["page_first", "page_first_direct"]:
            for index in page_starts:
                k_ptr = (
                    kv_buffer_data_ptr
                    + index * self.layer_num * self.kv_cache_dim * self.dtype.itemsize
                )
                ptr_list.append(k_ptr)
            element_size = (
                self.layer_num
                * self.dtype.itemsize
                * self.page_size
                * self.kv_cache_dim
            )
            element_size_list = [element_size] * len(ptr_list)
        else:
            raise ValueError(f"Unsupported layout: {self.layout}")
        return ptr_list, element_size_list

    def is_stride_page_aligned(self, page_size_bytes: int = 4096) -> bool:
        """Return True if per-page strides are multiples of *page_size_bytes*.

        When O_DIRECT is used with any file-based NIXL backend, every data pointer
        passed to the kernel must be page-aligned.  In zero-copy mode the
        pointer for KV page ``p`` is:

            base_ptr + p * page_size * layer_num * kv_cache_dim * itemsize

        For this to be page-aligned (given a page-aligned ``base_ptr``) the per-page
        stride must itself be a multiple of the OS page size.
        """
        if self.layout not in ("page_first", "page_first_direct"):
            return False
        stride = (
            self.page_size * self.layer_num * self.kv_cache_dim * self.dtype.itemsize
        )
        base_aligned = self.kv_buffer.data_ptr() % page_size_bytes == 0
        return base_aligned and stride % page_size_bytes == 0
