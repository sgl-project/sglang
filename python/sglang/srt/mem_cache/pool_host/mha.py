from __future__ import annotations

import logging
import threading
from typing import Sequence

import torch

from sglang.kernels.ops.kvcache.hicache import (
    can_use_hicache_jit_kernel,
    can_use_write_back_jit_kernel,
    hicache_block_quota_from_env,
)
from sglang.kernels.ops.kvcache.hicache import (
    transfer_hicache_all_layer as jit_transfer_hicache_all_layer,
)
from sglang.kernels.ops.kvcache.hicache import (
    transfer_hicache_all_layer_mla as jit_transfer_hicache_all_layer_mla,
)
from sglang.kernels.ops.kvcache.hicache import (
    transfer_hicache_all_layer_mla_staged_lf_pf as jit_transfer_hicache_all_layer_mla_staged_lf_pf,
)
from sglang.kernels.ops.kvcache.hicache import (
    transfer_hicache_all_layer_staged_lf_page_unified as jit_transfer_hicache_all_layer_staged_lf_page_unified,
)
from sglang.kernels.ops.kvcache.hicache import (
    transfer_hicache_all_layer_staged_lf_pf as jit_transfer_hicache_all_layer_staged_lf_pf,
)
from sglang.kernels.ops.kvcache.hicache import (
    transfer_hicache_one_layer as jit_transfer_hicache_one_layer,
)
from sglang.kernels.ops.kvcache.hicache import (
    transfer_hicache_one_layer_mla as jit_transfer_hicache_one_layer_mla,
)
from sglang.kernels.ops.kvcache.hicache import (
    transfer_hicache_one_layer_page_unified_lf as jit_transfer_hicache_one_layer_page_unified_lf,
)
from sglang.kernels.ops.kvcache.hicache import (
    use_hicache_tma_kernel,
)
from sglang.srt.environ import envs
from sglang.srt.mem_cache.device_pool_info import (
    IndexKeyBufferInfo,
    IndexKeyLayout,
    KVBufferLayout,
    KVScaleLayout,
    MHABufferInfo,
)
from sglang.srt.mem_cache.pool_host._kvcacheio import require_kvcacheio_ops
from sglang.srt.mem_cache.pool_host.base import (
    _WRITE_BACK_STAGING_PAGE_CHUNK,
    HostKVCache,
    host_memory_preflight,
)
from sglang.srt.mem_cache.pool_host.common import (
    ALLOC_MEMORY_FUNCS,
    _cuda_host_unregister,
    get_allocator_from_storage,
    make_kernel_ptr_table,
)
from sglang.srt.mem_cache.pool_host.hisparse import HiSparseHostPoolMixin
from sglang.srt.mem_cache.pool_host.page_unified import PageUnifiedLayout
from sglang.srt.platforms import current_platform
from sglang.srt.utils import is_cuda, is_hip, is_npu, is_xpu
from sglang.srt.utils.device import async_h2d_tensor

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_npu = is_npu()
_is_xpu = is_xpu()
if _is_cuda or _is_hip:
    from sgl_kernel.kvcacheio import (
        transfer_kv_all_layer,
        transfer_kv_all_layer_direct_lf_pf,
        transfer_kv_all_layer_lf_pf,
        transfer_kv_all_layer_lf_ph,
        transfer_kv_all_layer_mla_lf_pf,
        transfer_kv_direct,
        transfer_kv_per_layer,
        transfer_kv_per_layer_direct_pf_lf,
        transfer_kv_per_layer_mla,
        transfer_kv_per_layer_mla_pf_lf,
        transfer_kv_per_layer_pf_lf,
        transfer_kv_per_layer_ph_lf,
    )
elif _is_xpu:
    from sglang.srt.mem_cache.pool_host._kvcacheio import (
        transfer_kv_all_layer,
        transfer_kv_all_layer_direct_lf_pf,
        transfer_kv_all_layer_lf_pf,
        transfer_kv_all_layer_lf_ph,
        transfer_kv_all_layer_mla_lf_pf,
        transfer_kv_direct,
        transfer_kv_per_layer,
        transfer_kv_per_layer_direct_pf_lf,
        transfer_kv_per_layer_mla,
        transfer_kv_per_layer_mla_pf_lf,
        transfer_kv_per_layer_pf_lf,
        transfer_kv_per_layer_ph_lf,
    )
if _is_npu:
    from sgl_kernel_npu.operators.mem_cache import (
        transfer_kv_all_layer_kv_split_lf_pf,
        transfer_kv_per_layer_kv_split_pf_lf,
    )

logger = logging.getLogger(__name__)


# Small pages stage up to this many tokens per write-back round, within
# _WRITE_BACK_STAGING_MAX_BYTES of K+V scratch. The scratch is GPU memory that
# sits outside the KV budget unless post-capture KV sizing is on.
_WRITE_BACK_STAGING_TOKENS = 4096
_WRITE_BACK_STAGING_MAX_BYTES = 64 << 20


def mha_bytes_per_token(buffer_info: MHABufferInfo, layer_num: int) -> int:
    """K+V bytes of one token over ``layer_num`` layers: the staging row, and
    the payload part of the host pool's size per token."""
    return (
        (buffer_info.head_dim + buffer_info.v_head_dim)
        * buffer_info.head_num
        * layer_num
        * buffer_info.dtype.itemsize
    )


def write_back_staging_page_chunk(page_size: int, bytes_per_token: int) -> int:
    """Pages per write-back staging round: 64 pages, or more for small pages
    up to the token and byte caps, so page size 1 does not stage 64 tokens."""
    tokens = min(
        _WRITE_BACK_STAGING_TOKENS, _WRITE_BACK_STAGING_MAX_BYTES // bytes_per_token
    )
    return max(_WRITE_BACK_STAGING_PAGE_CHUNK, tokens // page_size)


def prepare_mha_write_back_staging(
    buffer_info: MHABufferInfo,
    *,
    layer_num: int,
    page_size: int,
    page_capacity: int | None = None,
    staging: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """K/V scratch of the staged write-back, or None when it will not run.

    ``page_capacity`` bounds it by the host pool's pages; None leaves only the
    per-round chunk.
    """
    if not (_is_cuda or _is_hip) or layer_num == 0:
        return None
    # The staged kernel reads whole packed device pages; strided rows (unified
    # pool views) take the stride-aware copy and never touch this scratch.
    if not all(
        buffer.is_contiguous()
        for buffer in (*buffer_info.buffers.k, *buffer_info.buffers.v)
    ):
        return None
    head_num = buffer_info.head_num
    if not all(
        can_use_write_back_jit_kernel(
            element_size=head_num * dim * buffer_info.dtype.itemsize
        )
        for dim in (buffer_info.head_dim, buffer_info.v_head_dim)
    ):
        return None
    page_num = write_back_staging_page_chunk(
        page_size, mha_bytes_per_token(buffer_info, layer_num)
    )
    if page_capacity is not None:
        page_num = min(page_capacity, page_num)
    token_capacity = page_num * page_size
    shapes = tuple(
        (token_capacity, layer_num, head_num, dim)
        for dim in (buffer_info.head_dim, buffer_info.v_head_dim)
    )
    if staging is None:
        staging = (
            torch.empty(shapes[0], dtype=buffer_info.dtype, device=buffer_info.device),
            torch.empty(shapes[1], dtype=buffer_info.dtype, device=buffer_info.device),
        )
    else:
        for buffer, shape in zip(staging, shapes):
            if (
                buffer.dtype != buffer_info.dtype
                or tuple(buffer.shape[1:]) != shape[1:]
                or buffer.shape[0] < shape[0]
            ):
                raise ValueError("HiCache staging geometry changed after preparation")
    return staging


def _transfer_rows(buffer: torch.Tensor, info: MHABufferInfo) -> torch.Tensor:
    """HiCache moves whole pages, so an HND page [heads, page_size, dim] moves as
    page_size rows of heads * dim, keeping the device byte order."""
    if info.buffers.layout != KVBufferLayout.HND:
        return buffer
    return buffer.view(-1, buffer.shape[1], buffer.shape[3])


class MHATokenToKVPoolHost(HostKVCache):
    # CTA quota of the per-layer JIT load (None: the stock quota); set with the
    # transfer views.
    load_block_quota: int | None = None
    token_origins: torch.Tensor | None = None
    device_token_origins: torch.Tensor | None = None

    @property
    def storage_rank_sharded(self) -> bool:
        return True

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
        write_back_staging: torch.Tensor
        | tuple[torch.Tensor, torch.Tensor]
        | None = None,
        pool_label: str = "kv",
        head_group_num: int = 1,
        page_unified_layout: PageUnifiedLayout | None = None,
        host_token_capacity: int | None = None,
        token_origins: torch.Tensor | None = None,
        io_backend: str = "kernel",
    ):
        self.io_backend = io_backend
        if token_origins is not None:
            if (
                type(self) is not MHATokenToKVPoolHost
                or buffer_info.buffers.layout != KVBufferLayout.NHD
            ):
                raise ValueError(
                    "Computation origins require the NHD MHA host transfer path"
                )
            if (
                token_origins.ndim != 2
                or token_origins.shape[1] != 2
                or token_origins.dtype != torch.int64
                or token_origins.stride(1) != 1
            ):
                raise ValueError("Computation origins must be an [N, 2] int64 tensor")
            if layout == "page_unified":
                raise ValueError(
                    "KV origins do not support the page_unified HiCache layout"
                )
        if _is_xpu:
            require_kvcacheio_ops(
                pool=type(self).__name__, layout=layout, ops=self._kvcacheio_ops
            )
            if token_origins is not None:
                require_kvcacheio_ops(
                    pool=type(self).__name__,
                    layout="token_origins",
                    ops=self._kvcacheio_ops,
                )
        infos = (buffer_info, *draft_buffer_infos)
        for info in infos:
            if info.scales is not None and info.scales.layout not in (
                KVScaleLayout.MXFP8_INTERLEAVED,
                KVScaleLayout.MXFP8_MODELSLIM_K_DYNAMIC_V_PER_CHANNEL,
            ):
                raise ValueError(
                    f"{pool_label}: MHA host transfers do not support "
                    f"KV scale layout {info.scales.layout.value!r}."
                )
            info.validate()
            # HND moves whole pages (see _transfer_rows); page_head and
            # page_unified split host pages by head, HiSparse moves single tokens.
            if info.buffers.layout == KVBufferLayout.HND and (
                layout in ("page_head", "page_unified")
                or isinstance(self, HiSparseHostPoolMixin)
            ):
                raise ValueError(
                    f"{pool_label}: HiCache layout {layout!r} does not support "
                    "the HND KV layout (SGLANG_USE_HND_KVCACHE)."
                )
            if info.transfer_buffers is None and (
                info.buffers.k_data_ptrs is None or info.buffers.v_data_ptrs is None
            ):
                raise ValueError(
                    f"{pool_label}: MHA host requires existing K/V pointer tables"
                )
        for depth, draft in enumerate(draft_buffer_infos):
            if len(draft.buffers.k) != 1:
                raise ValueError(
                    f"{pool_label}: packed draft[{depth}] has {len(draft.buffers.k)} layers; expected 1"
                )
            target_geometry = (
                buffer_info.head_num,
                buffer_info.head_dim,
                buffer_info.v_head_dim,
                buffer_info.dtype,
                buffer_info.device,
            )
            draft_geometry = (
                draft.head_num,
                draft.head_dim,
                draft.v_head_dim,
                draft.dtype,
                draft.device,
            )
            if draft_geometry != target_geometry:
                raise ValueError(
                    f"{pool_label}: packed draft[{depth}] (heads, K width, V width, dtype, device)={draft_geometry}, expected {target_geometry}"
                )
        self.target_layer_num = len(buffer_info.buffers.k)
        self._transfer_device = buffer_info.device
        self.dtype = buffer_info.dtype
        self.head_dim = buffer_info.head_dim
        self.v_head_dim = buffer_info.v_head_dim
        self.head_num = buffer_info.head_num
        self.layer_num = self.target_layer_num + len(draft_buffer_infos)
        self._buffer_infos = infos
        self.head_group_num = head_group_num
        self.page_size = page_size
        self.page_unified_layout = page_unified_layout
        self.device_token_origins = token_origins
        self.token_origins = None
        self._origin_host_ptr = None
        if token_origins is not None:
            self.storage_format_tag = f"kv-origins-{layout}-v1"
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
            pool_label=pool_label,
            host_token_capacity=host_token_capacity,
        )
        if token_origins is not None:
            self.token_origins = ALLOC_MEMORY_FUNCS[self._transfer_device.type](
                (self.size, 2),
                dtype=torch.int64,
                device=self.device,
                pin_memory=self.pin_memory,
                allocator=self.allocator,
            )
            if not token_origins.is_contiguous() and self.pin_memory:
                self._origin_host_ptr = make_kernel_ptr_table(
                    [self.token_origins],
                    self._transfer_device,
                    host_memory_registered=True,
                )
        # HND host pages hold device page bytes: key them apart from NHD in L3.
        if buffer_info.buffers.layout == KVBufferLayout.HND:
            self.storage_format_tag = "hnd"
        self.device_k_buffers = tuple(
            _transfer_rows(b, info) for info in infos for b in info.buffers.k
        )
        self.device_v_buffers = tuple(
            _transfer_rows(b, info) for info in infos for b in info.buffers.v
        )
        if buffer_info.transfer_buffers is None:
            self.device_k_data_ptrs = (
                torch.cat([info.buffers.k_data_ptrs for info in infos])
                if draft_buffer_infos
                else buffer_info.buffers.k_data_ptrs
            )
            self.device_v_data_ptrs = (
                torch.cat([info.buffers.v_data_ptrs for info in infos])
                if draft_buffer_infos
                else buffer_info.buffers.v_data_ptrs
            )
        self._initialize_transfer_views(buffer_info, write_back_staging)

    def _initialize_transfer_views(self, buffer_info, write_back_staging) -> None:
        self.element_dim = self.head_num * self.head_dim
        self._init_device_row_stride((*self.device_k_buffers, *self.device_v_buffers))
        # The JIT HiCache kernels also build with hipcc (ROCm): the PTX-only
        # helpers in hicache.cuh are guarded by USE_ROCM and the staged
        # write-back kernel has a ROCm path, so enable them on HIP too. This
        # keeps the ROCm write-back path consistent with CUDA.
        # Direct IO never calls the JIT kernels, so do not build them.
        self.can_use_jit = (
            self.io_backend == "kernel"
            and (_is_cuda or _is_hip)
            and can_use_hicache_jit_kernel(
                page_size=self.page_size,
                element_size=self.element_dim * self.dtype.itemsize,
            )
        )
        self.load_block_quota = self._resolve_load_block_quota()

        if self.layout == "page_unified":
            # No per-component per-layer view exists: a layer's K and V are
            # interleaved inside each head group's block. The page_unified
            # transfer kernels address the fused buffer directly instead.
            self.k_data_refs = []
            self.v_data_refs = []
        elif self.layout in ("page_first", "page_first_direct"):
            # Transpose [page, layer, ...] -> [layer, page, ...] to get per-layer views
            # This swaps strides without copying data
            k_transposed = self.k_buffer.transpose(0, 1)
            v_transposed = self.v_buffer.transpose(0, 1)
            self.k_data_refs = [k_transposed[i] for i in range(self.layer_num)]
            self.v_data_refs = [v_transposed[i] for i in range(self.layer_num)]
        else:
            self.k_data_refs = [self.k_buffer[i] for i in range(self.layer_num)]
            self.v_data_refs = [self.v_buffer[i] for i in range(self.layer_num)]
        self.k_data_ptrs = (
            make_kernel_ptr_table(
                self.k_data_refs,
                self._transfer_device,
                host_memory_registered=self.pin_memory,
            )
            if self.k_data_refs
            else None
        )
        self.v_data_ptrs = (
            make_kernel_ptr_table(
                self.v_data_refs,
                self._transfer_device,
                host_memory_registered=self.pin_memory,
            )
            if self.v_data_refs
            else None
        )
        self.host_kv_data_refs = self.k_data_refs + self.v_data_refs
        self._init_write_back_staging_buffers(buffer_info, write_back_staging)

    def get_size_per_token(self):
        return (
            (self.head_dim + self.v_head_dim)
            * self.head_num
            * self.layer_num
            * self.dtype.itemsize
        ) + (16 if self.device_token_origins is not None else 0)

    def get_mapping_lengths(self) -> list[int]:
        if self.device_token_origins is None:
            return super().get_mapping_lengths()
        origin_bytes = self.size * 16
        return [self.size * self.size_per_token - origin_bytes, origin_bytes]

    def get_hybrid_pool_buffer(self):
        # Expose the host tensors required for zero-copy I/O registration.
        if self.layout == "page_unified":
            return [self.kv_buffer]
        if self.token_origins is None:
            return [self.k_buffer, self.v_buffer]
        return [self.k_buffer, self.v_buffer, self.token_origins]

    def supports_storage_backend(self, backend: str) -> bool:
        return self.token_origins is None or backend == "mooncake"

    def destroy(self):
        if not self._destroyed:
            if (
                self.token_origins is not None
                and self.pin_memory
                and (_is_cuda or _is_hip)
            ):
                _cuda_host_unregister(self.token_origins)
            self.token_origins = None
            self._origin_host_ptr = None
        super().destroy()

    def _transfer_token_origins(
        self, host_indices, device_indices, io_backend, *, load
    ):
        if self.token_origins is None:
            return
        if not host_indices.numel():
            return
        if io_backend not in ("kernel", "direct"):
            raise ValueError(
                f"KV origins do not support HiCache IO backend {io_backend!r}"
            )
        src, dst = self.device_token_origins, self.token_origins
        src_indices, dst_indices = device_indices, host_indices
        if load:
            src, dst = dst, src
            src_indices, dst_indices = dst_indices, src_indices
        if io_backend == "direct" and (
            self.device_token_origins.is_contiguous() or not self.pin_memory
        ):
            transfer_kv_direct(
                src_layers=[src],
                dst_layers=[dst],
                src_indices=src_indices,
                dst_indices=dst_indices,
                page_size=self.page_size,
            )
            return
        if not self.pin_memory:
            raise ValueError("KV origins kernel IO requires pinned host memory")
        device = self.device_token_origins.device
        if src_indices.dtype != torch.int64:
            src_indices = src_indices.to(dtype=torch.int64)
        if dst_indices.dtype != torch.int64:
            dst_indices = dst_indices.to(dtype=torch.int64)
        src_idx = async_h2d_tensor(src_indices, device)
        dst_idx = async_h2d_tensor(dst_indices, device)
        if self.device_token_origins.is_contiguous():
            transfer_kv_per_layer_mla(
                src=src,
                dst=dst,
                src_indices=src_idx,
                dst_indices=dst_idx,
                item_size=16,
            )
            return
        stride_bytes = (
            self.device_token_origins.stride(0)
            * self.device_token_origins.element_size()
        )
        if load:
            transfer_kv_all_layer_mla_lf_pf(
                src_layers=self._origin_host_ptr,
                dst=self.device_token_origins,
                src_indices=src_idx,
                dst_indices=dst_idx,
                item_size=16,
                dst_layout_dim=stride_bytes,
                num_layers=1,
            )
        else:
            transfer_kv_per_layer_mla_pf_lf(
                src=self.device_token_origins,
                dst=self.token_origins,
                src_indices=src_idx,
                dst_indices=dst_idx,
                layer_id=0,
                item_size=16,
                src_layout_dim=stride_bytes,
            )

    def get_ksize_per_token(self):
        origin_bytes = 16 if self.device_token_origins is not None else 0
        return (self.get_size_per_token() - origin_bytes) // 2

    def init_kv_buffer(self):
        if self.layout == "layer_first":
            dims = (2, self.layer_num, self.size, self.head_num, self.head_dim)
        elif self.layout == "page_first":
            dims = (2, self.size, self.layer_num, self.head_num, self.head_dim)
        elif self.layout == "page_first_direct":
            dims = (
                2,
                self.page_num,
                self.layer_num,
                self.page_size,
                self.head_num,
                self.head_dim,
            )
        elif self.layout == "page_head":
            dims = (
                2,
                self.page_num,
                self.head_num,
                self.page_size,
                self.layer_num,
                self.head_dim,
            )
        elif self.layout == "page_unified":
            self.page_unified_layout = self.page_unified_layout or PageUnifiedLayout(
                page_size=self.page_size,
                layer_num=self.layer_num,
                head_num=self.head_num,
                head_group_num=self.head_group_num,
                head_dim=self.head_dim,
                itemsize=self.dtype.itemsize,
            )
            dims = self.page_unified_layout.page_dims(self.page_num)
        else:
            raise ValueError(f"Unsupported layout: {self.layout}")
        self.token_stride_size = self.head_num * self.head_dim * self.dtype.itemsize
        self.layout_dim = self.token_stride_size * self.layer_num

        alloc_func = ALLOC_MEMORY_FUNCS[self._transfer_device.type]
        buffer = alloc_func(
            dims,
            dtype=self.dtype,
            device=self.device,
            pin_memory=self.pin_memory,
            allocator=self.allocator,
            registration_granularity_bytes=(
                # page_unified's block carries both components, so its page is
                # twice page_size * layout_dim.
                self.page_unified_layout.bytes_per_page
                if self.layout == "page_unified"
                else self.page_size * self.layout_dim
                if self.layout in ("page_first", "page_first_direct")
                else None
            ),
        )
        return buffer

    def _init_write_back_staging_buffers(self, buffer_info, write_back_staging):
        self.staging_page_capacity = 0
        self.staging_token_capacity = 0
        self.staging_k_buffer = None
        self.staging_v_buffer = None
        self.staging_buffer = None
        self.can_use_write_back_jit = False
        if not current_platform.capabilities.hicache_device_kernels:
            return
        if self.layout == "page_unified":
            self._require_packed_device_rows("page_unified staged write-back")
            self._init_page_unified_staging(write_back_staging)
            return
        # The staged kernel reads whole device pages, so it needs packed rows.
        if self.layout != "page_first" or not self.device_rows_packed:
            return
        staging = prepare_mha_write_back_staging(
            buffer_info,
            layer_num=self.layer_num,
            page_size=self.page_size,
            page_capacity=self.page_num,
            staging=write_back_staging,
        )
        if staging is None:
            return
        self.can_use_write_back_jit = True
        # Scratch prepared before KV sizing may cover more pages than remain.
        self.staging_page_capacity = min(
            self.page_num, staging[0].shape[0] // self.page_size
        )
        self.staging_token_capacity = self.staging_page_capacity * self.page_size
        self.staging_k_buffer, self.staging_v_buffer = (
            buffer[: self.staging_token_capacity] for buffer in staging
        )

    @property
    def k_buffer(self):
        return self.kv_buffer[0]

    @property
    def v_buffer(self):
        return self.kv_buffer[1]

    if _is_xpu:
        # {io_backend: {layout: kvcacheio ops}} the transfer methods below call,
        # checked at construction; keep in step with their branches.
        _kvcacheio_ops = {
            "kernel": {
                "layer_first": ("transfer_kv_per_layer", "transfer_kv_all_layer"),
                "page_first": (
                    "transfer_kv_per_layer_pf_lf",
                    "transfer_kv_all_layer_lf_pf",
                ),
                "page_head": (
                    "transfer_kv_per_layer_ph_lf",
                    "transfer_kv_all_layer_lf_ph",
                ),
                "token_origins": (
                    "transfer_kv_per_layer_mla",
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
                "token_origins": (
                    "transfer_kv_direct",
                    "transfer_kv_per_layer_mla_pf_lf",
                    "transfer_kv_all_layer_mla_lf_pf",
                ),
            },
        }

    def _resolve_load_block_quota(self) -> int | None:
        """SGLANG_HICACHE_LOAD_BLOCK_QUOTA for the per-layer JIT load of a layer_first
        or page_first pool; backups keep the stock quota."""
        quota = hicache_block_quota_from_env(envs.SGLANG_HICACHE_LOAD_BLOCK_QUOTA)
        if quota is None or not _is_cuda or not self.can_use_jit:
            return None
        if self.layout not in ("layer_first", "page_first"):
            return None
        element_size = self.element_dim * self.dtype.itemsize
        # Builds the quota's load module here rather than at the first host hit.
        if not can_use_hicache_jit_kernel(
            page_size=self.page_size, element_size=element_size, block_quota=quota
        ):
            logger.warning(
                "HiCache KV load: no JIT kernel at quota %d; keeping the stock quota",
                quota,
            )
            return None
        tma = use_hicache_tma_kernel(
            element_size=element_size, block_quota=quota, page_size=self.page_size
        )
        logger.info(
            "HiCache KV load: %s kernel quota=%d row_bytes=%d (backups keep the "
            "stock quota)",
            "TMA" if tma else "register",
            quota,
            element_size,
        )
        return quota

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
        if not is_draft and not 0 <= layer_id < self.target_layer_num:
            return
        if not is_draft and layer_id == 0 and self.token_origins is not None:
            self._transfer_token_origins(
                host_indices, device_indices, io_backend, load=True
            )
        host_layer_id = layer_id

        if io_backend != "kernel_ascend":
            device_k = self.device_k_buffers[layer_id]
            device_v = self.device_v_buffers[layer_id]

        if io_backend == "kernel":
            if self.layout == "layer_first":
                if self.can_use_jit:
                    jit_transfer_hicache_one_layer(
                        page_size=self.page_size,
                        k_cache_dst=device_k,
                        v_cache_dst=device_v,
                        k_cache_src=self.k_buffer[host_layer_id],
                        v_cache_src=self.v_buffer[host_layer_id],
                        indices_dst=device_indices,
                        indices_src=host_indices,
                        element_dim=self.element_dim,
                        block_quota=self.load_block_quota,
                    )
                else:
                    transfer_kv_per_layer(
                        src_k=self.k_buffer[host_layer_id],
                        dst_k=device_k,
                        src_v=self.v_buffer[host_layer_id],
                        dst_v=device_v,
                        src_indices=host_indices,
                        dst_indices=device_indices,
                        item_size=self.token_stride_size,
                        **self._device_row_stride_kwargs(
                            "transfer_kv_per_layer", device_is_src=False
                        ),
                    )
            elif self.layout == "page_first":
                if self.can_use_jit:
                    # Transpose [page, layer, ...] -> [layer, page, ...] then
                    # index by layer_id to get a per-layer view with strided layout.
                    # The kernel handles different src/dst strides automatically.
                    jit_transfer_hicache_one_layer(
                        page_size=self.page_size,
                        k_cache_dst=device_k,
                        v_cache_dst=device_v,
                        k_cache_src=self.k_data_refs[host_layer_id],
                        v_cache_src=self.v_data_refs[host_layer_id],
                        indices_dst=device_indices,
                        indices_src=host_indices,
                        element_dim=self.element_dim,
                        block_quota=self.load_block_quota,
                    )
                else:
                    transfer_kv_per_layer_pf_lf(
                        src_k=self.k_buffer,
                        dst_k=device_k,
                        src_v=self.v_buffer,
                        dst_v=device_v,
                        src_indices=host_indices,
                        dst_indices=device_indices,
                        layer_id=host_layer_id,
                        item_size=self.token_stride_size,
                        src_layout_dim=self.layout_dim,
                        **self._device_row_stride_kwargs(
                            "transfer_kv_per_layer_pf_lf", device_is_src=False
                        ),
                    )
            elif self.layout == "page_unified":
                # Both directions read one byte order, so a loaded page is the
                # page the write-back left, whichever side produced it.
                jit_transfer_hicache_one_layer_page_unified_lf(
                    device_k,
                    device_v,
                    self.kv_buffer,
                    host_indices,
                    device_indices,
                    host_layer_id,
                )
            elif self.layout == "page_head":
                self._require_packed_device_rows("transfer_kv_per_layer_ph_lf")
                transfer_kv_per_layer_ph_lf(
                    src_k=self.k_buffer,
                    dst_k=device_k,
                    src_v=self.v_buffer,
                    dst_v=device_v,
                    src_indices=host_indices,
                    dst_indices=device_indices,
                    layer_id=host_layer_id,
                    item_size=self.token_stride_size,
                    src_layout_dim=self.layout_dim,
                    page_size=self.page_size,
                    head_num=self.head_num,
                )
            else:
                raise ValueError(f"Unsupported layout: {self.layout}")
        elif io_backend == "direct":
            if self.layout == "layer_first":
                transfer_kv_direct(
                    src_layers=[
                        self.k_buffer[host_layer_id],
                        self.v_buffer[host_layer_id],
                    ],
                    dst_layers=[
                        device_k,
                        device_v,
                    ],
                    src_indices=host_indices,
                    dst_indices=device_indices,
                    page_size=self.page_size,
                )
            elif self.layout == "page_first_direct":
                self._require_packed_device_rows("transfer_kv_per_layer_direct_pf_lf")
                transfer_kv_per_layer_direct_pf_lf(
                    src_ptrs=[self.k_buffer, self.v_buffer],
                    dst_ptrs=[
                        device_k,
                        device_v,
                    ],
                    src_indices=host_indices,
                    dst_indices=device_indices,
                    layer_id=host_layer_id,
                    page_size=self.page_size,
                )
            else:
                raise ValueError(f"Unsupported layout: {self.layout}")
        elif io_backend == "kernel_ascend":
            if self.layout == "page_first_direct":
                layer_start = 0
                for device_k, device_v, host_k, host_v in self._npu_transfer_buffers():
                    local_layer = host_layer_id - layer_start
                    if not 0 <= local_layer < device_k.shape[0]:
                        layer_start += device_k.shape[0]
                        continue
                    transfer_kv_per_layer_kv_split_pf_lf(
                        device_indices=device_indices,
                        host_indices=host_indices,
                        device_k=device_k,
                        host_k=host_k,
                        device_v=device_v,
                        host_v=host_v,
                        page_size=self.page_size,
                        device_layer_id=local_layer,
                        host_layer_id=local_layer,
                        impl="auto",
                    )
                    break
            else:
                raise ValueError(f"Unsupported layout: {self.layout}")
        else:
            raise ValueError(f"Unsupported IO backend: {io_backend}")

    def _npu_transfer_buffers(self):
        layer_start = 0
        for info in self._buffer_infos:
            device_k, device_v = info.transfer_buffers()
            layer_end = layer_start + device_k.shape[0]
            yield (
                device_k,
                device_v,
                self.k_buffer[:, layer_start:layer_end],
                self.v_buffer[:, layer_start:layer_end],
            )
            layer_start = layer_end

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        if self.token_origins is not None:
            self._transfer_token_origins(
                host_indices, device_indices, io_backend, load=False
            )
        if io_backend == "kernel_ascend":
            # NPU pools use contiguous multi-layer tensors and intentionally do
            # not build the CUDA-style k_data_ptrs/v_data_ptrs arrays.
            device_kv_buffers = None
        else:
            device_k_data_ptrs = self.device_k_data_ptrs
            device_v_data_ptrs = self.device_v_data_ptrs
            device_kv_buffers = self.device_k_buffers + self.device_v_buffers
        if io_backend == "kernel":
            if self.layout == "layer_first":
                if self.can_use_jit:
                    jit_transfer_hicache_all_layer(
                        page_size=self.page_size,
                        k_ptr_dst=self.k_data_ptrs,
                        v_ptr_dst=self.v_data_ptrs,
                        indices_dst=host_indices,
                        k_ptr_src=device_k_data_ptrs,
                        v_ptr_src=device_v_data_ptrs,
                        indices_src=device_indices,
                        kv_cache_dst_stride_bytes=self.token_stride_size,
                        kv_cache_src_stride_bytes=self.device_row_stride_bytes,
                        element_size=self.element_dim * self.dtype.itemsize,
                    )
                else:
                    transfer_kv_all_layer(
                        src_k_layers=device_k_data_ptrs,
                        dst_k_layers=self.k_data_ptrs,
                        src_v_layers=device_v_data_ptrs,
                        dst_v_layers=self.v_data_ptrs,
                        src_indices=device_indices,
                        dst_indices=host_indices,
                        item_size=self.token_stride_size,
                        num_layers=self.layer_num,
                        **self._device_row_stride_kwargs(
                            "transfer_kv_all_layer", device_is_src=True
                        ),
                    )
            elif self.layout == "page_first":
                if self.can_use_write_back_jit:
                    jit_transfer_hicache_all_layer_staged_lf_pf(
                        k_ptr_src=device_k_data_ptrs,
                        v_ptr_src=device_v_data_ptrs,
                        src_indices=device_indices,
                        dst_indices=host_indices,
                        staging_k=self.staging_k_buffer,
                        staging_v=self.staging_v_buffer,
                        dst_k=self.k_buffer,
                        dst_v=self.v_buffer,
                        page_size=self.page_size,
                    )
                elif self.can_use_jit and not self.device_rows_packed:
                    # The per-layer host views of page_first rows sit
                    # `layout_dim` apart, which the all-layer kernel can step.
                    jit_transfer_hicache_all_layer(
                        page_size=self.page_size,
                        k_ptr_dst=self.k_data_ptrs,
                        v_ptr_dst=self.v_data_ptrs,
                        indices_dst=host_indices,
                        k_ptr_src=device_k_data_ptrs,
                        v_ptr_src=device_v_data_ptrs,
                        indices_src=device_indices,
                        kv_cache_dst_stride_bytes=self.layout_dim,
                        kv_cache_src_stride_bytes=self.device_row_stride_bytes,
                        element_size=self.element_dim * self.dtype.itemsize,
                    )
                else:
                    transfer_kv_all_layer_lf_pf(
                        src_k_layers=device_k_data_ptrs,
                        dst_k=self.k_buffer,
                        src_v_layers=device_v_data_ptrs,
                        dst_v=self.v_buffer,
                        src_indices=device_indices,
                        dst_indices=host_indices,
                        item_size=self.token_stride_size,
                        dst_layout_dim=self.layout_dim,
                        num_layers=self.layer_num,
                        **self._device_row_stride_kwargs(
                            "transfer_kv_all_layer_lf_pf", device_is_src=True
                        ),
                    )
            elif self.layout == "page_unified":
                jit_transfer_hicache_all_layer_staged_lf_page_unified(
                    device_k_data_ptrs,
                    device_v_data_ptrs,
                    self._page_ids(device_indices),
                    self._page_ids(host_indices),
                    self.staging_buffer,
                    self.kv_buffer,
                )
            elif self.layout == "page_head":
                self._require_packed_device_rows("transfer_kv_all_layer_lf_ph")
                transfer_kv_all_layer_lf_ph(
                    src_k_layers=device_k_data_ptrs,
                    dst_k=self.k_buffer,
                    src_v_layers=device_v_data_ptrs,
                    dst_v=self.v_buffer,
                    src_indices=device_indices,
                    dst_indices=host_indices,
                    item_size=self.token_stride_size,
                    dst_layout_dim=self.layout_dim,
                    num_layers=self.layer_num,
                    page_size=self.page_size,
                    head_num=self.head_num,
                )
            else:
                raise ValueError(f"Unsupported layout: {self.layout}")
        elif io_backend == "direct":
            if self.layout == "layer_first":
                transfer_kv_direct(
                    src_layers=device_kv_buffers,
                    dst_layers=self.host_kv_data_refs,
                    src_indices=device_indices,
                    dst_indices=host_indices,
                    page_size=self.page_size,
                )
            elif self.layout == "page_first_direct":
                self._require_packed_device_rows("transfer_kv_all_layer_direct_lf_pf")
                transfer_kv_all_layer_direct_lf_pf(
                    src_ptrs=device_kv_buffers,
                    dst_ptrs=[self.k_buffer, self.v_buffer],
                    src_indices=device_indices,
                    dst_indices=host_indices,
                    page_size=self.page_size,
                )
            else:
                raise ValueError(f"Unsupported layout: {self.layout}")
        elif io_backend == "kernel_ascend":
            if self.layout == "page_first_direct":
                for device_k, device_v, host_k, host_v in self._npu_transfer_buffers():
                    transfer_kv_all_layer_kv_split_lf_pf(
                        device_indices=device_indices,
                        host_indices=host_indices,
                        device_k=device_k,
                        host_k=host_k,
                        device_v=device_v,
                        host_v=host_v,
                        page_size=self.page_size,
                        impl="auto",
                    )
            else:
                raise ValueError(f"Unsupported layout: {self.layout}")
        else:
            raise ValueError(f"Unsupported IO backend: {io_backend}")

    def get_data_page(self, index, flat: bool = True) -> torch.Tensor:
        if self.layout == "page_unified":
            page_id = index // self.page_size
            data_page = self.kv_buffer[page_id : page_id + 1]
        elif self.layout == "layer_first":
            data_page = self.kv_buffer[:, :, index : index + self.page_size, :, :]
        elif self.layout == "page_first":
            data_page = self.kv_buffer[:, index : index + self.page_size, :, :, :]
        elif self.layout in ["page_first_direct", "page_head"]:
            real_index = index // self.page_size
            data_page = self.kv_buffer[:, real_index : real_index + 1, :, :, :, :]
        else:
            raise ValueError(f"Unsupported layout: {self.layout}")
        if flat:
            data_page = data_page.flatten()
        return data_page

    def get_dummy_flat_data_page(self) -> torch.Tensor:
        return torch.zeros(
            (2, self.layer_num, self.page_size, self.head_num, self.head_dim),
            dtype=self.dtype,
            device=self.device,
            pin_memory=self.pin_memory,
        ).flatten()

    def set_from_flat_data_page(self, index: int, data_page: torch.Tensor) -> None:
        if self.layout == "page_unified":
            page_id = index // self.page_size
            self.kv_buffer[page_id : page_id + 1] = data_page.reshape(
                self.page_unified_layout.page_dims(1)
            )
        elif self.layout == "layer_first":
            self.kv_buffer[:, :, index : index + self.page_size, :, :] = (
                data_page.reshape(
                    2,
                    self.layer_num,
                    self.page_size,
                    self.head_num,
                    self.head_dim,
                )
            )
        elif self.layout == "page_first":
            self.kv_buffer[:, index : index + self.page_size, :, :, :] = (
                data_page.reshape(
                    2, self.page_size, self.layer_num, self.head_num, self.head_dim
                )
            )
        elif self.layout == "page_first_direct":
            real_index = index // self.page_size
            self.kv_buffer[:, real_index : real_index + 1, :, :, :, :] = (
                data_page.reshape(
                    2, 1, self.layer_num, self.page_size, self.head_num, self.head_dim
                )
            )
        elif self.layout == "page_head":
            real_index = index // self.page_size
            self.kv_buffer[:, real_index : real_index + 1, :, :, :, :] = (
                data_page.reshape(
                    2, 1, self.head_num, self.page_size, self.layer_num, self.head_dim
                )
            )
        else:
            raise ValueError(f"Unsupported layout: {self.layout}")

    def get_split_heads_page_buffer_meta(
        self, indices: torch.Tensor, split_factor: int
    ):
        """
        get meta data for zero copy of heterogeneous ranks' KVCache
        """
        assert self.layout == "page_head"
        assert len(indices) % self.page_size == 0
        assert self.head_num % split_factor == 0
        ptr_list = []
        kv_buffer_data_ptr = self.kv_buffer.data_ptr()
        indices = indices.tolist()
        v_offset = (
            self.layer_num
            * self.size
            * self.head_num
            * self.head_dim
            * self.dtype.itemsize
        )
        for index in range(0, len(indices), self.page_size):
            for head_id in range(0, self.head_num, self.head_num // split_factor):
                k_ptr = (
                    kv_buffer_data_ptr
                    + indices[index]
                    * self.layer_num
                    * self.head_num
                    * self.head_dim
                    * self.dtype.itemsize
                    + head_id
                    * self.page_size
                    * self.layer_num
                    * self.head_dim
                    * self.dtype.itemsize
                )
                v_ptr = k_ptr + v_offset
                ptr_list.append(k_ptr)
                ptr_list.append(v_ptr)
        element_size = (
            self.layer_num
            * self.dtype.itemsize
            * self.page_size
            * self.head_num
            * self.head_dim
            // split_factor
        )
        element_size_list = [element_size] * len(ptr_list)
        return ptr_list, element_size_list

    def get_page_buffer_meta(self, indices):
        """
        meta data for zero copy
        """
        if self.layout == "page_unified":
            return self._page_unified_buffer_meta(indices)
        assert len(indices) % self.page_size == 0
        ptr_list = []
        kv_buffer_data_ptr = self.kv_buffer.data_ptr()
        indices = indices.tolist()
        v_offset = (
            self.layer_num
            * self.size
            * self.head_num
            * self.head_dim
            * self.dtype.itemsize
        )
        if self.layout == "layer_first":
            for index in range(0, len(indices), self.page_size):
                for layer_id in range(self.layer_num):
                    k_ptr = (
                        kv_buffer_data_ptr
                        + indices[index]
                        * self.head_num
                        * self.head_dim
                        * self.dtype.itemsize
                        + layer_id
                        * self.size
                        * self.head_num
                        * self.head_dim
                        * self.dtype.itemsize
                    )
                    v_ptr = k_ptr + v_offset
                    ptr_list.append(k_ptr)
                    ptr_list.append(v_ptr)
            element_size = (
                self.dtype.itemsize * self.page_size * self.head_num * self.head_dim
            )
            element_size_list = [element_size] * len(ptr_list)
        elif self.layout in ["page_first", "page_first_direct", "page_head"]:
            for index in range(0, len(indices), self.page_size):
                k_ptr = (
                    kv_buffer_data_ptr
                    + indices[index]
                    * self.layer_num
                    * self.head_num
                    * self.head_dim
                    * self.dtype.itemsize
                )
                v_ptr = k_ptr + v_offset
                ptr_list.append(k_ptr)
                ptr_list.append(v_ptr)
            element_size = (
                self.layer_num
                * self.dtype.itemsize
                * self.page_size
                * self.head_num
                * self.head_dim
            )
            element_size_list = [element_size] * len(ptr_list)
        else:
            raise ValueError(f"Unsupported layout: {self.layout}")
        if self.token_origins is not None:
            buffers_per_page = 2 * self.layer_num if self.layout == "layer_first" else 2
            origin_ptr = self.token_origins.data_ptr()
            ptrs, sizes = [], []
            for page, index in enumerate(indices[:: self.page_size]):
                start = page * buffers_per_page
                ptrs.extend(ptr_list[start : start + buffers_per_page])
                sizes.extend(element_size_list[start : start + buffers_per_page])
                ptrs.append(origin_ptr + index * 16)
                sizes.append(self.page_size * 16)
            return ptrs, sizes
        return ptr_list, element_size_list

    def is_stride_page_aligned(self, page_size_bytes: int = 4096) -> bool:
        """Return True if per-page strides are multiples of *page_size_bytes*.

        When O_DIRECT is used with any file-based NIXL backend, every data pointer
        passed to the kernel must be page-aligned.  In zero-copy mode the
        pointer for KV page ``p`` is:

            base_ptr + p * page_size * layer_num * head_num * head_dim * itemsize

        For this to be page-aligned (given a page-aligned ``base_ptr``) the per-page
        stride must itself be a multiple of the OS page size.
        """
        if self.layout not in ("page_first", "page_first_direct", "page_head"):
            return False
        stride = (
            self.page_size
            * self.layer_num
            * self.head_num
            * self.head_dim
            * self.dtype.itemsize
        )
        base_aligned = self.kv_buffer.data_ptr() % page_size_bytes == 0
        return base_aligned and stride % page_size_bytes == 0


class MHATokenToKOnlyPoolHost(HostKVCache):
    """Host pool for MiniMax sparse index-K buffers (no index V)."""

    def __init__(
        self,
        buffer_info: IndexKeyBufferInfo,
        anchor_host: MHATokenToKVPoolHost,
        layout: str,
        pin_memory: bool = True,
        device: str = "cpu",
        allocator_type: str = "default",
        io_backend: str = "kernel",
    ):
        buffer_info.validate()
        if (
            buffer_info.key_layout is not IndexKeyLayout.KEY_ROWS
            or buffer_info.compress_ratio != 1
            or buffer_info.page_size != anchor_host.page_size
        ):
            raise ValueError(
                "K-only host requires uncompressed key-row index keys with "
                f"page_size={anchor_host.page_size}, got "
                f"key_layout={buffer_info.key_layout}, "
                f"compress_ratio={buffer_info.compress_ratio}, "
                f"page_size={buffer_info.page_size}"
            )
        first = buffer_info.buffers[0]
        for layer, buffer in enumerate(buffer_info.buffers):
            if buffer.shape[1:] != first.shape[1:] or buffer.dtype != first.dtype:
                raise ValueError(
                    f"K-only buffer[{layer}] has row_shape={tuple(buffer.shape[1:])}, "
                    f"dtype={buffer.dtype}, expected {tuple(first.shape[1:])}, "
                    f"{first.dtype}"
                )
        self._destroyed = False
        if _is_xpu:
            require_kvcacheio_ops(
                pool=type(self).__name__, layout=layout, ops=self._kvcacheio_ops
            )
        self.device_k_buffers = buffer_info.buffers
        self._transfer_device = first.device
        self.page_size = anchor_host.page_size
        self.layout = layout
        self.pin_memory = pin_memory
        self.device = device
        self.allocator = get_allocator_from_storage(allocator_type)
        # HostPoolGroup ANDs this over its pools; this pool skips HostKVCache.__init__
        self.can_use_write_back_jit = False
        self.dtype = first.dtype
        self.head_num, self.head_dim = first.shape[1:]
        self.layer_num = len(self.device_k_buffers)
        # PoolEntry maps model layers onto this compact host buffer axis.
        self.start_layer = 0
        self.end_layer = self.layer_num - 1
        self.element_dim = self.head_num * self.head_dim
        self.token_stride_size = self.element_dim * self.dtype.itemsize
        self.layout_dim = self.token_stride_size * self.layer_num

        self.size = anchor_host.size
        self.page_num = anchor_host.page_num
        self.size_per_token = self.get_size_per_token()

        allocation_bytes, available_bytes = host_memory_preflight(
            self.get_mapping_lengths(), self.allocator, self._transfer_device
        )
        if allocation_bytes > available_bytes:
            raise ValueError(
                f"Not enough host memory for MiniMax index-K hierarchical cache. "
                f"Requesting {allocation_bytes / 1e9:.2f} GB but only have "
                f"{available_bytes / 1e9:.2f} GB free."
            )
        logger.info(
            "Allocating %.2f GB host memory for MiniMax sparse index-K (layout=%s).",
            allocation_bytes / 1e9,
            layout,
        )

        self.init_kv_buffer()
        self.lock = threading.RLock()
        self.clear()

        # Direct IO never calls the JIT kernels, so do not build them.
        self.io_backend = io_backend
        self.can_use_jit = (
            io_backend == "kernel"
            and (_is_cuda or _is_hip)
            and can_use_hicache_jit_kernel(
                page_size=self.page_size, element_size=self.token_stride_size
            )
        )
        self.k_device_ptrs = torch.tensor(
            [x.data_ptr() for x in self.device_k_buffers],
            dtype=torch.uint64,
            device=self._transfer_device,
        )
        if self.layout == "page_first":
            transposed = self.k_buffer.transpose(0, 1)
            self.k_data_refs = [transposed[i] for i in range(self.layer_num)]
        elif self.layout == "layer_first":
            self.k_data_refs = [self.k_buffer[i] for i in range(self.layer_num)]
        else:
            self.k_data_refs = []
        self.k_data_ptrs = make_kernel_ptr_table(
            self.k_data_refs,
            self._transfer_device,
            host_memory_registered=self.pin_memory,
        )

    def destroy(self):
        if self._destroyed:
            return
        if self.pin_memory and (_is_cuda or _is_hip):
            _cuda_host_unregister(self.k_buffer)
        self.k_buffer = None
        self.k_data_refs = []
        super().destroy()

    def get_size_per_token(self):
        return self.head_dim * self.head_num * self.layer_num * self.dtype.itemsize

    def get_ksize_per_token(self):
        return self.get_size_per_token()

    def init_kv_buffer(self):
        if self.layout == "layer_first":
            dims = (self.layer_num, self.size, self.head_num, self.head_dim)
        elif self.layout == "page_first":
            dims = (self.size, self.layer_num, self.head_num, self.head_dim)
        elif self.layout == "page_first_direct":
            dims = (
                self.page_num,
                self.layer_num,
                self.page_size,
                self.head_num,
                self.head_dim,
            )
        else:
            raise ValueError(f"Unsupported layout: {self.layout}")
        alloc_func = ALLOC_MEMORY_FUNCS[self._transfer_device.type]
        self.k_buffer = alloc_func(
            dims,
            dtype=self.dtype,
            device=self.device,
            pin_memory=self.pin_memory,
            allocator=self.allocator,
            registration_granularity_bytes=(
                self.page_size * self.layout_dim
                if self.layout in ("page_first", "page_first_direct")
                else None
            ),
        )

    def get_hybrid_pool_buffer(self):
        return [self.k_buffer]

    if _is_xpu:
        # {io_backend: {layout: kvcacheio ops}} the transfer methods below call,
        # checked at construction; keep in step with their branches.
        # layer_first backs up one layer at a time.
        _kvcacheio_ops = {
            "kernel": {
                "layer_first": ("transfer_kv_per_layer_mla",),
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
        if io_backend == "kernel":
            if self.layout == "layer_first":
                if self.can_use_jit:
                    jit_transfer_hicache_one_layer_mla(
                        page_size=self.page_size,
                        cache_dst=self.device_k_buffers[layer_id],
                        cache_src=self.k_buffer[layer_id],
                        indices_dst=device_indices,
                        indices_src=host_indices,
                        element_dim=self.element_dim,
                    )
                else:
                    transfer_kv_per_layer_mla(
                        src=self.k_buffer[layer_id],
                        dst=self.device_k_buffers[layer_id],
                        src_indices=host_indices,
                        dst_indices=device_indices,
                        item_size=self.token_stride_size,
                    )
            elif self.layout == "page_first":
                if self.can_use_jit:
                    jit_transfer_hicache_one_layer_mla(
                        page_size=self.page_size,
                        cache_dst=self.device_k_buffers[layer_id],
                        cache_src=self.k_data_refs[layer_id],
                        indices_dst=device_indices,
                        indices_src=host_indices,
                        element_dim=self.element_dim,
                    )
                else:
                    transfer_kv_per_layer_mla_pf_lf(
                        src=self.k_buffer,
                        dst=self.device_k_buffers[layer_id],
                        src_indices=host_indices,
                        dst_indices=device_indices,
                        layer_id=layer_id,
                        item_size=self.token_stride_size,
                        src_layout_dim=self.layout_dim,
                    )
            else:
                raise ValueError(f"Unsupported layout: {self.layout}")
        elif io_backend == "direct":
            if self.layout == "layer_first":
                transfer_kv_direct(
                    src_layers=[self.k_buffer[layer_id]],
                    dst_layers=[self.device_k_buffers[layer_id]],
                    src_indices=host_indices,
                    dst_indices=device_indices,
                    page_size=self.page_size,
                )
            elif self.layout == "page_first_direct":
                transfer_kv_per_layer_direct_pf_lf(
                    src_ptrs=[self.k_buffer],
                    dst_ptrs=[self.device_k_buffers[layer_id]],
                    src_indices=host_indices,
                    dst_indices=device_indices,
                    layer_id=layer_id,
                    page_size=self.page_size,
                )
            else:
                raise ValueError(f"Unsupported layout: {self.layout}")
        else:
            raise ValueError(f"Unsupported IO backend: {io_backend}")

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        if io_backend == "kernel":
            if self.layout == "layer_first":
                if self.can_use_jit:
                    for layer_id in range(self.layer_num):
                        jit_transfer_hicache_one_layer_mla(
                            page_size=self.page_size,
                            cache_dst=self.k_buffer[layer_id],
                            cache_src=self.device_k_buffers[layer_id],
                            indices_dst=host_indices,
                            indices_src=device_indices,
                            element_dim=self.element_dim,
                        )
                else:
                    for layer_id in range(self.layer_num):
                        transfer_kv_per_layer_mla(
                            src=self.device_k_buffers[layer_id],
                            dst=self.k_buffer[layer_id],
                            src_indices=device_indices,
                            dst_indices=host_indices,
                            item_size=self.token_stride_size,
                        )
            elif self.layout == "page_first":
                if self.can_use_jit:
                    jit_transfer_hicache_all_layer_mla(
                        page_size=self.page_size,
                        ptr_dst=self.k_data_ptrs,
                        indices_dst=host_indices,
                        ptr_src=self.k_device_ptrs,
                        indices_src=device_indices,
                        cache_dst_stride_bytes=self.layout_dim,
                        cache_src_stride_bytes=self.token_stride_size,
                        element_size=self.element_dim * self.dtype.itemsize,
                    )
                else:
                    transfer_kv_all_layer_mla_lf_pf(
                        src_layers=self.k_device_ptrs,
                        dst=self.k_buffer,
                        src_indices=device_indices,
                        dst_indices=host_indices,
                        item_size=self.token_stride_size,
                        dst_layout_dim=self.layout_dim,
                        num_layers=self.layer_num,
                    )
            else:
                raise ValueError(f"Unsupported layout: {self.layout}")
        elif io_backend == "direct":
            if self.layout == "layer_first":
                transfer_kv_direct(
                    src_layers=self.device_k_buffers,
                    dst_layers=self.k_data_refs,
                    src_indices=device_indices,
                    dst_indices=host_indices,
                    page_size=self.page_size,
                )
            elif self.layout == "page_first_direct":
                transfer_kv_all_layer_direct_lf_pf(
                    src_ptrs=self.device_k_buffers,
                    dst_ptrs=[self.k_buffer],
                    src_indices=device_indices,
                    dst_indices=host_indices,
                    page_size=self.page_size,
                )
            else:
                raise ValueError(f"Unsupported layout: {self.layout}")
        else:
            raise ValueError(f"Unsupported IO backend: {io_backend}")

    def get_data_page(self, index, flat: bool = True) -> torch.Tensor:
        if self.layout == "layer_first":
            data_page = self.k_buffer[:, index : index + self.page_size, :, :]
        elif self.layout == "page_first":
            data_page = self.k_buffer[index : index + self.page_size, :, :, :]
        elif self.layout == "page_first_direct":
            real_index = index // self.page_size
            data_page = self.k_buffer[real_index : real_index + 1, :, :, :, :]
        else:
            raise ValueError(f"Unsupported layout: {self.layout}")
        if flat:
            return data_page.flatten()
        return data_page

    def get_dummy_flat_data_page(self) -> torch.Tensor:
        return torch.zeros(
            (self.layer_num, self.page_size, self.head_num, self.head_dim),
            dtype=self.dtype,
            device=self.device,
            pin_memory=self.pin_memory,
        ).flatten()

    def set_from_flat_data_page(self, index: int, data_page: torch.Tensor) -> None:
        if self.layout == "layer_first":
            self.k_buffer[:, index : index + self.page_size, :, :] = data_page.reshape(
                self.layer_num, self.page_size, self.head_num, self.head_dim
            )
        elif self.layout == "page_first":
            self.k_buffer[index : index + self.page_size, :, :, :] = data_page.reshape(
                self.page_size, self.layer_num, self.head_num, self.head_dim
            )
        elif self.layout == "page_first_direct":
            real_index = index // self.page_size
            self.k_buffer[real_index : real_index + 1, :, :, :, :] = data_page.reshape(
                1, self.layer_num, self.page_size, self.head_num, self.head_dim
            )
        else:
            raise ValueError(f"Unsupported layout: {self.layout}")

    def get_page_buffer_meta(self, indices):
        """Meta data for zero-copy storage I/O."""
        assert len(indices) % self.page_size == 0
        if self.layout not in ["page_first", "page_first_direct"]:
            raise ValueError(f"Unsupported layout: {self.layout}")

        ptr_list = []
        k_buffer_data_ptr = self.k_buffer.data_ptr()
        indices = indices.tolist()
        for index in range(0, len(indices), self.page_size):
            k_ptr = (
                k_buffer_data_ptr
                + indices[index]
                * self.layer_num
                * self.head_num
                * self.head_dim
                * self.dtype.itemsize
            )
            ptr_list.append(k_ptr)
        element_size = (
            self.layer_num
            * self.dtype.itemsize
            * self.page_size
            * self.head_num
            * self.head_dim
        )
        element_size_list = [element_size] * len(ptr_list)
        return ptr_list, element_size_list

    def is_stride_page_aligned(self, page_size_bytes: int = 4096) -> bool:
        # Same layouts and per-page stride as get_page_buffer_meta.
        if self.layout not in ("page_first", "page_first_direct"):
            return False
        stride = self.page_size * self.layout_dim
        base_aligned = self.k_buffer.data_ptr() % page_size_bytes == 0
        return base_aligned and stride % page_size_bytes == 0


class HiSparseMHATokenToKVPoolHost(HiSparseHostPoolMixin, MHATokenToKVPoolHost):
    """Layer-first MHA host pool with page-granular HiSparse allocation."""

    def __init__(
        self,
        buffer_info: MHABufferInfo,
        host_to_device_ratio: float,
        page_size: int,
        *,
        device_capacity_tokens: int,
        start_layer: int,
        end_layer: int,
    ):
        super().__init__(
            buffer_info=buffer_info,
            host_to_device_ratio=host_to_device_ratio,
            host_size=0,
            page_size=page_size,
            layout="layer_first",
            device_capacity_tokens=device_capacity_tokens,
            start_layer=start_layer,
            end_layer=end_layer,
        )

    def get_contiguous_buf_infos(self):
        buffers = self.k_data_refs + self.v_data_refs
        return (
            [buffer.data_ptr() for buffer in buffers],
            [buffer.nbytes for buffer in buffers],
            [buffer[0].nbytes * self.page_size for buffer in buffers],
        )

    def _resolve_load_block_quota(self) -> None:
        # The load below is the AOT transfer_kv_per_layer, which has no CTA quota.
        return None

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
        if io_backend != "kernel" or is_draft:
            raise ValueError(
                "MiniMax M3 HiSparse host transfers require the kernel backend."
            )
        host_layer = layer_id - device_pool.start_layer
        transfer_kv_per_layer(
            src_k=self.k_buffer[host_layer],
            dst_k=device_pool.get_key_buffer(layer_id),
            src_v=self.v_buffer[host_layer],
            dst_v=device_pool.get_value_buffer(layer_id),
            src_indices=host_indices,
            dst_indices=device_indices,
            item_size=self.token_stride_size,
        )

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        if io_backend != "kernel":
            raise ValueError(
                "MiniMax M3 HiSparse host transfers require the kernel backend."
            )
        for layer_id in range(device_pool.start_layer, device_pool.end_layer):
            host_layer = layer_id - device_pool.start_layer
            transfer_kv_per_layer(
                src_k=device_pool.get_key_buffer(layer_id),
                dst_k=self.k_buffer[host_layer],
                src_v=device_pool.get_value_buffer(layer_id),
                dst_v=self.v_buffer[host_layer],
                src_indices=device_indices,
                dst_indices=host_indices,
                item_size=self.token_stride_size,
            )


class AsymmetricMHATokenToKVPoolHost(MHATokenToKVPoolHost):
    """Host KV pool for MHA models whose K and V have different head dims
    (``head_dim != v_head_dim``), e.g. MiMo-V2.

    K and V are stored in two independent host buffers (``self.k_buffer`` and
    ``self.v_buffer``) instead of a single ``(2, ...)`` tensor, so each side
    keeps its native stride. The kernel transfer path dispatches K and V as
    independent single-buffer copies so each side uses its own ``item_size``.
    K/V direct transfers must be dispatched separately because the direct
    kernels derive copy sizes from each call's first tensor.
    """

    def get_ksize_per_token(self):
        return self.head_dim * self.head_num * self.layer_num * self.dtype.itemsize

    def get_mapping_lengths(self) -> list[int]:
        kv_bytes = self.size * self.size_per_token
        k_bytes = self.size * self.get_ksize_per_token()
        return [k_bytes, kv_bytes - k_bytes]

    def init_kv_buffer(self):
        if self.layout == "page_first":
            k_dims = (self.size, self.layer_num, self.head_num, self.head_dim)
            v_dims = (self.size, self.layer_num, self.head_num, self.v_head_dim)
        elif self.layout == "page_first_direct":
            k_dims = (
                self.page_num,
                self.layer_num,
                self.page_size,
                self.head_num,
                self.head_dim,
            )
            v_dims = (
                self.page_num,
                self.layer_num,
                self.page_size,
                self.head_num,
                self.v_head_dim,
            )
        else:
            raise ValueError(
                f"Unsupported layout for models with head_dim != v_head_dim: "
                f"{self.layout}; expected 'page_first' or 'page_first_direct'."
            )

        # token_stride_size / layout_dim are intentionally NOT set: K and V
        # have different strides, so any caller that reaches for a single
        # shared stride is a bug. Such callers will fail loudly with
        # AttributeError rather than silently use the K stride for V copies.

        alloc_func = ALLOC_MEMORY_FUNCS[self._transfer_device.type]
        k_buffer = alloc_func(
            k_dims,
            dtype=self.dtype,
            device=self.device,
            pin_memory=self.pin_memory,
            allocator=self.allocator,
            registration_granularity_bytes=self.page_size * self._k_layout_dim(),
        )
        v_buffer = alloc_func(
            v_dims,
            dtype=self.dtype,
            device=self.device,
            pin_memory=self.pin_memory,
            allocator=self.allocator,
            registration_granularity_bytes=self.page_size * self._v_layout_dim(),
        )
        return (k_buffer, v_buffer)

    def _k_token_stride_size(self) -> int:
        return self.head_num * self.head_dim * self.dtype.itemsize

    def _v_token_stride_size(self) -> int:
        return self.head_num * self.v_head_dim * self.dtype.itemsize

    def _k_layout_dim(self) -> int:
        return self._k_token_stride_size() * self.layer_num

    def _v_layout_dim(self) -> int:
        return self._v_token_stride_size() * self.layer_num

    def _flat_page_unsupported(self) -> NotImplementedError:
        return NotImplementedError(
            "Models with head_dim != v_head_dim do not support the flat-page "
            "interface used by HiCache L3 storage backends {hf3fs, eic, nixl}. "
            "Use a backend that does not use this interface (e.g. mooncake, simm)."
        )

    if _is_xpu:
        # {io_backend: {layout: kvcacheio ops}} the transfer methods below call,
        # checked at construction; keep in step with their branches.
        _kvcacheio_ops = {
            "kernel": {
                "page_first": (
                    "transfer_kv_per_layer_mla_pf_lf",
                    "transfer_kv_all_layer_mla_lf_pf",
                ),
            },
            "direct": {
                "page_first_direct": (
                    "transfer_kv_per_layer_direct_pf_lf",
                    "transfer_kv_all_layer_direct_lf_pf",
                ),
            },
        }

    def _resolve_load_block_quota(self) -> None:
        # The per-layer load is the AOT transfer_kv_per_layer_mla_pf_lf; no CTA quota.
        return None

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
        if not is_draft and not 0 <= layer_id < self.target_layer_num:
            return
        host_layer_id = layer_id

        if io_backend != "kernel_ascend":
            device_k = self.device_k_buffers[layer_id]
            device_v = self.device_v_buffers[layer_id]

        if io_backend == "kernel":
            if self.layout != "page_first":
                raise ValueError(
                    f"Unsupported layout for models with head_dim != v_head_dim "
                    f"and io_backend='kernel': {self.layout}; expected 'page_first'."
                )
            transfer_kv_per_layer_mla_pf_lf(
                src=self.k_buffer,
                dst=device_k,
                src_indices=host_indices,
                dst_indices=device_indices,
                layer_id=host_layer_id,
                item_size=self._k_token_stride_size(),
                src_layout_dim=self._k_layout_dim(),
            )
            transfer_kv_per_layer_mla_pf_lf(
                src=self.v_buffer,
                dst=device_v,
                src_indices=host_indices,
                dst_indices=device_indices,
                layer_id=host_layer_id,
                item_size=self._v_token_stride_size(),
                src_layout_dim=self._v_layout_dim(),
            )
        elif io_backend == "direct":
            if self.layout != "page_first_direct":
                raise ValueError(
                    f"Unsupported layout for models with head_dim != v_head_dim "
                    f"and io_backend='direct': {self.layout}; expected "
                    "'page_first_direct'."
                )
            transfer_kv_per_layer_direct_pf_lf(
                src_ptrs=[self.k_buffer],
                dst_ptrs=[device_k],
                src_indices=host_indices,
                dst_indices=device_indices,
                layer_id=host_layer_id,
                page_size=self.page_size,
            )
            transfer_kv_per_layer_direct_pf_lf(
                src_ptrs=[self.v_buffer],
                dst_ptrs=[device_v],
                src_indices=host_indices,
                dst_indices=device_indices,
                layer_id=host_layer_id,
                page_size=self.page_size,
            )
        else:
            raise ValueError(
                f"Unsupported IO backend for models with head_dim != v_head_dim: "
                f"{io_backend}; expected 'kernel' or 'direct'."
            )

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        device_k_data_ptrs = self.device_k_data_ptrs
        device_v_data_ptrs = self.device_v_data_ptrs
        device_k_buffers = self.device_k_buffers
        device_v_buffers = self.device_v_buffers
        if io_backend == "kernel":
            if self.layout != "page_first":
                raise ValueError(
                    f"Unsupported layout for models with head_dim != v_head_dim "
                    f"and io_backend='kernel': {self.layout}; expected 'page_first'."
                )
            if self.can_use_write_back_jit:
                jit_transfer_hicache_all_layer_mla_staged_lf_pf(
                    ptr_src=device_k_data_ptrs,
                    src_indices=device_indices,
                    dst_indices=host_indices,
                    staging=self.staging_k_buffer,
                    dst=self.k_buffer,
                    page_size=self.page_size,
                )
                jit_transfer_hicache_all_layer_mla_staged_lf_pf(
                    ptr_src=device_v_data_ptrs,
                    src_indices=device_indices,
                    dst_indices=host_indices,
                    staging=self.staging_v_buffer,
                    dst=self.v_buffer,
                    page_size=self.page_size,
                )
            else:
                transfer_kv_all_layer_mla_lf_pf(
                    src_layers=device_k_data_ptrs,
                    dst=self.k_buffer,
                    src_indices=device_indices,
                    dst_indices=host_indices,
                    item_size=self._k_token_stride_size(),
                    dst_layout_dim=self._k_layout_dim(),
                    num_layers=self.layer_num,
                )
                transfer_kv_all_layer_mla_lf_pf(
                    src_layers=device_v_data_ptrs,
                    dst=self.v_buffer,
                    src_indices=device_indices,
                    dst_indices=host_indices,
                    item_size=self._v_token_stride_size(),
                    dst_layout_dim=self._v_layout_dim(),
                    num_layers=self.layer_num,
                )
        elif io_backend == "direct":
            if self.layout != "page_first_direct":
                raise ValueError(
                    f"Unsupported layout for models with head_dim != v_head_dim "
                    f"and io_backend='direct': {self.layout}; expected "
                    "'page_first_direct'."
                )
            transfer_kv_all_layer_direct_lf_pf(
                src_ptrs=device_k_buffers,
                dst_ptrs=[self.k_buffer],
                src_indices=device_indices,
                dst_indices=host_indices,
                page_size=self.page_size,
            )
            transfer_kv_all_layer_direct_lf_pf(
                src_ptrs=device_v_buffers,
                dst_ptrs=[self.v_buffer],
                src_indices=device_indices,
                dst_indices=host_indices,
                page_size=self.page_size,
            )
        else:
            raise ValueError(
                f"Unsupported IO backend for models with head_dim != v_head_dim: "
                f"{io_backend}; expected 'kernel' or 'direct'."
            )

    def get_data_page(self, index, flat: bool = True) -> torch.Tensor:
        raise self._flat_page_unsupported()

    def get_dummy_flat_data_page(self) -> torch.Tensor:
        raise self._flat_page_unsupported()

    def set_from_flat_data_page(self, index: int, data_page: torch.Tensor) -> None:
        raise self._flat_page_unsupported()

    def get_split_heads_page_buffer_meta(
        self, indices: torch.Tensor, split_factor: int
    ):
        raise NotImplementedError(
            "get_split_heads_page_buffer_meta requires layout='page_head', "
            "which is not supported for models with head_dim != v_head_dim."
        )

    def get_page_buffer_meta(self, indices):
        assert len(indices) % self.page_size == 0
        if self.layout not in ("page_first", "page_first_direct"):
            raise ValueError(
                f"Unsupported layout for models with head_dim != v_head_dim: "
                f"{self.layout}"
            )
        indices = indices.tolist()
        k_base_ptr = self.k_buffer.data_ptr()
        v_base_ptr = self.v_buffer.data_ptr()
        k_element_size = (
            self.layer_num
            * self.dtype.itemsize
            * self.page_size
            * self.head_num
            * self.head_dim
        )
        v_element_size = (
            self.layer_num
            * self.dtype.itemsize
            * self.page_size
            * self.head_num
            * self.v_head_dim
        )
        ptr_list = []
        element_size_list = []
        if self.layout == "page_first_direct":
            k_index_stride = (
                self.layer_num * self.page_size * self.head_num * self.head_dim
            )
            v_index_stride = (
                self.layer_num * self.page_size * self.head_num * self.v_head_dim
            )
        else:
            k_index_stride = self.layer_num * self.head_num * self.head_dim
            v_index_stride = self.layer_num * self.head_num * self.v_head_dim
        for index in range(0, len(indices), self.page_size):
            buffer_index = (
                indices[index] // self.page_size
                if self.layout == "page_first_direct"
                else indices[index]
            )
            k_ptr = k_base_ptr + buffer_index * k_index_stride * self.dtype.itemsize
            v_ptr = v_base_ptr + buffer_index * v_index_stride * self.dtype.itemsize
            ptr_list.extend([k_ptr, v_ptr])
            element_size_list.extend([k_element_size, v_element_size])
        return ptr_list, element_size_list

    def is_stride_page_aligned(self, page_size_bytes: int = 4096) -> bool:
        if self.layout not in ("page_first", "page_first_direct"):
            return False
        k_stride = (
            self.page_size
            * self.layer_num
            * self.head_num
            * self.head_dim
            * self.dtype.itemsize
        )
        v_stride = (
            self.page_size
            * self.layer_num
            * self.head_num
            * self.v_head_dim
            * self.dtype.itemsize
        )
        base_aligned = (
            self.k_buffer.data_ptr() % page_size_bytes == 0
            and self.v_buffer.data_ptr() % page_size_bytes == 0
        )
        return (
            base_aligned
            and k_stride % page_size_bytes == 0
            and v_stride % page_size_bytes == 0
        )


def get_mha_host_pool_cls(buffer_info: MHABufferInfo) -> type:
    scale_layout = buffer_info.scales.layout if buffer_info.scales is not None else None
    if scale_layout in (
        KVScaleLayout.MXFP8_INTERLEAVED,
        KVScaleLayout.MXFP8_MODELSLIM_K_DYNAMIC_V_PER_CHANNEL,
    ):
        if buffer_info.head_dim != buffer_info.v_head_dim:
            raise NotImplementedError(
                "MXFP8 HiCache does not support asymmetric K/V head dimensions yet."
            )
        from sglang.srt.mem_cache.pool_host.mha_mxfp8 import (
            MHATokenToKVPoolMXFP8Host,
            NPUModelSlimMXFP8KDynamicVPerChannelHost,
        )

        if scale_layout == KVScaleLayout.MXFP8_MODELSLIM_K_DYNAMIC_V_PER_CHANNEL:
            return NPUModelSlimMXFP8KDynamicVPerChannelHost
        return MHATokenToKVPoolMXFP8Host
    if buffer_info.head_dim != buffer_info.v_head_dim:
        return AsymmetricMHATokenToKVPoolHost
    return MHATokenToKVPoolHost
