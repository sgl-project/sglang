from __future__ import annotations

import abc
import logging
import threading
from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import NamedTuple, Optional, Protocol, TypeGuard, Union

import torch

from sglang.kernels.ops.kvcache.hicache import (
    can_use_page_unified_load_back_jit_kernel,
    can_use_page_unified_write_back_jit_kernel,
)
from sglang.srt.mem_cache.host_memory import available_host_memory_bytes
from sglang.srt.mem_cache.pool_host._kvcacheio import (
    xpu_transfer_ops_take_row_stride,
)
from sglang.srt.mem_cache.pool_host.common import (
    HostTensorAllocator,
    _cuda_host_unregister,
    device_uses_allocator,
    get_allocator_from_storage,
    hip_host_memory_is_gtt,
)
from sglang.srt.mem_cache.pool_host.page_unified import PageUnifiedLayout
from sglang.srt.mem_cache.storage.mmap.mmap_allocator import (
    HUGEPAGE_MODE_OFF,
    HUGEPAGE_MODE_PREFER,
    HUGEPAGE_MODE_REQUIRED,
    hugepage_mode,
    hugepage_size_requested,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_cuda, is_hip, is_xpu

logger = logging.getLogger(__name__)

_is_cuda = is_cuda()
_is_xpu = is_xpu()
_is_hip = is_hip()

# Host RAM to leave free when sizing HiCache pools (OS, other processes).
HICACHE_HOST_MEMORY_RESERVE_BYTES: int = 10 * (1024**3)

_WRITE_BACK_STAGING_PAGE_CHUNK = 64


def fixed_host_token_capacity(host_size: float, size_per_token: int) -> int:
    """Tokens a --hicache-size host pool holds, before the padding page."""
    return int(host_size * 1e9 // size_per_token)


def prepare_page_unified_write_back_staging(
    geometry: PageUnifiedLayout,
    *,
    dtype: torch.dtype,
    device: torch.device,
    page_capacity: int | None = None,
    staging: torch.Tensor | None = None,
) -> torch.Tensor:
    """Prepare scratch before KV sizing, or reuse it when the host pool is built.

    ``page_capacity`` bounds the scratch by the host pool's pages; None leaves
    only the per-round chunk.
    """
    if not (
        (_is_cuda or _is_hip)
        and can_use_page_unified_write_back_jit_kernel(
            group_bytes=geometry.group_bytes, is_mla=geometry.is_mla
        )
        and can_use_page_unified_load_back_jit_kernel(group_bytes=geometry.group_bytes)
    ):
        row_kind = "latent" if geometry.is_mla else "head-group"
        raise ValueError(
            "the 'page_unified' host layout requires the staged write-back "
            "and load-back JIT kernels, which could not be built for a "
            f"{geometry.group_bytes}-byte {row_kind} row."
        )
    page_num = _WRITE_BACK_STAGING_PAGE_CHUNK
    if page_capacity is not None:
        page_num = min(page_capacity, page_num)
    shape = geometry.page_dims(page_num)
    if staging is None:
        return torch.empty(shape, dtype=dtype, device=device)
    if (
        not isinstance(staging, torch.Tensor)
        or staging.dtype != dtype
        or staging.device != torch.device(device)
        or not staging.is_contiguous()
        or tuple(staging.shape[1:]) != shape[1:]
        or staging.shape[0] < shape[0]
    ):
        raise ValueError(
            "HiCache page_unified staging geometry changed after preparation"
        )
    return staging


_host_memory_budget: ContextVar[Optional[tuple[int, int]]] = ContextVar(
    "hicache_host_memory_budget", default=None
)


def uses_shared_host_layout(host_pool: object) -> TypeGuard[HostKVCache]:
    return (
        isinstance(host_pool, HostKVCache)
        and host_pool.shared_allocation_domain is not None
    )


def shared_host_layout_domains(host_pools: Iterable[object]) -> list:
    domains = []
    seen = set()
    for pool in host_pools:
        if not uses_shared_host_layout(pool):
            continue
        domain = pool.shared_allocation_domain
        if id(domain) not in seen:
            seen.add(id(domain))
            domains.append(domain)
    return domains


@contextmanager
def host_memory_budget_scope(budget: Union[int, tuple[int, int]]):
    """Book every pool built inside against one snapshot, not re-sampled psutil.

    The snapshot is a (plain RAM, hugetlb pool) pair, so each booking stays in
    the memory type its mappings will actually use; a bare int is plain RAM.
    """
    token = _host_memory_budget.set(
        budget if isinstance(budget, tuple) else (budget, 0)
    )
    try:
        yield
    finally:
        _host_memory_budget.reset(token)


def ranks_per_host() -> int:
    """Return the launch ranks per host, assuming uniform placement.

    Avoid a collective: ranks may construct different numbers of host pools.
    """
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return 1
    try:
        launch_world_size = get_parallel().launch_world_size
    except (RuntimeError, ValueError):
        return 1
    if launch_world_size == 1:
        return 1
    return max(launch_world_size // get_parallel().nnodes, 1)


def _hugetlb_supported(
    allocator: Optional[Union[HostTensorAllocator, type[HostTensorAllocator]]],
    device: Optional[Union[str, torch.device]],
) -> bool:
    return (
        allocator is not None
        and device is not None
        and device_uses_allocator(device)
        and allocator.supports_hugetlb()
        # hipHostMalloc takes no hugepages, so its pools get no hugetlb credit
        and not hip_host_memory_is_gtt(allocator)
    )


def _hugetlb_page_size_and_mode(
    allocator: Optional[Union[HostTensorAllocator, type[HostTensorAllocator]]],
    device: Optional[Union[str, torch.device]],
) -> tuple[int, str]:
    if not _hugetlb_supported(allocator, device):
        return 0, HUGEPAGE_MODE_OFF
    page_size = hugepage_size_requested()
    mode = hugepage_mode(page_size)
    if mode == HUGEPAGE_MODE_REQUIRED and page_size == 0:
        raise ValueError(
            "SGLANG_HUGEPAGE_MODE=required requires SGLANG_HUGEPAGE_SIZE=2MB or 1GB."
        )
    if page_size == 0:
        return 0, HUGEPAGE_MODE_OFF
    return page_size, mode


def _host_memory_allocation_bytes(
    mapping_lengths: Iterable[int],
    *,
    hugetlb_bookable_bytes: int,
    page_size_and_mode: tuple[int, str],
) -> tuple[int, int]:
    """The (plain, hugetlb) bytes the given mapping lengths will occupy.

    With normal pages this is the plain sum. With hugepages each mapping
    rounds up to a whole page on its own (alloc_mmap). ``prefer`` charges the
    rounded total while the whole batch still fits the hugetlb pool, and
    falls back to the plain sum beyond that.
    """
    lengths = list(mapping_lengths)
    plain = sum(lengths)
    page_size, mode = page_size_and_mode
    if page_size == 0 or mode == HUGEPAGE_MODE_OFF:
        return plain, 0
    rounded = [-(-length // page_size) * page_size for length in lengths]
    if mode == HUGEPAGE_MODE_REQUIRED:
        return 0, sum(rounded)
    if sum(rounded) <= hugetlb_bookable_bytes:
        return 0, sum(rounded)
    return plain, 0


def host_memory_budget_plain_hugetlb(
    allocator: Optional[Union[HostTensorAllocator, type[HostTensorAllocator]]] = None,
    device: Optional[Union[str, torch.device]] = None,
    *,
    auto_size: bool = False,
    free_hugetlb_bytes: Optional[int] = None,
    page_size_and_mode: Optional[tuple[int, str]] = None,
) -> tuple[int, int]:
    """The (plain RAM, hugetlb pool) bytes this rank may claim for HiCache.

    Bound machine availability by the visible cgroup limits before splitting
    among local ranks. Independent engines with separate container budgets
    therefore size against their own remaining allowance.
    Auto-sizing requires successful cgroup discovery; explicit pool sizing
    can fall back to checking host availability when discovery fails.
    The pool is credited only when ``allocator`` (an instance, or its class
    before the pools are built) maps MAP_HUGETLB for ``device``; the reserve
    stays on plain RAM.
    """
    plain = (
        available_host_memory_bytes(allow_cgroup_fallback=not auto_size)
        - HICACHE_HOST_MEMORY_RESERVE_BYTES
    )
    pool = 0
    page_size, mode = page_size_and_mode or _hugetlb_page_size_and_mode(
        allocator, device
    )
    if mode != HUGEPAGE_MODE_OFF:
        pool = (
            allocator.free_hugetlb_bytes()
            if free_hugetlb_bytes is None
            else free_hugetlb_bytes
        )
    ranks = ranks_per_host()
    # ROCm pins host memory only up to the amdgpu TTM page limit and free GTT
    if is_hip():
        from sglang.srt.mem_cache.pool_host.rocm_budget import clamp_plain_budget

        plain_share = clamp_plain_budget(plain=plain // ranks, allocator=allocator)
        return plain_share, pool // ranks
    return plain // ranks, pool // ranks


def host_memory_budget_from_plain_hugetlb(
    plain: int,
    hugetlb: int,
    allocator: Optional[Union[HostTensorAllocator, type[HostTensorAllocator]]] = None,
    device: Optional[Union[str, torch.device]] = None,
    *,
    page_size_and_mode: Optional[tuple[int, str]] = None,
) -> int:
    """The zero-charge available bytes for an already-sampled (plain, hugetlb) budget.

    Deriving sizing and scope from one snapshot keeps them consistent;
    re-sampling in between could hand each a different budget.
    """
    page_size, mode = page_size_and_mode or _hugetlb_page_size_and_mode(
        allocator, device
    )
    if mode == HUGEPAGE_MODE_PREFER:
        if hugetlb == 0:
            return plain
        return max(plain, hugetlb // page_size * page_size)
    if mode == HUGEPAGE_MODE_REQUIRED:
        return hugetlb // page_size * page_size
    return plain


class HostMemoryPreflight(NamedTuple):
    """allocation_bytes for a batch and the available_bytes before booking it."""

    allocation_bytes: int
    available_bytes: int


def host_memory_preflight(
    mapping_lengths: Iterable[int] = (),
    allocator: Optional[Union[HostTensorAllocator, type[HostTensorAllocator]]] = None,
    device: Optional[Union[str, torch.device]] = None,
    *,
    auto_size: bool = False,
    book: bool = True,
) -> HostMemoryPreflight:
    """Charge mapping_lengths against this rank's HiCache host-memory budget.

    Returns the batch's allocation size -- each MAP_HUGETLB mapping rounds
    up to a whole hugepage -- and the available bytes before booking.

    Plain RAM and the hugetlb pool are alternatives, not a sum. The pool is
    credited only when ``allocator`` maps MAP_HUGETLB for ``device``. The
    split is a snapshot, not a reservation: a mapping that loses the hugetlb
    race at mmap time still lands on plain RAM.

    ``book=False`` only inspects the scope budget without charging it, for
    aggregate stack-level checks whose constituent pools bill themselves at
    construction.
    """
    available = _host_memory_budget.get()
    if available is not None:
        plain_rem, pool_rem = available
        page_size_and_mode = _hugetlb_page_size_and_mode(allocator, device)
        plain_part, pool_part = _host_memory_allocation_bytes(
            mapping_lengths,
            hugetlb_bookable_bytes=pool_rem,
            page_size_and_mode=page_size_and_mode,
        )
        total = plain_part + pool_part
        if plain_part <= plain_rem and pool_part <= pool_rem:
            _, mode = page_size_and_mode
            plain_fallback = (
                mode == HUGEPAGE_MODE_PREFER and plain_part > 0 and pool_part == 0
            )
            if book:
                if plain_fallback:
                    pool_rem = 0  # a plain fallback drains the live pool's rest
                _host_memory_budget.set((plain_rem - plain_part, pool_rem - pool_part))
            # available_bytes predates the booking (and the pool-bucket close).
            if plain_fallback:
                # An all-plain charge is measured unaligned, as outside a scope.
                free = max(*available) if available[1] > 0 else available[0]
            else:
                free = host_memory_budget_from_plain_hugetlb(
                    *available, allocator, device, page_size_and_mode=page_size_and_mode
                )
            return HostMemoryPreflight(total, free)
        # The binding bucket reports what this split could have booked against.
        return HostMemoryPreflight(
            total, min(plain_rem + pool_part, plain_part + pool_rem)
        )

    # One snapshot per call: page size and mode derived and the pool read
    # once. The split bills against this rank's pool share, not the
    # host-wide pool.
    page_size_and_mode = _hugetlb_page_size_and_mode(allocator, device)
    _, mode = page_size_and_mode
    free_hugetlb = allocator.free_hugetlb_bytes() if mode != HUGEPAGE_MODE_OFF else 0
    plain, pool = host_memory_budget_plain_hugetlb(
        allocator,
        device,
        auto_size=auto_size,
        free_hugetlb_bytes=free_hugetlb,
        page_size_and_mode=page_size_and_mode,
    )
    plain_part, pool_part = _host_memory_allocation_bytes(
        mapping_lengths,
        hugetlb_bookable_bytes=pool,
        page_size_and_mode=page_size_and_mode,
    )
    total = plain_part + pool_part
    if mode == HUGEPAGE_MODE_PREFER:
        if plain_part > plain or pool_part > pool:
            return HostMemoryPreflight(total, min(plain + pool_part, plain_part + pool))
        if pool_part == 0 and plain_part > 0:
            return HostMemoryPreflight(total, max(plain, pool) if pool > 0 else plain)
    return HostMemoryPreflight(
        total,
        host_memory_budget_from_plain_hugetlb(
            plain, pool, allocator, device, page_size_and_mode=page_size_and_mode
        ),
    )


def sync_fixed_hicache_size(size: int, host_size: int) -> int:
    """Sync fixed-size HiCache token capacity across PP ranks.

    A fixed --hicache-size is specified in GB, but each PP stage may have a
    different bytes/token because it owns different layers. Use the global
    minimum token capacity within the PP group so all stages expose the same
    host-cache capacity.
    Ratio-based sizing already derives from the synced device pool size.
    """
    if host_size <= 0 or not torch.distributed.is_available():
        return size

    if not torch.distributed.is_initialized():
        return size

    try:
        from sglang.srt.runtime_context import get_parallel

        pp_group = get_parallel().pp_group
    except RuntimeError:
        return size

    if pp_group.world_size <= 1:
        return size

    tensor = torch.tensor(size, dtype=torch.int64)
    torch.distributed.all_reduce(
        tensor,
        op=torch.distributed.ReduceOp.MIN,
        group=pp_group.cpu_group,
    )
    synced_size = int(tensor.item())

    if synced_size != size:
        logger.info(
            "Sync fixed-size HiCache host token capacity from %d to %d.",
            size,
            synced_size,
        )
    return synced_size


def _iter_tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tensors(item)


def synchronized(func):
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        with self.lock:
            return func(self, *args, **kwargs)

    return wrapper


class HostToDeviceLayerLoader(Protocol):
    """Loads layers for one fixed pair of physical index tensors."""

    def __call__(
        self,
        device_pool,
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        layer_id: int,
        io_backend: str,
        *,
        is_draft: bool = False,
    ) -> None: ...


class HostKVCache(abc.ABC):
    dcp_size = 1
    dcp_rank = 0
    shared_allocation_domain = None
    stores_page_envelope = False
    # Names this pool's page byte format in storage keys when it has one of its
    # own, so pages persisted in another format miss instead of loading.
    storage_format_tag: Optional[str] = None
    # Page strides are multiples of this many bytes (get_storage_page_align); the
    # bytes from a page's end up to the next multiple belong to that page.
    storage_page_align = 1
    # Whether a retraction backup into this pool needs the host to wait for its copy.
    backup_needs_host_wait = False

    def __init__(
        self,
        *,
        dtype: torch.dtype,
        device_capacity_tokens: int,
        size_per_token: int,
        start_layer: int,
        end_layer: int,
        host_to_device_ratio: float,
        host_size: int,
        page_size: int,
        layout: str,
        pin_memory: bool,
        device: str,
        allocator_type: str = "default",
        dcp_size: int = 1,
        dcp_rank: int = 0,
        pool_label: str = "kv",
        is_dummy: bool = False,
        host_token_capacity: int | None = None,
    ):
        """Allocate host pages from geometry prepared by the concrete host pool."""
        self.pool_label = pool_label
        # page_size arrives widened (x dcp_size); size/page_size/page_num are physical.
        self.dcp_size = dcp_size
        self.dcp_rank = dcp_rank
        assert page_size % dcp_size == 0, (
            f"HiCache host pool page_size ({page_size}) must be a multiple of "
            f"dcp_size ({dcp_size}); expected the widened page from the DCP "
            "paged allocator."
        )
        self.page_size = page_size // dcp_size
        self.layout = layout
        self.pin_memory = pin_memory
        self.device = device
        self.allocator = get_allocator_from_storage(allocator_type)
        self.can_use_write_back_jit = False

        self.dtype = dtype
        self.size_per_token = size_per_token
        self.device_capacity_tokens = device_capacity_tokens
        if host_token_capacity is not None:
            if host_token_capacity <= 0 or host_token_capacity % self.page_size:
                raise ValueError(
                    "Host token capacity must be positive and page-aligned, got "
                    f"{host_token_capacity} for page_size={self.page_size}"
                )
            self.size = host_token_capacity
            self.page_num = self.size // self.page_size
        else:
            if host_size > 0:
                self.size = sync_fixed_hicache_size(
                    fixed_host_token_capacity(host_size, self.size_per_token),
                    host_size,
                )
            else:
                self.size = int(device_capacity_tokens * host_to_device_ratio)
            # Reserve the padding page only when sizing an independent pool.
            self.page_num = self.size // self.page_size + 1
            self.size = self.page_num * self.page_size
        self.start_layer = start_layer
        self.end_layer = end_layer
        if not is_dummy:
            self._allocate_host_buffer()
        self.lock = threading.RLock()
        # Flushes must not repopulate free slots while backing storage is absent.
        self._host_memory_released = False
        self.clear()

    @property
    def _budget_device(self):
        """Device the host-memory budget of this pool is accounted against."""
        # Mamba pools budget on the state buffers, the rest on the KV pool device.
        return getattr(self, "_transfer_device", None) or self._buffer_device

    def _allocation_preflight(self) -> tuple[int, int]:
        """(requested, available) host bytes for this pool's whole mapping."""
        return host_memory_preflight(
            self.get_mapping_lengths(), self.allocator, self._budget_device
        )

    def _requested_host_memory_bytes(self) -> int:
        """Host bytes this pool releases when it is offloaded (log/accounting)."""
        if getattr(self, "_is_dummy", False):
            return 0
        return sum(self.get_mapping_lengths())

    def _check_host_memory_available(self) -> int:
        """Raise unless the host can hold this pool; return the requested bytes."""
        allocation_bytes, available_bytes = self._allocation_preflight()
        if allocation_bytes > available_bytes:
            raise ValueError(
                f"Not enough host memory available. Requesting "
                f"{allocation_bytes / 1e9:.2f} GB but only have "
                f"{available_bytes / 1e9:.2f} GB free. Please reduce the "
                f"size of the hierarchical cache."
            )
        return allocation_bytes

    def _allocate_host_buffer(self) -> None:
        if self.size <= self.device_capacity_tokens:
            logger.warning(
                "HiCache %s host pool (%d tokens) is smaller than the device pool (%d tokens);"
                "L2 cache effectiveness is reduced."
                "Consider increasing --hicache-ratio (or --hicache-size) for higher L2 cache hit rate.",
                self.pool_label,
                self.size,
                self.device_capacity_tokens,
            )

        allocation_bytes = self._check_host_memory_available()
        draft_layer_num = self.layer_num - self.target_layer_num
        if draft_layer_num > 0:
            logger.info(
                "Allocating %s hierarchical KV host pool: %d tokens, "
                "%.2f GB host memory, packed MTP KV layers: "
                "target_layers=%d, draft_layers=%d, total_layers=%d.",
                self.pool_label,
                self.size,
                allocation_bytes / 1e9,
                self.target_layer_num,
                draft_layer_num,
                self.layer_num,
            )
        else:
            logger.info(
                "Allocating %s hierarchical KV host pool: %d tokens, %.2f GB host memory.",
                self.pool_label,
                self.size,
                allocation_bytes / 1e9,
            )

        self._init_host_buffers()

    def _init_host_buffers(self) -> None:
        """Allocate the pool's host buffers (also used to rebuild them on resume)."""
        self.kv_buffer = self.init_kv_buffer()
        self.fd = getattr(self.allocator, "fd", None)

    def _rebuild_host_buffers(self) -> None:
        """Re-allocate host buffers and the views built on top of them."""
        self._init_host_buffers()
        self._post_init_host_buffers()

    def _post_init_host_buffers(self) -> None:
        """Rebuild per-layer views/pointer tables derived from the host buffers.

        Subclasses that cache views into their host buffer override this; it is
        called after every (re)allocation of those buffers.
        """

    # Payload buffers to drop when the pool is offloaded. Subclasses with more
    # than the fused kv_buffer list all of them.
    def _host_buffer_attr_names(self) -> tuple[str, ...]:
        return ("kv_buffer",)

    # Views/pointer tables that must not outlive the buffers they point into.
    def _host_derived_attr_names(self) -> tuple[str, ...]:
        return (
            "host_kv_data_refs",
            "k_data_refs",
            "v_data_refs",
            "k_data_ptrs",
            "v_data_ptrs",
            "data_refs",
            "data_ptrs",
            "index_k_data_refs",
            "index_k_data_ptrs",
            "index_k_device_ptrs",
        )

    # A failed unregister leaves the buffer owned by this pool until a retry.
    _host_cleanup_pending = False

    def _release_host_buffers(self) -> None:
        """Drop every host buffer and view; unregister pinned CUDA/ROCm memory."""
        self._host_cleanup_pending = True
        seen_ptrs = set()
        for attr in self._host_derived_attr_names():
            if getattr(self, attr, None) is not None:
                setattr(self, attr, None)
        for attr in self._host_buffer_attr_names():
            value = getattr(self, attr, None)
            if value is not None and self.pin_memory and (_is_cuda or _is_hip):
                for tensor in _iter_tensors(value):
                    ptr = tensor.data_ptr()
                    if tensor.numel() and ptr and ptr not in seen_ptrs:
                        seen_ptrs.add(ptr)
                        _cuda_host_unregister(tensor, strict=True)
            setattr(self, attr, None)
        self.kv_buffer = None
        self._host_cleanup_pending = False

    @property
    def _host_pool_label(self) -> str:
        """Pool name for logs; not every host pool sets ``pool_label``."""
        return getattr(self, "pool_label", type(self).__name__)

    @synchronized
    def release_memory_occupation(self) -> None:
        """Free the host KV pool (capacity included) until resume_memory_occupation().

        Idempotent. The KV content is dropped, not kept: a resume allocates a
        fresh, empty pool of the same geometry.
        """
        if getattr(self, "_destroyed", False):
            return
        if self._host_memory_released and not self._host_cleanup_pending:
            return
        # Keep the pool unusable and "empty" while offloaded: no free slots, so
        # an unguarded alloc() cannot hand out slots into a freed buffer.
        self.mem_state = torch.empty((0,), dtype=torch.uint8, device=self.device)
        self.free_slots = torch.empty((0,), dtype=torch.int64)
        self.release_slots = []
        self.num_release_slots = 0
        self.slot_used = torch.empty((0,), dtype=torch.bool)
        self._host_memory_released = True
        self._release_host_buffers()
        logger.info(
            "Released %.2f GB of HiCache host buffers for pool %s.",
            self._requested_host_memory_bytes() / 1e9,
            self._host_pool_label,
        )

    @synchronized
    def resume_memory_occupation(self) -> None:
        """Re-allocate the host pool released by release_memory_occupation()."""
        if not self._host_memory_released:
            return
        if self._host_cleanup_pending:
            self._release_host_buffers()
        # Non-source MLA and indexer ranks only own slot bookkeeping.
        if not getattr(self, "_is_dummy", False):
            self._check_host_memory_available()
            try:
                self._rebuild_host_buffers()
            except Exception:
                # A later allocation can fail after earlier buffers were pinned.
                self._release_host_buffers()
                raise
        self._host_memory_released = False
        self.clear()
        logger.info(
            "Restored %.2f GB host memory of HiCache pool %s.",
            self._requested_host_memory_bytes() / 1e9,
            self._host_pool_label,
        )

    def get_mapping_lengths(self) -> list[int]:
        """Return the requested byte length of each host mapping.

        One fused buffer by default. Pools that map K/V or scale blocks
        separately override this so the budget check rounds each mapping to
        whole hugepages the way alloc_mmap does. Called after the pool size is
        finalized in __init__.
        """
        return [self.size * self.size_per_token]

    def destroy(self):
        """Unregister pinned host buffers in userspace before process exit.

        Large cudaHostRegister'd buffers are otherwise unpinned by the kernel
        during SIGKILL reclaim, which can stall teardown in uninterruptible
        sleep for tens of seconds. Idempotent. (Only the host_register path
        needs this; npu/musa pin_memory buffers are freed by torch.)
        """
        if getattr(self, "_destroyed", False):
            return
        self._destroyed = True
        buffers = getattr(self, "kv_buffer", None)
        if buffers is not None and self.pin_memory and (_is_cuda or _is_hip):
            if not isinstance(buffers, (list, tuple)):
                buffers = [buffers]
            for buf in buffers:
                if buf is not None:
                    _cuda_host_unregister(buf)
        self.kv_buffer = None

    # Bytes between strided device KV rows; None (the default, and what a pool
    # built without `_init_device_row_stride` keeps) means packed rows.
    _strided_device_row_bytes: Optional[int] = None

    def _init_device_row_stride(self, device_buffers: Iterable[torch.Tensor]) -> None:
        """Record the row stride of strided device KV buffers.

        A strided per-layer view -- the unified pool's token-major entries --
        steps its rows by `stride(0)` rather than by the row width, and the
        device-side addresses in the transfer kernels must follow it.
        """
        buffers = list(device_buffers)
        strides = {
            buf.stride(0) * buf.element_size()
            for buf in buffers
            if not buf.is_contiguous()
        }
        if not strides:
            return
        if len(strides) > 1 or any(buf.is_contiguous() for buf in buffers):
            raise NotImplementedError(
                "HiCache: the device KV buffers do not share one row stride "
                f"(strided rows {sorted(strides)} B, mixed with packed ones)"
            )
        for buf in buffers:
            assert buf.stride(-1) == 1, (
                f"HiCache needs packed device rows; got strides {buf.stride()}"
            )
        self._strided_device_row_bytes = strides.pop()
        if _is_xpu and not xpu_transfer_ops_take_row_stride():
            raise NotImplementedError(
                "HiCache: this device pool's KV rows are "
                f"{self._strided_device_row_bytes} B apart (a unified-memory pool), "
                "and this sgl-kernel-xpu build's KV transfer ops take no row "
                "stride. Install sglang-kernel-xpu 0.7.0 or newer "
                "(sgl-kernel-xpu#608), or launch without --enable-hierarchical-cache."
            )

    @property
    def device_rows_packed(self) -> bool:
        return self._strided_device_row_bytes is None

    @property
    def device_row_stride_bytes(self) -> int:
        """Bytes between consecutive device KV rows."""
        return self._strided_device_row_bytes or self.token_stride_size

    def _device_row_stride_kwargs(self, kernel: str, *, device_is_src: bool) -> dict:
        """Row-stride kwargs for an AOT KV transfer kernel over strided device rows.

        The XPU kernels step device rows by an explicit stride; the CUDA/ROCm AOT
        kernels need packed rows.
        """
        if self.device_rows_packed:
            return {}
        if not _is_xpu:
            self._require_packed_device_rows(kernel)
        key = "src_row_stride" if device_is_src else "dst_row_stride"
        return {key: self.device_row_stride_bytes}

    def _require_packed_device_rows(self, kernel: str) -> None:
        if not self.device_rows_packed:
            # XPU has no JIT kernels; its AOT `kernel` backend takes the stride.
            fix = (
                "Use --hicache-io-backend kernel"
                if _is_xpu
                else "Use the JIT HiCache kernels"
            )
            raise NotImplementedError(
                f"HiCache: {kernel} steps device rows by the row width "
                f"({self.token_stride_size} B), but this device pool's rows are "
                f"{self.device_row_stride_bytes} B apart. {fix} with a "
                "layer_first or page_first host layout."
            )

    def _page_ids(self, token_indices: torch.Tensor) -> torch.Tensor:
        """Page ids of a page-aligned transfer's token runs.

        The page-unified write-back addresses whole pages. Write-back is only
        ever issued for complete pages, so taking every page_size-th token is
        the page list, not a subsample.
        """
        return token_indices[:: self.page_size] // self.page_size

    def _page_unified_buffer_meta(
        self, indices: torch.Tensor
    ) -> tuple[list[int], list[int]]:
        """One (address, size) run per page; unified L3 chunks cut it by span."""
        assert len(indices) % self.page_size == 0
        bytes_per_page = self.page_unified_layout.bytes_per_page
        base = self.kv_buffer.data_ptr()
        ptr_list = [
            base + page_id * bytes_per_page
            for page_id in self._page_ids(indices).tolist()
        ]
        return ptr_list, [bytes_per_page] * len(ptr_list)

    def _init_page_unified_staging(self, staging: torch.Tensor | None = None) -> None:
        """Device-side scratch the write-back relayouts into before the D2H.

        Sized in whole pages: the copy that follows moves one contiguous page
        block per page, which is what keeps it on the copy engine.
        """
        self.staging_page_capacity = min(self.page_num, _WRITE_BACK_STAGING_PAGE_CHUNK)
        self.staging_token_capacity = self.staging_page_capacity * self.page_size
        self.staging_buffer = prepare_page_unified_write_back_staging(
            self.page_unified_layout,
            dtype=self.dtype,
            device=self._transfer_device,
            page_capacity=self.staging_page_capacity,
            staging=staging,
        )[: self.staging_page_capacity]
        self.can_use_write_back_jit = True

    @abc.abstractmethod
    def get_size_per_token(self):
        raise NotImplementedError()

    def _is_device_layer_sharded(self, device_pool=None) -> bool:
        device_pool = device_pool or self.device_pool
        return bool(device_pool.layer_shard_enabled)

    def _device_owned_layer_range(self, device_pool=None) -> tuple[int, int]:
        """Contiguous ``[start, end)`` local device layers this rank stores.

        ``(0, layer_num)`` when the device pool is not layer-sharded.
        """
        device_pool = device_pool or self.device_pool
        if not self._is_device_layer_sharded(device_pool):
            return 0, device_pool.layer_num
        return device_pool._owned_local_layer_range()

    def _is_device_layer_owned(self, device_pool, layer_id: int) -> bool:
        start, end = self._device_owned_layer_range(device_pool)
        return start <= layer_id < end

    def _host_layer_index(self, layer_id: int, device_pool=None) -> int:
        start, _ = self._device_owned_layer_range(device_pool)
        return layer_id - start

    def _owned_device_layer_ids(self, device_pool) -> list[int]:
        start, end = self._device_owned_layer_range(device_pool)
        return list(range(start, end))

    @abc.abstractmethod
    def init_kv_buffer(self):
        raise NotImplementedError()

    @abc.abstractmethod
    def load_to_device_per_layer(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft: bool = False,
    ) -> None:
        """
        Load KV data from the host memory pool to the device memory pool for a specific layer.
        """
        raise NotImplementedError()

    @abc.abstractmethod
    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ) -> None:
        """
        Backup KV data from the device memory pool to the host memory pool for all layers.
        """
        raise NotImplementedError()

    def get_page_buffer_element_size(self, split_factor: int = 1) -> Optional[int]:
        """Byte size of one storage element, or None for a logical anchor."""
        indices = torch.zeros(self.page_size, dtype=torch.int64)
        meta = (
            self.get_split_heads_page_buffer_meta(indices, split_factor)
            if split_factor != 1
            else self.get_page_buffer_meta(indices)
        )
        sizes = meta[1] if meta else None
        return int(sizes[0]) if sizes else None

    def prepare_transfer_indices(
        self, host_indices, device_indices, io_backend
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Resolve indices that must remain stable through one L2 submission.

        Normal host pools expose physical indices directly and controllers have
        already moved them to the backend-required device. Shared compacting
        pools override this hook and resolve their logical ids while the transfer
        engine holds a layout lease.
        """
        return host_indices, device_indices

    def peer_write_indices(self, indices: torch.Tensor) -> torch.Tensor:
        """Slots a transfer peer writes for these allocated slots.

        Normal host pools expose physical indices directly. Shared compacting
        pools override this and `set_peer_write_gate`.
        """
        return indices

    def set_peer_write_gate(self, gate) -> None:
        """Install a predicate that is False while a transfer peer may write
        slots given by `peer_write_indices`; normal host pools never move
        slots, so they ignore it."""

    def backup_from_device_all_layer_physical(
        self, device_pool, host_indices, device_indices, io_backend
    ) -> None:
        self.backup_from_device_all_layer(
            device_pool, host_indices, device_indices, io_backend
        )

    def make_host_to_device_layer_loader(self) -> HostToDeviceLayerLoader:
        """Bind one loader per physical transfer, before iterating its layers."""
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
    ) -> None:
        self.load_to_device_per_layer(
            device_pool,
            host_indices,
            device_indices,
            layer_id,
            io_backend,
            is_draft=is_draft,
        )

    @abc.abstractmethod
    def get_data_page(self, index, flat: bool = True) -> torch.Tensor:
        """
        Get a flat data page from the host memory pool.
        """
        raise NotImplementedError()

    @abc.abstractmethod
    def get_dummy_flat_data_page(self) -> torch.Tensor:
        """
        Get a dummy flat data page from the host memory pool.
        This is used for prefetching or initializing empty pages.
        """
        raise NotImplementedError()

    @abc.abstractmethod
    def set_from_flat_data_page(self, index: int, data_page: torch.Tensor) -> None:
        """
        Set a flat data page to the host memory pool.
        """
        raise NotImplementedError()

    def is_stride_page_aligned(self, page_size_bytes: int = 4096) -> bool:
        """Return True if per-page strides are multiples of *page_size_bytes*.

        Subclasses should override this with a layout-specific stride formula.
        This base implementation logs a warning and returns False (safe default).
        """
        logger.warning(
            "%s does not implement is_stride_page_aligned(); assuming not aligned. "
            "O_DIRECT with a file-based NIXL backend will fall back to copy mode for this pool.",
            type(self).__name__,
        )
        return False

    @synchronized
    def clear(self):
        if getattr(self, "_host_memory_released", False):
            return
        self.free_slots = torch.arange(self.logical_size, dtype=torch.int64)
        # Keep freed chunks aside and consume them lazily from alloc() to avoid
        # concatenating a large free-list on every host-pool free.
        self.release_slots = []
        self.num_release_slots = 0
        # Per-slot flag used to detect double-free.
        # slot_used[k] is true if slot k is allocated.
        self.slot_used = torch.zeros(self.logical_size, dtype=torch.bool)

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

    @property
    def logical_size(self) -> int:
        """Slots the radix/controller layer sees: dcp_size of them share a row."""
        return self.size * self.dcp_size

    @property
    def logical_page_size(self) -> int:
        """Page size in that same logical space (the widened DCP page)."""
        return self.page_size * self.dcp_size

    def _storage_page_index(self, index: int) -> int:
        """Physical slot of the page an L3 key covers; storage backends address
        pages by logical (widened) slot, one physical page per rank under DCP."""
        index = int(index)
        if self.dcp_size == 1:
            return index
        if index < 0 or index % self.logical_page_size != 0:
            raise ValueError(
                "DCP L3 page start must be a nonnegative logical page boundary."
            )
        if index + self.logical_page_size > self.logical_size:
            raise IndexError("DCP L3 page is outside the host pool.")
        return index // self.dcp_size

    @synchronized
    def alloc(self, need_size: int) -> Optional[torch.Tensor]:
        assert need_size % self.logical_page_size == 0, (
            "The requested size should be a multiple of the page size."
        )
        if need_size > self.available_size():
            return None

        if need_size > len(self.free_slots):
            self._merge_release_slots()

        select_index = self.free_slots[:need_size]
        self.free_slots = self.free_slots[need_size:]

        assert not self.slot_used[select_index].any(), (
            f"Double-alloc detected: slots already allocated: "
            f"{select_index[self.slot_used[select_index]].tolist()}."
        )
        self.slot_used[select_index] = True

        return select_index

    @synchronized
    def free(self, indices: torch.Tensor) -> int:
        indices_cpu = indices.cpu()
        if indices_cpu.numel() == 0:
            return 0

        assert self.slot_used[indices_cpu].all(), (
            f"Double-free detected: slots not currently allocated: "
            f"{indices_cpu[~self.slot_used[indices_cpu]].tolist()}."
        )
        self.slot_used[indices_cpu] = False
        self.release_slots.append(indices_cpu)
        self.num_release_slots += len(indices_cpu)
        return len(indices)
