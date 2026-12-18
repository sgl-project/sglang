from __future__ import annotations

import abc
import logging
import os
import threading
import time
from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path, PurePosixPath
from typing import Optional, TypeGuard

import torch

from sglang.kernels.ops.kvcache.hicache import (
    can_use_page_unified_write_back_jit_kernel,
)
from sglang.srt.mem_cache.host_memory import (
    _memory_stat,
    _unescape_mount_path,
    available_host_memory_bytes,
)
from sglang.srt.mem_cache.pool_host.common import (
    _cuda_host_unregister,
    get_allocator_from_storage,
)
from sglang.srt.mem_cache.pool_host.page_unified import PageUnifiedLayout
from sglang.srt.runtime_context import get_memory, get_parallel
from sglang.srt.utils import is_cuda, is_hip

logger = logging.getLogger(__name__)

_is_cuda = is_cuda()
_is_hip = is_hip()

# Host RAM to leave free when sizing HiCache pools (OS, other processes, the
# process's own growth after the pools exist). SGLANG_HICACHE_HOST_MEMORY_RESERVE_GB
# (GiB, default 10) overrides it for deployments that budget that growth themselves.
HICACHE_HOST_MEMORY_RESERVE_BYTES: int = int(
    float(os.environ.get("SGLANG_HICACHE_HOST_MEMORY_RESERVE_GB", "10")) * (1024**3)
)
if HICACHE_HOST_MEMORY_RESERVE_BYTES < 0:
    raise ValueError("SGLANG_HICACHE_HOST_MEMORY_RESERVE_GB must be >= 0")
# SGLANG_HICACHE_HOST_MEMORY_LOG_S > 0: once the first host pool is booked, log the
# unreclaimable memory (anon + shmem + kernel) of the cgroup with the tightest
# memory.max every that many seconds, with its peak and the margin to the limit.
_HOST_MEMORY_LOG_S = float(os.environ.get("SGLANG_HICACHE_HOST_MEMORY_LOG_S", "0") or 0)
_host_memory_log_started = False

_WRITE_BACK_STAGING_PAGE_CHUNK = 64


def prepare_page_unified_write_back_staging(
    geometry: PageUnifiedLayout,
    *,
    dtype: torch.dtype,
    device: torch.device,
    page_capacity: int = _WRITE_BACK_STAGING_PAGE_CHUNK,
    staging: torch.Tensor | None = None,
) -> torch.Tensor:
    """Prepare scratch before KV sizing, or reuse it when the host pool is built."""
    if not (
        (_is_cuda or _is_hip)
        and can_use_page_unified_write_back_jit_kernel(
            group_bytes=geometry.group_bytes, is_mla=geometry.is_mla
        )
    ):
        row_kind = "latent" if geometry.is_mla else "head-group"
        raise ValueError(
            "the 'page_unified' host layout requires the staged "
            "write-back JIT kernel, which could not be built for a "
            f"{geometry.group_bytes}-byte {row_kind} row."
        )
    shape = geometry.page_dims(min(page_capacity, _WRITE_BACK_STAGING_PAGE_CHUNK))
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


_host_memory_budget: ContextVar[Optional[int]] = ContextVar(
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
def host_memory_budget_scope(budget_bytes: int):
    """Book every pool built inside against one snapshot, not re-sampled psutil."""
    token = _host_memory_budget.set(budget_bytes)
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


def host_memory_budget_bytes(
    requested_bytes: int = 0, *, auto_size: bool = False
) -> int:
    """Host RAM this rank may claim for a HiCache pool.

    Bound machine availability by the visible cgroup limits before splitting
    among local ranks. Independent engines with separate container budgets
    therefore size against their own remaining allowance.
    Auto-sizing requires successful cgroup discovery; explicit pool sizing
    can fall back to checking host availability when discovery fails.

    Inside host_memory_budget_scope, requested_bytes is booked against the
    snapshot when it fits; the allowance before booking is returned.
    """
    _start_host_memory_log()
    available = _host_memory_budget.get()
    if available is not None:
        if requested_bytes <= available:
            _host_memory_budget.set(available - requested_bytes)
        return available

    free = (
        available_host_memory_bytes(allow_cgroup_fallback=not auto_size)
        - HICACHE_HOST_MEMORY_RESERVE_BYTES
    )
    return free // ranks_per_host()


def _tightest_memory_cgroup() -> Optional[tuple[Path, int]]:
    """(directory, memory.max) of the cgroup v2 ancestor with the smallest limit."""
    try:
        membership = None
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            hierarchy, controllers, path = line.split(":", 2)
            if hierarchy == "0" and not controllers:
                membership = PurePosixPath(path)
        mounts = Path("/proc/self/mountinfo").read_text().splitlines()
    except OSError:
        return None
    if membership is None:
        return None
    for line in mounts:
        before, after = line.split(" - ", 1)
        if after.split()[0] != "cgroup2":
            continue
        fields = before.split()
        root = PurePosixPath(_unescape_mount_path(fields[3]))
        mount = Path(_unescape_mount_path(fields[4]))
        if membership.is_relative_to(root):
            directory = mount / membership.relative_to(root)
        else:
            directory = mount / membership.relative_to("/")
        best = None
        while True:
            try:
                value = (directory / "memory.max").read_text().strip()
            except OSError:
                value = "max"
            if value != "max" and (best is None or int(value) < best[1]):
                best = (directory, int(value))
            if directory == mount or directory == directory.parent:
                break
            directory = directory.parent
        if best is not None:
            return best
    return None


def _start_host_memory_log() -> None:
    global _host_memory_log_started
    if _HOST_MEMORY_LOG_S <= 0 or _host_memory_log_started:
        return
    _host_memory_log_started = True
    found = _tightest_memory_cgroup()
    if found is None:
        logger.warning("HICACHE_MEM: no cgroup v2 memory limit found; log off")
        return
    logger.info(
        "HICACHE_MEM: logging %s (memory.max %.2f GiB) every %.0f s; reserve %.2f GiB",
        found[0],
        found[1] / 1024**3,
        _HOST_MEMORY_LOG_S,
        HICACHE_HOST_MEMORY_RESERVE_BYTES / 1024**3,
    )
    threading.Thread(
        target=_host_memory_log_loop, args=found, name="hicache-mem-log", daemon=True
    ).start()


def _host_memory_log_loop(directory: Path, limit: int) -> None:
    gib = 1024**3
    peak = 0
    while True:
        try:
            stat = _memory_stat(directory)
            kernel = stat.get("kernel")
            if kernel is None:
                kernel = sum(
                    stat.get(k, 0)
                    for k in ("kernel_stack", "pagetables", "percpu", "slab_unreclaimable")
                )
            held = stat["anon"] + stat["shmem"] + kernel
            peak = max(peak, held)
            logger.info(
                "HICACHE_MEM: anon %.2f shmem %.2f kernel %.2f file %.2f GiB; "
                "unreclaimable %.2f GiB (peak %.2f), margin %.2f GiB (at peak %.2f) "
                "to memory.max %.2f GiB",
                stat["anon"] / gib,
                stat["shmem"] / gib,
                kernel / gib,
                stat.get("file", 0) / gib,
                held / gib,
                peak / gib,
                (limit - held) / gib,
                (limit - peak) / gib,
                limit / gib,
            )
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("HICACHE_MEM: log stopped (%s)", exc)
            return
        time.sleep(_HOST_MEMORY_LOG_S)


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


def synchronized(func):
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        with self.lock:
            return func(self, *args, **kwargs)

    return wrapper


_host_pin_staggered = False


def _host_pin_stagger() -> None:
    # Once per process: workers sharing a host pin their pools one after another,
    # since pinning several large pools at once can exhaust host memory.
    global _host_pin_staggered
    step = get_memory().hicache_host_pin_stagger_secs
    if step <= 0 or _host_pin_staggered:
        return
    _host_pin_staggered = True
    slot = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or 0)
    logger.info("HiCache host pool pin stagger: slot %d waits %.0f s", slot, slot * step)
    time.sleep(slot * step)


class HostKVCache(abc.ABC):
    dcp_size = 1
    dcp_rank = 0
    shared_allocation_domain = None
    stores_page_envelope = False
    # Names this pool's page byte format in storage keys when it has one of its
    # own, so pages persisted in another format miss instead of loading.
    storage_format_tag: Optional[str] = None
    # dtier: per-slot free counter (int32 tensor) once dtier arms it; a tier copy
    # whose slots were freed while it ran is never published.
    dtier_gen: Optional[torch.Tensor] = None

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
                    int(host_size * 1e9 // self.size_per_token), host_size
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
        self.clear()

    def _allocate_host_buffer(self) -> None:
        _host_pin_stagger()
        if self.size <= self.device_capacity_tokens:
            logger.warning(
                "HiCache %s host pool (%d tokens) is smaller than the device pool (%d tokens);"
                "L2 cache effectiveness is reduced."
                "Consider increasing --hicache-ratio (or --hicache-size) for higher L2 cache hit rate.",
                self.pool_label,
                self.size,
                self.device_capacity_tokens,
            )

        # Verify there is enough available host memory.
        requested_bytes = self.size * self.size_per_token
        available_bytes = host_memory_budget_bytes(requested_bytes)
        if requested_bytes > available_bytes:
            raise ValueError(
                f"Not enough host memory available. Requesting "
                f"{requested_bytes / 1e9:.2f} GB but only have "
                f"{available_bytes / 1e9:.2f} GB free. Please reduce the "
                f"size of the hierarchical cache."
            )
        else:
            draft_layer_num = self.layer_num - self.target_layer_num
            if draft_layer_num > 0:
                logger.info(
                    "Allocating %s hierarchical KV host pool: %d tokens, "
                    "%.2f GB host memory, packed MTP KV layers: "
                    "target_layers=%d, draft_layers=%d, total_layers=%d.",
                    self.pool_label,
                    self.size,
                    requested_bytes / 1e9,
                    self.target_layer_num,
                    draft_layer_num,
                    self.layer_num,
                )
            else:
                logger.info(
                    "Allocating %s hierarchical KV host pool: %d tokens, %.2f GB host memory.",
                    self.pool_label,
                    self.size,
                    requested_bytes / 1e9,
                )

        self.kv_buffer = self.init_kv_buffer()
        self.fd = getattr(self.allocator, "fd", None)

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

    @property
    def device_rows_packed(self) -> bool:
        return self._strided_device_row_bytes is None

    @property
    def device_row_stride_bytes(self) -> int:
        """Bytes between consecutive device KV rows."""
        return self._strided_device_row_bytes or self.token_stride_size

    def _require_packed_device_rows(self, kernel: str) -> None:
        if not self.device_rows_packed:
            raise NotImplementedError(
                f"HiCache: {kernel} steps device rows by the row width "
                f"({self.token_stride_size} B), but this device pool's rows are "
                f"{self.device_row_stride_bytes} B apart. Use the JIT HiCache "
                "kernels with a layer_first or page_first host layout."
            )

    def _page_ids(self, token_indices: torch.Tensor) -> torch.Tensor:
        """Page ids of a page-aligned transfer's token runs.

        The page-unified write-back addresses whole pages. Write-back is only
        ever issued for complete pages, so taking every page_size-th token is
        the page list, not a subsample.
        """
        return token_indices[:: self.page_size] // self.page_size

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

    def _effective_host_layer_num(self, device_pool=None) -> int:
        """Number of layers the host pool allocates for this rank."""
        device_pool = device_pool or self.device_pool
        if not self._is_device_layer_sharded(device_pool):
            return device_pool.layer_num
        shard_size = device_pool.layer_shard_size
        return (device_pool.layer_num + shard_size - 1) // shard_size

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

    def backup_from_device_all_layer_physical(
        self, device_pool, host_indices, device_indices, io_backend
    ) -> None:
        self.backup_from_device_all_layer(
            device_pool, host_indices, device_indices, io_backend
        )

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
        # Initialize memory states and tracking structures.
        self.mem_state = torch.zeros(
            (self.logical_size,), dtype=torch.uint8, device=self.device
        )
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
        if self.dtier_gen is not None:
            self.dtier_gen[indices_cpu] += 1
        self.release_slots.append(indices_cpu)
        self.num_release_slots += len(indices_cpu)
        return len(indices)
