from abc import ABC, abstractmethod
from enum import Enum
from functools import lru_cache

import numpy as np
import torch
from sglang_simulator.hook import BaseHook
from sglang_simulator.simulation.manager import ConfigManager, StateManager
from sglang_simulator.utils import get_logger

logger = get_logger()


class TransportDirection(Enum):
    H2D = "H2D"
    D2H = "D2H"


class HicacheTransportEstimator(ABC):
    def __init__(
        self,
        memory_read_bandwidth_bytes: float,
        memory_write_bandwidth_bytes: float,
    ):
        self.memory_read_bandwidth_bytes = memory_read_bandwidth_bytes
        self.memory_write_bandwidth_bytes = memory_write_bandwidth_bytes

    @abstractmethod
    def estimate_bandwidth(
        self, size_bytes: np.ndarray, direction: TransportDirection
    ) -> np.ndarray:
        raise NotImplementedError


class HicacheTransportOverheadEstimator(HicacheTransportEstimator):
    """Bandwidth model with a fixed launch overhead and 85% efficiency."""

    def estimate_bandwidth(
        self, size_bytes: np.ndarray, direction: TransportDirection
    ) -> np.ndarray:
        if direction is TransportDirection.H2D:
            overhead_s = 6.67e-6
            bandwidth = self.memory_read_bandwidth_bytes * 0.85
        else:
            overhead_s = 4e-6
            bandwidth = self.memory_write_bandwidth_bytes * 0.85
        return size_bytes * bandwidth / (overhead_s * bandwidth + size_bytes)


def compute_contiguous_index_lengths(
    host_indices: torch.Tensor,
    device_indices: torch.Tensor,
) -> np.ndarray:
    if len(host_indices) != len(device_indices):
        raise ValueError("Host and device cache index lists must have the same length.")
    if len(host_indices) == 0:
        return np.empty(0, dtype=np.float64)

    host = np.asarray(host_indices.cpu(), dtype=np.int64)
    device = np.asarray(device_indices.cpu(), dtype=np.int64)
    contiguous = (np.diff(host) == 1) & (np.diff(device) == 1)
    cuts = np.flatnonzero(~contiguous) + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, len(host_indices)]
    return (ends - starts).astype(np.float64)


def allocate_meta_tensor(
    dims,
    dtype: torch.dtype,
    device: str,
    pin_memory: bool,
    allocator=None,
    registration_granularity_bytes=None,
) -> torch.Tensor:
    """Allocate metadata-only host cache payload for simulation."""
    return torch.empty(dims, dtype=dtype, device="meta")


def _install_meta_allocators() -> None:
    modules = []
    try:
        from sglang.srt.mem_cache import memory_pool_host

        modules.append(memory_pool_host)
    except ImportError:
        pass
    try:
        from sglang.srt.mem_cache.pool_host import common

        modules.append(common)
    except ImportError:
        pass

    for module in modules:
        allocators = getattr(module, "ALLOC_MEMORY_FUNCS", None)
        if allocators is None:
            continue
        allocators.default_factory = lambda: allocate_meta_tensor
        for key in list(allocators):
            allocators[key] = allocate_meta_tensor


_SIMULATED_AVAILABLE_HOST_MEMORY_BYTES = 1 << 60


def _call_with_meta_host_memory(original_init, self, *args, **kwargs):
    """Bypass physical host-payload checks while meta allocation is active."""
    from sglang.srt.mem_cache.pool_host.base import host_memory_budget_scope

    with host_memory_budget_scope(_SIMULATED_AVAILABLE_HOST_MEMORY_BYTES):
        return original_init(self, *args, **kwargs)


@lru_cache(maxsize=256)
def get_refined_cache_size_per_token(host_pool) -> float:
    internal_size = float(host_pool.get_size_per_token())
    scheduler_config = ConfigManager.get_scheduler_config()
    if scheduler_config is None or scheduler_config.kv_cache_data_type is None:
        logger.warning(
            "Scheduler KV-cache dtype is unavailable; using %s's native "
            "size-per-token value.",
            host_pool.__class__.__name__,
        )
        return internal_size

    internal_dtype = host_pool.dtype
    dtype_factor = scheduler_config.kv_cache_data_type.bytes / internal_dtype.itemsize
    return internal_size * dtype_factor


def _is_partial_page(pool, indices):
    return hasattr(pool, "slot_page_size") and len(indices) % pool.slot_page_size != 0


def _is_page_row_pool(pool) -> bool:
    return hasattr(pool, "row_bytes") and hasattr(pool, "page_bytes")


def _dspark_swa_layer_scale(pool, device_pool=None) -> float:
    """Include packed DSpark draft SWA layers in HiCache H2D/D2H byte accounting."""
    if getattr(pool, "pool_name", None) != "swa":
        return 1.0
    base_layers = int(getattr(pool, "layer_num", 0) or 0)
    draft_layers = int(
        getattr(pool, "_sim_dspark_draft_swa_layers", 0)
        or getattr(device_pool, "_sim_dspark_draft_swa_layers", 0)
        or getattr(
            getattr(device_pool, "swa_kv_pool", None),
            "_sim_dspark_draft_swa_layers",
            0,
        )
        or 0
    )
    if base_layers <= 0 or draft_layers <= 0:
        return 1.0
    return (base_layers + draft_layers) / base_layers


def get_transfer_size_per_unit(
    pool, device_pool, indices, *, layer_id=None, page_indexed: bool = False
) -> float:
    scale = _dspark_swa_layer_scale(pool, device_pool)
    layers = getattr(pool, "layer_num", 1) if layer_id is None else 1
    if _is_partial_page(pool, indices):
        return device_pool.get_bytes_per_token() * layers * scale
    if _is_unified_envelope_pool(pool):
        return float(pool.item_bytes) * scale
    if _is_page_row_pool(pool):
        # Packed quantized rows already include scales; avoid KV dtype scaling.
        unit_bytes = float(pool.page_bytes if layer_id is None else pool.row_bytes)
        return (unit_bytes if page_indexed else unit_bytes / pool.page_size) * scale
    if hasattr(pool, "item_bytes") and hasattr(pool, "slot_page_size"):
        return pool.item_bytes * layers * scale
    if hasattr(pool, "state_page_bytes"):
        return pool.state_page_bytes * layers * scale
    if hasattr(pool, "num_mamba_layers"):
        size = pool.get_size_per_token()
        if layer_id is None:
            return size
        # Slot-wide state is restored once, with layer zero.
        side_bytes = sum(t[0].nbytes for t in pool.slot_state_device_tensors)
        layer_bytes = (size - side_bytes) / pool.num_mamba_layers
        return layer_bytes + side_bytes if layer_id == 0 else layer_bytes

    size = get_refined_cache_size_per_token(pool)
    layer_num = max(int(getattr(pool, "layer_num", 1)), 1)
    return (size if layer_id is None else size / layer_num) * scale


def _transport_estimator() -> HicacheTransportEstimator:
    platform = ConfigManager.get_platform_config()
    return HicacheTransportOverheadEstimator(
        memory_read_bandwidth_bytes=platform.memory_read_bandwidth,
        memory_write_bandwidth_bytes=platform.memory_write_bandwidth,
    )


def _normalize_transfer_indices(
    self,
    host_indices,
    device_indices,
    *,
    io_backend: str = "kernel",
    physical: bool = False,
) -> tuple[object, object, bool]:
    if host_indices is None or device_indices is None:
        return None, None, False
    if _is_page_row_pool(self):
        if physical:
            # prepare_transfer_indices already converted token indices to pages.
            return host_indices, device_indices, True
        if hasattr(self, "_transfer_page_indices"):
            host_pages, device_pages = self._transfer_page_indices(
                host_indices, device_indices, io_backend
            )
            return host_pages, device_pages, True
        return host_indices, device_indices, False
    if _is_partial_page(self, host_indices):
        if self.page_aligned_only:
            raise self._unaligned_transfer_error(host_indices, device_indices)
        return host_indices, device_indices, False
    if hasattr(self, "_to_page_indices"):
        host_indices = self._to_page_indices(host_indices)
        device_indices = self._to_page_indices(device_indices)
        return host_indices, device_indices, True
    return host_indices, device_indices, False


def _transfer_segment_lengths(
    self,
    host_indices,
    device_indices,
    *,
    io_backend: str = "kernel",
    physical: bool = False,
) -> tuple[np.ndarray, bool]:
    if host_indices is None or device_indices is None:
        return np.empty(0, dtype=np.float64), False
    if hasattr(self, "_has_transfer_indices") and not self._has_transfer_indices(
        host_indices, device_indices
    ):
        return np.empty(0, dtype=np.float64), False

    host_indices, device_indices, page_indexed = _normalize_transfer_indices(
        self,
        host_indices,
        device_indices,
        io_backend=io_backend,
        physical=physical,
    )
    return compute_contiguous_index_lengths(host_indices, device_indices), page_indexed


def _effective_transfer_chunks(size_bytes: np.ndarray, io_backend: str) -> np.ndarray:
    """Collapse contiguous segments into one launch for fused kernel backends.

    Only io_backend == 'direct' issues a separate host-device DMA copy per
    contiguous segment; kernel backends launch a single gather/scatter kernel
    per layer regardless of index fragmentation. Multi-tensor state pools
    (e.g. MambaPoolHost) are approximated as one launch per pool call.
    """
    if io_backend == "direct":
        return size_bytes
    return np.array([float(np.sum(size_bytes))], dtype=np.float64)


def _is_unified_envelope_pool(pool) -> bool:
    return bool(getattr(pool, "stores_page_envelope", False))


def _sim_load_to_device_per_layer_impl(
    self,
    device_pool,
    host_indices,
    device_indices,
    layer_id,
    io_backend,
    *,
    is_draft: bool = False,
    physical: bool = False,
) -> None:
    # UnifiedPageEnvelopeHostPool packs all layers into one page envelope and
    # transfers once when layer_id == 0.
    if _is_unified_envelope_pool(self):
        if is_draft:
            raise NotImplementedError(
                "Unified page-envelope host pools do not contain draft KV."
            )
        if layer_id != 0:
            return
    segment_lengths, page_indexed = _transfer_segment_lengths(
        self,
        host_indices,
        device_indices,
        io_backend=io_backend,
        physical=physical,
    )
    if not len(segment_lengths):
        return

    size_bytes = segment_lengths * get_transfer_size_per_unit(
        self,
        device_pool,
        host_indices,
        layer_id=layer_id,
        page_indexed=page_indexed,
    )
    payload = float(np.sum(size_bytes))
    StateManager.inc_hicache_l2_load_stats(
        call_count=1,
        segment_count=len(size_bytes),
        units=int(np.sum(segment_lengths)),
        bytes_=payload,
    )
    eff_chunks = _effective_transfer_chunks(size_bytes, io_backend)
    bandwidth = _transport_estimator().estimate_bandwidth(
        eff_chunks, TransportDirection.H2D
    )
    duration = float(np.sum(eff_chunks / bandwidth))
    StateManager.record_copy(payload, duration)
    StateManager.inc_hicache_l2_load_dur(duration, layer_id=layer_id)


def _sim_load_to_device_per_layer(
    self,
    device_pool,
    host_indices,
    device_indices,
    layer_id,
    io_backend,
    *,
    is_draft: bool = False,
) -> None:
    _sim_load_to_device_per_layer_impl(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        is_draft=is_draft,
        physical=False,
    )


def _sim_load_to_device_per_layer_physical(
    self,
    device_pool,
    host_indices,
    device_indices,
    layer_id,
    io_backend,
    *,
    is_draft: bool = False,
) -> None:
    _sim_load_to_device_per_layer_impl(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        is_draft=is_draft,
        physical=True,
    )


def _sim_backup_from_device_all_layer_impl(
    self,
    device_pool,
    host_indices,
    device_indices,
    io_backend,
    *,
    physical: bool = False,
) -> None:
    segment_lengths, page_indexed = _transfer_segment_lengths(
        self,
        host_indices,
        device_indices,
        io_backend=io_backend,
        physical=physical,
    )
    if not len(segment_lengths):
        return

    size_bytes = segment_lengths * get_transfer_size_per_unit(
        self,
        device_pool,
        host_indices,
        page_indexed=page_indexed,
    )
    eff_chunks = _effective_transfer_chunks(size_bytes, io_backend)
    bandwidth = _transport_estimator().estimate_bandwidth(
        eff_chunks, TransportDirection.D2H
    )
    duration = float(np.sum(eff_chunks / bandwidth))
    if StateManager.copy_timeline is not None:
        StateManager.record_copy(float(np.sum(size_bytes)), duration)
    StateManager.inc_hicache_l2_backup_dur(duration)


def _sim_backup_from_device_all_layer(
    self, device_pool, host_indices, device_indices, io_backend
) -> None:
    _sim_backup_from_device_all_layer_impl(
        self,
        device_pool,
        host_indices,
        device_indices,
        io_backend,
        physical=False,
    )


def _sim_backup_from_device_all_layer_physical(
    self, device_pool, host_indices, device_indices, io_backend
) -> None:
    _sim_backup_from_device_all_layer_impl(
        self,
        device_pool,
        host_indices,
        device_indices,
        io_backend,
        physical=True,
    )


def _sim_get_data_page(self, index, flat: bool = True) -> torch.Tensor:
    return torch.ones(size=(1, 1)) * index


def _sim_set_from_flat_data_page(self, index: int, data_page: torch.Tensor) -> None:
    return None


def _install_transport_methods(target) -> None:
    original_init = target.__init__

    def wrapped_init(self, *args, **kwargs):
        _install_meta_allocators()
        if "pin_memory" in kwargs:
            kwargs["pin_memory"] = False
        return _call_with_meta_host_memory(original_init, self, *args, **kwargs)

    target.__init__ = wrapped_init
    target.load_to_device_per_layer = _sim_load_to_device_per_layer
    target.backup_from_device_all_layer = _sim_backup_from_device_all_layer
    # L2TransferEngine calls *_physical directly; hook subclasses that override
    # them instead of inheriting HostKVCache's delegating wrappers.
    if "load_to_device_per_layer_physical" in target.__dict__:
        target.load_to_device_per_layer_physical = (
            _sim_load_to_device_per_layer_physical
        )
    if "backup_from_device_all_layer_physical" in target.__dict__:
        target.backup_from_device_all_layer_physical = (
            _sim_backup_from_device_all_layer_physical
        )
    target.get_data_page = _sim_get_data_page
    target.set_from_flat_data_page = _sim_set_from_flat_data_page


class C_MHATokenToKVPoolHostHook(BaseHook):
    HOOK_CLASS_NAME = "MHATokenToKVPoolHost"
    HOOK_MODULE_NAME = r"^sglang\.srt\.mem_cache\.(memory_pool_host|pool_host\.mha)$"
    REGEX = True
    REQUIRED = False

    @classmethod
    def hook(cls, target):
        _install_transport_methods(target)


class C_HostKVCacheHook(BaseHook):
    HOOK_CLASS_NAME = "HostKVCache"
    HOOK_MODULE_NAME = r"^sglang\.srt\.mem_cache\.(memory_pool_host|pool_host\.base)$"
    REGEX = True
    REQUIRED = False

    @classmethod
    def hook(cls, target):
        original_init = target.__init__

        def wrapped_init(self, *args, **kwargs):
            _install_meta_allocators()
            if "pin_memory" in kwargs:
                kwargs["pin_memory"] = False
            elif len(args) > 5:
                args = list(args)
                args[5] = False
            return _call_with_meta_host_memory(original_init, self, *args, **kwargs)

        target.__init__ = wrapped_init


class C_GenericHostKVCacheSubclassHook(BaseHook):
    HOOK_CLASS_NAME = r".*(?:PoolHost|HostPool)$"
    HOOK_MODULE_NAME = r"^sglang\.srt\.mem_cache\.(memory_pool_host|pool_host\..+)$"
    REGEX = True
    REQUIRED = False

    @classmethod
    def hook(cls, target):
        if any(base.__name__ == "HostKVCache" for base in target.__mro__[1:]):
            _install_transport_methods(target)


class C_L2TransferEngineHook(BaseHook):
    HOOK_CLASS_NAME = "L2TransferEngine"
    HOOK_MODULE_NAME = "sglang.srt.mem_cache.l2_transfer"
    REQUIRED = False

    @classmethod
    def hook(cls, target):
        original_submit = target.submit_host_to_device

        def wrapped_submit_host_to_device(self, *args, on_layer_done=None, **kwargs):
            on_current_stream = bool(getattr(self, "_h2d_on_current_stream", False))
            # Only submissions with an explicit per-layer callback on the
            # dedicated H2D stream can pipeline layer-by-layer with forward.
            # Whole-transfer restores (on_layer_done is None) and same-stream
            # copies serialize before compute and fence behind in-flight work.
            pipelined = on_layer_done is not None and not on_current_stream
            if not pipelined:
                StateManager.mark_hicache_l2_load_fenced()
                with StateManager.hicache_l2_outer_layer_scope(pipelined=False):
                    return original_submit(
                        self,
                        *args,
                        on_layer_done=on_layer_done,
                        **kwargs,
                    )

            def wrapped_on_layer_done(outer_layer_id: int) -> None:
                StateManager.commit_hicache_l2_outer_layer(outer_layer_id)
                on_layer_done(outer_layer_id)

            with StateManager.hicache_l2_outer_layer_scope(pipelined=True):
                return original_submit(
                    self,
                    *args,
                    on_layer_done=wrapped_on_layer_done,
                    **kwargs,
                )

        target.submit_host_to_device = wrapped_submit_host_to_device
