"""Runtime strategies used by the component residency manager."""

from __future__ import annotations

import traceback
from itertools import chain
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule
from torch.utils._python_dispatch import is_traceable_wrapper_subclass

from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
from sglang.multimodal_gen.runtime.loader.utils import MappedRegions
from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
    HostPinBudget,
    host_copies_would_not_fit,
    module_weight_bytes,
    physical_host_memory_available_bytes,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.use_dtype_copies import (
    enter_use_dtype,
    leave_use_dtype,
    use_dtype_copies_dtype,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.weight_snapshot import (
    capture_weight_snapshot,
    restore_weight_snapshot,
    weight_snapshot,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

# Device growth between a component's stages on a shared pool: activations and
# the allocator's reserve (9.4 GiB measured for H3 at 1344x768x124f) plus margin.
SHARED_POOL_NEXT_STAGE_HEADROOM_BYTES = 12 * 1024**3
# Leave headroom for the allocator when deciding whether a warmup preload fits.
_WARMUP_PRELOAD_MARGIN_BYTES = 1 * 1024**3
# Arbitrary allocator headroom for an early component load; not measured.
_PREFETCH_MARGIN_BYTES = 1 * 1024**3

logger = init_logger(__name__)

# (owner, name, parameter, parameter.data) and (owner, name, buffer)
_ParameterRef = tuple[nn.Module, str, nn.Parameter, torch.Tensor]
_BufferRef = tuple[nn.Module, str, torch.Tensor]
# Set while a failed move leaves part of a module on the device, so the one-tensor
# readiness checks do not take it for loaded. The value is the dtype the failed move
# was casting to: until a whole move casts again, the module mixes dtypes.
_PARTIAL_MOVE_ATTR = "_partially_moved_to_device"

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
        ComponentUse,
        ResidencyState,
    )


def _module_to_local_device(
    module: nn.Module, *, dtype: torch.dtype | None = None, non_blocking: bool = True
) -> None:
    device = get_local_torch_device()
    tensor = _module_reference_tensor(module)
    marked = _PARTIAL_MOVE_ATTR in module.__dict__
    if tensor is not None and tensor.device == device and not marked:
        if dtype is None or tensor.dtype == dtype:
            return
    # a failed move points recorded tensors back and marks the module if any stays on
    # the device; a shared pool records none, since each host tensor frees as it moves
    original_tensors = None
    if not current_platform.device_shares_host_memory() and not (
        # a reference tensor already on the device stays there, so a failure is marked
        not marked and tensor is not None and _same_device(tensor.device, device)
    ):
        original_tensors = _original_tensors(module, device)
    try:
        if dtype is None:
            module.to(device, non_blocking=non_blocking)
        else:
            module.to(device, dtype=dtype, non_blocking=non_blocking)
    except BaseException as error:
        _undo_failed_move(
            module,
            device=device,
            dtype=dtype,
            original_tensors=original_tensors,
            error=error,
        )
        raise
    if dtype is not None or module.__dict__.get(_PARTIAL_MOVE_ATTR) is None:
        module.__dict__.pop(_PARTIAL_MOVE_ATTR, None)


def _undo_failed_move(
    module: nn.Module,
    *,
    device: torch.device,
    dtype: torch.dtype | None,
    original_tensors: tuple[list[_ParameterRef], list[_BufferRef]] | None,
    error: BaseException,
) -> None:
    mark_before = module.__dict__.get(_PARTIAL_MOVE_ATTR)
    # stays if the wait or the rollback raises; a needless mark only costs a reload
    _set_partial_move_mark(module, dtype=dtype)
    # Module._apply's frames would hold a device copy for as long as the error lives
    traceback.clear_frames(error.__traceback__)
    try:
        if current_platform.is_cuda():
            # copies queued on this stream (the prefetch one when prefetching) still
            # write the device tensors dropped or read after this
            torch.get_device_module().current_stream().synchronize()
    except BaseException:
        # an asynchronous CUDA error keeps failing every later device call, so only
        # point back, which touches no device: no copy to the host, no empty_cache
        if original_tensors is not None:
            _point_at_original_tensors(*original_tensors)
        raise
    if original_tensors is not None:
        _restore_original_tensors(module, original_tensors)
    # anything still on the device keeps the mark set above; pointed back whole, the
    # mark from before the failure returns, and only a pending dtype keeps it
    if not any(
        _same_device(tensor.device, device)
        for tensor in chain(module.parameters(), module.buffers())
    ):
        if mark_before is None:
            module.__dict__.pop(_PARTIAL_MOVE_ATTR)
        else:
            module.__dict__[_PARTIAL_MOVE_ATTR] = mark_before


def _set_partial_move_mark(module: nn.Module, *, dtype: torch.dtype | None) -> None:
    # a failure without a dtype keeps the cast an earlier failure left pending
    if dtype is not None or _PARTIAL_MOVE_ATTR not in module.__dict__:
        module.__dict__[_PARTIAL_MOVE_ATTR] = dtype


def _original_tensors(
    module: nn.Module, device: torch.device
) -> tuple[list[_ParameterRef], list[_BufferRef]]:
    # tensors already on the device are cast in place; holding them would double the peak
    parameters = [
        (owner, name, parameter, parameter.data)
        for owner in module.modules()
        for name, parameter in owner._parameters.items()
        if parameter is not None and not _same_device(parameter.device, device)
    ]
    buffers = [
        (owner, name, buffer)
        for owner in module.modules()
        for name, buffer in owner._buffers.items()
        if buffer is not None and not _same_device(buffer.device, device)
    ]
    return parameters, buffers


def _restore_original_tensors(
    module: nn.Module,
    original_tensors: tuple[list[_ParameterRef], list[_BufferRef]],
) -> None:
    """Point a partially moved module back at its tensors from before the move, without copies."""
    if not _point_at_original_tensors(*original_tensors):
        device_bytes = sum(
            map(_non_host_nbytes, chain(module.parameters(), module.buffers()))
        )
        logger.warning(
            "Could not point %s back at its original tensors after a failed device "
            "move; copying the %.2f GiB already on the device back to the host, "
            "which allocates a new anonymous host copy of it.",
            type(module).__name__,
            device_bytes / 1024**3,
        )
        module.to("cpu", non_blocking=False)
    _empty_device_cache()


def _non_host_nbytes(tensor: torch.Tensor) -> int:
    # a wrapper subclass reports its logical size; the copy allocates its inner tensors
    if is_traceable_wrapper_subclass(tensor):
        inner_names, _ = tensor.__tensor_flatten__()
        return sum(_non_host_nbytes(getattr(tensor, name)) for name in inner_names)
    return 0 if tensor.device.type == "cpu" else tensor.nbytes


def _point_at_original_tensors(
    parameters: list[_ParameterRef], buffers: list[_BufferRef]
) -> bool:
    # Module._apply swaps these in place; setting .data back can leave a subclass's
    # inner tensors on the device without raising
    if torch.__future__.get_swap_module_params_on_conversion() or any(
        is_traceable_wrapper_subclass(data) for *_, data in parameters
    ):
        return False
    try:
        for owner, name, parameter, data in parameters:
            owner._parameters[name] = parameter
            parameter.data = data
    except RuntimeError:
        return False
    for owner, name, buffer in buffers:
        owner._buffers[name] = buffer
    return True


def _same_device(device: torch.device, other: torch.device) -> bool:
    # get_local_torch_device() is a bare "mps" while MPS tensors report mps:0;
    # a missing index means the current device of that type
    if device.type != other.type:
        return False
    if device.index is None or other.index is None:
        index = other.index if device.index is None else device.index
        return index is None or index == torch.accelerator.current_device_index()
    return device.index == other.index


def _module_reference_tensor(module: nn.Module) -> torch.Tensor | None:
    tensor = next(module.parameters(), None)
    if tensor is None:
        tensor = next(module.buffers(), None)
    return tensor


def _run_on_use_dtype_copies(
    module: nn.Module,
    dtype: torch.dtype | None,
    *,
    device: torch.device | None = None,
    originals_device: torch.device | None = None,
) -> bool:
    """Point a keep-load-dtype module at copies for a use; False if it reads the originals."""
    if dtype is not None and use_dtype_copies_dtype(module) == dtype:
        return True
    leave_use_dtype(module)
    reference = _module_reference_tensor(module)
    if (
        dtype is None
        or reference is None
        or not reference.is_floating_point()
        or reference.dtype == dtype
    ):
        return False
    enter_use_dtype(module, dtype, device=device, originals_device=originals_device)
    return True


def _stream_layerwise_use_in_dtype(
    module: nn.Module, dtype: torch.dtype | None
) -> None:
    """Cast streamed layers as they load and point the rest of the module at copies."""
    leave_use_dtype(module)
    if dtype is not None:
        enter_use_dtype(
            module, dtype, skip=frozenset(module._managed_layer_parameter_names())
        )
    for manager in module.layerwise_offload_managers:
        manager.set_use_dtype(dtype)


def _module_ready_on_local_device(
    module: nn.Module, *, dtype: torch.dtype | None = None
) -> bool:
    tensor = _module_reference_tensor(module)
    if tensor is None:
        return True
    if (
        tensor.device != get_local_torch_device()
        or _PARTIAL_MOVE_ATTR in module.__dict__
    ):
        return False
    return dtype is None or tensor.dtype == dtype


def _cpu_module_nbytes(module: nn.Module, *, dtype: torch.dtype | None = None) -> int:
    """Bytes the host tensors would occupy after an optional device cast.

    ``module.to(device, dtype=...)`` only casts floating-point tensors, so
    integer buffers keep their current nbytes.
    """
    total = 0
    for tensor in (*module.parameters(), *module.buffers()):
        if tensor.device.type != "cpu":
            continue
        if (
            dtype is None
            or not tensor.is_floating_point()
            or dtype.itemsize == tensor.element_size()
        ):
            total += tensor.nbytes
        else:
            total += tensor.numel() * dtype.itemsize
    return total


def _device_free_bytes() -> int | None:
    device_module = torch.get_device_module()
    mem_get_info = getattr(device_module, "mem_get_info", None)
    if mem_get_info is None or not device_module.is_available():
        return None
    try:
        return int(mem_get_info()[0])
    except RuntimeError:
        # Some backends expose mem_get_info without implementing it.
        return None


def _prefetch_fits_device_memory(module: nn.Module, use: ComponentUse) -> bool:
    if _module_ready_on_local_device(module, dtype=use.target_dtype):
        return True
    required_bytes = _cpu_module_nbytes(module, dtype=use.target_dtype)
    # Go through current_platform rather than raw mem_get_info: XPU clamps
    # against process allocations for torch 2.14.0+xpu and falls back when
    # Sysman is unavailable.
    free_bytes = int(
        current_platform.get_available_gpu_memory(
            device_id=get_local_torch_device().index or 0, empty_cache=False
        )
        * 1024**3
    )
    if required_bytes <= free_bytes - _PREFETCH_MARGIN_BYTES:
        return True
    logger.warning_once(
        "Skipping prefetch of %s (%.2f GiB needed, %.2f GiB free); "
        "it will load on first use instead.",
        use.component_name,
        required_bytes / 1024**3,
        free_bytes / 1024**3,
    )
    return False


def _is_out_of_memory_error(error: BaseException) -> bool:
    return isinstance(error, torch.OutOfMemoryError) or (
        "out of memory" in str(error).lower()
    )


def _empty_device_cache() -> None:
    empty_cache = getattr(torch.get_device_module(), "empty_cache", None)
    if empty_cache is not None:
        empty_cache()


def is_fsdp_managed_module(module: nn.Module) -> bool:
    return isinstance(module, FSDPModule)


class ComponentResidencyStrategy:
    """Controls one component's device placement around declared use intervals."""

    # Set when the component's uses declare different dtypes: a use whose dtype
    # differs from the load dtype runs on copies instead of casting in place.
    keep_load_dtype: bool = False

    def supports_auto_residency(self) -> bool:
        """Whether runtime placement may change underneath this strategy."""
        return False

    def prepare_for_use(
        self,
        module: nn.Module,
        use: ComponentUse,
        state: ResidencyState,
    ) -> None:
        pass

    def wait_for_use(
        self,
        module: nn.Module,
        use: ComponentUse,
        state: ResidencyState,
    ) -> None:
        pass

    def finish_use(
        self,
        module: nn.Module,
        use: ComponentUse,
        state: ResidencyState,
    ) -> None:
        pass

    def finish_request(
        self,
        module: nn.Module,
        use: ComponentUse,
        state: ResidencyState,
        *,
        preferred: bool,
    ) -> bool:
        if not preferred:
            self.finish_use(module, use, state)
            return False
        return True

    def prefetch_for_use(
        self,
        module: nn.Module,
        use: ComponentUse,
        state: ResidencyState,
    ) -> bool:
        self.prepare_for_use(module, use, state)
        return True


class ResidentStrategy(ComponentResidencyStrategy):
    def prepare_for_use(
        self,
        module: nn.Module,
        use: ComponentUse,
        state: ResidencyState,
    ) -> None:
        if is_fsdp_managed_module(module):
            return
        if not self.keep_load_dtype:
            _module_to_local_device(module, dtype=use.target_dtype)
            return
        # Copies outlive the use, so consecutive uses in their dtype cast once.
        _module_to_local_device(module)
        _run_on_use_dtype_copies(module, use.target_dtype)


class ComponentOffloadStrategy(ComponentResidencyStrategy):
    """Move a complete component between CPU and device around each use."""

    def __init__(self, *, non_blocking: bool = True) -> None:
        # Async NPU copies can allocate pinned host buffers even for pageable weights.
        self._non_blocking = non_blocking
        self._prefetch_stream: object | None = None
        self._ready_events: dict[str, object] = {}

    def _load_component(self, module: nn.Module, use: ComponentUse) -> None:
        target_dtype = use.target_dtype
        if self.keep_load_dtype:
            # The use holds only the copies: originals a previous use left on the
            # device go to the host now rather than when this use finishes.
            if _run_on_use_dtype_copies(
                module,
                target_dtype,
                device=get_local_torch_device(),
                originals_device=torch.device("cpu"),
            ):
                return
            target_dtype = None
        if (
            current_platform.is_cuda()
            and not current_platform.device_shares_host_memory()
            and weight_snapshot(module) is None
        ):
            parameters = list(module.parameters())
            if parameters and all(
                p.device.type == "cpu"
                and not p.is_pinned()
                and (
                    target_dtype is None
                    or not p.is_floating_point()
                    or p.dtype == target_dtype
                )
                for p in parameters
            ):
                regions = MappedRegions()
                if all(
                    regions.holds(p) for p in parameters
                ) and host_copies_would_not_fit(module_weight_bytes(module)):
                    # preserve reclaimable mappings under host pressure; with
                    # room, the normal swap-out yields faster pinned H2D next time
                    capture_weight_snapshot(module)
        _module_to_local_device(
            module, dtype=target_dtype, non_blocking=self._non_blocking
        )

    def prepare_for_use(
        self,
        module: nn.Module,
        use: ComponentUse,
        state: ResidencyState,
    ) -> None:
        self._load_component(module, use)

    def wait_for_use(
        self,
        module: nn.Module,
        use: ComponentUse,
        state: ResidencyState,
    ) -> None:
        ready_event = self._ready_events.get(use.component_name)
        if ready_event is None or not current_platform.is_cuda():
            return
        torch.get_device_module().current_stream().wait_event(ready_event)

    def prefetch_for_use(
        self,
        module: nn.Module,
        use: ComponentUse,
        state: ResidencyState,
    ) -> bool:
        if current_platform.is_xpu() and not _prefetch_fits_device_memory(module, use):
            return False
        if not current_platform.is_cuda():
            self.prepare_for_use(module, use, state)
            return True
        if _module_ready_on_local_device(module, dtype=use.target_dtype):
            return True
        if self._prefetch_stream is None:
            self._prefetch_stream = torch.get_device_module().Stream(
                device=get_local_torch_device()
            )
        try:
            with torch.get_device_module().stream(self._prefetch_stream):
                self._load_component(module, use)
                event = torch.get_device_module().Event()
                event.record(self._prefetch_stream)
        except BaseException:
            self._ready_events.pop(use.component_name, None)
            raise
        self._ready_events[use.component_name] = event
        return True

    def finish_use(
        self,
        module: nn.Module,
        use: ComponentUse,
        state: ResidencyState,
    ) -> None:
        self.wait_for_use(module, use, state)
        leave_use_dtype(module)
        if restore_weight_snapshot(module):
            module.__dict__.pop(_PARTIAL_MOVE_ATTR, None)
            self._ready_events.pop(use.component_name, None)
            # Reclaim fragmented weight-sized caching-allocator blocks released
            # by restoring the CPU snapshot (which already synced the device) so
            # subsequent stages can allocate large contiguous activation buffers.
            if (
                current_platform.is_cuda()
                and torch.cuda.is_available()
                and torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
                >= 1024**3
            ):
                _empty_device_cache()
            return
        # a failed H2D may leave children on device while the first parameter is on CPU
        if any(
            tensor.device.type != "cpu"
            for tensor in chain(module.parameters(), module.buffers())
        ):
            # A non-blocking device->host move lands in pinned host memory the
            # size of the component. On a shared pool that pins a second copy
            # of the weights next to the device copy still being read from
            # -- a 57 GiB DiT took 43 GiB of shared memory in under a minute
            # and exhausted a GB10. Take the synchronous, pageable path there.
            module.to(
                "cpu",
                non_blocking=self._non_blocking
                and not current_platform.device_shares_host_memory(),
            )
        # the module is whole on the host, but a cast it missed is still pending
        if module.__dict__.get(_PARTIAL_MOVE_ATTR) is None:
            module.__dict__.pop(_PARTIAL_MOVE_ATTR, None)
        self._ready_events.pop(use.component_name, None)

    def finish_request(
        self,
        module: nn.Module,
        use: ComponentUse,
        state: ResidencyState,
        *,
        preferred: bool,
    ) -> bool:
        if preferred and state.batch_is_warmup:
            if _module_ready_on_local_device(module, dtype=use.target_dtype):
                self.wait_for_use(module, use, state)
                return True
            required_bytes = _cpu_module_nbytes(module, dtype=use.target_dtype)
            free_bytes = _device_free_bytes()
            if free_bytes is not None and required_bytes > (
                free_bytes - _WARMUP_PRELOAD_MARGIN_BYTES
            ):
                # reclaim unused allocator blocks only when driver-free memory is short
                _empty_device_cache()
                free_bytes = _device_free_bytes()
            preload_failed = False
            try:
                if free_bytes is None or required_bytes <= (
                    free_bytes - _WARMUP_PRELOAD_MARGIN_BYTES
                ):
                    self.prepare_for_use(module, use, state)
                    self.wait_for_use(module, use, state)
                    return True
            except RuntimeError as error:
                if not _is_out_of_memory_error(error):
                    raise
                preload_failed = True
            # Warmup preload is optional; the next request loads it on demand.
            logger.warning(
                "Warmup could not keep %s resident after request finalization; "
                "leaving it offloaded until its next use.",
                use.component_name,
            )
            self.finish_use(module, use, state)
            if preload_failed:
                _empty_device_cache()
            return False
        self.finish_use(module, use, state)
        return False


class SnapshotOffloadStrategy(ComponentOffloadStrategy):
    """Keep CPU weights during device use; restore them without weight D2H."""

    def __init__(self, *, pin_budget: HostPinBudget | None = None) -> None:
        super().__init__()
        self._pin_budget = pin_budget

    def _load_component(self, module: nn.Module, use: ComponentUse) -> None:
        if weight_snapshot(module) is not None and not _module_ready_on_local_device(
            module, dtype=use.target_dtype
        ):
            leave_use_dtype(module)
            restore_weight_snapshot(module)
        if weight_snapshot(module) is None:
            if use.target_dtype is not None and not self.keep_load_dtype:
                module.to(dtype=use.target_dtype)
            capture_weight_snapshot(
                module, pin_budget=self._pin_budget, component_name=use.component_name
            )
        super()._load_component(module, use)


class LayerwiseOffloadStrategy(ComponentResidencyStrategy):
    """Run the lifecycle of an already configured layerwise component."""

    def prepare_for_use(
        self,
        module: nn.Module,
        use: ComponentUse,
        state: ResidencyState,
    ) -> None:
        if isinstance(module, LayerwiseOffloadableModuleMixin):
            # MPS layerwise components retain checkpoint-backed CPU weights and
            # synchronously materialize one layer at a time. Moving the whole
            # module here would defeat that bounded-residency contract.
            if current_platform.is_mps():
                if module.mps_stream_non_layer_weights:
                    return
                _module_to_local_device(module, dtype=use.target_dtype)
                return
            module.restore_non_layer_weights()
            if self.keep_load_dtype:
                _stream_layerwise_use_in_dtype(module, use.target_dtype)
            module.prepare_for_next_req()

    def finish_use(
        self,
        module: nn.Module,
        use: ComponentUse,
        state: ResidencyState,
    ) -> None:
        if not isinstance(module, LayerwiseOffloadableModuleMixin):
            return
        # Not release_all: this is a use ending, not a reset. Whether the
        # resident set outlives the use is declared on the use, by whoever has
        # the pipeline's per-phase headroom in view; the default is off, so
        # this stays the long-standing behaviour until something sets it.
        keep_resident = use.retain_resident_layers
        for manager in module.layerwise_offload_managers:
            manager.release_after_use(keep_resident=keep_resident)
        if self.keep_load_dtype:
            # parking keeps host copies, which must be of the originals
            leave_use_dtype(module)
        # The layers are gone; the rest of this component is dead weight on the
        # device until it is used again, and the stage that follows may be the
        # one that needs the room. That reasoning does not hold when the room
        # was just judged available: parking would undo the transfer we kept.
        if not keep_resident:
            module.park_non_layer_weights()
        if current_platform.is_mps():
            torch.mps.synchronize()
            module.restore_mps_cpu_non_layer_weights()
            torch.mps.empty_cache()
        elif (
            current_platform.is_cuda() and current_platform.device_shares_host_memory()
        ):
            # The stage's streamed layer windows are freed but still reserved
            # by the caching allocator. On a shared pool that reserve is host
            # memory the next stage's mapping needs as page cache; hand it back.
            empty_cache = getattr(torch.get_device_module(), "empty_cache", None)
            if empty_cache is not None:
                empty_cache()
            # And this component's own pages are now the least valuable in the
            # cache until its next stage; say so before the next phase evicts.
            # The room the cache will have for this component's next stream is
            # what is available now less what the stages in between need.
            room_bytes = max(
                0,
                physical_host_memory_available_bytes()
                - SHARED_POOL_NEXT_STAGE_HEADROOM_BYTES,
            )
            paged_out = 0
            for manager in module.layerwise_offload_managers:
                advise_cold = getattr(manager, "advise_mapped_pages_cold", None)
                if advise_cold is not None:
                    paged_out += int(advise_cold(room_bytes=room_bytes) or 0)
            if paged_out:
                logger.debug(
                    "Layerwise offload: paged out the first %.1f GiB of %s so the "
                    "next request's stream fits the %.1f GiB the cache can give it.",
                    paged_out / 1024**3,
                    use.component_name,
                    room_bytes / 1024**3,
                )

    def finish_request(
        self,
        module: nn.Module,
        use: ComponentUse,
        state: ResidencyState,
        *,
        preferred: bool,
    ) -> bool:
        if preferred:
            self.prepare_for_use(module, use, state)
            return True
        self.finish_use(module, use, state)
        return False
