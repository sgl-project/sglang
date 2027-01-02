# SPDX-License-Identifier: Apache-2.0
"""Manage device slots and asynchronous transfers for one stack of layers."""

import bisect
import gc
import os
import re
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, nullcontext
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Set,
    Tuple,
)

import torch
from torch.distributed.tensor import DTensor

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.loader.utils import MappedRegions
from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
    HostPinBudget,
    host_copies_are_redundant,
    host_copies_would_not_fit,
    host_memory_available_bytes,
    page_cache_cannot_hold,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise import (
    mapped as mapped_weights,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.components import (
    RESIDENCY_LIFETIME_PERMANENT,
    RESIDENCY_LIFETIME_STAGE,
    RESIDENCY_LIFETIMES,
    RESIDENCY_POLICIES,
    RESIDENCY_POLICY_LEADING,
    RESIDENCY_POLICY_STRIDED,
    normalize_residency_lifetime,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.staged import (
    StagedCopier,
    StagedCopy,
    shared_copier,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


# Emptying the host cache also drops the pinned blocks component offload reuses
# for per-request copies (re-pinning 14 GiB took ~5 s), so smaller releases skip it.
HOST_PIN_RELEASE_MIN_BYTES = 1 << 30


def compute_streamed_layers(
    *, num_layers: int, resident_layers: int, policy: str
) -> tuple[int, ...]:
    """Which layer indices are streamed rather than held on the GPU.

    Both policies stream the same *count* of layers, so they cost the same
    memory and move the same bytes. They differ only in when those bytes move:

    ``leading``  keeps layers ``0..r-1`` and streams the tail. Every streamed
                 layer sits next to another streamed layer, so the transfers
                 arrive as one burst confined to the last ``(n-r)/n`` of the
                 step, and each has exactly one layer of compute to hide behind.

    ``strided``  spreads the streamed layers evenly across the whole step, so
                 the same bytes move over ``n`` layers instead of ``n-r`` and
                 the peak concurrent traffic drops by ``n/(n-r)``.

    What that buys is contention, not bandwidth and not stalls. Profiling the
    two policies on an 8-GPU run shows the same HtoD volume to within 0.1%, the
    copy engines about half idle in both, and only a handful of long gaps in
    either. What differs is how much traffic is in flight beside the compute:
    under ``strided`` the GEMM, the attention and the sequence-parallel
    all-to-all each run measurably faster (-1.5%, -0.7%, -0.5%) without any
    kernel changing, which is the whole of the -0.5% end to end.

    Returned sorted, and always exactly ``num_layers - resident_layers`` long.
    """
    if policy not in RESIDENCY_POLICIES:
        raise ValueError(
            f"unknown residency policy {policy!r}, expected one of {RESIDENCY_POLICIES}"
        )
    resident = min(max(0, resident_layers), num_layers)
    streamed_count = num_layers - resident
    if streamed_count <= 0:
        return ()
    if resident <= 0:
        return tuple(range(num_layers))

    if policy == RESIDENCY_POLICY_LEADING:
        return tuple(range(resident, num_layers))

    # The step num_layers / streamed_count is >= 1 here (resident > 0 was
    # handled above), so round() of the ramp is strictly increasing and the
    # indices cannot collide -- the partition is total by construction, which
    # test_both_policies_partition_the_stack pins.
    return tuple(
        round(index * num_layers / streamed_count) for index in range(streamed_count)
    )


# Adapted from skywork AI Infra diffusion optimize
# Below this a table is not worth a per-request round trip; above it the ratio
# of table size to rows actually read makes residency clearly wasteful.
HOST_RESIDENT_TABLE_MIN_BYTES = 256 * 1024**2

# Parking a component's non-layer weights frees device memory at the cost of two
# transfers per use and a host copy that competes with the page cache. It is
# worth that only when what it frees is a meaningful share of the headroom
# actually available; on a card with room it is pure loss. Below this share of
# free device memory, the component stays where it is.
PARK_SIGNIFICANCE = 0.1


def _resolve_submodule(root: torch.nn.Module, path: str) -> torch.nn.Module | None:
    current: Any = root
    for part in path.split("."):
        current = getattr(current, part, None)
        if current is None:
            return None
    return current if isinstance(current, torch.nn.Module) else None


def _host_resident_tables(model: torch.nn.Module) -> List[torch.nn.Module]:
    """Declared vocab tables large enough that device residency is waste.

    A table is read by gather, not by GEMM: one row per token, so a 512-token
    prompt touches 8 MiB of umT5-XXL's 3.91 GiB table. Streaming it layer by
    layer would be worse than resident -- 3.91 GiB moved to read 8 MiB -- so it
    belongs in host memory with the lookup running there.

    Opt-in per model rather than discovered by shape. The bridge is a forward
    hook, so it only covers the table's own ``__call__``; a model that also
    reads the weight directly -- a tied ``lm_head``, a functional gather inside
    a third-party backbone -- would see a host tensor mid-graph. Only a model
    whose table is reached solely through its forward may list it.
    """
    tables = []
    for module in model.modules():
        for path in getattr(module, "host_resident_table_names", ()) or ():
            table = _resolve_submodule(module, path)
            weight = getattr(table, "weight", None)
            if weight is None or not hasattr(weight, "dim") or weight.dim() != 2:
                continue
            # A sharded table is already divided by the world size, and its
            # output feeds an all-reduce that expects a device tensor.
            if getattr(table, "tp_size", 1) != 1:
                continue
            # A tied output head shares this weight and needs it on the device.
            if any(
                param is weight
                for other in model.modules()
                if other is not table
                for param in other.parameters(recurse=False)
            ):
                continue
            if weight.numel() * weight.element_size() < HOST_RESIDENT_TABLE_MIN_BYTES:
                continue
            if table not in tables:
                tables.append(table)
    return tables


def detach_host_resident_tables(
    model: torch.nn.Module,
) -> List[Tuple[torch.nn.Module, torch.Tensor]]:
    """Park large vocab tables on the host so a `.to(device)` skips them."""
    detached = []
    for module in _host_resident_tables(model):
        weight = module.weight
        # Most loaders leave the table on the host, but model-owned loading
        # paths may already have placed it on the accelerator.  The input hook
        # below always sends indices to the host, so retaining accelerator data
        # here would restore a CUDA weight and create a CPU-index/CUDA-weight
        # mismatch in the embedding gather.
        detached.append((module, weight.data.to("cpu")))
        weight.data = torch.empty(0, dtype=weight.dtype, device=weight.device)
    return detached


def restore_host_resident_tables(
    detached: List[Tuple[torch.nn.Module, torch.Tensor]],
    device: torch.device | str,
) -> None:
    for module, data in detached:
        module.weight.data = data
        _install_host_gather_hooks(module, device)
        logger.info(
            "Keeping %s (%.2f GiB) in host memory: a gather reads one row per "
            "token, so residency buys almost nothing.",
            type(module).__name__,
            data.numel() * data.element_size() / (1024**3),
        )


def _install_host_gather_hooks(
    module: torch.nn.Module, device: torch.device | str
) -> None:
    """Run this module's gather beside its current weight, move only the result."""

    def _inputs_to_table(_module, args, kwargs):
        if not args or not torch.is_tensor(args[0]):
            return None
        # a residency promotion can move the table to the device later
        return (args[0].to(_module.weight.device),) + args[1:], kwargs

    def _output_to_device(_module, _args, output):
        if not torch.is_tensor(output):
            return output
        return output.to(device, non_blocking=True)

    module.register_forward_pre_hook(_inputs_to_table, with_kwargs=True)
    module.register_forward_hook(_output_to_device)


class LayerwiseOffloadManager:
    """A lightweight layerwise CPU offload manager.

    This utility offloads per-layer parameters/buffers from GPU to CPU, and
    supports async H2D prefetch using a dedicated CUDA stream. MPS uses
    synchronous per-layer transfers from the checkpoint-backed CPU tensors.

    Typical usage:
    - Construct the manager with the target model and the list-like module
      attribute that represents transformer blocks (e.g. ``blocks``).
    - Call :meth:`initialize` once to offload weights and prefetch layer 0.
    - During forward, call :meth:`prefetch_layer` for the next layer and
      :meth:`release_layer` for the finished layer.
    """

    # dtype streamed layers are cast to on load; None runs the host-store dtype
    _use_dtype: torch.dtype | None = None
    _courier_retired: bool = False

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        layers_attr_str: str,
        num_layers: int,
        enabled: bool,
        pin_cpu_memory: bool = True,
        prefetch_size: int = 1,
        resident_layers: int = 0,
        initialize: bool = True,
        residency_policy: str = RESIDENCY_POLICY_LEADING,
        residency_lifetime: str = RESIDENCY_LIFETIME_STAGE,
        pin_budget: HostPinBudget | None = None,
        pin_component_name: str = "layerwise offload",
        pin_during_initialization: bool = True,
        prefer_mapped: bool = False,
        background_copy: bool = False,
    ) -> None:
        self.model = model
        self.layers_attr_str = layers_attr_str
        self.num_layers = num_layers
        self._synchronous_mps = current_platform.is_mps()
        # mps shares physical memory with the CPU and has no pinned host memory
        # or CUDA-style copy streams
        self.pin_cpu_memory = bool(pin_cpu_memory and not self._synchronous_mps)
        # asked per layer rather than for the whole component; see
        # _plan_pinned_layers
        # A missing budget is not a licence to ignore host memory: without one
        # every layer looked affordable and the copies-do-not-fit check below
        # was never reached. A private budget reads the same host limit.
        self._pin_budget = pin_budget if pin_budget is not None else HostPinBudget()
        self._pin_component_name = pin_component_name
        self._pin_during_initialization = pin_during_initialization
        self._prefer_mapped = prefer_mapped
        self._background_copy = background_copy
        self._staging_failed = False
        self._staged_copier: StagedCopier | None = None
        # layer_idx -> its copy and device tensors, until the compute thread binds them
        self._staged_copies: Dict[
            int, Tuple[StagedCopy, Dict[torch.dtype | str, torch.Tensor]]
        ] = {}
        self._layer_hosting: Dict[int, str] = {}
        # an explicit MPS zero avoids staging the next layer alongside the
        # active one; MPS has no transfer overlap to recover from that cost
        self.prefetch_size = (
            0
            if current_platform.is_mps() and prefetch_size == 0
            else min(max(1, prefetch_size), self.num_layers)
        )
        # Layers held on GPU across denoise steps, instead of being re-streamed
        # every step. `residency_policy` picks *which* layers those are; see
        # compute_streamed_layers for why the choice is not cosmetic.
        self.resident_layers = min(max(0, int(resident_layers)), self.num_layers)
        self.residency_policy = residency_policy
        self._streamed_order = compute_streamed_layers(
            num_layers=self.num_layers,
            resident_layers=self.resident_layers,
            policy=residency_policy,
        )
        self._resident_set = frozenset(range(self.num_layers)) - set(
            self._streamed_order
        )
        residency_lifetime = normalize_residency_lifetime(residency_lifetime)
        if residency_lifetime not in RESIDENCY_LIFETIMES:
            raise ValueError(
                f"unknown residency lifetime {residency_lifetime!r}, expected one "
                f"of {RESIDENCY_LIFETIMES}"
            )
        self.residency_lifetime = residency_lifetime
        # Placed on the device at load and never released: no host copy, no
        # per-request transfer. Empty under `stage`, where the resident set is
        # placed on the device when the component's stage starts running and
        # released when it finishes.
        self._permanent_set = (
            self._resident_set
            if residency_lifetime == RESIDENCY_LIFETIME_PERMANENT
            else frozenset()
        )
        if (
            residency_lifetime == RESIDENCY_LIFETIME_PERMANENT
            and not self._resident_set
        ):
            logger.warning(
                "Layerwise offload: %s asks for permanent residency with no resident "
                "layers, so nothing is kept and every layer streams.",
                pin_component_name,
            )
        # Under `stage`, armed on the first denoise forward so that the
        # load-time prefetch below does not place the whole resident set before
        # the DiT is the active component. Permanent layers are on the device from
        # load, so that set is armed from the start.
        self._residency_active = bool(self._permanent_set)
        # True while load_all_layers materializes every layer for a resident
        # placement; every mapped source is then read exactly once.
        self._materializing_all = False
        # True from a request's start until its last layer has run once: the
        # pass in which a mapped layer's pages may not be in the page cache.
        self._first_pass = True
        self._mapped_populator: Optional[mapped_weights._MappedPopulator] = None
        self._debug_collect_wait_s = 0.0
        # True once _initialize builds the CPU buffers; unlike `enabled` it
        # never flips back, so disable_offload/enable_offload can toggle
        # `enabled` without losing track of which managers can be re-armed.
        self._configured = False
        self.enabled = bool(enabled and torch.get_device_module().is_available())
        if not self.enabled:
            return
        self.device = (
            current_platform.get_local_torch_device()
            if current_platform.is_mps()
            else torch.device(
                current_platform.device_type,
                torch.get_device_module().current_device(),
            )
        )
        self.copy_stream = (
            None if self._synchronous_mps else torch.get_device_module().Stream()
        )

        # ``named_parameters()`` is relative to ``model``, just like the path in
        # ``layers_attr_str``. Anchor the match so a manager for top-level
        # ``blocks`` cannot also capture an unrelated nested list such as
        # ``token_refiner.blocks`` whose forward hooks run at a different time.
        self._layer_name_re = re.compile(
            rf"^{re.escape(layers_attr_str)}\.(?P<layer_idx>\d+)(\.|$)"
        )

        # layer_idx -> {dtype: consolidated_pinned_cpu_tensor}
        # stores the consolidated weight from a same layer, of same dtype
        self._consolidated_cpu_weights: Dict[int, Dict[torch.dtype, torch.Tensor]] = {}
        # layer_idx -> {name: pinned_cpu_tensor_with_original_stride}
        # stores tensors whose original non-contiguous stride/layout must be preserved
        self._strided_cpu_weights: Dict[int, Dict[str, torch.Tensor]] = {}
        # layer_idx -> {name: tensor still viewing the checkpoint file}
        # Weights left on their mapping rather than copied into host memory, so
        # the page cache decides what stays resident. Used when the copies would
        # not fit; see _plan_layer_hosting.
        self._mapped_cpu_weights: Dict[int, Dict[str, torch.Tensor]] = {}
        # layer_idx -> names of those whose tensor an update allocated here; the
        # others are a file mapping, which may be read-only, or a caller's
        # tensor, and are replaced rather than written
        self._owned_mapped_weights: Dict[int, Set[str]] = {}
        # layer_idx -> names in _mapped_cpu_weights still backed by a file mapping
        self._file_backed_mapped_weights: Dict[int, Set[str]] = {}
        # layer_idx -> names in _mapped_cpu_weights replaced by a CPU tensor
        # whose file backing is resolved lazily against /proc/self/maps at query time
        self._pending_refit_cpu_weights: Dict[int, Set[str]] = {}
        self._mapped_bytes = 0
        self._file_backed_mapped_bytes = 0
        # mps keeps the original CPU tensor for each layer instead of building a
        # second flattened host copy
        self._mps_cpu_weights: Dict[int, Dict[str, torch.Tensor]] = {}
        # layer_idx -> {name: {dtype, offset, numel, shape}}
        # stores the offset and numel of each weight from a same layer, of same dtype
        self._weight_metadata: Dict[int, Dict[str, Dict[str, Any]]] = {}
        self._permanent_parameter_names: set[str] = set()
        # layer indices that are already in gpu
        self._gpu_layers: Set[int] = set()
        # mapped layers handed to the courier and not yet collected
        self._mapped_courier: Optional[mapped_weights.MappedLayerCourier] = None
        self._courier_retired = False
        self._mapped_store_dirty = False
        self._courier_inflight: Set[int] = set()
        # layer_idx -> torch.get_device_module().Event for fine-grained sync, to make sure the weight is resident in pre-hook
        self._prefetch_events: Dict[int, torch.get_device_module().Event] = {}
        self._graph_capture_keepalive: list[Any] | None = None

        self._named_parameters: Dict[str, torch.nn.Parameter] = {}
        self._named_buffers: Dict[str, torch.Tensor] = {}
        self._offload_placeholders: Dict[torch.dtype, torch.Tensor] = {}
        self._has_dtensor_weights = False
        # A snapshot of this process's mappings, taken now because the weights
        # have just been loaded and their mappings exist.
        self._mapped_regions = MappedRegions()
        # Store forward hooks for removal
        self._forward_hooks: List[Any] = []
        self._last_forwarded_layer: int | None = None  # skip-compute can jump

        if initialize:
            self._initialize()

    def initialize(self) -> None:
        self._initialize()

    def _match_layer_idx(self, name: str) -> int | None:
        m = self._layer_name_re.search(name)
        if not m:
            return None
        return int(m.group("layer_idx"))

    def _managed_parameter_bytes(self) -> int:
        total_bytes = 0
        parameter_filter = getattr(self.model, "layerwise_parameter_filter", None)
        for name, tensor in self.model.named_parameters():
            if name.endswith(LORA_ADAPTER_PARAM_SUFFIXES):
                continue
            if parameter_filter is not None and not parameter_filter(name):
                continue
            layer_idx = self._match_layer_idx(name)
            if layer_idx is None or layer_idx >= self.num_layers:
                continue
            local_tensor = self._to_local_tensor(tensor)
            total_bytes += local_tensor.numel() * local_tensor.element_size()
        return total_bytes

    def _get_shared_empty_tensor(self, dtype: torch.dtype) -> torch.Tensor:
        placeholder = self._offload_placeholders.get(dtype)
        if placeholder is None:
            placeholder = torch.empty((1,), device=self.device, dtype=dtype)
            self._offload_placeholders[dtype] = placeholder
        return placeholder

    @staticmethod
    def _to_local_tensor(tensor: torch.Tensor) -> torch.Tensor:
        if isinstance(tensor, DTensor):
            return tensor.to_local()
        return tensor

    def _wrap_for_target(
        self, target: torch.Tensor, local_tensor: torch.Tensor
    ) -> torch.Tensor:
        if isinstance(target, DTensor):
            return DTensor.from_local(
                local_tensor,
                target.device_mesh,
                target.placements,
                run_check=False,
                # Uneven local shards cannot reconstruct the global layout.
                shape=target.shape,
                stride=target.stride(),
            )
        return local_tensor

    def _get_shared_empty_tensor_for_target(
        self, target: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        return self._wrap_for_target(target, self._get_shared_empty_tensor(dtype))

    @staticmethod
    def _get_alignment_numel(dtype: torch.dtype, alignment_bytes: int = 32) -> int:
        element_size = torch.empty((), dtype=dtype).element_size()
        return max(1, alignment_bytes // element_size)

    @classmethod
    def _align_numel_offset(
        cls, offset: int, dtype: torch.dtype, alignment_bytes: int = 32
    ) -> int:
        alignment_numel = cls._get_alignment_numel(dtype, alignment_bytes)
        remainder = offset % alignment_numel
        if remainder == 0:
            return offset
        return offset + alignment_numel - remainder

    @torch.compiler.disable
    def _initialize(self) -> None:
        if not self.enabled:
            return

        if self._synchronous_mps:
            self._named_parameters = {}
            self._named_buffers = dict(self.model.named_buffers())
            self._initialize_mps_cpu_weights()
            return

        self._initialize_layer_weights()

        # Keep non-layer parameters resident on GPU. Layer tensors have already
        # been replaced by tiny device placeholders, so this does not reload the
        # offloaded layer weights.
        host_resident = detach_host_resident_tables(self.model)
        if not self._has_dtensor_weights:
            self.model.to(self.device)
        restore_host_resident_tables(host_resident, self.device)

        self._finalize_initialization()

    def _layer_byte_totals(
        self, layer_groups: Dict
    ) -> Tuple[Dict[int, int], Dict[int, int]]:
        """Per layer: (host allocation bytes, checkpoint-view bytes)."""
        totals: Dict[int, int] = {}
        mapped: Dict[int, int] = {}
        for layer_idx, dtype_to_params in layer_groups.items():
            total = 0
            from_mapping = 0
            for dtype, weights in dtype_to_params.items():
                offset = 0
                for _, weight in weights:
                    tensor = self._to_local_tensor(weight)
                    if tensor.is_contiguous():
                        offset = (
                            self._align_numel_offset(offset, dtype) + tensor.numel()
                        )
                        tensor_bytes = tensor.numel() * dtype.itemsize
                    else:
                        # match empty_strided's allocation, including view holes
                        tensor_bytes = (
                            torch.empty_strided(
                                tensor.shape,
                                tensor.stride(),
                                dtype=dtype,
                                device="meta",
                            )
                            .untyped_storage()
                            .nbytes()
                        )
                        total += tensor_bytes
                    # Not the storage size: views split from one fused checkpoint
                    # tensor share its storage, which would be counted per view.
                    if self._mapped_regions.holds(tensor):
                        from_mapping += tensor_bytes
                total += offset * dtype.itemsize
            totals[layer_idx] = total
            mapped[layer_idx] = from_mapping
        return totals, mapped

    def _plan_layer_hosting(self, layer_groups: Dict) -> Tuple[Dict[int, str], int]:
        """Where each layer's weights live on the host: pinned, pageable or mapped.

        Pinning is what lets the copy stream run ahead of compute; a pageable
        or mapped source transfers synchronously however it is requested.

        The budget used to be asked for the whole component at once, so a DiT
        larger than the whole spendable budget pinned nothing at all. Asking
        per layer spends what there is.

        A layer that misses the budget falls back the way it always did, to a
        pageable copy, and only stays on its mapping when those copies do not
        fit either. The order matters: a pageable copy transfers synchronously,
        since the driver stages it through its own pinned buffer, so it buys
        none of the overlap -- but it is guaranteed resident, where a mapping can
        be dropped and re-read from disk.

        Which layers get pinned matters only through how often each is read.
        A streamed layer is transferred once per denoise step; a resident one is
        transferred once per stage, so a pin on it is worth about 1/steps of the
        same pin on a streamed layer. Streamed layers therefore get the budget
        first, in streamed order, which is also deterministic. Unpinning a
        resident layer costs one possibly-faulting arming copy per request and
        buys a whole layer's worth of per-step overlap.

        Permanent resident layers are not in ``layer_groups``: they live on the
        device with no host copy, so there is nothing here to host.
        """
        totals, mapped = self._layer_byte_totals(layer_groups)
        if self._prefer_mapped:
            return mapped_weights._shared_pool_hosting(totals, mapped), 0
        if host_copies_are_redundant():
            hosting = mapped_weights._shared_pool_hosting(totals, mapped)
            logger.info(
                "Layerwise offload: %s keeps %d of %d layers on the checkpoint "
                "mapping (host and device share one memory pool, so a pinned or "
                "pageable copy would hold the same bytes twice); %d layers "
                "without a mapping stay pageable.",
                self._pin_component_name,
                sum(1 for where in hosting.values() if where == "mapped"),
                len(totals),
                sum(1 for where in hosting.values() if where == "pageable"),
            )
            return hosting, 0
        pinned_bytes = 0
        hosting: Dict[int, str] = {}
        pin_order: List[int] = []
        spendable = self._pin_budget.spendable_bytes if self._pin_budget else 0
        streamed = [idx for idx in self._streamed_order if idx in totals]
        resident = [idx for idx in sorted(totals) if idx not in set(streamed)]
        for layer_idx in streamed + resident:
            layer_bytes = totals[layer_idx]
            if (
                self.pin_cpu_memory
                and self._pin_during_initialization
                and pinned_bytes + layer_bytes <= spendable
            ):
                hosting[layer_idx] = "pinned"
                pinned_bytes += layer_bytes
                pin_order.append(layer_idx)
            else:
                hosting[layer_idx] = "pageable"

        def anonymous_new_bytes() -> int:
            # What this plan adds, net, to anonymous memory. A store buffer
            # that replaces an anonymous original -- the non-view share, such
            # as a fused qkv -- is a wash: the original is freed when its
            # parameter is rebound. The net cost of hosting a layer off its
            # mapping is therefore only the checkpoint-view share it copies in,
            # and a layer left on the mapping adds nothing.
            return sum(
                mapped[idx] for idx, where in hosting.items() if where != "mapped"
            )

        unpinned = [idx for idx, where in hosting.items() if where != "pinned"]
        # The pins are booked but not yet allocated, so what the plan adds has
        # to be weighed as one sum against the live reading. Asking about any
        # one tier alone counts the same free bytes twice, and the error only
        # ever says "fits".
        if unpinned and host_copies_would_not_fit(anonymous_new_bytes()):
            for layer_idx in unpinned:
                if mapped[layer_idx]:
                    hosting[layer_idx] = "mapped"
            # If the pins alone still do not fit, pins are what there is to
            # give back. The tail of the pin order holds the least valuable
            # ones, so they go first.
            while pin_order and host_copies_would_not_fit(anonymous_new_bytes()):
                layer_idx = pin_order.pop()
                hosting[layer_idx] = "mapped" if mapped[layer_idx] else "pageable"
                pinned_bytes -= totals[layer_idx]
            if host_copies_would_not_fit(anonymous_new_bytes()):
                logger.warning(
                    "Layerwise offload: %s adds %.2f GiB of anonymous host "
                    "memory that no mapping can absorb, and %.2f GiB is "
                    "available. Expect the host to be the limit.",
                    self._pin_component_name,
                    anonymous_new_bytes() / 1024**3,
                    host_memory_available_bytes() / 1024**3,
                )
        if pinned_bytes and self._pin_budget is not None:
            self._pin_budget.request(
                component_name=self._pin_component_name, weight_bytes=pinned_bytes
            )

        if unpinned:
            counts = {where: 0 for where in ("pinned", "pageable", "mapped")}
            for where in hosting.values():
                counts[where] += 1
            logger.info(
                "Layerwise offload: %s pins %d of %d layers (%.2f GiB of %.2f GiB "
                "spendable). Of the rest, %d are copied into pageable host memory "
                "and %d stay on the checkpoint mapping. Pinning every layer would "
                "need %.2f GiB.%s",
                self._pin_component_name,
                counts["pinned"],
                len(totals),
                pinned_bytes / 1024**3,
                spendable / 1024**3,
                counts["pageable"],
                counts["mapped"],
                sum(totals.values()) / 1024**3,
                " Layers that stay pageable can stall compute while they copy. On "
                "discrete NVIDIA or AMD GPUs, --layerwise-background-copy can "
                "overlap the two."
                if counts["pageable"] and not self._background_copy
                else "",
            )
        return hosting, pinned_bytes

    def _initialize_layer_weights(self) -> None:
        self._named_parameters = {}
        self._named_buffers = dict(self.model.named_buffers())

        # 1. collect and group layer parameters by dtype. Keep buffers resident:
        # shared buffers such as RoPE caches may be referenced by many layers.
        layer_groups: Dict[int, Dict[torch.dtype, List[Tuple[str, torch.Tensor]]]] = {}
        parameter_filter = getattr(self.model, "layerwise_parameter_filter", None)
        for name, tensor in self.model.named_parameters():
            if name.endswith(LORA_ADAPTER_PARAM_SUFFIXES):
                continue
            if parameter_filter is not None and not parameter_filter(name):
                continue
            layer_idx = self._match_layer_idx(name)
            if layer_idx is None or layer_idx >= self.num_layers:
                continue
            if layer_idx not in self._permanent_set:
                # Prepared-kernel caches and FP8 weight promotion retain or
                # replace weight tensors. Host-backed layers must opt out so
                # released layers are freed and stay attached to the manager;
                # permanent resident layers never leave the device.
                setattr(tensor, "_sglang_layerwise_offloaded", True)
                self._named_parameters[name] = tensor
            self._has_dtensor_weights = self._has_dtensor_weights or isinstance(
                tensor, DTensor
            )
            local_tensor = self._to_local_tensor(tensor)
            layer_groups.setdefault(layer_idx, {}).setdefault(
                local_tensor.dtype, []
            ).append((name, tensor))

        permanent_groups = {
            layer_idx: groups
            for layer_idx, groups in layer_groups.items()
            if layer_idx in self._permanent_set
        }
        if permanent_groups:
            self._place_permanent_layers(permanent_groups)
            layer_groups = {
                layer_idx: groups
                for layer_idx, groups in layer_groups.items()
                if layer_idx not in self._permanent_set
            }

        layer_hosting, untracked_bytes = self._plan_layer_hosting(layer_groups)
        self._layer_hosting = dict(layer_hosting)
        try:
            for storage in self._initialize_host_stores(layer_groups, layer_hosting):
                self._pin_budget.track_storage(storage)
                untracked_bytes -= storage.nbytes()
        finally:
            # failed allocations have no storage finalizer to return their allowance
            self._pin_budget.release(untracked_bytes)

    def _copy_to_device_keeping_layout(
        self, local_weight: torch.Tensor
    ) -> torch.Tensor:
        """One device copy of a weight, with a strided view's layout kept.

        Same reason as the strided host store: a transposed FP8 view has to
        keep its layout, and `.to()` does not promise that.
        """
        if local_weight.is_contiguous():
            return local_weight.to(self.device, non_blocking=False)
        device_tensor = torch.empty_strided(
            size=local_weight.shape,
            stride=local_weight.stride(),
            dtype=local_weight.dtype,
            device=self.device,
        )
        device_tensor.copy_(local_weight, non_blocking=False)
        return device_tensor

    def _place_permanent_layers(self, layer_groups: Dict) -> None:
        """Move the permanent resident layers to the device, once, with no host store.

        They are never released, so a host copy would be a reload source for a
        reload that never comes; dropping it is the point. Doing this before
        the hosting plan also keeps these bytes out of the pin budget, which is
        for layers that stream.
        """
        placed_bytes = 0
        with torch.inference_mode(False), torch.no_grad():
            for layer_idx, dtype_to_params in layer_groups.items():
                for weights in dtype_to_params.values():
                    for name, weight in weights:
                        device_tensor = self._copy_to_device_keeping_layout(
                            self._to_local_tensor(weight)
                        )
                        placed_bytes += (
                            device_tensor.numel() * device_tensor.element_size()
                        )
                        weight.data = self._wrap_for_target(weight, device_tensor)
                        self._permanent_parameter_names.add(name)
                self._gpu_layers.add(layer_idx)
        logger.info(
            "Layerwise offload: %s placed %d permanent resident layers (%.2f GiB) "
            "on the device at load; no host copy is kept.",
            self._pin_component_name,
            len(layer_groups),
            placed_bytes / (1 << 30),
        )

    def _initialize_host_stores(
        self, layer_groups: Dict, layer_hosting: Dict[int, str]
    ) -> Iterator[torch.UntypedStorage]:
        """Yield each pinned allocation to transfer its lease."""
        # 2. concat and offload (in pinned memory)
        for layer_idx, dtype_to_params in layer_groups.items():
            self._consolidated_cpu_weights[layer_idx] = {}
            self._strided_cpu_weights[layer_idx] = {}
            self._mapped_cpu_weights[layer_idx] = {}
            self._owned_mapped_weights[layer_idx] = set()
            self._file_backed_mapped_weights[layer_idx] = set()
            self._weight_metadata[layer_idx] = {}

            hosting = layer_hosting.get(layer_idx, "pinned")
            pin_this_layer = hosting == "pinned"

            for dtype, weights in dtype_to_params.items():
                contiguous_weights: List[Tuple[str, torch.Tensor, torch.Tensor]] = []
                for name, weight in weights:
                    local_weight = self._to_local_tensor(weight)
                    if (
                        hosting == "mapped"
                        and local_weight.is_contiguous()
                        and self._mapped_regions.holds(local_weight)
                    ):
                        # Only a contiguous view can stay mapped: the reload
                        # path allocates contiguous and would drop any other
                        # layout without saying so.
                        # Already a view into the checkpoint. Copying it would
                        # add a second copy of bytes the page cache holds
                        # anyway, and that copy is what does not fit.
                        # `_to_local_tensor` hands back the parameter itself
                        # for anything that is not a DTensor, so storing it
                        # directly stores the parameter -- and `weight.data`
                        # below swaps that same object's storage for a (1,)
                        # placeholder, leaving the placeholder in the store.
                        # Keep an independent tensor over the mapped storage.
                        self._mapped_cpu_weights[layer_idx][name] = (
                            local_weight.detach().view_as(local_weight)
                        )
                        self._file_backed_mapped_weights[layer_idx].add(name)
                        self._weight_metadata[layer_idx][name] = {
                            "dtype": local_weight.dtype,
                            "shape": tuple(local_weight.shape),
                            "preserve_strides": False,
                            "mapped": True,
                        }
                        self._mapped_bytes += local_weight.untyped_storage().nbytes()
                        self._file_backed_mapped_bytes += (
                            local_weight.numel() * local_weight.element_size()
                        )
                        weight.data = self._get_shared_empty_tensor_for_target(
                            weight, local_weight.dtype
                        )
                        continue
                    if local_weight.is_contiguous():
                        contiguous_weights.append((name, weight, local_weight))
                        continue

                    # Preserve non-contiguous layouts such as the transposed FP8
                    # weight views expected by CUTLASS kernels.
                    if pin_this_layer:
                        cpu_tensor = mapped_weights._pinned_empty(
                            local_weight.shape,
                            dtype=dtype,
                            stride=local_weight.stride(),
                        )
                    else:
                        cpu_tensor = torch.empty_strided(
                            size=local_weight.shape,
                            stride=local_weight.stride(),
                            dtype=dtype,
                        )
                    if pin_this_layer:
                        yield cpu_tensor.untyped_storage()
                    cpu_tensor.copy_(local_weight)
                    self._strided_cpu_weights[layer_idx][name] = cpu_tensor
                    self._weight_metadata[layer_idx][name] = {
                        "dtype": dtype,
                        "shape": local_weight.shape,
                        "stride": local_weight.stride(),
                        "preserve_strides": True,
                    }
                    weight.data = self._get_shared_empty_tensor_for_target(
                        weight, dtype
                    )

                if not contiguous_weights:
                    continue

                current_offset = 0
                aligned_offsets: Dict[str, int] = {}
                for name, weight, local_weight in contiguous_weights:
                    # Some fused diffusion kernels require tensor base pointers to
                    # satisfy a 32-byte alignment contract. Reusing one flat buffer
                    # is still fine, but each logical tensor slice must start on an
                    # aligned offset inside that buffer.
                    current_offset = self._align_numel_offset(current_offset, dtype)
                    aligned_offsets[name] = current_offset
                    current_offset += local_weight.numel()

                total_numel = current_offset

                cpu_buffer, populated = self._prepare_host_buffer(
                    contiguous_weights,
                    aligned_offsets,
                    total_numel,
                    dtype,
                    pin_this_layer,
                )
                if pin_this_layer:
                    yield cpu_buffer.untyped_storage()

                for name, weight, local_weight in contiguous_weights:
                    current_offset = aligned_offsets[name]
                    numel = local_weight.numel()
                    if not populated:
                        cpu_buffer[current_offset : current_offset + numel].copy_(
                            local_weight.flatten()
                        )
                    self._weight_metadata[layer_idx][name] = {
                        "dtype": dtype,
                        "offset": current_offset,
                        "numel": numel,
                        "shape": local_weight.shape,
                        "stride": local_weight.stride(),
                        "preserve_strides": False,
                    }

                    weight.data = self._get_shared_empty_tensor_for_target(
                        weight, dtype
                    )

                    current_offset += numel

                self._consolidated_cpu_weights[layer_idx][dtype] = cpu_buffer

    @staticmethod
    def _prepare_host_buffer(
        weights: List[Tuple[str, torch.Tensor, torch.Tensor]],
        offsets: Dict[str, int],
        total_numel: int,
        dtype: torch.dtype,
        pin: bool,
    ) -> Tuple[torch.Tensor, bool]:
        """Return a host buffer and whether CPU weights already populate it."""
        nbytes = total_numel * dtype.itemsize
        if (
            pin
            and nbytes >= mapped_weights._REGISTER_MIN_BYTES
            and all(local.device.type == "cpu" for _, _, local in weights)
        ):
            storage = mapped_weights._shared_storage(nbytes)
            if storage is not None:
                buffer = torch.empty(0, dtype=dtype).set_(
                    storage, 0, (total_numel,), (1,)
                )
                # CPU copies populate pages in parallel before registration;
                # GPU copies must keep their pinned destination to avoid staging
                for name, _, local in weights:
                    offset = offsets[name]
                    buffer[offset : offset + local.numel()].copy_(local.flatten())
                if mapped_weights._pin_in_place(buffer):
                    return buffer, True
                # retain the originals until registration succeeds so fallback
                # does not hold an extra full-size populated allocation
                del buffer, storage

        buffer = (
            mapped_weights._pinned_empty(total_numel, dtype=dtype)
            if pin
            else torch.empty(total_numel, dtype=dtype)
        )
        # the caller must attach the pin lease before a fallible pinned copy
        return buffer, False

    def _finalize_initialization(self) -> None:
        # prefetch the head of the stream for warm-up. Under `stage` residency
        # is not armed yet, so this is layer 0 regardless of policy; permanent
        # layers are already on the device, so the head is the first streamed one.
        self.prepare_for_next_req(non_blocking=False)

        self.register_forward_hooks()
        self._configured = True
        if self.residency_policy == RESIDENCY_POLICY_STRIDED and self._streamed_order:
            # Printed because the layout is the whole point of the policy, and
            # "did it actually stride?" is otherwise only answerable from a
            # profile.
            logger.debug(
                "Strided residency streams layers %s (%d of %d)",
                list(self._streamed_order),
                len(self._streamed_order),
                self.num_layers,
            )

    def _head_of_stream(self) -> list[int]:
        """The first layers the coming forward will have to stream in.

        Before residency is armed nothing is pinned, so the forward starts at
        layer 0 like any other; afterwards the first streamed layer is whichever
        the policy put first, which under `strided` is not necessarily layer 0.
        """
        count = min(self.prefetch_size, self.num_layers)
        if not self._residency_active:
            return list(range(count))
        return self._next_streamed(after=-1, count=count)

    @torch.compiler.disable
    def _initialize_mps_cpu_weights(self) -> None:
        for name, tensor in self.model.named_parameters():
            if name.endswith(LORA_ADAPTER_PARAM_SUFFIXES):
                continue
            layer_idx = self._match_layer_idx(name)
            if layer_idx is None or layer_idx >= self.num_layers:
                continue
            if layer_idx in self._permanent_set:
                # Placed once, no CPU copy kept.
                tensor.data = self._wrap_for_target(
                    tensor,
                    self._copy_to_device_keeping_layout(self._to_local_tensor(tensor)),
                )
                self._permanent_parameter_names.add(name)
                self._gpu_layers.add(layer_idx)
                continue
            self._named_parameters[name] = tensor
            local_tensor = self._to_local_tensor(tensor).detach()
            cpu_tensor = (
                local_tensor
                if local_tensor.device.type == "cpu"
                else local_tensor.to("cpu")
            )
            self._mps_cpu_weights.setdefault(layer_idx, {})[name] = cpu_tensor
            self._weight_metadata.setdefault(layer_idx, {})[name] = {
                "dtype": cpu_tensor.dtype,
            }
            tensor.data = self._get_shared_empty_tensor_for_target(
                tensor, cpu_tensor.dtype
            )

        torch.mps.empty_cache()
        self.register_forward_hooks()
        self._configured = True
        logger.info(
            f"Initialized synchronous MPS layerwise offload with {self.num_layers} layers"
        )

    def prepare_for_next_req(self, non_blocking=True):
        """
        Prepare for the next round of denoising loop with prefetching the necessary layers
        """
        if getattr(self, "_graph_capture_keepalive", None) is not None:
            non_blocking = True
        self._last_forwarded_layer = None
        self._release_unneeded_streamed_layers(keep=set(self._head_of_stream()))

        # The resident set first: it has to be there for the whole step, and the
        # caller decides whether to block on it. Permanent layers never left.
        for layer_idx in sorted(self._retained_set - self._permanent_set):
            self.prefetch_layer(layer_idx, non_blocking=non_blocking)
        if not non_blocking and self.copy_stream is not None:
            torch.get_device_module().current_stream().wait_stream(self.copy_stream)

        # The head of the stream is issued after that wait, and always
        # asynchronously. wait_stream drains the whole copy stream, so issuing
        # it first would make the caller block on a layer it does not need yet:
        # this runs from the layer-0 pre-hook on every denoise step, and under
        # `leading` the first streamed layer is `resident_layers` away, one full
        # transfer (~48 ms on the 50-layer H3 DiT) ahead of a layer 0 that is
        # already pinned. The per-layer wait_event in the pre-hook blocks
        # exactly when the weights are needed and no earlier.
        for layer_idx in self._head_of_stream():
            self.prefetch_layer(layer_idx, non_blocking=True)

    @property
    def holds_residents(self) -> bool:
        """True if this manager keeps a resident layer set beyond the streaming
        prefetch window. Under `stage` that set is released when the component's
        stage finishes; under `permanent` it never is."""
        return self.enabled and self.resident_layers > 0

    @property
    def _retained_layers(self) -> int:
        """How many layers are currently held across denoise steps; 0 until armed."""
        return self.resident_layers if self._residency_active else 0

    @property
    def _retained_set(self) -> frozenset[int]:
        """Which layers are currently held across denoise steps; empty until armed."""
        return self._resident_set if self._residency_active else frozenset()

    def _next_streamed(self, *, after: int, count: int) -> List[int]:
        """The next ``count`` streamed layers after ``after``, wrapping around.

        Under ``leading`` this is just the following indices, but under
        ``strided`` the immediate successor is usually resident, so prefetching
        ``after + 1`` would be a no-op and the real next transfer would not
        start until its own layer was already running.
        """
        total = len(self._streamed_order)
        if total == 0:
            return []
        start = bisect.bisect_right(self._streamed_order, after)
        return [
            self._streamed_order[(start + offset) % total]
            for offset in range(min(count, total))
        ]

    def _release_unneeded_streamed_layers(self, *, keep: Set[int]) -> None:
        """Free streamed layers that are on GPU but not in ``keep`` or resident."""
        retain = set(self._retained_set) | keep
        for layer_idx in [*self._gpu_layers, *self._staged_copies]:
            if layer_idx not in retain:
                self.release_layer(layer_idx)

    def _release_skip_gap(self, *, last_ran: int, next_ran: int) -> None:
        """Free speculative prefetches in ``(last_ran, next_ran)`` after a jump."""
        if next_ran <= last_ran + 1:
            return
        retain = set(self._retained_set)
        for layer_idx in range(last_ran + 1, next_ran):
            if layer_idx not in retain:
                self.release_layer(layer_idx)

    def advise_mapped_pages_cold(self, *, room_bytes: Optional[int] = None) -> int:
        """Hand this stage's mapped pages back in the order that keeps the next
        request fast. Returns the bytes paged out.

        With host and device in one pool the page cache cannot always hold the
        whole request cycle. Plain LRU then evicts, at each phase boundary,
        exactly the pages the next phase needs: a cyclic scan just larger
        than the cache misses everywhere (measured on a GB10: ~100 GiB re-read
        per request). Deactivating a component's pages (MADV_COLD) once its
        stage is over fixes the cross-component case.

        When the component's own stream is larger than the room the cache will
        have for it (``room_bytes``), the same pathology happens inside the
        stage: faulting layer 40 in evicts layer 0, which the next request
        reads first. Measured on a GB10 with a 45 GiB encoder and ~30 GiB of
        room, every page fault reclaimed synchronously and the stage took
        38 s at 1.2 GiB/s. So the head of the stream -- as many layers as do
        not fit -- is paged out now, deterministically, and the tail is left
        cold: the next request reads the head from disk at full parallel
        speed into free pages and hits the cache for everything else.
        """
        order = [
            idx for idx in self._streamed_order if self._mapped_cpu_weights.get(idx)
        ]
        order += [
            idx
            for idx in self._mapped_cpu_weights
            if idx not in set(order) and self._mapped_cpu_weights.get(idx)
        ]
        layer_bytes = {
            idx: sum(
                t.numel() * t.element_size()
                for t in self._mapped_cpu_weights[idx].values()
            )
            for idx in order
        }
        total = sum(layer_bytes.values())
        excess = 0
        if room_bytes is not None and total > room_bytes:
            excess = total - room_bytes
        paged_out = 0
        for idx in order:
            reclaim = paged_out < excess
            for tensor in self._mapped_cpu_weights[idx].values():
                mapped_weights._advise_mapped_source_cold(tensor, reclaim=reclaim)
            if reclaim:
                paged_out += layer_bytes[idx]
        return paged_out

    def _ensure_mapped_populator(self) -> Optional[mapped_weights._MappedPopulator]:
        if self._mapped_populator is None and mapped_weights._libc is not None:
            self._mapped_populator = mapped_weights._MappedPopulator()
        return self._mapped_populator

    def _await_mapped_populated(self, layer_idx: int) -> bool:
        populator = self._mapped_populator
        return populator is not None and populator.wait(layer_idx)

    def _populate_ahead(self, layer_idx: int) -> None:
        """On a cold pass, fault the next streamed layers in from parallel threads."""
        populator = self._ensure_mapped_populator()
        if populator is None:
            return
        for ahead in self._next_streamed(
            after=layer_idx, count=mapped_weights.MAPPED_POPULATE_AHEAD
        ):
            if ahead in self._gpu_layers or ahead in self._courier_inflight:
                continue
            populator.submit(ahead, self._mapped_cpu_weights.get(ahead, {}).values())

    def _log_direct_read_summary(self) -> None:
        """One line per pass that went to the drive: how much, and what the probe saw."""
        courier = self._mapped_courier
        if courier is None:
            return
        stats = courier.stats
        seen = getattr(
            self,
            "_direct_read_seen",
            {"bytes": 0, "cached": 0, "probes": 0, "fraction_sum": 0.0},
        )
        direct_bytes = stats["direct_read_bytes"] - seen["bytes"]
        cached = stats["cached_layers"] - seen["cached"]
        probes = stats["probes"] - seen["probes"]
        fraction_sum = stats["probe_fraction_sum"] - seen["fraction_sum"]
        self._direct_read_seen = {
            "bytes": stats["direct_read_bytes"],
            "cached": stats["cached_layers"],
            "probes": stats["probes"],
            "fraction_sum": stats["probe_fraction_sum"],
        }
        if direct_bytes <= 0:
            return
        logger.info(
            "Layerwise offload: %s read %.1f GiB straight from the drive this pass "
            "(%d tensors served from the page cache; mean sampled residency %.2f "
            "over %d probes).",
            self.layers_attr_str,
            direct_bytes / 1024**3,
            cached,
            fraction_sum / probes if probes else -1.0,
            probes,
        )

    def _log_debug_timing(self) -> None:
        """Debug: where this stage's layer traffic spent its time."""
        if not envs.SGLANG_DIFFUSION_DEBUG_LAYERWISE_TIMING:
            return
        courier = self._mapped_courier
        populator = self._mapped_populator
        if courier is None or not courier.stats["layers"]:
            self._debug_collect_wait_s = 0.0
            return
        cs = courier.stats
        ps = (
            populator.stats
            if populator is not None
            else {"populate_s": 0.0, "bytes": 0, "layers": 0}
        )
        logger.info(
            "Layerwise timing %s: layers=%d bytes=%.2fGiB direct=%s | courier: slot_sync=%.2fs "
            "populate_wait=%.2fs populate=%.2fs memcpy=%.2fs (direct_read=%.2fs %.2fGiB) "
            "h2d_issue=%.2fs | populator: "
            "layers=%d bytes=%.2fGiB busy=%.2fs | compute thread collect wait=%.2fs",
            self.layers_attr_str,
            cs["layers"],
            cs["bytes"] / (1024**3),
            courier._direct_copy,
            cs["slot_sync_s"],
            cs["populate_wait_s"],
            cs["populate_s"],
            cs["memcpy_s"],
            cs["direct_read_s"],
            cs["direct_read_bytes"] / (1024**3),
            cs["h2d_issue_s"],
            ps["layers"],
            ps["bytes"] / (1024**3),
            ps["populate_s"],
            self._debug_collect_wait_s,
        )
        for key in cs:
            cs[key] = 0.0 if isinstance(cs[key], float) else 0
        if populator is not None:
            with populator._lock:
                for key in ps:
                    ps[key] = 0.0 if isinstance(ps[key], float) else 0
        self._debug_collect_wait_s = 0.0

    def _mapped_source_may_be_cold(self, layer_idx: int) -> bool:
        """Whether this copy is the first read of the layer in this request."""
        return self._first_pass or self._materializing_all

    def _mapped_source_is_cold(self, layer_idx: int) -> bool:
        """Whether a mapped layer's file pages may go once its device copy lands.

        Only while every layer is being materialized for a permanent resident
        placement: those pages are not read again until a demotion. A
        stage-scoped resident set is re-armed from the same pages on the next
        request, and a streamed layer is re-read every step; marking either
        cold made the kernel evict exactly what the next request needed
        (measured on a GB10 as a 60 s first denoise step re-reading 23 GiB).
        """
        return self._materializing_all

    @torch.compiler.disable
    def _activate_residency(self) -> None:
        """Arm the resident set on the first denoise forward. The pinning itself is
        done by the ``prepare_for_next_req`` that follows in the same hook."""
        self._residency_active = True

    def get_target_with_name(self, name: str) -> torch.Tensor:
        """get the target model weight/buffer to be replaced"""
        if name in self._named_parameters:
            return self._named_parameters[name]
        if name in self._named_buffers:
            return self._named_buffers[name]
        for alias in offload_param_name_aliases(name):
            if alias in self._named_parameters:
                return self._named_parameters[alias]
            if alias in self._named_buffers:
                return self._named_buffers[alias]
        raise KeyError(name)

    def refresh_named_targets(self) -> None:
        """Repoint manager targets after LoRA wrap (``*.base_layer.weight``)."""
        live = dict(self.model.named_parameters())
        live_buffers = dict(self.model.named_buffers())
        for name in list(self._named_parameters):
            for alias in offload_param_name_aliases(name):
                if alias in live:
                    self._named_parameters[name] = live[alias]
                    break
        for name in list(self._named_buffers):
            if name in live_buffers:
                self._named_buffers[name] = live_buffers[name]

    def get_cpu_weight(self, name: str) -> torch.Tensor | None:
        """Current manager CPU tensor for ``name``, or None."""
        if not self.has_cpu_weight(name):
            return None
        layer_idx = self._match_layer_idx(name)
        if layer_idx is None:
            return None
        if self._synchronous_mps:
            return self._mps_cpu_weights.get(layer_idx, {}).get(name)
        meta = self._weight_metadata.get(layer_idx, {}).get(name)
        if meta is None:
            return None
        if meta.get("mapped", False):
            return self._mapped_cpu_weights[layer_idx][name]
        if meta.get("preserve_strides", False):
            return self._strided_cpu_weights[layer_idx][name]
        dtype = meta["dtype"]
        offset = meta["offset"]
        numel = meta["numel"]
        shape = meta["shape"]
        return self._consolidated_cpu_weights[layer_idx][dtype][
            offset : offset + numel
        ].reshape(shape)

    def set_use_dtype(self, dtype: torch.dtype | None) -> None:
        """Cast streamed layers to ``dtype`` as they load; the host stores keep theirs."""
        if dtype == self._use_dtype:
            return
        # layers on the device were loaded for the previous dtype
        self._release_layers(drop_resident=True)
        self._use_dtype = dtype

    def _in_use_dtype(self, tensor: torch.Tensor) -> torch.Tensor:
        if (
            self._use_dtype is None
            or not tensor.is_floating_point()
            or tensor.dtype == self._use_dtype
        ):
            return tensor
        return tensor.to(self._use_dtype)

    @torch.compiler.disable
    def prefetch_layer(self, layer_idx: int, non_blocking: bool = True) -> None:
        """
        idempotent
        """
        if not self.enabled or self.device is None:
            return
        capture_keepalive = getattr(self, "_graph_capture_keepalive", None)
        if capture_keepalive is not None:
            non_blocking = True
        if layer_idx < 0 or layer_idx >= self.num_layers:
            return
        finish_offload_writeback()
        if self._mapped_store_dirty:
            self._reset_mapped_courier()
        if layer_idx in self._gpu_layers:
            return
        if layer_idx in self._staged_copies:
            if not non_blocking:
                self._join_staged_copy(layer_idx)
            return
        if layer_idx in self._courier_inflight:
            if non_blocking:
                return
            self._collect_mapped_layer(layer_idx)
            return
        if self._synchronous_mps:
            cpu_weights = self._mps_cpu_weights.get(layer_idx)
            if not cpu_weights:
                return
            with torch.inference_mode(False), torch.no_grad():
                for name, cpu_tensor in cpu_weights.items():
                    target = self.get_target_with_name(name)
                    target.data = self._wrap_for_target(
                        target,
                        cpu_tensor.to(device=self.device, non_blocking=False),
                    )
            self._gpu_layers.add(layer_idx)
            return
        if layer_idx not in self._consolidated_cpu_weights and not (
            self._mapped_cpu_weights.get(layer_idx)
        ):
            return
        if self.copy_stream is not None:
            self.copy_stream.wait_stream(torch.get_device_module().current_stream())
            stream_context = torch.get_device_module().stream(self.copy_stream)
        else:
            # the device has no CUDA-like stream or pinned-memory support
            non_blocking = False
            stream_context = nullcontext()

        # A mapped source is synchronous on this thread however the copy is
        # requested, so hand those weights to the courier and let it overlap
        # this layer's transfer with the previous layer's compute. Blocking
        # callers keep the direct path: they need the weights now.
        ship_mapped = False
        if self._mapped_cpu_weights.get(layer_idx) and (
            non_blocking or self._blocking_load_via_courier()
        ):
            courier = self._ensure_mapped_courier()
            if courier is not None and courier.submit(layer_idx):
                self._courier_inflight.add(layer_idx)
                ship_mapped = True
                if (
                    non_blocking
                    and not envs.SGLANG_DIFFUSION_DISABLE_MAPPED_WILLNEED
                    and not courier.direct_read
                    and self._file_backed_mapped_weights.get(layer_idx)
                ):
                    # Schedule the disk read for this layer's pages now, in
                    # one bulk request, so it overlaps the previous layer's
                    # compute instead of trickling in at fault-time beats.
                    mapped_weights.advise_willneed(
                        self._mapped_cpu_weights[layer_idx].values()
                    )
                    if self._first_pass:
                        # On the pass that may find pages cold, keep the drive
                        # saturated several layers ahead from parallel threads:
                        # one sequential stream idles the NVMe at ~1 GiB/s
                        # while a layer is staged and computed; twelve streams
                        # within one shard measured ~3 GiB/s on a GB10.
                        self._populate_ahead(layer_idx)

        if self._stages_layer(layer_idx):
            self._submit_staged_copy(layer_idx)
            if not non_blocking:
                self._join_staged_copy(layer_idx)
            return

        # create gpu buffer and load from CPU buffer
        gpu_buffers: Dict[torch.dtype, torch.Tensor] = {}
        with (
            torch.inference_mode(False),
            torch.no_grad(),
            stream_context,
        ):
            for dtype, cpu_buffer in self._consolidated_cpu_weights.get(
                layer_idx, {}
            ).items():
                gpu_buffer = torch.empty(
                    cpu_buffer.shape, dtype=dtype, device=self.device
                )
                gpu_buffer.copy_(cpu_buffer, non_blocking=non_blocking)
                # offsets count elements, so they still index the cast buffer
                gpu_buffers[dtype] = self._in_use_dtype(gpu_buffer)

            # restore model's weights by their metadata using the same copy stream
            # so the recorded event covers both flat-buffer and stride-preserving copies.
            for name, meta in self._weight_metadata[layer_idx].items():
                target = self.get_target_with_name(name)
                if meta.get("mapped", False):
                    if ship_mapped:
                        # the courier stages and ships these; bound at collect
                        continue
                    # Straight from the mapping. Not pinned, so this copy runs
                    # on the compute thread rather than ahead of it, and a page
                    # the kernel has reclaimed is faulted back in here.
                    cpu_tensor = self._mapped_cpu_weights[layer_idx][name]
                    if not envs.SGLANG_DIFFUSION_DISABLE_MAPPED_WILLNEED:
                        # A blocking read on this thread: fault the range in
                        # sequentially so a cold cache fills at drive speed.
                        mapped_weights.populate_mapped_source([cpu_tensor])
                    gpu_tensor = torch.empty(
                        meta["shape"], dtype=meta["dtype"], device=self.device
                    )
                    gpu_tensor.copy_(cpu_tensor, non_blocking=False)
                    if self._mapped_source_is_cold(layer_idx):
                        mapped_weights._advise_mapped_source_cold(
                            cpu_tensor, reclaim=True
                        )
                    target.data = self._wrap_for_target(
                        target, self._in_use_dtype(gpu_tensor)
                    )
                    continue

                if meta.get("preserve_strides", False):
                    # Recreate the original view layout instead of flatten+view.
                    # ModelOpt FP8 relies on a transposed runtime weight layout,
                    # so preserving stride is part of correctness, not just an
                    # optimization detail.
                    cpu_tensor = self._strided_cpu_weights[layer_idx][name]
                    gpu_tensor = torch.empty_strided(
                        size=meta["shape"],
                        stride=meta["stride"],
                        dtype=meta["dtype"],
                        device=self.device,
                    )
                    gpu_tensor.copy_(cpu_tensor, non_blocking=non_blocking)
                    target.data = self._wrap_for_target(
                        target, self._in_use_dtype(gpu_tensor)
                    )
                    continue

                dtype = meta["dtype"]
                gpu_buffer = gpu_buffers[dtype]

                # map the parameter's data to the correct slice of the GPU buffer;
                # as_strided keeps size-one-dim strides, which pick the conv layout
                local_tensor = gpu_buffer[
                    meta["offset"] : meta["offset"] + meta["numel"]
                ].as_strided(meta["shape"], meta["stride"])
                target.data = self._wrap_for_target(target, local_tensor)

        if self.copy_stream is not None and capture_keepalive is None:
            # record after all copies so the consumer waits for every weight copy
            event = torch.get_device_module().Event()
            event.record(self.copy_stream)
            self._prefetch_events[layer_idx] = event

        if not ship_mapped:
            self._gpu_layers.add(layer_idx)
        elif not non_blocking:
            self._collect_mapped_layer(layer_idx)

    def _stages_layer(self, layer_idx: int) -> bool:
        if (
            not self._background_copy
            or self._staging_failed
            # the first load runs before the pin layout is final
            or not self._configured
            or self._layer_hosting.get(layer_idx) != "pageable"
        ):
            return False
        if self._staged_copier is None:
            try:
                self._staged_copier = shared_copier(self.device)
            except RuntimeError as exc:
                logger.warning(
                    "--layerwise-background-copy is off for %s: its staging memory "
                    "could not be pinned (%s)",
                    self._pin_component_name,
                    exc,
                )
                self._staging_failed = True
                return False
        return True

    def _submit_staged_copy(self, layer_idx: int) -> None:
        # the parameters stay placeholders until the copy is joined
        stores = {
            **self._consolidated_cpu_weights.get(layer_idx, {}),
            **self._strided_cpu_weights.get(layer_idx, {}),
        }
        with (
            torch.inference_mode(False),
            torch.no_grad(),
            torch.get_device_module().stream(self.copy_stream),
        ):
            tensors = {
                key: torch.empty_strided(
                    store.shape,
                    store.stride(),
                    dtype=(
                        self._use_dtype
                        if self._use_dtype is not None and store.is_floating_point()
                        else store.dtype
                    ),
                    device=self.device,
                )
                for key, store in stores.items()
            }
            if self._use_dtype is not None:
                # models read the cast dtype from the first layer before its hook runs
                for name, meta in self._weight_metadata[layer_idx].items():
                    target = self.get_target_with_name(name)
                    key = name if meta.get("preserve_strides", False) else meta["dtype"]
                    target.data = self._get_shared_empty_tensor_for_target(
                        target, tensors[key].dtype
                    )
        copy = self._staged_copier.submit(
            [(store, tensors[key]) for key, store in stores.items()],
            stream=self.copy_stream,
        )
        self._staged_copies[layer_idx] = (copy, tensors)

    def _join_staged_copy(self, layer_idx: int) -> None:
        copy, tensors = self._staged_copies[layer_idx]
        try:
            copied = copy.wait()
        except RuntimeError:
            self.release_layer(layer_idx, force=True)
            raise
        del self._staged_copies[layer_idx]
        torch.get_device_module().current_stream().wait_event(copied)
        self._prefetch_events[layer_idx] = copied
        with torch.inference_mode(False), torch.no_grad():
            for name, meta in self._weight_metadata[layer_idx].items():
                target = self.get_target_with_name(name)
                if meta.get("preserve_strides", False):
                    tensor = tensors[name]
                else:
                    tensor = tensors[meta["dtype"]][
                        meta["offset"] : meta["offset"] + meta["numel"]
                    ].as_strided(meta["shape"], meta["stride"])
                target.data = self._wrap_for_target(target, tensor)
        self._gpu_layers.add(layer_idx)

    def _blocking_load_via_courier(self) -> bool:
        """Whether a blocking load should still go through the courier.

        A caller that needs the layer now (arming a resident set, the
        materialization of a permanent placement) otherwise faults the
        mapping in on this thread; when the courier reads directly, cold
        pages arrive at the drive's rate instead (measured 4.7 s vs 12 s for
        the same 47 GiB on one NVMe).
        """
        courier = self._ensure_mapped_courier()
        return courier is not None and courier.direct_read

    def _reset_mapped_courier(self) -> None:
        """Drop courier state after LoRA rewrites a mapped CPU store."""
        courier = self._mapped_courier
        if courier is not None:
            courier.close()
            self._mapped_courier = None
        self._courier_inflight.clear()
        self._mapped_store_dirty = False

    def _should_direct_read_mapped(self) -> bool:
        """Whether a newly constructed mapped courier should enable O_DIRECT."""
        self.resolve_pending_file_backed()
        file_backed_bytes = self._file_backed_mapped_bytes
        if not file_backed_bytes:
            return False
        return (
            (host_copies_are_redundant() or page_cache_cannot_hold(file_backed_bytes))
            and not envs.SGLANG_DIFFUSION_DISABLE_MAPPED_DIRECT_READ
            # the size floor guards components re-streamed many times
            # per request; one armed once (every layer resident) has
            # no such pass to protect
            and (
                file_backed_bytes >= mapped_weights.MAPPED_DIRECT_READ_MIN_BYTES
                or not self._streamed_order
            )
        )

    def _ensure_mapped_courier(self) -> Optional[mapped_weights.MappedLayerCourier]:
        """The courier, built on first use; None where it cannot help."""
        if self._mapped_courier is not None:
            return self._mapped_courier
        if envs.SGLANG_DIFFUSION_DISABLE_MAPPED_COURIER:
            return None
        if self._courier_retired:
            # a courier that failed stays retired: its layers keep the synchronous copy
            return None
        if self.copy_stream is None or self._synchronous_mps:
            return None
        if not any(self._mapped_cpu_weights.values()):
            return None
        try:
            self._mapped_courier = mapped_weights.MappedLayerCourier(
                mapped_cpu_weights=self._mapped_cpu_weights,
                weight_metadata=self._weight_metadata,
                device=self.device,
                pin_slots=current_platform.is_cuda(),
                # Measured on a GB10: a copy_ straight from file-backed pages ran
                # at 0.67 GiB/s (the driver stages pageable sources page by
                # page) and the process's anonymous memory grew past 100 GiB;
                # the pinned slots stay even on a shared pool.
                direct_copy=False,
                # A host that cannot cache the mapping re-reads it from the
                # drive every pass anyway, through 4 KiB faults at the mercy
                # of readahead; O_DIRECT into the slots reads at the drive's
                # sequential rate (9.4 vs ~1.1 GiB/s on a GB10 NVMe).
                direct_read=self._should_direct_read_mapped(),
                direct_read_always=host_copies_are_redundant(),
                cold_source=self._mapped_source_is_cold,
                populate_source=self._mapped_source_may_be_cold,
                await_populated=self._await_mapped_populated,
            )
            logger.info(
                "Layerwise offload: %s ships mapped layers through a courier "
                "thread with %d pinned slots, so their device copies overlap "
                "compute instead of stalling it.",
                self.layers_attr_str,
                mapped_weights.MappedLayerCourier._NUM_SLOTS,
            )
        except (RuntimeError, MemoryError, ValueError) as exc:
            logger.info(
                "Layerwise offload: no courier for mapped layers (%s); they "
                "keep the synchronous copy.",
                exc,
            )
            self._mapped_courier = None
            self._courier_retired = True
        return self._mapped_courier

    def _collect_mapped_layer(self, layer_idx: int) -> None:
        """Bind a shipped layer's tensors on the compute thread."""
        courier = self._mapped_courier
        started = time.perf_counter()
        try:
            event, tensors = courier.collect(layer_idx)
        except Exception as exc:
            # The courier is out of service: fall back to the direct
            # synchronous path for this and every later layer.
            logger.warning(
                "Layerwise offload: courier failed for layer %d (%s); mapped "
                "layers return to the synchronous copy.",
                layer_idx,
                exc,
            )
            self._mapped_courier = None
            self._courier_retired = True
            self._courier_inflight.discard(layer_idx)
            self.prefetch_layer(layer_idx, non_blocking=False)
            return
        # debug counter; a manager built without __init__ (tests) has none yet
        self._debug_collect_wait_s = getattr(self, "_debug_collect_wait_s", 0.0) + (
            time.perf_counter() - started
        )
        compute_stream = torch.get_device_module().current_stream()
        compute_stream.wait_event(event)
        with torch.inference_mode(False), torch.no_grad():
            for name, gpu_tensor in tensors.items():
                # wait_event orders the copy; record_stream keeps its storage
                # live until the consuming kernels finish.
                if gpu_tensor.device.type != "cpu":
                    gpu_tensor.record_stream(compute_stream)
                target = self.get_target_with_name(name)
                target.data = self._wrap_for_target(
                    target, self._in_use_dtype(gpu_tensor)
                )
        self._courier_inflight.discard(layer_idx)
        self._gpu_layers.add(layer_idx)

    @torch.compiler.disable
    def release_layer(self, layer_idx: int, force: bool = False) -> None:
        """
        lightweight release layer weights
        Basically set the reference count to the gpu weight tensor to zero. The weights on cpu is untouched

        Resident layers are kept across denoise steps
        """
        if not self.enabled or self.device is None:
            return
        # No host store to fall back to. `force` ends a stage-lifetime set;
        # it does not apply here.
        if layer_idx in self._permanent_set:
            return

        if not force and layer_idx in self._retained_set:
            return

        # clear prefetch event, since it's useless and needs to be reset
        self._prefetch_events.pop(layer_idx, None)

        if layer_idx in self._staged_copies:
            copy, _ = self._staged_copies.pop(layer_idx)
            copy.cancel()
        elif layer_idx not in self._gpu_layers:
            return

        if self.copy_stream is not None:
            # the allocator unmaps these buffers once copy_stream is idle, so it
            # has to follow the kernels that still read them
            self.copy_stream.wait_stream(torch.get_device_module().current_stream())

        with torch.inference_mode(False), torch.no_grad():
            for name, meta in self._weight_metadata.get(layer_idx, {}).items():
                target = self.get_target_with_name(name)
                # Wraparound prefetch will reload the layer when it is needed again
                target.data = self._get_shared_empty_tensor_for_target(
                    target, meta["dtype"]
                )

        self._gpu_layers.discard(layer_idx)
        if self._synchronous_mps:
            # mps dispatch is asynchronous, so a tensor rebinding alone leaves
            # prior layer allocations live until the command buffer drains
            torch.mps.synchronize()
            torch.mps.empty_cache()

    @torch.compiler.disable
    def release_after_use(self, *, keep_resident: bool = False) -> None:
        """This component's use has ended; release what that use was streaming.

        Distinct from `release_all`, which is the literal operation and stays
        that way for a full reset. A use ending asks a narrower question: the
        streamed window is certainly dead, but the resident set only is if
        nothing will want it before something else needs the room.

        The two were the same call, and that is why `resident_layers` does
        nothing for any component whose use is a single forward pass rather
        than a denoise loop -- the set is prefetched at the start of the use
        and dropped at the end of it, every request. `keep_resident` is how a
        caller that knows the memory picture says otherwise; it defaults to the
        long-standing behaviour, so nothing moves until someone asks.
        """
        self._release_layers(drop_resident=not keep_resident)

    @torch.compiler.disable
    def release_all(self) -> None:
        """Release every layer, resident ones included. A full reset."""
        self._release_layers(drop_resident=True)

    def _release_layers(self, *, drop_resident: bool) -> None:
        self._log_direct_read_summary()
        self._log_debug_timing()
        if self._mapped_populator is not None:
            self._mapped_populator.reset()
        if not self.enabled or self.device is None:
            return
        if self.copy_stream is not None:
            torch.get_device_module().current_stream().wait_stream(self.copy_stream)

        # A layer still in flight holds device tensors inside the courier;
        # collecting binds and accounts for them so the release below sees them.
        for layer_idx in list(self._courier_inflight):
            self._collect_mapped_layer(layer_idx)

        for layer_idx in [*self._gpu_layers, *self._staged_copies]:
            # `force` is what overrides release_layer's own skip of the resident
            # set, so not forcing is all it takes to leave that set alone.
            self.release_layer(layer_idx, force=drop_resident)
        # The next use starts a new request; its first pass over the layers may
        # find their pages evicted and is the one worth faulting in
        # sequentially. Layers still on the device were never evicted.
        self._first_pass = drop_resident

    def rollback_materialization(self) -> None:
        """Restore streaming after a failed attempt to load every layer."""
        self.enabled = True
        try:
            # Don't bind mapped weights or retry a failed transfer while
            # recovering from an allocation failure.
            courier = self._mapped_courier
            for index in list(self._courier_inflight):
                self._courier_inflight.discard(index)
                if courier is not None and courier.pending(index):
                    try:
                        event, tensors = courier.collect(index)
                        event.synchronize()
                        del tensors
                    except Exception:
                        logger.warning(
                            "Discarding failed mapped transfer for layer %d", index
                        )
                        self._courier_retired = True
            # The last layer can have some tensors bound before it is counted
            # in _gpu_layers. Reset all host-backed bindings on this cold path.
            self._gpu_layers.update(self._weight_metadata)
            self.release_all()
            if courier is not None and self._courier_retired:
                self._reset_mapped_courier()
        finally:
            self.register_forward_hooks()

    @torch.compiler.disable
    def load_all_layers(self) -> None:
        """Load all layers from CPU to GPU."""
        if not self.enabled or self.device is None:
            return
        if self.copy_stream is not None:
            torch.get_device_module().current_stream().wait_stream(self.copy_stream)

        self._materializing_all = True
        try:
            for layer_idx in range(self.num_layers):
                if layer_idx not in self._gpu_layers:
                    # Anonymous host stores can fill the copy stream without a
                    # per-layer host wait. Checkpoint mappings still use the
                    # synchronous path: the mapped courier has a bounded slot
                    # ring intended to overlap one forward, not materialize a
                    # whole model at once.
                    self.prefetch_layer(
                        layer_idx,
                        non_blocking=not bool(self._mapped_cpu_weights.get(layer_idx)),
                    )
            for layer_idx in list(self._staged_copies):
                self._join_staged_copy(layer_idx)
        finally:
            self._materializing_all = False
        if self.copy_stream is not None:
            torch.get_device_module().current_stream().wait_stream(self.copy_stream)

    def release_host_stores(self) -> None:
        """Drop rollback stores after a resident placement is validated.

        The real device tensors must already be materialized and the manager
        disabled. Repacking pinned stores as pageable here would copy the full
        checkpoint for data that will never be streamed again.
        """
        if self.enabled:
            raise RuntimeError("cannot release host stores while offload is enabled")
        if self._mapped_courier is not None:
            self._mapped_courier.close()
            self._mapped_courier = None
        if self._mapped_populator is not None:
            self._mapped_populator.close()
            self._mapped_populator = None
        if self._courier_inflight:
            raise RuntimeError(
                "cannot release host stores with mapped copies in flight"
            )

        self._consolidated_cpu_weights.clear()
        self._strided_cpu_weights.clear()
        self._mapped_cpu_weights.clear()
        self._owned_mapped_weights.clear()
        self._file_backed_mapped_weights.clear()
        self._pending_refit_cpu_weights.clear()
        self._mps_cpu_weights.clear()
        self._weight_metadata.clear()
        self._prefetch_events.clear()
        self._mapped_bytes = 0
        self._file_backed_mapped_bytes = 0
        self._configured = False

    @torch.compiler.disable
    def sync_layer_to_cpu(self, layer_idx: int) -> None:
        """Sync a layer's weights from GPU back to CPU."""
        if not self.enabled or layer_idx not in self._gpu_layers:
            return
        if self._synchronous_mps:
            # inference does not mutate parameters; retain the original mapped
            # tensor instead of materializing a CPU copy after every layer
            return
        if layer_idx not in self._consolidated_cpu_weights:
            return

        if self.copy_stream is not None:
            torch.get_device_module().current_stream().wait_stream(self.copy_stream)

        # Collect current GPU weights and write back to CPU buffer
        for name, meta in self._weight_metadata.get(layer_idx, {}).items():
            if meta.get("mapped", False):
                # The store is the checkpoint file. Inference does not mutate
                # weights, so there is nothing to write back; writing would
                # copy-on-write the mapping into the anonymous memory this
                # exists to avoid.
                continue
            target = self.get_target_with_name(name)
            target_local = self._to_local_tensor(target)
            if meta.get("preserve_strides", False):
                self._strided_cpu_weights[layer_idx][name].copy_(target_local.cpu())
                continue

            gpu_weight = target_local.flatten().cpu()

            dtype = meta["dtype"]
            cpu_buffer = self._consolidated_cpu_weights[layer_idx][dtype]
            offset = meta["offset"]
            numel = meta["numel"]
            cpu_buffer[offset : offset + numel].copy_(gpu_weight)

    @torch.compiler.disable
    def sync_all_layers_to_cpu(self) -> None:
        """Sync all loaded layers' weights from GPU back to CPU."""
        if not self.enabled or self.device is None:
            return
        if self.copy_stream is not None:
            torch.get_device_module().current_stream().wait_stream(self.copy_stream)

        for layer_idx in list(self._gpu_layers):
            self.sync_layer_to_cpu(layer_idx)

    def _issue_host_copy(self, dest: torch.Tensor, src: torch.Tensor) -> None:
        """Blocking copy into the manager CPU dest."""
        src = src.detach()
        if src.device.type == "cuda" and not src.is_contiguous():
            src = src.contiguous()
        dest.copy_(src)

    def _discard_pending_refit_cpu_weight(self, layer_idx: int, name: str) -> None:
        pending = self._pending_refit_cpu_weights.get(layer_idx)
        if pending is None:
            return
        pending.discard(name)
        if not pending:
            del self._pending_refit_cpu_weights[layer_idx]

    def has_pending_file_backed_refits(self) -> bool:
        """Whether refitted CPU weights still await file-backing resolution."""
        return bool(self._pending_refit_cpu_weights)

    def resolve_pending_file_backed(self, regions: MappedRegions | None = None) -> None:
        """Classify pending CPU refits against a fresh process mapping snapshot."""
        if not self._pending_refit_cpu_weights:
            return
        snapshot = MappedRegions() if regions is None else regions
        for layer_idx, names in self._pending_refit_cpu_weights.items():
            weights = self._mapped_cpu_weights.get(layer_idx)
            if not weights:
                continue
            file_backed = self._file_backed_mapped_weights.setdefault(layer_idx, set())
            for name in names:
                tensor = weights.get(name)
                if tensor is not None and snapshot.holds(tensor):
                    if name not in file_backed:
                        file_backed.add(name)
                        self._file_backed_mapped_bytes += (
                            tensor.numel() * tensor.element_size()
                        )
        self._pending_refit_cpu_weights.clear()

    @torch.compiler.disable
    def update_cpu_weights(
        self, weight_dict: Dict[str, torch.Tensor]
    ) -> Set[str] | None:
        """Update consolidated CPU buffers with new weights.

        When layerwise offload (--dit-layerwise-offload) is enabled, the
        offload manager replaces GPU parameters with small torch.empty((1,))
        placeholders while real weights live in consolidated pinned CPU
        buffers.

        The refit process writes new weights directly into the CPU buffers,
        bypassing the placeholders.  For any layer that happens to be resident
        on the GPU at update time, the live GPU tensor is also updated.

        Args:
            weight_dict: Mapping of parameter name to new weight tensor.

        Returns:
            Set of parameter names that were successfully updated.

        Raises:
            ValueError: If a weight's shape does not match the recorded
                metadata (i.e., the real shape, not the placeholder shape).
        """
        if not self.enabled:
            return None

        updated_names: Set[str] = set()
        if self._synchronous_mps:
            for name, loaded_weight in weight_dict.items():
                layer_idx = self._match_layer_idx(name)
                if layer_idx is None:
                    continue
                cpu_tensor = self._mps_cpu_weights.get(layer_idx, {}).get(name)
                if cpu_tensor is None:
                    continue
                if tuple(cpu_tensor.shape) != tuple(loaded_weight.shape):
                    raise ValueError(
                        f"Shape mismatch for {name}: "
                        f"expected={tuple(cpu_tensor.shape)}, "
                        f"loaded={tuple(loaded_weight.shape)}"
                    )
                replacement = loaded_weight.to(
                    device="cpu", dtype=cpu_tensor.dtype
                ).detach()
                self._mps_cpu_weights[layer_idx][name] = replacement
                if layer_idx in self._gpu_layers:
                    target = self.get_target_with_name(name)
                    target.data = self._wrap_for_target(
                        target,
                        replacement.to(device=target.device, dtype=target.dtype),
                    )
                updated_names.add(name)
            return updated_names

        for name, loaded_weight in weight_dict.items():
            layer_idx = self._match_layer_idx(name)
            if layer_idx is None:
                continue
            meta_layer = self._weight_metadata.get(layer_idx)
            if meta_layer is None or name not in meta_layer:
                continue

            if layer_idx in self._staged_copies:
                self._join_staged_copy(layer_idx)

            meta = meta_layer[name]
            local_loaded_weight = self._to_local_tensor(loaded_weight)
            if tuple(meta["shape"]) != tuple(local_loaded_weight.shape):
                raise ValueError(
                    f"Shape mismatch for {name}: "
                    f"expected={tuple(meta['shape'])}, "
                    f"loaded={tuple(local_loaded_weight.shape)}"
                )
            if local_loaded_weight.dtype != meta["dtype"]:
                raise ValueError(
                    f"Dtype mismatch for {name}: "
                    f"buffer={meta['dtype']}, incoming={local_loaded_weight.dtype}. "
                    "Casting would silently corrupt offloaded weights."
                )

            dtype = meta["dtype"]
            src = local_loaded_weight.detach()
            if src.dtype != dtype:
                src = src.to(dtype=dtype)
            if not src.is_contiguous():
                src = src.contiguous()
            if meta.get("mapped", False):
                existing = self._mapped_cpu_weights[layer_idx].get(name)
                owned = self._owned_mapped_weights.setdefault(layer_idx, set())
                file_backed = self._file_backed_mapped_weights.setdefault(
                    layer_idx, set()
                )
                was_file_backed = name in file_backed
                if name in owned and src.data_ptr() == existing.data_ptr():
                    # the caller wrote this manager's own buffer in place
                    host_weight = existing
                    file_backed.discard(name)
                    self._discard_pending_refit_cpu_weight(layer_idx, name)
                elif src.device.type == "cpu":
                    # kept as it is, as at load: a new checkpoint stays mapped,
                    # and its file backing is resolved lazily at query time
                    host_weight = src
                    owned.discard(name)
                    file_backed.discard(name)
                    self._pending_refit_cpu_weights.setdefault(layer_idx, set()).add(
                        name
                    )
                elif name in owned:
                    host_weight = existing
                    self._issue_host_copy(host_weight, src)
                    file_backed.discard(name)
                    self._discard_pending_refit_cpu_weight(layer_idx, name)
                else:
                    host_weight = torch.empty(meta["shape"], dtype=dtype)
                    self._issue_host_copy(host_weight, src)
                    owned.add(name)
                    file_backed.discard(name)
                    self._discard_pending_refit_cpu_weight(layer_idx, name)
                self._mapped_cpu_weights[layer_idx][name] = host_weight
                if was_file_backed:
                    nbytes = host_weight.numel() * host_weight.element_size()
                    self._file_backed_mapped_bytes = max(
                        0, self._file_backed_mapped_bytes - nbytes
                    )
                self._mapped_store_dirty = True
                self._courier_inflight.discard(layer_idx)
                courier = self._mapped_courier
                if courier is not None:
                    with courier._ready:
                        courier._results.pop(layer_idx, None)
            elif meta.get("preserve_strides", False):
                self._issue_host_copy(self._strided_cpu_weights[layer_idx][name], src)
            else:
                offset = meta["offset"]
                numel = meta["numel"]
                cpu_buffer = self._consolidated_cpu_weights[layer_idx][dtype]
                self._issue_host_copy(
                    cpu_buffer[offset : offset + numel], src.flatten()
                )

            if layer_idx in self._gpu_layers:
                target = self.get_target_with_name(name)
                target_local = self._to_local_tensor(target)
                with torch.no_grad():
                    target_local.copy_(
                        src.to(device=target_local.device, dtype=target_local.dtype)
                    )

            updated_names.add(name)

        return updated_names

    @property
    def pin_budget(self) -> HostPinBudget:
        return self._pin_budget

    def offloaded_weight_bytes(self) -> int:
        """Physical bytes of this manager's weights, alignment padding included.

        The planner subtracts this from a storage-based component footprint and
        adds the device peak back, so it uses the unit of ``layer_weight_bytes``.
        """
        return sum(self.layer_weight_bytes().values())

    def layer_weight_bytes(self) -> dict[int, int]:
        """Physical bytes copied to the device for each managed layer."""
        totals = self.layer_host_store_bytes()
        for layer_idx, tensors in self._mapped_cpu_weights.items():
            totals[layer_idx] += sum(
                tensor.numel() * tensor.element_size() for tensor in tensors.values()
            )
        return totals

    def layer_host_store_bytes(self) -> dict[int, int]:
        """Physical anonymous host-store bytes booked for each managed layer."""
        totals = {layer_idx: 0 for layer_idx in self._weight_metadata}
        for layer_idx, buffers in self._consolidated_cpu_weights.items():
            totals[layer_idx] += sum(
                buffer.untyped_storage().nbytes() for buffer in buffers.values()
            )
        for layer_idx, tensors in self._strided_cpu_weights.items():
            totals[layer_idx] += sum(
                tensor.untyped_storage().nbytes() for tensor in tensors.values()
            )
        return totals

    def mapped_layer_bytes(self) -> dict[int, int]:
        """Per-layer bytes still backed by a checkpoint file mapping."""
        self.resolve_pending_file_backed()
        result: dict[int, int] = {}
        for layer_idx, weights in self._mapped_cpu_weights.items():
            file_backed = self._file_backed_mapped_weights.get(layer_idx)
            if not weights or not file_backed:
                continue
            nbytes = sum(
                tensor.numel() * tensor.element_size()
                for name, tensor in weights.items()
                if name in file_backed
            )
            if nbytes > 0:
                result[layer_idx] = nbytes
        return result

    def mapped_layers_use_direct_read(self) -> bool:
        """Whether mapped layers currently bypass the OS page cache via O_DIRECT."""
        if not self.enabled:
            return False
        self.resolve_pending_file_backed()
        if not self._file_backed_mapped_bytes:
            return False
        courier = self._mapped_courier
        if courier is not None and not self._mapped_store_dirty:
            return bool(
                not courier._broken
                and courier.direct_read
                and courier._direct_read_always
            )
        if (
            self._courier_retired
            or envs.SGLANG_DIFFUSION_DISABLE_MAPPED_COURIER
            or self.copy_stream is None
            or self._synchronous_mps
            or not hasattr(os, "O_DIRECT")
            or not host_copies_are_redundant()
        ):
            return False
        return self._should_direct_read_mapped()

    def cache_backed_mapped_layer_bytes(self) -> dict[int, int]:
        """Per-layer file-backed mapped bytes served through the OS page cache."""
        if self.mapped_layers_use_direct_read():
            return {}
        return self.mapped_layer_bytes()

    def direct_read_mapped_layer_bytes(self) -> dict[int, int]:
        """Per-layer file-backed mapped bytes read directly via O_DIRECT."""
        if not self.mapped_layers_use_direct_read():
            return {}
        return self.mapped_layer_bytes()

    def pinned_host_weight_bytes(self) -> int:
        layer_bytes = self.layer_host_store_bytes()
        return sum(
            layer_bytes.get(layer_idx, 0) for layer_idx in self.pinned_layer_indices()
        )

    def pinnable_layer_indices(self) -> tuple[int, ...]:
        """Layers whose anonymous host store can switch pinning in place."""
        if not self.pin_cpu_memory:
            return ()
        return tuple(
            layer_idx
            for layer_idx, placement in sorted(self._layer_hosting.items())
            if placement != "mapped"
        )

    def pinned_layer_indices(self) -> tuple[int, ...]:
        return tuple(
            layer_idx
            for layer_idx, placement in sorted(self._layer_hosting.items())
            if placement == "pinned"
        )

    def _repack_layer_host_store(self, layer_idx: int, *, pinned: bool) -> None:
        if self._mapped_cpu_weights.get(layer_idx):
            raise ValueError(
                f"layer {layer_idx} retains checkpoint mappings and cannot be repacked"
            )

        consolidated: Dict[torch.dtype, torch.Tensor] = {}
        for dtype, source in self._consolidated_cpu_weights.get(layer_idx, {}).items():
            target = (
                mapped_weights._pinned_empty(*source.shape, dtype=dtype)
                if pinned
                else torch.empty(source.shape, dtype=dtype, device="cpu")
            )
            target.copy_(source)
            consolidated[dtype] = target

        strided: Dict[str, torch.Tensor] = {}
        for name, source in self._strided_cpu_weights.get(layer_idx, {}).items():
            target = (
                mapped_weights._pinned_empty(
                    source.shape, dtype=source.dtype, stride=source.stride()
                )
                if pinned
                else torch.empty_strided(
                    size=source.shape,
                    stride=source.stride(),
                    dtype=source.dtype,
                    device="cpu",
                )
            )
            target.copy_(source)
            strided[name] = target

        self._consolidated_cpu_weights[layer_idx] = consolidated
        self._strided_cpu_weights[layer_idx] = strided

    def _set_layer_pinned(self, layer_idx: int, *, pinned: bool) -> None:
        current = self._layer_hosting[layer_idx]
        if (current == "pinned") == pinned:
            return
        layer_bytes = self.layer_host_store_bytes().get(layer_idx, 0)
        if pinned and not self._pin_budget.request(
            component_name=self._pin_component_name,
            weight_bytes=layer_bytes,
        ):
            raise MemoryError(
                f"host pin budget cannot pin {self._pin_component_name} "
                f"layer {layer_idx}"
            )
        # unpinned stores return their allowance through the storage finalizer
        # when the repack drops them; a new pin hands its lease to the new stores
        untracked_bytes = layer_bytes if pinned else 0
        try:
            self._repack_layer_host_store(layer_idx, pinned=pinned)
            if pinned:
                for stores in (
                    self._consolidated_cpu_weights.get(layer_idx, {}),
                    self._strided_cpu_weights.get(layer_idx, {}),
                ):
                    for tensor in stores.values():
                        storage = tensor.untyped_storage()
                        self._pin_budget.track_storage(storage)
                        untracked_bytes -= storage.nbytes()
        finally:
            self._pin_budget.release(untracked_bytes)
        self._layer_hosting[layer_idx] = "pinned" if pinned else "pageable"

    def _validated_pin_target(self, pinned_layers: Iterable[int]) -> set[int]:
        target = set()
        for idx in pinned_layers:
            if isinstance(idx, bool) or not isinstance(idx, int):
                raise ValueError("pinned layer indices must be integers")
            target.add(idx)
        pinnable = set(self.pinnable_layer_indices())
        if not target <= pinnable:
            raise ValueError(
                f"pinned layer selection contains non-pinnable layers: "
                f"{sorted(target - pinnable)}"
            )
        return target

    def set_pinned_layers(self, pinned_layers: Iterable[int]) -> tuple[int, ...]:
        """Reassign the manager's anonymous host stores between pin tiers.

        Mapped layers stay mapped: materializing them would consume host RAM
        outside the pin budget and can turn a bounded configuration into a host
        OOM. Unpins run before new pins, so one component can hand its
        allowance to another without a transient HostPin oversubscription.
        Returns the previously pinned layers.
        """
        with self._pin_budget.transaction():
            return self._apply_pin_target(self._validated_pin_target(pinned_layers))

    def _apply_pin_target(self, target: set[int]) -> tuple[int, ...]:
        previous = self.pinned_layer_indices()
        current = set(previous)
        changed_unpinned: list[int] = []
        changed_pinned: list[int] = []
        try:
            for layer_idx in sorted(current - target):
                self._set_layer_pinned(layer_idx, pinned=False)
                changed_unpinned.append(layer_idx)
            for layer_idx in sorted(target - current):
                self._set_layer_pinned(layer_idx, pinned=True)
                changed_pinned.append(layer_idx)
        except Exception:
            for layer_idx in reversed(changed_pinned):
                self._set_layer_pinned(layer_idx, pinned=False)
            for layer_idx in reversed(changed_unpinned):
                self._set_layer_pinned(layer_idx, pinned=True)
            raise
        return previous

    def _layer_bytes_by_residency(
        self, resident_layers: int | None, residency_policy: str | None
    ) -> tuple[list[int], list[int]]:
        count = self.resident_layers if resident_layers is None else resident_layers
        policy = self.residency_policy if residency_policy is None else residency_policy
        streamed = set(
            compute_streamed_layers(
                num_layers=self.num_layers, resident_layers=count, policy=policy
            )
        )
        layer_bytes = self.layer_weight_bytes()
        resident = [
            layer_bytes.get(index, 0)
            for index in range(self.num_layers)
            if index not in streamed
        ]
        return resident, [layer_bytes.get(index, 0) for index in streamed]

    def resident_weight_bytes(
        self,
        resident_layers: int | None = None,
        residency_policy: str | None = None,
    ) -> int:
        """Managed bytes retained across denoise steps for a layer count."""
        resident, _ = self._layer_bytes_by_residency(resident_layers, residency_policy)
        return sum(resident)

    def peak_managed_device_weight_bytes(
        self,
        resident_layers: int | None = None,
        residency_policy: str | None = None,
    ) -> int:
        """Conservative managed-weight working set during this component's use.

        Resident layers coexist with the copy window. The layers in that window
        change throughout the forward, so the largest streamed layers serve as a
        placement-independent upper bound.
        """
        resident, streamed = self._layer_bytes_by_residency(
            resident_layers, residency_policy
        )
        # The pre-hook starts the next transfers before the post-hook frees
        # the current layer. Leading placement prefetches a whole second batch;
        # strided placement tops up only the next N streamed layers.
        policy = self.residency_policy if residency_policy is None else residency_policy
        window = (
            self.prefetch_size + 1
            if policy == RESIDENCY_POLICY_STRIDED
            else max(1, 2 * self.prefetch_size)
        )
        return sum(resident) + sum(sorted(streamed, reverse=True)[:window])

    @torch.compiler.disable
    def set_residency_layout(
        self, resident_layers: int, residency_policy: str
    ) -> tuple[int, str]:
        """Change the stage-scoped resident set between requests.

        CPU stores and hooks stay intact. The next component use loads the new
        resident set once and keeps it across denoise steps; request teardown
        still releases every layer, so other pipeline phases recover the VRAM.
        Returns the previous ``(resident_layers, residency_policy)``.
        """
        target = min(max(0, int(resident_layers)), self.num_layers)
        if residency_policy not in RESIDENCY_POLICIES:
            raise ValueError(
                f"unknown residency policy {residency_policy!r}; expected one of "
                f"{RESIDENCY_POLICIES}"
            )
        previous = (self.resident_layers, self.residency_policy)
        if (target, residency_policy) == previous:
            return previous
        self.release_all()
        self.resident_layers = target
        self.residency_policy = residency_policy
        self._streamed_order = compute_streamed_layers(
            num_layers=self.num_layers,
            resident_layers=target,
            policy=residency_policy,
        )
        self._resident_set = frozenset(range(self.num_layers)) - set(
            self._streamed_order
        )
        self._residency_active = False
        return previous

    def has_cpu_weight(self, name: str) -> bool:
        """True if ``name`` is stored in this manager's CPU buffers."""
        if not self.enabled:
            return False
        if self._synchronous_mps:
            layer_idx = self._match_layer_idx(name)
            if layer_idx is None:
                return False
            return name in self._mps_cpu_weights.get(layer_idx, {})
        layer_idx = self._match_layer_idx(name)
        if layer_idx is None:
            return False
        meta_layer = self._weight_metadata.get(layer_idx)
        return bool(meta_layer and name in meta_layer)

    def cpu_weight_is_writable(self, name: str) -> bool:
        """True if ``name``'s CPU tensor is a buffer of this manager's own, which
        an update may write in place and then pass to ``update_cpu_weights``.
        A weight kept as a file mapping may be read-only, and the MPS store
        keeps the tensors it is given, so an update replaces those instead."""
        if self._synchronous_mps or not self.has_cpu_weight(name):
            return False
        layer_idx = self._match_layer_idx(name)
        if not self._weight_metadata[layer_idx][name].get("mapped", False):
            return True
        return name in self._owned_mapped_weights.get(layer_idx, ())

    def iter_cpu_weights(self):
        """Yield (name, tensor) pairs from consolidated CPU buffers.

        This reconstructs the original weight tensors (with correct shapes)
        from the flat CPU buffers using stored metadata.  Unlike
        model.named_parameters(), which returns (1,) placeholders
        when offload is enabled, this method returns the real weights and
        can be used for checksum computation.
        """
        if self._synchronous_mps:
            for layer_idx in sorted(self._mps_cpu_weights):
                yield from self._mps_cpu_weights[layer_idx].items()
            return

        for layer_idx in sorted(self._weight_metadata):
            for name, meta in self._weight_metadata[layer_idx].items():
                if meta.get("mapped", False):
                    yield name, self._mapped_cpu_weights[layer_idx][name]
                    continue

                if meta.get("preserve_strides", False):
                    # Some quantized weights rely on a non-contiguous layout.
                    # Yield the strided tensor directly instead of rebuilding it
                    # from the flat buffer, which would silently lose the
                    # original stride information.
                    yield name, self._strided_cpu_weights[layer_idx][name]
                    continue

                dtype = meta["dtype"]
                offset = meta["offset"]
                numel = meta["numel"]
                shape = meta["shape"]
                cpu_buffer = self._consolidated_cpu_weights[layer_idx][dtype]
                yield name, cpu_buffer[offset : offset + numel].reshape(shape)

    def register_forward_hooks(self) -> None:
        if not self.enabled:
            return

        layers = dict(self.model.named_modules())[self.layers_attr_str]

        def make_pre_hook(i):
            def hook(module, input):
                if i == 0:
                    self._activate_residency()
                    self.prepare_for_next_req(non_blocking=False)
                elif (
                    self._last_forwarded_layer is not None
                    and i > self._last_forwarded_layer + 1
                ):
                    self._release_skip_gap(
                        last_ran=self._last_forwarded_layer, next_ran=i
                    )
                if i not in self._gpu_layers:
                    # LTX audio VAE traverses decoder.up in reverse order
                    self.prefetch_layer(i, non_blocking=False)
                if self.copy_stream is not None:
                    compute_stream = torch.get_device_module().current_stream()
                    if self._graph_capture_keepalive is not None:
                        # Copies use the capture stream; join at the consumer in
                        # this segment instead of carrying an event across breaks.
                        compute_stream.wait_stream(self.copy_stream)
                    elif i in self._prefetch_events:
                        compute_stream.wait_event(self._prefetch_events[i])

                if self.residency_policy == RESIDENCY_POLICY_STRIDED:
                    # Top up the stream at every layer rather than in bursts of
                    # prefetch_size. Under `strided` the next streamed layer can
                    # be several layers away, so a burst schedule keyed on index
                    # arithmetic would either skip it or issue it late; asking
                    # for "the next N streamed layers" is the same request every
                    # layer and prefetch_layer is idempotent, so the repeats are
                    # free. This is what buys the wider hiding window: the
                    # transfer is issued as soon as the previous streamed layer
                    # is done with, not one layer before it is needed.
                    for layer_to_prefetch in self._next_streamed(
                        after=i, count=self.prefetch_size
                    ):
                        self.prefetch_layer(layer_to_prefetch, non_blocking=True)
                # trigger batch prefetch (i + prefetch_size ~ i + 2 * prefetch_size) if needed
                elif self.prefetch_size and i % self.prefetch_size == 0:
                    for j in range(i + self.prefetch_size, i + 2 * self.prefetch_size):
                        layer_to_prefetch = j % self.num_layers
                        self.prefetch_layer(layer_to_prefetch, non_blocking=True)
                successor = getattr(self.model, "layerwise_prefetch_successor", None)
                if successor is not None:
                    successor(self, i)

            return hook

        def make_post_hook(i):
            def hook(module, input, output):
                # previous, we wait here, until the copy stream for next layer is finished,
                # now with any prefetch_size, only wait for the copy stream, when the copy stream is for the next layer
                self._last_forwarded_layer = i
                self.release_layer(i)

            return hook

        # register prefetch & release hooks for each layer
        self._forward_hooks.clear()
        for i, layer in enumerate(layers):
            pre_hook_handle = layer.register_forward_pre_hook(make_pre_hook(i))
            post_hook_handle = layer.register_forward_hook(make_post_hook(i))
            self._forward_hooks.extend([pre_hook_handle, post_hook_handle])

    def remove_forward_hooks(self) -> None:
        """Remove all registered forward hooks."""
        for hook_handle in self._forward_hooks:
            hook_handle.remove()
        self._forward_hooks.clear()


@contextmanager
def capture_layerwise_offload(model: torch.nn.Module, stream):
    """Capture pinned weight copies and retain their graph-owned lifetimes."""
    if not isinstance(model, torch.nn.Module):
        yield []
        return
    managers = list(
        dict.fromkeys(
            manager
            for module in model.modules()
            for manager in getattr(module, "layerwise_offload_managers", ()) or ()
            if manager.enabled
        )
    )
    keepalive = []
    if not managers:
        yield keepalive
        return
    for manager in managers:
        stores = (
            manager._consolidated_cpu_weights,
            manager._strided_cpu_weights,
            manager._mapped_cpu_weights,
        )
        sources = [
            tensor
            for store in stores
            for layer in store.values()
            for tensor in layer.values()
        ]
        if manager.device.type != "cuda" or any(
            tensor.numel() and not tensor.is_pinned() for tensor in sources
        ):
            raise ValueError(
                "Layerwise graph capture requires pinned CUDA weight sources"
            )
        keepalive.extend(sources)

    previous = []
    try:
        for manager in managers:
            # Include the first layer's copy in every replay; a prefetch from
            # the eager warmup must not become an uncaptured dependency.
            manager.release_all()
            previous.append((manager, manager.copy_stream))
            manager.copy_stream = stream
            manager._graph_capture_keepalive = keepalive
        # Component residency may rebind non-layer weights after capture.
        # Keep the original storage alive until the graph itself is dropped.
        keepalive.extend(
            tensor.detach()
            for tensor in (*model.parameters(), *model.buffers())
            if tensor.device.type == "cuda" and tensor.numel()
        )
        yield keepalive
    finally:
        for manager, copy_stream in reversed(previous):
            manager.release_all()
            manager._graph_capture_keepalive = None
            manager.copy_stream = copy_stream


LORA_ADAPTER_PARAM_SUFFIXES = (".lora_A", ".lora_B", ".lora_output_offset")


def is_offload_placeholder(tensor: torch.Tensor) -> bool:
    return getattr(tensor, "numel", lambda: 0)() <= 1


def offload_param_name_aliases(name: str) -> tuple[str, ...]:
    """``name`` and its ``*.base_layer.*`` counterpart."""
    names = [name]
    if ".base_layer." in name:
        names.append(name.replace(".base_layer.", "."))
    else:
        head, sep, leaf = name.rpartition(".")
        if sep:
            names.append(f"{head}.base_layer.{leaf}")
    return tuple(dict.fromkeys(names))


def finish_offload_writeback() -> None:
    """No-op; writeback is already synchronous."""
    return


def _align_numel_offset(
    offset: int, dtype: torch.dtype, alignment_bytes: int = 32
) -> int:
    element_size = torch.empty((), dtype=dtype).element_size()
    alignment_numel = max(1, alignment_bytes // element_size)
    remainder = offset % alignment_numel
    return offset if remainder == 0 else offset + alignment_numel - remainder


def estimate_layer_weight_bytes(
    layers: torch.nn.ModuleList | torch.nn.Sequential,
) -> dict[int, int]:
    """Physical per-layer store sizes using the real manager's packing rules."""
    grouped: dict[int, dict[torch.dtype, list[torch.Tensor]]] = {}
    for name, tensor in layers.named_parameters():
        layer_index_text, separator, _ = name.partition(".")
        if not separator or not layer_index_text.isdigit():
            continue
        layer_index = int(layer_index_text)
        local_tensor = tensor.to_local() if isinstance(tensor, DTensor) else tensor
        grouped.setdefault(layer_index, {}).setdefault(local_tensor.dtype, []).append(
            local_tensor
        )

    totals = {layer_index: 0 for layer_index in range(len(layers))}
    for layer_index, dtype_to_tensors in grouped.items():
        for dtype, tensors in dtype_to_tensors.items():
            contiguous_numel = 0
            for tensor in tensors:
                if tensor.is_contiguous():
                    contiguous_numel = _align_numel_offset(contiguous_numel, dtype)
                    contiguous_numel += tensor.numel()
                    continue
                storage_numel = (
                    0
                    if tensor.numel() == 0
                    else 1
                    + sum(
                        (size - 1) * abs(stride)
                        for size, stride in zip(tensor.shape, tensor.stride())
                    )
                )
                totals[layer_index] += storage_numel * tensor.element_size()
            totals[layer_index] += (
                contiguous_numel * torch.empty((), dtype=dtype).element_size()
            )
    return totals


def release_unused_pinned_memory() -> None:
    """Return unreferenced cached HostPin blocks to the CUDA driver.

    ``torch.cuda.empty_cache()`` only covers device allocations. PyTorch's
    host caching allocator currently exposes its corresponding operation via
    this internal binding; keeping the call isolated makes the compatibility
    boundary explicit until a public API is available.
    """
    if not current_platform.is_cuda():
        return
    gc.collect()
    torch._C._host_emptyCache()
