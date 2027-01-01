# SPDX-License-Identifier: Apache-2.0
"""Module hooks and usage tracking for stacks managed by layerwise offload."""

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from time import perf_counter
from typing import (
    Any,
    Callable,
    List,
)

import torch
from torch.distributed.tensor import DTensor

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
    HostPinBudget,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.manager import (
    HOST_PIN_RELEASE_MIN_BYTES,
    LORA_ADAPTER_PARAM_SUFFIXES,
    PARK_SIGNIFICANCE,
    LayerwiseOffloadManager,
    LayerwisePrefetchPoint,
    detach_host_resident_tables,
    offload_param_name_aliases,
    release_unused_pinned_memory,
    restore_host_resident_tables,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


class LayerwiseOffloadableModuleMixin:
    """A mixin that registers forward hooks to enable layerwise offload."""

    # whether the current module is selected by the `dit` group
    layerwise_offload_dit_group_enabled: bool = True
    # Keep file-backed layers shared across ranks instead of pinning private copies.
    layerwise_prefer_mapped: bool = False
    # H3 has a large packed-sequence working set on MPS, so its non-block
    # weights are materialized only for the subphase that consumes them
    mps_stream_non_layer_weights: bool = False

    # The list of names of this module's layer/block ModuleList or Sequential attributes.
    layer_names: List[str] = []

    # Dotted paths to gather-only vocab tables that may stay in host memory
    # under layerwise offload. See _host_resident_tables for what qualifies.
    host_resident_table_names: List[str] = []
    layerwise_offload_managers: list[LayerwiseOffloadManager] = []

    # Whether to park non-layer parameters on the host between uses. Costs a
    # transfer per request and is worth it only when device memory is the
    # binding constraint, so it follows --performance-mode memory.
    park_non_layer_weights_between_uses: bool = False
    # Pin those host copies. Default off: page-locked RAM cannot be reclaimed
    # (H3 12GB decode is tight). Models that restore on the request tail opt in.
    pin_parked_non_layer_weights: bool = False

    def layerwise_prefetch_points(
        self, layer_name: str, server_args: ServerArgs
    ) -> Sequence[LayerwisePrefetchPoint] | None:
        """Optionally defer each block's prefetch to a point inside its forward."""
        return None

    def _managed_layer_parameter_names(self) -> set:
        """Managed parameter names, including ``*.base_layer.weight`` aliases."""
        names: set[str] = set()
        for manager in self.layerwise_offload_managers:
            # Permanent layers have no host storage metadata, but still belong
            # to the manager and must remain on the device between uses.
            for name in manager._permanent_parameter_names:
                names.update(offload_param_name_aliases(name))
            for layer_names in manager._weight_metadata.values():
                for name in layer_names:
                    names.update(offload_param_name_aliases(name))
        return names

    def park_non_layer_weights(self, *, force: bool = False) -> None:
        """Move the parameters no manager streams back to the host.

        A layerwise component holds its non-layer parameters on the device for
        the whole request. That is right while it is the component being used
        and pure cost afterwards. Measured on H3 at 864x480 / 124 frames: the
        DiT keeps 2.09 GB and the text encoder 1.40 GB through a VAE decode
        that touches neither, and the decode is exactly where the budget runs
        out -- with the VAE's blocks held resident it needs 11.86 GiB against a
        12 GiB card, and fails for want of 20 MiB.

        Buffers are left where they are. Layerwise offload keeps them resident
        on purpose, because a shared buffer such as a RoPE cache is referenced
        by many layers.

        ``force=True`` parks even when headroom looks large (e.g. after release_all).
        """
        if not force and not self.park_non_layer_weights_between_uses:
            return
        if current_platform.is_mps():
            # MPS parks its own non-layer weights, scoped to subphases
            return
        managed = self._managed_layer_parameter_names()
        resident = [
            (name, parameter)
            for name, parameter in self.named_parameters()
            if name not in managed
            and not name.endswith(LORA_ADAPTER_PARAM_SUFFIXES)
            and parameter.device.type != "cpu"
        ]
        holds = sum(p.numel() * p.element_size() for _, p in resident)
        if not force and holds <= self._device_headroom_bytes() * PARK_SIGNIFICANCE:
            # There is room. Give back any host copies rather than hold them.
            # Restore any parameters still bound to placeholders first so we
            # do not leave weights as (1,) tensors after clearing the copies.
            self.restore_non_layer_weights()
            self._parked_non_layer_weights.clear()
            return

        parked = self._parked_non_layer_weights
        with torch.inference_mode(False), torch.no_grad():
            for name, parameter in resident:
                if name not in parked:
                    parked[name] = self._host_park_copy(parameter)
                parameter.data = self._park_placeholder(parameter)

    def _should_pin_parked_weights(self) -> bool:
        if (
            not self.pin_parked_non_layer_weights
            or current_platform.is_mps()
            or not (current_platform.is_npu() or torch.cuda.is_available())
        ):
            return False
        return any(
            manager.pin_cpu_memory for manager in self.layerwise_offload_managers
        )

    def _host_park_copy(self, parameter: torch.Tensor) -> torch.Tensor:
        host = parameter.detach().to("cpu", copy=True)
        if not self._should_pin_parked_weights():
            return host
        if host.is_pinned:
            return host
        try:
            return host.pin_memory()
        except RuntimeError as exc:
            logger.warning(
                "Could not pin parked non-layer weights (%s); restore stays synchronous",
                exc,
            )
            return host

    def _device_headroom_bytes(self) -> int:
        """What an allocation could get without the allocator growing its pool.

        `get_available_gpu_memory` reports driver-level free memory, which
        excludes blocks the caching allocator has already reserved and not
        handed out. On a warm process that undercounts the real headroom badly,
        so the allocator's own unused reserve is added back.
        """
        free = int(
            current_platform.get_available_gpu_memory(empty_cache=False) * (1 << 30)
        )
        device_module = torch.get_device_module()
        unused_reserve = (
            device_module.memory_reserved() - device_module.memory_allocated()
        )
        return free + max(0, unused_reserve)

    def _park_placeholder(self, parameter: torch.Tensor) -> torch.Tensor:
        """One shared stand-in per (device, dtype), not one per parked weight."""
        key = (parameter.device, parameter.dtype)
        placeholder = self._park_placeholders.get(key)
        if placeholder is None:
            placeholder = torch.empty(
                (1,), dtype=parameter.dtype, device=parameter.device
            )
            self._park_placeholders[key] = placeholder
        return placeholder

    def restore_non_layer_weights(self) -> None:
        """Bring parked parameters back before this component is used again."""
        parked = self._parked_non_layer_weights
        if not parked:
            return
        device = current_platform.get_local_torch_device()
        parameters = dict(self.named_parameters())
        if all(
            (parameter := parameters.get(name)) is not None
            and parameter.device == device
            and parameter.shape == host_tensor.shape
            for name, host_tensor in parked.items()
        ):
            return
        issued_async = False
        with torch.inference_mode(False), torch.no_grad():
            for name, host_tensor in parked.items():
                parameter = parameters.get(name)
                if parameter is None:
                    continue
                # Pinned host copies DMA directly. Pageable copies still stage
                # through the driver's bounce buffer and stay synchronous.
                if host_tensor.is_pinned:
                    parameter.data = host_tensor.to(device, non_blocking=True)
                    issued_async = True
                else:
                    parameter.data = host_tensor.to(device)
        if issued_async and device.type == "npu":
            torch.get_device_module(device.type).current_stream(device).synchronize()
        elif issued_async and torch.cuda.is_available():
            torch.cuda.current_stream(device).synchronize()

    def _capture_mps_cpu_non_layer_weights(self) -> None:
        managed_names = {
            name
            for manager in self.layerwise_offload_managers
            for weights in manager._mps_cpu_weights.values()
            for name in weights
        }
        self._mps_cpu_non_layer_parameters = {
            name: parameter.detach()
            for name, parameter in self.named_parameters()
            if name not in managed_names
        }
        self._mps_cpu_buffers = {
            name: buffer.detach() for name, buffer in self.named_buffers()
        }
        if not self.mps_stream_non_layer_weights:
            return

        parameters = dict(self.named_parameters())
        for name, tensor in self._mps_cpu_non_layer_parameters.items():
            parameters[name].data = torch.empty(
                (1,),
                dtype=tensor.dtype,
                device=current_platform.get_local_torch_device(),
            )
        buffers = dict(self.named_buffers())
        for name, tensor in self._mps_cpu_buffers.items():
            buffers[name].data = torch.empty(
                (1,),
                dtype=tensor.dtype,
                device=current_platform.get_local_torch_device(),
            )

    @staticmethod
    def _matches_mps_weight_prefix(name: str, prefixes: tuple[str, ...]) -> bool:
        return any(
            name == prefix or name.startswith(f"{prefix}.") for prefix in prefixes
        )

    def materialize_mps_non_layer_weights(self, *prefixes: str) -> None:
        if not current_platform.is_mps() or not self.mps_stream_non_layer_weights:
            return
        selected_prefixes = tuple(prefixes)
        with torch.inference_mode(False), torch.no_grad():
            parameters = dict(self.named_parameters())
            for name, tensor in self._mps_cpu_non_layer_parameters.items():
                if self._matches_mps_weight_prefix(name, selected_prefixes):
                    parameters[name].data = tensor.to(
                        current_platform.get_local_torch_device()
                    )
            buffers = dict(self.named_buffers())
            for name, tensor in self._mps_cpu_buffers.items():
                if self._matches_mps_weight_prefix(name, selected_prefixes):
                    buffers[name].data = tensor.to(
                        current_platform.get_local_torch_device()
                    )

    def release_mps_non_layer_weights(self, *prefixes: str) -> None:
        if not current_platform.is_mps() or not self.mps_stream_non_layer_weights:
            return
        selected_prefixes = tuple(prefixes)
        with torch.inference_mode(False), torch.no_grad():
            parameters = dict(self.named_parameters())
            for name, tensor in self._mps_cpu_non_layer_parameters.items():
                if self._matches_mps_weight_prefix(name, selected_prefixes):
                    parameters[name].data = torch.empty(
                        (1,),
                        dtype=tensor.dtype,
                        device=current_platform.get_local_torch_device(),
                    )
            buffers = dict(self.named_buffers())
            for name, tensor in self._mps_cpu_buffers.items():
                if self._matches_mps_weight_prefix(name, selected_prefixes):
                    buffers[name].data = torch.empty(
                        (1,),
                        dtype=tensor.dtype,
                        device=current_platform.get_local_torch_device(),
                    )
        torch.mps.synchronize()
        torch.mps.empty_cache()

    def restore_mps_cpu_non_layer_weights(self) -> None:
        if not current_platform.is_mps():
            return
        with torch.inference_mode(False), torch.no_grad():
            parameters = dict(self.named_parameters())
            for name, tensor in self._mps_cpu_non_layer_parameters.items():
                parameters[name].data = tensor
            buffers = dict(self.named_buffers())
            for name, tensor in self._mps_cpu_buffers.items():
                buffers[name].data = tensor

    @property
    def _parked_non_layer_weights(self) -> dict:
        store = self.__dict__.get("_parked_non_layer_weight_store")
        if store is None:
            store = {}
            self.__dict__["_parked_non_layer_weight_store"] = store
        return store

    @property
    def _park_placeholders(self) -> dict:
        store = self.__dict__.get("_park_placeholder_store")
        if store is None:
            store = {}
            self.__dict__["_park_placeholder_store"] = store
        return store

    def configure_layerwise_offload(
        self,
        server_args: ServerArgs,
        *,
        pin_budget: HostPinBudget | None = None,
        component_name: str | None = None,
        pin_during_initialization: bool = True,
    ):
        self.park_non_layer_weights_between_uses = (
            server_args.performance_mode == "memory"
        )
        self.layerwise_offload_managers = []
        named_modules = dict(self.named_modules())
        layer_specs = []
        # `--dit-*` is the group default these fall back to, not a scope.
        prefetch_value, resident_value, residency_policy, residency_lifetime = (
            server_args.layerwise_tuning_for(
                component_name,
                dit_group=self.layerwise_offload_dit_group_enabled,
            )
        )
        for layer_name in self.layer_names:
            module_list = named_modules.get(layer_name)
            if not isinstance(module_list, (torch.nn.ModuleList, torch.nn.Sequential)):
                continue
            if len(module_list) == 0:
                continue

            num_layers = len(module_list)
            if current_platform.is_mps() and prefetch_value == 0.0:
                prefetch_size = 0
            elif prefetch_value < 1.0:
                prefetch_size = 1 + int(round(prefetch_value * (num_layers - 1)))
            else:
                prefetch_size = int(prefetch_value)

            if resident_value <= 0:
                resident_layers = 0
            elif resident_value < 1.0:
                resident_layers = max(1, int(round(resident_value * num_layers)))
            else:
                resident_layers = min(num_layers, int(resident_value))

            layer_specs.append((layer_name, num_layers, prefetch_size, resident_layers))

        if not layer_specs:
            logger.debug(
                "No layerwise-offloadable ModuleList found for %s. Candidates: %s",
                self.__class__.__name__,
                self.layer_names,
            )
            return

        component_label = (
            f"{component_name} ({self.__class__.__name__})"
            if component_name is not None
            else self.__class__.__name__
        )
        logger.info(
            "Configuring layerwise offload for %s: %s",
            component_label,
            ", ".join(
                f"{layer_name} ({num_layers} layers)"
                for layer_name, num_layers, _, _ in layer_specs
            ),
        )
        started_at = perf_counter()

        for layer_name, num_layers, prefetch_size, resident_layers in layer_specs:
            # Pinning these weights is what lets the copy stream run ahead of
            # compute, but pinned pages are the ones the kernel cannot reclaim,
            # so they are handed out only while the budget lasts. The budget goes
            # to the manager rather than being spent here, because it is asked
            # per layer: a component too large to pin whole can still pin part of
            # itself. See _plan_layer_hosting.
            pin_component_name = f"{component_name or type(self).__name__}.{layer_name}"

            manager = LayerwiseOffloadManager(
                model=self,
                layers_attr_str=layer_name,
                prefetch_points=(
                    None
                    if envs.SGLANG_DIFFUSION_DISABLE_DEFERRED_PREFETCH
                    else self.layerwise_prefetch_points(layer_name, server_args)
                ),
                num_layers=num_layers,
                enabled=True,
                pin_cpu_memory=server_args.pin_cpu_memory,
                pin_budget=pin_budget,
                pin_component_name=pin_component_name,
                pin_during_initialization=pin_during_initialization,
                prefer_mapped=self.layerwise_prefer_mapped,
                prefetch_size=prefetch_size,
                resident_layers=resident_layers,
                initialize=False,
                residency_policy=residency_policy,
                residency_lifetime=residency_lifetime,
            )
            self.layerwise_offload_managers.append(manager)

        if current_platform.is_mps():
            for manager in self.layerwise_offload_managers:
                manager.initialize()
            self._capture_mps_cpu_non_layer_weights()
        else:
            enabled_managers = [
                manager
                for manager in self.layerwise_offload_managers
                if manager.enabled
            ]
            initialization_order = sorted(
                enabled_managers,
                key=lambda manager: manager._managed_parameter_bytes(),
                reverse=True,
            )
            # release the largest managed groups first when checkpoint loading
            # already placed weights on the accelerator; keep the stored manager
            # order unchanged for prefetch and forward lifecycle semantics
            for manager in initialization_order:
                manager._initialize_layer_weights()

            # Every managed layer group must be replaced before moving the
            # remaining parameters, otherwise an earlier manager transiently
            # moves later groups to the device.
            if enabled_managers and not any(
                manager._has_dtensor_weights for manager in enabled_managers
            ):
                device = enabled_managers[0].device
                host_resident = detach_host_resident_tables(self)
                self.to(device)
                restore_host_resident_tables(host_resident, device)

            for manager in enabled_managers:
                manager._finalize_initialization()

        from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.writeback import (
            bind_layerwise_lora_views,
        )

        # Startup --lora-path wraps layers before offload is configured; bind
        # those wrappers to the new manager CPU stores so unmerge/switch works
        # after blocks are released.
        bind_layerwise_lora_views(self)

        managers = self.layerwise_offload_managers
        prefetch_sizes = ", ".join(
            str(value)
            for value in sorted({manager.prefetch_size for manager in managers})
        )
        policies = ", ".join(sorted({manager.residency_policy for manager in managers}))
        lifetimes = ", ".join(
            sorted({manager.residency_lifetime for manager in managers})
        )
        total_layers = sum(manager.num_layers for manager in managers)
        resident_layers = sum(manager.resident_layers for manager in managers)
        if envs.SGLANG_DIFFUSION_DEBUG_HOST_MEMORY:
            from sglang.multimodal_gen.runtime.managers.memory_managers.budget.breakdown import (
                log_anon_vmas,
            )

            log_anon_vmas(f"layerwise offload ready for {component_name}")
        logger.info(
            "Layerwise offload ready for %s in %.2fs: groups=%d, layers=%d, "
            "prefetch/group=%s, resident=%d/%d (%s), policy=%s",
            component_label,
            perf_counter() - started_at,
            len(managers),
            total_layers,
            prefetch_sizes,
            resident_layers,
            total_layers,
            lifetimes,
            policies,
        )

    def should_prefetch_layerwise_manager(
        self, manager: LayerwiseOffloadManager
    ) -> bool:
        """Whether ``prepare_for_next_req`` should stream this manager's head."""
        return manager.enabled

    def prepare_for_next_req(self):
        if self.layerwise_offload_managers is None:
            return
        for manager in self.layerwise_offload_managers:
            if not self.should_prefetch_layerwise_manager(manager):
                continue
            manager.prepare_for_next_req(non_blocking=True)

    def layerwise_residency_policies(self) -> tuple[str, ...]:
        return tuple(
            manager.residency_policy for manager in self.layerwise_offload_managers
        )

    def set_layerwise_residency_layout(
        self,
        resident_layers: Sequence[int],
        residency_policies: Sequence[str],
    ) -> tuple[tuple[int, ...], tuple[str, ...]]:
        """Apply exact resident counts and policies to every managed group.

        All-or-nothing: a failure restores the groups already changed. Returns
        the previous ``(resident_layers, residency_policies)``.
        """
        if len(resident_layers) != len(self.layerwise_offload_managers):
            raise ValueError("layerwise resident-layer group count changed")
        if len(residency_policies) != len(self.layerwise_offload_managers):
            raise ValueError("layerwise residency-policy group count changed")
        previous = tuple(
            (manager.resident_layers, manager.residency_policy)
            for manager in self.layerwise_offload_managers
        )
        updated: list[LayerwiseOffloadManager] = []
        try:
            for manager, count, policy in zip(
                self.layerwise_offload_managers,
                resident_layers,
                residency_policies,
            ):
                manager.set_residency_layout(count, policy)
                updated.append(manager)
        except Exception:
            for manager, (count, policy) in zip(updated, previous):
                manager.set_residency_layout(count, policy)
            raise
        return (
            tuple(count for count, _ in previous),
            tuple(policy for _, policy in previous),
        )

    def restore_layerwise_residency_layout(
        self,
        resident_layers: Sequence[int],
        residency_policies: Sequence[str],
    ) -> None:
        self.set_layerwise_residency_layout(resident_layers, residency_policies)

    def layerwise_pinned_layers(self) -> tuple[tuple[int, ...], ...]:
        return tuple(
            manager.pinned_layer_indices()
            for manager in self.layerwise_offload_managers
        )

    def _validated_pin_targets(
        self, pinned_layers: Sequence[Sequence[int]]
    ) -> tuple[set[int], ...]:
        managers = self.layerwise_offload_managers
        if len(pinned_layers) != len(managers):
            raise ValueError("layerwise host-placement group count changed")
        return tuple(
            manager._validated_pin_target(target)
            for manager, target in zip(managers, pinned_layers)
        )

    def release_layerwise_pins_outside(
        self, pinned_layers: Sequence[Sequence[int]]
    ) -> None:
        """Release pins outside the target without acquiring new ones."""
        self._switch_layerwise_pins(pinned_layers, release_only=True)

    def _apply_layerwise_pinned_layers(
        self, targets: tuple[set[int], ...], *, release_only: bool = False
    ) -> None:
        # Release across all groups before acquiring pins on the shared budget.
        for manager, target in zip(self.layerwise_offload_managers, targets):
            manager._apply_pin_target(set(manager.pinned_layer_indices()) & target)
        if not release_only:
            for manager, target in zip(self.layerwise_offload_managers, targets):
                manager._apply_pin_target(target)

    def set_layerwise_pinned_layers(
        self, pinned_layers: Sequence[Sequence[int]]
    ) -> tuple[tuple[int, ...], ...]:
        """Switch all groups together and return the previous pins."""
        return self._switch_layerwise_pins(pinned_layers, release_only=False)

    def _switch_layerwise_pins(
        self, pinned_layers: Sequence[Sequence[int]], *, release_only: bool
    ) -> tuple[tuple[int, ...], ...]:
        budgets = {manager.pin_budget for manager in self.layerwise_offload_managers}
        with ExitStack() as stack:
            # Groups may share budgets. Acquire each once in a stable order.
            for budget in sorted(budgets, key=id):
                stack.enter_context(budget.transaction())
            targets = self._validated_pin_targets(pinned_layers)
            previous = self.layerwise_pinned_layers()
            try:
                self._apply_layerwise_pinned_layers(targets, release_only=release_only)
            except Exception:
                self._apply_layerwise_pinned_layers(tuple(map(set, previous)))
                raise
            return previous

    def restore_layerwise_pinned_layers(
        self, pinned_layers: Sequence[Sequence[int]]
    ) -> None:
        self.set_layerwise_pinned_layers(pinned_layers)

    def prefetch_layerwise_attr(
        self, layers_attr: str, layer_idx: int, *, non_blocking: bool = True
    ) -> None:
        """Prefetch one layer of the named manager, if that stack is active."""
        managers = self.layerwise_offload_managers
        if not managers:
            return
        for manager in managers:
            if not manager.enabled or manager.layers_attr_str != layers_attr:
                continue
            if not self.should_prefetch_layerwise_manager(manager):
                return
            manager.prefetch_layer(layer_idx, non_blocking=non_blocking)
            return

    def disable_offload(self) -> None:
        """Disable layerwise offload: load all layers to GPU and remove hooks.

        Also flips `manager.enabled` off so every layerwise path —
        is_layerwise_offloaded_module(), release_all(), prepare_for_next_req()
        — short-circuits until enable_offload() re-arms it. Without this, a
        residency strategy built while the module was offloaded (e.g. the
        temporary offload_during_compile window) keeps calling release_all()
        on use-site switches after the hooks are gone, replacing restored
        weights with (1,) placeholders that nothing swaps back in.
        """
        if self.layerwise_offload_managers is None:
            return
        touched: list[LayerwiseOffloadManager] = []
        try:
            for manager in self.layerwise_offload_managers:
                if not manager.enabled:
                    continue
                manager.remove_forward_hooks()
                touched.append(manager)
                # whoever disables offload edits the weights the host stores hold
                manager.set_use_dtype(None)
                manager.load_all_layers()
                manager.enabled = False
        except Exception:
            for manager in reversed(touched):
                try:
                    manager.rollback_materialization()
                except Exception:
                    logger.exception("Failed to restore layerwise offload")
            raise

    def enable_offload(self) -> None:
        """Re-enable layerwise offload: sync weights to CPU, release layers, and restore hooks."""
        if self.layerwise_offload_managers is None:
            return
        for manager in self.layerwise_offload_managers:
            if manager.enabled:
                # already armed; re-registering would double the forward hooks
                continue
            if manager._configured:
                manager.enabled = True
                manager.sync_all_layers_to_cpu()
                manager.release_all()
                manager.register_forward_hooks()

    def remove_layerwise_offload(self, *, to_cpu: bool = False) -> None:
        """Return the module to ordinary component-managed placement.

        HostPin allowances are returned first. With ``to_cpu`` the parameters
        bind the existing host tensors instead of materializing every layer on
        the device, which could OOM while undoing a lazily configured placement.
        """
        managers = list(self.layerwise_offload_managers or ())
        if not managers:
            return
        for manager in managers:
            manager.set_pinned_layers(())
        if to_cpu:
            parameters = dict(self.named_parameters())
            with torch.inference_mode(False), torch.no_grad():
                for manager in managers:
                    if manager.enabled:
                        manager.sync_all_layers_to_cpu()
                        manager.release_all()
                        manager.remove_forward_hooks()
                        manager.enabled = False
                    for name, host_tensor in manager.iter_cpu_weights():
                        parameter = next(
                            (
                                parameters[alias]
                                for alias in offload_param_name_aliases(name)
                                if alias in parameters
                            ),
                            None,
                        )
                        if parameter is None:
                            raise RuntimeError(
                                f"layerwise parameter {name!r} disappeared"
                            )
                        local_tensor = host_tensor.detach()
                        parameter.data = (
                            manager._wrap_for_target(parameter, local_tensor)
                            if isinstance(parameter, DTensor)
                            else local_tensor
                        )
                for name, host_tensor in self._parked_non_layer_weights.items():
                    parameter = parameters.get(name)
                    if parameter is not None:
                        parameter.data = host_tensor
            if current_platform.is_mps():
                self.restore_mps_cpu_non_layer_weights()
            self.to("cpu")
        else:
            self.restore_non_layer_weights()
            self.disable_offload()
        self.layerwise_offload_managers = []
        self._parked_non_layer_weights.clear()
        self._park_placeholders.clear()
        from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.writeback import (
            unbind_layerwise_lora_views,
        )

        unbind_layerwise_lora_views(self)

    def finalize_resident_layerwise_placement(self) -> None:
        """Discard offload stores once a resident placement has passed validation."""
        managers = list(self.layerwise_offload_managers or ())
        if not managers:
            return
        if any(manager.enabled for manager in managers):
            raise RuntimeError(
                "cannot finalize a resident placement while offload is enabled"
            )
        released_pinned_bytes = sum(
            manager.pinned_host_weight_bytes() for manager in managers
        )
        for manager in managers:
            manager.release_host_stores()
        self.layerwise_offload_managers = []
        self._parked_non_layer_weights.clear()
        self._park_placeholders.clear()
        from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.writeback import (
            unbind_layerwise_lora_views,
        )

        unbind_layerwise_lora_views(self)
        if released_pinned_bytes >= HOST_PIN_RELEASE_MIN_BYTES:
            release_unused_pinned_memory()


def is_layerwise_offloaded_module(module: torch.nn.Module) -> bool:
    return isinstance(module, LayerwiseOffloadableModuleMixin) and any(
        manager.enabled for manager in module.layerwise_offload_managers
    )


def streams_layers_every_forward(module: torch.nn.Module) -> bool:
    """True if at least one layer is copied from host memory on every forward,
    i.e. the module is layerwise offloaded and not every layer is resident."""
    return isinstance(module, LayerwiseOffloadableModuleMixin) and any(
        manager.enabled and manager.resident_layers < manager.num_layers
        for manager in module.layerwise_offload_managers
    )


def is_resident_layerwise_module(module: torch.nn.Module) -> bool:
    """True if the module keeps a resident DiT layer set beyond the streaming
    prefetch window.
    """
    return isinstance(module, LayerwiseOffloadableModuleMixin) and any(
        manager.holds_residents for manager in module.layerwise_offload_managers
    )


class LayerwiseUsageTracker:
    """Temporary per-layer call counters for one calibration request.

    Managers cannot provide this information when layerwise offload has not
    been configured yet or was disabled by a resident placement. Observe the
    declared layer groups directly and remove every hook before returning, so
    ordinary serving requests pay no counter or hook-dispatch cost.

    One module-global hook dispatches by layer identity instead of a hook per
    layer: models take fast paths that require hook-free blocks, and the
    calibration warmup must run, and so compile, the path serving takes.
    """

    def __init__(
        self,
        modules: Mapping[str, object],
        *,
        stage_name_provider: Callable[[], str | None] | None = None,
    ) -> None:
        self._handles: list[Any] = []
        self._recorders: dict[int, Callable[..., None]] = {}
        self._counts: dict[str, dict[str, list[int]]] = {}
        self._counts_by_stage: dict[str, dict[str, dict[str, list[int]]]] = {}
        self._stage_name_provider = stage_name_provider
        for component_name, module in modules.items():
            if not isinstance(module, LayerwiseOffloadableModuleMixin):
                continue
            named_modules = dict(module.named_modules())
            component_counts: dict[str, list[int]] = {}
            for layer_name in module.layer_names:
                layers = named_modules.get(layer_name)
                if not isinstance(layers, (torch.nn.ModuleList, torch.nn.Sequential)):
                    continue
                counts = [0] * len(layers)
                if not counts:
                    continue
                component_counts[layer_name] = counts
                for layer_index, layer in enumerate(layers):

                    def record_use(
                        _module,
                        _inputs,
                        *,
                        target_counts=counts,
                        target_index=layer_index,
                        target_component_name=component_name,
                        target_layer_name=layer_name,
                        target_layer_count=len(layers),
                    ) -> None:
                        target_counts[target_index] += 1
                        if self._stage_name_provider is None:
                            return
                        stage_name = self._stage_name_provider()
                        if stage_name is None:
                            return
                        stage_counts = self._counts_by_stage.setdefault(stage_name, {})
                        component_stage_counts = stage_counts.setdefault(
                            target_component_name, {}
                        )
                        layer_stage_counts = component_stage_counts.setdefault(
                            target_layer_name, [0] * target_layer_count
                        )
                        layer_stage_counts[target_index] += 1

                    self._recorders[id(layer)] = record_use
            if component_counts:
                self._counts[component_name] = component_counts
        if self._recorders:
            recorders = self._recorders

            def dispatch(module, inputs) -> None:
                record_use = recorders.get(id(module))
                if record_use is not None:
                    record_use(module, inputs)

            self._handles.append(
                torch.nn.modules.module.register_module_forward_pre_hook(dispatch)
            )

    def finish(self) -> dict[str, dict[str, tuple[int, ...]]]:
        counts, _ = self.finish_with_stages()
        return counts

    def finish_with_stages(
        self,
    ) -> tuple[
        dict[str, dict[str, tuple[int, ...]]],
        dict[str, dict[str, dict[str, tuple[int, ...]]]],
    ]:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._recorders.clear()
        counts = {
            component_name: {
                layer_name: tuple(counts)
                for layer_name, counts in component_counts.items()
            }
            for component_name, component_counts in self._counts.items()
        }
        counts_by_stage = {
            stage_name: {
                component_name: {
                    layer_name: tuple(counts)
                    for layer_name, counts in component_counts.items()
                }
                for component_name, component_counts in stage_counts.items()
            }
            for stage_name, stage_counts in self._counts_by_stage.items()
        }
        return counts, counts_by_stage
