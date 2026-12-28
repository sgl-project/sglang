# SPDX-License-Identifier: Apache-2.0

import gc

import torch
import torch.distributed as dist

from sglang.multimodal_gen.runtime.distributed import get_replica_group
from sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_cute_dsl import (
    clear_flashinfer_cute_dsl_cache,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    is_layerwise_offloaded_module,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.use_dtype_copies import (
    leave_use_dtype,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.weight_snapshot import (
    restore_weight_snapshot,
)
from sglang.multimodal_gen.runtime.pipelines_core import ComposedPipelineBase
from sglang.multimodal_gen.runtime.post_training.dropped_weights import (
    allocate_dropped,
    drop_parameters,
    unwritten_parameters,
)
from sglang.multimodal_gen.runtime.post_training.weights_updater import (
    get_updatable_modules,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.layers.attention.vision_utils import release_packed_segment_indices

logger = init_logger(__name__)


def _module_to_pinned_cpu(module: torch.nn.Module) -> None:
    # Async D2H into pinned host memory; caller synchronizes once after the batch.
    for t in list(module.parameters()) + list(module.buffers()):
        if t.device.type == "cuda":
            # Mirror stride/layout like srt/layers/offloader.py: torch.empty() would force
            # contiguous and silently drop channels_last_3d VAE weights.
            pin = torch.empty_strided(
                size=t.size(),
                stride=t.stride(),
                dtype=t.dtype,
                layout=t.layout,
                device="cpu",
                pin_memory=True,
            )
            pin.copy_(t.data, non_blocking=True)
            t.data = pin
    for submodule in module.modules():
        offload = getattr(submodule, "offload_derived_weights_to_pinned_cpu", None)
        if callable(offload):
            offload()


def _get_module_device(module: torch.nn.Module) -> str:
    """Return best-effort device string for a module."""
    param = next(module.parameters(), None)
    if param is not None:
        return str(param.device)
    buffer = next(module.buffers(), None)
    if buffer is not None:
        return str(buffer.device)

    for key, val in vars(module).items():
        if key.startswith("_"):
            continue
        if isinstance(val, torch.Tensor):
            return str(val.device)

    return "cpu"


def _move_unregistered_tensors(module: torch.nn.Module, device: str) -> None:
    """Move tensor attributes that are not covered by `module.to(device)`."""

    def move_tensors(obj):
        if torch.is_tensor(obj):
            return obj.to(device)
        if isinstance(obj, dict):
            return {k: move_tensors(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [move_tensors(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(move_tensors(v) for v in obj)
        return obj

    attrs = module.__dict__
    for attr_name, attr_value in list(attrs.items()):
        if attr_name.startswith("_"):
            continue

        moved_value = move_tensors(attr_value)
        if moved_value is not attr_value:
            attrs[attr_name] = moved_value


def _release_device_state(module: torch.nn.Module) -> None:
    # A use's dtype copies hold the originals, which would stay on the GPU.
    leave_use_dtype(module)
    # Graph pools, captured outputs and reusable workspaces stay on the GPU
    # after the weights move.
    for submodule in module.modules():
        for hook in ("release_cuda_graphs", "release_workspaces"):
            release = getattr(submodule, hook, None)
            if callable(release):
                release()


def _is_layerwise_offload_managed(module: torch.nn.Module) -> bool:
    return is_layerwise_offloaded_module(module)


class MemoryOccupationController:
    def __init__(
        self,
        pipeline: ComposedPipelineBase | None,
        rank: int,
        use_fsdp_inference: bool,
    ):
        self.pipeline = pipeline
        self.rank = rank
        self.use_fsdp_inference = use_fsdp_inference
        self._sleeping = False
        self._sleep_restore_map: dict[str, str] = {}

    def is_sleeping(self) -> bool:
        return self._sleeping

    def _memory_occupation_result(
        self, success: bool, message: str
    ) -> dict[str, bool | str]:
        return {
            "success": success,
            "sleeping": self._sleeping,
            "message": message,
        }

    @staticmethod
    def _clear_torch_device_cache() -> None:
        device = torch.get_device_module()
        device.synchronize()
        gc.collect()
        device.empty_cache()

    def _move_modules(self, names: list[str], device: str) -> None:
        """
        Move selected modules to device.

        This function has all-or-nothing semantics:
        - Stop on first failure (device query / move / sanitize).
        - Roll back modules already moved in this call.
        - Raise RuntimeError to caller after rollback.
        """
        modules = get_updatable_modules(self.pipeline)
        moved: list[str] = []
        src_device_map: dict[str, str] = {}

        try:
            for name in names:
                module = modules[name]
                src_device_map[name] = _get_module_device(module)
                if device.startswith("cpu"):
                    if not restore_weight_snapshot(module):
                        _module_to_pinned_cpu(module)
                else:
                    module.to(device, non_blocking=True)
                moved.append(name)
                _move_unregistered_tensors(module, device)
            torch.cuda.synchronize()
        except Exception as e:
            logger.warning(
                f"[_move_modules] move failed, rollback started: target={device} moved={moved} error={e}",
            )
            for name in moved:
                module = modules.get(name)
                src_dev = src_device_map.get(name)
                module.to(src_dev)
                _move_unregistered_tensors(module, src_dev)
            raise RuntimeError(
                f"failed to move modules to {device}; rollback finished: error={e}"
            ) from e

    def unwritten_weights(self) -> list[str]:
        """Dropped parameters no weight update has rewritten yet."""
        if self.pipeline is None:
            return []
        return sorted(
            f"{module_name}.{name}"
            for module_name, module in get_updatable_modules(self.pipeline).items()
            for name in unwritten_parameters(module)
        )

    def require_written_weights(self) -> None:
        """Raise on every rank of the replica while any of them has unwritten weights: a
        rank that refused alone would leave the others waiting for it in the forward."""
        unwritten = self.unwritten_weights()
        replica = get_replica_group()
        by_rank = [None] * replica.world_size
        dist.all_gather_object(
            by_rank, (len(unwritten), unwritten[:3]), group=replica.cpu_group
        )
        for rank, (count, examples) in zip(replica.ranks, by_rank):
            if count:
                raise RuntimeError(
                    f"{count} weights dropped at release were not updated since on rank "
                    f"{rank}, e.g. {examples}. Resume, then send a full weight update."
                )

    def _allocate_dropped_weights(self) -> None:
        for module in get_updatable_modules(self.pipeline).values():
            allocate_dropped(module)

    def _drop_weights(self, names: list[str]) -> None:
        modules = get_updatable_modules(self.pipeline)
        unknown = sorted(set(names) - modules.keys())
        if unknown:
            raise ValueError(f"drop_weights names unknown modules {unknown}")
        offloaded = [n for n in names if _is_layerwise_offload_managed(modules[n])]
        if offloaded:
            raise ValueError(
                f"drop_weights: {offloaded} are layerwise-offloaded, their weights "
                "are in host memory already"
            )
        for name in names:
            drop_parameters(modules[name])

    def _offload_active_modules_to_cpu(self) -> dict[str, str]:
        restore_map: dict[str, str] = {}
        for name, module in get_updatable_modules(self.pipeline).items():
            # also for modules already offloaded between uses
            _release_device_state(module)
            if _is_layerwise_offload_managed(module):
                continue
            device = _get_module_device(module)
            if not device.startswith("cpu"):
                restore_map[name] = device

        self._move_modules(list(restore_map.keys()), "cpu")
        # gather indices that packed vision attention caches per layout
        release_packed_segment_indices()
        # per-device FlashInfer cute-dsl workspaces and planned wrappers
        clear_flashinfer_cute_dsl_cache()
        self._clear_torch_device_cache()
        return restore_map

    def _restore_modules_to_original_devices(
        self, module_device_map: dict[str, str]
    ) -> None:
        grouped: dict[str, list[str]] = {}
        for name, device in module_device_map.items():
            grouped.setdefault(device, []).append(name)

        for device, names in grouped.items():
            self._move_modules(names, device)

    def release_memory_occupation(
        self, drop_weights: list[str] | None = None
    ) -> dict[str, bool | str]:
        """Move every module to host memory; the parameters of those named in
        ``drop_weights`` are freed instead, for an update after resume to rewrite."""
        logger.info(f"[SLEEP] release_memory_occupation rank={self.rank}")
        if self._sleeping:
            return self._memory_occupation_result(
                success=True,
                message="already sleeping",
            )
        if self.use_fsdp_inference:
            raise RuntimeError("sleep/wake does not support FSDP inference")
        if self.pipeline is None:
            return self._memory_occupation_result(
                success=False,
                message="pipeline not initialized",
            )

        try:
            if drop_weights:
                self._drop_weights(drop_weights)
            self._sleep_restore_map = self._offload_active_modules_to_cpu()
        except Exception:
            # Still awake, so no resume will do it.
            self._allocate_dropped_weights()
            raise
        self._sleeping = True
        return self._memory_occupation_result(
            success=True,
            message="released GPU memory (moved active modules to CPU)",
        )

    def resume_memory_occupation(self) -> dict[str, bool | str]:
        logger.info(f"[WAKE] resume_memory_occupation rank={self.rank}")
        if not self._sleeping:
            return self._memory_occupation_result(
                success=True,
                message="already awake",
            )
        if self.pipeline is None:
            return self._memory_occupation_result(
                success=False,
                message="pipeline not initialized",
            )

        self._allocate_dropped_weights()
        if not self._sleep_restore_map:
            self._sleeping = False
            return self._memory_occupation_result(
                success=True,
                message="no restore map; marked awake",
            )

        self._restore_modules_to_original_devices(self._sleep_restore_map)
        self._sleep_restore_map = {}
        self._sleeping = False
        return self._memory_occupation_result(
            success=True,
            message="resumed GPU memory (restored modules to original devices)",
        )
