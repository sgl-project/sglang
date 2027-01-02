from dataclasses import dataclass, replace

import torch

from sglang.multimodal_gen.runtime.loader.weight_readers import (
    ParallelSafetensorsReader,
)


@dataclass(frozen=True)
class WeightLoadPlan:
    """Device plan for checkpoint loading, before runtime residency takes over."""

    # Device used while materializing checkpoint tensors from files.
    checkpoint_load_device: torch.device
    # Device required while running process_weights_after_loading; None means unchanged.
    weight_postprocess_device: torch.device | None = None
    # Stage one module at a time when quantizing CPU-resident weights.
    layerwise_postprocess_device: torch.device | None = None
    # Stage or quantize each linear module in-place as soon as its logical
    # checkpoint parameters finish loading, avoiding full-model float peaks.
    stream_online_quant_device: torch.device | None = None
    # mps layerwise loading retains compatible safetensors tensors as CPU-backed
    # parameters instead of materializing a second unified-memory copy
    mps_layerwise_cpu_staging: bool = False
    # Delay final CPU placement until after device-side weight postprocessing.
    defer_cpu_placement: bool = False
    # keep the complete mapped checkpoint state dict on the load device
    load_full_state_dict_on_device: bool = False
    # No option names a reader, so a load that costs no extra memory may read straight
    # into GPU memory with parallel_safetensors.
    may_read_in_parallel: bool = False
    # The reader to use, None for the one that the environment prefers.
    weight_reader: str | None = None
    # Host memory that the default reader would take on every rank for copies of weights.
    host_copy_bytes: int = 0

    @classmethod
    def for_component(
        cls,
        *,
        checkpoint_load_device: torch.device,
        needs_device_weight_postprocess: bool,
        component_starts_on_cpu: bool,
        load_full_state_dict_on_device: bool = False,
        mps_layerwise_cpu_staging: bool = False,
        layerwise_postprocess_device: torch.device | None = None,
        stream_online_quant_device: torch.device | None = None,
        may_read_in_parallel: bool = False,
    ) -> "WeightLoadPlan":
        has_per_module_postprocess = (
            layerwise_postprocess_device is not None
            or stream_online_quant_device is not None
        )
        # if on-device weight postprocessing is required, load directly to device to speedup loading
        weight_postprocess_device = (
            checkpoint_load_device
            if needs_device_weight_postprocess and not has_per_module_postprocess
            else None
        )
        return cls(
            checkpoint_load_device=checkpoint_load_device,
            weight_postprocess_device=weight_postprocess_device,
            layerwise_postprocess_device=layerwise_postprocess_device,
            stream_online_quant_device=stream_online_quant_device,
            defer_cpu_placement=(
                needs_device_weight_postprocess
                and component_starts_on_cpu
                and not has_per_module_postprocess
            ),
            load_full_state_dict_on_device=load_full_state_dict_on_device,
            mps_layerwise_cpu_staging=mps_layerwise_cpu_staging,
            may_read_in_parallel=may_read_in_parallel,
        )

    def reading_in_parallel(self, host_copy_bytes: int) -> "WeightLoadPlan":
        return replace(
            self,
            load_full_state_dict_on_device=True,
            weight_reader=ParallelSafetensorsReader.name,
            host_copy_bytes=host_copy_bytes,
        )
