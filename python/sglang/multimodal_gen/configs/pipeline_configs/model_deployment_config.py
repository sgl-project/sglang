"""
ModelDeploymentConfig provides model-specific config on how to deploy a model optimally

"""

from dataclasses import dataclass
from typing import Literal

OffloadComponentName = Literal["dit", "text_encoder", "image_encoder", "vae"]


@dataclass(frozen=True)
class ModelDeploymentConfig:
    dit_layerwise_offload_modes: tuple[Literal["auto", "memory"], ...] = ()
    # True allows auto mode to fall back to layerwise offload when weights
    # overflow the card without changing memory-mode placement on larger GPUs.
    dit_layerwise_fallback_on_overflow: bool = False
    # False: auto-tuning never selects layerwise offload for auxiliary components
    # (encoders, VAE). Explicit choices still go through model validation.
    auto_auxiliary_layerwise_offload: bool = True
    auto_dit_offload_prefetch_size: float | None = None
    keep_resident_min_available_gb: float | None = None
    # Fallback residency for offline/no-warmup deployments. Eligible server
    # warmup paths start load-safe and replace these coarse thresholds with a
    # measured per-phase placement plan before reporting ready.
    keep_resident_components: tuple[OffloadComponentName, ...] = ("vae",)
    # GiB of one DiT's weights as served, before tensor parallelism. Auto mode
    # reserves it on top of keep_resident_min_available_gb for every DiT a
    # deployment loads beyond the checkpoint's transformer
    # (PipelineConfig.extra_dit_components).
    dit_weight_gb: float | None = None
    fsdp_auto_min_available_memory_gb: float | None = None
    fsdp_auto_requires_cfg: bool = True
    fsdp_auto_requires_default_parallelism: bool = True
    auto_enable_cfg_parallel: bool = True
    # degree 1 keeps CFG parallel disabled and leaves GPUs available for SP
    auto_cfg_parallel_degree_by_num_gpus: tuple[tuple[int, int], ...] = ()
    # torch.compile is model opt-in because it can be slower than eager for
    # diffusion workloads dominated by already-optimized kernels
    speed_mode_enable_torch_compile_by_default: bool = False
    # pipeline classes measured faster with breakable CUDA graphs; auto and speed
    # modes enable BCG for them unless a gate in ServerArgs rules it out
    bcg_default_pipeline_class_names: tuple[str, ...] = ()
    supports_cfg_parallel: bool = True

    def get_auto_cfg_parallel_degree(self, num_gpus: int) -> int:
        for candidate_num_gpus, cfg_degree in self.auto_cfg_parallel_degree_by_num_gpus:
            if candidate_num_gpus == num_gpus:
                return cfg_degree
        return 2
