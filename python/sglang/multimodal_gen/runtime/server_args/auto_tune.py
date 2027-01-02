"""
ServerArgsAutoTuner tunes the ServerArgs based on the desired performance mode
"""

from __future__ import annotations

import math
import os
import sys
from typing import TYPE_CHECKING, Iterable

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.diffusers_generic import (
    DiffusersGenericPipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.model_deployment_config import (
    ModelDeploymentConfig,
)
from sglang.multimodal_gen.configs.quantization.nunchaku import NunchakuSVDQuantArgs
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.registry import (
    has_realtime_model_adapter,
)
from sglang.multimodal_gen.runtime.layers.quantization import (
    ONLINE_QUANTIZATIONS,
)
from sglang.multimodal_gen.runtime.loader.utils import (
    BYTES_PER_GB,
    _normalize_component_type,
    checkpoint_component_config,
    checkpoint_component_sizes,
    dit_parameter_count,
    text_encoder_index,
)
from sglang.multimodal_gen.runtime.loader.weights.overlay import resolve_model_overlay
from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
    physical_host_memory_available_bytes,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.components import (
    LAYERWISE_OFFLOAD_ALL_COMPONENTS,
    LAYERWISE_OFFLOAD_DIT_GROUP,
    LAYERWISE_OFFLOAD_IMAGE_ENCODER_GROUP,
    LAYERWISE_OFFLOAD_TEXT_ENCODER_GROUP,
    LAYERWISE_OFFLOAD_VAE_GROUP,
    is_dit_component_name,
    layerwise_component_matches_any_selection,
    layerwise_component_matches_selection,
    normalize_layerwise_offload_components,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    RESIDENT,
    SNAPSHOT_OFFLOAD,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.precision import (
    resolve_component_precision,
    resolve_precision,
)

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.server_args.server_args import ServerArgs

logger = init_logger(__name__)


# Picked, not measured; what stays free holds activations and the other components.
AUTO_DIT_MAX_DEVICE_FRACTION = 0.8
# Keep small VAEs resident in auto when sized weights stay within this VRAM share.
AUTO_RESIDENT_VAE_MAX_DEVICE_FRACTION = 0.15
# auto keeps every component resident once the least-free GPU holds all weights this many times
AUTO_ALL_RESIDENT_WEIGHT_MULTIPLE = 2
# Unified-memory shared pool (GB10, Jetson) keeps every component resident when
# available memory covers weights with 25% proportional slack and >= 12 GiB headroom.
SHARED_POOL_ALL_RESIDENT_WEIGHT_MULTIPLE = 1.25
SHARED_POOL_ALL_RESIDENT_MIN_HEADROOM_GB = 12.0
# Minimum runtime activation headroom required before speed mode keeps every component resident.
SPEED_IMAGE_MIN_ACTIVATION_HEADROOM_GB = 6.0
SPEED_IMAGE_ACTIVATION_HEADROOM_FRACTION = 0.18
SPEED_VIDEO_SHARDED_ACTIVATION_GB = 9.0
SPEED_VIDEO_FIXED_OVERHEAD_GB = 2.5
SPEED_VIDEO_MIN_HEADROOM_FRACTION = 0.10
# Measured 720p dual-expert video runtime working set above resident weights
# (~11.3 GiB denoise activations + ~9.0 GiB caching allocator + ~3.7 GiB CUDA/NCCL).
DUAL_EXPERT_SPEED_RUNTIME_HEADROOM_GB = 24.0
DUAL_EXPERT_SPEED_SHARDED_HEADROOM_GB = 20.0
DUAL_EXPERT_SPEED_FIXED_OVERHEAD_GB = 4.0

_UNSET = object()


def _device_capacity_gb(device_id: int) -> float | None:
    """What the allocator can ever hold on this GPU (NVML's total also counts the
    driver's reserve); None off CUDA and ROCm."""
    if not current_platform.is_cuda_alike():
        return None
    import torch

    total_gb = torch.cuda.get_device_properties(device_id).total_memory / BYTES_PER_GB
    cap_gib = envs.SGLANG_DIFFUSION_TEST_CAP_DEVICE_MEMORY_GIB
    if cap_gib is not None:
        return min(total_gb, cap_gib)
    return total_gb


def _estimate_component_resident_bytes(
    size: tuple[int, int],
    dtype,
    *,
    native_fp8: bool,
) -> int:
    """Estimate resident GPU weight bytes for one component.

    Plain float components are loaded in dtype; on FP8-capable GPUs,
    native 1-byte FP8 weights stay 1 byte while float weights/scales use
    dtype.itemsize.
    """
    num_params, stored_bytes = size
    if dtype is None:
        return stored_bytes
    fp8_params = getattr(size, "fp8_params", 0)
    if fp8_params and native_fp8:
        return fp8_params + (num_params - fp8_params) * dtype.itemsize
    return num_params * dtype.itemsize


def _uses_svdquant(nunchaku_config) -> bool:
    # still the unresolved CLI args here; _adjust_quant_config resolves them later
    if nunchaku_config is None:
        return False
    if isinstance(nunchaku_config, NunchakuSVDQuantArgs):
        return (
            nunchaku_config.enable_svdquant
            or nunchaku_config.transformer_weights_path is not None
        )
    return True


def _common_auto_residency_args_skip_reason(server_args: ServerArgs) -> str | None:
    if envs.SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY:
        return "disabled via SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY"
    if server_args.performance_mode != "auto":
        return f"performance_mode={server_args.performance_mode}"
    if (
        server_args.pipeline_class_name == "LTX2TwoStagePipeline"
        and server_args.ltx2_two_stage_device_mode is None
    ):
        return "legacy LTX-2 two-stage placement"
    if server_args.ltx2_two_stage_device_mode == "original":
        return "LTX-2 original two-stage placement"
    if (
        server_args.warmup_mode != "server"
        or server_args.disagg_role != RoleType.MONOLITHIC
    ):
        return "no synthetic server warmup to calibrate from"
    task_type = server_args.pipeline_config.task_type
    if not (task_type.is_visual_gen() or task_type.is_mesh_gen()):
        return "no synthetic server warmup to calibrate from"
    if not server_args.pipeline_config.supports_auto_residency:
        return "pipeline does not support post-warmup residency changes"
    if has_realtime_model_adapter(server_args):
        return "realtime serving has no representative synthetic warmup"
    if server_args.backend == "diffusers":
        return "diffusers backend"
    if server_args.enable_breakable_cuda_graph:
        return "breakable CUDA graph captures during warmup"
    if server_args.enable_torch_compile:
        # Compile warmup temporarily evicts resident auxiliaries and may
        # layerwise-offload the DiT, so its peak is not a serving peak.
        return "torch.compile warmup uses a stripped memory layout"
    if envs.SGLANG_CACHE_DIT_ENABLED:
        return "cache-dit enabled"
    if server_args.batching_max_size > 1:
        return "dynamic batching enabled"
    if not current_platform.is_cuda():
        return "requires CUDA"
    return None


def auto_residency_args_skip_reason(server_args: ServerArgs) -> str | None:
    """Return why args cannot use warmup-calibrated residency."""
    return _common_auto_residency_args_skip_reason(server_args)


def runtime_residency_args_skip_reason(server_args: ServerArgs) -> str | None:
    """Return why args cannot adjust residency between serving requests."""
    reason = _common_auto_residency_args_skip_reason(server_args)
    if reason is not None:
        return reason
    replica_gpus = max(1, server_args.num_gpus // max(1, server_args.dp_size or 1))
    if replica_gpus > 1:
        return "requires a single-GPU replica"
    return None


def fixed_loading_residency_components(
    server_args: ServerArgs, component_names: Iterable[str]
) -> set[str]:
    """Components whose loading path pins their residency, so auto placement skips them.

    Quantized or direct-GPU-loaded DiTs, and LTX-2 two-stage ``original`` mode
    (which swaps the stage LoRA on an offloaded DiT), stay as loaded; unrelated
    encoders and VAEs are still calibrated.
    """
    fixed = set(server_args.component_quantizations)
    nunchaku = server_args.nunchaku_config
    fixed_dit_loading = (
        server_args.quantization is not None
        or server_args.direct_gpu_weight_loading
        or server_args.ltx2_two_stage_device_mode == "original"
        or (
            nunchaku is not None
            and (
                not isinstance(nunchaku, NunchakuSVDQuantArgs)
                or nunchaku.enable_svdquant
            )
        )
    )
    if fixed_dit_loading:
        fixed.update(name for name in component_names if is_dit_component_name(name))
    return fixed


PERFORMANCE_MODES = ("manual", "auto", "speed", "memory")

DEFAULT_LAYERWISE_COMPONENT_ARG_NAMES = (
    (LAYERWISE_OFFLOAD_TEXT_ENCODER_GROUP, "text_encoder_cpu_offload"),
    (LAYERWISE_OFFLOAD_IMAGE_ENCODER_GROUP, "image_encoder_cpu_offload"),
    (LAYERWISE_OFFLOAD_VAE_GROUP, "vae_cpu_offload"),
)

# task-type defaults for keep_resident_min_available_gb when a model does not pin
# one: image vae is tiny so any datacenter gpu keeps it resident, video vae is
# larger so it only stays resident on very-high-memory gpus
IMAGE_GEN_KEEP_RESIDENT_MIN_AVAILABLE_GB = 45.0
DEFAULT_KEEP_RESIDENT_MIN_AVAILABLE_GB = 120.0
ALL_OFFLOAD_COMPONENTS = (
    LAYERWISE_OFFLOAD_DIT_GROUP,
    LAYERWISE_OFFLOAD_TEXT_ENCODER_GROUP,
    LAYERWISE_OFFLOAD_IMAGE_ENCODER_GROUP,
    LAYERWISE_OFFLOAD_VAE_GROUP,
)


# torch's CPU allocator (mimalloc since 2.13) keeps freed pages in its arenas
# and backs them with transparent huge pages, so the fused-weight copies the
# loader frees once a component is promoted stayed resident: 18.2 GiB of
# anonymous memory on a GB10 after the DiT went resident, 5.0 GiB with these.
# Read at process start, so they are set for the workers to inherit; a torch
# without mimalloc ignores them.
SHARED_POOL_CPU_ALLOCATOR_DEFAULTS = {
    "MIMALLOC_PURGE_DELAY": "0",
    "MIMALLOC_ALLOW_LARGE_OS_PAGES": "0",
}


def apply_shared_pool_cpu_allocator_defaults(environ) -> list[str]:
    """Set the CPU allocator defaults not already chosen; return the names set."""
    applied = []
    for name, value in SHARED_POOL_CPU_ALLOCATOR_DEFAULTS.items():
        if name not in environ:
            environ[name] = value
            applied.append(name)
    return applied


def proposed_encoder_folding(
    server_args: ServerArgs,
    *,
    tp_size: int,
    dp_size: int,
    sp_degree: int,
) -> tuple[str | None, int]:
    """Propose an encoder parallel-folding group and its rank count from parallelism."""
    # one replica = all its GPUs
    replica_size = (server_args.num_gpus or tp_size) // dp_size
    if server_args.pipeline_config.task_type == ModelTaskType.S2V:
        return None, tp_size

    fold_world = dp_size == 1 and not server_args.disagg_mode and replica_size > tp_size
    # An explicit fold policy is honored for any multi-rank replica —
    # pure-TP (replica == tp) and dp>1 shapes included. Encoder layout is
    # independent of the DiT's parallelism; the replica group is simply
    # "the ranks that share this batch". `auto` keeps its conservative
    # proposals below and never folds a pure-TP replica.
    fold_replica = (
        server_args.encoder_parallel == "fold"
        and not server_args.disagg_mode
        and replica_size > 1
    )
    if fold_replica:
        return "replica", replica_size
    if fold_world:
        return "world", replica_size
    if tp_size == 1 and sp_degree > 1:
        # Preserve prior behavior for dp>1 / disaggregated SP runs.
        return "sp", sp_degree
    return None, tp_size


class ServerArgsAutoTuner:
    """Auto-tunes the server-arg for the given performance-mode, based on practical deployment experience with different model architectures"""

    def __init__(self, server_args: ServerArgs):
        self.server_args = server_args
        self._explicit_dit_residency = self._has_explicit_dit_residency()
        self._dit_fit_checked = False
        # memory-rich tier decision, resolved on first use
        self._all_resident: bool | None = None
        # speed whose weights do not all fit places components like auto
        self._speed_plans_like_auto = False
        self._checkpoint_sizes: object = _UNSET
        self._checkpoint_configs: dict[str, dict | None] = {}

    def _deployment_config(self) -> ModelDeploymentConfig:
        return self.server_args.pipeline_config.get_model_deployment_config()

    def _checkpoint_subfolder(self) -> str | None:
        """The partition the pipeline will load. Its config states that rule, so
        the launcher answers without the pipeline, whose import brings every
        loader."""
        args = self.server_args
        config = args.pipeline_config
        states_own_rule = (
            type(config).checkpoint_subfolder is not PipelineConfig.checkpoint_subfolder
        )
        from sglang.multimodal_gen.registry import (
            get_imported_pipeline_class,
            get_non_diffusers_pipeline_name,
            get_pipeline_class,
        )

        known_name = get_non_diffusers_pipeline_name(args.model_path)
        name = args.pipeline_class_name or known_name
        if name is None or isinstance(config, DiffusersGenericPipelineConfig):
            return config.checkpoint_subfolder(args)
        # the config of an external pipeline may not state the rule
        pipeline_cls = get_imported_pipeline_class(name)
        if pipeline_cls is None:
            if not states_own_rule or name == known_name:
                return config.checkpoint_subfolder(args)
            # --pipeline-class-name may name another pipeline than the one whose
            # rule this config states: ask the named one
            pipeline_cls = get_pipeline_class(name)
        if pipeline_cls is None:
            return args.model_subfolder
        try:
            return pipeline_cls.resolve_model_subfolder(args, args.model_path)
        except ValueError:
            # an unsupported --model-variant fails when the pipeline loads
            return args.model_subfolder

    def _select_vae_weight_files(self, component: str, paths: list[str]) -> list[str]:
        config = self.server_args.pipeline_config
        return config.select_vae_weight_files(
            safetensors_list=paths,
            component_model_path=component,
            component_name=_normalize_component_type(component),
            # only read to pick between precision copies of one file
            vae_precision=config.vae_precision,
        )

    def _resolve_keep_resident_min_available_gb(
        self, deployment_config: ModelDeploymentConfig
    ) -> float:
        # explicit per-model > task-type default > global default
        explicit = deployment_config.keep_resident_min_available_gb
        if explicit is not None:
            return explicit
        if self.server_args.pipeline_config.task_type.is_image_gen():
            return IMAGE_GEN_KEEP_RESIDENT_MIN_AVAILABLE_GB
        return DEFAULT_KEEP_RESIDENT_MIN_AVAILABLE_GB

    def adjust_based_on_performance_mode(self) -> None:
        """Adjust the server args based on the performance mode"""
        args = self.server_args
        args.performance_mode = self._normalize_performance_mode()

        if current_platform.is_cpu():
            return

        if args.performance_mode == "speed":
            logger.info("Applying performance_mode=speed")
            if (
                self._deployment_config().speed_mode_enable_torch_compile_by_default
                and not args.enable_torch_compile
                and not args.is_arg_explicitly_set("enable_torch_compile")
            ):
                # only models with a validated compile win opt in by default
                args.enable_torch_compile = True
                logger.info(
                    "performance_mode=speed enables torch.compile "
                    "(pass --enable-torch-compile false to opt out)"
                )
            elif not args.enable_torch_compile and not args.is_arg_explicitly_set(
                "enable_torch_compile"
            ):
                logger.info(
                    "performance_mode=speed keeps torch.compile disabled for "
                    "this model (pass --enable-torch-compile true to opt in)"
                )
            if args.num_gpus >= 2 and self._can_apply_fsdp_policy(
                require_memory_headroom=False
            ):
                self._set_gpu_resident_defaults(use_fsdp=True)
                self._enable_cfg_parallel_if_supported()
            elif self._fits_all_components_resident() is False:
                # the weights cannot all load: place like auto rather than fail
                self._speed_plans_like_auto = True
                self._all_resident = False
            else:
                self._set_gpu_resident_defaults(use_fsdp=False)
                self._apply_tight_vram_dual_expert_speed_placement()
            return

        if args.performance_mode == "memory":
            logger.info("Applying performance_mode=memory")
            if args.use_fsdp_inference:
                self._set_gpu_resident_defaults(use_fsdp=True)
                if (
                    args.layerwise_offload_components is None
                    and self._can_apply_default_layerwise_offload_policy()
                ):
                    args.layerwise_offload_components = (
                        self._default_layerwise_components_for_unset_placement() or None
                    )
                return
            args.use_fsdp_inference = False
            if self._can_apply_default_layerwise_offload_policy():
                # apply default layerwise offload to save VRAM during denoising stage
                self._set_layerwise_offload_defaults()
            else:
                self._set_component_offload_defaults()
            return

    def maybe_adjust_auto_component_residency_after_offload(self) -> None:
        args = self.server_args
        if self._placement_mode() != "auto" or current_platform.is_cpu():
            return

        # Explicit placement is component-scoped; unmatched components still
        # receive automatic defaults.

        explicit_layerwise_components = (
            normalize_layerwise_offload_components(args.layerwise_offload_components)
            if args.is_arg_explicitly_set("layerwise_offload_components")
            else None
        )
        explicit_dit_layerwise = bool(
            args.is_arg_explicitly_set("dit_layerwise_offload")
            and args.dit_layerwise_offload
        ) or bool(
            explicit_layerwise_components
            and (
                LAYERWISE_OFFLOAD_DIT_GROUP in explicit_layerwise_components
                or LAYERWISE_OFFLOAD_ALL_COMPONENTS in explicit_layerwise_components
            )
        )

        min_available_gb = self._get_min_available_device_memory_gb()
        deployment_config = self._deployment_config()
        disable_threshold_gb = self._resolve_keep_resident_min_available_gb(
            deployment_config
        )
        all_resident = self._keeps_all_components_resident()
        if all_resident or (
            min_available_gb is not None and min_available_gb >= disable_threshold_gb
        ):
            changed = []
            components = set(
                ALL_OFFLOAD_COMPONENTS
                if all_resident
                else deployment_config.keep_resident_components
            )
            components.update(
                component
                for component in args.pipeline_config.resident_component_gb(args)
                if self._resident_component_fits(component)
            )
            if args.pipeline_config.task_type.is_image_gen():
                components.add(LAYERWISE_OFFLOAD_DIT_GROUP)
            if (
                args.layerwise_offload_components is not None
                and not args.is_arg_explicitly_set("layerwise_offload_components")
            ):
                layerwise_components = [
                    component_name
                    for component_name in args.layerwise_offload_components
                    if component_name not in components
                ]
                if layerwise_components != args.layerwise_offload_components:
                    args.layerwise_offload_components = layerwise_components or None
                    changed.append(
                        f"layerwise_offload_components={args.layerwise_offload_components}"
                    )
            if (
                args.dit_cpu_offload
                and "dit" in components
                and args.explicit_residency_mode("transformer") is None
                and not args.is_arg_explicitly_set("dit_cpu_offload")
                and not args.is_arg_explicitly_set("dit_layerwise_offload")
                and not explicit_dit_layerwise
            ):
                args.dit_cpu_offload = False
                changed.append("dit_cpu_offload=False")
            if (
                args.text_encoder_cpu_offload
                and LAYERWISE_OFFLOAD_TEXT_ENCODER_GROUP in components
                and args.explicit_residency_mode("text_encoder") is None
            ):
                args.text_encoder_cpu_offload = False
                changed.append("text_encoder_cpu_offload=False")
            if (
                args.image_encoder_cpu_offload
                and LAYERWISE_OFFLOAD_IMAGE_ENCODER_GROUP in components
                and args.explicit_residency_mode("image_encoder") is None
            ):
                args.image_encoder_cpu_offload = False
                changed.append("image_encoder_cpu_offload=False")
            if (
                args.vae_cpu_offload
                and LAYERWISE_OFFLOAD_VAE_GROUP in components
                and args.explicit_residency_mode("vae") is None
            ):
                args.vae_cpu_offload = False
                changed.append("vae_cpu_offload=False")
            if changed:
                logger.info(
                    "Disabling component offload for %s because minimum available memory on selected GPUs is %.2f GiB: %s",
                    args.pipeline_config.__class__.__name__,
                    min_available_gb,
                    ", ".join(changed),
                )

        self._maybe_keep_ltx23_resident_aux_components_resident()

    def _maybe_keep_ltx23_resident_aux_components_resident(self) -> None:
        args = self.server_args
        if not args._uses_ltx23_high_memory_resident_two_stage_mode():
            return

        changed: list[str] = []
        if (
            args.layerwise_offload_components is not None
            and not args.is_arg_explicitly_set("layerwise_offload_components")
        ):
            args.layerwise_offload_components = None
            changed.append("layerwise_offload_components=None")

        # high-memory resident mode keeps both DiTs on GPU; unset auxiliary
        # placement should stay resident instead of using default layerwise
        if (
            args.text_encoder_cpu_offload
            and args.explicit_residency_mode("text_encoder") is None
        ):
            args.text_encoder_cpu_offload = False
            changed.append("text_encoder_cpu_offload=False")
        if (
            args.image_encoder_cpu_offload
            and args.explicit_residency_mode("image_encoder") is None
        ):
            args.image_encoder_cpu_offload = False
            changed.append("image_encoder_cpu_offload=False")
        if args.vae_cpu_offload and args.explicit_residency_mode("vae") is None:
            args.vae_cpu_offload = False
            changed.append("vae_cpu_offload=False")

        if changed:
            logger.info(
                "Keeping LTX2 high-memory two-stage auxiliary components resident: %s",
                ", ".join(changed),
            )

    def maybe_adjust_auto_fsdp_with_offload_enabled(self) -> None:
        args = self.server_args
        if (
            self._placement_mode() == "auto"
            and args.num_gpus >= 2
            and not self._explicit_dit_residency
            and self._auto_uses_dit_offload()
            and self._can_apply_fsdp_policy(require_memory_headroom=True)
        ):
            logger.info(
                "Automatically selecting FSDP defaults for multi-GPU %s to replace DiT offload",
                args.pipeline_config.__class__.__name__,
            )
            args.use_fsdp_inference = True
            if args.dit_cpu_offload:
                args.dit_cpu_offload = False
            if args.dit_layerwise_offload:
                args.dit_layerwise_offload = False
            self._enable_cfg_parallel_if_supported()

    def maybe_adjust_auto_default_layerwise_offload(self) -> None:
        """Enable verified layerwise defaults for unset component placement."""
        args = self.server_args
        if self._placement_mode() != "auto":
            return
        if not self.could_override_server_args():
            return
        if (
            args.layerwise_offload_components is not None
            or args.dit_layerwise_offload is True
        ):
            return
        if not current_platform.is_cuda():
            return

        layerwise_components = self._default_layerwise_components_for_unset_placement()
        if not layerwise_components:
            return

        min_available_gb = self._get_min_available_device_memory_gb()
        logger.info(
            "Auto memory policy for %s: %s of free device memory selects "
            "layerwise offload for %s. Explicit placement flags always win, "
            "and the per-component lines below say where each one's weights "
            "landed -- see the model's cookbook page for what to expect from "
            "your memory budget.",
            args.pipeline_config.__class__.__name__,
            (
                f"{min_available_gb:.1f} GiB"
                if min_available_gb is not None
                else "an unknown amount"
            ),
            ", ".join(layerwise_components),
        )
        args.layerwise_offload_components = layerwise_components
        self._warn_if_resident_dit_contradicts_its_own_threshold(layerwise_components)

    def _warn_if_resident_dit_contradicts_its_own_threshold(
        self, layerwise_components: list[str]
    ) -> None:
        """Name the missing declaration when the DiT stays resident on a small card.

        A model that sets `keep_resident_min_available_gb` is saying to keep
        components resident only above that much device memory. If the auto
        policy nonetheless leaves the DiT resident on a card far below it, the
        two statements disagree, and the cause is almost always that the model
        never declared `dit_layerwise_offload_modes` -- its default is an empty
        tuple, so the DiT is never selected in any mode. That surfaces as a
        failure during load, and it is worth naming the missing knob rather than
        leaving the allocator to report it.

        A warning rather than an error: a small model's DiT can legitimately fit
        below the threshold, which is about plenty and not about fit.
        """
        args = self.server_args
        deployment_config = self._deployment_config()
        threshold_gb = deployment_config.keep_resident_min_available_gb
        if threshold_gb is None:
            return
        if LAYERWISE_OFFLOAD_DIT_GROUP in (
            normalize_layerwise_offload_components(layerwise_components) or ()
        ):
            return
        if self._placement_mode() in deployment_config.dit_layerwise_offload_modes:
            return
        if self._dit_fit_checked:
            return
        available_gb = self._get_min_available_device_memory_gb()
        if available_gb is None or available_gb >= threshold_gb:
            return
        logger.warning(
            "%s keeps its DiT resident with %.1f GiB of device memory available, "
            "below the %.1f GiB this model declares as its threshold for keeping "
            "components resident. The DiT is not in the automatic layerwise "
            "selection because the model does not list %r in "
            "dit_layerwise_offload_modes. If the DiT does not fit, pass "
            "--layerwise-offload-components dit,... explicitly, or add the mode "
            "to the model's deployment config.",
            args.pipeline_config.__class__.__name__,
            available_gb,
            threshold_gb,
            args.performance_mode,
        )

    def maybe_replace_cpu_offloaded_components_with_layerwise(self) -> None:
        args = self.server_args
        if (
            not self.could_override_server_args()
            or current_platform.is_cpu()
            or not current_platform.is_cuda()
            or envs.SGLANG_CACHE_DIT_ENABLED
            or args.use_fsdp_inference
            or args.layerwise_offload_components is not None
            or args.dit_layerwise_offload is True
            or not self._deployment_config().auto_auxiliary_layerwise_offload
        ):
            return

        layerwise_components: list[str] = []
        if args.dit_layerwise_offload:
            layerwise_components.append(LAYERWISE_OFFLOAD_DIT_GROUP)

        changed: list[str] = []
        if (
            args.text_encoder_cpu_offload
            and args.explicit_residency_mode("text_encoder") is None
        ):
            layerwise_components.append(LAYERWISE_OFFLOAD_TEXT_ENCODER_GROUP)
            changed.append(LAYERWISE_OFFLOAD_TEXT_ENCODER_GROUP)
        if (
            args.image_encoder_cpu_offload
            and args.explicit_residency_mode("image_encoder") is None
        ):
            layerwise_components.append(LAYERWISE_OFFLOAD_IMAGE_ENCODER_GROUP)
            changed.append(LAYERWISE_OFFLOAD_IMAGE_ENCODER_GROUP)
        if args.vae_cpu_offload and args.explicit_residency_mode("vae") is None:
            layerwise_components.append(LAYERWISE_OFFLOAD_VAE_GROUP)
            changed.append(LAYERWISE_OFFLOAD_VAE_GROUP)

        if not changed:
            return

        args.layerwise_offload_components = layerwise_components
        logger.info(
            "Automatically replacing CPU offload with layerwise offload for components: %s",
            ", ".join(changed),
        )

    def maybe_plan_extra_dit_residency(self) -> None:
        """Place the DiTs a deployment loads next to the checkpoint's transformer.

        The model's keep_resident_min_available_gb is the free memory that keeps
        one DiT resident with the rest of the pipeline; every extra DiT adds its
        dit_weight_gb. Both resident when that much is free; otherwise every DiT
        is moved onto the GPU whole for its request and the one that ran last
        stays there until a request needs another, so only a switch moves
        weights. Below the one-DiT threshold, or when the policy streams the DiT
        layer by layer, neither fits and startup fails.
        """
        args = self.server_args
        if self._placement_mode() != "auto" or current_platform.is_cpu():
            return
        extra_dits = tuple(args.pipeline_config.extra_dit_components(args))
        if not extra_dits:
            return
        dits = ("transformer", *extra_dits)
        model = args.pipeline_config.__class__.__name__
        explicit = {
            name: mode
            for name in dits
            if (mode := args.explicit_residency_mode(name)) is not None
        }
        if explicit:
            logger.info(
                "Auto memory policy for %s: explicit placement decides where "
                "%s go (%s).",
                model,
                ", ".join(dits),
                ", ".join(f"{name}={mode}" for name, mode in explicit.items()),
            )
            return
        if args.use_fsdp_inference:
            logger.info(
                "Auto memory policy for %s: FSDP shards %s across the GPUs.",
                model,
                ", ".join(dits),
            )
            return
        available_gb = self._get_min_available_device_memory_gb()
        if available_gb is None:
            return
        deployment_config = self._deployment_config()
        one_dit_gb = self._resolve_keep_resident_min_available_gb(deployment_config)
        if deployment_config.dit_weight_gb is None:
            raise ValueError(
                f"{model} loads {', '.join(extra_dits)} next to its transformer "
                "but declares no dit_weight_gb, so the automatic memory policy "
                "cannot place them; pass --component-residency for each of "
                f"{', '.join(dits)}"
            )
        # tensor parallelism shards the DiT's linear layers across the ranks
        all_dits_gb = one_dit_gb + len(extra_dits) * (
            deployment_config.dit_weight_gb / self._effective_weight_tp_size()
        )
        layerwise = (
            normalize_layerwise_offload_components(args.layerwise_offload_components)
            or ()
        )
        dit_streams = bool(args.dit_layerwise_offload) or bool(
            {LAYERWISE_OFFLOAD_DIT_GROUP, LAYERWISE_OFFLOAD_ALL_COMPONENTS}
            & set(layerwise)
        )
        variant = (
            f" (--model-variant {args.model_variant})" if args.model_variant else ""
        )
        if dit_streams or available_gb < one_dit_gb:
            if (
                deployment_config.dit_layerwise_fallback_on_overflow
                and current_platform.is_cuda()
            ):
                if not dit_streams:
                    existing = list(args.layerwise_offload_components or ())
                    if LAYERWISE_OFFLOAD_DIT_GROUP not in existing:
                        existing.insert(0, LAYERWISE_OFFLOAD_DIT_GROUP)
                    args.layerwise_offload_components = existing
                    args.dit_cpu_offload = True
                    self._set_default_dit_offload_prefetch_size()
                    logger.info(
                        "Auto memory policy for %s: %.1f GiB free on the least-free "
                        "selected GPU is below the %.1f GiB needed to hold one DiT "
                        "whole, so %s stream layer by layer.",
                        model,
                        available_gb,
                        one_dit_gb,
                        ", ".join(dits),
                    )
                return
            reason = (
                f"{available_gb:.1f} GiB is free on the least-free selected GPU, "
                f"and the model needs {one_dit_gb:.1f} GiB to keep one DiT "
                f"resident with the rest of its pipeline ({all_dits_gb:.1f} GiB "
                "for all of them)"
                if available_gb < one_dit_gb
                else "the policy streams the DiT layer by layer on this GPU"
            )
            raise ValueError(
                f"{model}{variant} loads {len(dits)} DiTs ({', '.join(dits)}), "
                "and the automatic memory policy cannot keep even one of them "
                f"on the GPU whole: {reason}. Pass --component-residency "
                "dit=layerwise-offload to stream every DiT layer by layer, or "
                "--dit-cpu-offload true to move each request's DiT onto the GPU "
                f"whole, or use GPUs with at least {one_dit_gb:.1f} GiB free."
            )
        if available_gb >= all_dits_gb:
            args.dit_cpu_offload = False
            logger.info(
                "Auto memory policy for %s: %.1f GiB free on the least-free "
                "selected GPU holds %s with the rest of the pipeline (%.1f GiB), "
                "so all of them stay resident. Explicit placement flags always "
                "win.",
                model,
                available_gb,
                ", ".join(dits),
                all_dits_gb,
            )
            return
        args.dit_cpu_offload = True
        logger.info(
            "Auto memory policy for %s: %.1f GiB free on the least-free selected "
            "GPU holds one DiT with the rest of the pipeline (%.1f GiB) but not "
            "%s together (%.1f GiB), so they use component offload (the "
            "placement --dit-cpu-offload selects): a request's DiT moves onto "
            "the GPU whole and stays there until a request runs another one. "
            "Explicit placement flags always win.",
            model,
            available_gb,
            one_dit_gb,
            ", ".join(dits),
            all_dits_gb,
        )

    def finalize_auto_flags(self) -> None:
        """if some args are unset after all the adjustment, set them to defaults"""
        if not self.could_override_server_args():
            return
        args = self.server_args
        if args.use_fsdp_inference is None:
            args.use_fsdp_inference = False
        if args.dit_cpu_offload is None:
            args.dit_cpu_offload = False
        if args.dit_layerwise_offload is None:
            args.dit_layerwise_offload = False
        if args.text_encoder_cpu_offload is None:
            args.text_encoder_cpu_offload = False
        if args.image_encoder_cpu_offload is None:
            args.image_encoder_cpu_offload = False
        if (
            args.pin_cpu_memory
            and not args.is_arg_explicitly_set("pin_cpu_memory")
            and current_platform.device_shares_host_memory()
        ):
            # The device reads host pages directly on a shared pool, so a
            # pinned copy of a mapped weight is the same bytes held twice.
            args.pin_cpu_memory = False
            logger.info(
                "Host and device share one memory pool: pinned host weight "
                "copies are disabled (pass --pin-cpu-memory true to override)."
            )
        if (
            current_platform.device_shares_host_memory()
            and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
        ):
            # Every byte the caching allocator keeps reserved is a byte the
            # page cache -- the home of every mapped weight here -- cannot
            # hold. Measured on a GB10: ~30 GiB of reserved-but-idle segments
            # forced the encoder and the DiT to take turns being re-read from
            # disk. Expandable segments let the reserve follow the live peak.
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            logger.info(
                "Host and device share one memory pool: PYTORCH_CUDA_ALLOC_CONF="
                "expandable_segments:True so the allocator's reserve does not "
                "crowd out the page cache."
            )
        if current_platform.device_shares_host_memory():
            applied = apply_shared_pool_cpu_allocator_defaults(os.environ)
            if applied:
                logger.info(
                    "Host and device share one memory pool: %s so the CPU "
                    "allocator returns freed weight copies to the pool.",
                    " ".join(f"{name}={os.environ[name]}" for name in applied),
                )
        if current_platform.device_shares_host_memory():
            try:
                import psutil

                swap_total = psutil.swap_memory().total
            except Exception:
                swap_total = 0
            try:
                # A cgroup with swap disabled (memory.swap.max = 0) protects
                # this process whatever the host has mounted.
                with open("/sys/fs/cgroup/memory.swap.max") as handle:
                    if handle.read().strip() == "0":
                        swap_total = 0
            except OSError:
                pass
            try:
                with open("/sys/fs/cgroup/memory.max") as handle:
                    uncapped = handle.read().strip() == "max"
            except OSError:
                uncapped = True
            if uncapped:
                # The driver takes device memory from free pages and does not
                # wait for the kernel to reclaim page cache: with the cache
                # full and MemFree near zero, device growth fails outright
                # (NVRM out-of-memory on a GB10, three runs). A cgroup limit a
                # little under physical memory makes the kernel reclaim this
                # process's cache ahead of its own allocations.
                logger.warning(
                    "Host and device share one memory pool and this process has "
                    "no cgroup memory limit: device allocations may fail while "
                    "the page cache holds the free memory. Run with a limit a few "
                    "GiB under physical memory (for example docker --memory)."
                )
            if swap_total > 0:
                # Under page-cache pressure the kernel prefers swapping idle
                # anonymous memory -- here the DiT's fused weight copies --
                # over dropping cache, and every denoise step then swaps them
                # back in. Measured on a GB10: 128 s first steps and a 54 s
                # text encoder with 143 GiB of swap enabled.
                logger.warning(
                    "Host and device share one memory pool and swap is enabled "
                    "(%.0f GiB): the kernel may swap out weight copies under "
                    "page-cache pressure. Run with swap off for this process "
                    "(container --memory-swap equal to --memory, or "
                    "vm.swappiness=0).",
                    swap_total / 1024**3,
                )
            if args.dit_cpu_offload or args.text_encoder_cpu_offload:
                # Whole-component offload holds a component twice while it
                # moves: the device copy plus a host copy the size of the
                # component. On a shared pool both come out of the same
                # memory. Measured on a GB10: a 57 GiB DiT moving back to
                # the host at the end of a denoise stage exhausted the pool.
                logger.warning(
                    "Host and device share one memory pool and whole-component "
                    "CPU offload is enabled (dit_cpu_offload=%s, "
                    "text_encoder_cpu_offload=%s): moving a component holds it "
                    "twice while it moves. Prefer layerwise offload, where "
                    "residency is armed layer by layer from the checkpoint "
                    "mapping.",
                    bool(args.dit_cpu_offload),
                    bool(args.text_encoder_cpu_offload),
                )

    def _normalize_performance_mode(self) -> str:
        args = self.server_args
        mode = (args.performance_mode or "auto").lower()
        if mode not in PERFORMANCE_MODES:
            valid_modes = PERFORMANCE_MODES
            raise ValueError(
                f"Invalid performance_mode={args.performance_mode!r}. "
                f"Expected one of {valid_modes}."
            )
        return mode

    def could_override_server_args(self) -> bool:
        return self.server_args.performance_mode != "manual"

    def _set_gpu_resident_defaults(self, *, use_fsdp: bool) -> None:
        """set all components to be resident"""
        args = self.server_args
        changed = []
        if args.use_fsdp_inference is None:
            args.use_fsdp_inference = use_fsdp
            changed.append(f"use_fsdp_inference={use_fsdp}")
        if args.dit_cpu_offload is None:
            args.dit_cpu_offload = False
            changed.append("dit_cpu_offload=False")
        if args.dit_layerwise_offload is None:
            args.dit_layerwise_offload = False
            changed.append("dit_layerwise_offload=False")
        if args.text_encoder_cpu_offload is None:
            args.text_encoder_cpu_offload = False
            changed.append("text_encoder_cpu_offload=False")
        if args.image_encoder_cpu_offload is None:
            args.image_encoder_cpu_offload = False
            changed.append("image_encoder_cpu_offload=False")

        if changed:
            logger.debug(
                "Applied GPU-resident performance defaults: %s", ", ".join(changed)
            )

    def _set_component_offload_defaults(self) -> None:
        args = self.server_args
        changed = []
        if args.dit_cpu_offload is None:
            args.dit_cpu_offload = True
            changed.append("dit_cpu_offload=True")
        if args.text_encoder_cpu_offload is None:
            args.text_encoder_cpu_offload = True
            changed.append("text_encoder_cpu_offload=True")
        if args.image_encoder_cpu_offload is None:
            args.image_encoder_cpu_offload = True
            changed.append("image_encoder_cpu_offload=True")
        if args.use_fsdp_inference is None:
            args.use_fsdp_inference = False
            changed.append("use_fsdp_inference=False")

        if changed:
            logger.info(
                "Applied low-memory component offload defaults: %s",
                ", ".join(changed),
            )

    def _set_layerwise_offload_defaults(self) -> None:
        args = self.server_args
        if args.layerwise_offload_components is None:
            args.layerwise_offload_components = (
                self._default_layerwise_components_for_unset_placement() or None
            )
        if args.dit_cpu_offload is None:
            args.dit_cpu_offload = True
        if args.text_encoder_cpu_offload is None:
            args.text_encoder_cpu_offload = not self._resident_component_fits(
                "text_encoder"
            )
        if args.image_encoder_cpu_offload is None:
            args.image_encoder_cpu_offload = False

    def _resident_component_fits(self, component: str) -> bool:
        """Whether a component sized by resident_component_gb fits on the GPU
        next to the rest; an unsized one is assumed to fit."""
        args = self.server_args
        device_gb = args.pipeline_config.resident_component_gb(args).get(component)
        if not device_gb:
            return True
        min_available_gb = self._get_min_available_device_memory_gb()
        if min_available_gb is None:
            return True
        threshold_gb = self._resolve_keep_resident_min_available_gb(
            self._deployment_config()
        )
        return min_available_gb >= threshold_gb + device_gb

    def _can_apply_default_layerwise_offload_policy(self) -> bool:
        return current_platform.is_cuda()

    def _default_layerwise_components_for_unset_placement(self) -> list[str]:
        args = self.server_args
        if args.pipeline_config.task_type.is_action_gen():
            return []
        if (
            args.is_arg_explicitly_set("layerwise_offload_components")
            or args.dit_layerwise_offload is True
        ):
            # The legacy --dit-layerwise-offload flag is a DiT-only selector.
            # Do not merge implicit defaults into that explicit mode.
            return []

        deployment_config = self._deployment_config()
        # `*_cpu_offload` is the component placement knob. If a user explicitly
        # set it to either true or false, keep that component out of default
        # layerwise selection.
        components = [
            component_name
            for component_name, arg_name in DEFAULT_LAYERWISE_COMPONENT_ARG_NAMES
            if deployment_config.auto_auxiliary_layerwise_offload
            and args.explicit_residency_mode(component_name) is None
        ]
        if (
            LAYERWISE_OFFLOAD_VAE_GROUP in components
            and self._vae_fits_resident_in_auto()
        ):
            components.remove(LAYERWISE_OFFLOAD_VAE_GROUP)
        if (
            not deployment_config.auto_auxiliary_layerwise_offload
            and deployment_config.dit_layerwise_fallback_on_overflow
        ):
            components.extend(self._overflowing_auxiliary_layerwise_components())
        components = self._filter_high_memory_resident_components(components)
        if self._should_auto_enable_dit_layerwise_offload():
            components.insert(0, LAYERWISE_OFFLOAD_DIT_GROUP)
            self._set_default_dit_offload_prefetch_size()
        return components

    def _get_checkpoint_component_sizes(self):
        if self._checkpoint_sizes is _UNSET:
            args = self.server_args
            self._checkpoint_sizes = checkpoint_component_sizes(
                args.model_path,
                subfolder=self._checkpoint_subfolder(),
                revision=args.revision,
                select_vae_weight_files=self._select_vae_weight_files,
            )
        return self._checkpoint_sizes

    def _resolved_sp_degree(self) -> int:
        return self.server_args._resolve_cfg_and_sp_degrees().sp_degree

    def _encoder_config_for_component(self, component_name: str):
        args = self.server_args
        if layerwise_component_matches_selection(
            component_name, LAYERWISE_OFFLOAD_IMAGE_ENCODER_GROUP
        ):
            return args.pipeline_config.image_encoder_config
        if not layerwise_component_matches_selection(
            component_name, LAYERWISE_OFFLOAD_TEXT_ENCODER_GROUP
        ):
            return None
        try:
            index = text_encoder_index(component_name)
        except ValueError:
            return None
        configs = args.pipeline_config.text_encoder_configs
        return configs[index] if index < len(configs) else None

    def _get_checkpoint_component_config(self, component_name: str) -> dict | None:
        if component_name not in self._checkpoint_configs:
            args = self.server_args
            self._checkpoint_configs[component_name] = checkpoint_component_config(
                args.model_path,
                component_name,
                subfolder=self._checkpoint_subfolder(),
                revision=args.revision,
            )
        return self._checkpoint_configs[component_name]

    def _uses_diffusers_backend(self) -> bool:
        args = self.server_args
        return args.backend == "diffusers" or isinstance(
            args.pipeline_config, DiffusersGenericPipelineConfig
        )

    def _effective_weight_tp_size(self) -> int:
        # Diffusers loads the full pipeline onto each rank without TP sharding.
        return (
            1
            if self._uses_diffusers_backend()
            else max(1, self.server_args.tp_size or 1)
        )

    def _resolved_encoder_ranks(self, component_name: str) -> int:
        if self._uses_diffusers_backend():
            return 1
        args = self.server_args
        resolved = args._resolve_cfg_and_sp_degrees()
        tp_size = resolved.tp_size
        mode, fold_group_size = proposed_encoder_folding(
            args,
            tp_size=tp_size,
            dp_size=resolved.dp_size,
            sp_degree=resolved.sp_degree,
        )
        if mode is None or fold_group_size <= tp_size:
            return tp_size
        encoder_config = self._encoder_config_for_component(component_name)
        if encoder_config is None:
            return tp_size
        from sglang.multimodal_gen.runtime.models.encoders.base import (
            resolve_encoder_dims_config,
            should_keep_encoder_folding,
        )

        dims_config = resolve_encoder_dims_config(
            encoder_config,
            self._get_checkpoint_component_config(component_name),
        )
        if should_keep_encoder_folding(
            dims_config,
            fold_group_size,
            policy=args.encoder_parallel,
            prefer_dp=args.batching_max_size > 1,
        ):
            return fold_group_size
        return tp_size

    def _active_extra_dit_components(
        self, unloaded: set[str], *, speed: bool
    ) -> tuple[str, ...]:
        args = self.server_args
        return tuple(
            name
            for name in args.pipeline_config.extra_dit_components(args)
            if name not in unloaded
            and not (
                speed and args.explicit_residency_mode(name) not in (None, RESIDENT)
            )
        )

    def _checkpoint_component_resident_gb(
        self, sizes, *, speed: bool
    ) -> dict[str, float]:
        args = self.server_args
        tp_size = self._effective_weight_tp_size()
        encoders = (
            LAYERWISE_OFFLOAD_TEXT_ENCODER_GROUP,
            LAYERWISE_OFFLOAD_IMAGE_ENCODER_GROUP,
        )
        unloaded = set(args.pipeline_config.unloaded_checkpoint_components(args))
        # diffusers loads every component of the fallback pipeline in one dtype
        fallback_dtype = (
            resolve_precision(args, "dit", precision_attr="dit_precision")
            if isinstance(args.pipeline_config, DiffusersGenericPipelineConfig)
            else None
        )
        has_fp8 = any(getattr(size, "fp8_params", 0) for size in sizes.values())
        native_fp8 = self._supports_native_fp8_weights() if has_fp8 else False
        per_component_gb: dict[str, float] = {}
        for name, size in sizes.items():
            if name in unloaded:
                continue
            # an explicit flag already keeps it off the GPU in main's speed
            if speed and args.explicit_residency_mode(name) not in (None, RESIDENT):
                continue
            # loaded in the component's configured precision, else as stored
            dtype = fallback_dtype or resolve_component_precision(args, name)
            nbytes = _estimate_component_resident_bytes(
                size, dtype, native_fp8=native_fp8
            )
            # tensor parallelism shards the DiT's linear layers across the ranks
            if is_dit_component_name(name):
                nbytes /= tp_size
            elif layerwise_component_matches_any_selection(name, encoders):
                nbytes /= self._resolved_encoder_ranks(name)
            per_component_gb[name] = nbytes / BYTES_PER_GB

        deployment_config = self._deployment_config()
        for extra_name in self._active_extra_dit_components(unloaded, speed=speed):
            if extra_name in per_component_gb:
                continue
            if deployment_config.dit_weight_gb is not None:
                per_component_gb[extra_name] = deployment_config.dit_weight_gb / tp_size
            elif "transformer" in per_component_gb:
                per_component_gb[extra_name] = per_component_gb["transformer"]
        return per_component_gb

    def _vae_fits_resident_in_auto(self) -> bool:
        args = self.server_args
        if (
            self._placement_mode() != "auto"
            or current_platform.is_cpu()
            or args.component_paths
            or args.component_weights_paths
            or resolve_model_overlay(args.model_path) is not None
        ):
            return False
        sizes = self._get_checkpoint_component_sizes()
        if not sizes:
            return False
        available_gb = self._get_min_available_device_memory_gb()
        if available_gb is None:
            return False
        per_component_gb = self._checkpoint_component_resident_gb(sizes, speed=False)
        vae_weights = [
            gb
            for name, gb in per_component_gb.items()
            if layerwise_component_matches_selection(name, LAYERWISE_OFFLOAD_VAE_GROUP)
        ]
        return bool(vae_weights) and (
            sum(vae_weights) <= available_gb * AUTO_RESIDENT_VAE_MAX_DEVICE_FRACTION
        )

    def _overflowing_auxiliary_layerwise_components(self) -> list[str]:
        args = self.server_args
        if (
            self._placement_mode() != "auto"
            or current_platform.is_cpu()
            or args.quantization is not None
            or _uses_svdquant(args.nunchaku_config)
            or args.component_paths
            or args.component_weights_paths
            or args.component_quantizations
            or resolve_model_overlay(args.model_path) is not None
        ):
            return []
        sizes = self._get_checkpoint_component_sizes()
        if not sizes:
            return []
        available_gb = self._get_min_available_device_memory_gb()
        if available_gb is None:
            return []
        per_component_gb = self._checkpoint_component_resident_gb(sizes, speed=False)
        resident_gb = args.pipeline_config.resident_component_gb(args)
        overflowing: list[str] = []
        for group in (
            LAYERWISE_OFFLOAD_TEXT_ENCODER_GROUP,
            LAYERWISE_OFFLOAD_IMAGE_ENCODER_GROUP,
        ):
            if (
                args.explicit_residency_mode(group) is not None
                or resident_gb.get(group) == 0.0
            ):
                continue
            group_gb = sum(
                gb
                for name, gb in per_component_gb.items()
                if layerwise_component_matches_selection(name, group)
            )
            if group_gb > available_gb * AUTO_DIT_MAX_DEVICE_FRACTION:
                overflowing.append(group)
        return overflowing

    def _speed_activation_headroom_gb(self, available_gb: float) -> float:
        args = self.server_args
        if args.pipeline_config.task_type.is_video_gen():
            sp = self._resolved_sp_degree()
            tp = self._effective_weight_tp_size()
            return max(
                SPEED_VIDEO_SHARDED_ACTIVATION_GB / (sp * math.sqrt(tp))
                + SPEED_VIDEO_FIXED_OVERHEAD_GB,
                SPEED_VIDEO_MIN_HEADROOM_FRACTION * available_gb,
            )
        return max(
            SPEED_IMAGE_MIN_ACTIVATION_HEADROOM_GB,
            SPEED_IMAGE_ACTIVATION_HEADROOM_FRACTION * available_gb,
        )

    def _dual_expert_speed_headroom_gb(self) -> float:
        sp = self._resolved_sp_degree()
        tp = self._effective_weight_tp_size()
        return (
            DUAL_EXPERT_SPEED_SHARDED_HEADROOM_GB / (sp * math.sqrt(tp))
            + DUAL_EXPERT_SPEED_FIXED_OVERHEAD_GB
        )

    def _filter_high_memory_resident_components(
        self, components: list[str]
    ) -> list[str]:
        args = self.server_args
        if self._placement_mode() != "auto" or current_platform.is_cpu():
            return components
        if self._keeps_all_components_resident():
            return []

        deployment_config = self._deployment_config()
        threshold_gb = self._resolve_keep_resident_min_available_gb(deployment_config)
        min_available_gb = self._get_min_available_device_memory_gb()
        if min_available_gb is None or min_available_gb < threshold_gb:
            return components

        resident_components = set(deployment_config.keep_resident_components)
        filtered_components = [
            component
            for component in components
            if component not in resident_components
        ]
        skipped_components = [
            component for component in components if component in resident_components
        ]
        if skipped_components:
            logger.info(
                "Keeping default layerwise components resident for %s because minimum available memory on selected GPUs is %.2f GiB: %s",
                args.pipeline_config.__class__.__name__,
                min_available_gb,
                ", ".join(skipped_components),
            )
        return filtered_components

    def _should_auto_enable_dit_layerwise_offload(self) -> bool:
        args = self.server_args
        if (
            args.pipeline_config.dmd_denoising_steps is not None
            or not current_platform.enable_dit_layerwise_offload_by_default()
            or envs.SGLANG_CACHE_DIT_ENABLED
            or args.use_fsdp_inference
            or args.direct_gpu_weight_loading
            or args.explicit_residency_mode("transformer") is not None
            or self._keeps_all_components_resident()
        ):
            return False

        deployment_config = self._deployment_config()
        if self._placement_mode() in deployment_config.dit_layerwise_offload_modes:
            if (
                self._placement_mode() == "auto"
                and self._effective_weight_tp_size() > 1
            ):
                return self._dit_overflows_device_in_auto(
                    deployment_config, default_if_unsized=True
                )
            return True
        return self._dit_overflows_device_in_auto(deployment_config)

    def _placement_mode(self) -> str:
        if self._speed_plans_like_auto:
            return "auto"
        return self.server_args.performance_mode

    def _keeps_all_components_resident(self) -> bool:
        if self._all_resident is None:
            self._all_resident = self._fits_all_components_resident() is True
        return self._all_resident

    def _quantization_bounded_by_checkpoint_sizes(self, *, speed: bool) -> bool:
        """Whether requested quantization stays bounded by unquantized header sizes.

        Online quantization methods (e.g. ``--quantization fp8``) load standard
        float checkpoints and shrink quantized DiT weights after loading, so in
        ``auto`` mode the 2x unquantized-weight headroom check remains a strict
        upper bound on resident GPU memory and safely covers transient load-time
        quantization buffers. Pre-quantized/external formats and ``speed`` mode
        (1x capacity check) stay on the per-model policy.
        """
        args = self.server_args
        if args.quantization is None and not args.component_quantizations:
            return True
        if speed:
            return False
        if (
            args.quantization is not None
            and args.quantization not in ONLINE_QUANTIZATIONS
        ):
            return False
        if args.component_quantizations and not all(
            q in ONLINE_QUANTIZATIONS for q in args.component_quantizations.values()
        ):
            return False
        return True

    def _fits_all_components_resident(self) -> bool | None:
        """Memory-rich tier: the least-free GPU holds every weight twice over in
        auto; in speed the smallest GPU can allocate, once, the weights main's
        speed keeps resident. Unified-memory shared pools size both auto and
        speed against available shared memory with shared-pool headroom. None
        when the weights cannot be sized.

        Sized from checkpoint headers, so overrides, quantization and weights we
        cannot size keep the per-model policy; one request's activations are
        assumed, so batching is excluded too. Components the pipeline config
        says it does not load are left out.
        """
        args = self.server_args
        speed = args.performance_mode == "speed"
        shared_memory_pool = current_platform.device_shares_host_memory()
        if (
            args.performance_mode not in ("auto", "speed")
            or current_platform.is_cpu()
            or current_platform.is_mps()
            or args.batching_max_size > 1
            or not self._quantization_bounded_by_checkpoint_sizes(speed=speed)
            or args.transformer_weights_path is not None
            or _uses_svdquant(args.nunchaku_config)
            or args.component_paths
            or args.component_weights_paths
            or resolve_model_overlay(args.model_path) is not None
            # these split the DiT or load a subset of the components per rank
            or speed
            and (
                (args.pp_size or 1) > 1
                or args.use_fsdp_inference
                or args.stage_role is not None
                or args.disagg_mode
                or args.comfyui_mode
            )
        ):
            return None
        sizes = self._get_checkpoint_component_sizes()
        if sizes is None:
            return None
        # Discrete speed reads card capacity; shared-pool OS and host processes
        # share the same pool, so both modes size against available shared RAM.
        available_gb = (
            self._get_min_device_capacity_gb()
            if speed and not shared_memory_pool
            else self._get_min_available_device_memory_gb()
        )
        if available_gb is None:
            return None
        per_component_gb = self._checkpoint_component_resident_gb(sizes, speed=speed)
        unloaded = set(args.pipeline_config.unloaded_checkpoint_components(args))
        if any(
            extra_name not in per_component_gb
            for extra_name in self._active_extra_dit_components(unloaded, speed=speed)
        ):
            return None
        weight_gb = sum(per_component_gb.values())
        resident_dit_count = sum(
            1 for name in per_component_gb if is_dit_component_name(name)
        )
        if resident_dit_count:
            weight_gb = max(
                0.0,
                weight_gb
                - resident_dit_count
                * args.pipeline_config.auto_resident_weight_savings_gb(args),
            )
        if shared_memory_pool:
            required_gb = max(
                SHARED_POOL_ALL_RESIDENT_WEIGHT_MULTIPLE * weight_gb,
                weight_gb + SHARED_POOL_ALL_RESIDENT_MIN_HEADROOM_GB,
            )
            fits = available_gb >= required_gb
            if fits or speed:
                logger.info(
                    "%s memory policy for %s (shared pool): %.1f GiB of "
                    "weights per GPU needs %.1f GiB against %.1f GiB "
                    "available, so %s.",
                    "Speed" if speed else "Auto",
                    args.pipeline_config.__class__.__name__,
                    weight_gb,
                    required_gb,
                    available_gb,
                    (
                        "every component without an explicit placement stays resident"
                        if fits
                        else "components are placed as performance_mode=auto places them"
                    ),
                )
            return fits
        if speed:
            dual_expert_can_swap = (
                args.pipeline_config.boundary_ratio is not None
                and "transformer" in per_component_gb
                and "transformer_2" in per_component_gb
                and current_platform.is_cuda()
                and not current_platform.device_shares_host_memory()
                and not args.enable_breakable_cuda_graph
                and not args.enable_torch_compile
                and not args.direct_gpu_weight_loading
                and args.explicit_residency_mode("transformer") is None
                and args.explicit_residency_mode("transformer_2") is None
            )
            required_gb = (
                weight_gb
                if dual_expert_can_swap
                else weight_gb + self._speed_activation_headroom_gb(available_gb)
            )
            fits = available_gb >= required_gb
            logger.info(
                "Speed memory policy for %s: %.1f GiB of weights per GPU %s the "
                "%.1f GiB the smallest selected GPU can allocate, so %s.",
                args.pipeline_config.__class__.__name__,
                weight_gb,
                "fit in" if fits else "exceed",
                available_gb,
                (
                    "every component without an explicit placement stays resident"
                    if fits
                    else "components are placed as performance_mode=auto places them"
                ),
            )
            return fits
        fits = available_gb >= AUTO_ALL_RESIDENT_WEIGHT_MULTIPLE * weight_gb
        if fits:
            logger.info(
                "Auto memory policy for %s: %.1f GiB free on the least-free "
                "selected GPU holds the %.1f GiB of weights per GPU at least "
                "%dx, so every component without an explicit placement stays "
                "resident.",
                args.pipeline_config.__class__.__name__,
                available_gb,
                weight_gb,
                AUTO_ALL_RESIDENT_WEIGHT_MULTIPLE,
            )
        return fits

    def _apply_tight_vram_dual_expert_speed_placement(self) -> None:
        """Keep boundary-switched dual-expert models inside tight GPU memory in speed mode.

        Two full-size DiT experts (transformer + transformer_2) never execute in
        the same denoising step. When all weights fit on the card on paper but
        leave less than ``DUAL_EXPERT_SPEED_RUNTIME_HEADROOM_GB`` for denoise
        activations, caching-allocator fragmentation, and CUDA/NCCL overhead
        (e.g. 80 GiB H100/A100 for 2x14B Wan2.2), keeping every component
        resident risks OOM:

        - When DiT placement is unset, place both experts in ``snapshot-offload``
          so only the active expert occupies VRAM and a single zero-D2H pinned
          swap occurs at the boundary timestep (~0.5 s vs 1,600 layerwise copies).
        - When the user explicitly pins the DiTs resident (e.g.
          ``--dit-cpu-offload false``), honor that placement and place an unset
          idle ``text_encoder`` in ``snapshot-offload`` so its 5-11 GiB of
          weights are released before denoising and VAE decoding.
        """
        args = self.server_args
        if (
            args.performance_mode != "speed"
            or not current_platform.is_cuda()
            or current_platform.device_shares_host_memory()
            or args.pipeline_config.boundary_ratio is None
            or args.batching_max_size > 1
            or args.quantization is not None
            or args.transformer_weights_path is not None
            or _uses_svdquant(args.nunchaku_config)
            or args.component_paths
            or args.component_weights_paths
            or args.component_quantizations
            or resolve_model_overlay(args.model_path) is not None
            or (args.pp_size or 1) > 1
            or args.use_fsdp_inference
            or args.stage_role is not None
            or args.disagg_mode
            or args.comfyui_mode
        ):
            return
        sizes = self._get_checkpoint_component_sizes()
        if not sizes or "transformer" not in sizes or "transformer_2" not in sizes:
            return
        available_gb = self._get_min_device_capacity_gb()
        if available_gb is None:
            return

        per_component_gb = self._checkpoint_component_resident_gb(sizes, speed=True)

        if (
            "transformer" not in per_component_gb
            or "transformer_2" not in per_component_gb
        ):
            return

        headroom_gb = self._dual_expert_speed_headroom_gb()
        total_gb = sum(per_component_gb.values())
        if available_gb >= total_gb + headroom_gb:
            return

        can_snapshot_dit = (
            not args.enable_breakable_cuda_graph
            and not args.enable_torch_compile
            and not args.direct_gpu_weight_loading
            and args.explicit_residency_mode("transformer") is None
            and args.explicit_residency_mode("transformer_2") is None
        )
        if can_snapshot_dit:
            dit_1_gb = per_component_gb.get("transformer", 0.0)
            dit_2_gb = per_component_gb.get("transformer_2", 0.0)
            other_gb = total_gb - dit_1_gb - dit_2_gb
            one_expert_total_gb = max(dit_1_gb, dit_2_gb) + other_gb
            if available_gb >= one_expert_total_gb + headroom_gb:
                args.set_default_residency_mode("transformer", SNAPSHOT_OFFLOAD)
                args.set_default_residency_mode("transformer_2", SNAPSHOT_OFFLOAD)
                logger.info(
                    "Speed memory policy for %s: %.1f GiB of weights on %.1f GiB "
                    "GPUs leaves under %.1f GiB of runtime headroom; using "
                    "snapshot-offload for dual experts (transformer, transformer_2) "
                    "so only the active expert occupies VRAM.",
                    args.pipeline_config.__class__.__name__,
                    total_gb,
                    available_gb,
                    headroom_gb,
                )
                return
            if (
                "text_encoder" in per_component_gb
                and args.explicit_residency_mode("text_encoder") is None
                and available_gb
                >= (one_expert_total_gb - per_component_gb["text_encoder"])
                + headroom_gb
            ):
                args.set_default_residency_mode("transformer", SNAPSHOT_OFFLOAD)
                args.set_default_residency_mode("transformer_2", SNAPSHOT_OFFLOAD)
                args.set_default_residency_mode("text_encoder", SNAPSHOT_OFFLOAD)
                logger.info(
                    "Speed memory policy for %s: %.1f GiB of weights on %.1f GiB "
                    "GPUs leaves under %.1f GiB of runtime headroom; using "
                    "snapshot-offload for dual experts and idle text_encoder so "
                    "denoise and VAE decode have safe activation headroom.",
                    args.pipeline_config.__class__.__name__,
                    total_gb,
                    available_gb,
                    headroom_gb,
                )
                return

        if (
            "text_encoder" in per_component_gb
            and args.explicit_residency_mode("text_encoder") is None
        ):
            args.set_default_residency_mode("text_encoder", SNAPSHOT_OFFLOAD)
            if sys.platform == "linux" and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
                os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
                logger.info(
                    "Speed memory policy for %s: enabling "
                    "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True on tight-VRAM "
                    "GPUs so denoise activations do not fragment against the allocator cap.",
                    args.pipeline_config.__class__.__name__,
                )
            logger.info(
                "Speed memory policy for %s: %.1f GiB of resident weights on %.1f GiB "
                "GPUs leaves under %.1f GiB of runtime headroom; using "
                "snapshot-offload for idle text_encoder (%.1f GiB) so denoise and "
                "VAE decode have safe activation headroom.",
                args.pipeline_config.__class__.__name__,
                total_gb,
                available_gb,
                headroom_gb,
                per_component_gb["text_encoder"],
            )

    def _dit_overflows_device_in_auto(
        self,
        deployment_config: ModelDeploymentConfig,
        *,
        default_if_unsized: bool = False,
    ) -> bool:
        args = self.server_args
        allows_overflow_fallback = (
            "memory" in deployment_config.dit_layerwise_offload_modes
            or deployment_config.dit_layerwise_fallback_on_overflow
            or default_if_unsized
        )
        if (
            self._placement_mode() != "auto"
            or not allows_overflow_fallback
            or args.transformer_weights_path is not None
            or args.quantization is not None
            or _uses_svdquant(args.nunchaku_config)
            or "transformer" in args.component_paths
            or "transformer" in args.component_weights_paths
            or "transformer" in args.component_quantizations
            # an overlay's source repo is not in the Diffusers layout
            or resolve_model_overlay(args.model_path) is not None
        ):
            return default_if_unsized
        available_gb = self._get_min_available_device_memory_gb()
        if available_gb is None:
            return default_if_unsized
        if available_gb >= self._resolve_keep_resident_min_available_gb(
            deployment_config
        ):
            return False
        self._dit_fit_checked = True
        num_params = dit_parameter_count(
            args.model_path,
            subfolder=self._checkpoint_subfolder(),
            revision=args.revision,
        )
        if num_params is None:
            if not default_if_unsized:
                logger.info(
                    "Auto memory policy for %s could not size the DiT, so it keeps its "
                    "declared placement; if it does not fit, pass "
                    "--layerwise-offload-components dit,... or --performance-mode memory.",
                    args.pipeline_config.__class__.__name__,
                )
            return default_if_unsized
        dtype = resolve_precision(args, "dit", precision_attr="dit_precision")
        # tensor parallelism shards the DiT's linear layers across the ranks
        dit_gb = (
            num_params
            * dtype.itemsize
            / self._effective_weight_tp_size()
            / BYTES_PER_GB
        )
        overflows = dit_gb > available_gb * AUTO_DIT_MAX_DEVICE_FRACTION
        logger.info(
            "Auto memory policy for %s: the DiT needs %.1f GiB per GPU in %s, %s "
            "%d%% of the %.1f GiB free on the least-free selected GPU, so it %s.",
            args.pipeline_config.__class__.__name__,
            dit_gb,
            str(dtype).removeprefix("torch."),
            "more than" if overflows else "within",
            round(AUTO_DIT_MAX_DEVICE_FRACTION * 100),
            available_gb,
            (
                "streams layer by layer (as with --layerwise-offload-components dit)"
                if overflows
                else "keeps its declared placement"
            ),
        )
        return overflows

    def _set_default_dit_offload_prefetch_size(self) -> None:
        args = self.server_args
        prefetch_size = self._deployment_config().auto_dit_offload_prefetch_size
        if (
            self._placement_mode() == "auto"
            and prefetch_size is not None
            and not args.is_arg_explicitly_set("dit_offload_prefetch_size")
        ):
            args.dit_offload_prefetch_size = prefetch_size

    def _auto_uses_dit_offload(self) -> bool:
        args = self.server_args
        return bool(
            args.dit_cpu_offload
            or args.dit_layerwise_offload
            or args.is_dit_layerwise_offload_selected
        )

    def _supports_native_fp8_weights(self) -> bool:
        if current_platform.is_rocm():
            return True
        if not current_platform.is_cuda():
            return False
        device_ids = list(self._local_device_ids())
        try:
            if not device_ids:
                return current_platform.has_device_capability(89)
            return all(
                current_platform.has_device_capability(89, device_id=device_id)
                for device_id in device_ids
            )
        except Exception:
            return False

    def _local_device_ids(self) -> range:
        args = self.server_args
        # The GPUs launch_server gives this node's workers: a monolithic server
        # starts at GPU 0, a stage or disaggregated role at base_gpu_id.
        first = (
            args.base_gpu_id
            if args.stage_role or args.disagg_role != RoleType.MONOLITHIC
            else 0
        )
        # num_gpus is the total across nodes; probe only this node's GPUs.
        return range(first, first + max(1, args.num_gpus // max(1, args.nnodes)))

    def _get_min_available_device_memory_gb(self) -> float | None:
        if current_platform.is_cpu():
            return None

        # Multi-GPU defaults are limited by the least-free selected GPU. A CUDA
        # context created here would stay on every GPU for the server's life.
        available_gb = min(
            current_platform.get_available_gpu_memory_without_context(device_id)
            for device_id in self._local_device_ids()
        )
        if current_platform.device_shares_host_memory():
            # Integrated GPUs read host psutil.virtual_memory().available, which
            # ignores container cgroup caps; bound startup sizing and fallback
            # placement by the cgroup-aware host reading.
            available_gb = min(
                available_gb,
                physical_host_memory_available_bytes() / BYTES_PER_GB,
            )
        return available_gb

    def _get_min_device_capacity_gb(self) -> float | None:
        if current_platform.is_cpu():
            return None
        capacities = [_device_capacity_gb(d) for d in self._local_device_ids()]
        return None if None in capacities else min(capacities)

    def _has_explicit_dit_residency(self) -> bool:
        args = self.server_args
        return bool(
            args.is_arg_explicitly_set("use_fsdp_inference")
            or args.explicit_residency_mode("transformer") is not None
        )

    def _has_explicit_parallel_policy(self) -> bool:
        args = self.server_args
        return (
            args.tp_size is not None
            or args.sp_degree is not None
            or args.ulysses_degree is not None
            or args.ring_degree is not None
            or args.enable_cfg_parallel is not None
        )

    def _enable_cfg_parallel_if_supported(self) -> None:
        args = self.server_args
        deployment_config = self._deployment_config()
        if (
            deployment_config.auto_enable_cfg_parallel
            and args.enable_cfg_parallel is None
            and not self._has_explicit_parallel_policy()
            # _adjust_parallelism fits CFG parallel to an explicit K/V gather
            and args.kv_gather_degree is None
            and args._model_default_uses_cfg()
        ):
            args.enable_cfg_parallel = True

    def _supports_high_confidence_fsdp(self) -> bool:
        deployment_config = self._deployment_config()
        return deployment_config.fsdp_auto_min_available_memory_gb is not None and (
            not deployment_config.fsdp_auto_requires_cfg
            or self.server_args._model_default_uses_cfg()
        )

    def _has_enough_available_memory_for_fsdp(self) -> bool:
        args = self.server_args
        min_available_gb = self._get_min_available_device_memory_gb()
        if min_available_gb is None:
            return True

        required_gb = self._deployment_config().fsdp_auto_min_available_memory_gb
        if required_gb is None:
            return False
        if min_available_gb < required_gb:
            logger.info(
                "Skipping automatic FSDP defaults: minimum available memory on selected GPUs %.2f GiB is below %.2f GiB for %s",
                min_available_gb,
                required_gb,
                args.pipeline_config.__class__.__name__,
            )
            return False
        return True

    def _can_apply_fsdp_policy(self, *, require_memory_headroom: bool) -> bool:
        args = self.server_args
        deployment_config = self._deployment_config()
        if not self._supports_high_confidence_fsdp():
            return False
        if args.direct_gpu_weight_loading:
            return False
        effective_tp = args.tp_size or 1
        effective_dp = args.dp_size or 1
        effective_pp = max(1, args.pp_size or 1)
        if (effective_tp > 1 or effective_dp > 1) and (
            args.num_gpus // (effective_dp * effective_tp * effective_pp) <= 1
        ):
            return False
        if envs.SGLANG_CACHE_DIT_ENABLED:
            logger.info("Skipping automatic FSDP defaults because cache-dit is enabled")
            return False
        if (
            args.performance_mode == "auto"
            and deployment_config.fsdp_auto_requires_default_parallelism
            and self._has_explicit_parallel_policy()
        ):
            logger.info(
                "Skipping automatic FSDP defaults because an explicit parallel policy is set"
            )
            return False
        return (
            not require_memory_headroom or self._has_enough_available_memory_for_fsdp()
        )
