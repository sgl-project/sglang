import json
import math
import os

import numpy as np
import torch

from sglang.multimodal_gen.configs.pipeline_configs.ltx_2 import (
    STAGE_2_DISTILLED_SIGMA_VALUES as _SHARED_STAGE_2_DISTILLED_SIGMA_VALUES,
)
from sglang.multimodal_gen.configs.pipeline_configs.ltx_2 import (
    LTX2PipelineConfig,
    is_ltx23_native_variant,
    sync_ltx23_runtime_vae_markers,
)
from sglang.multimodal_gen.configs.sample.ltx_2 import LTX23HQSamplingParams
from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
from sglang.multimodal_gen.runtime.loader.component_loaders.component_loader import (
    PipelineComponentLoader,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
    ResidencyState,
    build_component_residency_strategy,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_residency_strategies import (
    ComponentResidencyStrategy,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_weight_inventory import (
    ComponentWeightSource,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import LoRAPipeline
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages import (
    InputValidationStage,
    TextEncodingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.image_encoding import (
    LTX2ImageEncodingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2 import (
    LTX2AVDecodingStage,
    LTX2AVDenoisingStage,
    LTX2AVLatentPreparationStage,
    LTX2DurationStage,
    LTX2HalveResolutionStage,
    LTX2LoRASwitchStage,
    LTX2RefinementStage,
    LTX2TextConnectorStage,
    LTX2UpsampleStage,
)
from sglang.multimodal_gen.runtime.server_args import (
    LTX2_TWO_STAGE_DEVICE_MODE_CHOICES,
    ServerArgs,
    _normalize_ltx2_two_stage_device_mode,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.precision import resolve_component_precision

logger = init_logger(__name__)

BASE_SHIFT_ANCHOR = 1024
MAX_SHIFT_ANCHOR = 4096


def _resolve_ltx2_two_stage_component_paths(
    model_path: str, component_paths: dict[str, str]
) -> dict[str, str]:
    resolved = dict(component_paths)
    auto_resolved = []

    if "spatial_upsampler" not in resolved:
        spatial_candidates = [
            os.path.join(model_path, "ltx-2.3-spatial-upscaler-x2-1.0.safetensors"),
            os.path.join(model_path, "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"),
            os.path.join(model_path, "latent_upsampler"),
            os.path.join(model_path, "ltx-2-spatial-upscaler-x2-1.0.safetensors"),
        ]
        for candidate in spatial_candidates:
            if os.path.exists(candidate):
                resolved["spatial_upsampler"] = candidate
                auto_resolved.append(f"spatial_upsampler={candidate}")
                break

    if "distilled_lora" not in resolved:
        distilled_lora_candidates = [
            os.path.join(model_path, "ltx-2.3-20b-distilled-lora-384.safetensors"),
            os.path.join(model_path, "ltx-2.3-22b-distilled-lora-384.safetensors"),
            os.path.join(model_path, "ltx-2-19b-distilled-lora-384.safetensors"),
        ]
        for distilled_lora in distilled_lora_candidates:
            if os.path.exists(distilled_lora):
                resolved["distilled_lora"] = distilled_lora
                auto_resolved.append(f"distilled_lora={distilled_lora}")
                break

    if auto_resolved:
        logger.info(
            "Auto-resolved LTX2 two-stage components: %s", ", ".join(auto_resolved)
        )

    return resolved


def calculate_ltx2_shift(
    image_seq_len: int,
    base_seq_len: int = BASE_SHIFT_ANCHOR,
    max_seq_len: int = MAX_SHIFT_ANCHOR,
    base_shift: float = 0.95,
    max_shift: float = 2.05,
) -> float:
    mm = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - mm * base_seq_len
    return image_seq_len * mm + b


def prepare_ltx2_mu(batch: Req, server_args: ServerArgs):
    if is_ltx23_native_variant(server_args.pipeline_config.vae_config.arch_config):
        return "mu", None
    latent_num_frames = (int(batch.num_frames) - 1) // int(
        server_args.pipeline_config.vae_temporal_compression
    ) + 1
    latent_height = int(batch.height) // int(
        server_args.pipeline_config.vae_scale_factor
    )
    latent_width = int(batch.width) // int(server_args.pipeline_config.vae_scale_factor)
    video_sequence_length = latent_num_frames * latent_height * latent_width
    return "mu", calculate_ltx2_shift(video_sequence_length)


def build_official_ltx2_sigmas(
    steps: int,
    *,
    max_shift: float = 2.05,
    base_shift: float = 0.95,
    stretch: bool = True,
    terminal: float = 0.1,
    default_number_of_tokens: int = MAX_SHIFT_ANCHOR,
    number_of_tokens: int | None = None,
) -> list[float]:
    sigmas = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)

    mm = (max_shift - base_shift) / (MAX_SHIFT_ANCHOR - BASE_SHIFT_ANCHOR)
    b = base_shift - mm * BASE_SHIFT_ANCHOR
    tokens = (
        int(number_of_tokens)
        if number_of_tokens is not None
        else int(default_number_of_tokens)
    )
    sigma_shift = float(tokens) * mm + b

    non_zero_mask = sigmas != 0
    shifted = torch.where(
        non_zero_mask,
        math.exp(sigma_shift) / (math.exp(sigma_shift) + (1.0 / sigmas - 1.0)),
        torch.zeros_like(sigmas),
    )

    if stretch:
        one_minus_z = 1.0 - shifted[non_zero_mask]
        if bool(torch.any(one_minus_z != 0)):
            scale_factor = one_minus_z[-1] / (1.0 - terminal)
            shifted[non_zero_mask] = 1.0 - (one_minus_z / scale_factor)

    return shifted[:-1].tolist()


class LTX2SigmaPreparationStage(PipelineStage):
    """Prepare native LTX-2 sigma schedule before timestep setup."""

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        batch.extra["ltx2_phase"] = "stage1"
        pinned_sigmas = server_args.pipeline_config.default_sigmas
        if pinned_sigmas:
            # Distilled checkpoints ship an explicit schedule; a generic linear
            # one silently costs quality.
            if int(batch.num_inference_steps) != len(pinned_sigmas):
                logger.info(
                    "Overriding num_inference_steps=%d with the pinned distilled "
                    "sigma schedule (%d steps).",
                    int(batch.num_inference_steps),
                    len(pinned_sigmas),
                )
            batch.sigmas = list(pinned_sigmas)
            batch.num_inference_steps = len(pinned_sigmas)
            return batch
        if is_ltx23_native_variant(server_args.pipeline_config.vae_config.arch_config):
            # Gate on pipeline class to mirror the three official entry points:
            # - HQ (`ti2vid_two_stages_hq.py:164`) calls
            #   `LTX2Scheduler.execute(latent=empty_latent, ...)` where
            #   `empty_latent` is built from the **half-resolution** stage-1
            #   shape → resolution-aware sigma shift.
            # - Non-HQ two-stage (`ti2vid_two_stages.py:145`) and
            #   one-stage (`ti2vid_one_stage.py:138`) call
            #   `LTX2Scheduler.execute(steps=...)` with no `latent` →
            #   falls back to `default_number_of_tokens = MAX_SHIFT_ANCHOR
            #   = 4096` → constant-anchor sigma shift.
            if server_args.pipeline_class_name == "LTX2TwoStageHQPipeline":
                # batch.height/width have already been halved by
                # LTX2HalveResolutionStage, so these latents are the
                # half-resolution stage-1 shape (matches `empty_latent`).
                latent_num_frames = (int(batch.num_frames) - 1) // int(
                    server_args.pipeline_config.vae_temporal_compression
                ) + 1
                latent_height = int(batch.height) // int(
                    server_args.pipeline_config.vae_scale_factor
                )
                latent_width = int(batch.width) // int(
                    server_args.pipeline_config.vae_scale_factor
                )
                batch.sigmas = build_official_ltx2_sigmas(
                    int(batch.num_inference_steps),
                    number_of_tokens=latent_num_frames * latent_height * latent_width,
                )
            else:
                batch.sigmas = build_official_ltx2_sigmas(
                    int(batch.num_inference_steps)
                )
        else:
            batch.sigmas = np.linspace(
                1.0,
                1.0 / int(batch.num_inference_steps),
                int(batch.num_inference_steps),
            ).tolist()
        return batch


def _add_ltx2_front_stages(pipeline: ComposedPipelineBase):
    pipeline.add_stages(
        [
            InputValidationStage(),
            TextEncodingStage(
                text_encoders=[pipeline.get_module("text_encoder")],
                tokenizers=[pipeline.get_module("tokenizer")],
            ),
            LTX2TextConnectorStage(connectors=pipeline.get_module("connectors")),
        ]
    )
    # Must run before latent preparation, which derives shapes from
    # `num_frames`. A no-op unless the request sets `auto_duration`.
    duration_head = pipeline.get_module("duration_head", None)
    if duration_head is not None:
        pipeline.add_stage(LTX2DurationStage(duration_head=duration_head))


def _add_ltx2_stage1_generation_stages(
    pipeline: ComposedPipelineBase,
    *,
    denoising_sampler_name: str = "euler",
):
    pipeline.add_stage(LTX2SigmaPreparationStage())
    pipeline.add_standard_timestep_preparation_stage(
        prepare_extra_kwargs=[prepare_ltx2_mu]
    )
    pipeline.add_stages(
        [
            LTX2AVLatentPreparationStage(
                scheduler=pipeline.get_module("scheduler"),
                transformer=pipeline.get_module("transformer"),
                audio_vae=pipeline.get_module("audio_vae"),
            ),
            LTX2ImageEncodingStage(
                vae=pipeline.get_module("vae"),
            ),
            LTX2AVDenoisingStage(
                transformer=pipeline.get_module("transformer"),
                scheduler=pipeline.get_module("scheduler"),
                vae=pipeline.get_module("vae"),
                audio_vae=pipeline.get_module("audio_vae"),
                sampler_name=denoising_sampler_name,
                pipeline=pipeline,
            ),
        ]
    )


def _add_ltx2_decoding_stage(pipeline: ComposedPipelineBase):
    pipeline.add_stage(
        LTX2AVDecodingStage(
            vae=pipeline.get_module("vae"),
            audio_vae=pipeline.get_module("audio_vae"),
            vocoder=pipeline.get_module("vocoder"),
            pipeline=pipeline,
            # LTX-2.5 only; None elsewhere, which keeps the VAE decode path.
            diffusion_decoder=pipeline.get_module("diffusion_decoder", None),
        )
    )


class LTX2FlowMatchScheduler(FlowMatchEulerDiscreteScheduler):
    """Override ``_time_shift_exponential`` to use torch f32 instead of numpy f64."""

    def set_timesteps(
        self,
        num_inference_steps=None,
        device=None,
        sigmas=None,
        mu=None,
        timesteps=None,
    ):
        if sigmas is not None and timesteps is None and mu is None:
            sigmas = torch.tensor(sigmas, dtype=torch.float32, device=device)
            timesteps = sigmas * self.config.num_train_timesteps
            sigmas = torch.cat([sigmas, torch.zeros(1, device=sigmas.device)])
            self.num_inference_steps = len(timesteps)
            self.timesteps = timesteps
            self.sigmas = sigmas
            self._step_index = None
            self._begin_index = None
            return

        return super().set_timesteps(
            num_inference_steps=num_inference_steps,
            device=device,
            sigmas=sigmas,
            mu=mu,
            timesteps=timesteps,
        )

    def _time_shift_exponential(self, mu, sigma, t):
        if isinstance(t, np.ndarray):
            t_torch = torch.from_numpy(t).to(torch.float32)
            result = math.exp(mu) / (math.exp(mu) + (1 / t_torch - 1) ** sigma)
            return result.numpy()
        return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)


class _BaseLTX2Pipeline(LoRAPipeline):
    _required_config_modules = [
        "transformer",
        "text_encoder",
        "tokenizer",
        "scheduler",
        "vae",
        "audio_vae",
        "vocoder",
        "connectors",
    ]

    # `model_index.json` points at the distilled DiT; the full / SFT weights in
    # `transformer_full/` are deliberately omitted from it.
    _DEV_VARIANTS = frozenset({"dev", "full", "sft"})
    _DEV_TRANSFORMER_SUBFOLDER = "transformer_full"

    def __init__(self, model_path, server_args, required_config_modules=None, **kwargs):
        self._maybe_route_dev_transformer(model_path, server_args)
        # LTX-2 / 2.3 ship neither. The small duration head is always available
        # when declared; the much larger decoder is loaded only on request.
        modules = list(required_config_modules or self._required_config_modules)
        if "duration_head" not in modules and self._declares_component(
            model_path, "duration_head"
        ):
            modules.append("duration_head")
        if server_args.load_diffusion_decoder:
            if not self._declares_component(model_path, "diffusion_decoder"):
                raise ValueError(
                    "--load-diffusion-decoder was requested, but this checkpoint "
                    "does not declare a diffusion_decoder component."
                )
            if "diffusion_decoder" not in modules:
                modules.append("diffusion_decoder")
        super().__init__(
            model_path, server_args, required_config_modules=modules, **kwargs
        )

    @classmethod
    def _is_dev_variant(cls, server_args: ServerArgs) -> bool:
        return str(server_args.model_variant or "").lower() in cls._DEV_VARIANTS

    @classmethod
    def _maybe_route_dev_transformer(cls, model_path: str, server_args: ServerArgs):
        """Point the transformer at `transformer_full/` for the dev variant."""
        if not cls._is_dev_variant(server_args):
            return
        if server_args.component_paths.get("transformer"):
            return
        full_path = os.path.join(str(model_path), cls._DEV_TRANSFORMER_SUBFOLDER)
        if not os.path.isdir(full_path):
            raise ValueError(
                f"--model-variant {server_args.model_variant} requires "
                f"'{cls._DEV_TRANSFORMER_SUBFOLDER}' in the checkpoint, but "
                f"{full_path} does not exist. It is excluded from "
                "`model_index.json`, so a partial snapshot download may have "
                "skipped it."
            )
        server_args.component_paths["transformer"] = full_path
        logger.info("Serving the LTX-2.5 dev transformer from %s", full_path)

    @staticmethod
    def _declares_component(model_path: str, component_name: str) -> bool:
        """Whether `model_index.json` names a real component.

        Falls through to the hub when `model_path` is a repo id rather than a
        directory. Reading it as a directory alone makes every optional
        component look absent -- silently for `duration_head`, and as a
        spurious "checkpoint does not declare it" for the diffusion decoder.
        """
        index_path = os.path.join(str(model_path), "model_index.json")
        if os.path.exists(index_path):
            try:
                with open(index_path) as f:
                    model_index = json.load(f)
            except (OSError, ValueError):
                return False
        else:
            from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import (
                maybe_download_model_index,
            )

            try:
                model_index = maybe_download_model_index(str(model_path))
            except Exception as e:
                logger.debug("No model_index.json for %s: %s", model_path, e)
                return False
        entry = model_index.get(component_name)
        # model_index.json records absent optional components as [null, null].
        return bool(entry) and entry[0] is not None

    def create_comfyui_stages(self, server_args: ServerArgs) -> None:
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2.comfyui_step import (
            LTX2ComfyUIStepStage,
        )

        self.add_stage(
            LTX2ComfyUIStepStage(
                transformer=self.get_module("transformer"),
                model_path=server_args.model_path,
            )
        )

    def initialize_pipeline(self, server_args: ServerArgs):
        orig = self.get_module("scheduler")
        scheduler_overrides: dict = {}
        if self._is_dev_variant(server_args):
            # `scheduler/` is configured for the distilled DiT; the full DiT
            # needs the shifting back.
            scheduler_overrides = {
                "use_dynamic_shifting": True,
                "shift_terminal": 0.1,
            }
            # It is also driven by a step count, not the distilled sigma list.
            server_args.pipeline_config.default_sigmas = None
            logger.info(
                "LTX-2.5 dev variant: re-enabled dynamic shifting and dropped the "
                "pinned distilled sigma schedule."
            )
        self.modules["scheduler"] = LTX2FlowMatchScheduler.from_config(
            orig.config, **scheduler_overrides
        )
        sync_ltx23_runtime_vae_markers(
            server_args.pipeline_config.vae_config.arch_config,
            getattr(self.get_module("vae"), "config", None),
        )


class LTX2Pipeline(_BaseLTX2Pipeline):
    # Must match model_index.json `_class_name`.
    pipeline_name = "LTX2Pipeline"

    def create_pipeline_stages(self, server_args: ServerArgs):
        _add_ltx2_front_stages(self)
        _add_ltx2_stage1_generation_stages(self)
        _add_ltx2_decoding_stage(self)


class LTX2TwoStageResidencyStrategy(ComponentResidencyStrategy):
    name = "ltx2_original"

    def __init__(self, manager: "LTX2TwoStageResidencyController") -> None:
        self.manager = manager
        self._placement_strategies: dict[
            tuple[str, int, str], ComponentResidencyStrategy
        ] = {}

    def supports_auto_residency(self) -> bool:
        return True

    @property
    def pipeline(self) -> "LTX2TwoStagePipeline":
        return self.manager.pipeline

    @property
    def server_args(self) -> ServerArgs:
        return self.manager.server_args

    def _phase(self, use: ComponentUse) -> str:
        if use.phase in ("stage1", "stage2"):
            return use.phase
        return "stage2" if use.component_name == "transformer_2" else "stage1"

    def initialize(self) -> None:
        pass

    def _placement_strategy(
        self, module: torch.nn.Module, use: ComponentUse
    ) -> ComponentResidencyStrategy:
        mode = self.server_args.residency_mode(use.component_name)
        key = (use.component_name, id(module), mode)
        strategy = self._placement_strategies.get(key)
        if strategy is None:
            strategy = build_component_residency_strategy(
                use.component_name, module, self.server_args
            )
            self._placement_strategies[key] = strategy
        return strategy

    def prepare_for_use(
        self,
        module: torch.nn.Module,
        use: ComponentUse,
        state: ResidencyState,
    ) -> None:
        phase = self._phase(use)
        if phase != self.manager._active_phase:
            self.enter_phase(phase)
        self._placement_strategy(module, use).prepare_for_use(module, use, state)

    def prefetch_for_use(
        self,
        module: torch.nn.Module,
        use: ComponentUse,
        state: ResidencyState,
    ) -> bool:
        phase = self._phase(use)
        if phase != self.manager._active_phase:
            self.enter_phase(phase)
        return self._placement_strategy(module, use).prefetch_for_use(
            module, use, state
        )

    def wait_for_use(
        self,
        module: torch.nn.Module,
        use: ComponentUse,
        state: ResidencyState,
    ) -> None:
        self._placement_strategy(module, use).wait_for_use(module, use, state)
        self.ensure_phase_ready(self._phase(use))

    def finish_use(
        self,
        module: torch.nn.Module,
        use: ComponentUse,
        state: ResidencyState,
    ) -> None:
        self._placement_strategy(module, use).finish_use(module, use, state)
        self.exit_phase(self._phase(use))

    def finish_request(
        self,
        module: torch.nn.Module,
        use: ComponentUse,
        state: ResidencyState,
        *,
        preferred: bool,
    ) -> None:
        self._placement_strategy(module, use).finish_request(
            module, use, state, preferred=preferred
        )
        if not preferred:
            self.exit_phase(self._phase(use))
            return
        phase = self._phase(use)
        if phase != self.manager._active_phase:
            self.enter_phase(phase)

    def enter_phase(self, phase: str) -> bool:
        return False

    def exit_phase(self, phase: str | None, next_phase: str | None = None) -> None:
        pass

    def ensure_phase_ready(self, phase: str | None) -> None:
        """wait for the preparation to be ready"""
        pass

    def _ensure_on_gpu(self, module_name: str) -> None:
        module = self.pipeline.get_module(module_name)
        if module is None:
            return
        param = next(module.parameters(), None)
        if param is not None and param.device.type == "cpu":
            module.to(get_local_torch_device(), non_blocking=True)


class LTX2OriginalResidencyStrategy(LTX2TwoStageResidencyStrategy):
    pass


class LTX2ResidentResidencyStrategy(LTX2TwoStageResidencyStrategy):
    """A residency strategy for ltx two-stage pipeline with pre-merged lora, that keep both dits always resident"""

    name = "ltx2_resident"

    def initialize(self) -> None:
        self._ensure_on_gpu("transformer")
        self._ensure_on_gpu("transformer_2")
        logger.info(
            "Using resident LTX-2 two-stage transformers mode (both DiTs stay on GPU)"
        )
        self.manager._active_phase = "stage1"
        self.manager._sync_refinement_stage_transformer("stage1")

    def enter_phase(self, phase: str) -> bool:
        self.manager._sync_refinement_stage_transformer(phase)
        self.manager._active_phase = phase
        return True


class LTX2TwoStageResidencyController:
    """
    LTX-2.3 two-stage residency controller.
    It builds the selected LTX2 component residency strategy and keeps the
    thin stage adapter methods that are specific to two-stage LoRA flow.

    Modes:
    - resident: keep both DiTs on GPU; phase switch is pointer rebinding only.
    - original: official two-stage semantics without premerged stage-2.
    """

    VALID_MODES = ("original", "resident")

    def __init__(self, pipeline: "LTX2TwoStagePipeline", server_args: ServerArgs):
        self.pipeline = pipeline
        self.server_args = server_args
        self.mode = self._resolve_mode(server_args)
        self._active_phase: str | None = None
        self._strategy = self._build_strategy()

    @classmethod
    def _resolve_mode(cls, server_args: ServerArgs) -> str:
        mode = server_args.ltx2_two_stage_device_mode
        if mode is None:
            env_mode = os.getenv("SGLANG_LTX2_TWO_STAGE_DEVICE_MODE")
            mode = (
                _normalize_ltx2_two_stage_device_mode(env_mode)
                if env_mode
                else "original"
            )
        else:
            mode = _normalize_ltx2_two_stage_device_mode(mode)
        if mode not in cls.VALID_MODES:
            raise ValueError(
                f"Invalid ltx2_two_stage_device_mode={mode!r}. "
                f"Expected one of {LTX2_TWO_STAGE_DEVICE_MODE_CHOICES}."
            )
        return mode

    def _build_strategy(self) -> LTX2TwoStageResidencyStrategy:
        if self.mode == "resident":
            return LTX2ResidentResidencyStrategy(self)
        return LTX2OriginalResidencyStrategy(self)

    @property
    def strategy(self) -> ComponentResidencyStrategy:
        return self._strategy

    @property
    def should_use_premerged(self) -> bool:
        """Whether to keep a second DiT with the distilled LoRA merged in for stage 2.

        Resident mode keeps both DiTs on the GPU, so stage 2 runs merged weights
        like the official two-stage pipelines instead of a per-layer dynamic LoRA;
        it needs the distilled LoRA and no user-provided stage-1 LoRA
        """
        return (
            self.mode == "resident"
            and self.pipeline._distilled_lora_path is not None
            and self.pipeline._stage1_lora_path is None
        )

    def initialize(self) -> None:
        if self.mode == "original":
            # maybe merge the fixed stage-1 distilled LoRA into the base once so phase switches skip per-request
            # merge/unmerge.
            self.pipeline._maybe_merge_stage1_distilled_into_base(self.server_args)
            return
        if not self.should_use_premerged:
            return
        self.pipeline._initialize_premerged_stage2_transformer(self.server_args)
        self._strategy.initialize()

    def enter_phase(self, phase: str) -> bool:
        """Switch active two-stage DiT with minimal transfer/sync overhead."""
        if not self.should_use_premerged:
            return False
        if phase == self._active_phase:
            return True
        return self._strategy.enter_phase(phase)

    def _sync_refinement_stage_transformer(self, phase: str) -> None:
        """Keep stage-2 refinement bound to the expected DiT for current phase."""
        refinement_stage = self.pipeline.get_stage("LTX2RefinementStage")
        if refinement_stage is None:
            return
        target_name = "transformer_2" if phase == "stage2" else "transformer"
        target_transformer = self.pipeline.get_module(target_name)
        if target_transformer is not None:
            refinement_stage.transformer = target_transformer


class LTX2TwoStagePipeline(_BaseLTX2Pipeline):
    pipeline_name = "LTX2TwoStagePipeline"
    # The built-in stage LoRA establishes the DiT's runtime representation.
    # Preserve that initialization path, then let post-load placement tune it.
    preload_residency_excluded_components = frozenset(("transformer", "transformer_2"))
    # stage 2 mounts its own distilled LoRA
    supports_request_lora = False
    STAGE_2_DISTILLED_SIGMA_VALUES = list(_SHARED_STAGE_2_DISTILLED_SIGMA_VALUES)
    STAGE_1_DISTILLED_LORA_STRENGTH = 0.0
    STAGE_2_DISTILLED_LORA_STRENGTH = 1.0
    STAGE_1_DENOISING_SAMPLER_NAME = "euler"
    STAGE_2_DENOISING_SAMPLER_NAME = "euler"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._ltx2_residency = LTX2TwoStageResidencyController(self, self.server_args)
        self._use_premerged_stage2_transformer = (
            self._ltx2_residency.should_use_premerged
        )
        self._ltx2_residency.initialize()
        if self._use_premerged_stage2_transformer:
            self.component_residency_strategies["transformer"] = (
                self._ltx2_residency.strategy
            )
            self.component_residency_strategies["transformer_2"] = (
                self._ltx2_residency.strategy
            )

    def additional_component_weight_sources(
        self, server_args: ServerArgs
    ) -> list[ComponentWeightSource]:
        server_args.component_paths = _resolve_ltx2_two_stage_component_paths(
            self.model_path, server_args.component_paths
        )
        sources = []
        for component_name in ("spatial_upsampler", "distilled_lora"):
            component_path = server_args.component_paths.get(component_name)
            if component_path:
                sources.append(
                    ComponentWeightSource(
                        component_name=component_name,
                        component_model_path=component_path,
                        target_element_size=(
                            resolve_component_precision(server_args, component_name)
                            or resolve_component_precision(server_args, "transformer")
                        ).itemsize,
                    )
                )

        if (
            server_args.ltx2_two_stage_device_mode == "resident"
            and self._should_merge_stage2_distilled_lora(server_args)
            and server_args.lora_path is None
        ):
            sources.append(
                ComponentWeightSource(
                    component_name="transformer_2",
                    component_model_path=self._resolve_component_path(
                        server_args, "transformer", "transformer"
                    ),
                    target_element_size=resolve_component_precision(
                        server_args, "transformer_2"
                    ).itemsize,
                    supports_fsdp_loading=True,
                )
            )
        return sources

    @staticmethod
    def _should_merge_stage2_distilled_lora(server_args: ServerArgs) -> bool:
        return is_ltx23_native_variant(
            server_args.pipeline_config.vae_config.arch_config
        )

    def _should_merge_lora_for_phase(self, phase: str) -> bool:
        if phase == "stage2" and self._ltx2_residency.mode == "original":
            # original mode reuses one DiT for both phases; dynamic LoRA avoids
            # request-time merge/unmerge without keeping another DiT resident
            return False
        return self._should_merge_stage2_distilled_lora(self.server_args)

    def initialize_pipeline(self, server_args: ServerArgs):
        super().initialize_pipeline(server_args)
        server_args.component_paths = _resolve_ltx2_two_stage_component_paths(
            self.model_path, server_args.component_paths
        )

        upsampler_path = server_args.component_paths.get("spatial_upsampler")
        if not upsampler_path:
            raise ValueError(
                f"{self.pipeline_name} requires --spatial-upsampler-path "
                "(component_paths['spatial_upsampler'])."
            )
        module, memory_usage = PipelineComponentLoader.load_component(
            component_name="spatial_upsampler",
            component_model_path=upsampler_path,
            transformers_or_diffusers="diffusers",
            server_args=server_args,
        )
        self.modules["spatial_upsampler"] = module
        self.memory_usages["spatial_upsampler"] = memory_usage

        # LTX-2 / 2.3 merge a distilled LoRA per stage; LTX-2.5's transformer
        # is already distilled, so the LoRA is optional there.
        distilled_lora_path = server_args.component_paths.get("distilled_lora")
        if not distilled_lora_path and not self._transformer_is_predistilled(
            server_args
        ):
            raise ValueError(
                f"{self.pipeline_name} requires --distilled-lora-path "
                "(component_paths['distilled_lora'])."
            )
        self._distilled_lora_path = distilled_lora_path
        self._stage1_lora_path = server_args.lora_path
        self._stage1_lora_scale = float(server_args.lora_scale)
        self._active_lora_signature = None
        self._use_premerged_stage2_transformer = False
        # set when original mode merges stage-1 distilled LoRA into the DiT base
        # once at init (see _maybe_merge_stage1_distilled_into_base).
        self._stage1_distilled_in_base = False
        self._stage1_distilled_base_strength: float | None = None

    @staticmethod
    def _transformer_is_predistilled(server_args: ServerArgs) -> bool:
        """Whether the checkpoint's own transformer is already distilled.

        True for LTX-2.5, whose `model_index.json` points at the distilled DiT
        and which pins the distilled sigma schedule rather than shipping a LoRA.
        """
        return bool(server_args.pipeline_config.default_sigmas)

    def _initialize_premerged_stage2_transformer(self, server_args: ServerArgs) -> None:
        transformer_path = self._resolve_component_path(
            server_args, "transformer", "transformer"
        )
        module, memory_usage = PipelineComponentLoader.load_component(
            component_name="transformer_2",
            component_model_path=transformer_path,
            transformers_or_diffusers="diffusers",
            server_args=server_args,
        )
        self.modules["transformer_2"] = module
        self.memory_usages["transformer_2"] = memory_usage

        # Reuse the canonical LoRA path used by legacy switching to reduce
        # precision drift against original two-stage behavior.
        self.set_lora(
            lora_nickname="ltx2_stage2_distilled",
            lora_path=self._distilled_lora_path,
            target="transformer_2",
            strength=self.STAGE_2_DISTILLED_LORA_STRENGTH,
            merge_weights=True,
        )

    def _can_merge_stage1_distilled_into_base(self, server_args: ServerArgs) -> bool:
        """Whether original mode can merge stage-1 distilled LoRA into the base once.

        For a fixed non-zero stage-1 strength (HQ only), we merge it into the base once and run
        stage 2 as a dynamic delta. Requires native LTX-2.3, no user stage-1
        LoRA, plain (non-FSDP/DTensor, unquantized) weights.
        """
        return (
            self._ltx2_residency.mode == "original"
            and self._should_merge_stage2_distilled_lora(server_args)
            and self._stage1_lora_path is None
            and float(self.STAGE_1_DISTILLED_LORA_STRENGTH) != 0.0
            and not server_args.should_use_fsdp_for_component("transformer")
            and server_args.quantization is None
        )

    def _maybe_merge_stage1_distilled_into_base(self, server_args: ServerArgs) -> None:
        """Merge stage-1 distilled LoRA into the single DiT base once at init.

        Stage 1 then runs on the base; stage 2 adds a dynamic delta of
        ``stage2 - stage1`` strength on top. No per-request merge/unmerge.
        """
        self._stage1_distilled_in_base = False
        self._stage1_distilled_base_strength = None
        if not self._can_merge_stage1_distilled_into_base(server_args):
            return

        strength = float(self.STAGE_1_DISTILLED_LORA_STRENGTH)
        # Canonical merge path (handles offload/TP), then commit it as the base.
        self.set_lora(
            lora_nickname="ltx2_stage1_distilled",
            lora_path=self._distilled_lora_path,
            target="transformer",
            strength=strength,
            merge_weights=True,
        )
        if self._uses_dtensor_weights(self.lora_layers):
            # Unsupported layout; undo and fall back to per-request merge.
            self.deactivate_lora_weights(target="transformer")
            return

        for layer in self.lora_layers.values():
            layer.commit_merged_as_base()
        # Keep the adapter loaded for the stage-2 delta; clear merged bookkeeping.
        self.is_lora_merged["transformer"] = False
        self.cur_adapter_strength.pop("transformer", None)
        self.cur_adapter_config.pop("transformer", None)

        self._stage1_distilled_in_base = True
        self._stage1_distilled_base_strength = strength
        self._active_lora_signature = None
        logger.info(
            "Merged LTX-2 stage-1 distilled LoRA (strength=%.4f) into the DiT base; "
            "stage-2 uses a dynamic delta to avoid per-request merge/unmerge.",
            strength,
        )

    def _unmerge_stage1_distilled_from_base(self) -> None:
        """Restore the base weights and revert to per-request merging.

        Used when a request overrides the stage-1 strength away from the merged
        value. Subtracts the merged delta, then disables the optimization.
        """
        if not self._stage1_distilled_in_base:
            return
        self.set_lora(
            lora_nickname="ltx2_stage1_distilled",
            lora_path=self._distilled_lora_path,
            target="transformer",
            strength=-float(self._stage1_distilled_base_strength),
            merge_weights=True,
        )
        for layer in self.lora_layers.values():
            layer.commit_merged_as_base()
        self.is_lora_merged["transformer"] = False
        self.cur_adapter_strength.pop("transformer", None)
        self.cur_adapter_config.pop("transformer", None)
        self._stage1_distilled_in_base = False
        self._stage1_distilled_base_strength = None
        self._active_lora_signature = None
        logger.info("Restored LTX-2 base; reverting to per-request stage-1 merge.")

    def _switch_lora_phase_base_merged(
        self, phase: str, distilled_lora_strength: float
    ) -> bool:
        """Phase switch when stage-1 distilled is merged into the base, unmerge or apply dynamic lora

        Returns True if handled, False to fall back to the per-request path
        (after restoring the base).
        """
        if phase == "stage1":
            if distilled_lora_strength != self._stage1_distilled_base_strength:
                self._unmerge_stage1_distilled_from_base()
                return False
            # Base already holds stage-1 distilled; just drop the stage-2 delta.
            self.deactivate_lora_weights(target="transformer")
            return True
        if phase == "stage2":
            delta = distilled_lora_strength - float(
                self._stage1_distilled_base_strength
            )
            if delta == 0.0:
                self.deactivate_lora_weights(target="transformer")
                return True
            # Dynamic delta on the merged base (base + delta == stage-2 strength);
            # reuse the loaded adapter, so no reload/merge/unmerge.
            self.set_lora(
                lora_nickname="ltx2_stage1_distilled",
                lora_path=self._distilled_lora_path,
                target="transformer",
                strength=delta,
                merge_weights=False,
            )
            return True
        return False

    def should_skip_ltx2_lora_switch_stage(self) -> bool:
        # Nothing to switch when the DiT is already distilled (LTX-2.5): there
        # is no distilled LoRA, and both stages run the same weights.
        if self._distilled_lora_path is None:
            return True
        return (
            self._use_premerged_stage2_transformer
            and self._ltx2_residency.mode == "resident"
        )

    def _get_stage_distilled_lora_strength(
        self, phase: str, batch: Req | None
    ) -> float:
        if phase == "stage1":
            default_strength = self.STAGE_1_DISTILLED_LORA_STRENGTH
            extra_key = "ltx2_distilled_lora_strength_stage_1"
        elif phase == "stage2":
            default_strength = self.STAGE_2_DISTILLED_LORA_STRENGTH
            extra_key = "ltx2_distilled_lora_strength_stage_2"
        else:
            raise ValueError(f"Unknown LTX2 two-stage LoRA phase: {phase}")

        if batch is None:
            return float(default_strength)

        request_strength = batch.extra.get(extra_key)
        if request_strength is None:
            return float(default_strength)
        return float(request_strength)

    def _can_short_circuit_lora_switch(
        self, phase: str, batch: Req | None = None
    ) -> bool:
        distilled_lora_strength = self._get_stage_distilled_lora_strength(phase, batch)
        if phase == "stage1":
            return (
                self._use_premerged_stage2_transformer
                and self._stage1_lora_path is None
                and distilled_lora_strength == 0.0
            )
        if phase == "stage2":
            return (
                self._use_premerged_stage2_transformer
                and self._stage1_lora_path is None
                and distilled_lora_strength == self.STAGE_2_DISTILLED_LORA_STRENGTH
            )
        return False

    def _build_lora_switch_spec(
        self, phase: str, batch: Req | None = None
    ) -> tuple[list[str], list[str], list[float], list[str]]:
        distilled_lora_strength = self._get_stage_distilled_lora_strength(phase, batch)
        lora_nicknames: list[str] = []
        lora_paths: list[str] = []
        lora_strengths: list[float] = []
        lora_targets: list[str] = []

        if phase == "stage1":
            if self._stage1_lora_path:
                lora_nicknames.append("ltx2_stage1_base")
                lora_paths.append(self._stage1_lora_path)
                lora_strengths.append(self._stage1_lora_scale)
                lora_targets.append("transformer")
            if distilled_lora_strength != 0.0:
                lora_nicknames.append("ltx2_stage1_distilled")
                lora_paths.append(self._distilled_lora_path)
                lora_strengths.append(distilled_lora_strength)
                lora_targets.append("transformer")
        elif phase == "stage2":
            if self._stage1_lora_path:
                lora_nicknames.append("ltx2_stage1_base")
                lora_paths.append(self._stage1_lora_path)
                lora_strengths.append(self._stage1_lora_scale)
                lora_targets.append("transformer")
            if distilled_lora_strength != 0.0:
                lora_nicknames.append("ltx2_stage2_distilled")
                lora_paths.append(self._distilled_lora_path)
                lora_strengths.append(distilled_lora_strength)
                lora_targets.append("transformer")
        else:
            raise ValueError(f"Unknown LTX2 two-stage LoRA phase: {phase}")

        return lora_nicknames, lora_paths, lora_strengths, lora_targets

    def switch_lora_phase(self, phase: str, batch: Req | None = None) -> None:
        # A pre-distilled DiT has no LoRA to switch to and runs the same
        # weights in both stages. Guarding here covers every caller.
        if self._distilled_lora_path is None:
            return
        distilled_lora_strength = self._get_stage_distilled_lora_strength(phase, batch)
        phase_signature = (phase, distilled_lora_strength)
        if phase_signature == self._active_lora_signature:
            return

        if self._stage1_distilled_in_base:
            if self._switch_lora_phase_base_merged(phase, distilled_lora_strength):
                self._active_lora_signature = phase_signature
                return
            # Base was restored (stage-1 strength override); fall through to the
            # legacy per-request merge path below.

        if self._ltx2_residency.enter_phase(
            phase
        ) and self._can_short_circuit_lora_switch(phase, batch):
            self._active_lora_signature = phase_signature
            return

        lora_nicknames, lora_paths, lora_strengths, lora_targets = (
            self._build_lora_switch_spec(phase, batch)
        )
        if lora_nicknames:
            set_lora_kwargs = dict(
                lora_nickname=lora_nicknames,
                lora_path=lora_paths,
                target=lora_targets,
                strength=lora_strengths,
            )
            if phase == "stage2":
                # premerged modes keep official LTX-2.3 fused stage-2 LoRA; original
                # avoids single-DiT request-time merge/unmerge with dynamic LoRA
                set_lora_kwargs["merge_weights"] = self._should_merge_lora_for_phase(
                    phase
                )
            elif phase == "stage1" and self.pipeline_name == "LTX2TwoStageHQPipeline":
                # Official HQ also builds stage 1 with distilled LoRA fused.
                set_lora_kwargs["merge_weights"] = self._should_merge_lora_for_phase(
                    phase
                )
            self.set_lora(
                **set_lora_kwargs,
            )
        else:
            # Stage 1 must run on the base transformer weights. If stage 2 left the
            # distilled adapter active, stage 1 quality drifts away from the official
            # two-stage pipeline immediately.
            self.deactivate_lora_weights(target="transformer")

        self._active_lora_signature = phase_signature

    def create_pipeline_stages(self, server_args: ServerArgs):
        _add_ltx2_front_stages(self)
        self.add_stage(LTX2HalveResolutionStage())
        self.add_stage(
            LTX2LoRASwitchStage(pipeline=self, phase="stage1"),
        )
        _add_ltx2_stage1_generation_stages(
            self,
            denoising_sampler_name=self.STAGE_1_DENOISING_SAMPLER_NAME,
        )
        self.add_stages(
            [
                LTX2UpsampleStage(
                    spatial_upsampler=self.get_module("spatial_upsampler"),
                    vae=self.get_module("vae"),
                    audio_vae=self.get_module("audio_vae"),
                    pipeline=self,
                ),
                (
                    LTX2LoRASwitchStage(pipeline=self, phase="stage2"),
                    "ltx2_lora_switch_stage2",
                ),
                (
                    LTX2ImageEncodingStage(
                        vae=self.get_module("vae"),
                    ),
                    "ltx2_image_encoding_stage2",
                ),
                LTX2RefinementStage(
                    transformer=self.get_module("transformer"),
                    scheduler=self.get_module("scheduler"),
                    distilled_sigmas=self.STAGE_2_DISTILLED_SIGMA_VALUES,
                    vae=self.get_module("vae"),
                    audio_vae=self.get_module("audio_vae"),
                    pipeline=self,
                    sampler_name=self.STAGE_2_DENOISING_SAMPLER_NAME,
                ),
            ]
        )
        _add_ltx2_decoding_stage(self)


class LTX2TwoStageHQPipeline(LTX2TwoStagePipeline):
    pipeline_name = "LTX2TwoStageHQPipeline"
    pipeline_config_cls = LTX2PipelineConfig
    sampling_params_cls = LTX23HQSamplingParams
    STAGE_1_DISTILLED_LORA_STRENGTH = 0.25
    STAGE_2_DISTILLED_LORA_STRENGTH = 0.5
    STAGE_1_DENOISING_SAMPLER_NAME = "res2s"
    STAGE_2_DENOISING_SAMPLER_NAME = "res2s"


EntryClass = [LTX2Pipeline, LTX2TwoStagePipeline, LTX2TwoStageHQPipeline]
