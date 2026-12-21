"""SGLang's native pipeline for the published Kandinsky ImageSR 2.0 bundle."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from safetensors import safe_open

from sglang.multimodal_gen.configs.models.vaes.base import (
    should_use_spatial_shard_parallel_decode,
)
from sglang.multimodal_gen.configs.pipeline_configs.kandinsky_image_sr import (
    IMAGE_SR_LATENT_SCALE,
    IMAGE_SR_PIPELINE_NAME,
    KandinskyImageSRPipelineConfig,
)
from sglang.multimodal_gen.configs.sample.kandinsky_image_sr import (
    BAKED_TIMESTEPS,
    CREATIVITY_TIMESTEPS,
    DEFAULT_CREATIVITY,
    TIMESTEP_TOLERANCE,
    KandinskyImageSRSamplingParams,
)
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.loader.component_loaders.component_loader import (
    ComponentLoader,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.transformer_loader import (
    TransformerLoader,
)
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.kandinsky_image_sr import (
    IMAGE_SR_TILE_OVERLAP,
    IMAGE_SR_TILE_SIZE,
    KandinskyImageSRStage,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import (
    maybe_download_model,
    verify_model_config_and_directory,
)
from sglang.multimodal_gen.runtime.utils.precision import resolve_component_precision

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.models.vaes.autoencoder import AutoencoderKL

_TRANSFORMER_ARCHITECTURE = "KandinskyImageSRBakedTransformer3DModel"
_TRANSFORMER_LIBRARY = "kandinsky_image_sr"
_ROPE_SCALE = (1.0, 1.0, 1.0)


def _configure_tiled_vae(vae: AutoencoderKL, output_tile_size: int) -> None:
    """Set VAE tiling thresholds below the baked ImageSR tile size."""
    if should_use_spatial_shard_parallel_decode(vae.config):
        raise ValueError(
            "Kandinsky ImageSR cannot combine --vae-tiling with spatial_shard VAE decode"
        )
    vae.tile_sample_min_size = output_tile_size // 2
    vae.tile_latent_min_size = (
        vae.tile_sample_min_size // vae.config.arch_config.vae_scale_factor
    )
    vae.enable_tiling()


def _validate_flash_weights(
    quant: Any, files: list[str], config: dict[str, Any]
) -> None:
    """Match the embedded model configuration before loading packed linear weights."""
    key = "kandinsky-imagesr.transformer_config"
    if quant.get_name() == "gguf":
        from gguf import GGUFReader

        reader = GGUFReader(quant.gguf_file)
        field = reader.get_field(key)
        stored = field.contents() if field is not None else None
        architecture = reader.get_field("general.architecture")
        if architecture is None or architecture.contents() != "kandinsky-imagesr":
            raise ValueError("Expected a Kandinsky ImageSR GGUF transformer")
    elif (
        quant.get_name() in ("convrot_int8", "kitchen_w4a8")
        and len(files) == 1
        and quant.layer_markers
    ):
        with safe_open(files[0], framework="pt", device="cpu") as state:
            stored = (state.metadata() or {}).get(key)
    else:
        raise ValueError(
            "ImageSR Flash supports GGUF and serialized INT8 or W4A8 ConvRot weights"
        )
    if not stored or json.loads(stored) != {
        k: v for k, v in config.items() if not k.startswith("_")
    }:
        raise ValueError(
            "Transformer weights do not match the ImageSR Flash configuration"
        )


class _ImageSRTransformerLoader(TransformerLoader):
    component_names: ClassVar[list[str]] = []
    expected_library = _TRANSFORMER_LIBRARY
    strict_checkpoint_keys = True

    def load_state_dict_model(
        self,
        model_cls: type[torch.nn.Module],
        init_params: dict[str, Any],
        weight_files: list[str],
        server_args: ServerArgs,
        component_name: str,
        dtype: torch.dtype,
        **kwargs: Any,
    ) -> torch.nn.Module:
        if model_cls.__name__ != _TRANSFORMER_ARCHITECTURE:
            raise ValueError(
                f"ImageSR requires {_TRANSFORMER_ARCHITECTURE}, got {model_cls.__name__}"
            )
        quant = init_params.get("quant_config")
        if quant is not None:
            if init_params["config"].arch_config.flash_layout is None:
                raise ValueError(
                    "Quantized ImageSR weights require the Flash base model"
                )
            _validate_flash_weights(quant, weight_files, init_params["hf_config"])
        elif not weight_files:
            raise ValueError("ImageSR transformer weights are required")
        return super().load_state_dict_model(
            model_cls,
            init_params,
            weight_files,
            server_args,
            component_name,
            dtype,
            **kwargs,
        )


class KandinskyImageSRPipeline(ComposedPipelineBase):
    pipeline_name = IMAGE_SR_PIPELINE_NAME
    pipeline_config_cls = KandinskyImageSRPipelineConfig
    sampling_params_cls = KandinskyImageSRSamplingParams
    _required_config_modules: ClassVar[list[str]] = ["transformer", "vae"]
    component_loaders: ClassVar[dict[str, type[ComponentLoader]]] = {
        "transformer": _ImageSRTransformerLoader,
    }

    def validate_disagg_role(self, role: RoleType) -> None:
        """Keep tile encode, correction and decode on one worker group."""
        if role != RoleType.MONOLITHIC:
            raise ValueError("Kandinsky ImageSR requires monolithic deployment")

    def _load_config(self) -> dict[str, Any]:
        if self.server_args.enable_cfg_parallel:
            raise ValueError("Kandinsky ImageSR has no CFG branches to parallelize")
        if (
            self.server_args.disable_autocast
            or resolve_component_precision(self.server_args, "transformer")
            != torch.bfloat16
        ):
            raise ValueError("Kandinsky ImageSR requires BF16 transformer autocast")
        if self.server_args.model_subfolder is None:
            override = self.server_args.transformer_weights_path
            patterns = ["model_index.json", "transformer/*", "vae/*"]
            if override:
                patterns = [
                    "model_index.json",
                    "transformer/config.json",
                    "vae/config.json",
                    "vae/diffusion_pytorch_model.safetensors",
                ]
            self.model_path = maybe_download_model(
                self.model_path,
                allow_patterns=patterns,
                force_diffusers_model=not override,
                revision=self.server_args.revision,
            )
            model_index = verify_model_config_and_directory(self.model_path)
        else:
            model_index = super()._load_config()
        self._validate_bundle_config(model_index)
        return model_index

    @staticmethod
    def _validate_bundle_config(model_index: dict[str, Any]) -> None:
        if model_index.get("transformer") != [
            _TRANSFORMER_LIBRARY,
            _TRANSFORMER_ARCHITECTURE,
        ]:
            raise ValueError(
                f"ImageSR model_index.json must declare {_TRANSFORMER_LIBRARY}.{_TRANSFORMER_ARCHITECTURE}"
            )
        if model_index.get("vae") != ["diffusers", "AutoencoderKL"]:
            raise ValueError(
                "ImageSR model_index.json must declare diffusers.AutoencoderKL"
            )
        if tuple(model_index.get("upscale_factors", ())) != tuple(CREATIVITY_TIMESTEPS):
            raise ValueError(
                "ImageSR model_index.json must support upscale factors 1, 2 and 4"
            )
        if (
            model_index.get("tile_size") != IMAGE_SR_TILE_SIZE
            or model_index.get("overlap") != IMAGE_SR_TILE_OVERLAP
        ):
            raise ValueError(
                "ImageSR requires 1024-pixel output tiles and 0.25 overlap"
            )
        if tuple(model_index.get("scale_factor", ())) != _ROPE_SCALE:
            raise ValueError("ImageSR requires unit RoPE scale on all axes")
        default_timesteps = model_index.get("one_step_t_by_factor", {})
        if any(
            float(default_timesteps.get(str(factor), float("nan")))
            != values[DEFAULT_CREATIVITY]
            for factor, values in CREATIVITY_TIMESTEPS.items()
        ):
            raise ValueError(
                "ImageSR model_index.json does not match the calibrated default timesteps"
            )

    def create_pipeline_stages(self, server_args: ServerArgs) -> None:
        vae, transformer = self.get_module("vae"), self.get_module("transformer")
        arch = server_args.pipeline_config.vae_config.arch_config
        if arch.scaling_factor != IMAGE_SR_LATENT_SCALE:
            raise ValueError("The ImageSR Flux VAE requires scaling_factor=0.3611")
        if (
            arch.latent_channels != transformer.in_visual_dim
            or arch.vae_scale_factor * transformer.baked_latent_size
            != IMAGE_SR_TILE_SIZE
        ):
            raise ValueError("ImageSR transformer and VAE latent geometry do not match")
        if len(transformer.baked_timesteps) != len(BAKED_TIMESTEPS) or any(
            not abs(a - b) <= TIMESTEP_TOLERANCE
            for a, b in zip(
                sorted(transformer.baked_timesteps), BAKED_TIMESTEPS, strict=True
            )
        ):
            raise ValueError(
                "ImageSR transformer checkpoint is missing the calibrated baked timestep table"
            )
        if server_args.pipeline_config.vae_tiling:
            _configure_tiled_vae(vae, IMAGE_SR_TILE_SIZE)
        self.add_stage(
            stage_name="image_sr_stage",
            stage=KandinskyImageSRStage(vae, transformer),
        )


EntryClass = [KandinskyImageSRPipeline]
