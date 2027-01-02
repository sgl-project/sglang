# SPDX-License-Identifier: Apache-2.0
"""Served FLUX.3 Image Klein package pipeline."""

import torch

from sglang.multimodal_gen.configs.models.vaes.flux3_image import Flux3ImageVAEConfig
from sglang.multimodal_gen.configs.pipeline_configs.flux3_image import (
    Flux3ImagePipelineConfig,
    Flux3ImageSamplingParams,
)
from sglang.multimodal_gen.runtime.disaggregation.deployment.plan import StageSpec
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
from sglang.multimodal_gen.runtime.layers.linear import LinearBase
from sglang.multimodal_gen.runtime.layers.quantization.flux3_prims_ts import (
    Flux3PrimsTsMethodMixin,
    flux3_prims_ts_supports_lora,
)
from sglang.multimodal_gen.runtime.loader.utils import (
    get_memory_usage_of_component,
    load_model_state_dict,
)
from sglang.multimodal_gen.runtime.loader.weight_utils import load_safetensors_file
from sglang.multimodal_gen.runtime.models.encoders.flux3_text_encoder import (
    Flux3TextEncoder,
)
from sglang.multimodal_gen.runtime.models.vaes.flux3_image_vae import Flux3ImageVAE
from sglang.multimodal_gen.runtime.pipelines.flux3_image_weights import (
    flux3_image_dit_config_from_package,
    load_flux3_image_dit,
    resolve_flux3_image_package_quant_config,
)
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import LoRAPipeline
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.flux3_image import (
    Flux3ImageConditionEncodeStage,
    Flux3ImageDecodeStage,
    Flux3ImageDenoiseStage,
    Flux3ImagePostprocessStage,
    Flux3ImageTextEncodeStage,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.precision import precision_to_dtype

logger = init_logger(__name__)


class Flux3ImagePipeline(LoRAPipeline, ComposedPipelineBase):
    pipeline_name = "Flux3ImagePipeline"
    supports_model_checksum = False
    pipeline_config_cls = Flux3ImagePipelineConfig
    sampling_params_cls = Flux3ImageSamplingParams
    _required_config_modules: list[str] = []
    stage_specs = (
        StageSpec(
            "flux3_text_encode",
            outputs=("extra.flux3_text",),
            components=("text_encoder",),
            after=(),
        ),
        StageSpec(
            "flux3_condition_encode",
            outputs=("extra.flux3_condition", "extra.flux3_crop", "width", "height"),
            components=("vae",),
            after=(),
        ),
        StageSpec(
            "flux3_denoise",
            inputs=("extra.flux3_text", "extra.flux3_condition", "width", "height"),
            outputs=("latents", "latent_ids"),
            components=("transformer",),
            after=(),
        ),
        StageSpec(
            "flux3_decode",
            inputs=("latents", "latent_ids"),
            outputs=("output",),
            components=("vae",),
        ),
        StageSpec(
            "flux3_postprocess",
            inputs=("output", "extra.flux3_crop"),
            outputs=("output", "result.output"),
        ),
    )

    def _needs_component(self, server_args, component, *affinities):
        if self.deployment_plan is not None:
            return (
                component
                in self.deployment_plan.roles[server_args.stage_role].components
            )
        return any(server_args.disagg_role.includes_stage(role) for role in affinities)

    def validate_disagg_role(self, role: RoleType) -> None:
        if role not in (RoleType.PROMPT_ENCODER, RoleType.IMAGE_ENCODER):
            super().validate_disagg_role(role)

    def _reject_lora_on_packed_weights(self) -> None:
        super()._reject_lora_on_packed_weights()
        if "transformer" not in self.modules or flux3_prims_ts_supports_lora():
            return
        for layer in self.get_module("transformer").modules():
            if (
                isinstance(layer, LinearBase)
                and isinstance(layer.quant_method, Flux3PrimsTsMethodMixin)
                and layer.quant_method.prims_ts_role is not None
            ):
                raise ValueError(
                    "Dynamic LoRA cannot wrap PrimsTS-prepared FLUX.3 weights: the "
                    "installed FlashInfer cannot add a LoRA delta to PrimsTS GEMMs. "
                    "Start with --lora-path to load the generic quantized layout."
                )

    def load_modules(self, server_args: ServerArgs, loaded_modules=None) -> dict:
        package = server_args.pipeline_config.flux3_package
        if loaded_modules is not None:
            return loaded_modules

        if server_args.quantization is not None:
            raise ValueError(
                "FLUX.3 Klein quantization is selected by --model-variant; "
                "do not also set --quantization"
            )

        device = get_local_torch_device()
        modules = {}
        if self._needs_component(server_args, "transformer", RoleType.DENOISER):
            modules["transformer"] = self._load_transformer(
                server_args, package, device
            )
        if self._needs_component(
            server_args, "vae", RoleType.IMAGE_ENCODER, RoleType.DECODER
        ):
            vae_device = (
                torch.device("cpu")
                if server_args.should_start_component_on_cpu("vae")
                else device
            )
            with torch.device("meta"):
                vae_config = Flux3ImageVAEConfig(
                    use_parallel_decode=bool(server_args.pipeline_config.vae_sp)
                )
                vae = Flux3ImageVAE(vae_config).to(
                    dtype=precision_to_dtype(package.config.vae.dtype)
                )
            load_model_state_dict(
                vae, load_safetensors_file(package.vae, device=vae_device), assign=True
            )
            modules["vae"] = vae
        if self._needs_component(server_args, "text_encoder", RoleType.PROMPT_ENCODER):
            modules["text_encoder"] = self._load_text_encoder(
                server_args, package, device
            )
        for name, module in modules.items():
            module.requires_grad_(False).eval()
            self.memory_usages[name] = get_memory_usage_of_component(module)
        return modules

    def _load_transformer(self, server_args, package, device):
        quant_config = resolve_flux3_image_package_quant_config(package)
        enable_prims_ts = (
            server_args.lora_path is None or flux3_prims_ts_supports_lora()
        )
        if not enable_prims_ts and quant_config is not None:
            logger.info(
                "FLUX.3 PrimsTS is disabled because the installed FlashInfer "
                "cannot add a dynamic LoRA delta in its GEMM epilogue."
            )
        return load_flux3_image_dit(
            str(package.weights),
            flux3_image_dit_config_from_package(package),
            device,
            quant_config=quant_config,
            enable_prims_ts=enable_prims_ts,
            server_args=server_args,
        )

    def _load_text_encoder(self, server_args, package, device):
        pipeline_config: Flux3ImagePipelineConfig = server_args.pipeline_config
        text_config = package.config.text_encoder
        text_device = (
            torch.device("cpu")
            if server_args.should_start_component_on_cpu("text_encoder")
            else device
        )
        return Flux3TextEncoder(
            str(package.text_encoder),
            output_layers=tuple(text_config.layers),
            pad_multiple=text_config.pad_multiple,
            max_length=text_config.max_tokens,
            dtype=precision_to_dtype(text_config.dtype),
            tokenizer_spec=str(package.tokenizer),
            weight_only_fp8=pipeline_config.flux3_text_encoder_fp8,
            compile_language_model=pipeline_config.flux3_compile_text_encoder,
        ).to(text_device)

    def create_pipeline_stages(self, server_args: ServerArgs) -> None:
        package_config = server_args.pipeline_config.flux3_package.config
        self.add_stage_factory(
            RoleType.PROMPT_ENCODER,
            lambda: Flux3ImageTextEncodeStage(
                text_encoder=self.get_module("text_encoder"),
                package_config=package_config,
            ),
            "flux3_text_encode",
        )
        self.add_stage_factory(
            RoleType.IMAGE_ENCODER,
            lambda: Flux3ImageConditionEncodeStage(
                vae=self.get_module("vae"),
                package_config=package_config,
            ),
            "flux3_condition_encode",
        )
        self.add_stage_factory(
            RoleType.DENOISER,
            lambda: Flux3ImageDenoiseStage(
                transformer=self.get_module("transformer"),
                package_config=package_config,
            ),
            "flux3_denoise",
        )
        separate = self.deployment_plan is not None
        self.add_stage_factory(
            RoleType.DECODER,
            lambda: Flux3ImageDecodeStage(
                vae=self.get_module("vae"),
                package_config=package_config,
                separate_postprocess=separate,
            ),
            "flux3_decode",
        )
        if separate:
            self.add_stage_factory(
                RoleType.DECODER, Flux3ImagePostprocessStage, "flux3_postprocess"
            )


EntryClass = Flux3ImagePipeline
