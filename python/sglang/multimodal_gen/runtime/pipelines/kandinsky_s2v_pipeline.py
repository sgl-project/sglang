# SPDX-License-Identifier: Apache-2.0
"""Kandinsky S2V 1.0 distilled: an avatar video from a reference frame and a speech track.

Routed by modular_model_index.json ``_class_name == "KandinskyS2VDistilledModularPipeline"``.
The transformer, the VAE and the pi-Flow scheduler are native. Qwen2.5-Omni and
CLIP load as their transformers classes: the Thinker has no native implementation,
and the native CLIP is not bit-exact with Diffusers' (fused QKV, SRT attention)."""

from __future__ import annotations

import transformers

from sglang.multimodal_gen.configs.pipeline_configs.kandinsky_s2v import (
    KandinskyS2VPipelineConfig,
)
from sglang.multimodal_gen.configs.sample.kandinsky_s2v import (
    KandinskyS2VDistilledSamplingParams,
)
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.loader.component_loaders.component_loader import (
    ComponentLoader,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.kandinsky_s2v import (
    KandinskyS2VConditioningStage,
    KandinskyS2VDecodingStage,
    KandinskyS2VDenoisingStage,
    KandinskyS2VInputValidationStage,
    KandinskyS2VReferenceEncodingStage,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.precision import precision_to_dtype


class KandinskyS2VOmniThinker(
    transformers.Qwen2_5OmniThinkerForConditionalGeneration,
    LayerwiseOffloadableModuleMixin,
):
    """The transformers Thinker, with its repeated blocks open to layerwise offload."""

    layerwise_offload_dit_group_enabled = False
    layer_names = ["model.layers", "audio_tower.layers", "visual.blocks"]


class KandinskyS2VCLIPTextModel(
    transformers.CLIPTextModel, LayerwiseOffloadableModuleMixin
):
    layerwise_offload_dit_group_enabled = False
    layer_names = ["encoder.layers"]


class _TransformersEncoderLoader(ComponentLoader):
    """Loads an encoder as its transformers class, in the configured precision.

    Pipeline-local: an empty component_names keeps it out of the shared registry."""

    component_names = []
    expected_library = "transformers"
    model_cls: type[transformers.PreTrainedModel]
    precision_index = 0

    def load_customized(
        self, component_model_path: str, server_args: ServerArgs, component_name: str
    ):
        dtype = precision_to_dtype(
            server_args.pipeline_config.text_encoder_precisions[self.precision_index],
            "text_encoder_precisions",
        )
        return self.model_cls.from_pretrained(
            component_model_path, revision=server_args.revision, dtype=dtype
        ).eval()


class KandinskyS2VOmniLoader(_TransformersEncoderLoader):
    model_cls = KandinskyS2VOmniThinker
    precision_index = 0


class KandinskyS2VClipLoader(_TransformersEncoderLoader):
    model_cls = KandinskyS2VCLIPTextModel
    precision_index = 1


class KandinskyS2VDistilledPipeline(ComposedPipelineBase):
    pipeline_name = "KandinskyS2VDistilledModularPipeline"
    is_video_pipeline = True
    pipeline_config_cls = KandinskyS2VPipelineConfig
    sampling_params_cls = KandinskyS2VDistilledSamplingParams

    _required_config_modules = [
        "scheduler",
        "text_encoder",
        "text_encoder_2",
        "tokenizer",
        "tokenizer_2",
        "transformer",
        "vae",
    ]
    component_loaders = {
        "text_encoder": KandinskyS2VOmniLoader,
        "text_encoder_2": KandinskyS2VClipLoader,
    }

    def validate_disagg_role(self, role: RoleType) -> None:
        if role != RoleType.MONOLITHIC:
            raise ValueError(
                "KandinskyS2VDistilledPipeline only supports monolithic deployment; "
                f"disaggregation role {role.value!r} is not supported"
            )

    def create_pipeline_stages(self, server_args: ServerArgs) -> None:
        # The decoder's fused GroupNorm+SiLU already follows the request's
        # quality level; the reference encode must too, so that quality="exact"
        # reproduces Diffusers bit for bit.
        self.get_module("vae").gate_encoder_group_norm_fast_path()
        self.add_stage(
            stage_name="input_validation_stage",
            stage=KandinskyS2VInputValidationStage(),
        )
        self.add_stage(
            stage_name="conditioning_stage",
            stage=KandinskyS2VConditioningStage(
                text_encoder=self.get_module("text_encoder"),
                tokenizer=self.get_module("tokenizer"),
                text_encoder_2=self.get_module("text_encoder_2"),
                tokenizer_2=self.get_module("tokenizer_2"),
            ),
        )
        self.add_stage(
            stage_name="reference_encoding_stage",
            stage=KandinskyS2VReferenceEncodingStage(vae=self.get_module("vae")),
        )
        self.add_stage(
            stage_name="denoising_stage",
            stage=KandinskyS2VDenoisingStage(
                transformer=self.get_module("transformer"),
                scheduler=self.get_module("scheduler"),
            ),
        )
        self.add_stage(
            stage_name="decoding_stage",
            stage=KandinskyS2VDecodingStage(vae=self.get_module("vae")),
        )


EntryClass = [KandinskyS2VDistilledPipeline]
