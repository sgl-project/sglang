# SPDX-License-Identifier: Apache-2.0
"""Single-stage MAGI-2 audio-video generation with optional first frame and references."""

from sglang.multimodal_gen.configs.pipeline_configs.magi2 import Magi2BasePipelineConfig
from sglang.multimodal_gen.configs.sample.magi2 import Magi2BaseSamplingParams
from sglang.multimodal_gen.runtime.layers.lora.magi2_modality import (
    resolve_magi2_lora_target_modules,
)
from sglang.multimodal_gen.runtime.loader.checkpoints.magi2_base import (
    download_magi2_base_root,
    resolve_magi2_base_component_path,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_text import (
    Magi2BaseProcessorLoader,
    Magi2BaseTextLoader,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_vae import (
    Magi2BaseTurboLoader,
    Magi2BaseWanLoader,
    Magi2EarLoader,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_loader import (
    Magi2BaseDiTLoader,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    COMPONENT_OFFLOAD,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.strategies import (
    SnapshotOffloadStrategy,
    is_fsdp_managed_module,
)
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import LoRAPipeline
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_decoding import (
    Magi2BaseDecodingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_denoising import (
    Magi2BaseDenoisingStage,
    Magi2BasePreparationStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_encoding import (
    Magi2BaseTextEncodingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_references import (
    Magi2BaseReferenceStage,
)
from sglang.multimodal_gen.runtime.platforms import current_platform


class Magi2BasePipeline(LoRAPipeline, ComposedPipelineBase):
    pipeline_name = "Magi2BasePipeline"
    is_video_pipeline = True
    pipeline_config_cls = Magi2BasePipelineConfig
    sampling_params_cls = Magi2BaseSamplingParams

    component_loaders = {
        "tokenizer": Magi2BaseProcessorLoader,
        "text_encoder": Magi2BaseTextLoader,
        "vae": Magi2BaseWanLoader,
        "turbo_vae": Magi2BaseTurboLoader,
        "audio_vae": Magi2EarLoader,
        "transformer": Magi2BaseDiTLoader,
    }
    _required_config_modules = list(component_loaders)

    def _load_config(self):
        if not (
            self.server_args.component_paths.get("transformer")
            or self.server_args.component_weights_paths.get("transformer")
        ):
            self.model_path = download_magi2_base_root(
                self.model_path, revision=self.server_args.revision
            )
        return {
            "_class_name": self.pipeline_name,
            "_diffusers_version": "0.38.0",
            "tokenizer": ["transformers", "AutoProcessor"],
            "text_encoder": ["transformers", "Qwen3_5Model"],
            "vae": ["diffusers", "Magi2WanEncoder"],
            "turbo_vae": ["diffusers", "Magi2TurboVAE"],
            "audio_vae": ["diffusers", "Magi2EarVAE"],
            "transformer": ["diffusers", "Magi2BaseDiT"],
        }

    def _resolve_adapter_target_modules(self, nickname, target, candidate_modules):
        return resolve_magi2_lora_target_modules(
            self.lora_adapters[nickname], nickname, target, candidate_modules
        )

    def _resolve_component_path(self, server_args, module_name, load_module_name):
        del load_module_name
        return resolve_magi2_base_component_path(
            self.model_path, server_args, module_name
        )

    def create_pipeline_stages(self, server_args):
        if current_platform.is_npu() and not server_args.pin_cpu_memory:
            # Async swap-out can exhaust pinned host memory even with pinning
            # disabled. Layerwise offload already keeps its own CPU weights.
            for name in self.component_loaders:
                if (
                    name == "tokenizer"
                    or server_args.residency_mode(name) != COMPONENT_OFFLOAD
                ):
                    continue
                if not is_fsdp_managed_module(self.get_module(name)):
                    self.component_residency_strategies[name] = (
                        SnapshotOffloadStrategy()
                    )
        text_stage = Magi2BaseTextEncodingStage(
            text_encoder=self.get_module("text_encoder"),
            tokenizer=self.get_module("tokenizer"),
        )
        self.add_stage(
            Magi2BaseReferenceStage(
                vae=self.get_module("vae"),
                audio_vae=self.get_module("audio_vae"),
                stage2_prefetch_factory=text_stage.create_media_prefetcher,
            )
        )
        self.add_stage(text_stage)
        self.add_stage(Magi2BasePreparationStage())
        self.add_stage(
            Magi2BaseDenoisingStage(
                transformer=self.get_module("transformer"), pipeline=self
            )
        )
        self.add_stage(
            Magi2BaseDecodingStage(
                turbo_vae=self.get_module("turbo_vae"),
                audio_vae=self.get_module("audio_vae"),
            )
        )


EntryClass = Magi2BasePipeline
