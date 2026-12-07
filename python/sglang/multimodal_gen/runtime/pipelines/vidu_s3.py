# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from typing import ClassVar

from sglang.multimodal_gen.configs.pipeline_configs.vidu_s3 import (
    ViduS3PipelineConfig,
    fold_text_encoder,
)
from sglang.multimodal_gen.configs.sample.vidu_s3 import ViduS3SamplingParams
from sglang.multimodal_gen.runtime.distributed import get_replica_group
from sglang.multimodal_gen.runtime.loader.component_loaders.vidu_s3_loader import (
    ViduS3AudioLoader,
    ViduS3TextLoader,
    ViduS3TransformerLoader,
    ViduS3VAELoader,
)
from sglang.multimodal_gen.runtime.loader.vidu_s3_weights import (
    ViduS3Checkpoint,
    download_vidu_s3_snapshot,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_residency_strategies import (
    ComponentResidencyStrategy,
)
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3.conditioning import (
    ViduS3AudioEncodingStage,
    ViduS3MediaStage,
    ViduS3TextEncodingStage,
    ViduS3VisualEncodingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3.denoising import (
    ViduS3BackboneStage,
    ViduS3RefineDecodeStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3.realtime import (
    bind_vidu_worker_state,
)
from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import (
    prepare_diffusers_component_path_for_loading,
)


class ViduS3Pipeline(ComposedPipelineBase):
    pipeline_name = "ViduS3Pipeline"
    is_video_pipeline = True
    pipeline_config_cls = ViduS3PipelineConfig
    sampling_params_cls = ViduS3SamplingParams
    _required_config_modules: ClassVar = [
        "tokenizer",
        "text_encoder",
        "vae",
        "transformer",
        "transformer_2",
        "audio_encoder",
        "audio_vae",
    ]
    component_loaders: ClassVar = {
        "text_encoder": ViduS3TextLoader,
        "vae": ViduS3VAELoader,
        "transformer": ViduS3TransformerLoader,
        "transformer_2": ViduS3TransformerLoader,
        "audio_encoder": ViduS3AudioLoader,
        "audio_vae": ViduS3AudioLoader,
    }

    def forward(self, batch, server_args):
        if batch.session is None:
            return super().forward(batch, server_args)
        # Bind the worker's original session before a conditioning stage
        # broadcasts the rank-zero request to the other ranks.
        with bind_vidu_worker_state(batch.session):
            return super().forward(batch, server_args)

    def _load_config(self):
        variant = self.server_args.model_variant
        overrides = self.server_args.component_paths
        if not Path(self.model_path).is_dir():
            self.model_path = download_vidu_s3_snapshot(
                self.model_path, variant, self.server_args.revision, overrides
            )

        def override(name):
            if name in overrides:
                return Path(
                    prepare_diffusers_component_path_for_loading(overrides[name])
                )
            return None

        self.snapshot = ViduS3Checkpoint.from_snapshot(
            Path(self.model_path),
            variant,
            backbone=override("transformer"),
            refiner=override("transformer_2"),
        )
        conditioning_rank = get_replica_group().rank_in_group == 0
        text_rank = conditioning_rank or fold_text_encoder(self.server_args)
        # The small audio encoders run on every rank so the audio stage needs
        # no broadcast of the request (and its realtime session state).
        avatar = self.snapshot.task == "avatar"
        return {
            "_class_name": self.pipeline_name,
            "_diffusers_version": None,
            "tokenizer": ["transformers", "AutoTokenizer"] if text_rank else None,
            "text_encoder": ["transformers", "T5GemmaEncoderModel"]
            if text_rank
            else None,
            "vae": ["diffusers", "ViduS3VideoCodec"],
            "transformer": [
                "diffusers",
                "ViduS3MoEBackbone"
                if self.snapshot.variant == "pro"
                else "ViduS3DenseBackbone",
            ],
            "transformer_2": ["diffusers", "ViduS3DenseRefiner"],
            "audio_encoder": ["transformers", "Wav2Vec2Model"] if avatar else None,
            "audio_vae": ["diffusers", "DacAudioVAE"] if avatar else None,
        }

    def _resolve_component_path(self, server_args, module_name, load_module_name):
        root = Path(self.model_path)
        if module_name in ("transformer", "transformer_2"):
            return str(
                self.snapshot.backbone
                if module_name == "transformer"
                else self.snapshot.refiner
            )
        if module_name in server_args.component_paths:
            return super()._resolve_component_path(
                server_args, module_name, load_module_name
            )
        if module_name in ("text_encoder", "tokenizer", "audio_encoder"):
            local, hf = (
                ("wav2vec", "facebook/wav2vec2-base-960h")
                if module_name == "audio_encoder"
                else ("text_encoder", "google/t5gemma-9b-9b-prefixlm-it")
            )
            path = root / "local" / local
            if path.is_dir():
                return str(path)
            if module_name == "audio_encoder":
                # The Hub repo also carries PyTorch and TensorFlow copies of
                # the same weights; fetch only what Wav2Vec2Model loads.
                from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import (
                    maybe_download_model,
                )

                return maybe_download_model(
                    hf,
                    allow_patterns=["*.json", "model.safetensors"],
                )
            return prepare_diffusers_component_path_for_loading(hf)
        return str(
            {
                "vae": root,
                "audio_vae": root / "audio_vae",
            }[module_name]
        )

    def create_pipeline_stages(self, server_args):
        avatar = self.snapshot.task == "avatar"
        fold_text = fold_text_encoder(server_args)
        # Preserve the native conditioning placement unless explicitly overridden.
        pinned_components = ("audio_encoder", "audio_vae") + (
            () if fold_text else ("text_encoder",)
        )
        for name in pinned_components:
            if (
                name in self.modules
                and server_args.explicit_residency_mode(name) is None
                and not server_args.should_configure_layerwise_offload_for_lazy_component(
                    name
                )
            ):
                self.component_residency_strategies[name] = ComponentResidencyStrategy()
        self.add_stage(ViduS3TextEncodingStage(self.modules, fold_text))
        if avatar:
            self.add_stage(ViduS3AudioEncodingStage(self.modules))
        self.add_stage(ViduS3MediaStage(self.modules))
        self.add_stage(ViduS3VisualEncodingStage(self.modules["vae"], avatar))
        self.add_stage(ViduS3BackboneStage(self.modules["transformer"], avatar))
        self.add_stage(
            ViduS3RefineDecodeStage(
                self.modules["transformer_2"], self.modules["vae"], avatar
            )
        )


EntryClass = ViduS3Pipeline
