# SPDX-License-Identifier: Apache-2.0
"""SANA-Robot-AR robot policy pipeline (``Efficient-Large-Model/SANA-Robot-AR-*``)."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import torch

from sglang.multimodal_gen.configs.pipeline_configs.sana_robot import (
    DEFAULT_TEXT_ENCODER_ID,
    DEFAULT_VAE_ID,
    SanaRobotPipelineConfig,
    release_weights,
    resolve_sana_robot_release,
)
from sglang.multimodal_gen.configs.sample.sana_robot import SanaRobotSamplingParams
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.loader.component_loaders.component_loader import (
    ComponentLoader,
)
from sglang.multimodal_gen.runtime.models.dits.sana_robot import SanaRobotTransformer
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.sana_robot import (
    SanaRobotPolicyStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.vla import (
    VLAActionPostprocessStage,
)
from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import maybe_download_model
from sglang.multimodal_gen.runtime.utils.precision import resolve_component_precision


class SanaRobotTransformerLoader(ComponentLoader):
    """Loads the transformer from the released ``.pth`` file (its ``state_dict_ema``)."""

    expected_library = "diffusers"

    def component_load_precision(self, server_args, component_name):
        return server_args.component_precisions.get(component_name)

    def load_customized(self, component_model_path, server_args, component_name):
        weights = release_weights(component_model_path)
        if weights is None:
            raise ValueError(
                f"{component_model_path} holds no released SANA-Robot-AR weights (one .pth file)"
            )
        checkpoint = torch.load(
            weights, map_location="cpu", weights_only=True, mmap=True
        )
        state = checkpoint.get("state_dict_ema", checkpoint)
        config = server_args.pipeline_config.dit_config
        with torch.device("meta"):
            model = SanaRobotTransformer(config)
        model.load_state_dict(state, strict=True, assign=True)
        model = model.to(dtype=resolve_component_precision(server_args, component_name))
        server_args.model_paths[component_name] = component_model_path
        return model.eval().requires_grad_(False)


class SanaRobotPipeline(ComposedPipelineBase):
    pipeline_name = "SanaRobotPipeline"
    pipeline_config_cls = SanaRobotPipelineConfig
    sampling_params_cls = SanaRobotSamplingParams
    _required_config_modules: ClassVar[list[str]] = [
        "text_encoder",
        "tokenizer",
        "vae",
        "transformer",
    ]
    component_loaders: ClassVar[dict[str, type[ComponentLoader]]] = {
        "transformer": SanaRobotTransformerLoader
    }

    def validate_disagg_role(self, role: RoleType) -> None:
        if role != RoleType.MONOLITHIC:
            raise ValueError("SanaRobotPipeline supports same-process execution only")

    def _load_config(self):
        self.model_path = str(
            resolve_sana_robot_release(
                self.model_path, revision=self.server_args.revision
            )
        )
        return {
            "_class_name": self.pipeline_name,
            "_diffusers_version": "0.37.0",
            "text_encoder": ["transformers", "Gemma2Model"],
            "tokenizer": ["transformers", "AutoTokenizer"],
            "vae": ["diffusers", "AutoencoderKLLTX2Video"],
            "transformer": ["diffusers", "SanaRobotTransformer"],
        }

    def _resolve_component_path(self, server_args, module_name, load_module_name):
        if module_name == "transformer":
            return self.model_path
        path = server_args.component_paths.get(module_name)
        if module_name == "vae":
            if path is None:
                root = maybe_download_model(DEFAULT_VAE_ID, allow_patterns=["vae/**"])
                return str(Path(root) / "vae")
            path = maybe_download_model(path)
            return (
                str(Path(path) / "vae")
                if (Path(path) / "vae" / "config.json").is_file()
                else path
            )
        if path is None:
            path = server_args.component_paths.get(
                "text_encoder", DEFAULT_TEXT_ENCODER_ID
            )
        return maybe_download_model(path)

    def create_pipeline_stages(self, server_args):
        self.add_stage(
            SanaRobotPolicyStage(
                config=server_args.pipeline_config,
                transformer=self.get_module("transformer"),
                vae=self.get_module("vae"),
                text_encoder=self.get_module("text_encoder"),
                tokenizer=self.get_module("tokenizer"),
                release=Path(self.model_path),
            ),
            "sana_robot_policy",
        )
        self.add_stage(VLAActionPostprocessStage(), "sana_robot_postprocess")


EntryClass = SanaRobotPipeline
