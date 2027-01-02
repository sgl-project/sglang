# SPDX-License-Identifier: Apache-2.0
"""NVIDIA Isaac GR00T N1.7 action policy pipeline (``nvidia/GR00T-N1.7-*``)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import torch

from sglang.multimodal_gen.configs.pipeline_configs.gr00t_n1d7 import (
    Gr00tN1d7PipelineConfig,
)
from sglang.multimodal_gen.configs.sample.gr00t_n1d7 import Gr00tN1d7SamplingParams
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
from sglang.multimodal_gen.runtime.loader.utils import get_memory_usage_of_component
from sglang.multimodal_gen.runtime.loader.weights.hub import maybe_download_model
from sglang.multimodal_gen.runtime.models.vlas.gr00t_n1d7_policy import (
    Gr00tN1d7PolicyModel,
)
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.gr00t_n1d7 import (
    Gr00tActionDecodingStage,
    Gr00tActionDenoisingStage,
    Gr00tBackboneStage,
    Gr00tObservationStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.vla import (
    VLAActionPostprocessStage,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.vla.gr00t_n1d7.processor import Gr00tN1d7Processor

logger = init_logger(__name__)

_CHECKPOINT_PATTERNS = [
    "config.json",
    "processor_config.json",
    "embodiment_id.json",
    "statistics.json",
    "model*.safetensors",
]
# The checkpoint carries the backbone weights; its base repo is read only for
# the model config, tokenizer and image processor.
_BACKBONE_PATTERNS = ["*.json", "*.txt"]


class Gr00tN1d7Pipeline(ComposedPipelineBase):
    pipeline_name = "Gr00tN1d7Pipeline"
    pipeline_config_cls = Gr00tN1d7PipelineConfig
    sampling_params_cls = Gr00tN1d7SamplingParams
    _required_config_modules: list[str] = []

    def validate_disagg_role(self, role: RoleType) -> None:
        if role != RoleType.MONOLITHIC:
            raise ValueError("Gr00tN1d7Pipeline supports same-process execution only")

    def _checkpoint_dir(self, server_args: ServerArgs) -> Path:
        return Path(
            maybe_download_model(
                self.model_path,
                force_diffusers_model=False,
                allow_patterns=_CHECKPOINT_PATTERNS,
                revision=server_args.revision,
            )
        )

    @staticmethod
    def _backbone_dir(server_args: ServerArgs) -> Path:
        """``--component-paths.backbone``, or the base VLM repo the checkpoint names."""
        config: Gr00tN1d7PipelineConfig = server_args.pipeline_config
        spec = server_args.component_paths.get("backbone") or config.backbone_model_name
        if os.path.exists(spec):
            return Path(spec)
        return Path(
            maybe_download_model(
                spec,
                force_diffusers_model=False,
                allow_patterns=_BACKBONE_PATTERNS,
            )
        )

    def load_modules(
        self,
        server_args: ServerArgs,
        loaded_modules: dict[str, torch.nn.Module] | None = None,
    ) -> dict[str, torch.nn.Module]:
        if loaded_modules is not None:
            return loaded_modules
        policy_model = Gr00tN1d7PolicyModel.from_pretrained(
            checkpoint_dir=self._checkpoint_dir(server_args),
            backbone_dir=self._backbone_dir(server_args),
            config=server_args.pipeline_config,
            device=get_local_torch_device(),
            # Graphs bake in weight addresses, so they need resident weights.
            use_cuda_graph=server_args.pipeline_config.enable_cuda_graph
            and not server_args.should_start_component_on_cpu("policy_model"),
        )
        self.memory_usages["policy_model"] = get_memory_usage_of_component(policy_model)
        return {"policy_model": policy_model}

    def initialize_pipeline(self, server_args: ServerArgs) -> None:
        self._processor = Gr00tN1d7Processor.from_checkpoint(
            config=server_args.pipeline_config,
            checkpoint_dir=self._checkpoint_dir(server_args),
            backbone_dir=self._backbone_dir(server_args),
        )
        if server_args.warmup_mode != "off":
            self._warmup(server_args.pipeline_config)

    def _warmup(self, config: Gr00tN1d7PipelineConfig) -> None:
        """One synthetic forward, so the first robot request does not pay kernel selection.

        The server's synthetic warmup request covers visual generation only.
        """
        start = time.perf_counter()
        policy_model = self.get_module("policy_model")
        inputs = self._processor.prepare(
            self._processor.synthetic_observation(config.default_embodiment_tag)
        )
        policy_model.sample_actions(
            inputs=inputs,
            backbone=policy_model.encode_backbone(inputs),
            noise=policy_model.sample_noise(seed=0),
            num_inference_steps=config.default_num_inference_steps,
        )
        logger.info("GR00T N1.7 warmup took %.2fs", time.perf_counter() - start)

    def create_pipeline_stages(self, server_args: ServerArgs):
        policy_model = self.get_module("policy_model")
        self.add_stage(
            Gr00tObservationStage(processor=self._processor), "gr00t_observation"
        )
        self.add_stage(Gr00tBackboneStage(policy_model=policy_model), "gr00t_backbone")
        self.add_stage(
            Gr00tActionDenoisingStage(policy_model=policy_model),
            "gr00t_action_denoise",
        )
        self.add_stage(
            Gr00tActionDecodingStage(processor=self._processor), "gr00t_action_decode"
        )
        self.add_stage(VLAActionPostprocessStage(), "gr00t_postprocess")


EntryClass = Gr00tN1d7Pipeline
