# SPDX-License-Identifier: Apache-2.0
"""Unitree UnifoLM-WMA-0 policy and simulation pipeline (``unitreerobotics/UnifoLM-WMA-0-Dual``)."""

from __future__ import annotations

import time
from pathlib import Path

import torch

from sglang.multimodal_gen.configs.pipeline_configs.unifolm_wma import (
    UnifoLMWMAPipelineConfig,
)
from sglang.multimodal_gen.configs.sample.unifolm_wma import (
    SIMULATION_MODE,
    UnifoLMWMASamplingParams,
)
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
from sglang.multimodal_gen.runtime.loader.utils import get_memory_usage_of_component
from sglang.multimodal_gen.runtime.loader.weights.hub import maybe_download_model
from sglang.multimodal_gen.runtime.models.vlas.unifolm_wma_policy import (
    UnifoLMWMAPolicyModel,
)
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.unifolm_wma import (
    UnifoLMWMAConditioningStage,
    UnifoLMWMADecodingStage,
    UnifoLMWMADenoisingStage,
    UnifoLMWMAObservationStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.vla import (
    VLAActionPostprocessStage,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.vla.unifolm_wma.processor import UnifoLMWMAProcessor
from sglang.multimodal_gen.runtime.vla.unifolm_wma.sampler import sample_noise

logger = init_logger(__name__)

# Written by DeepSpeed fine-tuning, a few folders deep.
_DEEPSPEED_CHECKPOINT = "mp_rank_00_model_states.pt"
# The checkpoint has the CLIP weights but no tokenizer; this repository has both,
# so only the tokenizer's files are named.
_TOKENIZER_REPO = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
_TOKENIZER_FILES = [
    "vocab.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
]


def _checkpoint_file(folder: Path) -> Path:
    # Lightning ends the name of a folder that DeepSpeed wrote in .ckpt too.
    files = [path for path in folder.glob("*.ckpt") if path.is_file()]
    files += folder.rglob(_DEEPSPEED_CHECKPOINT)
    if len(files) != 1:
        raise ValueError(
            f"{folder} must hold exactly one checkpoint: a .ckpt file directly in it "
            f"or, in a local folder, one {_DEEPSPEED_CHECKPOINT} at any depth. "
            f"Found {sorted(str(path.relative_to(folder)) for path in files)}"
        )
    return files[0]


class UnifoLMWMAPipeline(ComposedPipelineBase):
    pipeline_name = "UnifoLMWMAPipeline"
    pipeline_config_cls = UnifoLMWMAPipelineConfig
    sampling_params_cls = UnifoLMWMASamplingParams
    _required_config_modules: list[str] = []

    def validate_disagg_role(self, role: RoleType) -> None:
        if role != RoleType.MONOLITHIC:
            raise ValueError("UnifoLMWMAPipeline supports same-process execution only")

    def load_modules(
        self,
        server_args: ServerArgs,
        loaded_modules: dict[str, torch.nn.Module] | None = None,
    ) -> dict[str, torch.nn.Module]:
        if loaded_modules is not None:
            return loaded_modules
        checkpoint_dir = maybe_download_model(
            self.model_path,
            allow_patterns=["*.ckpt"],
            revision=server_args.revision,
        )
        policy_model = UnifoLMWMAPolicyModel.from_pretrained(
            checkpoint_path=_checkpoint_file(Path(checkpoint_dir)),
            config=server_args.pipeline_config,
            device=get_local_torch_device(),
        )
        self.memory_usages["policy_model"] = get_memory_usage_of_component(policy_model)
        return {"policy_model": policy_model}

    def initialize_pipeline(self, server_args: ServerArgs) -> None:
        tokenizer_dir = maybe_download_model(
            server_args.component_paths.get("tokenizer", _TOKENIZER_REPO),
            allow_patterns=_TOKENIZER_FILES,
        )
        self._processor = UnifoLMWMAProcessor.from_tokenizer_dir(
            config=server_args.pipeline_config, tokenizer_dir=Path(tokenizer_dir)
        )
        if server_args.warmup_mode != "off":
            self._warmup(server_args.pipeline_config)

    def _warmup(self, config: UnifoLMWMAPipelineConfig) -> None:
        """One synthetic request, so the first robot request does not pay kernel selection.

        The server's synthetic warmup request covers visual generation only.
        """
        start = time.perf_counter()
        policy_model = self.get_module("policy_model")
        num_inference_steps = config.default_num_inference_steps
        inputs = self._processor.prepare(
            self._processor.synthetic_observation(), fps=config.default_fps
        )
        noise = sample_noise(
            seed=0, num_inference_steps=num_inference_steps, arch=config.arch
        )
        sample = policy_model.sample(
            policy_model.encode_conditioning(inputs, latent_noise=noise.latent),
            noise=noise,
            num_inference_steps=num_inference_steps,
        )
        if SIMULATION_MODE in config.action_modes:
            policy_model.decode_video(sample.video)
        # Waits for the device, so the logged time covers the whole request.
        sample.actions.cpu()
        logger.info("UnifoLM-WMA-0 warmup took %.2fs", time.perf_counter() - start)

    def create_pipeline_stages(self, server_args: ServerArgs):
        policy_model = self.get_module("policy_model")
        self.add_stage(
            UnifoLMWMAObservationStage(processor=self._processor),
            "unifolm_wma_observation",
        )
        self.add_stage(
            UnifoLMWMAConditioningStage(
                policy_model=policy_model, arch=server_args.pipeline_config.arch
            ),
            "unifolm_wma_conditioning",
        )
        self.add_stage(
            UnifoLMWMADenoisingStage(policy_model=policy_model),
            "unifolm_wma_denoise",
        )
        self.add_stage(
            UnifoLMWMADecodingStage(
                policy_model=policy_model, processor=self._processor
            ),
            "unifolm_wma_decode",
        )
        self.add_stage(VLAActionPostprocessStage(), "unifolm_wma_postprocess")


EntryClass = UnifoLMWMAPipeline
