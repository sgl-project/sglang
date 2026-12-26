# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from typing import ClassVar

from sglang.multimodal_gen.configs.pipeline_configs.pi05 import Pi05PipelineConfig


@dataclass
class FineARTVLAConfig(Pi05PipelineConfig):
    """Single-worker FineART subtask prediction and normalized action chunks."""

    enable_subtask_decoding: ClassVar[bool] = True
    enable_prefix_cuda_graph: bool = False
    enable_action_cuda_graph: bool = False
    fast_skip_tokens: int = 128

    @staticmethod
    def add_pipeline_cli_args(parser):
        parser.add_argument(
            "--fineart-tokenizer",
            dest="tokenizer_name",
            default=None,
            help="PaliGemma tokenizer directory or Hugging Face model ID",
        )

    def load_checkpoint_config(self, payload):
        if payload.get("type") != "fineart_vla":
            raise ValueError("Expected a FineART-VLA checkpoint")
        super().load_checkpoint_config(payload)
        self.fast_skip_tokens = int(payload.get("fast_skip_tokens", 128))

    def supports_dynamic_batching(self):
        return False

    def supports_native_grouped_requests(self):
        return False

    def supports_openpi_endpoint(self):
        return False


def register():
    from sglang.multimodal_gen.configs.sample.pi05 import Pi05SamplingParams
    from sglang.multimodal_gen.registry import register_configs

    register_configs(
        sampling_param_cls=Pi05SamplingParams,
        pipeline_config_cls=FineARTVLAConfig,
        hf_model_paths=[
            "lerobot/fineart_vla_base",
            "lerobot/FineART-VLA-subtask-midtrained",
        ],
        model_detectors=[lambda name: "fineart_vla" in name.lower().replace("-", "_")],
    )
