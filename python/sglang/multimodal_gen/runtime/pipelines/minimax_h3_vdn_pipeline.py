# SPDX-License-Identifier: Apache-2.0
from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3_vdn import (
    VDNH3PipelineConfig,
)
from sglang.multimodal_gen.configs.sample.minimax_h3_vdn import VDNH3SamplingParams
from sglang.multimodal_gen.runtime.pipelines.minimax_h3_pipeline import (
    MiniMaxH3Pipeline,
)


class VDNH3Pipeline(MiniMaxH3Pipeline):
    """VDN-H3 on the MiniMax-H3 pipeline: the model overlay materializes a
    base-H3 layout (LoRAs prefused, linear branch attached), so only the DiT
    blocks' attention and its backend differ."""

    pipeline_name = "VDNH3Pipeline"
    default_model_subfolder = None
    # explicit --pipeline selection resolves the same contract as detection
    pipeline_config_cls = VDNH3PipelineConfig
    sampling_params_cls = VDNH3SamplingParams


EntryClass = [VDNH3Pipeline]
