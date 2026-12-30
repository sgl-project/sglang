from typing import ClassVar

from sglang.srt.configs.draft_model_config import register_draft_model_config
from sglang.srt.configs.qwen3_5 import (
    Qwen3_5MoeConfig,
    Qwen3_5MoeTextConfig,
    Qwen3_5MoeVisionConfig,
    configure_qwen3_5_draft,
)


class InternS2MobiusVisionConfig(Qwen3_5MoeVisionConfig):
    model_type = "interns2_mobius"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class InternS2MobiusTextConfig(Qwen3_5MoeTextConfig):
    model_type = "interns2_mobius_text"

    def __init__(self, **kwargs):
        layer_types = kwargs.get("layer_types")
        if "dtype" not in kwargs and "torch_dtype" not in kwargs:
            kwargs["dtype"] = "bfloat16"
        super().__init__(**kwargs)
        # The local Qwen3NextConfig currently consumes layer_types without
        # retaining it. Mobius checkpoints provide the authoritative per-layer
        # schedule, so keep it verbatim rather than regenerating it.
        if layer_types is not None:
            self.layer_types = layer_types
        if not hasattr(self, "num_blocks"):
            self.num_blocks = 4


class InternS2MobiusConfig(Qwen3_5MoeConfig):
    model_type = "interns2_mobius"
    sub_configs: ClassVar = {
        "vision_config": InternS2MobiusVisionConfig,
        "text_config": InternS2MobiusTextConfig,
    }

    def __init__(self, text_config=None, vision_config=None, **kwargs):
        if "dtype" not in kwargs and "torch_dtype" not in kwargs:
            kwargs["dtype"] = "bfloat16"

        if isinstance(text_config, dict):
            text_config = dict(text_config)
            if "dtype" not in text_config and "torch_dtype" not in text_config:
                text_config["dtype"] = "bfloat16"

        super().__init__(
            text_config=text_config,
            vision_config=vision_config,
            **kwargs,
        )


def _configure_interns2_mobius_draft(model_config) -> None:
    # The target owns 2,560 experts through four shared physical banks, while
    # its bundled MTP layer is an ordinary Qwen3.5 MoE layer with the
    # checkpoint-declared smaller expert set.
    model_config.hf_text_config.model_type = "qwen3_5_moe_text"
    model_config.hf_text_config.num_experts = (
        model_config.hf_text_config.mtp_num_experts
    )
    model_config.hf_text_config.num_experts_per_tok = (
        model_config.hf_text_config.mtp_num_experts_per_tok
    )
    configure_qwen3_5_draft(model_config)


register_draft_model_config(
    "InternS2MobiusForConditionalGeneration", _configure_interns2_mobius_draft
)
