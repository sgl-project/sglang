# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""Models whose prompt length is part of the graph signature."""

from typing import Any

from sglang.multimodal_gen.runtime.breakable_cuda_graph.prompt_padding import (
    keep_prompt_shape,
    register_prompt_padder,
    transformer_class_name_matches,
)


def _requires_exact_shape(current_model: Any, call_kwargs: dict) -> bool:
    # HunyuanVideo attends every text row; Ming derives image RoPE offsets
    # from the caption length. Neither can accept extra rows.
    if transformer_class_name_matches(
        current_model, "hunyuanvideo15transformer3dmodel"
    ):
        return True
    if transformer_class_name_matches(current_model, "mingimage"):
        return True
    # LongCat's unmasked joint sequence includes a variable VL prefix for edits
    return (
        "encoder_hidden_states" in call_kwargs
        and "txt_ids" in call_kwargs
        and transformer_class_name_matches(current_model, "longcatimage")
    )


register_prompt_padder(_requires_exact_shape, keep_prompt_shape)
