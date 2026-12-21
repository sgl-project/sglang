# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0
# ==============================================================================
"""HunyuanVideo-1.5 breakable CUDA graph (BCG) prompt handling."""

from __future__ import annotations

from typing import Any

from sglang.multimodal_gen.runtime.breakable_cuda_graph import (
    prompt_padding as bcg_utils,
)


def is_hunyuanvideo15_transformer(current_model: Any, call_kwargs: dict) -> bool:
    return bcg_utils.transformer_class_name_matches(
        current_model, "hunyuanvideo15transformer3dmodel"
    )


def keep_hunyuanvideo15_prompt(
    call_kwargs: dict, current_model: Any, buckets: tuple[int, ...]
) -> dict:
    """Pass the prompt through unpadded.

    The pipeline hands the DiT only the valid text rows and the DiT attends to
    every row it receives, so bucket padding would join the attention. Each
    prompt length is its own graph signature; an uncaptured one runs eager.
    """
    return call_kwargs


bcg_utils.register_prompt_padder(
    is_hunyuanvideo15_transformer, keep_hunyuanvideo15_prompt
)
