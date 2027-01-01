# SPDX-License-Identifier: Apache-2.0

from typing import Any

from sglang.srt.arg_groups.model_override_base import _register_for, resolving_view


def _is_supported_vila_config(hf_config: Any) -> bool:
    text_config = getattr(hf_config, "text_config", None)
    return (
        getattr(text_config, "hidden_size", None) == 2560
        and getattr(text_config, "num_hidden_layers", None) == 32
    )


@_register_for("LlavaLlamaModel")
def _vila_overrides(server_args: Any, hf_config: Any) -> dict:
    if not _is_supported_vila_config(hf_config):
        raise ValueError(
            "In-tree VILA support currently covers single-scale VILA1.5-3B only"
        )

    cfg = resolving_view(server_args)
    overrides = {}
    if cfg.chat_template is None:
        overrides["chat_template"] = "vicuna_v1.1"
    if cfg.quantization == "awq" and cfg.dtype == "auto":
        # The CUDA AWQ kernels at this SGLang revision accept FP16 activations,
        # while the VILA1.5-3B checkpoint config advertises BF16.
        overrides["dtype"] = "float16"
    if not cfg.skip_tokenizer_init and cfg.tokenizer_path == cfg.model_path:
        from sglang.srt.hf_transformers.common import (
            resolve_runai_obj_uri,
            resolve_vila_tokenizer_path,
        )

        overrides["tokenizer_path"] = resolve_vila_tokenizer_path(
            resolve_runai_obj_uri(cfg.model_path), cfg.revision
        )
    return overrides
