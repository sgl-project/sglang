# SPDX-License-Identifier: Apache-2.0

from typing import Any

from sglang.srt.arg_groups.model_override_base import _register_for, resolving_view


@_register_for("LlavaLlamaModel")
def _vila_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    overrides = {}
    if cfg.chat_template is None:
        overrides["chat_template"] = "vicuna_v1.1"
    if not cfg.skip_tokenizer_init and cfg.tokenizer_path == cfg.model_path:
        from sglang.srt.hf_transformers.common import (
            resolve_runai_obj_uri,
            resolve_vila_tokenizer_path,
        )

        overrides["tokenizer_path"] = resolve_vila_tokenizer_path(
            resolve_runai_obj_uri(cfg.model_path), cfg.revision
        )
    return overrides
