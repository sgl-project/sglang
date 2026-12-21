# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Hugging Face Transformers utilities.

This package provides HF Transformers helpers, split into submodules
(common, config, tokenizer, processor, mistral_utils).  Compatibility
monkey-patches live in the sibling ``sglang.srt.utils.hf_transformers_patches``
module and are applied when this package is imported, before anything here
loads a config, tokenizer, or processor.
All public symbols are re-exported here for convenience.
"""

import importlib as _importlib

_HF_PATCHES_APPLIED = False


def _ensure_hf_patches() -> None:
    global _HF_PATCHES_APPLIED
    if _HF_PATCHES_APPLIED:
        return
    from sglang.srt.utils.hf_transformers_patches import apply_all_hf_patches

    apply_all_hf_patches()
    _HF_PATCHES_APPLIED = True


_LAZY_EXPORTS = {
    "apply_all_hf_patches": ("sglang.srt.utils.hf_transformers_patches", "apply_all_hf_patches"),
    "normalize_rope_scaling_compat": ("sglang.srt.utils.hf_transformers_patches", "normalize_rope_scaling_compat"),
    "CONTEXT_LENGTH_KEYS": (".common", "CONTEXT_LENGTH_KEYS"),
    "AutoConfig": (".common", "AutoConfig"),
    "attach_additional_stop_token_ids": (".common", "attach_additional_stop_token_ids"),
    "check_gguf_file": (".common", "check_gguf_file"),
    "download_from_hf": (".common", "download_from_hf"),
    "get_context_length": (".common", "get_context_length"),
    "get_generation_config": (".common", "get_generation_config"),
    "get_hf_text_config": (".common", "get_hf_text_config"),
    "get_rope_config": (".common", "get_rope_config"),
    "get_tokenizer_from_processor": (".common", "get_tokenizer_from_processor"),
    "resolve_hf_gguf_reference": (".common", "resolve_hf_gguf_reference"),
    "get_config": (".config", "get_config"),
    "get_processor": (".processor", "get_processor"),
    "_fix_added_tokens_encoding": (".tokenizer", "_fix_added_tokens_encoding"),
    "_fix_v5_add_bos_eos_token": (".tokenizer", "_fix_v5_add_bos_eos_token"),
    "get_tokenizer": (".tokenizer", "get_tokenizer"),
}


def __getattr__(name: str):
    spec = _LAZY_EXPORTS.get(name)
    if spec is not None:
        _ensure_hf_patches()
        mod_name, attr = spec
        mod = _importlib.import_module(mod_name, __name__)
        value = getattr(mod, attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))

__all__ = [
    "AutoConfig",
    "CONTEXT_LENGTH_KEYS",
    "_fix_added_tokens_encoding",
    "_fix_v5_add_bos_eos_token",
    "attach_additional_stop_token_ids",
    "check_gguf_file",
    "resolve_hf_gguf_reference",
    "download_from_hf",
    "get_config",
    "get_context_length",
    "get_generation_config",
    "get_hf_text_config",
    "get_processor",
    "get_rope_config",
    "get_tokenizer",
    "get_tokenizer_from_processor",
    "normalize_rope_scaling_compat",
]
