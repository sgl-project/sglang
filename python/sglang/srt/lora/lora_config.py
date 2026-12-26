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

import json
import logging
import os
import re
from typing import Dict, Iterable, Optional, Tuple, Union

from huggingface_hub import snapshot_download

logger = logging.getLogger(__name__)


def load_adapter_config(path: str) -> dict:
    if not os.path.isdir(path):
        path = snapshot_download(path, allow_patterns=["adapter_config.json"])
    with open(os.path.join(path, "adapter_config.json"), "r") as f:
        return json.load(f)


class LoRAConfig:
    def __init__(
        self,
        path: Optional[str] = None,
        config_dict: Optional[Dict] = None,
        added_tokens_config: Optional[Dict] = None,
        base_vocab_size: Optional[int] = None,
    ) -> None:
        self.path = path

        if config_dict is not None:
            self.hf_config = config_dict
            self.added_tokens_config = added_tokens_config
        else:
            self.hf_config = self.get_lora_config()
            self.added_tokens_config = self.get_added_tokens_config()

        self.target_modules = self.hf_config["target_modules"]
        self.r = self.hf_config["r"]
        self.lora_alpha = self.hf_config["lora_alpha"]
        self.use_dora = self.hf_config.get("use_dora", False)

        # Filter fake added tokens: tokens with ID < base_vocab_size are already
        # part of the base vocabulary and should not be treated as added tokens.
        # This commonly happens when added_tokens.json is copied from the base
        # model's tokenizer.
        if self.added_tokens_config and base_vocab_size is not None:
            self.added_tokens_config = {
                token: token_id
                for token, token_id in self.added_tokens_config.items()
                if token_id >= base_vocab_size
            }

        self.lora_added_tokens_size = (
            len(self.added_tokens_config) if self.added_tokens_config is not None else 0
        )

    @classmethod
    def from_dict(
        cls,
        config_dict: Dict,
        added_tokens_config: Optional[Dict] = None,
        base_vocab_size: Optional[int] = None,
    ) -> "LoRAConfig":
        return cls(
            config_dict=config_dict,
            added_tokens_config=added_tokens_config,
            base_vocab_size=base_vocab_size,
        )

    def get_lora_config(self, dummy=False):
        if dummy:
            raise NotImplementedError()
        return load_adapter_config(self.path)

    def get_added_tokens_config(self):
        """Load added tokens from the LoRA adapter if the file exists."""
        # Determine the weights directory
        if not os.path.isdir(self.path):
            weights_dir = snapshot_download(self.path, allow_patterns=["*.json"])
        else:
            weights_dir = self.path

        # Construct the path to added_tokens.json
        added_tokens_path = os.path.join(weights_dir, "added_tokens.json")

        # Return None if the file doesn't exist (optional for standard LoRA adapters)
        if not os.path.exists(added_tokens_path):
            return None

        # Load and return the added tokens
        try:
            with open(added_tokens_path, "r") as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse added_tokens.json: {e}")
            return None


# Preserve the parent because the leaf alone names an MLP projection.
PRESERVED_LORA_TARGET_NAMES = frozenset({"self_attn.gate_proj"})

DSV41_COMPRESSOR_LORA_NAMES = frozenset(
    {"compressor.wkv", "compressor.wgate", "compressor.wkv_gate"}
)
DSV41_MAIN_ATTN_LORA_NAMES = frozenset(
    f"self_attn.{leaf}" for leaf in ("wq_a", "wkv", "wq_b", "wo_a", "wo_b")
)
DSV41_ATTN_LORA_NAMES = DSV41_MAIN_ATTN_LORA_NAMES | DSV41_COMPRESSOR_LORA_NAMES


def is_dsv41_lora_config(config) -> bool:
    return getattr(config, "model_type", None) == "deepseek_v41"


MOE_LORA_PROJECTIONS = ("gate_proj", "up_proj", "down_proj", "gate_up_proj")

# Fused base projections and the PEFT names a regex selects them by.
_VIRTUAL_LORA_SUBMODULES = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
}


def is_routed_moe_lora_factor(name: str, ndim: int) -> bool:
    """Per-expert routed keys, or packed 3D factors outside the shared experts."""
    if ndim == 3 and "shared_experts." not in name:
        return True
    return re.search(r"(?:^|\.)experts\.", name) is not None


def get_lora_leaf_names(base_model) -> set[str]:
    if base_model is None:
        return set()
    should_apply = getattr(base_model, "should_apply_lora", None)
    return {
        name.rsplit(".", 1)[-1]
        for name, _ in base_model.named_modules()
        if should_apply is None or should_apply(name)
    }


def _model_has_standalone_targets(base_model) -> Tuple[bool, bool]:
    leaves = get_lora_leaf_names(base_model)
    return (
        "q_proj" in leaves and "qkv_proj" not in leaves,
        "kv_a_proj_with_mqa" in leaves and "fused_qkv_a_proj_with_mqa" not in leaves,
    )


def resolve_regex_target_modules(pattern: str, base_model) -> set[str]:
    """Match a PEFT regex ``target_modules`` string against ``base_model``."""
    from sglang.srt.layers.linear import LinearBase
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )
    from sglang.srt.lora.layers import unwrap_lora_layer

    regex = re.compile(pattern)
    should_apply = getattr(base_model, "should_apply_lora", None)
    matched_raw: set[str] = set()

    # PEFT full-matches the module name.
    def _matches(mod_name: str) -> bool:
        return bool(
            regex.fullmatch(mod_name)
            or regex.fullmatch(mod_name.removeprefix("language_model."))
        )

    for name, module in base_model.named_modules():
        if "base_layer" in name.split("."):
            continue
        unwrapped = unwrap_lora_layer(module)
        if isinstance(unwrapped, VocabParallelEmbedding):
            # named_modules omits the lm_head alias of tied embeddings.
            if getattr(base_model, "lm_head", None) is module and _matches("lm_head"):
                matched_raw.add("lm_head")
            if _matches(name):
                matched_raw.add(
                    "lm_head"
                    if isinstance(unwrapped, ParallelLMHead)
                    else "embed_tokens"
                )
            continue
        if should_apply is not None and not should_apply(name):
            continue
        if isinstance(unwrapped, FusedMoE):
            for proj in MOE_LORA_PROJECTIONS:
                if _matches(f"{name}.{proj}") or any(
                    _matches(f"{name}.{expert_id}.{proj}")
                    for expert_id in range(unwrapped.num_experts)
                ):
                    matched_raw.add(proj)
            continue
        if not isinstance(unwrapped, LinearBase):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if _matches(name):
            qualified = ".".join(name.split(".")[-2:])
            matched_raw.add(
                qualified if qualified in PRESERVED_LORA_TARGET_NAMES else leaf
            )
        elif leaf in _VIRTUAL_LORA_SUBMODULES:
            prefix = name.rsplit(".", 1)[0]
            for virtual in _VIRTUAL_LORA_SUBMODULES[leaf]:
                if _matches(f"{prefix}.{virtual}"):
                    matched_raw.add(virtual)

    return get_normalized_target_modules(
        matched_raw, getattr(base_model, "config", None), base_model=base_model
    )


def get_normalized_target_modules(
    target_modules: Union[str, Iterable[str]],
    base_hf_config=None,
    *,
    base_model=None,
) -> set[str]:
    """
    Mapping a list of target module name to names of the normalized LoRA weights.
    Handles both base module names (e.g., "gate_proj") and prefixed module names (e.g., "feed_forward.gate_proj").

    On DeepSeek-V4.1, the bare or Miles-qualified attention names refer to
    the main projections, including wq_b which otherwise denotes the indexer.
    Name compressor.wkv and compressor.wgate explicitly to target compressed KV.

    The attention gate must be named "self_attn.gate_proj"; bare "gate_proj"
    maps only to the MLP/MoE gate_up_proj.

    Also handles PEFT shorthand strings like "all-linear" or "all" by returning
    {"all"} as a sentinel value, and PEFT regex strings when ``base_model`` is
    provided.
    """
    # Handle PEFT shorthand strings — return {"all"} as sentinel.
    # Callers can resolve to concrete names via auto_detect_lora_target_modules().
    if isinstance(target_modules, str):
        if target_modules in ["all", "all-linear"]:
            return {"all"}
        # V4.1 selects attention fusion before the module tree exists.
        if is_dsv41_lora_config(base_hf_config):
            raise ValueError(
                "DeepSeek-V4.1 requires a list of LoRA targets or 'all-linear' "
                "instead of a target_modules regex."
            )
        if base_model is not None:
            resolved = resolve_regex_target_modules(target_modules, base_model)
            if resolved:
                return resolved
            raise ValueError(
                f"LoRA target_modules regex {target_modules!r} matched no supported modules"
            )
        raise ValueError(
            "Only 'all' or 'all-linear' can be used as the string for target module"
        )

    standalone_q, standalone_kv_a = _model_has_standalone_targets(base_model)
    params_mapping = {
        "q_proj": "q_proj" if standalone_q else "qkv_proj",
        "k_proj": "qkv_proj",
        "v_proj": "qkv_proj",
        "gate_proj": "gate_up_proj",
        "up_proj": "gate_up_proj",
        "out_proj": "out_proj",
        "embed_tokens": "embed_tokens",
        "vocab_emb": "embed_tokens",
        "embeddings": "embed_tokens",
        "word_embeddings": "embed_tokens",
        "lm_head": "lm_head",
        "output": "lm_head",
        "unembed_tokens": "lm_head",
        "q_a_proj": "fused_qkv_a_proj_with_mqa",
        "kv_a_proj_with_mqa": (
            "kv_a_proj_with_mqa" if standalone_kv_a else "fused_qkv_a_proj_with_mqa"
        ),
        # DSA indexer projections are qualified with their parent module name
        # because the bare leaf names collide with unrelated modules in other
        # models (e.g. DeepSeek-V4 attention `wq_b`, Pixtral vision `wk`).
        "wq_b": "indexer.wq_b",
        "wk": "indexer.wk",
        "weights_proj": "indexer.weights_proj",
    }

    result = set()
    dsv41 = is_dsv41_lora_config(base_hf_config)
    for name in target_modules:
        parts = name.split(".")
        base_name = parts[-1]
        qualified_name = ".".join(parts[-2:])
        if dsv41 and qualified_name in DSV41_COMPRESSOR_LORA_NAMES:
            # C1 has only wkv. C2 can pack the two projections into wkv_gate.
            result.update((qualified_name, "compressor.wkv_gate"))
            continue
        if dsv41 and f"self_attn.{base_name}" in DSV41_MAIN_ATTN_LORA_NAMES:
            # Only the main attention projections. The indexer and compressor
            # reuse wq_b and wkv, respectively.
            if len(parts) > 1 and parts[-2] not in ("attn", "self_attn"):
                raise ValueError(f"Unsupported DeepSeek-V4.1 LoRA target: {name}")
            result.add(f"self_attn.{base_name}")
            continue
        if qualified_name in PRESERVED_LORA_TARGET_NAMES:
            result.add(qualified_name)
            continue
        normalized_name = params_mapping.get(base_name, base_name)
        result.add(normalized_name)
    return result
