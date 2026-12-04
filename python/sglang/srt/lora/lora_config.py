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
from typing import Dict, Iterable, Optional, Union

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


# Fused LoRA modules loaded member by member: each adapter projection fills its own slot of
# the fused buffer, sliced by the wrapper of the fused layer; untrained members stay zero.
LORA_FUSED_MEMBERS = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
    "fused_qkv_a_proj_with_mqa": ("q_a_proj", "kv_a_proj_with_mqa"),
    "qkvr": ("wq_du", "wk_dv", "wv_dv", "wr_du"),
}
LORA_FUSED_MEMBER_SLOTS = {
    member: (fused, slot)
    for fused, members in LORA_FUSED_MEMBERS.items()
    for slot, member in enumerate(members)
}


def get_normalized_target_modules(
    target_modules: Union[str, Iterable[str]],
    base_hf_config=None,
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
    {"all"} as a sentinel value.  Callers that need a concrete module set
    should use :func:`auto_detect_lora_target_modules` to resolve the shorthand
    against the loaded base model.
    """
    # Handle PEFT shorthand strings — return {"all"} as sentinel.
    # Callers can resolve to concrete names via auto_detect_lora_target_modules().
    if isinstance(target_modules, str):
        if target_modules not in ["all", "all-linear"]:
            raise ValueError(
                "Only 'all' or 'all-linear' can be used as the string for target module"
            )
        return {"all"}

    params_mapping = {
        **{member: fused for member, (fused, _) in LORA_FUSED_MEMBER_SLOTS.items()},
        "in_proj_q": "in_proj_qkvz",
        "in_proj_k": "in_proj_qkvz",
        "in_proj_v": "in_proj_qkvz",
        "in_proj_qkv": "in_proj_qkvz",
        "in_proj_z": "in_proj_qkvz",
        "in_proj_b": "in_proj_ba",
        "in_proj_a": "in_proj_ba",
        "out_proj": "out_proj",
        "embed_tokens": "embed_tokens",
        "vocab_emb": "embed_tokens",
        "embeddings": "embed_tokens",
        "word_embeddings": "embed_tokens",
        "lm_head": "lm_head",
        "output": "lm_head",
        "unembed_tokens": "lm_head",
        # DSA indexer projections are qualified with their parent module name
        # because the bare leaf names collide with unrelated modules in other
        # models (e.g. DeepSeek-V4 attention `wq_b`, Pixtral vision `wk`).
        "wq_b": "indexer.wq_b",
        "wk": "indexer.wk",
        "weights_proj": "indexer.weights_proj",
    }

    has_moe = _model_has_moe(base_model)
    result = set()
    dsv41 = is_dsv41_lora_config(base_hf_config)
    for name in target_modules:
        routed = _matches_routed_experts(name)
        # Models may fuse adapter projections differently from the common HF layout.
        if base_model is not None and hasattr(
            base_model, "get_lora_target_module_name"
        ):
            name = base_model.get_lora_target_module_name(name)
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
        # A bare DSA leaf means the indexer's. Under another parent it is that
        # parent's own projection (DeepSeek-V4's attn.wq_b).
        parent, _, base_name = name.rpartition(".")
        if (
            params_mapping.get(base_name) == f"indexer.{base_name}"
            and parent
            and not parent.endswith("indexer")
        ):
            result.add(base_name)
            continue
        normalized_name = params_mapping.get(base_name, base_name)
        result.add(normalized_name)
        if normalized_name in ("gate_up_proj_moe", "down_proj_moe"):
            result.add(normalized_name.removesuffix("_moe"))
        elif routed and has_moe and normalized_name in ("gate_up_proj", "down_proj"):
            # Routed experts carry their own target modules,
            # so shared-expert or dense MLP targets do not wrap them.
            result.add(f"{normalized_name}_moe")
    return result


def _model_has_moe(base_model) -> bool:
    if base_model is None or not hasattr(base_model, "named_modules"):
        return True
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

    return any(isinstance(module, FusedMoE) for _, module in base_model.named_modules())


def _matches_routed_experts(name: str) -> bool:
    parents = [
        part for part in name.split(".")[:-1] if part != "*" and not part.isdigit()
    ]
    return not parents or parents[-1] == "experts"
