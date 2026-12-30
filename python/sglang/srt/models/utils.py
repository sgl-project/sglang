# Copyright 2023-2025 SGLang Team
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
from __future__ import annotations

from collections.abc import Set as AbstractSet

from torch import nn

from sglang.srt.runtime_context import get_spec
from sglang.srt.utils import is_npu

_SHARED_MTP_PREFIXES = ("model.embed_tokens.", "lm_head.")

_PRIMARY_MTP_WEIGHT_NAMES = frozenset(
    {
        "weight",
        "qweight",
        "weight_packed",
        "w13_weight",
        "w2_weight",
        "w13_qweight",
        "w2_qweight",
        "w13_weight_packed",
        "w2_weight_packed",
    }
)


def begin_mtp_full_weight_load(model: nn.Module) -> None:
    model._last_loaded_params = set()
    model._last_incomplete_params = set()


def record_mtp_loaded_weights(
    model: nn.Module,
    loaded_params: AbstractSet[str],
    incomplete_params: AbstractSet[str] = frozenset(),
) -> None:
    loaded = model.__dict__.setdefault("_last_loaded_params", set())
    incomplete = model.__dict__.setdefault("_last_incomplete_params", set())
    loaded.update(loaded_params)
    incomplete.update(incomplete_params)
    incomplete -= loaded


def validate_mtp_loaded_weights(
    model: nn.Module,
    loaded_params: AbstractSet[str] | None = None,
    *,
    incomplete_params: AbstractSet[str] | None = None,
    shared_prefixes: tuple[str, ...] = _SHARED_MTP_PREFIXES,
) -> None:
    if loaded_params is None:
        loaded_params = getattr(model, "_last_loaded_params", frozenset())
    if incomplete_params is None:
        incomplete_params = getattr(model, "_last_incomplete_params", frozenset())
    touched_mtp = {
        name
        for name in (loaded_params | incomplete_params)
        if not name.startswith(shared_prefixes)
    }
    # Online reloads from target-only fine-tuned checkpoints touch no MTP params
    # (at most shared embed_tokens/lm_head); preserve existing valid MTP weights.
    if getattr(model, "_has_loaded_mtp_weights", False) and not touched_mtp:
        return

    # Shared target weights and optional/online quantization scales are excluded.
    required = {
        name
        for name, _ in model.named_parameters()
        if not name.startswith(shared_prefixes)
        and name.rsplit(".", 1)[-1] in _PRIMARY_MTP_WEIGHT_NAMES
    }
    missing = sorted(required - loaded_params)
    if missing:
        model._has_loaded_mtp_weights = False
        preview = ", ".join(missing[:10])
        if len(missing) > 10:
            preview += f" (+{len(missing) - 10} more)"
        raise ValueError(
            f"{type(model).__name__} is missing {len(missing)}/{len(required)} "
            f"required MTP weights, including {preview}. "
            "Ensure the checkpoint includes mtp.* weights or disable MTP speculative decoding."
        )
    model._has_loaded_mtp_weights = True


def keeps_no_quant_config(hf_config, quant_config) -> None:
    """``own_quant_config`` of a model class that keeps no ``quant_config``:
    its layers may still take the loader's config, but its runner reads none
    off the model, so an ``auto`` KV cache dtype resolves to the model dtype."""
    return None


def npu_draft_quant_config(hf_config, quant_config):
    """``own_quant_config`` of a draft that runs unquantized on NPU unless a
    draft quantization is named."""
    if is_npu() and get_spec().speculative_draft_model_quantization is None:
        return None
    return quant_config


def configure_eagle3_capture(model, layer_ids: list[int] | None) -> None:
    model.capture_aux_hidden_states = True
    if layer_ids is None:
        num_layers = model.config.num_hidden_layers
        model.model.layers_to_capture = [2, num_layers // 2, num_layers - 3]
    else:
        # SGLang captures before layer i. A checkpoint asking for the output
        # of layer k therefore needs the input of layer k + 1.
        model.model.layers_to_capture = [val + 1 for val in layer_ids]


def configure_dflash_capture(model, layer_ids: list[int]) -> None:
    if layer_ids is None:
        raise ValueError("DFLASH requires explicit layer_ids for aux hidden capture.")

    model.capture_aux_hidden_states = True
    model.model.layers_to_capture = [val + 1 for val in layer_ids]


def is_non_idle_and_non_empty(forward_mode, hidden_states):
    return (
        (forward_mode is not None)
        and not forward_mode.is_idle()
        and hidden_states.shape[0] > 0
    )
