# Copyright 2026 SGLang Team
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
"""Configuration for MOBIUS decision packages (`format_id == "d4-code-readout-v1"`)."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping
from functools import lru_cache
from typing import Any

import msgspec
from transformers.utils.hub import cached_file

from sglang.srt.utils.runai_utils import ObjectStorageModel, is_runai_obj_uri

logger = logging.getLogger(__name__)

MOBIUS_FORMAT_ID = "d4-code-readout-v1"
MOBIUS_CODE_COUNT = 255
MOBIUS_QWEN_LAYOUT = "mobius-qwen/1"
MOBIUS_ARCHITECTURES = (
    "Qwen3_5ForConditionalGeneration",
    "MuseGlimmerForConditionalGeneration",
)
_CHOICE_BUCKETS = (("2", 2, 2), ("3-4", 3, 4), ("5-9", 5, 9), ("10+", 10, None))


class MobiusRecurrence(msgspec.Struct, frozen=True):
    """Static recurrent-depth schedule for a looped decision backbone."""

    blocks: tuple[tuple[int, int], ...]
    steps: tuple[float, ...]
    scope: str = "all"

    @property
    def num_passes(self) -> int:
        return len(self.steps)

    def repeated_layers(self) -> tuple[int, ...]:
        return tuple(
            layer_id for start, stop in self.blocks for layer_id in range(start, stop)
        )

    def extra_slot_layers(self) -> tuple[int, ...]:
        return self.repeated_layers() * (self.num_passes - 1)

    def num_logical_layers(self, num_hidden_layers: int) -> int:
        return num_hidden_layers + len(self.extra_slot_layers())

    def num_passes_for(self, layer_id: int) -> int:
        for start, stop in self.blocks:
            if start <= layer_id < stop:
                return self.num_passes
        return 1

    def slot_id(self, layer_id: int, pass_idx: int, num_hidden_layers: int) -> int:
        if pass_idx == 0:
            return layer_id
        repeated = self.repeated_layers()
        offset = repeated.index(layer_id)
        return num_hidden_layers + (pass_idx - 1) * len(repeated) + offset


class MobiusDecisionConfig(msgspec.Struct, frozen=True):
    """Parsed `decision_config.json` for a MOBIUS `d4-code-readout-v1` package."""

    format_id: str
    base_family: str
    layout: str
    mode: str
    codes: tuple[str, ...]
    code_token_ids: tuple[int, ...]
    multiplier: float
    softcap: float | None
    temperature_default: float
    temperature_noul: float
    temperature_score: float
    temperature_choice: dict[str, float]
    question_list_most: int | None
    recurrence: MobiusRecurrence | None

    def temperature_for(self, kind: str, num_options: int) -> float:
        if kind == "noul":
            return self.temperature_noul
        if kind == "score":
            return self.temperature_score
        if kind == "choice":
            for bucket_name, low, high in _CHOICE_BUCKETS:
                if num_options >= low and (high is None or num_options <= high):
                    if bucket_name in self.temperature_choice:
                        return self.temperature_choice[bucket_name]
                    break
            return self.temperature_choice.get("default", self.temperature_default)
        return self.temperature_default


def _positive_float(name: str, value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"decision_config.json {name} must be a positive number"
        ) from exc
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"decision_config.json {name} must be a positive number")
    return out


def _parse_temperatures(
    raw: Any,
) -> tuple[float, float, float, dict[str, float]]:
    if raw is None:
        return 1.0, 1.0, 1.0, {}
    if not isinstance(raw, Mapping):
        t = _positive_float("temperature", raw)
        return t, t, t, {"default": t}
    default = _positive_float("temperature.default", raw.get("default", 1.0))
    noul_val = raw.get("noul", default)
    score_val = raw.get("score", default)
    noul = _positive_float("temperature.noul", noul_val)
    score = _positive_float("temperature.score", score_val)
    choice_raw = raw.get("choice", default)
    if isinstance(choice_raw, Mapping):
        allowed = {name for name, _, _ in _CHOICE_BUCKETS} | {"default"}
        unknown = sorted(set(choice_raw) - allowed)
        if unknown:
            raise ValueError(
                f"decision_config.json temperature.choice has unknown buckets {unknown}"
            )
        choice = {
            str(k): _positive_float(f"temperature.choice.{k}", v)
            for k, v in choice_raw.items()
        }
    else:
        choice = {"default": _positive_float("temperature.choice", choice_raw)}
    return default, noul, score, choice


def _parse_recurrence(raw: Any, num_hidden_layers: int) -> MobiusRecurrence | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise TypeError("decision_config.json recurrence must be a mapping")
    if "blocks" not in raw or "steps" not in raw:
        raise ValueError(
            "decision_config.json recurrence requires 'blocks' and 'steps'"
        )
    blocks = tuple((int(start), int(stop)) for start, stop in raw["blocks"])
    steps = tuple(float(step) for step in raw["steps"])
    scope = str(raw.get("scope", "all"))
    if scope != "all":
        raise ValueError(
            f"decision_config.json recurrence scope {scope!r} is not supported; "
            "only 'all' is supported"
        )
    if not blocks or len(steps) < 2:
        raise ValueError("decision_config.json recurrence needs blocks and >= 2 steps")
    prev_end = 0
    for start, stop in blocks:
        if not prev_end <= start < stop <= num_hidden_layers:
            raise ValueError(
                f"decision_config.json recurrence blocks {list(blocks)} must be "
                f"disjoint, ordered, and within {num_hidden_layers} layers"
            )
        prev_end = stop
    for step in steps:
        if not math.isfinite(step) or not (0.0 < step <= 1.0):
            raise ValueError(
                f"decision_config.json recurrence step {step!r} must be in (0, 1]"
            )
    return MobiusRecurrence(blocks=blocks, steps=steps, scope=scope)


@lru_cache
def load_mobius_decision_config(
    model_path: str,
    revision: str | None,
    architectures: tuple[str, ...],
    num_hidden_layers: int,
) -> MobiusDecisionConfig | None:
    """Load and validate a MOBIUS `decision_config.json`, failing closed on unknown formats."""
    if not any(arch in MOBIUS_ARCHITECTURES for arch in architectures):
        return None
    if is_runai_obj_uri(model_path):
        model_path = ObjectStorageModel.get_path(model_path)
    path = cached_file(
        model_path,
        "decision_config.json",
        revision=revision,
        _raise_exceptions_for_missing_entries=False,
    )
    if path is None:
        return None
    with open(path) as f:
        raw = json.load(f)

    if "format_id" not in raw and "format_version" in raw:
        if raw.get("recurrence") is not None:
            raise ValueError(
                "decision_config.json specifies recurrence without MOBIUS format_id "
                f"{MOBIUS_FORMAT_ID!r}; refusing to load without running the loop"
            )
        # Legacy Decision 3.x config; not a MOBIUS package.
        return None

    format_id = raw.get("format_id")
    if format_id != MOBIUS_FORMAT_ID:
        raise ValueError(
            f"Unsupported decision_config.json format_id {format_id!r}; "
            f"expected {MOBIUS_FORMAT_ID!r}"
        )

    if "MuseGlimmerForConditionalGeneration" in architectures:
        raise ValueError(
            "MOBIUS-1 MuseGlimmer d4-code-readout-v1 packages are recognized "
            "but not yet supported in SGLang (tracked in vllm-project/semantic-router#10369)"
        )

    base_family = raw.get("base_family")
    if base_family != "qwen3_5":
        raise ValueError(
            f"Unsupported decision_config.json base_family {base_family!r} "
            f"for architectures {list(architectures)}"
        )

    layout = raw.get("layout")
    if layout != MOBIUS_QWEN_LAYOUT:
        raise ValueError(
            f"Unsupported decision_config.json layout {layout!r}; "
            f"expected {MOBIUS_QWEN_LAYOUT!r}"
        )

    mode = raw.get("mode")
    if mode != "prefix_bidir":
        raise ValueError(
            f"Unsupported decision_config.json mode {mode!r}; expected 'prefix_bidir'"
        )

    if raw.get("readout_dtype") != "float32":
        raise ValueError(
            f"Unsupported decision_config.json readout_dtype {raw.get('readout_dtype')!r}; "
            "expected 'float32'"
        )

    codes = raw.get("codes")
    code_token_ids = raw.get("code_token_ids")
    if (
        not isinstance(codes, list)
        or not isinstance(code_token_ids, list)
        or len(codes) != MOBIUS_CODE_COUNT
        or len(code_token_ids) != MOBIUS_CODE_COUNT
    ):
        raise ValueError(
            f"decision_config.json requires {MOBIUS_CODE_COUNT} codes and code_token_ids"
        )
    parsed_code_ids = tuple(int(i) for i in code_token_ids)
    if len(set(parsed_code_ids)) != MOBIUS_CODE_COUNT:
        raise ValueError("decision_config.json code_token_ids must be distinct")

    logit_transform = raw.get("logit_transform") or {}
    multiplier = float(logit_transform.get("multiplier", 1.0))
    if not math.isfinite(multiplier) or multiplier <= 0.0:
        raise ValueError(
            f"decision_config.json logit_transform.multiplier must be positive, got {multiplier!r}"
        )
    softcap_raw = logit_transform.get("softcap", raw.get("final_logit_softcap"))
    softcap = float(softcap_raw) if softcap_raw is not None else None
    if softcap is not None and (not math.isfinite(softcap) or softcap <= 0.0):
        raise ValueError(
            f"decision_config.json logit_transform.softcap must be positive, got {softcap!r}"
        )

    t_default, t_noul, t_score, t_choice = _parse_temperatures(raw.get("temperature"))
    question_list = raw.get("question_list") or {}
    beyond = question_list.get("beyond", "none")
    if beyond != "none":
        raise ValueError(
            f"decision_config.json question_list.beyond {beyond!r} is not supported; "
            "only 'none' is supported"
        )
    question_list_most = question_list.get("most")
    if question_list_most is not None:
        question_list_most = int(question_list_most)

    recurrence = _parse_recurrence(raw.get("recurrence"), num_hidden_layers)

    return MobiusDecisionConfig(
        format_id=format_id,
        base_family=base_family,
        layout=layout,
        mode=mode,
        codes=tuple(str(c) for c in codes),
        code_token_ids=parsed_code_ids,
        multiplier=multiplier,
        softcap=softcap,
        temperature_default=t_default,
        temperature_noul=t_noul,
        temperature_score=t_score,
        temperature_choice=t_choice,
        question_list_most=question_list_most,
        recurrence=recurrence,
    )


def mobius_default_context_length(
    gpu_mem_mb: float | None, model_context_len: int
) -> int:
    """Safe default unchunked context length for MOBIUS based on GPU memory."""
    if gpu_mem_mb is not None and gpu_mem_mb >= 60 * 1024:
        budget = 65536
    elif gpu_mem_mb is not None and gpu_mem_mb >= 32 * 1024:
        budget = 32768
    else:
        budget = 16384
    return min(budget, model_context_len)


def apply_mobius_decision_prefill_defaults(server_args: Any, model_config: Any) -> None:
    """Set safe unchunked context length and prefill defaults for MOBIUS checkpoints."""
    if model_config.mobius_decision_config is None:
        return

    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.arg_groups.overrides import declare_resolution
    from sglang.srt.utils.device import get_device_memory_capacity

    cfg = resolving_view(server_args)
    updates: dict[str, object] = {"chunked_prefill_size": -1}
    if cfg.context_length is None:
        if server_args.mem_fraction_static is not None:
            # Explicit --mem-fraction-static skips SGLang's automatic activation
            # reserve, so cap unchunked context length to a safe 16k default.
            updates["context_length"] = min(16384, model_config.context_len)
        else:
            updates["context_length"] = mobius_default_context_length(
                get_device_memory_capacity(cfg.device), model_config.context_len
            )
    elif server_args.mem_fraction_static is not None:
        logger.warning(
            "Both --mem-fraction-static (%s) and --context-length (%s) are set for "
            "a MOBIUS decision checkpoint. Explicit --mem-fraction-static bypasses "
            "automatic activation memory reservation for unchunked prefills and may "
            "OOM on prompts near --context-length.",
            server_args.mem_fraction_static,
            cfg.context_length,
        )
    declare_resolution(server_args, "mobius_decision_prefill_defaults", **updates)


def mobius_decision_activation_reserve_mb(
    model_config: Any, activation_tokens: int, gpu_mem_mb: float | None
) -> float | None:
    """Activation memory (MB) to reserve for a full unchunked MOBIUS prefill."""
    if model_config.mobius_decision_config is None or gpu_mem_mb is None:
        return None
    text_cfg = model_config.hf_text_config
    # Full unchunked reads need room for MLP intermediates, cloned loop residuals,
    # and bidirectional / GDN prefill buffers (~17.5 GB at 64k, ~35 GB at 128k on 9B).
    elements_per_token = 5 * text_cfg.intermediate_size + 20 * text_cfg.hidden_size
    model_reserve = (
        activation_tokens * elements_per_token * model_config.dtype.itemsize / (1024**2)
    )
    if gpu_mem_mb < 60 * 1024:
        return max(model_reserve, min(activation_tokens, 4096) * 1.5)
    return model_reserve
