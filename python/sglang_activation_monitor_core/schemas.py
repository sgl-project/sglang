"""Checkpoint metadata independent of engine integration."""

import math
from pathlib import Path
from typing import Any, Literal

import msgspec


class OutputSpec(msgspec.Struct, frozen=True):
    name: str
    score_type: str


class ModelIdentity(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    id: str | None
    revision: str | None = None

    def __post_init__(self):
        if self.id == "" or self.revision == "":
            raise ValueError("Explicit model IDs and revisions must be nonempty")


def validate_monitor_specs(
    tap_ids: tuple[str, ...], output_specs: tuple[OutputSpec, ...]
) -> None:
    if not tap_ids or len(set(tap_ids)) != len(tap_ids):
        raise ValueError("Activation monitor taps must be nonempty and unique")
    names = [output.name for output in output_specs]
    if (
        not names
        or len(set(names)) != len(names)
        or any(not output.name or not output.score_type for output in output_specs)
    ):
        raise ValueError("Activation monitor outputs must be nonempty and unique")


class RMSNormalization(msgspec.Struct, forbid_unknown_fields=True):
    type: Literal["rms_norm"]
    epsilon: float
    input_dtype: Literal["float32", "float16", "bfloat16"]
    output_dtype: Literal["float32", "float16", "bfloat16"]

    def __post_init__(self):
        if not math.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("RMS normalization epsilon must be finite and positive")


class MLPCheckpoint(msgspec.Struct, forbid_unknown_fields=True):
    format_version: Literal[1]
    architecture: Literal["mlp"]
    base_model: ModelIdentity
    weights: str
    tap_ids: tuple[str, ...]
    outputs: tuple[OutputSpec, ...]
    hidden_size: int
    feature_size: int
    normalization: RMSNormalization | None = None
    compute_dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    weights_dtype: Literal["float32"] = "float32"
    weights_sha256: str | None = None

    def __post_init__(self):
        validate_monitor_specs(self.tap_ids, self.outputs)
        if len(self.tap_ids) != 1 or min(self.hidden_size, self.feature_size) <= 0:
            raise ValueError("MLP monitor needs one tap and positive dimensions")
        if Path(self.weights).is_absolute():
            raise ValueError("Monitor weights must be relative to the checkpoint")


class LinearCheckpoint(msgspec.Struct, forbid_unknown_fields=True):
    format_version: Literal[1]
    architecture: Literal["linear"]
    base_model: ModelIdentity
    weights: str
    tap_ids: tuple[str, ...]
    outputs: tuple[OutputSpec, ...]
    hidden_size: int | None = None
    weights_sha256: str | None = None
    weights_dtype: Literal["float32"] = "float32"
    normalization: dict[str, Any] = msgspec.field(default_factory=dict)

    def __post_init__(self):
        validate_monitor_specs(self.tap_ids, self.outputs)
        normalization = self.normalization.get("type", "none")
        if normalization not in ("none", "per_tap_standardization", "rms_norm"):
            raise ValueError(f"Unsupported linear normalization: {normalization!r}")
        if Path(self.weights).is_absolute():
            raise ValueError("Monitor weights must be relative to the checkpoint")


class StandardizedLinearCheckpoint(msgspec.Struct, forbid_unknown_fields=True):
    """Direct FP32 standardization and a scalar linear readout from one tap."""

    format_version: Literal[1]
    architecture: Literal["standardized_linear"]
    base_model: ModelIdentity
    weights: str
    tap_ids: tuple[str, ...]
    outputs: tuple[OutputSpec, ...]
    hidden_size: int
    activation_dtype: Literal["float32", "bfloat16"]
    compute_dtype: Literal["float32"] = "float32"
    weights_dtype: Literal["float32"] = "float32"
    weights_sha256: str | None = None
    temperature: float | None = None
    output_transform: Literal["identity", "sigmoid"] = "identity"

    def __post_init__(self):
        validate_monitor_specs(self.tap_ids, self.outputs)
        if len(self.tap_ids) != 1 or len(self.outputs) != 1 or self.hidden_size <= 0:
            raise ValueError(
                "Standardized linear monitor needs one tap, one output and positive width"
            )
        score_type = "probability" if self.output_transform == "sigmoid" else "logit"
        if self.outputs[0].score_type != score_type:
            raise ValueError(
                f"{self.output_transform} output requires score_type {score_type!r}"
            )
        if self.temperature is not None and (
            not math.isfinite(self.temperature) or self.temperature <= 0
        ):
            raise ValueError("Monitor temperature must be finite and positive")
