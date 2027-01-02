"""Load-time alignment of draft projections with a ModelSlim QuaRot target."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Tuple

import msgspec
import torch
from safetensors import safe_open

logger = logging.getLogger(__name__)

Weights = Iterable[Tuple[str, torch.Tensor]]


class ModelSlimRotation(msgspec.Struct, frozen=True):
    path: str
    hidden_size: int

    @classmethod
    def from_target(cls, target_model_config, description: dict) -> ModelSlimRotation:
        width = getattr(target_model_config.hf_text_config, "hidden_size", None)
        if type(width) is not int or width <= 0:
            raise ValueError("Target hidden_size must be a positive integer")
        target_path = Path(target_model_config.model_path).resolve(strict=True)
        return cls(str(_rotation_path(target_path, description, width)), width)

    @torch.no_grad()
    def fold_fc(self, weight: torch.Tensor) -> torch.Tensor:
        """Return fresh CPU FC blocks F_i @ Q in the original weight dtype.

        The transform acts on columns, so it also accepts a TP partition of rows.
        Always pass freshly loaded weights, including on reload. This uses
        the stored Q directly, so a non-orthogonal Q gives only an approximation.
        """
        width = self.hidden_size
        if (
            type(width) is not int
            or width <= 0
            or weight.ndim != 2
            or weight.shape[0] == 0
            or width % weight.shape[0]
            or weight.shape[1] == 0
            or weight.shape[1] % width
            or not weight.is_floating_point()
        ):
            raise ValueError(
                "Draft FC must be floating [hidden_size / TP, K * hidden_size]"
            )

        started = time.monotonic()
        logger.info(
            "Draft QuaRot correction: folding original-coordinate FC %s "
            "with Q=%s "
            "on CPU in FP32, storing %s; no inverse or scale correction",
            tuple(weight.shape),
            self.path,
            weight.dtype,
        )
        with safe_open(self.path, framework="pt", device="cpu") as reader:
            if "global_rotation" not in reader.keys():
                raise ValueError(f"Missing global_rotation tensor in {self.path}")
            q = reader.get_tensor("global_rotation")
        if q.shape != (width, width) or not q.is_floating_point():
            raise ValueError(
                "QuaRot global_rotation must be a floating hidden_size square matrix"
            )
        q = q.to(dtype=torch.float32, device="cpu")
        if not torch.isfinite(q).all():
            raise ValueError("QuaRot global_rotation contains non-finite FP32 values")

        folded = torch.empty(weight.shape, dtype=weight.dtype, device="cpu")
        # Keep only Q, the output, and small FP32 tiles; do not allocate a full FP32
        # copy of the 6144 x 30720 checkpoint or a block-diagonal rotation matrix.
        for start in range(0, weight.shape[1], width):
            for row in range(0, weight.shape[0], 128):
                source = (
                    weight[row : row + 128, start : start + width]
                    .detach()
                    .to(device="cpu", dtype=torch.float32)
                )
                if not torch.isfinite(source).all():
                    raise ValueError("Draft FC contains non-finite FP32 values")
                converted = (source @ q).to(dtype=weight.dtype)
                if not torch.isfinite(converted).all():
                    raise ValueError("Draft converted FC contains non-finite values")
                folded[row : row + 128, start : start + width].copy_(converted)
        del source, converted, q
        logger.info(
            "Draft FC load-time Q folding finished in %.3f seconds",
            time.monotonic() - started,
        )
        return folded


@dataclass(frozen=True)
class DraftQuaRotAdapter(ABC):
    """Describe one unrotated draft export and its target coordinate system."""

    rotation: ModelSlimRotation
    draft_quantization: Optional[str] = field(default=None, kw_only=True)

    @classmethod
    @abstractmethod
    def try_create(
        cls, target_model_config, description: dict, draft_model_config
    ) -> Optional[DraftQuaRotAdapter]:
        """Return None for unrelated exports. Reject invalid matching checkpoints."""

    def prepare_weights(self, weights: Weights, vocab_size: int) -> Weights:
        """Adapt checkpoint keys and vocabulary, leaving FC in its original basis.

        The loader calls rotation.fold_fc once on the full FC or its TP rows.
        """
        return weights

    def validate_draft(self, hidden_size, quant_config) -> None:
        if hidden_size != self.rotation.hidden_size:
            raise ValueError("Draft QuaRot target/draft hidden sizes differ.")
        actual = None if quant_config is None else quant_config.get_name()
        if actual != self.draft_quantization:
            raise ValueError(
                f"Draft QuaRot expected draft quantization {self.draft_quantization!r}, got {actual!r}"
            )


def _rotation_path(target_path: Path, description: dict, width: int) -> Path:
    try:
        relative_path = description["optional"]["quarot"]["rotation_map"][
            "global_rotation"
        ]
    except (KeyError, TypeError) as exc:
        raise ValueError("Target has no QuaRot global_rotation path") from exc
    if (
        not isinstance(relative_path, str)
        or not relative_path
        or Path(relative_path).is_absolute()
        or ".." in Path(relative_path).parts
    ):
        raise ValueError("QuaRot global_rotation must be a relative target file path")
    rotation_path = (target_path / relative_path).resolve(strict=True)
    # get_slice reads the header, not the full matrix during draft construction.
    with safe_open(str(rotation_path), framework="pt", device="cpu") as reader:
        if "global_rotation" not in reader.keys():
            raise ValueError(f"Missing global_rotation tensor in {rotation_path}")
        if reader.get_slice("global_rotation").get_shape() != [width, width]:
            raise ValueError(
                f"QuaRot global_rotation must have shape [{width}, {width}]: {rotation_path}"
            )
    return rotation_path
