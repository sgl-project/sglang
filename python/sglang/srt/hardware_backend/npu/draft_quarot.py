"""Load-time alignment of draft projections with a ModelSlim QuaRot target."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Iterable, Optional, Tuple

import torch
from safetensors import safe_open

logger = logging.getLogger(__name__)

Weights = Iterable[Tuple[str, torch.Tensor]]
_FC_TILE_ROWS = 128


@dataclass(frozen=True)
class ModelSlimRotation:
    path: str
    hidden_size: int

    def __post_init__(self) -> None:
        if type(self.hidden_size) is not int or self.hidden_size <= 0:
            raise ValueError("Target hidden_size must be a positive integer")

    @classmethod
    def from_target(cls, target_model_config, description: dict) -> ModelSlimRotation:
        width = getattr(target_model_config.hf_text_config, "hidden_size", None)
        target_path = Path(target_model_config.model_path).resolve(strict=True)
        rotation = cls(str(_rotation_path(target_path, description)), width)
        # Fail early without materializing Q until the draft FC is loaded.
        with safe_open(rotation.path, framework="pt", device="cpu") as reader:
            rotation._validate_header(reader)
        return rotation

    def _validate_header(self, reader: safe_open) -> None:
        if "global_rotation" not in reader.keys():
            raise ValueError(f"Missing global_rotation tensor in {self.path}")
        expected = [self.hidden_size, self.hidden_size]
        if reader.get_slice("global_rotation").get_shape() != expected:
            raise ValueError(
                f"QuaRot global_rotation must have shape {expected}: {self.path}"
            )

    def _load_matrix(self) -> torch.Tensor:
        with safe_open(self.path, framework="pt", device="cpu") as reader:
            self._validate_header(reader)
            q = reader.get_tensor("global_rotation")
        if not q.is_floating_point():
            raise ValueError("QuaRot global_rotation must be floating point")
        q = q.float()
        if not torch.isfinite(q).all():
            raise ValueError("QuaRot global_rotation contains non-finite FP32 values")
        return q

    def _validate_fc(self, weight: torch.Tensor) -> None:
        if (
            weight.ndim != 2
            or weight.numel() == 0
            or self.hidden_size % weight.shape[0]
            or weight.shape[1] % self.hidden_size
            or not weight.is_floating_point()
        ):
            raise ValueError(
                "Draft FC must be floating [hidden_size / TP, K * hidden_size]"
            )

    @torch.no_grad()
    def fold_fc(self, weight: torch.Tensor) -> torch.Tensor:
        """Return fresh CPU FC blocks F_i @ Q in the original weight dtype.

        The transform acts on columns, so it also accepts a TP partition of rows.
        Always pass freshly loaded weights, including on reload. This uses
        the stored Q directly, so a non-orthogonal Q gives only an approximation.
        """
        self._validate_fc(weight)
        started = time.monotonic()
        logger.info(
            "Draft QuaRot correction: folding original-coordinate FC %s "
            "with Q=%s on CPU in FP32, storing %s",
            tuple(weight.shape),
            self.path,
            weight.dtype,
        )
        q = self._load_matrix()
        folded = torch.empty(weight.shape, dtype=weight.dtype, device="cpu")
        # Split into feature blocks, then bound FP32 scratch space by tiling rows.
        for block, target in zip(
            weight.split(self.hidden_size, dim=1), folded.split(self.hidden_size, dim=1)
        ):
            for src, dst in zip(
                block.split(_FC_TILE_ROWS), target.split(_FC_TILE_ROWS)
            ):
                source = src.to(device="cpu", dtype=torch.float32)
                if not torch.isfinite(source).all():
                    raise ValueError("Draft FC contains non-finite FP32 values")
                converted = (source @ q).to(dtype=weight.dtype)
                if not torch.isfinite(converted).all():
                    raise ValueError("Draft converted FC contains non-finite values")
                dst.copy_(converted)
        logger.info(
            "Draft FC load-time Q folding finished in %.3f seconds",
            time.monotonic() - started,
        )
        return folded


@dataclass(frozen=True)
class DraftQuaRotAdapter(ABC):
    """Describe one unrotated draft export and its target coordinate system."""

    rotation: ModelSlimRotation
    draft_quantization: ClassVar[Optional[str]] = None

    @classmethod
    @abstractmethod
    def try_create(
        cls, target_model_config, description: dict, draft_model_config
    ) -> Optional[DraftQuaRotAdapter]:
        """Return None for unrelated exports. Reject invalid matching checkpoints."""

    @abstractmethod
    def prepare_weights(self, weights: Weights, vocab_size: int) -> Weights:
        """Adapt checkpoint keys and vocabulary, leaving FC in its original basis.

        The loader calls rotation.fold_fc once on the full FC or its TP rows.
        """

    def validate_draft(self, hidden_size, quant_config) -> None:
        if hidden_size != self.rotation.hidden_size:
            raise ValueError("Draft QuaRot target/draft hidden sizes differ.")
        actual = None if quant_config is None else quant_config.get_name()
        if actual != self.draft_quantization:
            raise ValueError(
                f"Draft QuaRot expected draft quantization {self.draft_quantization!r}, got {actual!r}"
            )


def _rotation_path(target_path: Path, description: dict) -> Path:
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
    return (target_path / relative_path).resolve(strict=True)
