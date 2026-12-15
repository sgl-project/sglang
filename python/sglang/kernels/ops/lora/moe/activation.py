from __future__ import annotations

from enum import Enum


class ActivationFn(str, Enum):
    SILU = "silu"
    RELU2 = "relu2"
    SITU = "situ"

    @classmethod
    def parse(cls, name: str) -> ActivationFn:
        try:
            return cls(name)
        except ValueError:
            raise ValueError(
                f"activation {name!r} is not one of {tuple(fn.value for fn in cls)}"
            ) from None


def resolve_situ_params(
    activation: ActivationFn,
    *,
    num_slices: int,
    situ_beta: float | None,
    situ_linear_beta: float | None,
) -> tuple[float, float, bool]:
    """Validate and normalize SiTU parameters for Triton MoE LoRA kernels."""
    if activation is not ActivationFn.SITU:
        return 4.0, 0.0, False
    if num_slices != 2:
        raise ValueError("situ activation requires a gated (2-slice) layer")
    beta = 4.0 if situ_beta is None else float(situ_beta)
    if beta <= 0.0:
        raise ValueError(f"situ_beta must be positive, got {beta}")
    has_linear_beta = situ_linear_beta is not None
    linear_beta = float(situ_linear_beta) if has_linear_beta else 0.0
    if has_linear_beta and linear_beta <= 0.0:
        raise ValueError(f"situ_linear_beta must be positive, got {linear_beta}")
    return beta, linear_beta, has_linear_beta
