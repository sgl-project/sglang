"""Per-request output length overrides for simulated generation."""

from __future__ import annotations

import math
from typing import ClassVar

import numpy as np


class ConstantOutputLength:
    def __init__(self, config: dict, seed: int):
        if set(config) != {"distribution", "value"}:
            raise ValueError("constant requires only value")
        self.value = config["value"]
        if type(self.value) is not int or self.value <= 0:
            raise ValueError("constant value must be a positive integer")

    def sample(self) -> int:
        return self.value


class PoissonOutputLength:
    def __init__(self, config: dict, seed: int):
        if set(config) != {"distribution", "mean"}:
            raise ValueError("poisson requires only mean")
        self.mean = config["mean"]
        if not (
            type(self.mean) in (int, float)
            and 0 < self.mean < 2**62
            and math.isfinite(self.mean)
        ):
            raise ValueError("poisson mean must be finite and in (0, 2**62)")
        self._rng = np.random.default_rng(seed)

    def sample(self) -> int:
        return self._rng.poisson(self.mean)


class LognormalMixtureOutputLength:
    def __init__(self, config: dict, seed: int):
        if set(config) != {"distribution", "weights", "mu", "sigma"}:
            raise ValueError("lognormal_mixture requires only weights, mu, sigma")
        arrays = [config[key] for key in ("weights", "mu", "sigma")]
        if any(not isinstance(a, list) or not a for a in arrays):
            raise ValueError("weights, mu, sigma must be nonempty arrays")
        if len({len(a) for a in arrays}) != 1:
            raise ValueError("weights, mu, sigma must have equal lengths")
        for a in arrays:
            for v in a:
                try:
                    valid = type(v) in (int, float) and math.isfinite(v)
                except OverflowError:
                    valid = False
                if not valid:
                    raise ValueError("mixture parameters must be finite numbers")
        weights, mu, sigma = (np.asarray(a, dtype=float) for a in arrays)
        if np.any(weights < 0) or np.any(weights > 1):
            raise ValueError("weights must be probabilities in [0, 1]")
        total = float(weights.sum())
        if not math.isclose(total, 1.0, rel_tol=0, abs_tol=1e-6 + 1e-12):
            raise ValueError("weights must sum to 1 (within 1e-6)")
        if np.any(sigma < 0):
            raise ValueError("sigma must be nonnegative")
        self.weights = weights / total
        self.mu, self.sigma = mu, sigma
        self._rng = np.random.default_rng(seed)

    def sample(self) -> float:
        component = self._rng.choice(len(self.weights), p=self.weights)
        return self._rng.lognormal(self.mu[component], self.sigma[component])


class OutputLengthPolicy:
    """Select a sampler, or preserve the request's output length when unset."""

    _DISTRIBUTIONS: ClassVar[dict[str, type]] = {
        "constant": ConstantOutputLength,
        "poisson": PoissonOutputLength,
        "lognormal_mixture": LognormalMixtureOutputLength,
    }

    def __init__(self, config: dict | None, seed: int = 0):
        self.mode = "request"
        self._sampler = None
        if config is None:
            return
        if not isinstance(config, dict):
            raise ValueError("output_length must be an object")  # noqa: TRY004
        self.mode = config.get("distribution")
        if not isinstance(self.mode, str) or self.mode not in self._DISTRIBUTIONS:
            raise ValueError(
                "output_length distribution must be constant, poisson, or lognormal_mixture"
            )
        self._sampler = self._DISTRIBUTIONS[self.mode](config, seed)

    def sample(self, *, max_length: int) -> int | None:
        """Draw once and clip to the output tokens available for this request."""
        if self._sampler is None:
            return None
        value = self._sampler.sample()
        # Clip before rounding: a lognormal tail can reach +inf.
        if value >= max_length:
            return max(0, max_length)
        return max(1, round(value))
