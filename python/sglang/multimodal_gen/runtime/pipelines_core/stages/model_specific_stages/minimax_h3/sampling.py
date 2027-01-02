# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request-local RES coefficients, ported from vLLM-Omni PR #8378.

Reference: sampling.py at 13ea5ff919913864e3a7b36f9cda2a3d443d319f.
The caller retains SGLang's exact Euler operation order at the endpoints.
"""

import math
from collections.abc import Sequence
from itertools import pairwise

import torch


def res_multistep_coeffs(sigmas: Sequence[float]) -> list[tuple[float, float] | None]:
    values = [float(s) for s in sigmas]
    if len(values) < 2 or any(not math.isfinite(s) or not 0 <= s <= 1 for s in values):
        raise ValueError("H3 sigmas must contain at least two finite values in [0, 1]")
    if any(a <= b for a, b in pairwise(values)):
        raise ValueError("H3 sigmas must be strictly decreasing")
    coeffs = []
    for i, (curr, nxt) in enumerate(pairwise(values)):
        if i == 0 or nxt == 0:
            coeffs.append(None)
            continue
        h = math.log(curr / nxt)
        c2 = math.log(curr / values[i - 1]) / h
        phi1 = math.expm1(-h) / (-h)
        phi2 = (
            (phi1 - 1) / (-h)
            if abs(h) >= 1e-5
            else 0.5 - h / 6 + h * h / 24 - h**3 / 120
        )
        coeffs.append((h * (phi1 - phi2 / c2), h * phi2 / c2))
    return coeffs


class MiniMaxH3RESHistory:
    """One history per request and modality; no extra model evaluations."""

    def __init__(self, sigmas: Sequence[float]):
        self.sigmas = tuple(float(s) for s in sigmas)
        self.coeffs = res_multistep_coeffs(self.sigmas)
        self.previous: torch.Tensor | None = None
        self.step_index = 0

    def update(
        self,
        state: torch.Tensor,
        denoised: torch.Tensor,
        step: int,
    ) -> bool:
        """Apply an interior RES step, returning False for Euler endpoints."""
        if step != self.step_index or not 0 <= step < len(self.coeffs):
            raise ValueError("H3 solver steps must be consumed once, in order")
        if state.shape != denoised.shape:
            raise ValueError("H3 solver state and denoised shapes must match")
        coeff = self.coeffs[step]
        if coeff is not None:
            if self.previous is None or self.previous.shape != state.shape:
                raise ValueError("H3 solver state and history shapes must match")
            curr, nxt = self.sigmas[step : step + 2]
            hb1, hb2 = coeff
            # Match Omni's separate FP32 multiply/add operations. Avoid per-step
            # device-to-host finite checks in the hot loop.
            state.copy_((nxt / curr) * state + hb1 * denoised + hb2 * self.previous)
        self.previous = (
            denoised.detach().clone() if step + 1 < len(self.coeffs) else None
        )
        self.step_index += 1
        return coeff is not None
