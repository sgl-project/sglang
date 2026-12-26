# SPDX-License-Identifier: Apache-2.0
"""Shared numerical processing for VLA policy adapters."""

from dataclasses import dataclass

import torch

from sglang.multimodal_gen.runtime.vla.normalization import QuantileStats


@dataclass(frozen=True, slots=True)
class VLAProcessor:
    """Apply independent state and action transforms in the policy's coordinate order."""

    state: QuantileStats | None = None
    actions: QuantileStats | None = None

    def normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        return state if self.state is None else self.state.normalize(state)

    def denormalize_actions(self, actions: torch.Tensor) -> torch.Tensor:
        return actions if self.actions is None else self.actions.denormalize(actions)
