# Copyright 2023-2026 SGLang Team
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
"""Token-clocked tagged-geometric multi-timescale bank for online EPLB."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

_MAX_HEDGE_EXPONENT = 60.0
_SAFE_DENOM_MIN = 1e-30


@dataclass(frozen=True)
class TageBankConfig:
    """Hyperparameters for the token-clocked tagged-geometric bank.

    Half-lives are expressed in effective mini-epochs clocked by the
    Dirichlet-Multinomial sample precision ``V / (V + prior_pseudocount * E)``,
    making the estimator invariant to prefill volume spikes while down-weighting
    statistically sparse/idle mini-epochs.
    """

    num_tables: int = 5
    num_mini_epochs: int = 8
    base_halflife: float = 0.75
    geometric_ratio: float = 4.0
    loss_halflife: float = 4.0
    hedge_eta: float = 6.0
    long_horizon_tiebreak: float = 0.15
    prior_pseudocount: float = 4.0
    regret_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.num_tables < 1:
            raise ValueError(f"num_tables must be >= 1, got {self.num_tables}")
        if self.num_mini_epochs < 1:
            raise ValueError(
                f"num_mini_epochs must be >= 1, got {self.num_mini_epochs}"
            )
        if self.base_halflife <= 0.0:
            raise ValueError(f"base_halflife must be > 0, got {self.base_halflife}")
        if self.geometric_ratio <= 1.0 and self.num_tables > 1:
            raise ValueError(
                f"geometric_ratio must be > 1 when num_tables > 1, got {self.geometric_ratio}"
            )
        if self.loss_halflife <= 0.0:
            raise ValueError(f"loss_halflife must be > 0, got {self.loss_halflife}")
        if self.hedge_eta < 0.0:
            raise ValueError(f"hedge_eta must be >= 0, got {self.hedge_eta}")
        if self.prior_pseudocount < 0.0:
            raise ValueError(
                f"prior_pseudocount must be >= 0, got {self.prior_pseudocount}"
            )


def _summarize_mini_epochs(
    steps: torch.Tensor, num_mini_epochs: int
) -> Tuple[Optional[torch.Tensor], List[int], int, torch.Tensor]:
    """Aggregate chronological ``(T, L, E)`` steps into ``(M, L, E)`` mini-epochs on device."""
    total_steps, num_layers, num_experts = steps.shape
    nominal_chunk_len = max(1, total_steps // num_mini_epochs) if total_steps > 1 else 1
    step_totals = steps.sum(dim=(1, 2))
    step_active = step_totals > 0

    # Fast path: all steps active and evenly divisible into mini-epochs.
    if (
        total_steps >= num_mini_epochs
        and total_steps % num_mini_epochs == 0
        and bool(step_active.all())
    ):
        chunk_len = total_steps // num_mini_epochs
        epoch_counts = (
            steps.reshape(num_mini_epochs, chunk_len, num_layers, num_experts)
            .sum(dim=1)
            .to(device="cpu", dtype=torch.float64)
            .clamp_min_(0.0)
        )
        win_vol = epoch_counts.sum(dim=(0, 2))
        return epoch_counts, [chunk_len] * num_mini_epochs, chunk_len, win_vol

    win_vol = (
        steps.sum(dim=(0, 2)).to(device="cpu", dtype=torch.float64).clamp_min_(0.0)
    )
    if not bool(step_active.any()):
        return None, [], nominal_chunk_len, win_vol

    active_steps = steps[step_active]
    act_len = active_steps.shape[0]
    if act_len <= nominal_chunk_len:
        chunks = [active_steps]
    else:
        chunks = list(active_steps.split(nominal_chunk_len, dim=0))
        if len(chunks) >= 2 and chunks[-1].shape[0] * 2 < nominal_chunk_len:
            chunks = chunks[:-2] + [torch.cat((chunks[-2], chunks[-1]), dim=0)]

    chunk_lens = [int(ch.shape[0]) for ch in chunks]
    epoch_counts = (
        torch.stack([ch.sum(dim=0) for ch in chunks], dim=0)
        .to(device="cpu", dtype=torch.float64)
        .clamp_min_(0.0)
    )
    return epoch_counts, chunk_lens, nominal_chunk_len, win_vol


class TokenClockedTageBank:
    """Multi-timescale simplex estimator inspired by tagged-geometric branch predictors.

    Maintains ``K`` zero-initialization-corrected exponential moving averages on
    the per-layer routing probability simplex with geometric half-lives
    ``H_k = H_0 * g^k``. Each chronological mini-epoch first scores every table
    by pre-update (prequential) Total Variation error before updating the tables
    with exponentially discounted weighted observations clocked by
    ``min(1, b_m / b_0) * V_eff / (V_eff + kappa * E)``, where
    ``b_0 = max(1, T // B)`` and ``V_eff = V / volume_divisor``, preventing
    high-volume prefill bursts from drowning out decode while down-weighting
    sparse idle noise.

    All state updates execute in contiguous branchless CPU ``float64`` ops so
    every EP rank derives bitwise-identical inputs to ``init_by_eplb`` without
    extra collectives.
    """

    def __init__(self, config: Optional[TageBankConfig] = None) -> None:
        self.config = config or TageBankConfig()
        k = self.config.num_tables
        idx = torch.arange(k, dtype=torch.float64)
        self._halflives = self.config.base_halflife * torch.pow(
            self.config.geometric_ratio, idx
        )
        self._inv_halflives = (-1.0 / self._halflives).unsqueeze(1)
        self._prior = (1.0 + self.config.long_horizon_tiebreak * idx).unsqueeze(1)
        self._shape: Optional[Tuple[int, int]] = None
        self._num: Optional[torch.Tensor] = None
        self._den: Optional[torch.Tensor] = None
        self._loss_num: Optional[torch.Tensor] = None
        self._loss_den: Optional[torch.Tensor] = None
        self._last_nonzero_vol: Optional[torch.Tensor] = None
        self._initialized: Optional[torch.Tensor] = None
        self._last_weights: Optional[torch.Tensor] = None
        self._last_avg_loss: Optional[torch.Tensor] = None

    @property
    def halflives(self) -> torch.Tensor:
        return self._halflives.clone()

    @property
    def last_weights(self) -> Optional[torch.Tensor]:
        """Table mixture weights ``(L, K)`` from the most recent ``update``."""
        return None if self._last_weights is None else self._last_weights.clone()

    @property
    def last_avg_loss(self) -> Optional[torch.Tensor]:
        """Discounted prequential TV error ``(L, K)`` from the most recent ``update``."""
        return None if self._last_avg_loss is None else self._last_avg_loss.clone()

    def reset(self) -> None:
        self._shape = None
        self._num = None
        self._den = None
        self._loss_num = None
        self._loss_den = None
        self._last_nonzero_vol = None
        self._initialized = None
        self._last_weights = None
        self._last_avg_loss = None

    def _ensure_state(self, num_layers: int, num_experts: int) -> None:
        target = (num_layers, num_experts)
        if self._shape == target:
            return
        k = self.config.num_tables
        self._shape = target
        self._num = torch.zeros((k, num_layers, num_experts), dtype=torch.float64)
        self._den = torch.zeros((k, num_layers), dtype=torch.float64)
        self._loss_num = torch.zeros((k, num_layers), dtype=torch.float64)
        self._loss_den = torch.zeros((num_layers,), dtype=torch.float64)
        self._last_nonzero_vol = torch.ones((num_layers,), dtype=torch.float64)
        self._initialized = torch.zeros((num_layers,), dtype=torch.bool)
        self._last_weights = None
        self._last_avg_loss = None

    def update(
        self, logical_count: torch.Tensor, *, volume_divisor: float = 1.0
    ) -> torch.Tensor:
        """Ingest a window of logical counts and return the TAGE-smoothed counts.

        Args:
            logical_count: ``(T, L, E)`` chronological per-step counts or
                ``(L, E)`` aggregated counts, identical across EP ranks.
            volume_divisor: Recording multiplicity (> 0) across ranks when
                identical tokens are recorded and summed across replicated
                ranks (e.g., gathered MoE with ``moe_a2a_backend == "none"``).
                Calibrates the token clock to ``V / volume_divisor`` while
                conserving the raw total count scale in the returned tensor.

        Returns:
            ``float32`` tensor on ``logical_count.device``: ``(1, L, E)`` when
            the input is 3D, or ``(L, E)`` when the input is 2D.
        """
        if volume_divisor <= 0.0:
            raise ValueError(f"volume_divisor must be > 0, got {volume_divisor}")
        if logical_count.ndim not in (2, 3):
            raise ValueError(
                f"Expected 2D or 3D logical_count, got shape {tuple(logical_count.shape)}"
            )
        is_3d = logical_count.ndim == 3
        steps = logical_count.detach() if is_3d else logical_count.detach().unsqueeze(0)
        total_steps, num_layers, num_experts = steps.shape
        if num_layers == 0 or num_experts == 0 or total_steps == 0:
            return logical_count

        self._ensure_state(num_layers, num_experts)
        assert self._last_nonzero_vol is not None
        assert self._initialized is not None

        epoch_counts, chunk_lens, nominal_chunk_len, win_vol = _summarize_mini_epochs(
            steps, self.config.num_mini_epochs
        )
        has_win_vol = win_vol > 0.0
        if bool(has_win_vol.any()):
            self._last_nonzero_vol = torch.where(
                has_win_vol, win_vol, self._last_nonzero_vol
            )

        if epoch_counts is None:
            if not bool(self._initialized.any()):
                return logical_count
            return self._emit(
                win_vol=win_vol,
                is_3d=is_3d,
                device=logical_count.device,
            )

        for idx, chunk_len in enumerate(chunk_lens):
            self._ingest_mini_epoch_counts(
                epoch_counts[idx],
                chunk_len,
                nominal_chunk_len,
                volume_divisor=volume_divisor,
            )

        return self._emit(
            win_vol=win_vol,
            is_3d=is_3d,
            device=logical_count.device,
        )

    def _ingest_mini_epoch_counts(
        self,
        counts: torch.Tensor,
        chunk_len: int,
        nominal_chunk_len: int,
        *,
        volume_divisor: float = 1.0,
    ) -> None:
        assert self._num is not None
        assert self._den is not None
        assert self._loss_num is not None
        assert self._loss_den is not None
        assert self._initialized is not None

        cfg = self.config
        num_experts = counts.shape[1]
        vol = counts.sum(dim=-1)
        active = vol > 0.0
        if not bool(active.any()):
            return

        prob = counts / vol.clamp_min(_SAFE_DENOM_MIN).unsqueeze(-1)
        time_scale = min(1.0, float(chunk_len) / float(nominal_chunk_len))
        eff_vol = vol / float(volume_divisor)
        prior_mass = cfg.prior_pseudocount * float(num_experts)
        ds = torch.where(active, time_scale * (eff_vol / (eff_vol + prior_mass)), 0.0)

        was_init = self._initialized & active
        if bool(was_init.any()):
            # Score every timescale out-of-sample before updating the bank.
            prev_pred = self._num / self._den.clamp_min(_SAFE_DENOM_MIN).unsqueeze(-1)
            tv_err = 0.5 * (prev_pred - prob.unsqueeze(0)).abs().sum(dim=-1)
            ds_was = torch.where(was_init, ds, 0.0)
            gamma = torch.exp2(ds_was * (-1.0 / cfg.loss_halflife))
            self._loss_num.mul_(gamma.unsqueeze(0)).addcmul_(
                ds_was.unsqueeze(0), tv_err
            )
            self._loss_den.mul_(gamma).add_(ds_was)

        decay = torch.exp2(ds.unsqueeze(0) * self._inv_halflives)
        self._num.mul_(decay.unsqueeze(-1)).addcmul_(
            ds.view(1, -1, 1), prob.unsqueeze(0)
        )
        self._den.mul_(decay).add_(ds.unsqueeze(0))
        self._initialized |= active

    def _emit(
        self,
        *,
        win_vol: torch.Tensor,
        is_3d: bool,
        device: torch.device,
    ) -> torch.Tensor:
        assert self._num is not None
        assert self._den is not None
        assert self._loss_num is not None
        assert self._loss_den is not None
        assert self._last_nonzero_vol is not None
        assert self._initialized is not None

        cfg = self.config
        preds = self._num / self._den.clamp_min(_SAFE_DENOM_MIN).unsqueeze(-1)
        has_loss = self._initialized & (self._loss_den > 0.0)
        raw_loss = self._loss_num / self._loss_den.clamp_min(_SAFE_DENOM_MIN).unsqueeze(
            0
        )
        avg_loss = torch.where(has_loss.unsqueeze(0), raw_loss, 0.0)
        min_loss = avg_loss.min(dim=0, keepdim=True).values
        rel_regret = torch.where(
            has_loss.unsqueeze(0),
            (avg_loss - min_loss) / (min_loss + cfg.regret_eps),
            0.0,
        )
        exponent = torch.clamp(cfg.hedge_eta * rel_regret, max=_MAX_HEDGE_EXPONENT)
        unnorm = self._prior * torch.exp(-exponent)
        weights = unnorm / unnorm.sum(dim=0, keepdim=True)
        weights = torch.where(self._initialized.unsqueeze(0), weights, 0.0)

        blended_prob = (weights.unsqueeze(-1) * preds).sum(dim=0)
        layer_scale = torch.where(
            self._initialized,
            torch.where(win_vol > 0.0, win_vol, self._last_nonzero_vol),
            0.0,
        )
        out_2d = blended_prob * layer_scale.unsqueeze(-1)

        self._last_weights = weights.transpose(0, 1).contiguous()
        self._last_avg_loss = avg_loss.transpose(0, 1).contiguous()

        out = out_2d.unsqueeze(0) if is_3d else out_2d
        return out.to(device=device, dtype=torch.float32)
