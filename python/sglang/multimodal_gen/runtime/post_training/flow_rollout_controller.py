# SPDX-License-Identifier: Apache-2.0
"""Per-stream flow-matching rollout controller: the rollout transition and its log-probs."""

from __future__ import annotations

import math
from typing import Any, Callable, Union

import torch

from sglang.multimodal_gen.runtime.post_training.rl_dataclasses import (
    RolloutDebugTensors,
    RolloutDitTrajectory,
    RolloutStreamData,
)

_LOG_SQRT_2PI = math.log(math.sqrt(2 * math.pi))


def truncate_rollout_sigmas(
    sigmas: torch.Tensor | list[float], *, stop_step_index: int
) -> torch.Tensor | list[float]:
    """Keep steps 0..stop_step_index of a sigma grid and send the last one to the
    terminal sigma. ``stop_step_index == -1`` stops before step 0 (zero denoising
    steps) and keeps only ``sigmas[:1]`` (the step-0 sigma)."""
    num_steps = len(sigmas) - 1
    if not -1 <= stop_step_index < num_steps:
        raise ValueError(
            f"rollout_stop_step_index must be in [-1, {num_steps}), got {stop_step_index}"
        )
    if stop_step_index == -1:
        return sigmas[:1]
    end = stop_step_index + 1
    if isinstance(sigmas, torch.Tensor):
        return torch.cat([sigmas[:end], sigmas[-1:]])
    return sigmas[:end] + sigmas[-1:]


class FlowRolloutController:
    """Rollout controller of one latent stream of one request, shared by every
    flow-matching model: the schedule the loop runs, its SDE/CPS/ODE transition
    and the per-step log-probs.
    """

    def __init__(
        self,
        *,
        sde_type: str,
        noise_level: float,
        log_prob_no_const: bool,
        debug_mode: bool,
        sde_step_indices: list[int] | None,
        generator: Union[torch.Generator, list[torch.Generator]],
        return_dit_trajectory: bool,
        return_step_indices: list[int] | None,
        shard_for_sp: Callable[[Any, torch.Tensor], torch.Tensor],
        gather_for_sp: Callable[[Any, torch.Tensor], torch.Tensor],
        sigmas: torch.Tensor,
        timesteps: torch.Tensor,
        latents_shape: tuple,
        ode_transition: Callable[..., torch.Tensor] | None = None,
    ) -> None:
        self.sde_type = sde_type
        self.noise_level = noise_level
        self.log_prob_no_const = log_prob_no_const
        self.debug_mode = debug_mode
        self.sde_step_indices = sde_step_indices
        self.generator = generator
        self.return_dit_trajectory = return_dit_trajectory
        self.return_step_indices = return_step_indices
        # Shard a full-shape tensor to this rank / gather [B, T, ...] stacks back. Both
        # read the request's live SP state, so the request is passed in per call.
        self.shard_for_sp = shard_for_sp
        self.gather_for_sp = gather_for_sp
        # FlowGRPO's sigma_max: sigmas[1] of the model's grid, used in place of
        # sigma == 1 so the SDE std never divides by 1 - sigma = 0. Fixed here, so
        # a later stop_at(0) still draws the full rollout's noise at step 0.
        self.sigma_max = sigmas[min(1, len(sigmas) - 1)].item()
        if len(sigmas) != len(timesteps) + 1:
            raise ValueError(
                f"a rollout schedule of {len(timesteps)} timesteps needs exactly "
                f"{len(timesteps) + 1} sigmas (the terminal included), got {len(sigmas)}"
            )
        # The [T] timesteps the loop iterates and the [T+1] sigma grid they index,
        # terminal included; stop_at cuts both.
        self.uncut_sigmas = sigmas.detach().cpu().clone()
        self.uncut_timesteps = timesteps.detach().cpu().clone()
        self.sigmas = sigmas
        self.timesteps = timesteps
        self.initial_timestep = (
            timesteps[0].detach().clone()
            if len(timesteps) > 0
            else timesteps.new_zeros(())
        )
        self.uncut_num_steps = len(timesteps)
        self.latents_shape = latents_shape
        # Full-shape pre-SP initial noise captured only for zero-step rollouts
        # (rollout_stop_step_index == -1) so rollout_hooks can finalize without
        # entering the denoising loop.
        self.initial_latents: torch.Tensor | None = None
        # The model's own deterministic update, called as
        # ode_transition(model_output=, sample=, step_index=) on ODE steps;
        # None means the flow-matching Euler update sample + dt * model_output.
        self.ode_transition = ode_transition
        self.noise_buffer: torch.Tensor | None = None

        self.local_log_prob_sum: list[torch.Tensor] = []
        self.local_log_prob_count: list[torch.Tensor] = []

        self.local_variance_noises: list[torch.Tensor] = []
        self.local_prev_sample_means: list[torch.Tensor] = []
        self.local_noise_std_devs: list[torch.Tensor] = []
        self.local_model_outputs: list[torch.Tensor] = []

        self.step_latents: list[torch.Tensor] = []
        self.step_latent_indices: list[int] = []
        self.step_timesteps: list[torch.Tensor] = []

        # Set by collect_rollout_stream_data at the loop end, read at publish.
        self.stream_data: RolloutStreamData | None = None

    def stop_at(self, stop_step_index: int) -> None:
        """Keep steps 0..stop_step_index; the last one steps to the terminal sigma.
        ``stop_step_index == -1`` stops before step 0 (empty ``timesteps``, zero steps)."""
        self.sigmas = truncate_rollout_sigmas(
            self.sigmas, stop_step_index=stop_step_index
        )
        self.timesteps = self.timesteps[: stop_step_index + 1]

    def _reset_rollout_debug_tensors(self) -> None:
        self.local_variance_noises = []
        self.local_prev_sample_means = []
        self.local_noise_std_devs = []
        self.local_model_outputs = []

    def append_local_rollout_debug_tensors(
        self,
        *,
        variance_noise: torch.Tensor,
        prev_sample_mean: torch.Tensor,
        noise_std_dev: torch.Tensor,
        model_output: torch.Tensor,
    ) -> None:
        batch_size = variance_noise.shape[0]
        # the underlying noise buffer in self.noise_buffer is reused.
        self.local_variance_noises.append(variance_noise.clone())
        self.local_prev_sample_means.append(prev_sample_mean)
        self.local_noise_std_devs.append(noise_std_dev.expand((batch_size, 1)))
        self.local_model_outputs.append(model_output)

    def consume_local_rollout_debug_tensors(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        variance_noises = torch.stack(self.local_variance_noises, dim=1)
        prev_sample_means = torch.stack(self.local_prev_sample_means, dim=1)
        noise_std_devs = torch.stack(self.local_noise_std_devs, dim=1)
        model_outputs = torch.stack(self.local_model_outputs, dim=1)
        self._reset_rollout_debug_tensors()
        return variance_noises, prev_sample_means, noise_std_devs, model_outputs

    def collect_rollout_debug_tensors(self, batch: Any) -> RolloutDebugTensors:
        """
        Consume rollout debug tensors and merge for all SP ranks.

        Returns rollout debug tensors with shape [B, T, ...].
        """
        if not self.local_variance_noises:
            batch_size = self.latents_shape[0]
            empty_latents = torch.empty((batch_size, 0, *self.latents_shape[1:]))
            return RolloutDebugTensors(
                rollout_variance_noises=empty_latents,
                rollout_prev_sample_means=empty_latents.clone(),
                rollout_noise_std_devs=torch.empty((batch_size, 0, 1)),
                rollout_model_outputs=empty_latents.clone(),
            )
        variance_noises, prev_sample_means, noise_std_devs, model_outputs = (
            self.consume_local_rollout_debug_tensors()
        )

        variance_noises = self.gather_for_sp(batch, variance_noises)
        prev_sample_means = self.gather_for_sp(batch, prev_sample_means)
        model_outputs = self.gather_for_sp(batch, model_outputs)
        # noise_std_devs is same on every device, not a sharded latent tensor.

        return RolloutDebugTensors(
            rollout_variance_noises=variance_noises.cpu(),
            rollout_prev_sample_means=prev_sample_means.cpu(),
            rollout_noise_std_devs=noise_std_devs.cpu(),
            rollout_model_outputs=model_outputs.cpu(),
        )

    def transition(
        self,
        *,
        batch: Any,
        model_output: torch.FloatTensor,
        sample: torch.FloatTensor,
        current_sigma: torch.FloatTensor,
        next_sigma: torch.FloatTensor,
        dt: torch.FloatTensor,
        generator: Any,
        step_index: int,
        timestep: Any,
    ) -> torch.FloatTensor:
        """Stand-in for ``scheduler._transition``, passed as ``step(transition=...)``
        with ``batch`` bound by ``rollout_step_kwargs``;
        ``sample`` arrives already upcast to fp32 by ``step()``.

        Steps on the controller's own schedule: the scheduler's ``next_sigma`` and
        ``dt`` are not used, so a requested stop sends the last step to the
        terminal sigma without reading the scheduler's grid. Draws variance
        noise from the generators it was created with, so the caller's
        ``generator`` argument is not used either. Records ``sample`` as the
        step's x_t before advancing it.
        """
        if current_sigma.dim() != 0:
            raise ValueError("Rollout does not support per-token timesteps")
        if step_index >= len(self.timesteps):
            raise ValueError(
                f"denoising step {step_index} is past the rollout schedule of "
                f"{len(self.timesteps)} steps; a rollout loop must iterate the "
                "controller's timesteps"
            )
        self.record_trajectory_step(
            latents=sample, timestep_value=timestep, step_index=step_index
        )
        return self.flow_sde_sampling(
            batch=batch,
            model_output=model_output,
            sample=sample,
            current_sigma=current_sigma,
            # CFG parallel: the scheduler's grid is on this rank's GPU, ours on rank 0's.
            next_sigma=self.sigmas[step_index + 1].to(current_sigma.device),
            step_index=step_index,
        )

    def _get_or_create_rollout_noise_buffer(
        self,
        full_shape: tuple,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Get or create the reusable noise buffer (local or full shape) for rollout."""
        buffer = self.noise_buffer
        if (
            buffer is None
            or buffer.shape != full_shape
            or buffer.dtype != dtype
            or buffer.device != device
        ):
            buffer = torch.empty(full_shape, device=device, dtype=dtype)
            self.noise_buffer = buffer
        return buffer

    def _rollout_variance_noise(
        self,
        batch: Any,
        model_output: torch.FloatTensor,
    ) -> torch.FloatTensor:
        """Generate variance noise from this controller's generators; a list gives
        one per batch item."""
        assert self.generator is not None, "Generator must be provided"

        device = model_output.device
        dtype = model_output.dtype
        local_shape = tuple(model_output.shape)

        B = local_shape[0]
        if isinstance(self.generator, torch.Generator):
            assert B == 1, "Generator must be a list if batch size is not 1"
            generators = [self.generator]
        else:
            assert len(self.generator) == B, (
                "Generator list must have the same length as batch size"
            )
            generators = self.generator

        buffer = self._get_or_create_rollout_noise_buffer(
            self.latents_shape, device, dtype
        )
        for i in range(B):
            row = buffer[i : i + 1]
            generator = generators[i]
            if generator.device.type == device.type:
                torch.randn(row.shape, out=row, generator=generator)
            else:
                # LTX-2 defaults to CPU generators even when latents are on CUDA.
                row.copy_(
                    torch.randn(
                        row.shape,
                        device=generator.device,
                        dtype=dtype,
                        generator=generator,
                    )
                )

        sharded_noise = self.shard_for_sp(batch, buffer)
        if tuple(sharded_noise.shape) != local_shape:
            raise ValueError(
                "Rollout SP noise shape mismatch after shard. "
                f"Expected local_shape={local_shape}, got {tuple(sharded_noise.shape)}."
            )
        return sharded_noise

    def flow_sde_sampling(
        self,
        batch: Any,
        model_output: torch.FloatTensor,
        sample: torch.FloatTensor,
        current_sigma: torch.FloatTensor,
        next_sigma: torch.FloatTensor,
        step_index: int,
    ) -> torch.Tensor:
        """Flow rollout step for log-prob / sampling (see FlowGRPO-style references).

        ``sde_type`` (from the request's ``rollout_sde_type``):

        1. ``"sde"``: Standard stochastic differential equation transition (Gaussian).
        2. ``"cps"``: Coupled Particle Sampling.
        3. ``"ode"``: Deterministic ODE step (no diffusion noise).
        """
        if not self.log_prob_no_const and self.sde_type != "ode":
            assert self.noise_level > 0, (
                "True log-probability computation requires a non-zero noise level."
            )

        dt = next_sigma - current_sigma

        if (
            self.sde_type != "ode"
            and self.sde_step_indices is not None
            and step_index not in self.sde_step_indices
        ):
            effective_sde_type = "ode"
        else:
            effective_sde_type = self.sde_type

        # sde/cps: cast to fp32 to match flowGRPO semantics and avoid the
        # 0-dim-fp32 wrapped-scalar promotion demoting log-prob to bf16.
        # ode: keep dtypes unchanged so rollout(ode) stays bit-exact with
        # rollout=False (scheduling_flow_match_euler_discrete.step()).
        # log_prob is computed on the full pre-shard noise buffer so SP ranks
        # produce identical sums — see collect_rollout_log_probs().
        if effective_sde_type == "sde":
            model_output = model_output.float()
            sample = sample.float()
            variance_noise = self._rollout_variance_noise(batch, model_output)
            full_variance_noise = self.noise_buffer
            std_dev_t = (
                torch.sqrt(
                    current_sigma
                    / (
                        1
                        - torch.where(
                            torch.isclose(current_sigma, current_sigma.new_tensor(1.0)),
                            self.sigma_max,
                            current_sigma,
                        )
                    )
                )
                * self.noise_level
            )
            noise_std_dev = std_dev_t * torch.sqrt(-1 * dt)
            prev_sample_mean = (
                sample * (1 + std_dev_t**2 / (2 * current_sigma) * dt)
                + model_output
                * (1 + std_dev_t**2 * (1 - current_sigma) / (2 * current_sigma))
                * dt
            )

            weighted_variance_noise = variance_noise * noise_std_dev
            prev_sample = prev_sample_mean + weighted_variance_noise

        elif effective_sde_type == "cps":
            model_output = model_output.float()
            sample = sample.float()
            variance_noise = self._rollout_variance_noise(batch, model_output)
            full_variance_noise = self.noise_buffer
            std_dev_t = next_sigma * math.sin(self.noise_level * math.pi / 2)
            noise_std_dev = std_dev_t
            pred_original_sample = sample - current_sigma * model_output
            noise_estimate = sample + model_output * (1 - current_sigma)
            prev_sample_mean = pred_original_sample * (
                1 - next_sigma
            ) + noise_estimate * torch.sqrt(next_sigma**2 - std_dev_t**2)

            weighted_variance_noise = variance_noise * noise_std_dev
            prev_sample = prev_sample_mean + weighted_variance_noise

        elif effective_sde_type == "ode":
            if self.ode_transition is None:
                prev_sample = sample + dt * model_output
            else:
                prev_sample = self.ode_transition(
                    model_output=model_output, sample=sample, step_index=step_index
                )
            prev_sample_mean = prev_sample
            variance_noise = torch.zeros_like(model_output) if self.debug_mode else None
            noise_std_dev = torch.zeros(
                (), device=model_output.device, dtype=model_output.dtype
            )
            # Only enforce the "no full log-prob with ODE" constraint when the
            # user explicitly chose ODE globally.
            if self.sde_type == "ode":
                assert self.log_prob_no_const, (
                    "p_ode is always 0, true log_prob is meaningless, set rollout_log_prob_no_const to True to enable log_prob computation"
                )

        else:
            raise ValueError(f"Unsupported sde_type: {self.sde_type}")

        # log_prob is computed on the full pre-shard latents shape (not
        # model_output's local SP shard) so every SP rank sums over the same
        # element count -- see the comment above on full_variance_noise.
        reduce_dims = list(range(1, len(self.latents_shape)))
        local_elem_count = model_output.new_full(
            (self.latents_shape[0],),
            float(math.prod(self.latents_shape[1:])),
            dtype=torch.float32,
        )

        if effective_sde_type == "ode":
            # p_ode is always 0: skip allocating and summing a full-size zero
            # tensor for a result that is deterministically zero.
            log_prob_local_sum = local_elem_count.new_zeros(local_elem_count.shape)
        elif self.log_prob_no_const:
            log_prob_local_sum = -((full_variance_noise * noise_std_dev) ** 2).sum(
                dim=reduce_dims
            )
        else:
            # -((fvn*std)**2) / (2*std**2) == -0.5*fvn**2 (std cancels, it is a
            # scalar here); -log(std) - C is the same scalar at every position,
            # so summed over reduce_dims it is just local_elem_count * that
            # scalar. Moving both out of the per-element sum turns 2 full-size
            # elementwise passes (divide, then two broadcast subtracts) into a
            # single reduction plus a cheap per-batch-row correction.
            log_prob_local_sum = -0.5 * (full_variance_noise**2).sum(
                dim=reduce_dims
            ) - local_elem_count * (torch.log(noise_std_dev) + _LOG_SQRT_2PI)

        if self.debug_mode:
            self.append_local_rollout_debug_tensors(
                variance_noise=variance_noise,
                prev_sample_mean=prev_sample_mean,
                noise_std_dev=noise_std_dev,
                model_output=model_output,
            )

        self.append_local_rollout_log_probs(log_prob_local_sum, local_elem_count)

        return prev_sample

    def append_local_rollout_log_probs(
        self,
        log_prob_sum: torch.Tensor,
        log_prob_count: torch.Tensor,
    ) -> None:
        self.local_log_prob_sum.append(log_prob_sum)
        self.local_log_prob_count.append(log_prob_count)

    def consume_local_rollout_log_probs(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # [B, T]: batch dim 0, denoising step dim 1
        values_sum = torch.stack(self.local_log_prob_sum, dim=1)
        values_count = torch.stack(self.local_log_prob_count, dim=1)
        self.local_log_prob_sum = []
        self.local_log_prob_count = []
        return values_sum, values_count

    def collect_rollout_log_probs(self) -> torch.Tensor:
        """Per-step sums are already computed on the full pre-shard noise
        buffer inside flow_sde_sampling, so every SP rank holds identical
        values here and no all-reduce is needed."""
        if not self.local_log_prob_sum:
            return torch.empty((self.latents_shape[0], 0), dtype=torch.float32)

        trajectory_log_prob_sum, trajectory_log_prob_count = (
            self.consume_local_rollout_log_probs()
        )
        rollout_log_probs_tensor = trajectory_log_prob_sum / trajectory_log_prob_count
        return rollout_log_probs_tensor.cpu()

    def record_trajectory_step(
        self,
        latents: torch.Tensor,
        timestep_value: torch.Tensor,
        step_index: int,
    ) -> None:
        if not self.return_dit_trajectory:
            return

        self.step_timesteps.append(timestep_value.detach())
        if (
            self.return_step_indices is not None
            and step_index not in self.return_step_indices
        ):
            return

        self.step_latents.append(latents.detach())
        self.step_latent_indices.append(step_index)

    def collect_rollout_stream_data(
        self,
        *,
        batch: Any,
        final_latents: torch.Tensor,
        num_inference_steps: int,
        final_timestep: torch.Tensor,
        gather_latents_for_sp: bool = True,
    ) -> None:
        """Pack what the loop recorded for this stream into ``stream_data``."""
        num_schedule_steps = len(self.timesteps)
        if num_inference_steps != num_schedule_steps:
            raise ValueError(
                f"the denoising loop ran {num_inference_steps} steps but the rollout "
                f"schedule has {num_schedule_steps}; a rollout loop must iterate the "
                "controller's timesteps"
            )
        stream_data = RolloutStreamData(
            rollout_log_probs=self.collect_rollout_log_probs(),
            rollout_sde_kernel={
                "rollout_sde_type": self.sde_type,
                "rollout_noise_level": self.noise_level,
                "rollout_log_prob_no_const": self.log_prob_no_const,
            },
        )
        if self.debug_mode:
            stream_data.rollout_debug_tensors = self.collect_rollout_debug_tensors(
                batch
            )
        # When zero denoising steps ran (rollout_stop_step_index == -1), final_latents
        # is the untouched initial noise at step 0, whose timestep is initial_timestep
        # (matching sigmas == [sigma_0]), not the terminal denoised timestep 0.
        recorded_final_timestep = (
            self.initial_timestep if num_inference_steps == 0 else final_timestep
        )
        self.record_trajectory_step(
            latents=final_latents,
            timestep_value=recorded_final_timestep,
            step_index=num_inference_steps,
        )
        if self.step_latents:
            stacked_latents = torch.stack(self.step_latents, dim=1)
            if gather_latents_for_sp:
                stacked_latents = self.gather_for_sp(batch, stacked_latents)
            stream_data.dit_trajectory = RolloutDitTrajectory(
                latents=stacked_latents.cpu(),
                timesteps=torch.stack(self.step_timesteps).cpu(),
                sigmas=self.sigmas.detach().cpu().clone(),
                latent_step_indices=torch.tensor(
                    self.step_latent_indices, dtype=torch.long
                ),
                uncut_timesteps=(
                    self.uncut_timesteps if num_inference_steps == 0 else None
                ),
                uncut_sigmas=(self.uncut_sigmas if num_inference_steps == 0 else None),
            )
        self.stream_data = stream_data
