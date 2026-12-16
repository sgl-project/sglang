# SPDX-License-Identifier: Apache-2.0
"""Rollout hooks for denoise loops.

A loop calls ``prepare_rollout_if_enabled`` before SP sharding,
``init_rollout_env_if_enabled`` at the loop start and
``finalize_rollout_if_enabled`` at the loop end, and passes
``**rollout_step_kwargs(batch)`` to ``scheduler.step``. Every hook is a no-op for
serving requests.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import torch

from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from sglang.multimodal_gen.runtime.post_training.flow_rollout_controller import (
    FlowRolloutController,
)
from sglang.multimodal_gen.runtime.post_training.rl_dataclasses import (
    RolloutDenoisingEnv,
    RolloutDitTrajectory,
    RolloutTrajectoryData,
)

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req

# Key of the image/video latent stream in ``Req.rollout_controllers``.
VISUAL_STREAM = "visual"


def _kwargs_to_cpu(d: Any) -> Any:
    if isinstance(d, torch.Tensor):
        return d.detach().cpu()
    if isinstance(d, dict):
        return {k: _kwargs_to_cpu(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_kwargs_to_cpu(v) for v in d]
    if isinstance(d, tuple):
        return tuple(_kwargs_to_cpu(v) for v in d)
    return d


def rollout_step_kwargs(batch: Req) -> dict[str, Any]:
    """The rollout-only keyword arguments of ``scheduler.step`` for this request:
    the visual-stream controller's ``transition``. Empty for a serving request, so
    its step call is unchanged and works with any scheduler."""
    current_rollout_controller = batch.rollout_controllers.get(VISUAL_STREAM)
    if current_rollout_controller is None:
        return {}
    return {
        "transition": functools.partial(
            current_rollout_controller.transition, batch=batch
        )
    }


def _build_scheduler_rollout_controller(
    *, batch: Req, pipeline_config: Any
) -> FlowRolloutController:
    """The visual-stream controller of a loop that steps ``batch.scheduler``."""
    scheduler = batch.scheduler
    if not isinstance(scheduler, FlowMatchEulerDiscreteScheduler):
        raise ValueError(f"Scheduler {type(scheduler)} does not support rollout")

    def gather_for_sp(batch: Req, stacked_latents: torch.Tensor) -> torch.Tensor:
        if not batch.did_sp_shard_latents or stacked_latents.ndim < 2:
            return stacked_latents
        # Reuse the pipeline's layout for each step of the [B, T, ...] trajectory.
        rows = stacked_latents.flatten(0, 1).contiguous()
        gathered = pipeline_config.gather_latents_for_sp(rows, batch=batch)
        return gathered.unflatten(0, stacked_latents.shape[:2])

    return FlowRolloutController(
        sde_type=batch.rollout_sde_type,
        noise_level=float(batch.rollout_noise_level),
        log_prob_no_const=batch.rollout_log_prob_no_const,
        debug_mode=batch.rollout_debug_mode,
        sde_step_indices=batch.rollout_sde_step_indices,
        generator=batch.generator,
        return_dit_trajectory=batch.rollout_return_dit_trajectory,
        return_step_indices=batch.rollout_return_step_indices,
        shard_for_sp=lambda batch, latents: pipeline_config.shard_latents_for_sp(
            batch=batch, latents=latents
        )[0],
        gather_for_sp=gather_for_sp,
        sigmas=scheduler.sigmas,
        latents_shape=tuple(batch.latents.shape),
    )


def prepare_rollout_if_enabled(*, batch: Req, pipeline_config: Any) -> None:
    """Create the rollout controller of the visual stream of this request.

    Must run before SP sharding so the controller records the full latent shape.
    """
    if not batch.rollout:
        return
    batch.rollout_controllers = {
        VISUAL_STREAM: _build_scheduler_rollout_controller(
            batch=batch, pipeline_config=pipeline_config
        )
    }


def init_rollout_env_if_enabled(
    *,
    batch: Req,
    image_kwargs: dict[str, Any],
    pos_cond_kwargs: dict[str, Any],
    neg_cond_kwargs: dict[str, Any],
    guidance: torch.Tensor | None,
) -> RolloutDenoisingEnv | None:
    """Snapshot conditioning; defer the CPU copy of prompt kwargs until finalize."""
    if not batch.rollout or not batch.rollout_return_denoising_env:
        return None
    return RolloutDenoisingEnv(
        image_kwargs=_kwargs_to_cpu(image_kwargs),
        pos_cond_kwargs=pos_cond_kwargs,
        neg_cond_kwargs=neg_cond_kwargs or None,
        guidance=_kwargs_to_cpu(guidance),
    )


def finalize_rollout_if_enabled(
    *,
    batch: Req,
    latents: torch.Tensor,
    num_inference_steps: int,
    final_timestep: torch.Tensor,
    pipeline_config: Any,
    env: RolloutDenoisingEnv | None,
    rotary_emb=None,
) -> None:
    """Finalize rollout-only outputs.

    Must be called before ``_post_denoising_loop`` so that ``latents`` (the
    last ``scheduler.step`` output) is still SP-sharded and can be gathered
    uniformly with the per-step trajectory latents.
    """
    if not batch.rollout:
        return
    current_rollout_controller = batch.rollout_controllers[VISUAL_STREAM]
    if batch.rollout_trajectory_data is None:
        batch.rollout_trajectory_data = RolloutTrajectoryData()
    batch.rollout_trajectory_data.rollout_log_probs = (
        current_rollout_controller.collect_rollout_log_probs()
    )
    if batch.rollout_debug_mode:
        batch.rollout_trajectory_data.rollout_debug_tensors = (
            current_rollout_controller.collect_rollout_debug_tensors(batch)
        )

    # Append final denoised latent as the (T+1)-th entry (step_index=T),
    # routed through the same filter so rollout_return_step_indices can
    # include/exclude it.
    current_rollout_controller.record_trajectory_step(
        latents=latents,
        timestep_value=final_timestep,
        step_index=num_inference_steps,
    )
    step_latents = current_rollout_controller.step_latents
    if step_latents:
        batch.rollout_trajectory_data.dit_trajectory = RolloutDitTrajectory(
            latents=current_rollout_controller.gather_for_sp(
                batch, torch.stack(step_latents, dim=1)
            ).cpu(),
            timesteps=torch.stack(
                current_rollout_controller.step_timesteps, dim=0
            ).cpu(),
            sigmas=current_rollout_controller.sigmas.detach().cpu().clone(),
        )

    if env is not None:

        def replay_kwargs(kwargs):
            if kwargs is not None and batch.did_sp_shard_latents:
                kwargs = pipeline_config.prepare_rollout_cond_kwargs(
                    batch, kwargs, rotary_emb
                )
            return _kwargs_to_cpu(kwargs)

        env.pos_cond_kwargs = replay_kwargs(env.pos_cond_kwargs)
        env.neg_cond_kwargs = replay_kwargs(env.neg_cond_kwargs)
        batch.rollout_trajectory_data.denoising_env = env

    batch.rollout_controllers = {}
