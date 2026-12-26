# SPDX-License-Identifier: Apache-2.0
"""Rollout (RL) glue for the FLUX.3 Image Klein denoise loop.

FLUX.3 Image has no scheduler and no InputValidationStage: its loop steps a
flat ``[N * L, C]`` packed latent tensor over an explicit sigma grid. This
module adapts that loop to the shared ``rollout_hooks`` and records the
denoising env.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from sglang.multimodal_gen.configs.post_training.rl_rollout import PRIMARY_STREAM
from sglang.multimodal_gen.runtime.pipelines_core.request_utils import (
    normalize_output_seeds,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.post_training.flow_rollout_controller import (
    truncate_rollout_sigmas,
)
from sglang.multimodal_gen.runtime.post_training.rollout_hooks import (
    finalize_rollout_if_enabled,
    init_rollout_env_if_enabled,
    pipeline_config_sp_fns,
    prepare_rollout_if_enabled,
    publish_rollout_if_enabled,
    rollout_step_kwargs,
)


def _replay_timesteps(schedule: Tensor) -> Tensor:
    # miles_diffusion's FLUX.3 config divides trajectory timesteps by 1000.
    return schedule[:-1].to(dtype=torch.float32) * 1000.0


def _serving_ode_transition(schedule: Tensor) -> Callable[..., Tensor]:
    """Match ``denoise_packed``'s Python-float Euler update bit for bit."""
    deltas = [
        (schedule[step + 1] - schedule[step]).item()
        for step in range(len(schedule) - 1)
    ]

    def ode_transition(
        *, model_output: Tensor, sample: Tensor, step_index: int
    ) -> Tensor:
        return sample + deltas[step_index] * model_output

    return ode_transition


def _derive_rollout_seed(request_seed: int) -> int:
    # noise_tokens draws initial latents from a fresh CPU Generator(seed); salting
    # keeps SDE variance noise independent under generator_device="cpu".
    digest = hashlib.sha256(
        f"sglang/flux3_image/rollout/{request_seed}".encode()
    ).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def _ensure_rollout_generator(
    batch: Req, device: torch.device, num_outputs: int
) -> None:
    if batch.generator is not None:
        return
    seeds = normalize_output_seeds(batch.seed or 0, num_outputs_per_prompt=num_outputs)
    generator_device = (
        torch.device("cpu") if batch.generator_device == "cpu" else device
    )
    batch.generator = [
        torch.Generator(device=generator_device).manual_seed(_derive_rollout_seed(seed))
        for seed in seeds
    ]


def _build_branch_env(
    text_tokens: Tensor, text_ids: Tensor, image_ids: Tensor, num_outputs: int
) -> dict[str, Tensor]:
    # Leading batch dim=num_outputs ensures rollout_api slices dim 0 per sample
    # even when L_txt == 1 or L_txt == num_outputs.
    return {
        "encoder_hidden_states": text_tokens.unsqueeze(0).expand(num_outputs, -1, -1),
        "flux3_txt_4d_rope_pos_ids": text_ids.unsqueeze(0).expand(num_outputs, -1, -1),
        "flux3_img_4d_rope_pos_ids": image_ids.unsqueeze(0).expand(num_outputs, -1, -1),
    }


def prepare_flux3_image_rollout_if_enabled(
    batch: Req,
    *,
    schedule: Tensor,
    request_images: list[tuple[tuple[Tensor, Tensor], Tensor]],
    flow_map: bool,
    pipeline_config: Any,
) -> Tensor:
    """Prepare the primary stream controller and return the schedule to step."""
    if not batch.rollout:
        return schedule
    if flow_map:
        raise ValueError(
            "FLUX.3 image rollout does not support the flow-map (distilled) DiT"
        )
    if (
        batch.extra.get("flux3_condition") is not None
        or batch.flux3_mode == "i2i"
        or batch.image_path
    ):
        raise ValueError("FLUX.3 image rollout supports t2i only, not i2i")
    initial_latents = torch.stack([image for (image, _), _ in request_images], dim=0)
    _ensure_rollout_generator(batch, initial_latents.device, len(request_images))
    cut_schedule = (
        truncate_rollout_sigmas(schedule, stop_step_index=batch.rollout_stop_step_index)
        if batch.rollout_stop_step_index is not None
        else schedule
    )
    shard_for_sp, gather_for_sp = pipeline_config_sp_fns(pipeline_config)
    prepare_rollout_if_enabled(
        batch=batch,
        stream=PRIMARY_STREAM,
        scheduler=None,
        sigmas=schedule,
        timesteps=_replay_timesteps(schedule),
        latents=initial_latents,
        shard_for_sp=shard_for_sp,
        gather_for_sp=gather_for_sp,
        ode_transition=_serving_ode_transition(cut_schedule),
    )
    return cut_schedule


def init_flux3_image_rollout_env_if_enabled(
    batch: Req,
    *,
    image_ids: Tensor,
    num_outputs: int,
    pipeline_config: Any,
) -> None:
    """Record the conditional and unconditional CFG branches' denoising env."""
    if not batch.rollout:
        return
    if not batch.rollout_return_denoising_env:
        init_rollout_env_if_enabled(
            batch=batch,
            pos_cond_kwargs=None,
            neg_cond_kwargs=None,
            pipeline_config=pipeline_config,
        )
        return
    negative_text, positive_text = batch.extra["flux3_text"]
    init_rollout_env_if_enabled(
        batch=batch,
        pos_cond_kwargs=_build_branch_env(*positive_text, image_ids, num_outputs),
        neg_cond_kwargs=_build_branch_env(*negative_text, image_ids, num_outputs),
        pipeline_config=pipeline_config,
    )


def flux3_image_rollout_step_kwargs_if_enabled(
    batch: Req,
    *,
    schedule: Tensor,
    device: torch.device,
    num_outputs: int,
) -> dict[str, Callable[..., Tensor]]:
    """Return ``{"transition": ...}`` for ``denoise_packed``, or ``{}`` for serving."""
    transition = rollout_step_kwargs(batch, stream=PRIMARY_STREAM).get("transition")
    if transition is None:
        return {}
    sigmas_t = schedule.to(device=device, dtype=torch.float32)
    replay_timesteps = _replay_timesteps(schedule)

    def step_transition(*, step: int, sample: Tensor, velocity: Tensor) -> Tensor:
        # sample is a chunk(2)[0] view of the packed CFG pair; cloning releases
        # the unconditional half before the trajectory stores the step latent.
        next_sample = transition(
            model_output=velocity.reshape(num_outputs, -1, velocity.shape[-1]),
            sample=sample.clone().reshape(num_outputs, -1, sample.shape[-1]),
            current_sigma=sigmas_t[step],
            next_sigma=sigmas_t[step + 1],
            dt=sigmas_t[step + 1] - sigmas_t[step],
            generator=None,
            step_index=step,
            timestep=replay_timesteps[step],
        )
        return next_sample.reshape(sample.shape)

    return {"transition": step_transition}


def finalize_flux3_image_rollout_if_enabled(
    batch: Req,
    *,
    latents: Tensor,
    num_outputs: int,
    num_inference_steps: int,
    pipeline_config: Any,
) -> None:
    """Finalize the primary stream and publish the request's rollout trajectory."""
    if not batch.rollout:
        return
    finalize_rollout_if_enabled(
        batch=batch,
        stream=PRIMARY_STREAM,
        latents=latents.reshape(num_outputs, -1, latents.shape[-1]),
        num_inference_steps=num_inference_steps,
        final_timestep=torch.zeros(()),
    )
    publish_rollout_if_enabled(batch=batch, pipeline_config=pipeline_config)


__all__ = [
    "finalize_flux3_image_rollout_if_enabled",
    "flux3_image_rollout_step_kwargs_if_enabled",
    "init_flux3_image_rollout_env_if_enabled",
    "prepare_flux3_image_rollout_if_enabled",
]
