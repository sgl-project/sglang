# SPDX-License-Identifier: Apache-2.0
"""Rollout (RL) glue for the MiniMax H3 denoise loop.

H3 has no scheduler: its loop updates packed video and audio target rows in
place. Each stream still gets a shared ``FlowRolloutController``; this module
adapts the H3 rows to it and records the denoising env.
"""

from __future__ import annotations

from typing import Any, Callable

import torch

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.post_training.rl_rollout import (
    AUDIO_STREAM,
    PRIMARY_STREAM,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
    MINIMAX_H3_AUDIO_ROW_WIDTH,
    MINIMAX_H3_VIDEO_ROW_WIDTH,
    _minimax_h3_update_target_rows_,
)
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

# Advances one stream's [n, C] target rows in place: (rows, velocity, step).
RolloutStep = Callable[[torch.Tensor, torch.Tensor, int], None]


def _replay_timesteps(sigmas: list[float]) -> torch.Tensor:
    # miles_diffusion's H3 replay reads the trajectory timestep back as sigma.
    return torch.tensor(sigmas[:-1], dtype=torch.float32) * 1000.0


def _cut_at_stop_step(sigmas: list[float], stop_step_index: int | None) -> list[float]:
    if stop_step_index is None:
        return sigmas
    return truncate_rollout_sigmas(sigmas, stop_step_index=stop_step_index)


def _serving_ode_transition(
    sigmas: list[float], *, device: torch.device
) -> Callable[..., torch.Tensor]:
    """The loop's serving update as a controller ``ode_transition``, on the per-step
    fp32 operands ``minimax_h3_denoise_loop`` precomputes, computed the same way."""
    step_t = torch.tensor(
        [1.0 - sigma for sigma in sigmas[:-1]], dtype=torch.float32, device=device
    )
    sigmas_t = torch.tensor(sigmas, dtype=torch.float32, device=device)
    sigma_t = 1.0 - step_t
    sigma_ratios = sigmas_t[1:] / sigmas_t[:-1]
    one_minus_sigma_ratios = 1.0 - sigma_ratios

    def ode_transition(
        *, model_output: torch.Tensor, sample: torch.Tensor, step_index: int
    ) -> torch.Tensor:
        # The controller keeps ``sample`` as the step's recorded x_t.
        rows = sample[0].clone()
        _minimax_h3_update_target_rows_(
            rows,
            -model_output[0],
            sigma_t=sigma_t[step_index],
            sigma_curr=sigmas[step_index],
            sigma_ratio=sigma_ratios[step_index],
            one_minus_sigma_ratio=one_minus_sigma_ratios[step_index],
            denoised_scratch=torch.empty_like(rows),
        )
        return rows[None]

    return ode_transition


def _stream_rollout_step(
    batch: Req, stream: str, sigmas: list[float], *, device: torch.device
) -> RolloutStep | None:
    """Adapt the stream's target rows to its controller's transition, which takes
    the flow-matching ``model_output = -v`` and a ``[1, n, C]`` sample."""
    transition = rollout_step_kwargs(batch, stream=stream).get("transition")
    if transition is None:
        return None
    sigmas_t = torch.tensor(sigmas, dtype=torch.float32, device=device)
    replay_timesteps = _replay_timesteps(sigmas)

    def step(rows: torch.Tensor, velocity: torch.Tensor, step_index: int) -> None:
        # The controller records the sample it is given without a copy, while
        # the loop updates its rows in place.
        prev_sample = transition(
            model_output=(-velocity)[None],
            sample=rows[None].clone(),
            current_sigma=sigmas_t[step_index],
            next_sigma=sigmas_t[step_index + 1],
            dt=sigmas_t[step_index + 1] - sigmas_t[step_index],
            generator=None,
            step_index=step_index,
            timestep=replay_timesteps[step_index],
        )
        rows.copy_(prev_sample[0])

    return step


def prepare_minimax_h3_rollout(
    batch: Req,
    *,
    sigmas_video: list[float],
    sigmas_audio: list[float],
    initial_video_rows: torch.Tensor,
    initial_audio_rows: torch.Tensor,
    device: torch.device,
    pipeline_config: Any,
    pdd_enabled: bool = False,
) -> tuple[list[float], list[float]]:
    """Prepare both streams and return the (video, audio) sigma grids the loop
    runs, cut at the rollout stop step; call it before anything reads the step count.

    ``initial_*_rows`` are the target rows only, ``[n, C]``.
    """
    if not batch.rollout:
        return sigmas_video, sigmas_audio
    if batch.rollout_stop_step_index == -1 and (
        pdd_enabled or envs.SGLANG_DIFFUSION_MINIMAX_H3_PDD_HEADS
    ):
        raise ValueError(
            "MiniMax-H3 zero-step rollout (rollout_stop_step_index=-1) is not "
            "supported when PDD heads are active because PDD scales initial "
            "noise by sigma_0 inside the denoising loop"
        )
    shard_for_sp, gather_for_sp = pipeline_config_sp_fns(pipeline_config)
    cut_sigmas = {}
    for stream, sigmas, rows in (
        (PRIMARY_STREAM, sigmas_video, initial_video_rows),
        (AUDIO_STREAM, sigmas_audio, initial_audio_rows),
    ):
        # The loop and its ODE update run on the cut grid; the hook takes the
        # uncut one, which sigma_max comes from.
        cut_sigmas[stream] = _cut_at_stop_step(sigmas, batch.rollout_stop_step_index)
        prepare_rollout_if_enabled(
            batch=batch,
            stream=stream,
            scheduler=None,
            sigmas=torch.tensor(sigmas, dtype=torch.float32),
            timesteps=_replay_timesteps(sigmas),
            latents=rows[None],
            shard_for_sp=shard_for_sp,
            gather_for_sp=gather_for_sp,
            ode_transition=_serving_ode_transition(cut_sigmas[stream], device=device),
        )
    return cut_sigmas[PRIMARY_STREAM], cut_sigmas[AUDIO_STREAM]


def minimax_h3_rollout_step_kwargs(
    batch: Req,
    *,
    sigmas_video: list[float],
    sigmas_audio: list[float],
    device: torch.device,
) -> dict[str, RolloutStep]:
    """The rollout-only keyword arguments of ``minimax_h3_denoise_loop``: the
    rollout step of each stream that has a controller. Empty for a serving
    request, so that loop call is unchanged."""
    steps = {
        "video_rollout_step": _stream_rollout_step(
            batch, PRIMARY_STREAM, sigmas_video, device=device
        ),
        "audio_rollout_step": _stream_rollout_step(
            batch, AUDIO_STREAM, sigmas_audio, device=device
        ),
    }
    return {name: step for name, step in steps.items() if step is not None}


def record_minimax_h3_rollout_env(
    batch: Req,
    *,
    text_embeddings: torch.Tensor,
    packed: dict[str, Any],
    token_tags: torch.Tensor,
    reference_visual_rows: torch.Tensor | None,
    reference_audio_rows: torch.Tensor | None,
    imgvid_noise_aug: float,
    audio_noise_aug: float,
    pipeline_config: Any,
) -> None:
    """Record the cond branch's env under the names miles_diffusion's H3 replay
    reads; a request that does not ask for the env builds nothing.

    ``reference_*_rows`` are the noised rows the loop pins every step. A request
    that pins any exports both kinds, an absent kind as an empty tensor: the
    replay writes both whenever it sees one.
    """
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
    env = {
        "encoder_hidden_states": text_embeddings,
        "h3_packed_layout": packed,
        "h3_token_tags": token_tags,
    }
    if reference_visual_rows is not None or reference_audio_rows is not None:
        env.update(
            h3_reference_visual=(
                reference_visual_rows
                if reference_visual_rows is not None
                else torch.empty(0, MINIMAX_H3_VIDEO_ROW_WIDTH)
            ),
            h3_reference_audio=(
                reference_audio_rows
                if reference_audio_rows is not None
                else torch.empty(0, MINIMAX_H3_AUDIO_ROW_WIDTH)
            ),
            h3_reference_visual_timestep=imgvid_noise_aug,
            h3_reference_audio_timestep=audio_noise_aug,
        )
    # cfg-distilled: one forward per step, no unconditional branch.
    init_rollout_env_if_enabled(
        batch=batch,
        pos_cond_kwargs=env,
        neg_cond_kwargs=None,
        pipeline_config=pipeline_config,
    )


def finalize_minimax_h3_rollout(
    batch: Req,
    *,
    video_rows: torch.Tensor,
    audio_rows: torch.Tensor,
    positive: Any,
    num_inference_steps: int,
    pipeline_config: Any,
) -> None:
    if not batch.rollout:
        return
    for stream, target_rows in (
        (PRIMARY_STREAM, video_rows[positive.video_target_slice]),
        (AUDIO_STREAM, audio_rows[positive.audio_target_slice]),
    ):
        finalize_rollout_if_enabled(
            batch=batch,
            stream=stream,
            latents=target_rows[None],
            num_inference_steps=num_inference_steps,
            final_timestep=torch.zeros(()),
        )
    publish_rollout_if_enabled(batch=batch, pipeline_config=pipeline_config)


__all__ = [
    "finalize_minimax_h3_rollout",
    "minimax_h3_rollout_step_kwargs",
    "prepare_minimax_h3_rollout",
    "record_minimax_h3_rollout_env",
]
