# SPDX-License-Identifier: Apache-2.0
"""Rollout (RL) glue for the MAGI-2 Base denoise loop.

The loop advances both latents through one ``step(i, video, audio, v_video, v_audio)``.
A rollout swaps the scheduler behind that call for ``Magi2RolloutSampler``, which steps
each stream through its shared ``FlowRolloutController``. Serving keeps the scheduler.

Every rank holds the full latents: the DiT gathers its velocity.
"""

from __future__ import annotations

from typing import Any

import torch

from sglang.multimodal_gen.configs.post_training.rl_rollout import (
    AUDIO_STREAM,
    PRIMARY_STREAM,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.post_training.flow_rollout_controller import (
    truncate_rollout_sigmas,
)
from sglang.multimodal_gen.runtime.post_training.rollout_hooks import (
    finalize_rollout_if_enabled,
    init_rollout_env_if_enabled,
    prepare_rollout_if_enabled,
    publish_rollout_if_enabled,
    rollout_step_kwargs,
)

# What the loop multiplies a sigma by before the DiT's time embedding.
_TIMESTEP_SCALE = 1000.0


def _unsharded(batch: Req, latents: torch.Tensor) -> torch.Tensor:
    return latents


class _StreamEuler:
    """``Magi2EulerScheduler``'s update of one stream, with its two roundings."""

    def __init__(self, sigmas: torch.Tensor):
        self.sigmas = sigmas

    def __call__(
        self, *, model_output: torch.Tensor, sample: torch.Tensor, step_index: int
    ) -> torch.Tensor:
        dt = self.sigmas[step_index] - self.sigmas[step_index + 1]
        return sample - model_output * dt.to(sample.device)


class Magi2RolloutSampler:
    """The loop's ``step``, each stream through its rollout controller if it has one."""

    def __init__(self, batch: Req, updates: dict[str, _StreamEuler]):
        self.batch = batch
        self.updates = updates

    def step(self, i, video, audio, v_video, v_audio):
        return (
            self._advance(PRIMARY_STREAM, i, video, v_video),
            self._advance(AUDIO_STREAM, i, audio, v_audio),
        )

    def _advance(self, stream, i, sample, velocity):
        update = self.updates[stream]
        transition = rollout_step_kwargs(self.batch, stream=stream).get("transition")
        if transition is None:
            return update(model_output=velocity, sample=sample, step_index=i)
        sigmas = update.sigmas.to(sample.device)
        return transition(
            model_output=velocity[None],
            sample=sample[None],
            current_sigma=sigmas[i],
            next_sigma=sigmas[i + 1],
            dt=sigmas[i + 1] - sigmas[i],
            generator=None,
            step_index=i,
            timestep=update.sigmas[i] * _TIMESTEP_SCALE,
        )[0]


def prepare_magi2_rollout(batch: Req, *, first_frame: torch.Tensor | None) -> Any:
    """The loop's sampler: the request's scheduler, or its rollout stand-in.

    Call it before anything reads ``batch.timesteps``: a stop step cuts both grids.
    """
    if not batch.rollout:
        return batch.scheduler
    if first_frame is not None:
        # Its elements are conditioning, not sampled: they have no log-prob.
        raise ValueError("MAGI-2 does not roll out a request with a first frame")
    updates = {}
    for stream, sigmas, latents in (
        (PRIMARY_STREAM, batch.scheduler.video, batch.latents),
        (AUDIO_STREAM, batch.scheduler.audio, batch.audio_latents),
    ):
        stop = batch.rollout_stop_step_index
        # The hook takes the uncut grid, which its sigma_max comes from.
        updates[stream] = _StreamEuler(
            sigmas
            if stop is None
            else truncate_rollout_sigmas(sigmas, stop_step_index=stop)
        )
        prepare_rollout_if_enabled(
            batch=batch,
            stream=stream,
            scheduler=None,
            sigmas=sigmas,
            timesteps=sigmas[:-1] * _TIMESTEP_SCALE,
            latents=latents[None],
            shard_for_sp=_unsharded,
            gather_for_sp=_unsharded,
            ode_transition=updates[stream],
        )
    # This loop scales sigmas itself, so its timesteps stay sigmas.
    batch.timesteps = updates[PRIMARY_STREAM].sigmas[:-1]
    batch.paired_timesteps = updates[AUDIO_STREAM].sigmas[:-1]
    return Magi2RolloutSampler(batch, updates)


def record_magi2_rollout_env(
    batch: Req,
    *,
    text: torch.Tensor,
    coords: torch.Tensor,
    modality: torch.Tensor,
    time_ids: torch.Tensor,
    static_rows: torch.Tensor,
    valid: int,
    pipeline_config: Any,
) -> None:
    """Record the packed sequence but for its target rows, which are the streams' latents.

    ``static_rows`` are the rows after the targets. The tensors get the batch axis that
    the response builder splits samples along.
    """
    if not (batch.rollout and batch.rollout_return_denoising_env):
        return
    packed = {
        "text": text[None],
        "coords": coords[None],
        "modality": modality[None],
        "time_ids": time_ids[None],
        "static_rows": static_rows[None],
        "valid": valid,
    }
    init_rollout_env_if_enabled(
        batch=batch,
        pos_cond_kwargs={"magi2_packed_sequence": packed},
        neg_cond_kwargs=None,
        pipeline_config=pipeline_config,
    )


def finalize_magi2_rollout(
    batch: Req, *, video: torch.Tensor, audio: torch.Tensor, pipeline_config: Any
) -> None:
    if not batch.rollout:
        return
    for stream, latents in ((PRIMARY_STREAM, video), (AUDIO_STREAM, audio)):
        finalize_rollout_if_enabled(
            batch=batch,
            stream=stream,
            latents=latents[None],
            num_inference_steps=len(batch.timesteps),
            final_timestep=torch.zeros(()),
        )
    publish_rollout_if_enabled(batch=batch, pipeline_config=pipeline_config)
