# SPDX-License-Identifier: Apache-2.0
"""Joint MAGI-2 Base rollout.

The DiT gathers the full velocity on every SP rank. One rollout state has
shape [video_rows + audio_rows, 64], with 48 active channels in video rows.
Append the environment's static_rows to replay the DiT input. Timesteps,
sigmas and debug standard deviations have a final [video, audio] axis.
Log probabilities are means over generated elements across both streams.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.post_training.flow_rollout_controller import (
    FlowRolloutController,
)
from sglang.multimodal_gen.runtime.post_training.rl_dataclasses import (
    RolloutDebugTensors,
    RolloutDenoisingEnv,
    RolloutDitTrajectory,
    RolloutTrajectoryData,
)


def _pack(video, audio):
    """Match the DiT's [video rows, audio rows] layout, including channel padding."""
    rows = video.flatten(-3).transpose(-1, -2)
    return torch.cat((F.pad(rows, (0, audio.size(-1) - rows.size(-1))), audio), dim=-2)


class Magi2BaseRollout:
    def __init__(self, batch, first_frame, video_rng, audio_rng):
        self.batch = batch
        self.first_frame = first_frame
        self.skip = int(first_frame is not None)
        scheduler = batch.scheduler
        self.sigmas = torch.stack((scheduler.video, scheduler.audio), dim=1)
        self.steps = []
        self.states = []
        self.data = RolloutTrajectoryData()

        kind = batch.rollout_sde_type
        indices = batch.rollout_sde_step_indices
        if batch.rollout_noise_level == 0:
            kind = "ode"
        if kind == "cps":
            # Terminal CPS has zero variance. Its deterministic transition has
            # no Gaussian density, so treat it like every other ODE step.
            indices = [
                i
                for i in range(len(self.sigmas) - 2)
                if indices is None or i in indices
            ]

        def controller(sigmas, sample, rng):
            return FlowRolloutController(
                sde_type=kind,
                noise_level=batch.rollout_noise_level,
                log_prob_no_const=batch.rollout_log_prob_no_const or kind == "ode",
                debug_mode=batch.rollout_debug_mode,
                sde_step_indices=indices,
                generator=rng,
                return_dit_trajectory=False,  # record the joint state once below
                return_step_indices=None,
                shard_for_sp=lambda _, x: x,
                gather_for_sp=lambda _, x: x,
                sigmas=sigmas,
                latents_shape=(1, *sample.shape),
            )

        self.video = controller(
            scheduler.video, batch.latents[:, self.skip :], video_rng
        )
        self.audio = controller(scheduler.audio, batch.audio_latents, audio_rng)

    def set_env(self, text, coords, modality, time_ids, valid, static_rows):
        # Concatenate static_rows after each recorded state to reconstruct x.
        # Keep an explicit batch axis even for single-row conditions.
        self.data.denoising_env = RolloutDenoisingEnv(
            pos_cond_kwargs={
                "text": text.detach().cpu().unsqueeze(0),
                "coords": coords.detach().cpu().unsqueeze(0),
                "modality": modality.cpu().unsqueeze(0),
                "time_ids": time_ids.cpu().unsqueeze(0),
                "valid": valid,
                "static_rows": static_rows.detach().cpu().unsqueeze(0),
                "video_shape": tuple(self.batch.latents.shape),
                "audio_shape": tuple(self.batch.audio_latents.shape),
            }
        )

    def _record(self, i, video, audio):
        indices = self.batch.rollout_return_step_indices
        if self.batch.rollout_return_dit_trajectory and (
            indices is None or i in indices
        ):
            self.steps.append(i)
            self.states.append(_pack(video, audio).detach().cpu())

    def step(self, i, video, audio, v_video, v_audio):
        self._record(i, video, audio)

        def advance(ctrl, sample, velocity):
            return ctrl.flow_sde_sampling(
                batch=self.batch,
                model_output=velocity.unsqueeze(0),
                sample=sample.unsqueeze(0),
                current_sigma=ctrl.sigmas[i],
                next_sigma=ctrl.sigmas[i + 1],
                step_index=i,
            )[0]

        # A clamped frame is conditioning, never a sampled action. Exclude its
        # elements from both the noise draw and the log-prob denominator.
        video = advance(self.video, video[:, self.skip :], v_video[:, self.skip :])
        if self.first_frame is not None:
            video = torch.cat((self.first_frame, video), dim=1)
        return video, advance(self.audio, audio, v_audio)

    def finish(self, video, audio) -> RolloutTrajectoryData:
        self._record(len(self.sigmas) - 1, video, audio)
        video_sum, video_count = self.video.consume_local_rollout_log_probs()
        audio_sum, audio_count = self.audio.consume_local_rollout_log_probs()
        self.data.rollout_log_probs = (
            (video_sum + audio_sum) / (video_count + audio_count)
        ).cpu()
        if self.states:
            self.data.dit_trajectory = RolloutDitTrajectory(
                latents=torch.stack(self.states).unsqueeze(0),
                timesteps=self.sigmas[self.steps] * 1000,
                sigmas=self.sigmas,
            )
        if self.batch.rollout_debug_mode:
            v = self.video.collect_rollout_debug_tensors(self.batch)
            a = self.audio.collect_rollout_debug_tensors(self.batch)

            def pack_debug(x, y, *, mean=False):
                if self.first_frame is not None:
                    frame = self.first_frame.cpu().expand(*x.shape[:2], -1, -1, -1, -1)
                    x = torch.cat(
                        (frame if mean else torch.zeros_like(frame), x), dim=3
                    )
                return _pack(x, y)

            self.data.rollout_debug_tensors = RolloutDebugTensors(
                rollout_variance_noises=pack_debug(
                    v.rollout_variance_noises, a.rollout_variance_noises
                ),
                rollout_prev_sample_means=pack_debug(
                    v.rollout_prev_sample_means, a.rollout_prev_sample_means, mean=True
                ),
                rollout_noise_std_devs=torch.cat(
                    (v.rollout_noise_std_devs, a.rollout_noise_std_devs), dim=-1
                ),
                rollout_model_outputs=pack_debug(
                    v.rollout_model_outputs, a.rollout_model_outputs
                ),
            )
        return self.data
