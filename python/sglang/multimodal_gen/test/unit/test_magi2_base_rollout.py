# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 Base rollouts on the shared controllers, video as the primary stream and audio as an extra one.

serving request              --> the scheduler steps the loop; nothing is recorded
ode rollout                  --> serving's latents, bit for bit
sde rollout                  --> each stream's log-prob is its own per-element Gaussian mean
response builder, one sample --> latents + env rebuild the rows the DiT saw at every step
stop step                    --> both grids cut; the DiT still sees sigma * 1000 once
first frame, Cache-DiT       --> refused
"""

from unittest.mock import patch

import pytest
import torch

from sglang.multimodal_gen.configs.pipeline_configs.magi2 import Magi2BasePipelineConfig
from sglang.multimodal_gen.configs.post_training.rl_rollout import (
    AUDIO_STREAM,
    PRIMARY_STREAM,
)
from sglang.multimodal_gen.configs.sample.magi2 import Magi2BaseSamplingParams
from sglang.multimodal_gen.runtime.entrypoints.post_training.rollout_api import (
    _build_response,
)
from sglang.multimodal_gen.runtime.entrypoints.post_training.utils import (
    _maybe_deserialize,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_denoising import (
    Magi2BaseDenoisingStage,
    Magi2BasePreparationStage,
)
from sglang.multimodal_gen.runtime.server_args import get_global_server_args

STEPS = 4


class Velocity(torch.nn.Module):
    """A velocity that depends on every input row's content, and a record of its inputs."""

    size = 4

    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, x, text, coords, modality, time, valid):
        self.inputs.append((x.clone(), time.clone()))
        return torch.tanh(x) + time[:, :1] + 0.1 * x.mean()


@pytest.fixture
def args():
    server_args = get_global_server_args()
    server_args.pipeline_config = Magi2BasePipelineConfig()
    return server_args


def run(args, *, conditions=None, **fields):
    """Denoise one small request; returns the request, the latents it started from and the DiT."""
    params = Magi2BaseSamplingParams(
        width=896, height=512, num_frames=6, num_inference_steps=STEPS, seed=7, **fields
    )
    batch = Req(sampling_params=params)
    # The stages take any latent grid; a real canvas is too large for a unit test.
    batch.height, batch.width = 32, 48
    batch.prompt_embeds = [torch.randn(3, 8, generator=torch.manual_seed(0))]
    batch = Magi2BasePreparationStage().forward(batch, args)
    batch.extra["magi2_conditions"] = conditions or {}
    start = batch.latents.clone(), batch.audio_latents.clone()
    dit = Velocity()
    with patch(
        "sglang.multimodal_gen.runtime.pipelines_core.stages.denoising.get_attn_backend"
    ):
        stage = Magi2BaseDenoisingStage(dit)
    return stage.forward(batch, args), start, dit


def rollout_fields(kind, **overrides):
    return {
        "rollout": True,
        "rollout_extra_streams": (AUDIO_STREAM,),
        "rollout_sde_type": kind,
        "rollout_noise_level": 0.7,
        "rollout_log_prob_no_const": kind == "ode",
        "rollout_return_dit_trajectory": True,
        "rollout_return_denoising_env": True,
        **overrides,
    }


REFERENCES = {
    "ref_audios": [torch.full((2, 64), 3.0)],
    "audio_parents": [-1],
    "ref_images": [torch.full((48, 1, 1, 2), 5.0)],
}


def test_ode_rollout_is_serving_bit_for_bit(args):
    served, _, _ = run(args)
    rolled, _, _ = run(args, **rollout_fields("ode"))
    assert served.rollout_trajectory_data is None
    assert torch.equal(rolled.latents, served.latents)
    assert torch.equal(rolled.audio_latents, served.audio_latents)


def test_each_stream_scores_its_own_elements(args):
    batch, _, _ = run(args, **rollout_fields("sde", rollout_debug_mode=True))
    streams = batch.rollout_trajectory_data.streams
    assert list(streams) == [PRIMARY_STREAM, AUDIO_STREAM]
    for stream in streams.values():
        debug = stream.rollout_debug_tensors
        states = stream.dit_trajectory.latents[0]
        for step in range(STEPS):
            transition = torch.distributions.Normal(
                debug.rollout_prev_sample_means[0, step],
                debug.rollout_noise_std_devs[0, step],
            )
            torch.testing.assert_close(
                stream.rollout_log_probs[0, step],
                transition.log_prob(states[step + 1]).mean(),
                rtol=1e-4,
                atol=1e-4,
            )
    noises = [s.rollout_debug_tensors.rollout_variance_noises for s in streams.values()]
    assert not torch.equal(noises[0].flatten()[:64], noises[1].flatten()[:64])


@pytest.mark.parametrize("conditions", [None, REFERENCES])
def test_a_response_rebuilds_what_the_dit_saw(args, conditions):
    batch, _, dit = run(args, conditions=conditions, **rollout_fields("sde"))
    frames = torch.zeros(6, 2, 2, 3, dtype=torch.uint8).numpy()
    waveform = torch.randn(2, 32).numpy()
    result = OutputBatch(
        output=[(frames, waveform)],
        audio=waveform,
        audio_sample_rate=44100,
        rollout_trajectory_data=batch.rollout_trajectory_data,
    )
    (response,) = _build_response("id", "a prompt", 7, True, result)
    body = _maybe_deserialize(response.model_dump())

    assert body["generated_output"].shape == (3, 6, 2, 2)
    audio_stream = body["extra_streams"][AUDIO_STREAM]
    assert audio_stream["generated_output"].shape == (2, 32)
    env = body["denoising_env"]["pos_cond_kwargs"]["magi2_packed_sequence"]
    video = body["dit_trajectory"]["latents"]
    audio = audio_stream["dit_trajectory"]["latents"]
    assert video.shape == (STEPS + 1, 48, 2, 2, 3)
    assert env["modality"].ndim == env["time_ids"].ndim == 1
    assert env["valid"] == 26 + (0 if conditions is None else 4)
    for step, (rows, _) in enumerate(dit.inputs):
        video_rows = torch.nn.functional.pad(video[step].flatten(1).T, (0, 16))
        rebuilt = torch.cat([video_rows, audio[step], env["static_rows"]])
        assert torch.equal(rebuilt, rows), step
    for trajectory in (body["dit_trajectory"], audio_stream["dit_trajectory"]):
        sigmas = trajectory["sigmas"]
        assert torch.equal(trajectory["timesteps"], sigmas * 1000)


def test_a_stop_step_cuts_both_grids(args):
    full, _, full_dit = run(args, **rollout_fields("ode"))
    stopped, _, dit = run(args, **rollout_fields("ode", rollout_stop_step_index=1))
    assert len(dit.inputs) == 2
    for (rows, time), (full_rows, full_time) in zip(dit.inputs, full_dit.inputs):
        assert torch.equal(rows, full_rows) and torch.equal(time, full_time)
    for name, stream in stopped.rollout_trajectory_data.streams.items():
        sigmas = full.rollout_trajectory_data.streams[name].dit_trajectory.sigmas
        assert stream.dit_trajectory.sigmas.tolist() == [*sigmas[:2].tolist(), 0.0]


def test_a_first_frame_is_refused(args):
    with pytest.raises(ValueError, match="first frame"):
        run(
            args,
            conditions={"first_frame": torch.ones(48, 1, 2, 3)},
            **rollout_fields("sde"),
        )


def test_cache_dit_is_refused(args):
    with pytest.raises(ValueError, match="Cache-DiT"):
        run(args, enable_cache_dit=True, **rollout_fields("sde"))


def test_the_half_size_is_a_tier_of_its_own():
    params = Magi2BaseSamplingParams(target={"resolution": "270p"})
    assert (params.width, params.height) == (448, 256)
    assert Magi2BaseSamplingParams(width=448, height=256).width == 448


def test_skip_decode_returns_trajectory_without_running_vaes(args):
    """Skipping decode must leave both VAEs untouched and return both streams' trajectories."""
    from sglang.multimodal_gen.runtime.managers.gpu_worker import _skip_decode_error
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_decoding import (
        Magi2BaseDecodingStage,
    )

    batch, _, _ = run(
        args,
        **rollout_fields(
            "ode",
            rollout_stop_step_index=1,
            rollout_return_step_indices=(1, 2),
            rollout_return_generated_output=False,
        ),
    )

    class _MustNotRun:
        def __getattr__(self, name):
            raise AssertionError(
                f"VAE should not be touched when decode is skipped ({name})"
            )

    stage = Magi2BaseDecodingStage(turbo_vae=_MustNotRun(), audio_vae=_MustNotRun())
    assert _skip_decode_error([stage], [batch], disagg_mode=False) is None
    result = stage.forward(batch, args)
    assert result.generated_output_skipped is True
    assert result.output is None
    assert result.rollout_trajectory_data is batch.rollout_trajectory_data
    (response,) = _build_response("id", "a prompt", 7, True, result, num_outputs=1)
    body = _maybe_deserialize(response.model_dump())
    assert body["generated_output"] is None
    assert body["dit_trajectory"]["latents"].shape == (2, 48, 2, 2, 3)
    assert body["extra_streams"][AUDIO_STREAM]["dit_trajectory"]["latents"].shape == (
        2,
        11,
        64,
    )


def test_zero_step_t2va_rollout_with_skipped_dit_matches_real_dit(args):
    """0-step rollout skips DiT activation; non-zero-step fails closed."""
    from sglang.multimodal_gen.runtime.loader.skipped_component import (
        SkipLoadUnsupportedRequestError,
        SkippedDiTStub,
    )

    full, start, _ = run(args, **rollout_fields("ode"))

    params = Magi2BaseSamplingParams(
        width=896,
        height=512,
        num_frames=6,
        num_inference_steps=STEPS,
        seed=7,
        **rollout_fields(
            "ode",
            rollout_stop_step_index=-1,
            rollout_return_step_indices=[0],
            rollout_return_generated_output=False,
        ),
    )
    batch = Req(sampling_params=params)
    batch.height, batch.width = 32, 48
    batch.prompt_embeds = [torch.randn(3, 8, generator=torch.manual_seed(0))]
    batch = Magi2BasePreparationStage().forward(batch, args)
    batch.extra["magi2_conditions"] = {}

    dit_stub = SkippedDiTStub(
        "transformer", config=args.pipeline_config.dit_config.arch_config
    )
    dit_stub.size = Velocity.size
    with patch(
        "sglang.multimodal_gen.runtime.pipelines_core.stages.denoising.get_attn_backend"
    ):
        denoise_stage = Magi2BaseDenoisingStage(dit_stub)

    batch = denoise_stage(batch, args)

    zero_data = batch.rollout_trajectory_data
    full_data = full.rollout_trajectory_data
    assert torch.equal(
        zero_data.streams[PRIMARY_STREAM].dit_trajectory.latents[0, 0], start[0]
    )
    assert torch.equal(
        zero_data.streams[AUDIO_STREAM].dit_trajectory.latents[0, 0], start[1]
    )
    for name in (PRIMARY_STREAM, AUDIO_STREAM):
        zero_traj = zero_data.streams[name].dit_trajectory
        full_traj = full_data.streams[name].dit_trajectory
        assert torch.equal(zero_traj.uncut_sigmas, full_traj.sigmas)
        assert torch.equal(zero_traj.uncut_timesteps, full_traj.timesteps[:-1])

    zero_env = zero_data.denoising_env.pos_cond_kwargs["magi2_packed_sequence"]
    full_env = full_data.denoising_env.pos_cond_kwargs["magi2_packed_sequence"]
    assert zero_env["valid"] == full_env["valid"]
    for key in ("text", "coords", "modality", "time_ids", "static_rows"):
        assert torch.equal(zero_env[key], full_env[key]), key

    bad_params = Magi2BaseSamplingParams(
        width=896,
        height=512,
        num_frames=6,
        num_inference_steps=STEPS,
        seed=7,
        **rollout_fields("ode", rollout_stop_step_index=0),
    )
    bad_batch = Req(sampling_params=bad_params)
    bad_batch.height, bad_batch.width = 32, 48
    bad_batch.prompt_embeds = [torch.randn(3, 8, generator=torch.manual_seed(0))]
    bad_batch = Magi2BasePreparationStage().forward(bad_batch, args)
    bad_batch.extra["magi2_conditions"] = {}
    with pytest.raises(SkipLoadUnsupportedRequestError):
        denoise_stage(bad_batch, args)


def test_zero_step_ref2va_rollout_with_skipped_dit_preserves_reference_rows(args):
    """0-step Ref2VA rollout exports exact reference rows without touching DiT."""
    from sglang.multimodal_gen.runtime.loader.skipped_component import SkippedDiTStub

    conditions = {
        "ref_images": [torch.ones(48, 1, 2, 1) * 3.0],
        "ref_audios": [torch.ones(2, 64) * 5.0],
        "audio_parents": [-1],
    }
    full, start, _ = run(args, conditions=conditions, **rollout_fields("ode"))

    params = Magi2BaseSamplingParams(
        width=896,
        height=512,
        num_frames=6,
        num_inference_steps=STEPS,
        seed=7,
        **rollout_fields(
            "ode",
            rollout_stop_step_index=-1,
            rollout_return_step_indices=[0],
            rollout_return_generated_output=False,
        ),
    )
    batch = Req(sampling_params=params)
    batch.height, batch.width = 32, 48
    batch.prompt_embeds = [torch.randn(3, 8, generator=torch.manual_seed(0))]
    batch = Magi2BasePreparationStage().forward(batch, args)
    batch.extra["magi2_conditions"] = conditions

    dit_stub = SkippedDiTStub(
        "transformer", config=args.pipeline_config.dit_config.arch_config
    )
    dit_stub.size = Velocity.size
    with patch(
        "sglang.multimodal_gen.runtime.pipelines_core.stages.denoising.get_attn_backend"
    ):
        denoise_stage = Magi2BaseDenoisingStage(dit_stub)

    batch = denoise_stage(batch, args)
    zero_data = batch.rollout_trajectory_data
    full_data = full.rollout_trajectory_data
    assert torch.equal(
        zero_data.streams[PRIMARY_STREAM].dit_trajectory.latents[0, 0], start[0]
    )
    assert torch.equal(
        zero_data.streams[AUDIO_STREAM].dit_trajectory.latents[0, 0], start[1]
    )
    zero_env = zero_data.denoising_env.pos_cond_kwargs["magi2_packed_sequence"]
    full_env = full_data.denoising_env.pos_cond_kwargs["magi2_packed_sequence"]
    assert zero_env["valid"] == full_env["valid"] == 30
    for key in ("text", "coords", "modality", "time_ids", "static_rows"):
        assert torch.equal(zero_env[key], full_env[key]), key
