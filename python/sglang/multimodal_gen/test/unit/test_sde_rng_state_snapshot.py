# SPDX-License-Identifier: Apache-2.0
"""Unit tests for rollout SDE RNG state snapshotting and exact noise replay.

Covers:
  - FlowRolloutController captures per-step generator.get_state() right before each
    SDE/CPS variance-noise draw without perturbing the noise sequence.
  - Restoring each snapshotted state reproduces the exact variance_noise bit-for-bit
    for sde, cps, batch_size > 1, partial sde_step_indices, and multi-stream rollouts.
  - Pure ODE streams/steps emit no RNG state snapshots.
  - RolloutTrajectoryData concat / slice and rollout_api serialization (both inline
    and output-store paths, where RNG states remain inline) preserve snapshots.
  - RLRolloutArgs.validate rejects rollout_return_sde_rng_states=True when rollout=False.
"""

from __future__ import annotations

import pytest
import torch

from sglang.multimodal_gen.configs.post_training.rl_rollout import (
    AUDIO_STREAM,
    PRIMARY_STREAM,
    RLRolloutArgs,
)
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.entrypoints.post_training import rollout_api
from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import (
    RolloutRequest,
)
from sglang.multimodal_gen.runtime.entrypoints.post_training.utils import (
    _maybe_deserialize,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.post_training.flow_rollout_controller import (
    FlowRolloutController,
)
from sglang.multimodal_gen.runtime.post_training.rl_dataclasses import (
    RolloutStreamData,
    RolloutTrajectoryData,
    concat_rollout_trajectory_data,
    slice_rollout_trajectory_range,
)
from sglang.multimodal_gen.runtime.post_training.rollout_hooks import (
    finalize_rollout_if_enabled,
    prepare_rollout_if_enabled,
    publish_rollout_if_enabled,
    rollout_scope,
    rollout_step_kwargs,
)

_SIGMAS = torch.tensor([1.0, 0.8, 0.6, 0.4, 0.2, 0.0], dtype=torch.float32)
_TIMESTEPS = _SIGMAS[:-1] * 1000.0


def _identity_sp(batch, tensor):
    return tensor


def _replay_from_snapshot(
    states: torch.Tensor,
    generator_device: str,
    sample_shape: tuple[int, ...],
) -> torch.Tensor:
    """Replay [K, *sample_shape] variance noise from one sample's [K, S] RNG states."""
    draws = []
    for k in range(states.shape[0]):
        gen = torch.Generator(device=generator_device)
        # Clone to a fresh 0-offset CPU ByteTensor: PyTorch's set_state crashes on non-zero storage_offset views.
        gen.set_state(states[k].detach().to(device="cpu", dtype=torch.uint8).contiguous().clone())
        draws.append(
            torch.randn(
                (1, *sample_shape),
                device=generator_device,
                dtype=torch.float32,
                generator=gen,
            )[0]
        )
    return torch.stack(draws, dim=0)


def _run_controller_steps(
    *,
    sde_type: str,
    batch_size: int,
    sde_step_indices: list[int] | None,
    return_sde_rng_states: bool,
    seeds: list[int],
) -> RolloutStreamData:
    latents = torch.zeros((batch_size, 2, 4, 4), dtype=torch.float32)
    generators = [torch.Generator(device="cpu").manual_seed(s) for s in seeds]
    # Advance each generator by a different prefix to prove snapshots don't depend on initial seed alone.
    for idx, gen in enumerate(generators):
        torch.randn((idx + 1, 7), generator=gen)

    controller = FlowRolloutController(
        sde_type=sde_type,
        noise_level=0.7,
        log_prob_no_const=(sde_type in ("cps", "ode")),
        debug_mode=True,
        sde_step_indices=sde_step_indices,
        generator=generators[0] if batch_size == 1 else generators,
        return_dit_trajectory=True,
        return_step_indices=None,
        return_sde_rng_states=return_sde_rng_states,
        shard_for_sp=_identity_sp,
        gather_for_sp=_identity_sp,
        sigmas=_SIGMAS.clone(),
        timesteps=_TIMESTEPS.clone(),
        latents_shape=tuple(latents.shape),
    )
    x = latents.clone()
    for step_idx in range(len(_TIMESTEPS)):
        model_out = torch.full_like(x, 0.1 * (step_idx + 1))
        x = controller.transition(
            batch=None,
            model_output=model_out,
            sample=x,
            current_sigma=_SIGMAS[step_idx],
            next_sigma=_SIGMAS[step_idx + 1],
            dt=_SIGMAS[step_idx + 1] - _SIGMAS[step_idx],
            generator=None,
            step_index=step_idx,
            timestep=_TIMESTEPS[step_idx],
        )
    controller.collect_rollout_stream_data(
        batch=None,
        final_latents=x,
        num_inference_steps=len(_TIMESTEPS),
        final_timestep=torch.tensor(0.0),
    )
    assert controller.stream_data is not None
    return controller.stream_data


@pytest.mark.parametrize("sde_type", ["sde", "cps"])
@pytest.mark.parametrize("batch_size,seeds", [(1, [42]), (2, [42, 99])])
@pytest.mark.parametrize("sde_step_indices", [None, [1, 3]])
def test_rng_snapshot_replays_variance_noise_bitwise(
    sde_type, batch_size, seeds, sde_step_indices
):
    baseline = _run_controller_steps(
        sde_type=sde_type,
        batch_size=batch_size,
        sde_step_indices=sde_step_indices,
        return_sde_rng_states=False,
        seeds=seeds,
    )
    assert baseline.rollout_sde_rng_states is None

    captured = _run_controller_steps(
        sde_type=sde_type,
        batch_size=batch_size,
        sde_step_indices=sde_step_indices,
        return_sde_rng_states=True,
        seeds=seeds,
    )
    # Snapshotting must not perturb the sampled trajectory or variance noise.
    torch.testing.assert_close(
        captured.rollout_debug_tensors.rollout_variance_noises,
        baseline.rollout_debug_tensors.rollout_variance_noises,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        captured.rollout_log_probs,
        baseline.rollout_log_probs,
        rtol=0.0,
        atol=0.0,
    )

    rng = captured.rollout_sde_rng_states
    assert rng is not None
    expected_steps = (
        list(range(len(_TIMESTEPS))) if sde_step_indices is None else sde_step_indices
    )
    assert rng.step_indices.tolist() == expected_steps
    assert rng.generator_device == "cpu"
    assert rng.states.dtype == torch.uint8
    assert rng.states.shape[:2] == (batch_size, len(expected_steps))

    recorded_noise = captured.rollout_debug_tensors.rollout_variance_noises
    sample_shape = tuple(recorded_noise.shape[2:])
    for b in range(batch_size):
        replayed = _replay_from_snapshot(
            rng.states[b], rng.generator_device, sample_shape
        )
        expected_noise = recorded_noise[b, expected_steps]
        torch.testing.assert_close(replayed, expected_noise, rtol=0.0, atol=0.0)


def test_ode_stream_emits_no_rng_snapshots():
    captured = _run_controller_steps(
        sde_type="ode",
        batch_size=2,
        sde_step_indices=None,
        return_sde_rng_states=True,
        seeds=[7, 8],
    )
    assert captured.rollout_sde_rng_states is None


def test_concat_and_slice_preserve_sde_rng_states():
    s0 = _run_controller_steps(
        sde_type="sde",
        batch_size=1,
        sde_step_indices=[0, 2],
        return_sde_rng_states=True,
        seeds=[11],
    )
    s1 = _run_controller_steps(
        sde_type="sde",
        batch_size=1,
        sde_step_indices=[0, 2],
        return_sde_rng_states=True,
        seeds=[22],
    )
    combined = concat_rollout_trajectory_data(
        [
            RolloutTrajectoryData(streams={PRIMARY_STREAM: s0}),
            RolloutTrajectoryData(streams={PRIMARY_STREAM: s1}),
        ]
    )
    assert combined is not None
    rng = combined.streams[PRIMARY_STREAM].rollout_sde_rng_states
    assert rng is not None
    assert rng.states.shape[0] == 2
    assert rng.step_indices.tolist() == [0, 2]
    torch.testing.assert_close(
        rng.states[0], s0.rollout_sde_rng_states.states[0], rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        rng.states[1], s1.rollout_sde_rng_states.states[0], rtol=0.0, atol=0.0
    )

    sliced = slice_rollout_trajectory_range(combined, 1, 2)
    assert sliced is not None
    sliced_rng = sliced.streams[PRIMARY_STREAM].rollout_sde_rng_states
    assert sliced_rng is not None
    assert sliced_rng.states.shape[0] == 1
    torch.testing.assert_close(
        sliced_rng.states[0], s1.rollout_sde_rng_states.states[0], rtol=0.0, atol=0.0
    )


def test_rollout_api_serializes_sde_rng_states_inline_for_both_paths():
    params = SamplingParams(
        prompt="test",
        rollout=True,
        rollout_extra_streams=(AUDIO_STREAM,),
        rollout_extra_stream_sde_args={
            AUDIO_STREAM: {
                "rollout_sde_type": "ode",
                "rollout_log_prob_no_const": True,
            }
        },
        rollout_sde_type="sde",
        rollout_noise_level=0.7,
        rollout_debug_mode=True,
        rollout_return_dit_trajectory=True,
        rollout_return_sde_rng_states=True,
        rollout_sde_step_indices=[0, 1],
    )
    batch = Req(sampling_params=params)
    batch.generator = [
        torch.Generator(device="cpu").manual_seed(100),
        torch.Generator(device="cpu").manual_seed(101),
    ]
    vis_sched = FlowMatchEulerDiscreteScheduler(shift=3.0)
    vis_sched.set_timesteps(sigmas=[0.9, 0.5, 0.2])
    aud_sched = FlowMatchEulerDiscreteScheduler(shift=1.0)
    aud_sched.set_timesteps(sigmas=[0.8, 0.4, 0.1])
    vis_latents = torch.zeros((2, 2, 4, 4), dtype=torch.float32)
    aud_latents = torch.zeros((2, 1, 8), dtype=torch.float32)
    batch.timesteps = vis_sched.timesteps

    with rollout_scope(batch):
        prepare_rollout_if_enabled(
            batch=batch,
            stream=PRIMARY_STREAM,
            scheduler=vis_sched,
            timesteps=vis_sched.timesteps,
            latents=vis_latents,
            shard_for_sp=_identity_sp,
            gather_for_sp=_identity_sp,
        )
        prepare_rollout_if_enabled(
            batch=batch,
            stream=AUDIO_STREAM,
            scheduler=aud_sched,
            timesteps=aud_sched.timesteps,
            latents=aud_latents,
            shard_for_sp=_identity_sp,
            gather_for_sp=_identity_sp,
        )
        for t_v, t_a in zip(vis_sched.timesteps, aud_sched.timesteps):
            vis_latents = vis_sched.step(
                torch.zeros_like(vis_latents),
                t_v,
                vis_latents,
                return_dict=False,
                **rollout_step_kwargs(batch, stream=PRIMARY_STREAM),
            )[0]
            aud_latents = aud_sched.step(
                torch.zeros_like(aud_latents),
                t_a,
                aud_latents,
                return_dict=False,
                **rollout_step_kwargs(batch, stream=AUDIO_STREAM),
            )[0]
        finalize_rollout_if_enabled(
            batch=batch,
            stream=PRIMARY_STREAM,
            latents=vis_latents,
            num_inference_steps=len(vis_sched.timesteps),
            final_timestep=torch.tensor(0.0),
        )
        finalize_rollout_if_enabled(
            batch=batch,
            stream=AUDIO_STREAM,
            latents=aud_latents,
            num_inference_steps=len(aud_sched.timesteps),
            final_timestep=torch.tensor(0.0),
        )
        publish_rollout_if_enabled(batch=batch, pipeline_config=None)

    result = OutputBatch(
        output=torch.zeros((2, 3, 4, 4)),
        rollout_trajectory_data=batch.rollout_trajectory_data,
    )
    primary_noise = batch.rollout_trajectory_data.streams[
        PRIMARY_STREAM
    ].rollout_debug_tensors.rollout_variance_noises

    # 1. Inline serialization path
    inline_responses = rollout_api._build_response("req", "p", 100, True, result)
    assert len(inline_responses) == 2
    for b, resp in enumerate(inline_responses):
        rng_payload = _maybe_deserialize(resp.rollout_sde_rng_states)
        assert rng_payload["generator_device"] == "cpu"
        assert rng_payload["step_indices"].tolist() == [0, 1]
        replayed = _replay_from_snapshot(
            rng_payload["states"], rng_payload["generator_device"], (2, 4, 4)
        )
        torch.testing.assert_close(replayed, primary_noise[b, [0, 1]], rtol=0.0, atol=0.0)
        assert resp.extra_streams[AUDIO_STREAM]["rollout_sde_rng_states"] is None

    # 2. Output-store serialization path: RNG states must remain inline (never placed in stored).
    stored: dict[str, torch.Tensor] = {}
    store_responses = rollout_api._build_response(
        "req", "p", 100, True, result, stored=stored
    )
    assert not any("rollout_sde_rng_states" in key for key in stored)
    for b, resp in enumerate(store_responses):
        rng_payload = _maybe_deserialize(resp.rollout_sde_rng_states)
        assert rng_payload["generator_device"] == "cpu"
        assert rng_payload["step_indices"].tolist() == [0, 1]
        replayed = _replay_from_snapshot(
            rng_payload["states"], rng_payload["generator_device"], (2, 4, 4)
        )
        torch.testing.assert_close(replayed, primary_noise[b, [0, 1]], rtol=0.0, atol=0.0)
        assert resp.extra_streams[AUDIO_STREAM]["rollout_sde_rng_states"] is None


def test_request_field_and_validation():
    req = RolloutRequest(prompt="hello", rollout=True, rollout_return_sde_rng_states=True)
    kwargs = rollout_api._build_sampling_kwargs(req)
    assert kwargs["rollout_return_sde_rng_states"] is True

    with pytest.raises(ValueError, match="rollout_return_sde_rng_states=True requires rollout=True"):
        RLRolloutArgs(rollout=False, rollout_return_sde_rng_states=True).validate()
