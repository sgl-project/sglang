# SPDX-License-Identifier: Apache-2.0
"""Rollout hooks for denoise loops.

A loop runs inside ``rollout_scope``. Before SP sharding and before reading
``batch.timesteps`` it calls ``prepare_rollout_if_enabled`` for each of its
latent streams. It calls
``init_rollout_env_if_enabled`` once before the loop, passes
``**rollout_step_kwargs(batch, stream=...)`` to each stream's ``scheduler.step``,
calls ``finalize_rollout_if_enabled`` for each stream at the loop end and then
``publish_rollout_if_enabled`` once.
Every hook is a no-op for serving requests.
"""

from __future__ import annotations

import functools
import hashlib
from contextlib import contextmanager
from typing import Any, Callable

import torch

from sglang.multimodal_gen.configs.post_training.denoising_env import (
    denoising_env_args_of,
)
from sglang.multimodal_gen.configs.post_training.rl_rollout import (
    PRIMARY_STREAM,
    stream_sde_kernel_settings,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.post_training.flow_rollout_controller import (
    FlowRolloutController,
    truncate_rollout_sigmas,
)
from sglang.multimodal_gen.runtime.post_training.rl_dataclasses import (
    RolloutDenoisingEnv,
    RolloutTrajectoryData,
)
from sglang.multimodal_gen.runtime.post_training.sp_utils import (
    gather_stacked_latents_for_sp,
)


class ZeroStepRolloutComplete(Exception):
    """Internal control-flow signal raised after ``init_rollout_env_if_enabled``
    finalizes and publishes a zero-step rollout (``rollout_stop_step_index == -1``).
    Caught by ``PipelineStage.__call__`` so denoise stages exit before touching the DiT."""


def zero_step_rollout_published(req: Any) -> bool:
    """Whether ``req`` has already published its zero-step rollout trajectory."""
    return (
        isinstance(req, Req)
        and req.rollout
        and req.rollout_stop_step_index == -1
        and req.rollout_trajectory_data is not None
    )


def _drop_rollout_working_state(batch: Req) -> None:
    batch.rollout_controllers = {}
    batch._rollout_denoising_env_state = None


@contextmanager
def rollout_scope(batch: Req):
    """Reset rollout state on entry; drop the controllers and env snapshot on exit."""
    if not batch.rollout:
        yield
        return
    _drop_rollout_working_state(batch)
    batch.rollout_trajectory_data = None
    try:
        yield
    except ZeroStepRolloutComplete:
        raise
    except BaseException:
        batch.rollout_trajectory_data = None
        raise
    finally:
        _drop_rollout_working_state(batch)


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


def rollout_step_kwargs(batch: Req, *, stream: str) -> dict[str, Any]:
    """The rollout-only keyword arguments of ``scheduler.step`` for one stream: its
    controller's ``transition``. Empty when the stream has no controller (a serving
    request, or a stream the request does not roll out), so that step call is
    unchanged and works with any scheduler."""
    controller = batch.rollout_controllers.get(stream)
    if controller is None:
        return {}
    return {"transition": functools.partial(controller.transition, batch=batch)}


def _requested_rollout_streams(batch: Req) -> tuple[str, ...]:
    return (PRIMARY_STREAM, *batch.rollout_extra_streams)


def pipeline_config_sp_fns(pipeline_config: Any) -> tuple[Callable, Callable]:
    """``(shard_for_sp, gather_for_sp)`` of latents the pipeline config shards for SP."""

    def shard_for_sp(batch: Req, latents: torch.Tensor) -> torch.Tensor:
        return pipeline_config.shard_latents_for_sp(batch=batch, latents=latents)[0]

    def gather_for_sp(batch: Req, stacked_latents: torch.Tensor) -> torch.Tensor:
        return gather_stacked_latents_for_sp(
            pipeline_config=pipeline_config,
            batch=batch,
            stacked_latents=stacked_latents,
        )

    return shard_for_sp, gather_for_sp


def derive_extra_stream_generators(
    generators: torch.Generator | list[torch.Generator] | None, *, stream: str
) -> torch.Generator | list[torch.Generator]:
    """RNGs from the request seed and stream name only, so every rank agrees."""
    if generators is None:
        raise ValueError(f"Rollout of stream {stream!r} requires request generators")

    def derive(generator: torch.Generator) -> torch.Generator:
        digest = hashlib.sha256(
            f"sglang/rollout/{stream}/{generator.initial_seed()}".encode()
        ).digest()
        seed = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
        return torch.Generator(device=generator.device).manual_seed(seed)

    if isinstance(generators, torch.Generator):
        return derive(generators)
    return [derive(generator) for generator in generators]


def _stream_generators(
    batch: Req, stream: str
) -> torch.Generator | list[torch.Generator]:
    # The primary stream draws from the request's own RNGs, whatever else is rolled out.
    if stream == PRIMARY_STREAM:
        return batch.generator
    return derive_extra_stream_generators(batch.generator, stream=stream)


def prepare_rollout_if_enabled(
    *,
    batch: Req,
    stream: str,
    scheduler: Any,
    timesteps: torch.Tensor,
    latents: torch.Tensor,
    shard_for_sp: Callable[[Any, torch.Tensor], torch.Tensor],
    gather_for_sp: Callable[[Any, torch.Tensor], torch.Tensor],
    sigmas: torch.Tensor | None = None,
    ode_transition: Callable[..., torch.Tensor] | None = None,
) -> None:
    """Prepare one latent stream of the loop: its controller if the request rolls
    it out, else its scheduler's grid cut at the stop step.

    Placement: before SP sharding and before any stop is applied: ``latents`` is
    full-shape, ``scheduler`` and ``timesteps`` are uncut; ``timesteps`` holds the
    values the loop feeds the DiT for this stream. A rolled-out stream steps along
    its controller's schedule, its scheduler's grid is not cut.

    A stop also cuts ``batch.timesteps`` when the primary stream is prepared, so
    the loop must not read ``batch.timesteps`` or derive anything from it (the step
    count for warmup, cache-dit or the progress bar) before that.

    A loop that steps without a scheduler passes ``scheduler=None``, the stream's
    uncut ``sigmas`` (terminal included) and its own update as ``ode_transition``,
    which the controller runs on ODE steps in place of the Euler update.
    """
    if not batch.rollout:
        return
    if scheduler is not None:
        if not isinstance(scheduler, FlowMatchEulerDiscreteScheduler):
            raise ValueError(
                f"Rollout of stream {stream!r} needs a FlowMatch Euler scheduler, "
                f"got {type(scheduler).__name__}"
            )
        sigmas = scheduler.sigmas
    for other_stream, other_controller in batch.rollout_controllers.items():
        if other_controller.uncut_num_steps != len(timesteps):
            raise ValueError(
                f"Rollout stream {stream!r} has {len(timesteps)} steps but stream "
                f"{other_stream!r} has {other_controller.uncut_num_steps}; "
                "streams step together"
            )
    stop_step_index = batch.rollout_stop_step_index
    if stream not in _requested_rollout_streams(batch):
        # Without a controller the stream keeps its scheduler's own Euler step.
        if stop_step_index is not None and scheduler is not None:
            scheduler.sigmas = truncate_rollout_sigmas(
                scheduler.sigmas, stop_step_index=stop_step_index
            )
            scheduler.timesteps = scheduler.timesteps[: stop_step_index + 1]
        return
    if stream in batch.rollout_controllers:
        raise RuntimeError(f"Rollout stream {stream!r} was already prepared")
    sde_kernel_settings = stream_sde_kernel_settings(batch, stream)
    controller = FlowRolloutController(
        sde_type=sde_kernel_settings["rollout_sde_type"],
        noise_level=float(sde_kernel_settings["rollout_noise_level"]),
        log_prob_no_const=sde_kernel_settings["rollout_log_prob_no_const"],
        debug_mode=batch.rollout_debug_mode,
        sde_step_indices=batch.rollout_sde_step_indices,
        generator=_stream_generators(batch, stream),
        return_dit_trajectory=batch.rollout_return_dit_trajectory,
        return_step_indices=batch.rollout_return_step_indices,
        shard_for_sp=shard_for_sp,
        gather_for_sp=gather_for_sp,
        sigmas=sigmas,
        timesteps=timesteps,
        latents_shape=tuple(latents.shape),
        ode_transition=ode_transition,
    )
    # After the build: sigma_max comes from the uncut grid.
    if stop_step_index is not None:
        controller.stop_at(stop_step_index)
        if stop_step_index == -1:
            controller.initial_latents = latents.detach().clone()
        if stream == PRIMARY_STREAM:
            # The loop iterates the primary stream's timesteps.
            batch.timesteps = controller.timesteps
    # Rebind: per-output copies of a request share the dict object.
    batch.rollout_controllers = {**batch.rollout_controllers, stream: controller}


def _complete_zero_step_rollout(*, batch: Req, pipeline_config: Any) -> None:
    """Finalize every prepared stream from its pre-SP initial noise and publish."""
    for stream, controller in batch.rollout_controllers.items():
        if controller.stream_data is not None:
            raise RuntimeError(f"Rollout stream {stream!r} was already finalized")
        if controller.initial_latents is None:
            raise RuntimeError(
                f"Zero-step rollout stream {stream!r} is missing its initial latents"
            )
        controller.collect_rollout_stream_data(
            batch=batch,
            final_latents=controller.initial_latents,
            num_inference_steps=0,
            final_timestep=controller.initial_timestep,
            gather_latents_for_sp=False,
        )
    publish_rollout_if_enabled(batch=batch, pipeline_config=pipeline_config)


def init_rollout_env_if_enabled(
    *,
    batch: Req,
    pos_cond_kwargs: dict[str, Any] | None,
    neg_cond_kwargs: dict[str, Any] | None,
    pipeline_config: Any,
) -> None:
    """Record the denoising env: the conditional and the unconditional CFG branch's
    DiT forward kwargs that stay fixed for the whole loop, filtered by the env args
    registered for the pipeline config.

    Called once, before the loop, with the kwargs in the form the stage builds them,
    before any engine rewrite (BCG padding, prompt K/V caching, CFG batching).
    ``neg_cond_kwargs`` is None when the request builds no negative cond.

    When ``batch.rollout_stop_step_index == -1``, finalizes all prepared streams
    from their initial noise, publishes ``batch.rollout_trajectory_data``, and
    raises ``ZeroStepRolloutComplete`` so the stage exits before touching the DiT.
    """
    if not batch.rollout:
        return
    if batch.rollout_return_denoising_env:
        if batch._rollout_denoising_env_state is not None:
            raise RuntimeError("The denoising env of this request was already recorded")
        if pos_cond_kwargs is None:
            raise ValueError("The denoising stage recorded no conditional branch")
        env_args = denoising_env_args_of(pipeline_config)
        batch._rollout_denoising_env_state = RolloutDenoisingEnv(
            pos_cond_kwargs=_env_kwargs(pos_cond_kwargs, env_args),
            neg_cond_kwargs=(
                _env_kwargs(neg_cond_kwargs, env_args)
                if neg_cond_kwargs is not None
                else None
            ),
        )
    if batch.rollout_stop_step_index == -1:
        _complete_zero_step_rollout(batch=batch, pipeline_config=pipeline_config)
        raise ZeroStepRolloutComplete()


def _env_kwargs(
    kwargs: dict[str, Any], env_args: frozenset[str] | None
) -> dict[str, Any]:
    """A copy of ``kwargs`` without the args passed as None or not registered."""
    return {
        k: v
        for k, v in kwargs.items()
        if v is not None and (env_args is None or k in env_args)
    }


def _gathered_env_kwargs_on_cpu(
    batch: Req, kwargs: dict[str, Any], pipeline_config: Any
) -> dict[str, Any]:
    return _kwargs_to_cpu(
        pipeline_config.gather_denoising_env_static_for_sp(batch, kwargs)
    )


def finalize_rollout_if_enabled(
    *,
    batch: Req,
    stream: str,
    latents: torch.Tensor,
    num_inference_steps: int,
    final_timestep: torch.Tensor,
) -> None:
    """Collect one stream's rollout data from its controller. A stream the request
    does not roll out has none, so the call does nothing.

    Must be called before ``_post_denoising_loop`` so that ``latents`` (the
    stream's last ``scheduler.step`` output) is still SP-sharded and can be
    gathered uniformly with the per-step trajectory latents.
    """
    if not batch.rollout:
        return
    controller = batch.rollout_controllers.get(stream)
    if controller is None:
        return
    if controller.stream_data is not None:
        raise RuntimeError(f"Rollout stream {stream!r} was already finalized")
    controller.collect_rollout_stream_data(
        batch=batch,
        final_latents=latents,
        num_inference_steps=num_inference_steps,
        final_timestep=final_timestep,
    )


def publish_rollout_if_enabled(*, batch: Req, pipeline_config: Any) -> None:
    """Publish the request's rollout result: every requested stream's data and the
    denoising env. Called once, after every stream is finalized."""
    if not batch.rollout:
        return
    requested = _requested_rollout_streams(batch)
    unprepared = set(requested) - batch.rollout_controllers.keys()
    if unprepared:
        raise RuntimeError(
            f"Requested rollout streams {sorted(unprepared)} were not prepared by "
            "the denoising stage"
        )
    unfinalized = [
        stream
        for stream in requested
        if batch.rollout_controllers[stream].stream_data is None
    ]
    if unfinalized:
        raise RuntimeError(
            f"Requested rollout streams {unfinalized} were not finalized by the "
            "denoising stage"
        )
    env = None
    if batch.rollout_return_denoising_env:
        recorded = batch._rollout_denoising_env_state
        if recorded is None:
            raise RuntimeError(
                "The request asked for the denoising env but the denoising stage "
                "recorded none"
            )
        env = RolloutDenoisingEnv(
            pos_cond_kwargs=_gathered_env_kwargs_on_cpu(
                batch, recorded.pos_cond_kwargs, pipeline_config
            ),
            neg_cond_kwargs=(
                _gathered_env_kwargs_on_cpu(
                    batch, recorded.neg_cond_kwargs, pipeline_config
                )
                if recorded.neg_cond_kwargs is not None
                else None
            ),
        )
    # One assignment: a failure before it leaves no partial trajectory.
    batch.rollout_trajectory_data = RolloutTrajectoryData(
        denoising_env=env,
        streams={
            stream: batch.rollout_controllers[stream].stream_data
            for stream in requested
        },
    )
