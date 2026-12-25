# SPDX-License-Identifier: Apache-2.0
"""RL-specific dataclasses used by post-training and rollout paths."""

from dataclasses import dataclass, field, fields, replace
from typing import Any, Callable

import torch


@dataclass
class RolloutDebugTensors:
    """Container for rollout debug tensors collected during denoising."""

    rollout_variance_noises: torch.Tensor | None = None
    rollout_prev_sample_means: torch.Tensor | None = None
    rollout_noise_std_devs: torch.Tensor | None = None
    rollout_model_outputs: torch.Tensor | None = None


@dataclass
class RolloutDenoisingEnv:
    """The conditional and the unconditional CFG branch's loop-invariant DiT forward kwargs."""

    pos_cond_kwargs: dict[str, Any] | None = None
    neg_cond_kwargs: dict[str, Any] | None = None


@dataclass
class RolloutDitTrajectory:
    # [B, T+1, ...]: per-step noisy latents x_{t_0..t_{T-1}} followed by the
    # final denoised latent x_{t_T} (last scheduler.step output).
    latents: torch.Tensor | None = None
    timesteps: torch.Tensor | None = None  # [T+1], includes the terminal timestep
    # [T+1] the stream's rollout sigma grid (post-shift, includes terminal 0).
    sigmas: torch.Tensor | None = None
    # [K] original step index of each kept latent (0..T); None means the full
    # 0..T trajectory. Set whenever rollout_return_step_indices filtered it.
    latent_step_indices: torch.Tensor | None = None


@dataclass
class RolloutSdeRngStates:
    """Per-step generator state snapshots captured immediately before each SDE noise draw."""

    # [B, K, S] uint8 CPU tensor of generator.get_state() bytes (16B CUDA Philox, 5056B CPU MT19937).
    states: torch.Tensor
    # [K] int64 CPU tensor: original denoising step index of each row along dim 1.
    step_indices: torch.Tensor
    # Generator device type ("cuda" or "cpu") required to reconstruct a matching torch.Generator.
    generator_device: str


@dataclass
class RolloutStreamData:
    rollout_log_probs: torch.Tensor | None = None
    rollout_debug_tensors: RolloutDebugTensors | None = None
    dit_trajectory: RolloutDitTrajectory | None = None
    rollout_sde_rng_states: RolloutSdeRngStates | None = None
    # The SDE kernel the stream was rolled out with, keyed like the request fields.
    rollout_sde_kernel: dict[str, Any] | None = None


@dataclass
class RolloutTrajectoryData:
    """The denoising env shared by every stream, and each stream's rollout data by name."""

    denoising_env: RolloutDenoisingEnv | None = None
    streams: dict[str, RolloutStreamData] = field(default_factory=dict)


def map_per_sample_tensors(
    stream_data: RolloutStreamData,
    fn: Callable[[torch.Tensor | None], torch.Tensor | None],
) -> RolloutStreamData:
    """Apply ``fn`` to every per-sample tensor of one stream; its timesteps, sigmas
    and step indices are per request and kept."""
    debug_tensors = stream_data.rollout_debug_tensors
    dit_trajectory = stream_data.dit_trajectory
    sde_rng_states = stream_data.rollout_sde_rng_states
    return RolloutStreamData(
        rollout_log_probs=fn(stream_data.rollout_log_probs),
        rollout_debug_tensors=(
            RolloutDebugTensors(
                **{
                    tensor_field.name: fn(getattr(debug_tensors, tensor_field.name))
                    for tensor_field in fields(RolloutDebugTensors)
                }
            )
            if debug_tensors is not None
            else None
        ),
        dit_trajectory=(
            replace(dit_trajectory, latents=fn(dit_trajectory.latents))
            if dit_trajectory is not None
            else None
        ),
        rollout_sde_rng_states=(
            replace(sde_rng_states, states=fn(sde_rng_states.states))
            if sde_rng_states is not None
            else None
        ),
        rollout_sde_kernel=stream_data.rollout_sde_kernel,
    )


def _cat_per_output(tensors: list[torch.Tensor | None]) -> torch.Tensor | None:
    """Concatenate complete per-output tensor fields along the batch dimension."""
    if not tensors or any(tensor is None for tensor in tensors):
        return None
    return torch.cat(tensors, dim=0)


def _slice_dim(
    tensor: torch.Tensor | None, start: int, end: int
) -> torch.Tensor | None:
    """Slice a [start:end) range along the batch dimension, else pass through."""
    if tensor is None or tensor.dim() < 1 or start >= tensor.shape[0]:
        return tensor
    return tensor[start:end]


# Conditioning entries that are NOT [B, ...] tensors. RoPE caches (Qwen-Image's
# ``freqs_cis``/``freqs_complex``) are [seq, channels] tables shared by the whole
# batch, so they must never be sliced or concatenated along dim 0.
_SHARED_COND_KEYS = frozenset({"freqs_cis", "freqs_complex"})
# Python lists holding one entry per batch row (e.g. Qwen's ``txt_seq_lens`` and
# ``img_shapes``).
_PER_ROW_LIST_KEYS = frozenset({"txt_seq_lens", "img_shapes"})


def _tensor_tree_cat(values: list[Any]) -> Any:
    """Recursively concatenate aligned conditioning trees (dict/list/tuple/Tensor)
    along the batch dimension, mirroring ``rollout_hooks._kwargs_to_cpu``'s shape.
    Shared caches keep the first request's value; per-row lists are joined."""
    first = values[0]
    if isinstance(first, torch.Tensor):
        return torch.cat(values, dim=0)
    if isinstance(first, dict):
        out = {}
        for k in first:
            column = [v[k] for v in values]
            if k in _SHARED_COND_KEYS:
                out[k] = column[0]
            elif k in _PER_ROW_LIST_KEYS and isinstance(column[0], list):
                out[k] = [row for entry in column for row in entry]
            else:
                out[k] = _tensor_tree_cat(column)
        return out
    if isinstance(first, (list, tuple)):
        items = [_tensor_tree_cat([v[i] for v in values]) for i in range(len(first))]
        return type(first)(items)
    return first


def _tensor_tree_slice(value: Any, start: int, end: int) -> Any:
    """Recursively slice a [start:end) range out of a conditioning tree."""
    if isinstance(value, torch.Tensor):
        return _slice_dim(value, start, end)
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k in _SHARED_COND_KEYS:
                out[k] = v
            elif k in _PER_ROW_LIST_KEYS and isinstance(v, list):
                out[k] = v[start:end] if start < len(v) else v
            else:
                out[k] = _tensor_tree_slice(v, start, end)
        return out
    if isinstance(value, (list, tuple)):
        items = [_tensor_tree_slice(v, start, end) for v in value]
        return type(value)(items)
    return value


def _cat_envs(
    envs: list["RolloutDenoisingEnv | None"],
) -> "RolloutDenoisingEnv | None":
    """Concatenate per-request conditioning envs along the batch dimension."""
    if any(env is None for env in envs):
        return None
    return RolloutDenoisingEnv(
        pos_cond_kwargs=(
            _tensor_tree_cat([env.pos_cond_kwargs for env in envs])
            if all(env.pos_cond_kwargs is not None for env in envs)
            else None
        ),
        neg_cond_kwargs=(
            _tensor_tree_cat([env.neg_cond_kwargs for env in envs])
            if all(env.neg_cond_kwargs is not None for env in envs)
            else None
        ),
    )


def _slice_env(
    env: "RolloutDenoisingEnv | None", start: int, end: int
) -> "RolloutDenoisingEnv | None":
    """Keep the [start:end) rows of a conditioning env."""
    if env is None:
        return None
    return RolloutDenoisingEnv(
        pos_cond_kwargs=(
            _tensor_tree_slice(env.pos_cond_kwargs, start, end)
            if env.pos_cond_kwargs is not None
            else None
        ),
        neg_cond_kwargs=(
            _tensor_tree_slice(env.neg_cond_kwargs, start, end)
            if env.neg_cond_kwargs is not None
            else None
        ),
    )


def _concat_stream_data(per_output: list[RolloutStreamData]) -> RolloutStreamData:
    debug_tensors = None
    if all(stream_data.rollout_debug_tensors is not None for stream_data in per_output):
        debug_tensors = RolloutDebugTensors(
            **{
                tensor_field.name: _cat_per_output(
                    [
                        getattr(stream_data.rollout_debug_tensors, tensor_field.name)
                        for stream_data in per_output
                    ]
                )
                for tensor_field in fields(RolloutDebugTensors)
            }
        )
    dit_trajectory = None
    if all(stream_data.dit_trajectory is not None for stream_data in per_output):
        dit_trajectory = replace(
            per_output[0].dit_trajectory,
            latents=_cat_per_output(
                [stream_data.dit_trajectory.latents for stream_data in per_output]
            ),
        )
    sde_rng_states = None
    if all(stream_data.rollout_sde_rng_states is not None for stream_data in per_output):
        first_rng = per_output[0].rollout_sde_rng_states
        for stream_data in per_output[1:]:
            rng = stream_data.rollout_sde_rng_states
            if rng.generator_device != first_rng.generator_device:
                raise ValueError(
                    "Outputs of one request must share rollout_sde_rng_states.generator_device: "
                    f"{first_rng.generator_device!r} vs {rng.generator_device!r}"
                )
            if not torch.equal(rng.step_indices, first_rng.step_indices):
                raise ValueError(
                    "Outputs of one request must share rollout_sde_rng_states.step_indices"
                )
        sde_rng_states = replace(
            first_rng,
            states=_cat_per_output(
                [
                    stream_data.rollout_sde_rng_states.states
                    for stream_data in per_output
                ]
            ),
        )
    return RolloutStreamData(
        rollout_log_probs=_cat_per_output(
            [stream_data.rollout_log_probs for stream_data in per_output]
        ),
        rollout_debug_tensors=debug_tensors,
        dit_trajectory=dit_trajectory,
        rollout_sde_rng_states=sde_rng_states,
        rollout_sde_kernel=per_output[0].rollout_sde_kernel,
    )


def concat_rollout_trajectory_data(
    per_output: list[RolloutTrajectoryData | None],
) -> RolloutTrajectoryData | None:
    """Combine aligned per-output trajectories into one batched trajectory."""
    if not per_output or any(data is None for data in per_output):
        return None
    if len(per_output) == 1:
        return per_output[0]
    streams = per_output[0].streams.keys()
    if any(data.streams.keys() != streams for data in per_output):
        raise ValueError("Outputs of one request must roll out the same streams")
    return RolloutTrajectoryData(
        denoising_env=_cat_envs([data.denoising_env for data in per_output]),
        streams={
            stream: _concat_stream_data([data.streams[stream] for data in per_output])
            for stream in streams
        },
    )


def slice_rollout_trajectory_range(
    rollout_trajectory_data: RolloutTrajectoryData | None,
    start: int,
    end: int,
) -> RolloutTrajectoryData | None:
    """Keep the [start:end) output rows of a batched rollout trajectory.

    Used both to select a single output (``end = start + 1``) and to split a
    dynamically-batched result back into its per-request slices.
    """
    if rollout_trajectory_data is None:
        return None

    def select(tensor: torch.Tensor | None) -> torch.Tensor | None:
        return _slice_dim(tensor, start, end)

    return RolloutTrajectoryData(
        denoising_env=_slice_env(rollout_trajectory_data.denoising_env, start, end),
        streams={
            stream: map_per_sample_tensors(stream_data, select)
            for stream, stream_data in rollout_trajectory_data.streams.items()
        },
    )


def select_output_rollout_trajectory(
    rollout_trajectory_data: RolloutTrajectoryData | None,
    output_index: int | None,
) -> RolloutTrajectoryData | None:
    """Select one output row from a batched rollout trajectory."""
    if rollout_trajectory_data is None or output_index is None:
        return rollout_trajectory_data
    return slice_rollout_trajectory_range(
        rollout_trajectory_data, output_index, output_index + 1
    )
