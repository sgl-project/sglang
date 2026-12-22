# SPDX-License-Identifier: Apache-2.0
"""RL-specific dataclasses used by post-training and rollout paths."""

from dataclasses import dataclass
from typing import Any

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
    image_kwargs: dict[str, Any] | None = None
    pos_cond_kwargs: dict[str, Any] | None = None
    neg_cond_kwargs: dict[str, Any] | None = None
    guidance: torch.Tensor | None = None


@dataclass
class RolloutDitTrajectory:
    # [B, T+1, ...]: per-step noisy latents x_{t_0..t_{T-1}} followed by the
    # final denoised latent x_{t_T} (last scheduler.step output).
    latents: torch.Tensor | None = None
    timesteps: torch.Tensor | None = None  # [T]
    # [T+1] scheduler.sigmas snapshot (post-shift, includes terminal 0).
    sigmas: torch.Tensor | None = None


@dataclass
class RolloutTrajectoryData:
    rollout_log_probs: torch.Tensor | None = None
    rollout_debug_tensors: RolloutDebugTensors | None = None
    denoising_env: RolloutDenoisingEnv | None = None
    dit_trajectory: RolloutDitTrajectory | None = None


def _cat_per_output(tensors: list[torch.Tensor | None]) -> torch.Tensor | None:
    """Concatenate complete per-output tensor fields along the batch dimension."""
    if not tensors or any(tensor is None for tensor in tensors):
        return None
    return torch.cat(tensors, dim=0)


# Conditioning entries that are NOT [B, ...] tensors. RoPE caches (Qwen-Image's
# ``freqs_cis``/``freqs_complex``) are normally [seq, channels] tuple tables
# shared by the whole batch; ragged Z-Image batches store one tuple per row in
# a list so slicing and selection keep each sample's own offsets.
_SHARED_COND_KEYS = frozenset({"freqs_cis", "freqs_complex"})


def _freqs_cis_equal(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_freqs_cis_equal(x, y) for x, y in zip(a, b))
    return a == b


def _collapse_freqs_cis(tables: list[Any]) -> Any:
    """Return a shared tuple when every selected row uses the same RoPE table."""
    if not tables:
        return tables
    first = tables[0]
    if len(tables) == 1 or all(_freqs_cis_equal(entry, first) for entry in tables[1:]):
        return first
    return tables


def _cat_shared_cond(values: list[dict[str, Any]], key: str) -> Any:
    column = [v[key] for v in values]
    has_per_row = any(isinstance(item, list) for item in column)
    differs = (
        key == "freqs_cis"
        and "caption_valid_lens" in values[0]
        and any(not _freqs_cis_equal(item, column[0]) for item in column[1:])
    )
    if not has_per_row and not differs:
        return column[0]
    rows = []
    for entry, item in zip(values, column):
        if isinstance(item, list):
            rows.extend(item)
        else:
            valid_lens = entry.get("caption_valid_lens")
            count = (
                int(valid_lens.shape[0])
                if isinstance(valid_lens, torch.Tensor) and valid_lens.ndim == 1
                else 1
            )
            rows.extend([item] * count)
    return _collapse_freqs_cis(rows)


def _is_row_list(kwargs: dict, key: str) -> bool:
    # Z-Image sends a list of unbatched captions. Other pipelines may send
    # one batched tensor per encoder under the same key.
    return isinstance(kwargs[key], list) and (
        key in ("txt_seq_lens", "img_shapes")
        or (key == "encoder_hidden_states" and "caption_valid_lens" in kwargs)
    )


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
            if k in _SHARED_COND_KEYS:
                out[k] = _cat_shared_cond(values, k)
            elif _is_row_list(first, k):
                out[k] = [row for v in values for row in v[k]]
            else:
                out[k] = _tensor_tree_cat([v[k] for v in values])
        return out
    if isinstance(first, (list, tuple)):
        items = [_tensor_tree_cat([v[i] for v in values]) for i in range(len(first))]
        return type(first)(items)
    return first


def _slice_rows(value: Any, rows: slice, sample_batch_size: int | None) -> Any:
    """Keep the batch axis internally; remove it only for a single HTTP sample."""
    if isinstance(value, torch.Tensor):
        if value.ndim == 0 or rows.start >= value.shape[0]:
            return value
        if sample_batch_size is None:
            return value[rows]
        if value.shape[0] == sample_batch_size:
            return value[rows.start].contiguous()
        return value
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key in _SHARED_COND_KEYS:
                if isinstance(item, list):
                    if sample_batch_size is not None:
                        out[key] = (
                            item[rows.start] if rows.start < len(item) else item[0]
                        )
                    else:
                        sliced = item[rows] if rows.start < len(item) else item
                        out[key] = _collapse_freqs_cis(sliced)
                else:
                    out[key] = item
            elif _is_row_list(value, key):
                # Keep one entry per selected sample, even for the HTTP response.
                out[key] = item[rows] if rows.start < len(item) else item
            else:
                out[key] = _slice_rows(item, rows, sample_batch_size)
        return out
    if isinstance(value, (list, tuple)):
        return type(value)([_slice_rows(v, rows, sample_batch_size) for v in value])
    return value


def _cat_envs(
    envs: list["RolloutDenoisingEnv | None"],
) -> "RolloutDenoisingEnv | None":
    """Concatenate per-request conditioning envs along the batch dimension."""
    if any(env is None for env in envs):
        return None
    return RolloutDenoisingEnv(
        image_kwargs=(
            _tensor_tree_cat([env.image_kwargs for env in envs])
            if all(env.image_kwargs is not None for env in envs)
            else None
        ),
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
        guidance=_cat_per_output([env.guidance for env in envs]),
    )


def concat_rollout_trajectory_data(
    per_output: list[RolloutTrajectoryData | None],
) -> RolloutTrajectoryData | None:
    """Combine aligned per-output trajectories into one batched trajectory."""
    if any(data is None for data in per_output):
        return None

    first = per_output[0]
    if len(per_output) == 1:
        return first

    debug_tensors = None
    if all(data.rollout_debug_tensors is not None for data in per_output):
        debug = [data.rollout_debug_tensors for data in per_output]
        debug_tensors = RolloutDebugTensors(
            rollout_variance_noises=_cat_per_output(
                [entry.rollout_variance_noises for entry in debug]
            ),
            rollout_prev_sample_means=_cat_per_output(
                [entry.rollout_prev_sample_means for entry in debug]
            ),
            rollout_noise_std_devs=_cat_per_output(
                [entry.rollout_noise_std_devs for entry in debug]
            ),
            rollout_model_outputs=_cat_per_output(
                [entry.rollout_model_outputs for entry in debug]
            ),
        )

    dit_trajectory = None
    if all(data.dit_trajectory is not None for data in per_output):
        dit_trajectory = RolloutDitTrajectory(
            latents=_cat_per_output(
                [data.dit_trajectory.latents for data in per_output]
            ),
            timesteps=first.dit_trajectory.timesteps,
            sigmas=first.dit_trajectory.sigmas,
        )

    return RolloutTrajectoryData(
        rollout_log_probs=_cat_per_output(
            [data.rollout_log_probs for data in per_output]
        ),
        rollout_debug_tensors=debug_tensors,
        denoising_env=_cat_envs([data.denoising_env for data in per_output]),
        dit_trajectory=dit_trajectory,
    )


def slice_rollout_trajectory_range(
    rollout_trajectory_data: RolloutTrajectoryData | None,
    start: int,
    end: int,
) -> RolloutTrajectoryData | None:
    """Keep the [start:end) rows of a dynamically batched trajectory."""
    return _select_trajectory(rollout_trajectory_data, slice(start, end))


def select_rollout_sample(
    data: RolloutTrajectoryData | None, sample_idx: int, batch_size: int
) -> RolloutTrajectoryData | None:
    """Select one HTTP response, removing the batch axis from per-sample tensors."""
    return _select_trajectory(data, slice(sample_idx, sample_idx + 1), batch_size)


def _select_trajectory(
    data: RolloutTrajectoryData | None,
    rows: slice,
    sample_batch_size: int | None = None,
) -> RolloutTrajectoryData | None:
    if data is None:
        return None

    def select(value):
        return _slice_rows(value, rows, sample_batch_size)

    debug = data.rollout_debug_tensors
    if debug is not None:
        debug = RolloutDebugTensors(
            rollout_variance_noises=select(debug.rollout_variance_noises),
            rollout_prev_sample_means=select(debug.rollout_prev_sample_means),
            rollout_noise_std_devs=select(debug.rollout_noise_std_devs),
            rollout_model_outputs=select(debug.rollout_model_outputs),
        )

    env = data.denoising_env
    if env is not None:
        env = RolloutDenoisingEnv(
            image_kwargs=select(env.image_kwargs),
            pos_cond_kwargs=select(env.pos_cond_kwargs),
            neg_cond_kwargs=select(env.neg_cond_kwargs),
            guidance=select(env.guidance),
        )

    dit = data.dit_trajectory
    if dit is not None:
        dit = RolloutDitTrajectory(
            latents=select(dit.latents), timesteps=dit.timesteps, sigmas=dit.sigmas
        )

    return RolloutTrajectoryData(
        rollout_log_probs=select(data.rollout_log_probs),
        rollout_debug_tensors=debug,
        denoising_env=env,
        dit_trajectory=dit,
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
