# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass

import torch

from .denoise_loop import MiniMaxH3DenoiseBranch
from .packed_sequence import minimax_h3_packed_sequence


def window_ranges(
    frames: int, count: int, offset: int = 0
) -> tuple[tuple[int, int], ...]:
    if not 2 <= count < frames:
        raise ValueError(
            f"Cannot fit {count} overlapping windows in {frames} latent frames"
        )
    # W2 was measured with overlap relative to the full timeline.
    overlap = max(1, round(frames * 0.08 / (1 if count == 2 else count)))
    if count == 2:
        starts = ((frames - overlap) // 2 + offset,)
    else:
        starts = tuple(
            min(
                max(round(i * frames / count) - overlap // 2, 1 + (i - 1) * overlap),
                frames - 1 - (count - i) * overlap,
            )
            + offset
            for i in range(1, count)
        )
    stops = tuple(start + overlap for start in starts)
    if (
        starts[0] <= 0
        or stops[-1] >= frames
        or any(stop > start for stop, start in zip(stops, starts[1:]))
    ):
        raise ValueError(
            "MiniMax H3 window offset leaves an empty edge or triple overlap"
        )
    return tuple(zip((0, *starts), (*stops, frames)))


@dataclass
class _Window:
    video: slice
    audio: torch.Tensor
    branch: MiniMaxH3DenoiseBranch
    timesteps: list


def _ramps(ranges, device, rows_per_time=1):
    lengths = [left[1] - right[0] for left, right in zip(ranges, ranges[1:])]
    return tuple(
        (
            (torch.arange(length, dtype=torch.float32, device=device) + 0.5) / length
        ).repeat_interleave(rows_per_time)
        for length in lengths
    )


def _blend_into(values, ramps, output):
    start = 0
    for index, value in enumerate(values):
        left = ramps[index - 1].numel() if index else 0
        right = ramps[index].numel() if index < len(ramps) else 0
        stop = start + value.shape[0]
        output[start + left : stop - right].copy_(value[left : value.shape[0] - right])
        if right:
            ramp = ramps[index].reshape(right, *([1] * (output.ndim - 1)))
            torch.lerp(
                value[-right:].float(),
                values[index + 1][:right].float(),
                ramp,
                out=output[stop - right : stop],
            )
        start = stop - right


def prepare_window_predictor(
    *,
    packed,
    tags,
    text_embeddings,
    latent_shape,
    audio_t,
    count,
    sigmas,
    device,
    prepare_branch,
    forward,
):
    frames, height, width = latent_shape
    frame_rows = packed["img_pos"].numel() // frames
    audio_pos = packed["audio_pos"].reshape(-1, audio_t)
    audio_ids = torch.arange(audio_pos.numel()).reshape_as(audio_pos)
    positions = packed["img_position_ids"]
    video_times = positions[packed["img_pos"][::frame_rows], 0]
    audio_times = positions[audio_pos[0], 0]
    center = window_ranges(frames, count)
    radius = min(max(1, frames // 20), center[1][0] - 1, frames - center[-2][1] - 1)
    plans = {}

    for offset in (0, radius, -radius) if radius else (0,):
        video_ranges = window_ranges(frames, count, offset) if offset else center
        audio_ranges = tuple(
            (
                0
                if start == 0
                else int(torch.searchsorted(audio_times, video_times[start])),
                audio_t
                if stop == frames
                else int(torch.searchsorted(audio_times, video_times[stop])),
            )
            for start, stop in video_ranges
        )
        for index, (a_start, a_stop) in enumerate(audio_ranges):
            if (
                a_start >= a_stop
                or (
                    index
                    and not audio_ranges[index - 1][0]
                    < a_start
                    < audio_ranges[index - 1][1]
                    < a_stop
                )
                or (index > 1 and a_start < audio_ranges[index - 2][1])
            ):
                raise ValueError(
                    "MiniMax H3 window geometry requires disjoint audio seams"
                )
        windows = []
        for (v_start, v_stop), (a_start, a_stop) in zip(video_ranges, audio_ranges):
            video = slice(v_start * frame_rows, v_stop * frame_rows)
            audio = audio_ids[:, a_start:a_stop]
            layout = minimax_h3_packed_sequence(
                text_len=packed["txt_len"],
                latent_t=v_stop - v_start,
                latent_h=height,
                latent_w=width,
                audio_t=a_stop - a_start,
                include_keyframe_cond=False,
            )
            local = torch.cat(
                (layout["text_pos"], layout["audio_pos"], layout["img_pos"])
            )
            source = torch.cat(
                (
                    packed["text_pos"],
                    audio_pos[:, a_start:a_stop].flatten(),
                    packed["img_pos"][video],
                )
            )
            # Keep the original multimodal positions when repacking physical rows.
            layout["img_position_ids"][local] = positions[source]
            layout["token_tags"][local] = tags[source]
            branch = MiniMaxH3DenoiseBranch(
                packed=layout,
                text_embeddings=text_embeddings,
                token_tags=layout["token_tags"],
                device=device,
            )
            timesteps = branch.prepare_timestep_plan(
                video_timesteps=[1.0 - s for s in sigmas["video"][:-1]],
                audio_timesteps=[1.0 - s for s in sigmas["audio"][:-1]],
                imgvid_cond_noise_aug=0.0,
                audio_ref_cond_noise_aug=0.0,
            )
            prepare_branch(branch)
            windows.append(
                _Window(video, audio.to(device).contiguous(), branch, timesteps)
            )
        plans[offset] = (
            windows,
            _ramps(video_ranges, device, frame_rows),
            _ramps(audio_ranges, device),
        )

    video_out = audio_out = None
    channels = audio_pos.shape[0]

    def predict(model, video, audio, step, timestep, slot):
        nonlocal video_out, audio_out
        offset = (0, radius, -radius, 0)[step]
        windows, video_ramps, audio_ramps = plans[offset]
        video_values, audio_values = [], []
        for window in windows:
            local_timestep = window.timesteps[step]
            if local_timestep.fp32_bits != timestep.fp32_bits:
                raise ValueError(
                    "MiniMax H3 window timestep plan differs from the full plan"
                )
            kwargs = window.branch.forward_kwargs(
                video_rows=video[window.video],
                audio_rows=audio.index_select(0, window.audio.flatten()),
                step_timesteps=local_timestep,
                adaln_slot=slot,
            )
            v, a = forward(model, kwargs, step)
            video_values.append(v)
            audio_values.append(a.reshape(channels, -1, a.shape[-1]).transpose(0, 1))
        if video_out is None:
            video_out = torch.empty_like(video, dtype=torch.float32)
            audio_out = torch.empty_like(audio, dtype=torch.float32)
        _blend_into(video_values, video_ramps, video_out)
        _blend_into(
            audio_values,
            audio_ramps,
            audio_out.view(channels, audio_t, -1).transpose(0, 1),
        )
        return video_out, audio_out

    return predict
