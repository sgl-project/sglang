# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Multimodal processor for Nemotron Shortcut: the checkpoint's processor
expands each image into rows of image tokens for the Pixtral tower; a video is
a list of timestamped frames, each embedded as an image. With EVS on, the model
drops frame tokens that barely change from the previous frame."""

import bisect
import math
from typing import Any, Callable, List, Sequence, Tuple, Union

import msgspec
import numpy as np
import torch

from sglang.srt.configs.nemotron_shortcut import video_pruning_rate
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalProcessorOutput,
)
from sglang.srt.models.nemotron_shortcut import Nemotron4ForConditionalGeneration
from sglang.srt.multimodal.evs.evs_core import compute_retained_tokens_count
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    MultimodalSpecialTokens,
)
from sglang.srt.multimodal.processors.pixtral import PixtralProcessor

# Training video geometry: a square of 1024 patches (32 x 32, 448 px at patch 14),
# the aspect ratio not kept.
_VIDEO_TARGET_NUM_PATCHES = 1024
_VIDEO_TOKEN = "<nemo:video>"


class VideoSampling(msgspec.Struct, frozen=True):
    """The training frame rule; override with --mm-process-config '{"video": {...}}'."""

    max_frames: int = 64
    sampling_fps: float = 2.0
    min_frames: int = 8


def sample_training_frames(
    *, num_frames: int, fps: float, sampling: VideoSampling
) -> Tuple[List[int], List[float]]:
    """Source frame index and time in seconds of each sampled frame (temporal patch 1).

    The checkpoint's `sample_video_frames`: the times are float32, as in training,
    so the two-decimal labels match. An index can repeat.
    """
    if num_frames < 1:
        raise ValueError("A video needs at least one frame.")
    if not fps > 0:
        raise ValueError(f"Frame sampling needs a known video fps, got {fps!r}.")
    duration = num_frames / fps
    if num_frames < sampling.min_frames:
        count = min(num_frames, sampling.max_frames)
    else:
        count = min(
            max(int(sampling.sampling_fps * duration), sampling.min_frames),
            sampling.max_frames,
        )
    step = float(duration - 1) / count
    times = (step * (torch.arange(count, dtype=torch.float32) + 0.5)).tolist()
    indices = [min(max(math.floor(t * fps), 0), num_frames - 1) for t in times]
    return indices, times


def video_frame_pixels(
    frame: np.ndarray, *, side: int, rescale_factor: float, mean, std
) -> torch.Tensor:
    """One HWC uint8 RGB frame to normalized CHW float32 at side x side.

    Same numerics as the image processor: rescale in float32, then INTER_AREA.
    """
    pixels = frame.astype(np.float32) / np.float32(1.0 / rescale_factor)
    if pixels.shape[:2] != (side, side):
        # OpenCV is optional (the diffusion extra); the checkpoint's image
        # processor requires it too.
        import cv2

        pixels = cv2.resize(pixels, (side, side), interpolation=cv2.INTER_AREA)
    pixels = torch.from_numpy(np.ascontiguousarray(pixels)).permute(2, 0, 1)
    mean = torch.tensor(mean, dtype=torch.float32)[:, None, None]
    std = torch.tensor(std, dtype=torch.float32)[:, None, None]
    return (pixels - mean) / std


def video_prompt_ids(
    *,
    encode: Callable[[str], List[int]],
    times: Sequence[float],
    grid_rows: int,
    grid_cols: int,
    image_token_id: int,
    break_token_id: int,
    end_token_id: int,
) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Token ids of one video and the inclusive span of each row of image tokens.

    The checkpoint's `get_video_prompt` at temporal patch 1. The text between
    frames is encoded segment by segment, as training does around its media marker.
    """
    grid = ([image_token_id] * grid_cols + [break_token_id]) * grid_rows
    grid[-1] = end_token_id
    ids, rows = [], []
    for index, time in enumerate(times):
        head = "This is a video:\n" if index == 0 else "\n"
        ids += encode(f"{head}Frame {index + 1} sampled at {float(time):.2f} seconds: ")
        start = len(ids)
        rows += [
            (start + r * (grid_cols + 1), start + r * (grid_cols + 1) + grid_cols - 1)
            for r in range(grid_rows)
        ]
        ids += grid
    ids += encode("\n")
    return ids, rows


class EvsPrompt(msgspec.Struct, frozen=True):
    ids: List[int]
    # Inclusive; the model embeds every position in it.
    span: Tuple[int, int]
    # The frame label ids between consecutive grids.
    labels: List[List[int]]


def evs_video_prompt(
    *,
    ids: List[int],
    rows: List[Tuple[int, int]],
    grid_rows: int,
    num_kept: int,
    image_token_id: int,
) -> EvsPrompt:
    """Video ids with EVS: the span from the first image token to the last grid's
    end token shrinks by the dropped tokens and becomes image placeholders.

    Which tokens survive is known only after the tower runs, so the model lays
    out the kept tokens, row ends and frame labels inside the span.
    """
    num_grids = len(rows) // grid_rows
    starts = [rows[g * grid_rows][0] for g in range(num_grids)]
    # The end token follows the last row's image tokens.
    ends = [rows[(g + 1) * grid_rows - 1][1] + 1 for g in range(num_grids)]
    num_dropped = sum(e - s + 1 for s, e in rows) - num_kept
    span_len = ends[-1] - starts[0] + 1 - num_dropped
    return EvsPrompt(
        ids=ids[: starts[0]] + [image_token_id] * span_len + ids[ends[-1] + 1 :],
        span=(starts[0], starts[0] + span_len - 1),
        labels=[ids[e + 1 : s] for e, s in zip(ends, starts[1:])],
    )


class VideoLayout(msgspec.Struct, frozen=True):
    """The checkpoint's video settings for splicing frames into a prompt."""

    video_token_id: int
    image_token_id: int
    break_token_id: int
    end_token_id: int
    side: int  # frame side in pixels
    grid: int  # rows of image tokens per frame, and tokens per row
    sampling: VideoSampling
    pruning_rate: float
    rescale_factor: float
    image_mean: Tuple[float, ...]
    image_std: Tuple[float, ...]


def splice_videos(
    *,
    input_ids: List[int],
    videos: List[Any],
    mm_items: List[MultimodalDataItem],
    tokenizer,
    layout: VideoLayout,
) -> List[int]:
    """Replace each <nemo:video> id by its frames; appends one VIDEO item per video."""
    positions = [i for i, t in enumerate(input_ids) if t == layout.video_token_id]
    if len(positions) != len(videos):
        raise ValueError(
            f"Prompt has {len(positions)} {_VIDEO_TOKEN} tokens for "
            f"{len(videos)} videos"
        )
    out: List[int] = []
    growth: List[int] = []
    cursor = 0
    for pos, video in zip(positions, videos):
        out += input_ids[cursor:pos]
        ids, rows, pixels = _video_frames(video, tokenizer=tokenizer, layout=layout)
        item_data = {"image_sizes": [(layout.side, layout.side)] * pixels.shape[0]}
        grid_tokens = layout.grid * layout.grid
        num_kept = compute_retained_tokens_count(
            grid_tokens, pixels.shape[0], layout.pruning_rate
        )
        if num_kept < grid_tokens * pixels.shape[0]:
            evs = evs_video_prompt(
                ids=ids,
                rows=rows,
                grid_rows=layout.grid,
                num_kept=num_kept,
                image_token_id=layout.image_token_id,
            )
            ids, rows = evs.ids, [evs.span]
            item_data.update(
                evs_labels=evs.labels,
                image_break_id=layout.break_token_id,
                image_end_id=layout.end_token_id,
            )
        mm_items.append(
            MultimodalDataItem(
                modality=Modality.VIDEO,
                feature=pixels,
                offsets=[(len(out) + s, len(out) + e) for s, e in rows],
                model_specific_data=item_data,
            )
        )
        out += ids
        growth.append(len(out) - pos - 1)
        cursor = pos + 1
    out += input_ids[cursor:]

    def moved(index: int) -> int:
        before = bisect.bisect_left(positions, index)
        return index + (growth[before - 1] if before else 0)

    for item in mm_items:
        if item.modality == Modality.IMAGE:
            item.offsets = [(moved(s), moved(e)) for s, e in item.offsets]
    return out


def _video_frames(
    video: Any, *, tokenizer, layout: VideoLayout
) -> Tuple[List[int], List[Tuple[int, int]], torch.Tensor]:
    """Prompt ids, image-token row spans and [frames, 3, side, side] pixels."""
    indices, times = sample_training_frames(
        num_frames=len(video), fps=video.avg_fps, sampling=layout.sampling
    )
    unique = sorted(set(indices))
    decoded = video.get_frames_at(unique)
    frame_of = {index: decoded[k] for k, index in enumerate(unique)}
    pixels = torch.stack(
        [
            video_frame_pixels(
                frame_of[index],
                side=layout.side,
                rescale_factor=layout.rescale_factor,
                mean=layout.image_mean,
                std=layout.image_std,
            )
            for index in indices
        ]
    )
    ids, rows = video_prompt_ids(
        encode=lambda text: tokenizer.encode(text, add_special_tokens=False),
        times=times,
        grid_rows=layout.grid,
        grid_cols=layout.grid,
        image_token_id=layout.image_token_id,
        break_token_id=layout.break_token_id,
        end_token_id=layout.end_token_id,
    )
    # The tower casts to its weight dtype; bf16 halves the transport.
    return ids, rows, pixels.to(torch.bfloat16)


class NemotronShortcutMMProcessor(PixtralProcessor):
    models = [Nemotron4ForConditionalGeneration]
    gpu_image_decode = False
    # Frames are resized with cv2 on the CPU, as in training.
    gpu_video_decode = False

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        # Pixtral's __init__ registers a <pad> special token; this tokenizer
        # needs no new tokens, so set up the base class directly.
        BaseMultimodalProcessor.__init__(
            self, hf_config, server_args, _processor, *args, **kwargs
        )
        self.IM_TOKEN_ID = hf_config.image_token_id
        self.image_token = _processor.image_token
        self._merged_patch = _processor.patch_size * _processor.spatial_merge_size
        self._longest_edge = _processor.image_processor.size.longest_edge
        tokenizer = _processor.tokenizer
        self.video_token = _VIDEO_TOKEN
        self.VIDEO_TOKEN_ID = tokenizer.convert_tokens_to_ids(self.video_token)
        if hf_config.video_temporal_patch_size != 1:
            raise NotImplementedError(
                "Nemotron Shortcut video needs video_temporal_patch_size 1, got "
                f"{hf_config.video_temporal_patch_size}"
            )
        side_patches = math.isqrt(_VIDEO_TARGET_NUM_PATCHES)
        side_patches -= side_patches % _processor.spatial_merge_size
        image_processor = _processor.image_processor
        self._video_layout = VideoLayout(
            video_token_id=self.VIDEO_TOKEN_ID,
            image_token_id=self.IM_TOKEN_ID,
            break_token_id=tokenizer.convert_tokens_to_ids(
                _processor.image_break_token
            ),
            end_token_id=tokenizer.convert_tokens_to_ids(_processor.image_end_token),
            side=side_patches * _processor.patch_size,
            grid=side_patches // _processor.spatial_merge_size,
            sampling=msgspec.convert(self.video_config, VideoSampling),
            pruning_rate=video_pruning_rate(hf_config),
            rescale_factor=image_processor.rescale_factor,
            image_mean=tuple(image_processor.image_mean),
            image_std=tuple(image_processor.image_std),
        )
        self.mm_tokens = MultimodalSpecialTokens(
            image_token=self.image_token,
            image_token_id=self.IM_TOKEN_ID,
            video_token=self.video_token,
            video_token_id=self.VIDEO_TOKEN_ID,
        ).build(_processor)

    async def process_mm_data_async(
        self,
        image_data: List[Union[str, bytes]],
        input_text,
        request_obj,
        *args,
        **kwargs,
    ):
        mm_data = await self.load_mm_data(
            prompt=input_text,
            multimodal_tokens=self.mm_tokens,
            image_data=image_data,
            video_data=request_obj.video_data,
            return_text=True,
            # The image processor composites transparency onto white.
            discard_alpha_channel=False,
        )
        # The checkpoint's processor knows only images: each <nemo:video> stays
        # one token, which _splice_videos expands into timestamped frames.
        videos, mm_data.videos = mm_data.videos, []
        mm_items, input_ids, _ = await self.process_and_combine_mm_data_async(
            mm_data, self.mm_tokens
        )
        input_ids = input_ids.tolist()
        if videos:
            if self.mm_processor_executor is None:
                input_ids = self._splice_videos(input_ids, videos, mm_items)
            else:
                input_ids = await self.mm_processor_executor.run(
                    self._splice_videos, input_ids, videos, mm_items
                )
        return MultimodalProcessorOutput(
            mm_items=mm_items,
            input_ids=input_ids,
            im_token_id=self.IM_TOKEN_ID,
            # Frames fill image-token positions, as images do.
            video_token_id=self.IM_TOKEN_ID,
        )

    def _splice_videos(
        self,
        input_ids: List[int],
        videos: List[Any],
        mm_items: List[MultimodalDataItem],
        processor=None,
    ) -> List[int]:
        return splice_videos(
            input_ids=input_ids,
            videos=videos,
            mm_items=mm_items,
            tokenizer=(processor or self._processor).tokenizer,
            layout=self._video_layout,
        )

    def _get_image_nrows(self, images: List[Any]) -> List[int]:
        """Rows of image tokens per image: one contiguous run per row."""
        rows = []
        for image in images:
            # The checkpoint's image processor shrinks (never grows) the image
            # until its longest side fits, then pads each side to a whole patch.
            width, height = image.size
            ratio = max(height / self._longest_edge, width / self._longest_edge, 1.0)
            rows.append(-(-round(height / ratio) // self._merged_patch))
        return rows
