# Copyright 2023-2026 SGLang Team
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
# ==============================================================================

import itertools
import json
import math
import os
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image as PILImage
from transformers import AutoTokenizer
from transformers.image_processing_backends import TorchvisionBackend
from transformers.image_processing_utils import BatchFeature
from transformers.image_transforms import group_images_by_shape, reorder_images
from transformers.image_utils import PILImageResampling, SizeDict
from transformers.processing_utils import ImagesKwargs, MultiModalData, ProcessorMixin
from transformers.utils import TensorType
from transformers.utils.constants import IMAGENET_STANDARD_MEAN, IMAGENET_STANDARD_STD
from transformers.utils.hub import cached_file

PROCESSOR_CONFIG_NAME = "processor_config.json"


def get_aspect_ratio_preserving_size(
    height: int,
    width: int,
    patch_size: int,
    max_tokens: int,
) -> tuple[int, int]:
    """Patch grid closest to the aspect ratio; returns (height, width) in pixels."""
    ideal_patches_height = height / patch_size
    ideal_patches_width = width / patch_size
    ratio = (
        ideal_patches_width / ideal_patches_height if ideal_patches_height > 0 else 1.0
    )
    if ideal_patches_height * ideal_patches_width > max_tokens:
        ideal_patches_height = (max_tokens / ratio) ** 0.5
        ideal_patches_width = ideal_patches_height * ratio
    candidates = list(
        set(
            itertools.product(
                [math.floor(ideal_patches_height), math.ceil(ideal_patches_height)],
                [math.floor(ideal_patches_width), math.ceil(ideal_patches_width)],
            )
        )
    )
    candidates = [
        (patches_height, patches_width)
        for patches_height, patches_width in candidates
        if patches_height >= 1
        and patches_width >= 1
        and patches_height * patches_width <= max_tokens
    ]
    if not candidates:
        candidates = [
            (max(1, round(ideal_patches_height)), max(1, round(ideal_patches_width)))
        ]
    patches_height, patches_width = min(
        candidates, key=lambda grid: abs(grid[0] / grid[1] - height / width)
    )
    return patches_height * patch_size, patches_width * patch_size


class MuseGlimmerImageProcessorKwargs(ImagesKwargs, total=False):
    patch_size: int
    temporal_patch_size: int
    merge_size: int
    max_image_tokens: int


class MuseGlimmerImageProcessor(TorchvisionBackend):
    do_resize = True
    resample = PILImageResampling.LANCZOS
    size = None
    default_to_square = False
    do_rescale = True
    rescale_factor = 1 / 255
    do_normalize = True
    image_mean = IMAGENET_STANDARD_MEAN
    image_std = IMAGENET_STANDARD_STD
    do_convert_rgb = True
    patch_size = 14
    temporal_patch_size = 2
    merge_size = 2
    max_image_tokens = 4096
    valid_kwargs = MuseGlimmerImageProcessorKwargs
    model_input_names = ["pixel_values", "image_grid_thw"]

    def _preprocess(
        self,
        images: list[torch.Tensor],
        do_resize: bool,
        resample,
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean,
        image_std,
        return_tensors: Optional[TensorType],
        patch_size: int,
        temporal_patch_size: int,
        max_image_tokens: int,
        merge_size: int,
        disable_grouping: bool = False,
        **kwargs,
    ) -> BatchFeature:
        if resample == PILImageResampling.LANCZOS:
            # BICUBIC stands in for LANCZOS, which is CPU-only.
            resample = PILImageResampling.BICUBIC

        grouped_images, grouped_images_index = group_images_by_shape(
            images, disable_grouping=disable_grouping
        )
        resized_images_grouped = {}
        for shape, stacked_images in grouped_images.items():
            if do_resize:
                height, width = stacked_images.shape[-2:]
                resized_height, resized_width = get_aspect_ratio_preserving_size(
                    height=height,
                    width=width,
                    patch_size=patch_size * merge_size,
                    max_tokens=max_image_tokens,
                )
                stacked_images = self.resize(
                    image=stacked_images,
                    size=SizeDict(height=resized_height, width=resized_width),
                    resample=resample,
                    antialias=True,
                )
            resized_images_grouped[shape] = stacked_images
        resized_images = reorder_images(resized_images_grouped, grouped_images_index)

        grouped_images, grouped_images_index = group_images_by_shape(
            resized_images, disable_grouping=disable_grouping
        )
        processed_images_grouped = {}
        processed_grids = {}
        for shape, stacked_images in grouped_images.items():
            resized_height, resized_width = stacked_images.shape[-2:]
            patches = self.rescale_and_normalize(
                stacked_images,
                do_rescale,
                rescale_factor,
                do_normalize,
                image_mean,
                image_std,
            )
            if patches.ndim == 4:
                patches = patches.unsqueeze(1)

            if patches.shape[1] % temporal_patch_size != 0:
                repeats = patches[:, -1:].repeat(1, temporal_patch_size - 1, 1, 1, 1)
                patches = torch.cat([patches, repeats], dim=1)

            batch_size, grid_t, channel = patches.shape[:3]
            grid_t = grid_t // temporal_patch_size
            grid_h, grid_w = resized_height // patch_size, resized_width // patch_size

            patches = patches.view(
                batch_size,
                grid_t,
                temporal_patch_size,
                channel,
                grid_h,
                patch_size,
                grid_w,
                patch_size,
            )
            patches = patches.permute(0, 1, 4, 6, 2, 3, 5, 7)
            flatten_patches = patches.reshape(
                batch_size,
                grid_t * grid_h * grid_w,
                temporal_patch_size * channel * patch_size * patch_size,
            )

            processed_images_grouped[shape] = flatten_patches
            processed_grids[shape] = [[grid_t, grid_h, grid_w]] * batch_size

        processed_images = reorder_images(
            processed_images_grouped, grouped_images_index
        )
        processed_grids = reorder_images(processed_grids, grouped_images_index)
        pixel_values = torch.cat(processed_images, dim=0)
        image_grid_thw = torch.tensor(processed_grids)

        return BatchFeature(
            data={"pixel_values": pixel_values, "image_grid_thw": image_grid_thw},
            tensor_type=return_tensors,
        )

    def get_number_of_image_patches(self, height: int, width: int, images_kwargs=None):
        """Patch rows a (height, width) image expands to."""
        images_kwargs = images_kwargs or {}
        patch_size = images_kwargs.get("patch_size", self.patch_size)
        merge_size = images_kwargs.get("merge_size", self.merge_size)
        max_image_tokens = images_kwargs.get("max_image_tokens", self.max_image_tokens)

        resized_height, resized_width = get_aspect_ratio_preserving_size(
            height=height,
            width=width,
            patch_size=patch_size * merge_size,
            max_tokens=max_image_tokens,
        )
        return (resized_height // patch_size) * (resized_width // patch_size)

    def _validate_preprocess_kwargs(self, **kwargs):
        kwargs["do_resize"] = False
        super()._validate_preprocess_kwargs(**kwargs)


class MuseGlimmerVideoProcessor:
    """Video preprocessor matching Muse Glimmer 1.0 (vcr=1) and 1.5 (vcr=4/16)."""

    def __init__(
        self,
        patch_size: int = 14,
        temporal_patch_size: int = 2,
        merge_size: int = 2,
        video_compression_ratio: int = 1,
        max_video_frame_tokens: int = 144,
        num_frames: int = 96,
        fps: float = 2.0,
        do_resize: bool = True,
        do_rescale: bool = True,
        rescale_factor: float = 1 / 255,
        do_normalize: bool = True,
        image_mean=None,
        image_std=None,
        **kwargs,
    ):
        pool_factor = (
            math.isqrt(video_compression_ratio) if video_compression_ratio >= 1 else 0
        )
        if (
            video_compression_ratio < 1
            or pool_factor * pool_factor != video_compression_ratio
        ):
            raise ValueError(
                "`video_compression_ratio` must be a positive perfect square "
                f"(e.g. 1, 4, 16), got {video_compression_ratio}."
            )
        self.patch_size = int(patch_size)
        self.temporal_patch_size = int(temporal_patch_size)
        self.merge_size = int(merge_size)
        self.video_compression_ratio = int(video_compression_ratio)
        self.pool_factor = pool_factor
        self.max_video_frame_tokens = int(max_video_frame_tokens)
        self.num_frames = int(num_frames)
        self.fps = float(fps)
        self.do_resize = bool(do_resize)
        self.do_rescale = bool(do_rescale)
        self.rescale_factor = float(rescale_factor)
        self.do_normalize = bool(do_normalize)
        self.image_mean = (
            list(image_mean) if image_mean is not None else list(IMAGENET_STANDARD_MEAN)
        )
        self.image_std = (
            list(image_std) if image_std is not None else list(IMAGENET_STANDARD_STD)
        )

    def sample_frame_indices(
        self,
        total_frames: int,
        avg_fps: float,
        num_frames: Optional[int] = None,
        fps: Optional[float] = None,
    ) -> tuple[list[int], list[float]]:
        """Uniformly sample an even multiple of ``temporal_patch_size`` frames."""
        sampling_fps = float(fps if fps is not None else self.fps)
        max_frames = int(num_frames if num_frames is not None else self.num_frames)
        pt = self.temporal_patch_size
        src_fps = float(avg_fps) if avg_fps and avg_fps > 0 else 24.0
        n = int(total_frames * sampling_fps / src_fps)
        n = min(max(pt, n), max_frames, total_frames)
        n = max(pt, (n // pt) * pt)
        indices = (
            torch.linspace(0, total_frames - 1, n, dtype=torch.float64).long().tolist()
        )
        timestamps = [float(i) / src_fps for i in indices]
        return indices, timestamps

    def preprocess_video(
        self,
        video,
        num_frames: Optional[int] = None,
        fps: Optional[float] = None,
        max_video_frame_tokens: Optional[int] = None,
        video_compression_ratio: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
        """Decode (if wrapper), resize, normalize, and temporally patchify one video.

        Returns ``(pixel_values_videos, video_grid_thw, group_timestamps)``.
        """
        vcr = (
            self.video_compression_ratio
            if video_compression_ratio is None
            else int(video_compression_ratio)
        )
        pool_factor = math.isqrt(vcr) if vcr >= 1 else 0
        if vcr < 1 or pool_factor * pool_factor != vcr:
            raise ValueError(
                f"`video_compression_ratio` must be a positive perfect square, got {vcr}."
            )
        pt = self.temporal_patch_size
        max_tokens = (
            self.max_video_frame_tokens
            if max_video_frame_tokens is None
            else int(max_video_frame_tokens)
        )
        sampling_fps = float(fps if fps is not None else self.fps)

        # Decode VideoDecoderWrapper or consume pre-decoded frames.
        already_resized = False
        if hasattr(video, "get_frames_at") and hasattr(video, "avg_fps"):
            total_frames = len(video)
            indices, frame_timestamps = self.sample_frame_indices(
                total_frames=total_frames,
                avg_fps=video.avg_fps,
                num_frames=num_frames,
                fps=sampling_fps,
            )
            # Chunk decoding to stay well under VideoDecoderWrapper's per-call
            # MAX_DECODED_BYTES (1280 MiB) cap on long 720p/1080p/4K videos, and
            # resize each chunk immediately so peak RAM stays bounded.
            src_h, src_w = getattr(video, "frame_shape", (0, 0))
            if src_h > 0 and src_w > 0:
                frame_bytes = src_h * src_w * 3
                chunk_frames = max(1, (256 << 20) // frame_bytes)
                if self.do_resize:
                    resized_h, resized_w = get_aspect_ratio_preserving_size(
                        height=src_h,
                        width=src_w,
                        patch_size=self.patch_size * self.merge_size * pool_factor,
                        max_tokens=max_tokens,
                    )
                    already_resized = True
                else:
                    resized_h, resized_w = src_h, src_w
            else:
                chunk_frames = 32
                resized_h = resized_w = 0

            frame_chunks: list[torch.Tensor] = []
            for start_idx in range(0, len(indices), chunk_frames):
                chunk = video.get_frames_at(
                    indices[start_idx : start_idx + chunk_frames]
                )
                if isinstance(chunk, torch.Tensor):
                    t = chunk.to(device="cpu", dtype=torch.float32)
                else:
                    t = torch.from_numpy(np.asarray(chunk)).to(torch.float32)
                # Normalize to [N, 3, H, W]
                if t.ndim == 4 and t.shape[-1] in (1, 3, 4):
                    t = t.permute(0, 3, 1, 2)
                if t.shape[1] == 1:
                    t = t.expand(-1, 3, -1, -1)
                elif t.shape[1] == 4:
                    t = t[:, :3]
                if already_resized and (
                    t.shape[-2] != resized_h or t.shape[-1] != resized_w
                ):
                    t = F.interpolate(
                        t,
                        size=(resized_h, resized_w),
                        mode="bicubic",
                        align_corners=False,
                        antialias=True,
                    ).clamp_(0.0, 255.0)
                frame_chunks.append(t)
            tensor = torch.cat(frame_chunks, dim=0) if frame_chunks else torch.empty(0)
        elif isinstance(video, (np.ndarray, torch.Tensor)):
            if isinstance(video, torch.Tensor):
                t = video.to(device="cpu", dtype=torch.float32)
            else:
                t = torch.from_numpy(np.asarray(video)).to(torch.float32)
            if t.ndim == 4 and t.shape[-1] in (1, 3, 4) and t.shape[1] not in (1, 3, 4):
                t = t.permute(0, 3, 1, 2)
            if t.shape[1] == 1:
                t = t.expand(-1, 3, -1, -1)
            elif t.shape[1] == 4:
                t = t[:, :3]
            tensor = t
            frame_timestamps = [
                float(i) / (sampling_fps if sampling_fps > 0 else 2.0)
                for i in range(tensor.shape[0])
            ]
        else:
            pil_frames = [
                f.convert("RGB")
                if isinstance(f, PILImage.Image)
                else PILImage.fromarray(np.asarray(f, dtype=np.uint8)).convert("RGB")
                for f in video
            ]
            if not pil_frames:
                raise ValueError("Video must contain at least one frame.")
            frames_np = np.stack(
                [np.asarray(f, dtype=np.uint8) for f in pil_frames], axis=0
            )
            tensor = torch.from_numpy(frames_np).permute(0, 3, 1, 2).to(torch.float32)
            frame_timestamps = [
                float(i) / (sampling_fps if sampling_fps > 0 else 2.0)
                for i in range(tensor.shape[0])
            ]

        if tensor.numel() == 0:
            raise ValueError("Video must contain at least one frame.")

        # Pad to a multiple of temporal_patch_size by repeating the final frame.
        rem = tensor.shape[0] % pt
        if rem != 0:
            pad = pt - rem
            tensor = torch.cat([tensor, tensor[-1:].expand(pad, -1, -1, -1)], dim=0)
            frame_timestamps.extend([frame_timestamps[-1]] * pad)

        height, width = int(tensor.shape[-2]), int(tensor.shape[-1])
        if self.do_resize and not already_resized:
            resized_h, resized_w = get_aspect_ratio_preserving_size(
                height=height,
                width=width,
                patch_size=self.patch_size * self.merge_size * pool_factor,
                max_tokens=max_tokens,
            )
            if resized_h != height or resized_w != width:
                tensor = F.interpolate(
                    tensor,
                    size=(resized_h, resized_w),
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                ).clamp_(0.0, 255.0)
        else:
            resized_h, resized_w = height, width

        # Rescale and normalize in a single pass, then round to bf16 parity.
        if self.do_rescale and self.do_normalize:
            inv_scale = (
                255.0
                if math.isclose(self.rescale_factor, 1.0 / 255.0, rel_tol=1e-7)
                else (1.0 / self.rescale_factor)
            )
            mean = torch.tensor(
                [m * inv_scale for m in self.image_mean], dtype=torch.float32
            ).view(1, 3, 1, 1)
            std = torch.tensor(
                [s * inv_scale for s in self.image_std], dtype=torch.float32
            ).view(1, 3, 1, 1)
            tensor = (tensor - mean) / std
        elif self.do_rescale:
            if math.isclose(self.rescale_factor, 1.0 / 255.0, rel_tol=1e-7):
                tensor = tensor / 255.0
            else:
                tensor = tensor * self.rescale_factor
        elif self.do_normalize:
            mean = torch.tensor(self.image_mean, dtype=torch.float32).view(1, 3, 1, 1)
            std = torch.tensor(self.image_std, dtype=torch.float32).view(1, 3, 1, 1)
            tensor = (tensor - mean) / std
        tensor = tensor.to(torch.bfloat16)

        grid_t = tensor.shape[0] // pt
        grid_h = resized_h // self.patch_size
        grid_w = resized_w // self.patch_size
        p = self.patch_size
        patches = tensor.view(grid_t, pt, 3, grid_h, p, grid_w, p)
        patches = patches.permute(0, 3, 5, 1, 2, 4, 6).contiguous()
        pixel_values_videos = patches.reshape(grid_t * grid_h * grid_w, pt * 3 * p * p)
        video_grid_thw = torch.tensor([[grid_t, grid_h, grid_w]], dtype=torch.long)
        group_timestamps = [frame_timestamps[g * pt] for g in range(grid_t)]
        return pixel_values_videos, video_grid_thw, group_timestamps


class MuseGlimmerProcessor(ProcessorMixin):
    """Expands ``<|patch|>`` and ``<|video|>`` placeholders into vision token runs."""

    attributes = ["image_processor", "tokenizer"]

    def __init__(
        self,
        image_processor=None,
        tokenizer=None,
        chat_template=None,
        **kwargs,
    ):
        video_processor = kwargs.pop("video_processor", None)
        self.image_token = "<|patch|>"
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
        self.video_token = "<|video|>"
        self.video_token_id = tokenizer.convert_tokens_to_ids(self.video_token)
        self.vid_start_token_id = tokenizer.convert_tokens_to_ids("<|vid_start|>")
        self.vid_end_token_id = tokenizer.convert_tokens_to_ids("<|vid_end|>")
        self.vid_frame_separator_token_id = tokenizer.convert_tokens_to_ids(
            "<|vid_frame_separator|>"
        )
        self.video_processor = video_processor or MuseGlimmerVideoProcessor()

        super().__init__(
            image_processor=image_processor,
            tokenizer=tokenizer,
            chat_template=chat_template,
        )

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        trust_remote_code = kwargs.pop("trust_remote_code", False)
        revision = kwargs.pop("revision", None)
        use_fast = kwargs.pop("use_fast", True)

        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path,
            trust_remote_code=trust_remote_code,
            revision=revision,
            use_fast=use_fast,
        )
        image_processor = MuseGlimmerImageProcessor(
            **_load_image_processor_kwargs(pretrained_model_name_or_path, revision)
        )
        video_processor = MuseGlimmerVideoProcessor(
            **_load_video_processor_kwargs(pretrained_model_name_or_path, revision)
        )
        return cls(
            image_processor=image_processor,
            tokenizer=tokenizer,
            chat_template=tokenizer.chat_template,
            video_processor=video_processor,
        )

    def replace_image_token(self, image_inputs: dict, image_idx: int, **kwargs) -> str:
        merge_length = self.image_processor.merge_size**2
        num_image_tokens = (
            image_inputs["image_grid_thw"][image_idx].prod() // merge_length
        )
        return self.image_token * num_image_tokens

    def _get_num_multimodal_tokens(self, image_sizes=None, **kwargs):
        """Placeholder counts per image, without running the image processor."""
        vision_data = {}
        if image_sizes is not None:
            merge_size = self.image_processor.merge_size
            num_image_patches = [
                self.image_processor.get_number_of_image_patches(height, width, kwargs)
                for height, width in image_sizes
            ]
            vision_data.update(
                num_image_tokens=[
                    patches // merge_size**2 for patches in num_image_patches
                ],
                num_image_patches=num_image_patches,
            )
        return MultiModalData(**vision_data)


def _load_image_processor_kwargs(model_path: str, revision: Optional[str]) -> dict:
    """Read the image_processor block from processor_config.json."""
    local = os.path.join(model_path, PROCESSOR_CONFIG_NAME)
    config_file = (
        local
        if os.path.isfile(local)
        else cached_file(model_path, PROCESSOR_CONFIG_NAME, revision=revision)
    )
    with open(config_file) as f:
        config = json.load(f)
    image_processor_config = config.get("image_processor", {})
    return {
        key: value
        for key, value in image_processor_config.items()
        if key != "image_processor_type"
    }


def _load_video_processor_kwargs(model_path: str, revision: Optional[str]) -> dict:
    """Read video_processor from processor_config.json with config.json vcr fallback."""
    local = os.path.join(model_path, PROCESSOR_CONFIG_NAME)
    config_file = (
        local
        if os.path.isfile(local)
        else cached_file(model_path, PROCESSOR_CONFIG_NAME, revision=revision)
    )
    with open(config_file) as f:
        config = json.load(f)
    video_processor_config = {
        key: value
        for key, value in config.get("video_processor", {}).items()
        if key != "video_processor_type"
    }
    if "video_compression_ratio" not in video_processor_config:
        try:
            local_cfg = os.path.join(model_path, "config.json")
            cfg_file = (
                local_cfg
                if os.path.isfile(local_cfg)
                else cached_file(model_path, "config.json", revision=revision)
            )
            with open(cfg_file) as f:
                model_cfg = json.load(f)
            vcr = model_cfg.get("vision_config", {}).get("video_compression_ratio")
            if vcr is not None:
                video_processor_config["video_compression_ratio"] = vcr
        except Exception:
            pass
    return video_processor_config
