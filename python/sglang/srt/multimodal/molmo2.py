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
# ==============================================================================
"""HuggingFace-compatible processor and image preprocessing for Molmo2."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional, Union

import einops
import numpy as np
import torch
import torchvision.transforms
from transformers import AutoTokenizer, BatchFeature
from transformers.image_transforms import convert_to_rgb
from transformers.image_utils import (
    IMAGENET_STANDARD_MEAN,
    IMAGENET_STANDARD_STD,
    PILImageResampling,
    make_flat_list_of_images,
    to_numpy_array,
    valid_images,
)

# Special tokens matching allenai/Molmo2-8B processing_molmo2.py
IMAGE_PATCH_TOKEN = "<im_patch>"
IMAGE_LOW_RES_TOKEN = "<im_low>"
IM_START_TOKEN = "<im_start>"
LOW_RES_IMAGE_START_TOKEN = "<low_res_im_start>"
FRAME_START_TOKEN = "<frame_start>"
IM_END_TOKEN = "<im_end>"
FRAME_END_TOKEN = "<frame_end>"
IM_COL_TOKEN = "<im_col>"
IMAGE_PROMPT = "<|image|>"
VIDEO_PROMPT = "<|video|>"

IMAGE_TOKENS = [
    IMAGE_PATCH_TOKEN,
    IM_COL_TOKEN,
    IM_START_TOKEN,
    LOW_RES_IMAGE_START_TOKEN,
    FRAME_START_TOKEN,
    IM_END_TOKEN,
    FRAME_END_TOKEN,
    IMAGE_LOW_RES_TOKEN,
]


# ---------------------------------------------------------------------------
# HF-exact Molmo2 image preprocessing helpers (mirrors image_processing_molmo2.py)
# ---------------------------------------------------------------------------


def normalize_image(
    image: np.ndarray,
    image_mean: list[float],
    image_std: list[float],
) -> np.ndarray:
    image -= np.array(image_mean, dtype=np.float32)[None, None, :]
    image /= np.array(image_std, dtype=np.float32)[None, None, :]
    return image


def resize_image(
    image: np.ndarray,
    desired_output_size: list[int],
    resample: PILImageResampling,
) -> np.ndarray:
    image_t = torch.permute(torch.from_numpy(image), [2, 0, 1])
    dtype = image_t.dtype
    if torch.is_floating_point(image_t):
        in_min = 0.0
        in_max = 1.0
        resized = torchvision.transforms.Resize(
            desired_output_size,
            resample,
            antialias=False,
        )(image_t)
        resized = torch.clip(resized, 0.0, 1.0).to(dtype)
    else:
        assert image_t.dtype == torch.uint8, (
            f"SigLIP expects float images or uint8 images, but got {image_t.dtype}"
        )
        in_min = 0.0
        in_max = 255.0
        resized = torchvision.transforms.Resize(
            desired_output_size,
            resample,
            antialias=False,
        )(image_t)
        resized = torch.clip(resized, 0, 255).to(dtype)

    resized = resized.to(torch.float32)
    resized = (resized - in_min) / (in_max - in_min)
    return torch.permute(resized, [1, 2, 0]).numpy()


def select_tiling(h: int, w: int, patch_size: int, max_num_crops: int) -> np.ndarray:
    tilings = [
        (i, j)
        for i in range(1, max_num_crops + 1)
        for j in range(1, max_num_crops + 1)
        if i * j <= max_num_crops
    ]
    tilings.sort(key=lambda x: (x[0] * x[1], x[0]))
    candidate_tilings = np.array(tilings, dtype=np.int32)
    candidate_resolutions = candidate_tilings * patch_size

    original_size = np.stack([h, w], dtype=np.float32)
    with np.errstate(divide="ignore"):
        required_scale_d = (candidate_resolutions.astype(np.float32) / original_size,)
    required_scale = np.min(required_scale_d, axis=-1, keepdims=True)
    if np.all(required_scale < 1):
        ix = np.argmax(required_scale)
    else:
        required_scale = np.where(required_scale < 1.0, 10e9, required_scale)
        ix = np.argmin(required_scale)
    return candidate_tilings[ix]


def build_resized_image(
    image: np.ndarray,
    base_image_input_size: list[int],
    resample: PILImageResampling,
    image_mean: list[float],
    image_std: list[float],
    image_patch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    resized = resize_image(image, base_image_input_size, resample)
    resized = normalize_image(resized, image_mean, image_std)
    if len(resized.shape) == 3:
        resized = np.expand_dims(resized, 0)
    crop_patch_w = base_image_input_size[1] // image_patch_size
    crop_patch_h = base_image_input_size[0] // image_patch_size
    resize_idx = np.arange(crop_patch_w * crop_patch_h).reshape(
        [crop_patch_h, crop_patch_w]
    )
    return resized, resize_idx


def build_overlapping_crops(
    image: np.ndarray,
    max_crops: int,
    overlap_margins: list[int],
    base_image_input_size: list[int],
    resample: PILImageResampling,
    image_mean: list[float],
    image_std: list[float],
    image_patch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    original_image_h, original_image_w = image.shape[:2]
    crop_size = base_image_input_size[0]
    assert base_image_input_size[0] == base_image_input_size[1]

    left_margin, right_margin = overlap_margins
    total_margin_pixels = image_patch_size * (right_margin + left_margin)
    crop_patches = base_image_input_size[0] // image_patch_size
    crop_window_patches = crop_patches - (right_margin + left_margin)
    crop_window_size = crop_window_patches * image_patch_size
    crop_patch_w = base_image_input_size[1] // image_patch_size
    crop_patch_h = base_image_input_size[0] // image_patch_size

    tiling = select_tiling(
        original_image_h - total_margin_pixels,
        original_image_w - total_margin_pixels,
        crop_window_size,
        max_crops,
    )

    src = resize_image(
        image,
        [
            int(tiling[0] * crop_window_size + total_margin_pixels),
            int(tiling[1] * crop_window_size + total_margin_pixels),
        ],
        resample,
    )
    src = normalize_image(src, image_mean, image_std)

    n_crops = int(tiling[0] * tiling[1])
    crop_arr = np.zeros([n_crops, crop_size, crop_size, 3], dtype=src.dtype)
    patch_idx_arr = np.zeros([n_crops, crop_patch_h, crop_patch_w], dtype=np.int32)
    on_crop = 0
    for i in range(int(tiling[0])):
        y0 = i * crop_window_size
        for j in range(int(tiling[1])):
            x0 = j * crop_window_size
            crop_arr[on_crop] = src[y0 : y0 + crop_size, x0 : x0 + crop_size]
            patch_idx = np.arange(crop_patch_w * crop_patch_h).reshape(
                crop_patch_h, crop_patch_w
            )
            patch_idx += on_crop * crop_patch_h * crop_patch_w

            if i != 0:
                patch_idx[:left_margin, :] = -1
            if j != 0:
                patch_idx[:, :left_margin] = -1
            if i != tiling[0] - 1:
                patch_idx[-right_margin:, :] = -1
            if j != tiling[1] - 1:
                patch_idx[:, -right_margin:] = -1
            patch_idx_arr[on_crop] = patch_idx
            on_crop += 1

    patch_idx_arr = np.reshape(
        patch_idx_arr, [int(tiling[0]), int(tiling[1]), crop_patch_h, crop_patch_w]
    )
    patch_idx_arr = np.transpose(patch_idx_arr, [0, 2, 1, 3])
    patch_idx_arr = np.reshape(patch_idx_arr, [-1])
    patch_idx_arr = patch_idx_arr[patch_idx_arr >= 0].reshape(
        src.shape[0] // image_patch_size,
        src.shape[1] // image_patch_size,
    )
    return crop_arr, patch_idx_arr


def batch_pixels_to_patches(array: np.ndarray, patch_size: int) -> np.ndarray:
    if len(array.shape) == 3:
        n_crops, h, w = array.shape
        h_patches = h // patch_size
        w_patches = w // patch_size
        array = np.reshape(
            array, [n_crops, h_patches, patch_size, w_patches, patch_size]
        )
        array = np.transpose(array, [0, 1, 3, 2, 4])
        return np.reshape(
            array, [n_crops, h_patches * w_patches, patch_size * patch_size]
        )
    n_crops, h, w, c = array.shape
    h_patches = h // patch_size
    w_patches = w // patch_size
    array = np.reshape(
        array, [n_crops, h_patches, patch_size, w_patches, patch_size, c]
    )
    array = np.transpose(array, [0, 1, 3, 2, 4, 5])
    return np.reshape(
        array, [n_crops, h_patches * w_patches, patch_size * patch_size * c]
    )


def arange_for_pooling(idx_arr: np.ndarray, pool_h: int, pool_w: int) -> np.ndarray:
    h_pad = pool_h * ((idx_arr.shape[0] + pool_h - 1) // pool_h) - idx_arr.shape[0]
    w_pad = pool_w * ((idx_arr.shape[1] + pool_w - 1) // pool_w) - idx_arr.shape[1]
    idx_arr = np.pad(
        idx_arr,
        [[h_pad // 2, (h_pad + 1) // 2], [w_pad // 2, (w_pad + 1) // 2]],
        mode="constant",
        constant_values=-1,
    )
    return einops.rearrange(
        idx_arr, "(h dh) (w dw) -> h w (dh dw)", dh=pool_h, dw=pool_w
    )


def image_to_patches_and_grids(
    image: np.ndarray,
    max_crops: int,
    overlap_margins: list[int],
    base_image_input_size: list[int],
    resample: PILImageResampling,
    image_mean: list[float],
    image_std: list[float],
    image_patch_size: int,
    image_pooling_w: int,
    image_pooling_h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(base_image_input_size, int):
        base_image_input_size = [base_image_input_size, base_image_input_size]

    crop_patch_w = base_image_input_size[1] // image_patch_size
    crop_patch_h = base_image_input_size[0] // image_patch_size

    crop_arr, patch_idx_arr = build_overlapping_crops(
        image,
        max_crops,
        overlap_margins,
        base_image_input_size,
        resample,
        image_mean,
        image_std,
        image_patch_size,
    )
    pooling_idx = arange_for_pooling(patch_idx_arr, image_pooling_h, image_pooling_w)
    h, w = pooling_idx.shape[:2]
    pooling_idx = pooling_idx.reshape([-1, image_pooling_h * image_pooling_w])

    resized, resize_idx = build_resized_image(
        image,
        base_image_input_size,
        resample,
        image_mean,
        image_std,
        image_patch_size,
    )
    crop_arr = np.concatenate([resized, crop_arr], 0)

    resize_idx = arange_for_pooling(resize_idx, image_pooling_h, image_pooling_w)
    resized_h, resized_w = resize_idx.shape[:2]
    resize_idx = resize_idx.reshape([-1, image_pooling_h * image_pooling_w])

    pooling_idx = np.where(
        pooling_idx >= 0,
        pooling_idx + crop_patch_h * crop_patch_w,
        -1,
    )
    pooling_idx = np.concatenate([resize_idx, pooling_idx])
    image_grid = np.array([[resized_h, resized_w, h, w]], dtype=np.int64)

    return (
        image_grid,
        batch_pixels_to_patches(crop_arr, image_patch_size),
        pooling_idx,
    )


class Molmo2NativeImageProcessor:
    """Self-contained HF-exact image processor for Molmo2."""

    def __init__(
        self,
        size: Optional[dict[str, int]] = None,
        resample: Union[int, PILImageResampling] = PILImageResampling.BILINEAR,
        image_mean: Optional[list[float]] = None,
        image_std: Optional[list[float]] = None,
        do_convert_rgb: bool = True,
        max_crops: int = 8,
        overlap_margins: Optional[list[int]] = None,
        patch_size: int = 14,
        pooling_size: Optional[list[int]] = None,
    ) -> None:
        self.size = dict(size) if size is not None else {"height": 378, "width": 378}
        if isinstance(resample, int):
            resample = PILImageResampling(resample)
        self.resample = resample
        self.image_mean = (
            list(image_mean) if image_mean is not None else list(IMAGENET_STANDARD_MEAN)
        )
        self.image_std = (
            list(image_std) if image_std is not None else list(IMAGENET_STANDARD_STD)
        )
        self.do_convert_rgb = do_convert_rgb
        self.max_crops = int(max_crops)
        self.overlap_margins = (
            list(overlap_margins) if overlap_margins is not None else [4, 4]
        )
        self.patch_size = int(patch_size)
        self.pooling_size = list(pooling_size) if pooling_size is not None else [2, 2]

    def process_single_image(
        self, image: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Process one PIL/ndarray image -> (image_grid[4], pixel_values[C,N,D], pooling_idx[P,4])."""
        if self.do_convert_rgb:
            image = convert_to_rgb(image)
        arr = to_numpy_array(image)
        base_size = [self.size["height"], self.size["width"]]
        pool_h, pool_w = self.pooling_size
        image_grid, crops, pooled_idx = image_to_patches_and_grids(
            arr,
            self.max_crops,
            self.overlap_margins,
            base_size,
            self.resample,
            self.image_mean,
            self.image_std,
            self.patch_size,
            pool_w,
            pool_h,
        )
        return image_grid[0], crops, pooled_idx

    def __call__(
        self, images: Any, return_tensors: Optional[str] = None
    ) -> BatchFeature:
        images = make_flat_list_of_images(images)
        if not valid_images(images):
            raise ValueError("Invalid image input for Molmo2NativeImageProcessor")
        batch_grids, batch_crops, batch_pooling, batch_num_crops = [], [], [], []
        for img in images:
            grid, crops, pooled_idx = self.process_single_image(img)
            batch_grids.append(grid[None, :])
            batch_crops.append(crops)
            batch_pooling.append(pooled_idx)
            batch_num_crops.append(crops.shape[0])
        data = {
            "pixel_values": np.concatenate(batch_crops, axis=0),
            "image_token_pooling": np.concatenate(batch_pooling, axis=0),
            "image_grids": np.concatenate(batch_grids, axis=0),
            "image_num_crops": np.array(batch_num_crops, dtype=np.int64),
        }
        return BatchFeature(data, tensor_type=return_tensors)


class Molmo2HFProcessor:
    """HF-compatible Molmo2 processor that avoids transformers v5 ProcessorMixin kwargs errors."""

    def __init__(
        self,
        tokenizer: Any,
        image_processor: Molmo2NativeImageProcessor,
        image_use_col_tokens: bool = True,
        use_single_crop_col_tokens: Optional[bool] = None,
        use_single_crop_start_token: bool = True,
        video_use_col_tokens: bool = False,
        use_frame_special_tokens: bool = True,
        chat_template: Optional[str] = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.image_use_col_tokens = image_use_col_tokens
        self.use_single_crop_col_tokens = use_single_crop_col_tokens
        self.use_single_crop_start_token = use_single_crop_start_token
        self.video_use_col_tokens = video_use_col_tokens
        self.use_frame_special_tokens = use_frame_special_tokens
        self.chat_template = chat_template or getattr(tokenizer, "chat_template", None)
        if (
            self.chat_template is not None
            and getattr(tokenizer, "chat_template", None) is None
        ):
            tokenizer.chat_template = self.chat_template

        self.image_placeholder_token = IMAGE_PROMPT
        self.video_placeholder_token = VIDEO_PROMPT
        self.image_token_ids = [
            tokenizer.convert_tokens_to_ids(tok) for tok in IMAGE_TOKENS
        ]

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, os.PathLike],
        *args,
        trust_remote_code: bool = False,
        revision: Optional[str] = None,
        **kwargs,
    ) -> Molmo2HFProcessor:
        tok_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k in ("local_files_only", "cache_dir", "token", "use_fast")
        }
        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path,
            trust_remote_code=trust_remote_code,
            revision=revision,
            **tok_kwargs,
        )

        # Load preprocessor_config.json and processor_config.json if local or cached
        model_dir = Path(str(pretrained_model_name_or_path))
        preproc_cfg: dict[str, Any] = {}
        proc_cfg: dict[str, Any] = {}
        chat_template: Optional[str] = None

        if model_dir.is_dir():
            preproc_path = model_dir / "preprocessor_config.json"
            if preproc_path.is_file():
                preproc_cfg = json.loads(preproc_path.read_text(encoding="utf-8"))
            proc_path = model_dir / "processor_config.json"
            if proc_path.is_file():
                proc_cfg = json.loads(proc_path.read_text(encoding="utf-8"))
            ct_path = model_dir / "chat_template.jinja"
            if ct_path.is_file():
                chat_template = ct_path.read_text(encoding="utf-8")
        else:
            from huggingface_hub import hf_hub_download

            for fname, target in (
                ("preprocessor_config.json", "preproc"),
                ("processor_config.json", "proc"),
                ("chat_template.jinja", "ct"),
            ):
                try:
                    fp = hf_hub_download(
                        repo_id=str(pretrained_model_name_or_path),
                        filename=fname,
                        revision=revision,
                    )
                    text = Path(fp).read_text(encoding="utf-8")
                    if target == "preproc":
                        preproc_cfg = json.loads(text)
                    elif target == "proc":
                        proc_cfg = json.loads(text)
                    else:
                        chat_template = text
                except Exception:
                    pass

        image_processor = Molmo2NativeImageProcessor(
            size=preproc_cfg.get("size"),
            resample=preproc_cfg.get("resample", PILImageResampling.BILINEAR),
            image_mean=preproc_cfg.get("image_mean"),
            image_std=preproc_cfg.get("image_std"),
            do_convert_rgb=preproc_cfg.get("do_convert_rgb", True),
            max_crops=preproc_cfg.get("max_crops", 8),
            overlap_margins=preproc_cfg.get("overlap_margins", [4, 4]),
            patch_size=preproc_cfg.get("patch_size", 14),
            pooling_size=preproc_cfg.get("pooling_size", [2, 2]),
        )

        return cls(
            tokenizer=tokenizer,
            image_processor=image_processor,
            image_use_col_tokens=proc_cfg.get("image_use_col_tokens", True),
            use_single_crop_col_tokens=proc_cfg.get("use_single_crop_col_tokens", None),
            use_single_crop_start_token=proc_cfg.get(
                "use_single_crop_start_token", True
            ),
            video_use_col_tokens=proc_cfg.get("video_use_col_tokens", False),
            use_frame_special_tokens=proc_cfg.get("use_frame_special_tokens", True),
            chat_template=chat_template,
        )

    def get_image_tokens(self, image_grid: np.ndarray) -> np.ndarray:
        resized_h, resized_w, height, width = [int(x) for x in image_grid]
        per_row = np.full(width, IMAGE_PATCH_TOKEN)
        if self.image_use_col_tokens:
            per_row = np.concatenate([per_row, [IM_COL_TOKEN]], 0)
        joint = [
            [IM_START_TOKEN],
            np.tile(per_row, [height]),
            [IM_END_TOKEN],
        ]
        per_row_low = np.full(resized_w, IMAGE_PATCH_TOKEN)
        use_single_crop_col_tokens = (
            self.image_use_col_tokens
            if self.use_single_crop_col_tokens is None
            else self.use_single_crop_col_tokens
        )
        image_start_token = (
            LOW_RES_IMAGE_START_TOKEN
            if self.use_single_crop_start_token
            else IM_START_TOKEN
        )
        if use_single_crop_col_tokens:
            per_row_low = np.concatenate([per_row_low, [IM_COL_TOKEN]], 0)
        joint = [
            [image_start_token],
            np.tile(per_row_low, [resized_h]),
            [IM_END_TOKEN],
        ] + joint
        return np.concatenate(joint)

    def get_image_token_ids(self, image_grid: np.ndarray) -> list[int]:
        tokens = self.get_image_tokens(image_grid).tolist()
        return self.tokenizer.convert_tokens_to_ids(tokens)

    def get_bos_token_id(self) -> int:
        bos = self.tokenizer.bos_token_id
        if bos is None:
            bos = self.tokenizer.eos_token_id
        return int(bos)
