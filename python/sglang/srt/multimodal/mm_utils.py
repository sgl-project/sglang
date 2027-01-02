# Copyright 2023-2024 SGLang Team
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

# Source: https://github.com/LLaVA-VL/LLaVA-NeXT/blob/main/llava/mm_utils.py
"""
Utilities for multi-modal models.

This python file mainly contains utilities that were used in the
image processing logic of llava-next including operations such as
anyres and anyres_max

Currently supports the anyres and anyres_max operation for CLIP and
SigLip. For more information, you may refer to the paper or the blog

LLaVA-NeXT : https://llava-vl.github.io/blog/2024-01-30-llava-next/
LLaVA-Onevision : https://arxiv.org/pdf/2408.03326

"""

import ast
import itertools
import logging
import math
import re
from typing import Callable, Literal, Optional, Sequence

import numpy as np
import torch
from PIL import Image

from sglang.srt.distributed.communication_op import tensor_model_parallel_all_gather
from sglang.srt.multimodal.image_dp_consensus import image_dp_local_stage
from sglang.srt.multimodal.transport.cuda_ipc import (
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
    DP_ENCODER_RANK_KEY,
    CudaIpcTensorTransportProxy,
)
from sglang.srt.multimodal.transport.host_copy import (
    MIN_STAGED_H2D_BYTES,
    copy_to_device,
)
from sglang.srt.runtime_context import get_mm, get_parallel
from sglang.srt.utils import flatten_nested_list

logger = logging.getLogger(__name__)


def ensure_numpy(x):
    """Convert torch.Tensor to numpy array if needed (v5 compat)."""
    return x.numpy() if isinstance(x, torch.Tensor) else x


def has_valid_data(data) -> bool:
    if data is None:
        return False
    if isinstance(data, list):
        return any(has_valid_data(item) for item in flatten_nested_list(data))
    return True


def batch_single_media_input(value):
    """Keep one request's flat media list together when promoting it to a batch."""
    if isinstance(value, list) and (not value or not isinstance(value[0], list)):
        return [value]
    return value


def materialize_multimodal_features(
    features: Sequence[torch.Tensor],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Concatenate variable-length feature tensors into one destination buffer.

    A multimodal item can arrive as a CPU tensor, a CUDA-IPC reconstruction,
    or an already resident tensor with a different dtype.  Calling ``to`` on
    every item and then ``torch.cat`` creates one temporary tensor per item
    before allocating the final packed input.  Allocate the final buffer once
    and copy each item directly into its slice instead; ``copy_`` performs the
    required device and dtype conversion in the destination copy.

    All tensors must agree on dimensions after the leading token dimension.
    The leading dimension may differ because images commonly have different
    numbers of vision patches.
    """

    if not features:
        raise ValueError("features must contain at least one tensor")

    first = features[0]
    if not isinstance(first, torch.Tensor):
        raise TypeError(f"expected torch.Tensor, got {type(first)}")
    if first.ndim == 0:
        raise ValueError("multimodal feature tensors must have a leading dimension")
    trailing_shape = first.shape[1:]
    total_tokens = 0
    for feature in features:
        if not isinstance(feature, torch.Tensor):
            raise TypeError(f"expected torch.Tensor, got {type(feature)}")
        if feature.ndim == 0 or feature.shape[1:] != trailing_shape:
            raise ValueError(
                "multimodal feature tensors must have matching trailing shapes: "
                f"expected {trailing_shape}, got {feature.shape}"
            )
        total_tokens += feature.shape[0]

    output = torch.empty(
        (total_tokens, *trailing_shape),
        device=device,
        dtype=dtype,
    )
    offset = 0
    for feature in features:
        length = feature.shape[0]
        if feature.nbytes < MIN_STAGED_H2D_BYTES:
            output[offset : offset + length].copy_(feature, non_blocking=True)
        else:
            copy_to_device(dst=output[offset : offset + length], src=feature)
        offset += length
    return output


def select_best_resolution(original_size, possible_resolutions):
    """
    Selects the best resolution from a list of possible resolutions based on the original size.

    Args:
        original_size (tuple): The original size of the image in the format (width, height).
        possible_resolutions (list): A list of possible resolutions in the format [(width1, height1), (width2, height2), ...].

    Returns:
        tuple: The best fit resolution in the format (width, height).
    """
    original_width, original_height = original_size
    best_fit = None
    max_effective_resolution = 0
    min_wasted_resolution = float("inf")

    for width, height in possible_resolutions:
        # Calculate the downscaled size to keep the aspect ratio
        scale = min(width / original_width, height / original_height)
        downscaled_width, downscaled_height = (
            int(original_width * scale),
            int(original_height * scale),
        )

        # Calculate effective and wasted resolutions
        effective_resolution = min(
            downscaled_width * downscaled_height, original_width * original_height
        )
        wasted_resolution = (width * height) - effective_resolution

        if effective_resolution > max_effective_resolution or (
            effective_resolution == max_effective_resolution
            and wasted_resolution < min_wasted_resolution
        ):
            max_effective_resolution = effective_resolution
            min_wasted_resolution = wasted_resolution
            best_fit = (width, height)

    return best_fit


def resize_and_pad_image(image, target_resolution):
    """
    Resize and pad an image to a target resolution while maintaining aspect ratio.

    Args:
        image (PIL.Image.Image): The input image.
        target_resolution (tuple): The target resolution (width, height) of the image.

    Returns:
        PIL.Image.Image: The resized and padded image.
    """
    original_width, original_height = image.size
    target_width, target_height = target_resolution

    scale_w = target_width / original_width
    scale_h = target_height / original_height

    if scale_w < scale_h:
        new_width = target_width
        new_height = min(math.ceil(original_height * scale_w), target_height)
    else:
        new_height = target_height
        new_width = min(math.ceil(original_width * scale_h), target_width)

    # Resize the image
    resized_image = image.resize((new_width, new_height))

    new_image = Image.new("RGB", (target_width, target_height), (0, 0, 0))
    paste_x = (target_width - new_width) // 2
    paste_y = (target_height - new_height) // 2
    new_image.paste(resized_image, (paste_x, paste_y))

    return new_image


def divide_to_patches(image, patch_size):
    """
    Divides an image into patches of a specified size.

    Args:
        image (PIL.Image.Image): The input image.
        patch_size (int): The size of each patch.

    Returns:
        list: A list of PIL.Image.Image objects representing the patches.
    """
    patches = []
    width, height = image.size
    for i in range(0, height, patch_size):
        for j in range(0, width, patch_size):
            box = (j, i, j + patch_size, i + patch_size)
            patch = image.crop(box)
            patches.append(patch)

    return patches


def get_anyres_image_grid_shape(image_size, grid_pinpoints, patch_size):
    """
    Calculate the shape of the image patch grid after the preprocessing for images of any resolution.

    Args:
        image_size (tuple): The size of the input image in the format (width, height).
        grid_pinpoints (str): A string representation of a list of possible resolutions.
        patch_size (int): The size of each image patch.

    Returns:
        tuple: The shape of the image patch grid in the format (width, height).
    """
    if isinstance(grid_pinpoints, str) and "x" in grid_pinpoints:
        assert patch_size in [
            224,
            336,
            384,
            448,
            512,
        ], "patch_size should be in [224, 336, 384, 448, 512]"
        # Use regex to extract the range from the input string
        matches = re.findall(r"\((\d+)x(\d+)\)", grid_pinpoints)
        range_start = tuple(map(int, matches[0]))
        range_end = tuple(map(int, matches[-1]))
        # Generate a matrix of tuples from (range_start[0], range_start[1]) to (range_end[0], range_end[1])
        grid_pinpoints = [
            (i, j)
            for i in range(range_start[0], range_end[0] + 1)
            for j in range(range_start[1], range_end[1] + 1)
        ]
        # Multiply all elements by patch_size
        grid_pinpoints = [[dim * patch_size for dim in pair] for pair in grid_pinpoints]
    if type(grid_pinpoints) is list:
        possible_resolutions = grid_pinpoints
    else:
        possible_resolutions = ast.literal_eval(grid_pinpoints)
    width, height = select_best_resolution(image_size, possible_resolutions)
    return width // patch_size, height // patch_size


def process_anyres_image(image, processor, grid_pinpoints):
    """
    Process an image with variable resolutions.

    Args:
        image (PIL.Image.Image): The input image to be processed.
        processor: The image processor object.
        grid_pinpoints (str): A string representation of a list of possible resolutions.

    Returns:
        np.array: An np array containing the processed image patches.
    """
    if isinstance(grid_pinpoints, str) and "x" in grid_pinpoints:
        try:
            patch_size = processor.size[0]
        except Exception:
            patch_size = processor.size["shortest_edge"]
        assert patch_size in [
            224,
            336,
            384,
            448,
            512,
        ], "patch_size should be in [224, 336, 384, 448, 512]"
        # Use regex to extract the range from the input string
        matches = re.findall(r"\((\d+)x(\d+)\)", grid_pinpoints)
        range_start = tuple(map(int, matches[0]))
        range_end = tuple(map(int, matches[-1]))
        # Generate a matrix of tuples from (range_start[0], range_start[1]) to (range_end[0], range_end[1])
        grid_pinpoints = [
            (i, j)
            for i in range(range_start[0], range_end[0] + 1)
            for j in range(range_start[1], range_end[1] + 1)
        ]
        # Multiply all elements by patch_size
        grid_pinpoints = [[dim * patch_size for dim in pair] for pair in grid_pinpoints]

    if type(grid_pinpoints) is list:
        possible_resolutions = grid_pinpoints
    else:
        possible_resolutions = ast.literal_eval(grid_pinpoints)
    best_resolution = select_best_resolution(image.size, possible_resolutions)
    image_padded = resize_and_pad_image(image, best_resolution)

    # For Siglip processor, only have size but no crop size.
    # In transformers v5, crop_size may exist but be None.
    crop_size = (
        processor.crop_size["height"]
        if getattr(processor, "crop_size", None) is not None
        else processor.size["height"]
    )
    shortest_edge = (
        processor.size["shortest_edge"]
        if "shortest_edge" in processor.size
        else processor.size["height"]
    )
    patches = divide_to_patches(image_padded, crop_size)

    image_original_resize = image.resize((shortest_edge, shortest_edge))

    image_patches = [image_original_resize] + patches
    image_patches = [
        processor.preprocess(image_patch.convert("RGB"))["pixel_values"][0]
        for image_patch in image_patches
    ]
    # In transformers v5, image processors may return torch.Tensor instead of numpy arrays
    image_patches = [ensure_numpy(p) for p in image_patches]
    return np.stack(image_patches, axis=0)


def expand2square(pil_img, background_color):
    width, height = pil_img.size
    if width == height:
        return pil_img
    if pil_img.mode == "L":
        pil_img = pil_img.convert("RGB")
    if width > height:
        result = Image.new(pil_img.mode, (width, width), background_color)
        result.paste(pil_img, (0, (width - height) // 2))
        return result
    else:
        result = Image.new(pil_img.mode, (height, height), background_color)
        result.paste(pil_img, ((height - width) // 2, 0))
        return result


def unpad_image(tensor, original_size):
    """
    Unpads a PyTorch tensor of a padded and resized image.

    Args:
    tensor (torch.Tensor): The image tensor, assumed to be in CxHxW format.
    original_size (tuple): The original size of the image (height, width).

    Returns:
    torch.Tensor: The unpadded image tensor.
    """
    original_width, original_height = original_size
    current_height, current_width = tensor.shape[1:]

    original_aspect_ratio = original_width / original_height
    current_aspect_ratio = current_width / current_height

    if original_aspect_ratio > current_aspect_ratio:
        scale_factor = current_width / original_width
        new_height = int(original_height * scale_factor)
        padding = (current_height - new_height) // 2
        unpadded_tensor = tensor[:, padding : current_height - padding, :]
    else:
        scale_factor = current_height / original_height
        new_width = int(original_width * scale_factor)
        padding = (current_width - new_width) // 2
        unpadded_tensor = tensor[:, :, padding : current_width - padding]

    return unpadded_tensor


def unpad_image_shape(current_height, current_width, original_size):
    """
    Unpads a PyTorch tensor of a padded and resized image
    and returns the new shape.
    """
    original_width, original_height = original_size

    original_aspect_ratio = original_width / original_height
    current_aspect_ratio = current_width / current_height

    if original_aspect_ratio > current_aspect_ratio:
        scale_factor = current_width / original_width
        new_height = int(original_height * scale_factor)
        padding = (current_height - new_height) // 2
        new_shape = (current_height - 2 * padding, current_width)
    else:
        scale_factor = current_height / original_height
        new_width = int(original_width * scale_factor)
        padding = (current_width - new_width) // 2
        new_shape = (current_height, current_width - 2 * padding)

    return new_shape


def process_images(images, image_processor, model_cfg):
    image_aspect_ratio = getattr(model_cfg, "image_aspect_ratio", None)
    new_images = []
    if image_aspect_ratio == "pad":
        for image in images:
            image = expand2square(
                image, tuple(int(x * 255) for x in image_processor.image_mean)
            )
            image = image_processor.preprocess(image)["pixel_values"][0]
            new_images.append(image)
    elif "anyres" in image_aspect_ratio:
        for image in images:
            image = process_anyres_image(
                image, image_processor, model_cfg.image_grid_pinpoints
            )
            new_images.append(image)
    else:
        return image_processor(images)["pixel_values"]
    if all(x.shape == new_images[0].shape for x in new_images):
        new_images = np.stack(new_images, axis=0)
    return new_images


# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/vision.py
def get_dp_encoder_lb_assignment(
    sizes: list[int],
    num_gpus: int = 2,
    pinned_ranks: Optional[Sequence[Optional[int]]] = None,
) -> tuple[list[int], list[int], list[int]]:
    """
    Generate load balancing assignment and metadata
    for distributing data across GPUs.
    The load is determined by the total image sizes,
    not the number of images.

    Args:
        sizes: The size of each image
        num_gpus: Number of GPUs to balance across
        pinned_ranks: Per image, the GPU that must encode it, or None to balance it

    Returns:
        shuffle_indices:
            Indices to reorder data for balanced loading
        gpu_sample_counts:
            Number of samples assigned to each GPU
        grouped_sizes_per_gpu:
            Total size assigned to each GPU

    Example:
        ```
        sizes = [1000, 100, 200, 50]
        num_gpus = 2
        ```

    """

    n_samples = len(sizes)

    # Handle edge cases
    if n_samples == 0:
        return [], [0] * num_gpus, [0] * num_gpus

    # Use greedy algorithm - balance by total size, not sample count
    gpu_assignments = [list[int]() for _ in range(num_gpus)]
    gpu_loads = [0] * num_gpus  # This tracks total SIZE, not sample count

    unpinned_indices = []
    for idx in range(n_samples):
        rank = None if pinned_ranks is None else pinned_ranks[idx]
        if rank is None:
            unpinned_indices.append(idx)
        else:
            gpu_assignments[rank].append(idx)
            gpu_loads[rank] += sizes[idx]

    # Sort indices by size (largest first for better load balancing)
    # sizes = [1000, 100, 200, 50]
    # large_to_small_indices = [0, 2, 1, 3]
    large_to_small_indices = sorted(
        unpinned_indices, key=lambda i: sizes[i], reverse=True
    )

    for idx in large_to_small_indices:
        # Find GPU with minimum current load (by total size)
        min_gpu = min(range(num_gpus), key=lambda i: gpu_loads[i])
        gpu_assignments[min_gpu].append(idx)
        gpu_loads[min_gpu] += sizes[idx]

    # Create shuffle indices and counts
    shuffle_indices = list[int]()
    gpu_sample_counts = list[int]()
    for gpu_id in range(num_gpus):
        # GPU_0 = [1000] = [0]
        # GPU_1 = [200, 100, 50] = [2, 1, 3]
        # shuffle_indices = [0, 2, 1, 3]
        shuffle_indices.extend(gpu_assignments[gpu_id])
        # GPU_0 = [1]
        # GPU_1 = [3]
        # gpu_sample_counts = [1, 3]
        gpu_sample_counts.append(len(gpu_assignments[gpu_id]))

    return (shuffle_indices, gpu_sample_counts, gpu_loads)


def _pad_mrope_vision_embeddings_for_tp_gather(
    image_embeds_local: torch.Tensor, max_len_per_rank: int
) -> torch.Tensor:
    """Pad the DP encoder output for a fixed-shape TP all-gather.

    Allocating the padding fragment and then concatenating it creates two
    temporary buffers on every underfilled rank. Allocate the final
    fixed-shape input directly and copy just the valid embeddings instead.
    """

    current_len = image_embeds_local.shape[0]
    if current_len >= max_len_per_rank:
        return image_embeds_local

    padded = torch.empty(
        (max_len_per_rank, *image_embeds_local.shape[1:]),
        dtype=image_embeds_local.dtype,
        device=image_embeds_local.device,
    )
    if current_len > 0:
        padded[:current_len].copy_(image_embeds_local)
    return padded


# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/vision.py
def run_dp_sharded_vision_model(
    image_input: torch.Tensor, vision_model: torch.nn.Module
) -> torch.Tensor:
    """Run a vision model with data parallelism (DP) sharding. The function
    will shard the input image tensor on the first dimension and run the vision
    model

    Args:
        image_input (torch.Tensor): Image input tensor.
        vision_model (torch.nn.Module): Vision model.
    Returns:
        torch.Tensor: Output image embeddings
    """

    num_chunks = image_input.shape[0]
    mp_world_size = get_parallel().tp_size
    num_chunks_per_rank = (num_chunks + mp_world_size - 1) // mp_world_size
    num_padded_chunks = num_chunks_per_rank * mp_world_size - num_chunks
    pad = (0,) * (2 * (image_input.dim() - 1)) + (0, num_padded_chunks)
    image_input_padded = torch.nn.functional.pad(image_input, pad)
    rank = get_parallel().tp_rank
    image_input_per_rank = image_input_padded[
        rank * num_chunks_per_rank : (rank + 1) * num_chunks_per_rank, ...
    ]

    vision_embeddings = vision_model(image_input_per_rank)
    # Ensure tensor is contiguous before all_gather
    vision_embeddings = vision_embeddings.last_hidden_state.contiguous()
    vision_embeddings = tensor_model_parallel_all_gather(vision_embeddings, dim=0)
    vision_embeddings = vision_embeddings[:num_chunks, ...]
    return vision_embeddings


def concat_or_single(tensors: Sequence[torch.Tensor], dim: int = 0) -> torch.Tensor:
    """Concatenate multiple tensors without copying a singleton input."""

    return tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=dim)


# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/vision.py
def run_dp_sharded_mrope_vision_model(
    vision_model: torch.nn.Module,
    pixel_values: Optional[torch.Tensor],
    grid_thw_list: list,
    *,
    rope_type: Literal["rope_3d", "rope_2d", "rope_2d_packed"],
    pool_temporal_dimension: bool = False,
    load_local_pixel_values: Optional[Callable[[list[int]], torch.Tensor]] = None,
    pixel_values_device: Optional[torch.device] = None,
    pixel_values_dtype: Optional[torch.dtype] = None,
    pass_grid_thw_list: bool = False,
    parallel_group=None,
    lb_assignment: Optional[tuple[list[int], list[int], list[int]]] = None,
):
    """Run a vision model with data parallelism (DP) sharding.
    The function will shard the input image tensor on the
    first dimension and run the vision model.
    This function is used to run the vision model with mrope.

    Args:
        vision_model (torch.nn.Module): Vision model.
        pixel_values (torch.Tensor): Image/Video input tensor.
        grid_thw_list: List of grid dimensions for each image
        rope_type: Type of rope used in the vision model.
                   Different rope types have different dimension to do ViT.
                   "rope_3d" for 3D rope (e.g., Qwen2.5-VL)
                   "rope_2d" for packed 2D rope outputs (e.g., Kimi-VL)
                   "rope_2d_packed" for packed 2D rope outputs that accept
                   ``grid_thws`` positionally (e.g., Kimi-K2.5/K2.7)
        pool_temporal_dimension: Whether the vision model pools away the temporal
                   grid dimension. Its output length is then h * w divided by
                   the spatial merge area instead of t * h * w divided by it.
        pass_grid_thw_list: Forward the existing host grid list to the vision
            model so graph-aware towers do not materialize it from a CUDA tensor.
        parallel_group: Image-DP group; defaults to the attention-TP group.
        lb_assignment: A ``get_dp_encoder_lb_assignment`` result to run instead
            of balancing the images here.
    Returns:
        torch.Tensor: Output image embeddings

    Example:
        ```
        vision_model.out_hidden_size = 64
        vision_model.spatial_merge_size = 2
        pixel_values.shape = (1350, channel), or a local loader supplies
        per-image features after the data-parallel assignment is known.
        grid_thw_list = [[1, 10, 100], [1, 10, 10], [1, 10, 20], [1, 50]]
        tp_size = 2
        ```

    """
    if pixel_values is None and load_local_pixel_values is None:
        raise ValueError("pixel_values or load_local_pixel_values must be provided")

    input_device = (
        pixel_values.device if pixel_values is not None else pixel_values_device
    )
    input_dtype = pixel_values.dtype if pixel_values is not None else pixel_values_dtype
    if input_device is None or input_dtype is None:
        raise ValueError(
            "pixel_values_device and pixel_values_dtype are required with a local loader"
        )

    tp_size = (
        get_parallel().attn_tp_size
        if parallel_group is None
        else parallel_group.world_size
    )
    if tp_size == 1:
        if pixel_values is None:
            pixel_values = load_local_pixel_values(list(range(len(grid_thw_list))))
        grid_thw = torch.tensor(
            grid_thw_list,
            # MoonViT's 2D RoPE implementation combines the grid metadata
            # with CUDA activations. Keep the metadata colocated in that
            # path; other encoders retain their existing CPU contract.
            device=pixel_values.device if rope_type == "rope_2d" else None,
        )
        if rope_type == "rope_2d":
            kwargs = {
                "grid_hw": grid_thw,
                "max_seqlen": max(math.prod(grid) for grid in grid_thw_list),
            }
            if pass_grid_thw_list:
                kwargs["grid_thw_list"] = grid_thw_list
            image_embeds = vision_model(pixel_values, **kwargs)
            # MoonViT returns one tensor per image. The multi-GPU path below
            # already concatenates these tensors before returning, so keep the
            # TP=1 DP-encoder path on the same projector-facing contract.
            if isinstance(image_embeds, list):
                return concat_or_single(image_embeds, dim=0)
            return image_embeds
        if rope_type == "rope_2d_packed":
            image_embeds = vision_model(pixel_values, grid_thw)
            if isinstance(image_embeds, list):
                return concat_or_single(image_embeds, dim=0)
            return image_embeds
        return vision_model(pixel_values, grid_thw=grid_thw)

    preallocate_gather = parallel_group is not None
    gathered_embeds = None
    with image_dp_local_stage(
        parallel_group,
        lambda: (grid_thw_list, tuple(payload.shape), str(payload.dtype)),
    ):
        if parallel_group is None:
            parallel_group = get_parallel().attn_tp_group
            tp_rank_local = get_parallel().attn_tp_rank
        else:
            tp_rank_local = parallel_group.rank_in_group

        # Get load balancing assignment with all metadata
        # image_to_tp_rank = [0, 2, 1, 3]
        # gpu_sample_counts = [1, 3]
        # grouped_pixel_values_len = [1000, 350]
        patches_per_image = None
        if lb_assignment is None:
            patches_per_image = [math.prod(grid) for grid in grid_thw_list]
            lb_assignment = get_dp_encoder_lb_assignment(patches_per_image, tp_size)
        image_to_tp_rank, gpu_sample_counts, _ = lb_assignment

        # cu_gpu_sample_counts = [0, 1, 4]
        cum_gpu_sample_counts = [0, *itertools.accumulate(gpu_sample_counts)]

        # GPU_0 image_idxs_local = [0]
        # GPU_1 image_idxs_local = [2, 1, 3]
        image_idxs_local = image_to_tp_rank[
            cum_gpu_sample_counts[tp_rank_local] : cum_gpu_sample_counts[
                tp_rank_local + 1
            ]
        ]

        # Get the pixel values for the local images based on the image_idxs_local
        if len(image_idxs_local) > 0:
            if load_local_pixel_values is not None:
                pixel_values_local = load_local_pixel_values(image_idxs_local)
            else:
                assert pixel_values is not None
                if patches_per_image is None:
                    patches_per_image = [math.prod(grid) for grid in grid_thw_list]
                cum_patches_per_image = [0, *itertools.accumulate(patches_per_image)]
                pixel_values_local = torch.cat(
                    [
                        pixel_values[
                            cum_patches_per_image[i] : cum_patches_per_image[i + 1]
                        ]
                        for i in image_idxs_local
                    ]
                )
        else:
            pixel_values_local = None
        # embed_dim_reduction_factor = 2 * 2
        packed_2d_rope = rope_type in ("rope_2d", "rope_2d_packed")
        if packed_2d_rope:
            embed_dim_reduction_factor = (
                vision_model.merge_kernel_size[0] * vision_model.merge_kernel_size[1]
            )
        else:
            embed_dim_reduction_factor = (
                vision_model.spatial_merge_size * vision_model.spatial_merge_size
            )

        output_tokens_per_image = [
            math.prod(grid[1:] if pool_temporal_dimension else grid)
            // embed_dim_reduction_factor
            for grid in grid_thw_list
        ]
        grouped_output_lengths = []
        assignment_offset = 0
        for sample_count in gpu_sample_counts:
            rank_images = image_to_tp_rank[
                assignment_offset : assignment_offset + sample_count
            ]
            grouped_output_lengths.append(
                sum(output_tokens_per_image[i] for i in rank_images)
            )
            assignment_offset += sample_count

        # Find the max length across all ranks
        # The output embedding of every DP rank has to be
        # padded to this length for tensor_model_parallel_all_gather
        # to work
        max_len_per_rank = max(grouped_output_lengths)
        local_grid_thw_list = [grid_thw_list[i] for i in image_idxs_local]

        # Run the vision model on the local pixel_values_local
        if packed_2d_rope:
            if pixel_values_local is not None and pixel_values_local.shape[0] > 0:
                # Packed MoonViT reads grid_thw as CPU shape metadata. Placing it
                # on CUDA would make each .tolist() call synchronize with the host.
                local_grid_thw = torch.tensor(
                    local_grid_thw_list,
                    device=(
                        pixel_values_local.device if rope_type == "rope_2d" else None
                    ),
                )
                if rope_type == "rope_2d":
                    kwargs = {
                        "grid_hw": local_grid_thw,
                        "max_seqlen": max(
                            math.prod(grid) for grid in local_grid_thw_list
                        ),
                    }
                    if pass_grid_thw_list:
                        kwargs["grid_thw_list"] = local_grid_thw_list
                    image_embeds_local = vision_model(pixel_values_local, **kwargs)
                else:
                    image_embeds_local = vision_model(
                        pixel_values_local, local_grid_thw
                    )
                if isinstance(image_embeds_local, list):
                    image_embeds_local = concat_or_single(image_embeds_local, dim=0)
            else:
                out_dim = getattr(vision_model.config, "hidden_size", None)
                image_embeds_local = torch.empty(
                    (0, embed_dim_reduction_factor, out_dim),
                    device=vision_model.device,
                    dtype=input_dtype,
                )
        else:
            if pixel_values_local is not None and pixel_values_local.shape[0] > 0:
                # print(f"{local_grid_thw_list = }", flush=True)
                image_embeds_local = vision_model(
                    pixel_values_local, torch.tensor(local_grid_thw_list)
                )
                if isinstance(image_embeds_local, list):
                    image_embeds_local = concat_or_single(image_embeds_local, dim=0)
            else:
                # Handle empty case
                out_dim = getattr(vision_model, "out_hidden_size", None)
                if out_dim is None:
                    out_dim = vision_model.config.hidden_size
                image_embeds_local = torch.empty(
                    (0, out_dim),
                    device=vision_model.device,
                    dtype=input_dtype,
                )

        # Single-image fast path. Bit-identical to the all-gather below, which for
        # one image just pads the owner's rows and slices them back out.
        if len(grid_thw_list) == 1:
            owner_local = next(
                rank for rank, count in enumerate(gpu_sample_counts) if count
            )
            n_tok = output_tokens_per_image[0]
            if tp_rank_local == owner_local:
                out_embeddings = image_embeds_local.contiguous()
            else:
                out_embeddings = torch.empty(
                    (n_tok, *image_embeds_local.shape[1:]),
                    dtype=input_dtype,
                    device=input_device,
                )
        else:
            # The TP all-gather needs a common first dimension. Allocate that final
            # shape directly instead of materializing a padding fragment and catting it.
            image_embeds_local_padded = _pad_mrope_vision_embeddings_for_tp_gather(
                image_embeds_local, max_len_per_rank
            )
            if preallocate_gather:
                # Allocate the receive buffer before peers enter the payload collective.
                with parallel_group.use_symmetric_memory(
                    parallel_group,
                    disabled=not parallel_group.is_allocation_symmetric(),
                ):
                    gathered_embeds = torch.empty(
                        (
                            tp_size * max_len_per_rank,
                            *image_embeds_local_padded.shape[1:],
                        ),
                        dtype=image_embeds_local_padded.dtype,
                        device=image_embeds_local_padded.device,
                    )
        payload = (
            out_embeddings if len(grid_thw_list) == 1 else image_embeds_local_padded
        )

    if len(grid_thw_list) == 1:
        parallel_group.broadcast(out_embeddings, src=owner_local)
        return out_embeddings

    # Do all_gather to collect embeddings from all ranks
    if gathered_embeds is None:
        gathered_embeds = parallel_group.all_gather(image_embeds_local_padded, dim=0)
    else:
        parallel_group.all_gather_into_tensor(
            gathered_embeds, image_embeds_local_padded
        )

    # Remove padding and reconstruct per-rank embeddings
    rank_embeddings = list[torch.Tensor]()
    for rank in range(tp_size):
        start_idx = rank * max_len_per_rank
        end_idx = start_idx + grouped_output_lengths[rank]
        rank_embeddings.append(gathered_embeds[start_idx:end_idx])

    # Reconstruct embeddings in the original order
    original_order_embeddings = [None] * len(grid_thw_list)
    current_idx = 0
    for rank in range(tp_size):
        count = gpu_sample_counts[rank]
        if count > 0:
            # Get images assigned to this rank in shuffled order
            # GPU_0 = image_idxs_local  [0]
            # GPU_1 = image_idxs_local  [2, 1, 3]
            rank_images = image_to_tp_rank[current_idx : current_idx + count]

            rank_embed = rank_embeddings[rank]
            # Split rank embeddings back to individual images
            embed_start = 0
            for img_idx in rank_images:
                img_patches = output_tokens_per_image[img_idx]
                original_order_embeddings[img_idx] = rank_embed[
                    embed_start : embed_start + img_patches
                ]
                embed_start += img_patches
            current_idx += count
    out_embeddings = torch.cat(original_order_embeddings, dim=0)
    return out_embeddings


def _plan_dp_encoder_pins(
    items: Sequence,
) -> tuple[Optional[list[Optional[int]]], Optional[list[bool]]]:
    """Return ``(pinned_ranks, to_pin)`` for GPU feature transports, or ``(None, None)``.

    Must run before local encoding while every rank still holds identical proxies.
    """
    # Deferred VMM items are excluded from packing, so each skipped feature
    # has its own lease, just like a deferred IPC feature.
    if get_mm().mm_feature_transport not in ("cuda_ipc", "cuda_vmm"):
        return None, None
    pinned_ranks = [item.model_specific_data.get(DP_ENCODER_RANK_KEY) for item in items]
    to_pin = [
        rank is None and _defers_feature_reconstruction(item)
        for item, rank in zip(items, pinned_ranks)
    ]
    if not any(pin or rank is not None for pin, rank in zip(to_pin, pinned_ranks)):
        return None, None
    return pinned_ranks, to_pin


def run_dp_sharded_vision_model_on_items(
    items: Sequence,
    vision_model: torch.nn.Module,
    grid_thw_list: list,
    **kwargs,
):
    """``run_dp_sharded_mrope_vision_model`` over ``items``, loaded lazily per rank.

    An item whose GPU feature is reconstructed only on the rank that encodes it
    stays with that rank: later encodes of it (the next prefill chunk, a re-prefill)
    go there too, so every other rank releases its transport lease right away
    instead of when the request finishes.
    """
    parallel = get_parallel()
    group = kwargs.get("parallel_group")
    tp_size = parallel.attn_tp_size if group is None else group.world_size
    if tp_size == 1:
        return run_dp_sharded_mrope_vision_model(
            vision_model, None, grid_thw_list, **kwargs
        )
    pinned_ranks, to_pin = _plan_dp_encoder_pins(items)
    if pinned_ranks is None:
        return run_dp_sharded_mrope_vision_model(
            vision_model, None, grid_thw_list, **kwargs
        )
    lb_assignment = get_dp_encoder_lb_assignment(
        [math.prod(grid) for grid in grid_thw_list],
        tp_size,
        pinned_ranks,
    )
    embeddings = run_dp_sharded_mrope_vision_model(
        vision_model, None, grid_thw_list, lb_assignment=lb_assignment, **kwargs
    )
    _pin_items_to_their_encoder_rank(
        items,
        to_pin,
        lb_assignment,
        local_rank=parallel.attn_tp_rank if group is None else group.rank_in_group,
    )
    return embeddings


def plan_dp_encoder_item_assignment(
    items: Sequence,
    sizes: list[int],
    num_gpus: int,
) -> tuple[tuple[list[int], list[int], list[int]], Optional[list[bool]]]:
    """Compute a load-balanced DP assignment and mark deferred GPU items to pin."""
    pinned_ranks, to_pin = _plan_dp_encoder_pins(items)
    lb_assignment = get_dp_encoder_lb_assignment(sizes, num_gpus, pinned_ranks)
    return lb_assignment, to_pin


def finalize_dp_encoder_item_pins(
    items: Sequence,
    to_pin: Optional[Sequence[bool]],
    lb_assignment: tuple[list[int], list[int], list[int]],
    *,
    local_rank: int,
) -> None:
    """Pin deferred items to their encoder rank and release non-owner leases."""
    if to_pin and any(to_pin):
        _pin_items_to_their_encoder_rank(
            items, to_pin, lb_assignment, local_rank=local_rank
        )


def _defers_feature_reconstruction(item) -> bool:
    # A pool-full fallback keeps the processor's marker but arrives as a tensor.
    return item.model_specific_data.get(
        DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY, False
    ) and isinstance(item.feature, CudaIpcTensorTransportProxy)


def _pin_items_to_their_encoder_rank(
    items: Sequence,
    to_pin: Sequence[bool],
    lb_assignment: tuple[list[int], list[int], list[int]],
    *,
    local_rank: int,
) -> None:
    shuffled, counts, _ = lb_assignment
    start = 0
    for rank, count in enumerate(counts):
        for index in shuffled[start : start + count]:
            if not to_pin[index]:
                continue
            items[index].model_specific_data[DP_ENCODER_RANK_KEY] = rank
            if rank != local_rank:
                _release_feature_lease(items[index])
        start += count


def _release_feature_lease(item) -> None:
    try:
        item.feature.release_without_reconstruction()
    except Exception:
        # Request cleanup releases the proxy again; the pin keeps it off this rank.
        logger.warning(
            "Failed to release a multimodal feature encoded on another rank",
            exc_info=True,
        )
        return
    item.feature = None


def run_dp_presharded_mrope_vision_model(
    vision_model: torch.nn.Module,
    pixel_values_local: torch.Tensor,
    local_grid_thw_list: list,
    global_grid_thw_list: list,
    gpu_sample_counts: list,
) -> torch.Tensor:
    """Rank-local shards are contiguous, so rank-order concatenation restores global video order."""
    parallel = get_parallel()
    tp_size = parallel.attn_tp_size
    patches_per_unit = [math.prod(grid) for grid in global_grid_thw_list]
    grouped_patch_counts = []
    offset = 0
    for rank in range(tp_size):
        count = gpu_sample_counts[rank]
        grouped_patch_counts.append(sum(patches_per_unit[offset : offset + count]))
        offset += count

    merge_factor = vision_model.spatial_merge_size**2
    grouped_output_lengths = [
        patch_count // merge_factor for patch_count in grouped_patch_counts
    ]
    max_output_length = max(grouped_output_lengths)
    try:
        model_device = vision_model.device
        model_dtype = vision_model.dtype
    except AttributeError:
        parameter = next(vision_model.parameters())
        model_device, model_dtype = parameter.device, parameter.dtype

    if pixel_values_local.shape[0] > 0:
        pixel_values_local = pixel_values_local.to(
            device=model_device, dtype=model_dtype
        )
        local_embeddings = vision_model(
            pixel_values_local,
            grid_thw=torch.tensor(local_grid_thw_list),
        )
    else:
        local_embeddings = torch.empty(
            (0, vision_model.out_hidden_size),
            device=model_device,
            dtype=model_dtype,
        )

    if local_embeddings.shape[0] < max_output_length:
        padding = torch.empty(
            (
                max_output_length - local_embeddings.shape[0],
                local_embeddings.shape[1],
            ),
            device=local_embeddings.device,
            dtype=local_embeddings.dtype,
        )
        local_embeddings = torch.cat([local_embeddings, padding], dim=0)

    gathered = parallel.attn_tp_group.all_gather(local_embeddings, dim=0)
    pieces = []
    for rank, output_length in enumerate(grouped_output_lengths):
        start = rank * max_output_length
        pieces.append(gathered[start : start + output_length])
    return torch.cat(pieces, dim=0)
