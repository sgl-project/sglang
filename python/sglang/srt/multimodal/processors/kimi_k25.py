import logging
import math
import re
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from sglang.kernels.ops.mm.process import normalize_and_patchify
from sglang.srt.environ import envs
from sglang.srt.managers.req_types import MultimodalProcessorOutput
from sglang.srt.models.kimi_k25 import KimiK25ForConditionalGeneration
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor as SGLangBaseProcessor,
)
from sglang.srt.multimodal.processors.base_processor import (
    MultimodalSpecialTokens,
)
from sglang.srt.multimodal.processors.kimi_common import KimiGridMMDataMixin
from sglang.srt.multimodal.transport.cuda_ipc import (
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
)
from sglang.srt.runtime_context import get_mm

logger = logging.getLogger(__name__)

_FORCE_CPU_IMAGE_PREPROCESSING = envs.SGLANG_FORCE_CPU_IMAGE_PREPROCESSING.get()
_RESIZE_SOURCE_BATCH_BYTES = 2 * 1024**3

# ---------------------------------------------------------------------------
# GPU image preprocessing utilities (resize, pad, normalize, patchify on CUDA)
# ---------------------------------------------------------------------------


def navit_resize_config(
    width: int,
    height: int,
    patch_size: int,
    merge_kernel_size: int,
    in_patch_limit: int,
    patch_limit_on_one_side: int,
    fixed_output_tokens: int | None = None,
) -> dict:
    """Compute NaViT resize target dimensions and token count.

    Pure math -- no image data needed, only (width, height).
    """
    s1 = math.sqrt(
        in_patch_limit
        / (max(1.0, width // patch_size) * max(1.0, height // patch_size))
    )
    s2 = patch_limit_on_one_side * patch_size / width
    s3 = patch_limit_on_one_side * patch_size / height
    scale = min(1.0, s1, s2, s3)
    new_w = min(max(1, int(width * scale)), patch_limit_on_one_side * patch_size)
    new_h = min(max(1, int(height * scale)), patch_limit_on_one_side * patch_size)

    factor = merge_kernel_size * patch_size
    pad_height = (factor - new_h % factor) % factor
    pad_width = (factor - new_w % factor) % factor

    if fixed_output_tokens is not None:
        num_tokens = fixed_output_tokens
    else:
        token_height = (new_h + pad_height) // factor
        token_width = (new_w + pad_width) // factor
        num_tokens = token_height * token_width

    return {
        "num_tokens": num_tokens,
        "new_width": new_w,
        "new_height": new_h,
        "pad_width": pad_width,
        "pad_height": pad_height,
    }


def _get_image_dimensions(image: Union[torch.Tensor, Image.Image]) -> tuple[int, int]:
    """Get (width, height) from a CUDA tensor or PIL Image."""
    if isinstance(image, torch.Tensor):
        # nvJPEG returns (C, H, W) uint8
        return image.shape[2], image.shape[1]
    return image.size  # PIL returns (width, height)


def _expand_image_token_ids(
    input_ids: Union[List[int], torch.Tensor],
    image_token_id: int,
    image_token_counts: List[int],
) -> torch.Tensor:
    """Expand one placeholder per image without tokenizing the media string again.

    Same rebuild as ``BaseMultimodalProcessor._expand_input_ids``, but staying in
    the array domain skips a list round trip on the way to the output tensor.
    test_kimi_k25.py pins the two together.
    """
    if isinstance(input_ids, torch.Tensor):
        input_ids = input_ids.detach().flatten().cpu().numpy()
    input_ids = np.asarray(input_ids, dtype=np.int64)

    placeholder_mask = input_ids == image_token_id
    placeholder_count = np.count_nonzero(placeholder_mask)
    if placeholder_count != len(image_token_counts):
        raise ValueError(
            f"Expected {len(image_token_counts)} image placeholder token(s), "
            f"found {placeholder_count}."
        )

    repeats = np.ones(input_ids.shape, dtype=np.int64)
    repeats[placeholder_mask] = image_token_counts
    return torch.from_numpy(np.repeat(input_ids, repeats)).unsqueeze(0)


def _pil_to_cuda_chw(image: Image.Image) -> torch.Tensor:
    """Convert PIL Image to (C, H, W) uint8 CUDA tensor."""
    arr = np.asarray(image.convert("RGB"))
    return torch.from_numpy(arr).permute(2, 0, 1).cuda()


def _ensure_chw_rgb(image: torch.Tensor) -> torch.Tensor:
    """Coerce an already-decoded (C, H, W) image tensor to 3-channel RGB.

    PIL inputs are RGB-normalized by _pil_to_cuda_chw, but pre-decoded
    tensor inputs (e.g. nvJPEG / cached CUDA tensors) keep their native
    channel count. Grayscale (1ch) or RGBA (4ch) images then break the
    downstream torch.cat over a batch of images, which requires a
    consistent channel dimension. Normalize every tensor to 3 channels.

    Also move the tensor to the GPU (matching _pil_to_cuda_chw) so a CPU
    input does not trip a device mismatch against the CUDA normalization
    constants downstream. No-op if already on the device.
    """
    if image.dtype != torch.uint8:
        # Raw 0-255 is load-bearing downstream: the resize rounds to integers
        # and the normalization folds in a 1/255 scale, so a normalized float
        # image would collapse to 0/1 and then be rescaled.
        raise ValueError(
            f"Kimi GPU preprocessing expects raw uint8 pixels, got {image.dtype}"
        )
    image = image.cuda()
    if image.dim() == 2:  # (H, W) grayscale -> (1, H, W)
        image = image.unsqueeze(0)
    c = image.shape[0]
    if c == 3:
        return image
    if c == 1:
        return image.repeat(3, 1, 1)
    # RGBA or other multi-channel layouts: keep the first 3 channels.
    return image[:3]


# Transient GPU working set of one tokenizer-side preprocessing sub-batch.
_GPU_PREPROCESS_CHUNK_BYTES = 512 * 1024 * 1024
# One source cannot be split across sub-batches, so resize on the CPU any
# source whose RGBA uint8 copy and fp32 resize input alone exceed the budget.
_MAX_GPU_RESIZE_PIXELS = _GPU_PREPROCESS_CHUNK_BYTES // (4 * (1 + 4))


def _resize_bicubic_if_needed(
    image: torch.Tensor,
    target_height: int,
    target_width: int,
    *,
    max_gpu_resize_pixels: Optional[int],
) -> torch.Tensor:
    """Track the checkpoint processor's ``PIL.Image.resize(..., BICUBIC)``.

    NaViT only ever downscales, and PIL's bicubic widens its kernel support by
    the scale factor -- it always antialiases, which ``F.interpolate`` only does
    under ``antialias=True``. PIL also returns uint8, so round and clip back to
    integer pixels; the bicubic overshoot would otherwise survive normalization.

    Close but not exact: PIL evaluates uint8 resizes in fixed point, so a few
    8-bit levels of residual remain -- against PIL's float path we agree to 5e-3,
    i.e. the kernel matches and only the arithmetic differs.
    """
    if image.shape[-2:] == (target_height, target_width):
        return image.float()
    # ``max_gpu_resize_pixels`` (per source image, ``None`` for no cap): the
    # fp32 copy of a very large source can exhaust a GPU that also holds the
    # weights and KV cache, so callers sharing that GPU resize those on the CPU.
    device = image.device
    if (
        max_gpu_resize_pixels is not None
        and image.shape[-2] * image.shape[-1] > max_gpu_resize_pixels
    ):
        image = image.cpu()
    return (
        F.interpolate(
            image.float(),
            size=(target_height, target_width),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        .round_()
        .clamp_(0.0, 255.0)
        .to(device)
    )


def _grid_thw_from_resize_config(config: dict, patch_size: int) -> tuple[int, int, int]:
    height = config["new_height"] + config["pad_height"]
    width = config["new_width"] + config["pad_width"]
    return 1, height // patch_size, width // patch_size


def _to_cuda_chw(image: Union[torch.Tensor, Image.Image]) -> torch.Tensor:
    if isinstance(image, Image.Image):
        return _pil_to_cuda_chw(image)
    return _ensure_chw_rgb(image)


def _process_single_image(
    image: Union[torch.Tensor, Image.Image],
    config: dict,
    image_scale: torch.Tensor,
    image_bias: torch.Tensor,
    patch_size: int,
    to_chw: Callable[[Union[torch.Tensor, Image.Image]], torch.Tensor] = _to_cuda_chw,
    post_resize: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    *,
    max_gpu_resize_pixels: Optional[int],
) -> torch.Tensor:
    """Process a single image on GPU: resize -> pad -> normalize -> patchify.

    ``to_chw`` converts the input to a CUDA CHW tensor (a model may keep an
    alpha channel here); ``post_resize`` runs on the resized ``(B, C, H, W)``
    batch before patchify (K3 composites transparent backgrounds there).
    """
    image = to_chw(image)

    new_h, new_w = config["new_height"], config["new_width"]
    padded_h = new_h + config["pad_height"]
    padded_w = new_w + config["pad_width"]

    x = _resize_bicubic_if_needed(
        image.unsqueeze(0), new_h, new_w, max_gpu_resize_pixels=max_gpu_resize_pixels
    )
    if post_resize is not None:
        x = post_resize(x)

    return normalize_and_patchify(
        x, image_scale, image_bias, patch_size, padded_h, padded_w
    ).squeeze(0)


def _resize_images_by_source_shape(
    indexed_images: list[tuple[int, torch.Tensor]],
    target_height: int,
    target_width: int,
    *,
    max_gpu_resize_pixels: Optional[int],
) -> list[torch.Tensor]:
    """Resize images while batching only inputs with an identical source layout.

    A NaViT target-size group can still contain images with different source
    dimensions.  Interpolation requires a rectangular batch, so preserve the
    individual path for those images and batch only equal ``(shape, dtype)``
    inputs.  The returned tensors retain the caller's original image order.
    """
    by_source_shape = defaultdict(list)
    for index, image in indexed_images:
        by_source_shape[(tuple(image.shape), image.dtype)].append((index, image))

    resized_by_index = {}
    for images in by_source_shape.values():
        if len(images) == 1:
            index, image = images[0]
            resized_by_index[index] = _resize_bicubic_if_needed(
                image.unsqueeze(0),
                target_height,
                target_width,
                max_gpu_resize_pixels=max_gpu_resize_pixels,
            )
            continue

        sample = images[0][1]
        batch_size = len(images)
        # near-native resizes retain large outputs regardless of source chunking
        if sample.shape[-2] * sample.shape[-1] >= 4 * target_height * target_width:
            # source concat and its fp32 conversion coexist before downsampling
            source_bytes = sample.nbytes
            if sample.dtype != torch.float32:
                source_bytes += sample.numel() * 4
            batch_size = max(1, _RESIZE_SOURCE_BATCH_BYTES // max(1, source_bytes))
        for start in range(0, len(images), batch_size):
            chunk = images[start : start + batch_size]
            if len(chunk) == 1:
                source = chunk[0][1].unsqueeze(0)
            elif len(chunk) < len(images) and sample.dtype == torch.uint8:
                # cast into the resize input without staging an extra raw concat
                source = torch.empty(
                    (len(chunk), *sample.shape),
                    dtype=torch.float32,
                    device=sample.device,
                )
                torch.stack([image for _, image in chunk], out=source)
            else:
                source = torch.cat([image.unsqueeze(0) for _, image in chunk], dim=0)
            resized_batch = _resize_bicubic_if_needed(
                source,
                target_height,
                target_width,
                max_gpu_resize_pixels=max_gpu_resize_pixels,
            )
            del source
            for local_index, (index, _) in enumerate(chunk):
                resized_by_index[index] = resized_batch[local_index : local_index + 1]

    return [resized_by_index[index] for index, _ in indexed_images]


# Tokenizer-side preprocessing shares GPU 0 with TP rank 0. When the caching
# allocator holds more than this much cached but unused memory after a
# request, return it to the device.
_GPU_PREPROCESS_RELEASE_BYTES = 2 * _GPU_PREPROCESS_CHUNK_BYTES


def _release_preprocess_cache() -> None:
    # empty_cache() only returns blocks with no live tensor in them, so a
    # concurrent request keeps its tensors and at most re-allocates later ones.
    cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    if cached > _GPU_PREPROCESS_RELEASE_BYTES:
        torch.cuda.empty_cache()


def _gpu_preprocess_bytes(
    image: Union[torch.Tensor, Image.Image], padded_pixels: int
) -> int:
    """Upper bound on the GPU bytes one image holds while its sub-batch runs.

    Per source byte: the uint8 source, its copy in the joined source batch and
    that batch's fp32 copy. Per padded pixel: at most three fp32 RGB copies
    (12 B/px each) are live at once, the batch being normalized plus the
    padded/scaled and patchified copies inside ``normalize_and_patchify``.
    Earlier stages hold less: the fp32 RGBA resize output with its RGB
    composite, or the composited parts with their concatenated batch.
    """
    if isinstance(image, Image.Image):
        has_alpha = image.mode != "RGB" and (
            "A" in image.getbands() or "transparency" in image.info
        )
        channels = 4 if has_alpha else 3
        source = channels * image.width * image.height
    else:
        source = image.numel()
    return source * (1 + 1 + 4) + 3 * 12 * padded_pixels


def _byte_bounded_chunks(group: list, padded_pixels: int) -> list[list]:
    """Split a size group of ``(idx, image, config)`` so each chunk fits the budget."""
    chunks, chunk, used = [], [], 0
    for item in group:
        size = _gpu_preprocess_bytes(item[1], padded_pixels)
        if chunk and used + size > _GPU_PREPROCESS_CHUNK_BYTES:
            chunks.append(chunk)
            chunk, used = [], 0
        chunk.append(item)
        used += size
    if chunk:
        chunks.append(chunk)
    return chunks


def _gpu_preprocess_images(
    images: list[Union[torch.Tensor, Image.Image]],
    resize_configs: list[dict],
    image_scale: torch.Tensor,
    image_bias: torch.Tensor,
    patch_size: int,
    to_chw: Callable[[Union[torch.Tensor, Image.Image]], torch.Tensor] = _to_cuda_chw,
    post_resize: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    *,
    max_gpu_resize_pixels: Optional[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU preprocessing pipeline for a batch of images.

    Groups images with the same target padded size for batch processing.
    Sources larger than ``max_gpu_resize_pixels`` are resized on the CPU;
    ``None`` keeps every resize on the GPU.
    """
    n = len(images)
    if n == 0:
        device = image_scale.device
        return (
            torch.empty(0, 3, patch_size, patch_size, device=device),
            torch.empty(0, 3, dtype=torch.int64),
        )

    grids = [
        _grid_thw_from_resize_config(config, patch_size) for config in resize_configs
    ]
    patch_offsets = np.cumsum([0] + [math.prod(grid) for grid in grids]).tolist()
    # Each sub-batch writes its patches here as it finishes, so the peak is the
    # output plus one sub-batch's working set, with no final concatenation.
    pixel_values = torch.empty(
        (patch_offsets[-1], 3, patch_size, patch_size),
        dtype=torch.float32,
        device=image_scale.device,
    )

    groups = defaultdict(list)
    for idx, (image, config) in enumerate(zip(images, resize_configs)):
        padded_h = config["new_height"] + config["pad_height"]
        padded_w = config["new_width"] + config["pad_width"]
        target_h = config["new_height"]
        target_w = config["new_width"]
        groups[(target_h, target_w, padded_h, padded_w)].append((idx, image, config))

    for (target_h, target_w, padded_h, padded_w), group in groups.items():
        if len(group) == 1:
            idx, image, config = group[0]
            pixel_values[patch_offsets[idx] : patch_offsets[idx + 1]] = (
                _process_single_image(
                    image,
                    config,
                    image_scale,
                    image_bias,
                    patch_size,
                    to_chw=to_chw,
                    post_resize=post_resize,
                    max_gpu_resize_pixels=max_gpu_resize_pixels,
                )
            )
            continue

        # Bound the transient fp32 working set so a many-image request
        # cannot exhaust the GPU that also holds weights and KV cache.
        for sub_group in _byte_bounded_chunks(group, padded_h * padded_w):
            indexed_images = [(idx, to_chw(image)) for idx, image, _ in sub_group]

            # One NaViT target group can include several original resolutions.
            # Batch only source-compatible images, which removes redundant
            # bicubic launches for common multi-image requests without padding
            # random-size inputs to a larger source resolution.
            resized = _resize_images_by_source_shape(
                indexed_images,
                target_h,
                target_w,
                max_gpu_resize_pixels=max_gpu_resize_pixels,
            )
            if post_resize is not None:
                # Before the concat: a hook may change the channel count (K3
                # composites RGBA onto a background and returns RGB), and mixed
                # 3/4-channel sources cannot be concatenated first.
                resized = [post_resize(part) for part in resized]
            batch = torch.cat(resized, dim=0)
            # _gpu_preprocess_bytes assumes the parts are freed before normalize,
            # and that this sub-batch's patches are freed before the next one.
            del resized
            batch = normalize_and_patchify(
                batch,
                image_scale,
                image_bias,
                patch_size,
                padded_h,
                padded_w,
            )
            for i, (idx, _, _) in enumerate(sub_group):
                pixel_values[patch_offsets[idx] : patch_offsets[idx + 1]] = batch[i]
            del batch

    return pixel_values, torch.tensor(grids, dtype=torch.int64)


def _run_with_cpu_fallback(gpu_fn: Callable, cpu_fn: Callable, num_images: int):
    """Run tokenizer-side GPU preprocessing, serving a GPU OOM from the CPU.

    The tokenizer shares GPU 0 with the scheduler's static pools, so a large
    request is retried once on the CPU path instead of failing.
    """
    try:
        return gpu_fn()
    except torch.OutOfMemoryError:
        pass
    # Outside the except block, so the traceback no longer holds the failed
    # attempt's tensors and empty_cache() can return them.
    logger.warning(
        "GPU image preprocessing ran out of memory for %d images; "
        "falling back to CPU preprocessing.",
        num_images,
    )
    torch.cuda.empty_cache()
    return cpu_fn()


# ---------------------------------------------------------------------------
# Kimi K2.5 GPU processor wrapper
# ---------------------------------------------------------------------------


class KimiGPUProcessorWrapper:
    """Wraps Kimi's HF processor to do GPU image preprocessing.

    GPU path: nvJPEG CUDA tensor / PIL -> _gpu_preprocess_images()
    CPU fallback: PIL -> medias kwarg -> original HF KimiK25Processor.__call__

    Exposes attributes that base class's process_mm_data needs so it behaves
    like a normal HF processor from the outside.
    """

    def __init__(
        self,
        hf_processor,
        image_token,
        image_token_id,
        patch_size,
        merge_kernel_size,
        in_patch_limit,
        patch_limit_on_one_side,
        fixed_output_tokens,
        image_mean,
        image_std,
    ):
        self._hf_processor = hf_processor
        self._image_token = image_token
        self._image_token_id = image_token_id
        self._patch_size = patch_size
        self._merge_kernel_size = merge_kernel_size
        self._in_patch_limit = in_patch_limit
        self._patch_limit_on_one_side = patch_limit_on_one_side
        self._fixed_output_tokens = fixed_output_tokens
        self._image_mean = image_mean
        self._image_std = image_std
        self._gpu_norm_tensors = None

        # Explicitly expose attributes that base class process_mm_data needs:
        # - image_processor: checked via isinstance(..., BaseImageProcessor)
        # - tokenizer: used for tokenization
        # - media_processor: used by CPU fallback path
        self.image_processor = hf_processor.image_processor
        self.tokenizer = hf_processor.tokenizer
        self.media_processor = hf_processor.media_processor

    def preprocess_fingerprint_payload(self):
        return {
            "patch_size": self._patch_size,
            "merge_kernel_size": self._merge_kernel_size,
            "in_patch_limit": self._in_patch_limit,
            "patch_limit_on_one_side": self._patch_limit_on_one_side,
            "fixed_output_tokens": self._fixed_output_tokens,
            "image_mean": self._image_mean,
            "image_std": self._image_std,
            "hf_media_config": self.media_processor.media_proc_cfg,
            "force_cpu": _FORCE_CPU_IMAGE_PREPROCESSING,
            "cuda_available": torch.cuda.is_available(),
        }

    def __call__(self, text=None, images=None, **kwargs):
        # process_mm_data passes images via kwargs["images"]
        images = images or kwargs.pop("images", None)
        original_input_ids = kwargs.pop("sglang_original_input_ids", None)

        if images and not _FORCE_CPU_IMAGE_PREPROCESSING and torch.cuda.is_available():
            return _run_with_cpu_fallback(
                lambda: self._gpu_call(text, images, original_input_ids),
                lambda: self._cpu_call(text, images, original_input_ids, **kwargs),
                len(images),
            )
        return self._cpu_call(text, images, original_input_ids, **kwargs)

    def _prepare_input_ids(self, input_text, resize_configs, original_input_ids):
        if original_input_ids is not None:
            return _expand_image_token_ids(
                original_input_ids,
                self._image_token_id,
                [config["num_tokens"] for config in resize_configs],
            )

        parts = input_text.split(self._image_token)
        result = [parts[0]]
        for config, part in zip(resize_configs, parts[1:]):
            result.append(self._image_token * config["num_tokens"] + part)
        expanded_text = "".join(result)
        return self._hf_processor.tokenizer(expanded_text, return_tensors="pt")[
            "input_ids"
        ]

    def _gpu_call(self, text, images, original_input_ids=None):
        """Bypass HF KimiK25VisionProcessor.preprocess entirely -- use GPU ops."""
        input_text = text[0] if isinstance(text, list) else text

        # 1. Compute resize configs (CPU math)
        resize_configs = []
        for image in images:
            w, h = _get_image_dimensions(image)
            resize_configs.append(
                navit_resize_config(
                    w,
                    h,
                    self._patch_size,
                    self._merge_kernel_size,
                    self._in_patch_limit,
                    self._patch_limit_on_one_side,
                    self._fixed_output_tokens,
                )
            )

        # 2. Reuse the request's tokenization when available: expanding the
        # placeholders is exact, and skips tokenizing thousands of repeated
        # ``<|media_pad|>`` strings.
        input_ids = self._prepare_input_ids(
            input_text, resize_configs, original_input_ids
        )

        # 3. GPU image preprocessing
        image_scale, image_bias = self._get_gpu_norm_tensors()
        pixel_values, grid_thws = _gpu_preprocess_images(
            images,
            resize_configs,
            image_scale,
            image_bias,
            self._patch_size,
            max_gpu_resize_pixels=_MAX_GPU_RESIZE_PIXELS,
        )
        _release_preprocess_cache()

        return {
            "input_ids": input_ids,
            "pixel_values": pixel_values,
            # Use SGL-standard key so get_new_expanded_mm_items() can split
            # per-image for cache granularity (it looks up 'image_grid_thw').
            "image_grid_thw": grid_thws,
        }

    def _cpu_call(self, text, images, original_input_ids=None, **kwargs):
        """Fallback: token expansion + medias kwarg -> original HF processor."""
        input_text = text[0] if isinstance(text, list) else text

        if images:
            # Token expansion via media_tokens_calculator
            image_token_counts = [
                int(
                    self._hf_processor.media_processor.media_tokens_calculator(
                        {"type": "image", "image": image}
                    )
                )
                for image in images
            ]
            parts = input_text.split(self._image_token)
            result = [parts[0]]
            for num_tokens, part in zip(image_token_counts, parts[1:]):
                result.append(self._image_token * num_tokens + part)
            input_text = "".join(result)

            # Convert to medias format for Kimi's HF processor
            kwargs["medias"] = [{"type": "image", "image": img} for img in images]

        out = self._hf_processor(text=[input_text], **kwargs)
        if images and original_input_ids is not None:
            # preserve_processor_input_ids turns off the base class rebuild, so
            # this path has to keep the request's own tokens itself.
            out["input_ids"] = _expand_image_token_ids(
                original_input_ids, self._image_token_id, image_token_counts
            )
        grid_thws = out.pop("grid_thws", None)
        if grid_thws is not None:
            out["image_grid_thw"] = grid_thws
        return out

    def _get_gpu_norm_tensors(self, device="cuda"):
        if self._gpu_norm_tensors is None:
            image_scale = torch.tensor(
                [1.0 / (255.0 * std) for std in self._image_std],
                device=device,
                dtype=torch.float32,
            ).view(1, 3, 1, 1)
            image_bias = torch.tensor(
                [-mean / std for mean, std in zip(self._image_mean, self._image_std)],
                device=device,
                dtype=torch.float32,
            ).view(1, 3, 1, 1)
            self._gpu_norm_tensors = (image_scale, image_bias)
        return self._gpu_norm_tensors


# ---------------------------------------------------------------------------
# Kimi K2.5 SGLang multimodal processor
# ---------------------------------------------------------------------------


# Compatible with KimiVLForConditionalGeneration
class KimiK2_5VLImageProcessor(KimiGridMMDataMixin, SGLangBaseProcessor):
    models = [KimiK25ForConditionalGeneration]
    gpu_image_decode = not _FORCE_CPU_IMAGE_PREPROCESSING
    prefer_tokenized_input = True
    precompute_hash_before_cpu_transfer = True
    # The GPU wrapper expands placeholders from the request's own token IDs.
    preserve_processor_input_ids = True
    auto_mm_processor_worker_num = 2
    auto_mm_io_worker_num = 16
    supports_mm_processor_concurrency = True
    uses_wide_image_identity = True

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        mm_tokens = MultimodalSpecialTokens(
            image_token="<|media_pad|>",
            # TODO: could we convert in MultimodalSpecialTokens?
            image_token_id=hf_config.media_placeholder_token_id,
            image_token_regex=re.compile(r"(?:<\|media_pad\|>)+"),
        ).build(_processor)

        media_proc_cfg = _processor.media_processor.media_proc_cfg
        processor = KimiGPUProcessorWrapper(
            _processor,
            image_token=mm_tokens.image_token,
            image_token_id=mm_tokens.image_token_id,
            patch_size=media_proc_cfg["patch_size"],
            merge_kernel_size=media_proc_cfg["merge_kernel_size"],
            in_patch_limit=media_proc_cfg["in_patch_limit"],
            patch_limit_on_one_side=media_proc_cfg["patch_limit_on_one_side"],
            fixed_output_tokens=media_proc_cfg.get("fixed_output_tokens"),
            image_mean=media_proc_cfg["image_mean"],
            image_std=media_proc_cfg["image_std"],
        )
        # Initialize the executor from the final GPU wrapper. Cloning the raw
        # HF processor here would silently bypass Kimi's GPU preprocessing.
        super().__init__(hf_config, server_args, processor, *args, **kwargs)
        self.mm_tokens = mm_tokens

    async def process_mm_data_async(
        self,
        image_data: List[Union[str, bytes, Dict]],
        input_text,
        request_obj,
        *args,
        **kwargs,
    ):
        self.reject_caller_image_identity(image_data, request_obj)
        expected_image_count = len(image_data or [])
        placeholder_count = self.count_image_placeholders(
            input_text, self.mm_tokens.image_token_id
        )
        if placeholder_count is not None:
            if placeholder_count != expected_image_count:
                raise ValueError(
                    "Kimi image placeholders must map one-to-one to image data: "
                    f"expected {expected_image_count}, found {placeholder_count} token(s)"
                )
            base_output = await self.fast_load_mm_data(
                prompt=input_text,
                image_data=image_data,
                multimodal_tokens=self.mm_tokens,
                # fast_load_mm_data, unlike load_mm_data, does not derive
                # input_ids from the prompt; without this the wrapper falls back
                # to re-tokenizing the expanded string.
                input_ids=input_text,
            )
        else:
            base_output = await self.load_mm_data(
                prompt=input_text,
                image_data=image_data,
                multimodal_tokens=self.mm_tokens,
            )
            # Only the text-scanning loader can come back with a different
            # count; fast_load_mm_data fills one slot per image_data entry.
            if len(base_output.images) != expected_image_count:
                raise ValueError(
                    "Kimi image placeholders must map one-to-one to image data: "
                    f"expected {expected_image_count}, loaded {len(base_output.images)}"
                )

        mm_items, input_ids, _ = await self.process_and_combine_mm_data_async(
            base_output,
            self.mm_tokens,
            sglang_original_input_ids=base_output.input_ids,
        )

        # K2.5/K2.7 encoder-DP assigns an image to exactly one TP rank. Keep
        # its GPU transport proxy lazy until that assignment is known, avoiding a full
        # image copy to every rank. The scheduler only honors this marker once
        # the processor has already set the item's hash and pad value.
        if self.keep_mm_features_on_device and get_mm().mm_enable_dp_encoder:
            for item in mm_items:
                item.model_specific_data[DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY] = (
                    True
                )

        return MultimodalProcessorOutput(
            input_ids=input_ids.tolist(),
            mm_items=mm_items,
            im_token_id=self.mm_tokens.image_token_id,
        )

    def get_mm_data(self, prompt, embeddings, **kwargs):
        img_grid_thw = kwargs.get("img_grid_thw", None)
        return self._build_kimi_mm_data_from_grids(
            prompt=prompt,
            embeddings=embeddings,
            image_token_id=self.mm_tokens.image_token_id,
            img_grid_thw=img_grid_thw,
        )
