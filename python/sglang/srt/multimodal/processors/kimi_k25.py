import functools
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import torch
from PIL import Image

from sglang.kernels.ops.mm.process import resize_rgb
from sglang.srt.environ import envs
from sglang.srt.managers.req_types import MultimodalProcessorOutput
from sglang.srt.models.kimi_k25 import KimiK25ForConditionalGeneration
from sglang.srt.multimodal import kimi_float_image_preprocess
from sglang.srt.multimodal.kimi_k3_image_processing import to_pil_image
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
from sglang.srt.utils import is_cuda, is_hip

_FORCE_CPU_IMAGE_PREPROCESSING = envs.SGLANG_FORCE_CPU_IMAGE_PREPROCESSING.get()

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


def _grid_thw_from_resize_config(config: dict, patch_size: int) -> tuple[int, int, int]:
    height = config["new_height"] + config["pad_height"]
    width = config["new_width"] + config["pad_width"]
    return 1, height // patch_size, width // patch_size


@functools.lru_cache(maxsize=8)
def normalization_lut(
    image_mean: tuple[float, ...], image_std: tuple[float, ...]
) -> torch.Tensor:
    """[3, 256] float32 values of the checkpoint's ``normalize`` for each uint8 level.

    It rounds ``u / 255`` to float32, then applies ``-= mean`` and ``*= 1 / std``
    in float64, rounding to float32 after each; the table keeps that rounding.
    """
    values = (np.arange(256)[:, None] / 255.0).astype(np.float32).repeat(3, axis=1)
    values -= np.asarray(image_mean, dtype=np.float64)
    values *= 1.0 / np.asarray(image_std, dtype=np.float64)
    return torch.from_numpy(np.ascontiguousarray(values.T))


def _to_hwc_rgb(image: Union[torch.Tensor, Image.Image], resize_config: dict):
    """Stage an image as HWC uint8 RGB, as K2.5's ``convert("RGB")`` before resizing.

    Tensor inputs (nvJPEG or cached) are CHW uint8 with 1, 3 or 4 channels.
    """
    if isinstance(image, Image.Image):
        return torch.from_numpy(np.asarray(image.convert("RGB")))
    if image.dtype != torch.uint8:
        raise ValueError(
            f"Kimi GPU preprocessing expects raw uint8 pixels, got {image.dtype}"
        )
    if image.dim() == 2:
        image = image.unsqueeze(0)
    image = image.permute(1, 2, 0)
    if image.shape[-1] == 1:
        return image.expand(-1, -1, 3)
    return image[..., :3]


def _gpu_preprocess_images(
    images: list[Union[torch.Tensor, Image.Image]],
    resize_configs: list[dict],
    *,
    image_mean: Sequence[float],
    image_std: Sequence[float],
    patch_size: int,
    device: Optional[torch.device] = None,
    to_hwc: Callable[[Any, dict], torch.Tensor] = _to_hwc_rgb,
    composite: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resize, pad, normalize and patchify on CUDA, bit-exact with the checkpoint.

    ``to_hwc`` stages each image as HWC uint8 RGB, or RGBA that ``composite``
    flattens to RGB after the resize (K3 fills transparent backgrounds there).
    Returns ``[patches, 3, patch_size, patch_size]`` float32 and ``[N, 3]`` grids.
    """
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    lut = normalization_lut(tuple(image_mean), tuple(image_std))
    grids = [
        _grid_thw_from_resize_config(config, patch_size) for config in resize_configs
    ]
    counts = [math.prod(grid) for grid in grids]
    pixel_values = torch.empty(
        (sum(counts), 3, patch_size, patch_size), dtype=torch.float32, device=device
    )
    start = 0
    for image, config, count in zip(images, resize_configs, counts):
        source = to_hwc(image, config).to(device)
        size = (config["new_height"], config["new_width"])
        if source.shape[-1] == 4:
            source = composite(
                resize_rgb(source, *size, filter="bicubic", reference="pillow")
            )
        resize_rgb(
            source,
            *size,
            filter="bicubic",
            reference="pillow",
            pad=(config["pad_height"], config["pad_width"]),
            lut=lut,
            patches=(patch_size, 1, 1),
            out=pixel_values[start : start + count].view(count, -1),
        )
        start += count
    return pixel_values, torch.tensor(grids, dtype=torch.int64).reshape(-1, 3)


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
        device=None,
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
        # The engine's device for the float path, which runs on processor
        # worker threads whose current device is GPU 0.
        self._device = device

        # Explicitly expose attributes that base class process_mm_data needs:
        # - image_processor: checked via isinstance(..., BaseImageProcessor)
        # - tokenizer: used for tokenization
        # - media_processor: used by CPU fallback path
        self.image_processor = hf_processor.image_processor
        self.tokenizer = hf_processor.tokenizer
        self.media_processor = hf_processor.media_processor

    def preprocess_fingerprint_payload(self):
        payload = {
            "patch_size": self._patch_size,
            "merge_kernel_size": self._merge_kernel_size,
            "in_patch_limit": self._in_patch_limit,
            "patch_limit_on_one_side": self._patch_limit_on_one_side,
            "fixed_output_tokens": self._fixed_output_tokens,
            "image_mean": self._image_mean,
            "image_std": self._image_std,
            "hf_media_config": self.media_processor.media_proc_cfg,
            "force_cpu": _FORCE_CPU_IMAGE_PREPROCESSING,
            "cuda_available": is_cuda() or is_hip(),
        }
        if is_hip() and not _FORCE_CPU_IMAGE_PREPROCESSING:
            # The float path's patches differ from the exact path's.
            payload["image_preprocessing"] = "float"
        return payload

    def __call__(self, text=None, images=None, **kwargs):
        # process_mm_data passes images via kwargs["images"]
        images = images or kwargs.pop("images", None)
        original_input_ids = kwargs.pop("sglang_original_input_ids", None)

        # device="cpu" is the base processor's retry after a GPU OOM.
        if (
            images
            and not _FORCE_CPU_IMAGE_PREPROCESSING
            and (is_cuda() or is_hip())
            and kwargs.get("device") != "cpu"
        ):
            return self._gpu_call(text, images, original_input_ids)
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

        # 3. GPU image preprocessing; Kimi runs mm.resize_rgb on NVIDIA CUDA only.
        if is_cuda():
            pixel_values, grid_thws = _gpu_preprocess_images(
                images,
                resize_configs,
                image_mean=self._image_mean,
                image_std=self._image_std,
                patch_size=self._patch_size,
            )
        else:
            pixel_values, grid_thws = kimi_float_image_preprocess.preprocess_images(
                images,
                resize_configs,
                image_mean=self._image_mean,
                image_std=self._image_std,
                patch_size=self._patch_size,
                device=self._device,
            )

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
            # A GPU-decoded image reaches here when a GPU OOM is retried on CPU.
            images = [
                to_pil_image(image) if isinstance(image, torch.Tensor) else image
                for image in images
            ]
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
            device=torch.device("cuda", server_args.base_gpu_id),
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
