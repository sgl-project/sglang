# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoTokenizer

from sglang.kernels import get_kernel
from sglang.multimodal_gen.configs.pipeline_configs.pi05 import Pi05PipelineConfig
from sglang.multimodal_gen.runtime.vla.observation import VLAObservationBatch
from sglang.srt.environ import envs


def _tensor_from_image(value: Any) -> tuple[torch.Tensor, bool, bool]:
    if isinstance(value, torch.Tensor):
        tensor = value.detach()
        if tensor.ndim == 4:
            if tensor.shape[0] != 1:
                raise ValueError("Pi05 v1 expects one observation per request")
            tensor = tensor[0]
        if tensor.ndim != 3:
            raise ValueError(f"Expected image tensor with 3 dims, got {tensor.shape}")
        if tensor.shape[0] in (1, 3, 4):
            tensor = tensor[:3]
        elif tensor.shape[-1] in (1, 3, 4):
            tensor = tensor[..., :3].permute(2, 0, 1)
        else:
            raise ValueError(
                f"Could not infer image channels from shape {tensor.shape}"
            )
        is_integer = not tensor.is_floating_point()
        tensor = tensor.to(dtype=torch.float32)
        is_byte_scaled = is_integer or tensor.max() > 2.0
        is_normalized = not is_byte_scaled and tensor.min() < 0.0
        if is_byte_scaled:
            tensor = tensor / 255.0
        return tensor, is_byte_scaled, is_normalized

    if isinstance(value, Image.Image):
        image = value.convert("RGB")
        arr = np.asarray(image, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1), True, False

    if isinstance(value, (np.ndarray, list)):
        arr = np.asarray(value)
        if arr.ndim != 3:
            raise ValueError(f"Expected HWC image array, got shape {arr.shape}")
        tensor = torch.from_numpy(np.ascontiguousarray(arr))
        if tensor.shape[0] in (1, 3, 4):
            tensor = tensor[:3]
        elif tensor.shape[-1] in (1, 3, 4):
            tensor = tensor[..., :3].permute(2, 0, 1)
        else:
            raise ValueError(
                f"Could not infer image channels from shape {tensor.shape}"
            )
        is_integer = not tensor.is_floating_point()
        tensor = tensor.to(dtype=torch.float32)
        is_byte_scaled = is_integer or tensor.max() > 2.0
        is_normalized = not is_byte_scaled and tensor.min() < 0.0
        if is_byte_scaled:
            tensor = tensor / 255.0
        return tensor, is_byte_scaled, is_normalized

    raise TypeError(f"Unsupported Pi05 image type: {type(value)}")


def _resize_with_pad_image_tensor(
    tensor: torch.Tensor,
    size: tuple[int, int],
    *,
    round_to_uint8: bool = False,
    pad_value: float = 0.0,
) -> torch.Tensor:
    height, width = size
    if tensor.shape[-2:] == (height, width):
        return tensor
    _, cur_height, cur_width = tensor.shape
    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)
    tensor = F.interpolate(
        tensor[None],
        size=(resized_height, resized_width),
        mode="bilinear",
        align_corners=False,
    )[0]
    if round_to_uint8:
        # openpi rounds resized byte images before mapping them to [-1, 1]
        tensor = torch.round(tensor * 255.0).clamp_(0.0, 255.0) / 255.0
    pad_h0, rem_h = divmod(height - resized_height, 2)
    pad_w0, rem_w = divmod(width - resized_width, 2)
    return F.pad(
        tensor,
        (pad_w0, pad_w0 + rem_w, pad_h0, pad_h0 + rem_h),
        mode="constant",
        value=pad_value,
    )


def _preprocess_image(value: Any, size: tuple[int, int]) -> torch.Tensor:
    tensor, is_byte_scaled, is_normalized = _tensor_from_image(value)
    tensor = _resize_with_pad_image_tensor(
        tensor,
        size,
        round_to_uint8=is_byte_scaled,
        pad_value=-1.0 if is_normalized else 0.0,
    )
    if is_normalized:
        return tensor.clamp_(-1.0, 1.0)
    return tensor * 2.0 - 1.0


class Pi05Preprocessor:
    def __init__(
        self, config: Pi05PipelineConfig, image_device: torch.device | None = None
    ):
        self.config = config
        self.image_device = None
        if (
            image_device is not None
            and image_device.type == "cuda"
            and torch.version.hip is None
        ):
            from sglang.kernels.ops.mm.process.resize import (
                torch_float_resize_supported,
            )

            if torch_float_resize_supported():
                self.image_device = image_device
        self.tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name)
        self.tokenizer.padding_side = "right"

    def _tokenize(self, prompt: list[str], state: torch.Tensor | None):
        if state is None:
            state_for_prompt = torch.zeros(1, 0, dtype=torch.float32)
        else:
            state_for_prompt = state.detach().cpu().to(torch.float32)
        bins = np.linspace(-1, 1, 256 + 1)[:-1]
        state_np = state_for_prompt.numpy()
        discretized = np.digitize(state_np, bins=bins) - 1
        full_prompts = []
        for idx, task in enumerate(prompt):
            cleaned = task.strip().replace("_", " ").replace("\n", " ")
            state_str = " ".join(map(str, discretized[idx]))
            full_prompts.append(f"Task: {cleaned}, State: {state_str};\nAction: ")

        encoded = self.tokenizer(
            full_prompts,
            max_length=self.config.max_token_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return encoded["input_ids"].to(torch.long), encoded["attention_mask"].to(
            torch.bool
        )

    @property
    def _active_image_device(self) -> torch.device | None:
        if envs.SGLANG_FORCE_CPU_IMAGE_PREPROCESSING.get():
            return None
        return self.image_device

    def prepare_batch_images(
        self, observations: list[dict[str, Any]]
    ) -> list[dict[str, torch.Tensor]] | None:
        device = self._active_image_device
        if device is None:
            return None

        groups = {}
        for index, observation in enumerate(observations):
            images = observation.get("images") or {}
            masks = observation.get("image_masks") or {}
            for key in observation.get("camera_order") or self.config.image_keys:
                image = images.get(key)
                if (
                    isinstance(image, np.ndarray)
                    and image.dtype == np.uint8
                    and image.ndim == 3
                    and image.shape[-1] == 3
                    # The scalar preprocessor interprets ambiguous arrays as CHW.
                    and image.shape[0] not in (1, 3, 4)
                    and min(image.shape) > 0
                    and masks.get(key, True)
                ):
                    groups.setdefault(image.shape, []).append((index, key, image))

        height, width = self.config.image_size
        prepared = [{} for _ in observations]
        for shape, entries in groups.items():
            src_h, src_w, _ = shape
            ratio = max(src_w / width, src_h / height)
            resized_h, resized_w = int(src_h / ratio), int(src_w / ratio)
            if min(resized_h, resized_w) == 0:
                continue  # Preserve the scalar interpolation error.
            top, extra_h = divmod(height - resized_h, 2)
            left, extra_w = divmod(width - resized_w, 2)
            if len(entries) == 1:
                host = torch.from_numpy(np.ascontiguousarray(entries[0][2])).unsqueeze(
                    0
                )
            else:
                host = torch.empty(
                    (len(entries), *shape),
                    dtype=torch.uint8,
                    device="cpu",
                    pin_memory=True,
                )
                np.stack([image for _, _, image in entries], out=host.numpy())
            pixels = get_kernel("mm.resize_rgb")(
                host.to(device, non_blocking=True),
                resized_h,
                resized_w,
                filter="bilinear",
                reference="torch_float",
                padding=(left, left + extra_w, top, top + extra_h),
                round_output_to_uint8_grid=True,
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
            ).permute(0, 3, 1, 2)
            for (index, key, _), image in zip(entries, pixels.unbind(0), strict=True):
                prepared[index][key] = image
        return prepared

    def __call__(
        self,
        raw_observation: dict[str, Any],
        *,
        prepared_images: dict[str, torch.Tensor] | None = None,
    ) -> VLAObservationBatch:
        prompt_value = raw_observation.get("prompt", "")
        if isinstance(prompt_value, list):
            prompt = [str(x) for x in prompt_value]
        else:
            prompt = [str(prompt_value)]
        if len(prompt) != 1:
            raise ValueError("Pi05 v1 expects one prompt per action request")

        raw_images = raw_observation.get("images") or {}
        image_masks_in = raw_observation.get("image_masks") or {}
        camera_order = tuple(
            raw_observation.get("camera_order") or self.config.image_keys
        )

        device = self._active_image_device
        if prepared_images is None:
            prepared = self.prepare_batch_images([raw_observation])
            prepared_images = prepared[0] if prepared is not None else {}
        images: dict[str, torch.Tensor] = {}
        image_masks: dict[str, torch.Tensor] = {}
        for key in camera_order:
            value = raw_images.get(key)
            is_present = value is not None and bool(image_masks_in.get(key, True))
            if key in prepared_images:
                image = prepared_images[key]
            elif is_present:
                image = _preprocess_image(value, self.config.image_size).to(device)
            else:
                image = torch.full(
                    (3, *self.config.image_size),
                    -1.0,
                    dtype=torch.float32,
                    device=device,
                )
            images[key] = image.unsqueeze(0)
            image_masks[key] = torch.tensor([is_present], dtype=torch.bool)

        state = raw_observation.get("state")
        state_tensor = None
        if state is not None:
            state_tensor = torch.as_tensor(state, dtype=torch.float32)
            if state_tensor.ndim == 1:
                state_tensor = state_tensor.unsqueeze(0)
            if state_tensor.shape[0] != 1:
                raise ValueError("Pi05 v1 expects one state vector per request")
            if state_tensor.shape[-1] > self.config.state_dim:
                raise ValueError(
                    f"Pi05 state dim must be <= {self.config.state_dim}, "
                    f"got {state_tensor.shape[-1]}"
                )

        noise = raw_observation.get("noise")
        noise_tensor = None
        if noise is not None:
            noise_tensor = torch.as_tensor(noise, dtype=torch.float32)
            if noise_tensor.ndim == 2:
                noise_tensor = noise_tensor.unsqueeze(0)
            expected = (1, self.config.action_horizon, self.config.action_dim)
            if tuple(noise_tensor.shape) != expected:
                raise ValueError(
                    f"Pi05 noise must have shape {expected}, "
                    f"got {tuple(noise_tensor.shape)}"
                )

        tokens = raw_observation.get("tokens")
        if tokens is None:
            tokens = raw_observation.get("tokenized_prompt")
        token_masks = raw_observation.get("token_masks")
        if token_masks is None:
            token_masks = raw_observation.get("tokenized_prompt_mask")
        if tokens is not None:
            tokens_tensor = torch.as_tensor(tokens, dtype=torch.long)
            if tokens_tensor.ndim == 1:
                tokens_tensor = tokens_tensor.unsqueeze(0)
            if token_masks is None:
                token_masks_tensor = tokens_tensor != self.tokenizer.pad_token_id
            else:
                token_masks_tensor = torch.as_tensor(token_masks, dtype=torch.bool)
                if token_masks_tensor.ndim == 1:
                    token_masks_tensor = token_masks_tensor.unsqueeze(0)
        else:
            tokens_tensor, token_masks_tensor = self._tokenize(prompt, state_tensor)

        return VLAObservationBatch(
            prompt=prompt,
            images=images,
            image_masks=image_masks,
            state=state_tensor,
            noise=noise_tensor,
            tokens=tokens_tensor,
            token_masks=token_masks_tensor,
            batch_size=1,
            metadata={"camera_order": camera_order},
        )
