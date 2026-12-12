# SPDX-License-Identifier: Apache-2.0
"""Observation and action transforms of the RDT2 inferencer."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor

# Appended to the chat template so the backbone is positioned to emit actions.
_ACTION_PROMPT = "<|im_start|>assistant\n<|quad_start|>"


def load_action_normalizer(path: Path, action_dim: int):
    """Return the action (scale, offset), each a [action_dim] FP32 tensor.

    Accepts JSON ``{"action": {"scale": [...], "offset": [...]}}`` or the
    release's LinearNormalizer ``.pt``, read with ``weights_only=True``.
    """
    if path.suffix == ".json":
        params = json.loads(path.read_bytes())["action"]
    else:
        # The .pt pickles a torch.nn.ParameterDict of tensors.
        with torch.serialization.safe_globals([torch.nn.ParameterDict]):
            params = torch.load(path, map_location="cpu", weights_only=True)["action"]
    scale, offset = (
        torch.as_tensor(params[k]).detach().to(torch.float32)
        for k in ("scale", "offset")
    )
    if (
        scale.shape != (action_dim,)
        or offset.shape != (action_dim,)
        or not (scale.isfinite().all() and offset.isfinite().all())
        or (scale == 0).any()
    ):
        raise ValueError(
            f"{path} must hold finite action scale and offset of shape ({action_dim},)"
        )
    return scale, offset


class RDT2Processor:
    def __init__(
        self,
        qwen_processor,
        *,
        image_keys: tuple[str, ...],
        state_dim: int,
        action_dim: int,
        normalizer: tuple[torch.Tensor, torch.Tensor] | None,
    ):
        self.qwen = qwen_processor
        self.image_keys = image_keys
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.normalizer = normalizer

    @classmethod
    def from_pretrained(cls, path: str, revision: str | None, **kwargs):
        # The fast (torchvision) image processor and left padding of
        # models/rdt_inferencer.py.
        processor = AutoProcessor.from_pretrained(
            path, revision=revision, padding_side="left", backend="torchvision"
        )
        return cls(processor, **kwargs)

    def __call__(self, observation: dict[str, Any]) -> dict[str, torch.Tensor]:
        return self.prepare(
            observation["images"], observation["state"], observation["prompt"]
        )

    def prepare(self, images: dict[str, Any], state, prompt: str):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected a nonempty RDT2 instruction")
        if set(images) != set(self.image_keys):
            raise ValueError(f"Expected RDT2 cameras {self.image_keys}")
        frames = [np.asarray(images[k]) for k in self.image_keys]
        if any(f.dtype != np.uint8 or f.ndim != 3 or f.shape[-1] != 3 for f in frames):
            raise ValueError("Expected HWC uint8 RGB frames")
        image = Image.fromarray(np.concatenate(frames, axis=1)).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": prompt}],
            }
        ]
        text = self.qwen.apply_chat_template(messages, add_generation_prompt=False)
        inputs = self.qwen(
            text=[text + _ACTION_PROMPT],
            images=[[image]],
            padding=True,
            return_tensors="pt",
        )
        state = torch.as_tensor(np.asarray(state, dtype=np.float32).copy())
        if state.shape != (self.state_dim,) or not state.isfinite().all():
            raise ValueError(f"Expected {self.state_dim} finite RDT2 state values")
        return {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "pixel_values": inputs["pixel_values"],
            "image_grid_thw": inputs["image_grid_thw"],
            "state": state[None],
        }

    def decode(self, actions: torch.Tensor) -> torch.Tensor:
        """Unnormalize FP32 action chunks on the CPU, as the release does."""
        actions = actions.detach().to(device="cpu", dtype=torch.float32)
        if actions.shape[-1] != self.action_dim or not actions.isfinite().all():
            raise ValueError(f"Expected finite RDT2 actions of width {self.action_dim}")
        if self.normalizer is None:
            return actions
        scale, offset = self.normalizer
        return (actions - offset) / scale


def collate_observations(observations: list[dict[str, torch.Tensor]]):
    """Stack same-length observations; the processor pads nothing for one prompt."""
    return {
        key: torch.cat([obs[key] for obs in observations]) for key in observations[0]
    }
