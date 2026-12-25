# SPDX-License-Identifier: Apache-2.0
"""Observation and action transforms for the two original Robbyant releases."""

from typing import Any

import numpy as np
import torch
from torchvision.transforms.v2 import Resize
from transformers import AutoProcessor
from transformers.image_processing_backends import PilBackend

from sglang.multimodal_gen.configs.pipeline_configs.lingbot_vla_v2 import (
    BASE_CAMERAS,
    QWEN3_VL_MODEL_ID,
    QWEN3_VL_REVISION,
    ROBOTWIN_CAMERAS,
)

# Source: Robbyant/lingbot-vla-v2 assets/norm_stats/robotwin.json and
# configs/robot_configs/robotwin.yaml. Values below are in wire order:
# left arm (6), left gripper, right arm (6), right gripper. The training
# recipe uses bounds_99_woclip for both state and action.
_CANONICAL_SLOTS = (0, 1, 2, 3, 4, 5, 28, 6, 7, 8, 9, 10, 11, 29)
_STATE_Q01 = (
    -1.0185421916961674,
    -0.0010411963462829688,
    -0.004309860050678266,
    -1.56473482670784,
    -0.6483812011957168,
    -2.224817314338684,
    -1e-10,
    -0.1715596118927003,
    -0.003369329285621614,
    -0.0018556645691394785,
    -1.6435380531311035,
    -1.022286941242218,
    -1.645177917861938,
    -1e-10,
)
_STATE_Q99 = (
    0.17221172838211007,
    2.601926616668701,
    2.4498462929427625,
    1.350190156364441,
    1.234490449047089,
    1.6001025575637815,
    0.99980000009996,
    0.9952441711425788,
    2.616768490922451,
    2.4511832739144563,
    1.2879834201812748,
    0.8739533764839176,
    2.26130517616272,
    0.99980000009996,
)
_ACTION_Q01 = (
    -1.0185421916961674,
    -0.0010411963462829688,
    -0.004309860050678266,
    -1.5662350454330445,
    -0.6512136519670486,
    -2.2326875198364258,
    -1e-10,
    -0.1715596118927003,
    -0.003369329285621614,
    -0.0018556645691394785,
    -1.6451744033813476,
    -1.0230259281158447,
    -1.6478794967651362,
    -1e-10,
)
_ACTION_Q99 = (
    0.17221172838211007,
    2.601926616668701,
    2.450952765509486,
    1.3516903750896456,
    1.2373228998184205,
    1.6001025575637815,
    0.99980000009996,
    0.9952441711425788,
    2.6186830965638164,
    2.453483357307315,
    1.2904379455566408,
    0.875431350231171,
    2.2640067550659193,
    0.99980000009996,
)


class LingBotVLA2Processor:
    def __init__(self, qwen_processor, *, robotwin: bool, image_size: int = 256):
        self.qwen = qwen_processor
        self.robotwin = robotwin
        self.image_keys = ROBOTWIN_CAMERAS if robotwin else BASE_CAMERAS
        self.resize = Resize((image_size, image_size))
        if robotwin:
            # Upstream reads JSON statistics as NumPy float64, applying the
            # transform before its final conversion back to model FP32.
            self.state_low = torch.tensor(_STATE_Q01, dtype=torch.float64)
            self.state_range = (
                torch.tensor(_STATE_Q99, dtype=torch.float64) - self.state_low + 1e-6
            )
            self.action_low = torch.tensor(_ACTION_Q01, dtype=torch.float64)
            self.action_range = (
                torch.tensor(_ACTION_Q99, dtype=torch.float64) - self.action_low + 1e-6
            )

    @classmethod
    def from_pretrained(cls, *, robotwin: bool, image_size: int = 256):
        return cls(
            AutoProcessor.from_pretrained(
                QWEN3_VL_MODEL_ID, revision=QWEN3_VL_REVISION
            ),
            robotwin=robotwin,
            image_size=image_size,
        )

    def __call__(self, observation):
        return self.prepare(
            observation["images"], observation["state"], observation["prompt"]
        )

    def _prepare_state(self, state) -> torch.Tensor:
        # RoboTwin normalizes raw joint positions before the model's FP32 cast.
        dtype = torch.float64 if self.robotwin else torch.float32
        value = torch.as_tensor(np.asarray(state).copy(), dtype=dtype)
        width = 14 if self.robotwin else 55
        if value.shape != (width,) or not value.isfinite().all():
            raise ValueError(
                f"Expected {width} finite LingBot-VLA-2.0 state coordinates"
            )
        if self.robotwin:
            canonical = torch.zeros(55, dtype=torch.float32)
            canonical[list(_CANONICAL_SLOTS)] = (
                (value - self.state_low) / self.state_range * 2 - 1
            ).float()
            return canonical
        return value

    def _prepare_frame(self, value: Any):
        frame = torch.as_tensor(np.asarray(value).copy())
        if frame.ndim != 3 or frame.shape[-1] != 3 or not frame.numel():
            raise ValueError("Expected a nonempty HWC RGB frame")
        # Request validation preserves byte images and normalized floats.
        normalized = frame.is_floating_point()
        frame = self.resize(frame.permute(2, 0, 1).float().contiguous())
        if normalized:
            frame = frame * 255
        # PIL needs byte RGB when interpolation produces fractional byte values.
        if normalized or isinstance(self.qwen.image_processor, PilBackend):
            frame = frame.round().clamp(0, 255).to(torch.uint8)
        features = self.qwen.image_processor(frame)
        pixels = torch.as_tensor(features["pixel_values"])
        grid = torch.as_tensor(features["image_grid_thw"], dtype=torch.long).reshape(3)
        # The slow Qwen processor returns numpy arrays. Upstream pads those
        # with zero; tensor output from the fast processor is padded with -1.
        pad_value = -1 if torch.is_tensor(features["pixel_values"]) else 0
        return pixels, grid, pad_value

    def prepare(
        self, images: dict[str, Any], state, prompt: str
    ) -> dict[str, torch.Tensor]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected a nonempty LingBot-VLA-2.0 prompt")
        if not images or images.keys() - set(self.image_keys):
            raise ValueError(f"Expected cameras from {self.image_keys}")
        if self.robotwin and set(images) != set(self.image_keys):
            raise ValueError(
                "The original RoboTwin deployment requires all three cameras"
            )
        frames = {name: self._prepare_frame(image) for name, image in images.items()}
        pixels, grid, pad_value = next(iter(frames.values()))
        pad = torch.full_like(pixels, pad_value)
        tokenized = self.qwen.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=False,
        )
        text = self.qwen.tokenizer(
            [tokenized],
            padding="max_length",
            padding_side="right",
            max_length=72,
            truncation=True,
            return_tensors="pt",
        )
        return {
            "state": self._prepare_state(state).unsqueeze(0),
            "images": torch.stack(
                [frames[k][0] if k in frames else pad for k in self.image_keys]
            ).unsqueeze(0),
            "image_grid_thw": torch.stack(
                [frames[k][1] if k in frames else grid for k in self.image_keys]
            ).unsqueeze(0),
            "img_masks": torch.tensor(
                [[k in frames for k in self.image_keys]], dtype=torch.bool
            ),
            "lang_tokens": text["input_ids"].long(),
            "lang_masks": text["attention_mask"].bool(),
        }

    def decode(self, actions: torch.Tensor) -> torch.Tensor:
        actions = actions.detach().to(device="cpu", dtype=torch.float32)
        if (
            actions.ndim not in (2, 3)
            or actions.shape[-2:] != (50, 55)
            or not actions.isfinite().all()
        ):
            raise ValueError("Expected finite canonical actions of shape [50, 55]")
        if self.robotwin:
            selected = actions[..., _CANONICAL_SLOTS]
            return (((selected + 1) / 2) * self.action_range + self.action_low).float()
        return actions
