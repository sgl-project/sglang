# SPDX-License-Identifier: Apache-2.0
"""SANA-Robot-AR stage: camera frames, state and instruction of a robot -> its next actions."""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from sglang.multimodal_gen.configs.pipeline_configs.sana_robot import (
    SanaRobotPipelineConfig,
)
from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.models.dits.sana_robot import (
    SanaRobotTransformer,
    WindowGeometry,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.vla import (
    vla_options,
    vla_state,
    vla_timings,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.vla.sana_robot_session import (
    ChunkSession,
    SanaRobotEpisode,
    ViewStream,
)

ROBOT_DIM = 80
MAX_TEXT_TOKENS = 300
MAX_SESSIONS = 32
MAX_PROMPTS = 64
VAE_SPATIAL_STRIDE = 32
ACTION_MODE_TEXT = {
    "robot_base_eef": (
        "robot_base_eef; end-effector targets are absolute future poses expressed in the robot base frame, "
        "joint targets are absolute future targets, and gripper targets are absolute future targets"
    ),
    "joint_only": (
        "joint_only; joint and gripper targets are absolute future targets and no end-effector action is supervised"
    ),
}


def prompt_line(name: str, value: str) -> str:
    return f"{name}: {str(value).strip().rstrip('.')}."


def build_prompts(
    embodiment: str, action_mode: str, view_descriptions, instruction: str | None
) -> tuple[str, ...]:
    """The prompts of every camera and of the robot rows; without an instruction the unconditional ones."""
    common = (
        prompt_line("Embodiment Type", embodiment),
        prompt_line("Action Mode", ACTION_MODE_TEXT[action_mode]),
    )
    task = (prompt_line("Instruction", instruction),) if instruction else ()
    views = tuple(
        "\n".join((*common, prompt_line("Observation View", description), *task))
        for description in view_descriptions
    )
    return (*views, "\n".join((*common, *task)))


def camera_frames(value: Any, size: tuple[int, int], resize: str) -> torch.Tensor:
    """Frames [T, H, W, 3], uint8 or floats in [0, 1], -> [3, T, h, w] in [-1, 1] at the view size: scaled
    until they cover it and cut at the centre (``crop``) or stretched to it, then rounded to bytes."""
    array = np.asarray(value)
    if array.ndim == 3:
        array = array[None]
    if array.ndim != 4 or array.shape[-1] != 3:
        raise ValueError(f"camera frames must be [T, H, W, 3], got {array.shape}")
    video = torch.from_numpy(np.ascontiguousarray(array)).permute(0, 3, 1, 2)
    video = (
        video.float().div(255)
        if video.dtype == torch.uint8
        else video.float().clamp(0, 1)
    )
    height, width = video.shape[-2:]
    target_height, target_width = size
    if (height, width) != (target_height, target_width):
        if resize == "stretch":
            scaled = (target_height, target_width)
        elif target_height / height > target_width / width:
            scaled = (target_height, round(width * (target_height / height)))
        else:
            scaled = (round(height * (target_width / width)), target_width)
        video = F.interpolate(video, size=scaled, mode="bilinear", align_corners=False)
        top = int(round(scaled[0] - target_height) / 2.0)
        left = int(round(scaled[1] - target_width) / 2.0)
        video = video[..., top : top + target_height, left : left + target_width]
    video = video.mul(255).round().clamp(0, 255).div(127.5).sub(1.0)
    return video.permute(1, 0, 2, 3).contiguous()


def normalized_state(values: Any, slots, normalization: dict, device) -> torch.Tensor:
    """A state vector in the release's slot order -> the normalized robot row [1, 80], ``(value - center) /
    scale`` on the normalized slots and zero outside the state's slots."""
    values = torch.as_tensor(np.asarray(values, dtype=np.float32)).reshape(-1)
    slots = list(slots)
    if values.numel() != len(slots):
        raise ValueError(f"state must hold {len(slots)} values, got {values.numel()}")
    center, scale, mask = (
        normalization[name].to(device) for name in ("center", "scale", "mask")
    )
    row = torch.zeros(1, ROBOT_DIM, device=device)
    row[0, slots] = values.to(device)
    used = torch.zeros(1, ROBOT_DIM, dtype=torch.bool, device=device)
    used[:, slots] = True
    normalized = torch.where(mask, (row - center) / scale, row)
    return torch.where(used, normalized, torch.zeros_like(row))


def restored_actions(rows: torch.Tensor, slots, normalization: dict) -> np.ndarray:
    """Normalized robot rows [n, 80] -> the release's action vectors [n, len(slots)]."""
    rows = rows.float()
    center, scale, mask = (
        normalization[name].to(rows.device) for name in ("center", "scale", "mask")
    )
    restored = torch.where(mask, rows * scale + center, rows)
    return restored[:, list(slots)].cpu().numpy()


def load_normalization(path: Path) -> dict[str, torch.Tensor]:
    content = json.loads(Path(path).read_text())
    return {
        name: torch.tensor(
            content[name], dtype=torch.bool if name == "mask" else torch.float32
        )
        for name in ("center", "scale", "mask")
    }


class SanaRobotPolicyStage(PipelineStage):
    """Runs the episodes of the robots that call the server, one session per ``session_id``."""

    def __init__(
        self,
        *,
        config: SanaRobotPipelineConfig,
        transformer: SanaRobotTransformer,
        vae: torch.nn.Module,
        text_encoder: torch.nn.Module,
        tokenizer: Any,
        release: Path,
    ) -> None:
        super().__init__()
        self.config = config
        self.transformer = transformer
        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.tokenizer.padding_side = "right"
        self._normalization = load_normalization(Path(release) / "normalization.json")
        recipe = config.recipe
        self.geometry = WindowGeometry(
            [
                (h // VAE_SPATIAL_STRIDE, w // VAE_SPATIAL_STRIDE)
                for (h, w) in recipe.view_sizes
            ],
            config.view_slots,
            config.fps,
            recipe.video_frame_stride,
        )
        self._sessions: OrderedDict[str, SanaRobotEpisode] = OrderedDict()
        self._prompts: OrderedDict[str | None, list[torch.Tensor]] = OrderedDict()

    @property
    def device(self) -> torch.device:
        return get_local_torch_device()

    def component_uses(self, server_args, stage_name=None):
        stage = self._component_stage_name(stage_name)
        return [
            ComponentUse(stage, name, keep_ready_after_request=True)
            for name in ("text_encoder", "vae", "transformer")
        ]

    def _masks(self) -> tuple[torch.Tensor, torch.Tensor]:
        device, config = self.device, self.config
        state_mask = torch.zeros(1, ROBOT_DIM, dtype=torch.bool, device=device)
        state_mask[:, list(config.state_slots)] = True
        action_mask = torch.zeros(
            1, config.recipe.chunk_size, ROBOT_DIM, dtype=torch.bool, device=device
        )
        action_mask[:, :, list(config.action_slots)] = True
        return state_mask, action_mask

    @torch.no_grad()
    def prompt_text(self, instruction: str | None) -> list[torch.Tensor]:
        """The projected text of every prompt group of an instruction, encoded once."""
        if instruction in self._prompts:
            self._prompts.move_to_end(instruction)
            return self._prompts[instruction]
        config = self.config
        prompts = build_prompts(
            config.embodiment, config.action_mode, config.view_descriptions, instruction
        )
        embeddings = torch.zeros(
            1,
            len(prompts),
            MAX_TEXT_TOKENS,
            config.dit_config.arch_config.caption_channels,
            device=self.device,
        )
        mask = torch.zeros(
            1, len(prompts), MAX_TEXT_TOKENS, dtype=torch.long, device=self.device
        )
        # One prompt at a time, on its real tokens: the encoder runs no padding mask.
        with self.use_declared_component(
            component_name="text_encoder", module=self.text_encoder
        ) as encoder:
            for group, prompt in enumerate(prompts):
                tokens = self.tokenizer(
                    prompt,
                    max_length=MAX_TEXT_TOKENS,
                    truncation=True,
                    return_tensors="pt",
                )
                input_ids = tokens.input_ids.to(self.device)
                hidden = encoder(input_ids=input_ids).last_hidden_state
                embeddings[0, group, : input_ids.shape[1]] = hidden[0].float()
                mask[0, group, : input_ids.shape[1]] = 1
        text = self.transformer.embed_text(embeddings, mask)
        self._prompts[instruction] = text
        while len(self._prompts) > MAX_PROMPTS:
            self._prompts.popitem(last=False)
        return text

    def _texts(
        self, instruction: str, guidance_scale: float
    ) -> list[list[torch.Tensor]]:
        texts = [self.prompt_text(instruction)]
        if guidance_scale != 1.0:
            texts.append(self.prompt_text(None))
        return texts

    @torch.no_grad()
    def encode_frames(self, frames: torch.Tensor, cache: dict | None) -> torch.Tensor:
        """Frames [V, 3, T, H, W] in [-1, 1] -> normalized latents [V, C, T', h, w], continuing ``cache``."""
        vae = self.vae
        dtype = next(vae.parameters()).dtype
        moments = vae.encode_chunk(
            frames.to(self.device, dtype), {} if cache is None else cache
        )
        channels = vae.latents_mean.shape[0]
        mean = vae.latents_mean.view(1, -1, 1, 1, 1).to(dtype)
        std = vae.latents_std.view(1, -1, 1, 1, 1).to(dtype)
        # The LTX-2 configs carry no scaling factor or 0, which means none.
        scaling = (
            getattr(self.config.vae_config.arch_config, "scaling_factor", None) or 1.0
        )
        return ((moments[:, :channels] - mean) * scaling / std).float()

    def new_episode(
        self,
        *,
        instruction: str,
        guidance_scale: float,
        seed: int,
        steps: int | None = None,
    ) -> SanaRobotEpisode:
        recipe = self.config.recipe
        session = ChunkSession(
            self.transformer,
            self._texts(instruction, guidance_scale),
            self.geometry,
            steps or recipe.num_inference_steps,
            recipe.video_flow_shift,
            recipe.action_flow_shift,
            guidance_scale,
        )
        session.instruction = instruction
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        return SanaRobotEpisode(
            session, ViewStream(self.encode_frames), recipe.n_action_steps, generator
        )

    def _episode(
        self, batch: Req, observation: dict, instruction: str, guidance_scale: float
    ) -> SanaRobotEpisode:
        session_id = observation.get("session_id")
        episode = None if session_id is None else self._sessions.get(str(session_id))
        steps = int(
            batch.num_inference_steps or self.config.default_num_inference_steps
        )
        if episode is None:
            seed = batch.seed[0] if isinstance(batch.seed, list) else batch.seed
            episode = self.new_episode(
                instruction=instruction,
                guidance_scale=guidance_scale,
                seed=seed,
                steps=steps,
            )
            if session_id is not None:
                self._sessions[str(session_id)] = episode
        else:
            # The memory under the unconditional prompt exists only when guidance was on from the start.
            if (episode.session.video_cfg_scale, episode.session.steps) != (
                guidance_scale,
                steps,
            ):
                raise ValueError(
                    "num_inference_steps and guidance_scale are fixed when a session starts; "
                    "use a new session_id to change them"
                )
            self._sessions.move_to_end(str(session_id))
            if instruction != episode.session.instruction:
                episode.session.set_prompt(self._texts(instruction, guidance_scale))
                episode.session.instruction = instruction
        while len(self._sessions) > MAX_SESSIONS:
            self._sessions.popitem(last=False)
        return episode

    def _frames(self, images: dict, episode: SanaRobotEpisode) -> list[torch.Tensor]:
        config = self.config
        frames = []
        for key, size in zip(config.image_keys, config.recipe.view_sizes):
            if images.get(key) is None:
                raise ValueError(f"missing camera {key!r}")
            frames.append(
                camera_frames(images[key], size, config.resize).to(self.device)
            )
        expected = episode.frames_per_call
        counts = {clip.shape[1] for clip in frames}
        if counts != {expected}:
            raise ValueError(
                f"this call of the session needs {expected} frame(s) per camera "
                f"(the first call one, later ones the frames of every "
                f"{config.recipe.video_frame_stride}th control step since the last call), got {sorted(counts)}"
            )
        return frames

    def _step(self, episode: SanaRobotEpisode, images: dict, state: Any) -> np.ndarray:
        state_mask, action_mask = self._masks()
        frames = self._frames(images, episode)
        row = normalized_state(
            state, self.config.state_slots, self._normalization, self.device
        )
        with (
            self.use_declared_component(component_name="vae", module=self.vae),
            self.use_declared_component(
                component_name="transformer", module=self.transformer
            ),
        ):
            rows = episode.step(frames, row, state_mask, action_mask)
        return restored_actions(rows, self.config.action_slots, self._normalization)

    def _warmup(self) -> np.ndarray:
        """One episode of two calls on blank frames, so that every kernel runs once before the first request."""
        config = self.config
        episode = self.new_episode(
            instruction="warmup", guidance_scale=config.guidance_scale, seed=0
        )
        state = np.zeros(len(config.state_slots), dtype=np.float32)
        actions = None
        for frames in (1, episode.n_action_steps // episode.video_frame_stride):
            images = {
                key: np.zeros((frames, *size, 3), dtype=np.uint8)
                for key, size in zip(config.image_keys, config.recipe.view_sizes)
            }
            actions = self._step(episode, images, state)
        return actions

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        start = time.perf_counter()
        state = vla_state(batch)
        observation = dict(state.get("observation") or {})
        timings = vla_timings(batch)
        if batch.is_warmup:
            actions = self._warmup()
        else:
            options = vla_options(batch)
            scale = options.get("guidance_scale")
            guidance_scale = (
                self.config.guidance_scale if scale is None else float(scale)
            )
            instruction = str(observation.get("prompt") or batch.prompt or "")
            episode = self._episode(batch, observation, instruction, guidance_scale)
            actions = self._step(
                episode, observation.get("images") or {}, observation.get("state")
            )
        # The shared postprocess expects a leading batch dimension.
        state["actions"] = actions[None]
        timings["policy_ms"] = (time.perf_counter() - start) * 1000
        return batch
