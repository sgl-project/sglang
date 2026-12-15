# SPDX-License-Identifier: Apache-2.0
"""Encoder-only stages for supervised fine-tuning on MiniMax H3.

A stage deployment places these in encoder pools; the serving pipeline never
registers them. Each returns one named tree under ``batch.extra`` for
``EncodingClient`` to export.
"""

from __future__ import annotations

import subprocess

import numpy as np
import torch

from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.condition_encoding import (
    ConditionEncodingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
    MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.presentation import (
    minimax_h3_text_only_ids,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.reference_encoding import (
    minimax_h3_encode_reference_audio_rows,
    minimax_h3_encode_reference_video_rows,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.text_encoding import (
    MiniMaxH3TextEncodingStage,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs

MINIMAX_H3_SFT_TEXT_ENCODE_STAGE_NAME = "minimax_h3_sft_text_encode"
MINIMAX_H3_SFT_TARGET_ENCODE_STAGE_NAME = "minimax_h3_sft_target_encode"
# request: {"path", "start_frame", "num_frames", "frame_stride", "width", "height"}
# plus, for a clip with a soundtrack, "audio": the keyword arguments of
# minimax_h3_encode_reference_audio_rows after its arch config
MINIMAX_H3_SFT_TARGET_CLIP_EXTRA_KEY = "minimax_h3_sft_target_clip"
MINIMAX_H3_SFT_TARGET_EXTRA_KEY = "minimax_h3_sft_target"


class MiniMaxH3SftTextEncodingStage(MiniMaxH3TextEncodingStage):
    """The text payload a t2va request's prompt gets, without the request plan."""

    @torch.no_grad()
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        self._begin_text_encoder_use(0)
        with set_forward_context(current_timestep=0, attn_metadata=None):
            text_ids = minimax_h3_text_only_ids(self.tokenizer, batch.prompt)
            hidden_states = self.text_encoder.encode_ids(text_ids)
        text_len = int(text_ids.shape[0])
        batch.extra[MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY] = {
            "positive": {
                "hidden_states": hidden_states,
                "text_len": text_len,
                "text_token_tags": torch.ones(text_len, dtype=torch.long),
            }
        }
        self._publish_native_text_conditioning(batch)
        return batch


def _decode_frame_window(
    path: str, *, start_frame: int, num_frames: int, width: int, height: int
) -> np.ndarray:
    """Frames ``[start_frame, start_frame + num_frames)`` as stored, [T, H, W, 3] uint8.

    No rate conversion and no scaling: a training target is cut and sized
    offline, and resampling it here would move the pixels its latents are
    trained against.
    """
    window = (
        f"trim=start_frame={start_frame}:end_frame={start_frame + num_frames},"
        "setpts=PTS-STARTPTS"
    )
    command = ["ffmpeg", "-v", "error", "-i", path, "-map", "0:V:0", "-an"]
    command += ["-vf", window, "-fps_mode", "passthrough"]
    command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    decoded = subprocess.run(command, capture_output=True)
    if decoded.returncode:
        raise ValueError(f"ffmpeg failed on {path}: {decoded.stderr.decode()[:200]}")
    if len(decoded.stdout) != num_frames * height * width * 3:
        raise ValueError(
            f"{path}: ffmpeg returned {len(decoded.stdout)} bytes, "
            f"not {num_frames} {width}x{height} rgb24 frames"
        )
    return np.frombuffer(decoded.stdout, dtype=np.uint8).reshape(
        num_frames, height, width, 3
    )


class MiniMaxH3SftTargetEncodingStage(ConditionEncodingStage):
    """A target clip's video rows and, when it has one, its soundtrack's rows."""

    def __init__(
        self, video_vae, audio_vae, video_vae_arch_config, audio_vae_arch_config
    ) -> None:
        super().__init__()
        self.video_vae = video_vae
        self.audio_vae = audio_vae
        self.video_vae_arch_config = video_vae_arch_config
        self.audio_vae_arch_config = audio_vae_arch_config

    @property
    def role_affinity(self) -> RoleType:
        return RoleType.ENCODER

    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]:
        stage_name = self._component_stage_name(stage_name)
        return [
            ComponentUse(stage_name, "video_vae"),
            ComponentUse(stage_name, "audio_vae"),
        ]

    @torch.no_grad()
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        clip = batch.extra[MINIMAX_H3_SFT_TARGET_CLIP_EXTRA_KEY]
        frames = _decode_frame_window(
            clip["path"],
            start_frame=clip["start_frame"],
            num_frames=clip["num_frames"],
            width=clip["width"],
            height=clip["height"],
        )[:: clip["frame_stride"]]
        rows, latent_t, latent_h, latent_w = minimax_h3_encode_reference_video_rows(
            self.video_vae, frames, self.video_vae_arch_config
        )
        target = {
            "target_visual_rows": rows,
            "target_latent_t": latent_t,
            "target_latent_h": latent_h,
            "target_latent_w": latent_w,
        }
        if "audio" in clip:
            target["target_audio_payload"] = minimax_h3_encode_reference_audio_rows(
                self.audio_vae,
                clip["path"],
                self.audio_vae_arch_config,
                **clip["audio"],
            )
        batch.extra[MINIMAX_H3_SFT_TARGET_EXTRA_KEY] = target
        return batch
