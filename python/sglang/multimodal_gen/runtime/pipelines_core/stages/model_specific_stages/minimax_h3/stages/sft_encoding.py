# SPDX-License-Identifier: Apache-2.0
"""Encoder-only stages for supervised fine-tuning on MiniMax H3.

A stage deployment places these in encoder pools; the serving pipeline never
registers them. Each returns one named tree under ``batch.extra`` for
``EncodingClient`` to export.
"""

from __future__ import annotations

import json
import subprocess

import numpy as np
import torch

from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.condition_encoding import (
    ConditionEncodingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
    MINIMAX_H3_SFT_TARGET_CLIP_EXTRA_KEY,
    MINIMAX_H3_SFT_TARGET_EXTRA_KEY,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.reference_encoding import (
    minimax_h3_encode_reference_audio_rows,
    minimax_h3_encode_reference_video_rows,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.resolved_plan import (
    MiniMaxH3ResolvedPlan,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.text_encoding import (
    MiniMaxH3TextEncodingStage,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs


class MiniMaxH3SftTextEncodingStage(MiniMaxH3TextEncodingStage):
    """The text payload a t2va request's prompt gets, from the prompt alone."""

    @torch.no_grad()
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        # a t2va plan without materials takes the serving stage's text-only encode
        plan = MiniMaxH3ResolvedPlan(
            task="t2va",
            prompt=batch.prompt,
            seed=None,
            materials=(),
            encoders={},
            branches=(),
            default_flow_shift=None,
            default_audio_flow_shift=None,
            flow_shift=None,
            audio_flow_shift=None,
            shape={},
            condition_mask={},
        )
        self._encode_from_plan(batch, plan, pipeline_config=server_args.pipeline_config)
        self._publish_native_text_conditioning(batch)
        return batch


def _assert_upright_stored_size(path: str, *, width: int, height: int) -> None:
    """A byte count alone cannot tell 64x32 from 32x64, nor a rotated or anamorphic file."""
    entries = "stream=width,height,sample_aspect_ratio:stream_side_data=rotation"
    command = ["ffprobe", "-v", "error", "-select_streams", "V:0", "-of", "json"]
    command += ["-show_entries", entries, path]
    probed = subprocess.run(command, capture_output=True)
    if probed.returncode:
        raise ValueError(f"ffprobe failed on {path}: {probed.stderr.decode()[:200]}")
    streams = json.loads(probed.stdout)["streams"]
    if not streams:
        raise ValueError(f"{path} has no video stream")
    stream = streams[0]
    if (stream["width"], stream["height"]) != (width, height):
        raise ValueError(
            f"{path} is {stream['width']}x{stream['height']}, not the requested "
            f"{width}x{height}; resize it offline"
        )
    rotations = [
        side["rotation"]
        for side in stream.get("side_data_list", [])
        if "rotation" in side
    ]
    if any(rotation % 360 for rotation in rotations):
        raise ValueError(f"{path} carries a display rotation; re-encode it upright")
    # "0:1" and "N/A" mean unknown
    numerator, _, denominator = stream.get("sample_aspect_ratio", "1:1").partition(":")
    if numerator.isdigit() and denominator.isdigit() and int(numerator) > 0:
        if round(width * int(numerator) / int(denominator)) != width:
            raise ValueError(
                f"{path} has non-square pixels; resample it to square pixels offline"
            )


def _decode_leading_frames(
    path: str, *, num_frames: int, width: int, height: int
) -> np.ndarray:
    """The first ``num_frames`` frames as stored, [T, H, W, 3] uint8: no rate conversion, no scaling."""
    _assert_upright_stored_size(path, width=width, height=height)
    window = f"trim=start_frame=0:end_frame={num_frames},setpts=PTS-STARTPTS"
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
    frames = np.frombuffer(decoded.stdout, dtype=np.uint8)
    return frames.reshape(num_frames, height, width, 3).copy()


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
        frames = _decode_leading_frames(
            clip["path"],
            num_frames=clip["num_frames"],
            width=clip["width"],
            height=clip["height"],
        )
        with self.use_declared_component(
            component_name="video_vae", module=self.video_vae
        ) as video_vae:
            rows, latent_t, latent_h, latent_w = minimax_h3_encode_reference_video_rows(
                video_vae, frames, self.video_vae_arch_config
            )
        target = {
            "target_visual_rows": rows,
            "target_latent_t": latent_t,
            "target_latent_h": latent_h,
            "target_latent_w": latent_w,
        }
        if "audio" in clip:
            audio = clip["audio"]
            with self.use_declared_component(
                component_name="audio_vae", module=self.audio_vae
            ) as audio_vae:
                target["target_audio_payload"] = minimax_h3_encode_reference_audio_rows(
                    audio_vae,
                    clip["path"],
                    self.audio_vae_arch_config,
                    material_chain="audio",
                    max_duration_seconds=audio["max_duration_seconds"],
                    start_time_seconds=audio["start_time_seconds"],
                    source_sample_rate=audio["source_sample_rate"],
                )
        batch.extra[MINIMAX_H3_SFT_TARGET_EXTRA_KEY] = target
        return batch
