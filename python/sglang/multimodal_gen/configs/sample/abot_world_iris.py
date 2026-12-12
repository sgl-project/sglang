# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field

from sglang.multimodal_gen.configs.sample.wan import Wan2_2_TI2V_5B_SamplingParam


@dataclass
class IrisSamplingParams(Wan2_2_TI2V_5B_SamplingParam):
    """One string of simultaneous WASD/IJKL keys per 12 decoded frames."""

    action_sequence: list[str] = field(default_factory=lambda: [""])
    num_frames: int = 13
    fps: int = 12
    guidance_scale: float = 1.0
    num_inference_steps: int = 4
    supported_resolutions: list[tuple[int, int]] | None = None

    @classmethod
    def video_request_extra_fields(cls) -> frozenset[str]:
        return frozenset({"action_sequence"})

    def _adjust_visual_fields(self, server_args, pipeline_config):
        if not isinstance(self.action_sequence, list) or not self.action_sequence:
            raise ValueError("action_sequence must be a nonempty list of key strings")
        for keys in self.action_sequence:
            if not isinstance(keys, str) or set(keys) - set("WASDIJKL"):
                raise ValueError(f"Expected WASD/IJKL keys, got {keys!r}")
        frame_count = 1 + 12 * len(self.action_sequence)
        if (
            "num_frames" in getattr(self, "_explicit_fields", ())
            and self.num_frames != frame_count
        ):
            raise ValueError(
                f"Expected {frame_count} frames for {len(self.action_sequence)} action blocks"
            )
        self.num_frames = frame_count
        if self.guidance_scale != 1 or self.num_inference_steps != 4:
            raise ValueError("Iris requires guidance_scale=1 and num_inference_steps=4")
        super()._adjust_visual_fields(server_args, pipeline_config)
