# SPDX-License-Identifier: Apache-2.0
"""VDN-H3 sampling params: the 8-NFE grid on the MiniMax-H3 request surface."""

from collections.abc import Mapping
from dataclasses import dataclass

from sglang.multimodal_gen.configs.sample.minimax_h3 import MiniMaxH3SamplingParams


@dataclass
class VDNH3SamplingParams(MiniMaxH3SamplingParams):
    """VDN-H3: nine sigma grid points, i.e. the eight distilled DiT forwards
    The turbo adapter is only valid at 8 NFE with video shift 12 / audio
    shift 3 (the defaults).

    ``ref2va`` is Ref2VA-like: the FL2VA weights read ordered image
    references zero-shot, so it admits image references only, encoded at the
    canvas short edge as the VDN-H3 reference recipe does."""

    num_inference_steps: int = 8
    reference_resize_mode: str = "canvas"

    def _validate(self) -> None:
        super()._validate()
        if self.num_inference_steps != 8:
            raise ValueError(
                "VDN-H3 is distilled for exactly eight inference steps (nine sigma "
                f"grid points); got num_inference_steps={self.num_inference_steps}. "
                "Use MiniMaxAI/MiniMax-H3 for other schedules."
            )
        task = None if self.task is None else self.task.strip().lower()
        if task is not None and task not in ("t2va", "fl2va", "ref2va"):
            raise ValueError(
                f"VDN-H3 serves t2va, fl2va and Ref2VA-like ref2va; got task={self.task!r}."
            )
        if task == "ref2va":
            self._validate_ref2va_like_conditions()

    def _validate_ref2va_like_conditions(self) -> None:
        for index, condition in enumerate(self.conditions or ()):
            if not isinstance(condition, Mapping):
                continue  # the canonical request validation reports the shape
            role = condition.get("role")
            cond_type = condition.get("type")
            if role != "reference" or cond_type != "image":
                raise ValueError(
                    f"conditions[{index}]: VDN-H3 Ref2VA-like accepts image "
                    f"references only (got role={role!r}, type={cond_type!r}); "
                    "audio/video references and keyframes need the trained "
                    "Ref2VA transformer (MiniMaxAI/MiniMax-H3 --model-variant "
                    "ref2va)."
                )


__all__ = ["VDNH3SamplingParams"]
