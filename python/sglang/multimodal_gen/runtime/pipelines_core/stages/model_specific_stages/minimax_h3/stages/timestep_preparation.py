# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path

import torch

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    StageValidators as V,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    VerificationResult,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs

from ..constants import (
    MINIMAX_H3_ADALN_PREWARM_SIGMAS_EXTRA_KEY,
    MINIMAX_H3_SIGMAS_EXTRA_KEY,
)


class MiniMaxH3TimestepPreparationStage(PipelineStage):
    deduplicated_tensor_tree_output_fields = ("timesteps", "sigmas")
    deduplicated_extra_tensor_tree_output_keys = (
        MINIMAX_H3_SIGMAS_EXTRA_KEY,
        MINIMAX_H3_ADALN_PREWARM_SIGMAS_EXTRA_KEY,
    )

    def __init__(
        self,
        sigma_shift_scales=None,
        dmd_denoising_steps: tuple[int, ...] | None = None,
        pdd_heads: str | None = None,
        raw_sigmas: tuple[float, ...] | None = None,
    ) -> None:
        super().__init__()
        # Per-model sigma shift override (model_index.json "_minimax_h3" release
        # block, sigma_shift_scales): the schedule constants are a MODEL
        # serving contract — fl2va and ref2va use video 12 / audio 3 by default.
        self.sigma_shift_scales = sigma_shift_scales
        self.dmd_denoising_steps = dmd_denoising_steps
        self.raw_sigmas = raw_sigmas
        self._pdd_config = None
        self._pdd_image_sigmas: tuple[float, ...] | None = None
        # The pipeline resolves the release's fused heads; the env var serves
        # stages built without a pipeline.
        pdd_heads = pdd_heads or envs.SGLANG_DIFFUSION_MINIMAX_H3_PDD_HEADS
        if pdd_heads:
            from safetensors import safe_open

            from ..time_request import minimax_h3_image_pdd_grid

            self._pdd_config = json.loads(
                Path(pdd_heads).with_name("pdd_config.json").read_text()
            )
            with safe_open(pdd_heads, "pt") as f:
                steps = f.get_slice("video_out.weight").get_shape()[0]
            if self._pdd_config["num_inference_steps"] != steps:
                raise ValueError("MiniMax-H3 PDD config does not match the fused heads")
            sigma_max = float(self._pdd_config.get("sigma_max", 1.0))
            if not 0.0 < sigma_max <= 1.0:
                raise ValueError("MiniMax-H3 PDD sigma_max must be in (0, 1]")
            # An image release lists its distillation grid; a video release
            # derives it from num_inference_steps, the shifts and sigma_max.
            if "sigmas" in self._pdd_config:
                if "sigma_max" in self._pdd_config:
                    raise ValueError(
                        "MiniMax-H3 pdd_config.json takes sigmas or sigma_max, not both"
                    )
                self._pdd_image_sigmas = minimax_h3_image_pdd_grid(self._pdd_config)

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.resolved_plan import (
            minimax_h3_plan_from_batch,
        )

        plan = minimax_h3_plan_from_batch(batch)
        if plan is None:
            raise NotImplementedError(
                f"{self.__class__.__name__} is a MiniMax H3 contract stage "
                "and has no implementation yet."
            )
        if plan.output_modality == "image":
            from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.time_request import (
                minimax_h3_image_pdd_sigmas,
            )

            # Image releases are PDD checkpoints: the grid comes from their
            # pdd_config.json.
            if self._pdd_image_sigmas is None:
                raise ValueError(
                    "MiniMax H3 image serves PDD releases only: the fused heads' "
                    "pdd_config.json must list the sigma grid as sigmas"
                )
            sigmas = minimax_h3_image_pdd_sigmas(
                self._pdd_image_sigmas,
                task=plan.task,
                num_steps=batch.num_inference_steps,
                is_warmup=batch.is_warmup,
            )
            # No audio stream; the audio entry mirrors video so consumers that
            # expect both keys see equal-length plans.
            batch.extra[MINIMAX_H3_SIGMAS_EXTRA_KEY] = {
                "video": sigmas,
                "audio": sigmas,
            }
            if batch.is_warmup:
                batch.extra[MINIMAX_H3_SIGMAS_EXTRA_KEY]["full"] = (
                    minimax_h3_image_pdd_sigmas(
                        self._pdd_image_sigmas,
                        task=plan.task,
                        num_steps=len(self._pdd_image_sigmas) - 1,
                        is_warmup=False,
                    )
                )
        else:
            if self._pdd_config is not None and self._pdd_image_sigmas is not None:
                raise NotImplementedError(
                    "an explicit PDD sigma grid (pdd_config.json sigmas) is "
                    "supported for MiniMax H3 image releases only"
                )
            self._generate_sigmas_from_plan(batch, plan)
            self._apply_pdd_schedule(batch)
        self._truncate_rollout_schedule(batch)
        self._publish_native_timestep_state(batch)
        return batch

    def build_dedup_fingerprint(self, batch: Req, server_args: ServerArgs):
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.resolved_plan import (
            minimax_h3_plan_from_batch,
        )

        plan = minimax_h3_plan_from_batch(batch)
        if plan is None:
            raise NotImplementedError(
                f"{self.__class__.__name__} is a MiniMax H3 contract stage "
                "and has no implementation yet."
            )
        return (
            plan.task,
            batch.num_inference_steps,
            batch.is_warmup,
            plan.flow_shift,
            plan.audio_flow_shift,
            plan.default_flow_shift,
            plan.default_audio_flow_shift,
            self.freeze_for_dedup(self.sigma_shift_scales),
            batch.rollout_stop_step_index,
        )

    def _apply_pdd_schedule(self, batch: Req) -> None:
        if self._pdd_config is None:
            return
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.time_request import (
            minimax_h3_time_shift_sigmas,
        )

        config = self._pdd_config
        # Students trained on a grid ending at sigma_max < 1 (FastGen's
        # max_t) sample the [1, 0] grid scaled by it. The scale is shared by
        # every interval, so the fused heads' in-block weights are unchanged.
        sigma_max = float(config.get("sigma_max", 1.0))
        sigmas = batch.extra[MINIMAX_H3_SIGMAS_EXTRA_KEY]
        prewarm: dict[str, list[float]] = {}
        for modality in ("video", "audio"):
            full_expected = minimax_h3_time_shift_sigmas(
                num_steps=config["num_inference_steps"],
                shift_scale=config[f"{modality}_shift"],
            )
            expected = full_expected
            if batch.is_warmup:
                # Warmup may run fewer steps, but must use the same intervals
                # as serving rather than rescaling a shorter grid to [1, 0].
                expected = full_expected[: batch.num_inference_steps + 1]
                if batch.num_inference_steps < config["num_inference_steps"]:
                    prewarm[modality] = [sigma * sigma_max for sigma in full_expected]
            else:
                actual = sigmas[modality]
                if len(actual) != len(expected) or any(
                    not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-7)
                    for a, b in zip(actual, expected)
                ):
                    raise ValueError(
                        f"MiniMax-H3 PDD requires num_inference_steps="
                        f"{config['num_inference_steps']} and {modality} shift="
                        f"{config[f'{modality}_shift']} to match the fused heads"
                    )
            if batch.is_warmup or sigma_max != 1.0:
                sigmas[modality] = [sigma * sigma_max for sigma in expected]
        if prewarm:
            batch.extra[MINIMAX_H3_ADALN_PREWARM_SIGMAS_EXTRA_KEY] = prewarm

    @staticmethod
    def _truncate_rollout_schedule(batch: Req) -> None:
        from sglang.multimodal_gen.runtime.post_training.flow_rollout_controller import (
            truncate_rollout_sigmas,
        )

        stop_step_index = batch.rollout_stop_step_index
        if not batch.rollout or stop_step_index is None:
            return
        # TODO(rockdu): H3's denoise loop runs its own rollout state, not a
        # FlowRolloutController; the stage cuts both grids until it does.
        sigmas = batch.extra[MINIMAX_H3_SIGMAS_EXTRA_KEY]
        for modality in ("video", "audio"):
            sigmas[modality] = truncate_rollout_sigmas(
                sigmas[modality], stop_step_index=stop_step_index
            )

    @staticmethod
    def _publish_native_timestep_state(batch: Req) -> None:
        sigmas = batch.extra.get(MINIMAX_H3_SIGMAS_EXTRA_KEY)
        if not isinstance(sigmas, dict):
            raise ValueError("MiniMax H3 sigma schedules must be a mapping")
        video_sigmas = sigmas.get("video")
        audio_sigmas = sigmas.get("audio")
        if (
            not isinstance(video_sigmas, list)
            or not isinstance(audio_sigmas, list)
            or len(video_sigmas) != len(audio_sigmas)
            or len(video_sigmas) < 2
        ):
            raise ValueError(
                "MiniMax H3 video/audio sigma schedules must be equal-length lists"
            )
        batch.sigmas = list(video_sigmas)
        batch.timesteps = torch.tensor(
            [1.0 - float(sigma) for sigma in video_sigmas[:-1]],
            dtype=torch.float32,
        )

    def _generate_sigmas_from_plan(self, batch: Req, plan) -> None:
        """Generate the fixed per-modality float32 time-shift schedules."""
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.time_request import (
            minimax_h3_time_shift_sigmas,
        )

        if MINIMAX_H3_SIGMAS_EXTRA_KEY in batch.extra:
            return
        requested_num_steps = getattr(batch, "num_inference_steps", None)
        if requested_num_steps is None:
            sampling = getattr(batch, "sampling_params", None)
            requested_num_steps = getattr(sampling, "num_inference_steps", None)
        if requested_num_steps is None:
            requested_num_steps = 50
        if (
            isinstance(requested_num_steps, bool)
            or not isinstance(requested_num_steps, int)
            or requested_num_steps <= 0
        ):
            raise ValueError(
                "num_inference_steps must be a positive integer, got "
                f"{requested_num_steps!r}"
            )

        model_scales = self.sigma_shift_scales
        if model_scales is not None and not isinstance(model_scales, Mapping):
            raise ValueError("model sigma_shift_scales must be an object")

        def resolved_scale(
            *, modality: str, request_value, task_default: float
        ) -> float:
            value = request_value
            source = (
                f"request {'flow_shift' if modality == 'video' else 'audio_flow_shift'}"
            )
            if value is None and model_scales is not None:
                value = model_scales.get(modality)
                source = f"model sigma_shift_scales.{modality}"
            if value is None:
                value = task_default
                source = (
                    "task default "
                    f"{'flow_shift' if modality == 'video' else 'audio_flow_shift'}"
                )
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{source} must be a positive finite number")
            scale = float(value)
            if not math.isfinite(scale) or scale <= 0.0:
                raise ValueError(f"{source} must be a positive finite number")
            return scale

        scales = {
            "video": resolved_scale(
                modality="video",
                request_value=plan.flow_shift,
                task_default=plan.default_flow_shift,
            ),
            "audio": resolved_scale(
                modality="audio",
                request_value=plan.audio_flow_shift,
                task_default=plan.default_audio_flow_shift,
            ),
        }
        dmd_steps = self.dmd_denoising_steps
        raw_sigmas = self.raw_sigmas
        num_steps = requested_num_steps
        trained = dmd_steps if dmd_steps is not None else raw_sigmas
        if trained is not None and batch.is_warmup:
            # warmup truncates the trained rungs instead of rescaling a shorter grid
            num_steps = len(trained)
        sigmas: dict[str, list[float]] = {}
        prewarm: dict[str, list[float]] = {}
        full_serving_steps = len(trained) if trained is not None else 50
        for modality in ("video", "audio"):
            full_grid = minimax_h3_time_shift_sigmas(
                num_steps=num_steps,
                shift_scale=scales[modality],
                dmd_steps=dmd_steps,
                raw_sigmas=raw_sigmas,
            )
            if num_steps != requested_num_steps:
                sigmas[modality] = full_grid[: requested_num_steps + 1]
            else:
                sigmas[modality] = full_grid
            if batch.is_warmup and requested_num_steps < full_serving_steps:
                prewarm[modality] = (
                    full_grid
                    if num_steps == full_serving_steps
                    else minimax_h3_time_shift_sigmas(
                        num_steps=full_serving_steps,
                        shift_scale=scales[modality],
                        dmd_steps=dmd_steps,
                        raw_sigmas=raw_sigmas,
                    )
                )
        batch.extra[MINIMAX_H3_SIGMAS_EXTRA_KEY] = sigmas
        if prewarm:
            batch.extra[MINIMAX_H3_ADALN_PREWARM_SIGMAS_EXTRA_KEY] = prewarm

    def verify_input(self, batch: Req, server_args: ServerArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check(
            "num_inference_steps", batch.num_inference_steps, V.positive_int
        )
        result.add_check("timesteps", batch.timesteps, V.none_or_tensor)
        result.add_check("sigmas", batch.sigmas, V.none_or_list)
        return result

    def verify_output(self, batch: Req, server_args: ServerArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("timesteps", batch.timesteps, [V.is_tensor, V.with_dims(1)])
        result.add_check("sigmas", batch.sigmas, V.list_not_empty)
        result.add_check(
            MINIMAX_H3_SIGMAS_EXTRA_KEY,
            batch.extra.get(MINIMAX_H3_SIGMAS_EXTRA_KEY),
            lambda value: isinstance(value, Mapping),
        )
        return result


__all__ = ["MiniMaxH3TimestepPreparationStage"]
