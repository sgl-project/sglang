# SPDX-License-Identifier: Apache-2.0
"""UnifoLM-WMA-0 stages: observation -> conditioning -> joint denoising -> robot units."""

from __future__ import annotations

import base64
import io
import time

import numpy as np
from PIL import Image

from sglang.multimodal_gen.configs.pipeline_configs.unifolm_wma import UnifoLMWMAArch
from sglang.multimodal_gen.configs.sample.unifolm_wma import SIMULATION_MODE
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.models.vlas.unifolm_wma_policy import (
    UnifoLMWMAPolicyModel,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.vla import (
    synchronize_vla_action_tensor,
    vla_options,
    vla_state,
    vla_timings,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.vla.unifolm_wma.processor import UnifoLMWMAProcessor
from sglang.multimodal_gen.runtime.vla.unifolm_wma.sampler import sample_noise

# Keys of the per-request state shared by the stages below.
_INPUTS = "unifolm_wma_inputs"
_NOISE = "unifolm_wma_noise"
_CONDITIONING = "unifolm_wma_conditioning"
_SAMPLE = "unifolm_wma_sample"


def _png_images(video: np.ndarray) -> list[dict[str, str]]:
    """[T, H, W, 3] uint8 -> images in the form observation.video accepts."""
    images = []
    for frame in video:
        buffer = io.BytesIO()
        # A low level: these are 16 images per response, and speed matters more than size.
        Image.fromarray(frame).save(buffer, format="PNG", compress_level=1)
        images.append({"b64_json": base64.b64encode(buffer.getvalue()).decode()})
    return images


class UnifoLMWMAObservationStage(PipelineStage):
    """Observation of one request -> model inputs, on CPU."""

    def __init__(self, *, processor: UnifoLMWMAProcessor):
        super().__init__()
        self._processor = processor

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        start = time.perf_counter()
        state = vla_state(batch)
        state[_INPUTS] = self._processor.prepare(
            state["observation"],
            fps=batch.fps,
            simulate=batch.action_mode == SIMULATION_MODE,
        )
        vla_timings(batch)["observation_ms"] = (time.perf_counter() - start) * 1000
        return batch


class UnifoLMWMAConditioningStage(PipelineStage):
    """Model inputs -> everything the denoising steps share, and the request's noise."""

    def __init__(self, *, policy_model: UnifoLMWMAPolicyModel, arch: UnifoLMWMAArch):
        super().__init__()
        self._policy_model = policy_model
        self._arch = arch

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        start = time.perf_counter()
        state = vla_state(batch)
        # Drawn here because the image latent is sampled with the first part of it.
        noise = sample_noise(
            seed=batch.seed,
            num_inference_steps=batch.num_inference_steps,
            arch=self._arch,
        )
        conditioning = self._policy_model.encode_conditioning(
            state[_INPUTS], latent_noise=noise.latent
        )
        synchronize_vla_action_tensor(conditioning.image_latent)
        state[_NOISE] = noise
        state[_CONDITIONING] = conditioning
        vla_timings(batch)["conditioning_ms"] = (time.perf_counter() - start) * 1000
        return batch


class UnifoLMWMADenoisingStage(PipelineStage):
    """Noise -> normalized actions and states, denoised together with the video."""

    def __init__(self, *, policy_model: UnifoLMWMAPolicyModel):
        super().__init__()
        self._policy_model = policy_model

    @property
    def role_affinity(self) -> RoleType:
        return RoleType.DENOISER

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        start = time.perf_counter()
        state = vla_state(batch)
        sample = self._policy_model.sample(
            state.pop(_CONDITIONING),
            noise=state.pop(_NOISE),
            num_inference_steps=batch.num_inference_steps,
        )
        synchronize_vla_action_tensor(sample.states)
        state[_SAMPLE] = sample
        vla_timings(batch)["denoise_ms"] = (time.perf_counter() - start) * 1000
        return batch


class UnifoLMWMADecodingStage(PipelineStage):
    """Normalized actions and states -> robot units; the video, if asked for -> pixels."""

    def __init__(
        self, *, policy_model: UnifoLMWMAPolicyModel, processor: UnifoLMWMAProcessor
    ):
        super().__init__()
        self._policy_model = policy_model
        self._processor = processor

    @property
    def role_affinity(self) -> RoleType:
        return RoleType.DENOISER

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        state = vla_state(batch)
        robot = state.pop(_INPUTS).robot
        sample = state.pop(_SAMPLE)
        if batch.action_mode == SIMULATION_MODE:
            # As the model read them; its action head does not run.
            actions = state["observation"]["action"][None]
        else:
            actions = self._processor.decode_actions(
                sample.actions.cpu().numpy(), robot=robot
            )
        # The shared postprocess stage expects a leading batch dimension.
        state["actions"] = actions
        states = self._processor.decode_states(
            sample.states[0].cpu().numpy(), robot=robot
        )
        # That stage converts the actions only, not the extras.
        as_numpy = vla_options(batch)["output_format"] == "numpy"
        state["extras"] = {
            "embodiment_tag": robot.tag,
            "action_mode": batch.action_mode,
            "states": states if as_numpy else states.tolist(),
        }
        if batch.return_video:
            start = time.perf_counter()
            video = self._policy_model.decode_video(sample.video).numpy()
            state["extras"]["video"] = video if as_numpy else _png_images(video)
            vla_timings(batch)["video_decode_ms"] = (time.perf_counter() - start) * 1000
        return batch
