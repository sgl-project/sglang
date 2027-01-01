# SPDX-License-Identifier: Apache-2.0
"""UnifoLM-WMA-0 stages: observation -> conditioning -> joint denoising -> robot units."""

from __future__ import annotations

import time

from sglang.multimodal_gen.configs.pipeline_configs.unifolm_wma import UnifoLMWMAArch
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


class UnifoLMWMAObservationStage(PipelineStage):
    """Frames, state and instruction of one request -> model inputs, on CPU."""

    def __init__(self, *, processor: UnifoLMWMAProcessor):
        super().__init__()
        self._processor = processor

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        start = time.perf_counter()
        state = vla_state(batch)
        state[_INPUTS] = self._processor.prepare(state["observation"], fps=batch.fps)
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
    """Normalized actions and states -> the robot's units; the video is dropped."""

    def __init__(self, *, processor: UnifoLMWMAProcessor):
        super().__init__()
        self._processor = processor

    @property
    def role_affinity(self) -> RoleType:
        return RoleType.DENOISER

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        state = vla_state(batch)
        robot = state.pop(_INPUTS).robot
        sample = state.pop(_SAMPLE)
        # The shared postprocess stage expects a leading batch dimension.
        state["actions"] = self._processor.decode_actions(
            sample.actions.cpu().numpy(), robot=robot
        )
        states = self._processor.decode_states(
            sample.states[0].cpu().numpy(), robot=robot
        )
        # That stage converts the actions only, not the extras.
        as_numpy = vla_options(batch)["output_format"] == "numpy"
        state["extras"] = {
            "embodiment_tag": robot.tag,
            "states": states if as_numpy else states.tolist(),
        }
        return batch
