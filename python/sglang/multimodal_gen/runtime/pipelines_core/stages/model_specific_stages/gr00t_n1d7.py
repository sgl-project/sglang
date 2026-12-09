# SPDX-License-Identifier: Apache-2.0
"""GR00T N1.7 stages: observation -> backbone features -> action chunk -> robot actions."""

from __future__ import annotations

import time

from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.models.vlas.gr00t_n1d7_policy import (
    Gr00tN1d7PolicyModel,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.vla import (
    synchronize_vla_action_tensor,
    vla_state,
    vla_timings,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.vla.gr00t_n1d7_processor import Gr00tN1d7Processor

# Keys of the per-request state shared by the stages below.
_INPUTS = "gr00t_inputs"
_BACKBONE = "gr00t_backbone"
_NORMALIZED_ACTIONS = "gr00t_normalized_actions"


class Gr00tObservationStage(PipelineStage):
    """Images, language and state of one request -> model inputs."""

    def __init__(self, *, processor: Gr00tN1d7Processor):
        super().__init__()
        self._processor = processor

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        start = time.perf_counter()
        state = vla_state(batch)
        observation = dict(state.get("observation") or {})
        observation.setdefault("prompt", batch.prompt)
        state[_INPUTS] = self._processor.prepare(observation)
        vla_timings(batch)["preprocess_ms"] = (time.perf_counter() - start) * 1000
        return batch


class Gr00tBackboneStage(PipelineStage):
    """Model inputs -> vision-language features of the truncated Qwen3-VL."""

    def __init__(self, *, policy_model: Gr00tN1d7PolicyModel):
        super().__init__()
        self._policy_model = policy_model

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        start = time.perf_counter()
        state = vla_state(batch)
        backbone = self._policy_model.encode_backbone(state[_INPUTS])
        synchronize_vla_action_tensor(backbone.features)
        state[_BACKBONE] = backbone
        vla_timings(batch)["backbone_ms"] = (time.perf_counter() - start) * 1000
        return batch


class Gr00tActionDenoisingStage(PipelineStage):
    """Flow-matching integration from noise to the normalized action chunk."""

    def __init__(self, *, policy_model: Gr00tN1d7PolicyModel):
        super().__init__()
        self._policy_model = policy_model

    @property
    def role_affinity(self) -> RoleType:
        return RoleType.DENOISER

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        start = time.perf_counter()
        state = vla_state(batch)
        inputs = state[_INPUTS]
        noise = inputs.noise
        if noise is None:
            seed = batch.seed[0] if isinstance(batch.seed, list) else batch.seed
            noise = self._policy_model.sample_noise(seed=int(seed))
        actions = self._policy_model.sample_actions(
            inputs=inputs,
            backbone=state.pop(_BACKBONE),
            noise=noise,
            num_inference_steps=batch.num_inference_steps,
        )
        synchronize_vla_action_tensor(actions)
        state[_NORMALIZED_ACTIONS] = actions
        vla_timings(batch)["action_denoise_ms"] = (time.perf_counter() - start) * 1000
        return batch


class Gr00tActionDecodingStage(PipelineStage):
    """Normalized action chunk -> absolute actions in the embodiment's units."""

    def __init__(self, *, processor: Gr00tN1d7Processor):
        super().__init__()
        self._processor = processor

    @property
    def role_affinity(self) -> RoleType:
        return RoleType.DENOISER

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        start = time.perf_counter()
        state = vla_state(batch)
        inputs = state.pop(_INPUTS)
        embodiment = inputs.embodiment
        actions = self._processor.decode_actions(
            actions=state.pop(_NORMALIZED_ACTIONS)[0].cpu().numpy(),
            embodiment=embodiment,
            raw_state=inputs.raw_state,
        )
        # The shared postprocess stage expects a leading batch dimension.
        state["actions"] = actions[None]
        state["extras"] = {
            "embodiment_tag": embodiment.tag,
            "action_keys": {
                key: list(columns)
                for key, columns in self._processor.action_slices(
                    embodiment.tag
                ).items()
            },
        }
        vla_timings(batch)["decode_ms"] = (time.perf_counter() - start) * 1000
        return batch
