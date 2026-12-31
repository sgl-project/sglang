# SPDX-License-Identifier: Apache-2.0
"""Iris uses the LingBot-World controls with one held key set per block."""

from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.adapters.lingbot_world_realtime_adapter import (
    LingBotWorldRealtimeAdapter,
    LingBotWorldRealtimeState,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.realtime_adapter import (
    RealtimeChunkInputs,
    build_realtime_sampling_params,
)
from sglang.multimodal_gen.runtime.realtime.lingbot_world import (
    LINGBOT_CAMERA_ACTIONS_CONDITION,
)


def _iris_keys(actions: list[str]) -> list[str]:
    for key in actions:
        if not isinstance(key, str) or len(key) != 1 or key.upper() not in "WASDIJKL":
            raise ValueError(f"Expected WASD/IJKL keys, got {key!r}")
    return [key.upper() for key in actions]


class IrisRealtimeAdapter(LingBotWorldRealtimeAdapter):
    def create_state(self) -> LingBotWorldRealtimeState:
        return LingBotWorldRealtimeState(normalize_actions=_iris_keys)

    async def on_init(self, session, request) -> None:
        if request.first_frame is None:
            raise ValueError("Iris requires first_frame")
        await super().on_init(session, request)

    def sample_chunk_inputs(
        self, session, server_args, chunk, chunk_size
    ) -> RealtimeChunkInputs:
        # The same action conditions all three latent frames of an Iris block.
        return super().sample_chunk_inputs(session, server_args, chunk, chunk_size=1)

    def get_realtime_event_id(self, session) -> int | None:
        # The active prompt may be newer than a key held across chunks.
        state = self._state(session)
        ids = (
            state.latest_sampled_event_id,
            state.prompt_queue.last_sampled_seq_id("prompt"),
        )
        return max((event_id for event_id in ids if event_id is not None), default=None)

    def build_sampling_params(
        self, session, server_args, chunk, chunk_inputs, chunk_size
    ):
        request = session.request
        if server_args.pipeline_config.light_decoder_arch != "taew2_2":
            raise ValueError("Iris realtime requires the taew2_2 light decoder")
        actions = chunk_inputs.condition_inputs.get(
            LINGBOT_CAMERA_ACTIONS_CONDITION, [[]]
        )
        return build_realtime_sampling_params(
            chunk.request_id,
            request=request,
            chunk_inputs=RealtimeChunkInputs(prompt=chunk_inputs.prompt),
            num_frames=None,
            num_inference_steps=request.num_inference_steps,
            flow_shift=request.flow_shift,
            chunk_size=chunk_size,
            action_sequence=["".join(actions[0])],
            vae_decoder="light",
        )
