# SPDX-License-Identifier: Apache-2.0
"""Vidu S3 Avatar realtime adapter: one 0.5 s audio chunk per WebSocket chunk.

Init request: ``first_frame`` is the portrait and ``prompt`` the caption.
``condition_inputs={"size": "WxH"}`` optionally fixes the refined canvas;
otherwise it follows the portrait.

Events (msgpack maps with ``type="event"``):

* ``kind="audio"``: ``payload={"pcm": bytes}``, 24 kHz mono little-endian
  int16 of any length. Every 0.5 s (24000 bytes) becomes one chunk that
  returns 12 frames (13 for the first, which starts on the portrait).
* ``kind="prompt"``: ``payload={"caption": str}`` replaces the caption from
  the next chunk on.
* ``kind="end"``: pads any partial audio to 0.5 s, renders it and closes.

Frames return at 24 fps; the client plays its own audio against them, one
0.5 s chunk per returned chunk after a one-frame portrait lead-in.
"""

from __future__ import annotations

import asyncio
from collections import deque
from typing import TYPE_CHECKING, Any

from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
    RealtimeEvent,
    RealtimeVideoGenerationsRequest,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.realtime_adapter import (
    BaseRealtimeModelAdapter,
    RealtimeChunkInputs,
    build_realtime_sampling_params,
    save_realtime_first_frame,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3_media import (
    VIDU_REALTIME_CHUNK_BYTES,
    VIDU_REALTIME_CHUNK_FRAMES,
    VIDU_REALTIME_PCM_CONDITION,
)

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.generate_session import (
        GenerateSession,
        RealtimeChunkContext,
    )
    from sglang.multimodal_gen.runtime.server_args import ServerArgs

AUDIO_EVENT_KIND = "audio"
PROMPT_EVENT_KIND = "prompt"
END_EVENT_KIND = "end"


class ViduS3RealtimeState:
    def __init__(self) -> None:
        self.buffer = bytearray()
        self.chunks: deque[tuple[bytes, int | None]] = deque()
        self.caption = ""
        self.size: str | None = None
        self.ended = False
        self.available = asyncio.Event()
        self.latest_event_id: int | None = None

    def clear(self) -> None:
        self.buffer.clear()
        self.chunks.clear()
        self.caption = ""
        self.size = None
        self.ended = False
        self.available.clear()
        self.latest_event_id = None

    def push_audio(self, pcm: bytes, event_id: int | None) -> None:
        if self.ended:
            raise ValueError("audio received after end")
        if len(pcm) % 2:
            raise ValueError("PCM payload must hold whole int16 samples")
        self.buffer += pcm
        while len(self.buffer) >= VIDU_REALTIME_CHUNK_BYTES:
            self.chunks.append(
                (bytes(self.buffer[:VIDU_REALTIME_CHUNK_BYTES]), event_id)
            )
            del self.buffer[:VIDU_REALTIME_CHUNK_BYTES]
        self.available.set()

    def end(self) -> None:
        if self.buffer:
            self.chunks.append(
                (bytes(self.buffer).ljust(VIDU_REALTIME_CHUNK_BYTES, b"\0"), None)
            )
            self.buffer.clear()
        self.ended = True
        self.available.set()

    def ready(self) -> bool:
        return bool(self.chunks) or self.ended


class ViduS3RealtimeAdapter(BaseRealtimeModelAdapter):
    # The worker runs a session's chunks in order; queuing the next one hides
    # the previous chunk's frame transport from the GPU.
    max_inflight_chunks = 2
    async_raw_frames = True

    def create_state(self) -> ViduS3RealtimeState:
        return ViduS3RealtimeState()

    def _state(self, session: GenerateSession) -> ViduS3RealtimeState:
        state = session.adapter_state
        if not isinstance(state, ViduS3RealtimeState):
            raise TypeError("Vidu S3 realtime adapter state is not initialized")
        return state

    async def on_init(
        self,
        session: GenerateSession,
        request: RealtimeVideoGenerationsRequest,
    ) -> None:
        from sglang.multimodal_gen.runtime.server_args import get_global_server_args

        variant = get_global_server_args().model_variant or ""
        if not variant.startswith("avatar-"):
            raise ValueError("Vidu S3 realtime currently serves the Avatar variants")
        await save_realtime_first_frame(
            session,
            request,
            required_error="Vidu S3 Avatar needs a first_frame portrait",
        )
        state = self._state(session)
        state.clear()
        if not isinstance(request.prompt, str) or not request.prompt.strip():
            raise ValueError("Vidu S3 Avatar needs a nonempty prompt")
        state.caption = request.prompt
        condition_inputs = request.condition_inputs or {}
        state.size = condition_inputs.get("size")

    def ingest_event(self, session: GenerateSession, event: RealtimeEvent) -> str:
        state = self._state(session)
        payload: Any = event.payload
        if event.kind == AUDIO_EVENT_KIND:
            pcm = payload.get("pcm") if isinstance(payload, dict) else None
            if not isinstance(pcm, (bytes, bytearray)):
                raise ValueError("audio payload must be {'pcm': bytes}")
            state.push_audio(bytes(pcm), event.event_id)
            return f"kind=audio, bytes={len(pcm)}, queued_chunks={len(state.chunks)}"
        if event.kind == PROMPT_EVENT_KIND:
            caption = payload.get("caption") if isinstance(payload, dict) else None
            if not isinstance(caption, str) or not caption.strip():
                raise ValueError("prompt payload must be {'caption': str}")
            state.caption = caption
            return "kind=prompt"
        if event.kind == END_EVENT_KIND:
            state.end()
            return "kind=end"
        raise ValueError(f"unsupported event kind: {event.kind}")

    async def wait_for_next_chunk(self, session: GenerateSession) -> None:
        state = self._state(session)
        while not state.ready():
            state.available.clear()
            await state.available.wait()
        if state.ended and not state.chunks and session.request is not None:
            # End arrived after the last audio chunk was submitted.
            session.request.max_chunks = max(1, session.submitted_chunk_cnt)

    def get_chunk_size(
        self,
        session: GenerateSession,
        server_args: ServerArgs,
        chunk: RealtimeChunkContext,
    ) -> int:
        return VIDU_REALTIME_CHUNK_FRAMES + (chunk.index == 0)

    def sample_chunk_inputs(
        self,
        session: GenerateSession,
        server_args: ServerArgs,
        chunk: RealtimeChunkContext,
        chunk_size: int,
    ) -> RealtimeChunkInputs:
        state = self._state(session)
        if not state.chunks:
            raise RuntimeError("no Vidu S3 audio chunk is pending")
        pcm, event_id = state.chunks.popleft()
        state.latest_event_id = event_id
        if state.ended and not state.chunks and session.request is not None:
            session.request.max_chunks = chunk.index + 1
        return RealtimeChunkInputs(
            prompt=state.caption,
            condition_inputs={VIDU_REALTIME_PCM_CONDITION: pcm},
        )

    def build_sampling_params(
        self,
        session: GenerateSession,
        server_args: ServerArgs,
        chunk: RealtimeChunkContext,
        chunk_inputs: RealtimeChunkInputs,
        chunk_size: int,
    ):
        request = session.request
        if request is None:
            raise ValueError("realtime request is not initialized")
        state = self._state(session)
        size = request.size
        request.size = state.size
        try:
            # 25 frames passes the offline Avatar admission check; the realtime
            # stages render one 0.5 s window per chunk regardless.
            sampling_params = build_realtime_sampling_params(
                chunk.request_id,
                request=request,
                chunk_inputs=chunk_inputs,
                num_frames=25,
                num_inference_steps=None,
                chunk_size=chunk_size,
            )
        finally:
            request.size = size
        sampling_params.fps = 24
        sampling_params.guidance_scale = 1.0
        return sampling_params

    def get_realtime_event_id(self, session: GenerateSession) -> int | None:
        return self._state(session).latest_event_id

    def clear_state(self, session: GenerateSession) -> None:
        state = session.adapter_state
        if isinstance(state, ViduS3RealtimeState):
            state.clear()
