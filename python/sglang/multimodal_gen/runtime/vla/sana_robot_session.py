# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0
"""Streaming inference of SANA-Robot-AR over an episode.

Reference implementation: https://github.com/NVlabs/Sana/tree/robot (``sana_robot/deploy``). An episode opens
with the sink, the latent of its first frame. Every later call commits the frames the robot observed while the
last chunk ran and generates the next chunk from the current frame and state. When a chunk is generated every
``n_action_steps`` < ``chunk_size`` control steps, the episode keeps one memory per phase of the chunk clock, as
in training (``PhaseMemory``).
"""

from __future__ import annotations

import math
from collections import deque
from typing import Callable, Sequence

import torch

from sglang.multimodal_gen.runtime.models.dits.sana_robot import (
    SanaRobotTransformer,
    WindowGeometry,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)

TRAIN_TIMESTEPS = 1000
# A reader sees the sink at the start of the chunk this many chunks before its own.
SINK_HORIZON_CHUNKS = 7
MIN_CLOCK_CHUNKS = 64

SINK_READ = "sink"
COMMIT_READ = "commit"
OBSERVATION_READ = "observation"
DENOISE_READ = "denoise"


def flow_schedule(
    steps: int, shift: float, device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Timesteps [steps] of a flow-matching Euler sampler and its noise levels [steps + 1], the last one 0."""
    scheduler = FlowMatchEulerDiscreteScheduler(shift=float(shift))
    scheduler.set_timesteps(int(steps), device=device)
    return scheduler.timesteps, scheduler.sigmas


def euler_step(sample, flow, timestep, next_level) -> torch.Tensor:
    dtype = torch.promote_types(sample.dtype, torch.float32)
    level = timestep / TRAIN_TIMESTEPS
    return (sample.to(dtype) + (next_level - level) * flow.to(dtype)).to(sample.dtype)


class SoftmaxMemory:
    """What the softmax layers read in a streaming window, shared by the layers of a session.

    A read holds, in this order, the sink, the last ``window_chunks`` committed chunks, the observation of the
    chunk being generated (its latent and its state row) and the window itself. Every token sits at its instant
    on the episode clock: a target latent at the middle of the frames it covers, an observation latent and the
    state row at the start of their chunk, action row ``a`` one step after it, and the sink at the start of the
    chunk ``SINK_HORIZON_CHUNKS`` before the reader's.
    """

    def __init__(
        self, view_areas, chunk_frames, chunk_actions, window_chunks, vae_stride
    ) -> None:
        self.view_areas = tuple(int(area) for area in view_areas)
        self.chunk_frames = int(chunk_frames)
        self.chunk_actions = int(chunk_actions)
        self.window_chunks = int(window_chunks)
        self.time_units = 2 * int(vae_stride)
        self.target_offset = int(vae_stride) + 1
        self.frame_tokens = sum(self.view_areas)
        self.entry_tokens = self.chunk_frames * self.frame_tokens
        self.observation_tokens = self.frame_tokens + 1
        self.capacity = (
            self.frame_tokens
            + self.window_chunks * self.entry_tokens
            + self.observation_tokens
            + self.entry_tokens
            + self.chunk_actions
        )
        self.layers: list[SoftmaxLayerMemory] = []
        self.count = 0
        self.sink_written = False
        self.rope_tables = None
        self._phases: dict = {}

    def add_layer(self) -> SoftmaxLayerMemory:
        layer = SoftmaxLayerMemory(self)
        self.layers.append(layer)
        return layer

    @property
    def kept(self) -> int:
        return min(self.count, self.window_chunks)

    @property
    def static_tokens(self) -> int:
        return (
            self.frame_tokens + self.kept * self.entry_tokens
            if self.sink_written
            else 0
        )

    @property
    def clock_chunks(self) -> int:
        """Chunks the rotary tables cover: the episode so far rounded up to a power of two."""
        return max(MIN_CLOCK_CHUNKS, 1 << self.count.bit_length())

    def window_offset(self, read: str) -> int:
        return self.static_tokens + (
            self.observation_tokens if read == DENOISE_READ else 0
        )

    def advance(self) -> None:
        """Make the last committed window part of the memory: the sink, or one more chunk in place of the
        oldest kept one."""
        if not self.sink_written:
            self.sink_written = True
            return
        if self.kept == self.window_chunks:
            first, last = self.frame_tokens, self.static_tokens
            for layer in self.layers:
                layer.shift(first, last, self.entry_tokens)
        self.count += 1

    def reset(self) -> None:
        self.count = 0
        self.sink_written = False

    def save(self) -> dict:
        return {
            "count": self.count,
            "sink_written": self.sink_written,
            "layers": [layer.save() for layer in self.layers],
        }

    def load(self, saved: dict) -> None:
        self.count = saved["count"]
        self.sink_written = saved["sink_written"]
        for layer, stored in zip(self.layers, saved["layers"]):
            layer.load(stored)

    def phases(self, read: str) -> torch.Tensor:
        """Rotary phases [1, 1, T, head_dim / 2] of every key of a read."""
        state = (self.count, self.sink_written, id(self.rope_tables), read)
        cached = self._phases.get(read)
        if cached is not None and cached[0] == state:
            return cached[1]
        rows = self._phase_rows(read, self.rope_tables)
        self._phases[read] = (state, rows)
        return rows

    def _phase_rows(self, read: str, tables: dict) -> torch.Tensor:
        frames, actions, chunk = self.chunk_frames, self.chunk_actions, self.count
        device = tables["time"].device
        rows = []
        if read == SINK_READ:
            rows.append(self._video_rows(tables, 0, 0, 1))
        else:
            sink_chunk = max(0, chunk - SINK_HORIZON_CHUNKS)
            rows.append(self._video_rows(tables, sink_chunk * frames, 0, 1))
            for entry in range(chunk - self.kept, chunk):
                rows.append(
                    self._video_rows(tables, entry * frames, self.target_offset, frames)
                )
            if read != COMMIT_READ:
                rows.append(self._video_rows(tables, chunk * frames, 0, 1))
                rows.append(tables["robot"][chunk * actions : chunk * actions + 1])
            if read != OBSERVATION_READ:
                rows.append(
                    self._video_rows(tables, chunk * frames, self.target_offset, frames)
                )
            if read == DENOISE_READ:
                steps = chunk * actions + 1 + torch.arange(actions, device=device)
                rows.append(tables["robot"][steps])
        return torch.cat(rows)[None, None]

    def _video_rows(
        self, tables, first_frame: int, offset: int, frames: int
    ) -> torch.Tensor:
        """Phases of ``frames`` latent frames of every view from latent frame ``first_frame``, view by view."""
        device = tables["time"].device
        time = (
            first_frame + torch.arange(frames, device=device)
        ) * self.time_units + offset
        rows = []
        first_token = 0
        for area in self.view_areas:
            tokens = first_token + torch.arange(area, device=device)
            time_rows = tables["time"][time.repeat_interleave(area)]
            rows.append(
                torch.cat((time_rows, tables["spatial"][tokens.repeat(frames)]), dim=-1)
            )
            first_token += area
        return torch.cat(rows)


class SoftmaxLayerMemory:
    """The unrotated keys and values of one softmax layer in read order: ``kv_cache["kv"]`` of the layer."""

    def __init__(self, memory: SoftmaxMemory) -> None:
        self.memory = memory
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None

    @property
    def clock_chunks(self) -> int:
        return self.memory.clock_chunks

    @property
    def rope_tables(self):
        return self.memory.rope_tables

    @rope_tables.setter
    def rope_tables(self, tables) -> None:
        self.memory.rope_tables = tables

    def write(self, keys: torch.Tensor, values: torch.Tensor, mode: str):
        """Write a window's keys and values where its read puts them; return the read's keys, values and
        phases."""
        if mode in ("sink", "commit"):
            read = COMMIT_READ if self.memory.sink_written else SINK_READ
        else:
            read = OBSERVATION_READ if mode == "observation" else DENOISE_READ
        if self.keys is None:
            shape = (keys.shape[0], self.memory.capacity, *keys.shape[2:])
            self.keys, self.values = keys.new_zeros(shape), keys.new_zeros(shape)
        start = self.memory.window_offset(read)
        end = start + keys.shape[1]
        self.keys[:, start:end] = keys
        self.values[:, start:end] = values
        return self.keys[:, :end], self.values[:, :end], self.memory.phases(read)

    def shift(self, first: int, last: int, tokens: int) -> None:
        """Drop the oldest kept chunk."""
        self.keys[:, first:last] = self.keys[:, first + tokens : last + tokens].clone()
        self.values[:, first:last] = self.values[
            :, first + tokens : last + tokens
        ].clone()

    def save(self):
        return None if self.keys is None else (self.keys.clone(), self.values.clone())

    def load(self, stored) -> None:
        if stored is None:
            return
        if self.keys is None:
            self.keys, self.values = (
                torch.empty_like(stored[0]),
                torch.empty_like(stored[1]),
            )
        self.keys.copy_(stored[0])
        self.values.copy_(stored[1])


class ChunkSession:
    """The memory of an episode and the chunk generation on it.

    With classifier-free guidance of the video the session keeps a second memory, the one the episode leaves
    under the unconditional prompt: every forward runs once per prompt, and a denoising step moves the video
    along ``unconditional + scale * (conditional - unconditional)``. The actions follow the conditional forward.
    """

    def __init__(
        self,
        transformer: SanaRobotTransformer,
        texts: Sequence[Sequence[torch.Tensor]],
        geometry: WindowGeometry,
        steps: int,
        video_flow_shift: float,
        action_flow_shift: float,
        video_cfg_scale: float,
    ) -> None:
        self.transformer = transformer
        self.texts = list(texts)
        self.geometry = geometry
        self.video_cfg_scale = float(video_cfg_scale)
        self.steps = int(steps)
        device = transformer.x_embedder.proj.weight.device
        self.video_timesteps, self.video_levels = flow_schedule(
            steps, video_flow_shift, device
        )
        self.action_timesteps, self.action_levels = flow_schedule(
            steps, action_flow_shift, device
        )
        self.chunk_actions = transformer.actions_per_chunk
        self.chunk_frames = transformer.chunk_frames(geometry.video_frame_stride)
        self.memory = SoftmaxMemory(
            geometry.view_areas,
            self.chunk_frames,
            self.chunk_actions,
            transformer.sliding_window_chunks,
            transformer.vae_temporal_stride,
        )
        self.softmax_stores = [
            {
                layer: self.memory.add_layer()
                for layer in transformer.softmax_layer_indices
            }
            for _ in self.texts
        ]
        self.states: list[torch.Tensor] = []

    @property
    def chunk(self) -> int:
        """Index of the chunk the next ``generate`` produces: the number of committed chunks."""
        return self.memory.count

    def _autocast(self):
        device = self.transformer.x_embedder.proj.weight.device
        return torch.autocast(
            device.type,
            dtype=torch.bfloat16,
            enabled=self.transformer.dtype == torch.bfloat16,
        )

    def set_prompt(self, texts: Sequence[Sequence[torch.Tensor]]) -> None:
        """Change the prompts of the running episode; the memory stays as the earlier prompts left it."""
        self.texts = list(texts)

    @torch.inference_mode()
    def start(self, sink_latent: torch.Tensor) -> None:
        """Open the memory of a new episode with the sink [1, C, 1, 1, tokens]."""
        self.memory.reset()
        caches = self._caches([])
        with self._autocast():
            for text, layer_caches in zip(self.texts, caches):
                self.transformer.forward_window(
                    sink_latent,
                    sink_latent.new_zeros(1, 1, 1),
                    text,
                    layer_caches,
                    "sink",
                    self.geometry,
                    0,
                )
        self.memory.advance()
        self.states = self._new_states(caches)

    @torch.inference_mode()
    def commit(self, chunk_latents: torch.Tensor) -> None:
        """Write the latents of the frames observed while the last chunk ran into the memory."""
        caches = self._caches(self.states)
        latents = chunk_latents.float()
        with self._autocast():
            for text, layer_caches in zip(self.texts, caches):
                self.transformer.forward_window(
                    latents,
                    latents.new_zeros(1, 1, self.chunk_frames),
                    text,
                    layer_caches,
                    "commit",
                    self.geometry,
                    self.chunk,
                )
        self.states = self._new_states(caches)
        self.memory.advance()

    @torch.inference_mode()
    def generate(
        self,
        observation: torch.Tensor,
        state: torch.Tensor,
        state_mask: torch.Tensor,
        action_mask: torch.Tensor,
        video_noise: torch.Tensor,
        action_noise: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate the next chunk from the observation latent and the normalized state; the memory does not
        change. Returns the normalized actions [1, A, 80] and the predicted target latents."""
        dtype = torch.promote_types(self.transformer.dtype, torch.float32)
        caches = self._caches(self.states)
        video, action = video_noise.to(dtype), action_noise.to(dtype)
        action = action.masked_fill(~action_mask, 0)
        chunk = self.chunk
        with self._autocast():
            for text, layer_caches in zip(self.texts, caches):
                self.transformer.forward_window(
                    observation.to(dtype),
                    observation.new_zeros(1, 1, 1),
                    text,
                    layer_caches,
                    "observation",
                    self.geometry,
                    chunk,
                    robot={"state": state.to(dtype), "state_mask": state_mask},
                )
            for step in range(self.steps):
                robot = {
                    "action": action,
                    "action_mask": action_mask,
                    "action_timestep": self.action_timesteps[step].expand(
                        1, self.chunk_actions
                    ),
                }
                predictions = [
                    self.transformer.forward_window(
                        video,
                        self.video_timesteps[step].expand(1, 1, self.chunk_frames),
                        text,
                        layer_caches,
                        "denoise",
                        self.geometry,
                        chunk,
                        robot=robot,
                    )
                    for text, layer_caches in zip(self.texts, caches)
                ]
                velocity = predictions[0]["video"]
                if len(predictions) > 1:
                    unconditional = predictions[1]["video"]
                    velocity = unconditional + self.video_cfg_scale * (
                        velocity - unconditional
                    )
                video = euler_step(
                    video,
                    velocity,
                    self.video_timesteps[step],
                    self.video_levels[step + 1],
                )
                action = euler_step(
                    action,
                    predictions[0]["action"],
                    self.action_timesteps[step],
                    self.action_levels[step + 1],
                )
                action = action.masked_fill(~action_mask, 0)
        return action.clone(), video.clone()

    @torch.inference_mode()
    def save_memory(self) -> dict:
        return {
            "softmax": self.memory.save(),
            "states": [s.clone() for s in self.states],
        }

    @torch.inference_mode()
    def load_memory(self, saved: dict) -> None:
        self.memory.load(saved["softmax"])
        self.states = [s.clone() for s in saved["states"]]

    def _caches(self, states: Sequence[torch.Tensor]) -> list[list[dict]]:
        """Per prompt, the cache of every layer: a softmax layer's memory, a Gated DeltaNet layer's state."""
        count = len(states) // len(self.texts)
        caches = []
        for index, stores in enumerate(self.softmax_stores):
            own = iter(states[index * count : (index + 1) * count])
            layer_caches = []
            for layer in range(len(self.transformer.blocks)):
                if layer in stores:
                    layer_caches.append({"kv": stores[layer]})
                else:
                    state = next(own, None)
                    layer_caches.append({} if state is None else {"S": state})
            caches.append(layer_caches)
        return caches

    @staticmethod
    def _new_states(caches) -> list[torch.Tensor]:
        return [
            cache["S"]
            for layer_caches in caches
            for cache in layer_caches
            if "S" in cache
        ]


class ViewStream:
    """The latents of an episode's camera views, encoded while the frames arrive: the first frame alone is the
    sink, the frames observed while a chunk ran are its target latents, encoded after everything before them.
    Views of one size share a call of the encoder."""

    def __init__(
        self, encode: Callable[[torch.Tensor, dict | None], torch.Tensor]
    ) -> None:
        self.encode = encode
        self.streams: dict = {}

    def start(self, frames: Sequence[torch.Tensor]) -> torch.Tensor:
        self.streams = {}
        return self._encode(frames, self.streams)

    def encode_chunk(self, frames: Sequence[torch.Tensor]) -> torch.Tensor:
        return self._encode(frames, self.streams)

    def encode_observation(self, frames: Sequence[torch.Tensor]) -> torch.Tensor:
        return self._encode(frames, None)

    def save(self) -> dict:
        return {size: _copy_cache(cache) for size, cache in self.streams.items()}

    def load(self, saved: dict) -> None:
        self.streams = {size: _copy_cache(cache) for size, cache in saved.items()}

    def _encode(self, frames, streams: dict | None) -> torch.Tensor:
        """Encode every view's frames [3, T, H, W], the views of one size in one call, and lay the latents
        side by side, [1, C, T', 1, sum(h_v * w_v)]."""
        groups: dict = {}
        for view, clip in enumerate(frames):
            groups.setdefault(tuple(clip.shape[-2:]), []).append(view)
        latents = [None] * len(frames)
        for size, views in groups.items():
            cache = None if streams is None else streams.setdefault(size, {})
            encoded = self.encode(torch.stack([frames[view] for view in views]), cache)
            for row, view in enumerate(views):
                latents[view] = encoded[row : row + 1]
        return torch.cat([latent.flatten(-2) for latent in latents], dim=-1).unsqueeze(
            3
        )


def _copy_cache(cache: dict) -> dict:
    return {
        key: value.clone() if torch.is_tensor(value) else value
        for key, value in cache.items()
    }


class PhaseMemory:
    """One memory per phase, for chunks generated every P < C control steps.

    A chunk that starts at step t reads, in training, the sink and the windows of C steps that end at t, t - C,
    t - 2C and so on. Chunks generated every P steps start at C / gcd(C, P) phases modulo C whose windows never
    meet, so each phase keeps its own memory: the session's memory and the state of the video stream.
    """

    def __init__(
        self, session: ChunkSession, stream: ViewStream, n_action_steps: int
    ) -> None:
        self.session = session
        self.stream = stream
        self.chunk_size = session.chunk_actions
        self.n_action_steps = int(n_action_steps)
        self.window_steps = math.gcd(self.chunk_size, self.n_action_steps)
        self.phases = self.chunk_size // self.window_steps
        self.memories: list = []
        self.active = 0
        self.sink: torch.Tensor | None = None
        self.observation: torch.Tensor | None = None

    def phase(self, step: int) -> int:
        return step % self.chunk_size // self.window_steps

    def open(self, first_frames) -> None:
        self.sink = self.stream.start(first_frames)
        self.session.start(self.sink)
        opened = (self.session.save_memory(), self.stream.save())
        self.memories = [opened] * self.phases
        self.active = 0

    def commit_window(self, step: int, window) -> None:
        """Commit the window of C steps that ends at ``step`` to the memory of its phase."""
        phase = self.phase(step)
        self._switch(phase)
        self.session.commit(self.stream.encode_chunk(window))
        self.memories[phase] = (self.session.save_memory(), self.stream.save())
        if step % self.n_action_steps == 0:
            self.observation = self.stream.encode_observation(
                [clip[:, -1:] for clip in window]
            )

    def generate(self, step: int, *arguments):
        self._switch(self.phase(step))
        observation = self.sink if step == 0 else self.observation
        return self.session.generate(observation, *arguments)

    def _switch(self, phase: int) -> None:
        if phase != self.active:
            memory, stream = self.memories[phase]
            self.session.load_memory(memory)
            self.stream.load(stream)
            self.active = phase


class SanaRobotEpisode:
    """One episode of a robot: every call brings the camera frames observed since the last call and the
    current state, and returns the normalized actions of the next ``n_action_steps`` control steps.

    The first call carries the first frame of every camera; every later call the frames of every
    ``video_frame_stride``-th control step since the last call, the last of them the current frame.
    """

    def __init__(
        self,
        session: ChunkSession,
        stream: ViewStream,
        n_action_steps: int,
        generator: torch.Generator,
    ) -> None:
        self.session = session
        self.memory = PhaseMemory(session, stream, n_action_steps)
        self.n_action_steps = int(n_action_steps)
        self.video_frame_stride = session.geometry.video_frame_stride
        self.window: deque = deque(
            maxlen=session.chunk_actions // self.video_frame_stride
        )
        self.generator = generator
        self.step_count = 0
        self.last_video: torch.Tensor | None = None

    @property
    def frames_per_call(self) -> int:
        return (
            1
            if self.step_count == 0
            else self.n_action_steps // self.video_frame_stride
        )

    @torch.inference_mode()
    def step(
        self,
        frames: Sequence[torch.Tensor],
        state: torch.Tensor,
        state_mask: torch.Tensor,
        action_mask: torch.Tensor,
        noise: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Advance the episode by one call.

        Args:
            frames: Per camera, the new frames [3, T, h, w] in [-1, 1] at the camera's view size.
            state: The normalized robot row [1, 80].
            state_mask: The slots of the state [1, 80]; ``action_mask`` the slots of the actions [1, C, 80].
            noise: The starting noise of the chunk's video and actions; drawn from ``generator`` when None.

        Returns:
            The normalized actions [n_action_steps, 80].
        """
        if self.step_count == 0:
            self.window.extend([tuple(frames)] * self.window.maxlen)
        else:
            for index in range(frames[0].shape[1]):
                self.window.append(tuple(clip[:, index : index + 1] for clip in frames))
        clips = [torch.cat(view, dim=1) for view in zip(*self.window)]
        if noise is None:
            noise = self.draw_noise(clips, action_mask)
        if self.step_count == 0:
            self.memory.open([clip[:, :1] for clip in clips])
        else:
            self.memory.commit_window(self.step_count, clips)
        actions, video = self.memory.generate(
            self.step_count, state, state_mask, action_mask, *noise
        )
        self.last_video = video
        self.step_count += self.n_action_steps
        return actions[0, : self.n_action_steps]

    def draw_noise(self, clips, action_mask) -> tuple[torch.Tensor, torch.Tensor]:
        device = action_mask.device
        tokens = sum((clip.shape[-2] // 32) * (clip.shape[-1] // 32) for clip in clips)
        channels = self.session.transformer.out_channels
        shape = (1, channels, self.session.chunk_frames, 1, tokens)
        video = torch.randn(shape, generator=self.generator, device=device)
        action = torch.randn(
            tuple(action_mask.shape), generator=self.generator, device=device
        )
        return video, action
