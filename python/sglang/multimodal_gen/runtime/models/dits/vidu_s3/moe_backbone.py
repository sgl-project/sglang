# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (transformer/models/moe_backbone.py).
"""W4A8 Pro inference with synchronous sequence and tensor parallelism."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

import torch
import torch.distributed as dist
from torch import Tensor, nn

from sglang.kernels.ops.attention.vidu_s3_rope import temporal_rotary, video_rotary
from sglang.multimodal_gen.runtime.distributed.vidu_s3 import (
    gather_sequence,
    sequence_counts,
    split_sequence,
)
from sglang.multimodal_gen.runtime.loader.vidu_s3_weights import (
    load_weights,
    resolve_checkpoint,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
    LayerwiseOffloadableModuleMixin,
)

from .layers import (
    CaptionEmbedding,
    TimestepEmbedding,
    renoise_avatar_head,
    validate_i0_renoise_t,
)
from .moe import (
    AvatarCaptionKV,
    AvatarPositions,
    AvatarReferenceKV,
    EditingAttentionWorkspace,
    EditingHistory,
    EditingKV,
    EditingPositions,
    FinalLayer,
    MoEBlock,
    RMSNorm,
)
from .requests import (
    ViduS3AvatarBackboneRequest,
    ViduS3EditingBackboneRequest,
)


class EditingWindow(NamedTuple):
    positions: EditingPositions
    history: tuple[EditingHistory, ...]
    layers: tuple[EditingAttentionWorkspace, ...]


PRO_EXPORT_TP = 4


class ViduS3MoEBackbone(nn.Module, LayerwiseOffloadableModuleMixin):
    """One causal Pro chunk per request; runtime cache sizes count latent frames."""

    layer_names = ["vidu_blocks"]

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        subfolder: str | None = None,
        device: str | int | torch.device | None = None,
        dtype: str | torch.dtype = "bf16",
        task: str = "avatar",
        timesteps: Sequence[float] | None = None,
        sink_frame_num: int | None = None,
        kv_cache_max_frames: int | None = None,
        i0_renoise_t: float = 0.0,
        sink_clean: bool = True,
        tp_group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__()
        if task not in ("avatar", "editing"):
            raise ValueError(f"Unknown task: {task!r}")
        if dtype != torch.bfloat16 and not (
            isinstance(dtype, str) and dtype.lower() == "bf16"
        ):
            raise ValueError("Pro requires BF16 activations")
        self.task, self.dtype = task, torch.bfloat16
        self.device = (
            torch.device("cuda", device)
            if isinstance(device, int)
            else torch.device(device or "cuda")
        )
        avatar = task == "avatar"
        self.i0_renoise_t = validate_i0_renoise_t(i0_renoise_t) if avatar else 0.0
        if not isinstance(sink_clean, bool):
            raise ValueError("sink_clean must be boolean")
        self.sink_clean = sink_clean
        if timesteps is None:
            timesteps = (0.0, 0.75, 0.953125, 1.0) if avatar else (0.0, 0.75, 1.0)
        self.timesteps = tuple(float(t) for t in timesteps)
        if (
            len(self.timesteps) < 2
            or self.timesteps[0] != 0
            or self.timesteps[-1] != 1
            or not all(s < t for s, t in zip(self.timesteps, self.timesteps[1:]))
        ):
            raise ValueError("Euler timesteps must strictly increase from 0 to 1")
        self.sink_frames = (
            (4 if avatar else 1) if sink_frame_num is None else sink_frame_num
        )
        self.cache_frames = (
            (19 if avatar else 7)
            if kv_cache_max_frames is None
            else kv_cache_max_frames
        )
        chunk_frames = 3 if avatar else 1
        if (
            not 1 <= self.sink_frames < self.cache_frames
            or (self.sink_frames - 1) % chunk_frames
            or (self.cache_frames - self.sink_frames) % chunk_frames
        ):
            raise ValueError(
                "KV cache must retain the head and whole chunks, with a nonempty rolling window"
            )

        if path is None:
            raise ValueError("MoE requires a checkpoint path")
        config, self.path = resolve_checkpoint(path, subfolder)
        hidden, heads = config["hidden_size"], config["num_attention_heads"]
        depth = config["num_layers"]
        if heads <= 0 or hidden <= 0 or hidden % (16 * heads) or depth <= 0:
            raise ValueError(
                "The network needs positive depth and a head dimension divisible by 16"
            )
        self.num_heads = heads
        tp_size = dist.get_world_size(tp_group) if tp_group is not None else 1
        # The Pro export stores four tensor-parallel slices. With fewer devices,
        # each device holds several slices ("virtual" ranks of the export).
        if tp_size not in (1, 2, 4) or heads % tp_size:
            raise ValueError(
                "Pro runs on one, two or four devices with evenly divided attention heads"
            )
        slices = PRO_EXPORT_TP // tp_size
        self.tp_group = tp_group = tp_group if tp_size > 1 else None
        self.dac_channels = config["dac_channels"] if avatar else 0
        self.speech_channels = config["speech_channels"] if avatar else 0
        self.rope_interpolate_factor = (
            config["rope_interpolate_factor"] if avatar else 1.0
        )
        if (
            not math.isfinite(self.rope_interpolate_factor)
            or self.rope_interpolate_factor <= 0
        ):
            raise ValueError("rope_interpolate_factor must be positive and finite")
        if not 0 < config["top_k"] <= config["num_experts"]:
            raise ValueError("top_k must be between 1 and num_experts")
        if avatar and config["reference_embeddings"] < 4:
            raise ValueError(
                "Avatar requires an identity embedding and three reference embeddings"
            )
        with torch.device("meta"):
            self.patch_embed = nn.Sequential(
                nn.Linear(config["video_channels"], hidden, dtype=torch.bfloat16),
                RMSNorm(hidden),
            )
            self.a_embed = (
                nn.Sequential(
                    nn.Linear(
                        self.dac_channels + self.speech_channels,
                        hidden,
                        dtype=torch.bfloat16,
                    ),
                    RMSNorm(hidden),
                )
                if avatar
                else None
            )
            self.c_embed = CaptionEmbedding(
                config["text_dim"],
                hidden,
                config["caption_length"],
                dtype=torch.bfloat16,
                buffer_dtype=torch.float32,
            )
            self.timestep_embed = TimestepEmbedding(hidden, dtype=torch.bfloat16)
            self.vidu_blocks = nn.ModuleList(
                MoEBlock(
                    hidden,
                    heads,
                    ffn=config["ffn_hidden_size"],
                    condition_ffn=config["condition_ffn_hidden_size"],
                    num_experts=config["num_experts"],
                    expert_hidden_size=config["expert_hidden_size"],
                    top_k=config["top_k"],
                    reference_embeddings=config["reference_embeddings"]
                    if avatar
                    else 0,
                    avatar=avatar,
                    first=i == 0,
                    last=i == depth - 1,
                    tp_group=tp_group,
                    slices=slices,
                )
                for i in range(depth)
            )
            self.final_layer = FinalLayer(hidden, config["video_channels"])
        tp_rank = dist.get_rank(tp_group) if tp_group is not None else 0
        load_weights(self, self.path, tp_rank=tp_rank, tp_size=tp_size, slices=slices)
        # Load the unchanged checkpoint on CPU, then release its large modulation
        # matrices before moving the remaining weights and small tables to CUDA.
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            schedule = (
                (*self.timesteps, self.i0_renoise_t)
                if self.i0_renoise_t
                else self.timesteps
            )
            times = torch.tensor(schedule, dtype=torch.float32, device="cpu")
            self.timestep_indices = {
                time: index for index, time in enumerate(times.tolist())
            }
            embeddings = tuple(
                self.timestep_embed(time.reshape(1).to(self.dtype)) for time in times
            )
            for block in self.vidu_blocks:
                block.precompute_adaln(embeddings)
            self.final_layer.precompute_adaln(embeddings)
        self.timestep_embed = None
        self.eval().requires_grad_(False)
        self.reset()

    def reset(self) -> None:
        self.history = tuple(() for _ in self.vidu_blocks)
        self.pending_i0_video_kv: tuple[tuple[Tensor, Tensor], ...] | None = None
        self.chunk_index = 0
        self.generator = self.grid = self.prompt = None
        self.caption_cache: list[AvatarCaptionKV] = []
        self.avatar_reference_inputs: tuple[Tensor, ...] | None = None
        self.avatar_reference_cache: list[AvatarReferenceKV] = []
        self.references = ()
        self.static_conditions = ()

    @torch.inference_mode()
    def infer(
        self,
        request: ViduS3AvatarBackboneRequest | ViduS3EditingBackboneRequest,
        *,
        on_step: Callable[[], None] | None = None,
    ) -> Tensor:
        avatar = self.task == "avatar"
        prefill = request.mode == "prefill"
        if not prefill and self.generator is None:
            raise RuntimeError("Call prefill before decode")
        new_prompt = prefill or (avatar and request.prompt is not None)
        prompt = (
            self.prepare_caption(request.prompt, request.prompt_mask)
            if new_prompt
            else self.prompt
        )
        # All denoising steps share the current prompt's clean caption KV.
        caption_cache = ([] if new_prompt else self.caption_cache) if avatar else None
        reference_cache = None
        head = audio = source = None
        channels = self.patch_embed[0].in_features
        grid = self.grid
        if avatar:
            if prefill:
                head = request.cond_video_latent
                grid = tuple(size // 16 for size in request.resolution)
                if (
                    head is None
                    or head.shape != (1, channels, 1, *grid)
                    or min(grid) < 1
                ):
                    raise ValueError(
                        f"cond_video_latent must have shape [1,{channels},1,{grid[0]},{grid[1]}]"
                    )
                head = head.detach().to(self.device, torch.float32)
            audio = self.prepare_audio(request, prefill)
            refs = self.prepare_references(request.references, 3)
            if request.cache_references and refs:
                # R tokens only attend to R and use fixed modulation and rotary positions.
                reference_cache = (
                    self.avatar_reference_cache
                    if not prefill
                    and request.references is self.avatar_reference_inputs
                    else []
                )
        else:
            source = request.source_latent
            if (
                source.ndim != 5
                or source.shape[:2] != (1, channels)
                or min(source.shape[2:]) < 1
            ):
                raise ValueError(f"source_latent must have shape [1,{channels},T,h,w]")
            grid = tuple(source.shape[-2:])
            if prefill:
                refs = self.prepare_references(request.reference_latents, 2)
            else:
                if grid != self.grid:
                    raise ValueError(
                        "source_latent spatial size cannot change after prefill"
                    )
                refs = self.references
            index = 0 if prefill or source.shape[2] == 1 else self.chunk_index
            source = source[:, :, index].unsqueeze(2).to(self.device, torch.float32)

        if prefill:
            self.reset()
            self.generator = torch.Generator(device="cpu").manual_seed(request.seed)
            self.grid = grid
            if not avatar:
                self.references = refs
        if head is not None:
            _, clean_history = self.forward_step(
                head,
                prompt,
                0,
                audio=audio,
                source=None,
                references=refs,
                save_kv=True,
                caption_pending=caption_cache,
            )
            if self.i0_renoise_t:
                noisy = renoise_avatar_head(
                    head.movedim(1, -1), self.i0_renoise_t, request.seed
                ).movedim(-1, 1)
                _, noisy_history = self.forward_step(
                    noisy,
                    prompt,
                    len(self.timesteps),
                    audio=audio,
                    source=None,
                    references=refs,
                    save_kv=True,
                    caption_kv=caption_cache,
                )
                self.pending_i0_video_kv = tuple(
                    (layer[0][0], layer[0][1]) for layer in noisy_history
                )
            self.history = clean_history
            self.chunk_index = 1
            video = head
        else:
            frames = 3 if avatar else 1
            # Keep the clean I0 until the rolling window has filled once.
            if (
                self.pending_i0_video_kv is not None
                and self.chunk_index == 1 + (self.cache_frames - 1) // frames
            ):
                self.history = tuple(
                    ((key, value, *history[0][2:]), *history[1:])
                    for (key, value), history in zip(
                        self.pending_i0_video_kv, self.history, strict=True
                    )
                )
                self.pending_i0_video_kv = None
            clean_sink = (
                avatar
                and self.sink_clean
                and self.chunk_index <= (self.sink_frames - 1) // frames
            )
            height, width = grid
            noise = torch.randn(
                (frames * height * width, channels),
                generator=self.generator,
                device="cpu",
                dtype=torch.float32,
            )
            video = (
                noise.to(self.device)
                .reshape(1, frames, height, width, channels)
                .permute(0, 4, 1, 2, 3)
            )
            # TP callers must agree on settings and geometry, as in eager execution.
            window = None
            if not avatar and len(self.timesteps) > 2:
                # Keep the starting history and phases for all evaluations.
                # The first evaluation populates each layer's workspace.
                history = self.history
                window = EditingWindow(
                    self.editing_positions(frames, height, width, len(history[0])),
                    history,
                    tuple({} for _ in history),
                )
            for evaluation, (t, next_t) in enumerate(
                zip(self.timesteps[:0:-1], self.timesteps[-2::-1])
            ):
                if on_step is not None and evaluation:
                    on_step()
                if window is None and caption_cache is None:
                    velocity = self(
                        video,
                        prompt,
                        t,
                        audio=audio,
                        source=source,
                        references=refs,
                        commit=next_t == 0.0,
                    )
                else:
                    step_source = (
                        None if window is not None and evaluation > 0 else source
                    )
                    velocity = self.forward_with_context(
                        video,
                        prompt,
                        t,
                        audio=audio,
                        source=step_source,
                        references=refs,
                        commit=next_t == 0.0 and not clean_sink,
                        editing_window=window,
                        caption_cache=caption_cache,
                        reference_cache=reference_cache,
                    )
                video = video + (next_t - t) * velocity
            if clean_sink:
                self.forward_with_context(
                    video,
                    prompt,
                    0.0,
                    audio=audio,
                    source=None,
                    references=refs,
                    commit=True,
                    caption_cache=caption_cache,
                    reference_cache=reference_cache,
                )
        result = video.contiguous()
        self.prompt = prompt
        if caption_cache is not None:
            self.caption_cache = caption_cache
        if reference_cache is not None:
            self.avatar_reference_inputs = request.references
            self.avatar_reference_cache = reference_cache
        elif self.avatar_reference_inputs is not None:
            self.avatar_reference_inputs = None
            self.avatar_reference_cache = []
        return result

    @torch.no_grad()
    def forward(
        self,
        video: Tensor,
        prompt: Tensor,
        timestep: float | Tensor,
        *,
        audio: Tensor | None = None,
        source: Tensor | None = None,
        references: tuple[Tensor, ...] = (),
        commit: bool = False,
    ) -> Tensor:
        """Predict at a configured timestep; a committed evaluation appends this chunk's KV."""
        return self.forward_with_context(
            video,
            prompt,
            timestep,
            audio=audio,
            source=source,
            references=references,
            commit=commit,
        )

    def forward_with_context(
        self,
        video: Tensor,
        prompt: Tensor,
        timestep: float | Tensor,
        *,
        audio: Tensor | None,
        source: Tensor | None,
        references: tuple[Tensor, ...],
        commit: bool,
        editing_window: EditingWindow | None = None,
        caption_cache: list[AvatarCaptionKV] | None = None,
        reference_cache: list[AvatarReferenceKV] | None = None,
    ) -> Tensor:
        time_key = torch.as_tensor(timestep, dtype=torch.float32, device="cpu").item()
        try:
            step = self.timestep_indices[time_key]
        except KeyError:
            raise ValueError(
                f"Timestep {time_key} is not in the precomputed schedule {self.timesteps}"
            ) from None
        velocity, pending = self.forward_step(
            video,
            prompt,
            step,
            audio=audio,
            source=source,
            references=references,
            save_kv=commit,
            editing_window=editing_window,
            caption_kv=caption_cache or None,
            caption_pending=caption_cache if not caption_cache else None,
            reference_kv=reference_cache or None,
            reference_pending=reference_cache if not reference_cache else None,
        )
        if commit:
            if self.task == "editing":
                self.commit_editing(pending)
            else:
                self.history = pending
                self.chunk_index += 1
        return velocity

    def forward_step(
        self,
        video: Tensor,
        prompt: Tensor | None,
        step: int,
        *,
        audio: Tensor | None,
        source: Tensor | None,
        references: tuple[Tensor, ...],
        save_kv: bool,
        editing_window: EditingWindow | None = None,
        caption_kv: list[AvatarCaptionKV] | None = None,
        caption_pending: list[AvatarCaptionKV] | None = None,
        reference_kv: list[AvatarReferenceKV] | None = None,
        reference_pending: list[AvatarReferenceKV] | None = None,
    ):
        frames, height, width = video.shape[2:]
        head_dim = self.patch_embed[0].out_features // self.num_heads
        reference_grids = (
            tuple(tuple(ref.shape[2:]) for ref in references)
            if reference_kv is None
            else ()
        )
        with torch.autocast(self.device.type, enabled=False):
            tokens = (
                video[0].permute(1, 2, 3, 0).flatten(0, 2).to(self.device, self.dtype)
            )
            x = self.patch_embed(split_sequence(tokens, self.tp_group))
            pending = []
            if self.task == "avatar":
                refs = x[:0]
                if reference_grids:
                    ref_tokens = torch.cat(
                        [ref[0].permute(1, 2, 3, 0).flatten(0, 2) for ref in references]
                    )
                    refs = self.patch_embed(
                        split_sequence(
                            ref_tokens.to(self.device, self.dtype), self.tp_group
                        )
                    )
                caption = (
                    self.c_embed(
                        split_sequence(
                            prompt.to(self.device, self.dtype), self.tp_group
                        )
                    )
                    if caption_kv is None
                    else None
                )
                cached = self.history[0]
                cached_frames = [
                    len(key) // (height * width) for key, _, _, _ in cached
                ]
                past_frames = sum(cached_frames)
                past_audio = sum(len(key) for _, _, key, _ in cached)
                audio_length = audio.shape[-1]
                audio = self.a_embed(
                    split_sequence(
                        audio[0].T.to(self.device, self.dtype), self.tp_group
                    )
                )
                pos = AvatarPositions(
                    video_rotary(
                        ((frames, height, width),),
                        past_frames,
                        head_dim,
                        self.device,
                        mode="exp",
                    ),
                    temporal_rotary(
                        past_audio,
                        audio_length,
                        head_dim // 4,
                        self.device,
                        mode="exp",
                        interpolation=self.rope_interpolate_factor,
                    ),
                    video_rotary(
                        ((past_frames, height, width),),
                        0,
                        head_dim,
                        self.device,
                        mode="exp",
                    ),
                    temporal_rotary(
                        0,
                        past_audio,
                        head_dim // 4,
                        self.device,
                        mode="exp",
                        interpolation=self.rope_interpolate_factor,
                    ),
                    video_rotary(
                        reference_grids,
                        0,
                        head_dim,
                        self.device,
                        mode="exp",
                        pinned=True,
                    )
                    if reference_grids
                    else None,
                    torch.tensor(
                        [
                            i
                            for i, shape in enumerate(reference_grids, 1)
                            for _ in range(math.prod(shape))
                        ],
                        device=self.device,
                        dtype=torch.long,
                    ),
                    tuple(math.prod(shape) for shape in reference_grids),
                    len(prompt),
                )
                for i, (block, history) in enumerate(
                    zip(self.vidu_blocks, self.history)
                ):
                    x, audio, refs, caption, current = block(
                        block.avatar,
                        x,
                        audio,
                        refs,
                        caption,
                        step,
                        pos,
                        history,
                        caption_kv=None if caption_kv is None else caption_kv[i],
                        caption_pending=caption_pending,
                        reference_kv=None if reference_kv is None else reference_kv[i],
                        reference_pending=reference_pending,
                    )
                    if save_kv:
                        pending.append((*history, current))
                if save_kv:
                    total, start, keep = past_frames + frames, 0, []
                    for i, count in enumerate((*cached_frames, frames)):
                        if total > self.cache_frames and start >= self.sink_frames:
                            total -= count
                        else:
                            keep.append(i)
                        start += count
                    pending = [tuple(history[i] for i in keep) for history in pending]
            else:
                if not self.static_conditions:
                    refs = x[:0]
                    if references:
                        ref_tokens = torch.cat(
                            [
                                ref[0].permute(1, 2, 3, 0).flatten(0, 2)
                                for ref in references
                            ]
                        )
                        refs = self.patch_embed(ref_tokens.to(self.device, self.dtype))
                    caption = self.c_embed(prompt.to(self.device, self.dtype))
                    reference_ropes = tuple(
                        video_rotary((shape,), 0, head_dim, self.device, mode="pow")
                        for shape in reference_grids
                    )
                    reference_segment = temporal_rotary(
                        2, 1, head_dim, self.device, mode="pow", dtype=self.dtype
                    )
                    conditions = []
                    for block in self.vidu_blocks:
                        refs, caption, condition = block(
                            block.prefill_editing,
                            refs,
                            caption,
                            reference_ropes,
                            reference_segment,
                        )
                        conditions.append(condition)
                    self.static_conditions = tuple(conditions)
                if source is not None:
                    tokens = (
                        source[0]
                        .permute(1, 2, 3, 0)
                        .flatten(0, 2)
                        .to(self.device, self.dtype)
                    )
                    source = self.patch_embed(split_sequence(tokens, self.tp_group))
                if editing_window is None:
                    histories = self.history
                    pos = self.editing_positions(
                        frames, height, width, len(histories[0])
                    )
                else:
                    histories, pos = editing_window.history, editing_window.positions
                cache_sink = self.chunk_index < self.sink_frames
                for i, block in enumerate(self.vidu_blocks):
                    history, condition = histories[i], self.static_conditions[i]
                    workspace = (
                        None if editing_window is None else editing_window.layers[i]
                    )

                    x, source, current = block(
                        block.editing,
                        x,
                        source,
                        step,
                        condition,
                        pos,
                        history,
                        cache_sink,
                        workspace=workspace,
                    )
                    if save_kv:
                        if workspace is not None:
                            workspace.clear()
                        pending.append(current)
            counts = sequence_counts(frames * height * width, self.tp_group)
            if self.task == "editing":
                x = gather_sequence(x, counts, self.tp_group)
            result = self.final_layer(x, step)
            if self.task == "avatar":
                result = gather_sequence(result, counts, self.tp_group)
        velocity = (
            result.float()
            .reshape(frames, height, width, -1)
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
            .contiguous()
        )
        return velocity, tuple(pending)

    def commit_editing(self, current: tuple[EditingKV, ...]) -> None:
        pending = []
        for history, kv in zip(self.history, current, strict=True):
            updated = (*history, kv)
            if len(updated) > self.cache_frames:
                updated = (
                    updated[: self.sink_frames]
                    + updated[-(self.cache_frames - self.sink_frames) :]
                )
            pending.append(updated)
        self.history = tuple(pending)
        self.chunk_index += 1

    def editing_positions(
        self, frames: int, height: int, width: int, past_frames: int
    ) -> EditingPositions:
        head_dim = self.patch_embed[0].out_features // self.num_heads
        return EditingPositions(
            video_rotary(
                ((frames, height, width),),
                past_frames,
                head_dim,
                self.device,
                mode="pow",
            ),
            video_rotary(
                ((max(0, past_frames - self.sink_frames), height, width),),
                self.sink_frames,
                head_dim,
                self.device,
                mode="pow",
            ),
            temporal_rotary(1, 1, head_dim, self.device, mode="pow", dtype=self.dtype),
            self.sink_frames,
        )

    def prepare_caption(self, prompt: Tensor | None, mask: Tensor | None) -> Tensor:
        if prompt is None:
            raise ValueError("Prefill requires a prompt")
        if prompt.ndim == 3 and prompt.shape[0] == 1:
            prompt = prompt[0]
        text_dim = self.c_embed.y_proj.in_features
        if prompt.ndim != 2 or prompt.shape[1] != text_dim:
            raise ValueError(
                f"prompt must have shape [L,{text_dim}] or [1,L,{text_dim}]"
            )
        if mask is not None:
            if mask.ndim == 2 and mask.shape[0] == 1:
                mask = mask[0]
            prompt = prompt[mask.to(device=prompt.device, dtype=torch.bool)]
        if not len(prompt):
            raise ValueError("prompt must contain unmasked embeddings")
        return prompt.detach().to(self.device, self.dtype, copy=True)

    def prepare_references(
        self, refs: tuple[Tensor, ...], limit: int
    ) -> tuple[Tensor, ...]:
        minimum = 1 if self.task == "editing" else 0
        if not minimum <= len(refs) <= limit:
            raise ValueError(f"MoE {self.task} accepts {minimum} to {limit} references")
        channels = self.patch_embed[0].in_features
        for ref in refs:
            if (
                ref.ndim != 5
                or ref.shape[:3] != (1, channels, 1)
                or min(ref.shape[-2:]) < 1
            ):
                raise ValueError(f"Reference must have shape [1,{channels},1,h,w]")
        return tuple(
            ref.detach().to(self.device, torch.float32, copy=self.task == "editing")
            for ref in refs
        )

    def prepare_audio(
        self, request: ViduS3AvatarBackboneRequest, prefill: bool
    ) -> Tensor:
        features = []
        for value, channels in (
            (request.audio_ref, self.dac_channels),
            (request.speech_cond, self.speech_channels),
        ):
            if value is None or value.ndim != 3 or value.shape[:2] != (1, channels):
                raise ValueError(
                    f"Avatar requires aligned DAC and Wav2Vec features shaped [1,{channels},T]"
                )
            features.append(value)
        tokens = features[0].shape[-1]
        if tokens != features[1].shape[-1]:
            raise ValueError("DAC and Wav2Vec features must have the same token length")
        count = 8 if prefill else 25
        start = 0
        if tokens != count:
            start = 0 if prefill else 8 + 25 * (self.chunk_index - 1)
            if tokens < 8 or (tokens - 8) % 25 or tokens < start + count:
                raise ValueError(
                    f"Avatar requires {count} audio tokens or a full 8+25N buffer covering this chunk"
                )
        return torch.cat(
            [
                value[..., start : start + count].to(self.device, torch.float32)
                for value in features
            ],
            dim=1,
        )
