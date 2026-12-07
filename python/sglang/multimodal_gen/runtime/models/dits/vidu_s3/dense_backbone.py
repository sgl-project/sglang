# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (transformer/models/dense_backbone.py).
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path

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

from .cuda_graph import graph_runner, graphs_enabled
from .dense import (
    KV,
    ChunkKV,
    DenseBlock,
    EditingConditions,
    EditingPositions,
    FinalLayer,
    RMSNorm,
)
from .layers import (
    CaptionEmbedding,
    TimestepEmbedding,
    renoise_avatar_head,
    validate_i0_renoise_t,
)
from .quantized import prepare_int8_weights
from .requests import (
    ViduS3AvatarBackboneRequest,
    ViduS3EditingBackboneRequest,
)

HEAD_AUDIO, BODY_AUDIO, BODY_FRAMES = 8, 25, 3


def _has_prefix_cache_space(video: Tensor) -> bool:
    # The per-layer buffers cost several GiB at native video resolutions.
    return (
        video.device.type != "cuda"
        or torch.cuda.mem_get_info(video.device)[0] >= 16 * 1024**3
    )


class ViduS3DenseBackbone(nn.Module, LayerwiseOffloadableModuleMixin):
    """S2 Mini Avatar and Editing. Checkpoint dimensions and stream options stay separate."""

    ALLOWED_GEMM_BACKENDS = frozenset({"int8", "bf16"})
    DEFAULT_GEMM_BACKEND = "int8"

    layer_names = ["vidu_blocks"]

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        subfolder: str | None = None,
        device: str | int | torch.device | None = None,
        dtype: str | torch.dtype = "bf16",
        gemm_backend: str | None = None,
        task: str = "avatar",
        timesteps: Sequence[float] | None = None,
        sink_frame_num: int | None = None,
        kv_cache_max_frames: int | None = None,
        i0_renoise_t: float = 0.0,
        sink_clean: bool = True,
        cp_group: dist.ProcessGroup | None = None,
        tp_group=None,
        reuse_editing_source_kv: bool = False,
        cache_denoising_prefixes: bool = True,
    ) -> None:
        super().__init__()
        if task not in ("avatar", "editing"):
            raise ValueError(f"Unknown task: {task!r}")
        avatar = task == "avatar"
        self.i0_renoise_t = validate_i0_renoise_t(i0_renoise_t) if avatar else 0.0
        if not isinstance(sink_clean, bool):
            raise ValueError("sink_clean must be boolean")
        self.sink_clean = sink_clean
        gemm_backend = (
            self.DEFAULT_GEMM_BACKEND if gemm_backend is None else gemm_backend
        )
        if gemm_backend not in self.ALLOWED_GEMM_BACKENDS:
            raise ValueError(
                f"Mini gemm_backend must be 'int8' or 'bf16', got {gemm_backend!r}"
            )
        self.task, self.gemm_backend = task, gemm_backend
        self.device = (
            torch.device("cuda", device)
            if isinstance(device, int)
            else torch.device(device or "cuda")
        )
        if dtype != torch.bfloat16 and not (
            isinstance(dtype, str) and dtype.lower() == "bf16"
        ):
            raise ValueError("Mini requires BF16 activations")
        self.dtype = torch.bfloat16
        if timesteps is None:
            timesteps = (0.0, 0.75, 0.953125, 1.0) if avatar else (0.0, 0.75, 1.0)
        self.timesteps = tuple(float(t) for t in timesteps)
        self.cache_denoising_prefixes = cache_denoising_prefixes
        self.reuse_editing_source_kv = (
            reuse_editing_source_kv
            and not avatar
            and gemm_backend == "int8"
            and len(self.timesteps) > 2
        )
        if (
            len(self.timesteps) < 2
            or self.timesteps[0] != 0
            or self.timesteps[-1] != 1
            or not all(s < t for s, t in zip(self.timesteps, self.timesteps[1:]))
        ):
            raise ValueError("Euler timesteps must strictly increase from 0 to 1")
        sink_frame_num = (
            (4 if avatar else 1) if sink_frame_num is None else sink_frame_num
        )
        kv_cache_max_frames = (
            (19 if avatar else 7)
            if kv_cache_max_frames is None
            else kv_cache_max_frames
        )
        chunk_frames = BODY_FRAMES if avatar else 1
        if (
            not 1 <= sink_frame_num < kv_cache_max_frames
            or (sink_frame_num - 1) % chunk_frames
            or (kv_cache_max_frames - sink_frame_num) % chunk_frames
        ):
            raise ValueError(
                "KV cache must retain the head plus whole chunks, with a nonempty rolling window"
            )
        self.sink_chunks = 1 + (sink_frame_num - 1) // chunk_frames
        self.window_chunks = (kv_cache_max_frames - sink_frame_num) // chunk_frames

        if path is None:
            raise ValueError("Mini requires a checkpoint path")
        config, self.path = resolve_checkpoint(path, subfolder)
        hidden, heads = config["hidden_size"], config["num_attention_heads"]
        depth, ffn = config["num_layers"], config["ffn_hidden_size"]
        if heads <= 0 or hidden <= 0 or hidden % (16 * heads) or depth <= 0:
            raise ValueError(
                "The network needs positive depth and a head dimension divisible by 16"
            )
        self.num_heads = heads
        cp_size = dist.get_world_size(cp_group) if cp_group is not None else 1
        if heads % cp_size:
            raise ValueError("Attention heads must be divisible by the CP group size")
        self.cp_group = cp_group = cp_group if cp_size > 1 else None
        reference_embeddings = 0
        if avatar:
            self.dac_channels = config["dac_channels"]
            self.speech_channels = config["speech_channels"]
            reference_embeddings = config.get("reference_embeddings", 0)
            if reference_embeddings and reference_embeddings < 4:
                raise ValueError(
                    "Avatar identity embeddings must cover the main video and three references"
                )
            self.rope_interpolate_factor = config["rope_interpolate_factor"]
            if (
                not math.isfinite(self.rope_interpolate_factor)
                or self.rope_interpolate_factor <= 0
            ):
                raise ValueError("rope_interpolate_factor must be positive and finite")
        with torch.device("meta"):
            self.patch_embed = nn.Sequential(
                nn.Linear(config["video_channels"], hidden, dtype=self.dtype),
                RMSNorm(hidden, dtype=self.dtype),
            )
            if avatar:
                self.a_embed = nn.Sequential(
                    nn.Linear(
                        self.dac_channels + self.speech_channels,
                        hidden,
                        dtype=self.dtype,
                    ),
                    RMSNorm(hidden, dtype=self.dtype),
                )
            self.c_embed = CaptionEmbedding(
                config["text_dim"],
                hidden,
                config["caption_length"],
                dtype=self.dtype,
                buffer_dtype=self.dtype,
            )
            self.timestep_embed = TimestepEmbedding(
                hidden, fp32_silu=avatar, dtype=self.dtype
            )
            self.vidu_blocks = nn.ModuleList(
                DenseBlock(
                    hidden,
                    heads,
                    ffn,
                    avatar=avatar,
                    last=i == depth - 1,
                    quantized=gemm_backend == "int8",
                    dtype=self.dtype,
                    cp_group=cp_group,
                    tp_group=tp_group,
                    reference_embeddings=reference_embeddings,
                )
                for i in range(depth)
            )
            self.final_layer = FinalLayer(
                hidden, config["video_channels"], dtype=self.dtype
            )
        unused_checkpoint_keys = set()
        if not avatar:
            # Some Mini Editing exports retain the dormant audio branch.
            audio_parameters = (
                "a_adamod.modulate_proj.bias",
                "a_adamod.modulate_proj.weight",
                "a_mlp.linear_fc1.weight",
                "a_mlp.linear_fc1.weight_scale",
                "a_mlp.linear_fc2.weight",
                "a_mlp.linear_fc2.weight_scale",
                "self_attention.a_qkv.weight",
                "self_attention.a_qkv.weight_scale",
                "self_attention.a_proj.weight",
                "self_attention.a_proj.weight_scale",
                "self_attention.a_q_layernorm.weight",
                "self_attention.a_k_layernorm.weight",
            )
            unused_checkpoint_keys.update(
                ("a_embed.0.bias", "a_embed.0.weight", "a_embed.1.weight")
            )
            unused_checkpoint_keys.update(
                f"vidu_blocks.{index}.{name}"
                for index in range(depth)
                for name in audio_parameters
            )
        load_weights(self, self.path, unused_checkpoint_keys=unused_checkpoint_keys)
        prepare_int8_weights(self, self.device)
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            schedule = (
                (*self.timesteps, self.i0_renoise_t)
                if self.i0_renoise_t
                else self.timesteps
            )
            embeddings = tuple(
                self.timestep_embed(
                    torch.tensor([time], dtype=self.dtype, device="cpu")
                )
                for time in schedule
            )
            for block in self.vidu_blocks:
                block.precompute_adaln(embeddings)
            self.final_layer.precompute_adaln(embeddings)
        self.timestep_embed = None
        self.eval().requires_grad_(False)
        self.reset()

    @torch.inference_mode()
    @torch.autocast("cuda", enabled=False)
    def infer(
        self,
        request: ViduS3AvatarBackboneRequest | ViduS3EditingBackboneRequest,
        *,
        on_step: Callable[[], None] | None = None,
    ) -> Tensor:
        if self.task == "editing":
            return self.infer_editing(request, on_step=on_step)
        prefill = request.mode == "prefill"
        channels = self.patch_embed[0].in_features
        head_dim = self.patch_embed[0].out_features // self.num_heads
        pending_i0 = None if prefill else self.pending_i0_video_kv
        if prefill:
            head = request.cond_video_latent
            grid = tuple(size // 16 for size in request.resolution)
            if head is None or head.shape != (1, channels, 1, *grid) or min(grid) < 1:
                raise ValueError(
                    f"cond_video_latent must have shape [1,{channels},1,{grid[0]},{grid[1]}]"
                )
            generator = torch.Generator(device="cpu").manual_seed(request.seed)
            chunk, frames, cache = 0, 1, ()
        else:
            grid, generator = self.grid, self.generator
            if generator is None:
                raise RuntimeError("Mini Avatar requires a prefill before decode")
            chunk, frames, cache = self.chunk_index, BODY_FRAMES, self.cache
            if (
                pending_i0 is not None
                and chunk == self.sink_chunks + self.window_chunks
            ):
                cache = (ChunkKV(pending_i0, cache[0].audio), *cache[1:])
                pending_i0 = None

        caption = self.prepare_caption(request, prefill)
        dac, audio = self.prepare_audio(request, chunk)
        if len(request.references) > 3:
            raise ValueError("Mini accepts at most three references")
        refs, ref_grids = [], []
        for ref in request.references:
            if ref.ndim != 5 or ref.shape[:3] != (1, channels, 1):
                raise ValueError(f"Reference must have shape [1,{channels},1,h,w]")
            ref_grids.append(tuple(ref.shape[2:]))
            refs.append(ref[0, :, 0].flatten(1).T.to(self.device, self.dtype))
        ref_rope = (
            video_rotary(ref_grids, 0, head_dim, self.device, mode="exp2", pinned=True)
            if refs
            else None
        )
        reference_ids = torch.tensor(
            [
                index
                for index, shape in enumerate(ref_grids, 1)
                for _ in range(math.prod(shape))
            ],
            device=self.device,
            dtype=torch.long,
        )

        height, width = grid
        history_frames = sum(len(part.video[0].key) for part in cache) // (
            height * width
        )
        history_audio = sum(len(part.audio[0].key) for part in cache)
        history_rope = video_rotary(
            [(history_frames, height, width)], 0, head_dim, self.device, mode="exp2"
        )
        video_rope = video_rotary(
            [(frames, height, width)],
            history_frames,
            head_dim,
            self.device,
            mode="exp2",
        )
        audio_rope = temporal_rotary(
            history_audio,
            len(dac),
            head_dim // 4,
            self.device,
            mode="exp2",
            interpolation=self.rope_interpolate_factor,
        )
        audio_history_rope = temporal_rotary(
            0,
            history_audio,
            head_dim // 4,
            self.device,
            mode="exp2",
            interpolation=self.rope_interpolate_factor,
        )

        caption_counts = sequence_counts(len(caption), self.cp_group)
        caption_tokens = self.c_embed(split_sequence(caption, self.cp_group))
        audio_tokens = self.a_embed(split_sequence(audio, self.cp_group))
        reference_tokens = (
            self.patch_embed(split_sequence(torch.cat(refs), self.cp_group))
            if refs
            else None
        )
        conditions, new_audio = [], []
        for i, block in enumerate(self.vidu_blocks):
            caption_tokens, audio_tokens, reference_tokens, condition, raw_audio = (
                block(
                    block.prepare_conditions,
                    caption_tokens,
                    audio_tokens,
                    reference_tokens,
                    [part.audio[i] for part in cache],
                    audio_rope,
                    audio_history_rope,
                    ref_rope,
                    reference_ids,
                    caption_counts,
                )
            )
            conditions.append(condition)
            new_audio.append(raw_audio)

        if prefill:
            head_tokens = head[0, :, 0].flatten(1).T
            video = split_sequence(
                head_tokens.to(self.device, self.dtype), self.cp_group
            )
            _, new_video = self(
                video, 0, conditions, cache, video_rope, history_rope, write=True
            )
            if self.i0_renoise_t:
                noisy = renoise_avatar_head(
                    head_tokens.to(self.device, torch.float32),
                    self.i0_renoise_t,
                    request.seed,
                )
                _, pending_i0 = self(
                    split_sequence(noisy.to(self.dtype), self.cp_group),
                    len(self.timesteps),
                    conditions,
                    cache,
                    video_rope,
                    history_rope,
                    write=True,
                )
        else:
            video = torch.randn(
                (frames * height * width, channels),
                generator=generator,
                device="cpu",
                dtype=torch.float32,
            )
            video = video.to(self.device, self.dtype).float()
            video = split_sequence(video, self.cp_group)
            in_sink = self.sink_clean and chunk < self.sink_chunks
            # History and static condition KV stay invariant across Euler steps of one chunk.
            step_kv_cache = (
                []
                if self.cache_denoising_prefixes and _has_prefix_cache_space(video)
                else None
            )
            for step in range(len(self.timesteps) - 1, 0, -1):
                if on_step is not None and step < len(self.timesteps) - 1:
                    on_step()
                s, t = self.timesteps[step - 1], self.timesteps[step]
                velocity, new_video = self(
                    video.to(self.dtype),
                    step,
                    conditions,
                    cache,
                    video_rope,
                    history_rope,
                    write=not in_sink and step == 1,
                    step_kv_cache=step_kv_cache,
                )
                video = video + velocity * (s - t)
            video = video.to(self.dtype)
            if in_sink:
                _, new_video = self(
                    video,
                    0,
                    conditions,
                    cache,
                    video_rope,
                    history_rope,
                    write=True,
                    step_kv_cache=step_kv_cache,
                )

        cache = (*cache, ChunkKV(new_video, new_audio))
        if len(cache) > self.sink_chunks + self.window_chunks:
            cache = cache[: self.sink_chunks] + cache[-self.window_chunks :]
        self.pending_i0_video_kv = pending_i0
        self.cache, self.chunk_index = cache, chunk + 1
        self.grid, self.prompt, self.generator = grid, caption, generator
        video = gather_sequence(
            video,
            sequence_counts(frames * height * width, self.cp_group),
            self.cp_group,
        )
        video = (
            video.reshape(frames, height, width, channels)
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
            .contiguous()
        )
        return video

    def infer_editing(
        self,
        request: ViduS3EditingBackboneRequest,
        *,
        on_step: Callable[[], None] | None = None,
    ) -> Tensor:
        prefill = request.mode == "prefill"
        chunk = 0 if prefill else self.chunk_index
        if not prefill and self.generator is None:
            raise RuntimeError("Mini Editing requires a prefill before decode")

        channels = self.patch_embed[0].in_features
        source = request.source_latent
        if (
            source.ndim != 5
            or source.shape[:2] != (1, channels)
            or min(source.shape[2:]) < 1
        ):
            raise ValueError(f"source_latent must have shape [1,{channels},T,h,w]")
        source_frames, height, width = source.shape[2:]
        grid = (height, width)
        if not prefill and grid != self.grid:
            raise ValueError("source_latent spatial size cannot change without reset")
        index = 0 if source_frames == 1 else chunk
        source = source[0, :, index].flatten(1).T.to(self.device, self.dtype)

        head_dim = self.patch_embed[0].out_features // self.num_heads
        if prefill:
            references = request.reference_latents
            if not 1 <= len(references) <= 2:
                raise ValueError(
                    "Mini Editing requires one or two reference latents on prefill"
                )
            ref_grids = []
            for reference in references:
                if (
                    reference.ndim != 5
                    or reference.shape[:3] != (1, channels, 1)
                    or min(reference.shape[-2:]) < 1
                ):
                    raise ValueError(f"Reference must have shape [1,{channels},1,h,w]")
                ref_grids.append(tuple(reference.shape[2:]))
            caption = self.prepare_caption(request, prefill=True)
            # Each reference starts at T=0 with its own spatial grid. Both use segment 2.
            reference_rope = video_rotary(
                ref_grids,
                0,
                head_dim,
                self.device,
                mode="pow",
                pinned=len(references) > 1,
            )
            reference_segment = temporal_rotary(
                2, 1, head_dim, self.device, mode="pow", dtype=self.dtype
            )
            generator = torch.Generator(device="cpu").manual_seed(request.seed)
            self.reset()
            reference = references[0][0, :, 0].flatten(1).T.to(self.device, self.dtype)
            if len(references) == 2:
                reference = torch.cat(
                    (
                        reference,
                        references[1][0, :, 0].flatten(1).T.to(self.device, self.dtype),
                    )
                )
            reference = self.patch_embed(reference)
            caption = self.c_embed(caption)
            conditions = []
            for block in self.vidu_blocks:
                reference, caption, condition = block(
                    block.prefill_editing,
                    reference,
                    caption,
                    reference_rope,
                    reference_segment,
                )
                conditions.append(condition)
            self.static_conditions = tuple(conditions)
        else:
            # Publish the advanced RNG together with the successful chunk's KV.
            generator = self.generator.clone_state()

        cache = self.editing_cache
        sink_count = min(self.sink_chunks, len(cache))
        source_segment = temporal_rotary(
            1, 1, head_dim, self.device, mode="pow", dtype=self.dtype
        )
        pos = EditingPositions(
            video_rotary(
                [(1, height, width)], len(cache), head_dim, self.device, mode="pow"
            ),
            video_rotary(
                [(len(cache) - sink_count, height, width)],
                sink_count,
                head_dim,
                self.device,
                mode="pow",
            ),
            source_segment,
            sink_count,
        )

        video = torch.randn(
            (height * width, channels),
            generator=generator,
            device="cpu",
            dtype=torch.float32,
        ).to(self.device)
        video, current = self.editing_denoise(
            video,
            source,
            pos,
            cache,
            cache_sink=chunk < self.sink_chunks,
            on_step=on_step,
        )
        cache = (*cache, current)
        if len(cache) > self.sink_chunks + self.window_chunks:
            cache = cache[: self.sink_chunks] + cache[-self.window_chunks :]
        self.editing_cache, self.chunk_index = cache, chunk + 1
        self.grid, self.generator = grid, generator
        return video.T.reshape(1, channels, 1, height, width).contiguous()

    def forward(
        self,
        video,
        step: int,
        conditions,
        cache,
        video_rope,
        history_rope,
        *,
        write: bool,
        step_kv_cache: list | None = None,
    ):
        video = self.patch_embed(video)
        saved = []
        reuse_step_kv = bool(step_kv_cache)
        for i, (block, condition) in enumerate(zip(self.vidu_blocks, conditions)):
            video, kv, step_kv = block(
                block.forward_avatar,
                video,
                step,
                condition,
                [part.video[i] for part in cache],
                video_rope,
                history_rope,
                step_kv=step_kv_cache[i] if reuse_step_kv else None,
                cache_step_kv=step_kv_cache is not None,
                return_kv=write,
            )
            if step_kv_cache is not None and not reuse_step_kv:
                step_kv_cache.append(step_kv)
            if write:
                saved.append(kv)
        return self.final_layer(video, step), saved

    def editing_step(
        self,
        video,
        source,
        step,
        pos,
        cache,
        *,
        cache_sink,
        write,
        source_cache,
        prefix_cache=None,
    ):
        video = self.patch_embed(split_sequence(video, self.cp_group))
        reuse_source = bool(source_cache)
        reuse_prefix = bool(prefix_cache)
        source = (
            None
            if reuse_source
            else self.patch_embed(split_sequence(source, self.cp_group))
        )
        saved = []
        for i, block in enumerate(self.vidu_blocks):
            conditions, history = (
                self.static_conditions[i],
                [part[i] for part in cache],
            )
            video, source, video_kv, source_kv, prefix_kv = block(
                block.forward_editing,
                video,
                source,
                step,
                conditions,
                history,
                pos,
                cache_sink=cache_sink,
                source_kv=source_cache[i] if reuse_source else None,
                prefix_kv=prefix_cache[i] if reuse_prefix else None,
                cache_prefix_kv=prefix_cache is not None,
                return_kv=write,
            )
            if source_cache is not None and not reuse_source:
                source_cache.append(source_kv)
            if prefix_cache is not None and not reuse_prefix:
                prefix_cache.append(prefix_kv)
            if write:
                saved.append(video_kv)
        video = gather_sequence(
            video, sequence_counts(pos.video.cos.shape[0], self.cp_group), self.cp_group
        )
        return self.final_layer(video, step).float(), saved

    def _editing_step_graphed(
        self,
        *,
        video,
        source,
        step,
        pos,
        cache,
        cache_sink,
        write,
        conditions,
        source_kv,
        prefix_kv,
    ):
        """editing_step with every tensor it reads or produces as an argument or result.

        A captured graph replays fixed addresses, so the prefill conditions and the
        reused source KV come in as inputs and fresh source KV goes out as a result.
        """
        collect = source_kv == ()
        source_cache = list(source_kv) if source_kv is not None else None
        collect_prefix = prefix_kv == ()
        prefix_cache = list(prefix_kv) if prefix_kv is not None else None
        held, self.static_conditions = self.static_conditions, conditions
        try:
            velocity, saved = self.editing_step(
                video,
                source,
                step,
                pos,
                cache,
                cache_sink=cache_sink,
                write=write,
                source_cache=source_cache,
                prefix_cache=prefix_cache,
            )
        finally:
            self.static_conditions = held
        return (
            velocity,
            saved,
            tuple(source_cache) if collect else None,
            tuple(prefix_cache) if collect_prefix else None,
        )

    def editing_denoise(self, video, source, pos, cache, *, cache_sink, on_step=None):
        # Source frames attend only to themselves and use modulation at t=0.
        # Keep their per-layer keys and values (and invariant history/ref/caption
        # KV prefixes) for this single denoising window.
        source_cache: list[KV] | None = [] if self.reuse_editing_source_kv else None
        prefix_cache: list[KV] | None = (
            []
            if self.cache_denoising_prefixes
            and len(self.timesteps) > 2
            and _has_prefix_cache_space(video)
            else None
        )
        for step in range(len(self.timesteps) - 1, 0, -1):
            if on_step is not None and step < len(self.timesteps) - 1:
                on_step()
            s, t = self.timesteps[step - 1], self.timesteps[step]
            if graphs_enabled(video.device):
                runner = graph_runner(self, "_bcg_editing", self._editing_step_graphed)
                velocity, current, fresh, fresh_prefix = runner(
                    video=video.to(self.dtype),
                    source=source,
                    step=step,
                    pos=pos,
                    cache=cache,
                    cache_sink=cache_sink,
                    write=step == 1,
                    conditions=self.static_conditions,
                    source_kv=None if source_cache is None else tuple(source_cache),
                    prefix_kv=None if prefix_cache is None else tuple(prefix_cache),
                )
                if fresh is not None:
                    source_cache.extend(fresh)
                if fresh_prefix is not None:
                    prefix_cache.extend(fresh_prefix)
            else:
                velocity, current = self.editing_step(
                    video.to(self.dtype),
                    source,
                    step,
                    pos,
                    cache,
                    cache_sink=cache_sink,
                    write=step == 1,
                    source_cache=source_cache,
                    prefix_cache=prefix_cache,
                )
            video = video + velocity * (s - t)
        return video, current

    def reset(self) -> None:
        self.cache: tuple[ChunkKV, ...] = ()
        self.pending_i0_video_kv: list[KV] | None = None
        self.editing_cache: tuple[list[KV], ...] = ()
        self.static_conditions: tuple[EditingConditions, ...] = ()
        self.chunk_index = 0
        self.grid = self.prompt = self.generator = None

    def prepare_caption(
        self,
        request: ViduS3AvatarBackboneRequest | ViduS3EditingBackboneRequest,
        prefill: bool,
    ) -> Tensor:
        prompt, mask = request.prompt, request.prompt_mask
        if prompt is None:
            if not prefill and mask is None:
                return self.prompt
            raise ValueError(
                "Mini requires a prompt on prefill and whenever a mask is supplied"
            )
        if prompt.ndim == 3 and prompt.shape[0] == 1:
            prompt = prompt[0]
        text_dim = self.c_embed.y_proj.in_features
        if prompt.ndim != 2 or prompt.shape[1] != text_dim:
            raise ValueError(
                f"Mini prompt must have shape [1,T,{text_dim}] or [T,{text_dim}]"
            )
        if mask is not None:
            if mask.ndim == 2 and mask.shape[0] == 1:
                mask = mask[0]
            prompt = prompt[mask.to(device=prompt.device, dtype=torch.bool)]
        if not 0 < len(prompt) <= len(self.c_embed.y_embedding):
            raise ValueError(
                "Prompt length is outside the checkpoint's caption capacity"
            )
        return prompt.to(self.device, self.dtype, copy=True)

    def prepare_audio(
        self, request: ViduS3AvatarBackboneRequest, chunk: int
    ) -> tuple[Tensor, Tensor]:
        features = []
        for value, channels in (
            (request.audio_ref, self.dac_channels),
            (request.speech_cond, self.speech_channels),
        ):
            if value is None or value.ndim != 3 or value.shape[:2] != (1, channels):
                raise ValueError(
                    f"Mini requires aligned DAC and Wav2Vec features shaped [1,{channels},T]"
                )
            features.append(value[0].T)
        dac, speech = features
        if len(dac) != len(speech):
            raise ValueError("DAC and Wav2Vec must be aligned to the same token grid")
        count = HEAD_AUDIO if chunk == 0 else BODY_AUDIO
        if len(dac) != count:
            start = 0 if chunk == 0 else HEAD_AUDIO + (chunk - 1) * BODY_AUDIO
            if (len(dac) - HEAD_AUDIO) % BODY_AUDIO or len(dac) < start + count:
                raise ValueError(
                    f"Chunk {chunk} needs {count} audio tokens or an aligned 8+25N timeline"
                )
            dac, speech = dac[start : start + count], speech[start : start + count]
        dac = dac.to(self.device, self.dtype)
        return dac, torch.cat((dac, speech.to(self.device, self.dtype)), dim=-1)
