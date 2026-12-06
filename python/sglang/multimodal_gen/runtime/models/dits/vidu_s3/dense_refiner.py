# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (transformer/models/dense_refiner.py).
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch
import torch.distributed as dist
from torch import Tensor, nn

from sglang.kernels.ops.attention.vidu_s3_rope import (
    RotaryPhases,
    temporal_rotary,
    video_rotary,
)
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

from .layers import TimestepEmbedding
from .quantized import hold_int8_weights_in_bf16
from .refiner import FinalLayer, LatentUpscaler, RefinerBlock, RMSNorm
from .requests import (
    ViduS3AvatarRefinerRequest,
    ViduS3EditingRefinerRequest,
)

Positions = tuple[Tensor | int, RotaryPhases, RotaryPhases | None]


class ViduS3DenseRefiner(nn.Module, LayerwiseOffloadableModuleMixin):
    """A learned 2x upscaler followed by one t=0.5 refinement step."""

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
        cp_group: dist.ProcessGroup | None = None,
        tp_group=None,
    ) -> None:
        super().__init__()
        if task not in ("avatar", "editing"):
            raise ValueError(f"Unknown task: {task!r}")
        gemm_backend = (
            self.DEFAULT_GEMM_BACKEND if gemm_backend is None else gemm_backend
        )
        if gemm_backend not in self.ALLOWED_GEMM_BACKENDS:
            raise ValueError(
                f"Refiner gemm_backend must be 'int8' or 'bf16', got {gemm_backend!r}"
            )
        if dtype != torch.bfloat16 and not (
            isinstance(dtype, str) and dtype.lower() == "bf16"
        ):
            raise ValueError("Refiner requires BF16 activations")
        if device is None:
            device = "cuda"
        self.device = (
            torch.device("cuda", device)
            if isinstance(device, int)
            else torch.device(device)
        )
        if self.device.type != "cuda":
            raise ValueError("Refiner requires a CUDA device")
        self.task, self.gemm_backend, self.dtype = task, gemm_backend, torch.bfloat16
        self.cp_group = cp_group

        if path is None:
            raise ValueError("Refiner requires a checkpoint path")
        config, self.path = resolve_checkpoint(path, subfolder)
        hidden, heads = config["hidden_size"], config["num_attention_heads"]
        depth, ffn = config["num_layers"], config["ffn_hidden_size"]
        avatar = task == "avatar"
        channels = config["video_channels"]
        dac_channels = config["dac_channels"] if avatar else 0
        if heads <= 0 or hidden <= 0 or hidden % (16 * heads) or depth <= 0:
            raise ValueError(
                "The network needs positive depth and a head dimension divisible by 16"
            )
        self.num_heads = heads
        cp_size = dist.get_world_size(cp_group) if cp_group is not None else 1
        if heads % cp_size:
            raise ValueError("Attention heads must be divisible by the CP group size")
        if cp_size == 1:
            self.cp_group = cp_group = None
        elif dist.get_backend(cp_group) != dist.Backend.NCCL:
            raise ValueError("Refiner requires an NCCL CP group")
        self.rope_interpolate_factor = (
            config["rope_interpolate_factor"] if avatar else 1.0
        )
        if (
            not math.isfinite(self.rope_interpolate_factor)
            or self.rope_interpolate_factor <= 0
        ):
            raise ValueError("rope_interpolate_factor must be positive and finite")
        with torch.device("meta"):
            self.patch_embed = nn.Sequential(
                nn.Linear(channels, hidden, dtype=torch.bfloat16), RMSNorm(hidden)
            )
            self.a_embed = (
                nn.Sequential(
                    nn.Linear(dac_channels, hidden, dtype=torch.bfloat16),
                    RMSNorm(hidden),
                )
                if avatar
                else None
            )
            self.timestep_embed = TimestepEmbedding(hidden, dtype=torch.bfloat16)
            self.vidu_blocks = nn.ModuleList(
                RefinerBlock(
                    hidden,
                    heads,
                    ffn,
                    avatar=avatar,
                    quantized=gemm_backend == "int8",
                    cp_group=cp_group,
                    tp_group=tp_group,
                )
                for _ in range(depth)
            )
            self.final_layer = FinalLayer(hidden, channels)
            self.upscaler = LatentUpscaler(
                channels, config["upscaler_channels"], config["upscaler_blocks"]
            ).float()
        load_weights(self, self.path)
        hold_int8_weights_in_bf16(self, self.device)
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            embeddings = tuple(
                self.timestep_embed(
                    torch.tensor([time], dtype=self.dtype, device="cpu")
                )
                for time in (0.0, 0.5)
            )
            for block in self.vidu_blocks:
                block.precompute_adaln(embeddings)
            self.final_layer.precompute_adaln(embeddings)
        self.timestep_embed = None
        self.eval().requires_grad_(False)
        self.reset()

    @torch.inference_mode()
    def infer(
        self, request: ViduS3AvatarRefinerRequest | ViduS3EditingRefinerRequest
    ) -> Tensor:
        avatar = self.task == "avatar"
        video = request.video_latent
        channels = self.patch_embed[0].in_features
        if video.ndim != 5 or video.shape[:2] != (1, channels):
            raise ValueError(f"video_latent must have shape [1,{channels},T,h,w]")
        frames, height, width = video.shape[2:]
        previous = self.previous_lr
        first = previous is None
        start, seed = request.latent_start, request.seed
        if start != self.next_start:
            raise ValueError(f"Expected latent_start={self.next_start}, got {start!r}")
        if avatar:
            body = frames - int(first)
            if not 1 <= body <= 3:
                raise ValueError(
                    "Avatar needs an LR head plus 1–3 body frames on its first call; later calls take 1–3 body frames"
                )
        elif frames != 1:
            raise ValueError("Editing requires one LR frame per call")
        reference = request.reference_latent
        prefix = int(avatar or not first)
        if prefix:
            shape = (1, channels, 1, 2 * height, 2 * width)
            if reference is None or reference.shape != shape:
                raise ValueError(
                    f"{self.task} refiner requires an HR reference_latent shaped {shape}"
                )
        elif reference is not None:
            raise ValueError("The first Editing chunk must have reference_latent=None")
        dac = audio = None
        if avatar:
            dac = request.audio_ref
            count, dac_channels = round(25 * body / 3), self.a_embed[0].in_features
            if dac is None or dac.shape != (1, dac_channels, count):
                raise ValueError(
                    f"Avatar requires DAC audio_ref shaped [1,{dac_channels},{count}]"
                )
            dac = dac.to(self.device, self.dtype)
            audio = (
                dac
                if self.dac_tail is None
                else torch.cat((self.dac_tail, dac), dim=-1)
            )

        video = video.to(self.device, torch.float32)
        window = video if first else torch.cat((previous, video), dim=2)
        first_new = start + int(avatar and first)
        with torch.autocast(self.device.type, enabled=False):
            state = self.upscaler(window)
            if reference is not None:
                state[:, :, :1] = reference.to(self.device, torch.float32)
            new = state[:, :, prefix:]
            for offset in range(new.shape[2]):
                # Keep the existing per-frame seed convention independent of chunk boundaries.
                key = f"astra-windowed-refiner-v1:{seed}:{first_new + offset}".encode(
                    "ascii"
                )
                noise_seed = (
                    int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % 2**63
                )
                generator = torch.Generator(device=self.device).manual_seed(noise_seed)
                frame = new[0, :, offset]
                noise = torch.randn(
                    frame.shape,
                    generator=generator,
                    device=self.device,
                    dtype=torch.float32,
                )
                frame.copy_(0.5 * frame + 0.5 * noise)
            velocity = self.forward_with_positions(
                state, audio, self.prepare_positions(state, audio)
            )
            new.sub_(0.5 * velocity[:, :, prefix:])
        self.previous_lr = video[:, :, -1:].clone()
        self.dac_tail = None if dac is None else dac[..., -2:].clone()
        self.next_start = start + frames
        return state if avatar and first else new

    def prepare_positions(self, state: Tensor, audio_ref: Tensor | None) -> Positions:
        _, _, frames, height, width = state.shape
        avatar = self.task == "avatar"
        head_dim = self.patch_embed[0].out_features // self.num_heads
        video_rope = video_rotary(
            ((frames, height, width),), 0, head_dim, state.device, mode="exp"
        )
        if not avatar:
            counts = sequence_counts(frames * height * width, self.cp_group)
            rank = dist.get_rank(self.cp_group) if self.cp_group is not None else 0
            start = sum(counts[:rank])
            boundary = (frames - 1) * height * width
            if start >= boundary or start + counts[rank] <= boundary:
                return int(start >= boundary), video_rope, None
        selector = torch.arange(frames, device=state.device) >= (
            1 if avatar else frames - 1
        )
        selector = selector.repeat_interleave(height * width)
        selector = split_sequence(selector, self.cp_group)
        audio_rope = None
        if avatar:
            audio_rope = temporal_rotary(
                0,
                audio_ref.shape[-1],
                head_dim // 4,
                state.device,
                mode="exp",
                interpolation=self.rope_interpolate_factor,
            )
        return selector, video_rope, audio_rope

    def forward_with_positions(
        self, state: Tensor, audio_ref: Tensor | None, positions: Positions
    ) -> Tensor:
        batch, _, frames, height, width = state.shape
        selector, video_rope, audio_rope = positions
        video = state.permute(2, 3, 4, 0, 1).flatten(0, 2).to(self.dtype)
        video = self.patch_embed(split_sequence(video, self.cp_group).transpose(0, 1))
        audio = None
        if self.task == "avatar":
            audio = audio_ref.permute(2, 0, 1).to(self.dtype)
            audio = self.a_embed(split_sequence(audio, self.cp_group).transpose(0, 1))
        for block in self.vidu_blocks:
            video, audio = block(video, audio, selector, video_rope, audio_rope)
        velocity = self.final_layer(video, selector).transpose(0, 1)
        velocity = gather_sequence(
            velocity,
            sequence_counts(frames * height * width, self.cp_group),
            self.cp_group,
        )
        return (
            velocity.reshape(frames, height, width, batch, -1)
            .permute(3, 4, 0, 1, 2)
            .float()
        )

    def reset(self) -> None:
        self.previous_lr = self.dac_tail = None
        self.next_start = 0
