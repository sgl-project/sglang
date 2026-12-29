"""Run one deterministic latent-flow correction for each ImageSR tile."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F

from sglang.multimodal_gen.configs.pipeline_configs.kandinsky_image_sr import (
    IMAGE_SR_LATENT_SCALE,
)
from sglang.multimodal_gen.configs.sample.kandinsky_image_sr import (
    CREATIVITY_TIMESTEPS,
    DEFAULT_CREATIVITY,
    TIMESTEP_TOLERANCE,
)
from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.decoding import DecodingStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.kandinsky_image_sr_image import (
    ImageSRTile,
    ImageSRTileGrid,
    flash_color_correction,
    flash_vae_pass,
    load_replica_rgb_pixels,
)
from sglang.multimodal_gen.runtime.utils.precision import (
    autocast_context,
    resolve_component_precision,
    resolve_decode_precision,
)

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.models.dits.kandinsky_image_sr import (
        KandinskyImageSRBakedTransformer3DModel,
    )
    from sglang.multimodal_gen.runtime.models.vaes.autoencoder import AutoencoderKL
    from sglang.multimodal_gen.runtime.server_args import ServerArgs


IMAGE_SR_TILE_SIZE = 1024
IMAGE_SR_TILE_OVERLAP = 0.25


class _ImageSRStep(NamedTuple):
    strength: float
    baked_index: torch.Tensor
    rope_positions: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    dit_dtype: torch.dtype
    vae_encode_dtype: torch.dtype
    vae_decode_dtype: torch.dtype


class KandinskyImageSRStage(PipelineStage):
    """Load RGB, correct each tile in latent space and blend the decoded image."""

    def __init__(
        self,
        vae: AutoencoderKL,
        transformer: KandinskyImageSRBakedTransformer3DModel,
    ) -> None:
        super().__init__()
        self.vae = vae
        self.transformer = transformer
        self.decoder = DecodingStage(vae=vae)

    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]:
        """Declare recurring per-tile access with explicit residency boundaries."""
        stage_name = self._component_stage_name(stage_name)
        return [
            ComponentUse(
                stage_name,
                component_name,
                phase=phase,
                allow_prefetch=False,
                release_after_use=True,
                start_at_stage_entry=False,
                target_dtype=dtype,
            )
            for component_name, phase, dtype in (
                ("vae", "encode", resolve_component_precision(server_args, "vae")),
                ("transformer", "correct", None),
                ("vae", "decode", resolve_decode_precision(server_args)),
            )
        ]

    @torch.no_grad()
    def forward(self, batch: Req, server_args: ServerArgs) -> OutputBatch:
        sampling = batch.sampling_params
        pixels = load_replica_rgb_pixels(sampling.source_image_path())
        sampling.validate_output_size(*pixels.shape[-2:])
        device = get_local_torch_device()
        step = self._prepare_step(batch, server_args, device)
        if self.transformer.is_flash:
            output = self._predict_flash(
                pixels.to(device), step, batch, server_args
            ).cpu()
        else:
            grid = ImageSRTileGrid(
                pixels,
                tile_size=IMAGE_SR_TILE_SIZE,
                upscale_factor=sampling.upscale_factor,
                overlap=IMAGE_SR_TILE_OVERLAP,
            )
            output = grid.blend(
                self._predict_tiles(grid, step, batch, server_args), device
            ).cpu()
        batch.height, batch.width = output.shape[-2:]
        return OutputBatch(
            output=output,
            output_size=(batch.height, batch.width, 1),
            metrics=batch.metrics,
        )

    def _predict_flash(
        self,
        pixels: torch.Tensor,
        step: _ImageSRStep,
        batch: Req,
        server_args: ServerArgs,
    ) -> torch.Tensor:
        """Run a single transformer pass over the shared, patch-aligned latent."""
        factor = batch.upscale_factor
        if factor != 1:
            pixels = F.interpolate(
                pixels, scale_factor=factor, mode="bicubic", align_corners=False
            ).clamp_(0, 1)
        h, w = pixels.shape[-2:]
        padded = F.pad(
            pixels,
            (0, max(496 - w, (-w) % 16), 0, max(496 - h, (-h) % 16)),
            mode="replicate",
        )

        def encode(tile: torch.Tensor) -> torch.Tensor:
            self.check_cancelled(batch)
            return self._encode_tile(tile, step)

        def decode(tile: torch.Tensor) -> torch.Tensor:
            self.check_cancelled(batch)
            return self._decode_tile(tile, step, server_args)

        latent = flash_vae_pass(
            encode, padded, IMAGE_SR_TILE_SIZE, IMAGE_SR_TILE_OVERLAP, encode=True
        )
        del padded
        corrected = self._correct_tile(latent, step, batch, server_args)
        decoded = flash_vae_pass(
            decode, corrected, IMAGE_SR_TILE_SIZE, IMAGE_SR_TILE_OVERLAP, encode=False
        )
        return flash_color_correction(decoded[..., :h, :w], pixels)

    def _prepare_step(
        self, batch: Req, server_args: ServerArgs, device: torch.device
    ) -> _ImageSRStep:
        strength = batch.one_step_t
        if strength is None:
            creativity = (
                DEFAULT_CREATIVITY if batch.creativity is None else batch.creativity
            )
            strength = CREATIVITY_TIMESTEPS[batch.upscale_factor][creativity]
        baked_timesteps = self.transformer.baked_timesteps
        index = min(
            range(len(baked_timesteps)),
            key=lambda i: abs(strength - baked_timesteps[i]),
        )
        if abs(strength - baked_timesteps[index]) > TIMESTEP_TOLERANCE:
            raise ValueError(
                f"Timestep {strength} is unavailable in this baked ImageSR checkpoint"
            )
        latent_side = self.transformer.baked_latent_size
        patch_t, patch_h, patch_w = self.transformer.patch_size
        return _ImageSRStep(
            strength=strength,
            baked_index=torch.full((1,), index, dtype=torch.int64, device=device),
            rope_positions=(
                torch.arange(1 // patch_t, device=device),
                torch.arange(latent_side // patch_h, device=device),
                torch.arange(latent_side // patch_w, device=device),
            ),
            dit_dtype=resolve_component_precision(server_args, "transformer"),
            vae_encode_dtype=resolve_component_precision(server_args, "vae"),
            vae_decode_dtype=resolve_decode_precision(server_args),
        )

    def _predict_tiles(
        self,
        grid: ImageSRTileGrid,
        step: _ImageSRStep,
        batch: Req,
        server_args: ServerArgs,
    ) -> Iterator[tuple[ImageSRTile, torch.Tensor]]:
        for cell in self.progress_bar(
            grid.cells(), total=len(grid.tops) * len(grid.lefts), batch=batch
        ):
            self.check_cancelled(batch)
            lq = self._encode_tile(grid.prepare(cell), step)
            corrected = self._correct_tile(lq, step, batch, server_args)
            yield cell, self._decode_tile(corrected, step, server_args)

    def _encode_tile(self, pixels: torch.Tensor, step: _ImageSRStep) -> torch.Tensor:
        vae_input = (pixels * 2.0 - 1.0).to(
            device=step.baked_index.device, dtype=step.vae_encode_dtype
        )
        with self.use_declared_component(
            component_name="vae", phase="encode", module=self.vae
        ) as vae:
            encoded = vae.encode(vae_input).latent_dist.mode()
        return encoded.float() * IMAGE_SR_LATENT_SCALE

    def _correct_tile(
        self, lq: torch.Tensor, step: _ImageSRStep, batch: Req, server_args: ServerArgs
    ) -> torch.Tensor:
        side = self.transformer.baked_latent_size
        if not self.transformer.is_flash:
            assert lq.shape == (1, self.transformer.in_visual_dim, side, side)
        visual = lq.permute(0, 2, 3, 1).unsqueeze(1).to(step.dit_dtype)
        with (
            self.use_declared_component(
                component_name="transformer", phase="correct", module=self.transformer
            ) as transformer,
            set_forward_context(
                current_timestep=0,
                attn_metadata=None,
                forward_batch=batch,
                quality=batch.quality,
            ),
            autocast_context(step.dit_dtype, server_args.disable_autocast),
        ):
            velocity = transformer(
                hidden_states=visual,
                visual_rope_pos=step.rope_positions,
                baked_timestep_indices=step.baked_index,
            )
        return lq - step.strength * velocity.squeeze(1).permute(0, 3, 1, 2).float()

    def _decode_tile(
        self, corrected: torch.Tensor, step: _ImageSRStep, server_args: ServerArgs
    ) -> torch.Tensor:
        with self.use_declared_component(
            component_name="vae", phase="decode", module=self.vae
        ):
            decoded = self.decoder.decode_raw(
                corrected, server_args, vae_dtype=step.vae_decode_dtype
            )
        return (decoded.float().clamp(-1.0, 1.0) + 1.0) * 0.5
