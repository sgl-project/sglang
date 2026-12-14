# SPDX-License-Identifier: Apache-2.0
"""IC-LoRA reference conditioning for the one-stage LTX-2 pipeline.

Mirrors diffusers' ``LTX2InContextPipeline._encode_reference_conditions``: each
reference video is VAE-encoded at the target size divided by
``reference_downscale_factor`` and packed. ``LTX2DenoisingStage`` appends the
tokens after the noisy target tokens with timestep 0 and RoPE positions on the
target grid, and drops them from the DiT output.
"""

import os
import weakref
from typing import TYPE_CHECKING
from urllib.parse import urlparse

import numpy as np
import torch

from sglang.multimodal_gen.runtime.distributed import (
    get_local_torch_device,
    get_sp_world_size,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.image_encoding import (
    LTX2ImageEncodingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2.denoising import (
    LTX2_REFERENCE_KEY,
)
from sglang.multimodal_gen.runtime.server_args import (
    ServerArgs,
    is_ltx2_two_stage_pipeline_name,
)
from sglang.multimodal_gen.runtime.utils.vision import load_image, load_video

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import (
        LoRAPipeline,
    )

_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


class LTX2ReferenceEncodingStage(LTX2ImageEncodingStage):
    """Encode ``batch.reference_video_path`` into clean IC-LoRA reference tokens.

    Populates ``batch.extra["ltx2_reference"]`` with ``latents`` (packed
    [B, S_ref, D], all references concatenated), ``grids`` (latent frames,
    height, width per reference) and ``downscale_factors`` (one per reference).
    """

    deduplicated_output_fields = ()

    def __init__(self, vae, pipeline: "LoRAPipeline") -> None:
        super().__init__(vae=vae)
        # weak: the pipeline owns this stage
        self._pipeline = weakref.ref(pipeline)

    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]:
        if self.vae is None:
            return []
        return [ComponentUse(self._component_stage_name(stage_name), "vae")]

    def build_dedup_fingerprint(self, batch: Req, server_args: ServerArgs) -> int:
        return id(batch)

    def _adapter_downscale_factor(self) -> int:
        """`reference_downscale_factor` from the active adapters' metadata, else 1."""
        metadata = self._pipeline().get_active_adapter_metadata("transformer")
        factors = {
            int(m["reference_downscale_factor"])
            for m in metadata
            if "reference_downscale_factor" in m
        }
        if len(factors) > 1:
            raise ValueError(
                f"Active LoRA adapters disagree on reference_downscale_factor "
                f"({sorted(factors)}); pass reference_downscale_factor in the request."
            )
        return factors.pop() if factors else 1

    def _resolve_downscale_factors(self, batch: Req, num_references: int) -> list[int]:
        """One factor per reference: the request's int or list, else the adapter's."""
        factor = batch.reference_downscale_factor
        if factor is None:
            factors = [self._adapter_downscale_factor()] * num_references
        elif isinstance(factor, (list, tuple)):
            if len(factor) != num_references:
                raise ValueError(
                    f"reference_downscale_factor has {len(factor)} entries for "
                    f"{num_references} reference(s)."
                )
            factors = [int(f) for f in factor]
        else:
            factors = [int(factor)] * num_references
        if any(f < 1 for f in factors):
            raise ValueError(f"reference_downscale_factor must be >= 1, got {factors}.")
        return factors

    @staticmethod
    def _reference_size(
        width: int, height: int, factor: int, vae_scale_factor: int
    ) -> tuple[int, int]:
        """(width, height) / factor, rounded down to the VAE grid (as diffusers' video processor does)."""
        ref_width = width // factor // vae_scale_factor * vae_scale_factor
        ref_height = height // factor // vae_scale_factor * vae_scale_factor
        if ref_width == 0 or ref_height == 0:
            raise ValueError(
                f"Reference size {width}x{height} / {factor} is below the VAE grid "
                f"({vae_scale_factor} px)."
            )
        return ref_width, ref_height

    @staticmethod
    def _load_reference_frames(path: str, max_frames: int, temporal_compression: int):
        if os.path.splitext(urlparse(path).path)[1].lower() in _IMAGE_EXTENSIONS:
            frames = [load_image(path)]
        else:
            frames = load_video(path, max_frames=max_frames)
        # the VAE compresses time by `temporal_compression` after the first frame
        count = (len(frames) - 1) // temporal_compression * temporal_compression + 1
        return np.stack([np.asarray(f.convert("RGB")) for f in frames[:count]])

    @staticmethod
    def _frames_to_video_tensor(
        frames: np.ndarray,
        *,
        width: int,
        height: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """uint8 [F, H, W, 3] -> [1, 3, F, height, width] in [-1, 1]; scale-to-cover + center-crop.

        Bilinear with antialiasing, like the PIL resize in diffusers' video processor.
        """
        video = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2).float()
        src_h, src_w = video.shape[2], video.shape[3]
        if (src_h, src_w) != (height, width):
            scale = max(height / src_h, width / src_w)
            new_h, new_w = round(src_h * scale), round(src_w * scale)
            video = torch.nn.functional.interpolate(
                video,
                size=(new_h, new_w),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            top, left = (new_h - height) // 2, (new_w - width) // 2
            video = video[:, :, top : top + height, left : left + width]
        video = video / 127.5 - 1.0
        return video.permute(1, 0, 2, 3).unsqueeze(0).to(dtype)

    @staticmethod
    def _validate(batch: Req, server_args: ServerArgs) -> None:
        if is_ltx2_two_stage_pipeline_name(server_args.pipeline_class_name):
            raise ValueError(
                "IC-LoRA reference conditioning supports the one-stage LTX2Pipeline only."
            )
        if get_sp_world_size() > 1:
            raise ValueError(
                "IC-LoRA reference conditioning does not support sequence parallelism yet."
            )
        if batch.use_diffusion_decoder:
            raise ValueError(
                "IC-LoRA reference conditioning does not support the diffusion decoder yet."
            )

    @torch.no_grad()
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        batch.extra.pop(LTX2_REFERENCE_KEY, None)
        paths = batch.reference_video_path
        if not paths:
            return batch
        paths = paths if isinstance(paths, list) else [paths]
        self._validate(batch, server_args)
        if self.vae is None:
            raise ValueError("VAE must be provided for LTX-2 reference conditioning.")

        pipeline_config = server_args.pipeline_config
        factors = self._resolve_downscale_factors(batch, len(paths))
        vae_sf = int(pipeline_config.vae_scale_factor)
        ref_sizes = [
            self._reference_size(int(batch.width), int(batch.height), f, vae_sf)
            for f in factors
        ]

        device = get_local_torch_device()
        dtype = batch.latents.dtype
        latents, grids = [], []
        with self.use_declared_component(
            component_name="vae", module=self.vae, target_dtype=dtype
        ) as vae:
            self.vae = vae
            for path, (ref_width, ref_height) in zip(paths, ref_sizes):
                frames = self._load_reference_frames(
                    path,
                    int(batch.num_frames),
                    int(pipeline_config.vae_temporal_compression),
                )
                video = self._frames_to_video_tensor(
                    frames,
                    width=ref_width,
                    height=ref_height,
                    device=device,
                    dtype=dtype,
                )
                # Whole-frame encode, as in diffusers and the LTX trainer: spatial
                # VAE tiles shift the reference latents (about 5 dB of parity).
                latent = self._vae_encode(
                    video, server_args, batch.generator, tiling=False
                )
                grids.append(tuple(int(d) for d in latent.shape[2:]))
                latents.append(
                    pipeline_config.maybe_pack_latents(latent, latent.shape[0], batch)
                )

        batch.extra[LTX2_REFERENCE_KEY] = {
            "latents": torch.cat(latents, dim=1).to(dtype),
            "grids": grids,
            "downscale_factors": factors,
        }
        if batch.debug:
            self.log_info(
                "%d reference(s), %d tokens, grids=%s, downscale=%s",
                len(paths),
                sum(f * h * w for f, h, w in grids),
                grids,
                factors,
            )
        return batch
