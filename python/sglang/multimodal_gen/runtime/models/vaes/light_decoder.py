# SPDX-License-Identifier: Apache-2.0
"""Lightweight decoders that trade reconstruction fidelity for decode cost.

A light decoder is loaded next to the model's full VAE and never replaces it.
It reads the latents the decoding stage receives, in the model's diffusion
space, and returns unit-range pixels in the layout of that VAE's output. Each
request picks a decoder through ``SamplingParams.vae_decoder``.
"""

import torch
from torch import nn

from sglang.multimodal_gen.runtime.models.vaes.tiny_autoencoder import (
    TinyImageDecoder,
    TinyVideoDecoder,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

VAE_DECODERS = ("full", "light")

# architecture -> (network, latent channels)
LIGHT_DECODER_ARCHS = {
    "taesd": (TinyImageDecoder, 4),
    "taesdxl": (TinyImageDecoder, 4),
    "taesd3": (TinyImageDecoder, 16),
    "taef1": (TinyImageDecoder, 16),
    "taef2": (TinyImageDecoder, 128),
    "taeqi2_1": (TinyImageDecoder, 64),
    "taehv": (TinyVideoDecoder, 16),
    "taew2_1": (TinyVideoDecoder, 16),
    "taew2_2": (TinyVideoDecoder, 48),
    "taehv1_5": (TinyVideoDecoder, 32),
    "taeh3": (TinyVideoDecoder, 24),
    "taeltx2": (TinyVideoDecoder, 128),
}

# LightX2V's LightTAE checkpoints reuse a TAEHV network but read VAE-space
# latents (before the model's latents_mean/std normalization).
VAE_SPACE_ARCHS = {"lighttaew2_1": "taew2_1"}

LIGHT_DECODER_ALIASES = {"taeltx_2": "taeltx2"}

# Bounds one activation of a video chunk at the full-resolution stage. On Wan
# 480p (RTX 5090) one latent frame per chunk decodes as fast as larger chunks
# and needs a quarter of the memory of 1 GiB chunks.
_VIDEO_CHUNK_BYTES = 256 << 20


def light_decoder_arch(pipeline_config) -> str | None:
    """The configured architecture, else the model's default, canonicalized."""
    arch = pipeline_config.light_decoder_arch
    return LIGHT_DECODER_ALIASES.get(arch, arch)


def validate_light_decoder_config(pipeline_config) -> None:
    path = pipeline_config.light_decoder_path
    arch = light_decoder_arch(pipeline_config)
    if getattr(pipeline_config, "light_decoder_spatial_parallel", False) and (
        not path or arch != "taeh3"
    ):
        raise ValueError(
            "--light-decoder-spatial-parallel requires a taeh3 light decoder "
            "and --light-decoder-path"
        )
    if pipeline_config.default_vae_decoder not in VAE_DECODERS:
        raise ValueError(
            f"default_vae_decoder must be one of {VAE_DECODERS}, "
            f"got {pipeline_config.default_vae_decoder!r}"
        )
    if not path:
        if pipeline_config.default_vae_decoder == "light":
            raise ValueError("--default-vae-decoder light needs --light-decoder-path")
        return
    if arch is None:
        raise ValueError(
            "This model has no default light decoder; set --light-decoder-arch "
            f"to one of {', '.join(LIGHT_DECODER_ARCHS)}"
        )
    if arch not in LIGHT_DECODER_ARCHS and arch not in VAE_SPACE_ARCHS:
        raise ValueError(
            f"Unknown light decoder architecture {pipeline_config.light_decoder_arch!r}; "
            f"choose from {', '.join([*LIGHT_DECODER_ARCHS, *VAE_SPACE_ARCHS, *LIGHT_DECODER_ALIASES])}"
        )
    if arch == "taeltx2":
        variant = getattr(
            pipeline_config.vae_config.arch_config, "video_decoder_variant", None
        )
        if variant != "ltx_2":
            raise ValueError(
                "taeltx2 targets the LTX-2 VAE; LTX-2.3/2.5 latents need separately "
                "trained weights"
            )


class LightDecoder(nn.Module):
    def __init__(
        self,
        arch: str,
        net: nn.Module,
        *,
        latents_mean: torch.Tensor | None = None,
        latents_std: torch.Tensor | None = None,
        spatial_parallel: bool = False,
        temporal_chunking: bool = True,
    ):
        super().__init__()
        self.arch = arch
        self.spatial_parallel = spatial_parallel
        self.temporal_chunking = temporal_chunking
        self.net = net
        self.is_video = isinstance(net, TinyVideoDecoder)
        # set for a VAE-space checkpoint, to undo the diffusion normalization
        self.latents_mean = latents_mean
        self.latents_std = latents_std

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def spatial_upscale(self) -> int:
        """Output pixels per latent position along each side."""
        net = self.net
        if self.is_video:
            return 8 * net.patch_size
        # F16 decoders (64 channels) and FLUX.2's 2x2-patchified latents
        return 16 if net.latent_channels in (64, 128) else 8

    @torch.no_grad()
    def decode(
        self, latents: torch.Tensor, *, chunk_bytes: int = _VIDEO_CHUNK_BYTES
    ) -> torch.Tensor | None:
        """Unit-range pixels; spatial decode peers return None after sending their tile."""
        # in its own dtype, also when called inside the denoising loop's autocast
        with torch.autocast(self.device.type, enabled=False):
            if self.spatial_parallel:
                from sglang.multimodal_gen.runtime.distributed import (
                    model_parallel_is_initialized,
                )
                from sglang.multimodal_gen.runtime.models.vaes.taeh3_spatial import (
                    decode_taeh3_spatial,
                )

                if self.arch != "taeh3":
                    raise ValueError("Spatial light decode supports only taeh3")
                if model_parallel_is_initialized():
                    return decode_taeh3_spatial(
                        latents, lambda tile: self._decode(tile, chunk_bytes)
                    )
            return self._decode(latents, chunk_bytes)

    def _decode(self, latents: torch.Tensor, chunk_bytes: int) -> torch.Tensor:
        if self.latents_mean is not None:
            shape = (1, -1) + (1,) * (latents.ndim - 2)
            latents = latents.to(self.device, torch.float32)
            latents = latents * self.latents_std.view(shape).to(latents)
            latents = latents + self.latents_mean.view(shape).to(latents)
        latents = latents.to(device=self.device, dtype=self.dtype)
        if not self.is_video:
            return self.net.decode(latents)
        if latents.shape[1] != self.net.latent_channels:
            raise ValueError(
                f"{self.arch} decodes {self.net.latent_channels}-channel latents, "
                f"got shape {tuple(latents.shape)}"
            )
        if not self.temporal_chunking:
            return self.net.decode(latents, chunk_frames=None)
        # The last stage holds 64 channels at 8x the latent size, four frames
        # per latent frame (eight for LTX-2).
        h, w = latents.shape[-2:]
        per_latent_frame = (
            64 * 64 * h * w * self.net.temporal_ratio * latents.element_size()
        )
        return self.net.decode(
            latents, chunk_frames=max(1, chunk_bytes // per_latent_frame)
        )


def _decoder_state(state: dict, expected: dict) -> dict:
    """Decoder tensors of a full or decoder-only TAESD/TAEHV checkpoint."""
    decoder_state, extras = {}, []
    for name, tensor in state.items():
        if name.startswith(("encoder.", "taesd_encoder.")) or name in (
            "vae_scale",
            "vae_shift",
        ):
            continue
        name = name.removeprefix("taesd_decoder.").removeprefix("decoder.")
        if name in expected:
            decoder_state[name] = tensor
        else:
            extras.append(name)
    if extras:
        raise ValueError(f"Unexpected light decoder weights: {extras[:8]}")
    return decoder_state


def load_light_decoder(
    path: str,
    arch: str,
    *,
    dtype: torch.dtype,
    device: torch.device,
    latents_mean=None,
    latents_std=None,
    spatial_parallel: bool = False,
    temporal_chunking: bool = True,
) -> LightDecoder:
    """``latents_mean``/``latents_std`` are the model's VAE latent statistics,
    needed by the VAE-space architectures."""
    from sglang.multimodal_gen.runtime.loader.weights.source import (
        materialize_weight,
        resolve_weight,
    )

    arch = LIGHT_DECODER_ALIASES.get(arch, arch)
    stats = {}
    if arch in VAE_SPACE_ARCHS:
        if latents_mean is None or latents_std is None:
            raise ValueError(f"{arch} needs the VAE's latents_mean and latents_std")
        stats = {
            "latents_mean": torch.tensor(latents_mean, dtype=torch.float32),
            "latents_std": torch.tensor(latents_std, dtype=torch.float32),
        }
    local_path = materialize_weight(resolve_weight(path))
    if local_path.endswith(".safetensors"):
        from safetensors.torch import load_file

        state = load_file(local_path, device="cpu")
    elif local_path.endswith((".pth", ".pt", ".bin")):
        state = torch.load(local_path, map_location="cpu", weights_only=True)
    else:
        raise ValueError("Light decoder weights must be safetensors, pth, pt or bin")
    if not isinstance(state, dict):
        raise ValueError("Light decoder checkpoint must hold a tensor state dict")
    net_cls, channels = LIGHT_DECODER_ARCHS[VAE_SPACE_ARCHS.get(arch, arch)]
    net = net_cls(channels)
    net.decoder.load_state_dict(
        _decoder_state(state, net.decoder.state_dict()), strict=True
    )
    net = net.eval().requires_grad_(False).to(device=device, dtype=dtype)
    stats = {name: value.to(device) for name, value in stats.items()}
    return LightDecoder(
        arch,
        net,
        spatial_parallel=spatial_parallel,
        temporal_chunking=temporal_chunking,
        **stats,
    )


# component name -> light decoder loaded beside that VAE
_LIGHT_DECODERS: dict[str, LightDecoder] = {}


def get_light_decoder(component_name: str) -> LightDecoder | None:
    return _LIGHT_DECODERS.get(component_name)


def register_light_decoder(component_name: str, decoder: LightDecoder | None) -> None:
    if decoder is None:
        _LIGHT_DECODERS.pop(component_name, None)
    else:
        _LIGHT_DECODERS[component_name] = decoder


def maybe_load_light_decoder(server_args, component_name: str) -> None:
    """Load the configured light decoder beside the visual VAE, once."""
    pipeline_config = server_args.pipeline_config
    if (
        not pipeline_config.light_decoder_path
        or component_name not in ("vae", "video_vae")
        or component_name in _LIGHT_DECODERS
    ):
        return
    from sglang.multimodal_gen.runtime.distributed import get_local_torch_device

    device = get_local_torch_device()
    # fp16 is what the TAESD/TAEHV checkpoints are trained and served in
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    arch = light_decoder_arch(pipeline_config)
    vae_arch = pipeline_config.vae_config.arch_config
    decoder = load_light_decoder(
        pipeline_config.light_decoder_path,
        arch,
        dtype=dtype,
        device=device,
        latents_mean=getattr(vae_arch, "latents_mean", None),
        latents_std=getattr(vae_arch, "latents_std", None),
        spatial_parallel=pipeline_config.light_decoder_spatial_parallel,
        temporal_chunking=pipeline_config.light_decoder_temporal_chunking,
    )
    register_light_decoder(component_name, decoder)
    logger.info(
        "Loaded light decoder %s (%.1f MiB) beside %s from %s",
        arch,
        sum(p.numel() * p.element_size() for p in decoder.parameters()) / 2**20,
        component_name,
        pipeline_config.light_decoder_path,
    )


def requested_vae_decoder(batch, server_args) -> str:
    choice = getattr(batch.sampling_params, "vae_decoder", None)
    return choice or server_args.pipeline_config.default_vae_decoder


def requested_light_decoder(
    batch, server_args, component_name: str
) -> LightDecoder | None:
    """The light decoder this request chose, or None for the full VAE."""
    if requested_vae_decoder(batch, server_args) != "light":
        return None
    decoder = get_light_decoder(component_name)
    if decoder is None:
        raise ValueError(
            'vae_decoder="light" needs a light decoder; start the server with '
            "--light-decoder-path"
        )
    return decoder
