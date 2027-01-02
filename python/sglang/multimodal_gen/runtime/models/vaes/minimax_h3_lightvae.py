# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 LightVAE loaded beside the full video VAE.

Weight layout conversion follows ModelTC/LightVAE's comfyui/h3_vae.py:
https://github.com/ModelTC/LightVAE
"""

import json
from copy import deepcopy

import torch
from safetensors import safe_open

from sglang.multimodal_gen.configs.models.vaes.minimax_h3_video import (
    MiniMaxH3VideoVAEConfig,
)
from sglang.multimodal_gen.runtime.loader.utils import (
    _load_safetensors_file,
    initialize_model,
    load_model_state_dict,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.vaes.light_decoder import LightDecoder
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import MiniMaxH3VideoVAE
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.precision import (
    autocast_context,
    autocast_enabled,
)

logger = init_logger(__name__)


def _native_decoder_state(state, heads):
    converted = {}
    for name, tensor in state.items():
        if ".ff.net.0.proj." in name:
            up, gate = tensor.chunk(2, dim=0)
            tensor = torch.cat((gate, up), dim=0)
        name = (
            name.replace(".attn.to_out.0.", ".attn.to_out.")
            .replace("decoder.proj_in.", "decoder.x_embedder.")
            .replace(".ff.net.0.proj.", ".ff.w1.")
            .replace(".ff.net.2.", ".ff.w2.")
        )
        if name in converted:
            raise ValueError(f"Duplicate LightVAE tensor after conversion: {name}")
        converted[name] = tensor
    for name in list(converted):
        if ".attn.to_q." not in name:
            continue
        keys = [name.replace(".to_q.", f".to_{part}.") for part in ("q", "k", "v")]
        tensors = [converted.pop(key) for key in keys]
        shape = tensors[0].shape
        if any(t.shape != shape for t in tensors) or shape[0] % heads:
            raise ValueError(f"Invalid LightVAE QKV shapes at {name}")
        packed = torch.stack([t.reshape(heads, -1, *shape[1:]) for t in tensors], dim=1)
        converted[name.replace(".to_q.", ".to_qkv.")] = packed.reshape(
            3 * shape[0], *shape[1:]
        )
    return converted


def _load_decoder_weights(
    vae: MiniMaxH3VideoVAE, state: dict[str, torch.Tensor]
) -> None:
    """Load converted decoder weights with strict state-dict checks."""
    # Unused native training buffer, absent from the Diffusers export.
    mask_token = vae.decoder.state_dict().get("mask_token")
    if mask_token is not None and "decoder.mask_token" not in state:
        state["decoder.mask_token"] = torch.zeros(
            mask_token.shape, dtype=mask_token.dtype
        )
    for prefix, module in (
        ("decoder.", vae.decoder),
        ("post_quant_conv.", vae.post_quant_conv),
    ):
        load_model_state_dict(
            module,
            {
                name[len(prefix) :]: tensor
                for name, tensor in state.items()
                if name.startswith(prefix)
            },
            strict=True,
            assign=next(module.parameters()).device.type == "cpu",
        )


class MiniMaxH3LightVAE(LightDecoder):
    """Decode diffusion-space H3 latents to unit-range BCTHW video."""

    net: MiniMaxH3VideoVAE

    def __init__(self, vae, *, dtype, disable_autocast=False):
        super().__init__("lightvae", vae)
        self.is_video = True
        self.decode_dtype = dtype
        self.disable_autocast = disable_autocast
        arch = vae.sglang_config.arch_config
        if arch.latents_mean is None or arch.latents_std is None:
            raise ValueError(
                "H3 LightVAE requires the model's latents_mean and latents_std"
            )
        for name in ("latents_mean", "latents_std"):
            self.register_buffer(
                f"_{name}",
                torch.tensor(
                    getattr(arch, name), dtype=torch.float32, device=self.device
                ).reshape(1, 24, 1, 1, 1),
                persistent=False,
            )

    @property
    def spatial_upscale(self) -> int:
        return self.net.vae_ratio

    @torch.no_grad()
    def decode(self, latents: torch.Tensor, **_) -> torch.Tensor:
        with torch.autocast(self.device.type, enabled=False):
            raw = latents.to(device=self.device, dtype=torch.float32)
            raw = raw * self._latents_std + self._latents_mean
        with (
            set_forward_context(current_timestep=0, attn_metadata=None),
            autocast_context(self.decode_dtype, self.disable_autocast),
        ):
            pixels = self.net.decode_base(raw)
        return self.net.processor.revert_tensor(pixels)


def load_minimax_h3_lightvae_decoder(
    path: str,
    vae_config: MiniMaxH3VideoVAEConfig,
    *,
    dtype: torch.dtype,
    device: torch.device,
    disable_autocast: bool = False,
) -> MiniMaxH3LightVAE:
    """Build a separate decoder-only H3 VAE using the base model's configuration."""
    if (
        not isinstance(vae_config, MiniMaxH3VideoVAEConfig)
        or vae_config.arch_config.vit_decoder_2d
    ):
        raise ValueError(
            "LightVAE requires the native MiniMax H3 video VAE configuration"
        )
    with safe_open(path, framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if "architecture" not in metadata:
            raise ValueError("LightVAE checkpoint is missing architecture metadata")
        architecture = json.loads(metadata["architecture"])
        if not isinstance(architecture, dict):
            raise ValueError("LightVAE architecture must be a JSON object")
        try:
            depth = len(architecture["kept_layers"])
        except (KeyError, TypeError) as exc:
            raise ValueError("Invalid LightVAE kept_layers metadata") from exc

    config = deepcopy(vae_config)
    config.load_encoder = False
    config.load_decoder = True
    original_depth = config.arch_config.vit_decoder_kwargs.get("num_layers", 24)
    config.arch_config.vit_decoder_kwargs["num_layers"] = depth
    vae = initialize_model(
        MiniMaxH3VideoVAE, {"config": config}, torch.float32, torch.device("cpu")
    )
    state = _load_safetensors_file(path)
    if not state or any(not tensor.is_floating_point() for tensor in state.values()):
        raise ValueError(
            "Use lightvae-lite-h3-decoder.safetensors, the non-INT8 decoder"
        )
    state = _native_decoder_state(state, vae.decoder.config.heads)
    _load_decoder_weights(vae, state)
    if autocast_enabled(dtype, disable_autocast):
        vae.prepare_decoder_autocast_weights(dtype)
    vae = vae.eval().requires_grad_(False).to(device=device)
    logger.info(
        "MiniMax H3 LightVAE loaded beside the full VAE: %d -> %d decoder blocks from %s",
        original_depth,
        depth,
        path,
    )
    return (
        MiniMaxH3LightVAE(vae, dtype=dtype, disable_autocast=disable_autocast)
        .eval()
        .requires_grad_(False)
    )
