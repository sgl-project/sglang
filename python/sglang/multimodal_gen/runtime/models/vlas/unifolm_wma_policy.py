# SPDX-License-Identifier: Apache-2.0
"""UnifoLM-WMA-0 policy: the assembled networks, and loading of their checkpoint file."""

from __future__ import annotations

import pickle
import re
from collections.abc import Iterable
from functools import partial
from pathlib import Path

import msgspec
import torch
from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint
from torch import Tensor, nn

from sglang.multimodal_gen.configs.models.encoders.clip import (
    CLIPTextArchConfig,
    CLIPTextConfig,
    CLIPVisionArchConfig,
    CLIPVisionConfig,
)
from sglang.multimodal_gen.configs.models.vaes.stable_diffusion import (
    StableDiffusionVAEArchConfig,
    StableDiffusionVAEConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.unifolm_wma import (
    UnifoLMWMAArch,
    UnifoLMWMAPipelineConfig,
)
from sglang.multimodal_gen.runtime.loader.utils import finalize_loaded_model
from sglang.multimodal_gen.runtime.models.encoders.clip import (
    CLIPTextModel,
    CLIPVisionModel,
)
from sglang.multimodal_gen.runtime.models.vaes.autoencoder import AutoencoderKL
from sglang.multimodal_gen.runtime.models.vlas.unifolm_wma_conditioning import (
    ActionTokenProjector,
    ImageResampler,
    VectorProjector,
    build_frame_context,
)
from sglang.multimodal_gen.runtime.models.vlas.unifolm_wma_heads import (
    STATE_LAYERS,
    ActionHead,
)
from sglang.multimodal_gen.runtime.models.vlas.unifolm_wma_unet import (
    ContextKV,
    UnifoLMVideoUNet,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.precision import precision_to_dtype
from sglang.multimodal_gen.runtime.vla.unifolm_wma.processor import UnifoLMWMAInputs
from sglang.multimodal_gen.runtime.vla.unifolm_wma.sampler import (
    JointSample,
    UnifoLMWMANoise,
    joint_sample,
)

logger = init_logger(__name__)

# CLIP ViT-H/14.
_CLIP_HEADS = 16
_CLIP_VISION_LAYERS = 32
# Of 24: the text tokens are taken before the last layer.
_CLIP_TEXT_LAYERS = 23
_VAE_DOWN_BLOCKS = ("DownEncoderBlock2D",) * 4
_VAE_UP_BLOCKS = ("UpDecoderBlock2D",) * 4

# ===== Checkpoint names =====

# On every tensor name in a file that DeepSpeed training wrote.
_DEEPSPEED_PREFIX = "_forward_module."
# A file of bare weights has thousands of top-level keys.
_MAX_LISTED_KEYS = 40
_VAE_PREFIX = "first_stage_model."
# Component of each checkpoint prefix; the first match counts.
_COMPONENTS = {
    "model.diffusion_model.action_unet.": "action_head",
    "model.diffusion_model.state_unet.": "state_head",
    "model.diffusion_model.action_token_projector.": "action_token_projector",
    "model.diffusion_model.": "unet",
    _VAE_PREFIX: "vae",
    "cond_stage_model.model.": "text_encoder",
    "embedder.model.visual.": "image_encoder",
    "image_proj_model.": "image_resampler",
    "state_projector.": "state_projector",
    "action_projector.": "action_projector",
}
# Components that run at every sampling step, the only ones that may leave fp32.
_DENOISING_NETWORKS = ("unet", "action_head", "state_head")
# Parameters of the policy model itself, returned as a component of this name.
_OWN_COMPONENT = "policy"
_OWN_PARAMETERS = ("agent_state_pos_emb", "agent_action_pos_emb")

_HEADS = r"model\.diffusion_model\.(action|state)_unet\."
_SKIPPED = re.compile(
    "|".join(
        (
            # Training copy of the action head.
            r"dp_ema_model\..+",
            # Noise schedules, which the sampler computes itself.
            r"betas|scale_arr|alphas_cumprod(_prev)?",
            r"(sqrt|sqrt_one_minus|log_one_minus|sqrt_recip|sqrt_recipm1)_alphas_cumprod",
            r"posterior_(variance|log_variance_clipped|mean_coef1|mean_coef2)",
            r"cond_pos_emb",
            r"cond_stage_model\.model\.(text_projection|logit_scale)",
            r"cond_stage_model\.model\.transformer\.resblocks\.23\..+",
            # Text half of the image encoder's CLIP, and its contrastive output.
            r"embedder\.model\.(text_projection|logit_scale|positional_embedding)",
            r"embedder\.model\.(token_embedding\.weight|ln_final\..+)",
            r"embedder\.model\.visual\.(proj|ln_post\..+)",
            # Never used by the heads.
            _HEADS + r"(proj_in_horizon\..+|proj_out_horizon\..+)",
            _HEADS + r"obs_encoder\._dummy_variable",
            # Coordinate grids, which KeypointLayer computes itself.
            _HEADS + r"obs_encoder\.spatial_softmax\.pos_[xy]",
            _HEADS + r"spatial_softmax_blocks\.[0-3]\.pos_[xy]",
        )
    )
)
# The file has a keypoint layer per hidden state, but only the first four are distinct.
_KEYPOINT_LAYER = re.compile(rf"({_HEADS}spatial_softmax_blocks)\.([0-3])\.(.+)")
_KEYPOINT_REPEATS = {
    str(layer): tuple(
        state
        for state, state_layer in enumerate(STATE_LAYERS)
        if state_layer == layer and state != layer
    )
    for layer in set(STATE_LAYERS)
}

_UNET_NAMES = {
    "time_embed.0.": "time_embed.linear_1.",
    "time_embed.2.": "time_embed.linear_2.",
    "fps_embedding.0.": "fps_embedding.linear_1.",
    "fps_embedding.2.": "fps_embedding.linear_2.",
    ".0.op.": ".0.conv.",
    ".in_layers.0.": ".norm1.",
    ".in_layers.2.": ".conv1.",
    ".emb_layers.1.": ".time_emb_proj.",
    ".out_layers.0.": ".norm2.",
    ".out_layers.3.": ".conv2.",
    ".skip_connection.": ".conv_shortcut.",
}
_CLIP_NAMES = {
    "transformer.resblocks.": "encoder.layers.",
    ".ln_1.": ".layer_norm1.",
    ".ln_2.": ".layer_norm2.",
    # Both sides keep the query, key and value projections joined, in this order.
    ".attn.in_proj_": ".self_attn.qkv_proj.",
    ".attn.out_proj.": ".self_attn.proj.",
    ".mlp.c_fc.": ".mlp.fc1.",
    ".mlp.c_proj.": ".mlp.fc2.",
    "positional_embedding": "embeddings.position_embedding.weight",
    "token_embedding.": "embeddings.token_embedding.",
    "ln_final.": "final_layer_norm.",
    "class_embedding": "embeddings.class_embedding",
    "conv1.": "embeddings.patch_embedding.",
    # Spelled so in transformers and sglang.
    "ln_pre.": "pre_layrnorm.",
}
# Module of each sglang encoder that holds all of its parameters.
_CLIP_INNER_MODULES = {"text_encoder": "text_model", "image_encoder": "vision_model"}


def _reject_unknown(names: Iterable[str]) -> None:
    unknown = sorted(names)
    if unknown:
        raise ValueError(
            f"{len(unknown)} unknown checkpoint tensors: {', '.join(unknown)}"
        )


def _repeated_keypoint_tensors(state_dict: dict[str, Tensor]) -> set[str]:
    """Names of the repeats, once each is found equal to the layer it repeats."""
    repeated = set()
    for name, tensor in state_dict.items():
        match = _KEYPOINT_LAYER.fullmatch(name)
        if match is None:
            continue
        blocks, _, layer, suffix = match.groups()
        for repeat in _KEYPOINT_REPEATS[layer]:
            repeated_name = f"{blocks}.{repeat}.{suffix}"
            if repeated_name not in state_dict:
                raise ValueError(f"Checkpoint tensor {repeated_name} is missing")
            if not torch.equal(state_dict[repeated_name], tensor):
                raise ValueError(
                    f"Checkpoint tensor {repeated_name} must be equal to {name}"
                )
            repeated.add(repeated_name)
    return repeated


def _rename(
    tensors: Iterable[tuple[str, Tensor]], *, names: dict[str, str]
) -> dict[str, Tensor]:
    renamed = {}
    for name, tensor in tensors:
        for old, new in names.items():
            name = name.replace(old, new)
        if name in renamed:
            raise ValueError(f"Two checkpoint tensors are both {name}")
        renamed[name] = tensor
    return renamed


def _rename_vae(tensors: dict[str, Tensor]) -> dict[str, Tensor]:
    # The converter ignores half a layer or fails on it, depending on the layer.
    for name in tensors:
        layer, _, kind = name.rpartition(".")
        if kind not in ("weight", "bias"):
            continue
        other = f"{layer}.{'bias' if kind == 'weight' else 'weight'}"
        if other not in tensors:
            raise ValueError(
                f"Checkpoint tensor {_VAE_PREFIX}{name} has no matching "
                f"{_VAE_PREFIX}{other}"
            )
    # Attention is linear in diffusers. The converter would cut a larger kernel to 1x1;
    # flattened, it fails the shape check.
    tensors = {
        name: tensor.flatten(1) if ".attn_1." in name and tensor.ndim > 2 else tensor
        for name, tensor in tensors.items()
    }
    converted = convert_ldm_vae_checkpoint(
        tensors,
        {"down_block_types": _VAE_DOWN_BLOCKS, "up_block_types": _VAE_UP_BLOCKS},
    )
    # It also drops names it does not know, without a message.
    kept = {id(tensor) for tensor in converted.values()}
    _reject_unknown(
        f"{_VAE_PREFIX}{name}"
        for name, tensor in tensors.items()
        if id(tensor) not in kept
    )
    return converted


def split_checkpoint(state_dict: dict[str, Tensor]) -> dict[str, dict[str, Tensor]]:
    """Component name to its tensors, under the names of the component's parameters.

    Raises on a tensor that no component has and that is not known to be unused. Names
    and shapes inside a component are left to a strict ``load_state_dict``.
    """
    repeated = _repeated_keypoint_tensors(state_dict)
    components = {name: {} for name in (_OWN_COMPONENT, *_COMPONENTS.values())}
    unknown = []
    for name, tensor in state_dict.items():
        if name in repeated or _SKIPPED.fullmatch(name):
            continue
        prefix = next((p for p in _COMPONENTS if name.startswith(p)), None)
        if name in _OWN_PARAMETERS:
            components[_OWN_COMPONENT][name] = tensor
        elif prefix is not None:
            components[_COMPONENTS[prefix]][name.removeprefix(prefix)] = tensor
        else:
            unknown.append(name)
    _reject_unknown(unknown)
    components["unet"] = _rename(components["unet"].items(), names=_UNET_NAMES)
    components["vae"] = _rename_vae(components["vae"])
    for encoder, inner in _CLIP_INNER_MODULES.items():
        renamed = _rename(components[encoder].items(), names=_CLIP_NAMES)
        components[encoder] = {f"{inner}.{name}": renamed[name] for name in renamed}
    return components


def _read_state_dict(path: Path) -> dict[str, Tensor]:
    """The file's weights under the published names, from either layout."""
    try:
        checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except pickle.UnpicklingError as error:
        raise ValueError(
            f"{path} was refused: it seems to hold other Python objects next to the "
            "weights, and reading such a file can run code. In an environment where "
            "you trust the file, save its weights alone, as {'state_dict': ...} with "
            f"names without the prefix {_DEEPSPEED_PREFIX!r}, to a .ckpt file in a "
            "folder of its own, and serve that folder"
        ) from error
    except (EOFError, RuntimeError) as error:
        # repr, because the text of an EOFError is empty.
        raise ValueError(
            f"Cannot read {path}: {error!r}. It must be a complete file in the zip "
            "format of torch.save"
        ) from error
    keys = sorted(map(str, checkpoint)) if isinstance(checkpoint, dict) else []
    published, deepspeed = "state_dict" in keys, "module" in keys
    if published == deepspeed:
        listed = ", ".join(keys[:_MAX_LISTED_KEYS])
        if len(keys) > _MAX_LISTED_KEYS:
            listed += f" and {len(keys) - _MAX_LISTED_KEYS} more"
        raise ValueError(
            f"{path} must hold its weights under 'state_dict', or under 'module' as "
            f"DeepSpeed does; it has {'both' if published else 'neither'}. "
            f"Top-level keys: {listed or 'none'}"
        )
    if published:
        return checkpoint["state_dict"]
    weights = checkpoint["module"]
    for name in weights:
        if not name.startswith(_DEEPSPEED_PREFIX):
            raise ValueError(
                f"{path}: tensor {name!r} under 'module' has no {_DEEPSPEED_PREFIX!r} "
                "prefix, which every name in a DeepSpeed file must have"
            )
    return {
        name.removeprefix(_DEEPSPEED_PREFIX): tensor for name, tensor in weights.items()
    }


# ===== Model =====


def _build_vae(arch: UnifoLMWMAArch) -> AutoencoderKL:
    return AutoencoderKL(
        StableDiffusionVAEConfig(
            arch_config=StableDiffusionVAEArchConfig(
                latent_channels=arch.latent_channels,
                block_out_channels=arch.vae_channels,
                layers_per_block=2,
                down_block_types=_VAE_DOWN_BLOCKS,
                up_block_types=_VAE_UP_BLOCKS,
            )
        )
    )


def _build_text_encoder(arch: UnifoLMWMAArch) -> CLIPTextModel:
    return CLIPTextModel(
        CLIPTextConfig(
            arch_config=CLIPTextArchConfig(
                hidden_size=arch.context_dim,
                intermediate_size=4 * arch.context_dim,
                num_hidden_layers=_CLIP_TEXT_LAYERS,
                num_attention_heads=_CLIP_HEADS,
                max_position_embeddings=arch.text_len,
                text_len=arch.text_len,
                hidden_act="gelu",
            )
        )
    )


def _build_image_encoder(arch: UnifoLMWMAArch) -> CLIPVisionModel:
    return CLIPVisionModel(
        CLIPVisionConfig(
            arch_config=CLIPVisionArchConfig(
                hidden_size=arch.clip_vision_dim,
                intermediate_size=4 * arch.clip_vision_dim,
                num_hidden_layers=_CLIP_VISION_LAYERS,
                num_attention_heads=_CLIP_HEADS,
                patch_size=14,
                hidden_act="gelu",
            ),
            # The image tokens are taken before CLIP's last norm.
            require_post_norm=False,
        )
    )


class Conditioning(msgspec.Struct, frozen=True):
    """What the sampling steps of one request share."""

    # [1, C, T, h, w], the newest frame repeated over time.
    image_latent: Tensor
    # One entry per spatial transformer of the UNet.
    context_kv: tuple[ContextKV, ...]
    # Observation features of each head, [1, 544]; None if the actions are given, as the
    # action head then does not run.
    action_observation: Tensor | None
    state_observation: Tensor
    # [1], int64.
    fps: Tensor


class UnifoLMWMAPolicyModel(nn.Module):
    """Predicts actions and states by denoising them together with a video.

    In simulation mode the actions are given; the states and the video follow from them.
    """

    def __init__(self, arch: UnifoLMWMAArch, *, omit_action_tokens: bool = False):
        super().__init__()
        self.num_frames = arch.num_frames
        self.omit_action_tokens = omit_action_tokens
        self.vae = _build_vae(arch)
        self.text_encoder = _build_text_encoder(arch)
        self.image_encoder = _build_image_encoder(arch)
        self.image_resampler = ImageResampler(arch)
        self.state_projector = VectorProjector(
            in_dim=arch.vector_dim, out_dim=arch.context_dim
        )
        self.action_projector = VectorProjector(
            in_dim=arch.vector_dim, out_dim=arch.context_dim
        )
        self.agent_state_pos_emb = nn.Parameter(
            torch.zeros(1, arch.obs_steps, arch.context_dim)
        )
        self.agent_action_pos_emb = nn.Parameter(
            torch.zeros(1, arch.num_frames, arch.context_dim)
        )
        self.action_token_projector = ActionTokenProjector(arch)
        self.unet = UnifoLMVideoUNet(arch, omit_action_tokens=omit_action_tokens)
        self.action_head = ActionHead(arch)
        self.state_head = ActionHead(arch)

    @classmethod
    def from_pretrained(
        cls,
        *,
        checkpoint_path: Path,
        config: UnifoLMWMAPipelineConfig,
        device: torch.device,
    ) -> UnifoLMWMAPolicyModel:
        components = split_checkpoint(_read_state_dict(checkpoint_path))
        # Built without memory, then given the file's memory-mapped tensors.
        with torch.device("meta"):
            model = cls(
                config.arch,
                omit_action_tokens=config.policy_action_tokens == "omit",
            )
        model._adopt(
            components,
            network_dtype=precision_to_dtype(config.dit_precision, "dit_precision"),
        )
        model.to(device)
        logger.info(
            "Loaded UnifoLM-WMA-0 from %s on %s, denoising networks in %s, "
            "policy_action_tokens %r: %s tensors",
            checkpoint_path,
            device,
            config.dit_precision,
            config.policy_action_tokens,
            {name: len(tensors) for name, tensors in components.items()},
        )
        return finalize_loaded_model(model)

    def _adopt(
        self, components: dict[str, dict[str, Tensor]], *, network_dtype: torch.dtype
    ) -> None:
        state_dict = {}
        for component, tensors in components.items():
            prefix = "" if component == _OWN_COMPONENT else f"{component}."
            in_network = component in _DENOISING_NETWORKS
            # Converted before the move, so the device never holds a tensor in two types.
            dtype = network_dtype if in_network else torch.float32
            for name, tensor in tensors.items():
                state_dict[f"{prefix}{name}"] = tensor.to(dtype)
        self.load_state_dict(state_dict, strict=True, assign=True)
        # Buffers that are in no checkpoint, and that the meta device left empty.
        for encoder in (self.text_encoder.text_model, self.image_encoder.vision_model):
            embeddings = encoder.embeddings
            count = embeddings.position_embedding.num_embeddings
            embeddings.position_ids = torch.arange(count)[None]

    @property
    def device(self) -> torch.device:
        return self.agent_state_pos_emb.device

    @property
    def dtype(self) -> torch.dtype:
        """Of the encoders, the VAE and the sampler; always fp32."""
        return self.agent_state_pos_emb.dtype

    @property
    def network_dtype(self) -> torch.dtype:
        """Of the UNet and the two heads."""
        return self.unet.out[-1].weight.dtype

    @torch.no_grad()
    def encode_conditioning(
        self, inputs: UnifoLMWMAInputs, *, latent_noise: Tensor
    ) -> Conditioning:
        """Everything a request needs once; ``latent_noise`` is [1, C, h, w]."""
        frames = inputs.frames[None].to(device=self.device, dtype=self.dtype)
        state = inputs.state.to(device=self.device, dtype=self.dtype)
        context = self._encode_context(inputs, state=state)
        return Conditioning(
            image_latent=self._encode_image(frames[:, -1], noise=latent_noise),
            context_kv=self.unet.project_context(context.to(self.network_dtype)),
            action_observation=(
                self.action_head.encode_observation(frames=frames, state=state)
                if inputs.actions is None
                else None
            ),
            state_observation=self.state_head.encode_observation(
                frames=frames, state=state
            ),
            fps=torch.tensor([inputs.fps], device=self.device),
        )

    def _encode_image(self, image: Tensor, *, noise: Tensor) -> Tensor:
        posterior = self.vae.encode(image).latent_dist
        noise = noise.to(device=self.device, dtype=self.dtype)
        latent = posterior.mean + posterior.std * noise
        latent = latent * self.vae.config.arch_config.scaling_factor
        return latent.unsqueeze(2).expand(-1, -1, self.num_frames, -1, -1)

    def _encode_actions(self, actions: Tensor | None) -> Tensor:
        """Action tokens of each frame, [1, T, tokens, C]; none at all with ``omit``."""
        position = self.agent_action_pos_emb
        if self.omit_action_tokens:
            if actions is not None:
                raise ValueError(
                    "simulation mode needs action tokens, which this model leaves out "
                    "(policy_action_tokens is 'omit')"
                )
            return position.new_zeros(1, self.num_frames, 0, position.shape[-1])
        if actions is None:
            # Policy mode has no actions to give: the model was trained with zeros in
            # place of the embeddings, position embedding included.
            embeddings = torch.zeros_like(position)
        else:
            actions = actions.to(device=self.device, dtype=self.dtype)
            embeddings = self.action_projector(actions) + position
        return self.action_token_projector(embeddings)

    def _encode_context(self, inputs: UnifoLMWMAInputs, *, state: Tensor) -> Tensor:
        action_tokens = self._encode_actions(inputs.actions)
        text = self.text_encoder(input_ids=inputs.token_ids.to(self.device))
        image = self.image_encoder(
            pixel_values=inputs.clip_pixels.to(device=self.device, dtype=self.dtype)
        )
        return build_frame_context(
            state=self.state_projector(state) + self.agent_state_pos_emb,
            action_tokens=action_tokens,
            text=text.last_hidden_state,
            image=self.image_resampler(image.last_hidden_state),
        )

    @torch.no_grad()
    def sample(
        self,
        conditioning: Conditioning,
        *,
        noise: UnifoLMWMANoise,
        num_inference_steps: int,
    ) -> JointSample:
        """Normalized actions and states, [1, T, D], and the video latent.

        There are no actions if the conditioning was made with given ones.
        """
        return joint_sample(
            predict=partial(self._predict, conditioning),
            noise=noise,
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=self.dtype,
        )

    @torch.no_grad()
    def decode_video(self, latent: Tensor) -> Tensor:
        """The video latent, [1, C, T, h, w] -> contiguous [T, H, W, 3] uint8 on CPU."""
        latent = latent / self.vae.config.arch_config.scaling_factor
        # One frame at a time: the decoder's memory grows with the batch.
        frames = [
            self.vae.decode(frame)
            for frame in latent.squeeze(0).transpose(0, 1).split(1)
        ]
        pixels = (torch.cat(frames).clamp(-1, 1) + 1) * 127.5
        # Rounded, because the next request of a closed loop starts from these frames.
        return pixels.round().to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu()

    def _predict(
        self,
        conditioning: Conditioning,
        video: Tensor,
        actions: Tensor,
        states: Tensor,
        timestep: Tensor,
    ) -> tuple[Tensor, Tensor | None, Tensor]:
        """The sampler's side is fp32, the networks have their own type."""
        network_dtype = self.network_dtype
        output = self.unet(
            torch.cat([video, conditioning.image_latent], dim=1).to(network_dtype),
            timestep=timestep,
            fps=conditioning.fps,
            context_kv=conditioning.context_kv,
        )
        action_noise = None
        if conditioning.action_observation is not None:
            action_noise = self.action_head(
                actions.to(network_dtype),
                timestep=timestep,
                hidden_states=output.hidden_states,
                observation=conditioning.action_observation,
            ).to(self.dtype)
        state_noise = self.state_head(
            states.to(network_dtype),
            timestep=timestep,
            hidden_states=output.hidden_states,
            observation=conditioning.state_observation,
        )
        return (
            output.velocity.to(self.dtype),
            action_noise,
            state_noise.to(self.dtype),
        )
