# SPDX-License-Identifier: Apache-2.0
# Adapted from NVlabs/alpamayo2 (Apache-2.0):
# https://github.com/NVlabs/alpamayo2/tree/main/src/alpamayo2_super
"""NVIDIA Alpamayo 2 Super: a Qwen3-VL 32B reasoner plus a 2B flow-matching
trajectory expert.

One request runs in three phases that share one static KV cache:

1. prefill of the camera frames, ego-history tokens and prompt;
2. sampled decoding of the chain of causation, stopped once every sample has
   emitted ``<|traj_future_start|>``;
3. Euler flow matching of the expert, whose layer ``i`` attends to the
   decoder's layer ``i`` K/V over the prompt and the reasoning (the tokens a
   sample generated after its ``<|traj_future_start|>`` are hidden).

The decoder and expert reuse the native Qwen3-VL modules (weights, tensor
parallel linears, norms, MRoPE); only the attention runs here, since it reads
and writes the request's cache and the expert needs its own mask.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from sglang.multimodal_gen.runtime.layers.quantization.weight_only_fp8 import (
    WeightOnlyFP8RowParallelLinear,
)
from sglang.multimodal_gen.runtime.loader.weight_utils import default_weight_loader
from sglang.multimodal_gen.runtime.models.encoders.qwen3vl import (
    Qwen3VLModel,
    Qwen3VLRowParallelLinear,
    Qwen3VLTextModel,
    _gather_tensor_parallel_activation,
)
from sglang.multimodal_gen.runtime.models.encoders.qwen_vl_rope import (
    apply_qwen_vl_text_rope,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.vla.alpamayo2 import UnicycleActionSpace

_ROW_PARALLEL = (Qwen3VLRowParallelLinear, WeightOnlyFP8RowParallelLinear)

logger = init_logger(__name__)


def _load_flash_attn_with_kvcache():
    """FA3's ``flash_attn_with_kvcache`` where it runs (SM80/SM90), else None."""
    try:
        from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache
        from sglang.kernels.ops.attention.flash_attention_v3 import _is_fa3_supported
    except ImportError:
        return None
    return flash_attn_with_kvcache if _is_fa3_supported() else None


def _cache_attention(
    flash_attn_with_kvcache,
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    start: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Write ``k``/``v`` from slot ``start[b]`` on and attend to every slot up to their end.

    Layouts are ``[B, H, L, D]`` (caches ``[B, Hkv, capacity, D]``); every
    query sees the same keys (no causal mask). Fixed shapes throughout, so
    it can be captured in a CUDA graph.
    """
    dtype = key_cache.dtype
    batch, kv_heads, length, dim = k.shape
    slots = start.view(batch, 1, 1, 1) + torch.arange(length, device=start.device).view(
        1, 1, -1, 1
    )
    slots = slots.expand(batch, kv_heads, length, dim)
    key_cache.scatter_(2, slots, k.to(dtype))
    value_cache.scatter_(2, slots, v.to(dtype))
    out = flash_attn_with_kvcache(
        q.transpose(1, 2).to(dtype).contiguous(),
        key_cache.transpose(1, 2),
        value_cache.transpose(1, 2),
        cache_seqlens=(start + length).to(torch.int32),
        softmax_scale=scale,
        causal=False,
    )
    if isinstance(out, tuple):
        out = out[0]
    return out.transpose(1, 2)


def _grouped_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, scale: float
) -> torch.Tensor:
    """Masked GQA attention with the query heads of a group folded into the length.

    ``q`` ``[B, H, L, D]``, ``k``/``v`` ``[B, Hkv, S, D]``, ``mask`` (True =
    attend) broadcastable to ``[B, 1, L, S]``. SDPA with both a mask and
    ``enable_gqa`` falls back to its math kernel, which copies K/V for every
    query head; one query block per K/V head keeps the fused kernels.
    """
    batch, heads, length, dim = q.shape
    kv_heads = k.shape[1]
    groups = heads // kv_heads
    q = q.reshape(batch, kv_heads, groups * length, dim)
    mask = mask.expand(batch, 1, length, mask.shape[-1]).repeat(1, 1, groups, 1)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
    return out.reshape(batch, heads, length, dim)


# --------------------------------------------------------------------------
# Expert input projection: Fourier features of each waypoint and timestep.


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.float() * torch.rsqrt(
            x.float().pow(2).mean(-1, keepdim=True) + self.eps
        )
        return out.type_as(x) * self.weight


class _FourierFeatures(nn.Module):
    def __init__(self, dim: int, max_freq: float) -> None:
        super().__init__()
        freqs = torch.logspace(0, math.log10(max_freq), steps=dim // 2)
        self.register_buffer("freqs", freqs[None, :], persistent=False)
        self.out_dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        arg = x[..., None] * self.freqs * 2 * torch.pi
        return torch.cat([torch.sin(arg), torch.cos(arg)], -1) * math.sqrt(2)


class _MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, num_layers: int, hidden: int, out_dim: int) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.SiLU()]
        for idx in range(num_layers):
            last = idx == num_layers - 1
            layers += [
                _RMSNorm(hidden, eps=1e-5),
                nn.Linear(hidden, out_dim if last else hidden),
            ]
            if not last:
                layers.append(nn.SiLU())
        self.trunk = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk(x)


class ActionInProjection(nn.Module):
    """``PerWaypointActionInProjV2``: per-waypoint action + timestep -> token."""

    def __init__(
        self,
        action_dim: int,
        out_dim: int,
        num_enc_layers: int = 4,
        hidden_size: int = 1024,
        max_freq: float = 100.0,
        num_fourier_feats: int = 20,
    ) -> None:
        super().__init__()
        self.sinus = nn.ModuleList(
            _FourierFeatures(num_fourier_feats, max_freq) for _ in range(action_dim)
        )
        self.timestep_fourier_encoder = _FourierFeatures(num_fourier_feats, max_freq)
        in_dim = num_fourier_feats * (action_dim + 1)
        self.encoder = _MLPEncoder(in_dim, num_enc_layers, hidden_size, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        batch, waypoints, _ = x.shape
        x = x.float()
        action = torch.cat(
            [enc(x[:, :, i]) for i, enc in enumerate(self.sinus)], dim=-1
        )
        time = self.timestep_fourier_encoder(timesteps.float()[..., -1])
        features = torch.cat((action, time.repeat(1, waypoints, 1)), dim=-1)
        features = features.to(self.encoder.trunk[0].weight.dtype)
        encoded = self.encoder(features.flatten(0, 1)).reshape(batch, waypoints, -1)
        return self.norm(encoded)


# --------------------------------------------------------------------------
# Request state.


@dataclass
class Alpamayo2Cache:
    """K/V of every decoder layer for one prompt and its samples."""

    key: torch.Tensor  # [layers, samples, kv_heads, capacity, head_dim]
    value: torch.Tensor
    length: int = 0

    @classmethod
    def allocate(
        cls,
        *,
        layers: int,
        samples: int,
        kv_heads: int,
        capacity: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Alpamayo2Cache:
        shape = (layers, samples, kv_heads, capacity, head_dim)
        return cls(
            key=torch.empty(shape, dtype=dtype, device=device),
            value=torch.empty(shape, dtype=dtype, device=device),
        )


# Graph caches are sized in multiples of this many slots, so prompts of
# nearby lengths share one captured graph.
_CACHE_BUCKET = 512


@dataclass
class _GraphSet:
    """Captured decode-step and denoising graphs with their static buffers."""

    cache: Alpamayo2Cache
    token: torch.Tensor
    length: torch.Tensor
    rope_delta: torch.Tensor
    logits: torch.Tensor
    decode_graph: Any
    noise: torch.Tensor
    positions: torch.Tensor
    seqlens: torch.Tensor  # first slot each sample's waypoints write to
    actions: torch.Tensor
    expert_graph: Any


@dataclass
class Alpamayo2SamplingConfig:
    temperature: float = 0.6
    top_p: float = 0.98
    top_k: int | None = None
    max_new_tokens: int = 256
    num_samples: int = 1
    num_inference_steps: int = 10


@dataclass
class Alpamayo2Output:
    xyz: torch.Tensor  # [samples, waypoints, 3]
    rot: torch.Tensor  # [samples, waypoints, 3, 3]
    actions: torch.Tensor  # [samples, waypoints, 2] normalized (accel, curvature)
    generated: list[list[int]]  # per sample, up to and including <|traj_future_start|>
    timings: dict[str, float] = field(default_factory=dict)


def _top_p_filter(scores: torch.Tensor, top_p: float) -> torch.Tensor:
    sorted_logits, sorted_indices = torch.sort(scores, descending=False)
    cumulative = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
    remove = cumulative <= (1 - top_p)
    remove[..., -1:] = False
    remove = remove.scatter(1, sorted_indices, remove)
    return scores.masked_fill(remove, float("-inf"))


def _top_k_filter(scores: torch.Tensor, top_k: int) -> torch.Tensor:
    top_k = min(max(top_k, 1), scores.shape[-1])
    threshold = torch.topk(scores, top_k)[0][..., -1, None]
    return scores.masked_fill(scores < threshold, float("-inf"))


class Alpamayo2Model(nn.Module):
    """Decoder, vision tower and trajectory expert of one checkpoint."""

    def __init__(
        self,
        checkpoint_config: Mapping[str, Any],
        *,
        use_tensor_parallel: bool = False,
    ) -> None:
        super().__init__()
        from transformers import Qwen3VLConfig
        from transformers.models.qwen3_vl.configuration_qwen3_vl import (
            Qwen3VLTextConfig,
        )

        self.checkpoint_config = dict(checkpoint_config)
        if not checkpoint_config.get("enable_expert", False):
            raise ValueError(
                "Alpamayo 2 serving needs a checkpoint with the action expert"
            )
        vlm_config = dict(checkpoint_config["vlm_config"])
        vlm_config.pop("_name_or_path", None)
        self.vlm_config = Qwen3VLConfig(**vlm_config)
        self.vlm = Qwen3VLModel(
            self.vlm_config, use_tensor_parallel=use_tensor_parallel, prefix="vlm.model"
        )
        text_config = self.vlm_config.text_config
        self.lm_head = nn.Linear(
            text_config.hidden_size, text_config.vocab_size, bias=False
        )

        expert_config = checkpoint_config["expert_config"]
        llm_config = dict(expert_config["llm_config"])
        llm_config.pop("_name_or_path", None)
        self.expert_text_config = Qwen3VLTextConfig(**llm_config)
        if self.expert_text_config.num_hidden_layers != text_config.num_hidden_layers:
            raise ValueError("the expert must have one layer per decoder layer")
        self.expert = Qwen3VLTextModel(
            self.expert_text_config,
            use_tensor_parallel=use_tensor_parallel,
            prefix="expert.expert",
        )
        # The expert embeds actions, never tokens.
        del self.expert.embed_tokens
        if not expert_config.get("expert_non_causal_attention", True):
            raise NotImplementedError("Alpamayo 2 experts with causal attention")

        # Like the release, the normalization statistics and Fourier
        # frequencies take the dtype the model is built in (not checkpointed).
        self.action_space = UnicycleActionSpace.from_config(
            expert_config["action_space_cfg"]
        ).rounded_to(torch.get_default_dtype())
        in_cfg = dict(expert_config["action_in_proj_cfg"])
        if not str(in_cfg.pop("_target_", "")).endswith("PerWaypointActionInProjV2"):
            raise NotImplementedError("Alpamayo 2 action projection")
        self.action_in_proj = ActionInProjection(
            action_dim=self.action_space.dims[-1],
            out_dim=self.expert_text_config.hidden_size,
            **in_cfg,
        )
        self.action_out_proj = nn.Linear(
            self.expert_text_config.hidden_size, self.action_space.dims[-1]
        )
        diffusion_cfg = expert_config.get("diffusion_cfg") or {}
        if diffusion_cfg.get("int_method", "euler") != "euler":
            raise NotImplementedError("Alpamayo 2 flow integration other than Euler")
        if diffusion_cfg.get("use_classifier_free_guidance", False):
            raise NotImplementedError("Alpamayo 2 classifier-free guidance")
        self.default_num_inference_steps = int(
            diffusion_cfg.get("num_inference_steps", 10)
        )

        traj_ids = checkpoint_config["traj_ids"]
        self.future_start_id = int(traj_ids["future_start"])
        traj_offset = min(int(traj_ids["history_id0"]), int(traj_ids["future_id0"]))
        traj_vocab = int(checkpoint_config["history_vocab_size"]) + int(
            checkpoint_config["future_vocab_size"]
        )
        self.blocked_span = (traj_offset, traj_offset + traj_vocab)
        self.blocked_ids: list[int] = []
        self.image_token_id = int(self.vlm_config.image_token_id)
        # CUDA graphs for the decode step and the denoising loop, captured
        # per (samples, cache capacity, steps) and kept with their caches.
        self.use_cuda_graph = False
        self.max_cuda_graphs = 4
        self._graphs: dict[tuple[int, int, int], _GraphSet] = {}
        self._graph_pool = None
        self._flash_attn_with_kvcache = None
        self._graph_cache: Alpamayo2Cache | None = None

    # ------------------------------------------------------------- loading
    @staticmethod
    def read_config(model_path: str) -> dict[str, Any]:
        with (Path(model_path) / "config.json").open(encoding="utf-8") as f:
            return json.load(f)

    def set_text_eos_ids(self, eos_ids: Iterable[int]) -> None:
        """Text EOS ids are masked so a sample only stops at the trajectory."""
        self.blocked_ids = sorted(
            {int(i) for i in eos_ids if int(i) != self.future_start_id}
        )

    def _param_name(self, name: str) -> str | None:
        if name.startswith("vlm.model."):
            name = "vlm." + name[len("vlm.model.") :]
            if ".visual." in name or name.startswith("vlm.visual."):
                name = name.replace(".attn.qkv.", ".attn.qkv_proj.")
            return name
        if name == "vlm.lm_head.weight":
            return "lm_head.weight"
        for source, target in (
            ("expert.expert.", "expert."),
            ("expert.action_in_proj.", "action_in_proj."),
            ("expert.action_out_proj.", "action_out_proj."),
        ):
            if name.startswith(source):
                return target + name[len(source) :]
        return None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters(remove_duplicate=False))
        loaded: set[str] = set()
        for source, tensor in weights:
            # Buffers rebuilt from the config (Fourier frequencies, action
            # normalization) are not weights.
            if "rotary_emb.inv_freq" in source or source.endswith(".freqs"):
                continue
            if source.startswith("expert.action_space."):
                continue
            name = self._param_name(source)
            if name is None or name not in params:
                raise KeyError(f"unexpected Alpamayo 2 weight {source!r}")
            param = params[name]
            loader = getattr(param, "weight_loader", default_weight_loader)
            loader(param, tensor.to(param.dtype))
            loaded.add(name)
        missing = sorted(set(params) - loaded)
        if missing:
            raise ValueError(
                f"Alpamayo 2 checkpoint misses {len(missing)} weights: {missing[:8]}"
            )
        return loaded

    # ----------------------------------------------------------- attention
    @staticmethod
    def _qkv(attn: nn.Module, x: torch.Tensor, positions: torch.Tensor):
        batch, length, _ = x.shape
        head_dim = attn.head_dim
        q = attn.q_norm(attn.q_proj(x).view(batch, length, -1, head_dim)).transpose(
            1, 2
        )
        k = attn.k_norm(attn.k_proj(x).view(batch, length, -1, head_dim)).transpose(
            1, 2
        )
        v = attn.v_proj(x).view(batch, length, -1, head_dim).transpose(1, 2)
        q, k = apply_qwen_vl_text_rope(attn.rotary_emb, positions, q, k)
        return q, k, v

    @staticmethod
    def _out(attn: nn.Module, out: torch.Tensor) -> torch.Tensor:
        batch, _, length, _ = out.shape
        out = out.transpose(1, 2).reshape(batch, length, -1).contiguous()
        if not isinstance(attn.o_proj, _ROW_PARALLEL):
            out = _gather_tensor_parallel_activation(out, attn.q_proj)
        return attn.o_proj(out)

    def _decoder_attention(
        self,
        attn: nn.Module,
        x: torch.Tensor,
        positions: torch.Tensor,
        cache: Alpamayo2Cache,
        layer: int,
        start: int,
    ) -> torch.Tensor:
        q, k, v = self._qkv(attn, x, positions)
        end = start + x.shape[1]
        cache.key[layer, :, :, start:end] = k
        cache.value[layer, :, :, start:end] = v
        keys = cache.key[layer, :, :, :end]
        values = cache.value[layer, :, :, :end]
        if x.shape[1] > 1 and start != 0:
            raise ValueError("Alpamayo 2 prefills a prompt into an empty cache")
        out = F.scaled_dot_product_attention(
            q,
            keys,
            values,
            is_causal=x.shape[1] > 1,
            scale=attn.scaling,
            enable_gqa=True,
        )
        return self._out(attn, out)

    def _expert_attention(
        self,
        attn: nn.Module,
        x: torch.Tensor,
        positions: torch.Tensor,
        cache: Alpamayo2Cache,
        layer: int,
        mask: torch.Tensor | None,
        span: int,
        seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q, k, v = self._qkv(attn, x, positions)
        if seqlens is not None:
            # The waypoints overwrite the slots after <|traj_future_start|>,
            # which they must not see, so the keys they see are a prefix.
            out = _cache_attention(
                self._flash_attn_with_kvcache,
                q,
                cache.key[layer],
                cache.value[layer],
                k,
                v,
                seqlens,
                attn.scaling,
            )
            return self._out(attn, out.to(q.dtype))
        keys = torch.cat([cache.key[layer, :, :, :span], k.to(cache.key.dtype)], dim=2)
        values = torch.cat(
            [cache.value[layer, :, :, :span], v.to(cache.value.dtype)], dim=2
        )
        out = _grouped_attention(
            q, keys.to(q.dtype), values.to(q.dtype), mask, attn.scaling
        )
        return self._out(attn, out)

    @staticmethod
    def _mlp_block(
        layer: nn.Module, hidden: torch.Tensor, attn_out: torch.Tensor
    ) -> torch.Tensor:
        hidden = hidden + attn_out
        return hidden + layer.mlp(layer.post_attention_layernorm(hidden))

    # -------------------------------------------------------------- decoder
    def _decoder_forward(
        self,
        embeds: torch.Tensor,
        positions: torch.Tensor,
        cache: Alpamayo2Cache,
        *,
        visual_mask: torch.Tensor | None = None,
        deepstack: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        start = cache.length
        hidden = embeds
        for idx, layer in enumerate(self.vlm.language_model.layers):
            attn_out = self._decoder_attention(
                layer.self_attn,
                layer.input_layernorm(hidden),
                positions,
                cache,
                idx,
                start,
            )
            hidden = self._mlp_block(layer, hidden, attn_out)
            if deepstack is not None and idx < len(deepstack):
                hidden[visual_mask] = hidden[visual_mask] + deepstack[idx].to(
                    hidden.dtype
                )
        cache.length = start + embeds.shape[1]
        return self.vlm.language_model.norm(hidden[:, -1:])

    def _decoder_step_static(
        self,
        token: torch.Tensor,
        length: torch.Tensor,
        rope_delta: torch.Tensor,
        cache: Alpamayo2Cache,
    ) -> torch.Tensor:
        """One decode step with every shape fixed, for CUDA graph capture.

        ``length`` (a 1-element tensor) is the slot the new K/V go to; the
        step attends to the whole cache with the slots after it masked, and
        advances ``length``. Returns the fp32 logits.
        """
        samples, capacity = cache.key.shape[1], cache.key.shape[3]
        position = (length + rope_delta).view(1, 1, 1).expand(3, samples, 1)
        flash = self._flash_attn_with_kvcache
        if flash is not None:
            start = length.repeat(samples)
        else:
            visible = torch.arange(capacity, device=length.device) <= length
            visible = visible.view(1, 1, 1, capacity)
        hidden = self.vlm.get_input_embeddings()(token)
        for idx, layer in enumerate(self.vlm.language_model.layers):
            attn = layer.self_attn
            q, k, v = self._qkv(attn, layer.input_layernorm(hidden), position)
            if flash is not None:
                out = _cache_attention(
                    flash,
                    q,
                    cache.key[idx],
                    cache.value[idx],
                    k,
                    v,
                    start,
                    attn.scaling,
                )
            else:
                cache.key[idx].index_copy_(2, length, k)
                cache.value[idx].index_copy_(2, length, v)
                out = _grouped_attention(
                    q, cache.key[idx], cache.value[idx], visible, attn.scaling
                )
            hidden = self._mlp_block(layer, hidden, self._out(attn, out))
        hidden = self.vlm.language_model.norm(hidden[:, -1:])
        length.add_(1)
        return self.lm_head(hidden[:, -1]).float()

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        cache: Alpamayo2Cache,
    ) -> torch.Tensor:
        """Encode the prompt except its last token; return the MRoPE delta."""
        if input_ids.shape[0] != 1:
            raise ValueError("Alpamayo 2 prefills one prompt at a time")
        positions, rope_deltas = self.vlm.get_rope_index(
            input_ids, image_grid_thw, None, attention_mask=None
        )
        embeds = self.vlm.get_input_embeddings()(input_ids)
        image_embeds, deepstack = self.vlm._get_flat_visual_features(
            pixel_values.to(self.vlm.visual.dtype), image_grid_thw
        )
        visual_mask = input_ids == self.image_token_id
        if int(visual_mask.sum()) != image_embeds.shape[0]:
            raise ValueError(
                f"prompt holds {int(visual_mask.sum())} image tokens for "
                f"{image_embeds.shape[0]} image features"
            )
        embeds[visual_mask] = image_embeds.to(embeds.dtype)
        prompt = slice(0, input_ids.shape[1] - 1)
        if cache.key.shape[1] != 1:
            raise ValueError("prefill writes a single-sample cache")
        self._decoder_forward(
            embeds[:, prompt],
            positions[:, :, prompt],
            cache,
            visual_mask=visual_mask[:, prompt],
            deepstack=list(deepstack),
        )
        return rope_deltas.reshape(-1)[:1]

    def _sample(
        self,
        hidden: torch.Tensor,
        config: Alpamayo2SamplingConfig,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        return self._sample_scores(
            self.lm_head(hidden[:, -1]).float(), config, generator
        )

    def _sample_scores(
        self,
        scores: torch.Tensor,
        config: Alpamayo2SamplingConfig,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        scores[:, self.blocked_span[0] : self.blocked_span[1]] = float("-inf")
        if self.blocked_ids:
            scores[:, self.blocked_ids] = float("-inf")
        if config.temperature <= 0:
            return scores.argmax(dim=-1)
        if config.temperature != 1.0:
            scores = scores / config.temperature
        if config.top_k is not None and config.top_k > 0:
            scores = _top_k_filter(scores, config.top_k)
        if config.top_p < 1.0:
            scores = _top_p_filter(scores, config.top_p)
        probs = scores.softmax(dim=-1)
        return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(1)

    @torch.no_grad()
    def decode(
        self,
        last_prompt_token: torch.Tensor,
        rope_delta: torch.Tensor,
        cache: Alpamayo2Cache,
        config: Alpamayo2SamplingConfig,
        generator: torch.Generator | None = None,
        forced_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample until every sample emitted ``<|traj_future_start|>``.

        The cache ends holding that token's K/V, which the expert reads; the
        tokens sampled after it stay in the cache but the expert masks them.
        ``forced_tokens`` ``[samples, n]`` replaces sampling (for tests).
        """
        samples = cache.key.shape[1]
        device = cache.key.device
        current = last_prompt_token.reshape(1, 1).expand(samples, 1)
        embed = self.vlm.get_input_embeddings()
        generated: list[torch.Tensor] = []
        found = torch.zeros(samples, dtype=torch.bool, device=device)
        limit = (
            config.max_new_tokens if forced_tokens is None else forced_tokens.shape[1]
        )
        for step in range(limit):
            position = (
                (cache.length + rope_delta).reshape(1, 1, 1).expand(3, samples, 1)
            )
            hidden = self._decoder_forward(embed(current), position.to(device), cache)
            if bool(found.all()):
                break
            if forced_tokens is not None:
                token = forced_tokens[:, step].to(device)
            else:
                token = self._sample(hidden, config, generator)
            generated.append(token)
            found |= token == self.future_start_id
            current = token[:, None]
        return torch.stack(generated, dim=1)

    # --------------------------------------------------------------- expert
    def _expert_velocity(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        positions: torch.Tensor,
        cache: Alpamayo2Cache,
        mask: torch.Tensor | None,
        span: int,
        seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = self.action_in_proj(x, t)
        for idx, layer in enumerate(self.expert.layers):
            attn_out = self._expert_attention(
                layer.self_attn,
                layer.input_layernorm(hidden),
                positions,
                cache,
                idx,
                mask,
                span,
                seqlens,
            )
            hidden = self._mlp_block(layer, hidden, attn_out)
        pred = self.action_out_proj(self.expert.norm(hidden))
        return pred.view(-1, *self.action_space.dims)

    def _denoise_inputs(
        self,
        generated: torch.Tensor,
        prompt_length: int,
        rope_delta: torch.Tensor,
        span: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Expert positions, the mask over ``span`` cache slots + the waypoints,
        and each sample's first hidden slot (after ``<|traj_future_start|>``)."""
        samples, generated_length = generated.shape
        waypoints = self.action_space.dims[0]
        hit = generated == self.future_start_id
        first = hit.int().argmax(dim=1)
        # After the first <|traj_future_start|>, or after the last token.
        offset = (
            torch.where(
                hit.any(dim=1), first, torch.full_like(first, generated_length - 1)
            )
            + 1
            + prompt_length
        ).to(device)
        positions = (
            torch.arange(waypoints, device=device).view(1, 1, -1).expand(3, samples, -1)
        )
        positions = positions + (rope_delta.to(device) + offset).view(1, -1, 1)
        columns = torch.arange(span + waypoints, device=device)
        hidden_span = (columns[None, :] >= offset[:, None]) & (columns[None, :] < span)
        mask = (~hidden_span)[:, None, None, :].expand(samples, 1, waypoints, -1)
        return positions, mask, offset

    def _denoise_loop(
        self,
        noise: torch.Tensor,
        positions: torch.Tensor,
        cache: Alpamayo2Cache,
        mask: torch.Tensor | None,
        num_inference_steps: int,
        span: int,
        seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        samples = noise.shape[0]
        x = noise.to(torch.float32)
        times = torch.linspace(0.0, 1.0, num_inference_steps + 1, device=noise.device)
        for i in range(num_inference_steps):
            dt = (times[i + 1] - times[i]).view(1, 1, 1).expand(samples, 1, 1)
            t = times[i].view(1, 1, 1).expand(samples, 1, 1)
            x = x + dt * self._expert_velocity(
                x, t, positions, cache, mask, span, seqlens
            )
        return x

    @torch.no_grad()
    def denoise(
        self,
        generated: torch.Tensor,
        prompt_length: int,
        rope_delta: torch.Tensor,
        cache: Alpamayo2Cache,
        num_inference_steps: int,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        device = cache.key.device
        positions, mask, _ = self._denoise_inputs(
            generated, prompt_length, rope_delta, cache.length, device
        )
        return self._denoise_loop(
            noise.to(device), positions, cache, mask, num_inference_steps, cache.length
        )

    # --------------------------------------------------------- CUDA graphs
    def _graph_set(
        self, samples: int, capacity: int, steps: int, autocast: torch.autocast
    ) -> _GraphSet | None:
        """Graphs for ``samples`` over at least ``capacity`` slots, or None if out of memory.

        Every graph set works on a view of one shared cache, sized for the
        most samples and the longest request seen; outgrowing it recaptures.
        """
        device = self.lm_head.weight.device
        shared = self._graph_cache
        if (
            shared is None
            or shared.key.shape[1] < samples
            or shared.key.shape[3] < capacity
        ):
            if shared is not None:
                samples_max = max(samples, shared.key.shape[1])
                capacity = max(capacity, shared.key.shape[3])
            else:
                samples_max = samples
            self._graphs.clear()
            self._graph_cache = shared = None
            torch.cuda.empty_cache()
            text = self.vlm_config.text_config
            tp = max(
                1, getattr(self.vlm.language_model.layers[0].self_attn, "tp_size", 1)
            )
            try:
                shared = Alpamayo2Cache.allocate(
                    layers=text.num_hidden_layers,
                    samples=samples_max,
                    kv_heads=text.num_key_value_heads // tp,
                    capacity=capacity,
                    head_dim=text.head_dim,
                    dtype=self.lm_head.weight.dtype,
                    device=device,
                )
            except torch.OutOfMemoryError:
                logger.warning(
                    "No memory for the CUDA-graph cache (%d samples, %d slots); "
                    "running this request without graphs",
                    samples_max,
                    capacity,
                )
                torch.cuda.empty_cache()
                return None
            shared.key.zero_()
            shared.value.zero_()
            self._graph_cache = shared
        capacity = shared.key.shape[3]
        key = (samples, capacity, steps)
        if key in self._graphs:
            self._graphs[key] = self._graphs.pop(key)  # most recent last
            return self._graphs[key]
        while len(self._graphs) >= self.max_cuda_graphs:
            self._graphs.pop(next(iter(self._graphs)))
        cache = Alpamayo2Cache(
            key=shared.key[:, :samples], value=shared.value[:, :samples]
        )
        # Warm-up writes land in the cache before any request uses it.
        waypoints = self.action_space.dims[0]
        scratch = capacity - waypoints - 2
        token = torch.zeros(samples, 1, dtype=torch.long, device=device)
        length = torch.full((1,), scratch, dtype=torch.long, device=device)
        rope_delta = torch.zeros(1, dtype=torch.long, device=device)
        noise = torch.zeros(samples, *self.action_space.dims, device=device)
        positions = torch.zeros(3, samples, waypoints, dtype=torch.long, device=device)
        seqlens = torch.full((samples,), scratch, dtype=torch.long, device=device)

        def decode_step() -> torch.Tensor:
            return self._decoder_step_static(token, length, rope_delta, cache)

        def denoise_loop() -> torch.Tensor:
            with autocast:
                return self._denoise_loop(
                    noise, positions, cache, None, steps, capacity, seqlens
                )

        stream = torch.cuda.Stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                decode_step()
                length.fill_(scratch)
                denoise_loop()
        torch.cuda.current_stream(device).wait_stream(stream)
        decode_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(decode_graph, pool=self._graph_pool):
            logits = decode_step()
        if self._graph_pool is None:
            self._graph_pool = decode_graph.pool()
        expert_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(expert_graph, pool=self._graph_pool):
            actions = denoise_loop()
        length.fill_(scratch)
        graphs = _GraphSet(
            cache=cache,
            token=token,
            length=length,
            rope_delta=rope_delta,
            logits=logits,
            decode_graph=decode_graph,
            noise=noise,
            positions=positions,
            seqlens=seqlens,
            actions=actions,
            expert_graph=expert_graph,
        )
        self._graphs[key] = graphs
        return graphs

    def _decode_with_graph(
        self,
        graphs: _GraphSet,
        last_prompt_token: torch.Tensor,
        rope_delta: torch.Tensor,
        cache: Alpamayo2Cache,
        config: Alpamayo2SamplingConfig,
        generator: torch.Generator | None,
        forced_tokens: torch.Tensor | None,
    ) -> torch.Tensor:
        """``decode`` with each step replayed from a CUDA graph."""
        samples = cache.key.shape[1]
        device = cache.key.device
        graphs.length.fill_(cache.length)
        graphs.rope_delta.copy_(rope_delta.reshape(1))
        graphs.token.copy_(last_prompt_token.reshape(1, 1).expand(samples, 1))
        generated: list[torch.Tensor] = []
        found = torch.zeros(samples, dtype=torch.bool, device=device)
        limit = (
            config.max_new_tokens if forced_tokens is None else forced_tokens.shape[1]
        )
        for step in range(limit):
            graphs.decode_graph.replay()
            cache.length += 1
            if bool(found.all()):
                break
            if forced_tokens is not None:
                token = forced_tokens[:, step].to(device)
            else:
                token = self._sample_scores(graphs.logits.clone(), config, generator)
            generated.append(token)
            found |= token == self.future_start_id
            graphs.token.copy_(token[:, None])
        return torch.stack(generated, dim=1)

    # ------------------------------------------------------------ inference
    @torch.no_grad()
    def predict(
        self,
        inputs: Mapping[str, torch.Tensor],
        history_xyz: torch.Tensor,
        history_rot: torch.Tensor,
        config: Alpamayo2SamplingConfig,
        generator: torch.Generator | None = None,
        noise: torch.Tensor | None = None,
        forced_tokens: torch.Tensor | None = None,
    ) -> Alpamayo2Output:
        import time

        device = self.lm_head.weight.device

        def now() -> float:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return time.perf_counter()

        dtype = self.lm_head.weight.dtype
        timings: dict[str, float] = {}
        input_ids = inputs["input_ids"].to(device)
        prompt_length = input_ids.shape[1]
        samples = config.num_samples
        max_new = (
            config.max_new_tokens if forced_tokens is None else forced_tokens.shape[1]
        )
        text = self.vlm_config.text_config
        tp = max(1, getattr(self.vlm.language_model.layers[0].self_attn, "tp_size", 1))
        # The reference runs under bf16 autocast. It changes nothing in the
        # decoder, but it keeps the expert's residual stream in fp32 (its
        # input LayerNorm runs in fp32), so the expert runs under it here too.
        autocast = torch.autocast(
            device.type,
            dtype=dtype,
            enabled=dtype != torch.float32,
            cache_enabled=False,
        )
        graphs = None
        if (
            self.use_cuda_graph
            and device.type == "cuda"
            and self._flash_attn_with_kvcache is None
        ):
            self._flash_attn_with_kvcache = _load_flash_attn_with_kvcache()
        if self.use_cuda_graph and self._flash_attn_with_kvcache is not None:
            # Room for the prompt, the reasoning, and the waypoints' K/V.
            # Sized by the configured budget, so forced runs share the graphs.
            needed = (
                prompt_length
                + max(max_new, config.max_new_tokens)
                + 2
                + self.action_space.dims[0]
            )
            capacity = -(-needed // _CACHE_BUCKET) * _CACHE_BUCKET
            graphs = self._graph_set(
                samples, capacity, config.num_inference_steps, autocast
            )
        if graphs is not None:
            # Prefill into sample 0 of the graphs' cache, then copy it to the rest.
            cache = Alpamayo2Cache(
                key=graphs.cache.key[:, :1], value=graphs.cache.value[:, :1]
            )
        else:
            cache = Alpamayo2Cache.allocate(
                layers=text.num_hidden_layers,
                samples=1,
                kv_heads=text.num_key_value_heads // tp,
                capacity=prompt_length + max_new + 1,
                head_dim=text.head_dim,
                dtype=dtype,
                device=device,
            )

        start = now()
        rope_delta = self.prefill(
            input_ids,
            inputs["pixel_values"].to(device),
            inputs["image_grid_thw"].to(device),
            cache,
        )
        timings["prefill_ms"] = (now() - start) * 1000
        if graphs is not None:
            filled = cache.length
            cache = Alpamayo2Cache(
                key=graphs.cache.key, value=graphs.cache.value, length=filled
            )
            if samples > 1:
                cache.key[:, 1:, :, :filled] = cache.key[:, :1, :, :filled]
                cache.value[:, 1:, :, :filled] = cache.value[:, :1, :, :filled]
        elif samples > 1:
            cache = Alpamayo2Cache(
                key=cache.key.expand(-1, samples, -1, -1, -1).clone(),
                value=cache.value.expand(-1, samples, -1, -1, -1).clone(),
                length=cache.length,
            )

        start = now()
        if graphs is not None:
            generated = self._decode_with_graph(
                graphs,
                input_ids[0, -1],
                rope_delta,
                cache,
                config,
                generator,
                forced_tokens,
            )
        else:
            generated = self.decode(
                input_ids[0, -1],
                rope_delta,
                cache,
                config,
                generator=generator,
                forced_tokens=forced_tokens,
            )
        timings["reasoning_ms"] = (now() - start) * 1000
        timings["reasoning_tokens"] = float(generated.shape[1])

        if noise is None:
            noise = torch.randn(
                samples, *self.action_space.dims, device=device, generator=generator
            )
        start = now()
        if graphs is not None:
            positions, _, offset = self._denoise_inputs(
                generated, prompt_length, rope_delta, cache.length, device
            )
            graphs.positions.copy_(positions)
            graphs.seqlens.copy_(offset)
            graphs.noise.copy_(noise.to(device=device, dtype=torch.float32))
            graphs.expert_graph.replay()
            actions = graphs.actions.clone()
        else:
            with autocast:
                actions = self.denoise(
                    generated,
                    prompt_length,
                    rope_delta,
                    cache,
                    config.num_inference_steps,
                    noise,
                )
        timings["action_ms"] = (now() - start) * 1000

        history_xyz = history_xyz.to(device=device, dtype=torch.float32)
        history_rot = history_rot.to(device=device, dtype=torch.float32)
        xyz, rot = self.action_space.action_to_trajectory(
            actions,
            history_xyz.reshape(1, -1, 3).expand(samples, -1, -1),
            history_rot.reshape(1, -1, 3, 3).expand(samples, -1, -1, -1),
        )
        tokens = generated.tolist()
        trimmed = [
            row[: row.index(self.future_start_id) + 1]
            if self.future_start_id in row
            else row
            for row in tokens
        ]
        return Alpamayo2Output(
            xyz=xyz, rot=rot, actions=actions, generated=trimmed, timings=timings
        )
