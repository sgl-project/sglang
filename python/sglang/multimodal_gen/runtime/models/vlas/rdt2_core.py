# SPDX-License-Identifier: Apache-2.0
"""Inference equations of the RDT2-FM action expert and its Qwen2.5-VL prefix.

Based on thu-ml/RDT2 (Apache-2.0): models/rdt_runner.py and models/rdt/
{model,blocks,attention}.py. Module names follow the released state dict.
The expert cross-attends, layer by layer, to the post-RoPE K/V of the first
``depth`` RDT2-VQ decoder layers; the rest of the backbone is not built.
"""

import copy
import math

import msgspec
import torch
from torch import nn
from torch.nn import functional as F
from transformers import DynamicCache

from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.encoders.qwen2_5vl import (
    Qwen2_5_VLModel,
    _linear_output,
)
from sglang.multimodal_gen.runtime.models.encoders.qwen_vl_rope import (
    apply_qwen_vl_text_rope,
)
from sglang.srt.layers.layernorm import RMSNorm


class ExpertConfig(msgspec.Struct, frozen=True, kw_only=True):
    hidden_size: int
    depth: int
    num_heads: int
    num_kv_heads: int
    num_register_tokens: int
    norm_eps: float
    ffn_hidden_size: int
    action_dim: int
    state_dim: int
    horizon: int

    @classmethod
    def from_release(cls, config: dict) -> "ExpertConfig":
        rdt = config["rdt"]
        hidden = rdt["hidden_size"]
        # FeedForward(hidden_dim=4 * hidden) of models/rdt/blocks.py.
        ffn = int(2 * 4 * hidden / 3)
        if rdt["ffn_dim_multiplier"] is not None:
            ffn = int(rdt["ffn_dim_multiplier"] * ffn)
        multiple = rdt["multiple_of"]
        return cls(
            hidden_size=hidden,
            depth=rdt["depth"],
            num_heads=rdt["num_heads"],
            num_kv_heads=rdt["num_kv_heads"] or rdt["num_heads"],
            num_register_tokens=rdt["num_register_tokens"],
            norm_eps=rdt["norm_eps"],
            ffn_hidden_size=multiple * ((ffn + multiple - 1) // multiple),
            action_dim=config["action_dim"],
            state_dim=config["state_dim"],
            horizon=config["pred_horizon"],
        )


def _rms_norm(width: int, eps: float) -> RMSNorm:
    # The release normalizes in FP32, casts back, then applies the weight.
    return RMSNorm(width, eps=eps, cast_x_before_out_mul=True, force_native=True)


def _modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def _adaptor(in_features: int, width: int) -> nn.Sequential:
    # The released "mlp3x_silu" condition adaptor.
    return nn.Sequential(
        nn.Linear(in_features, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, width),
    )


class TimestepEmbedder(nn.Module):
    def __init__(self, width: int, frequency_size: int = 256):
        super().__init__()
        self.frequency_size = frequency_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_size, width), nn.SiLU(), nn.Linear(width, width)
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.frequency_size // 2
        freqs = torch.exp(
            -math.log(10000)
            * torch.arange(half, dtype=torch.float32, device=t.device)
            / half
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat((args.cos(), args.sin()), dim=-1)
        return self.mlp(embedding.to(self.mlp[0].weight.dtype))


class SelfAttention(nn.Module):
    def __init__(self, c: ExpertConfig):
        super().__init__()
        self.num_heads = c.num_heads
        self.num_kv_heads = c.num_kv_heads
        self.head_dim = c.hidden_size // c.num_heads
        self.wq = nn.Linear(c.hidden_size, c.hidden_size, bias=False)
        self.wkv = nn.Linear(
            c.hidden_size, 2 * c.num_kv_heads * self.head_dim, bias=False
        )
        self.wo = nn.Linear(c.hidden_size, c.hidden_size, bias=False)
        self.norm_q = _rms_norm(self.head_dim, c.norm_eps)
        self.norm_k = _rms_norm(self.head_dim, c.norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        q = self.norm_q(self.wq(x).view(batch, length, self.num_heads, -1))
        # The released projection interleaves K and V in its last axis.
        k, v = self.wkv(x).view(batch, length, self.num_kv_heads, -1, 2).unbind(-1)
        k = self.norm_k(k)
        groups = self.num_heads // self.num_kv_heads
        k, v = (t.repeat_interleave(groups, dim=2) for t in (k, v))
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        return self.wo(out.transpose(1, 2).reshape(batch, length, -1))


class CrossAttention(nn.Module):
    """Attends to backbone K/V as-is; the release's own K projection is unused."""

    def __init__(self, c: ExpertConfig):
        super().__init__()
        self.num_heads = c.num_heads
        self.wq = nn.Linear(c.hidden_size, c.hidden_size, bias=False)
        self.wo = nn.Linear(c.hidden_size, c.hidden_size, bias=False)
        self.norm_q = _rms_norm(c.hidden_size // c.num_heads, c.norm_eps)

    def forward(self, x, keys, values, mask):
        # keys/values: [batch, heads, cond_len, head_dim], expanded to all heads.
        batch, length, _ = x.shape
        q = self.norm_q(self.wq(x).view(batch, length, self.num_heads, -1))
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), keys, values, attn_mask=mask
        )
        return self.wo(out.transpose(1, 2).reshape(batch, length, -1))


class FeedForward(nn.Module):
    def __init__(self, c: ExpertConfig):
        super().__init__()
        self.w1 = nn.Linear(c.hidden_size, c.ffn_hidden_size, bias=False)
        self.w2 = nn.Linear(c.ffn_hidden_size, c.hidden_size, bias=False)
        self.w3 = nn.Linear(c.hidden_size, c.ffn_hidden_size, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class RDTBlock(nn.Module):
    def __init__(self, c: ExpertConfig):
        super().__init__()
        width = c.hidden_size
        self.attn_norm = _rms_norm(width, c.norm_eps)
        self.attn = SelfAttention(c)
        self.cross_norm = _rms_norm(width, c.norm_eps)
        self.cross_attn = CrossAttention(c)
        self.ffn_norm = _rms_norm(width, c.norm_eps)
        self.ffn = FeedForward(c)
        # Conditioned on [timestep embedding, state embedding].
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(2 * width, 9 * width)
        )

    def forward(self, x, cond, keys, values, mask):
        (
            shift_attn,
            scale_attn,
            gate_attn,
            shift_cross,
            scale_cross,
            gate_cross,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = self.adaLN_modulation(cond).chunk(9, dim=1)
        x = x + gate_attn.unsqueeze(1) * self.attn(
            _modulate(self.attn_norm(x), shift_attn, scale_attn)
        )
        x = x + gate_cross.unsqueeze(1) * self.cross_attn(
            _modulate(self.cross_norm(x), shift_cross, scale_cross),
            keys,
            values,
            mask,
        )
        return x + gate_mlp.unsqueeze(1) * self.ffn(
            _modulate(self.ffn_norm(x), shift_mlp, scale_mlp)
        )


class FinalLayer(nn.Module):
    def __init__(self, c: ExpertConfig):
        super().__init__()
        width = c.hidden_size
        self.ffn_norm = _rms_norm(width, c.norm_eps)
        self.ffn = nn.Module()
        self.ffn.fc1 = nn.Linear(width, 4 * width)
        self.ffn.fc2 = nn.Linear(4 * width, c.action_dim)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(2 * width, 2 * width)
        )

    def forward(self, x, cond):
        shift, scale = self.adaLN_modulation(cond).chunk(2, dim=1)
        x = _modulate(self.ffn_norm(x), shift, scale)
        return self.ffn.fc2(F.silu(self.ffn.fc1(x)))


class RDT(nn.Module):
    def __init__(self, c: ExpertConfig):
        super().__init__()
        width = c.hidden_size
        self.num_register_tokens = c.num_register_tokens
        self.t_embedder = TimestepEmbedder(width)
        self.blocks = nn.ModuleList(RDTBlock(c) for _ in range(c.depth))
        self.final_layer = FinalLayer(c)
        self.register_tokens = nn.Parameter(
            torch.empty(1, c.num_register_tokens, width)
        )
        # Sin-cos tables of the release, loaded from the checkpoint.
        self.x_pos_emb = nn.Parameter(
            torch.empty(1, c.horizon + c.num_register_tokens, width)
        )
        self.state_pos_emb = nn.Parameter(torch.empty(1, 1, width))

    def forward(self, x, t, state, kv, mask):
        batch = x.shape[0]
        t = self.t_embedder(t).expand(batch, -1)
        cond = torch.cat((t[:, None], state + self.state_pos_emb), dim=1)
        cond = cond.reshape(batch, -1)
        x = torch.cat((x, self.register_tokens.expand(batch, -1, -1)), dim=1)
        x = x + self.x_pos_emb
        for block, (keys, values) in zip(self.blocks, kv, strict=True):
            x = block(x, cond, keys, values, mask)
        return self.final_layer(x, cond)[:, : -self.num_register_tokens]


class RDT2ActionExpert(nn.Module):
    """RDTRunner of the release: condition adaptors, RDT and the Euler sampler."""

    # Weights of the release's text-condition path, unused when the expert
    # attends to backbone K/V: the block's cond_norm and the cross K/V branch.
    UNUSED_WEIGHTS = (
        "cond_norm.weight",
        "cross_attn.wkv.weight",
        "cross_attn.norm_k.weight",
    )

    def __init__(self, c: ExpertConfig):
        super().__init__()
        self.config = c
        self.model = RDT(c)
        self.act_adaptor = _adaptor(c.action_dim, c.hidden_size)
        self.state_adaptor = _adaptor(c.state_dim, c.hidden_size)

    @staticmethod
    def expand_kv(kv, mask, num_heads):
        """Backbone K/V [batch, kv_heads, len, dim] to per-head SDPA operands."""
        expanded = []
        for keys, values in kv:
            groups = num_heads // keys.shape[1]
            expanded.append(
                (
                    keys.repeat_interleave(groups, dim=1),
                    values.repeat_interleave(groups, dim=1),
                )
            )
        # The release always passes the boolean processor mask to SDPA.
        return expanded, mask[:, None, None, :]

    def sample(self, state, noise, kv, mask, num_steps: int) -> torch.Tensor:
        """Rectified-flow Euler integration from t = 0 (noise) to t = 1."""
        dtype = noise.dtype
        kv, mask = self.expand_kv(kv, mask, self.config.num_heads)
        state = self.state_adaptor(state[:, None].to(dtype))
        # The release accumulates t in the model dtype.
        t = torch.zeros(1, dtype=dtype, device=noise.device)
        step = 1.0 / num_steps
        x = noise
        for _ in range(num_steps):
            velocity = self.model(self.act_adaptor(x), t, state, kv, mask)
            x = velocity * step + x
            t += step
        return x


class KVOnlyDecoderLayer(nn.Module):
    """The deepest cross-attended layer: the expert reads only its K/V."""

    # Submodules of the wrapped layer whose outputs nothing reads.
    UNUSED = ("self_attn.q_proj", "self_attn.o_proj", "post_attention_layernorm", "mlp")

    def __init__(self, layer: nn.Module):
        super().__init__()
        self.attention_type = layer.attention_type
        self.input_layernorm = layer.input_layernorm
        self.self_attn = layer.self_attn
        for name in ("q_proj", "o_proj", "attn"):
            delattr(self.self_attn, name)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        cache_position=None,
        **kwargs,
    ):
        attn = self.self_attn
        x = self.input_layernorm(hidden_states)
        batch, length, _ = x.shape
        shape = (batch, length, -1, attn.head_dim)
        keys = _linear_output(attn.k_proj, x).view(shape).transpose(1, 2)
        values = _linear_output(attn.v_proj, x).view(shape).transpose(1, 2)
        # RoPE rotates each operand independently; the key stands in for the query.
        _, keys = apply_qwen_vl_text_rope(attn.rotary_emb, position_ids, keys, keys)
        past_key_values.update(
            keys, values, attn.layer_idx, {"cache_position": cache_position}
        )
        return hidden_states


class RDT2Backbone(nn.Module):
    """Vision tower and the first ``num_layers`` decoder layers of RDT2-VQ."""

    def __init__(self, hf_config, num_layers: int):
        super().__init__()
        config = copy.deepcopy(hf_config)
        text = config.text_config
        if num_layers > text.num_hidden_layers:
            raise ValueError(
                f"RDT2 expert needs {num_layers} backbone layers, "
                f"the backbone has {text.num_hidden_layers}"
            )
        text.num_hidden_layers = num_layers
        text.layer_types = text.layer_types[:num_layers]
        text._attn_implementation = "sdpa"
        self.config = config
        self.model = Qwen2_5_VLModel(config, enable_image_understanding=True)
        layers = self.model.language_model.layers
        layers[-1] = KVOnlyDecoderLayer(layers[-1])

    def forward(self, input_ids, attention_mask, pixel_values, image_grid_thw):
        """Post-RoPE K/V per layer, each [batch, kv_heads, len, head_dim]."""
        cache = DynamicCache(config=self.config.text_config)
        with set_forward_context(current_timestep=0, attn_metadata=None):
            self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                past_key_values=cache,
                use_cache=True,
            )
        return [(layer.keys, layer.values) for layer in cache.layers]
