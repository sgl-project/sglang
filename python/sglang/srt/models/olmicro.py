"""Native inference for the released Olmicro checkpoints."""

from collections.abc import Iterable

import torch
from torch import nn

from sglang.kernels.ops.activation.activation import (
    silu_and_mul_with_activation_rounding,
)
from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm as RMSNormGated
from sglang.srt.configs.olmicro import OlmicroConfig
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_cuda


class OlmicroSiluAndMul(nn.Module):
    """Fuse SwiGLU while preserving the release's BF16 SiLU intermediate."""

    def forward(self, x):
        return silu_and_mul_with_activation_rounding(x)


def _packed_shards(param_name, shards):
    """Map checkpoint module names to (packed param, row offset, rows)."""
    offsets, start = {}, 0
    for name, size in shards:
        offsets[name] = (param_name, start, size)
        start += size
    return offsets


class OlmicroMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        inter = config.intermediate_size
        self.gate_up_proj = nn.Linear(config.hidden_size, 2 * inter, bias=False)
        self.packed_shards = _packed_shards(
            "gate_up_proj.weight", (("gate_proj", inter), ("up_proj", inter))
        )
        self.down_proj = nn.Linear(inter, config.hidden_size, bias=False)
        self.act_fn = OlmicroSiluAndMul()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_up_proj(x)))


class OlmicroGDN(nn.Module):
    def __init__(self, config, layer_id):
        super().__init__()
        key_dim = config.linear_num_key_heads * config.linear_key_head_dim
        value_dim = config.linear_num_value_heads * config.linear_value_head_dim
        qkv_dims = (key_dim, key_dim, value_dim)
        self.qkv_proj = nn.Linear(config.hidden_size, sum(qkv_dims), bias=False)
        # Depthwise causal-conv filters, packed as [q | k | v] rows of kernel taps.
        self.conv_weight = nn.Parameter(
            torch.empty(sum(qkv_dims), config.linear_conv_kernel_dim)
        )
        self.packed_shards = {
            **_packed_shards(
                "qkv_proj.weight", zip(("q_proj", "k_proj", "v_proj"), qkv_dims)
            ),
            **_packed_shards(
                "conv_weight", zip(("q_conv1d", "k_conv1d", "v_conv1d"), qkv_dims)
            ),
        }
        self.a_proj = nn.Linear(
            config.hidden_size, config.linear_num_value_heads, bias=False
        )
        self.b_proj = nn.Linear(
            config.hidden_size, config.linear_num_value_heads, bias=False
        )
        self.g_proj = nn.Linear(config.hidden_size, value_dim, bias=False)
        self.o_proj = nn.Linear(value_dim, config.hidden_size, bias=False)
        self.A_log = nn.Parameter(
            torch.empty(config.linear_num_value_heads, dtype=torch.float32)
        )
        self.dt_bias = nn.Parameter(torch.empty(config.linear_num_value_heads))
        self.o_norm = RMSNormGated(
            config.linear_value_head_dim,
            eps=1e-5,
            activation="silu",
            device=self.qkv_proj.weight.device,
            dtype=torch.get_default_dtype(),
        )
        self.attn = RadixLinearAttention(
            layer_id=layer_id,
            num_q_heads=config.linear_num_key_heads,
            num_k_heads=config.linear_num_key_heads,
            num_v_heads=config.linear_num_value_heads,
            head_q_dim=config.linear_key_head_dim,
            head_k_dim=config.linear_key_head_dim,
            head_v_dim=config.linear_value_head_dim,
            conv_weights=self.conv_weight,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            beta_scale=2.0 if config.linear_allow_neg_eigval else 1.0,
        )

    def forward(self, x, batch):
        qkv = self.qkv_proj(x)
        out = self.attn(batch, mixed_qkv=qkv, a=self.a_proj(x), b=self.b_proj(x))
        gate = self.g_proj(x)
        out = self.o_norm(
            out.reshape(-1, self.o_norm.weight.numel()),
            gate.reshape(-1, self.o_norm.weight.numel()),
        )
        return self.o_proj(out.reshape(x.shape[0], -1))


class OlmicroAttention(nn.Module):
    def __init__(self, config, layer_id):
        super().__init__()
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        size = self.heads * self.head_dim
        kv_size = self.kv_heads * self.head_dim
        self.qkv_sizes = (size, kv_size, kv_size)
        self.qkv_proj = nn.Linear(config.hidden_size, sum(self.qkv_sizes), bias=False)
        self.packed_shards = _packed_shards(
            "qkv_proj.weight", zip(("q_proj", "k_proj", "v_proj"), self.qkv_sizes)
        )
        self.o_proj = nn.Linear(size, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(
            self.head_dim, eps=config.rms_norm_eps, cast_x_before_out_mul=True
        )
        self.k_norm = RMSNorm(
            self.head_dim, eps=config.rms_norm_eps, cast_x_before_out_mul=True
        )
        if config.use_attention_gate:
            self.attn_gate = nn.Linear(config.hidden_size, size, bias=False)
        self.attn = RadixAttention(
            self.heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.kv_heads,
            layer_id=layer_id,
        )

    def forward(self, x, batch):
        q, k, v = self.qkv_proj(x).split(self.qkv_sizes, dim=-1)
        q = self.q_norm(q.reshape(-1, self.heads, self.head_dim))
        k = self.k_norm(k.reshape(-1, self.kv_heads, self.head_dim))
        v = v.reshape(-1, self.kv_heads, self.head_dim)
        out = self.attn(q, k, v, batch).reshape(x.shape[0], -1)
        if hasattr(self, "attn_gate"):
            out = out * self.attn_gate(x).float().sigmoid().to(out.dtype)
        return self.o_proj(out)


class OlmicroDecoderLayer(nn.Module):
    def __init__(self, config, layer_id):
        super().__init__()
        self.linear = config.layer_types[layer_id] == "linear_attention"
        if self.linear:
            self.linear_attn = OlmicroGDN(config, layer_id)
        else:
            self.self_attn = OlmicroAttention(config, layer_id)
        self.input_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, cast_x_before_out_mul=True
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, cast_x_before_out_mul=True
        )
        self.ffn_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, cast_x_before_out_mul=True
        )
        self.post_feedforward_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, cast_x_before_out_mul=True
        )
        self.mlp = OlmicroMLP(config)

    def forward(self, x, batch):
        mixer = self.linear_attn if self.linear else self.self_attn
        x = x + self.post_attention_layernorm(mixer(self.input_layernorm(x), batch))
        return x + self.post_feedforward_layernorm(self.mlp(self.ffn_layernorm(x)))


class OlmicroModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embed_norm = RMSNorm(
            config.hidden_size,
            eps=config.embedding_norm_eps,
            cast_x_before_out_mul=True,
        )
        self.embed_scale = config.embed_scale
        self.layers = nn.ModuleList(
            OlmicroDecoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, cast_x_before_out_mul=True
        )

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        x = self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        x = self.embed_norm(x * self.embed_scale)
        for layer in self.layers:
            x = layer(x, forward_batch)
        return self.norm(x)


class OlmicroForCausalLM(nn.Module):
    def __init__(self, config: OlmicroConfig, quant_config=None, prefix=""):
        super().__init__()
        if not is_cuda():
            raise ValueError("Olmicro requires an NVIDIA CUDA device")
        if get_parallel().tp_size != 1 or get_parallel().pp_size != 1:
            raise ValueError("Native Olmicro currently requires TP1/PP1")
        if quant_config is not None or torch.get_default_dtype() != torch.bfloat16:
            raise ValueError("Native Olmicro currently requires unquantized BF16")
        if config.hidden_act != "silu" or not config.use_head_qk_norm:
            raise ValueError(
                "Unsupported Olmicro activation or missing QK normalization"
            )
        if config.attention_bias or config.tie_word_embeddings:
            raise ValueError("Unsupported biased or tied Olmicro checkpoint")
        self.config = config
        self.model = OlmicroModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.logits_processor = LogitsProcessor(config)

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        if forward_batch.forward_mode.is_idle():
            hidden = self.lm_head.weight.new_empty((0, self.config.hidden_size))
        else:
            hidden = self.model(input_ids, positions, forward_batch, input_embeds)
        return self.logits_processor(input_ids, hidden, self.lm_head, forward_batch)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded = set()
        modules = dict(self.named_modules())
        for name, weight in weights:
            shard = self._packed_shard(modules, name)
            if shard is not None:
                name, start, rows = shard
                # Checkpoint conv filters are [channels, 1, taps].
                weight = weight.squeeze(1) if weight.dim() == 3 else weight
            if name not in params:
                raise ValueError(f"Unexpected Olmicro checkpoint tensor: {name}")
            if shard is None:
                default_weight_loader(params[name], weight)
            else:
                target = params[name].data.narrow(0, start, rows)
                if target.shape != weight.shape:
                    raise ValueError(
                        f"Olmicro shard shape mismatch for {name}: "
                        f"{tuple(weight.shape)} vs {tuple(target.shape)}"
                    )
                target.copy_(weight)
            loaded.add(name)
        return loaded

    @staticmethod
    def _packed_shard(modules, name):
        """Resolve a release tensor name to (packed param, row offset, rows)."""
        module_name, _, leaf = name.rpartition(".")
        parent_name, _, component = module_name.rpartition(".")
        parent = modules.get(parent_name)
        if leaf != "weight" or not isinstance(parent, _PACKED_MODULES):
            return None
        if component not in parent.packed_shards:
            return None
        packed_name, start, rows = parent.packed_shards[component]
        return f"{parent_name}.{packed_name}", start, rows


_PACKED_MODULES = (OlmicroMLP, OlmicroGDN, OlmicroAttention)

EntryClass = OlmicroForCausalLM
