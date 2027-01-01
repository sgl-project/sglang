# SPDX-License-Identifier: Apache-2.0
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import QKVParallelLinear, RowParallelLinear
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.runtime_context import get_parallel


def init_bailing_attention(
    layer, config, layer_id, alt_stream, quant_config, prefix
) -> None:
    layer.layer_id = layer_id
    layer.alt_stream = alt_stream

    layer.hidden_size = config.hidden_size
    tp_size = get_parallel().attn_tp_size
    layer.total_num_heads = config.num_attention_heads
    assert layer.total_num_heads % tp_size == 0
    layer.num_heads = layer.total_num_heads // tp_size
    layer.total_num_kv_heads = config.num_key_value_heads
    if layer.total_num_kv_heads >= tp_size:
        assert layer.total_num_kv_heads % tp_size == 0
    else:
        assert tp_size % layer.total_num_kv_heads == 0
    layer.num_kv_heads = max(1, layer.total_num_kv_heads // tp_size)
    layer.head_dim = getattr(config, "head_dim", None)
    if layer.head_dim is None:
        layer.head_dim = layer.hidden_size // layer.total_num_heads

    layer.q_size = layer.num_heads * layer.head_dim
    layer.kv_size = layer.num_kv_heads * layer.head_dim
    layer.scaling = layer.head_dim**-0.5

    layer.split_qkv = getattr(config, "using_split_qkv_in_self_attention", False)
    assert not layer.split_qkv, "split_qkv is not supported for now"
    layer.use_qk_norm = getattr(config, "use_qk_norm", False)

    layer.query_key_value = QKVParallelLinear(
        layer.hidden_size,
        layer.head_dim,
        layer.total_num_heads,
        layer.total_num_kv_heads,
        bias=(config.use_bias or config.use_qkv_bias),
        quant_config=quant_config,
        prefix=f"{prefix}.qkv_proj",
    )
    if layer.use_qk_norm:
        layer.query_layernorm = RMSNorm(layer.head_dim, eps=config.rms_norm_eps)
        layer.key_layernorm = RMSNorm(layer.head_dim, eps=config.rms_norm_eps)

    layer.dense = RowParallelLinear(
        layer.total_num_heads * layer.head_dim,
        layer.hidden_size,
        bias=config.use_bias,
        quant_config=quant_config,
        prefix=f"{prefix}.o_proj",
        reduce_results=False,
    )
    if hasattr(config, "rotary_dim"):
        layer.rotary_dim = config.rotary_dim
    elif hasattr(config, "partial_rotary_factor"):
        layer.rotary_dim = int(layer.head_dim * config.partial_rotary_factor)
    else:
        layer.rotary_dim = layer.head_dim
    layer.max_position_embeddings = config.max_position_embeddings


def init_bailing_gate(layer, config, prefix, gate_cls) -> None:
    layer.num_expert_group = getattr(config, "n_group", 0)
    layer.topk_group = getattr(config, "topk_group", 0)
    if layer.num_expert_group > 0 or layer.topk_group > 0:
        assert (
            layer.num_expert_group > 0
            and 0 < layer.topk_group <= layer.num_expert_group
        )
        layer.use_grouped_topk = True
    else:
        layer.num_expert_group = layer.topk_group = None
        layer.use_grouped_topk = False

    layer.num_experts = config.num_experts

    layer.gate = gate_cls(
        hidden_size=config.hidden_size,
        num_experts=config.num_experts,
        params_dtype=layer.router_dtype,
        has_correction_bias=bool(
            getattr(config, "moe_router_enable_expert_bias", False)
        ),
        correction_bias_name="expert_bias",
        prefix=add_prefix("gate", prefix),
    )
    layer.correction_bias = (
        layer.gate.expert_bias.data if layer.gate.expert_bias is not None else None
    )
