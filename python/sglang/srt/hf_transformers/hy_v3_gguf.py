# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Reconstruct an HYV3 config from a GGUF whose transformers mapping lacks it.

``transformers`` implements ``HYV3Config`` but its GGUF loader has no
``GGUF_CONFIG_MAPPING`` entry for ``hy_v3``, so a checkpoint that ships only a
``.gguf`` file (no sibling ``config.json``) cannot be opened. This module reads
the fields HYV3 needs from the GGUF metadata and tensor table, mirroring what
``tencent/Hy-MT3-30B-A3B`` stores in its ``config.json``.

The mapping is shaped like the entries transformers itself carries in
``transformers.integrations.gguf.gguf_config_mapping``, so it can be dropped once
``GGUF_CONFIG_MAPPING`` gains a ``hy_v3`` entry.
"""

from typing import Any, Dict

from transformers import HYV3Config

_ARCH = "hy_v3"


def _read_gguf(gguf_path: str):
    from gguf import GGUFReader

    reader = GGUFReader(gguf_path)
    meta = {key: field.contents() for key, field in reader.fields.items()}
    shapes = {
        tensor.name: tuple(int(x) for x in tensor.shape) for tensor in reader.tensors
    }
    return meta, shapes


def hy_v3_config_kwargs_from_gguf(gguf_path: str) -> Dict[str, Any]:
    """Build ``HYV3Config`` keyword arguments from GGUF metadata and tensors."""
    meta, shapes = _read_gguf(gguf_path)
    names = set(shapes)

    def get(suffix: str):
        key = f"{_ARCH}.{suffix}"
        if key not in meta:
            raise ValueError(f"HYV3 GGUF is missing required metadata {key!r}")
        return meta[key]

    def opt(suffix: str):
        return meta.get(f"{_ARCH}.{suffix}")

    def token_id(name: str):
        # llama.cpp writes a tokenizer's ids only when it has them, and
        # transformers' own GGUF mapping leaves an absent id as None -- the value
        # a config carries by default.
        value = meta.get(f"tokenizer.ggml.{name}")
        return None if value is None else int(value)

    if "token_embd.weight" not in shapes:
        raise ValueError("HYV3 GGUF is missing token_embd.weight")

    num_hidden_layers = int(get("block_count"))
    if num_hidden_layers <= 0:
        raise ValueError(f"HYV3 GGUF has invalid block_count={num_hidden_layers}")

    first_k_dense_replace = 0
    while (
        first_k_dense_replace < num_hidden_layers
        and f"blk.{first_k_dense_replace}.ffn_gate_inp.weight" not in names
    ):
        first_k_dense_replace += 1
    if first_k_dense_replace == num_hidden_layers:
        raise ValueError("HYV3 GGUF has no sparse MoE layer")

    for layer in range(first_k_dense_replace, num_hidden_layers):
        if f"blk.{layer}.ffn_gate_inp.weight" not in names:
            raise ValueError(
                f"HYV3 GGUF layer {layer} is dense but layer "
                f"{first_k_dense_replace} is sparse; mlp_layer_types are not contiguous"
            )

    expert_intermediate_size = int(get("expert_feed_forward_length"))
    shared_intermediate_size = int(opt("expert_shared_feed_forward_length") or 0)
    if expert_intermediate_size <= 0:
        raise ValueError("HYV3 GGUF has invalid expert_feed_forward_length")
    if shared_intermediate_size and shared_intermediate_size % expert_intermediate_size:
        raise ValueError(
            "HYV3 GGUF expert_shared_feed_forward_length is not a multiple of "
            "expert_feed_forward_length"
        )
    num_shared_experts = shared_intermediate_size // expert_intermediate_size

    num_attention_heads = int(get("attention.head_count"))
    head_dim = int(
        opt("attention.key_length")
        or int(get("embedding_length")) // num_attention_heads
    )

    vocab_size = shapes["token_embd.weight"][-1]
    if vocab_size <= 0:
        raise ValueError(f"HYV3 GGUF has invalid vocab size {vocab_size}")

    # llama.cpp's HYV3 conversion records none of these switches in metadata, so
    # the tensor table is the signal: each tensor is written exactly when the
    # reference config has the matching flag on.
    tie_word_embeddings = "output.weight" not in names
    return dict(
        architectures=["HYV3ForCausalLM"],
        vocab_size=vocab_size,
        hidden_size=int(get("embedding_length")),
        intermediate_size=int(get("feed_forward_length")),
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=int(get("attention.head_count_kv")),
        head_dim=head_dim,
        max_position_embeddings=int(get("context_length")),
        rms_norm_eps=float(get("attention.layer_norm_rms_epsilon")),
        hidden_act="silu",
        num_experts=int(get("expert_count")),
        moe_intermediate_size=expert_intermediate_size,
        num_experts_per_tok=int(get("expert_used_count")),
        num_shared_experts=num_shared_experts,
        first_k_dense_replace=first_k_dense_replace,
        mlp_layer_types=["dense"] * first_k_dense_replace
        + ["sparse"] * (num_hidden_layers - first_k_dense_replace),
        moe_router_use_sigmoid=int(get("expert_gating_func")) == 2,
        moe_router_enable_expert_bias=any(
            name.endswith(".exp_probs_b") for name in names
        ),
        route_norm=bool(get("expert_weights_norm")),
        router_scaling_factor=float(get("expert_weights_scale")),
        qk_norm=all(f"blk.0.attn_{name}_norm.weight" in names for name in ("q", "k")),
        tie_word_embeddings=tie_word_embeddings,
        attention_bias=any(name.endswith(".attn_q.bias") for name in names),
        mlp_bias=any(name.endswith(".ffn_gate.bias") for name in names),
        rope_parameters={
            "rope_theta": float(get("rope.freq_base")),
            "rope_type": "default",
        },
        bos_token_id=token_id("bos_token_id"),
        eos_token_id=token_id("eos_token_id"),
        pad_token_id=token_id("padding_token_id"),
        use_cache=True,
        # GGUF stores the output head (and embeddings) as raw BF16/F16, so the
        # fp32-logits path would only add a cast and a second weight copy.
        enable_lm_head_fp32=False,
        enable_moe_fp32_combine=False,
        output_router_logits=True,
    )


def build_hy_v3_gguf_config(gguf_path: str) -> HYV3Config:
    return HYV3Config(**hy_v3_config_kwargs_from_gguf(gguf_path))
