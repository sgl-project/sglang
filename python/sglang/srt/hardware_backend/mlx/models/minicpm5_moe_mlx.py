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
"""MiniCPM5-15B-A2.5B (``minicpm5_moe``) for mlx-lm.

mlx-lm 0.32 has no ``mlx_lm/models/minicpm5_moe.py``, so
``mlx_lm.load()`` fails with "Model type minicpm5_moe not supported." for
``openbmb/MiniCPM5-15B-A2.5B-MLX``.  This file is the missing architecture;
``sglang.srt.hardware_backend.mlx.models`` registers it under
``mlx_lm.models.minicpm5_moe`` before the MLX runner loads a checkpoint
(see ``install_vendored_model_architectures``), so the HF repo id works
without a ``model_file`` copy or ``--trust-remote-code``.

The math mirrors the SGLang CUDA port (``sglang/srt/models/minicpm5.py``),
which is the reference for this port:

* **Gated attention.** ``use_gated_attention`` fuses the output gate into
  ``q_proj`` as a per-head interleaved ``[q_head; gate_head]`` table, so
  ``q_proj`` is ``(2 * n_heads * head_dim, hidden)`` and the forward splits
  every head into q / gate before RoPE.  The SGLang MLX batched-decode
  wrapper performs the same split when it sees a ``2 * q_width``
  ``q_proj`` output, so prefill (inner module) and decode (wrapper) agree.
* **Sparse MoE.** Layer 0 is a dense MLP; layers ``first_k_dense_replace``
  onward route to 160 experts (16 per token) plus one plain shared expert.
  Routing is DeepSeek-V3 style: router logits are computed in float32, a
  sigmoid turns them into scores, ``e_score_correction_bias`` is added **for
  selection only**, the selected scores are renormalized (``norm_topk_prob``)
  and the routed sum is scaled by ``routed_scaling_factor``; the shared
  expert is added unscaled.
* **RoPE** is the standard non-traditional (split-half / NeoX) layout at
  ``rope_theta``, matching HF ``rotate_half``.  There is no q/k norm.

The 4-bit MLX checkpoint ships already quantized (``quantization`` in
``config.json``, affine/group 128), which mlx-lm applies to every module
with ``.scales`` in the checkpoint — including ``SwitchGLU``'s stacked
expert linears — so nothing here is quantization-specific.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import (
    BaseModelArgs,
    create_attention_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import KVCache
from mlx_lm.models.switch_layers import SwitchGLU

# Same epsilon the CUDA TopK uses when renormalizing sigmoid weights.
_RENORMALIZE_SUM_EPSILON = 1e-20

# Checkpoint keys that a complete MiniCPM5 MoE export must carry per layer.
# Only used by sanitize() to fail loudly on a mismatched checkpoint.
_SUPPORTED_ROPE_SCALINGS = (None, "default")


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "minicpm5_moe"
    hidden_size: int = 2048
    num_hidden_layers: int = 28
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    intermediate_size: int = 8192
    moe_intermediate_size: int = 512
    vocab_size: int = 130560
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5_000_000.0
    max_position_embeddings: int = 524288
    tie_word_embeddings: bool = False
    n_routed_experts: int = 160
    n_shared_experts: int = 1
    num_experts_per_tok: int = 16
    first_k_dense_replace: int = 1
    routed_scaling_factor: float = 3.66
    norm_topk_prob: bool = True
    use_gated_attention: bool = True
    rope_scaling: Optional[Dict[str, Union[str, float]]] = None

    def __post_init__(self):
        if self.head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {self.head_dim}")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be a "
                f"multiple of num_key_value_heads ({self.num_key_value_heads})"
            )
        if self.tie_word_embeddings:
            raise ValueError(
                "MiniCPM5 does not tie embeddings; tie_word_embeddings must be False"
            )
        if self.rope_scaling not in _SUPPORTED_ROPE_SCALINGS:
            raise ValueError(
                f"rope_scaling={self.rope_scaling!r} is not supported by this "
                "port; only the plain RoPE layout is implemented"
            )
        if not 0 <= self.first_k_dense_replace <= self.num_hidden_layers:
            raise ValueError(
                f"first_k_dense_replace={self.first_k_dense_replace} is outside "
                f"[0, {self.num_hidden_layers}]"
            )
        if self.n_routed_experts <= 0:
            raise ValueError(
                f"n_routed_experts must be positive, got {self.n_routed_experts}"
            )
        if not 0 < self.num_experts_per_tok <= self.n_routed_experts:
            raise ValueError(
                f"num_experts_per_tok={self.num_experts_per_tok} must be in "
                f"[1, {self.n_routed_experts}]"
            )
        if self.n_shared_experts < 0:
            raise ValueError(
                f"n_shared_experts must be >= 0, got {self.n_shared_experts}"
            )


class MiniCPM5Attention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = args.head_dim**-0.5
        self.use_gated_attention = args.use_gated_attention

        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim

        # With the output gate, q_proj holds the per-head interleaved
        # [q_head; gate_head] table; the split happens in the forward pass
        # (and, during batched decode, in MLXAttentionWrapper).
        self.q_proj = nn.Linear(
            args.hidden_size,
            2 * q_dim if self.use_gated_attention else q_dim,
            bias=False,
        )
        self.k_proj = nn.Linear(args.hidden_size, kv_dim, bias=False)
        self.v_proj = nn.Linear(args.hidden_size, kv_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, args.hidden_size, bias=False)
        self.rope = nn.RoPE(
            self.head_dim,
            traditional=False,
            base=args.rope_theta,
        )

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        B, L, _ = x.shape
        H, Hk, D = self.n_heads, self.n_kv_heads, self.head_dim

        q = self.q_proj(x)
        gate = None
        if self.use_gated_attention:
            q, gate = mx.split(q.reshape(B, L, H, 2 * D), 2, axis=-1)
        else:
            q = q.reshape(B, L, H, D)
        k = self.k_proj(x).reshape(B, L, Hk, D)
        v = self.v_proj(x).reshape(B, L, Hk, D)

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        if cache is not None:
            q = self.rope(q, offset=cache.offset)
            k = self.rope(k, offset=cache.offset)
            k, v = cache.update_and_fetch(k, v)
        else:
            q = self.rope(q)
            k = self.rope(k)

        out = scaled_dot_product_attention(q, k, v, cache, scale=self.scale, mask=mask)

        out = out.transpose(0, 2, 1, 3)
        if gate is not None:
            # Reference gates in float32 (sigmoid of the fp32 gate), like the
            # CUDA port's ``output * torch.sigmoid(gate)``.
            out = out * mx.sigmoid(gate.astype(mx.float32)).astype(out.dtype)
        return self.o_proj(out.reshape(B, L, -1))


class MiniCPM5MLP(nn.Module):
    """Dense SwiGLU used by layer 0 and by the shared expert."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class MiniCPM5Router(nn.Module):
    """Router logits in float32 plus the selection-only correction bias.

    The parameter is a raw ``(n_experts, hidden)`` array (not ``nn.Linear``)
    so the checkpoint keys stay ``...mlp.gate.weight`` /
    ``...mlp.gate.e_score_correction_bias`` and the router is never
    quantized — the CUDA port keeps these two in the checkpoint dtype /
    float32 respectively.
    """

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.weight = mx.zeros((args.n_routed_experts, args.hidden_size))
        self.e_score_correction_bias = mx.zeros(
            (args.n_routed_experts,), dtype=mx.float32
        )
        # Cached float32 copy of ``weight``, filled on the first call.  The
        # router runs once per layer per step, and an ``astype`` inside it
        # re-reads and re-writes the whole (n_experts, hidden) table every
        # time -- 27 layers x 1.3 MB on MiniCPM5, a measurable slice of a
        # bandwidth-bound decode step.  ``object.__setattr__`` keeps it out of
        # the parameter tree (it is derived state, not a weight), and it is
        # built lazily so a load-time dtype cast done through ``update()``
        # still lands before the copy exists.
        object.__setattr__(self, "_weight_f32", None)

    def __call__(self, x: mx.array) -> mx.array:
        # Reference: F.linear(hidden.float(), weight.float()).
        weight = self._weight_f32
        if weight is None:
            weight = self.weight.astype(mx.float32)
            object.__setattr__(self, "_weight_f32", weight)
        return mx.matmul(x.astype(mx.float32), weight.T)


class MiniCPM5MoE(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.top_k = args.num_experts_per_tok
        self.norm_topk_prob = args.norm_topk_prob
        self.routed_scaling_factor = args.routed_scaling_factor

        self.gate = MiniCPM5Router(args)
        self.switch_mlp = SwitchGLU(
            args.hidden_size, args.moe_intermediate_size, args.n_routed_experts
        )
        self.shared_experts = (
            MiniCPM5MLP(
                args.hidden_size, args.moe_intermediate_size * args.n_shared_experts
            )
            if args.n_shared_experts
            else None
        )

    def __call__(self, x: mx.array) -> mx.array:
        # DeepSeek-V3 routing with sigmoid scores: the correction bias only
        # steers which experts are picked; the weights are the raw scores.
        scores = mx.sigmoid(self.gate(x))
        scores_for_choice = scores + self.gate.e_score_correction_bias

        k = self.top_k
        inds = mx.argpartition(scores_for_choice, kth=-k, axis=-1)[..., -k:]
        inds = mx.stop_gradient(inds)
        weights = mx.take_along_axis(scores, inds, axis=-1)
        if self.norm_topk_prob:
            weights = weights / (
                mx.sum(weights, axis=-1, keepdims=True) + _RENORMALIZE_SUM_EPSILON
            )

        y = self.switch_mlp(x, inds)
        y = (y * weights[..., None].astype(y.dtype)).sum(axis=-2)
        y = y * self.routed_scaling_factor

        if self.shared_experts is not None:
            y = y + self.shared_experts(x)
        return y


class MiniCPM5DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.self_attn = MiniCPM5Attention(args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, args.rms_norm_eps
        )
        if layer_idx < args.first_k_dense_replace:
            self.mlp = MiniCPM5MLP(args.hidden_size, args.intermediate_size)
        else:
            self.mlp = MiniCPM5MoE(args)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        h = x + self.self_attn(self.input_layernorm(x), mask, cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class MiniCPM5Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.vocab_size = args.vocab_size
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            MiniCPM5DecoderLayer(args, i) for i in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, args.rms_norm_eps)

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Any] = None,
        input_embeddings: Optional[mx.array] = None,
    ) -> mx.array:
        h = (
            input_embeddings
            if input_embeddings is not None
            else self.embed_tokens(inputs)
        )
        if cache is None:
            cache = [None] * len(self.layers)
        # Every layer is full attention, so one mask from the first cache
        # covers the stack (mlx-lm convention).  The SGLang batched-decode
        # wrapper ignores it: it builds its own padded mask from the
        # BatchedDecodeContext.
        mask = create_attention_mask(h, cache[0])
        for layer, c in zip(self.layers, cache):
            h = layer(h, mask, c)
        return self.norm(h)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = MiniCPM5Model(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    @property
    def layers(self) -> List[Any]:
        return self.model.layers

    def make_cache(self) -> List[Any]:
        return [KVCache() for _ in range(len(self.model.layers))]

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Any] = None,
        input_embeddings: Optional[mx.array] = None,
    ) -> mx.array:
        return self.lm_head(self.model(inputs, cache, input_embeddings))

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    def _expected_keys(self) -> set:
        """The complete text-only key schema of a MiniCPM5 MoE export."""
        keys = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
        for i in range(self.args.num_hidden_layers):
            prefix = f"model.layers.{i}."
            keys.update(
                prefix + suffix
                for suffix in (
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                    "self_attn.o_proj.weight",
                    "input_layernorm.weight",
                    "post_attention_layernorm.weight",
                )
            )
            if i < self.args.first_k_dense_replace:
                keys.update(
                    prefix + suffix
                    for suffix in (
                        "mlp.gate_proj.weight",
                        "mlp.up_proj.weight",
                        "mlp.down_proj.weight",
                    )
                )
            else:
                moe_suffixes = {
                    "mlp.gate.weight",
                    "mlp.gate.e_score_correction_bias",
                    "mlp.switch_mlp.gate_proj.weight",
                    "mlp.switch_mlp.up_proj.weight",
                    "mlp.switch_mlp.down_proj.weight",
                }
                if self.args.n_shared_experts:
                    moe_suffixes |= {
                        "mlp.shared_experts.gate_proj.weight",
                        "mlp.shared_experts.up_proj.weight",
                        "mlp.shared_experts.down_proj.weight",
                    }
                keys.update(prefix + suffix for suffix in moe_suffixes)
        return keys

    def sanitize(self, weights: dict) -> dict:
        """Drop RoPE buffers (mlx derives them) and validate the schema.

        The MLX 4-bit export uses HF-canonical names and the HF-linear
        layout, so no renaming or transposition is needed; a checkpoint with
        a different schema is rejected rather than loaded into a model that
        silently computes garbage.  Quantized exports additionally carry
        ``.scales`` / ``.biases`` siblings, which are passed through for
        ``mlx_lm``'s quantizer.
        """
        out = {name: w for name, w in weights.items() if "rotary_emb" not in name}

        quant_suffixes = (".scales", ".biases")
        base_keys = {
            name
            for name in out
            if not name.endswith(quant_suffixes)
        }
        expected = self._expected_keys()
        missing = sorted(expected - base_keys)
        unexpected = sorted(k for k in base_keys if k not in expected)
        if missing or unexpected:
            raise ValueError(
                "not a complete MiniCPM5 MoE MLX checkpoint: "
                f"{len(missing)} missing keys {missing[:4]}"
                f"{'...' if len(missing) > 4 else ''}, "
                f"{len(unexpected)} unexpected keys {unexpected[:4]}"
                f"{'...' if len(unexpected) > 4 else ''}"
            )

        args = self.args
        q_width = args.num_attention_heads * args.head_dim
        expected_q_width = 2 * q_width if args.use_gated_attention else q_width
        q_shape = tuple(out["model.layers.0.self_attn.q_proj.weight"].shape)
        # Quantized weights are packed along the input dim (one uint32 per 8
        # 4-bit values); only the output dim is comparable.
        if q_shape[0] != expected_q_width:
            raise ValueError(
                f"q_proj.weight has output dim {q_shape[0]}, expected "
                f"{expected_q_width} (use_gated_attention="
                f"{args.use_gated_attention}, n_heads={args.num_attention_heads}, "
                f"head_dim={args.head_dim})"
            )
        embed_shape = tuple(out["model.embed_tokens.weight"].shape)
        # An embedding table is quantized (if at all) along its width, so only
        # the vocabulary dimension is comparable across layouts.
        if embed_shape[0] != args.vocab_size:
            raise ValueError(
                f"embed_tokens.weight has {embed_shape[0]} rows, expected "
                f"vocab_size={args.vocab_size}"
            )
        return out


EntryClass = Model
