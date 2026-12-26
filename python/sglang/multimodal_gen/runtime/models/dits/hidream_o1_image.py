# SPDX-License-Identifier: Apache-2.0
"""HiDream-O1-Image: a pixel-level unified transformer (UiT) for text-to-image.

The checkpoint is a Qwen3-VL text backbone plus a flow-matching pixel head
(``x_embedder`` / ``t_embedder1`` / ``final_layer2``). There is no VAE and no
separate text encoder: the prompt is embedded by the backbone itself and the
image is a sequence of 32x32 raw pixel patches appended to the prompt tokens.
``model.visual.*`` and ``lm_head.weight`` ship in the checkpoint but are unused
for text-to-image, so the loader filters them out.
"""

import math
from typing import Any

import torch
from torch import nn

from sglang.kernels.ops.diffusion import (
    BitExactFusionGate,
    fused_qkv_qknorm_rope_bitexact,
    fused_rope_rotate_half_bitexact,
    tensors_equal,
)
from sglang.multimodal_gen.configs.models.dits.hidream_o1_image import (
    HiDreamO1ImageArchConfig,
    HiDreamO1ImageDitConfig,
)
from sglang.multimodal_gen.runtime.distributed import get_tp_world_size
from sglang.multimodal_gen.runtime.layers.activation import SiluAndMul
from sglang.multimodal_gen.runtime.layers.attention import LocalAttention
from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from sglang.multimodal_gen.runtime.layers.quantization import QuantizationConfig
from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
    qwen3_apply_rotary_pos_emb,
)
from sglang.multimodal_gen.runtime.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context_or_none,
)
from sglang.multimodal_gen.runtime.models.dits.base import BaseDiT
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)
_HIDREAM_ROPE = BitExactFusionGate("HiDream fused RoPE")
_HIDREAM_QKV_NORM_ROPE = BitExactFusionGate("HiDream fused QK-RMSNorm+RoPE")
_HIDREAM_MASKED_GQA = BitExactFusionGate(
    "HiDream dense grouped attention", per_signature=True
)

# Checkpoint prefixes that carry no parameter of this model.
UNUSED_CHECKPOINT_PREFIXES = ("model.visual.", "lm_head.")


def is_hidream_o1_image_weight(name: str) -> bool:
    return not name.startswith(UNUSED_CHECKPOINT_PREFIXES)


def timestep_embedding(
    timestep: torch.Tensor, dim: int, max_period: int = 10000
) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(0, half, dtype=torch.float32, device=timestep.device)
        / half
    )
    args = timestep[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class HiDreamO1RotaryEmbedding(nn.Module):
    # Interleaved mrope: the three position axes are woven into every third
    # rotary channel rather than laid out in contiguous sections, so neither
    # get_rope nor the Qwen2-VL section-concat form can express it.
    def __init__(
        self, head_dim: int, rope_theta: float, mrope_section: tuple[int, ...]
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.mrope_section = tuple(mrope_section)

    def forward(
        self, position_ids: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = position_ids.device
        # 64 floats; recomputing per step is cheaper than carrying a buffer that
        # meta-device init would leave unmaterialized.
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device)
                / self.head_dim
            )
        )
        # Autocast would run the matmul below in bf16 and visibly quantize the
        # position grid.
        with torch.autocast(device_type=device.type, enabled=False):
            inv_freq_expanded = inv_freq[None, None, :, None].expand(
                3, position_ids.shape[1], -1, 1
            )
            positions = position_ids[:, :, None, :].float()
            freqs = (inv_freq_expanded @ positions).transpose(2, 3)
            freqs_t = freqs[0]
            for axis, offset in enumerate((1, 2), start=1):
                length = self.mrope_section[axis] * 3
                freqs_t[..., offset:length:3] = freqs[axis, ..., offset:length:3]
            emb = torch.cat((freqs_t, freqs_t), dim=-1)
            return emb.cos().to(dtype), emb.sin().to(dtype)


class HiDreamO1MLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if hidden_act != "silu":
            raise ValueError(
                f"HiDream-O1-Image expects a SwiGLU MLP; got hidden_act={hidden_act!r}"
            )
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=[intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size,
            output_size=hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.gate_up_proj(x)
        x = self.act_fn(x)
        x, _ = self.down_proj(x)
        return x


try:
    import sgl_fa3 as _sgl_fa3
except ImportError:
    _sgl_fa3 = None


def _can_use_sm90_fa3_mixed_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_causal_tokens: int,
) -> bool:
    return (
        _sgl_fa3 is not None
        and q.is_cuda
        and torch.version.hip is None
        and q.dtype is torch.bfloat16
        and k.dtype is torch.bfloat16
        and v.dtype is torch.bfloat16
        and q.size(0) == 1
        and q.size(-1) == 128
        and q.stride(-1) == 1
        and k.stride(-1) == 1
        and v.stride(-1) == 1
        and 0 <= num_causal_tokens <= q.size(1)
        and torch.cuda.get_device_capability(q.device) == (9, 0)
    )


def _mixed_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_causal_tokens: int,
    scale: float,
) -> torch.Tensor:
    # The timestep token is the last prompt token. It sees the full sequence,
    # just like the image patches. The preceding text rows see a causal prefix.
    if _can_use_sm90_fa3_mixed_attention(q, k, v, num_causal_tokens):
        out = torch.empty_like(q)
        if num_causal_tokens < q.size(1):
            _sgl_fa3.flash_attn_with_kvcache(
                q[:, num_causal_tokens:],
                k,
                v,
                softmax_scale=scale,
                causal=False,
                out=out[:, num_causal_tokens:],
            )
        if num_causal_tokens:
            _sgl_fa3.flash_attn_with_kvcache(
                q[:, :num_causal_tokens],
                k[:, :num_causal_tokens],
                v[:, :num_causal_tokens],
                softmax_scale=scale,
                causal=True,
                out=out[:, :num_causal_tokens],
            )
        return out
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    enable_gqa = q.size(1) != k.size(1)
    suffix = torch.nn.functional.scaled_dot_product_attention(
        q[:, :, num_causal_tokens:], k, v, scale=scale, enable_gqa=enable_gqa
    )
    if not num_causal_tokens:
        return suffix.transpose(1, 2)
    prefix = torch.nn.functional.scaled_dot_product_attention(
        q[:, :, :num_causal_tokens],
        k[:, :, :num_causal_tokens],
        v[:, :, :num_causal_tokens],
        is_causal=True,
        scale=scale,
        enable_gqa=enable_gqa,
    )
    return torch.cat((prefix, suffix), dim=2).transpose(1, 2)


class HiDreamO1Attention(nn.Module):
    def __init__(
        self,
        config: HiDreamO1ImageArchConfig,
        supported_attention_backends: set[AttentionBackendEnum],
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        tp_size = get_tp_world_size()
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_heads % tp_size != 0:
            raise ValueError(
                f"num_attention_heads={self.total_num_heads} must be divisible by "
                f"tp_size={tp_size}"
            )
        if self.total_num_kv_heads % tp_size != 0:
            raise ValueError(
                f"num_key_value_heads={self.total_num_kv_heads} must be divisible by "
                f"tp_size={tp_size}"
            )
        self.num_heads = self.total_num_heads // tp_size
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = config.head_dim
        self._native_masked_gqa_heads = (
            self.num_heads == 32 and self.num_kv_heads == 8 and self.head_dim == 128
        )
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            hidden_size=config.hidden_size,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_kv_heads,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            input_size=self.total_num_heads * self.head_dim,
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        # The mask mixes causal text spans with a bidirectional image span, so
        # it is always supplied explicitly rather than via causal=True.
        self.attn = LocalAttention(
            num_heads=self.num_heads,
            head_size=self.head_dim,
            num_kv_heads=self.num_kv_heads,
            softmax_scale=self.scaling,
            causal=False,
            supported_attention_backends=supported_attention_backends,
            # The exact-length graph owns the mixed mask and its SDPA shape.
            capture_dense_attention=True,
        )

    def _masked_attention(self, q, k, v, mask):
        def repeated():
            return self.attn(q, k, v, attn_mask=mask)

        if (
            not self._native_masked_gqa_heads
            or not q.is_cuda
            or torch.version.hip is not None
            or q.dtype != torch.bfloat16
            or q.size(0) != 1
            or mask.ndim != 4
            or mask.shape[:2] != (1, 1)
            or mask.dtype != q.dtype
            or self.attn.allow_cudnn_sdp
            or torch.compiler.is_compiling()
            or torch.cuda.get_device_capability(q.device) not in ((9, 0), (10, 0))
            or not torch.backends.cuda.mem_efficient_sdp_enabled()
            or torch.backends.cuda.cudnn_sdp_enabled()
        ):
            return repeated()
        ctx = get_forward_context_or_none()
        params = getattr(getattr(ctx, "forward_batch", None), "sampling_params", None)
        if (
            params is None
            or params.quality not in ("lossless", "high")
            or params.attention_backend_override is not None
            or params.skip_softmax_params is not None
        ):
            return repeated()

        # The memory-efficient kernel indexes a KV head from the query head.
        # Verify each new input layout against the materialized-head dispatch.
        sig = (q.device, q.size(1), q.stride(), k.stride(), v.stride(), mask.stride())
        if not _HIDREAM_MASKED_GQA.is_verified(sig):
            candidate = torch.backends.cuda.SDPAParams(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                mask,
                0.0,
                False,
                True,
            )
            if not torch.backends.cuda.can_use_efficient_attention(candidate):
                return repeated()
        return _HIDREAM_MASKED_GQA.run(
            lambda: self.attn(q, k, v, attn_mask=mask, native_masked_gqa=True),
            repeated,
            sig=sig,
            logger=logger,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None,
        num_causal_tokens: int = 0,
    ) -> torch.Tensor:
        batch_size, seq_len = hidden_states.shape[0], hidden_states.shape[1]
        qkv, _ = self.qkv_proj(hidden_states)

        def _unfused_qknorm_rope() -> tuple[torch.Tensor, torch.Tensor]:
            q_in, k_in, _ = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q_n = self.q_norm(
                q_in.reshape(batch_size, seq_len, self.num_heads, self.head_dim)
            )
            k_n = self.k_norm(
                k_in.reshape(batch_size, seq_len, self.num_kv_heads, self.head_dim)
            )
            # cos/sin are [B, S, D]; broadcast over the head axis of [B, S, H, D].
            cos_b, sin_b = cos.unsqueeze(2), sin.unsqueeze(2)
            if (
                q_n.is_cuda
                and q_n.dtype is torch.bfloat16
                and q_n.is_contiguous()
                and k_n.is_contiguous()
            ):
                # Keep the BF16 rounding after each product in the eager RoPE.
                return _HIDREAM_ROPE.run(
                    lambda: (
                        fused_rope_rotate_half_bitexact(q_n, cos_b, sin_b),
                        fused_rope_rotate_half_bitexact(k_n, cos_b, sin_b),
                    ),
                    lambda: qwen3_apply_rotary_pos_emb(q_n, k_n, cos_b, sin_b),
                    equal=tensors_equal,
                    logger=logger,
                )
            return qwen3_apply_rotary_pos_emb(q_n, k_n, cos_b, sin_b)

        v = qkv[..., self.q_size + self.kv_size :].reshape(
            batch_size, seq_len, self.num_kv_heads, self.head_dim
        )
        if (
            qkv.is_cuda
            and torch.version.hip is None
            and qkv.dtype is torch.bfloat16
            and self.head_dim == 128
            and qkv.stride(-1) == 1
            and (batch_size == 1 or qkv.stride(0) == seq_len * qkv.stride(1))
            and isinstance(self.q_norm, nn.Module)
            and isinstance(self.k_norm, nn.Module)
            and hasattr(self.q_norm, "weight")
            and hasattr(self.k_norm, "weight")
            and getattr(self.q_norm, "variance_size_override", False) is None
            and getattr(self.k_norm, "variance_size_override", False) is None
            and not getattr(self.q_norm, "cast_x_before_out_mul", True)
            and not getattr(self.k_norm, "cast_x_before_out_mul", True)
            and hasattr(self.q_norm, "variance_epsilon")
            and hasattr(self.k_norm, "variance_epsilon")
            and self.q_norm.variance_epsilon == self.k_norm.variance_epsilon
            and cos.is_contiguous()
            and sin.is_contiguous()
            and cos.dtype is torch.bfloat16
            and sin.dtype is torch.bfloat16
            and cos.shape[-1] == self.head_dim
            and sin.shape[-1] == self.head_dim
        ):
            q, k = _HIDREAM_QKV_NORM_ROPE.run(
                lambda: fused_qkv_qknorm_rope_bitexact(
                    qkv,
                    self.q_norm.weight.data,
                    self.k_norm.weight.data,
                    cos,
                    sin,
                    self.num_heads,
                    self.num_kv_heads,
                    self.q_norm.variance_epsilon,
                ),
                _unfused_qknorm_rope,
                equal=tensors_equal,
                logger=logger,
            )
        else:
            q, k = _unfused_qknorm_rope()

        if attention_mask is None:
            attn_output = _mixed_attention(q, k, v, num_causal_tokens, self.scaling)
        else:
            attn_output = self._masked_attention(q, k, v, attention_mask)
        output, _ = self.o_proj(attn_output.reshape(batch_size, seq_len, -1))
        return output


class HiDreamO1DecoderLayer(nn.Module):
    def __init__(
        self,
        config: HiDreamO1ImageArchConfig,
        supported_attention_backends: set[AttentionBackendEnum],
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.self_attn = HiDreamO1Attention(
            config=config,
            supported_attention_backends=supported_attention_backends,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.mlp = HiDreamO1MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None,
        num_causal_tokens: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(
            hidden_states, cos, sin, attention_mask, num_causal_tokens
        )

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class HiDreamO1TextModel(nn.Module):
    def __init__(
        self,
        config: HiDreamO1ImageArchConfig,
        supported_attention_backends: set[AttentionBackendEnum],
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            org_num_embeddings=config.vocab_size,
            quant_config=quant_config,
            prefix=f"{prefix}.embed_tokens",
        )
        self.layers = nn.ModuleList(
            [
                HiDreamO1DecoderLayer(
                    config=config,
                    supported_attention_backends=supported_attention_backends,
                    quant_config=quant_config,
                    prefix=f"{prefix}.layers.{index}",
                )
                for index in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = HiDreamO1RotaryEmbedding(
            head_dim=config.head_dim,
            rope_theta=config.rope_theta,
            mrope_section=config.mrope_section,
        )

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        num_causal_tokens: int = 0,
    ) -> torch.Tensor:
        cos, sin = self.rotary_emb(position_ids, inputs_embeds.dtype)
        hidden_states = inputs_embeds
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(
                hidden_states, residual, cos, sin, attention_mask, num_causal_tokens
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class TimestepEmbedder(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        frequency_embedding_size: int = 256,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        # Sequential purely to reproduce the checkpoint's mlp.0 / mlp.2 names;
        # the parallel linears return (output, bias) so it cannot be called.
        self.mlp = nn.Sequential(
            ColumnParallelLinear(
                input_size=frequency_embedding_size,
                output_size=hidden_size,
                bias=True,
                gather_output=False,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp.0",
            ),
            nn.SiLU(),
            RowParallelLinear(
                input_size=hidden_size,
                output_size=hidden_size,
                bias=True,
                input_is_parallel=True,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp.2",
            ),
        )

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        # The flow timestep arrives in [0, 1] and the frequency grid is trained
        # on the 0-1000 scale.
        embedding = timestep_embedding(timestep * 1000.0, self.frequency_embedding_size)
        hidden, _ = self.mlp[0](embedding.to(self.mlp[0].weight.dtype))
        hidden = self.mlp[1](hidden)
        hidden, _ = self.mlp[2](hidden)
        return hidden


class BottleneckPatchEmbed(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        patch_size: int,
        in_channels: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        bottleneck_dim = hidden_size // 4
        self.proj1 = ColumnParallelLinear(
            input_size=patch_size * patch_size * in_channels,
            output_size=bottleneck_dim,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix=f"{prefix}.proj1",
        )
        self.proj2 = RowParallelLinear(
            input_size=bottleneck_dim,
            output_size=hidden_size,
            bias=True,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=f"{prefix}.proj2",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # No activation between the projections; the bottleneck is linear.
        x, _ = self.proj1(x)
        x, _ = self.proj2(x)
        return x


class FinalLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        patch_size: int,
        out_channels: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.linear = ColumnParallelLinear(
            input_size=hidden_size,
            output_size=patch_size * patch_size * out_channels,
            bias=True,
            gather_output=True,
            quant_config=quant_config,
            prefix=f"{prefix}.linear",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.linear(x)
        return x


class HiDreamO1ImageModel(nn.Module):
    def __init__(
        self,
        config: HiDreamO1ImageArchConfig,
        supported_attention_backends: set[AttentionBackendEnum],
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.tms_token_id = config.tms_token_id
        self.language_model = HiDreamO1TextModel(
            config=config,
            supported_attention_backends=supported_attention_backends,
            quant_config=quant_config,
            prefix=f"{prefix}.language_model",
        )
        self.t_embedder1 = TimestepEmbedder(
            hidden_size=config.hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.t_embedder1",
        )
        self.x_embedder = BottleneckPatchEmbed(
            hidden_size=config.hidden_size,
            patch_size=config.patch_size,
            in_channels=config.in_channels,
            quant_config=quant_config,
            prefix=f"{prefix}.x_embedder",
        )
        self.final_layer2 = FinalLayer(
            hidden_size=config.hidden_size,
            patch_size=config.patch_size,
            out_channels=config.in_channels,
            quant_config=quant_config,
            prefix=f"{prefix}.final_layer2",
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        patchified_latents: torch.Tensor,
        timestep: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        inputs_embeds = self.language_model.embed_tokens(input_ids)
        # <|tms_token|> slots carry the flow timestep instead of a token embedding.
        timestep_embeds = self.t_embedder1(timestep).to(inputs_embeds.dtype)
        timestep_slots = (input_ids == self.tms_token_id).unsqueeze(-1)
        inputs_embeds = torch.where(
            timestep_slots,
            timestep_embeds.unsqueeze(1).expand_as(inputs_embeds),
            inputs_embeds,
        )
        image_embeds = self.x_embedder(patchified_latents).to(inputs_embeds.dtype)
        inputs_embeds = torch.cat([inputs_embeds, image_embeds], dim=1)

        hidden_states = self.language_model(
            inputs_embeds, position_ids, attention_mask, input_ids.size(1) - 1
        )
        return self.final_layer2(hidden_states)


class HiDreamO1ImageTransformer(BaseDiT):
    _fsdp_shard_conditions = [lambda n, m: isinstance(m, HiDreamO1DecoderLayer)]
    _compile_conditions = [lambda n, m: isinstance(m, HiDreamO1DecoderLayer)]
    param_names_mapping = HiDreamO1ImageDitConfig().arch_config.param_names_mapping
    reverse_param_names_mapping: dict = {}
    # A dense additive mask is the reference path. The compact mixed mask
    # uses causal and unmasked SDPA calls.
    _supported_attention_backends = {AttentionBackendEnum.TORCH_SDPA}

    def __init__(
        self,
        config: HiDreamO1ImageDitConfig,
        hf_config: dict[str, Any] | None = None,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__(config=config, hf_config=hf_config or {})
        arch: HiDreamO1ImageArchConfig = self.config
        self.hidden_size = arch.hidden_size
        self.num_attention_heads = arch.num_attention_heads
        self.num_channels_latents = arch.num_channels_latents
        self.patch_size = arch.patch_size
        self.in_channels = arch.in_channels
        self.model = HiDreamO1ImageModel(
            config=arch,
            supported_attention_backends=self._supported_attention_backends,
            quant_config=quant_config,
            prefix="model",
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | list[torch.Tensor] | None = None,
        timestep: torch.Tensor | None = None,
        *,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        **kwargs,
    ) -> torch.Tensor:
        # Text conditioning arrives as input_ids because the backbone embeds the
        # prompt itself, so encoder_hidden_states is unused.
        seq_len = position_ids.shape[-1]
        # Dim 0 may be 1: every request in a batch shares one prompt, so SDPA
        # broadcasts a single [1, 1, S, S] mask across the batch.
        if attention_mask is not None and tuple(attention_mask.shape) not in (
            (1, 1, seq_len, seq_len),
            (hidden_states.shape[0], 1, seq_len, seq_len),
        ):
            raise ValueError(
                f"attention_mask must be [1 or {hidden_states.shape[0]}, 1, "
                f"{seq_len}, {seq_len}]; got {tuple(attention_mask.shape)}"
            )
        x_pred = self.model(
            input_ids=input_ids,
            patchified_latents=hidden_states,
            timestep=timestep,
            position_ids=position_ids,
            attention_mask=attention_mask,
        )
        # The patch tokens are appended after the prompt, so the image span is
        # exactly the trailing rows; text positions carry no velocity. fp32 so
        # the CFG mix and the velocity conversion in the denoising stage run at
        # the reference implementation's precision.
        return x_pred[:, -hidden_states.shape[1] :].float()


EntryClass = HiDreamO1ImageTransformer
