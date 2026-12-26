# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.embeddings import PixArtAlphaTextProjection, TimestepEmbedding

from sglang.kernels.ops.diffusion import (
    BitExactFusionGate,
    can_use_fused_layernorm_modulate,
    fused_bias_glu,
    fused_bias_silu,
    fused_depthwise_conv3x3_bias_glu,
    fused_layernorm_modulate_raw,
    is_plain_layer_norm,
    residual_gate_add,
)
from sglang.multimodal_gen.configs.models.dits.sana import SanaConfig
from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
from sglang.multimodal_gen.runtime.layers.linear import MergedColumnParallelLinear
from sglang.multimodal_gen.runtime.layers.visual_embedding import Timesteps
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.base import CachableDiT
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

_SANA_LN_MOD = BitExactFusionGate("Sana fused LN+modulate", per_signature=True)
# Direct module-level state keeps BCG warmup launch overhead equal to the
# pre-refactor path; the gate still owns first-sight verification transitions.
_SANA_LN_MOD_SIGS = _SANA_LN_MOD.verified_sigs
assert _SANA_LN_MOD_SIGS is not None
_SANA_LN_MOD_DISABLED = False
_SANA_CONV_SILU = BitExactFusionGate("Sana fused conv bias-SiLU")
_SANA_CONV_GLU = BitExactFusionGate("Sana fused conv bias-GLU")
_SANA_GLUMB_INVERTED = BitExactFusionGate(
    "Sana GLUMBConv inverted 1x1 GEMM", per_signature=True
)
_SANA_GLUMB_DEPTHWISE = BitExactFusionGate(
    "Sana GLUMBConv fused depthwise GLU", per_signature=True
)


def _eager_ln_modulate(
    norm: nn.LayerNorm,
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> torch.Tensor:
    return norm(x) * (1 + scale) + shift


def sana_ln_modulate(
    norm: nn.LayerNorm,
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    allow_eager: bool = False,
) -> torch.Tensor:
    """Single-kernel ``LN(x) * (1 + scale) + shift``, bit-exact vs eager.

    ``scale`` / ``shift`` are Sana's ``(batch, 1, dim)`` adaLN rows.  Each
    new input signature is verified with ``torch.equal`` against the eager
    chain (bit-exactness depends on which LayerNorm kernel aten dispatches
    to); any mismatch disables the fast path permanently.

    The fusion defaults to CUDA-graph contexts (stream capture, or the
    non-default stream the breakable-CUDA-graph runner warms up and captures
    on, #33989), where replay pays no Python launch cost.  Sana's eager mode
    is CPU-launch bound and one Triton launch costs more Python than the
    whole aten chain it replaces (+14% forward wall), so default-stream
    serving keeps the eager chain. SANA-Video opts into eager inference for
    its larger activations.

    ``x`` reaches every site transposed (patch-embed / GLUMBConv permute
    layout); aten's LayerNorm contiguizes internally, and the fast path
    issues the same copy explicitly.
    """
    global _SANA_LN_MOD_DISABLED

    if _SANA_LN_MOD_DISABLED or not _use_sana_bcg_fast_path(x, allow_eager=allow_eager):
        return _eager_ln_modulate(norm, x, scale, shift)

    capturing = torch.cuda.is_current_stream_capturing()
    sig = (
        x.shape,
        x.stride(),
        x.dtype,
        scale.shape,
        scale.stride(),
        shift.stride(),
        norm.eps,
    )
    if sig in _SANA_LN_MOD_SIGS:
        return fused_layernorm_modulate_raw(
            x.contiguous(), scale[:, 0], shift[:, 0], norm.eps
        )
    if capturing:
        # unverified signature during capture: cannot sync-verify here
        return _eager_ln_modulate(norm, x, scale, shift)

    if (
        x.dtype is torch.bfloat16
        and x.dim() == 3
        and scale.dim() == 3
        and scale.shape[1] == 1
        and shift.shape == scale.shape
        and is_plain_layer_norm(norm, x.shape[-1])
    ):
        x_c = x.contiguous()
        if not can_use_fused_layernorm_modulate(x_c.dtype, x_c.shape[-1]):
            return _eager_ln_modulate(norm, x, scale, shift)
        try:
            out = fused_layernorm_modulate_raw(x_c, scale[:, 0], shift[:, 0], norm.eps)
        except Exception as exc:
            _SANA_LN_MOD.on_exception(exc, logger=logger)
            _SANA_LN_MOD_DISABLED = True
        else:
            result = _SANA_LN_MOD.accept_or_fallback(
                out,
                _eager_ln_modulate(norm, x, scale, shift),
                sig=sig,
                logger=logger,
            )
            _SANA_LN_MOD_DISABLED = _SANA_LN_MOD.disabled
            return result

    return _eager_ln_modulate(norm, x, scale, shift)


def _mps_safe_linear(linear: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    if x.device.type != "mps":
        return linear(x)

    return F.linear(
        x.to(torch.float32),
        linear.weight.to(torch.float32),
        None if linear.bias is None else linear.bias.to(torch.float32),
    ).to(x.dtype)


def _mps_safe_conv2d(conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    if x.device.type != "mps":
        return conv(x)

    return F.conv2d(
        x.to(torch.float32),
        conv.weight.to(torch.float32),
        None if conv.bias is None else conv.bias.to(torch.float32),
        conv.stride,
        conv.padding,
        conv.dilation,
        conv.groups,
    ).to(x.dtype)


def _use_sana_bcg_fast_path(x: torch.Tensor, *, allow_eager: bool = False) -> bool:
    if torch.compiler.is_compiling() or not x.is_cuda:
        return False
    return (
        (allow_eager and not torch.is_grad_enabled())
        or torch.cuda.is_current_stream_capturing()
        or (torch.cuda.current_stream() != torch.cuda.default_stream())
    )


def _conv2d_without_bias(conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    return F.conv2d(
        x,
        conv.weight,
        None,
        conv.stride,
        conv.padding,
        conv.dilation,
        conv.groups,
    )


def sana_conv_bias_silu(
    conv: nn.Conv2d, x: torch.Tensor, *, allow_eager: bool = False
) -> torch.Tensor:
    if conv.bias is None or not _use_sana_bcg_fast_path(x, allow_eager=allow_eager):
        return F.silu(_mps_safe_conv2d(conv, x))

    raw = _conv2d_without_bias(conv, x)
    if raw.dtype is not torch.bfloat16:
        return F.silu(raw + conv.bias[None, :, None, None])
    verified = _SANA_CONV_SILU.verified
    if not verified and not _SANA_CONV_SILU.can_attempt_once():
        return F.silu(raw + conv.bias[None, :, None, None])
    try:
        out = fused_bias_silu(raw, conv.bias)
    except Exception as exc:
        _SANA_CONV_SILU.on_exception(exc, logger=logger)
        return F.silu(raw + conv.bias[None, :, None, None])
    if verified:
        return out
    return _SANA_CONV_SILU.accept_or_fallback(
        out,
        F.silu(raw + conv.bias[None, :, None, None]),
        logger=logger,
    )


def sana_conv_bias_glu(
    conv: nn.Conv2d, x: torch.Tensor, *, allow_eager: bool = False
) -> torch.Tensor:
    if conv.bias is None or not _use_sana_bcg_fast_path(x, allow_eager=allow_eager):
        hidden_states = _mps_safe_conv2d(conv, x)
        hidden_states, gate = torch.chunk(hidden_states, 2, dim=1)
        return hidden_states * F.silu(gate)

    raw = _conv2d_without_bias(conv, x)
    if raw.dtype is not torch.bfloat16:
        hidden_states, gate = (raw + conv.bias[None, :, None, None]).chunk(2, dim=1)
        return hidden_states * F.silu(gate)
    verified = _SANA_CONV_GLU.verified
    if not verified and not _SANA_CONV_GLU.can_attempt_once():
        hidden_states, gate = torch.chunk(
            raw + conv.bias[None, :, None, None], 2, dim=1
        )
        return hidden_states * F.silu(gate)
    try:
        out = fused_bias_glu(raw, conv.bias)
    except Exception as exc:
        _SANA_CONV_GLU.on_exception(exc, logger=logger)
        hidden_states, gate = torch.chunk(
            raw + conv.bias[None, :, None, None], 2, dim=1
        )
        return hidden_states * F.silu(gate)
    if verified:
        return out
    biased = raw + conv.bias[None, :, None, None]
    hidden_states, gate = torch.chunk(biased, 2, dim=1)
    return _SANA_CONV_GLU.accept_or_fallback(
        out,
        hidden_states * F.silu(gate),
        logger=logger,
    )


def _sana_bitwise_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    if actual.shape != expected.shape or actual.dtype is not expected.dtype:
        return False
    return torch.equal(
        actual.contiguous().view(torch.int16),
        expected.contiguous().view(torch.int16),
    )


def sana_glumb_inverted_silu(conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """Channels-last 1x1 conv + bias + SiLU as a GEMM + fused bias-SiLU.

    A 1x1 conv on a ``channels_last`` tensor is a plain GEMM over the
    ``(batch * height * width, channels)`` row view.  For spatial sizes
    divisible by 8 on SM120 cuDNN picks the same ``64x64x64`` implicit-GEMM
    tile as cuBLAS's cutlass kernel, so ``mm + bias`` reproduces the conv
    bits; the first call for each signature verifies that with
    ``torch.equal`` and falls back (disabling the gate) if the dispatch
    differs.
    """

    def reference():
        return sana_conv_bias_silu(conv, x)

    if (
        torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or not x.is_cuda
        or torch.version.hip is not None
        or x.dtype is not torch.bfloat16
        or x.ndim != 4
        or x.numel() == 0
        or x.shape[2] % 8
        or x.shape[3] % 8
        or not x.is_contiguous(memory_format=torch.channels_last)
        or type(conv) is not nn.Conv2d
        or conv.kernel_size != (1, 1)
        or conv.stride != (1, 1)
        or conv.padding != (0, 0)
        or conv.dilation != (1, 1)
        or conv.groups != 1
        or conv.in_channels != x.shape[1]
        or conv.padding_mode != "zeros"
        or conv.bias is None
        or conv.weight.dtype is not x.dtype
        or conv.bias.dtype is not x.dtype
        or not conv.weight.is_contiguous()
        or not conv.bias.is_contiguous()
        or torch.cuda.get_device_capability(x.device) != (12, 0)
        or not torch.backends.cudnn.enabled
    ):
        return reference()
    sig = (
        x.shape,
        x.stride(),
        x.device,
        conv.weight.shape,
        conv.weight.stride(),
        torch.backends.cudnn.benchmark,
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.allow_tf32,
        torch.are_deterministic_algorithms_enabled(),
    )

    def fused():
        batch, channels, height, width = x.shape
        out_channels = conv.out_channels
        rows = x.permute(0, 2, 3, 1).reshape(-1, channels)
        raw = rows @ conv.weight.view(out_channels, channels).t()
        raw = raw.reshape(batch, height, width, out_channels).permute(0, 3, 1, 2)
        return fused_bias_silu(raw, conv.bias)

    return _SANA_GLUMB_INVERTED.run(
        fused,
        reference,
        sig=sig,
        equal=_sana_bitwise_equal,
        logger=logger,
    )


def sana_glumb_depthwise_glu(conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """Depthwise 3x3 conv + bias + GLU in one rounded kernel (SM120)."""

    def reference():
        return sana_conv_bias_glu(conv, x)

    if (
        torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or not x.is_cuda
        or torch.version.hip is not None
        or x.dtype is not torch.bfloat16
        or x.ndim != 4
        or x.numel() == 0
        or x.shape[1] % 2
        or not x.is_contiguous(memory_format=torch.channels_last)
        or type(conv) is not nn.Conv2d
        or conv.kernel_size != (3, 3)
        or conv.stride != (1, 1)
        or conv.padding != (1, 1)
        or conv.dilation != (1, 1)
        or conv.groups != x.shape[1]
        or conv.weight.shape != (x.shape[1], 1, 3, 3)
        or conv.padding_mode != "zeros"
        or conv.bias is None
        or conv.weight.dtype is not x.dtype
        or conv.bias.dtype is not x.dtype
        or not conv.weight.is_contiguous()
        or not conv.bias.is_contiguous()
        or torch.cuda.get_device_capability(x.device) != (12, 0)
        or not torch.backends.cudnn.enabled
    ):
        return reference()
    sig = (
        x.shape,
        x.stride(),
        x.device,
        conv.weight.shape,
        conv.weight.stride(),
        torch.backends.cudnn.benchmark,
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.allow_tf32,
        torch.are_deterministic_algorithms_enabled(),
    )
    return _SANA_GLUMB_DEPTHWISE.run(
        lambda: fused_depthwise_conv3x3_bias_glu(x, conv.weight, conv.bias),
        reference,
        sig=sig,
        equal=_sana_bitwise_equal,
        logger=logger,
    )


def sana_residual_gate_add(
    residual: torch.Tensor, update: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor:
    if torch.compiler.is_compiling():
        return residual + gate * update
    return residual_gate_add(residual, update, gate)


def _mps_match_dtype(tensor: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if ref.device.type == "mps" and tensor.dtype != ref.dtype:
        return tensor.to(dtype=ref.dtype)
    return tensor


class SanaCombinedTimestepSizeEmbeddings(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.time_proj = Timesteps(
            num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0
        )
        self.timestep_embedder = TimestepEmbedding(
            in_channels=256, time_embed_dim=embedding_dim
        )

    def forward(self, timestep, hidden_dtype=None):
        timesteps_proj = self.time_proj(timestep)
        if hidden_dtype is not None:
            timesteps_proj = timesteps_proj.to(dtype=hidden_dtype)
        if timesteps_proj.device.type == "mps":
            embedder = self.timestep_embedder
            timesteps_emb = _mps_safe_linear(embedder.linear_1, timesteps_proj)
            if embedder.act is not None:
                timesteps_emb = embedder.act(timesteps_emb)
            timesteps_emb = _mps_safe_linear(embedder.linear_2, timesteps_emb)
            if embedder.post_act is not None:
                timesteps_emb = embedder.post_act(timesteps_emb)
        else:
            timesteps_emb = self.timestep_embedder(timesteps_proj)
        return timesteps_emb


class SanaAdaLayerNormSingle(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.emb = SanaCombinedTimestepSizeEmbeddings(embedding_dim)
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, 6 * embedding_dim, bias=True)

    def forward(self, timestep, hidden_dtype=None):
        embedded_timestep = self.emb(timestep, hidden_dtype=hidden_dtype)
        out = _mps_safe_linear(self.linear, self.silu(embedded_timestep))
        return out, embedded_timestep


class SanaModulatedNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)

    def forward(self, x, temb, scale_shift_table):
        scale_shift_table = _mps_match_dtype(scale_shift_table, temb)
        shift, scale = (scale_shift_table[None] + temb[:, None]).chunk(2, dim=1)
        return sana_ln_modulate(self.norm, x, scale, shift)


class GLUMBConv(nn.Module):
    """Gated Linear Unit with Multi-Branch Convolution."""

    def __init__(self, in_channels, out_channels, expand_ratio=2.5):
        super().__init__()
        hidden_channels = int(expand_ratio * in_channels)
        self.nonlinearity = nn.SiLU()
        self.conv_inverted = nn.Conv2d(in_channels, hidden_channels * 2, 1, 1, 0)
        self.conv_depth = nn.Conv2d(
            hidden_channels * 2,
            hidden_channels * 2,
            3,
            1,
            1,
            groups=hidden_channels * 2,
        )
        self.conv_point = nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False)

    def forward(self, hidden_states):
        hidden_states = sana_glumb_inverted_silu(self.conv_inverted, hidden_states)
        hidden_states = sana_glumb_depthwise_glu(self.conv_depth, hidden_states)
        hidden_states = _mps_safe_conv2d(self.conv_point, hidden_states)
        return hidden_states


class SanaLinearAttention(nn.Module):
    """Linear attention with O(N*D^2) complexity instead of O(N^2*D)."""

    def __init__(self, query_dim, num_heads, head_dim, bias=False):
        super().__init__()
        inner_dim = num_heads * head_dim
        self.num_heads = num_heads
        self.head_dim = head_dim

        self.inner_dim = inner_dim
        # Self-attention q/k/v share the same input -> one packed GEMM.
        self.to_qkv = MergedColumnParallelLinear(
            query_dim, [inner_dim, inner_dim, inner_dim], bias=bias, gather_output=True
        )
        self.to_out = nn.ModuleList(
            [nn.Linear(inner_dim, query_dim, bias=True), nn.Identity()]
        )

    def forward(self, hidden_states):
        B, S, _ = hidden_states.shape

        qkv, _ = self.to_qkv(hidden_states)
        query, key, value = qkv.split(
            [self.inner_dim, self.inner_dim, self.inner_dim], dim=-1
        )

        query = query.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        key = key.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        value = value.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        query = F.relu(query)
        key = F.relu(key)

        kv = torch.matmul(key.transpose(-2, -1), value)  # (B, H, D, D)
        qkv = torch.matmul(query, kv)  # (B, H, S, D)

        key_sum = key.sum(dim=-2, keepdim=True)  # (B, H, 1, D)
        normalizer = torch.matmul(query, key_sum.transpose(-2, -1)).clamp(min=1e-6)
        hidden_states = qkv / normalizer

        hidden_states = hidden_states.transpose(1, 2).reshape(B, S, -1)
        hidden_states = _mps_safe_linear(self.to_out[0], hidden_states)
        return hidden_states


class SanaCrossAttention(nn.Module):
    def __init__(self, query_dim, cross_attention_dim, num_heads, head_dim, bias=False):
        super().__init__()
        inner_dim = num_heads * head_dim
        self.num_heads = num_heads
        self.head_dim = head_dim

        self.inner_dim = inner_dim
        self.to_q = nn.Linear(query_dim, inner_dim, bias=bias)
        # k/v share the (step-invariant) encoder input -> one packed GEMM.
        self.to_kv = MergedColumnParallelLinear(
            cross_attention_dim, [inner_dim, inner_dim], bias=bias, gather_output=True
        )
        self.to_out = nn.ModuleList(
            [nn.Linear(inner_dim, query_dim, bias=True), nn.Identity()]
        )

    def forward(
        self, hidden_states, encoder_hidden_states, encoder_attention_mask=None
    ):
        B, S, _ = hidden_states.shape
        T = encoder_hidden_states.shape[1]

        query = _mps_safe_linear(self.to_q, hidden_states)
        kv, _ = self.to_kv(encoder_hidden_states)
        key, value = kv.split([self.inner_dim, self.inner_dim], dim=-1)

        query = query.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        key = key.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        value = value.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        attn_mask = None
        if encoder_attention_mask is not None:
            attn_mask = encoder_attention_mask.bool()
            attn_mask = attn_mask[:, None, None, :].expand(B, self.num_heads, S, T)

        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask
        )
        hidden_states = hidden_states.transpose(1, 2).reshape(B, S, -1)
        hidden_states = _mps_safe_linear(self.to_out[0], hidden_states)
        return hidden_states


class SanaTransformerBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_attention_heads,
        attention_head_dim,
        num_cross_attention_heads,
        cross_attention_head_dim,
        cross_attention_dim,
        mlp_ratio,
        norm_eps,
        attention_bias=False,
    ):
        super().__init__()

        self.scale_shift_table = nn.Parameter(torch.randn(6, dim) / dim**0.5)

        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=norm_eps)
        self.attn1 = SanaLinearAttention(
            query_dim=dim,
            num_heads=num_attention_heads,
            head_dim=attention_head_dim,
            bias=attention_bias,
        )

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=norm_eps)
        self.attn2 = SanaCrossAttention(
            query_dim=dim,
            cross_attention_dim=cross_attention_dim,
            num_heads=num_cross_attention_heads,
            head_dim=cross_attention_head_dim,
            bias=True,
        )

        self.ff = GLUMBConv(in_channels=dim, out_channels=dim, expand_ratio=mlp_ratio)

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        timestep,
        height,
        width,
        encoder_attention_mask=None,
    ):
        batch_size = hidden_states.shape[0]

        scale_shift_table = _mps_match_dtype(self.scale_shift_table, timestep)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            scale_shift_table[None] + timestep.reshape(batch_size, 6, -1)
        ).chunk(6, dim=1)

        norm_hidden = sana_ln_modulate(self.norm1, hidden_states, scale_msa, shift_msa)
        attn_output = self.attn1(norm_hidden)
        hidden_states = sana_residual_gate_add(hidden_states, attn_output, gate_msa)

        attn_output = self.attn2(
            hidden_states, encoder_hidden_states, encoder_attention_mask
        )
        hidden_states = hidden_states + attn_output

        norm_hidden = sana_ln_modulate(self.norm2, hidden_states, scale_mlp, shift_mlp)
        norm_hidden = norm_hidden.unflatten(1, (height, width)).permute(0, 3, 1, 2)
        ff_output = self.ff(norm_hidden)
        ff_output = ff_output.flatten(2, 3).permute(0, 2, 1)
        hidden_states = sana_residual_gate_add(hidden_states, ff_output, gate_mlp)

        return hidden_states


class SanaTransformer2DModel(CachableDiT, LayerwiseOffloadableModuleMixin):
    _fsdp_shard_conditions = [
        lambda n, m: isinstance(m, SanaTransformerBlock),
    ]
    _compile_conditions = [
        lambda n, m: isinstance(m, SanaTransformerBlock),
    ]
    param_names_mapping = SanaConfig().arch_config.param_names_mapping
    reverse_param_names_mapping = {}

    def __init__(self, config: SanaConfig, hf_config=None, **kwargs):
        super().__init__(config, hf_config=hf_config or {}, **kwargs)

        arch = self.config
        self.out_channels = arch.out_channels
        self.patch_size = arch.patch_size
        self.inner_dim = arch.num_attention_heads * arch.attention_head_dim

        self.hidden_size = self.inner_dim
        self.num_attention_heads = arch.num_attention_heads
        self.num_channels_latents = arch.num_channels_latents

        self.patch_embed = nn.ModuleDict(
            {
                "proj": nn.Conv2d(
                    arch.in_channels,
                    self.inner_dim,
                    kernel_size=arch.patch_size,
                    stride=arch.patch_size,
                    bias=True,
                ),
            }
        )
        self.time_embed = SanaAdaLayerNormSingle(self.inner_dim)
        self.caption_projection = PixArtAlphaTextProjection(
            in_features=arch.caption_channels,
            hidden_size=self.inner_dim,
        )

        self.caption_norm = RMSNorm(self.inner_dim)

        self.transformer_blocks = nn.ModuleList(
            [
                SanaTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=arch.num_attention_heads,
                    attention_head_dim=arch.attention_head_dim,
                    num_cross_attention_heads=arch.num_cross_attention_heads,
                    cross_attention_head_dim=arch.cross_attention_head_dim,
                    cross_attention_dim=arch.cross_attention_dim,
                    mlp_ratio=arch.mlp_ratio,
                    norm_eps=arch.norm_eps,
                    attention_bias=False,
                )
                for _ in range(arch.num_layers)
            ]
        )
        self.scale_shift_table = nn.Parameter(
            torch.randn(2, self.inner_dim) / self.inner_dim**0.5
        )

        self.norm_out = SanaModulatedNorm(self.inner_dim, eps=arch.norm_eps)

        self.proj_out = nn.Linear(
            self.inner_dim,
            arch.patch_size * arch.patch_size * self.out_channels,
            bias=True,
        )

        self.layer_names = ["transformer_blocks"]

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        timestep: torch.LongTensor = None,
        guidance: torch.Tensor = None,
        encoder_attention_mask: torch.Tensor = None,
        **kwargs,
    ) -> torch.Tensor:

        # Input validation - fail fast
        if encoder_hidden_states is None:
            raise ValueError("SANA forward pass requires encoder_hidden_states")

        batch_size, channels, height, width = hidden_states.shape
        p = self.patch_size
        post_patch_height = height // p
        post_patch_width = width // p

        hidden_states = _mps_safe_conv2d(self.patch_embed["proj"], hidden_states)
        # One layout conversion here prevents every downstream LayerNorm from
        # copying the transposed patch view independently.
        hidden_states = hidden_states.flatten(2).transpose(1, 2).contiguous()

        timestep_emb, embedded_timestep = self.time_embed(
            timestep, hidden_dtype=hidden_states.dtype
        )

        if isinstance(encoder_attention_mask, (list, tuple)):
            encoder_attention_mask = encoder_attention_mask[0]

        if encoder_hidden_states.device.type == "mps":
            encoder_hidden_states = _mps_safe_linear(
                self.caption_projection.linear_1, encoder_hidden_states
            )
            encoder_hidden_states = self.caption_projection.act_1(encoder_hidden_states)
            encoder_hidden_states = _mps_safe_linear(
                self.caption_projection.linear_2, encoder_hidden_states
            )
        else:
            encoder_hidden_states = self.caption_projection(encoder_hidden_states)
        if encoder_hidden_states.shape[0] != batch_size:
            encoder_hidden_states = encoder_hidden_states.expand(
                batch_size, -1, -1
            ).contiguous()
        encoder_hidden_states = encoder_hidden_states.view(
            batch_size, -1, hidden_states.shape[-1]
        )
        encoder_hidden_states = self.caption_norm(encoder_hidden_states)

        if (
            encoder_attention_mask is not None
            and encoder_attention_mask.shape[0] != batch_size
        ):
            encoder_attention_mask = encoder_attention_mask.expand(
                batch_size, -1
            ).contiguous()
        if encoder_attention_mask is not None:
            # every block's cross-attention reads the mask as bool: cast it once
            encoder_attention_mask = encoder_attention_mask.bool()

        for block in self.transformer_blocks:
            hidden_states = block(
                hidden_states,
                encoder_hidden_states,
                timestep_emb,
                post_patch_height,
                post_patch_width,
                encoder_attention_mask=encoder_attention_mask,
            )
        hidden_states = self.norm_out(
            hidden_states, embedded_timestep, self.scale_shift_table
        )
        hidden_states = _mps_safe_linear(self.proj_out, hidden_states)
        hidden_states = hidden_states.reshape(
            batch_size, post_patch_height, post_patch_width, p, p, self.out_channels
        )
        hidden_states = hidden_states.permute(0, 5, 1, 3, 2, 4)
        hidden_states = hidden_states.reshape(
            batch_size, self.out_channels, height, width
        )

        return hidden_states


EntryClass = SanaTransformer2DModel
