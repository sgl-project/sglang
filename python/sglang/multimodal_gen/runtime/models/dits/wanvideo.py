# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0

import math
from functools import lru_cache
from typing import Any

import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion import (
    FUSED_LINEAR_GELU,
    NVFP4_BIAS_GELU,
    BitExactFusionGate,
    can_use_linear_gelu,
    flashinfer_rmsnorm_diagnostic_hint,
    fused_linear_gelu_tanh,
    fused_temb_table_slices,
    tensors_equal,
)
from sglang.multimodal_gen.configs.models.dits import WanVideoConfig
from sglang.multimodal_gen.configs.models.fsdp import is_block
from sglang.multimodal_gen.runtime.distributed import (
    divide,
    get_sp_group,
    get_sp_world_size,
    get_tp_world_size,
    sequence_model_parallel_all_gather,
)
from sglang.multimodal_gen.runtime.distributed.parallelism.pipeline import (
    run_stage_blocks,
)
from sglang.multimodal_gen.runtime.layers.attention import (
    MinimalA2AAttnOp,
    UlyssesAttention_VSA,
    USPAttention,
)
from sglang.multimodal_gen.runtime.layers.elementwise import MulAdd
from sglang.multimodal_gen.runtime.layers.layernorm import (
    FP32LayerNorm,
    LayerNormScaleShift,
    RMSNorm,
    ScaleResidualLayerNormScaleShift,
    tensor_parallel_rms_norm,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
    apply_unquantized_linear,
    pack_rows_into_one_buffer,
    rows_of_one_buffer,
)
from sglang.multimodal_gen.runtime.layers.lora.linear import (
    ColumnParallelLinearWithLoRA,
)
from sglang.multimodal_gen.runtime.layers.mlp import MLP
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt.config import (
    ModelOptFp4LinearMethod,
)
from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
    NDRotaryEmbedding,
    RotaryEmbedding,
    apply_flashinfer_rope_qk_inplace,
)
from sglang.multimodal_gen.runtime.layers.visual_embedding import (
    ModulateProjection,
    PatchEmbed,
    TimestepEmbedder,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    DENOISING_LOOP_STATE,
    get_forward_context,
    request_allows_lossless,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.base import CachableDiT
from sglang.multimodal_gen.runtime.models.dits.wan_sm120_quack import (
    run_wan_linear,
    try_sm120_quack_linear_gelu_tanh,
    try_sm120_quack_linear_weights,
)
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.platforms.aiter import USE_AITER
from sglang.multimodal_gen.runtime.server_args import get_global_server_args
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.utils import is_device_stream_capturing

logger = init_logger(__name__)
_is_cuda = current_platform.is_cuda()

if _is_cuda:
    from sglang.kernels.ops.diffusion import (
        can_use_fused_rmsnorm_interleaved_rope,
        fused_rmsnorm_interleaved_rope_,
        fused_rmsnorm_interleaved_rope_into_blocks,
        fused_rmsnorm_interleaved_rope_into_head_blocks,
        rmsnorm_interleaved_rope_block_cols,
    )

_ZERO_SCALARS: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _get_zero_scalar(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return a cached 1-element zero tensor without allocating per block call."""
    key = (device, dtype)
    zero = _ZERO_SCALARS.get(key)
    if zero is not None:
        return zero
    tensor = torch.zeros((1,), device=device, dtype=dtype)
    if not is_device_stream_capturing(device):
        _ZERO_SCALARS[key] = tensor
    return tensor


if USE_AITER:
    from aiter.ops.rope import rope_cached_2c_fwd_inplace


class _WanGELUMLP(MLP):
    """Wan FFN with request-scoped GELU fast paths."""

    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        prefix: str,
        quant_config: QuantizationConfig | None,
    ):
        super().__init__(
            dim,
            ffn_dim,
            act_type="gelu_pytorch_tanh",
            prefix=prefix,
            quant_config=quant_config,
            fuse_bias_gelu_tanh=False,
        )
        FUSED_LINEAR_GELU.mark(self, "fc_in")
        self.fuse_bias_gelu_tanh = isinstance(
            self.fc_in.quant_method, ModelOptFp4LinearMethod
        )
        if self.fuse_bias_gelu_tanh:
            NVFP4_BIAS_GELU.mark(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fast_in = None
        if FUSED_LINEAR_GELU.is_enabled(self):
            fast_in = try_sm120_quack_linear_gelu_tanh(self.fc_in, x)
            if fast_in is None and can_use_linear_gelu(self.fc_in, x):
                fast_in = fused_linear_gelu_tanh(x, self.fc_in.weight, self.fc_in.bias)
        if fast_in is not None:
            x = fast_in
        else:
            x, bias = self.fc_in(x)
            x = self._apply_activation(
                x,
                bias,
                use_fused_bias_gelu=NVFP4_BIAS_GELU.is_enabled(self),
            )
        return run_wan_linear(self.fc_out, x)


class WanImageEmbedding(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()

        self.norm1 = FP32LayerNorm(in_features)
        self.ff = MLP(in_features, in_features, out_features, act_type="gelu")
        self.norm2 = FP32LayerNorm(out_features)

    def forward(self, encoder_hidden_states_image: torch.Tensor) -> torch.Tensor:
        dtype = encoder_hidden_states_image.dtype
        hidden_states = self.norm1(encoder_hidden_states_image)
        hidden_states = self.ff(hidden_states)
        hidden_states = self.norm2(hidden_states).to(dtype)
        return hidden_states


class WanTimeTextImageEmbedding(nn.Module):
    def __init__(
        self,
        dim: int,
        time_freq_dim: int,
        text_embed_dim: int,
        image_embed_dim: int | None = None,
    ):
        super().__init__()

        self.time_embedder = TimestepEmbedder(
            dim, frequency_embedding_size=time_freq_dim, act_layer="silu"
        )
        self.time_modulation = ModulateProjection(dim, factor=6, act_layer="silu")
        self.text_embedder = MLP(
            text_embed_dim, dim, dim, bias=True, act_type="gelu_pytorch_tanh"
        )

        self.image_embedder = None
        if image_embed_dim is not None:
            self.image_embedder = WanImageEmbedding(image_embed_dim, dim)

    def forward(
        self,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None = None,
        timestep_seq_len: int | None = None,
    ):
        temb = self.time_embedder(timestep, timestep_seq_len)
        timestep_proj = self.time_modulation(temb)

        encoder_hidden_states = self.text_embedder(encoder_hidden_states)
        if encoder_hidden_states_image is not None:
            assert self.image_embedder is not None
            encoder_hidden_states_image = self.image_embedder(
                encoder_hidden_states_image
            )

        return temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image


class WanSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size=(-1, -1),
        qk_norm=True,
        eps=1e-6,
        parallel_attention=False,
        prefix: str = "",
        supported_attention_backends: set[AttentionBackendEnum] | None = None,
        is_cross_attention: bool = False,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps
        tp_size = get_tp_world_size()

        # layers
        self.to_q = ColumnParallelLinear(
            dim,
            dim,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("to_q", prefix),
        )
        self.to_k = ColumnParallelLinear(
            dim,
            dim,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("to_k", prefix),
        )
        self.to_v = ColumnParallelLinear(
            dim,
            dim,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("to_v", prefix),
        )
        self.to_out = RowParallelLinear(
            dim,
            dim,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=add_prefix("to_out", prefix),
        )
        self.norm_q = RMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = RMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.tp_rmsnorm = tp_size > 1 and qk_norm
        self.local_num_heads = divide(num_heads, tp_size)

        # Scaled dot product attention
        self.attn = USPAttention(
            num_heads=self.local_num_heads,
            global_num_heads=num_heads,
            head_size=self.head_dim,
            dropout_rate=0,
            softmax_scale=None,
            causal=False,
            supported_attention_backends=supported_attention_backends,
            skip_sequence_parallel=is_cross_attention,
            is_cross_attention=is_cross_attention,
            quant_config=quant_config,
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor, context_lens: int):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
        """
        pass


class WanT2VCrossAttention(WanSelfAttention):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, is_cross_attention=True)

    def forward(self, x, context, context_lens, context_kv=None):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
            context_kv: ``project_context_kv(context)``, when already projected
        """
        q = run_wan_linear(self.to_q, x)
        if self.tp_rmsnorm:
            q = tensor_parallel_rms_norm(q, self.norm_q)
        else:
            q = self.norm_q(q)
        q = q.unflatten(2, (self.local_num_heads, self.head_dim))

        k, v = self.project_context_kv(context) if context_kv is None else context_kv

        # compute attention
        x = self.attn(q, k, v)

        # output
        x = x.flatten(2)
        return run_wan_linear(self.to_out, x)

    def project_context_kv(
        self, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The normed K and the V of ``context``, as [B, L2, heads, head_dim]"""
        k, _ = self.to_k(context)
        if self.tp_rmsnorm:
            k = tensor_parallel_rms_norm(k, self.norm_k)
        else:
            k = self.norm_k(k)
        k = k.unflatten(2, (self.local_num_heads, self.head_dim))
        v, _ = self.to_v(context)
        v = v.unflatten(2, (self.local_num_heads, self.head_dim))
        return k, v


class WanI2VCrossAttention(WanSelfAttention):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size=(-1, -1),
        qk_norm=True,
        eps=1e-6,
        prefix: str = "",
        supported_attention_backends: set[AttentionBackendEnum] | None = None,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__(
            dim,
            num_heads,
            window_size,
            qk_norm,
            eps,
            supported_attention_backends=supported_attention_backends,
            is_cross_attention=True,
            quant_config=quant_config,
        )

        self.add_k_proj = ColumnParallelLinear(
            dim,
            dim,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("add_k_proj", prefix),
        )
        self.add_v_proj = ColumnParallelLinear(
            dim,
            dim,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("add_v_proj", prefix),
        )
        self.norm_added_k = RMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, context, context_lens):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
        """
        context_img = context[:, :257]
        context = context[:, 257:]

        q = run_wan_linear(self.to_q, x)
        if self.tp_rmsnorm:
            q = tensor_parallel_rms_norm(q, self.norm_q)
        else:
            q = self.norm_q(q)
        q = q.unflatten(2, (self.local_num_heads, self.head_dim))

        k, _ = self.to_k(context)
        if self.tp_rmsnorm:
            k = tensor_parallel_rms_norm(k, self.norm_k)
        else:
            k = self.norm_k(k)
        k = k.unflatten(2, (self.local_num_heads, self.head_dim))

        v, _ = self.to_v(context)
        v = v.unflatten(2, (self.local_num_heads, self.head_dim))

        k_img, _ = self.add_k_proj(context_img)
        if self.tp_rmsnorm:
            k_img = tensor_parallel_rms_norm(k_img, self.norm_added_k)
        else:
            k_img = self.norm_added_k(k_img)
        k_img = k_img.unflatten(2, (self.local_num_heads, self.head_dim))

        v_img, _ = self.add_v_proj(context_img)
        v_img = v_img.unflatten(2, (self.local_num_heads, self.head_dim))

        img_x = self.attn(q, k_img, v_img)
        x = self.attn(q, k, v)

        # output
        x = x.flatten(2)
        img_x = img_x.flatten(2)
        x = x + img_x
        return run_wan_linear(self.to_out, x)


_WAN_TEMB_SLICES = BitExactFusionGate("Wan fused temb-table slices")
_WAN_QK_NORM_ROPE = BitExactFusionGate("Wan fused q/k RMSNorm+RoPE")


def _eager_temb_table_slices(
    table: torch.Tensor, temb: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    parts = (table.unsqueeze(0) + temb.float()).chunk(6, dim=2)
    return tuple(part.squeeze(2) for part in parts)


def _framewise_temb(temb: torch.Tensor, num_frames: int) -> torch.Tensor:
    """Keep one projected row per frame only when every spatial row has the same bits."""
    frames = temb.unflatten(1, (num_frames, -1))
    bits = frames.view(torch.int16)
    if torch.equal(bits, bits[:, :, :1].expand_as(bits)):
        return frames[:, :, :1].float()
    return temb


def _wan_temb_table_slices(
    table: torch.Tensor, temb: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Per-token adaLN slices ``(table + temb.float()).chunk(6)`` in one pass.

    The fused kernel writes each ``(B, S, D)`` slice contiguously, so the
    downstream fused-norm wrappers' ``.contiguous()`` calls stop copying the
    full activation.  A float32 add of widened values involves no rounding,
    so the result is bit-identical to the eager chain; the first call still
    verifies ``torch.equal`` and falls back permanently on mismatch.
    """

    framewise = temb.ndim == 5
    if framewise:
        temb = temb.squeeze(2)

    def fused():
        buf = fused_temb_table_slices(table, temb)
        return tuple(buf[j] for j in range(6))

    if _is_cuda and temb.is_cuda:
        slices = _WAN_TEMB_SLICES.run(
            fused,
            lambda: _eager_temb_table_slices(table, temb),
            equal=tensors_equal,
            logger=logger,
        )
    else:
        slices = _eager_temb_table_slices(table, temb)
    # Keep the spatial broadcast dimension without copying any frame rows.
    return tuple(part.unsqueeze(2) for part in slices) if framewise else slices


# Online per-channel FP8 `sgl_kernel.fp8_scaled_mm` on SM100 (Blackwell)
# regresses on tall wide packed [M, 3*N] QKV matrices (measured on B200 at
# M=75600 / 37800, local N=5120 -> 15360: 27% slower than 3x [75600, 5120]),
# whereas sharing 1x activation quantization across the 3 projections is faster
# and bit-exact. Scope the cutoff strictly to SM100 and full-width local N>=5120
# so Hopper (H100/H200) and TP-sharded projections keep using the 1x fused GEMM.
_FP8_FUSED_QKV_MAX_TOKENS = 24576
_FP8_FUSED_QKV_MIN_LOCAL_N = 5120


@lru_cache(maxsize=None)
def _is_sm100_cuda_index(device_index: int) -> bool:
    return _is_cuda and torch.cuda.get_device_capability(device_index)[0] == 10


def _is_sm100_device(device: torch.device) -> bool:
    if device.type != "cuda" or not _is_cuda:
        return False
    idx = 0 if device.index is None else device.index
    return _is_sm100_cuda_index(idx)


class WanTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        qk_norm: str = "rms_norm_across_heads",
        cross_attn_norm: bool = False,
        eps: float = 1e-6,
        added_kv_proj_dim: int | None = None,
        supported_attention_backends: set[AttentionBackendEnum] | None = None,
        prefix: str = "",
        attention_type: str = "original",
        sla_topk: float = 0.1,
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()

        # 1. Self-attention
        # FlyDSL lowers FP32 modulation operands to BF16, so the denoising
        # stage enables these sites only for quality="high" requests.
        # SGLANG_USE_ROCM_FLYDSL=1 opts in; the quality gate still applies.
        self.norm1 = LayerNormScaleShift(
            dim,
            eps=eps,
            elementwise_affine=False,
            dtype=torch.float32,
            rocm_flydsl_high_only=True,
        )
        self.to_q = ColumnParallelLinear(
            dim,
            dim,
            bias=True,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("to_q", prefix),
        )
        self.to_k = ColumnParallelLinear(
            dim,
            dim,
            bias=True,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("to_k", prefix),
        )
        self.to_v = ColumnParallelLinear(
            dim,
            dim,
            bias=True,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("to_v", prefix),
        )

        self.to_out = RowParallelLinear(
            dim,
            dim,
            bias=True,
            reduce_results=True,
            quant_config=quant_config,
            prefix=add_prefix("to_out", prefix),
        )
        self.hidden_dim = dim
        self.num_attention_heads = num_heads
        self.dim_head = dim // num_heads
        self.use_offline_qk_rotation = False

        tp_size = get_tp_world_size()
        self.local_num_heads = divide(num_heads, tp_size)
        self_attn_backends = supported_attention_backends

        if attention_type in ("sla", "sagesla"):
            self.attn1 = MinimalA2AAttnOp(
                num_heads=self.local_num_heads,
                head_size=dim // num_heads,
                attention_type=attention_type,
                topk=sla_topk,
                supported_attention_backends={
                    AttentionBackendEnum.SLA_ATTN,
                    AttentionBackendEnum.SAGE_SLA_ATTN,
                },
                prefix=add_prefix("attn1", prefix),
            )
        else:
            quant_description = getattr(quant_config, "quant_description", {})
            self.use_offline_qk_rotation = (
                quant_description.get(f"{prefix}.attn1.q_rot") == "FLOAT"
                and quant_description.get(f"{prefix}.attn1.k_rot") == "FLOAT"
            )
            if self.use_offline_qk_rotation:
                self.register_buffer(
                    "q_rot",
                    torch.empty(
                        self.dim_head,
                        self.dim_head,
                        dtype=torch.bfloat16,
                    ),
                    persistent=True,
                )
                self.register_buffer(
                    "k_rot",
                    torch.empty(
                        self.dim_head,
                        self.dim_head,
                        dtype=torch.bfloat16,
                    ),
                    persistent=True,
                )

            self.attn1 = USPAttention(
                num_heads=self.local_num_heads,
                global_num_heads=num_heads,
                head_size=dim // num_heads,
                causal=False,
                supported_attention_backends=self_attn_backends,
                prefix=add_prefix("attn1", prefix),
                get_rotation_buffer=(
                    self.get_buffer if self.use_offline_qk_rotation else None
                ),
                quant_config=quant_config,
                is_cross_attention=False,
            )

        if qk_norm == "rms_norm":
            self.norm_q = RMSNorm(self.dim_head, eps=eps)
            self.norm_k = RMSNorm(self.dim_head, eps=eps)
        elif qk_norm == "rms_norm_across_heads":
            # LTX applies qk norm across all heads
            self.norm_q = RMSNorm(dim, eps=eps)
            self.norm_k = RMSNorm(dim, eps=eps)
        else:
            logger.error("QK Norm type not supported")
            raise Exception
        assert cross_attn_norm is True
        self.qk_norm = qk_norm
        self.tp_rmsnorm = qk_norm == "rms_norm_across_heads" and tp_size > 1
        # the across-heads q/k RMSNorm runs FlashInfer's kernel, which the RoPE can join
        self.fuse_qk_norm_rope = (
            qk_norm == "rms_norm_across_heads"
            and not self.tp_rmsnorm
            and not self.norm_q.cast_x_before_out_mul
            and self.norm_q._forward_method == self.norm_q.forward_cuda
        )
        self.self_attn_residual_norm = ScaleResidualLayerNormScaleShift(
            dim,
            eps=eps,
            elementwise_affine=True,
            dtype=torch.float32,
            rocm_flydsl_high_only=True,
        )

        self.rotary_emb = RotaryEmbedding(
            head_size=self.dim_head,
            rotary_dim=self.dim_head,
            is_neox_style=False,
            use_precomputed_cache=False,
        )

        # 2. Cross-attention
        cross_attn_backends = {
            b for b in supported_attention_backends if not b.is_sparse
        }
        if added_kv_proj_dim is not None:
            # I2V
            self.attn2 = WanI2VCrossAttention(
                dim,
                num_heads,
                qk_norm=qk_norm,
                eps=eps,
                prefix=add_prefix("attn2", prefix),
                supported_attention_backends=cross_attn_backends,
                quant_config=quant_config,
            )
        else:
            # T2V
            self.attn2 = WanT2VCrossAttention(
                dim,
                num_heads,
                qk_norm=qk_norm,
                eps=eps,
                prefix=add_prefix("attn2", prefix),
                supported_attention_backends=cross_attn_backends,
                quant_config=quant_config,
            )
        self.cross_attn_residual_norm = ScaleResidualLayerNormScaleShift(
            dim,
            eps=eps,
            elementwise_affine=False,
            dtype=torch.float32,
            rocm_flydsl_high_only=True,
        )

        # 3. Feed-forward
        self.ffn = _WanGELUMLP(
            dim,
            ffn_dim,
            prefix=add_prefix("ffn", prefix),
            quant_config=quant_config,
        )
        self.mlp_residual = MulAdd()
        # norm1 that first adds the previous block's gated FFN output (its MulAdd)
        self.ffn_residual_norm1 = ScaleResidualLayerNormScaleShift(
            dim,
            eps=eps,
            elementwise_affine=False,
            dtype=torch.float32,
            rocm_flydsl_high_only=True,
        )

        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        # set by fuse_qkv_weights: to_q / to_k / to_v share packed buffers
        self.qkv_fusable = False
        self._qkv_fusion_kind: str | None = None
        # exchange-block addresses -> (q, k) destination tables of _attend_qk_filled
        self._qk_tables: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
        self._rocm_fused_mha_weights: dict[tuple, dict[str, Any]] = {}

    @staticmethod
    def _qkv_fusion_mode(
        layers: tuple[nn.Module, nn.Module, nn.Module],
    ) -> str | None:
        if not all(
            type(layer) is ColumnParallelLinear
            and layer.bias is not None
            and not layer.skip_bias_add
            and not layer.gather_output
            for layer in layers
        ):
            return None
        if all(
            isinstance(layer.quant_method, UnquantizedLinearMethod) for layer in layers
        ):
            return "unquantized"

        from sglang.multimodal_gen.runtime.layers.quantization.fp8 import (
            Fp8LinearMethod,
        )
        from sglang.multimodal_gen.runtime.layers.quantization.mxfp8_online import (
            MXFP8OnlineLinearMethod,
        )

        # MXFP8OnlineLinearMethod subclasses Fp8LinearMethod: check MXFP8 first.
        # Swizzled MXFP8 scale tiles are 128 output rows high, so concatenating
        # three weight_scale buffers is exact iff each projection's N % 128 == 0.
        if all(
            isinstance(layer.quant_method, MXFP8OnlineLinearMethod)
            and getattr(layer, "mxfp8", False)
            and layer.weight.ndim == 2
            and layer.weight.shape == layers[0].weight.shape
            and layer.weight.shape[0] % 128 == 0
            and getattr(layer, "weight_scale", None) is not None
            and layer.weight_scale.ndim == 1
            and layer.weight_scale.shape == layers[0].weight_scale.shape
            for layer in layers
        ):
            return "mxfp8"

        # Online per-channel FP8 (and MXFP8 layers that fell back to channelwise
        # FP8) store weight as a column-major [K, N] view of contiguous [N, K]
        # with a [1, N] or [N] FP32 channel scale and dynamic activation scaling.
        if all(
            isinstance(layer.quant_method, Fp8LinearMethod)
            and not getattr(layer, "mxfp8", False)
            and not layer.quant_method.block_quant
            and not layer.quant_method.use_marlin
            and not layer.quant_method.use_gfx1250_triton_fp8
            and layer.quant_method.cutlass_fp8_supported
            and getattr(layer, "input_scale", None) is None
            and getattr(layer, "weight_scale", None) is not None
            and layer.weight.ndim == 2
            and layer.weight.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
            and layer.weight.shape == layers[0].weight.shape
            and layer.weight.shape[0] % 16 == 0
            and layer.weight.shape[1] % 16 == 0
            and layer.weight_scale.numel() == layer.weight.shape[1]
            and layer.weight_scale.shape == layers[0].weight_scale.shape
            and layer.weight_scale.shape
            in ((layer.weight.shape[1],), (1, layer.weight.shape[1]))
            for layer in layers
        ):
            return "fp8"
        return None

    def fuse_qkv_weights(self) -> None:
        """Move to_q / to_k / to_v into consecutive rows of one weight (plus scale
        for FP8 / MXFP8) and one bias, so a single GEMM projects all three
        (``_fused_qkv`` / ``_fused_qkv_quantized``)."""
        layers = (self.to_q, self.to_k, self.to_v)
        mode = self._qkv_fusion_mode(layers)
        self.qkv_fusable = mode is not None
        self._qkv_fusion_kind = mode
        if mode is None:
            return
        if mode == "unquantized":
            pack_rows_into_one_buffer([layer.weight for layer in layers])
            pack_rows_into_one_buffer([layer.bias for layer in layers])
            return
        if mode == "mxfp8":
            pack_rows_into_one_buffer([layer.weight for layer in layers])
            pack_rows_into_one_buffer([layer.weight_scale for layer in layers])
            pack_rows_into_one_buffer([layer.bias for layer in layers])
            return
        if mode == "fp8":
            # layer.weight is [K, N] transposed from contiguous [N, K]; pack the
            # [N, K] rows so each layer keeps its column-major [K, N] view and
            # the combined buffer's transpose is a single column-major [K, 3*N].
            with torch.no_grad():
                packed_nk = torch.cat(
                    [layer.weight.data.t().contiguous() for layer in layers], dim=0
                )
            offset = 0
            for layer in layers:
                n = layer.weight.shape[1]
                layer.weight.data = packed_nk[offset : offset + n].t()
                offset += n
            scale_is_2d = layers[0].weight_scale.ndim == 2
            with torch.no_grad():
                packed_scale = torch.cat(
                    [layer.weight_scale.data.reshape(-1) for layer in layers], dim=0
                )
            offset = 0
            for layer in layers:
                n = layer.weight.shape[1]
                chunk = packed_scale[offset : offset + n]
                layer.weight_scale.data = chunk.view(1, n) if scale_is_2d else chunk
                offset += n
            pack_rows_into_one_buffer([layer.bias for layer in layers])

    def _fused_qkv(
        self, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The [3 * dim, dim] weight and [3 * dim] bias of ``fuse_qkv_weights``
        for unquantized layers, read back while they still share them on
        ``device``. Only the layers hold the shared buffers, so moving the module
        or offloading or swapping a layer's weight frees them."""
        layers = (self.to_q, self.to_k, self.to_v)
        if (
            not self.qkv_fusable
            or self._qkv_fusion_kind != "unquantized"
            or torch.compiler.is_compiling()
            or not all(type(layer) is ColumnParallelLinear for layer in layers)
            or self.to_q.weight.device != device
        ):
            return None
        weight = rows_of_one_buffer([layer.weight for layer in layers])
        bias = rows_of_one_buffer([layer.bias for layer in layers])
        if weight is None or bias is None:
            return None
        return weight, bias

    def _fused_qkv_quantized(
        self, device: torch.device
    ) -> tuple[str, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """The packed (kind, weight, weight_scale, bias) of ``fuse_qkv_weights``
        for online FP8 / MXFP8 layers while they still share them on ``device``."""
        kind = self._qkv_fusion_kind
        layers = (self.to_q, self.to_k, self.to_v)
        if (
            not self.qkv_fusable
            or kind not in ("fp8", "mxfp8")
            or torch.compiler.is_compiling()
            or not all(type(layer) is ColumnParallelLinear for layer in layers)
            or self.to_q.weight.device != device
        ):
            return None
        bias = rows_of_one_buffer([layer.bias for layer in layers])
        if bias is None:
            return None
        if kind == "mxfp8":
            if not all(getattr(layer, "mxfp8", False) for layer in layers):
                return None
            weight = rows_of_one_buffer([layer.weight for layer in layers])
            weight_scale = rows_of_one_buffer([layer.weight_scale for layer in layers])
            if weight is None or weight_scale is None:
                return None
            return kind, weight, weight_scale, bias
        # kind == "fp8"
        if any(
            getattr(layer, "input_scale", None) is not None
            or not layer.weight_scale.is_contiguous()
            for layer in layers
        ):
            return None
        weight_nk = rows_of_one_buffer([layer.weight.t() for layer in layers])
        scale_1d = rows_of_one_buffer([layer.weight_scale.view(-1) for layer in layers])
        if weight_nk is None or scale_1d is None:
            return None
        weight_scale = (
            scale_1d.view(1, -1) if layers[0].weight_scale.ndim == 2 else scale_1d
        )
        return kind, weight_nk.t(), weight_scale, bias

    def _has_fused_qkv(self, device: torch.device) -> bool:
        return (
            self._fused_qkv(device) is not None
            or self._fused_qkv_quantized(device) is not None
        )

    def _qkv(
        self, norm_hidden_states: torch.Tensor, local_heads: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._qkv_rope(norm_hidden_states, local_heads, None)[:3]

    def _qkv_rope(
        self,
        norm_hidden_states: torch.Tensor,
        local_heads: int,
        rope_cos_sin_cache: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        """q, k, v as [B, S, heads, head_dim], and whether q and k already carry the
        RoPE of rope_cos_sin_cache (applied in the q/k norm pass)"""
        return self._norm_qk(
            *self._project_qkv(norm_hidden_states), local_heads, rope_cos_sin_cache
        )

    def _project_qkv_unfused(
        self, norm_hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fallback when fused QKV GEMM cannot run: still share one activation
        quantization pass across to_q / to_k / to_v whenever all three accept the
        same prequantized FP8 or MXFP8 input (bit-exact to quantizing 3x)."""
        layers = (self.to_q, self.to_k, self.to_v)
        if all(type(layer) is ColumnParallelLinear for layer in layers):
            if all(
                hasattr(layer.quant_method, "accepts_mxfp8_input")
                and layer.quant_method.accepts_mxfp8_input(layer)
                for layer in layers
            ):
                from sglang.kernels.ops.quantization.mxfp8_swizzled_triton import (
                    can_use_mxfp8_swizzled,
                    mxfp8_quantize_swizzled,
                )

                x_2d = norm_hidden_states.reshape(
                    -1, norm_hidden_states.shape[-1]
                ).contiguous()
                if can_use_mxfp8_swizzled(x_2d):
                    a, a_scale = mxfp8_quantize_swizzled(x_2d)
                    prequant = (
                        a.view(norm_hidden_states.shape),
                        a_scale,
                        norm_hidden_states.dtype,
                    )
                    query, _ = self.to_q(prequant)
                    key, _ = self.to_k(prequant)
                    value, _ = self.to_v(prequant)
                    return query, key, value
            else:
                from sglang.multimodal_gen.runtime.layers.quantization.fp8 import (
                    Fp8LinearMethod,
                    online_fp8_takes_prequant,
                )

                if norm_hidden_states.is_cuda and all(
                    isinstance(layer.quant_method, Fp8LinearMethod)
                    and not getattr(layer, "mxfp8", False)
                    and online_fp8_takes_prequant(layer.quant_method, layer)
                    for layer in layers
                ):
                    from sglang.kernels.ops.quantization.fp8_kernel import (
                        sglang_per_token_quant_fp8,
                    )

                    x_2d = norm_hidden_states.reshape(
                        -1, norm_hidden_states.shape[-1]
                    ).contiguous()
                    qx, sx = sglang_per_token_quant_fp8(x_2d)
                    prequant = (
                        qx.view(norm_hidden_states.shape),
                        sx,
                        norm_hidden_states.dtype,
                    )
                    query, _ = self.to_q(prequant)
                    key, _ = self.to_k(prequant)
                    value, _ = self.to_v(prequant)
                    return query, key, value

        query = run_wan_linear(self.to_q, norm_hidden_states)
        key = run_wan_linear(self.to_k, norm_hidden_states)
        value = run_wan_linear(self.to_v, norm_hidden_states)
        return query, key, value

    def _should_skip_fused_fp8_qkv(self, norm_hidden_states: torch.Tensor) -> bool:
        if self._qkv_fusion_kind != "fp8" or not _is_sm100_device(
            norm_hidden_states.device
        ):
            return False
        num_tokens = norm_hidden_states.numel() // norm_hidden_states.shape[-1]
        if num_tokens <= _FP8_FUSED_QKV_MAX_TOKENS:
            return False
        weight = getattr(self.to_q, "weight", None)
        return (
            weight is not None
            and weight.ndim == 2
            and weight.shape[1] >= _FP8_FUSED_QKV_MIN_LOCAL_N
        )

    def _project_qkv(
        self, norm_hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # one GEMM over the packed rows rounds apart from the three projections
        # at some shapes (cuBLAS split-K at small token counts)
        if request_allows_lossless():
            fused = self._fused_qkv(norm_hidden_states.device)
            if fused is not None:
                qkv = try_sm120_quack_linear_weights(norm_hidden_states, *fused)
                if qkv is None:
                    qkv = apply_unquantized_linear(norm_hidden_states, *fused)
                return qkv.split(self.to_q.weight.shape[0], dim=-1)
            if not self._should_skip_fused_fp8_qkv(norm_hidden_states):
                fused_q = self._fused_qkv_quantized(norm_hidden_states.device)
                if fused_q is not None:
                    kind, weight, weight_scale, bias = fused_q
                    if kind == "fp8":
                        from sglang.srt.layers.quantization.fp8_utils import (
                            apply_fp8_linear,
                        )

                        x = (
                            norm_hidden_states
                            if norm_hidden_states.is_contiguous()
                            else norm_hidden_states.contiguous()
                        )
                        qkv = apply_fp8_linear(
                            input=x,
                            weight=weight,
                            weight_scale=weight_scale,
                            input_scale=None,
                            bias=bias,
                            cutlass_fp8_supported=self.to_q.quant_method.cutlass_fp8_supported,
                            use_per_token_if_dynamic=self.to_q.quant_method.per_channel_serialized,
                        )
                        return qkv.split(self.to_q.weight.shape[1], dim=-1)
                    if kind == "mxfp8":
                        from sglang.kernels.ops.quantization.mxfp8_swizzled_triton import (
                            mxfp8_quantize_swizzled,
                        )
                        from sglang.multimodal_gen.runtime.layers.quantization.mxfp8_online import (
                            mxfp8_scaled_mm,
                        )

                        lead, output_dtype = (
                            norm_hidden_states.shape[:-1],
                            norm_hidden_states.dtype,
                        )
                        a, a_scale = mxfp8_quantize_swizzled(
                            norm_hidden_states.reshape(
                                -1, norm_hidden_states.shape[-1]
                            ).contiguous()
                        )
                        qkv = mxfp8_scaled_mm(
                            a,
                            a_scale.view(torch.float8_e8m0fnu),
                            weight,
                            weight_scale,
                            bias=bias,
                            output_dtype=output_dtype,
                        ).view(*lead, weight.shape[0])
                        return qkv.split(self.to_q.weight.shape[0], dim=-1)
        return self._project_qkv_unfused(norm_hidden_states)

    def _fuses_qk_norm_rope(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        rope_cos_sin_cache: torch.Tensor | None,
    ) -> bool:
        return (
            _is_cuda
            and rope_cos_sin_cache is not None
            and self.fuse_qk_norm_rope
            and not torch.compiler.is_compiling()
            and all(
                can_use_fused_rmsnorm_interleaved_rope(
                    x.view(-1, x.shape[-1]),
                    norm.weight,
                    rope_cos_sin_cache,
                    self.dim_head,
                )
                for x, norm in ((query, self.norm_q), (key, self.norm_k))
            )
            and self._qk_norm_rope_verified(query, key, rope_cos_sin_cache)
        )

    def _qk_norm_rope_verified(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        rope_cos_sin_cache: torch.Tensor,
    ) -> bool:
        """Whether the fused q/k norm + RoPE gives the bits of the norm then the
        RoPE; the first call compares them on copies of this call's q/k."""
        gate = _WAN_QK_NORM_ROPE
        if gate.disabled or gate.verified:
            return not gate.disabled
        if not gate.can_attempt_once():
            return False
        qk_norms = ((query, self.norm_q), (key, self.norm_k))

        def fused():
            return [
                fused_rmsnorm_interleaved_rope_(
                    x.reshape(-1, x.shape[-1]).clone(),
                    norm.weight,
                    rope_cos_sin_cache,
                    norm.variance_epsilon,
                    self.dim_head,
                )
                for x, norm in qk_norms
            ]

        def reference():
            q, k = (
                norm(x).squeeze(1).unflatten(2, (-1, self.dim_head))
                for x, norm in qk_norms
            )
            q, k = apply_flashinfer_rope_qk_inplace(
                q, k, rope_cos_sin_cache, is_neox=False
            )
            return [x.reshape(-1, x.shape[-2] * x.shape[-1]) for x in (q, k)]

        gate.run(
            fused,
            reference,
            equal=tensors_equal,
            logger=logger,
            diagnostic_hint=flashinfer_rmsnorm_diagnostic_hint,
        )
        return gate.verified

    def _attend_qk_filled(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        rope_cos_sin_cache: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Self-attention whose q/k norm-RoPE pass writes straight into the Ulysses
        exchange blocks (this rank's own slot rows and the peers' send blocks), so no
        own-row copy of q and k runs; None, with q/k untouched, when it cannot."""
        if type(self.attn1) is not USPAttention or not self._fuses_qk_norm_rope(
            query, key, rope_cos_sin_cache
        ):
            return None
        q2d, k2d = (x.view(-1, x.shape[-1]) for x in (query, key))
        block_cols = rmsnorm_interleaved_rope_block_cols(q2d.shape[-1])

        def fill_all(blocks, part: int) -> None:
            x, norm = ((q2d, self.norm_q), (k2d, self.norm_k))[part]
            tables = self._qk_block_tables(blocks, block_cols, q2d.shape[-1])
            if tables is not None:
                fused_rmsnorm_interleaved_rope_into_blocks(
                    x,
                    norm.weight,
                    rope_cos_sin_cache,
                    norm.variance_epsilon,
                    self.dim_head,
                    tables[part],
                )
                return
            head_tables = self._qk_head_tables(blocks, block_cols)
            if head_tables is not None:
                fused_rmsnorm_interleaved_rope_into_head_blocks(
                    x,
                    norm.weight,
                    rope_cos_sin_cache,
                    norm.variance_epsilon,
                    self.dim_head,
                    head_tables[part],
                )
                return
            # blocks the kernel cannot address: norm in place, then copy them
            fused_rmsnorm_interleaved_rope_(
                x,
                norm.weight,
                rope_cos_sin_cache,
                norm.variance_epsilon,
                self.dim_head,
            )
            for block in blocks:
                head_start, head_count, dst = block[0], block[1], block[2 + part]
                cols = slice(
                    head_start * self.dim_head,
                    (head_start + head_count) * self.dim_head,
                )
                dst.copy_(x[:, cols].view_as(dst))

        return self.attn1.forward_qk_filled(
            *(
                x.squeeze(1).unflatten(2, (self.local_num_heads, self.dim_head))
                for x in (query, key, value)
            ),
            fill_all,
        )

    def _qk_block_tables(
        self, blocks, block_cols: int, hidden: int
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        # destination address of every block_cols-wide column run, for q and for k;
        # the exchange blocks keep their addresses, so the tables are built once
        if (
            any(
                head_count * self.dim_head != block_cols
                or (head_start * self.dim_head) % block_cols
                or not (q_dst.is_contiguous() and k_dst.is_contiguous())
                for head_start, head_count, q_dst, k_dst in blocks
            )
            or len(blocks) * block_cols != hidden
        ):
            return None
        ordered = sorted(blocks, key=lambda block: block[0])
        key = tuple((q.data_ptr(), k.data_ptr()) for _, _, q, k in ordered)
        tables = self._qk_tables.get(key)
        if tables is None:
            tables = self._qk_tables[key] = tuple(
                torch.tensor(
                    [block[i].data_ptr() for block in ordered],
                    dtype=torch.int64,
                    device=ordered[0][2].device,
                )
                for i in (2, 3)
            )
        return tables

    def _qk_head_tables(
        self, blocks, block_cols: int
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        # Per-head packed [base_ptr[0..nh-1], row_stride_bytes[0..nh-1]] table
        # for arbitrary Ulysses head groupings (2-head, 1-head, non-uniform).
        if not blocks or self.dim_head % 8 != 0 or block_cols % self.dim_head != 0:
            return None
        ordered = sorted(blocks, key=lambda block: block[0])
        expected_head = 0
        for head_start, head_count, q_dst, k_dst in ordered:
            if (
                head_start != expected_head
                or head_count <= 0
                or not (q_dst.is_contiguous() and k_dst.is_contiguous())
                or q_dst.data_ptr() % 16 != 0
                or k_dst.data_ptr() % 16 != 0
            ):
                return None
            expected_head += head_count
        if expected_head != self.local_num_heads:
            return None
        device = ordered[0][2].device
        key = tuple((hs, hc, q.data_ptr(), k.data_ptr()) for hs, hc, q, k in ordered)
        cache = self.__dict__.setdefault("_qk_head_tables_cache", {})
        tables = cache.get(key)
        if tables is not None:
            return tables
        if is_device_stream_capturing(device):
            return None
        elem_bytes = ordered[0][2].element_size()
        head_bytes = self.dim_head * elem_bytes
        q_ptrs: list[int] = []
        q_strides: list[int] = []
        k_ptrs: list[int] = []
        k_strides: list[int] = []
        for _, head_count, q_dst, k_dst in ordered:
            row_stride_bytes = head_count * head_bytes
            q_base = q_dst.data_ptr()
            k_base = k_dst.data_ptr()
            for local_h in range(head_count):
                q_ptrs.append(q_base + local_h * head_bytes)
                q_strides.append(row_stride_bytes)
                k_ptrs.append(k_base + local_h * head_bytes)
                k_strides.append(row_stride_bytes)
        tables = (
            torch.tensor(q_ptrs + q_strides, dtype=torch.int64, device=device),
            torch.tensor(k_ptrs + k_strides, dtype=torch.int64, device=device),
        )
        cache[key] = tables
        return tables

    def _norm_qk(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        local_heads: int,
        rope_cos_sin_cache: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        qk_norms = ((query, self.norm_q), (key, self.norm_k))
        roped = self._fuses_qk_norm_rope(query, key, rope_cos_sin_cache)
        if roped:
            for x, norm in qk_norms:
                fused_rmsnorm_interleaved_rope_(
                    x.view(-1, x.shape[-1]),
                    norm.weight,
                    rope_cos_sin_cache,
                    norm.variance_epsilon,
                    self.dim_head,
                )
        else:
            if self.norm_q is not None:
                query = (
                    tensor_parallel_rms_norm(query, self.norm_q)
                    if self.tp_rmsnorm
                    else self.norm_q(query)
                )
            if self.norm_k is not None:
                key = (
                    tensor_parallel_rms_norm(key, self.norm_k)
                    if self.tp_rmsnorm
                    else self.norm_k(key)
                )
        query, key, value = (
            tensor.squeeze(1).unflatten(2, (local_heads, self.dim_head))
            for tensor in (query, key, value)
        )
        return query, key, value, roped

    @staticmethod
    def _aiter_asm_preshuffled_mm(
        x: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        import aiter

        x_2d = x.reshape(-1, x.shape[-1])
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        out = x_2d.new_empty(x_2d.shape[0], weight.shape[0])
        aiter.gemm_a16w16_asm(
            x_2d,
            weight,
            out,
            bias=None,
            kernelName="_ZN5aiter36bf16gemm_bf16_tn_256x256_bpreshuffleE",
            bpreshuffle=True,
        )
        return out.view(*x.shape[:-1], weight.shape[0])

    def prepare_rocm_fused_mha_weights(
        self, world: int, group_sizes: tuple[int, ...]
    ) -> dict[str, Any] | None:
        """Prepare split QK / V0 / V_rest / Out_first / Out_last weights for
        3-group zero-exposed-SDMA MHA overlap on gfx950 (BF16 and Online FP8)."""
        if (
            not current_platform.is_rocm()
            or get_tp_world_size() != 1
            or self.tp_rmsnorm
            or self.use_offline_qk_rotation
            or self.qk_norm != "rms_norm_across_heads"
            or len(group_sizes) != 3
            or self.num_attention_heads % world != 0
            or type(self.to_q) is not ColumnParallelLinear
            or type(self.to_k) is not ColumnParallelLinear
            or type(self.to_v) is not ColumnParallelLinear
            or type(self.to_out) is not RowParallelLinear
            or self.to_q.bias is None
            or self.to_k.bias is None
            or self.to_v.bias is None
            or self.to_out.bias is None
            or self.to_q.skip_bias_add
            or self.to_k.skip_bias_add
            or self.to_v.skip_bias_add
            or self.to_out.skip_bias_add
        ):
            return None
        q_w = self.to_q.weight
        k_w = self.to_k.weight
        v_w = self.to_v.weight
        out_w = self.to_out.weight
        if q_w.device.type != "cuda":
            return None
        key = (world, group_sizes, q_w.device)
        cached = self._rocm_fused_mha_weights.get(key)
        if cached is not None:
            return cached

        hl = self.num_attention_heads // world
        if sum(group_sizes) != hl:
            return None
        g0, g1, g2 = group_sizes[0], group_sizes[1], group_sizes[2]
        h_rest = g1 + g2
        h_first = g0 + g1
        D = self.dim_head

        b_q = self.to_q.bias.data.contiguous()
        b_k = self.to_k.bias.data.contiguous()
        vb_3d = self.to_v.bias.data.view(world, hl, D)
        b_v0 = vb_3d[:, :g0, :].reshape(world * g0 * D).contiguous()
        b_vr = vb_3d[:, g0:, :].reshape(world * h_rest * D).contiguous()
        b_out = self.to_out.bias.data.contiguous()

        # Case 1: Unquantized BF16
        if (
            isinstance(self.to_q.quant_method, UnquantizedLinearMethod)
            and isinstance(self.to_k.quant_method, UnquantizedLinearMethod)
            and isinstance(self.to_v.quant_method, UnquantizedLinearMethod)
            and isinstance(self.to_out.quant_method, UnquantizedLinearMethod)
            and q_w.dtype == torch.bfloat16
            and k_w.dtype == torch.bfloat16
            and v_w.dtype == torch.bfloat16
            and out_w.dtype == torch.bfloat16
            and not getattr(q_w, "aiter_preshuffled", False)
            and not getattr(out_w, "aiter_preshuffled", False)
        ):
            K_in = q_w.shape[1]
            N_out = out_w.shape[0]
            w_qk = torch.cat((q_w.data, k_w.data), dim=0).contiguous()
            v_4d = v_w.data.view(world, hl, D, K_in)
            w_v0 = v_4d[:, :g0, :, :].reshape(world * g0 * D, K_in).contiguous()
            w_vr = v_4d[:, g0:, :, :].reshape(world * h_rest * D, K_in).contiguous()
            out_4d = out_w.data.view(N_out, world, hl, D)
            w_of = (
                out_4d[:, :, :h_first, :]
                .reshape(N_out, world * h_first * D)
                .contiguous()
            )
            w_ol = (
                out_4d[:, :, h_first:, :].reshape(N_out, world * g2 * D).contiguous()
            )

            use_asm_qk = False
            use_asm_vr = False
            try:
                from aiter.ops.shuffle import shuffle_weight

                from sglang.multimodal_gen.runtime.platforms.aiter import (
                    USE_AITER_GFX95,
                )

                if USE_AITER_GFX95 and K_in % 64 == 0:
                    if w_qk.shape[0] % 256 == 0:
                        w_qk = shuffle_weight(w_qk, layout=(16, 16))
                        use_asm_qk = True
                    if w_vr.shape[0] % 256 == 0 and w_vr.shape[0] >= 4096:
                        w_vr = shuffle_weight(w_vr, layout=(16, 16))
                        use_asm_vr = True
            except Exception:
                pass

            entry = {
                "kind": "bf16",
                "g0": g0,
                "g1": g1,
                "g2": g2,
                "w_qk": w_qk,
                "w_v0": w_v0,
                "w_vr": w_vr,
                "use_asm_qk": use_asm_qk,
                "use_asm_vr": use_asm_vr,
                "b_q": b_q,
                "b_k": b_k,
                "b_v0": b_v0,
                "b_vr": b_vr,
                "w_of": w_of,
                "w_ol_t": w_ol.t(),
                "b_out": b_out,
            }
            self._rocm_fused_mha_weights[key] = entry
            return entry

        # Case 2: Online FP8 (gfx950 per-token x per-channel, optional FlyDSL 8-wave)
        if (
            getattr(self.to_q.quant_method, "use_gfx950_ptpc_fp8", False)
            and getattr(self.to_k.quant_method, "use_gfx950_ptpc_fp8", False)
            and getattr(self.to_v.quant_method, "use_gfx950_ptpc_fp8", False)
            and getattr(self.to_out.quant_method, "use_gfx950_ptpc_fp8", False)
            and q_w.dtype == torch.float8_e4m3fn
            and k_w.dtype == torch.float8_e4m3fn
            and v_w.dtype == torch.float8_e4m3fn
            and out_w.dtype == torch.float8_e4m3fn
            and getattr(self.to_q, "weight_scale", None) is not None
            and getattr(self.to_k, "weight_scale", None) is not None
            and getattr(self.to_v, "weight_scale", None) is not None
            and getattr(self.to_out, "weight_scale", None) is not None
        ):
            K_in = q_w.shape[0]
            N_out = out_w.shape[1]
            q_nk = q_w.data.t().contiguous()
            k_nk = k_w.data.t().contiguous()
            v_nk = v_w.data.t().contiguous().view(world, hl, D, K_in)
            qs = self.to_q.weight_scale.data.reshape(-1)
            ks = self.to_k.weight_scale.data.reshape(-1)
            vs = self.to_v.weight_scale.data.reshape(world, hl, D)

            w_qk_nk = torch.cat((q_nk, k_nk), dim=0).contiguous()
            s_qk_1d = torch.cat((qs, ks), dim=0).contiguous()
            w_v0_nk = v_nk[:, :g0, :, :].reshape(world * g0 * D, K_in).contiguous()
            s_v0_1d = vs[:, :g0, :].reshape(-1).contiguous()
            w_vr_nk = v_nk[:, g0:, :, :].reshape(world * h_rest * D, K_in).contiguous()
            s_vr_1d = vs[:, g0:, :].reshape(-1).contiguous()

            out_nk = out_w.data.t().contiguous().view(N_out, world, hl, D)
            s_out_1d = self.to_out.weight_scale.data.reshape(-1).contiguous()
            w_of_nk = (
                out_nk[:, :, :h_first, :]
                .reshape(N_out, world * h_first * D)
                .contiguous()
            )
            w_ol_nk = (
                out_nk[:, :, h_first:, :].reshape(N_out, world * g2 * D).contiguous()
            )

            fly8w: dict[str, Any] = {}
            try:
                from aiter.ops.shuffle import shuffle_weight

                from sglang.multimodal_gen.runtime.layers.quantization.fp8 import (
                    _get_gfx950_fly8w_fn,
                )

                if _get_gfx950_fly8w_fn() is not None:
                    fly8w = {
                        "w_qk_shuf": shuffle_weight(w_qk_nk, layout=(16, 16)),
                        "w_v0_shuf": shuffle_weight(w_v0_nk, layout=(16, 16)),
                        "w_vr_shuf": shuffle_weight(w_vr_nk, layout=(16, 16)),
                        "w_of_shuf": shuffle_weight(w_of_nk, layout=(16, 16)),
                        "w_ol_shuf": shuffle_weight(w_ol_nk, layout=(16, 16)),
                    }
            except Exception:
                fly8w = {}

            entry = {
                "kind": "fp8",
                "g0": g0,
                "g1": g1,
                "g2": g2,
                "w_qk": w_qk_nk.t(),
                "s_qk": s_qk_1d.view(1, -1),
                "s_qk_1d": s_qk_1d,
                "w_v0": w_v0_nk.t(),
                "s_v0": s_v0_1d.view(1, -1),
                "s_v0_1d": s_v0_1d,
                "w_vr": w_vr_nk.t(),
                "s_vr": s_vr_1d.view(1, -1),
                "s_vr_1d": s_vr_1d,
                "w_of": w_of_nk.t(),
                "w_ol": w_ol_nk.t(),
                "s_out": s_out_1d.view(1, -1),
                "s_out_1d": s_out_1d,
                "b_q": b_q,
                "b_k": b_k,
                "b_v0": b_v0,
                "b_vr": b_vr,
                "b_out": b_out,
                **fly8w,
            }
            self._rocm_fused_mha_weights[key] = entry
            return entry
        return None

    def _forward_rocm_fused_mha_sdma(
        self,
        norm_hidden_states: torch.Tensor | tuple,
        freqs_cis: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor | None:
        """3-group zero-exposed-SDMA self-attention + output projection on gfx950."""
        import os

        if (
            not current_platform.is_rocm()
            or not request_allows_lossless()
            or os.getenv("SGLANG_ROCM_WAN_FUSED_MHA", "1") == "0"
            or type(self.attn1) is not USPAttention
            or self.attn1.backend is not AttentionBackendEnum.AITER
            or self.attn1.skip_sequence_parallel
            or get_tp_world_size() != 1
            or self.tp_rmsnorm
            or self.use_offline_qk_rotation
            or self.qk_norm != "rms_norm_across_heads"
            or not hasattr(self.norm_q, "weight")
            or not hasattr(self.norm_k, "weight")
            or getattr(self.norm_q, "cast_x_before_out_mul", False)
            or getattr(self.norm_q, "variance_size_override", None) is not None
            or getattr(self.norm_q, "variance_epsilon", None)
            != getattr(self.norm_k, "variance_epsilon", None)
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or is_in_breakable_cuda_graph()
            or getattr(self, "_rocm_fused_mha_unsupported", False)
        ):
            return None

        from sglang.multimodal_gen import envs
        from sglang.multimodal_gen.runtime.distributed.parallel_state import (
            get_ring_parallel_world_size,
            get_ulysses_parallel_rank,
            get_ulysses_parallel_world_size,
        )

        if (
            envs.SGLANG_DIFFUSION_FLASHINFER_ULYSSES
            or envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS in (0, 1)
            or get_ring_parallel_world_size() != 1
        ):
            return None
        world = get_ulysses_parallel_world_size()
        if world <= 1 or self.num_attention_heads % world != 0:
            return None

        fwd_ctx = get_forward_context()
        if (
            fwd_ctx.attn_metadata is not None
            and getattr(fwd_ctx.attn_metadata, "attn_mask", None) is not None
        ):
            return None
        if fwd_ctx.forward_batch is not None and getattr(
            fwd_ctx.forward_batch, "sp_pad_size", 0
        ):
            return None

        if isinstance(norm_hidden_states, tuple):
            x_probe = norm_hidden_states[0]
            out_dtype = norm_hidden_states[2]
        else:
            x_probe = norm_hidden_states
            out_dtype = x_probe.dtype
        if x_probe.dim() != 3 or x_probe.shape[0] != 1 or not x_probe.is_cuda:
            return None
        s_local = x_probe.shape[1]
        if out_dtype != torch.bfloat16:
            return None

        from sglang.multimodal_gen.runtime.distributed.device_communicators.sdma_a2a import (
            sdma_a2a_ready,
        )
        from sglang.multimodal_gen.runtime.distributed.device_communicators.sdma_wan3g_a2a import (
            fused_mha_attention_3g_wan,
            resolve_wan3g_mha_plan,
        )

        ulysses_group = get_sp_group().ulysses_group
        if not sdma_a2a_ready(ulysses_group, opt_in=True):
            return None

        plan = resolve_wan3g_mha_plan(
            s_local=s_local,
            num_heads=self.num_attention_heads,
            head_dim=self.dim_head,
            groups=envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS,
        )
        if plan is None or plan.groups != 3:
            return None

        group_sizes = plan.part_group_sizes(0)
        entry = self._rocm_fused_mha_weights.get((world, group_sizes, x_probe.device))
        if entry is None:
            entry = self.prepare_rocm_fused_mha_weights(world, group_sizes)
        if entry is None:
            self._rocm_fused_mha_unsupported = True
            return None

        cos, sin = freqs_cis
        D = self.dim_head
        if cos.shape[-1] != D // 2 or sin.shape[-1] != D // 2:
            return None

        from sglang.kernels.ops.diffusion.rope.rocm_wan_sdma_pack_triton import (
            pack_sdma_v_2g_with_bias,
            pack_sdma_v_with_bias,
            rmsnorm_interleaved_rope_pack_sdma_qk_3g,
        )

        rank = get_ulysses_parallel_rank()
        impl = self.attn1.attn_impl
        kind = entry["kind"]
        g0, g1, g2 = entry["g0"], entry["g1"], entry["g2"]
        hl = self.num_attention_heads // world
        wq, wk = self.norm_q.weight, self.norm_k.weight
        eps = self.norm_q.variance_epsilon
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        b_q, b_k = entry["b_q"], entry["b_k"]
        b_v0, b_vr = entry["b_v0"], entry["b_vr"]
        b_out = entry["b_out"]
        dim = self.num_attention_heads * D

        if kind == "fp8":
            import aiter

            try:
                from sglang.multimodal_gen.runtime.layers.quantization.fp8 import (
                    _gfx950_fly8w_gemm,
                )
            except ImportError:
                _gfx950_fly8w_gemm = None

            def _fp8_mm(qa, sa, w_kn, sb, w_shuf=None, sb_1d=None):
                if w_shuf is not None and _gfx950_fly8w_gemm is not None:
                    res = _gfx950_fly8w_gemm(qa, sa, w_shuf, sb_1d, out_dtype)
                    if res is not None:
                        return res
                return torch._scaled_mm(
                    qa, w_kn, scale_a=sa, scale_b=sb, out_dtype=out_dtype
                )

            if isinstance(norm_hidden_states, tuple):
                qx = norm_hidden_states[0].reshape(s_local, -1)
                sx = norm_hidden_states[1]
            else:
                x2d = norm_hidden_states.reshape(s_local, -1).contiguous()
                qx, sx = aiter.per_token_quant_hip(x2d, quant_dtype=torch.float8_e4m3fn)
            x_in_bf16 = None
        else:
            if isinstance(norm_hidden_states, tuple):
                return None
            qx = sx = None
            x_in_bf16 = norm_hidden_states.reshape(s_local, -1).contiguous()

        def _run_qk():
            if kind == "fp8":
                return _fp8_mm(
                    qx,
                    sx,
                    entry["w_qk"],
                    entry["s_qk"],
                    entry.get("w_qk_shuf"),
                    entry["s_qk_1d"],
                )
            if entry["use_asm_qk"]:
                return self._aiter_asm_preshuffled_mm(x_in_bf16, entry["w_qk"])
            return torch.nn.functional.linear(x_in_bf16, entry["w_qk"])

        def _run_v0():
            if kind == "fp8":
                return _fp8_mm(
                    qx,
                    sx,
                    entry["w_v0"],
                    entry["s_v0"],
                    entry.get("w_v0_shuf"),
                    entry["s_v0_1d"],
                )
            return torch.nn.functional.linear(x_in_bf16, entry["w_v0"])

        def _run_vr():
            if kind == "fp8":
                return _fp8_mm(
                    qx,
                    sx,
                    entry["w_vr"],
                    entry["s_vr"],
                    entry.get("w_vr_shuf"),
                    entry["s_vr_1d"],
                )
            if entry["use_asm_vr"]:
                return self._aiter_asm_preshuffled_mm(x_in_bf16, entry["w_vr"])
            return torch.nn.functional.linear(x_in_bf16, entry["w_vr"])

        def produce_qk(qs0, ks0, oq0, ok0, qs1, ks1, oq1, ok1, qs2, ks2, oq2, ok2):
            qk = _run_qk()
            q_raw, k_raw = qk.split(dim, dim=-1)
            rmsnorm_interleaved_rope_pack_sdma_qk_3g(
                q_raw,
                k_raw,
                wq,
                wk,
                eps,
                cos_c,
                sin_c,
                qs0,
                ks0,
                oq0,
                ok0,
                qs1,
                ks1,
                oq1,
                ok1,
                qs2,
                ks2,
                oq2,
                ok2,
                world=world,
                rank=rank,
                g0=g0,
                g1=g1,
                hl=hl,
                head_size=D,
                bias_q=b_q,
                bias_k=b_k,
            )

        def produce_v0(vs0, ov0):
            v0 = _run_v0()
            pack_sdma_v_with_bias(
                v0, vs0, ov0, world=world, rank=rank, gh=g0, head_dim=D, bias_v=b_v0
            )

        def produce_v_rest(vs1, ov1, vs2, ov2):
            vr = _run_vr()
            pack_sdma_v_2g_with_bias(
                vr,
                vs1,
                ov1,
                vs2,
                ov2,
                world=world,
                rank=rank,
                g1=g1,
                g2=g2,
                head_dim=D,
                bias_v=b_vr,
            )

        def attend(q_g, k_g, v_g):
            return impl.forward(
                q_g.unsqueeze(0), k_g.unsqueeze(0), v_g.unsqueeze(0)
            ).squeeze(0)

        def project_first(buf_first):
            if kind == "fp8":
                qf, sf = aiter.per_token_quant_hip(
                    buf_first, quant_dtype=torch.float8_e4m3fn
                )
                return _fp8_mm(
                    qf,
                    sf,
                    entry["w_of"],
                    entry["s_out"],
                    entry.get("w_of_shuf"),
                    entry["s_out_1d"],
                )
            return torch.nn.functional.linear(buf_first, entry["w_of"], b_out)

        def project_last_add(buf_last, out):
            if kind == "fp8":
                ql, sl = aiter.per_token_quant_hip(
                    buf_last, quant_dtype=torch.float8_e4m3fn
                )
                part = _fp8_mm(
                    ql,
                    sl,
                    entry["w_ol"],
                    entry["s_out"],
                    entry.get("w_ol_shuf"),
                    entry["s_out_1d"],
                )
                out.add_(part)
                out.add_(b_out)
                return out
            return torch.addmm(out, buf_last, entry["w_ol_t"], beta=1.0, alpha=1.0)

        def sequential_attn():
            from sglang.multimodal_gen.runtime.distributed.communication_op import (
                sequence_model_parallel_all_to_all_4D,
            )

            def _ref_rmsnorm_rope(x_raw, b_x, w_x):
                xf = (x_raw.float() + b_x.float()).to(out_dtype).float()
                rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
                y = (xf * rstd * w_x.float()).to(out_dtype).float()
                y = y.view(s_local, self.num_attention_heads, D // 2, 2)
                y1, y2 = y[..., 0], y[..., 1]
                idx = torch.arange(s_local, device=x_raw.device) % cos_c.shape[0]
                c = cos_c[idx].float().unsqueeze(1)
                s = sin_c[idx].float().unsqueeze(1)
                o1 = (y1 * c - y2 * s).to(out_dtype)
                o2 = (y1 * s + y2 * c).to(out_dtype)
                return (
                    torch.stack((o1, o2), dim=-1)
                    .reshape(1, s_local, self.num_attention_heads, D)
                    .contiguous()
                )

            qk_r = _run_qk()
            q_r, k_r = qk_r.split(dim, dim=-1)
            q_r = _ref_rmsnorm_rope(q_r, b_q, wq)
            k_r = _ref_rmsnorm_rope(k_r, b_k, wk)
            v0_r = (
                (_run_v0().float() + b_v0.float())
                .to(out_dtype)
                .view(s_local, world, g0, D)
            )
            vr_r = (
                (_run_vr().float() + b_vr.float())
                .to(out_dtype)
                .view(s_local, world, g1 + g2, D)
            )
            v_r = (
                torch.cat((v0_r, vr_r), dim=2)
                .reshape(1, s_local, self.num_attention_heads, D)
                .contiguous()
            )
            q_all = sequence_model_parallel_all_to_all_4D(
                q_r, scatter_dim=2, gather_dim=1
            )
            k_all = sequence_model_parallel_all_to_all_4D(
                k_r, scatter_dim=2, gather_dim=1
            )
            v_all = sequence_model_parallel_all_to_all_4D(
                v_r, scatter_dim=2, gather_dim=1
            )
            out_all = impl.forward(q_all, k_all, v_all)
            out_seq = sequence_model_parallel_all_to_all_4D(
                out_all, scatter_dim=1, gather_dim=2
            )
            return out_seq.squeeze(0)

        out_2d = fused_mha_attention_3g_wan(
            s_local=s_local,
            num_heads=self.num_attention_heads,
            head_dim=D,
            dtype=out_dtype,
            device=x_probe.device,
            groups=envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS,
            produce_qk=produce_qk,
            produce_v0=produce_v0,
            produce_v_rest=produce_v_rest,
            attend=attend,
            project_first=project_first,
            project_last_add=project_last_add,
            sequential_attn=sequential_attn,
            signature=("wan3g", kind, s_local, self.num_attention_heads, D),
        )
        if out_2d is None:
            return None
        return out_2d.unsqueeze(0)

    def _cross_and_ffn(
        self,
        hidden_states: torch.Tensor,
        attn_output: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        gate_msa: torch.Tensor,
        c_shift_msa: torch.Tensor,
        c_scale_msa: torch.Tensor,
        c_gate_msa: torch.Tensor,
        orig_dtype: torch.dtype,
        defer_ffn_residual: bool = False,
        text_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        attn_projected: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if not attn_projected:
            attn_output = run_wan_linear(self.to_out, attn_output)
        if attn_output.dim() == 4:
            attn_output = attn_output.squeeze(1)
        null_shift = null_scale = _get_zero_scalar(
            hidden_states.device, hidden_states.dtype
        )
        norm_hidden_states, hidden_states = self.self_attn_residual_norm(
            hidden_states, attn_output, gate_msa, null_shift, null_scale
        )
        norm_hidden_states = norm_hidden_states.to(orig_dtype)
        hidden_states = hidden_states.to(orig_dtype)
        if text_kv is None:
            attn_output = self.attn2(
                norm_hidden_states, context=encoder_hidden_states, context_lens=None
            )
        else:
            attn_output = self.attn2(
                norm_hidden_states,
                context=encoder_hidden_states,
                context_lens=None,
                context_kv=text_kv,
            )
        norm_hidden_states, hidden_states = self.cross_attn_residual_norm(
            hidden_states, attn_output, 1, c_shift_msa, c_scale_msa
        )
        norm_hidden_states = norm_hidden_states.to(orig_dtype)
        hidden_states = hidden_states.to(orig_dtype)
        ff_output = self.ffn(norm_hidden_states)
        if defer_ffn_residual:
            return hidden_states, (ff_output, c_gate_msa)
        return self.mlp_residual(ff_output, c_gate_msa, hidden_states).to(orig_dtype)

    @property
    def chains_ffn_residual(self) -> bool:
        """Whether the FFN residual (MulAdd) and the next norm1 run as one kernel with
        the same bits: both sides on their CUDA kernels"""
        return all(
            op._forward_method == op.forward_cuda
            for op in (self.mlp_residual, self.norm1, self.ffn_residual_norm1)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        freqs_cis: tuple[torch.Tensor, torch.Tensor],
        rope_cos_sin_cache: torch.Tensor | None = None,
        ffn_residual: tuple[torch.Tensor, torch.Tensor] | None = None,
        defer_ffn_residual: bool = False,
        text_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        complex_freqs: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """``ffn_residual`` is the previous block's (ff_output, gate), still to be added
        to ``hidden_states``; ``defer_ffn_residual`` hands this block's back the same way.
        ``text_kv`` is the cross-attention's projected (K, V) of ``encoder_hidden_states``."""
        if hidden_states.dim() == 4:
            hidden_states = hidden_states.squeeze(1)
        bs, seq_length, _ = hidden_states.shape
        orig_dtype = hidden_states.dtype
        if temb.dim() in (4, 5):
            slices = _wan_temb_table_slices(self.scale_shift_table, temb)
        else:
            slices = (self.scale_shift_table + temb.float()).chunk(6, dim=1)
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = slices

        assert shift_msa.dtype == torch.float32

        # 1. Self-attention
        if ffn_residual is None:
            norm_hidden_states = self.norm1(hidden_states, shift_msa, scale_msa)
        else:
            ff_output, ff_gate = ffn_residual
            norm_hidden_states, hidden_states = self.ffn_residual_norm1(
                hidden_states, ff_output, ff_gate, shift_msa, scale_msa
            )
        attn_output = (
            self._forward_rocm_fused_mha_sdma(norm_hidden_states, freqs_cis)
            if current_platform.is_rocm()
            else None
        )
        attn_projected = attn_output is not None
        if not attn_projected:
            query, key, value = self._project_qkv(norm_hidden_states)
            attn_output = self._attend_qk_filled(query, key, value, rope_cos_sin_cache)
            if attn_output is None:
                attn_output = self._self_attention(
                    query,
                    key,
                    value,
                    freqs_cis,
                    rope_cos_sin_cache,
                    complex_freqs=complex_freqs,
                )
            attn_output = attn_output.flatten(2)
        return self._cross_and_ffn(
            hidden_states,
            attn_output,
            encoder_hidden_states,
            gate_msa,
            c_shift_msa,
            c_scale_msa,
            c_gate_msa,
            orig_dtype,
            defer_ffn_residual,
            text_kv,
            attn_projected=attn_projected,
        )

    def _self_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        freqs_cis: tuple[torch.Tensor, torch.Tensor],
        rope_cos_sin_cache: torch.Tensor | None,
        *,
        complex_freqs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query, key, value, roped = self._norm_qk(
            query, key, value, self.local_num_heads, rope_cos_sin_cache
        )

        # Apply rotary embeddings
        cos, sin = freqs_cis
        if roped:
            pass
        elif USE_AITER:
            query_shape = query.shape
            key_shape = key.shape
            num_tokens = query.shape[:-2].numel()
            q_sbhd = query.view(num_tokens, 1, query_shape[-2], query_shape[-1])
            k_sbhd = key.view(num_tokens, 1, key_shape[-2], key_shape[-1])
            cos_sbhd = cos.contiguous().view(num_tokens, 1, 1, -1)
            sin_sbhd = sin.contiguous().view(num_tokens, 1, 1, -1)
            rope_cached_2c_fwd_inplace(
                q_sbhd,
                k_sbhd,
                cos_sbhd,
                sin_sbhd,
                1,  # GPTJ rotate style
                True,  # reuse_freqs_front_part
                False,  # nope_first
            )
            query = q_sbhd.view(query_shape)
            key = k_sbhd.view(key_shape)
        else:
            query, key = self.rotary_emb(
                query=query,
                key=key,
                complex_freqs=complex_freqs,
                cos=cos,
                sin=sin,
                cos_sin_cache=rope_cos_sin_cache,
            )

        return self.attn1(query, key, value)


class WanTransformerBlock_VSA(nn.Module):
    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        qk_norm: str = "rms_norm_across_heads",
        cross_attn_norm: bool = False,
        eps: float = 1e-6,
        added_kv_proj_dim: int | None = None,
        supported_attention_backends: set[AttentionBackendEnum] | None = None,
        prefix: str = "",
        attention_type: str = "original",
        sla_topk: float = 0.0,
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()

        # 1. Self-attention
        self.norm1 = LayerNormScaleShift(
            dim,
            eps=eps,
            elementwise_affine=False,
            dtype=torch.float32,
        )
        self.to_q = ColumnParallelLinear(
            dim,
            dim,
            bias=True,
            gather_output=True,
            quant_config=quant_config,
            prefix=add_prefix("to_q", prefix),
        )
        self.to_k = ColumnParallelLinear(
            dim,
            dim,
            bias=True,
            gather_output=True,
            quant_config=quant_config,
            prefix=add_prefix("to_k", prefix),
        )
        self.to_v = ColumnParallelLinear(
            dim,
            dim,
            bias=True,
            gather_output=True,
            quant_config=quant_config,
            prefix=add_prefix("to_v", prefix),
        )
        self.to_gate_compress = ColumnParallelLinear(
            dim,
            dim,
            bias=True,
            gather_output=True,
            quant_config=quant_config,
            prefix=add_prefix("attn1.to_gate_compress", prefix),
        )

        self.to_out = ColumnParallelLinear(
            dim,
            dim,
            bias=True,
            gather_output=True,
            quant_config=quant_config,
            prefix=add_prefix("to_out", prefix),
        )
        self.attn1 = UlyssesAttention_VSA(
            num_heads=num_heads,
            head_size=dim // num_heads,
            causal=False,
            supported_attention_backends=supported_attention_backends,
            prefix=add_prefix("attn1", prefix),
            quant_config=quant_config,
        )
        self.hidden_dim = dim
        self.num_attention_heads = num_heads
        dim_head = dim // num_heads
        if qk_norm == "rms_norm":
            self.norm_q = RMSNorm(dim_head, eps=eps)
            self.norm_k = RMSNorm(dim_head, eps=eps)
        elif qk_norm == "rms_norm_across_heads":
            # LTX applies qk norm across all heads
            self.norm_q = RMSNorm(dim, eps=eps)
            self.norm_k = RMSNorm(dim, eps=eps)
        else:
            logger.error("QK Norm type not supported")
            raise Exception
        assert cross_attn_norm is True
        self.self_attn_residual_norm = ScaleResidualLayerNormScaleShift(
            dim,
            eps=eps,
            elementwise_affine=True,
            dtype=torch.float32,
        )

        self.rotary_emb = RotaryEmbedding(
            head_size=dim_head,
            rotary_dim=dim_head,
            is_neox_style=False,
            use_precomputed_cache=False,
        )
        # 2. Cross-attention
        cross_attn_backends = {
            b for b in supported_attention_backends if not b.is_sparse
        }
        if added_kv_proj_dim is not None:
            # I2V
            self.attn2 = WanI2VCrossAttention(
                dim,
                num_heads,
                qk_norm=qk_norm,
                eps=eps,
                prefix=add_prefix("attn2", prefix),
                supported_attention_backends=cross_attn_backends,
                quant_config=quant_config,
            )
        else:
            # T2V
            self.attn2 = WanT2VCrossAttention(
                dim,
                num_heads,
                qk_norm=qk_norm,
                eps=eps,
                prefix=add_prefix("attn2", prefix),
                supported_attention_backends=cross_attn_backends,
                quant_config=quant_config,
            )
        self.cross_attn_residual_norm = ScaleResidualLayerNormScaleShift(
            dim,
            eps=eps,
            elementwise_affine=False,
            dtype=torch.float32,
        )

        # 3. Feed-forward
        self.ffn = _WanGELUMLP(
            dim,
            ffn_dim,
            prefix=add_prefix("ffn", prefix),
            quant_config=quant_config,
        )
        self.mlp_residual = MulAdd()

        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        freqs_cis: tuple[torch.Tensor, torch.Tensor],
        rope_cos_sin_cache: torch.Tensor | None = None,
        *,
        complex_freqs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if hidden_states.dim() == 4:
            hidden_states = hidden_states.squeeze(1)
        bs, seq_length, _ = hidden_states.shape
        orig_dtype = hidden_states.dtype
        # assert orig_dtype != torch.float32
        e = self.scale_shift_table + temb.float()
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = e.chunk(
            6, dim=1
        )
        assert shift_msa.dtype == torch.float32

        # 1. Self-attention
        norm_hidden_states = self.norm1(hidden_states, shift_msa, scale_msa)
        query, _ = self.to_q(norm_hidden_states)
        key, _ = self.to_k(norm_hidden_states)
        value, _ = self.to_v(norm_hidden_states)
        gate_compress, _ = self.to_gate_compress(norm_hidden_states)

        if self.norm_q is not None:
            query = self.norm_q(query)
        if self.norm_k is not None:
            key = self.norm_k(key)

        query = query.squeeze(1).unflatten(2, (self.num_attention_heads, -1))
        key = key.squeeze(1).unflatten(2, (self.num_attention_heads, -1))
        value = value.squeeze(1).unflatten(2, (self.num_attention_heads, -1))
        gate_compress = gate_compress.squeeze(1).unflatten(
            2, (self.num_attention_heads, -1)
        )

        # Apply rotary embeddings
        cos, sin = freqs_cis
        if USE_AITER:
            query_shape = query.shape
            key_shape = key.shape
            num_tokens = query.shape[:-2].numel()
            q_sbhd = query.view(num_tokens, 1, query_shape[-2], query_shape[-1])
            k_sbhd = key.view(num_tokens, 1, key_shape[-2], key_shape[-1])
            cos_sbhd = cos.contiguous().view(num_tokens, 1, 1, -1)
            sin_sbhd = sin.contiguous().view(num_tokens, 1, 1, -1)
            rope_cached_2c_fwd_inplace(
                q_sbhd,
                k_sbhd,
                cos_sbhd,
                sin_sbhd,
                1,  # GPTJ rotate style
                True,  # reuse_freqs_front_part
                False,  # nope_first
            )
            query = q_sbhd.view(query_shape)
            key = k_sbhd.view(key_shape)
        else:
            query, key = self.rotary_emb(
                query=query,
                key=key,
                complex_freqs=complex_freqs,
                cos=cos,
                sin=sin,
                cos_sin_cache=rope_cos_sin_cache,
            )

        attn_output = self.attn1(query, key, value, gate_compress=gate_compress)
        attn_output = attn_output.flatten(2)
        attn_output, _ = self.to_out(attn_output)
        attn_output = attn_output.squeeze(1)

        null_shift = null_scale = torch.zeros((1,), device=hidden_states.device)
        norm_hidden_states, hidden_states = self.self_attn_residual_norm(
            hidden_states, attn_output, gate_msa, null_shift, null_scale
        )
        norm_hidden_states, hidden_states = (
            norm_hidden_states.to(orig_dtype),
            hidden_states.to(orig_dtype),
        )

        # 2. Cross-attention
        attn_output = self.attn2(
            norm_hidden_states, context=encoder_hidden_states, context_lens=None
        )
        norm_hidden_states, hidden_states = self.cross_attn_residual_norm(
            hidden_states, attn_output, 1, c_shift_msa, c_scale_msa
        )
        norm_hidden_states, hidden_states = (
            norm_hidden_states.to(orig_dtype),
            hidden_states.to(orig_dtype),
        )

        # 3. Feed-forward
        ff_output = self.ffn(norm_hidden_states)
        hidden_states = self.mlp_residual(ff_output, c_gate_msa, hidden_states)
        hidden_states = hidden_states.to(orig_dtype)

        return hidden_states


# DENOISING_LOOP_STATE entry of the text K/V (WanTransformer3DModel._text_kvs)
_TEXT_KV_STATE = "wan_text_kv"


class WanTransformer3DModel(CachableDiT, LayerwiseOffloadableModuleMixin):
    _fsdp_shard_conditions = [is_block]
    _compile_conditions = [is_block]
    _pp_layers = "blocks"
    param_names_mapping = WanVideoConfig().param_names_mapping
    reverse_param_names_mapping = WanVideoConfig().reverse_param_names_mapping
    lora_param_names_mapping = WanVideoConfig().lora_param_names_mapping

    def __init__(
        self,
        config: WanVideoConfig,
        hf_config: dict[str, Any],
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__(config=config, hf_config=hf_config)

        inner_dim = config.num_attention_heads * config.attention_head_dim
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.in_channels = config.in_channels
        self.out_channels = config.out_channels
        self.num_channels_latents = config.num_channels_latents
        self.patch_size = config.patch_size
        self.text_len = config.text_len

        # 1. Patch & position embedding
        self.patch_embedding = PatchEmbed(
            in_chans=config.in_channels,
            embed_dim=inner_dim,
            patch_size=config.patch_size,
            flatten=False,
        )

        # 2. Condition embeddings
        self.condition_embedder = WanTimeTextImageEmbedding(
            dim=inner_dim,
            time_freq_dim=config.freq_dim,
            text_embed_dim=config.text_dim,
            image_embed_dim=config.image_dim,
        )

        # 3. Transformer blocks
        self.blocks = nn.ModuleList(
            [
                self._make_block(index=i, config=config, quant_config=quant_config)
                for i in range(config.num_layers)
            ]
        )

        # 4. Output norm & projection
        self.norm_out = LayerNormScaleShift(
            inner_dim,
            eps=config.eps,
            elementwise_affine=False,
            dtype=torch.float32,
            # norm_out is shared with the VSA block, which has not been validated
            # with FlyDSL; keep its previous default until that path is tested.
            rocm_flydsl_high_only=(
                (get_global_server_args().attention_backend or "").lower()
                != "video_sparse_attn"
            ),
        )
        self.proj_out = ColumnParallelLinear(
            inner_dim,
            config.out_channels * math.prod(config.patch_size),
            bias=True,
            gather_output=True,
            prefix="proj_out",
            quant_config=quant_config,
        )
        self.scale_shift_table = nn.Parameter(
            torch.randn(1, 2, inner_dim) / inner_dim**0.5
        )

        # For type checking

        self.cnt = 0
        self.__post_init__()

        # misc
        self.sp_size = get_sp_world_size()

        # Get rotary embeddings
        d = self.hidden_size // self.num_attention_heads
        self.rope_dim_list = [d - 4 * (d // 6), 2 * (d // 6), 2 * (d // 6)]

        self.rotary_emb = NDRotaryEmbedding(
            rope_dim_list=self.rope_dim_list,
            rope_theta=10000,
            dtype=(
                torch.float64
                if current_platform.is_float64_supported()
                else torch.float32
            ),
        )

        self.layer_names = ["blocks"]

    def _can_cache_text_kvs(self, req, source: object) -> bool:
        projections = (ColumnParallelLinear, ColumnParallelLinearWithLoRA)
        return (
            req is not None
            and isinstance(source, torch.Tensor)
            and not self.layerwise_offload_managers
            and not torch.compiler.is_compiling()
            and self._plain_blocks()
            and all(
                type(block.attn2) is WanT2VCrossAttention
                and type(block.attn2.to_k) in projections
                and type(block.attn2.to_v) in projections
                for block in self.blocks
            )
        )

    def _lookup_cached_text_state(
        self, source: object, device: torch.device, orig_dtype: torch.dtype
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]] | None:
        req = get_forward_context().forward_batch
        if not WanTransformer3DModel._can_cache_text_kvs(self, req, source):
            return None
        loop_state = req.extra.get(DENOISING_LOOP_STATE)
        if not loop_state:
            return None
        cached = loop_state.get(_TEXT_KV_STATE)
        if not cached:
            return None
        key = (id(self), id(source), req.runtime_lora_scale)
        entry = cached.get(key)
        if (
            entry is not None
            and len(entry) == 3
            and entry[0] is source
            and entry[1].device == device
            and entry[1].dtype == orig_dtype
            and entry[2]
            and entry[2][0][0].device == device
        ):
            if not is_device_stream_capturing(device):
                cached.pop(key)
                cached[key] = entry
            return entry[1], entry[2]
        return None

    def _text_kvs(
        self, source: torch.Tensor, context: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
        """Every block's cross-attention (K, V) of ``context``, the embedding of ``source``.

        The denoising stage hands the same prompt tensor to every step of a loop, so the
        embedded context and K/V are projected once per (model, prompt tensor, LoRA scale)
        and kept in the request's DENOISING_LOOP_STATE, which the stage drops when the loop
        ends; the module holds none of them. Holding the tensor keeps its id from being
        reused while cached. Pre-populated cache hits are also returned during CUDA graph
        capture without mutating the cache.
        """
        req = get_forward_context().forward_batch
        if not WanTransformer3DModel._can_cache_text_kvs(self, req, source):
            return None
        capturing = is_device_stream_capturing(context.device)
        loop_state = req.extra.get(DENOISING_LOOP_STATE)
        cached = loop_state.get(_TEXT_KV_STATE) if loop_state else None
        key = (id(self), id(source), req.runtime_lora_scale)
        if cached is not None:
            entry = cached.get(key)
            if entry is not None and entry[0] is source and len(entry) in (2, 3):
                cached_kvs = entry[-1]
                if cached_kvs and cached_kvs[0][0].device == context.device:
                    if not capturing:
                        cached.pop(key)
                        cached[key] = entry
                    return cached_kvs
        if capturing:
            return None
        cached = req.extra.setdefault(DENOISING_LOOP_STATE, {}).setdefault(
            _TEXT_KV_STATE, {}
        )
        # the other expert is done with its K/V; keep this model's other CFG branch
        mine = [k for k in cached if k[0] == id(self)]
        for stale in [k for k in cached if k[0] != id(self)] + mine[:-1]:
            del cached[stale]
        kvs = [block.attn2.project_context_kv(context) for block in self.blocks]
        cached[key] = (source, context, kvs)
        return kvs

    def _plain_blocks(self) -> bool:
        # plain Wan blocks in a plain list: no cache adapter or block hook replaced them
        return type(self.blocks) is nn.ModuleList and all(
            type(block) is WanTransformerBlock and "forward" not in vars(block)
            for block in self.blocks
        )

    def _chains_ffn_residuals(self) -> bool:
        return (
            len(self.blocks) > 1
            and self._plain_blocks()
            and all(block.chains_ffn_residual for block in self.blocks)
        )

    def post_load_weights(self) -> None:
        super().post_load_weights()
        for block in self.blocks:
            if isinstance(block, WanTransformerBlock):
                block.fuse_qkv_weights()
        # A quantized to_q may hold no ``weight`` (GGUF registers ``qweight``).
        fused = sum(
            isinstance(block, WanTransformerBlock)
            and block.qkv_fusable
            and block._has_fused_qkv(block.to_q.weight.device)
            for block in self.blocks
        )
        logger.info(
            "Fused q/k/v projection weights in %d/%d blocks", fused, len(self.blocks)
        )
        if current_platform.is_rocm():
            try:
                import os as _os

                from sglang.multimodal_gen.runtime.distributed.parallel_state import (
                    get_ring_parallel_world_size,
                    get_ulysses_parallel_world_size,
                )
                from sglang.multimodal_gen.runtime.platforms.aiter import (
                    USE_AITER_GFX95,
                )

                uws = get_ulysses_parallel_world_size()
                if USE_AITER_GFX95 and uws > 1 and get_ring_parallel_world_size() == 1:
                    n_heads = self.config.num_attention_heads
                    if n_heads % uws == 0:
                        hl = n_heads // uws
                        q_attn = bool(
                            _os.getenv("SGLANG_ROCM_MHA_V4_FP8_MODE", "").strip()
                        )
                        gs_map = {
                            (4, 10): (2, 6, 2) if q_attn else (1, 8, 1),
                            (2, 20): (4, 12, 4),
                        }
                        gs = gs_map.get((uws, hl))
                        if gs is not None:
                            prepped = sum(
                                isinstance(b, WanTransformerBlock)
                                and b.prepare_rocm_fused_mha_weights(uws, gs)
                                is not None
                                for b in self.blocks
                            )
                            if prepped:
                                logger.info(
                                    "Pre-warmed ROCm Wan 3-group fused-MHA weights (%s) in %d/%d blocks",
                                    gs,
                                    prepped,
                                    len(self.blocks),
                                )
            except Exception as exc:
                logger.debug("ROCm Wan fused-MHA pre-warm skipped: %s", exc)

    def _make_block(
        self,
        *,
        index: int,
        config: WanVideoConfig,
        quant_config: QuantizationConfig | None,
    ) -> nn.Module:
        """Block factory; subclasses override it to substitute their block class."""
        attn_backend = get_global_server_args().attention_backend
        transformer_block = (
            WanTransformerBlock_VSA
            if (attn_backend and attn_backend.lower() == "video_sparse_attn")
            else WanTransformerBlock
        )
        return transformer_block(
            config.num_attention_heads * config.attention_head_dim,
            config.ffn_dim,
            config.num_attention_heads,
            config.qk_norm,
            config.cross_attn_norm,
            config.eps,
            config.added_kv_proj_dim,
            self._supported_attention_backends
            | {AttentionBackendEnum.VIDEO_SPARSE_ATTN},
            prefix=f"blocks.{index}",
            attention_type=config.attention_type,
            sla_topk=config.sla_topk,
            quant_config=quant_config,
        )

    @lru_cache(maxsize=1)
    def _compute_rope_for_sequence_shard(
        self,
        local_len: int,
        rank: int,
        frame_stride_local: int,
        width_local: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.rotary_emb.forward_3d_sequence_shard(
            local_len, rank, frame_stride_local, width_local, device
        )

    def _derived_rope_tensors(
        self,
        freqs_cos: torch.Tensor | None,
        freqs_sin: torch.Tensor | None,
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor] | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Cache derived RoPE views (complex_freqs, rope_cos_sin_cache) across steps."""
        if freqs_cos is None or freqs_sin is None:
            return None, None, None
        cache = self.__dict__.setdefault("_rope_derived_cache", {})
        key = (
            freqs_cos.data_ptr(),
            freqs_sin.data_ptr(),
            freqs_cos.shape,
            freqs_cos.device,
            _is_cuda,
        )
        entry = cache.get(key)
        if entry is not None and entry[0] is freqs_cos and entry[1] is freqs_sin:
            return entry[2], entry[3], entry[4]
        cos_f = freqs_cos.float()
        sin_f = freqs_sin.float()
        freqs_cis = (cos_f, sin_f)
        complex_freqs = torch.complex(cos_f, sin_f).unsqueeze(-2)
        rope_cos_sin_cache = (
            torch.cat([cos_f.contiguous(), sin_f.contiguous()], dim=-1)
            if _is_cuda
            else None
        )
        if not is_device_stream_capturing(freqs_cos.device):
            if len(cache) >= 2:
                cache.pop(next(iter(cache)))
            cache[key] = (
                freqs_cos,
                freqs_sin,
                freqs_cis,
                complex_freqs,
                rope_cos_sin_cache,
            )
        return freqs_cis, complex_freqs, rope_cos_sin_cache

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | list[torch.Tensor],
        timestep: torch.LongTensor,
        encoder_hidden_states_image: torch.Tensor | list[torch.Tensor] | None = None,
        guidance=None,
        **kwargs,
    ) -> torch.Tensor:
        text_source = encoder_hidden_states
        forward_batch = get_forward_context().forward_batch
        if forward_batch is not None:
            sequence_shard_enabled = (
                forward_batch.enable_sequence_shard and self.sp_size > 1
            )
        else:
            sequence_shard_enabled = False
        self.enable_teacache = (
            forward_batch is not None and forward_batch.enable_teacache
        )
        enable_spectrum = forward_batch is not None and forward_batch.enable_spectrum

        orig_dtype = hidden_states.dtype
        if not isinstance(encoder_hidden_states, torch.Tensor):
            encoder_hidden_states = encoder_hidden_states[0]
        if (
            isinstance(encoder_hidden_states_image, list)
            and len(encoder_hidden_states_image) > 0
        ):
            encoder_hidden_states_image = encoder_hidden_states_image[0]
        else:
            encoder_hidden_states_image = None

        batch_size, num_channels, num_frames, height, width = hidden_states.shape

        p_t, p_h, p_w = self.patch_size
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p_h
        post_patch_width = width // p_w

        rope_cos_sin_cache = None
        if not sequence_shard_enabled:
            # The rotary embedding layer correctly handles SP offsets internally.
            freqs_cos, freqs_sin = self.rotary_emb.forward_from_grid(
                (
                    post_patch_num_frames * self.sp_size,
                    post_patch_height,
                    post_patch_width,
                ),
                shard_dim=0,
                start_frame=0,
                device=hidden_states.device,
            )
            assert freqs_cos.dtype == torch.float32
            assert freqs_cos.device == hidden_states.device
            freqs_cis, complex_freqs, rope_cos_sin_cache = self._derived_rope_tensors(
                freqs_cos, freqs_sin
            )

        # token-major straight from the patchify GEMM, no [B, C, T, H, W] round trip
        hidden_states = self.patch_embedding(hidden_states, tokens=True).contiguous()

        # shape is [B, T' * H' * W', C]
        seq_len_orig = hidden_states.shape[1]
        seq_shard_pad = 0
        if sequence_shard_enabled:
            if seq_len_orig % self.sp_size != 0:
                seq_shard_pad = self.sp_size - (seq_len_orig % self.sp_size)
                pad = torch.zeros(
                    (batch_size, seq_shard_pad, hidden_states.shape[2]),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
                hidden_states = torch.cat([hidden_states, pad], dim=1)
            sp_rank = get_sp_group().rank_in_group
            local_seq_len = hidden_states.shape[1] // self.sp_size
            hidden_states = hidden_states.view(
                batch_size, self.sp_size, local_seq_len, hidden_states.shape[2]
            )
            hidden_states = hidden_states[:, sp_rank, :, :]

            frame_stride = post_patch_height * post_patch_width
            freqs_cos, freqs_sin = self._compute_rope_for_sequence_shard(
                local_seq_len,
                sp_rank,
                frame_stride,
                post_patch_width,
                hidden_states.device,
            )
            freqs_cis, complex_freqs, rope_cos_sin_cache = self._derived_rope_tensors(
                freqs_cos, freqs_sin
            )

        # timestep shape: batch_size, or batch_size, seq_len (wan 2.2 ti2v)
        if timestep.dim() == 2:
            # ti2v
            ts_seq_len = timestep.shape[1]
            timestep = timestep.flatten()  # batch_size * seq_len
        else:
            ts_seq_len = None

        can_skip_text_embed = (
            encoder_hidden_states_image is None
            and type(self.condition_embedder) is WanTimeTextImageEmbedding
            and type(self.condition_embedder.text_embedder) is MLP
            and type(self.condition_embedder.text_embedder.fc_in)
            is ColumnParallelLinear
            and type(self.condition_embedder.text_embedder.fc_out) is RowParallelLinear
            and not self.condition_embedder._forward_pre_hooks
            and not self.condition_embedder._forward_hooks
            and not self.condition_embedder.text_embedder._forward_pre_hooks
            and not self.condition_embedder.text_embedder._forward_hooks
            and not any(b._forward_pre_hooks or b._forward_hooks for b in self.blocks)
            and not self.enable_teacache
            and not enable_spectrum
        )
        cached_text = (
            self._lookup_cached_text_state(
                text_source, hidden_states.device, orig_dtype
            )
            if can_skip_text_embed
            else None
        )
        if cached_text is not None:
            encoder_hidden_states, text_kvs = cached_text
            temb = self.condition_embedder.time_embedder(timestep, ts_seq_len)
            timestep_proj = self.condition_embedder.time_modulation(temb)
        else:
            (
                temb,
                timestep_proj,
                encoder_hidden_states,
                encoder_hidden_states_image,
            ) = self.condition_embedder(
                timestep,
                encoder_hidden_states,
                encoder_hidden_states_image,
                timestep_seq_len=ts_seq_len,
            )
            text_kvs = None
        if ts_seq_len is not None:
            # batch_size, seq_len, 6, inner_dim
            timestep_proj = timestep_proj.unflatten(2, (6, -1))
        else:
            # batch_size, 6, inner_dim
            timestep_proj = timestep_proj.unflatten(1, (6, -1))

        if sequence_shard_enabled and ts_seq_len is not None:
            if seq_shard_pad > 0:
                pad = torch.zeros(
                    (
                        batch_size,
                        seq_shard_pad,
                        timestep_proj.shape[2],
                        timestep_proj.shape[3],
                    ),
                    dtype=timestep_proj.dtype,
                    device=timestep_proj.device,
                )
                timestep_proj = torch.cat([timestep_proj, pad], dim=1)
            timestep_proj = timestep_proj.view(
                batch_size,
                self.sp_size,
                local_seq_len,
                timestep_proj.shape[2],
                timestep_proj.shape[3],
            )
            timestep_proj = timestep_proj[:, sp_rank, :, :, :]

        if encoder_hidden_states_image is not None:
            encoder_hidden_states = torch.concat(
                [encoder_hidden_states_image, encoder_hidden_states], dim=1
            )

        encoder_hidden_states = (
            encoder_hidden_states.to(orig_dtype)
            if not current_platform.is_amp_supported()
            else encoder_hidden_states
        )  # cast to orig_dtype if amp is not supported

        assert encoder_hidden_states.dtype == orig_dtype

        # 4. Transformer blocks
        run_transformer_blocks = self.begin_spectrum_step()
        should_skip_forward = self.should_skip_forward_for_cached_states(
            timestep_proj=timestep_proj, temb=temb
        )

        if enable_spectrum and not run_transformer_blocks:
            hidden_states = self.spectrum_predict_features(hidden_states)
        elif should_skip_forward:
            hidden_states = self.retrieve_cached_states(hidden_states)
        else:
            # if teacache is enabled, we need to cache the original hidden states
            if self.enable_teacache:
                original_hidden_states = hidden_states.clone()

            # cast once for every block's fp32 add (the TI2V table stays bf16)
            if timestep_proj.dim() == 3:
                timestep_proj = timestep_proj.float()
            elif (
                _is_cuda
                and timestep_proj.is_cuda
                and timestep_proj.dtype == torch.bfloat16
                and self.sp_size == 1
                and post_patch_num_frames > 0
                and timestep_proj.shape[1] == seq_len_orig
                and post_patch_height * post_patch_width > 1
                and not torch.is_grad_enabled()
                and not torch.compiler.is_compiling()
                and not is_in_breakable_cuda_graph()
                and not is_device_stream_capturing(timestep_proj.device)
                and not self.layerwise_offload_managers
                and self._plain_blocks()
                and not any(
                    b._forward_pre_hooks or b._forward_hooks for b in self.blocks
                )
            ):
                # Preserve the projection GEMMs. Masked I2V timesteps can still use
                # per-frame modulation in every block after one exact comparison.
                timestep_proj = _framewise_temb(timestep_proj, post_patch_num_frames)
            if text_kvs is None:
                text_kvs = self._text_kvs(text_source, encoder_hidden_states)
            text_kv_kwargs = [
                {} if text_kvs is None else {"text_kv": kv}
                for kv in (text_kvs or [None] * len(self.blocks))
            ]
            if self._chains_ffn_residuals():
                # each block's FFN residual is added by the next block's norm1
                ffn_residual = None
                for block, kv_kwargs in zip(self.blocks[:-1], text_kv_kwargs):
                    hidden_states, ffn_residual = block(
                        hidden_states,
                        encoder_hidden_states,
                        timestep_proj,
                        freqs_cis,
                        rope_cos_sin_cache=rope_cos_sin_cache,
                        ffn_residual=ffn_residual,
                        defer_ffn_residual=True,
                        complex_freqs=complex_freqs,
                        **kv_kwargs,
                    )
                hidden_states = self.blocks[-1](
                    hidden_states,
                    encoder_hidden_states,
                    timestep_proj,
                    freqs_cis,
                    rope_cos_sin_cache=rope_cos_sin_cache,
                    ffn_residual=ffn_residual,
                    complex_freqs=complex_freqs,
                    **text_kv_kwargs[-1],
                )
            else:
                hidden_states = run_stage_blocks(
                    self,
                    self.blocks,
                    hidden_states,
                    lambda index, block, hidden: block(
                        hidden,
                        encoder_hidden_states,
                        timestep_proj,
                        freqs_cis,
                        rope_cos_sin_cache=rope_cos_sin_cache,
                        complex_freqs=complex_freqs,
                        **text_kv_kwargs[index],
                    ),
                )
            # if teacache is enabled, we need to cache the original hidden states
            if self.enable_teacache:
                self.maybe_cache_states(hidden_states, original_hidden_states)
            if enable_spectrum:
                self.spectrum_record_features(hidden_states)
        self.cnt += 1

        if sequence_shard_enabled:
            hidden_states = hidden_states.contiguous()
            hidden_states = sequence_model_parallel_all_gather(hidden_states, dim=1)
            if seq_shard_pad > 0:
                hidden_states = hidden_states[:, :seq_len_orig, :]

        return self._unpatchify(
            hidden_states,
            temb,
            (post_patch_num_frames, post_patch_height, post_patch_width),
        )

    def _unpatchify(
        self,
        hidden_states: torch.Tensor,
        timestep_embeddings: torch.Tensor,
        grid_size: tuple[int, int, int],
    ) -> torch.Tensor:
        """Output norm, projection and token-grid reconstruction for Wan variants."""
        if timestep_embeddings.dim() == 3:
            # batch_size, seq_len, inner_dim (wan 2.2 ti2v)
            shift, scale = (
                self.scale_shift_table.unsqueeze(0) + timestep_embeddings.unsqueeze(2)
            ).chunk(2, dim=2)
            shift = shift.squeeze(2)
            scale = scale.squeeze(2)
        else:
            # batch_size, inner_dim
            shift, scale = (
                self.scale_shift_table + timestep_embeddings.unsqueeze(1)
            ).chunk(2, dim=1)

        hidden_states = self.norm_out(hidden_states, shift, scale)
        hidden_states, _ = self.proj_out(hidden_states)

        hidden_states = hidden_states.reshape(
            hidden_states.shape[0], *grid_size, *self.patch_size, -1
        )
        hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
        output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

        return output

    def maybe_cache_states(
        self, hidden_states: torch.Tensor, original_hidden_states: torch.Tensor
    ) -> None:
        """Cache residual with CFG positive/negative separation."""
        residual = hidden_states.squeeze(0) - original_hidden_states
        if not self.is_cfg_negative:
            self.previous_residual = residual
        else:
            self.previous_residual_negative = residual

    def should_skip_forward_for_cached_states(self, **kwargs) -> bool:
        if not self.enable_teacache:
            return False
        ctx = self._get_teacache_context()
        if ctx is None:
            return False

        # Initialize Wan-specific parameters
        teacache_params = ctx.teacache_params
        use_ret_steps = teacache_params.use_ret_steps
        start_skipping, end_skipping = teacache_params.get_skip_step_range(
            ctx.num_inference_steps
        )

        # Count the window in denoising steps: the number of local forwards per
        # step varies with CFG parallel and CFG gating.
        is_boundary_step = not start_skipping <= ctx.current_timestep < end_skipping

        timestep_proj = kwargs["timestep_proj"]
        temb = kwargs["temb"]
        modulated_inp = timestep_proj if use_ret_steps else temb

        self.is_cfg_negative = ctx.is_cfg_negative

        # Use shared helper to compute cache decision
        should_calc = self._compute_teacache_decision(
            modulated_inp=modulated_inp,
            is_boundary_step=is_boundary_step,
            coefficients=ctx.coefficients,
            teacache_thresh=ctx.teacache_thresh,
        )

        return not should_calc

    def retrieve_cached_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Retrieve cached residual with CFG positive/negative separation."""
        if not self.is_cfg_negative:
            return hidden_states + self.previous_residual
        else:
            return hidden_states + self.previous_residual_negative


EntryClass = WanTransformer3DModel
