# SPDX-License-Identifier: Apache-2.0
"""Cosmos3 Omni transformer.

Dual-pathway DiT: an Understanding (UND) pathway runs causal self-attention
over the text tokens once and caches its K/V; a Generation (GEN) pathway
cross-attends from noisy visual tokens to that cache at every denoising step.
"""

import itertools
import math
from collections.abc import Iterable, Iterator, Sequence
from functools import cache, lru_cache
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.kernel_api_logging import wrap_method_with_debug_kernel_once
from sglang.kernels.ops.activation.activation import relu2
from sglang.kernels.ops.diffusion import (
    can_use_fused_inplace_qknorm_rope,
    fused_qknorm_rope_pack_kv,
)
from sglang.kernels.ops.gemm.sm120_bf16 import (
    Sm120Bf16Linear,
    Sm120Bf16SwiGLU,
    linear_bf16_quack,
)
from sglang.multimodal_gen.configs.models.dits.cosmos3video import Cosmos3VideoConfig
from sglang.multimodal_gen.configs.models.fsdp import is_module_list_entry_in
from sglang.multimodal_gen.runtime.cache.conditioning import cached_conditioning
from sglang.multimodal_gen.runtime.distributed import (
    get_local_torch_device,
    get_sp_group,
    get_sp_world_size,
    get_tp_world_size,
    sequence_model_parallel_all_gather,
)
from sglang.multimodal_gen.runtime.layers.activation import SiluAndMul
from sglang.multimodal_gen.runtime.layers.attention import USPAttention
from sglang.multimodal_gen.runtime.layers.layernorm import (
    RMSNorm,
    apply_qk_norm,
    apply_qk_norm_rope,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt.step_precision import (
    MODELOPT_FP8_QUANT_CONFIGS,
    StepMixedPrecisionController,
    install_step_mixed_precision,
    read_checkpoint_step_policy,
    resolve_step_policy,
)
from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
    Qwen3VLTextRotaryEmbedding,
)
from sglang.multimodal_gen.runtime.layers.visual_embedding import timestep_embedding
from sglang.multimodal_gen.runtime.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping
from sglang.multimodal_gen.runtime.managers.forward_context import (
    request_allows_lossless,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.base import CachableDiT
from sglang.multimodal_gen.runtime.models.dits.cosmos3_edge_sm100_ops import (
    can_use_sm100_quack_relu_sq,
    quack_linear_relu_sq,
)
from sglang.multimodal_gen.runtime.models.dits.cosmos3_sm100_ops import (
    can_use_cosmos3_sm100_quack_swiglu,
    can_use_cosmos3_sm100_ragged_qknorm_rope_pack,
    cosmos3_sm100_quack_swiglu,
    cosmos3_sm100_ragged_qknorm_rope_pack,
)
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.environ import envs
from sglang.srt.layers.utils.common import add_prefix

logger = init_logger(__name__)


def is_cosmos_layer(name: str, _module: object) -> bool:
    return is_module_list_entry_in(name, ("layers", "gen_layers"))


def _can_enable_t1_fused_qk_norm_rope(
    *,
    is_blackwell: bool,
    is_hopper: bool,
    is_sm121: bool,
    hidden_act: str,
    tp_size: int,
    sp_size: int,
    is_compiled: bool,
    hidden_size: int = 0,
    is_sm120: bool = False,
) -> bool:
    if is_compiled:
        return False
    if is_blackwell or is_sm120:
        return True
    if is_sm121:
        shape = (hidden_act, hidden_size)
        return (
            tp_size == 1 and sp_size == 1 and shape in (("relu2", 2048), ("silu", 4096))
        )
    if not is_hopper or sp_size != 1:
        return False
    if tp_size == 1:
        return hidden_act != "relu2" or hidden_size == 2048
    return tp_size == 2 and hidden_act == "silu" and hidden_size == 5120


def sequence_shard_padding(seq_len: int, world_size: int) -> int:
    """Tokens appended so a sequence splits evenly over ``world_size`` ranks."""
    if world_size <= 1:
        return 0
    return (-seq_len) % world_size


def shard_sequence(
    tensor: torch.Tensor, world_size: int, rank: int, *, dim: int, pad_last: bool
) -> torch.Tensor:
    """This rank's contiguous shard of ``tensor`` along ``dim``.

    The sequence is first padded to a multiple of ``world_size`` by repeating the
    last entry (``pad_last``, for positions) or with zeros (for tokens).
    """
    if world_size <= 1:
        return tensor
    pad = sequence_shard_padding(tensor.shape[dim], world_size)
    if pad:
        tail = tensor.narrow(dim, tensor.shape[dim] - 1, 1)
        filler = tail.expand(*[pad if i == dim else -1 for i in range(tensor.ndim)])
        if not pad_last:
            filler = torch.zeros_like(filler)
        tensor = torch.cat([tensor, filler], dim=dim)
    local = tensor.shape[dim] // world_size
    return tensor.narrow(dim, rank * local, local).contiguous()


# -----------------------------------------------------------------------------
# mRoPE position ID computation (Qwen3VL-style)
# -----------------------------------------------------------------------------


def compute_mrope_position_ids_text(
    num_tokens: int,
    temporal_offset: int,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    """Generate 3D mRoPE position IDs for text tokens.

    Text tokens: all three axes (T, H, W) share the same monotonically
    increasing position IDs: (0,0,0), (1,1,1), (2,2,2), ...

    Returns:
        (position_ids [3, num_tokens], next_temporal_offset)
    """
    ids = torch.arange(num_tokens, dtype=torch.long, device=device) + temporal_offset
    mrope_ids = ids.unsqueeze(0).expand(3, -1).contiguous()
    return mrope_ids, temporal_offset + num_tokens


def compute_mrope_position_ids_vision(
    grid_t: int,
    grid_h: int,
    grid_w: int,
    temporal_offset: int | float,
    device: torch.device,
    fps: float | None = None,
    base_fps: float = 24.0,
    temporal_compression_factor: int = 4,
    base_temporal_compression_factor: int | None = None,
    start_frame_offset: int = 0,
    temporal_position_period: int | None = None,
) -> tuple[torch.Tensor, int | float]:
    """Generate 3D mRoPE position IDs for vision tokens.

    Creates a (T, H, W) position grid. Spatial indices reset to 0
    per vision segment (Qwen3VL-style).
    Flattened in T-major order.

    When the token rate (``temporal_compression_factor``) differs from the
    base-fps rate (``base_temporal_compression_factor``), the two no longer
    cancel: action tokens run at frame rate (factor 1) while their temporal
    positions are scaled by the video factor. ``base_temporal_compression_factor``
    defaults to ``temporal_compression_factor`` so vision/sound are unchanged.

    Returns:
        (position_ids [3, grid_t * grid_h * grid_w], next_temporal_offset)
    """
    if temporal_position_period is not None and temporal_position_period <= 0:
        raise ValueError(
            "Cosmos3 temporal_position_period must be positive, "
            f"got {temporal_position_period}."
        )
    fps_modulation = fps is not None and grid_t > 1

    if fps_modulation:
        tps = fps / temporal_compression_factor
        effective_base_tcf = (
            base_temporal_compression_factor
            if base_temporal_compression_factor is not None
            else temporal_compression_factor
        )
        base_tps = base_fps / effective_base_tcf
        frame_indices = torch.arange(grid_t, dtype=torch.float32, device=device)
        if temporal_position_period is not None:
            # Camera-major multiview packing: frame indexes wrap per view so
            # matching frames of every camera share one temporal coordinate.
            frame_indices = frame_indices.remainder(temporal_position_period)
        t_index = (
            ((frame_indices + start_frame_offset) / tps * base_tps + temporal_offset)
            .view(-1, 1)
            .expand(-1, grid_h * grid_w)
            .flatten()
        )
    else:
        frame_indices = torch.arange(grid_t, dtype=torch.long, device=device)
        if temporal_position_period is not None:
            frame_indices = frame_indices.remainder(temporal_position_period)
        t_index = (
            frame_indices.view(-1, 1).expand(-1, grid_h * grid_w).flatten()
            + int(temporal_offset)
            + start_frame_offset
        )

    h_index = (
        torch.arange(grid_h, dtype=torch.long, device=device)
        .view(1, -1, 1)
        .expand(grid_t, -1, grid_w)
        .flatten()
    )
    w_index = (
        torch.arange(grid_w, dtype=torch.long, device=device)
        .view(1, 1, -1)
        .expand(grid_t, grid_h, -1)
        .flatten()
    )

    if fps_modulation:
        mrope_ids = torch.stack(
            [t_index, h_index.to(torch.float32), w_index.to(torch.float32)], dim=0
        )
    else:
        mrope_ids = torch.stack([t_index, h_index, w_index], dim=0)

    next_offset = math.ceil(mrope_ids.max().item()) + 1
    return mrope_ids, next_offset


def compute_mrope_position_ids_sound(
    grid_t: int,
    temporal_offset: int | float,
    sound_latent_fps: float,
    device: torch.device,
    base_fps: float = 24.0,
    temporal_compression_factor_sound: int = 1,
) -> tuple[torch.Tensor, int | float]:
    """mRoPE position IDs for sound tokens: a (T, 1, 1) grid."""
    return compute_mrope_position_ids_vision(
        grid_t=grid_t,
        grid_h=1,
        grid_w=1,
        temporal_offset=temporal_offset,
        device=device,
        fps=sound_latent_fps,
        base_fps=base_fps,
        temporal_compression_factor=temporal_compression_factor_sound,
    )


def compute_mrope_position_ids_action(
    grid_t: int,
    temporal_offset: int | float,
    action_fps: float | None,
    device: torch.device,
    base_fps: float = 24.0,
    base_temporal_compression_factor: int = 4,
    start_frame_offset: int = 1,
) -> tuple[torch.Tensor, int | float]:
    """mRoPE position IDs for action tokens: a (T, 1, 1) grid.

    Action tokens run at frame rate (``temporal_compression_factor=1``) but
    their positions are scaled by the video's ``base_temporal_compression_factor``
    so they share the video's temporal coordinate frame. ``start_frame_offset=1``
    (default) shifts them one frame ahead so they align with the video frame
    they condition on.
    """
    return compute_mrope_position_ids_vision(
        grid_t=grid_t,
        grid_h=1,
        grid_w=1,
        temporal_offset=temporal_offset,
        device=device,
        fps=action_fps,
        base_fps=base_fps,
        temporal_compression_factor=1,
        base_temporal_compression_factor=base_temporal_compression_factor,
        start_frame_offset=start_frame_offset,
    )


# -----------------------------------------------------------------------------
# Qwen3-style RoPE functions
# -----------------------------------------------------------------------------


def _apply_qwen3_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    head_dim: int,
    cos_sin_cache: torch.Tensor,
    rope_cache_positions: torch.Tensor,
    *,
    round_norm_before_rope: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    return apply_qk_norm_rope(
        q=q,
        k=k,
        q_norm=q_norm,
        k_norm=k_norm,
        head_dim=head_dim,
        cos_sin_cache=cos_sin_cache,
        is_neox=True,
        positions=rope_cache_positions,
        allow_strided_qk=True,
        round_norm_before_rope=round_norm_before_rope,
    )


# Also writes K/V into one packed buffer in the same launch, which
# apply_qk_norm_rope cannot.
def _apply_qwen3_qk_norm_rope_pack_kv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    head_dim: int,
    cos_sin_cache: torch.Tensor,
    rope_cache_positions: torch.Tensor,
    *,
    round_norm_before_rope: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, suffix_tokens, _, _ = q.shape
    prefix_tokens = k_prefix.shape[1]
    packed_kv = torch.empty(
        2,
        batch_size,
        prefix_tokens + suffix_tokens,
        k.shape[2],
        head_dim,
        dtype=q.dtype,
        device=q.device,
    )
    fused_qknorm_rope_pack_kv(
        q,
        k,
        v,
        k_prefix,
        v_prefix,
        packed_kv,
        q_norm.weight,
        k_norm.weight,
        cos_sin_cache,
        rope_cache_positions,
        is_neox=True,
        eps=q_norm.variance_epsilon,
        head_dim=head_dim,
        rope_dim=cos_sin_cache.shape[-1],
        round_norm_before_rope=round_norm_before_rope,
    )
    return q, packed_kv[0], packed_kv[1]


def _apply_qwen3_rope_from_cache(
    q: torch.Tensor, k: torch.Tensor, cos_sin_cache: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, seq_len = q.shape[:2]
    half = q.shape[-1] // 2
    cos = cos_sin_cache[:, :half].view(batch_size, seq_len, 1, half).to(q.dtype)
    sin = cos_sin_cache[:, half:].view(batch_size, seq_len, 1, half).to(q.dtype)

    q1 = q[..., :half]
    q2 = q[..., half:]
    q_out = torch.empty_like(q)
    q_out[..., :half] = q1 * cos - q2 * sin
    q_out[..., half:] = q2 * cos + q1 * sin

    k1 = k[..., :half]
    k2 = k[..., half:]
    k_out = torch.empty_like(k)
    k_out[..., :half] = k1 * cos - k2 * sin
    k_out[..., half:] = k2 * cos + k1 * sin
    return q_out, k_out


def _apply_qwen3_qk_norm_rope_split(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    head_dim: int,
    cos_sin_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    q, k = apply_qk_norm(q.contiguous(), k.contiguous(), q_norm, k_norm, head_dim)
    return _apply_qwen3_rope_from_cache(q, k, cos_sin_cache)


# -----------------------------------------------------------------------------
# Action domain-aware projection
# -----------------------------------------------------------------------------


class DomainAwareLinear(nn.Module):
    """Per-domain linear projection for action conditioning.

    Maintains one weight matrix and bias per embodiment domain via embedding
    tables, enabling multi-domain robot action generation from a shared
    backbone.
    """

    def __init__(self, input_size: int, output_size: int, num_domains: int) -> None:
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.fc = nn.Embedding(num_domains, output_size * input_size)
        self.bias = nn.Embedding(num_domains, output_size)
        nn.init.xavier_uniform_(
            self.fc.weight.view(num_domains, output_size, input_size)
        )
        nn.init.zeros_(self.bias.weight)

    def forward(self, x: torch.Tensor, domain_id: torch.Tensor) -> torch.Tensor:
        if domain_id.ndim == 0:
            domain_id = domain_id.unsqueeze(0)
        domain_id = domain_id.to(device=x.device, dtype=torch.long).reshape(-1)
        weight = self.fc(domain_id).view(
            domain_id.shape[0], self.input_size, self.output_size
        )
        bias = self.bias(domain_id).view(domain_id.shape[0], self.output_size)
        if x.ndim == 2:
            return torch.bmm(x.unsqueeze(1), weight).squeeze(1) + bias
        return torch.bmm(x, weight) + bias.unsqueeze(1)


# -----------------------------------------------------------------------------
# Cosmos3 Timestep Embedder
# -----------------------------------------------------------------------------


class Cosmos3TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vector representations.

    Uses ReplicatedLinear for consistency with other SGLang models and
    to support quantization (though timestep embedders are typically excluded).
    """

    def __init__(
        self,
        hidden_size: int,
        frequency_embedding_size: int = 256,
        max_period: int = 10000,
        timestep_scale: float = 0.001,
        prefix: str = "",
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()
        self.timestep_scale = timestep_scale
        self.frequency_embedding_size = frequency_embedding_size
        self.hidden_size = hidden_size
        self.max_period = max_period

        # Use ReplicatedLinear for consistency (typically excluded from quantization)
        self.linear_1 = ReplicatedLinear(
            frequency_embedding_size,
            hidden_size,
            bias=True,
            quant_config=quant_config,
            prefix=add_prefix("linear_1", prefix),
        )
        self.act = nn.SiLU()
        self.linear_2 = ReplicatedLinear(
            hidden_size,
            hidden_size,
            bias=True,
            quant_config=quant_config,
            prefix=add_prefix("linear_2", prefix),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Embed timesteps.

        Args:
            t: [B] timestep values

        Returns:
            [B, hidden_size] timestep embeddings
        """
        # Scale timestep
        t_scaled = t * self.timestep_scale

        # Compute sinusoidal embeddings in fp32
        t_freq = timestep_embedding(
            t_scaled,
            self.frequency_embedding_size,
            self.max_period,
            dtype=torch.float32,
        )

        # Project through MLP
        # When fp8-quantized, weight.dtype is float8_e4m3fn — keep input in
        # float32 (the quant kernel handles input quantization internally).
        w_dtype = self.linear_1.weight.dtype
        if w_dtype.is_floating_point and w_dtype.itemsize >= 2:
            x = t_freq.to(w_dtype)
        else:
            x = t_freq  # already float32 from timestep_embedding
        x, _ = self.linear_1(x)
        x = self.act(x)
        x, _ = self.linear_2(x)
        return x


# -----------------------------------------------------------------------------
# Cosmos3 Gated MLP
# -----------------------------------------------------------------------------


class Cosmos3GatedMLP(nn.Module):
    """Gated MLP (SwiGLU-style) for Cosmos3."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        prefix: str = "",
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=add_prefix("down_proj", prefix),
        )
        self.act_fn = SiluAndMul()
        self._sm120_swiglu = Sm120Bf16SwiGLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if can_use_cosmos3_sm100_quack_swiglu(x, self.gate_up_proj):
            act = cosmos3_sm100_quack_swiglu(x, self.gate_up_proj)
            out, _ = self.down_proj(act)
            return out
        if (
            isinstance(self.gate_up_proj.quant_method, _Sm120LinearMethod)
            and self.gate_up_proj.bias is None
            and not torch.compiler.is_compiling()
            and request_allows_lossless()
            and x.device.type == "cuda"
            and x.ndim >= 2
            and x.shape[-1] > 0
        ):
            m = x.numel() // x.shape[-1]
            for lower, upper in _Sm120LinearMethod._swiglu_ranges.get(
                tuple(self.gate_up_proj.weight.shape), ()
            ):
                if lower <= m <= upper and _sm120_gemm_device_supported(x.device.index):
                    act = self._sm120_swiglu(x, self.gate_up_proj.weight)
                    if act is not None:
                        out, _ = self.down_proj(act)
                        return out
                    break
        gate_up, _ = self.gate_up_proj(x)
        out, _ = self.down_proj(self.act_fn(gate_up))
        return out


class Cosmos3DenseMLP(nn.Module):
    """Dense MLP with a squared-ReLU activation: ``down(relu(up(x)) ** 2)``."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        prefix: str = "",
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()
        self.up_proj = ColumnParallelLinear(
            hidden_size,
            intermediate_size,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=add_prefix("down_proj", prefix),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if can_use_sm100_quack_relu_sq(x, self.up_proj):
            up = quack_linear_relu_sq(x, self.up_proj.weight)
        else:
            up, _ = self.up_proj(x)
            if (
                up.is_cuda
                and up.dtype == torch.bfloat16
                and up.is_contiguous()
                and not torch.is_grad_enabled()
            ):
                up = relu2(up, fast_math=False)
            else:
                up = F.relu(up)
                up = up * up
        out, _ = self.down_proj(up)
        return out


def _build_mlp(
    hidden_act: str,
    hidden_size: int,
    intermediate_size: int,
    prefix: str,
    quant_config: QuantizationConfig | None,
) -> nn.Module:
    mlp_cls = Cosmos3DenseMLP if hidden_act == "relu2" else Cosmos3GatedMLP
    return mlp_cls(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        prefix=prefix,
        quant_config=quant_config,
    )


# -----------------------------------------------------------------------------
# Cosmos3 UND Causal Attention
# -----------------------------------------------------------------------------


def _initialize_attention_projections(module, prefix, quant_config):
    module.q_size = module.num_attention_heads * module.head_dim
    module.kv_size = module.num_key_value_heads * module.head_dim
    module.to_qkv = MergedColumnParallelLinear(
        module.hidden_size,
        [module.q_size, module.kv_size, module.kv_size],
        bias=False,
        gather_output=False,
        quant_config=quant_config,
        prefix=add_prefix("to_qkv", prefix),
    )
    module.to_out = RowParallelLinear(
        module.q_size,
        module.hidden_size,
        bias=False,
        input_is_parallel=True,
        quant_config=quant_config,
        prefix=add_prefix("to_out", prefix),
    )


class Cosmos3CausalAttention(nn.Module):
    """Understanding pathway: causal self-attention on text tokens."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        qk_norm: bool = True,
        use_k_norm_und_for_gen: bool = False,
        rms_norm_eps: float = 1e-6,
        prefix: str = "",
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.qk_norm = qk_norm
        self.tp_size = get_tp_world_size()
        if num_attention_heads % self.tp_size != 0:
            raise ValueError(
                "Cosmos3CausalAttention requires num_attention_heads divisible "
                f"by tp_size, got {num_attention_heads=} {self.tp_size=}."
            )
        if num_key_value_heads % self.tp_size != 0:
            raise ValueError(
                "Cosmos3CausalAttention requires num_key_value_heads divisible "
                f"by tp_size, got {num_key_value_heads=} {self.tp_size=}."
            )
        self.local_num_attention_heads = num_attention_heads // self.tp_size
        self.local_num_key_value_heads = num_key_value_heads // self.tp_size

        _initialize_attention_projections(self, prefix, quant_config)

        # Per-head QK norm (optional; some backbones omit it on text).
        if qk_norm:
            self.norm_q = RMSNorm(head_dim, eps=1e-6)
            self.norm_k = RMSNorm(head_dim, eps=1e-6)

        # Dense-backbone variants normalize the keys handed to the GEN
        # cross-attention separately from the reasoner self-attention keys.
        self.k_norm_und_for_gen = (
            RMSNorm(head_dim, eps=rms_norm_eps) if use_k_norm_und_for_gen else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        rope_cache_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward with KV cache return.

        Returns:
            (output, K, V) where K/V are TP-local, post-norm, post-RoPE
        """
        batch_size, seq_len = hidden_states.shape[:2]

        qkv, _ = self.to_qkv(hidden_states)
        qkv = qkv.view(
            batch_size,
            seq_len,
            self.local_num_attention_heads + 2 * self.local_num_key_value_heads,
            self.head_dim,
        )
        q = qkv[:, :, : self.local_num_attention_heads, :]
        k = qkv[
            :,
            :,
            self.local_num_attention_heads : self.local_num_attention_heads
            + self.local_num_key_value_heads,
            :,
        ]
        v = qkv[
            :,
            :,
            self.local_num_attention_heads + self.local_num_key_value_heads :,
            :,
        ]

        k_und = k
        if self.qk_norm:
            q = F.rms_norm(
                q, (self.head_dim,), self.norm_q.weight, self.norm_q.variance_epsilon
            )
            k = F.rms_norm(
                k, (self.head_dim,), self.norm_k.weight, self.norm_k.variance_epsilon
            )
        q, k = _apply_qwen3_rope_from_cache(q, k, cos_sin_cache)

        if self.k_norm_und_for_gen is not None:
            k_gen = F.rms_norm(
                k_und,
                (self.head_dim,),
                self.k_norm_und_for_gen.weight,
                self.k_norm_und_for_gen.variance_epsilon,
            )
            _, k_gen = _apply_qwen3_rope_from_cache(q, k_gen, cos_sin_cache)
        else:
            k_gen = k

        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=True,
            enable_gqa=True,
        )
        out = out.transpose(1, 2).reshape(batch_size, seq_len, -1)

        out, _ = self.to_out(out)
        return out, k_gen, v


# -----------------------------------------------------------------------------
# Cosmos3 GEN Cross Attention
# -----------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _cu_seqlens_on_device(
    bounds: tuple[int, ...], device: torch.device
) -> torch.Tensor:
    return torch.tensor(bounds, dtype=torch.int32, device=device)


class Cosmos3CrossAttention(nn.Module):
    """Generation pathway: cross-attention where visual Q attends to all K/V."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        prefix: str = "",
        quant_config: QuantizationConfig | None = None,
        supported_attention_backends: set | None = None,
        default_attention_backend: AttentionBackendEnum | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.tp_size = get_tp_world_size()
        if num_attention_heads % self.tp_size != 0:
            raise ValueError(
                "Cosmos3CrossAttention requires num_attention_heads divisible "
                f"by tp_size, got {num_attention_heads=} {self.tp_size=}."
            )
        if num_key_value_heads % self.tp_size != 0:
            raise ValueError(
                "Cosmos3CrossAttention requires num_key_value_heads divisible "
                f"by tp_size, got {num_key_value_heads=} {self.tp_size=}."
            )
        self.local_num_attention_heads = num_attention_heads // self.tp_size
        self.local_num_key_value_heads = num_key_value_heads // self.tp_size

        _initialize_attention_projections(self, prefix, quant_config)

        self.norm_q = RMSNorm(head_dim, eps=1e-6)
        self.norm_k = RMSNorm(head_dim, eps=1e-6)

        self.attn = USPAttention(
            num_heads=self.local_num_attention_heads,
            global_num_heads=num_attention_heads,
            head_size=head_dim,
            num_kv_heads=self.local_num_key_value_heads,
            causal=False,
            supported_attention_backends=supported_attention_backends,
            default_attention_backend=default_attention_backend,
            prefix=add_prefix("attn", prefix),
            is_cross_attention=True,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        k_und: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        v_und: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        cos_sin_cache: torch.Tensor,
        rope_cache_positions: torch.Tensor,
        use_fused_qk_norm_rope: bool,
        round_norm_before_rope: bool = False,
        multiview_layout: Any | None = None,
    ) -> torch.Tensor:
        """Cross-attention from GEN to cached UND K/V.

        Args:
            hidden_states: [B, S_gen_local, hidden_size] visual tokens (may be sharded)
            k_und: [B, S_und, H_kv_local, D] UND keys (replicated over SP), or a
                ``(k_u, k_c)`` pair of per-branch ragged prefixes for single-SP
                batched CFG
            v_und: [B, S_und, H_kv_local, D] UND values, or matching ``(v_u, v_c)``
            cos_sin_cache: [B*S_gen_local, D] local rows of [cos, sin]
            rope_cache_positions: identity row positions into cos_sin_cache
        """
        batch_size, seq_len_gen = hidden_states.shape[:2]
        is_ragged_und = isinstance(k_und, tuple)

        qkv, _ = self.to_qkv(hidden_states)
        qkv = qkv.view(
            batch_size,
            seq_len_gen,
            self.local_num_attention_heads + 2 * self.local_num_key_value_heads,
            self.head_dim,
        )
        if (
            is_ragged_und
            and use_fused_qk_norm_rope
            and multiview_layout is None
            and get_sp_world_size() == 1
            and getattr(self.attn.attn_impl, "supports_asymmetric_varlen", False)
            and can_use_cosmos3_sm100_ragged_qknorm_rope_pack(
                qkv,
                k_und[0],
                v_und[0],
                k_und[1],
                v_und[1],
                self.norm_q,
                self.norm_k,
                self.local_num_attention_heads,
                self.local_num_key_value_heads,
                self.head_dim,
                cos_sin_cache,
                rope_cache_positions,
            )
        ):
            q_var, k_var, v_var, cu_q_bounds, cu_k_bounds = (
                cosmos3_sm100_ragged_qknorm_rope_pack(
                    qkv,
                    k_und[0],
                    v_und[0],
                    k_und[1],
                    v_und[1],
                    self.norm_q,
                    self.norm_k,
                    self.local_num_attention_heads,
                    self.local_num_key_value_heads,
                    self.head_dim,
                    cos_sin_cache,
                    rope_cache_positions,
                    round_norm_before_rope=round_norm_before_rope,
                )
            )
            cu_q = _cu_seqlens_on_device(cu_q_bounds, q_var.device)
            cu_k = _cu_seqlens_on_device(cu_k_bounds, q_var.device)
            out = self.attn.attn_impl.forward_varlen(
                q_var,
                k_var,
                v_var,
                cu_seqlens=cu_q,
                max_seqlen=seq_len_gen,
                cu_seqlens_host=cu_q_bounds,
                cu_seqlens_k=cu_k,
                max_seqlen_k=max(k_und[0].shape[1], k_und[1].shape[1]) + seq_len_gen,
                cu_seqlens_k_host=cu_k_bounds,
            )
            out = out.view(batch_size, seq_len_gen, -1)
            out, _ = self.to_out(out)
            return out

        q = qkv[:, :, : self.local_num_attention_heads, :]
        k = qkv[
            :,
            :,
            self.local_num_attention_heads : self.local_num_attention_heads
            + self.local_num_key_value_heads,
            :,
        ]
        v = qkv[
            :,
            :,
            self.local_num_attention_heads + self.local_num_key_value_heads :,
            :,
        ]

        can_pack_kv = (
            use_fused_qk_norm_rope
            and multiview_layout is None
            and q.device.type == "cuda"
            and get_sp_world_size() == 1
            and q.dtype == k.dtype == v.dtype
            and self.norm_q.weight.dtype == q.dtype
            and self.norm_k.weight.dtype == k.dtype
            and self.norm_q.variance_epsilon == self.norm_k.variance_epsilon
            and can_use_fused_inplace_qknorm_rope(
                self.head_dim,
                cos_sin_cache.shape[-1],
                True,
                q.dtype,
                cos_sin_cache.dtype,
                round_norm_before_rope=round_norm_before_rope,
                pack_kv=True,
            )
        )
        use_fused_kv_pack = (
            not is_ragged_und and can_pack_kv and q.dtype == k_und.dtype == v_und.dtype
        )
        use_fused_ragged_kv_pack = (
            is_ragged_und
            and can_pack_kv
            and not getattr(self.attn.attn_impl, "supports_asymmetric_varlen", False)
            and k_und[0].shape[0] == k_und[1].shape[0]
            and 2 * k_und[0].shape[0] == batch_size
            and q.dtype
            == k_und[0].dtype
            == k_und[1].dtype
            == v_und[0].dtype
            == v_und[1].dtype
        )
        if use_fused_kv_pack:
            q, packed_k, packed_v = _apply_qwen3_qk_norm_rope_pack_kv(
                q,
                k,
                v,
                k_und,
                v_und,
                self.norm_q,
                self.norm_k,
                self.head_dim,
                cos_sin_cache,
                rope_cache_positions,
                round_norm_before_rope=round_norm_before_rope,
            )
            out = self.attn.forward(q, packed_k, packed_v)
        elif use_fused_ragged_kv_pack:
            k_u, k_c = k_und
            v_u, v_c = v_und
            branch_batch = k_u.shape[0]
            half_tokens = branch_batch * seq_len_gen
            q_u, packed_k_u, packed_v_u = _apply_qwen3_qk_norm_rope_pack_kv(
                q[:branch_batch],
                k[:branch_batch],
                v[:branch_batch],
                k_u,
                v_u,
                self.norm_q,
                self.norm_k,
                self.head_dim,
                cos_sin_cache,
                rope_cache_positions[:half_tokens],
                round_norm_before_rope=round_norm_before_rope,
            )
            out_u = self.attn.forward(q_u, packed_k_u, packed_v_u)
            q_c, packed_k_c, packed_v_c = _apply_qwen3_qk_norm_rope_pack_kv(
                q[branch_batch:],
                k[branch_batch:],
                v[branch_batch:],
                k_c,
                v_c,
                self.norm_q,
                self.norm_k,
                self.head_dim,
                cos_sin_cache,
                rope_cache_positions[half_tokens:],
                round_norm_before_rope=round_norm_before_rope,
            )
            out_c = self.attn.forward(q_c, packed_k_c, packed_v_c)
            if (
                isinstance(self.to_out.quant_method, _Sm120LinearMethod)
                and self.to_out.bias is None
                and self.to_out.tp_size == 1
                and out_u.is_contiguous()
                and out_c.is_contiguous()
            ):
                proj_out = out_u.new_empty(
                    (batch_size, seq_len_gen, self.to_out.weight.shape[0])
                )
                u_ok = self.to_out.quant_method.apply_into(
                    self.to_out,
                    out_u.view(branch_batch, seq_len_gen, -1),
                    proj_out[:branch_batch],
                )
                if u_ok is not None:
                    c_ok = self.to_out.quant_method.apply_into(
                        self.to_out,
                        out_c.view(branch_batch, seq_len_gen, -1),
                        proj_out[branch_batch:],
                    )
                    if c_ok is not None:
                        return proj_out
            out = torch.cat((out_u, out_c), dim=0)
        elif use_fused_qk_norm_rope:
            q, k = _apply_qwen3_qk_norm_rope(
                q,
                k,
                self.norm_q,
                self.norm_k,
                self.head_dim,
                cos_sin_cache,
                rope_cache_positions,
                round_norm_before_rope=round_norm_before_rope,
            )
        else:
            q, k = _apply_qwen3_qk_norm_rope_split(
                q, k, self.norm_q, self.norm_k, self.head_dim, cos_sin_cache
            )
        if not (use_fused_kv_pack or use_fused_ragged_kv_pack):
            if multiview_layout is not None:
                # Sparse cross-camera attention (Cosmos3 Multiview-AV): the mask
                # replaces the dense [UND | GEN] key layout; the subclass applies
                # the Ulysses collectives itself.
                out = self._forward_multiview(q, k, v, k_und, v_und, multiview_layout)
            elif is_ragged_und:
                out = self._forward_ragged_prefix_attention(q, k, v, k_und, v_und)
            else:
                # K/V = [UND prefix (replicated on SP ranks) | GEN suffix].
                # USPAttention applies the configured backend and SP collectives.
                out = self.attn.forward_with_replicated_kv_prefix(q, k_und, v_und, k, v)
        out = out.reshape(batch_size, seq_len_gen, -1)
        out, _ = self.to_out(out)
        return out

    def _forward_ragged_prefix_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_und: tuple[torch.Tensor, torch.Tensor],
        v_und: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Attend batched CFG branches against unequal-length UND prefixes without padding."""
        k_u, k_c = k_und
        v_u, v_c = v_und
        batch_size, seq_len_gen = q.shape[:2]
        branch_batch = k_u.shape[0]
        if k_c.shape[0] != branch_batch or 2 * branch_batch != batch_size:
            raise ValueError(
                "Ragged CFG prefixes must split the batch evenly, got "
                f"batch_size={batch_size}, prefixes=({k_u.shape[0]}, {k_c.shape[0]})."
            )
        attn_impl = self.attn.attn_impl
        if (
            getattr(attn_impl, "supports_asymmetric_varlen", False)
            and q.device.type == "cuda"
            and not torch.compiler.is_compiling()
            and q.dtype
            == k.dtype
            == v.dtype
            == k_u.dtype
            == k_c.dtype
            == v_u.dtype
            == v_c.dtype
        ):
            seq_u = k_u.shape[1]
            seq_c = k_c.shape[1]
            q_var = q.reshape(
                batch_size * seq_len_gen, self.local_num_attention_heads, self.head_dim
            )
            if branch_batch == 1:
                k_var = torch.cat((k_u[0], k[0], k_c[0], k[1]), dim=0)
                v_var = torch.cat((v_u[0], v[0], v_c[0], v[1]), dim=0)
                cu_q_bounds = (0, seq_len_gen, 2 * seq_len_gen)
                cu_k_bounds = (
                    0,
                    seq_u + seq_len_gen,
                    seq_u + seq_c + 2 * seq_len_gen,
                )
            else:
                k_pieces: list[torch.Tensor] = []
                v_pieces: list[torch.Tensor] = []
                k_lens: list[int] = []
                for b in range(branch_batch):
                    k_pieces.extend((k_u[b], k[b]))
                    v_pieces.extend((v_u[b], v[b]))
                    k_lens.append(seq_u + seq_len_gen)
                for b in range(branch_batch):
                    k_pieces.extend((k_c[b], k[branch_batch + b]))
                    v_pieces.extend((v_c[b], v[branch_batch + b]))
                    k_lens.append(seq_c + seq_len_gen)
                k_var = torch.cat(k_pieces, dim=0)
                v_var = torch.cat(v_pieces, dim=0)
                cu_q_bounds = tuple(i * seq_len_gen for i in range(batch_size + 1))
                cu_k_bounds = tuple(itertools.accumulate(k_lens, initial=0))
            cu_q = _cu_seqlens_on_device(cu_q_bounds, q.device)
            cu_k = _cu_seqlens_on_device(cu_k_bounds, q.device)
            out = attn_impl.forward_varlen(
                q_var,
                k_var,
                v_var,
                cu_seqlens=cu_q,
                max_seqlen=seq_len_gen,
                cu_seqlens_host=cu_q_bounds,
                cu_seqlens_k=cu_k,
                max_seqlen_k=max(seq_u, seq_c) + seq_len_gen,
                cu_seqlens_k_host=cu_k_bounds,
            )
            return out.view(
                batch_size, seq_len_gen, self.local_num_attention_heads, self.head_dim
            )

        out_u = self.attn.forward(
            q[:branch_batch],
            torch.cat((k_u, k[:branch_batch]), dim=1),
            torch.cat((v_u, v[:branch_batch]), dim=1),
        )
        out_c = self.attn.forward(
            q[branch_batch:],
            torch.cat((k_c, k[branch_batch:]), dim=1),
            torch.cat((v_c, v[branch_batch:]), dim=1),
        )
        return torch.cat((out_u, out_c), dim=0)

    def _forward_multiview(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_und: torch.Tensor,
        v_und: torch.Tensor,
        multiview_layout: Any,
    ) -> torch.Tensor:
        """Hook for the multiview transformer variant; the base has no sparse path."""
        del q, k, v, k_und, v_und, multiview_layout
        raise TypeError(
            "The base Cosmos3 transformer does not support multiview attention "
            "layouts; load the checkpoint through Cosmos3MultiviewTransformer."
        )


# -----------------------------------------------------------------------------
# Cosmos3 UND Decoder Layer
# -----------------------------------------------------------------------------


class Cosmos3UndDecoderLayer(nn.Module):
    """Understanding pathway decoder layer: causal self-attention + MLP."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        intermediate_size: int,
        rms_norm_eps: float,
        hidden_act: str,
        qk_norm: bool,
        use_k_norm_und_for_gen: bool,
        layer_idx: int,
        prefix: str = "",
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()
        self.layer_idx = layer_idx

        self.self_attn = Cosmos3CausalAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            qk_norm=qk_norm,
            use_k_norm_und_for_gen=use_k_norm_und_for_gen,
            rms_norm_eps=rms_norm_eps,
            prefix=add_prefix("self_attn", prefix),
            quant_config=quant_config,
        )
        self.input_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.mlp = _build_mlp(
            hidden_act=hidden_act,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            prefix=add_prefix("mlp", prefix),
            quant_config=quant_config,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        rope_cache_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.

        Returns:
            (hidden_states, K, V) where K/V are for GEN cross-attention
        """
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        attn_out, k, v = self.self_attn(
            hidden_states, cos_sin_cache, rope_cache_positions
        )
        hidden_states = residual + attn_out

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + self.mlp(hidden_states)

        return hidden_states, k, v


# -----------------------------------------------------------------------------
# Cosmos3 GEN Decoder Layer
# -----------------------------------------------------------------------------


@cache
def _sm120_gemm_device_supported(index: int) -> bool:
    prop = torch.cuda.get_device_properties(index)
    return (prop.major, prop.minor, prop.multi_processor_count) == (12, 0, 188)


class _Sm120LinearMethod(UnquantizedLinearMethod):
    # Coarse M sweeps on 188-SM RTX PRO 6000, cuBLAS 13.1.1.3. Intervals
    # are inclusive; gaps keep native GEMM where gains are small or negative.
    # N/K describe the model's projections, not the shared kernel's contract.
    _backend_ranges = {
        (24576, 4096): ((64, 2048, linear_bf16_quack),),
        (4096, 12288): ((193, 2048, linear_bf16_quack),),
        (6144, 4096): (
            (193, 640, linear_bf16_quack),
            (1024, 16384, linear_bf16_quack),
        ),
        (4096, 4096): (
            (193, 3584, linear_bf16_quack),
            (6144, 16384, linear_bf16_quack),
        ),
    }
    _swiglu_ranges = {
        (24576, 4096): ((64, 16384),),
    }

    def __init__(self):
        self._gemm = Sm120Bf16Linear()

    def apply_into(
        self, layer, x: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor | None:
        if (
            not torch.compiler.is_compiling()
            and request_allows_lossless()
            and x.device.type == "cuda"
            and x.ndim >= 2
            and x.shape[-1] > 0
        ):
            m = x.numel() // x.shape[-1]
            for lower, upper, backend in self._backend_ranges.get(
                tuple(layer.weight.shape), ()
            ):
                if lower <= m <= upper and _sm120_gemm_device_supported(x.device.index):
                    return self._gemm(x, layer.weight, None, backend=backend, out=out)
        return None

    def apply(self, layer, x, bias=None):
        if (
            not torch.compiler.is_compiling()
            and request_allows_lossless()
            and x.device.type == "cuda"
            and x.ndim >= 2
            and x.shape[-1] > 0
        ):
            m = x.numel() // x.shape[-1]
            for lower, upper, backend in self._backend_ranges.get(
                tuple(layer.weight.shape), ()
            ):
                if lower <= m <= upper and _sm120_gemm_device_supported(x.device.index):
                    out = self._gemm(x, layer.weight, bias, backend=backend)
                    if out is not None:
                        return out
                    break
        return super().apply(layer, x, bias)


class Cosmos3GenDecoderLayer(nn.Module):
    """Generation pathway decoder layer: cross-attention + MLP."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        intermediate_size: int,
        rms_norm_eps: float,
        hidden_act: str,
        layer_idx: int,
        prefix: str = "",
        quant_config: QuantizationConfig | None = None,
        supported_attention_backends: set | None = None,
        cross_attention_cls: type[nn.Module] = Cosmos3CrossAttention,
    ):
        super().__init__()
        self.layer_idx = layer_idx

        self.cross_attention = cross_attention_cls(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            prefix=add_prefix("cross_attention", prefix),
            quant_config=quant_config,
            supported_attention_backends=supported_attention_backends,
        )
        self.input_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.mlp = _build_mlp(
            hidden_act=hidden_act,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            prefix=add_prefix("mlp", prefix),
            quant_config=quant_config,
        )

        if envs.SGLANG_OPT_COSMOS3_SM120_GEMM.get():
            for projection in self.modules():
                if (
                    isinstance(projection, (ColumnParallelLinear, RowParallelLinear))
                    and projection.tp_size == 1
                    and type(projection.quant_method) is UnquantizedLinearMethod
                ):
                    projection.quant_method = _Sm120LinearMethod()
                    wrap_method_with_debug_kernel_once(
                        projection.quant_method,
                        "apply",
                        op_name="diffusion.quant_method._Sm120LinearMethod.apply",
                    )

    def forward(
        self,
        hidden_states: torch.Tensor,
        k_und: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        v_und: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        cos_sin_cache: torch.Tensor,
        rope_cache_positions: torch.Tensor,
        use_fused_qk_norm_rope: bool,
        round_norm_before_rope: bool = False,
        residual: torch.Tensor | None = None,
        multiview_layout: Any | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Fused add+rmsnorm: each `(hidden_states, residual) = norm(...)`
        # collapses the residual add and RMSNorm into one kernel. The
        # caller threads `residual` across layers and resolves it before
        # the post-loop all-gather + `norm_moe_gen`.
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states = self.cross_attention(
            hidden_states,
            k_und,
            v_und,
            cos_sin_cache,
            rope_cache_positions,
            use_fused_qk_norm_rope,
            round_norm_before_rope,
            multiview_layout=multiview_layout,
        )

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)

        return hidden_states, residual


# -----------------------------------------------------------------------------
# Cosmos3 Language Model (UND pathway)
# -----------------------------------------------------------------------------


class Cosmos3LanguageModel(nn.Module):
    """Understanding pathway: processes text tokens and caches K/V."""

    def __init__(
        self,
        hidden_size: int,
        num_hidden_layers: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        intermediate_size: int,
        vocab_size: int,
        rms_norm_eps: float,
        rope_theta: float,
        mrope_section: tuple[int, int, int],
        hidden_act: str,
        qk_norm: bool,
        use_k_norm_und_for_gen: bool,
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers

        self.embed_tokens = VocabParallelEmbedding(
            vocab_size,
            hidden_size,
            params_dtype=torch.bfloat16,
        )
        self.rotary_emb = Qwen3VLTextRotaryEmbedding(
            head_dim=head_dim,
            rope_theta=rope_theta,
            mrope_section=mrope_section,
        )
        self.layers = nn.ModuleList(
            [
                Cosmos3UndDecoderLayer(
                    hidden_size=hidden_size,
                    num_attention_heads=num_attention_heads,
                    num_key_value_heads=num_key_value_heads,
                    head_dim=head_dim,
                    intermediate_size=intermediate_size,
                    rms_norm_eps=rms_norm_eps,
                    hidden_act=hidden_act,
                    qk_norm=qk_norm,
                    use_k_norm_und_for_gen=use_k_norm_und_for_gen,
                    layer_idx=i,
                    prefix=f"layers.{i}",
                    quant_config=quant_config,
                )
                for i in range(num_hidden_layers)
            ]
        )

    @cached_conditioning
    def forward(
        self,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Process text tokens and return per-layer K/V cache.

        Args:
            text_ids: [B, S] token IDs
            text_mask: [B, S] float mask (1=real, 0=pad)
            position_ids: [3, B, S] mRoPE position IDs

        Returns:
            List of (K, V) per layer for GEN cross-attention
        """
        hidden = self.embed_tokens(text_ids)
        mask_3d = text_mask.unsqueeze(-1)
        cos_sin_cache, rope_cache_positions = self.rotary_emb.build_rope_cache_inputs(
            position_ids, cache_dtype=hidden.dtype
        )

        cached_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.layers:
            hidden = hidden * mask_3d
            hidden, k, v = layer(hidden, cos_sin_cache, rope_cache_positions)
            cached_kv.append((k, v))

        return cached_kv


# -----------------------------------------------------------------------------
# Cosmos3 Omni Transformer
# -----------------------------------------------------------------------------


class Cosmos3OmniTransformer(CachableDiT, LayerwiseOffloadableModuleMixin):
    """Cosmos3 Omni transformer.

    Dual-pathway architecture:
    - Understanding (UND): causal LM processing text
    - Generation (GEN): cross-attention from visual to UND K/V
    """

    _fsdp_shard_conditions = [is_cosmos_layer]
    _compile_conditions = [is_cosmos_layer]
    param_names_mapping = Cosmos3VideoConfig().arch_config.param_names_mapping
    reverse_param_names_mapping = (
        Cosmos3VideoConfig().arch_config.reverse_param_names_mapping
    )
    lora_param_names_mapping = Cosmos3VideoConfig().arch_config.lora_param_names_mapping

    # Variants swap the GEN layer / cross-attention implementation (e.g. the
    # Multiview-AV sparse attention) without redeclaring the weight layout.
    _gen_layer_cls: type[nn.Module] = Cosmos3GenDecoderLayer
    _cross_attention_cls: type[nn.Module] = Cosmos3CrossAttention

    def __init__(
        self,
        config: Cosmos3VideoConfig,
        hf_config: dict[str, Any],
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__(config=config, hf_config=hf_config)

        arch = self.config
        self.hidden_size = arch.hidden_size
        self.num_hidden_layers = arch.num_hidden_layers
        self.num_attention_heads = arch.num_attention_heads
        self.num_key_value_heads = arch.num_key_value_heads
        self.head_dim = arch.head_dim
        self.intermediate_size = arch.intermediate_size
        self.latent_patch_size = arch.latent_patch_size
        self.latent_channel = arch.latent_channel
        self.num_channels_latents = arch.out_channels
        self.patch_latent_dim = (self.latent_patch_size**2) * self.latent_channel
        self.timestep_scale = arch.timestep_scale
        self.base_fps = arch.base_fps
        self.temporal_compression_factor = arch.temporal_compression_factor
        self.temporal_margin = arch.unified_3d_mrope_temporal_modality_margin
        self.sound_latent_fps = arch.sound_latent_fps
        self.temporal_compression_factor_sound = arch.temporal_compression_factor_sound
        self.rms_norm_eps = arch.rms_norm_eps
        self.hidden_act = arch.hidden_act
        self.rope_theta = arch.rope_theta
        self._gen_layers_torch_compiled = False

        # The checkpoint may override the activation (and thus the MLP weight
        # layout), so bind the arch-derived mappings on the instance.
        self.param_names_mapping = arch.param_names_mapping
        self.reverse_param_names_mapping = arch.reverse_param_names_mapping
        self.lora_param_names_mapping = arch.lora_param_names_mapping

        # Ulysses sequence parallelism. When CFG-parallel is also enabled
        # the SP group only spans ranks that share a CFG context (cond or
        # uncond), so ``sp_size`` here is the per-context shard count.
        self.tp_size = get_tp_world_size()
        self.sp_size = get_sp_world_size()
        self.sp_group = get_sp_group() if self.sp_size > 1 else None
        self.sp_rank = self.sp_group.rank_in_group if self.sp_group else 0
        if self.sp_size > 1:
            logger.info(
                f"Cosmos3 SP enabled: sp_size={self.sp_size}, sp_rank={self.sp_rank}"
            )

        # Language model (UND pathway)
        self.language_model = Cosmos3LanguageModel(
            hidden_size=arch.hidden_size,
            num_hidden_layers=arch.num_hidden_layers,
            num_attention_heads=arch.num_attention_heads,
            num_key_value_heads=arch.num_key_value_heads,
            head_dim=arch.head_dim,
            intermediate_size=arch.intermediate_size,
            vocab_size=arch.vocab_size,
            rms_norm_eps=arch.rms_norm_eps,
            rope_theta=arch.rope_theta,
            mrope_section=arch.mrope_section,
            hidden_act=arch.hidden_act,
            qk_norm=arch.qk_norm_for_text,
            use_k_norm_und_for_gen=arch.use_und_k_norm_for_gen,
            quant_config=quant_config,
        )

        # Latent projection layers - ReplicatedLinear for quantization support
        self.proj_in = ReplicatedLinear(
            self.patch_latent_dim,
            self.hidden_size,
            bias=True,
            quant_config=quant_config,
            prefix="proj_in",
        )
        self.proj_out = ReplicatedLinear(
            self.hidden_size,
            self.patch_latent_dim,
            bias=True,
            quant_config=quant_config,
            prefix="proj_out",
        )

        self.sound_gen = arch.sound_gen
        self.sound_dim = arch.sound_dim
        if arch.sound_gen:
            self.audio_proj_in = ReplicatedLinear(
                self.sound_dim,
                self.hidden_size,
                bias=True,
                quant_config=quant_config,
                prefix="audio_proj_in",
            )
            self.audio_proj_out = ReplicatedLinear(
                self.hidden_size,
                self.sound_dim,
                bias=True,
                quant_config=quant_config,
                prefix="audio_proj_out",
            )
            self.audio_modality_embed = nn.Parameter(torch.zeros(self.hidden_size))

        if arch.action_gen:
            self.action_dim = arch.action_dim
            self.num_embodiment_domains = arch.num_embodiment_domains
            self.action_proj_in = DomainAwareLinear(
                self.action_dim,
                self.hidden_size,
                self.num_embodiment_domains,
            )
            self.action_proj_out = DomainAwareLinear(
                self.hidden_size,
                self.action_dim,
                self.num_embodiment_domains,
            )
            self.action_modality_embed = nn.Parameter(torch.zeros(self.hidden_size))

        # Timestep embedder
        self.time_embedder = Cosmos3TimestepEmbedder(
            hidden_size=self.hidden_size,
            frequency_embedding_size=arch.frequency_embedding_size,
            timestep_scale=arch.timestep_scale,
            prefix="time_embedder",
            quant_config=quant_config,
        )

        # Generation layers (GEN pathway)
        self.gen_layers = nn.ModuleList(
            [
                self._gen_layer_cls(
                    hidden_size=arch.hidden_size,
                    num_attention_heads=arch.num_attention_heads,
                    num_key_value_heads=arch.num_key_value_heads,
                    head_dim=arch.head_dim,
                    intermediate_size=arch.intermediate_size,
                    rms_norm_eps=arch.rms_norm_eps,
                    hidden_act=arch.hidden_act,
                    layer_idx=i,
                    prefix=f"gen_layers.{i}",
                    quant_config=quant_config,
                    supported_attention_backends=self._supported_attention_backends,
                    cross_attention_cls=self._cross_attention_cls,
                )
                for i in range(arch.num_hidden_layers)
            ]
        )

        # Output norm
        self.norm_moe_gen = RMSNorm(self.hidden_size, eps=arch.rms_norm_eps)

        # Cached K/V from UND pathway - dict keyed by cache_key for CFG support
        # This allows maintaining separate caches for conditional and unconditional
        # prompts, avoiding recomputation on every denoising step
        self.cached_kv: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        self.cached_gen_rope_inputs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        # Installed in post_load_weights when step mixed precision is enabled.
        self.step_precision_controller: StepMixedPrecisionController | None = None
        self.modelopt_fp8_checkpoint = isinstance(
            quant_config, MODELOPT_FP8_QUANT_CONFIGS
        )

        self.__post_init__()

        self.layer_names = ["gen_layers", "language_model.layers"]

    def _pad_to_patch_size(self, H: int, W: int) -> tuple[int, int, int, int]:
        """Compute padded spatial dims aligned to patch_size."""
        p = self.latent_patch_size
        H_padded = ((H + p - 1) // p) * p
        W_padded = ((W + p - 1) // p) * p
        return H_padded // p, W_padded // p, H_padded, W_padded

    def patchify(self, latents: torch.Tensor, T: int, H: int, W: int) -> torch.Tensor:
        """Convert latents to patches: [B, C, T, H, W] -> [B, T*Hp*Wp, p*p*C]."""
        B = latents.shape[0]
        p = self.latent_patch_size
        C = self.latent_channel
        Hp, Wp, H_padded, W_padded = self._pad_to_patch_size(H, W)

        if H_padded != H or W_padded != W:
            latents = F.pad(latents, (0, W_padded - W, 0, H_padded - H))

        x = latents.reshape(B, C, T, Hp, p, Wp, p)
        x = x.permute(0, 2, 3, 5, 4, 6, 1)  # [B, T, Hp, Wp, p, p, C]
        return x.reshape(B, T * Hp * Wp, p * p * C)

    def unpatchify(self, tokens: torch.Tensor, T: int, H: int, W: int) -> torch.Tensor:
        """Convert patches back to latents: [B, T*Hp*Wp, p*p*C] -> [B, C, T, H, W]."""
        B = tokens.shape[0]
        p = self.latent_patch_size
        C = self.latent_channel
        Hp, Wp, H_padded, W_padded = self._pad_to_patch_size(H, W)

        x = tokens.reshape(B, T, Hp, Wp, p, p, C)
        x = x.permute(0, 6, 1, 2, 4, 3, 5)  # [B, C, T, Hp, p, Wp, p]
        x = x.reshape(B, C, T, H_padded, W_padded)

        if H_padded != H or W_padded != W:
            x = x[:, :, :, :H, :W]
        return x

    def _compute_rope_position_ids(
        self,
        text_mask: torch.Tensor,
        T: int,
        Hp: int,
        Wp: int,
        fps: float | None,
        device: torch.device,
        sound_frames: int = 0,
        action_frames: int = 0,
        action_fps: float | None = None,
        action_start_frame_offset: int = 1,
        control_frames: int | Sequence[int] = 0,
        share_vision_temporal_positions: bool = True,
        temporal_position_period: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute mRoPE position IDs for UND text and GEN tokens.

        The GEN sequence is ordered ``[control, video, action, sound]``.
        Control and target videos either share matching temporal coordinates or
        occupy consecutive temporal ranges, according to
        ``share_vision_temporal_positions``.
        """
        B = text_mask.shape[0]
        S_text = text_mask.shape[1]
        text_lengths = text_mask.sum(dim=1).long()
        effective_fps = fps if fps is not None and T > 1 else None
        control_frame_counts = (
            [control_frames]
            if isinstance(control_frames, int) and control_frames > 0
            else (
                [int(count) for count in control_frames if int(count) > 0]
                if not isinstance(control_frames, int)
                else []
            )
        )
        vision_frame_counts = [*control_frame_counts, T]

        text_pos_list = []
        vis_pos_list = []
        for b in range(B):
            real_len = int(text_lengths[b].item())
            t_pos, t_offset = compute_mrope_position_ids_text(
                real_len, temporal_offset=0, device=device
            )
            media_offset = t_offset + self.temporal_margin
            vision_offset = media_offset
            vision_pos_blocks = []
            for frame_count in vision_frame_counts:
                temporal_offset = (
                    media_offset if share_vision_temporal_positions else vision_offset
                )
                vision_pos, vision_offset = compute_mrope_position_ids_vision(
                    frame_count,
                    Hp,
                    Wp,
                    temporal_offset=temporal_offset,
                    device=device,
                    fps=effective_fps,
                    base_fps=self.base_fps,
                    temporal_compression_factor=self.temporal_compression_factor,
                    temporal_position_period=temporal_position_period,
                )
                vision_pos_blocks.append(vision_pos)

            pos_dtype = vision_pos_blocks[0].dtype
            for pos in vision_pos_blocks[1:]:
                pos_dtype = torch.promote_types(pos_dtype, pos.dtype)
            v_pos = torch.cat([pos.to(pos_dtype) for pos in vision_pos_blocks], dim=1)
            if action_frames > 0:
                a_pos, _ = compute_mrope_position_ids_action(
                    action_frames,
                    temporal_offset=media_offset,
                    action_fps=action_fps,
                    device=device,
                    base_fps=self.base_fps,
                    base_temporal_compression_factor=self.temporal_compression_factor,
                    start_frame_offset=action_start_frame_offset,
                )
                pos_dtype = torch.promote_types(v_pos.dtype, a_pos.dtype)
                v_pos = torch.cat([v_pos.to(pos_dtype), a_pos.to(pos_dtype)], dim=1)
            if sound_frames > 0:
                s_pos, _ = compute_mrope_position_ids_sound(
                    sound_frames,
                    temporal_offset=media_offset,
                    sound_latent_fps=self.sound_latent_fps,
                    device=device,
                    base_fps=self.base_fps,
                    temporal_compression_factor_sound=self.temporal_compression_factor_sound,
                )
                pos_dtype = torch.promote_types(v_pos.dtype, s_pos.dtype)
                v_pos = torch.cat([v_pos.to(pos_dtype), s_pos.to(pos_dtype)], dim=1)
            if real_len < S_text:
                t_pos = torch.cat(
                    [
                        t_pos,
                        torch.zeros(
                            3, S_text - real_len, dtype=t_pos.dtype, device=device
                        ),
                    ],
                    dim=1,
                )
            text_pos_list.append(t_pos)
            vis_pos_list.append(v_pos)

        text_pos_ids = torch.stack(text_pos_list, dim=1).to(device)
        vis_pos_ids = torch.stack(vis_pos_list, dim=1).to(device)
        return text_pos_ids, vis_pos_ids

    @property
    def supports_ragged_cfg_batching(self) -> bool:
        """Whether this transformer can batch CFG branches with unequal text lengths."""
        return (
            type(self) is Cosmos3OmniTransformer
            and self.sp_size == 1
            and self.tp_size == 1
        )

    def reset_cache(self, cache_key: str | None = None):
        """Reset cached K/V from UND pathway.

        Args:
            cache_key: If provided, reset only the specified cache key.
                      If None, reset all caches.
        """
        if cache_key is None:
            # Reset all caches
            self.cached_kv = {}
            self.cached_gen_rope_inputs = {}
        else:
            # Reset specific cache and any derived combined ragged RoPE entries
            if cache_key in self.cached_kv:
                del self.cached_kv[cache_key]
            if cache_key in self.cached_gen_rope_inputs:
                del self.cached_gen_rope_inputs[cache_key]
            for key in [
                k for k in self.cached_gen_rope_inputs if k.startswith("__ragged__:")
            ]:
                del self.cached_gen_rope_inputs[key]

    def _ensure_und_kv_and_rope_cache(
        self,
        *,
        cache_key: str,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        max_text_seq_len: int | None,
        T: int,
        Hp: int,
        Wp: int,
        fps: float | None,
        device: torch.device,
        hidden_dtype: torch.dtype,
        sound_frames: int,
        action_frames: int,
        action_fps: float | None,
        action_start_frame_offset: int,
        control_frame_counts: Sequence[int],
        share_vision_temporal_positions: bool,
        temporal_position_period: int | None,
        sequence_shard_enabled: bool,
        enable_t1_fused_qk_norm_rope: bool,
    ) -> None:
        if cache_key in self.cached_kv and cache_key in self.cached_gen_rope_inputs:
            return
        if max_text_seq_len is None:
            max_text_seq_len = int(text_mask.sum(dim=1).max().item())
        if max_text_seq_len < text_ids.shape[1]:
            text_ids = text_ids[:, :max_text_seq_len]
            text_mask = text_mask[:, :max_text_seq_len]
        text_pos_ids, vis_pos_ids = self._compute_rope_position_ids(
            text_mask,
            T,
            Hp,
            Wp,
            fps,
            device,
            sound_frames=sound_frames,
            action_frames=action_frames,
            action_fps=action_fps if action_fps is not None else fps,
            action_start_frame_offset=action_start_frame_offset,
            control_frames=control_frame_counts,
            share_vision_temporal_positions=share_vision_temporal_positions,
            temporal_position_period=temporal_position_period,
        )
        # UND K/V cache is kept FULL on all ranks (not sharded). Text
        # sequence is short, so memory impact is minimal, and the GEN
        # cross-attention needs the full K/V on every SP rank.
        self.cached_kv[cache_key] = self.language_model(
            text_ids, text_mask, text_pos_ids
        )
        if sequence_shard_enabled:
            vis_pos_ids = shard_sequence(
                vis_pos_ids, self.sp_size, self.sp_rank, dim=2, pad_last=True
            )
        cos_sin_gen, gen_rope_cache_positions = (
            self.language_model.rotary_emb.build_rope_cache_inputs(
                vis_pos_ids, cache_dtype=hidden_dtype
            )
        )
        if enable_t1_fused_qk_norm_rope:
            # build_rope_cache_inputs already rounds through cache_dtype
            # before returning FP32 storage. Keep that rounded cache in the
            # activation dtype so the exact fused QKNorm+RoPE kernel can
            # consume it without repeating the cast in every GEN layer.
            cos_sin_gen = cos_sin_gen.to(hidden_dtype)
        self.cached_gen_rope_inputs[cache_key] = (
            cos_sin_gen,
            gen_rope_cache_positions,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | list[torch.Tensor],
        timestep: torch.LongTensor,
        encoder_hidden_states_image: torch.Tensor | list[torch.Tensor] | None = None,
        guidance=None,
        text_ids: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
        fps: float | None = None,
        cache_key: str = "default",
        noisy_frame_mask: torch.Tensor | None = None,
        max_text_seq_len: int | None = None,
        sound_latents: torch.Tensor | None = None,
        action_latents: torch.Tensor | None = None,
        action_domain_ids: torch.Tensor | None = None,
        action_noisy_mask: torch.Tensor | None = None,
        action_fps: float | None = None,
        action_start_frame_offset: int = 1,
        control_latents: torch.Tensor | list[torch.Tensor] | None = None,
        transfer_share_vision_temporal_positions: bool = True,
        temporal_position_period: int | None = None,
        multiview_layout: Any | None = None,
        cfg_text_branches: (
            Sequence[tuple[str, torch.Tensor, torch.Tensor, int | None]] | None
        ) = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Forward pass for denoising.

        Args:
            hidden_states: [B, C, T, H, W] noisy latents
            encoder_hidden_states: Not used (text embedded in transformer)
            timestep: [B] diffusion timestep per sample
            text_ids: [B, S_text] tokenized text input
            text_mask: [B, S_text] attention mask for text (1=real, 0=pad)
            fps: video frame rate for temporal mRoPE scaling
            cache_key: Key for the UND K/V cache. Use different keys for
                conditional ("cond") and unconditional ("uncond") branches
                in CFG to avoid recomputing the cache every step.
            noisy_frame_mask: Optional [B, 1, T, 1, 1] mask where 1 marks
                noisy frames (timestep embedding applied) and 0 marks
                conditioned frames (clean context, embedding skipped).
                ``None`` means every frame is noisy (T2V / T2I).
            max_text_seq_len: Real text length already computed during
                tokenization. When omitted it is derived from ``text_mask``.
            action_latents: Optional [B, T_action, D_action] noisy action
                latents for action generation.
            action_domain_ids: [B] embodiment domain IDs (0=no-action default).
            action_noisy_mask: [B, T_action, 1] where 1=noisy, 0=conditioned;
                controls which action tokens receive the timestep embedding.
                ``None`` means all tokens are noisy.
            action_fps: Frame rate for action token temporal mRoPE scaling.
                Defaults to the video fps when None.
            action_start_frame_offset: Temporal offset applied to action
                position IDs relative to the video's media_offset (default 1).
            control_latents: Optional [B, C, T_ctrl, H, W] control-video latents
                (transfer / control-net conditioning). They are patchified and
                projected with the shared ``proj_in``, prepended to the GEN
                sequence as clean (noise-free) tokens that share the video's
                temporal positions, and excluded from the output projection.
            temporal_position_period: Wrap the vision frame index at this
                period when computing temporal mRoPE positions. Camera-major
                multiview packing uses it so frame ``f`` of every camera
                shares one temporal coordinate. ``None`` keeps consecutive
                positions.
            multiview_layout: Opaque attention layout handed to each GEN
                layer's cross-attention; only the multiview transformer
                variant accepts it.

        Returns:
            [B, C, T, H, W] velocity prediction, or a tuple
            (video_pred, ...) with extra tensors when action/sound are active.
        """
        is_ragged_cfg = cfg_text_branches is not None
        if not is_ragged_cfg and (text_ids is None or text_mask is None):
            raise ValueError("Cosmos3 requires text_ids and text_mask to be passed")

        batch_size, C, T, H, W = hidden_states.shape
        Hp, Wp, _, _ = self._pad_to_patch_size(H, W)
        if is_ragged_cfg:
            if len(cfg_text_branches) != 2:
                raise ValueError(
                    f"cfg_text_branches requires exactly 2 branches, got {len(cfg_text_branches)}."
                )
            if self.sp_size > 1 or multiview_layout is not None:
                raise ValueError(
                    "Ragged batched CFG requires single-SP dense cross-attention."
                )
            b0_bs = cfg_text_branches[0][1].shape[0]
            b1_bs = cfg_text_branches[1][1].shape[0]
            if b0_bs != b1_bs or b0_bs + b1_bs != batch_size:
                raise ValueError(
                    "cfg_text_branches batch sizes must split hidden_states evenly, "
                    f"got {(b0_bs, b1_bs)} for batch_size={batch_size}."
                )

        sound_frames = sound_latents.shape[-1] if sound_latents is not None else 0

        action_frames = 0
        if action_latents is not None:
            action_frames = action_latents.shape[1]
            if action_domain_ids is None:
                action_domain_ids = torch.zeros(
                    action_latents.shape[0],
                    dtype=torch.long,
                    device=action_latents.device,
                )

        # Transfer / control-video conditioning: one or more control clips
        # (e.g. edge + depth) are packed as clean vision tokens that prefix the
        # target clip in the GEN sequence. Each clip reuses ``proj_in`` and the
        # shared transformer; blocks are concatenated in input order.
        control_clips: list[torch.Tensor] = []
        if control_latents is not None:
            control_clips = (
                list(control_latents)
                if isinstance(control_latents, (list, tuple))
                else [control_latents]
            )
        control_frame_counts: list[int] = []
        hidden_control_blocks: list[torch.Tensor] = []
        control_token_len = 0
        for clip in control_clips:
            _, _, c_frames, Hc, Wc = clip.shape
            if (Hc, Wc) != (H, W):
                raise ValueError(
                    "control_latents spatial dims "
                    f"{(Hc, Wc)} must match hidden_states {(H, W)}"
                )
            block, _ = self.proj_in(
                self.patchify(clip.to(hidden_states.dtype), c_frames, Hc, Wc)
            )
            hidden_control_blocks.append(block)
            control_frame_counts.append(c_frames)
            control_token_len += block.shape[1]
        has_control = len(hidden_control_blocks) > 0
        hidden_control = (
            torch.cat(hidden_control_blocks, dim=1) if has_control else None
        )

        extra_frames = action_frames + sound_frames
        sequence_shard_enabled = self.sp_size > 1
        # When a control clip is present we always assemble the combined GEN
        # stream (control prefix + video [+ action] [+ sound]) instead of the
        # video-only fast path.
        use_assembly_path = extra_frames > 0 or has_control

        # Add timestep embedding (computed in float32 for numerical stability, then cast back)
        time_embed = self.time_embedder(timestep.float())
        time_embed = time_embed.to(
            hidden_states.dtype
        )  # Cast to match hidden_gen dtype

        # Patchify and project to hidden dim
        hidden_gen, _ = self.proj_in(self.patchify(hidden_states, T, H, W))
        seq_len_orig = hidden_gen.shape[1]
        seq_shard_pad = 0

        # Per-token noisy mask follows the same pad/shard as hidden_gen, so
        # build it before the SP split.
        token_noisy_mask: torch.Tensor | None = None
        if noisy_frame_mask is not None:
            token_noisy_mask = (
                noisy_frame_mask[:, 0, :, 0, 0]
                .unsqueeze(-1)
                .expand(-1, -1, Hp * Wp)
                .reshape(batch_size, -1, 1)
                .to(hidden_gen.dtype)
            )

        if not use_assembly_path:
            # Video-only: shard the visual tokens, then add the timestep
            # embedding on the local shard.
            if sequence_shard_enabled:
                seq_shard_pad = sequence_shard_padding(seq_len_orig, self.sp_size)
                hidden_gen = shard_sequence(
                    hidden_gen, self.sp_size, self.sp_rank, dim=1, pad_last=False
                )
                if token_noisy_mask is not None:
                    token_noisy_mask = shard_sequence(
                        token_noisy_mask,
                        self.sp_size,
                        self.sp_rank,
                        dim=1,
                        pad_last=False,
                    )
            if token_noisy_mask is not None:
                hidden_gen = hidden_gen + time_embed.unsqueeze(1) * token_noisy_mask
            else:
                hidden_gen = hidden_gen + time_embed.unsqueeze(1)
        else:
            # Multi-modal: assemble the full GEN sequence
            # ([control,] video[, action][, sound]) with timestep embeddings,
            # then shard the combined stream so sequence parallelism splits
            # every modality evenly. The per-modality output heads run after the
            # post-loop all-gather reassembles the sequence.
            if token_noisy_mask is not None:
                hidden_gen = hidden_gen + time_embed.unsqueeze(1) * token_noisy_mask
            else:
                hidden_gen = hidden_gen + time_embed.unsqueeze(1)

            # Control tokens are clean conditioning: prepend them WITHOUT a
            # timestep embedding so the GEN tokens can attend to the raw control
            # map. They are stripped before the output projection.
            if has_control:
                hidden_gen = torch.cat([hidden_control, hidden_gen], dim=1)

            if action_latents is not None:
                hidden_action = self.action_proj_in(
                    action_latents.to(hidden_gen.dtype), action_domain_ids
                )
                hidden_action = hidden_action + self.action_modality_embed.to(
                    hidden_action.dtype
                )
                if action_noisy_mask is None:
                    hidden_action = hidden_action + time_embed.unsqueeze(1)
                else:
                    hidden_action = hidden_action + time_embed.unsqueeze(
                        1
                    ) * action_noisy_mask.to(hidden_action.dtype)
                hidden_gen = torch.cat([hidden_gen, hidden_action], dim=1)

            if sound_latents is not None:
                packed_sound = sound_latents.permute(0, 2, 1).to(hidden_gen.dtype)
                hidden_sound, _ = self.audio_proj_in(packed_sound)
                hidden_sound = hidden_sound + self.audio_modality_embed.to(
                    hidden_sound.dtype
                )
                hidden_sound = hidden_sound + time_embed.unsqueeze(1)
                hidden_gen = torch.cat([hidden_gen, hidden_sound], dim=1)

            seq_len_orig = hidden_gen.shape[1]
            if sequence_shard_enabled:
                # The zero pad lands after the last modality (action or sound)
                # and is dropped again after the post-loop all-gather.
                seq_shard_pad = sequence_shard_padding(seq_len_orig, self.sp_size)
                hidden_gen = shard_sequence(
                    hidden_gen, self.sp_size, self.sp_rank, dim=1, pad_last=False
                )

        # The T=1 fused path is faster on Blackwell. It also benefits the
        # single-GPU Hopper Nano (SwiGLU) and Edge (2048-wide dense) workloads,
        # as well as TP2 Super-Text2Image (SwiGLU). The older dense-MLP Super
        # workload remains on the split path because that shape regresses.
        enable_t1_fused_qk_norm_rope = T == 1 and _can_enable_t1_fused_qk_norm_rope(
            is_blackwell=current_platform.is_blackwell(),
            is_hopper=current_platform.is_hopper(),
            is_sm120=(
                current_platform.is_cuda()
                and current_platform.get_device_capability() == (12, 0)
            ),
            is_sm121=(
                current_platform.is_cuda()
                and current_platform.get_device_capability() == (12, 1)
            ),
            hidden_act=self.hidden_act,
            hidden_size=self.hidden_size,
            tp_size=get_tp_world_size(),
            sp_size=get_sp_world_size(),
            is_compiled=self._gen_layers_torch_compiled,
        )

        # Compute UND K/V cache if not already cached so denoising steps reuse it.
        cache_common_kwargs = {
            "T": T,
            "Hp": Hp,
            "Wp": Wp,
            "fps": fps,
            "device": hidden_states.device,
            "hidden_dtype": hidden_gen.dtype,
            "sound_frames": sound_frames,
            "action_frames": action_frames,
            "action_fps": action_fps,
            "action_start_frame_offset": action_start_frame_offset,
            "control_frame_counts": control_frame_counts,
            "share_vision_temporal_positions": transfer_share_vision_temporal_positions,
            "temporal_position_period": temporal_position_period,
            "sequence_shard_enabled": sequence_shard_enabled,
            "enable_t1_fused_qk_norm_rope": enable_t1_fused_qk_norm_rope,
        }
        if is_ragged_cfg:
            branch_keys: list[str] = []
            for b_key, b_ids, b_mask, b_len in cfg_text_branches:
                self._ensure_und_kv_and_rope_cache(
                    cache_key=b_key,
                    text_ids=b_ids,
                    text_mask=b_mask,
                    max_text_seq_len=b_len,
                    **cache_common_kwargs,
                )
                branch_keys.append(b_key)
            b0_key, b1_key = branch_keys
            combined_rope_key = f"__ragged__:{b0_key}:{b1_key}"
            if combined_rope_key not in self.cached_gen_rope_inputs:
                cos_sin_0, _ = self.cached_gen_rope_inputs[b0_key]
                cos_sin_1, _ = self.cached_gen_rope_inputs[b1_key]
                cos_sin_combined = torch.cat((cos_sin_0, cos_sin_1), dim=0)
                pos_combined = torch.arange(
                    cos_sin_combined.shape[0],
                    device=cos_sin_combined.device,
                    dtype=torch.int64,
                )
                self.cached_gen_rope_inputs[combined_rope_key] = (
                    cos_sin_combined,
                    pos_combined,
                )
            cos_sin_gen, gen_rope_cache_positions = self.cached_gen_rope_inputs[
                combined_rope_key
            ]
            cached_kv_b0 = self.cached_kv[b0_key]
            cached_kv_b1 = self.cached_kv[b1_key]
        else:
            self._ensure_und_kv_and_rope_cache(
                cache_key=cache_key,
                text_ids=text_ids,
                text_mask=text_mask,
                max_text_seq_len=max_text_seq_len,
                **cache_common_kwargs,
            )
            cos_sin_gen, gen_rope_cache_positions = self.cached_gen_rope_inputs[
                cache_key
            ]
            cached_kv_for_key = self.cached_kv[cache_key]

        # Run GEN layers. `residual` is threaded so each layer's
        # input_layernorm and post_attention_layernorm can use the
        # fused add+rmsnorm path instead of separate add + norm kernels.
        residual: torch.Tensor | None = None
        round_norm_before_rope = enable_t1_fused_qk_norm_rope
        use_fused_qk_norm_rope = T > 1 or (
            enable_t1_fused_qk_norm_rope
            and hidden_gen.device.type == "cuda"
            and get_sp_world_size() == 1
            and can_use_fused_inplace_qknorm_rope(
                self.head_dim,
                cos_sin_gen.shape[-1],
                True,
                hidden_gen.dtype,
                cos_sin_gen.dtype,
                round_norm_before_rope=True,
                pack_kv=not is_ragged_cfg,
            )
        )
        for i, layer in enumerate(self.gen_layers):
            if is_ragged_cfg:
                k_u, v_u = cached_kv_b0[i]
                k_c, v_c = cached_kv_b1[i]
                k_und: torch.Tensor | tuple[torch.Tensor, torch.Tensor] = (k_u, k_c)
                v_und: torch.Tensor | tuple[torch.Tensor, torch.Tensor] = (v_u, v_c)
            else:
                k_und, v_und = cached_kv_for_key[i]
            hidden_gen, residual = layer(
                hidden_gen,
                k_und,
                v_und,
                cos_sin_gen,
                gen_rope_cache_positions,
                use_fused_qk_norm_rope,
                round_norm_before_rope,
                residual=residual,
                multiview_layout=multiview_layout,
            )

        # Collapse the trailing residual carry. RMSNorm and the linear
        # projection that follow are per-token, so we run them on the
        # local shard and only gather the (much smaller) patch-space
        # output. With patch_latent_dim ~= hidden_size / 21 for cosmos3,
        # this cuts the post-loop SP collective bandwidth ~21x.
        hidden_gen = hidden_gen + residual
        hidden_gen = self.norm_moe_gen(hidden_gen)

        if not use_assembly_path:
            # Video-only: project on the local shard and gather the (much
            # smaller) patch-space output. With patch_latent_dim ~=
            # hidden_size / 21 for cosmos3, this cuts the post-loop SP
            # collective bandwidth ~21x.
            output, _ = self.proj_out(hidden_gen)
            if sequence_shard_enabled:
                output = sequence_model_parallel_all_gather(output, dim=1)
                if seq_shard_pad > 0:
                    output = output[:, :seq_len_orig, :]
            return self.unpatchify(output, T, H, W)

        # Multi-modal: gather the full GEN hidden and drop shard padding, then
        # split per modality so each output head sees its own contiguous tokens.
        if sequence_shard_enabled:
            hidden_gen = sequence_model_parallel_all_gather(hidden_gen, dim=1)
            if seq_shard_pad > 0:
                hidden_gen = hidden_gen[:, :seq_len_orig, :]

        # Sequence layout: [control prefix | video | action | sound]. Control
        # tokens are conditioning only and produce no output.
        s_video = seq_len_orig - extra_frames - control_token_len
        video_start = control_token_len
        output, _ = self.proj_out(hidden_gen[:, video_start : video_start + s_video, :])
        video_pred = self.unpatchify(output, T, H, W)

        extra_outputs: list[torch.Tensor] = []
        idx = video_start + s_video
        if action_frames > 0:
            action_hidden = hidden_gen[:, idx : idx + action_frames, :]
            extra_outputs.append(self.action_proj_out(action_hidden, action_domain_ids))
            idx += action_frames
        if sound_frames > 0:
            sound_hidden = hidden_gen[:, idx:, :]
            sound_output, _ = self.audio_proj_out(sound_hidden)
            extra_outputs.append(sound_output.permute(0, 2, 1).contiguous())

        # Control-only conditioning (no action/sound): keep the bare-tensor
        # return type identical to the video-only path.
        if not extra_outputs:
            return video_pred
        return (video_pred, *extra_outputs)

    def preprocess_loaded_state_dict(
        self, iterator: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterator[tuple[str, torch.Tensor]]:
        # ModelOpt FP8 emits a 0-d per-tensor scale per source Linear. Where
        # sources fuse into a single MergedColumnParallelLinear (Q/K/V into
        # to_qkv, gate/up into gate_up_proj), the FP8 weights of each shard
        # are quantized against their own scale. Naively concatenating the
        # FP8 bytes and applying a single fused scale at runtime yields noise
        # (the K/V tiles get dequant'd with the wrong factor).
        #
        # Fix: per fused Linear, dequant each FP8 shard with its own scale,
        # pick max as the fused scale, requant each shard against the max,
        # then concat the requantized FP8 bytes. input_scale is shared across
        # shards (same activation tensor), so just take max — no requant
        # needed. The emitted fused tensors keep the full Q/K/V layout; the
        # column-parallel loader slices each logical shard for the local TP rank.
        mapping_fn = get_param_names_mapping(self.param_names_mapping)
        pending: dict[str, dict[str, dict[int, torch.Tensor]]] = {}
        expected_count: dict[str, int] = {}

        def _try_emit(linear_target: str):
            groups = pending.get(linear_target, {})
            n = expected_count.get(linear_target)
            if n is None:
                return
            weights = groups.get("weight", {})
            w_scales = groups.get("weight_scale", {})
            i_scales = groups.get("input_scale", {})
            if len(weights) != n or len(w_scales) != n:
                return
            saw_input_scale = bool(i_scales)
            if saw_input_scale and len(i_scales) != n:
                return
            scales_t = torch.stack([w_scales[i].reshape(()) for i in range(n)])
            max_w_scale = scales_t.max()
            rescaled = []
            for i in range(n):
                w_fp8 = weights[i]
                original_scale = w_scales[i].reshape(()).to(torch.float32)
                w_dequant = w_fp8.to(torch.float32) * original_scale
                w_requant = (
                    (w_dequant / max_w_scale.to(torch.float32))
                    .clamp(-448.0, 448.0)
                    .to(torch.float8_e4m3fn)
                )
                rescaled.append(w_requant)
            merged_weight = torch.cat(rescaled, dim=0)
            pending.pop(linear_target, None)
            expected_count.pop(linear_target, None)
            yield linear_target + ".weight", merged_weight
            yield linear_target + ".weight_scale", max_w_scale
            if saw_input_scale:
                in_t = torch.stack([i_scales[i].reshape(()) for i in range(n)])
                yield linear_target + ".input_scale", in_t.max()

        for name, tensor in iterator:
            # ModelOpt calibration buffers are not inference parameters; the
            # runtime FP8 path reads weight_scale/input_scale instead. Drop them
            # so they don't reach the fused-linear concat below.
            if "_quantizer." in name:
                continue
            target_name, merge_index, num_to_merge = mapping_fn(name)
            if num_to_merge is None:
                yield target_name, tensor
                continue
            suffix = None
            for candidate in ("weight_scale", "input_scale", "weight"):
                if target_name.endswith("." + candidate):
                    suffix = candidate
                    break
            if suffix is None:
                yield name, tensor
                continue
            if suffix == "weight" and tensor.dtype != torch.float8_e4m3fn:
                yield name, tensor
                continue
            linear_target = target_name[: -(len(suffix) + 1)]
            pending.setdefault(linear_target, {}).setdefault(suffix, {})[
                merge_index
            ] = tensor
            expected_count[linear_target] = num_to_merge
            yield from _try_emit(linear_target)

    def post_load_weights(self, target_dtype: torch.dtype = torch.bfloat16) -> None:
        """Cast non-quantized parameters to their preferred dtypes,
        and rebuild the RoPE buffer.

        Time-embedder stays in float32 for numerical stability; embeddings and
        the VAE/LLM bridge linears go to ``target_dtype``. Quantized modules
        (e.g. FP8 from a ModelOpt export) are skipped — calling ``.to(dtype)``
        on them would cast their FP8 weights back to BF16/FP32 and break the
        quant kernels.

        Also rebuilds the RoPE ``inv_freq`` buffer from powers computed on
        ``get_local_torch_device()``, and places it on the DiT's device.
        """
        # Get the actual device from a loaded parameter
        device = next(self.parameters()).device

        # Compute RoPE on the runtime device so offload preserves resident values
        rotary_emb = self.language_model.rotary_emb
        dim = rotary_emb.head_dim
        runtime_device = get_local_torch_device()
        if current_platform.is_cuda() and dim & (dim - 1) == 0:
            # CUDA logspace matches pow for power-of-two dims without its cold load.
            # CPU and CUDA reciprocals round identically for these FP32 powers.
            powers = torch.logspace(
                start=0,
                end=(dim - 2) / dim,
                steps=dim // 2,
                base=self.rope_theta,
                dtype=torch.float32,
                device=runtime_device,
            )
            inv_freq = powers.to(device).reciprocal()
        else:
            exponents = torch.arange(
                start=0, end=dim, step=2, dtype=torch.float32, device=runtime_device
            )
            inv_freq = (1.0 / (self.rope_theta ** (exponents / dim))).to(device)
        rotary_emb.register_buffer("inv_freq", inv_freq, persistent=False)

        # Collect all quantized submodules so we can skip them during
        # dtype casts.  Calling .to(dtype) on a quantized layer would
        # cast FP8 weights back to BF16/FP32, breaking the quant kernels.
        quantized_modules: set[int] = {
            id(m)
            for m in self.modules()
            if hasattr(m, "quant_method")
            and not isinstance(m.quant_method, UnquantizedLinearMethod)
        }

        def _is_quantized(module: torch.nn.Module) -> bool:
            return id(module) in quantized_modules

        def _cast_direct(module: torch.nn.Module, dtype: torch.dtype) -> None:
            """Cast only the module's own parameters and buffers, not its
            children.  This avoids the recursive `.to()` which would cast
            quantized (FP8) weights back to BF16/FP32."""
            for key, param in module._parameters.items():
                if param is not None:
                    module._parameters[key] = torch.nn.Parameter(
                        param.data.to(dtype=dtype), requires_grad=False
                    )
            for key, buf in module._buffers.items():
                if buf is not None:
                    module._buffers[key] = buf.to(dtype=dtype)

        # Time embedder should stay in float32 for numerical stability.
        # Cast only non-quantized submodules' own params (non-recursive).
        for module in self.time_embedder.modules():
            if not _is_quantized(module):
                _cast_direct(module, torch.float32)

        # Ensure embeddings and projections are in target dtype
        self.language_model.embed_tokens.to(target_dtype)
        for module in self.proj_in.modules():
            if not _is_quantized(module):
                _cast_direct(module, target_dtype)
        for module in self.proj_out.modules():
            if not _is_quantized(module):
                _cast_direct(module, target_dtype)

        # Convert RMSNorm layers to target dtype
        for module in self.modules():
            if isinstance(module, RMSNorm):
                module.to(target_dtype)

        self._maybe_install_step_mixed_precision()

    def _maybe_install_step_mixed_precision(self) -> None:
        """Wrap ModelOpt FP8 linears for per-denoising-step W8A16 dispatch.

        The checkpoint owns the behavior: mixed precision runs only when the
        checkpoint carries a diffusion_step_policy
        (quantization_config.runtime in config.json). Explicitly-set env vars
        act as a manual override, and
        SGLANG_DIFFUSION_ENABLE_COSMOS3_STEP_MIXED_PRECISION=0 disables. Runs
        at the end of post_load_weights so the base quant method has already
        transposed weights and collapsed scales.
        """
        checkpoint_quant_config = self.hf_config.get("quantization_config")
        if not self.modelopt_fp8_checkpoint:
            # A checkpoint that carries a step policy the runtime cannot honor
            # must fail closed rather than silently run without it.
            if read_checkpoint_step_policy(checkpoint_quant_config) is not None:
                raise ValueError(
                    "Checkpoint carries a diffusion_step_policy but was not "
                    "loaded as a ModelOpt FP8 checkpoint; step mixed precision "
                    "supports only ModelOpt FP8 in sglang."
                )
            return
        policy, source = resolve_step_policy(checkpoint_quant_config)
        if policy is None:
            logger.info(
                "Step mixed precision off (%s); running W8A8 on every denoising step.",
                source,
            )
            return
        controller = StepMixedPrecisionController(
            first_steps=policy.first_steps,
            last_steps=policy.last_steps,
            reasoner_a16=policy.reasoner_a16,
        )
        reasoner_wrapped, generation_wrapped = install_step_mixed_precision(
            reasoner_modules=[self.language_model.layers],
            generation_modules=[self.gen_layers],
            controller=controller,
        )
        if reasoner_wrapped + generation_wrapped == 0:
            logger.warning(
                "ModelOpt FP8 quant config detected but no ModelOpt FP8 "
                "linears were found; running without step mixed precision."
            )
            return
        self.step_precision_controller = controller
        logger.info(
            "Step mixed precision enabled (policy source: %s): %d generation "
            "FP8 linears run W8A16 on the first %d and last %d denoising "
            "steps; %d reasoner FP8 linears run %s.",
            source,
            generation_wrapped,
            controller.first_steps,
            controller.last_steps,
            reasoner_wrapped,
            "W8A16" if controller.reasoner_a16 else "W8A8",
        )

    def set_denoising_step(self, step_index: int, num_steps: int) -> None:
        """Select this step's precision before any transformer call for it."""
        if self.step_precision_controller is not None:
            self.step_precision_controller.set_step(
                step_index=step_index, num_steps=num_steps
            )

    def reset_denoising_step(self) -> None:
        if self.step_precision_controller is not None:
            self.step_precision_controller.reset()


EntryClass = Cosmos3OmniTransformer
