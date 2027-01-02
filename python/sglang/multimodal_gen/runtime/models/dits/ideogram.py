# SPDX-License-Identifier: Apache-2.0

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    FUSED_GATE_RMSNORM,
    BitExactFusionGate,
    can_use_ideogram_qkv_qknorm_rope,
    can_use_ideogram_rmsnorm_scale,
    can_use_ideogram_rmsnorm_tanh_residual,
    can_use_ideogram_rmsnorm_tanh_residual_rmsnorm_scale,
    fused_packed_silu_mul_bitexact,
    fused_rmsnorm_scale,
    fused_rmsnorm_tanh_residual,
    fused_rope_rotate_half_bitexact,
    fused_silu_mul_bitexact,
    ideogram_qkv_qknorm_rope_bitexact,
    ideogram_rmsnorm_scale_bitexact,
    ideogram_rmsnorm_tanh_residual_bitexact,
    ideogram_rmsnorm_tanh_residual_rmsnorm_scale_bitexact,
    modulate_scale_shift,
    residual_gate_add,
    tensors_equal,
)
from sglang.multimodal_gen.configs.models.dits.ideogram import Ideogram4DiTConfig
from sglang.multimodal_gen.configs.models.fsdp import is_layer
from sglang.multimodal_gen.runtime.distributed import (
    divide,
    get_sp_world_size,
    get_tp_world_size,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_ring_parallel_world_size,
)
from sglang.multimodal_gen.runtime.distributed.parallelism.sequence import (
    SpShard,
    build_shard_plan,
    gather_seq,
    tail_attn_meta,
)
from sglang.multimodal_gen.runtime.layers.attention import (
    DynamicVarlenMaskMeta,
    USPAttention,
    build_varlen_mask_meta,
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
from sglang.multimodal_gen.runtime.layers.quantization.weight_only_fp8 import (
    WeightOnlyFP8ColumnParallelLinear,
    WeightOnlyFP8Linear,
    WeightOnlyFP8MergedColumnParallelLinear,
    WeightOnlyFP8RowParallelLinear,
    _maybe_promote_fp8_weight,
)
from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
    Qwen3VLTextRotaryEmbedding,
    qwen3_apply_rotary_pos_emb,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.base import BaseDiT
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.utils import is_device_stream_capturing

_is_cuda = current_platform.is_cuda()

logger = init_logger(__name__)

OUTPUT_IMAGE_INDICATOR = 2
LLM_TOKEN_INDICATOR = 3
INPUT_IMAGE_LATENT_INDICATOR = 5

_IDEOGRAM_ROPE = BitExactFusionGate("Ideogram fused RoPE")
_IDEOGRAM_SWIGLU = BitExactFusionGate("Ideogram fused SiLU-mul")
_IDEOGRAM_ZERO_SHIFTS: dict[tuple[torch.device, torch.dtype, int], torch.Tensor] = {}


def _ideogram_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-kernel Qwen3-style RoPE per projection, bit-exact vs eager.

    The eager chain is ~6 kernels per projection (four muls, two add/subs,
    plus the sliced ``empty_like`` fills); the Triton kernel reproduces every
    aten bf16 rounding boundary (``round(round(q1*cos1) + round(-q2*sin1))``
    equals the eager ``round(round(q1*cos1) - round(q2*sin1))`` exactly), so
    it mounts by default with first-call self-verification.
    """
    if (
        q.is_cuda
        and q.dtype is torch.bfloat16
        and q.is_contiguous()
        and k.is_contiguous()
    ):
        return _IDEOGRAM_ROPE.run(
            lambda: (
                fused_rope_rotate_half_bitexact(q, cos, sin),
                fused_rope_rotate_half_bitexact(k, cos, sin),
            ),
            lambda: qwen3_apply_rotary_pos_emb(q, k, cos, sin),
            equal=tensors_equal,
            logger=logger,
        )
    return qwen3_apply_rotary_pos_emb(q, k, cos, sin)


def _ideogram_swiglu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``silu(a) * b`` in one kernel, bit-exact vs the eager pair."""
    if _is_cuda and a.is_cuda and a.dtype is torch.bfloat16:
        return _IDEOGRAM_SWIGLU.run(
            lambda: fused_silu_mul_bitexact(a, b),
            lambda: F.silu(a) * b,
            logger=logger,
        )
    return F.silu(a) * b


class Ideogram4RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, self.weight.shape, self.weight, self.eps)


class Ideogram4QuantizedLinear(ReplicatedLinear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x)[0]


class Ideogram4ColumnParallelLinear(ColumnParallelLinear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x)[0]


class Ideogram4MergedColumnParallelLinear(MergedColumnParallelLinear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x)[0]


class Ideogram4RowParallelLinear(RowParallelLinear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x)[0]


def _tp_size() -> int:
    return get_tp_world_size() if model_parallel_is_initialized() else 1


def _sp_size() -> int:
    return get_sp_world_size() if model_parallel_is_initialized() else 1


def _slice_and_pad_sp_shard(
    tensor: torch.Tensor,
    shard: SpShard,
    *,
    pad_value: float | bool = 0,
) -> torch.Tensor:
    start = shard.sp_rank * shard.local_len
    orig_len = tensor.shape[1]
    if start >= orig_len:
        shape = (tensor.shape[0], shard.local_len, *tensor.shape[2:])
        return tensor.new_full(shape, pad_value)
    end = min(start + shard.local_len, orig_len)
    chunk = tensor.narrow(1, start, end - start)
    pad_right = shard.local_len - (end - start)
    if pad_right > 0:
        pads = [0, 0] * (tensor.dim() - 2) + [0, pad_right]
        chunk = F.pad(chunk, pads, value=pad_value)
    return chunk.contiguous()


def _is_all_valid_mask(
    attn_mask: torch.Tensor,
    attn_mask_meta: dict | DynamicVarlenMaskMeta | None,
) -> bool:
    if (
        isinstance(attn_mask_meta, DynamicVarlenMaskMeta)
        or is_in_breakable_cuda_graph()
        or is_device_stream_capturing(attn_mask.device)
        or torch.compiler.is_compiling()
    ):
        return False
    if (
        isinstance(attn_mask_meta, dict)
        and "indices" in attn_mask_meta
        and "inv_indices" in attn_mask_meta
        and attn_mask_meta["inv_indices"].shape[0] == attn_mask.numel()
    ):
        return attn_mask_meta["indices"].shape[0] == attn_mask.numel()
    return bool(attn_mask.all().item())


def _shard_sp_inputs(
    *,
    x: torch.Tensor,
    llm_cond: torch.Tensor,
    indicator: torch.Tensor,
    position_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    attn_mask_meta: dict | DynamicVarlenMaskMeta | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    dict | DynamicVarlenMaskMeta | None,
    SpShard,
]:
    if get_ring_parallel_world_size() > 1:
        raise NotImplementedError(
            "Ideogram 4/4.6 sequence parallelism does not support ring_degree > 1 "
            "on its masked attention path; use --ulysses-degree and/or "
            "--kv-gather-degree (or --sp-degree) instead."
        )
    shard = build_shard_plan(x.shape[1])
    x_local = _slice_and_pad_sp_shard(x, shard)
    llm_cond_local = _slice_and_pad_sp_shard(llm_cond, shard)
    indicator_local = _slice_and_pad_sp_shard(indicator, shard)
    position_ids_local = _slice_and_pad_sp_shard(position_ids, shard)

    if _is_all_valid_mask(attn_mask, attn_mask_meta):
        if shard.num_pad == 0:
            return (
                x_local,
                llm_cond_local,
                indicator_local,
                position_ids_local,
                None,
                None,
                shard,
            )
        if shard.num_pad <= shard.local_len:
            return (
                x_local,
                llm_cond_local,
                indicator_local,
                position_ids_local,
                None,
                tail_attn_meta(shard, x.shape[0], x.device),
                shard,
            )

    local_mask = _slice_and_pad_sp_shard(
        attn_mask.to(dtype=torch.bool), shard, pad_value=False
    )
    if isinstance(attn_mask_meta, DynamicVarlenMaskMeta):
        local_meta: dict | DynamicVarlenMaskMeta = attn_mask_meta
    elif is_in_breakable_cuda_graph():
        # Rebuild varlen and K/V-gather mask caches per BCG replay.
        local_meta = DynamicVarlenMaskMeta()
    else:
        local_meta = {}
    return (
        x_local,
        llm_cond_local,
        indicator_local,
        position_ids_local,
        local_mask,
        local_meta,
        shard,
    )


@eager_on_graph(
    output_factory=lambda local, orig_len: local.new_empty(
        (local.shape[0], orig_len, *local.shape[2:])
    )
)
def _gather_sp_sequence_bcg(local: torch.Tensor, orig_len: int) -> torch.Tensor:
    return gather_seq(local, orig_len, dim=1)


def _linear(
    in_features: int,
    out_features: int,
    bias: bool = True,
    quant_config: QuantizationConfig | None = None,
    prefix: str = "",
    gather_output: bool = True,
    use_weight_only_fp8_linears: bool = True,
):
    tp_size = _tp_size()
    use_column_parallel = tp_size > 1 and out_features % tp_size == 0
    if quant_config is None and use_weight_only_fp8_linears:
        if use_column_parallel:
            return WeightOnlyFP8ColumnParallelLinear(
                in_features,
                out_features,
                bias=bias,
                gather_output=gather_output,
            )
        return WeightOnlyFP8Linear(in_features, out_features, bias=bias)
    if use_column_parallel:
        return Ideogram4ColumnParallelLinear(
            in_features,
            out_features,
            bias=bias,
            gather_output=gather_output,
            quant_config=quant_config,
            prefix=prefix,
        )
    return Ideogram4QuantizedLinear(
        in_features,
        out_features,
        bias=bias,
        quant_config=quant_config,
        prefix=prefix,
    )


def _merged_column_linear(
    in_features: int,
    output_sizes: list[int],
    bias: bool = True,
    quant_config: QuantizationConfig | None = None,
    prefix: str = "",
    use_weight_only_fp8_linears: bool = True,
):
    tp_size = _tp_size()
    use_column_parallel = tp_size > 1 and all(
        output_size % tp_size == 0 for output_size in output_sizes
    )
    out_features = sum(output_sizes)
    if quant_config is None and use_weight_only_fp8_linears:
        if use_column_parallel:
            return WeightOnlyFP8MergedColumnParallelLinear(
                in_features,
                output_sizes,
                bias=bias,
                gather_output=False,
            )
        return WeightOnlyFP8Linear(in_features, out_features, bias=bias)
    if use_column_parallel:
        return Ideogram4MergedColumnParallelLinear(
            in_features,
            output_sizes,
            bias=bias,
            gather_output=False,
            quant_config=quant_config,
            prefix=prefix,
        )
    return Ideogram4QuantizedLinear(
        in_features,
        out_features,
        bias=bias,
        quant_config=quant_config,
        prefix=prefix,
    )


def _row_linear(
    in_features: int,
    out_features: int,
    bias: bool = True,
    quant_config: QuantizationConfig | None = None,
    prefix: str = "",
    use_weight_only_fp8_linears: bool = True,
):
    tp_size = _tp_size()
    use_row_parallel = tp_size > 1 and in_features % tp_size == 0
    if quant_config is None and use_weight_only_fp8_linears:
        if use_row_parallel:
            return WeightOnlyFP8RowParallelLinear(
                in_features,
                out_features,
                bias=bias,
                input_is_parallel=True,
            )
        return WeightOnlyFP8Linear(in_features, out_features, bias=bias)
    if use_row_parallel:
        return Ideogram4RowParallelLinear(
            in_features,
            out_features,
            bias=bias,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=prefix,
        )
    return Ideogram4QuantizedLinear(
        in_features,
        out_features,
        bias=bias,
        quant_config=quant_config,
        prefix=prefix,
    )


class Ideogram4Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        eps: float,
        supported_attention_backends,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        use_weight_only_fp8_linears: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        tp_size = _tp_size()
        assert num_heads % tp_size == 0
        self.local_num_heads = divide(num_heads, tp_size)
        self.qkv = _merged_column_linear(
            hidden_size,
            [hidden_size, hidden_size, hidden_size],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv",
            use_weight_only_fp8_linears=use_weight_only_fp8_linears,
        )
        self.norm_q = Ideogram4RMSNorm(self.head_dim, eps=eps)
        self.norm_k = Ideogram4RMSNorm(self.head_dim, eps=eps)
        self.attn = USPAttention(
            num_heads=self.local_num_heads,
            global_num_heads=num_heads,
            head_size=self.head_dim,
            dropout_rate=0,
            softmax_scale=None,
            causal=False,
            supported_attention_backends=supported_attention_backends,
        )
        self.o = _row_linear(
            hidden_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o",
            use_weight_only_fp8_linears=use_weight_only_fp8_linears,
        )

    def forward(self, x, cos, sin, attn_mask, attn_mask_meta):
        batch_size, seq_len, _ = x.shape
        qkv = self.qkv(x).view(
            batch_size, seq_len, 3, self.local_num_heads, self.head_dim
        )
        if (
            _is_cuda
            and not torch.compiler.is_compiling()
            and self.norm_q.eps == self.norm_k.eps
            and can_use_ideogram_qkv_qknorm_rope(
                qkv, self.norm_q.weight, self.norm_k.weight, cos, sin
            )
        ):
            q, k, v = ideogram_qkv_qknorm_rope_bitexact(
                qkv,
                self.norm_q.weight,
                self.norm_k.weight,
                cos,
                sin,
                self.norm_q.eps,
            )
        else:
            q, k, v = qkv.unbind(dim=2)
            q = self.norm_q(q)
            k = self.norm_k(k)
            q, k = _ideogram_rope(q, k, cos, sin)
        out = self.attn(q, k, v, attn_mask=attn_mask, attn_mask_meta=attn_mask_meta)
        out = out.reshape(batch_size, seq_len, self.local_num_heads * self.head_dim)
        return self.o(out)


class Ideogram4MLP(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        use_weight_only_fp8_linears: bool = True,
    ) -> None:
        super().__init__()
        self.w1 = _linear(
            dim,
            hidden_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.w1",
            gather_output=False,
            use_weight_only_fp8_linears=use_weight_only_fp8_linears,
        )
        self.w2 = _row_linear(
            hidden_dim,
            dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.w2",
            use_weight_only_fp8_linears=use_weight_only_fp8_linears,
        )
        self.w3 = _linear(
            dim,
            hidden_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.w3",
            gather_output=False,
            use_weight_only_fp8_linears=use_weight_only_fp8_linears,
        )
        self._w13_packed: torch.Tensor | None = None

    @staticmethod
    def _is_plain_bf16_linear(mod: nn.Module) -> bool:
        mod_type = type(mod)
        if mod_type in (Ideogram4QuantizedLinear, Ideogram4ColumnParallelLinear):
            if getattr(mod, "gather_output", False):
                return False
            if not isinstance(
                getattr(mod, "quant_method", None), UnquantizedLinearMethod
            ):
                return False
        elif mod_type in (WeightOnlyFP8Linear, WeightOnlyFP8ColumnParallelLinear):
            if getattr(mod, "gather_output", False):
                return False
            if getattr(mod, "enable_fused_w8a8", False):
                return False
        else:
            return False
        if getattr(mod, "bias", None) is not None:
            return False
        w = getattr(mod, "weight", None)
        return (
            w is not None
            and type(w.data) is torch.Tensor
            and w.is_cuda
            and w.dtype is torch.bfloat16
            and w.ndim == 2
            and w.is_contiguous()
            and not getattr(w, "_sglang_layerwise_offloaded", False)
        )

    def _get_packed_w13(self, x: torch.Tensor) -> torch.Tensor | None:
        if (
            not _is_cuda
            or torch.compiler.is_compiling()
            or not x.is_cuda
            or x.dtype is not torch.bfloat16
            or x.ndim != 3
        ):
            return None
        w1, w3 = self.w1, self.w3
        # Promote weight-only FP8 weights to BF16 once before attempting packing.
        for mod in (w1, w3):
            if type(mod) in (
                WeightOnlyFP8Linear,
                WeightOnlyFP8ColumnParallelLinear,
            ) and not getattr(mod, "_fp8_dequant_decided", False):
                _maybe_promote_fp8_weight(mod, x_dtype=x.dtype)
        if not (self._is_plain_bf16_linear(w1) and self._is_plain_bf16_linear(w3)):
            self._w13_packed = None
            return None
        w1_w, w3_w = w1.weight, w3.weight
        if (
            w1_w.shape != w3_w.shape
            or w1_w.device != x.device
            or w3_w.device != x.device
        ):
            self._w13_packed = None
            return None
        packed = self._w13_packed
        if (
            packed is not None
            and packed.device == x.device
            and packed.dtype is torch.bfloat16
            and packed.shape == (2 * w1_w.shape[0], w1_w.shape[1])
            and w1_w.data_ptr() == packed.data_ptr()
            and w3_w.data_ptr() == packed.data_ptr() + w1_w.nbytes
        ):
            return packed
        if torch.cuda.is_current_stream_capturing():
            return None
        # Share a single contiguous [2 * H, D] backing buffer between w1 and w3
        # so zero extra VRAM is kept and in-place live weight updates reflect
        # directly in w13 without invalidating captured CUDA graphs.
        packed = torch.cat((w1_w.detach(), w3_w.detach()), dim=0).contiguous()
        h = w1_w.shape[0]
        w1_w.data = packed[:h]
        w3_w.data = packed[h:]
        self._w13_packed = packed
        return packed

    def forward(self, x):
        w13 = self._get_packed_w13(x)
        if w13 is not None:
            w13_out = F.linear(x, w13)
            return self.w2(fused_packed_silu_mul_bitexact(w13_out))
        return self.w2(_ideogram_swiglu(self.w1(x), self.w3(x)))


def _norm_scale(
    x: torch.Tensor,
    scale: torch.Tensor,
    norm: Ideogram4RMSNorm,
    enable_fused: bool,
) -> torch.Tensor:
    """``RMSNorm(x) * (1 + scale)``."""
    if enable_fused:
        y = fused_rmsnorm_scale(
            x,
            norm.weight.data.to(device=x.device, dtype=x.dtype).contiguous(),
            1.0 + scale,
            norm.eps,
        )
        if y is not None:
            return y
    if (
        _is_cuda
        and not torch.compiler.is_compiling()
        and can_use_ideogram_rmsnorm_scale(x, norm.weight, scale)
    ):
        return ideogram_rmsnorm_scale_bitexact(x, norm.weight, scale, norm.eps)
    if (
        not torch.compiler.is_compiling()
        and x.is_cuda
        and not torch.cuda.is_current_stream_capturing()
        and x.dim() == 3
        and scale.shape == (x.shape[0], 1, x.shape[-1])
        and x.shape[0] == 1
    ):
        key = (x.device, x.dtype, x.shape[-1])
        zero_shift = _IDEOGRAM_ZERO_SHIFTS.get(key)
        if zero_shift is None:
            zero_shift = torch.zeros(1, x.shape[-1], device=x.device, dtype=x.dtype)
            _IDEOGRAM_ZERO_SHIFTS[key] = zero_shift
        return modulate_scale_shift(norm(x), scale.squeeze(1), zero_shift)
    return norm(x) * (1.0 + scale)


def _gate_residual(
    x: torch.Tensor,
    gate: torch.Tensor,
    residual: torch.Tensor,
    norm: Ideogram4RMSNorm,
    enable_fused: bool,
) -> torch.Tensor:
    """``residual + tanh(gate) * RMSNorm(x)``."""
    if enable_fused:
        y = fused_rmsnorm_tanh_residual(
            x,
            gate,
            residual,
            norm.weight.data.to(device=x.device, dtype=x.dtype).contiguous(),
            norm.eps,
        )
        if y is not None:
            return y
    if (
        _is_cuda
        and not torch.compiler.is_compiling()
        and can_use_ideogram_rmsnorm_tanh_residual(x, gate, residual, norm.weight)
    ):
        return ideogram_rmsnorm_tanh_residual_bitexact(
            x, gate, residual, norm.weight, norm.eps
        )
    normed = norm(x)
    tanh_gate = torch.tanh(gate)
    if (
        not torch.compiler.is_compiling()
        and x.is_cuda
        and not torch.cuda.is_current_stream_capturing()
    ):
        return residual_gate_add(residual, normed, tanh_gate)
    return residual + tanh_gate * normed


def _gate_residual_norm_scale(
    x: torch.Tensor,
    gate: torch.Tensor,
    residual: torch.Tensor,
    norm: Ideogram4RMSNorm,
    next_norm: Ideogram4RMSNorm,
    next_scale: torch.Tensor,
    enable_fused: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse ``y = residual + tanh(gate) * RMSNorm(x)`` with ``RMSNorm(y) * (1 + next_scale)``."""
    if (
        not enable_fused
        and _is_cuda
        and not torch.compiler.is_compiling()
        and can_use_ideogram_rmsnorm_tanh_residual_rmsnorm_scale(
            x, gate, residual, norm.weight, next_norm.weight, next_scale
        )
    ):
        return ideogram_rmsnorm_tanh_residual_rmsnorm_scale_bitexact(
            x,
            gate,
            residual,
            norm.weight,
            next_norm.weight,
            next_scale,
            norm.eps,
            next_norm.eps,
        )
    y = _gate_residual(x, gate, residual, norm, enable_fused)
    return y, _norm_scale(y, next_scale, next_norm, enable_fused)


class Ideogram4TransformerBlock(nn.Module):
    def __init__(
        self,
        hidden_size,
        intermediate_size,
        num_heads,
        norm_eps,
        adaln_dim,
        supported_attention_backends,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        use_weight_only_fp8_linears: bool = True,
    ):
        super().__init__()
        self.attention = Ideogram4Attention(
            hidden_size,
            num_heads,
            eps=1e-5,
            supported_attention_backends=supported_attention_backends,
            quant_config=quant_config,
            prefix=f"{prefix}.attention",
            use_weight_only_fp8_linears=use_weight_only_fp8_linears,
        )
        self.feed_forward = Ideogram4MLP(
            hidden_size,
            intermediate_size,
            quant_config=quant_config,
            prefix=f"{prefix}.feed_forward",
            use_weight_only_fp8_linears=use_weight_only_fp8_linears,
        )
        self.attention_norm1 = Ideogram4RMSNorm(hidden_size, eps=norm_eps)
        self.ffn_norm1 = Ideogram4RMSNorm(hidden_size, eps=norm_eps)
        self.attention_norm2 = Ideogram4RMSNorm(hidden_size, eps=norm_eps)
        self.ffn_norm2 = Ideogram4RMSNorm(hidden_size, eps=norm_eps)
        # high-tier fusion sites: each RMSNorm modulate/gate chain
        # collapses into one Triton kernel (Z-Image bf16-native suite). Off by
        # default (bit-exact reference path); mounted per batch by the
        # denoising stage.
        FUSED_GATE_RMSNORM.mark(
            self, ("attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2")
        )
        self.adaln_modulation = _linear(
            adaln_dim,
            4 * hidden_size,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.adaln_modulation",
            use_weight_only_fp8_linears=use_weight_only_fp8_linears,
        )

    def forward(
        self,
        x,
        cos,
        sin,
        adaln_input,
        attn_mask,
        attn_mask_meta,
        *,
        precomputed_attn_in: torch.Tensor | None = None,
        precomputed_mods: tuple[torch.Tensor, ...] | None = None,
        next_norm1: Ideogram4RMSNorm | None = None,
        next_scale_msa: torch.Tensor | None = None,
    ):
        if precomputed_mods is not None:
            scale_msa, gate_msa, scale_mlp, gate_mlp = precomputed_mods
        else:
            scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaln_modulation(
                adaln_input
            ).chunk(4, dim=-1)
        enable_fused = (
            FUSED_GATE_RMSNORM.is_enabled(self) and not torch.compiler.is_compiling()
        )
        attn_in = (
            precomputed_attn_in
            if precomputed_attn_in is not None
            else _norm_scale(x, scale_msa, self.attention_norm1, enable_fused)
        )
        attn_out = self.attention(
            attn_in,
            cos=cos,
            sin=sin,
            attn_mask=attn_mask,
            attn_mask_meta=attn_mask_meta,
        )
        x, ffn_in = _gate_residual_norm_scale(
            attn_out,
            gate_msa,
            x,
            self.attention_norm2,
            self.ffn_norm1,
            scale_mlp,
            enable_fused,
        )
        ffn_out = self.feed_forward(ffn_in)
        if next_norm1 is not None and next_scale_msa is not None:
            return _gate_residual_norm_scale(
                ffn_out,
                gate_mlp,
                x,
                self.ffn_norm2,
                next_norm1,
                next_scale_msa,
                enable_fused,
            )
        return _gate_residual(ffn_out, gate_mlp, x, self.ffn_norm2, enable_fused)


def _sinusoidal_embedding(t: torch.Tensor, dim: int, scale: float = 1e4):
    t = t.to(torch.float32)
    half = dim // 2
    freq = math.log(scale) / (half - 1)
    freq = torch.exp(torch.arange(half, dtype=torch.float32, device=t.device) * -freq)
    emb = t.unsqueeze(-1) * freq
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class Ideogram4EmbedScalar(nn.Module):
    def __init__(
        self,
        dim: int,
        input_range: tuple[float, float],
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        use_weight_only_fp8_linears: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.range_min, self.range_max = input_range
        self.mlp_in = _linear(
            dim,
            dim,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp_in",
            use_weight_only_fp8_linears=use_weight_only_fp8_linears,
        )
        self.mlp_out = _linear(
            dim,
            dim,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp_out",
            use_weight_only_fp8_linears=use_weight_only_fp8_linears,
        )

    def forward(self, x):
        compute_dtype = x.dtype
        x = x.to(torch.float32)
        scaled = 1e4 * (x - self.range_min) / (self.range_max - self.range_min)
        emb = _sinusoidal_embedding(scaled, self.dim).to(compute_dtype)
        return self.mlp_out(F.silu(self.mlp_in(emb)))


class Ideogram4FinalLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        out_channels: int,
        adaln_dim: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        use_weight_only_fp8_linears: bool = True,
    ) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, eps=1e-6, elementwise_affine=False)
        self.linear = _linear(
            hidden_size,
            out_channels,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.linear",
            use_weight_only_fp8_linears=use_weight_only_fp8_linears,
        )
        self.adaln_modulation = _linear(
            adaln_dim,
            hidden_size,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.adaln_modulation",
            use_weight_only_fp8_linears=use_weight_only_fp8_linears,
        )

    def forward(self, x, c):
        scale = 1.0 + self.adaln_modulation(F.silu(c))
        return self.linear(self.norm_final(x) * scale)


class Ideogram4Transformer2DModel(BaseDiT, LayerwiseOffloadableModuleMixin):
    _repeated_blocks = ["Ideogram4TransformerBlock"]
    layer_names = ["layers"]
    _fsdp_shard_conditions = [is_layer]
    _compile_conditions = [is_layer]
    _supported_attention_backends = {
        AttentionBackendEnum.FA,
        AttentionBackendEnum.TORCH_SDPA,
        AttentionBackendEnum.AMX_ATTN,
    }
    param_names_mapping = Ideogram4DiTConfig().arch_config.param_names_mapping
    reverse_param_names_mapping = {}

    def __init__(
        self,
        config: Ideogram4DiTConfig,
        hf_config: dict[str, Any],
        quant_config: QuantizationConfig | None = None,
        **kwargs,
    ) -> None:
        super().__init__(config, hf_config, **kwargs)
        cfg = self.config
        use_weight_only_fp8_linears = config.use_weight_only_fp8_linears
        self._use_model_dtype_for_rope = config.use_model_dtype_for_rope and (
            quant_config is None or quant_config.get_name() == "bitsandbytes"
        )
        hidden_size = cfg.num_attention_heads * cfg.attention_head_dim
        self.hidden_size = hidden_size
        self.num_attention_heads = cfg.num_attention_heads
        self.num_channels_latents = cfg.in_channels
        self.input_proj = _linear(
            cfg.in_channels,
            hidden_size,
            bias=True,
            quant_config=quant_config,
            prefix="input_proj",
            use_weight_only_fp8_linears=use_weight_only_fp8_linears,
        )
        self.llm_cond_norm = Ideogram4RMSNorm(cfg.llm_features_dim, eps=1e-6)
        self.llm_cond_proj = _linear(
            cfg.llm_features_dim,
            hidden_size,
            bias=True,
            quant_config=quant_config,
            prefix="llm_cond_proj",
            use_weight_only_fp8_linears=use_weight_only_fp8_linears,
        )
        self.t_embedding = Ideogram4EmbedScalar(
            hidden_size,
            input_range=(0.0, 1.0),
            quant_config=quant_config,
            prefix="t_embedding",
            use_weight_only_fp8_linears=use_weight_only_fp8_linears,
        )
        self.adaln_proj = _linear(
            hidden_size,
            cfg.adaln_dim,
            bias=True,
            quant_config=quant_config,
            prefix="adaln_proj",
            use_weight_only_fp8_linears=use_weight_only_fp8_linears,
        )
        self.embed_image_indicator = nn.Embedding(2, hidden_size)
        self.rotary_emb = Qwen3VLTextRotaryEmbedding(
            head_dim=cfg.attention_head_dim,
            rope_theta=cfg.rope_theta,
            mrope_section=cfg.mrope_section,
        )
        self.layers = nn.ModuleList(
            [
                Ideogram4TransformerBlock(
                    hidden_size=hidden_size,
                    intermediate_size=cfg.intermediate_size,
                    num_heads=cfg.num_attention_heads,
                    norm_eps=cfg.norm_eps,
                    adaln_dim=cfg.adaln_dim,
                    supported_attention_backends=self._supported_attention_backends,
                    quant_config=quant_config,
                    prefix=f"layers.{i}",
                    use_weight_only_fp8_linears=use_weight_only_fp8_linears,
                )
                for i in range(cfg.num_layers)
            ]
        )
        self.final_layer = Ideogram4FinalLayer(
            hidden_size=hidden_size,
            out_channels=cfg.in_channels,
            adaln_dim=cfg.adaln_dim,
            quant_config=quant_config,
            prefix="final_layer",
            use_weight_only_fp8_linears=use_weight_only_fp8_linears,
        )

    def post_load_weights(self) -> None:
        inv_freq = self.rotary_emb.inv_freq
        if inv_freq.is_meta:
            cfg = self.config
            inv_freq = 1.0 / (
                cfg.rope_theta
                ** (
                    torch.arange(
                        0,
                        cfg.attention_head_dim,
                        2,
                        dtype=torch.float32,
                        device=self.embed_image_indicator.weight.device,
                    )
                    / cfg.attention_head_dim
                )
            )
        if self._use_model_dtype_for_rope:
            # At image positions starting at 65536, rounding before the
            # position product changes the phase, even though RoPE runs in FP32.
            inv_freq = inv_freq.to(self.embed_image_indicator.weight.dtype)
        self.rotary_emb.register_buffer("inv_freq", inv_freq, persistent=False)

    def project_llm_features(
        self, llm_features: torch.Tensor, indicator: torch.Tensor
    ) -> torch.Tensor:
        """Masked LLM conditioning added to every token; constant within a request."""
        param_dtype = self.embed_image_indicator.weight.dtype
        llm_token_mask = (
            (
                indicator[:, : llm_features.shape[1]].to(torch.long)
                == LLM_TOKEN_INDICATOR
            )
            .to(param_dtype)
            .unsqueeze(-1)
        )
        llm_features = llm_features.to(param_dtype) * llm_token_mask
        llm_features = self.llm_cond_proj(self.llm_cond_norm(llm_features))
        projected = llm_features * llm_token_mask
        if projected.shape[1] != indicator.shape[1]:
            projected = F.pad(
                projected, (0, 0, 0, indicator.shape[1] - projected.shape[1])
            )
        return projected

    def forward(
        self,
        *,
        x: torch.Tensor,
        t: torch.Tensor,
        position_ids: torch.Tensor,
        segment_ids: torch.Tensor,
        indicator: torch.Tensor,
        llm_features: torch.Tensor | None = None,
        llm_cond: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        attn_mask_meta: dict | None = None,
        **kwargs,
    ) -> torch.Tensor:
        # llm_cond: project_llm_features output, which callers may compute once
        if llm_cond is None:
            llm_cond = self.project_llm_features(llm_features, indicator)
        if attn_mask is None:
            attn_mask = segment_ids > 0
        shard = None
        if _sp_size() > 1:
            (
                x,
                llm_cond,
                indicator,
                position_ids,
                attn_mask,
                attn_mask_meta,
                shard,
            ) = _shard_sp_inputs(
                x=x,
                llm_cond=llm_cond,
                indicator=indicator,
                position_ids=position_ids,
                attn_mask=attn_mask,
                attn_mask_meta=attn_mask_meta,
            )
        param_dtype = self.embed_image_indicator.weight.dtype
        x = x.to(param_dtype)
        t = t.to(param_dtype)
        indicator = indicator.to(torch.long)
        output_image_mask = (
            (indicator == OUTPUT_IMAGE_INDICATOR).to(x.dtype).unsqueeze(-1)
        )
        x = x * output_image_mask
        x = self.input_proj(x) * output_image_mask
        t_cond = self.t_embedding(t)
        if t.dim() == 1:
            t_cond = t_cond.unsqueeze(1)
        adaln_input = F.silu(self.adaln_proj(t_cond))
        h = x + llm_cond
        h = h + self.embed_image_indicator(
            (indicator == OUTPUT_IMAGE_INDICATOR).to(torch.long)
        )
        if hasattr(self, "reference_latent_indicator"):
            h = h + self.reference_latent_indicator(
                (indicator == INPUT_IMAGE_LATENT_INDICATOR).long()
            )
        cos, sin = self.rotary_emb(h, position_ids)
        cos = cos.unsqueeze(2)
        sin = sin.unsqueeze(2)
        # ideogram uses -1 padding; varlen meta enables fa packed attention
        if shard is None and attn_mask_meta is None:
            attn_mask_meta = build_varlen_mask_meta(attn_mask)
        num_layers = len(self.layers)
        can_chain_layers = (
            _is_cuda
            and num_layers > 1
            and not torch.compiler.is_compiling()
            and h.is_cuda
            and h.dtype is torch.bfloat16
            and all(
                type(layer) is Ideogram4TransformerBlock
                and not layer._forward_hooks
                and not layer._forward_pre_hooks
                and not FUSED_GATE_RMSNORM.is_enabled(layer)
                and type(layer.attention_norm1.weight.data) is torch.Tensor
                and layer.attention_norm1.weight.is_cuda
                and not getattr(
                    layer.attention_norm1.weight, "_sglang_layerwise_offloaded", False
                )
                and not getattr(
                    layer.adaln_modulation.weight, "_sglang_layerwise_offloaded", False
                )
                for layer in self.layers
            )
        )
        if can_chain_layers:
            mods = self.layers[0].adaln_modulation(adaln_input).chunk(4, dim=-1)
            attn_in: torch.Tensor | None = None
            for i, layer in enumerate(self.layers):
                if i + 1 < num_layers:
                    next_layer = self.layers[i + 1]
                    next_mods = next_layer.adaln_modulation(adaln_input).chunk(
                        4, dim=-1
                    )
                    h, attn_in = layer(
                        h,
                        cos=cos,
                        sin=sin,
                        adaln_input=adaln_input,
                        attn_mask=attn_mask,
                        attn_mask_meta=attn_mask_meta,
                        precomputed_attn_in=attn_in,
                        precomputed_mods=mods,
                        next_norm1=next_layer.attention_norm1,
                        next_scale_msa=next_mods[0],
                    )
                    mods = next_mods
                else:
                    h = layer(
                        h,
                        cos=cos,
                        sin=sin,
                        adaln_input=adaln_input,
                        attn_mask=attn_mask,
                        attn_mask_meta=attn_mask_meta,
                        precomputed_attn_in=attn_in,
                        precomputed_mods=mods,
                    )
        else:
            for layer in self.layers:
                h = layer(
                    h,
                    cos=cos,
                    sin=sin,
                    adaln_input=adaln_input,
                    attn_mask=attn_mask,
                    attn_mask_meta=attn_mask_meta,
                )
        out = self.final_layer(h, c=adaln_input)
        if shard is not None:
            out = (
                _gather_sp_sequence_bcg(out, shard.orig_len)
                if is_in_breakable_cuda_graph()
                else gather_seq(out, shard.orig_len, dim=1)
            )
        return out.to(torch.float32)


class Ideogram46Transformer2DModel(Ideogram4Transformer2DModel):
    _fsdp_forward_methods = ("project_conditioning",)

    def project_conditioning(self, llm_features, indicator, ref_latents=None):
        conditioning = self.project_llm_features(llm_features, indicator)
        if ref_latents is not None:
            start = llm_features.shape[1]
            conditioning[:, start : start + ref_latents.shape[1]] = (
                self.ref_latent_proj(ref_latents.to(conditioning.dtype))
            )
        return conditioning

    @staticmethod
    def resolve_checkpoint_quantization(weight_files):
        from safetensors import safe_open

        from sglang.multimodal_gen.runtime.layers.quantization.bitsandbytes import (
            BitsAndBytesConfig,
        )

        keys = set()
        for path in weight_files:
            with safe_open(path, framework="pt", device="cpu") as shard:
                keys.update(shard.keys())
        suffix = ".weight.quant_state.bitsandbytes__nf4"
        if not any(key.endswith(suffix) for key in keys):
            return None
        # The NF4 export retains each block's AdaLN projection in BF16.
        skip = sorted(
            key.removesuffix(".weight")
            for key in keys
            if key.endswith(".adaln_modulation.weight")
            and key.removesuffix(".weight") + suffix not in keys
        )
        return BitsAndBytesConfig(
            bnb_4bit_compute_dtype="bfloat16",
            bnb_4bit_quant_type="nf4",
            llm_int8_skip_modules=skip,
        )

    def __init__(self, config, hf_config, quant_config=None, **kwargs):
        super().__init__(config, hf_config, quant_config=quant_config, **kwargs)
        self.ref_latent_proj = _linear(
            hf_config["ref_in_channels"],
            self.hidden_size,
            quant_config=quant_config,
            prefix="ref_latent_proj",
            use_weight_only_fp8_linears=config.use_weight_only_fp8_linears,
        )
        self.reference_latent_indicator = nn.Embedding(2, self.hidden_size)


EntryClass = [Ideogram4Transformer2DModel, Ideogram46Transformer2DModel]
