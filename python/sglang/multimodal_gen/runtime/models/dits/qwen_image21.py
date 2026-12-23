# Copyright 2026 Qwen-Image Team and The HuggingFace Team
# SPDX-License-Identifier: Apache-2.0

import math

import torch
from torch import nn

from sglang.kernels.ops.diffusion import (
    BitExactFusionGate,
    can_defer_qwen21_gated_residual,
    can_use_fused_layernorm_modulate,
    can_use_qknorm_complex_rope_cuda,
    can_use_qwen21_gated_resnorm,
    can_use_xpu_layernorm_modulate,
    fused_complex_rope,
    fused_layernorm_modulate,
    fused_packed_silu_mul_bitexact,
    fused_silu_mul_bitexact,
    is_plain_layer_norm,
    qknorm_complex_rope_cuda,
    qknorm_complex_rope_pack_,
    qwen21_gated_resnorm_output_only_raw,
    qwen21_gated_resnorm_raw,
    residual_gate_add,
    tensors_equal,
    xpu_layernorm_modulate,
)
from sglang.kernels.ops.diffusion.rope.qknorm_complex_rope_kv_triton import (
    qknorm_complex_rope_kv,
)
from sglang.kernels.ops.diffusion.rope.qknorm_complex_rope_triton import (
    qknorm_complex_rope,
)
from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.sample.sampling_params import quality_allows
from sglang.multimodal_gen.runtime.breakable_cuda_graph.replay_token import (
    get_current_replay_token,
)
from sglang.multimodal_gen.runtime.distributed import (
    get_sp_world_size,
    get_tp_world_size,
)
from sglang.multimodal_gen.runtime.distributed.communication_op import (
    sequence_model_parallel_all_gather,
)
from sglang.multimodal_gen.runtime.distributed.device_communicators.tp_peer_partial import (
    row_parallel_deferred,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_sp_parallel_rank,
    get_ulysses_parallel_world_size,
)
from sglang.multimodal_gen.runtime.layers.attention import LocalAttention, USPAttention
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA
from sglang.multimodal_gen.runtime.layers.quantization.convrot_int8_comfy_kitchen import (
    ConvRotInt8ComfyKitchenLinearMethod,
    comfy_kitchen_swiglu_mlp,
)
from sglang.multimodal_gen.runtime.layers.rotary_embedding.utils import rope_positions
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context,
    get_forward_context_or_none,
    request_allows_lossless,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.base import CachableDiT
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)

_is_cuda = current_platform.is_cuda()
_is_xpu = current_platform.is_xpu()

fused_inplace_qknorm_rope = None
if _is_xpu:
    try:
        from sgl_kernel import fused_inplace_qknorm_rope
    except ImportError:  # an sgl-kernel-xpu wheel without the op keeps the eager chain
        pass
_is_npu = current_platform.is_npu()

logger = init_logger(__name__)

# Optional wheel operators; a wheel that predates them fails this import and
# the affected site then runs its eager chain.
_npu_silu_mul = None
_npu_rmsnorm_cast_before_weight = None
if _is_npu:
    try:
        from sgl_kernel_npu.operators.diffusion import (
            rmsnorm_cast_before_weight as _npu_rmsnorm_cast_before_weight,
        )
        from sgl_kernel_npu.operators.diffusion import silu_mul as _npu_silu_mul
    except (ImportError, RuntimeError):
        logger.warning_once(
            "sgl_kernel_npu lacks a diffusion operator (silu_mul or "
            "rmsnorm_cast_before_weight); the affected Qwen-Image 2.1 site "
            "falls back to its eager chain."
        )

_ROPE_FUSION = BitExactFusionGate("Qwen-Image 2.1 complex RoPE")
_SILU_MUL_FUSION = BitExactFusionGate("Qwen-Image 2.1 SiLU-mul")
_XPU_MODULATION_FUSION = BitExactFusionGate(
    "Qwen-Image 2.1 XPU LayerNorm modulation", per_signature=True
)
_QK_ROPE_FUSION = BitExactFusionGate("Qwen-Image 2.1 Q/K RMSNorm + complex RoPE")
_KV_ROPE_FUSION = BitExactFusionGate("Qwen-Image 2.1 K RMSNorm + RoPE + KV packing")
_QK_ROPE_CUDA_FUSION = BitExactFusionGate(
    "Qwen-Image 2.1 CUDA Q/K RMSNorm + complex RoPE"
)
_KV_PACK_CUDA_FUSION = BitExactFusionGate(
    "Qwen-Image 2.1 CUDA Q/K RMSNorm + RoPE + KV packing"
)
_KV_PROJECT_INTO_FUSION = BitExactFusionGate(
    "Qwen-Image 2.1 K/V projection written into the packed KV buffers"
)
_QKV_PACK_FUSION = BitExactFusionGate(
    "Qwen-Image 2.1 packed Q/K/V projection written into the packed QKV buffer"
)
_QKV_PACK_CONVROT_INT8_FUSION = BitExactFusionGate(
    "Qwen-Image 2.1 packed convrot_int8 Q/K/V projection over one ConvRot quantisation",
    per_signature=True,
)
_MODULATION_FUSION = BitExactFusionGate("Qwen-Image 2.1 LayerNorm modulation")
_GATED_RESNORM_FUSION = BitExactFusionGate(
    "Qwen-Image 2.1 gated residual + LayerNorm modulation"
)
_GATED_RESNORM_OUTPUT_FUSION = BitExactFusionGate(
    "Qwen-Image 2.1 output gated residual + LayerNorm modulation"
)
_QK_NORM_NPU_FUSION = BitExactFusionGate("Qwen-Image 2.1 Q/K RMSNorm on NPU")


def build_layout(image_slots, image_shapes, axes_dims, device):
    """Expand each condition-image slot to its complete latent grid before denoising."""
    indices, image_indices, positions, segments = [], [], [], []
    cursor = position = image_index = 0
    for text_index, is_image in enumerate(image_slots):
        if not is_image:
            indices.append(text_index)
            positions.append((position, position, position))
            position += 1
            continue
        start = len(indices)
        if start > cursor:
            segments.append((cursor, start, False))
        _, height, width = image_shapes[image_index]
        for h in range(-(height - height // 2), height // 2):
            for w in range(-(width - width // 2), width // 2):
                indices.append(text_index)
                image_indices.append(len(indices) - 1)
                positions.append((position, h, w))
        segments.append((start, len(indices), True))
        cursor = len(indices)
        position += max(height, width)
        image_index += 1
    if image_index != len(image_shapes) - 1:
        raise ValueError("condition-image slots do not match image_shapes")
    if len(indices) > cursor:
        segments.append((cursor, len(indices), False))
    prefix_len = len(indices)
    _, height, width = image_shapes[-1]
    for h in range(-(height - height // 2), height // 2):
        for w in range(-(width - width // 2), width // 2):
            positions.append((position, h, w))
    pos = torch.tensor(positions, device=device, dtype=torch.float32)
    angles = torch.cat(
        [
            pos[:, axis : axis + 1]
            * (10000.0 ** (-torch.arange(0, dim, 2, device=device).float() / dim))
            for axis, dim in enumerate(axes_dims)
        ],
        dim=-1,
    )
    rope = torch.polar(torch.ones_like(angles), angles)
    return dict(
        encoder_seq_len=len(image_slots),
        text_indices=torch.tensor(indices, device=device, dtype=torch.long),
        image_indices=torch.tensor(image_indices, device=device, dtype=torch.long),
        prefix_rope=rope[:prefix_len],
        target_rope=rope[prefix_len:],
        segments=tuple(segments),
    )


def _eager_rope(x, rope):
    z = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(z * rope[None, :, None]).flatten(-2).to(x.dtype)


def apply_rope(x, rope):
    if _is_cuda and x.is_cuda:
        return _ROPE_FUSION.run(
            lambda: fused_complex_rope(x, rope),
            lambda: _eager_rope(x, rope),
            logger=logger,
        )
    return _eager_rope(x, rope)


def apply_qk_norm_rope(x, norm, rope):
    if (
        _is_cuda
        and x.is_cuda
        and not torch.compiler.is_compiling()
        and can_use_qknorm_complex_rope_cuda(x.dtype, x.shape[-1])
        and _QK_ROPE_CUDA_FUSION.can_attempt_once()
    ):
        return _QK_ROPE_CUDA_FUSION.run(
            lambda: qknorm_complex_rope_cuda(
                x, norm.weight, rope, norm.variance_epsilon
            ),
            lambda: apply_rope(norm(x), rope),
            logger=logger,
        )
    if (
        _is_cuda
        and x.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16)
        and x.shape[-1] == 128
    ):
        return _QK_ROPE_FUSION.run(
            lambda: qknorm_complex_rope(x, norm.weight, rope, norm.variance_epsilon),
            lambda: apply_rope(norm(x), rope),
            logger=logger,
        )
    if (
        _is_npu
        and _npu_rmsnorm_cast_before_weight is not None
        and x.is_npu
        and x.dtype in (torch.float16, torch.bfloat16)
    ):
        return _QK_NORM_NPU_FUSION.run(
            lambda: apply_rope(
                _npu_rmsnorm_cast_before_weight(x, norm.weight, norm.variance_epsilon),
                rope,
            ),
            lambda: apply_rope(norm(x), rope),
            logger=logger,
        )
    return apply_rope(norm(x), rope)


def apply_qk_norm_rope_xpu(q, k, norm_q, norm_k, rope):
    """Q/K RMSNorm + complex RoPE in one sgl-kernel-xpu launch, in place on ``q``/``k``.

    The kernel rounds once in fp32 where the eager chain rounds after every op, so only
    requests at the ``lossless`` quality level or above take it. Returns ``(q, k)``, or
    ``None`` (inputs untouched) when the installed wheel has no such op, the operands are
    not ones the kernel takes, or the request asks for the eager numerics.
    """
    if not (
        fused_inplace_qknorm_rope is not None
        and q.device.type == "xpu"
        and q.dtype in (torch.float16, torch.bfloat16)
        and k.dtype == q.dtype
        and q.dim() == 4
        and k.dim() == 4
        and q.shape[:2] == k.shape[:2]
        and q.shape[-1] == k.shape[-1]
        and q.shape[-1] in (64, 128, 256)
        and q.is_contiguous()
        and k.is_contiguous()
        and rope.dtype == torch.complex64
        and rope.shape == (q.shape[1], q.shape[-1] // 2)
        and norm_q.variance_epsilon == norm_k.variance_epsilon
        and norm_q.weight.dtype == q.dtype
        and norm_k.weight.dtype == q.dtype
        and request_allows_lossless()
        and not torch.compiler.is_compiling()
    ):
        return None
    logger.info_once("Qwen-Image 2.1 XPU Q/K RMSNorm + RoPE fusion active")
    batch, seq_len, _, head_dim = q.shape
    # the complex table [S, D/2] as the kernel's [cos | sin] fp32 cache
    cos_sin_cache = torch.view_as_real(rope).transpose(1, 2).reshape(seq_len, head_dim)
    fused_inplace_qknorm_rope(
        q=q,
        k=k,
        q_weight=norm_q.weight,
        k_weight=norm_k.weight,
        cos_sin_cache=cos_sin_cache,
        positions=rope_positions(0, seq_len, batch, q.device),
        is_neox=False,
        eps=norm_q.variance_epsilon,
        head_dim=head_dim,
        rope_dim=head_dim,
    )
    return q, k


def can_project_into(layer, x):
    """A plain bf16 ColumnParallelLinear whose forward is just F.linear on a resident weight."""
    return (
        type(layer) is ColumnParallelLinear
        and isinstance(layer.quant_method, UnquantizedLinearMethod)
        and layer.bias is None
        and not layer.gather_output
        and not layer._forward_pre_hooks
        and not layer._forward_hooks
        and layer.weight.is_cuda
        and layer.weight.dtype is torch.bfloat16
        and layer.weight.is_contiguous()
        and x.dtype is torch.bfloat16
        and x.is_cuda
        and x.is_contiguous()
        and not torch.compiler.is_compiling()
    )


def project_into(layer, x, out):
    """F.linear(x, layer.weight) written into ``out`` (contiguous rows of a larger buffer).

    A contiguous row slice has the same leading dimension as a fresh tensor, so
    cuBLAS receives the same call as the module forward would issue.
    """
    rows = x.shape[0] * x.shape[1]
    torch.mm(x.reshape(rows, x.shape[-1]), layer.weight.t(), out=out.view(rows, -1))
    return out


def can_pack_bf16_projection(layer):
    """A plain bf16 unquantized ColumnParallelLinear that can join a packed storage."""
    return (
        type(layer) is ColumnParallelLinear
        and isinstance(layer.quant_method, UnquantizedLinearMethod)
        and layer.bias is None
        and not layer.gather_output
        and layer.weight.is_cuda
        and layer.weight.dtype is torch.bfloat16
        and layer.weight.dim() == 2
        and layer.weight.is_contiguous()
    )


def can_pack_convrot_int8_projection(layer):
    """A resident convrot_int8 ColumnParallelLinear with a 2-D int8 weight and row scale.

    Layerwise offload leaves a flat placeholder in place of both, hence the dim
    checks -- same reason ``can_project_into`` and ``packed_qkv_weight`` guard.
    """
    from sglang.multimodal_gen.runtime.layers.quantization.convrot_int8_comfy_kitchen import (
        ConvRotInt8ComfyKitchenLinearMethod,
    )

    scale = getattr(layer, "weight_scale", None)
    return (
        type(layer) is ColumnParallelLinear
        and isinstance(layer.quant_method, ConvRotInt8ComfyKitchenLinearMethod)
        and layer.bias is None
        and not layer.gather_output
        and layer.weight.dim() == 2
        and scale is not None
        and scale.dim() == 2
        and layer.weight.is_cuda
        and layer.weight.dtype is torch.int8
        and layer.weight.is_contiguous()
        and scale.dtype is torch.float32
        and scale.is_contiguous()
    )


def can_pack_convrot_int8_qkv(layers):
    """All three are equal-shaped convrot_int8 projections with one group size.

    A single fused call takes exactly one group size, so projections with
    different group sizes cannot share a packed weight. Equal row counts are
    required because ``share_slices`` re-homes every parameter using Q's row
    count before the packed view can be derived again.
    """
    if not all(can_pack_convrot_int8_projection(layer) for layer in layers):
        return False
    first = layers[0]
    rows, input_size = first.weight.shape
    return len({layer.quant_method.group_size for layer in layers}) == 1 and all(
        layer.weight.shape == (rows, input_size)
        and layer.weight_scale.shape == (rows, 1)
        for layer in layers
    )


def share_slices(layers, names, rows):
    """Re-home each attribute on ``layers`` onto one cat'ed [n * rows, ...] storage.

    The parameters keep their names, shapes and values; only their storage
    moves. No reference to the shared storage is kept, so offloading the
    parameters still frees it.
    """
    for name in names:
        packed = torch.cat([getattr(layer, name).data for layer in layers], dim=0)
        for index, layer in enumerate(layers):
            getattr(layer, name).data = packed[index * rows : (index + 1) * rows]


def consecutive_slices_view(tensors):
    """``[n * rows, ...]`` view over equal-shaped consecutive slices of one storage, else None.

    No reference to the storage is kept, so offloading the parameters still
    frees it.
    """
    first = tensors[0]
    if not all(
        t.is_cuda
        and t.is_contiguous()
        and t.shape == first.shape
        and t.dtype is first.dtype
        for t in tensors
    ):
        return None
    base = first.untyped_storage().data_ptr()
    stride = first.numel()
    if not (
        all(t.untyped_storage().data_ptr() == base for t in tensors)
        and all(
            t.storage_offset() == first.storage_offset() + index * stride
            for index, t in enumerate(tensors)
        )
    ):
        return None
    return first.as_strided(
        (len(tensors) * first.shape[0], *first.shape[1:]), first.stride()
    )


class PrefixPad:
    """Rows BCG left-padded onto every cached prefix K/V, read on the host once per forward or graph replay."""

    def __init__(self, rows):
        self.rows = rows
        self.token = self.value = None

    def get(self):
        token = get_current_replay_token()
        if self.value is None or token != self.token:
            self.value, self.token = int(self.rows.item()), token
        return self.value


@eager_on_graph(
    output_factory=lambda attn, q, k, v, prefix_pad: q.new_empty(
        (*q.shape[:-1], v.shape[-1])
    )
)
def attend_past_prefix_pad(attn, q, k, v, prefix_pad):
    # a graph break: the pad varies per request, and skipping it hands the
    # kernel exactly the eager K/V, so padded replays stay bit-exact. Calls the
    # impl like USPAttention does without SP, since its forward is a break too
    rows = prefix_pad.get()
    return attn.attn_impl.forward(
        q, k[:, rows:], v[:, rows:], get_forward_context().attn_metadata
    )


def cat_outputs(outputs, dim=0):
    # torch.cat on a one-element list degrades to a full copy of the tensor.
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=dim)


def projected_residual_gate_add(layer, hidden, residual, gate):
    """``residual_gate_add(residual, layer(hidden), gate)``. On a two-rank TP
    group the row-parallel ``layer``'s all-reduce is folded into the gate
    kernel, which reads both ranks' partial sums."""
    update = row_parallel_deferred(layer, hidden, residual)
    return residual_gate_add(residual, update, gate)


def apply_modulation(x, norm, scale):
    if x.is_cuda and can_use_fused_layernorm_modulate(x.dtype, x.shape[-1]):
        return _MODULATION_FUSION.run(
            lambda: fused_layernorm_modulate(x, scale.squeeze(1), None, norm.eps),
            lambda: norm(x) * (1 + scale),
            logger=logger,
        )
    elif x.is_xpu and can_use_xpu_layernorm_modulate(x.dtype, x.shape[-1]):
        sig = (x.device, x.dtype, x.shape, x.stride(), scale.stride(), norm.eps)
        if torch.compiler.is_compiling() or (
            not _XPU_MODULATION_FUSION.is_verified(sig)
            and torch.xpu.is_current_stream_capturing()
        ):
            return norm(x) * (1 + scale)
        return _XPU_MODULATION_FUSION.run(
            lambda: xpu_layernorm_modulate(x, scale.squeeze(1), None, norm.eps),
            lambda: norm(x) * (1 + scale),
            sig=sig,
            logger=logger,
        )
    return norm(x) * (1 + scale)


def apply_gated_resnorm(residual, update, gate, norm, scale):
    if (
        _is_cuda
        and is_plain_layer_norm(norm, residual.shape[-1])
        and can_use_qwen21_gated_resnorm(residual, update, gate, scale)
        and _GATED_RESNORM_FUSION.can_attempt_once()
    ):

        def _reference():
            updated = residual_gate_add(residual, update, gate)
            return apply_modulation(updated, norm, scale), updated

        return _GATED_RESNORM_FUSION.run(
            lambda: qwen21_gated_resnorm_raw(residual, update, gate, scale, norm.eps),
            _reference,
            equal=tensors_equal,
            logger=logger,
        )
    updated = residual_gate_add(residual, update, gate)
    return apply_modulation(updated, norm, scale), updated


def apply_gated_resnorm_output_only(residual, update, gate, norm, scale):
    if (
        _is_cuda
        and is_plain_layer_norm(norm, residual.shape[-1])
        and can_use_qwen21_gated_resnorm(residual, update, gate, scale)
        and _GATED_RESNORM_OUTPUT_FUSION.can_attempt_once()
    ):
        return _GATED_RESNORM_OUTPUT_FUSION.run(
            lambda: qwen21_gated_resnorm_output_only_raw(
                residual, update, gate, scale, norm.eps
            ),
            lambda: apply_modulation(
                residual_gate_add(residual, update, gate), norm, scale
            ),
            logger=logger,
        )
    return apply_modulation(residual_gate_add(residual, update, gate), norm, scale)


class QwenImage21ZeroCenterRMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x):
        scale = self.weight.float() + 1
        value = x.float()
        return (
            value
            * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
            * scale
        ).to(x.dtype)


class QwenImage21TextProjection(nn.Module):
    def __init__(self, context_dim, dim, eps):
        super().__init__()
        self.text_norm = QwenImage21ZeroCenterRMSNorm(context_dim, eps)
        self.in_layer = nn.Linear(context_dim, dim, bias=False)
        self.out_layer = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        return self.out_layer(
            nn.functional.gelu(self.in_layer(self.text_norm(x)), approximate="tanh")
        )


class QwenImage21TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.timestep_embedder = nn.Module()
        self.timestep_embedder.linear_1 = nn.Linear(256, dim, bias=False)
        self.timestep_embedder.linear_2 = nn.Linear(dim, dim, bias=False)

    def forward(self, t, dtype):
        freq = torch.exp(
            -math.log(10000) * torch.arange(128, device=t.device).float() / 128
        )
        angles = t.float()[:, None] * 1000 * freq
        x = torch.cat([angles.cos(), angles.sin()], dim=-1).to(dtype)
        return self.timestep_embedder.linear_2(
            nn.functional.silu(self.timestep_embedder.linear_1(x))
        )


def _stacked_rows(a, b):
    """[a; b] as one view when ``b`` directly follows ``a`` in the same storage, else None."""
    # Layerwise offload leaves a flat placeholder in place of each weight.
    if not (
        a.dim() == 2
        and a.is_cuda
        and a.shape == b.shape
        and a.is_contiguous()
        and b.is_contiguous()
        and a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
        and b.storage_offset() == a.storage_offset() + a.numel()
    ):
        return None
    return a.as_strided((2 * a.shape[0], a.shape[1]), (a.shape[1], 1))


class QwenImage21FeedForward(nn.Module):
    def __init__(self, dim, ratio, quant_config, prefix):
        super().__init__()
        self.proj = ColumnParallelLinear(
            dim,
            dim * ratio,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.proj",
        )
        self.gate_layer = ColumnParallelLinear(
            dim,
            dim * ratio,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_layer",
        )
        self.out = RowParallelLinear(
            dim * ratio,
            dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.out",
        )

    def pack_gate_up_weights(self):
        """Share gate/up storage for SM120 BF16 or comfy_kitchen INT8 projections.

        Parameter names and shapes stay intact. Views are re-derived from the
        parameters so offload can release the storage, as with packed QKV.
        """
        gate, up = self.gate_layer, self.proj
        if (
            all(
                type(layer) is ColumnParallelLinear
                and isinstance(layer.quant_method, UnquantizedLinearMethod)
                and layer.bias is None
                and not layer.gather_output
                and layer.tp_size == 1
                and layer.weight.is_cuda
                and layer.weight.dtype is torch.bfloat16
                and layer.weight.shape == (12288, 4096)
                and layer.weight.is_contiguous()
                for layer in (gate, up)
            )
            and _is_cuda
            and torch.cuda.get_device_capability(gate.weight.device) == (12, 0)
        ):
            if _stacked_rows(gate.weight, up.weight) is None:
                weight = torch.cat([gate.weight.data, up.weight.data], dim=0)
                gate.weight.data, up.weight.data = weight.chunk(2, dim=0)
            return
        if self.packed_gate_up() is not None:
            return
        if not (
            all(
                type(layer) is ColumnParallelLinear
                and isinstance(layer.quant_method, ConvRotInt8ComfyKitchenLinearMethod)
                and layer.weight.is_cuda
                and layer.weight.dtype is torch.int8
                and layer.weight.dim() == 2
                for layer in (gate, up)
            )
            and gate.weight.shape == up.weight.shape
            and gate.quant_method.group_size == up.quant_method.group_size
        ):
            return
        rows = gate.weight.shape[0]
        weight = torch.cat([gate.weight.data, up.weight.data], dim=0)
        scale = torch.cat([gate.weight_scale.data, up.weight_scale.data], dim=0)
        gate.weight.data, up.weight.data = weight[:rows], weight[rows:]
        gate.weight_scale.data, up.weight_scale.data = scale[:rows], scale[rows:]

    def packed_gate_up(self):
        """The stacked [gate; up] weight and scale views when the comfy_kitchen
        fused MLP can run, else None."""
        gate, up, out = self.gate_layer, self.proj, self.out
        # LoRA wrappers replace the layers; TP > 1 would need the down all-reduce.
        if not (
            type(gate) is ColumnParallelLinear
            and type(up) is ColumnParallelLinear
            and type(out) is RowParallelLinear
            and out.tp_size == 1
            and isinstance(gate.quant_method, ConvRotInt8ComfyKitchenLinearMethod)
            and isinstance(out.quant_method, ConvRotInt8ComfyKitchenLinearMethod)
            and out.weight.dtype is torch.int8
        ):
            return None
        weight = _stacked_rows(gate.weight, up.weight)
        scale = _stacked_rows(gate.weight_scale, up.weight_scale)
        if weight is None or scale is None:
            return None
        return weight, scale

    def _apply(self, fn, recurse=True):
        # .to() and CPU offload rebuild every parameter in its own storage;
        # re-share them once the weights are back on the GPU.
        module = super()._apply(fn, recurse)
        self.pack_gate_up_weights()
        return module

    def forward(self, x, use_packed_bf16=False, project_out=True):
        # project_out=False returns ``out``'s input; the comfy_kitchen MLP never
        # runs then, since it needs a TP group of one.
        # GEMM width can change rounding. Only use the measured target lengths;
        # exact/lossless and conditioning prefixes keep separate projections.
        if (
            use_packed_bf16
            and not torch.compiler.is_compiling()
            and x.dim() == 3
            and x.shape[0] == 1
            and x.shape[1] in (1024, 4096)
            and can_project_into(self.gate_layer, x)
            and can_project_into(self.proj, x)
            and x.device == self.gate_layer.weight.device == self.proj.weight.device
        ):
            weight = _stacked_rows(self.gate_layer.weight, self.proj.weight)
            if weight is not None:
                hidden = fused_packed_silu_mul_bitexact(nn.functional.linear(x, weight))
                return self.out(hidden)[0] if project_out else hidden
        # Storage-identity checks cannot be traced; a compiled graph keeps the
        # separate projections.
        packed = None if torch.compiler.is_compiling() else self.packed_gate_up()
        if packed is not None:
            return comfy_kitchen_swiglu_mlp(
                x, *packed, self.gate_layer.quant_method.group_size, self.out
            )
        gate, value = self.gate_layer(x)[0], self.proj(x)[0]
        if _is_cuda and gate.dtype is torch.bfloat16:
            hidden = _SILU_MUL_FUSION.run(
                lambda: fused_silu_mul_bitexact(gate, value),
                lambda: nn.functional.silu(gate) * value,
                logger=logger,
            )
        elif (
            _is_npu
            and _npu_silu_mul is not None
            and gate.is_npu
            and gate.dtype is torch.bfloat16
        ):
            hidden = _SILU_MUL_FUSION.run(
                lambda: _npu_silu_mul(gate, value),
                lambda: nn.functional.silu(gate) * value,
                logger=logger,
            )
        else:
            hidden = nn.functional.silu(gate) * value
        return self.out(hidden)[0] if project_out else hidden


class QwenImage21Attention(nn.Module):
    def __init__(self, ac, quant_config, prefix):
        super().__init__()
        dim = ac.hidden_size
        self.heads = ac.num_attention_heads // get_tp_world_size()
        self.head_dim = ac.attention_head_dim
        self.to_q = ColumnParallelLinear(
            dim, dim, bias=False, quant_config=quant_config, prefix=f"{prefix}.to_q"
        )
        self.to_k = ColumnParallelLinear(
            dim, dim, bias=False, quant_config=quant_config, prefix=f"{prefix}.to_k"
        )
        self.to_v = ColumnParallelLinear(
            dim, dim, bias=False, quant_config=quant_config, prefix=f"{prefix}.to_v"
        )
        self.to_out = nn.ModuleList(
            [
                RowParallelLinear(
                    dim,
                    dim,
                    bias=False,
                    quant_config=quant_config,
                    prefix=f"{prefix}.to_out.0",
                )
            ]
        )
        self.norm_q = RMSNorm(
            self.head_dim, ac.eps, cast_x_before_out_mul=True, force_native=True
        )
        self.norm_k = RMSNorm(
            self.head_dim, ac.eps, cast_x_before_out_mul=True, force_native=True
        )
        backends = QwenImage21Transformer2DModel._supported_attention_backends
        self.local_attn = LocalAttention(
            self.heads, self.head_dim, supported_attention_backends=backends
        )
        self.target_attn = USPAttention(
            self.heads,
            self.head_dim,
            supported_attention_backends=backends,
            global_num_heads=ac.num_attention_heads,
        )

    def pack_qkv_weights(self):
        """Share one [3C, C] storage between to_q/to_k/to_v so one GEMM projects all three.

        The parameters keep their names and shapes (state_dict, LoRA merge and
        weight updates that copy in place all stay valid); only their storage
        moves. No reference to the shared storage is kept: ``packed_qkv_weight``
        re-derives the [3C, C] view from the parameters, so offloading them
        frees the whole buffer. Layers that are not plain bf16 unquantized
        projections are left alone and the packed path stays off.

        convrot_int8 projections pack the same way, plus the matching [3C, 1]
        fp32 row scales, so one ConvRot covers all three projections.
        """
        layers = (self.to_q, self.to_k, self.to_v)
        if self.packed_qkv_weight() is not None:
            return
        if self.packed_convrot_int8_qkv_weight() is not None:
            return
        if can_pack_convrot_int8_qkv(layers):
            share_slices(layers, ("weight", "weight_scale"), self.to_q.weight.shape[0])
            return
        if not (
            all(can_pack_bf16_projection(layer) for layer in layers)
            and all(layer.weight.shape == self.to_q.weight.shape for layer in layers)
        ):
            return
        share_slices(layers, ("weight",), self.to_q.weight.shape[0])

    def packed_qkv_weight(self):
        """The [3C, C] bf16 view over to_q/to_k/to_v when they are consecutive slices of one storage, else None."""
        # LoRA wrappers keep the projection, and its quant method, in base_layer.
        if not all(
            isinstance(
                (
                    layer.base_layer if isinstance(layer, BaseLayerWithLoRA) else layer
                ).quant_method,
                UnquantizedLinearMethod,
            )
            for layer in (self.to_q, self.to_k, self.to_v)
        ):
            return None
        q, k, v = self.to_q.weight, self.to_k.weight, self.to_v.weight
        # Layerwise offload leaves a flat placeholder in place of each weight,
        # and the packed view is bf16 only.
        if q.dim() != 2 or q.dtype is not torch.bfloat16:
            return None
        return consecutive_slices_view([q, k, v])

    def packed_convrot_int8_qkv_weight(self):
        """The ([3C, C] int8, [3C, 1] fp32) views over packed convrot_int8 Q/K/V, else None."""
        layers = (self.to_q, self.to_k, self.to_v)
        if not can_pack_convrot_int8_qkv(layers):
            return None
        weight = consecutive_slices_view([layer.weight for layer in layers])
        scale = consecutive_slices_view([layer.weight_scale for layer in layers])
        if weight is None or scale is None:
            return None
        return weight, scale

    def _apply(self, fn, recurse=True):
        # .to() and CPU offload rebuild every parameter in its own storage;
        # re-share them once the weights are back on the GPU so the packed
        # projection survives the round trip (a no-op anywhere else).
        module = super()._apply(fn, recurse)
        self.pack_qkv_weights()
        return module

    def project_qkv(self, x):
        q = self.to_q(x)[0].unflatten(-1, (self.heads, self.head_dim))
        k = self.to_k(x)[0].unflatten(-1, (self.heads, self.head_dim))
        v = self.to_v(x)[0].unflatten(-1, (self.heads, self.head_dim))
        return q, k, v

    def qkv(self, x, rope):
        q, k, v = self.project_qkv(x)
        fused = apply_qk_norm_rope_xpu(q, k, self.norm_q, self.norm_k, rope)
        if fused is not None:
            return *fused, v
        return (
            apply_qk_norm_rope(q, self.norm_q, rope),
            apply_qk_norm_rope(k, self.norm_k, rope),
            v,
        )

    def _pack_kv_cuda(self, q, k, v, rope, kp, vp, k_out=None, v_out=None):
        """One CUDA launch: Q normed+roped in place, K normed+roped and V packed behind the prefix.

        With ``k_out``/``v_out`` the projection already wrote the raw K/V into
        rows ``[P:]`` (``k``/``v`` are those views), so K is normalized in place
        and V is not copied. Returns ``(q, k_out, v_out)`` or ``None`` when the
        dtype/head dimension is unsupported. The first call also runs the eager chain and
        keeps its result on a mismatch.
        """
        if not (
            _is_cuda
            and q.is_cuda
            and not torch.compiler.is_compiling()
            and can_use_qknorm_complex_rope_cuda(q.dtype, self.head_dim)
        ):
            return None
        eps = self.norm_k.variance_epsilon
        if self.norm_q.variance_epsilon != eps:
            return None
        prefix = kp.shape[1]
        if k_out is None:
            k_out = k.new_empty(k.shape[0], prefix + k.shape[1], *k.shape[2:])
            v_out = torch.empty_like(k_out)
            k_src, v_src = k, v
        else:
            k_src, v_src = None, None
        reference = None
        if not _KV_PACK_CUDA_FUSION.verified:
            reference = (
                apply_rope(self.norm_q(q), rope),
                torch.cat([kp, apply_rope(self.norm_k(k), rope)], 1),
                torch.cat([vp, v], 1),
            )
        qknorm_complex_rope_pack_(
            q,
            k_out,
            v_out,
            self.norm_q.weight,
            self.norm_k.weight,
            rope,
            kp,
            vp,
            k_src,
            v_src,
            eps,
        )
        if reference is None:
            return q, k_out, v_out
        return _KV_PACK_CUDA_FUSION.accept_or_fallback(
            (q, k_out, v_out), reference, equal=tensors_equal, logger=logger
        )

    def _project_qkv_packed(self, x, layouts, caches):
        """One GEMM writes Q, K and V into a ``[1, P+S, 3C]`` buffer; ``None`` keeps the plain path.

        Q/K/V become column views with token stride ``3C`` (heads stay contiguous);
        the fused norm + RoPE kernel and SDPA both accept that layout. The first
        call compares every slice against the module forwards.
        """
        # Storage-identity checks and the one-shot verification cannot be traced;
        # a compiled graph keeps the plain projections instead of breaking here.
        if torch.compiler.is_compiling():
            return None
        layers = (self.to_q, self.to_k, self.to_v)
        packed = self.packed_qkv_weight()
        if not (
            packed is not None
            and x.shape[0] == 1
            and len(layouts) == 1
            and get_sp_world_size() == 1
            and _QKV_PACK_FUSION.can_attempt_once()
            and all(can_project_into(layer, x) for layer in layers)
        ):
            return None
        cache = caches[0]
        prefix = cache["key"].shape[1] if cache else layouts[0]["prefix_rope"].shape[0]
        seq = x.shape[1]
        rows = packed.shape[0] // 3
        # a buffer kept by an image-conditioned prefill still holds the prefix K/V rows
        buffer = cache.get("qkv") if cache else None
        if buffer is None:
            buffer = x.new_empty(1, prefix + seq, 3 * rows)
        torch.mm(x.view(seq, x.shape[-1]), packed.t(), out=buffer[0, prefix:])
        q = buffer[:, prefix:, :rows].view(1, seq, self.heads, self.head_dim)
        k_out = buffer[:, :, rows : 2 * rows].view(
            1, prefix + seq, self.heads, self.head_dim
        )
        v_out = buffer[:, :, 2 * rows :].view(
            1, prefix + seq, self.heads, self.head_dim
        )
        k, v = k_out[:, prefix:], v_out[:, prefix:]
        if not _QKV_PACK_FUSION.verified:
            reference = tuple(
                layer(x)[0].unflatten(-1, (self.heads, self.head_dim))
                for layer in layers
            )
            accepted = _QKV_PACK_FUSION.accept_or_fallback(
                (q, k, v), reference, equal=tensors_equal, logger=logger
            )
            if accepted is reference:
                return None
        return q, k, v, k_out, v_out, buffer

    def _project_qkv_packed_convrot_int8(self, x, layouts, caches):
        """convrot_int8 twin of ``_project_qkv_packed``: one ConvRot + IMMA GEMM for Q/K/V.

        ConvRot quantises the activation independently of the output columns, so
        the single [3C, C] GEMM is bit-exact against the three [C, C] ones while
        skipping two redundant activation quantisations per block. K/V stay plain
        views here: ``_pack_kv_cuda`` allocates its prefix-padded buffers itself,
        exactly as it does on the unfused path. Every distinct GEMM signature
        compares its outputs against the module forwards before being reused.
        """
        # Storage-identity checks and first-sight verification cannot be traced;
        # a compiled graph keeps the plain projections instead of breaking here.
        if torch.compiler.is_compiling():
            return None
        packed = self.packed_convrot_int8_qkv_weight()
        if not (
            packed is not None
            and x.shape[0] == 1
            and len(layouts) == 1
            and get_sp_world_size() == 1
        ):
            return None
        from sglang.multimodal_gen.runtime.layers.quantization.convrot_int8_comfy_kitchen import (
            int8_linear,
        )

        weight, scale = packed
        seq = x.shape[1]
        rows = weight.shape[0] // 3
        group_size = self.to_q.quant_method.group_size
        # The packed N=3C GEMM can select a different tile schedule from the
        # separate N=C calls, so verify every distinct GEMM shape. In particular,
        # M changes with resolution and prefix-free target token count.
        signature = (
            tuple(x.shape),
            x.dtype,
            x.device,
            tuple(weight.shape),
            tuple(scale.shape),
            weight.dtype,
            scale.dtype,
            group_size,
            rows,
        )
        if not _QKV_PACK_CONVROT_INT8_FUSION.can_attempt(signature):
            return None
        # Judge the row split on the per-projection width, so the packed call
        # issues exactly the split the separate calls would have.
        projected = int8_linear(
            x.view(seq, x.shape[-1]),
            weight,
            scale,
            group_size,
            split_out_features=rows,
        )
        q = projected[:, :rows].view(1, seq, self.heads, self.head_dim)
        k = projected[:, rows : 2 * rows].view(1, seq, self.heads, self.head_dim)
        v = projected[:, 2 * rows :].view(1, seq, self.heads, self.head_dim)
        if not _QKV_PACK_CONVROT_INT8_FUSION.is_verified(signature):
            reference = tuple(
                layer(x)[0].unflatten(-1, (self.heads, self.head_dim))
                for layer in (self.to_q, self.to_k, self.to_v)
            )
            accepted = _QKV_PACK_CONVROT_INT8_FUSION.accept_or_fallback(
                (q, k, v),
                reference,
                sig=signature,
                equal=tensors_equal,
                logger=logger,
            )
            if accepted is reference:
                return None
        return q, k, v, None, None, None

    def _project_kv_into_buffers(self, x, layouts, caches):
        """Project K/V straight into ``[1, P+S, H, D]`` buffers; ``None`` keeps the plain path."""
        if not (
            x.shape[0] == 1
            and len(layouts) == 1
            and get_sp_world_size() == 1
            and _KV_PROJECT_INTO_FUSION.can_attempt_once()
            and can_project_into(self.to_k, x)
            and can_project_into(self.to_v, x)
        ):
            return None
        cache = caches[0]
        prefix = cache["key"].shape[1] if cache else layouts[0]["prefix_rope"].shape[0]
        k_out = x.new_empty(1, prefix + x.shape[1], self.heads, self.head_dim)
        v_out = torch.empty_like(k_out)
        k = project_into(self.to_k, x, k_out[:, prefix:])
        v = project_into(self.to_v, x, v_out[:, prefix:])
        if not _KV_PROJECT_INTO_FUSION.verified:
            reference = (
                self.to_k(x)[0].unflatten(-1, (self.heads, self.head_dim)),
                self.to_v(x)[0].unflatten(-1, (self.heads, self.head_dim)),
            )
            accepted = _KV_PROJECT_INTO_FUSION.accept_or_fallback(
                (k, v), reference, equal=tensors_equal, logger=logger
            )
            if accepted is reference:
                return reference[0], reference[1], None, None
        return k, v, k_out, v_out

    def attend_target(self, q, k, v, prefix_pad):
        if prefix_pad is None:
            return self.target_attn(q, k, v)
        return attend_past_prefix_pad(self.target_attn, q, k, v, prefix_pad)

    def attend_sample(
        self,
        q,
        k,
        v,
        rope,
        prefix,
        layout,
        cache,
        k_out=None,
        v_out=None,
        prefix_pad=None,
        qkv=None,
    ):
        if cache and qkv is not None and qkv is cache.get("qkv"):
            # rows [0:P] of the kept buffer are this prefix's K/V: only Q and the target K change
            rows = cache["key"].shape[1]
            empty = k_out.new_empty(1, 0, *k_out.shape[2:])
            q = self._pack_kv_cuda(
                q, k, v, rope, empty, empty, k_out[:, rows:], v_out[:, rows:]
            )[0]
            return self.attend_target(q, k_out, v_out, prefix_pad), None
        if cache:
            kp, vp = cache["key"], cache["value"]
            prefix_output = None
        else:
            qp, kp, vp = self.qkv(prefix, layout["prefix_rope"])
            outputs = []
            # text runs are causal; image blocks see the entire preceding sequence and themselves
            for start, end, is_image in layout["segments"]:
                mask = None
                if not is_image:
                    mask = (
                        torch.arange(end, device=q.device)[None, :]
                        <= torch.arange(start, end, device=q.device)[:, None]
                    )
                    mask = mask[None, None]
                outputs.append(
                    self.local_attn(
                        qp[:, start:end], kp[:, :end], vp[:, :end], attn_mask=mask
                    )
                )
            prefix_output = self.to_out[0](cat_outputs(outputs, dim=1).flatten(2))[0]
            if cache is not None:
                cache.update(key=kp, value=vp)
        if get_sp_world_size() == 1 and _KV_PACK_CUDA_FUSION.can_attempt_once():
            cuda_packed = self._pack_kv_cuda(q, k, v, rope, kp, vp, k_out, v_out)
            if cuda_packed is not None:
                if (
                    prefix_output is not None
                    and cache is not None
                    and qkv is not None
                    and prefix_pad is None
                    and _KV_PACK_CUDA_FUSION.verified
                    and any(is_image for _, _, is_image in layout["segments"])
                ):
                    # an image prefix is as long as the target: copying it every step
                    # costs more than keeping the packed buffer for the request
                    rows = kp.shape[1]
                    cache.update(qkv=qkv, key=k_out[:, :rows], value=v_out[:, :rows])
                return self.attend_target(*cuda_packed, prefix_pad), prefix_output
        # The XPU helper only takes XPU tensors and mutates q and k in place; the CUDA K
        # fusion below only takes CUDA tensors, so at most one of them applies to k.
        xpu_qk = apply_qk_norm_rope_xpu(q, k, self.norm_q, self.norm_k, rope)
        if xpu_qk is None:
            q = apply_qk_norm_rope(q, self.norm_q, rope)
        else:
            q, k = xpu_qk
        packed = None
        if (
            get_sp_world_size() == 1
            and _is_cuda
            and k.is_cuda
            and k.dtype in (torch.float16, torch.bfloat16)
            and self.head_dim == 128
            and _KV_ROPE_FUSION.can_attempt_once()
        ):
            packed = qknorm_complex_rope_kv(
                k, self.norm_k.weight, rope, v, kp, vp, self.norm_k.variance_epsilon
            )
            if not _KV_ROPE_FUSION.verified:
                reference = (
                    torch.cat([kp, apply_rope(self.norm_k(k), rope)], 1),
                    torch.cat([vp, v], 1),
                )
                packed = _KV_ROPE_FUSION.accept_or_fallback(
                    packed,
                    reference,
                    equal=tensors_equal,
                    logger=logger,
                )
        if packed is not None:
            out = self.attend_target(q, *packed, prefix_pad)
        else:
            if xpu_qk is None:
                k = apply_qk_norm_rope(k, self.norm_k, rope)
            if prefix_pad is None:
                out = self.target_attn.forward_with_replicated_kv_prefix(
                    q, kp, vp, k, v
                )
            else:
                out = self.attend_target(
                    q, torch.cat([kp, k], 1), torch.cat([vp, v], 1), prefix_pad
                )
        return out, prefix_output

    def _can_overlap_target_projections(self, x):
        if (
            not _is_cuda
            or get_sp_world_size() != 2
            or torch.compiler.is_compiling()
            or torch.is_grad_enabled()
            or get_ulysses_parallel_world_size() != 2
            or get_tp_world_size() != 1
        ):
            return False

        # Leave the head-group pipeline and peer transports in control when enabled.
        if (
            envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS != 0
            or envs.SGLANG_DIFFUSION_FLASHINFER_ULYSSES
            or envs.SGLANG_DIFFUSION_IPC_A2A
            or envs.SGLANG_DIFFUSION_IPC_A2A_MULTI is not False
        ):
            return False

        return (
            not self.target_attn.skip_sequence_parallel
            and self.target_attn.sp_attention_mode == "ulysses"
            and self.heads % 2 == 0
            and x.is_cuda
            and torch.cuda.get_device_capability(x.device) == (12, 0)
            and all(
                can_project_into(layer, x)
                for layer in (self.to_q, self.to_k, self.to_v)
            )
        )

    def forward(
        self, x, ropes, prefixes, layouts, caches, prefix_pad, project_out=True
    ):
        if (
            x.shape[0] == 1
            and len(layouts) == 1
            and prefix_pad is None
            and caches[0]
            and self._can_overlap_target_projections(x)
        ):
            cache = caches[0]
            shape = (self.heads, self.head_dim)
            q = self.to_q(x)[0].unflatten(-1, shape)

            def project_k():
                k = self.to_k(x)[0].unflatten(-1, shape)
                return apply_qk_norm_rope(k, self.norm_k, ropes[0])

            out = self.target_attn.forward_ulysses_kv_prefix(
                apply_qk_norm_rope(q, self.norm_q, ropes[0]),
                cache["key"],
                cache["value"],
                project_k,
                lambda: self.to_v(x)[0].unflatten(-1, shape),
                get_forward_context().attn_metadata,
            ).flatten(2)
            return (self.to_out[0](out)[0] if project_out else out), [None]

        # batch target projections while retaining each sample's unpadded prefix
        packed = self._project_qkv_packed(x, layouts, caches)
        qkv = None
        if packed is None:
            packed = self._project_qkv_packed_convrot_int8(x, layouts, caches)
        if packed is not None:
            q, k, v, k_out, v_out, qkv = packed
        else:
            buffers = self._project_kv_into_buffers(x, layouts, caches)
            if buffers is None:
                q, k, v = self.project_qkv(x)
                k_out = v_out = None
            else:
                q = self.to_q(x)[0].unflatten(-1, (self.heads, self.head_dim))
                k, v, k_out, v_out = buffers
        outputs, prefix_outputs = [], []
        for sample, layout in enumerate(layouts):
            out, prefix_out = self.attend_sample(
                q[sample : sample + 1],
                k[sample : sample + 1],
                v[sample : sample + 1],
                ropes[sample],
                prefixes[sample],
                layout,
                caches[sample],
                k_out=k_out,
                v_out=v_out,
                prefix_pad=prefix_pad,
                qkv=qkv,
            )
            outputs.append(out)
            prefix_outputs.append(prefix_out)
        hidden = cat_outputs(outputs).flatten(2)
        if not project_out:
            return hidden, prefix_outputs
        return self.to_out[0](hidden)[0], prefix_outputs


class QwenImage21TransformerBlock(nn.Module):
    def __init__(self, ac, quant_config, prefix, layer_id):
        super().__init__()
        self._layer_id = layer_id
        self.img_norm1 = nn.LayerNorm(
            ac.hidden_size, eps=ac.eps, elementwise_affine=False
        )
        self.img_norm2 = nn.LayerNorm(
            ac.hidden_size, eps=ac.eps, elementwise_affine=False
        )
        self.attn = QwenImage21Attention(ac, quant_config, f"{prefix}.attn")
        self.img_mlp = QwenImage21FeedForward(
            ac.hidden_size, ac.mlp_ratio, quant_config, f"{prefix}.img_mlp"
        )

    def forward(
        self,
        hidden_states,
        modulation,
        prefix_states,
        prefix_modulation,
        layouts,
        ropes,
        caches,
        prefix_pad,
        use_packed_bf16_mlp=False,
        defer_output_residual=False,
    ):
        # Cache-DiT's UnifiedBlocks forwards the same args to every layer.
        # Slice here so prefix KV stays per-layer after that wrap.
        caches = [cache[self._layer_id] for cache in caches]
        scale1, gate1, scale2, gate2 = modulation
        prefixes = [
            apply_modulation(
                state["hidden_states"], self.img_norm1, prefix_modulation[0]
            )
            if not cache
            else None
            for state, cache in zip(prefix_states, caches, strict=True)
        ]
        # two-rank TP: the block's row-parallel outputs skip their all-reduce
        peer_partials = (
            _is_cuda and get_tp_world_size() == 2 and not torch.compiler.is_compiling()
        )
        if isinstance(hidden_states, tuple):
            normed_hidden, hidden_states = apply_gated_resnorm(
                *hidden_states, self.img_norm1, scale1
            )
        else:
            normed_hidden = apply_modulation(hidden_states, self.img_norm1, scale1)
        attention, prefix_attentions = self.attn(
            normed_hidden,
            ropes,
            prefixes,
            layouts,
            caches,
            prefix_pad,
            project_out=not peer_partials,
        )
        if peer_partials:
            hidden_states = projected_residual_gate_add(
                self.attn.to_out[0], attention, hidden_states, gate1
            )
            hidden_states = projected_residual_gate_add(
                self.img_mlp.out,
                self.img_mlp(
                    apply_modulation(hidden_states, self.img_norm2, scale2),
                    use_packed_bf16=use_packed_bf16_mlp,
                    project_out=False,
                ),
                hidden_states,
                gate2,
            )
        else:
            normed_mlp, hidden_states = apply_gated_resnorm(
                hidden_states, attention, gate1, self.img_norm2, scale2
            )
            mlp_out = self.img_mlp(
                normed_mlp,
                use_packed_bf16=use_packed_bf16_mlp,
            )
            if (
                defer_output_residual
                and can_defer_qwen21_gated_residual(hidden_states, mlp_out, gate2)
                and _GATED_RESNORM_FUSION.can_attempt_once()
            ):
                hidden_states = (hidden_states, mlp_out, gate2)
            else:
                hidden_states = residual_gate_add(hidden_states, mlp_out, gate2)
        for state, attention in zip(prefix_states, prefix_attentions, strict=True):
            if attention is not None:
                _, pg1, ps2, pg2 = prefix_modulation
                normed_prefix, prefix = apply_gated_resnorm(
                    state["hidden_states"], attention, pg1, self.img_norm2, ps2
                )
                state["hidden_states"] = residual_gate_add(
                    prefix,
                    self.img_mlp(normed_prefix),
                    pg2,
                )
        return hidden_states


class QwenImage21OutputNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.linear = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)

    def forward(self, x, temb):
        scale = self.linear(nn.functional.silu(temb))[:, None]
        if isinstance(x, tuple):
            return apply_gated_resnorm_output_only(*x, self.norm, scale)
        return apply_modulation(x, self.norm, scale)


_FUSED_GATE_UP = ".img_mlp.gate_up"


def _split_fused_gate_up_lora(adapter, *, ffn_dim):
    """Map ComfyUI/ai-toolkit ``img_mlp.gate_up`` LoRAs onto ``gate_layer`` and ``proj``.

    ComfyUI's native checkpoint fuses the SwiGLU inputs row-wise as [gate; up],
    so one shared A feeds both halves of B.
    """
    fused_bases = [
        key[: -len(".lora_A")]
        for key in adapter
        if key.endswith(f"{_FUSED_GATE_UP}.lora_A")
    ]
    if not fused_bases:
        return adapter
    split = dict(adapter)
    for fused in fused_bases:
        lora_a = split.pop(f"{fused}.lora_A")
        lora_b = split.pop(f"{fused}.lora_B", None)
        alpha = split.pop(f"{fused}.alpha", None)
        if lora_b is None:
            raise ValueError(f"Qwen-Image 2.1 LoRA is missing {fused}.lora_B")
        if lora_b.dim() != 2 or lora_b.shape[0] != 2 * ffn_dim:
            raise ValueError(
                f"Qwen-Image 2.1 LoRA {fused}.lora_B must be [{2 * ffn_dim}, rank], "
                f"got {list(lora_b.shape)}"
            )
        mlp = fused[: -len(".gate_up")]
        halves = (("gate_layer", lora_b[:ffn_dim]), ("proj", lora_b[ffn_dim:]))
        for name, rows in halves:
            target = f"{mlp}.{name}"
            if f"{target}.lora_A" in split or f"{target}.lora_B" in split:
                raise ValueError(
                    f"Qwen-Image 2.1 LoRA has both {fused} and {target} weights"
                )
            split[f"{target}.lora_A"] = lora_a
            split[f"{target}.lora_B"] = rows.contiguous()
            if alpha is not None:
                split[f"{target}.alpha"] = alpha
    return split


class QwenImage21Transformer2DModel(CachableDiT, LayerwiseOffloadableModuleMixin):
    # PrefixPad reads the row count only at eager attention breaks.
    _bcg_host_inputs = ("prefix_pad",)
    # The padder owns one immutable pack per request, CFG branch and bucket.
    # All graph segments read it without writing to it. Only repeated replays
    # of the same pack into the same graph can omit the input copy.
    _bcg_readonly_inputs = ("prefix_kv",)
    _supported_attention_backends = {
        AttentionBackendEnum.FA,
        AttentionBackendEnum.SAGE_ATTN,
        AttentionBackendEnum.SAGE_ATTN_3,
        AttentionBackendEnum.TORCH_SDPA,
    }
    _fsdp_shard_conditions = [
        lambda name, module: isinstance(module, QwenImage21TransformerBlock)
    ]
    _compile_conditions = _fsdp_shard_conditions
    layer_names = ["transformer_blocks"]
    param_names_mapping = {}
    # Plain nn.Linear outside the blocks: GGUF quantizes them, so dequantize on load.
    gguf_dequantize_prefixes = (
        "img_in.",
        "txt_in.",
        "time_text_embed.",
        "modulation.",
        "norm_out.",
        "proj_out.",
    )

    @staticmethod
    def _bcg_owns_input(tensor: torch.Tensor) -> bool:
        # Direct callers may pass arbitrary aliases as prefix_kv. Only the
        # current branch's private pack has the immutable-after-prefill contract.
        context = get_forward_context_or_none()
        batch = context.forward_batch if context else None
        if not getattr(batch, "extra", None):
            return False
        branch = (
            "qwen21_negative"
            if getattr(batch, "is_cfg_negative", False)
            else "qwen21_positive"
        )
        caches = batch.extra.get(branch, {}).get("prefix_caches")
        if not caches or len(caches) != 1 or not caches[0]:
            return False
        packed = caches[0][0].get("bcg_prefix")
        return packed is not None and packed[1] is tensor

    def __init__(self, config, hf_config, quant_config=None, **kwargs):
        super().__init__(config, hf_config=hf_config, **kwargs)
        ac = self.config
        if ac.patch_size != 1 or not ac.causal_condition or not ac.causal_block:
            raise ValueError(
                "Qwen-Image 2.1 requires patch_size=1, causal_condition=True and causal_block=True"
            )
        self.hidden_size = ac.hidden_size
        self.num_attention_heads = ac.num_attention_heads
        self.num_channels_latents = ac.in_channels
        self.img_in = nn.Linear(ac.in_channels, ac.hidden_size, bias=False)
        self.txt_in = QwenImage21TextProjection(
            ac.context_in_dim, ac.hidden_size, ac.eps
        )
        self.time_text_embed = QwenImage21TimeEmbedding(ac.hidden_size)
        self.modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(ac.hidden_size, ac.hidden_size * 4, bias=False)
        )
        self.num_layers = ac.num_layers
        self.transformer_blocks = nn.ModuleList(
            [
                QwenImage21TransformerBlock(
                    ac, quant_config, f"transformer_blocks.{i}", i
                )
                for i in range(ac.num_layers)
            ]
        )
        self.norm_out = QwenImage21OutputNorm(ac.hidden_size, ac.eps)
        self.proj_out = nn.Linear(ac.hidden_size, ac.out_channels, bias=False)

    def post_load_weights(self):
        super().post_load_weights()
        for block in self.transformer_blocks:
            block.attn.pack_qkv_weights()
            block.img_mlp.pack_gate_up_weights()

    def prepare_lora_adapter(self, adapter):
        return _split_fused_gate_up_lora(
            adapter, ffn_dim=self.config.hidden_size * self.config.mlp_ratio
        )

    @staticmethod
    def _can_defer_block_boundary(blocks, norm_out) -> bool:
        if (
            not _is_cuda
            or get_tp_world_size() == 2
            or torch.compiler.is_compiling()
            or nn.modules.module._global_forward_pre_hooks
            or nn.modules.module._global_forward_hooks
            or type(norm_out) is not QwenImage21OutputNorm
            or norm_out._forward_pre_hooks
            or norm_out._forward_hooks
        ):
            return False
        return all(
            type(block) is QwenImage21TransformerBlock
            and not block._forward_pre_hooks
            and not block._forward_hooks
            for block in blocks
        )

    def prepare_modulation(self, temb):
        # All blocks share these gates. Preserve the native tanh and its dtype,
        # but compute it once per timestep instead of once per block.
        scale1, gate1, scale2, gate2 = self.modulation(temb)[:, None].chunk(4, dim=-1)
        return scale1, gate1.tanh(), scale2, gate2.tanh()

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        timestep,
        layouts,
        condition_latents=None,
        prefix_caches=None,
        prefix_kv=None,
        prefix_pad=None,
        **kwargs,
    ):
        forward_batch = get_forward_context().forward_batch
        use_packed_bf16_mlp = forward_batch is not None and quality_allows(
            forward_batch.sampling_params.quality, "high"
        )
        if isinstance(encoder_hidden_states, list):
            encoder_hidden_states = encoder_hidden_states[0]
        if prefix_kv is not None:
            # The per-layer views alias the BCG input and must stay read-only.
            prefix_caches = [
                [
                    {"key": key, "value": value}
                    for key, value in prefix_kv.unflatten(0, (-1, 2))
                ]
            ]
        sp = get_sp_world_size()
        target_len = hidden_states.shape[1]
        if target_len % sp:
            raise ValueError(
                f"target token count {target_len} must be divisible by SP degree {sp}"
            )
        local_len = target_len // sp
        rank = get_sp_parallel_rank()
        start, end = rank * local_len, (rank + 1) * local_len
        images = self.img_in(hidden_states[:, start:end])
        temb = self.time_text_embed((timestep.to(images.dtype) / 1000), images.dtype)
        modulation = self.prepare_modulation(temb)
        prefix_modulation = None
        if prefix_caches is None or any(not cache[0] for cache in prefix_caches):
            zero_temb = self.time_text_embed(
                timestep.new_zeros(1).to(images.dtype), images.dtype
            )
            prefix_modulation = self.prepare_modulation(zero_temb)
        if prefix_caches is None:
            prefix_caches = [[None] * self.num_layers for _ in layouts]
        prefix_states, ropes = [], []
        for sample, layout in enumerate(layouts):
            prefix = None
            if not prefix_caches[sample][0]:
                prefix = self.txt_in(
                    encoder_hidden_states[
                        sample : sample + 1, : layout["encoder_seq_len"]
                    ]
                ).index_select(1, layout["text_indices"])
                if condition_latents is not None:
                    prefix[:, layout["image_indices"]] = self.img_in(
                        condition_latents[sample : sample + 1]
                    )
            prefix_states.append({"hidden_states": prefix})
            ropes.append(layout["target_rope"][start:end])
        if prefix_pad is not None:
            prefix_pad = PrefixPad(prefix_pad)
        # Same extras for every block so Cache-DiT's UnifiedBlocks wrap is valid.
        # Each block slices prefix_caches by _layer_id. Visit once per layer for
        # layerwise offload.
        defer_boundary = self._can_defer_block_boundary(
            self.transformer_blocks, self.norm_out
        )
        for block in self.transformer_blocks:
            if defer_boundary:
                images = block(
                    images,
                    modulation,
                    prefix_states,
                    prefix_modulation,
                    layouts,
                    ropes,
                    prefix_caches,
                    prefix_pad,
                    use_packed_bf16_mlp=use_packed_bf16_mlp,
                    defer_output_residual=True,
                )
            else:
                images = block(
                    images,
                    modulation,
                    prefix_states,
                    prefix_modulation,
                    layouts,
                    ropes,
                    prefix_caches,
                    prefix_pad,
                    use_packed_bf16_mlp=use_packed_bf16_mlp,
                )
        output = self.proj_out(self.norm_out(images, temb))
        if sp > 1:
            output = sequence_model_parallel_all_gather(output, dim=1)
        return output


EntryClass = QwenImage21Transformer2DModel
