"""Runtime adapter for the registered Ascend MegaMoE operators."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional

import torch
import torch.nn.functional as F

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)
from sglang.srt.runtime_context import get_buffer, get_forward, get_resources
from sglang.srt.utils.device import is_npu

if is_npu():
    from sgl_kernel_npu.operators.data_move import format_cast

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher.ascend_ops import _MegaMoEState


_BUFFER_NAME = "ascend_ops_mega_moe"
_MASK_CACHE_ATTR = "_npu_mega_moe_active_masks"
_ROW_INDICES: dict[tuple[torch.device, int], torch.Tensor] = {}
_DUMMY_IDS: dict[tuple[torch.device, int], torch.Tensor] = {}
_STATIC_ACTIVE_MASKS: dict[tuple[torch.device, int, int], torch.Tensor] = {}


def _mega_moe_ops():
    """Resolve (mega_moe, get_symm_buffer_for_mega_moe).

    sgl-kernel-npu exposes these as registered public operators, but wheels
    built before that registration still ship the CANN provider bindings the
    public operator forwards to.
    """
    try:
        from sgl_kernel_npu.operators.moe import (
            get_symm_buffer_for_mega_moe,
            mega_moe,
        )
    except ImportError:
        from cann_ops_transformer.ops import (
            get_symm_buffer_for_mega_moe,
            mega_moe,
        )
    return mega_moe, get_symm_buffer_for_mega_moe


def _get_symm_buffer(layer, x, config, state, quant_mode, quant_dtype):
    """Return the process group's symmetric EP buffer, creating it once.

    The provider registers peermem once per process group, so a group owns
    exactly one buffer: the dispatcher unifies the prefill/decode capacity and
    the expert and quantization geometry is fixed at model load. The group is
    therefore the buffer identity. The resolved buffer is memoized on the
    layer's dispatcher so the forward path does not rebuild it per layer.
    """
    dispatcher = getattr(layer, "dispatcher", None)
    buffer = getattr(dispatcher, "_mega_moe_symm_buffer", None)
    if buffer is not None:
        return buffer

    _, get_symm_buffer_for_mega_moe = _mega_moe_ops()

    buffers = get_buffer(_BUFFER_NAME, dict)
    buffer_args = dict(
        num_experts=config.num_experts,
        num_max_tokens_per_rank=state.buffer_capacity,
        num_topk=state.topk_ids.shape[1],
        hidden=config.hidden_size,
        intermediate_hidden=config.intermediate_size_per_partition,
        max_recv_token_num=0,
        dispatch_quant_mode=quant_mode,
        dispatch_quant_out_dtype=quant_dtype,
    )
    if state.group in buffers:
        registered_args, buffer = buffers[state.group]
        if registered_args != buffer_args:
            raise ValueError(
                "Layers sharing an EP group need the same MegaMoE buffer "
                f"configuration. Registered {registered_args}, got {buffer_args}."
            )
    else:
        # The CANN provider looks up an initialized HCCL communicator.
        backend = state.group._get_backend(x.device)
        rank = torch.distributed.get_rank(state.group)
        if not backend.get_hccl_comm_name(rank, init_comm=True):
            raise RuntimeError("Failed to initialize the MegaMoE EP communicator")
        buffer = get_symm_buffer_for_mega_moe(state.group, **buffer_args)
        buffers[state.group] = buffer_args, buffer
    if dispatcher is not None:
        dispatcher._mega_moe_symm_buffer = buffer
    return buffer


def destroy_mega_moe_buffers() -> None:
    buffers = get_resources().buffers.get(_BUFFER_NAME)
    if buffers:
        torch.npu.synchronize()
        for key in list(buffers):
            _, buffer = buffers[key]
            buffer.destroy()
            del buffers[key]


def prepare_mega_moe_arch22_weights(
    layer, prefix, weight, *, packed_int4=False
) -> bool:
    """Build per-expert NZ tensors for arch22.

    Returns True when the per-expert list is the canonical storage, i.e. the
    caller must release the stacked grouped-matmul weight. Returns False when
    the fused op is inactive (or on arch35), so the stacked weight stays.
    """
    config = getattr(getattr(layer, "dispatcher", None), "moe_ascend_ops_config", None)
    if config is None or not config.uses_fused_op:
        return False

    from sglang.srt.hardware_backend.npu.utils import NPUACLFormat, is_npu_arch35

    if is_npu_arch35():
        return False

    # Slice the original ND tensor before the grouped matmul path casts the
    # entire stack to NZ. Each expert needs its own NZ storage descriptor.
    name = f"_mega_moe_{prefix}_weights"
    previous = getattr(layer, name, None)
    experts = []
    for expert in weight.unbind(0):
        expert = format_cast(
            expert.contiguous(), int(NPUACLFormat.ACL_FORMAT_FRACTAL_NZ)
        )
        if packed_int4:
            expert = expert.view(torch.int32)
        experts.append(expert)
    if previous is None:
        setattr(layer, name, experts)
    else:
        for dest, source in zip(previous, experts, strict=True):
            dest.copy_(source)
    return True


def release_mega_moe_stacked_weight(layer, prefix) -> None:
    """Free the stacked weight once the fused op owns the per-expert list.

    The fused op consumes ``_mega_moe_{prefix}_weights`` directly, so the
    grouped-matmul copy is dead when ``fused_op`` is enabled.
    """
    weight = getattr(layer, f"{prefix}_weight", None)
    if weight is None:
        return
    weight.data = torch.empty(0, dtype=weight.dtype, device=weight.device)


def _arch22_expert_args(layer, prefix, int4, quantized):
    weights = getattr(layer, f"_mega_moe_{prefix}_weights")
    scale = getattr(layer, f"{prefix}_weight_scale", None)
    bias = getattr(layer, f"{prefix}_scale_bias", None)
    if bias is None:
        bias = getattr(layer, f"{prefix}_weight_bias", None)
    scales = None
    if quantized:
        if scale is None:
            raise ValueError(f"Missing {prefix} scales for quantized MegaMoE")
        channels = weights[0].shape[-1] * (8 if int4 else 1)
        scale = scale.flatten(1).contiguous()
        if scale.shape[1] != channels:
            raise ValueError(f"arch22 MegaMoE requires per-channel scales for {prefix}")
        if scale.dtype not in (torch.int64, torch.uint64):
            # CANN consumes one UINT64 per scale, with FP32 bits in the low word.
            scale = scale.float().contiguous().view(torch.int32).to(torch.int64)
            scale = scale & 0xFFFFFFFF
        if int4:
            scale = scale.view(torch.int64) | (1 << 46)
        scales = list(scale.view(torch.uint64).unbind(0))
    if int4 and bias is None:
        raise ValueError(f"arch22 MegaMoE W4A8 requires {prefix} compensation bias")
    if bias is not None and not int4:
        raise ValueError("arch22 MegaMoE supports bias only for W4A8 compensation")
    biases = None
    if bias is not None:
        biases = list(bias.float().flatten(1).contiguous().unbind(0))
    return weights, scales, biases


def _arch35_expert_args(layer, prefix):
    weight = getattr(layer, f"{prefix}_weight")
    scale = getattr(layer, f"{prefix}_weight_scale", None)
    if scale is None:
        scale = getattr(layer, f"{prefix}_weight_scale_inv", None)
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if (
        e8m0 is None
        or scale is None
        or scale.dtype not in (torch.uint8, e8m0)
        or scale.ndim != 4
        or scale.shape[-1] != 2
    ):
        raise ValueError(f"arch35 MegaMoE requires paired E8M0 scales for {prefix}")
    # The grouped matmul path stores transposed views of the original NZ
    # weights and [E, N, K/64, 2] scales. Restore the original view for CANN.
    return [weight.transpose(-1, -2)], [scale.transpose(1, 2).view(e8m0)], None


def _activation_args(config):
    clamp = config.gemm1_clamp_limit
    alpha = config.gemm1_alpha
    if config.activation == "situ":
        params = {"beta": 4.0 if alpha is None else alpha}
        if clamp is not None:
            params["linear_beta"] = clamp
        return {"activation": "situglu", "activation_params": params}
    if config.activation == "npu_swiglu_oai":
        return {
            "activation": "swigluoai",
            "activation_clamp": clamp,
            "activation_params": {
                "alpha": 1.702 if alpha is None else alpha,
                "beta": 1.0,
            },
        }
    if config.activation != "silu":
        raise ValueError(f"Unsupported MegaMoE activation {config.activation!r}")
    if clamp is not None:
        return {"activation": "swiglustep", "activation_clamp": clamp}
    limit = config.swiglu_limit
    if limit is not None and limit > 0:
        return {"activation": "swiglu", "activation_clamp": limit}
    return {"activation": "swiglu"}


def _prepare_inputs(x, ids, weights, capacity, is_arch35):
    rows, topk = ids.shape
    ids = ids.to(torch.int32).contiguous()
    weights = weights.float().contiguous()
    active = (ids >= 0).all(dim=-1) & (weights != 0).any(dim=-1)
    # Graph padding can use -1 or repeated expert IDs. The provider requires
    # valid, distinct IDs even for rows with zero routing weights.
    dummy_ids = torch.arange(topk, device=ids.device, dtype=torch.int32)
    ids = torch.where(active[:, None], ids, dummy_ids)
    weights = torch.where(active[:, None], weights, 0)
    if is_arch35:
        x = torch.where(active[:, None], x, 0)
    padded_rows = max(rows, 1) if is_arch35 else capacity
    pad = padded_rows - rows
    if pad:
        x = F.pad(x, (0, 0, 0, pad))
        ids = torch.cat((ids, dummy_ids.expand(pad, topk)), dim=0)
        weights = F.pad(weights, (0, 0, 0, pad))
        active = torch.cat((active, active.new_zeros((pad,))))
    # arch35 accepts the local row count and disallows x_active_mask. Keep one
    # zero-weight dummy on an empty rank so URMA can still run the collective.
    return x.contiguous(), ids, weights, None if is_arch35 else active.to(torch.int8)


def _resolve_num_token_non_padded() -> Optional[torch.Tensor]:
    if not has_forward_context():
        return None
    get_bound = get_forward_context().moe_num_token_non_padded
    return get_bound() if get_bound is not None else None


def _is_arch22_ascendc_active(mega_moe_fn) -> bool:
    if not getattr(mega_moe_fn, "__module__", "").startswith("sgl_kernel_npu"):
        return False
    choice = os.environ.get("SGL_MEGA_MOE_ARCH22_IMPL", "ascendc").strip().lower()
    if choice not in ("ascendc", "auto", "1"):
        return False
    return hasattr(torch.ops.npu, "sgl_mega_moe")


def _can_fast_prepare(
    x: torch.Tensor,
    state: _MegaMoEState,
    config: MoeRunnerConfig,
    is_arch35: bool,
    quantized: bool,
    int4: bool,
    mega_moe_fn,
    num_token_non_padded: Optional[torch.Tensor],
) -> bool:
    if (
        not envs.SGLANG_NPU_MEGA_MOE_FAST_PREP.get()
        or is_arch35
        or not quantized
        or not state.valid_topk_ids
        or state.ep_size < 2
        or not _is_arch22_ascendc_active(mega_moe_fn)
    ):
        return False
    ids, weights = state.topk_ids, state.topk_weights
    if x.dim() != 2 or ids.dim() != 2 or weights.dim() != 2:
        return False
    rows = x.shape[0]
    if not (0 < rows <= state.buffer_capacity):
        return False
    if ids.shape[0] != rows or weights.shape[0] != rows:
        return False
    if ids.shape[1] != weights.shape[1] or not (0 < ids.shape[1] <= config.num_experts):
        return False
    if num_token_non_padded is not None and (
        num_token_non_padded.device != x.device or num_token_non_padded.numel() != 1
    ):
        return False
    return True


def _supports_compact_index_rows(
    state: _MegaMoEState, num_experts: int, topk: int, int4: bool
) -> bool:
    # Mirrors SupportsA3CompactIndexShape(batched=False) in mega_moe_tiling_a2a3.h.
    # Without CompactIndex, A3 legacy peermem offsets derive from local M, so M
    # must stay padded to capacity to keep every EP rank's window layout identical.
    return (
        not int4
        and state.ep_size <= 16
        and 0 < num_experts <= 1024
        and 0 < topk <= 8
        and state.buffer_capacity * topk <= 4096
    )


def _row_indices(rows: int, device: torch.device) -> torch.Tensor:
    key = (device, rows)
    index = _ROW_INDICES.get(key)
    if index is None:
        index = torch.arange(rows, dtype=torch.int32, device=device)
        _ROW_INDICES[key] = index
    return index


def _dummy_ids(topk: int, device: torch.device) -> torch.Tensor:
    key = (device, topk)
    ids = _DUMMY_IDS.get(key)
    if ids is None:
        ids = torch.arange(topk, dtype=torch.int32, device=device)
        _DUMMY_IDS[key] = ids
    return ids


def _get_active_mask(rows: int, num_token_non_padded: torch.Tensor) -> torch.Tensor:
    # Computed once per ForwardBatch: during full-graph capture the comparison
    # reads the static count buffer, so replay refreshes the shared mask while
    # every MegaMoE layer reuses the same tensor with zero per-layer mask ops.
    forward_batch = get_forward().forward_batch
    key = (rows, num_token_non_padded.data_ptr())
    if forward_batch is not None:
        cache = getattr(forward_batch, _MASK_CACHE_ATTR, None)
        if cache is not None and key in cache:
            return cache[key]
    mask = (_row_indices(rows, num_token_non_padded.device) < num_token_non_padded).to(
        torch.int8
    )
    if forward_batch is not None:
        cache = getattr(forward_batch, _MASK_CACHE_ATTR, None)
        if cache is None:
            cache = {}
            setattr(forward_batch, _MASK_CACHE_ATTR, cache)
        cache[key] = mask
    return mask


def _get_static_active_mask(
    mask_rows: int, active_rows: int, device: torch.device
) -> torch.Tensor:
    key = (device, mask_rows, active_rows)
    mask = _STATIC_ACTIVE_MASKS.get(key)
    if mask is None:
        mask = torch.zeros(mask_rows, dtype=torch.int8, device=device)
        if active_rows > 0:
            mask[:active_rows] = 1
        _STATIC_ACTIVE_MASKS[key] = mask
    return mask


def _prepare_inputs_fast(
    x: torch.Tensor,
    state: _MegaMoEState,
    num_experts: int,
    int4: bool,
    num_token_non_padded: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    rows = x.shape[0]
    topk = state.topk_ids.shape[1]
    ids = state.topk_ids.to(torch.int32).contiguous()
    weights = state.topk_weights.float().contiguous()

    if not _supports_compact_index_rows(state, num_experts, topk, int4) and (
        rows < state.buffer_capacity
    ):
        pad = state.buffer_capacity - rows
        x = F.pad(x, (0, 0, 0, pad))
        ids = torch.cat((ids, _dummy_ids(topk, ids.device).expand(pad, topk)), dim=0)
        weights = F.pad(weights, (0, 0, 0, pad))
        mask_rows = state.buffer_capacity
    else:
        mask_rows = rows

    if num_token_non_padded is not None:
        mask = _get_active_mask(mask_rows, num_token_non_padded)
    elif rows < mask_rows:
        mask = _get_static_active_mask(mask_rows, rows, x.device)
    else:
        mask = None
    return x.contiguous(), ids, weights, mask


def run_mega_moe(
    x: torch.Tensor, config: MoeRunnerConfig, state: _MegaMoEState
) -> torch.Tensor:
    mega_moe, _ = _mega_moe_ops()

    from sglang.srt.hardware_backend.npu.quantization.dtype_utils import (
        _get_float4_e2m1fn_x2_dtype,
    )
    from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
        NPUMXFP8MoEMethod,
        NPUUnquantMoEMethod,
        NPUW4A8Int8MoEMethod,
        NPUW4A8MXFP4MoEMethod,
        NPUW8A8Int8MoEMethod,
    )
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    layer = config.layer
    kernel = layer.w2_kernel
    is_arch35 = is_npu_arch35()
    rows = x.shape[0]
    weight_types = {}
    quantized = False
    int4 = False
    if is_arch35 and isinstance(kernel, (NPUMXFP8MoEMethod, NPUW4A8MXFP4MoEMethod)):
        quant_mode, quant_dtype = 4, torch.float8_e4m3fn
        w13, s13, b13 = _arch35_expert_args(layer, "w13")
        w2, s2, b2 = _arch35_expert_args(layer, "w2")
        if isinstance(kernel, NPUW4A8MXFP4MoEMethod):
            fp4 = _get_float4_e2m1fn_x2_dtype()
            if type(fp4) is not int:
                raise RuntimeError("MegaMoE W4A8 requires the torch_npu FP4 enum")
            weight_types = {"weight1_type": fp4, "weight2_type": fp4}
    elif not is_arch35 and isinstance(
        kernel, (NPUUnquantMoEMethod, NPUW4A8Int8MoEMethod, NPUW8A8Int8MoEMethod)
    ):
        quantized = not isinstance(kernel, NPUUnquantMoEMethod)
        int4 = isinstance(kernel, NPUW4A8Int8MoEMethod)
        quant_mode, quant_dtype = (2, torch.int8) if quantized else (0, None)
        w13, s13, b13 = _arch22_expert_args(layer, "w13", int4, quantized)
        w2, s2, b2 = _arch22_expert_args(layer, "w2", int4, quantized)
    else:
        raise NotImplementedError(
            f"ascend_ops fused_op does not support {type(kernel).__name__} "
            f"on {'arch35' if is_arch35 else 'arch22'}"
        )

    num_token_non_padded = _resolve_num_token_non_padded()
    if _can_fast_prepare(
        x,
        state,
        config,
        is_arch35,
        quantized,
        int4,
        mega_moe,
        num_token_non_padded,
    ):
        x, ids, weights, mask = _prepare_inputs_fast(
            x, state, config.num_experts, int4, num_token_non_padded
        )
    else:
        x, ids, weights, mask = _prepare_inputs(
            x,
            state.topk_ids,
            state.topk_weights,
            state.buffer_capacity,
            is_arch35,
        )
    output, _ = mega_moe(
        x=x,
        topk_ids=ids,
        topk_weights=weights,
        l1_weights=w13,
        l2_weights=w2,
        sym_buffer=_get_symm_buffer(layer, x, config, state, quant_mode, quant_dtype),
        l1_weights_sf=s13,
        l2_weights_sf=s2,
        l1_bias=b13,
        l2_bias=b2,
        x_active_mask=mask,
        **_activation_args(config),
        **weight_types,
    )
    return output[:rows]
