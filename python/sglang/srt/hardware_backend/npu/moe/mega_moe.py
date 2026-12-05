"""Runtime adapter for the registered Ascend MegaMoE operators."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import torch.nn.functional as F

from sglang.srt.runtime_context import get_buffer, get_resources

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher.ascend_ops import _MegaMoEState


_BUFFER_NAME = "ascend_ops_mega_moe"


class _BufferRegistration(NamedTuple):
    handle: Any
    geometry: dict
    capacity: int
    provider: str = "cann"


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


def _get_symm_buffer(layer, x, config, state, quant_mode, quant_dtype, is_arch35):
    """Return the process group's symmetric EP buffer, creating it once.

    CANN registers one buffer per group. DeepGEMM supports multiple named
    registrations on the same communicator. Give the draft its own allocation
    so its routing geometry and graph-bound pointers persist across target
    forwards. Layers of each model reuse their model's registration.
    """
    dispatcher = getattr(layer, "dispatcher", None)
    buffer = getattr(dispatcher, "_mega_moe_symm_buffer", None)
    if buffer is not None:
        return buffer

    buffers = get_buffer(_BUFFER_NAME, dict)
    geometry = dict(
        num_experts=config.num_experts,
        num_topk=state.topk_ids.shape[1],
        hidden=config.hidden_size,
        intermediate_hidden=config.intermediate_size_per_partition,
        dispatch_quant_mode=quant_mode,
        dispatch_quant_out_dtype=quant_dtype,
    )
    capacity = state.buffer_capacity
    key = state.group
    if state.provider == "deepgemm":
        # Match the shared weight pairs passed to this model's vendor call.
        geometry["num_shared_experts"] = int(
            getattr(layer, "_ascend_shared_weights", None) is not None
        )
        if getattr(layer, "is_draft", False):
            key = (state.group, "deepgemm_draft")
    registered = buffers.get(key)
    if registered is None:
        # The CANN provider looks up an initialized HCCL communicator.
        backend = state.group._get_backend(x.device)
        rank = torch.distributed.get_rank(state.group)
        if not backend.get_hccl_comm_name(rank, init_comm=True):
            raise RuntimeError("Failed to initialize the MegaMoE EP communicator")
        if state.provider == "deepgemm":
            from sglang.srt.hardware_backend.npu.moe.deepgemm_prefill import (
                get_deepgemm_ascend,
            )

            buffer = get_deepgemm_ascend().SymmBuffer(
                state.group,
                num_max_tokens_per_rank=capacity,
                num_experts=geometry["num_experts"],
                num_topk=geometry["num_topk"],
                hidden=geometry["hidden"],
                intermediate_hidden=geometry["intermediate_hidden"],
                num_shared_experts=geometry["num_shared_experts"],
            )
        else:
            _, create_buffer = _mega_moe_ops()
            buffer = create_buffer(
                state.group,
                num_max_tokens_per_rank=capacity,
                max_recv_token_num=0,
                **geometry,
            )
        buffers[key] = _BufferRegistration(
            buffer, geometry, capacity, state.provider
        )
    else:
        buffer = registered.handle
        capacity_fits = (
            capacity <= registered.capacity
            if is_arch35
            else capacity == registered.capacity
        )
        # Arch35 accepts live row counts. Arch22 pads inputs to the registered capacity.
        if (
            registered.provider != state.provider
            or registered.geometry != geometry
            or not capacity_fits
        ):
            raise ValueError(
                "Incompatible MegaMoE buffer on the same EP group: "
                f"registered {registered.geometry} (capacity {registered.capacity}), "
                f"requested {geometry} (capacity {capacity}). "
                f"Providers: {registered.provider!r} and {state.provider!r}. "
                "For a speculative draft, select compatible phases with "
                "--speculative-moe-ascend-ops-config."
            )
    if dispatcher is not None:
        dispatcher._mega_moe_symm_buffer = buffer
    return buffer


def destroy_mega_moe_buffers() -> None:
    buffers = get_resources().buffers.get(_BUFFER_NAME)
    if buffers:
        torch.npu.synchronize()
        for key in list(buffers):
            buffers[key].handle.destroy()
            del buffers[key]


class _Arch22ExpertWeights(NamedTuple):
    # The independent expert descriptors borrow this tensor's allocation.
    stacked: torch.Tensor
    experts: list[torch.Tensor]


def _arch22_expert_views(
    stacked: torch.Tensor, *, packed_int4: bool
) -> list[torch.Tensor]:
    """Give each expert an NZ descriptor over a packed, contiguous allocation."""
    import torch_npu

    num_experts, k, n = stacked.shape
    storage_bytes = torch_npu.get_storage_size(stacked) * stacked.element_size()
    if (
        not stacked.numel()
        or stacked.storage_offset()
        or storage_bytes < stacked.nbytes
        or storage_bytes > stacked.untyped_storage().nbytes()
        or storage_bytes % num_experts
    ):
        raise ValueError("Invalid batched NZ storage for arch22 MegaMoE experts")
    expert_bytes = storage_bytes // num_experts
    base_ptr = stacked.data_ptr()
    device = stacked.device
    metadata = {
        "dtype": stacked.dtype,
        "size": (k, n),
        "stride": (n, 1),
        "storage_offset": 0,
        "npu_format": torch.ops.npu.get_npu_format(stacked),
    }

    # The logical stride excludes NZ padding. Offset each view by its full
    # physical size, using a borrowed storage so CANN sees a standalone matrix.
    experts = []
    for offset in range(0, storage_bytes, expert_bytes):
        storage = torch_npu._C._construct_storage_from_data_pointer(
            base_ptr + offset, device, expert_bytes
        )
        expert = torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(
            metadata, storage
        )
        if offset == 0 and (
            torch_npu.get_storage_size(expert) * expert.element_size() != expert_bytes
        ):
            raise ValueError(
                "Batched and per-expert arch22 MegaMoE NZ capacities differ"
            )
        experts.append(expert.view(torch.int32) if packed_int4 else expert)
    return experts


def prepare_mega_moe_arch22_weights(
    layer: torch.nn.Module,
    prefix: str,
    *,
    transposed: bool = True,
    packed_int4: bool = False,
) -> bool:
    """Prepare shared NZ weights and return whether the caller can skip GMM packing."""
    config = getattr(getattr(layer, "dispatcher", None), "moe_ascend_ops_config", None)
    if config is None or not config.uses_fused_op:
        return False

    from sglang.srt.hardware_backend.npu.utils import NPUACLFormat, is_npu_arch35

    if is_npu_arch35():
        return False

    import torch_npu

    weight = getattr(layer, f"{prefix}_weight")
    source = weight.data if transposed else weight.data.transpose(1, 2)
    source = source.contiguous()
    if source.storage_offset() or source.untyped_storage().nbytes() > source.nbytes:
        # Give a contiguous slice its own storage before casting the expert batch.
        source = source.clone()
    stacked = torch_npu.npu_format_cast(source, int(NPUACLFormat.ACL_FORMAT_FRACTAL_NZ))
    name = f"_mega_moe_{prefix}_weights"
    prepared = getattr(layer, name, None)
    if prepared is None:
        prepared = _Arch22ExpertWeights(
            stacked, _arch22_expert_views(stacked, packed_int4=packed_int4)
        )
        setattr(layer, name, prepared)
    else:
        # Repacking can allocate a temporary; captured graphs still read the
        # existing expert views, so copy into their backing storage in place.
        if (
            prepared.stacked.shape != stacked.shape
            or prepared.stacked.dtype != stacked.dtype
            or prepared.stacked.device != stacked.device
        ):
            raise ValueError(f"Incompatible arch22 MegaMoE reload for {prefix}")
        prepared.stacked.copy_(stacked)

    # Keep the weights visible to the existing EPLB parameter collector.
    # The BF16 GMM path transposes the parameter back to [experts, K, N].
    stacked = prepared.stacked
    if packed_int4:
        stacked = stacked.view(torch.int32)
    weight.data = stacked if transposed else stacked.transpose(1, 2)
    return True


def _arch22_expert_args(layer, prefix, int4, quantized):
    weights = getattr(layer, f"_mega_moe_{prefix}_weights").experts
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


def run_mega_moe(
    x: torch.Tensor, config: MoeRunnerConfig, state: _MegaMoEState
) -> torch.Tensor:
    if state.provider == "deepgemm":
        from sglang.srt.hardware_backend.npu.moe.deepgemm_prefill import (
            run_deepgemm_mega_moe,
        )

        if (
            not getattr(config.layer, "_deepgemm_prefill_weights_ready", False)
            or config.activation != "silu"
            or config.gemm1_alpha is not None
            or config.gemm1_clamp_limit is not None
        ):
            raise ValueError("DeepGEMM Prefill requires packed FP4 weights and SwiGLU")
        buffer = _get_symm_buffer(
            config.layer, x, config, state, 4, torch.float8_e4m3fn, True
        )
        return run_deepgemm_mega_moe(x, config, state, buffer)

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
        sym_buffer=_get_symm_buffer(
            layer, x, config, state, quant_mode, quant_dtype, is_arch35
        ),
        l1_weights_sf=s13,
        l2_weights_sf=s2,
        l1_bias=b13,
        l2_bias=b2,
        x_active_mask=mask,
        **_activation_args(config),
        **weight_types,
    )
    return output[:rows]
