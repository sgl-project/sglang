"""Runtime adapter for the registered Ascend MegaMoE operators."""

from __future__ import annotations

import logging
import os
import sys
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_buffer, get_parallel, get_resources
from sglang.srt.utils.device import is_npu

if is_npu():
    from sgl_kernel_npu.operators.data_move import format_cast

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher.ascend_ops import _MegaMoEState


logger = logging.getLogger(__name__)

_BUFFER_NAME = "ascend_ops_mega_moe"
_MX_DISPATCH_QUANT_MODE = 4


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


def _get_symm_buffer(device, config, group, capacity, topk, quant_mode, quant_dtype):
    # Validate every call against the provider's one-buffer-per-group contract.
    buffers = get_buffer(_BUFFER_NAME, dict)
    geometry = dict(
        num_experts=config.num_experts,
        num_max_tokens_per_rank=capacity,
        num_topk=topk,
        hidden=config.hidden_size,
        intermediate_hidden=config.intermediate_size_per_partition,
        max_recv_token_num=0,
        dispatch_quant_mode=quant_mode,
        dispatch_quant_out_dtype=quant_dtype,
    )
    entry = buffers.get(group)
    if entry is None:
        _, get_symm_buffer_for_mega_moe = _mega_moe_ops()
        # The CANN provider looks up an initialized HCCL communicator.
        backend = group._get_backend(device)
        rank = torch.distributed.get_rank(group)
        if not backend.get_hccl_comm_name(rank, init_comm=True):
            raise RuntimeError("Failed to initialize the MegaMoE EP communicator")
        buffer = get_symm_buffer_for_mega_moe(group, **geometry)
        buffers[group] = (geometry, buffer)
    else:
        registered_geometry, buffer = entry
        if geometry != registered_geometry:
            raise ValueError(
                "MegaMoE layers sharing an EP group require identical symmetric "
                f"buffer parameters. Registered {registered_geometry}, got {geometry}."
            )
    return buffer


def destroy_mega_moe_buffers() -> None:
    buffers = get_resources().buffers.get(_BUFFER_NAME)
    if buffers:
        torch.npu.synchronize()
        for key in list(buffers):
            _, buffer = buffers[key]
            buffer.destroy()
            del buffers[key]


def configure_arch35_prefill_capacity(model, *, eager_prefill: bool) -> None:
    """Use the MoE input bound only if every fused FFN in the EP group proves it."""
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
    from sglang.srt.layers.moe.utils import (
        get_moe_a2a_backend,
        get_moe_ascend_ops_config,
    )
    from sglang.srt.runtime_context import get_schedule

    if not (
        eager_prefill
        and get_moe_a2a_backend().is_ascend_ops()
        and get_moe_ascend_ops_config().prefill == "fused_op"
        and is_npu_arch35()
    ):
        return

    parallel = get_parallel()
    width = parallel.attn_tp_size
    schedule = get_schedule()
    if not (
        width > 1
        and parallel.dcp_size == width == parallel.moe_ep_size
        and parallel.attn_cp_size == 1
        and not parallel.attn_dp_enabled
        and parallel.moe_tp_size == 1
        and parallel.moe_ep_group.ranks == parallel.attn_tp_group.ranks
        and schedule.chunked_prefill_size
        and schedule.chunked_prefill_size > 0
        and not schedule.enable_mixed_chunk
    ):
        return

    from sglang.srt.layers.layer_boundary.layout import TokenAxis
    from sglang.srt.layers.moe.token_dispatcher.ascend_ops import AscendOpsDispatcher

    group = parallel.moe_ep_group.device_group
    if group in get_resources().buffers.get(_BUFFER_NAME, {}):
        return
    dispatchers = set()
    sliced_dispatchers = set()
    for layer in model.modules():
        dispatcher = getattr(layer, "dispatcher", None)
        if isinstance(dispatcher, AscendOpsDispatcher) and dispatcher.ep_group is group:
            dispatchers.add(dispatcher)
        boundary = getattr(layer, "ffn_boundary", None)
        if boundary is None:
            continue
        experts = getattr(getattr(layer, "mlp", None), "experts", None)
        dispatcher = getattr(experts, "dispatcher", None)
        if (
            isinstance(dispatcher, AscendOpsDispatcher)
            and dispatcher.moe_ascend_ops_config.prefill == "fused_op"
            and boundary.plan.paths
            and all(
                TokenAxis.ATTN_TP in path.entry.input_rows.sharded
                for path in boundary.plan.paths.values()
            )
        ):
            sliced_dispatchers.add(dispatcher)

    # The normal boundary and #56741's local projection both feed these slices.
    if dispatchers and dispatchers <= sliced_dispatchers:
        for dispatcher in dispatchers:
            dispatcher.use_rank_local_prefill_capacity(width)


def prepare_arch35_workspace(model, device, *, allow_preallocation: bool) -> int:
    """Allocate the W4A4 EP buffer before profiling or return a manual GiB reserve."""
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
    from sglang.srt.layers.moe.utils import (
        get_moe_a2a_backend,
        get_moe_ascend_ops_config,
    )

    if not (
        get_moe_a2a_backend().is_ascend_ops()
        and get_moe_ascend_ops_config().uses_fused_op
        and is_npu_arch35()
    ):
        return 0

    override = envs.SGLANG_NPU_A5_MEGAMOE_WORKSPACE_GIB
    reserve = override.get()
    if reserve < 0:
        raise ValueError("SGLANG_NPU_A5_MEGAMOE_WORKSPACE_GIB must be nonnegative")

    group = get_parallel().moe_ep_group.device_group
    if group in get_resources().buffers.get(_BUFFER_NAME, {}):
        return 0
    if override.is_set() or not allow_preallocation:
        return reserve

    from sglang.srt.hardware_backend.npu.quantization.dtype_utils import (
        _get_float4_e2m1fn_x2_dtype,
    )
    from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
        NPUW4A4MXFP4MoEMethod,
    )
    from sglang.srt.layers.moe.token_dispatcher.ascend_ops import AscendOpsDispatcher

    for layer in model.modules():
        dispatcher = getattr(layer, "dispatcher", None)
        if (
            isinstance(dispatcher, AscendOpsDispatcher)
            and dispatcher.ep_group is group
            and isinstance(getattr(layer, "w2_kernel", None), NPUW4A4MXFP4MoEMethod)
        ):
            fp4 = _get_float4_e2m1fn_x2_dtype()
            if type(fp4) is not int:
                raise RuntimeError("MegaMoE MXFP4 requires the torch_npu FP4 enum")
            buffer = _get_symm_buffer(
                torch.device(device),
                layer.moe_runner_config,
                group,
                dispatcher._fused_buffer_capacity,
                dispatcher.top_k,
                _MX_DISPATCH_QUANT_MODE,
                fp4,
            )
            size = getattr(buffer, "ccl_buffer_size", None)
            if size is not None:
                logger.info("Arch35 W4A4 MegaMoE provider buffer: %d bytes", size)
            break
    return 0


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
    for source_expert in weight.unbind(0):
        # A contiguous expert view can still share the full stack's storage.
        # Give format_cast an expert-sized base for its NZ allocation.
        expert = weight.new_empty(source_expert.shape)
        expert.copy_(source_expert)
        expert = format_cast(expert, int(NPUACLFormat.ACL_FORMAT_FRACTAL_NZ))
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
        NPUW4A4MXFP4MoEMethod,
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
    if is_arch35 and isinstance(
        kernel, (NPUMXFP8MoEMethod, NPUW4A8MXFP4MoEMethod, NPUW4A4MXFP4MoEMethod)
    ):
        if type(layer.w13_kernel) is not type(kernel):
            raise ValueError("arch35 MegaMoE requires homogeneous W13/W2 MXFP formats")
        quant_mode, quant_dtype = _MX_DISPATCH_QUANT_MODE, torch.float8_e4m3fn
        w13, s13, b13 = _arch35_expert_args(layer, "w13")
        w2, s2, b2 = _arch35_expert_args(layer, "w2")
        if isinstance(kernel, (NPUW4A8MXFP4MoEMethod, NPUW4A4MXFP4MoEMethod)):
            fp4 = _get_float4_e2m1fn_x2_dtype()
            if type(fp4) is not int:
                raise RuntimeError("MegaMoE MXFP4 requires the torch_npu FP4 enum")
            weight_types = {"weight1_type": fp4, "weight2_type": fp4}
            if isinstance(kernel, NPUW4A4MXFP4MoEMethod):
                quant_dtype = fp4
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
    sym_buffer = _get_symm_buffer(
        x.device,
        config,
        state.group,
        state.buffer_capacity,
        ids.shape[1],
        quant_mode,
        quant_dtype,
    )
    trace = False
    if (
        envs.SGLANG_NPU_TRACE_MEGAMOE_WORKSPACE.get()
        and not torch.npu.is_current_stream_capturing()
    ):
        traced = get_buffer("ascend_ops_mega_moe_workspace_traces", set)
        trace_key = (state.group, state.phase, rows, state.buffer_capacity)
        trace = trace_key not in traced
        if trace:
            traced.add(trace_key)
            trace_stream = torch.npu.current_stream()
            trace_stream.synchronize()
            allocated_before = torch.npu.memory_allocated(x.device)
            free_before = torch.npu.mem_get_info()[0]
            torch.npu.reset_peak_memory_stats(x.device)
            provider = sys.modules.get("cann_ops_transformer")
            parallel = get_parallel()
            geometry, _ = get_buffer(_BUFFER_NAME, dict)[state.group]
            logger.info(
                "MegaMoE workspace phase=%s local_m=%d padded_m=%d prefill_capacity=%s "
                "decode_capacity=%s ep=%d dcp=%d geometry=%s symmetric_bytes=%s "
                "free_hbm_bytes=%d sdk=%s provider=%s torch_npu=%s",
                state.phase,
                rows,
                x.shape[0],
                state.prefill_capacity,
                state.decode_capacity,
                parallel.moe_ep_size,
                parallel.dcp_size,
                geometry,
                getattr(sym_buffer, "ccl_buffer_size", None),
                free_before,
                os.environ.get("ASCEND_HOME_PATH"),
                getattr(provider, "__file__", None),
                getattr(sys.modules.get("torch_npu"), "__version__", None),
            )
    output, _ = mega_moe(
        x=x,
        topk_ids=ids,
        topk_weights=weights,
        l1_weights=w13,
        l2_weights=w2,
        sym_buffer=sym_buffer,
        l1_weights_sf=s13,
        l2_weights_sf=s2,
        l1_bias=b13,
        l2_bias=b2,
        x_active_mask=mask,
        **_activation_args(config),
        **weight_types,
    )
    if trace:
        trace_stream.synchronize()
        peak = torch.npu.max_memory_allocated(x.device)
        logger.info(
            "MegaMoE workspace phase=%s local_m=%d shared_capacity=%d "
            "torch_peak_bytes=%d torch_peak_delta_bytes=%d",
            state.phase,
            rows,
            state.buffer_capacity,
            peak,
            peak - allocated_before,
        )
    return output[:rows]
