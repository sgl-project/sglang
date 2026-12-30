"""Runtime adapter for the registered Ascend MegaMoE operators."""

from __future__ import annotations

import logging
import weakref
from functools import lru_cache
from typing import TYPE_CHECKING, Optional

import torch
import torch.nn.functional as F

from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)
from sglang.srt.runtime_context import (
    get_buffer,
    get_forward,
    get_parallel,
    get_resources,
)
from sglang.srt.utils.device import is_npu

if is_npu():
    from sgl_kernel_npu.operators.data_move import format_cast

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher.ascend_ops import _MegaMoEState


logger = logging.getLogger(__name__)

_BUFFER_NAME = "ascend_ops_mega_moe"
_MX_DISPATCH_QUANT_MODE = 4
_COMPACT_INDEX_MIN_SOC_VERSION = 250
_COMPACT_INDEX_SOC_VERSION_LIMIT = 260
_ROW_INDICES: dict[tuple[torch.device, int], torch.Tensor] = {}
_DUMMY_IDS: dict[tuple[torch.device, int], torch.Tensor] = {}
_STATIC_ACTIVE_MASKS: dict[tuple[torch.device, int, int], torch.Tensor] = {}
_MASK_CACHE: dict[tuple, torch.Tensor | tuple | None] = {}
_MASK_CACHE_OWNER: Optional[weakref.ReferenceType] = None
_MASK_CACHE_CAPTURING = False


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


def configure_arch35_prefill_capacity(
    model, *, model_type: str, eager_prefill: bool
) -> None:
    """Use the MoE input bound only if every fused FFN in the EP group proves it."""
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
    from sglang.srt.layers.moe.utils import (
        get_moe_a2a_backend,
        get_moe_ascend_ops_config,
    )
    from sglang.srt.runtime_context import get_schedule

    if not (
        model_type == "glm_moe_dsa"
        and eager_prefill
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


def prepare_arch35_workspace(model, device) -> None:
    """Allocate the resident W4A4 EP buffer before profiling free HBM."""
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
        return

    group = get_parallel().moe_ep_group.device_group
    if group in get_resources().buffers.get(_BUFFER_NAME, {}):
        return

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
            return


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
    # Derived caches cannot survive in-place online updates; make the
    # weight updater reject them.
    layer._derived_weight_cache_error = (
        "Online weight updates are not supported while MegaMoE fused_op is "
        "active: the per-expert NZ weights are derived caches that in-place "
        "loader writes do not refresh; restart to change the weights."
    )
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


def _can_fast_prepare(
    x: torch.Tensor,
    state: _MegaMoEState,
    config: MoeRunnerConfig,
    is_arch35: bool,
    num_token_non_padded: Optional[torch.Tensor],
) -> bool:
    """Check the TopK contract and shapes for the fast prep path."""
    if not state.valid_topk_ids or state.ep_size < 2:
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
    if num_token_non_padded is None:
        # arch35 needs the count to zero padded rows of x.
        return not is_arch35
    if num_token_non_padded.device != x.device or num_token_non_padded.numel() != 1:
        return False
    return True


def _uses_batched_dispatch(
    hidden: int,
    intermediate: int,
    num_experts: int,
    topk: int,
    ep_size: int,
) -> bool:
    """Mirror the MegaMoE operator's batched-dispatch shape whitelist.

    The provider at ops-transformer e833181ce selects its optimized batched
    dispatch only for these (hidden, gate-up, experts, topk, ep) shapes with
    bf16 output; all other shapes take the legacy dispatch.
    """
    gate_up = 2 * intermediate
    return (
        (
            hidden == 2048
            and gate_up == 1024
            and num_experts == 256
            and topk == 8
            and ep_size in (2, 4, 8)
        )
        or (
            hidden == 2560
            and gate_up == 1280
            and num_experts == 512
            and topk == 10
            and ep_size in (8, 16)
        )
        or (
            hidden == 4096
            and gate_up == 2048
            and num_experts == 512
            and topk == 10
            and ep_size == 8
        )
    )


@lru_cache(maxsize=1)
def _is_valid_compact_index_soc() -> bool:
    if not is_npu():
        return False
    from torch_npu.npu._backends import get_soc_version

    # torch_npu SocVersion 250..256 are the CompactIndex-capable SoCs;
    # 260 starts the next generation.
    return (
        _COMPACT_INDEX_MIN_SOC_VERSION
        <= get_soc_version()
        < _COMPACT_INDEX_SOC_VERSION_LIMIT
    )


def _supports_compact_index_rows(
    state: _MegaMoEState,
    num_experts: int,
    topk: int,
    *,
    valid_soc: bool,
    batched: bool,
    quantized: bool,
    int4: bool,
) -> bool:
    # Mirrors the provider's CompactIndex shape and window checks at
    # ops-transformer e833181ce (batched and legacy dispatch).
    if not (valid_soc and quantized and not int4 and 0 < state.ep_size <= 16):
        return False
    if not (0 < num_experts <= (512 if batched else 1024)):
        return False
    if not (0 < topk <= (10 if batched else 8)):
        return False
    if batched:
        return 0 < state.buffer_capacity <= 128 * 1024
    return 0 < state.buffer_capacity and state.buffer_capacity * topk <= 4096


@lru_cache(maxsize=64)
def _compact_index_window_bytes(
    max_tokens: int,
    hidden: int,
    num_experts: int,
    topk: int,
    ep_size: int,
    batched: bool,
) -> int:
    """Minimum CCL window bytes for the selected CompactIndex layout.

    Mirrors the provider's CompactIndex layout and CCL buffer sizing at
    ops-transformer e833181ce.
    """

    def align(value: int, alignment: int) -> int:
        return (value + alignment - 1) // alignment * alignment

    token_per_expert = ep_size * align(ep_size * 128 + 1, 128) * 4
    flag_bytes = max(ep_size * 512, 512 * 1024) + ep_size * 512
    permute_chunk = 2048 if batched else 1024
    chunk_tokens = min(max_tokens, permute_chunk)
    index_bytes = 2 if max_tokens * topk <= 32768 else 4
    index_rows = chunk_tokens if batched else max_tokens
    index_stride = align(index_rows * index_bytes, 32)
    token_bytes = chunk_tokens * (hidden + 512)
    a_bytes = align(align(token_bytes, 512) + index_stride * num_experts, 512)
    if batched:
        a_bytes += align(chunk_tokens * topk * 4, 512)
    d_bytes = chunk_tokens * topk * hidden * 2
    tensor_bytes = max(d_bytes, a_bytes) if batched else a_bytes + d_bytes
    return token_per_expert + tensor_bytes + flag_bytes + 10 * 1024 * 1024


def _compact_index_window_fits(
    sym_buffer,
    *,
    max_tokens: int,
    hidden: int,
    num_experts: int,
    topk: int,
    ep_size: int,
    batched: bool,
) -> bool:
    ccl_buffer_size = getattr(sym_buffer, "ccl_buffer_size", None)
    if ccl_buffer_size is None:
        return False
    return ccl_buffer_size // 2 >= _compact_index_window_bytes(
        max_tokens, hidden, num_experts, topk, ep_size, batched
    )


def _row_indices(rows: int, device: torch.device) -> torch.Tensor:
    # Keep old buckets alive for captured graphs that still read them.
    capacity = 1 << (rows - 1).bit_length()
    key = (device, capacity)
    index = _ROW_INDICES.get(key)
    if index is None:
        index = torch.arange(capacity, dtype=torch.int32, device=device)
        if not _is_npu_stream_capturing(device):
            _ROW_INDICES[key] = index
    return index[:rows]


def _dummy_ids(topk: int, device: torch.device) -> torch.Tensor:
    key = (device, topk)
    ids = _DUMMY_IDS.get(key)
    if ids is None:
        ids = torch.arange(topk, dtype=torch.int32, device=device)
        _DUMMY_IDS[key] = ids
    return ids


def _mask_cache_for_current_forward() -> Optional[dict]:
    """Mask cache scoped to the active ForwardContext (one per forward and per
    graph-capture run_once())."""
    if not has_forward_context():
        return None
    owner = get_forward_context().moe_num_token_non_padded
    if owner is None:
        return None
    global _MASK_CACHE_OWNER, _MASK_CACHE_CAPTURING
    # A capture inside an eager forward must record its own mask operations.
    capturing = is_npu() and torch.npu.is_current_stream_capturing()
    if (
        _MASK_CACHE_OWNER is None
        or _MASK_CACHE_OWNER() is not owner
        or _MASK_CACHE_CAPTURING != capturing
    ):
        try:
            ref = weakref.ref(owner)
        except TypeError:
            return None
        _MASK_CACHE_OWNER = ref
        _MASK_CACHE_CAPTURING = capturing
        _MASK_CACHE.clear()
    return _MASK_CACHE


def get_image_mask(
    rows: int,
    input_ids: torch.Tensor,
    image_token_id: int,
    *,
    skip_text_only: bool = False,
) -> Optional[torch.Tensor]:
    cache = _mask_cache_for_current_forward()
    if cache is None:
        return input_ids[:rows] == image_token_id

    if skip_text_only:
        from sglang.srt.model_executor.runner_utils.prefill_graph import (
            is_in_prefill_graph_scope,
        )

        # Replay can change image positions. Only eager CANN may skip a gate.
        skip_text_only = (
            not _MASK_CACHE_CAPTURING
            and not torch.compiler.is_compiling()
            and not is_in_prefill_graph_scope()
        )
    key = ("image", rows, input_ids, image_token_id, skip_text_only)
    if key not in cache:
        mask = input_ids[:rows] == image_token_id
        if skip_text_only:
            has_image = mask.any().to("cpu", non_blocking=True)
            ready = None if mask.is_cpu else torch.npu.current_stream().record_event()
            cache[key] = (mask, has_image, ready)
        else:
            cache[key] = mask

    entry = cache[key]
    if isinstance(entry, tuple):
        mask, has_image, ready = entry
        # Use both biases until the host flag is ready. Never wait for it.
        if ready is not None and not ready.query():
            return mask
        cache[key] = mask if has_image else None
    return cache[key]


def mega_gate_row_masks(moe, rows, bound, image_input_ids):
    valid = image = None
    if bound is not None:
        valid = _get_active_mask(rows, bound.flatten(), dtype=torch.bool)
    if image_input_ids is not None:
        image = get_image_mask(rows, image_input_ids, moe.config.image_token_id)
    return valid, image


def _get_active_mask(
    rows: int,
    num_token_non_padded: torch.Tensor,
    dtype: torch.dtype = torch.int8,
) -> torch.Tensor:
    # Computed once per forward; replay refreshes the shared mask while all
    # MegaMoE layers reuse it.
    cache = _mask_cache_for_current_forward()
    key = (
        rows,
        num_token_non_padded.device,
        num_token_non_padded.data_ptr(),
        dtype,
    )
    if cache is not None and key in cache:
        return cache[key]
    mask = (_row_indices(rows, num_token_non_padded.device) < num_token_non_padded).to(
        dtype
    )
    if cache is not None:
        cache[key] = mask
    return mask


@lru_cache(maxsize=None)
def get_padding_expert_ids(
    topk: int, device: torch.device, *, expert_start: int, num_experts: int
) -> torch.Tensor:
    # Dispatch needs distinct physical IDs even for zero-weight rows.
    ids = torch.arange(
        expert_start, expert_start + topk, dtype=torch.int32, device=device
    )
    # When a shard is narrower than Top-K, wrap the last rank onto rank zero.
    if expert_start + topk > num_experts:
        ids.remainder_(num_experts)
    return ids


def _is_npu_stream_capturing(device: torch.device) -> bool:
    return device.type == "npu" and torch.npu.is_current_stream_capturing()


def _get_static_active_mask(
    mask_rows: int, active_rows: int, device: torch.device
) -> torch.Tensor:
    key = (device, mask_rows, active_rows)
    mask = _STATIC_ACTIVE_MASKS.get(key)
    if mask is None:
        mask = torch.zeros(mask_rows, dtype=torch.int8, device=device)
        mask[:active_rows] = 1
        if not _is_npu_stream_capturing(device):
            _STATIC_ACTIVE_MASKS[key] = mask
    return mask


def _prepare_inputs_fast(
    x: torch.Tensor,
    state: _MegaMoEState,
    *,
    is_arch35: bool,
    compact_index: bool,
    num_token_non_padded: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    rows = x.shape[0]
    topk = state.topk_ids.shape[1]
    ids = state.topk_ids.to(torch.int32).contiguous()
    weights = state.topk_weights.float().contiguous()

    if is_arch35:
        # arch35 rejects x_active_mask; zero padded rows of x instead.
        active = _get_active_mask(rows, num_token_non_padded, dtype=torch.bool)
        x = torch.where(active[:, None], x, 0)
        mask = None
    else:
        if not compact_index and rows < state.buffer_capacity:
            pad = state.buffer_capacity - rows
            x = F.pad(x, (0, 0, 0, pad))
            ids = torch.cat(
                (ids, _dummy_ids(topk, ids.device).expand(pad, topk)), dim=0
            )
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
        NPUW4A4MXFP4MoEMethod,
        NPUW4A8Int8MoEMethod,
        NPUW4A8MXFP4MoEMethod,
        NPUW8A8Int8MoEMethod,
    )
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    layer = config.layer
    kernel = layer.w2_kernel
    is_arch35 = is_npu_arch35()
    valid_compact_index_soc = _is_valid_compact_index_soc()
    rows = x.shape[0]
    weight_types = {}
    quantized = False
    int4 = False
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

    shared_args = get_forward().npu_mega_moe_shared_args if is_arch35 else None

    # Skip resolving the count when the fast-prep contract already fails.
    num_token_non_padded = (
        _resolve_num_token_non_padded()
        if state.valid_topk_ids and state.ep_size >= 2
        else None
    )
    topk = state.topk_ids.shape[1]
    sym_buffer = _get_symm_buffer(
        x.device,
        config,
        state.group,
        state.buffer_capacity,
        topk,
        quant_mode,
        quant_dtype,
    )
    compact_index = False
    if _can_fast_prepare(x, state, config, is_arch35, num_token_non_padded):
        if not is_arch35 and valid_compact_index_soc:
            batched = _uses_batched_dispatch(
                x.shape[1],
                config.intermediate_size_per_partition,
                config.num_experts,
                topk,
                state.ep_size,
            )
            compact_index = _supports_compact_index_rows(
                state,
                config.num_experts,
                topk,
                valid_soc=valid_compact_index_soc,
                batched=batched,
                quantized=quantized,
                int4=int4,
            ) and _compact_index_window_fits(
                sym_buffer,
                max_tokens=state.buffer_capacity,
                hidden=x.shape[1],
                num_experts=config.num_experts,
                topk=topk,
                ep_size=state.ep_size,
                batched=batched,
            )
        x, ids, weights, mask = _prepare_inputs_fast(
            x,
            state,
            is_arch35=is_arch35,
            compact_index=compact_index,
            num_token_non_padded=num_token_non_padded,
        )
    else:
        x, ids, weights, mask = _prepare_inputs(
            x,
            state.topk_ids,
            state.topk_weights,
            state.buffer_capacity,
            is_arch35,
        )
    megamoe_kwargs = dict(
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
        **(shared_args or {}),
    )
    output, _ = mega_moe(
        x=x,
        topk_ids=ids,
        topk_weights=weights,
        **megamoe_kwargs,
    )
    return output[:rows]
