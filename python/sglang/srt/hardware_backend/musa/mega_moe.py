# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""MATE-backed, eager block-FP8 MegaMoE prefill on MP31.

Selected by the ordinary ``--moe-a2a-backend megamoe`` interface. MATE and
MUSA-enabled TVM-FFI are optional dependencies, imported only on this path.
The EP group must stay on one host because MATE exchanges device IPC handles.
"""

from __future__ import annotations

import functools
import logging
import socket

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)
_BUFFERS: dict = {}
_QUANT_GROUP = 128
_MIN_PREFILL_ROWS = 129


def _graph_disabled(cfg, phase: str) -> bool:
    # Explicit graph configuration overrides the legacy off-switches.
    graph = cfg.cuda_graph_config
    if isinstance(graph, dict):
        phase_cfg = graph.get(phase)
    elif graph is None:
        phase_cfg = None
    else:
        phase_cfg = graph.prefill if phase == "prefill" else graph.decode
    backend = (
        phase_cfg.get("backend")
        if isinstance(phase_cfg, dict)
        else phase_cfg.backend
        if phase_cfg is not None
        else None
    )
    if backend is None:
        backend = (
            cfg.cuda_graph_backend_prefill
            if phase == "prefill"
            else cfg.cuda_graph_backend_decode
        )
    if backend is not None:
        return backend == "disabled"
    return bool(
        cfg.disable_cuda_graph
        or (
            cfg.disable_prefill_cuda_graph
            if phase == "prefill"
            else cfg.disable_decode_cuda_graph
        )
    )


def validate_config(cfg) -> None:
    if cfg.disaggregation_mode != "prefill":
        raise ValueError(
            "MUSA MegaMoE currently requires --disaggregation-mode prefill"
        )
    ep_size = cfg.ep_size or cfg.tp_size
    if not 1 <= ep_size <= 8:
        raise ValueError("MUSA MegaMoE requires an EP group of 1 to 8 MP31 devices")
    if not all(_graph_disabled(cfg, phase) for phase in ("prefill", "decode")):
        raise ValueError("MUSA MegaMoE currently requires both graph phases disabled")
    if not cfg.disable_overlap_schedule:
        raise ValueError("MUSA MegaMoE currently requires --disable-overlap-schedule")
    if cfg.enable_eplb or cfg.ep_num_redundant_experts or cfg.enable_waterfill:
        raise ValueError(
            "MUSA MegaMoE currently requires static experts without EPLB or Waterfill"
        )
    if cfg.quantization not in (None, "fp8"):
        raise ValueError("MUSA MegaMoE requires block-FP8 expert weights")
    if cfg.speculative_algorithm or cfg.enable_lora or cfg.lora_paths:
        raise ValueError("MUSA MegaMoE does not yet support speculation or LoRA")


@functools.cache
def _mate():
    try:
        import mate.mega_moe as module
    except ImportError as exc:
        raise ImportError(
            "MUSA MegaMoE requires MATE with the MP31 MegaMoE API"
        ) from exc
    return module


def _stream_context():
    from tvm_ffi import use_torch_musa_stream

    return use_torch_musa_stream()


def _logical_weights(experts):
    config = experts.moe_runner_config
    if (
        not config.is_gated
        or config.activation != "silu"
        or config.apply_router_weight_on_input
    ):
        raise ValueError(
            "MUSA MegaMoE currently supports output-weighted SwiGLU experts"
        )
    if config.num_fused_shared_experts:
        raise ValueError("MUSA MegaMoE requires separate shared experts")
    if any(
        value is not None
        for value in (config.gemm1_alpha, config.gemm1_beta, config.gemm1_clamp_limit)
    ):
        raise ValueError(
            "MUSA MegaMoE does not support custom GEMM1 activation parameters"
        )
    if any(
        experts._parameters.get(name) is not None
        for name in ("w13_weight_bias", "w2_weight_bias")
    ):
        raise ValueError("MUSA MegaMoE does not support expert biases")
    w13, w2 = experts.w13_weight, experts.w2_weight
    s13, s2 = experts.w13_weight_scale_inv, experts.w2_weight_scale_inv
    if any(w.dtype != torch.float8_e4m3fn or w.ndim != 3 for w in (w13, w2)):
        raise ValueError("MUSA MegaMoE requires three-dimensional E4M3 expert weights")
    local, twice_intermediate, hidden = w13.shape
    intermediate = twice_intermediate // 2
    if (
        not local
        or not hidden
        or not intermediate
        or hidden % 128
        or intermediate % 128
        or twice_intermediate != 2 * intermediate
    ):
        raise ValueError(
            "MUSA MegaMoE requires hidden/intermediate dimensions divisible by 128"
        )
    if tuple(w2.shape) != (local, hidden, intermediate):
        raise ValueError("MUSA MegaMoE expert weight shapes are inconsistent")
    for scale, shape in (
        (s13, (local, twice_intermediate // 128, hidden // 128)),
        (s2, (local, hidden // 128, intermediate // 128)),
    ):
        if (
            scale.dtype != torch.float32
            or tuple(scale.shape) != shape
            or scale.format_ue8m0
        ):
            raise ValueError(
                "MUSA MegaMoE requires canonical FP32 128x128 block scales"
            )
    return w13, s13, w2, s2


def stage_weights(experts) -> None:
    # Preparation runs after model-level weight aliases have been rebound.
    _logical_weights(experts)
    experts._musa_mega_moe_canonical = True
    experts._mega_moe_weights_built = False


def _weight_key(weights):
    return tuple((w.data_ptr(), tuple(w.shape), w.dtype, w.device) for w in weights)


def prepare_experts(layers, *, group, capacity: int) -> None:
    # A model-local cache shares converted weights across aliases, without
    # retaining another model or stale weights across a subsequent preparation.
    converted = {}
    for module in layers:
        if not module._musa_mega_moe_canonical:
            raise ValueError("MUSA MegaMoE requires block-FP8 routed expert layers")
        logical = _logical_weights(module)
        key = _weight_key(logical)
        if key not in converted:
            converted[key] = _mate().transform_weights_for_mega_moe(
                (logical[0].contiguous(), logical[1].contiguous()),
                (logical[2].contiguous(), logical[3].contiguous()),
            )
        module.mega_l1_weights, module.mega_l2_weights = converted[key]
        module._musa_mega_moe_source_key = key
        module._mega_moe_weights_built = True
        # Account for IPC workspaces before the KV cache budget is determined.
        get_buffer(
            module,
            module.moe_runner_config.top_k,
            logical[0].shape[2],
            logical[2].shape[2],
            group=group,
            capacity=capacity,
        )
    if not converted:
        raise ValueError("MUSA MegaMoE did not find any supported block-FP8 experts")
    logger.info(
        "Prepared MATE MegaMoE: %s unique expert weights, %s workspaces",
        len(converted),
        len(_BUFFERS),
    )


def is_ready(experts) -> bool:
    if not experts._musa_mega_moe_canonical:
        return False
    if (
        not experts._mega_moe_weights_built
        or _weight_key(_logical_weights(experts)) != experts._musa_mega_moe_source_key
    ):
        raise RuntimeError(
            "Prepare MUSA MegaMoE weights after loading or rebinding model weights"
        )
    return True


def get_buffer(
    experts, top_k: int, hidden: int, intermediate: int, *, group, capacity: int
):
    if torch.musa.get_device_capability(experts.w13_weight.device) != (3, 1):
        raise ValueError("MATE MegaMoE currently requires MP31")
    if capacity < _MIN_PREFILL_ROWS:
        raise ValueError("MUSA MegaMoE token capacity must be at least 129")
    if not 1 <= group.size() <= 8 or experts.num_experts % group.size():
        raise ValueError(
            "MUSA MegaMoE requires evenly partitioned experts over 1 to 8 ranks"
        )
    if experts.w13_weight.shape[0] != experts.num_experts // group.size():
        raise ValueError("MUSA MegaMoE requires the full local expert shard")
    if experts.num_experts // group.size() > 1024:
        raise ValueError("MUSA MegaMoE supports at most 1024 experts per rank")
    if not 1 <= top_k <= min(32, experts.num_experts):
        raise ValueError("MUSA MegaMoE top-k must be in [1, min(32, num_experts)]")
    key = (
        group,
        experts.w13_weight.device,
        capacity,
        experts.num_experts,
        top_k,
        hidden,
        intermediate,
    )
    if key not in _BUFFERS:
        peers = [None] * group.size()
        geometry = (capacity, experts.num_experts, top_k, hidden, intermediate)
        dist.all_gather_object(peers, (socket.gethostname(), geometry), group=group)
        if len({host for host, _ in peers}) != 1:
            raise ValueError(
                "MATE MegaMoE requires a single-node EP group for device IPC"
            )
        if len({shape for _, shape in peers}) != 1:
            raise ValueError("MUSA MegaMoE requires rank-uniform workspace geometry")
        _BUFFERS[key] = _mate().get_symm_buffer_for_mega_moe(
            group, experts.num_experts, capacity, top_k, hidden, intermediate
        )
    return _BUFFERS[key]


def pack_inputs(hidden, ids, weights, buf, width: int, weight_scale: float) -> None:
    """Pack 128-element FP8 groups and mark padded routes as inactive."""
    rows, dim = hidden.shape
    buf.x[:width].zero_()
    buf.x_sf[:width].fill_(1.0)
    buf.topk_idx[:width].fill_(-1)
    buf.topk_weights[:width].zero_()
    if rows == 0:
        return
    groups = hidden.float().reshape(rows, dim // _QUANT_GROUP, _QUANT_GROUP)
    scales = (
        groups.abs().amax(dim=-1).clamp_min(1e-4) / torch.finfo(torch.float8_e4m3fn).max
    )
    quantized = (groups / scales.unsqueeze(-1)).to(torch.float8_e4m3fn)
    buf.x[:rows].copy_(quantized.reshape(rows, dim))
    buf.x_sf[:rows].copy_(scales)
    buf.topk_idx[:rows].copy_(ids)
    buf.topk_weights[:rows].copy_(weights.float() * weight_scale)


def _collective_rows(buf, eligible: bool, rows: int) -> int:
    # MIN agrees on eligibility and MAX(rows) using one CPU collective.
    status = torch.tensor([int(eligible), -rows], dtype=torch.int64, device="cpu")
    if buf.group.size() > 1:
        dist.all_reduce(status, op=dist.ReduceOp.MIN, group=buf.group)
    if not status[0].item():
        raise ValueError("MUSA MegaMoE requires supported inputs on every EP rank")
    return -int(status[1].item())


def _barrier(group) -> None:
    if group.size() > 1:
        dist.barrier(group=group)


def run_routed_experts(
    experts,
    hidden_states,
    topk_ids,
    topk_weights,
    *,
    hidden_size,
    intermediate_size,
    top_k,
    num_tokens,
    activation_clamp=None,
    routed_scaling_factor=1.0,
    activation="swiglu",
    num_shared_experts=0,
    shared_l1_weights=None,
    shared_l2_weights=None,
    routing_in_buffer=False,
    buf=None,
    eplb_load_row=None,
):
    if (
        activation != "swiglu"
        or num_shared_experts
        or shared_l1_weights is not None
        or shared_l2_weights is not None
    ):
        raise ValueError("MUSA MegaMoE requires separate SwiGLU routed experts")
    if routing_in_buffer or eplb_load_row is not None:
        raise ValueError(
            "MUSA MegaMoE does not support fused routing or EPLB recording"
        )
    if buf is None:
        raise ValueError("MUSA MegaMoE requires a prepared symmetric buffer")
    eligible = (
        hidden_states.dtype == torch.bfloat16
        and tuple(hidden_states.shape) == (num_tokens, hidden_size)
        and hidden_states.device == buf.x.device
        and hidden_size % _QUANT_GROUP == 0
        and (
            num_tokens == 0
            or (
                topk_ids is not None
                and topk_weights is not None
                and tuple(topk_ids.shape)
                == tuple(topk_weights.shape)
                == (num_tokens, top_k)
            )
        )
    )
    largest = _collective_rows(buf, eligible, num_tokens)
    output = torch.empty(
        (num_tokens, hidden_size), dtype=torch.bfloat16, device=hidden_states.device
    )
    if largest == 0:
        return output
    capacity = buf.num_max_tokens_per_rank
    if capacity < _MIN_PREFILL_ROWS:
        raise ValueError("MUSA MegaMoE token capacity must be at least 129")
    stream = torch.musa.current_stream(hidden_states.device)
    for base in range(0, largest, capacity):
        # Every rank uses the same prefill kernel, even with zero local rows or
        # a final stripe below MATE's 128-token decode/prefill boundary.
        width = max(_MIN_PREFILL_ROWS, min(capacity, largest - base))
        lo, hi = min(base, num_tokens), min(base + capacity, num_tokens)
        pack_inputs(
            hidden_states[lo:hi],
            None if topk_ids is None else topk_ids[lo:hi],
            None if topk_weights is None else topk_weights[lo:hi],
            buf,
            width,
            routed_scaling_factor,
        )
        stream.synchronize()
        _barrier(buf.group)
        y = torch.empty(
            (width, hidden_size), dtype=torch.bfloat16, device=hidden_states.device
        )
        with _stream_context():
            _mate().fp8_fp8_mega_moe(
                y,
                experts.mega_l1_weights,
                experts.mega_l2_weights,
                buf,
                activation=activation,
                activation_clamp=activation_clamp,
                fast_math=False,
            )
        output[lo:hi].copy_(y[: hi - lo])
        # Complete peer reads before any rank reuses the shared IPC workspace.
        stream.synchronize()
        _barrier(buf.group)
    return output
