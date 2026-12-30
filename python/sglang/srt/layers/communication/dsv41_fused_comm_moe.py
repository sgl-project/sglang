"""DeepSeek-V4.1-Flash routed experts with the EP dispatch and combine fused into the expert kernels, under
``--moe-a2a-backend megamoe`` on SM90 (EP4, attention DP4, one node).

The layers ``take_layer`` admits run these kernels (``sglang.kernels.ops.communication.dsv41_fused_comm_moe``) in place of
DeepGEMM's SM90 MXFP4 MegaMoE; every other layer, and every other configuration, keeps MegaMoE unchanged. Like MegaMoE, a layer
keeps this rank's rows: the router runs on them, the shared expert runs on them (on the MoE's alternate stream under CUDA graph
capture) and the layer returns this rank's rows of the routed sum. In between, a decode node all-gathers the routing (6 ids + 6
weights, 48 B per row; the prefill kernels send the ids themselves); the kernels push each row (E4M3) to the ranks hosting one of
its experts, write each partial straight into the owner rank's staging slot and sum in fixed order.

Only P/D nodes take layers: a prefill node (``--disaggregation-mode prefill``) prepares them in the prefill kernels' layout, a
decode node in the decode kernels' layout (a node that serves both, or one started with ``--enable-pd-role-switch``, keeps
MegaMoE: one phase would run the other phase's kernels). Preparing replaces MegaMoE's weight transform, so only one layout is
ever resident. A prefill node sizes its staging for the step's rows per rank (``max_prefill_buffer_tokens``, 2048 to 8192 rows).
A call that does not fit one kernel call runs as several; rows stay on their rank. Decisions depend only on
the layer and the global row counts, so all ranks decide the same. Draft layers keep MegaMoE; so does every layer
under a load format that bypasses the model's own weight loading or moves its state_dict (listed below) or with a weight cache,
and a layer with an expert matrix that spans more exponents than the layouts keep (decided on all ranks together). The kernels'
layout lives outside the module parameters, so weight export is refused for a model with such layers. The symmetric-memory
workspace of the EP group (``Workspace``) is built by the first such layer and shared by all of them.
"""

from __future__ import annotations

import importlib.util
import logging
import time
from contextlib import nullcontext
from typing import List, Optional

import torch
from torch.nn.parameter import Parameter

from sglang.kernels.ops.communication import dsv41_fused_comm_moe as kernels

logger = logging.getLogger(__name__)

_NUM_EXPERTS = kernels.E * kernels.W
_SWIGLU_LIMIT = 10.0

_ws: Optional[Workspace] = (
    None  # the one workspace of this process (EP group = TP group)
)
# Load formats that run process_weights_after_loading before the weights are in (sharded_state, presharded) or that move the model's
# state_dict (remote, remote_instance, ipc_cache): the kernels' layout lives outside it, so these keep MegaMoE (as dense DWDP refuses
# them, arg_groups/parallel_hook.py).
_LOAD_FORMATS_KEEP_MEGAMOE = (
    "sharded_state",
    "presharded",
    "remote",
    "remote_instance",
    "ipc_cache",
)
_EXPORT_ERROR = (
    "DeepSeek-V4.1 fused-communication MoE keeps its routed-expert weights in the kernels' layout outside the module parameters; "
    "weights cannot be exported. Restart with another --moe-a2a-backend to export."
)


def _check_every_rank(
    error: Exception | None,
    what: str,
    group: torch.distributed.ProcessGroup,
    rank: int,
    device: torch.device,
) -> None:
    """Collective: raises on every rank of the group if one of them has an error, so that no rank goes on and waits for it."""
    ok = torch.tensor([error is None], dtype=torch.int32, device=device)
    torch.distributed.all_reduce(ok, op=torch.distributed.ReduceOp.MIN, group=group)
    if not bool(ok.item()):
        why = f"rank {rank}: {error!r}" if error is not None else "on another rank"
        raise RuntimeError(
            f"DeepSeek-V4.1 fused-communication MoE: {what} ({why}). To run without it, choose another --moe-a2a-backend."
        ) from error


class Workspace:
    """Symmetric buffers of the kernels: gathered rows, staging of the partial sums and flags (decode 130 MiB per rank; prefill
    40 MiB + 60 KiB per staged row, 160 MiB at 2048 rows per rank), and the compiled kernels of one mode. Collective: every rank
    of the EP group builds it once, in the same order. A rank that cannot allocate the buffers or compile the
    kernels makes every rank raise (no rank waits for a peer that has given up)."""

    def __init__(
        self,
        group: torch.distributed.ProcessGroup,
        rank: int,
        device: torch.device,
        layout: kernels.Layout,
    ):
        import torch.distributed._symmetric_memory as symm_mem

        try:
            xg = symm_mem.empty((layout.xg_bytes,), dtype=torch.uint8, device=device)
            stg = symm_mem.empty(
                (layout.stg_elems,), dtype=torch.bfloat16, device=device
            )
            flags = symm_mem.empty((layout.f_ints,), dtype=torch.int64, device=device)
            error = None
        except Exception as e:  # reported on every rank below
            error = e
        _check_every_rank(
            error,
            "the symmetric-memory workspace could not be allocated; it needs CUDA symmetric memory over NVLink "
            "between the 4 GPUs of one node",
            group,
            rank,
            device,
        )
        flags.zero_()
        torch.cuda.synchronize(device)
        handles = [symm_mem.rendezvous(t, group.group_name) for t in (xg, stg, flags)]
        if handles[0].world_size != kernels.W:
            raise ValueError(
                f"fused-comm MoE needs an EP group of {kernels.W} ranks, got {handles[0].world_size}"
            )
        ptr = lambda h, dt: [
            h.get_buffer(r, (1,), dt).data_ptr() for r in range(kernels.W)
        ]
        self.group = group
        self.rank = rank
        self.device = device
        self.layout = layout
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.xg = ptr(handles[0], torch.uint8)
        self.stg = ptr(handles[1], torch.bfloat16)
        self.fl = ptr(handles[2], torch.int64)
        self.flags = flags
        self.work_d = {}  # decode: scratch bytes per row count
        self._keep = (xg, stg, handles)
        try:
            kernels.build(device, layout.prefill)
            error = None
        except Exception as e:  # reported on every rank below
            error = e
        _check_every_rank(
            error, "the kernels could not be compiled", group, rank, device
        )
        torch.cuda.synchronize(device)


def _serving_supported(
    p,
    *,
    megamoe: bool,
    runner_auto: bool,
    eplb: bool,
    all_counts: bool,
    load_format: str,
    weight_cache_mode: str,
    disaggregation_mode: str,
    pd_role_switch: bool,
) -> bool:
    """The parallel and serving configuration the kernels are built for, from values that are the same on every rank. p: the
    parallel sizes (nnodes, tp, moe_ep, moe_tp, attn_dp, attn_tp, attn_cp, pp)."""
    return (
        (p.nnodes, p.tp_size, p.moe_ep_size, p.moe_tp_size)
        == (1, kernels.W, kernels.W, 1)
        and (p.attn_dp_size, p.attn_tp_size, p.attn_cp_size, p.pp_size)
        == (kernels.W, 1, 1, 1)
        and megamoe
        and runner_auto  # MegaMoE's own weight path (Fp8MoEMethod)
        and not eplb
        # Every rank's row counts each forward (local-only with --moe-dense-tp-size 1 --enable-dp-lm-head).
        and all_counts
        and load_format not in _LOAD_FORMATS_KEEP_MEGAMOE
        and weight_cache_mode == "off"  # cached weights skip the loaders
        # The layout is picked at load: a node serving both phases, or switching role later,
        # would run one phase on the other phase's kernels.
        and disaggregation_mode in ("prefill", "decode")
        and not pd_role_switch
    )


def _runtime_supported() -> bool:
    """The hardware and the serving configuration of this process; the same on every rank."""
    from sglang.kernels.arch import current_arch
    from sglang.srt.layers.dp_attention import require_mlp_tp_gather
    from sglang.srt.layers.moe import get_moe_a2a_backend, get_moe_runner_backend
    from sglang.srt.runtime_context import get_disagg, get_exec, get_model, get_parallel

    model = get_model()
    disagg = get_disagg()
    return (
        torch.cuda.is_available()
        and current_arch().is_sm(9, 0)
        and importlib.util.find_spec("cuda.bindings") is not None
        and _serving_supported(
            get_parallel(),
            megamoe=get_moe_a2a_backend().is_megamoe(),
            runner_auto=get_moe_runner_backend().is_auto(),
            eplb=get_exec().moe.enable_eplb,
            all_counts=require_mlp_tp_gather(),
            load_format=model.load_format,
            weight_cache_mode=model.weight_cache_mode,
            disaggregation_mode=disagg.disaggregation_mode,
            pd_role_switch=disagg.enable_pd_role_switch,
        )
    )


def mark_candidate(
    experts, config, *, is_deepseek_v4: bool, is_nextn: bool, is_hash: bool
) -> None:
    """At construction of a MoE layer: the routed experts of a V4.1-Flash target layer may take the kernels at weight loading.
    Hash-routed layers keep MegaMoE: the kernels need distinct experts per row, which a hash table does not promise."""
    if (
        is_deepseek_v4
        and not is_nextn
        and not is_hash
        and config.model_type == "deepseek_v41"
        and config.n_routed_experts == _NUM_EXPERTS
        and config.num_experts_per_tok == kernels.TOPK
        and config.hidden_size == kernels.H
        and config.moe_intermediate_size == kernels.I
    ):
        experts._fused_comm_moe_candidate = True


def _layer_supported(experts) -> bool:
    cfg = experts.moe_runner_config
    shape = (*experts.w13_weight.shape, *experts.w2_weight.shape)
    return (
        getattr(experts, "_fused_comm_moe_candidate", False)
        and shape
        == (
            kernels.E,
            2 * kernels.I,
            kernels.H // 2,
            kernels.E,
            kernels.H,
            kernels.I // 2,
        )
        and experts.w13_weight.dtype in (torch.int8, torch.uint8)
        and experts.w2_weight.dtype in (torch.int8, torch.uint8)
        and experts.w13_weight_scale_inv.dtype in _SCALE_DTYPES
        and experts.w2_weight_scale_inv.dtype in _SCALE_DTYPES
        and cfg.top_k == kernels.TOPK
        and cfg.is_gated
        and cfg.swiglu_limit == _SWIGLU_LIMIT
        and experts.w13_weight.device.type == "cuda"
        and _runtime_supported()
    )


_SCALE_DTYPES = (torch.float32, torch.float8_e8m0fnu)


def _e8m0_bytes(scale: torch.Tensor):
    """MXFP4 block scales (fp32 or E8M0) as their E8M0 bytes, and whether every one is a power of two (an fp32 scale with mantissa
    bits has no E8M0 byte)."""
    if scale.dtype == torch.float8_e8m0fnu:
        return scale.view(torch.uint8).contiguous(), True
    bits = scale.contiguous().view(torch.int32)
    return (bits >> 23).to(torch.uint8), not bool((bits & 0x807FFFFF).any())


def _fits_layout(experts, weights, scales_exact: bool) -> bool:
    """Whether every rank's local experts of this layer fit the kernels' layout: E8M0 scales, and no non-zero block below the 12
    exponent levels an expert matrix keeps. Experts differ per rank, so the ranks decide together (collective)."""
    from sglang.srt.runtime_context import get_parallel

    misses = sum(
        kernels.exponent_window_misses(weights[n], weights[n + "_scale"])
        for n in ("w13", "w2")
    )
    bad = torch.tensor(
        [misses, int(not scales_exact)], dtype=torch.int64, device=weights["w13"].device
    )
    torch.distributed.all_reduce(bad, group=get_parallel().tp_group.device_group)
    misses, inexact = bad.tolist()
    if misses or inexact:
        logger.warning(
            "fused-comm MoE: layer %s stays on MegaMoE: %d weight blocks outside the 12 exponent levels of their expert matrix, "
            "%d ranks with block scales that are not powers of two",
            getattr(experts, "layer_id", "?"),
            misses,
            inexact,
        )
    return not (misses or inexact)


def _workspace_layout(*, disaggregation_mode: str, prefill_rows: int) -> kernels.Layout:
    """The workspace layout of a P/D node. prefill_rows: the new rows one rank runs in a prefill step (the chunk after the
    DP division, 0 without chunking); a step with more rows runs as several calls."""
    if disaggregation_mode == "prefill":
        return kernels.prefill_layout(prefill_rows)
    return kernels.DECODE_LAYOUT


def take_layer(experts) -> bool:
    """At weight loading, in place of MegaMoE's SM90 MXFP4 weight transform: whether this layer runs the fused kernels. If so its
    local experts are laid out for them and the checkpoint weights released; the first such layer builds the workspace (collective)."""
    global _ws
    if not _layer_supported(experts):
        return False
    from sglang.srt.runtime_context import (
        get_disagg,
        get_parallel,
        max_prefill_buffer_tokens,
    )

    p = get_parallel()
    if p.moe_ep_rank != p.tp_rank:
        raise RuntimeError(
            f"fused-comm MoE needs EP rank = TP rank, got EP rank {p.moe_ep_rank} on TP rank {p.tp_rank}"
        )
    layout = _workspace_layout(
        disaggregation_mode=get_disagg().disaggregation_mode,
        prefill_rows=max_prefill_buffer_tokens(),
    )
    prefill = layout.prefill
    dev = experts.w13_weight.device
    group = p.tp_group
    w13_scale, w13_exact = _e8m0_bytes(experts.w13_weight_scale_inv.data)
    w2_scale, w2_exact = _e8m0_bytes(experts.w2_weight_scale_inv.data)
    weights = dict(
        w13=experts.w13_weight.data.view(torch.uint8).contiguous(),
        w13_scale=w13_scale,
        w2=experts.w2_weight.data.view(torch.uint8).contiguous(),
        w2_scale=w2_scale,
    )
    if not _fits_layout(experts, weights, w13_exact and w2_exact):
        return False
    if (
        _ws is None
        or _ws.group is not group.device_group
        or _ws.device != dev
        or _ws.layout != layout
    ):  # none yet, or one of an earlier runtime in this process
        t = time.time()
        _ws = None
        _ws = Workspace(group.device_group, group.rank_in_group, dev, layout)
        logger.info(
            "fused-comm MoE: workspace ready (%s kernels, %d rows per rank), %.1f s",
            "prefill" if prefill else "decode",
            layout.rows_rank,
            time.time() - t,
        )
    if prefill:
        st = kernels.prepare_prefill_weights(**weights, ep_rank=p.moe_ep_rank)
    else:
        st = kernels.prepare_decode_weights(**weights)
    del weights
    for name in (
        "w13_weight",
        "w2_weight",
        "w13_weight_scale_inv",
        "w2_weight_scale_inv",
    ):
        param = getattr(experts, name)
        setattr(
            experts,
            name,
            Parameter(
                torch.empty(0, dtype=param.dtype, device=dev), requires_grad=False
            ),
        )
    torch.cuda.empty_cache()
    experts._fused_comm_moe_state = st
    experts._weight_export_error = _EXPORT_ERROR
    return True


def layer_state(experts) -> Optional[dict]:
    """The layer's weights in the kernels' layout, or None for a layer on MegaMoE's path."""
    return getattr(experts, "_fused_comm_moe_state", None)


def _exchange_routing(group, ids: torch.Tensor, tw: torch.Tensor, sizes: List[int]):
    mr, M = sizes[_ws.rank], sum(sizes)
    route = torch.cat((ids, tw.view(torch.int32)), 1)  # [mr, 12]
    routes = route.new_empty((M, 2 * kernels.TOPK))
    if all(s == mr for s in sizes):
        group.all_gather_into_tensor(routes, route)
    else:
        group.all_gatherv(route, sizes=sizes, output=routes)
    routes = routes.view(M, 2, kernels.TOPK).transpose(0, 1).contiguous()
    return routes[0], routes[1].view(torch.float32)


def run(
    st: dict,
    sizes: List[int],
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """st: the layer's weights in the kernels' layout; sizes: rows per rank, all ranks; x, topk_*: this rank's rows. Returns this
    rank's rows of the routed sum over all ranks."""
    from sglang.srt.runtime_context import get_parallel

    m, mr, M = x.shape[0], sizes[_ws.rank], sum(sizes)
    if M == 0:
        return x.new_zeros((m, x.shape[1]))
    ids = topk_ids.to(torch.int32)
    tw = topk_weights.to(torch.float32)
    if ids.shape[1] != kernels.TOPK:
        raise ValueError(
            f"fused-comm MoE is built for top-{kernels.TOPK}, got {ids.shape[1]}"
        )
    if m > mr:
        raise ValueError(
            f"fused-comm MoE: rank {_ws.rank} holds {m} rows, more than its {mr} in the global counts {sizes}"
        )
    if m < mr:
        # The count is above this rank's rows (counts padded for a DP gather): the added rows route nowhere and are cut again.
        n = m
        x2 = x.new_zeros((mr, x.shape[1]))
        x2[:n] = x[:n]
        ids2 = ids.new_full((mr, kernels.TOPK), -1)
        ids2[:n] = ids[:n]
        tw2 = tw.new_zeros((mr, kernels.TOPK))
        tw2[:n] = tw[:n]
        x, ids, tw = x2, ids2, tw2
    if _ws.layout.prefill:  # the kernels exchange the routing
        ids, tw = ids.contiguous(), tw.contiguous()
    else:
        ids, tw = _exchange_routing(get_parallel().tp_group, ids, tw, sizes)
    out = kernels.run_split(_ws, st, x.contiguous(), ids, tw, sizes)
    return out[:m] if m < mr else out


def _shared_stream(moe, num_rows: int) -> Optional[torch.cuda.Stream]:
    """The stream the routed experts run on while the shared expert runs: the MoE's alternate stream on a CUDA graph capture, as
    MegaMoE forks (forward_mega_moe), else None (one stream)."""
    from sglang.srt.model_executor.runner import get_is_capture_mode
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
        is_in_breakable_cuda_graph,
    )

    if (
        moe.alt_stream is not None
        and num_rows > 0
        and get_is_capture_mode()
        and not is_in_breakable_cuda_graph()
    ):
        return moe.alt_stream
    return None


def forward(
    moe,
    hidden_states: torch.Tensor,
    forward_batch,
    input_ids_global: Optional[torch.Tensor],
) -> torch.Tensor:
    """The MoE layer for a layer that layer_state admits, in place of forward_mega_moe: this rank's rows in, this rank's rows of
    routed sum + shared expert out."""
    from sglang.srt.layers.dp_attention import (
        get_dp_global_num_tokens,
        note_dp_exchange_in_prefill_graph,
    )
    from sglang.srt.layers.moe.mega_moe import route_rows, routed_scaling_factor_of

    sizes = [int(n) for n in get_dp_global_num_tokens()]
    if len(sizes) == 1:
        from sglang.srt.models.deepseek_v4_replay_tail import in_replay_tail_graph

        if in_replay_tail_graph():
            # A prefill node's SWA bounded replay, and the prefill graphs a decode node started with an explicit
            # prefill graph backend captures, run late layers in a DecoderReplayTail graph, which under MegaMoE
            # publishes one count: every rank runs the largest rank's bucket.
            sizes = sizes * kernels.W
    if len(sizes) != kernels.W:
        raise ValueError(f"fused-comm MoE needs every rank's row count, got {sizes}")
    # The layer exchanges rows over the DP ranks as a DP gather does; a prefill node,
    # or a decode node started with an explicit prefill graph backend, captures prefill graphs through this layer.
    note_dp_exchange_in_prefill_graph()
    stream = _shared_stream(moe, hidden_states.shape[0])
    if stream is not None:
        current = torch.cuda.current_stream()
        stream.wait_stream(current)
    shared = moe._forward_shared_experts(hidden_states)
    with torch.cuda.stream(stream) if stream is not None else nullcontext():
        x = hidden_states
        if x.shape[0] > 0:
            topk_ids, topk_weights = route_rows(moe, x, forward_batch, input_ids_global)
        else:
            topk_ids = torch.empty(
                (0, kernels.TOPK), dtype=torch.int32, device=x.device
            )
            topk_weights = torch.empty(
                (0, kernels.TOPK), dtype=torch.float32, device=x.device
            )
        scale = routed_scaling_factor_of(moe)
        if scale != 1.0:
            topk_weights = topk_weights * scale
        y = run(layer_state(moe.experts), sizes, x, topk_ids, topk_weights)
    if stream is not None:
        current.wait_stream(stream)
    if shared is not None:
        y.add_(shared)
    return y
