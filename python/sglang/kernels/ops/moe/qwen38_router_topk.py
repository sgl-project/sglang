"""Qwen3.8-Flash-Next MoE routing front on gfx1250, one launch.

Replaces the router GEMM, ``topkGatingSoftmax`` and the shared-expert append:

* GEMM: router logits ``x [M, 2560] @ W [512, 2560]^T`` plus the shared-expert gate row as
  one more N block, with the WMMA pipeline of aiter's gfx1250 ``gemm_a16w16``
  bandwidth-bound kernel (the same instruction chain over K), so the logits (rounded to
  BF16 as the served GEMM stores them) match it bit for bit. 16 x 16 tiles: 33 x
  ceil(M / 16) programs.
* A grid barrier (every program resident; one monotonic counter per grid size), then
  each warp routes one row: softmax top-10 over the 512 logits with the lowest id winning
  ties, renormalized as ``exp(l - max) * (1 / sum)``, and slot 11 = shared expert 512
  with weight ``sigmoid(shared logit) * scale``.
* With an aiter whose quant kernel has the tp_psum prefix and whose fused route path takes
  the 513 experts:
  program 0 zeroes the per-expert counters before the barrier, every route claims its
  slot in its expert with an atomic on them and stores aiter's masked row
  ``slot + expert * M``; the rows and counts go to aiter (``register_qwen38_presort``),
  whose quant kernel derives the expert starts, so aiter's route + psum launch is skipped.
* With an aiter that has the Qwen3.8 decode MoE front end (up to 128 rows): only the GEMM
  runs here (no grid barrier), and the front end routes the same way from its logits,
  builds the expert layout and quantizes the rows in one launch, so aiter's quant launch
  is skipped too.

Outputs ``topk_weights`` FP32 ``[M, 11]`` and ``topk_ids`` int32 ``[M, 11]``, the layout
aiter ``fused_moe`` consumes after ``fused_append_shared_experts_with_weights``.
"""

import functools
import inspect

import torch
import triton
import triton.experimental.gluon.language as gl
from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_a16w16 import (
    create_shared_layouts,
    create_wmma_layouts,
)
from triton.experimental import gluon

N_ROUTED = 512
TOPK = 10
HIDDEN = 2560
MAX_ROWS = 256


@gluon.jit
def _router_topk_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    logit_ptr,
    ctr_ptr,
    ids_ptr,
    wts_ptr,
    cnt_ptr,
    rows_ptr,
    M,
    K,
    stride_xm,
    shared_scale,
    N_ROUTED: gl.constexpr,
    TOPK: gl.constexpr,
    LOGIT_STRIDE: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    SHARED_LAYOUT_A: gl.constexpr,
    SHARED_LAYOUT_B: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    OPERAND_LAYOUT_A: gl.constexpr,
    OPERAND_LAYOUT_B: gl.constexpr,
    ROW_LAYOUT: gl.constexpr,
    LANE_LAYOUT: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    DO_GEMM: gl.constexpr,
    DO_ROUTE: gl.constexpr,
    POLL_TIMEOUT_NS: gl.constexpr = 0,
    COUNT_LAYOUT: gl.constexpr = None,
    SLOT_LAYOUT: gl.constexpr = None,
    MASKED: gl.constexpr = False,
):
    pid = gl.program_id(axis=0)
    nprog = gl.num_programs(axis=0)

    if DO_GEMM:
        num_pid_m = gl.cdiv(M, BLOCK_M)
        pid_m = pid % num_pid_m
        pid_n = pid // num_pid_m
        # N blocks 0 .. N_ROUTED / BLOCK_N - 1 read the router weight; the last one
        # reads the single shared-gate row (the TDM zero-fills its other rows).
        is_shared = pid_n == N_ROUTED // BLOCK_N
        a_base = x_ptr + pid_m * BLOCK_M * stride_xm
        if is_shared:
            b_base = ws_ptr
            n_extent = 1
        else:
            b_base = w_ptr + pid_n * BLOCK_N * K
            n_extent = N_ROUTED - pid_n * BLOCK_N

        a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=a_base,
            shape=(M - pid_m * BLOCK_M, K),
            strides=(stride_xm, 1),
            block_shape=(BLOCK_M, BLOCK_K),
            layout=SHARED_LAYOUT_A,
        )
        b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=b_base,
            shape=(n_extent, K),
            strides=(K, 1),
            block_shape=(BLOCK_N, BLOCK_K),
            layout=SHARED_LAYOUT_B,
        )
        a_buffer = gl.allocate_shared_memory(
            x_ptr.type.element_ty,
            shape=[NUM_BUFFERS, BLOCK_M, BLOCK_K],
            layout=SHARED_LAYOUT_A,
        )
        b_buffer = gl.allocate_shared_memory(
            w_ptr.type.element_ty,
            shape=[NUM_BUFFERS, BLOCK_N, BLOCK_K],
            layout=SHARED_LAYOUT_B,
        )

        load_idx = 0
        compute_idx = 0
        accumulator = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT)
        for _ in gl.static_range(NUM_BUFFERS - 1):
            gl.amd.gfx1250.tdm.async_load(
                a_desc, [0, 0], a_buffer.index(load_idx % NUM_BUFFERS)
            )
            gl.amd.gfx1250.tdm.async_load(
                b_desc, [0, 0], b_buffer.index(load_idx % NUM_BUFFERS)
            )
            a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                a_desc, add_offsets=[0, BLOCK_K]
            )
            b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                b_desc, add_offsets=[0, BLOCK_K]
            )
            load_idx += 1

        num_k_tiles = gl.cdiv(K, BLOCK_K)
        for _ in range(num_k_tiles - (NUM_BUFFERS - 1) - 1):
            gl.amd.gfx1250.tdm.async_load(
                a_desc, [0, 0], a_buffer.index(load_idx % NUM_BUFFERS)
            )
            gl.amd.gfx1250.tdm.async_load(
                b_desc, [0, 0], b_buffer.index(load_idx % NUM_BUFFERS)
            )
            gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1) * 2)
            a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                a_desc, add_offsets=[0, BLOCK_K]
            )
            b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                b_desc, add_offsets=[0, BLOCK_K]
            )
            load_idx += 1
            cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
                a_buffer.index(compute_idx % NUM_BUFFERS), OPERAND_LAYOUT_A
            )
            cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
                b_buffer.index(compute_idx % NUM_BUFFERS).permute([1, 0]),
                OPERAND_LAYOUT_B,
            )
            accumulator = gl.amd.gfx1250.wmma(cur_a, cur_b, accumulator)
            compute_idx += 1

        k_main = (num_k_tiles - 1) * BLOCK_K
        a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            a_desc, set_bounds=[M - pid_m * BLOCK_M, K - k_main]
        )
        b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            b_desc, set_bounds=[n_extent, K - k_main]
        )
        gl.amd.gfx1250.tdm.async_load(
            a_desc, [0, 0], a_buffer.index(load_idx % NUM_BUFFERS)
        )
        gl.amd.gfx1250.tdm.async_load(
            b_desc, [0, 0], b_buffer.index(load_idx % NUM_BUFFERS)
        )
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1) * 2)
        load_idx += 1
        cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
            a_buffer.index(compute_idx % NUM_BUFFERS), OPERAND_LAYOUT_A
        )
        cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
            b_buffer.index(compute_idx % NUM_BUFFERS).permute([1, 0]),
            OPERAND_LAYOUT_B,
        )
        accumulator = gl.amd.gfx1250.wmma(cur_a, cur_b, accumulator)
        compute_idx += 1
        for i in gl.static_range(NUM_BUFFERS - 1):
            gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2 - i) * 2)
            cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
                a_buffer.index(compute_idx % NUM_BUFFERS), OPERAND_LAYOUT_A
            )
            cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
                b_buffer.index(compute_idx % NUM_BUFFERS).permute([1, 0]),
                OPERAND_LAYOUT_B,
            )
            accumulator = gl.amd.gfx1250.wmma(cur_a, cur_b, accumulator)
            compute_idx += 1

        offs_m = pid_m * BLOCK_M + gl.arange(
            0, BLOCK_M, layout=gl.SliceLayout(1, WMMA_LAYOUT)
        )
        offs_n = pid_n * BLOCK_N + gl.arange(
            0, BLOCK_N, layout=gl.SliceLayout(0, WMMA_LAYOUT)
        )
        # Routed logits as the served GEMM stores them (BF16); the shared-gate logit
        # stays FP32, as the fused append computes it.
        rounded = accumulator.to(gl.bfloat16).to(gl.float32)
        value = gl.where(offs_n[None, :] < N_ROUTED, rounded, accumulator)
        # Unmasked: the logits buffer holds whole tiles (_new_logits), and a masked store
        # costs a branch per instruction.
        ptrs = logit_ptr + offs_m[:, None] * LOGIT_STRIDE + offs_n[None, :]
        gl.store(ptrs, value)

    if DO_ROUTE:
        if DO_GEMM:
            # Grid barrier, one arrival per warp: the warp's acq_rel add releases its own
            # logit stores. ctr is a monotonic counter used only by grids of this size,
            # so it is a multiple of the arrivals per launch at every launch start; each
            # warp waits for the next multiple (no reset, one atomic round trip).
            wrow = gl.arange(0, NUM_WARPS, layout=gl.SliceLayout(1, LANE_LAYOUT))
            wcol = gl.arange(0, 32, layout=gl.SliceLayout(0, LANE_LAYOUT))
            zero = (wrow[:, None] * 0 + wcol[None, :] * 0).to(gl.int64)
            lead = (wcol[None, :] == 0) & (wrow[:, None] >= 0)
            total = (nprog * NUM_WARPS).to(gl.int64)
            if MASKED:
                # Program 0 zeroes the per-expert counters before it arrives; every slot
                # claim comes after the barrier.
                if pid == 0:
                    ev = gl.arange(0, 1024, layout=COUNT_LAYOUT)
                    gl.store(cnt_ptr + ev, gl.zeros_like(ev))
            old = gl.atomic_add(
                ctr_ptr + zero, zero + 1, mask=lead, sem="acq_rel", scope="gpu"
            )
            old_w = gl.max(gl.where(lead, old, 0), axis=1)
            expected = ((old_w // total + 1) * total)[:, None] + zero
            if POLL_TIMEOUT_NS > 0:
                gl.atomic_poll(
                    ctr_ptr + zero,
                    expected,
                    sem="acquire",
                    scope="gpu",
                    timeout_ns=POLL_TIMEOUT_NS,
                )
            else:
                gl.atomic_poll(ctr_ptr + zero, expected, sem="acquire", scope="gpu")

        rows = gl.arange(0, NUM_WARPS, layout=gl.SliceLayout(1, ROW_LAYOUT))
        cols = gl.arange(0, N_ROUTED, layout=gl.SliceLayout(0, ROW_LAYOUT))
        slots = gl.arange(0, 16, layout=gl.SliceLayout(0, ROW_LAYOUT))
        for r0 in range(pid * NUM_WARPS, M, nprog * NUM_WARPS):
            r = r0 + rows
            rmask = r < M
            lptr = logit_ptr + r[:, None] * LOGIT_STRIDE
            # Other programs wrote these rows: read them from L2 (.cg), past the CU caches.
            logits = gl.load(
                lptr + cols[None, :],
                mask=rmask[:, None],
                other=0.0,
                cache_modifier=".cg",
            )
            shared = gl.load(
                lptr + N_ROUTED + slots[None, :] * 0,
                mask=rmask[:, None],
                other=0.0,
                cache_modifier=".cg",
            )
            # One int32 key per logit: the order-preserving 16-bit code of its BF16 value
            # in the high half, 65535 - id in the low half, so one max reduction yields the
            # largest logit and, among equal ones, the lowest id (as topkGatingSoftmax).
            h = logits.to(gl.int32, bitcast=True) >> 16
            h = h & 0xFFFF
            h = gl.where(h == 0x8000, 0, h)  # -0.0 ties +0.0, as in a float compare
            o = gl.where(h >= 0x8000, 0xFFFF - h, h | 0x8000)
            key = (o - 0x8000) * 65536 + (65535 - cols[None, :])
            key = gl.where(rmask[:, None], key, -2147483647)
            out_ids = gl.full([NUM_WARPS, 16], N_ROUTED, gl.int32, layout=ROW_LAYOUT)
            out_w = gl.zeros([NUM_WARPS, 16], gl.float32, layout=ROW_LAYOUT)
            denom = gl.zeros(
                [NUM_WARPS], gl.float32, layout=gl.SliceLayout(1, ROW_LAYOUT)
            )
            lmax = gl.zeros(
                [NUM_WARPS], gl.float32, layout=gl.SliceLayout(1, ROW_LAYOUT)
            )
            for k in gl.static_range(TOPK):
                kmax = gl.max(key, axis=1)
                idx = 65535 - (kmax & 0xFFFF)
                ob = (kmax >> 16) + 0x8000
                hb = gl.where(ob >= 0x8000, ob & 0x7FFF, 0xFFFF - ob)
                val = (hb << 16).to(gl.float32, bitcast=True)
                if k == 0:
                    lmax = val
                e = gl.exp(val - lmax)
                denom += e
                out_ids = gl.where(slots[None, :] == k, idx[:, None], out_ids)
                out_w = gl.where(slots[None, :] == k, e[:, None], out_w)
                key = gl.where(key == kmax[:, None], -2147483647, key)
            inv = 1.0 / denom
            out_w = out_w * inv[:, None]
            sig = 1.0 / (1.0 + gl.exp(-shared)) * shared_scale
            out_w = gl.where(slots[None, :] == TOPK, sig, out_w)
            omask = rmask[:, None] & (slots[None, :] <= TOPK)
            optr = r[:, None] * (TOPK + 1) + slots[None, :]
            # One lane per slot: single vector stores / atomics rather than 16 masked,
            # serialized ones per lane.
            ids_l = gl.convert_layout(out_ids, SLOT_LAYOUT)
            ptr_l = gl.convert_layout(optr, SLOT_LAYOUT)
            msk_l = gl.convert_layout(omask.to(gl.int32), SLOT_LAYOUT) != 0
            gl.store(ids_ptr + ptr_l, ids_l, mask=msk_l)
            gl.store(wts_ptr + ptr_l, gl.convert_layout(out_w, SLOT_LAYOUT), mask=msk_l)
            if MASKED:
                # Each route claims its slot inside its expert, as aiter's route phase
                # does, and stores aiter's masked route row; aiter's quant kernel turns it
                # into the contiguous one from the counts.
                one = gl.full([NUM_WARPS, 16], 1, gl.int32, layout=SLOT_LAYOUT)
                slot = gl.atomic_add(
                    cnt_ptr + ids_l, one, mask=msk_l, sem="relaxed", scope="gpu"
                )
                gl.store(rows_ptr + ptr_l, slot + ids_l * M, mask=msk_l)


@functools.lru_cache(maxsize=None)
def _gemm_config(m: int):
    # Each logit is one WMMA chain over K in 32-wide steps whatever the tile, so the
    # tiles are free to favour latency: 16-wide N blocks and 16-row M blocks give
    # 33 x ceil(M / BLOCK_M) programs streaming 80 KB of weight each, with the whole K
    # (5 x 512) in flight. The grid barrier needs every program resident, so fewer
    # buffers (smaller LDS, more workgroups per WGP) as the grid grows: 132 programs at
    # 160 KB, 264 at 128 KB (2 per WGP), 528 at 64 KB (4 per WGP).
    bm, nw = 16, 1
    nb = 5 if m <= 64 else (4 if m <= 128 else 2)
    bn, bk = 16, 512
    cfg = {"waves_per_eu": 0}
    # Warps split M (16-row WMMA tiles); a 16-wide N block is a single WMMA column.
    wmma, op_a, op_b = create_wmma_layouts(
        nw, warp_bases=[(1 << (i + 4), 0) for i in range(nw.bit_length() - 1)]
    )
    sh_a, sh_b = create_shared_layouts(bm, bn, bk, "TN", 16)
    row = gl.BlockedLayout([1, N_ROUTED // 32], [1, 32], [nw, 1], [1, 0])
    lane = gl.BlockedLayout([1, 1], [1, 32], [nw, 1], [1, 0])
    grid = triton.cdiv(m, bm) * (N_ROUTED // bn + 1)
    return dict(
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        NUM_BUFFERS=nb,
        SHARED_LAYOUT_A=sh_a,
        SHARED_LAYOUT_B=sh_b,
        WMMA_LAYOUT=wmma,
        OPERAND_LAYOUT_A=op_a,
        OPERAND_LAYOUT_B=op_b,
        ROW_LAYOUT=row,
        LANE_LAYOUT=lane,
        NUM_WARPS=nw,
        num_warps=nw,
        waves_per_eu=cfg.get("waves_per_eu", 0),
    ), grid


@functools.lru_cache(maxsize=None)
def _grid_fits(device_index: int, m: int) -> bool:
    """Whether every program of the m-row launch can be resident at once, as its grid
    barrier needs: with fewer CUs (a compute partition, CU masking, a smaller part) the
    programs that never start would leave the others spinning forever."""
    cfg, grid = _gemm_config(m)
    props = torch.cuda.get_device_properties(device_index)
    # A and B tiles of every buffer, with headroom for the shared layouts' padding.
    lds = cfg["NUM_BUFFERS"] * (cfg["BLOCK_M"] + cfg["BLOCK_N"]) * cfg["BLOCK_K"] * 2
    lds = lds * 17 // 16
    per_cu = min(
        getattr(props, "shared_memory_per_multiprocessor", 0) // lds,
        props.max_threads_per_multi_processor // (props.warp_size * cfg["NUM_WARPS"]),
    )
    return grid <= props.multi_processor_count * per_cu


def supported(x: torch.Tensor, gate_weight: torch.Tensor, shared_weight) -> bool:
    return (
        x.dim() == 2
        and 0 < x.shape[0] <= MAX_ROWS
        and x.shape[1] == HIDDEN
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and gate_weight.shape == (N_ROUTED, HIDDEN)
        and gate_weight.dtype == torch.bfloat16
        and gate_weight.is_contiguous()
        and shared_weight is not None
        and tuple(shared_weight.shape) == (1, HIDDEN)
        and shared_weight.dtype == torch.bfloat16
        and shared_weight.is_contiguous()
    )


def routing_for_block(block, hidden_states: torch.Tensor):
    """The fused routing of a Qwen2MoeSparseMoeBlock as a StandardTopKOutput, or None
    where the served routing must run (prefill rows, select_experts hooks, EP, expert
    remapping, torch.compile piecewise graphs, unsupported layouts, MoE schemes that route
    from the router logits, too few CUs for the grid barrier)."""
    from sglang.srt.layers.moe.topk import (
        StandardTopKOutput,
        is_expert_remapping_enabled,
        select_experts_hooks_enabled,
    )
    from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph.context_manager import (
        is_in_tc_piecewise_cuda_graph,
    )
    from sglang.srt.runtime_context import get_parallel

    gw = block.gate.weight
    sw = getattr(block.shared_expert_gate, "weight", None)
    cfg = block.topk.topk_config
    ok = getattr(block, "_qwen38_router_ok", None)
    if ok is None:
        ok = block._qwen38_router_ok = (
            block.num_fused_shared_experts == 1
            and get_parallel().moe_ep_size == 1
            and not is_expert_remapping_enabled()
            and cfg.top_k == TOPK
            and cfg.renormalize
            and cfg.scoring_func == "softmax"
            and cfg.correction_bias is None
            and not cfg.use_grouped_topk
            and cfg.custom_routing_function is None
            and cfg.routed_scaling_factor in (None, 1.0)
            and type(gw.data) is torch.Tensor
            # Schemes that route from the raw router logits read router_logits, which
            # the fused routing does not return.
            and not getattr(
                getattr(block.experts, "scheme", None),
                "routes_from_router_logits",
                False,
            )
        )
    if (
        not ok
        or not supported(hidden_states, gw, sw)
        or is_in_tc_piecewise_cuda_graph()
        or not _grid_fits(hidden_states.get_device(), hidden_states.shape[0])
    ):
        return None
    if select_experts_hooks_enabled(cfg):
        return None
    counter = getattr(block, "_qwen38_router_counter", None)
    if counter is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        counter = block._qwen38_router_counter = new_counter(hidden_states.device)
        block._qwen38_router_counts = new_expert_counts(hidden_states.device)
    m = hidden_states.shape[0]
    # aiter's tiles depend on the width the experts are padded to.
    inter_dim = block.experts.w13_weight.shape[1] // 2
    align = _psumfold_align(m, inter_dim)
    if align is not None:
        from aiter.ops.flydsl.grouped_moe_gfx1250 import register_qwen38_presort

        geo = _frontend_geometry(m, inter_dim)
        if geo is not None and geo["align"] == align and hidden_states.is_contiguous():
            from aiter.ops.flydsl.kernels.moe_qwen38_frontend_gfx1250 import (
                qwen38_moe_frontend,
            )

            fe = qwen38_moe_frontend(
                qwen38_router_logits(hidden_states, gw, sw),
                hidden_states,
                block._shared_expert_scale(),
                **geo,
            )
            register_qwen38_presort(fe)
            return StandardTopKOutput(
                topk_weights=fe["topk_weights"],
                topk_ids=fe["topk_ids"],
                router_logits=None,
            )
        wts, ids, _, (rows, counts) = qwen38_router_topk(
            hidden_states,
            gw,
            sw,
            block._shared_expert_scale(),
            counter,
            masked=dict(counts=block._qwen38_router_counts),
        )
        register_qwen38_presort(
            dict(
                kind="masked",
                topk_ids=ids,
                rows=rows,
                counts=counts,
                route_max_m=m,
                align=align,
                experts=N_ROUTED + 1,
            )
        )
        return StandardTopKOutput(topk_weights=wts, topk_ids=ids, router_logits=None)
    wts, ids, _ = qwen38_router_topk(
        hidden_states, gw, sw, block._shared_expert_scale(), counter
    )
    return StandardTopKOutput(topk_weights=wts, topk_ids=ids, router_logits=None)


@functools.lru_cache(maxsize=None)
def _psumfold_align(m: int, inter_dim: int):
    """Row alignment of aiter's fused route path at m rows when the router can hand it
    masked rows + counts (an aiter whose quant kernel has the tp_psum prefix and whose
    fused route path takes the 513 experts, m * 11 within that path's limit); else None."""
    try:
        import aiter.ops.flydsl.grouped_moe_gfx1250 as agm
        import aiter.ops.flydsl.moe_kernels as amk
        from aiter import dtypes
    except ImportError:
        return None
    if not (
        hasattr(amk, "_routeks_tp_psum_args")
        and hasattr(agm, "_fused_route_psum_max_experts")
        and agm._fused_route_psum_max_experts() >= N_ROUTED + 1
        and m * (TOPK + 1) <= agm._FUSED_ROUTE_PSUM_MAX_NUMEL
    ):
        return None
    tiles = agm.qwen38_presort_tiles
    if "inter_dim" in inspect.signature(tiles).parameters:
        return tiles(m, dtypes.fp8, inter_dim)[0]
    return tiles(m, dtypes.fp8)[0]


@functools.lru_cache(maxsize=None)
def _frontend_geometry(m: int, inter_dim: int):
    """The A layout (wmma_rep, align, contiguous_m) aiter's decode MoE front end writes
    for the grouped MoE call at m rows with experts inter_dim wide (as padded), or None
    where that aiter has no front end for it."""
    try:
        from aiter import dtypes
        from aiter.ops.flydsl.kernels import moe_qwen38_frontend_gfx1250 as fe
    except ImportError:
        return None
    geometry = getattr(fe, "qwen38_frontend_geometry", None)
    if (
        geometry is None
        or "inter_dim" not in inspect.signature(geometry).parameters
        or m > fe.MAX_TOKENS
    ):
        return None
    return geometry(m, dtypes.fp8, inter_dim)


def _new_logits(m: int, block_m: int, device) -> torch.Tensor:
    """[m, 528] FP32 at the head of a buffer of whole block_m-row tiles."""
    rows = triton.cdiv(m, block_m) * block_m
    return torch.empty((rows, N_ROUTED + 16), dtype=torch.float32, device=device)[:m]


def qwen38_router_logits(x, gate_weight, shared_weight):
    """The router logits ``[M, 528]`` FP32 alone: the GEMM launch of
    ``qwen38_router_topk(fused=False)`` (routed logits BF16-rounded, the shared-gate
    logit in column 512)."""
    m = x.shape[0]
    cfg, grid = _gemm_config(m)
    logits = _new_logits(m, cfg["BLOCK_M"], x.device)
    # Without DO_ROUTE neither the barrier counter nor the routing outputs are touched;
    # placeholders of their dtypes.
    ctr = torch.empty(2, dtype=torch.int64, device=x.device)
    i32 = torch.empty(1, dtype=torch.int32, device=x.device)
    _router_topk_kernel[(grid,)](
        x,
        gate_weight,
        shared_weight,
        logits,
        ctr,
        i32,
        logits,
        i32,
        i32,
        m,
        HIDDEN,
        x.stride(0),
        1.0,
        N_ROUTED=N_ROUTED,
        TOPK=TOPK,
        LOGIT_STRIDE=N_ROUTED + 16,
        DO_GEMM=True,
        DO_ROUTE=False,
        SLOT_LAYOUT=gl.BlockedLayout([1, 1], [1, 32], [cfg["NUM_WARPS"], 1], [1, 0]),
        **cfg,
    )
    return logits


def clear_presort():
    try:
        from aiter.ops.flydsl.grouped_moe_gfx1250 import register_qwen38_presort
    except ImportError:
        return
    register_qwen38_presort(None)


_COUNTER_SLOTS = 64


def new_counter(device) -> torch.Tensor:
    """The grid-barrier counters of one call site, one per grid size; allocate it outside
    graph capture."""
    return torch.zeros(_COUNTER_SLOTS, dtype=torch.int64, device=device)


_grid_slot = {}


def _counter_for_grid(counter: torch.Tensor, grid: int) -> torch.Tensor:
    slot = 2 * _grid_slot.setdefault(grid, len(_grid_slot))
    assert slot + 1 < counter.numel(), "more grid sizes than barrier counters"
    return counter[slot : slot + 2]


def _padded(numel: int) -> int:
    return triton.cdiv(numel, 1024) * 1024


def new_expert_counts(device) -> torch.Tensor:
    """Per-expert route counters of one call site, zero between calls (the kernel
    resets them); allocate outside graph capture."""
    return torch.zeros(1024, dtype=torch.int32, device=device)


def qwen38_router_topk(
    x,
    gate_weight,
    shared_weight,
    shared_scale,
    counter,
    fused=True,
    poll_timeout_ns=0,
    masked=None,
):
    """Return (topk_weights FP32 [M, 11], topk_ids int32 [M, 11], logits); see the module
    doc. ``masked`` = dict(counts): also claim each route's slot in its expert and return
    (masked rows slot + expert * M, per-expert counts, all 1024 entries) as a 4th value.

    ``fused=False`` runs the same code as two launches (GEMM, then routing), for tests.
    """
    m = x.shape[0]
    cfg, grid = _gemm_config(m)
    logits = _new_logits(m, cfg["BLOCK_M"], x.device)
    numel = m * (TOPK + 1)
    ids = torch.empty(_padded(numel), dtype=torch.int32, device=x.device)
    wts = torch.empty((m, TOPK + 1), dtype=torch.float32, device=x.device)
    slot_layout = gl.BlockedLayout([1, 1], [1, 32], [cfg["NUM_WARPS"], 1], [1, 0])
    if masked is not None:
        assert fused, "the slot claims need the fused launch"
        mrows = torch.empty(_padded(numel), dtype=torch.int32, device=x.device)
        count_args = (masked["counts"], mrows)
        count_kw = dict(
            MASKED=True,
            COUNT_LAYOUT=gl.BlockedLayout(
                [1024 // (32 * cfg["NUM_WARPS"])], [32], [cfg["NUM_WARPS"]], [0]
            ),
            SLOT_LAYOUT=slot_layout,
        )
    else:
        count_args = (ids, ids)
        count_kw = dict(SLOT_LAYOUT=slot_layout)
    args = (
        x,
        gate_weight,
        shared_weight,
        logits,
        _counter_for_grid(counter, grid),
        ids,
        wts,
        *count_args,
        m,
        HIDDEN,
        x.stride(0),
        float(shared_scale),
    )
    common = dict(N_ROUTED=N_ROUTED, TOPK=TOPK, LOGIT_STRIDE=N_ROUTED + 16, **cfg)
    if fused:
        _router_topk_kernel[(grid,)](
            *args,
            DO_GEMM=True,
            DO_ROUTE=True,
            POLL_TIMEOUT_NS=poll_timeout_ns,
            **count_kw,
            **common,
        )
    else:
        _router_topk_kernel[(grid,)](
            *args, DO_GEMM=True, DO_ROUTE=False, **count_kw, **common
        )
        _router_topk_kernel[(grid,)](
            *args, DO_GEMM=False, DO_ROUTE=True, **count_kw, **common
        )
    ids = ids[:numel].view(m, TOPK + 1)
    if masked is not None:
        return wts, ids, logits, (mrows[:numel], masked["counts"])
    return wts, ids, logits
