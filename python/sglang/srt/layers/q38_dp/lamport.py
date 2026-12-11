"""L42 arm B: serve the attention-DP MoE gather / reduce-scatter of SGLang's tp group with TRT's Lamport
round trip (torch symm_mem over the whole group; MNNVL across the two trays of DEP8).

Patches GroupCoordinator._all_gather_into_tensor / _reduce_scatter_tensor (what the registered custom ops
call). A call takes the Lamport launch when the group is the whole world, the operand is bf16 [rows, 2560]
with 1 <= rows <= 512 a rank, and the workspace is built; otherwise NCCL. Every rank sees the same shapes
for these collectives, so every rank picks the same path. The workspace is built at the first eligible
call outside graph capture (collective: every rank makes that call). Host-index slots (TRT's lamport_step):
`wrap_forward(cls)` brackets the model forward in one `LamportSteps` region (captured with the graph); with
SGLANG_Q38_DP_LAMPORT_STEP=0 the device-counter form (no region; ~2-3 us/call slower at W=8 in the microbench).
"""
import logging
import os

import torch

logger = logging.getLogger(__name__)
_H = 2560
_STATE = {"trip": None, "failed": False, "rs": None, "armed": False, "pending": None, "logged": set(), "dfin": None}
_RS_INJECT = os.environ.get("SGLANG_Q38_DP_RS_INJECT", "0") == "1"
#: Arm D: the MoE hands its unfinalized output (+ gated shared partial) to the fused RS (`fin` form).
_FIN = _RS_INJECT and os.environ.get("SGLANG_Q38_DP_RS_FINALIZE", "0") == "1"
#: Stage only on MAX_LEN batches whose MoE rows are world x this rank's padded rows (the exit's RS is then the
#: patched one), and form the placeholder before any all-reduce / reduce_scatterv reads it.
_FIN_GUARD = os.environ.get("SGLANG_Q38_DP_RS_FINALIZE_GUARD", "1") == "1"
_STEPS = None
if os.environ.get("SGLANG_Q38_DP_LAMPORT_STEP", "1") == "1":
    from sglang.srt.layers.q38_dp import lamport_round_trip as _rt

    _STEPS = _rt.LamportSteps()


def _trip(group):
    st = _STATE
    if st["trip"] is not None or st["failed"]:
        return st["trip"]
    if torch.cuda.is_current_stream_capturing():
        return None
    import torch.distributed as dist

    from sglang.srt.layers.q38_dp import lamport_round_trip as rt

    try:
        max_rows = int(os.environ.get("SGLANG_Q38_DP_LAMPORT_MAX_ROWS", "512"))
        st["trip"] = rt.build(_H, max_rows, dist.get_rank(), group.world_size, steps=_STEPS)
        if _RS_INJECT:
            from sglang.srt.layers.q38_dp import lamport_rs_inject as rsi

            st["rs"] = rsi.build(st["trip"], 4, rsi.LAYOUTS.get(group.world_size, rsi.LAYOUTS[8]), fin=_FIN, topk=10,
                                  pdl=os.environ.get("SGLANG_Q38_HC_PDL_CHAIN", "0") == "1")
            logger.warning(f"L65_PDL_ENGAGED rs_fin={st['rs'].pdl}")
            st["sms"] = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
            logger.warning(f"L42_RS_INJECT_BUILT layouts={st['rs'].layouts} inj_logit={rsi._INJ_LOGIT} fin={_FIN} fin_sp={rsi._FIN_SP}")
        logger.warning(f"L42_LAMPORT_ENGAGED world={group.world_size} max_rows={st['trip'].max_rows} step={_STEPS is not None}")
    except Exception as e:  # noqa: BLE001
        st["failed"] = True
        logger.warning(f"L42_LAMPORT_FAILED {type(e).__name__}: {e}")
    return st["trip"]


def _eligible(group, rows, t):
    import torch.distributed as dist

    return (
        group.world_size > 1
        and group.world_size == dist.get_world_size()
        and group.rank_in_group == dist.get_rank()
        and t.dtype is torch.bfloat16
        and t.dim() == 2
        and t.shape[1] == _H
        and 1 <= rows <= 512
        and t.is_contiguous()
    )


def install():
    from sglang.srt.distributed.parallel_state import GroupCoordinator

    if getattr(GroupCoordinator, "_dp_lamport", False):
        return
    orig_ag = GroupCoordinator._all_gather_into_tensor
    orig_rs = GroupCoordinator._reduce_scatter_tensor

    def _all_gather_into_tensor(self, output, input):
        flush()
        materialize()
        if _eligible(self, input.shape[0] if input.dim() == 2 else 0, input) and output.is_contiguous():
            trip = _trip(self)
            if trip is not None and input.shape[0] <= trip.max_rows:
                trip._launch(trip.gather_fn, input, output.view(-1, _H))
                return
        return orig_ag(self, output, input)

    def _reduce_scatter_tensor(self, output, input):
        flush()
        armed, _STATE["armed"] = _STATE["armed"], False
        dfin = _STATE["dfin"]
        if dfin is not None and input.data_ptr() != dfin[0].data_ptr():
            # Something other than this RS read the placeholder first: its contents were never formed.
            raise RuntimeError("L42 arm D: the RS input is not the deferred-finalize placeholder")
        rows = output.shape[0] if output.dim() == 2 else 0
        if _eligible(self, rows, input) and output.is_contiguous() and input.shape[0] == rows * self.world_size:
            trip = _trip(self)
            if trip is not None and rows <= trip.max_rows:
                if armed and _STATE["rs"] is not None and rows <= _rsi_max_rows():
                    # Arm C: the next site's combine launches this RS fused with its inject + norm.
                    _STATE["pending"] = (input, output, dfin[1] if dfin is not None else None)
                    _STATE["dfin"] = None
                    return output
                materialize()
                trip._launch(trip.reduce_fn, input, output)
                return output
        materialize()
        return orig_rs(self, output, input)

    GroupCoordinator._all_gather_into_tensor = _all_gather_into_tensor
    GroupCoordinator._reduce_scatter_tensor = _reduce_scatter_tensor
    if _FIN and _FIN_GUARD:
        orig_ar = GroupCoordinator.all_reduce
        orig_rsv = GroupCoordinator.reduce_scatterv

        def all_reduce(self, input_):
            _form_if_staged(input_, "all_reduce")
            return orig_ar(self, input_)

        def reduce_scatterv(self, input_, output=None, sizes=None):
            _form_if_staged(input_, "reduce_scatterv")
            return orig_rsv(self, input_, output=output, sizes=sizes)

        GroupCoordinator.all_reduce = all_reduce
        GroupCoordinator.reduce_scatterv = reduce_scatterv
    GroupCoordinator._dp_lamport = True
    logger.warning("L42_LAMPORT_INSTALLED")


def wrap_forward(cls):
    """Bracket `cls.forward` in one LamportSteps region (no-op in the device-counter form)."""
    if _STEPS is None or getattr(cls.forward, "_l42_region", False):
        return
    fwd = cls.forward

    def forward(self, *a, **k):
        with _STEPS.region():
            out = fwd(self, *a, **k)
            flush()
            return out

    forward._l42_region = True
    cls.forward = forward


def _rsi_max_rows():
    from sglang.srt.layers.q38_dp import lamport_rs_inject as rsi

    return rsi.MAX_ROWS


def _once(tag, msg):
    if tag not in _STATE["logged"]:
        _STATE["logged"].add(tag)
        logger.warning(msg)


def arm_defer():
    """The layer whose combine can take the fused launch arms the next eligible RS (one shot)."""
    if _RS_INJECT:
        _STATE["armed"] = True


def disarm():
    _STATE["armed"] = False


def flush():
    """Launch a deferred RS that no fused combine took (its output is then read as usual)."""
    p = _STATE["pending"]
    if p is not None:
        _STATE["pending"] = None
        if p[2] is not None:
            _finalize_into(p[0], p[2])
        trip = _STATE["trip"]
        trip._launch(trip.reduce_fn, p[0], p[1])
        _once("miss", "L42_RS_INJECT_FLUSH a deferred RS was launched unfused")


def _finalize_into(dst, d):
    """The MoE's own deferred finalize (`moe_finalize_fuse_shared`: routed + gated shared, one rounding)."""
    from sglang.kernels.ops.moe.moe_finalize_fuse_shared import moe_finalize_fuse_shared

    dst.copy_(moe_finalize_fuse_shared(d.routed_output, d.permuted_indices.reshape(-1), d.expert_weights,
                                       d.gated_shared_output, d.expert_weights.shape[1]))
    _once("dmat", f"L42_RS_FIN_MATERIALIZED rows={dst.shape[0]}")


def fin_rows_ok(m, forward_batch=None) -> bool:
    """Arm D stages a layer's finalize only where its RS can be the fused Lamport launch."""
    import torch.distributed as dist

    if not _FIN or _STATE["failed"] or not dist.is_initialized():
        return False
    w = dist.get_world_size()
    if not (m > 0 and m % w == 0 and m // w <= min(_rsi_max_rows(), 512)):
        return False
    if _FIN_GUARD and forward_batch is not None:
        # SUM_LEN exits all-reduce + scatter (no RS), and an eager rank's rows may not tile the gathered buffer.
        mode = getattr(forward_batch, "dp_padding_mode", None)
        from sglang.srt.layers.dp_attention import get_local_dp_buffer_len

        local = get_local_dp_buffer_len()
        if mode is None or not mode.is_max_len() or local * w != m:
            _once(("guard", m, local, str(mode)), f"L42_RS_FIN_GUARD unstaged rows={m} local={local} mode={mode}")
            return False
    return True


def _form_if_staged(t, op):
    p = _STATE["dfin"]
    if p is not None and t.data_ptr() == p[0].data_ptr():
        _once(("guardread", op), f"L42_RS_FIN_GUARD formed the placeholder before {op}")
        materialize()


def stage_fin(d):
    """Hold the MoE's deferred finalize; return the [m, H] tensor the boundary reduce-scatters (formed
    only if that RS is not the fused `fin` launch)."""
    materialize()
    ph = torch.empty(d.m, _H, dtype=torch.bfloat16, device=d.routed_output.device)
    _STATE["dfin"] = (ph, d)
    return ph


def materialize():
    p = _STATE["dfin"]
    if p is not None:
        _STATE["dfin"] = None
        _finalize_into(p[0], p[1])


def finish_stage():
    if _STATE["dfin"] is not None:
        _once("late", "L42_RS_FIN_LATE a staged finalize reached the end of its layer without an RS")
        materialize()


def pending_for(block) -> bool:
    p = _STATE["pending"]
    return p is not None and p[1].data_ptr() == block.data_ptr() and p[1].shape == block.shape


def fused_combine(block, hc, inject_logits, norm_weight, eps, shared):
    """`(hc_out, normed)` from the deferred RS of `block` + shared combine + inject + norm, or None
    (the RS is then flushed and the caller runs its own combine)."""
    if not pending_for(block):
        flush()
        return None
    from sglang.srt.layers.q38_dp import lamport_rs_inject as rsi

    if shared is None:
        # a2a none: the TP-sharded shared expert was already summed into the partials before the RS;
        # the kernel's combine then adds sigmoid(0) * 0 (exact).
        z = _STATE.setdefault("zeros", {})
        key = (block.shape[0], block.device)
        if key not in z:
            z[key] = (torch.zeros(block.shape[0], _H, dtype=torch.bfloat16, device=block.device),
                      torch.zeros(block.shape[0], dtype=torch.bfloat16, device=block.device))
        sh, gate = z[key]
        partial, _, d = _STATE["pending"]
        rs = _STATE["rs"]
        if d is not None:
            rows = hc.shape[0]
            g2, w, e2p, sp = d.routed_output, d.expert_weights, d.permuted_indices, d.gated_shared_output
            why = (rs.refuses_fin(hc, inject_logits, norm_weight, sh, gate)
                   or rs.fin_operands_refuse(rows, g2, w, e2p)
                   or (None if rsi.fin_resident(rows, 4, rs.layouts, _STATE["sms"]) else "not one resident wave")
                   or (None if sp is not None and sp.dtype is torch.bfloat16 and sp.is_contiguous()
                       and tuple(sp.shape) == (rs.trip.world * rows, _H) else f"shared partial {None if sp is None else (tuple(sp.shape), sp.dtype)}"))
            if why is None and not rsi._SHARED_DOT:
                _STATE["pending"] = None
                _once(("fin", rows), f"L42_RS_FIN_ENGAGED rows={rows} w={w.dtype} P={g2.shape[0]}")
                return rs.run_fin(g2, w, e2p, hc, inject_logits, norm_weight, eps, sh, gate, sp=sp)
            _once(("finref", why), f"L42_RS_FIN_REFUSED {why}")
            _finalize_into(partial, d)
            _STATE["pending"] = (partial, _STATE["pending"][1], None)
        why = rs.refuses(partial, hc, inject_logits, norm_weight, sh, gate)
        if why is not None or rsi._SHARED_DOT:
            _once("refuse0", f"L42_RS_INJECT_REFUSED no-shared {why} dot={rsi._SHARED_DOT}")
            flush()
            return None
        _STATE["pending"] = None
        _once("fused", f"L42_RS_INJECT_ENGAGED rows={hc.shape[0]} shared=none")
        return rs.run(partial, hc, inject_logits, norm_weight, eps, sh, gate)
    hid, sgw, sh = shared
    dot = rsi._SHARED_DOT and hid.is_contiguous() and sgw.is_contiguous() and hid.shape == sh.shape
    if rsi._SHARED_DOT and not dot:  # the dot-mode kernel always reads hid / sgw
        _once("nodot", f"L42_RS_INJECT_REFUSED dot operands {tuple(hid.shape)} {tuple(sh.shape)}")
        flush()
        return None
    gate = hid[:, 0] if dot else torch.nn.functional.linear(hid, sgw.view(1, -1)).view(-1)
    partial, _, d = _STATE["pending"]
    if d is not None:
        _finalize_into(partial, d)
        _STATE["pending"] = (partial, _STATE["pending"][1], None)
    rs = _STATE["rs"]
    why = rs.refuses(partial, hc, inject_logits, norm_weight, sh, gate)
    if why is not None:
        _once("refuse", f"L42_RS_INJECT_REFUSED {why}")
        flush()
        return None
    _STATE["pending"] = None
    _once("fused", f"L42_RS_INJECT_ENGAGED rows={hc.shape[0]} dot={dot}")
    if dot:
        return rs.run_dot(partial, hc, inject_logits, norm_weight, eps, sh, hid, sgw)
    return rs.run(partial, hc, inject_logits, norm_weight, eps, sh, gate)
