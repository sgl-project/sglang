"""L47 on top of L42 D2 (pkgf): TRT's MOE_PACK_GATHER (+ MOE_OWNK) for SGLang's attention-DP MoE.

The trunk MoE layer arms `arm(mlp)` before its FFN prepare; the prepare's DP all-gather of the own bf16 rows
[R, 2560] is then replaced by: router on the own R rows -> one packed Lamport launch (NVFP4 codes + scales +
logits, or with OWNK the owner's top-10 as FlashInfer packed ids). The gathered bf16 buffer is left unwritten:
the MoE reads only the stash (`moe`). The shared expert runs on the own rows with replicated weights (all-gathered
once from the TP shards) and is combined after the RS inside the `fin` launch (`sh` + in-kernel gate dot).
Env (read at import): SGLANG_Q38_DP_PACKED_GATHER=1, SGLANG_Q38_DP_OWNER_TOPK=1, SGLANG_Q38_DP_PACKED_GATHER_MAX_ROWS (own rows, 144).
"""
import logging
import os

import torch
import torch.nn.functional as F

from sglang.srt.layers.q38_dp import lamport_rs_inject as _rsi
from sglang.srt.layers.q38_dp import lamport as _l42

from . import pack_gather as _pg

logger = logging.getLogger(__name__)
OWNK = os.environ.get("SGLANG_Q38_DP_OWNER_TOPK", "0") == "1"
MAX_ROWS = int(os.environ.get("SGLANG_Q38_DP_PACKED_GATHER_MAX_ROWS", "144"))
SHARED_FIRST = os.environ.get("SGLANG_Q38_SHARED_EXPERT_FIRST", "0") == "1"  # L41: fork the shared expert before router+pack (TRT order)
# SF' (MOED2, COMM1 comm §6): with SHARED_FIRST, fork after the router GEMM instead, so only pack and route_front
# overlap the shared expert. Same kernels and math (bitwise).
SHARED_AFTER_ROUTER = SHARED_FIRST and os.environ.get("SGLANG_Q38_SHARED_EXPERT_AFTER_ROUTER", "0") == "1"
# SF' row gate: fork after the router only above this many local rows; at or below it keep the SHARED_FIRST order
# (bench F4a - F4: +0.55 us/layer at 64 rows = 16 req x (1 + 3 draft), -1.0 at 96). 0 = no gate.
SAR_MIN_ROWS = int(os.environ.get("SGLANG_Q38_SHARED_AFTER_ROUTER_MIN_ROWS", "0"))
# DPSYNC2 RF: capture the routed child of the shared-expert fork before the shared expert (same edges, event-ordered).
# The driver gives a fork's stream to its first-created child, so the PDL-chained routed path keeps it whatever
# branches sit upstream (F3a's removed PLE gather flipped it to the shared expert: moemap 0/48). Read per call.
ROUTED_FIRST = os.environ.get("SGLANG_Q38_SHARED_ROUTED_FIRST", "0") == "1"
_VAR = (True, True, False, False)  # fin variant: sh + hid/sgw (gate dot in kernel)
_S = {"pack": None, "pack_px": None, "pack_rk": None, "pack_fx": None, "pack_pxfx": None, "armed": None, "stash": None, "shared": None, "full": {},
      "logged": set()}


def _once(tag, msg):
    if tag not in _S["logged"]:
        _S["logged"].add(tag)
        logger.warning(msg)


def arm(mlp):
    if hasattr(mlp.experts, "w13_input_scale_quant"):  # NVFP4 trunk experts only (not the bf16 draft MoE)
        _S["armed"] = mlp


def take():
    st, _S["stash"], _S["armed"] = _S["stash"], None, None
    return st


def _full_shared(mlp, group):
    """Replicated (gate_up [2I, H], down [H, I]) from this layer's TP shards (collective, outside capture)."""
    w = _S["full"].get(id(mlp))
    if w is None:
        se, n = mlp.shared_expert, group.world_size
        gu, dn = se.gate_up_proj.weight.contiguous(), se.down_proj.weight.contiguous()
        gus = [torch.empty_like(gu) for _ in range(n)]
        dns = [torch.empty_like(dn) for _ in range(n)]
        torch.distributed.all_gather(gus, gu, group=group.device_group)
        torch.distributed.all_gather(dns, dn, group=group.device_group)
        i = gu.shape[0] // 2
        w = (torch.cat([g[:i] for g in gus] + [g[i:] for g in gus]), torch.cat(dns, dim=1))
        _S["full"][id(mlp)] = w
    return w


def _ready(group, mlp, rows):
    """Packed gather + fin variant + replicated shared weights, built at the first eligible call outside capture
    (every rank makes the same calls, so the collectives line up)."""
    trip = _l42._trip(group)
    if trip is None or _l42._STATE["rs"] is None or not 1 <= rows <= min(MAX_ROWS, trip.max_rows):
        return None
    cap = torch.cuda.is_current_stream_capturing()
    if _S["pack"] is None:
        if cap:
            return None
        rs = _l42._STATE["rs"]
        for spp in sorted({spp for spp, _ in rs.layouts if rs.hc_count % spp == 0} | {rs.hc_count}):
            rs._fn(spp, True, _VAR)
        _S["pack"] = _pg.PackGather(trip, trip.hidden, mlp.num_experts, ownk=OWNK)
        if _pg.PX and _S["pack"].pdl:
            _S["pack_px"] = _pg.PackGather(trip, trip.hidden, mlp.num_experts, ownk=OWNK, pdl=True, px=True)
        if _pg.FX_BOOT and OWNK:
            # FX (MOED5): the same packs writing the armed packed-ids buffer the FX front polls (pack_gather.FX per call)
            _S["pack_fx"] = _pg.PackGather(trip, trip.hidden, mlp.num_experts, ownk=True, pdl=_S["pack"].pdl,
                                           fx=_pg.FX_SPIN_NS)
            if _S["pack_px"] is not None:
                _S["pack_pxfx"] = _pg.PackGather(trip, trip.hidden, mlp.num_experts, ownk=True, pdl=True, px=True,
                                                 fx=_pg.FX_SPIN_NS)
        from sglang.srt.layers.moe.moe_runner import q38_d3_dep

        ex = mlp.experts
        if q38_d3_dep.ROUTE and OWNK and ex.num_local_experts in (64, 128):
            # P': a second pack that ranks this rank's picks for D3's route mode
            _S["pack_rk"] = _pg.PackGather(trip, trip.hidden, mlp.num_experts, ownk=True,
                                           ranks=(ex.num_local_experts, ex.moe_ep_rank * ex.num_local_experts))
        logger.warning(f"L47_PACK_BUILT ownk={OWNK} vpr={_S['pack'].vpr} max_rows={MAX_ROWS} "
                       f"pdl={_S['pack'].pdl} px={_S['pack_px'] is not None} ranks={_S['pack_rk'] is not None} "
                       f"fx={_S['pack_fx'] is not None}")
    if id(mlp) not in _S["full"] and cap:
        return None
    _full_shared(mlp, group)
    return _S["pack"]


def _sar(rows):
    return SHARED_AFTER_ROUTER and rows > SAR_MIN_ROWS


def _mark():
    ev = torch.cuda.Event()
    ev.record()
    return ev


def _fork_shared(mlp, input, rows, ev=None):
    cur, alt = torch.cuda.current_stream(), mlp.alt_stream
    if ev is None:
        alt.wait_stream(cur)
    else:
        alt.wait_event(ev)
    with torch.cuda.stream(alt):
        gu, dn = _S["full"][id(mlp)]
        _S["sh_pre"] = F.linear(mlp.shared_expert.act_fn(F.linear(input, gu)), dn)
    _once(("sf", rows, ROUTED_FIRST), f"L41_SHARED_FIRST_PACK_ENGAGED rows={rows} after_router={_sar(rows)} "
                                      f"routed_first={ROUTED_FIRST}")


def install():
    from sglang.srt.distributed.parallel_state import GroupCoordinator

    if getattr(GroupCoordinator, "_l47_pack", False):
        return
    _l42.install()
    inner = GroupCoordinator._all_gather_into_tensor

    def _all_gather_into_tensor(self, output, input):
        mlp, _S["armed"] = _S["armed"], None
        rows = input.shape[0] if input.dim() == 2 else 0
        if (mlp is not None and _l42._eligible(self, rows, input) and output.is_contiguous()
                and (pack := _ready(self, mlp, rows)) is not None and pack.takes(rows, input)):
            _l42.flush()
            _l42.materialize()
            sar, ev = _sar(rows), None
            if SHARED_FIRST and not sar:
                ev = _mark() if ROUTED_FIRST else _fork_shared(mlp, input, rows)
            px = _S["pack_px"]
            if px is not None:
                from sglang.kernels.ops.gemm import mid_rows as _mr

                _mr.LATE_OUT = None
            logits = mlp.gate(input)[0].contiguous()
            if ev is not None:  # SF, routed first: the router is captured, now the shared expert (fork point ev)
                ev = _fork_shared(mlp, input, rows, ev)
            elif sar:
                ev = _mark() if ROUTED_FIRST else _fork_shared(mlp, input, rows)
            if px is not None:
                # PX only behind a late-release router that read `input` itself (no temporary the pack could
                # be allocated over while the router still reads it).
                ok = input.is_contiguous() and _mr.LATE_OUT == (logits.data_ptr(), tuple(logits.shape))
                _once(("px", rows, ok), f"PX_PACK_ENGAGED rows={rows} px={ok}")
                pack = px if ok else pack
            rk = _S["pack_rk"]
            if rk is not None and pack is _S["pack"]:
                from sglang.kernels.ops.moe import q38_tcg_moe as _tk
                from sglang.srt.layers.moe.moe_runner import q38_d3_dep as _dd

                g = rows * self.world_size
                if _dd.ROUTE and _tk.route_tiles(g, rk.nl) <= _tk.P2S_TILES:
                    pack = rk
                _once(("rk", rows, _dd.ROUTE), f"PFRONT_PACK_RANKS rows={rows} gathered={g} ranks={pack is rk}")
            if _pg.FX and _S["pack_fx"] is not None and pack is not rk:
                # FX: the routed MoE call takes the FX front on these ids or re-arms them
                pack = _S["pack_pxfx"] if pack is _S["pack_px"] else _S["pack_fx"]
                _once(("fx", rows), f"FX_PACK_ENGAGED rows={rows} px={pack is _S['pack_pxfx']}")
            xq, xsf, lg = pack(input, logits, mlp.experts.w13_input_scale_quant.reshape(1))
            if ev is not None:  # SF', routed first: the pack is captured, now the shared expert (after the router)
                _fork_shared(mlp, input, rows, ev)
            _S["stash"] = (input, xq, xsf, lg)
            _once(("eng", rows), f"L47_PACK_ENGAGED rows={rows} ownk={OWNK}")
            return
        return inner(self, output, input)

    GroupCoordinator._all_gather_into_tensor = _all_gather_into_tensor
    GroupCoordinator._l47_pack = True
    _l42.fused_combine = _fused_combine(_l42.fused_combine)
    logger.warning(f"L47_PACK_INSTALLED ownk={OWNK}")


def moe(mlp, hs, st):
    """The MoE over the packed gather: `hs` is the (unwritten) gathered [W R, H] buffer, used for its shape.
    Returns the deferred-finalize handle D2's `stage_fin` takes; the shared expert waits in `_S['shared']`."""
    from sglang.kernels.ops.moe.q38_router_front import Nvfp4RouterInput
    from sglang.srt.layers.layer_boundary.fusions.moe_finalize import MoeDeferredFinalize
    from sglang.srt.layers.moe.topk import PackedTopKOutput

    x, xq, xsf, lg = st
    cur, alt = torch.cuda.current_stream(), mlp.alt_stream
    alt.wait_stream(cur)
    sh, _S["sh_pre"] = _S.get("sh_pre"), None
    if sh is None:
        with torch.cuda.stream(alt):
            gu, dn = _S["full"][id(mlp)]
            sh = F.linear(mlp.shared_expert.act_fn(F.linear(x, gu)), dn)
    topk = PackedTopKOutput(lg, None) if OWNK else mlp.topk(hs, lg)
    out = mlp.experts.forward_deferred_finalize(hs, topk, pre_quant_input=Nvfp4RouterInput(xq, xsf))
    cur.wait_stream(alt)
    _S["shared"] = (x, mlp.shared_expert_gate.weight.view(-1), sh)
    return MoeDeferredFinalize.from_flashinfer(out, gated_shared_output=None, m=hs.shape[0], reduce=lambda t: t)


def _fused_combine(orig):
    def fused_combine(block, hc, inject_logits, norm_weight, eps, shared):
        s, _S["shared"] = _S["shared"], None
        if s is None:
            return orig(block, hc, inject_logits, norm_weight, eps, shared)
        x, sgw, sh = s
        p = _l42._STATE["pending"]
        if _l42.pending_for(block) and p[2] is not None:
            d, rs, rows = p[2], _l42._STATE["rs"], hc.shape[0]
            g2, w, e2p = d.routed_output, d.expert_weights, d.permuted_indices
            why = (rs.refuses_fin(hc, inject_logits, norm_weight) or rs.fin_operands_refuse(rows, g2, w, e2p)
                   or (None if _rsi.fin_resident(rows, 4, rs.layouts, _l42._STATE["sms"]) else "not one resident wave"))
            if why is None:
                _l42._STATE["pending"] = None
                _once(("fin", rows), f"L47_FIN_ENGAGED rows={rows} w={w.dtype}")
                return rs.run_fin(g2, w, e2p, hc, inject_logits, norm_weight, eps, sh=sh, hid=x, sgw=sgw)
            _once(("finref", why), f"L47_FIN_REFUSED {why}")
        _once(("late", hc.shape[0], torch.cuda.is_current_stream_capturing()), f"L47_SHARED_UNFUSED rows={hc.shape[0]} block={tuple(block.shape)} pend={_l42.pending_for(block)} "
              f"fin={p is not None and p[2] is not None} cap={torch.cuda.is_current_stream_capturing()}")
        _l42.flush()
        from sglang.kernels.ops.gemm.hc_mix_splitk import hc_inject_norm

        return hc_inject_norm(hc, block, inject_logits, norm_weight, eps, 4, shared=(x, sgw, sh))

    return fused_combine
