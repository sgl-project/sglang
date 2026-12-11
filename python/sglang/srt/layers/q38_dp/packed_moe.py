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
_VAR = (True, True, False, False)  # fin variant: sh + hid/sgw (gate dot in kernel)
_S = {"pack": None, "armed": None, "stash": None, "shared": None, "full": {}, "logged": set()}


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
        logger.warning(f"L47_PACK_BUILT ownk={OWNK} vpr={_S['pack'].vpr} max_rows={MAX_ROWS}")
    if id(mlp) not in _S["full"] and cap:
        return None
    _full_shared(mlp, group)
    return _S["pack"]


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
            if SHARED_FIRST:
                cur, alt = torch.cuda.current_stream(), mlp.alt_stream
                alt.wait_stream(cur)
                with torch.cuda.stream(alt):
                    gu, dn = _S["full"][id(mlp)]
                    _S["sh_pre"] = F.linear(mlp.shared_expert.act_fn(F.linear(input, gu)), dn)
                _once(("sf", rows), f"L41_SHARED_FIRST_PACK_ENGAGED rows={rows}")
            logits = mlp.gate(input)[0].contiguous()
            xq, xsf, lg = pack(input, logits, mlp.experts.w13_input_scale_quant.reshape(1))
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
