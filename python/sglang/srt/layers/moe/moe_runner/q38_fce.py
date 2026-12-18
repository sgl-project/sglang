"""Rubin TEP4 verify MoE: the routed FC1 + FC2 and this rank's shared expert (gate_up, SiLU-mul, down) in one FC
engine launch behind the served MoeDecodeFront.

qwen4_decode_moe arms the call (shared weights, FC2 input scale) and keeps only the shared gate on the side stream;
decode_front.run launches the engine (q38fce_front.FceFront) right after the front instead of the trtllm-gen FC1 / FC2
body and leaves the engine's shared partial here for the finalize all-reduce. Rows 4-6 (k3-k5 verify), tile 8,
NVFP4 experts; anything else (eager calls before the first compile, other rows or tiles) keeps the served path."""
from __future__ import annotations

import logging
import os

import torch

from sglang.srt.layers.dp_attention import is_sm107_tep
from sglang.srt.layers.moe.moe_runner import q38_fin_f

logger = logging.getLogger(__name__)

ROWS = (4, 5, 6)
# The front's PDL trigger while the engine is armed (MoeDecodeFrontKernel early: 2 = every CTA at its start): the
# engine's prologue (weights into registers, TMEM, barriers) then runs under the front. Its pre-wait part reads only
# weights and tensor maps.
FRONT_EARLY = 2
# q38fce_front opts: E4's (tmpf, w2mid, xu) + pq (one shared gate_up pair per CTA, K over its 4 epilogue warps).
ENGINE_OPTS = ("tmpf", "w2mid", "xu", "pq")
# LL: the front also publishes low-latency hand-off words and the engine polls them instead of its entry PDL wait
# (q38fce_front opt ll). Front and engine flags always pair: prepare() decides before the front launch.
_LL = True
# TK (needs LL, rows <= 4): every engine CTA reads the router logits from the front's staging buffer and runs the
# front's top-10 itself (q38fce_front opt tk), so FC1 no longer waits for the router CTA's tables and a second hop.
_TK = True
TK_ROWS = (4,)
# MOEC11 TKE v2 (bitwise): tq = quant acquire in warp 0, tr = the engine polls one of 8 staging replicas (the front
# writes them: decode_front passes tkr = TK_REPS)
TK_OPTS = ("tk", "tq", "tr")   # g1 (grid SMs - 1) killed in rig r4b: +0.063 us/layer vs tq.tr
TK_REPS = 8
# Vectorized pub: with pub, the engine stores FC2 rows 8 B per lane per ring and the shared-down rows from an smem
# stage (q38fce_front opts vp, vs); the ring bits are the same.
_VP = True
# FC1 -> FC2 line poll (q38fce_tep opt pg): warps 5-6 start polling after this CTA's own first FC1 accumulator (poll
# timing only, bitwise).
_PG = True
# RB (q38_rb, read per call): rows-4 tk + pub calls run this rank's count-cut of the routed union on the 512-expert
# copies placed at boot (SGLANG_Q38_MOE_RB=1). Every rank takes the same decision per call.
_RB = os.environ.get("SGLANG_Q38_MOE_RB", "0") == "1"
_arm = None  # (wgu, wd, norm) for the next decode_front.run
_out = None  # the engine's shared partial for the call that armed it
_R: dict = {}
_seen: set = set()
_S2: dict = {}  # id(experts) -> one FC1 scale for both halves (g1_scale_c == norm * g1_alphas), as the engine assumes


def wants(hidden: torch.Tensor, mlp) -> bool:
    if hidden.shape[0] not in ROWS or torch.compiler.is_compiling() or not is_sm107_tep():
        return False
    se = getattr(mlp, "shared_expert", None)
    ex = getattr(mlp, "experts", None)
    if se is None or ex is None or getattr(mlp, "_mrg_gu", None) is not None:
        return False
    gu, dn = se.gate_up_proj.weight, se.down_proj.weight
    w2q = getattr(ex, "w2_input_scale_quant", None)
    if not (gu.dtype == torch.bfloat16 and tuple(gu.shape) == (320, 2560) and gu.is_contiguous()
            and dn.dtype == torch.bfloat16 and tuple(dn.shape) == (2560, 160) and dn.is_contiguous()
            and w2q is not None and w2q.numel() == 1 and w2q.dtype == torch.float32
            and getattr(ex, "w13_weight", None) is not None and ex.w13_weight.dtype == torch.uint8):
        return False
    k = id(ex)
    if k not in _S2:
        if torch.cuda.is_current_stream_capturing():
            return False
        a1, sc = getattr(ex, "g1_alphas", None), getattr(ex, "g1_scale_c", None)
        _S2[k] = (a1 is not None and sc is not None and a1.dtype == torch.float32
                  and torch.equal(sc, (w2q * a1).to(torch.float32)))
        if not _S2[k]:
            logger.warning("FC engine off for experts %s: FC1 gate / up scales differ (served path kept)",
                           getattr(ex, "layer_id", "?"))
    return _S2[k]


def arm(mlp) -> None:
    global _arm, _out
    se = mlp.shared_expert
    _arm = (se.gate_up_proj.weight.data, se.down_proj.weight.data, mlp.experts.w2_input_scale_quant.data)
    _out = None


def disarm():
    """The engine's shared partial for the armed call (None: the call kept the served path)."""
    global _arm, _out
    out, _arm, _out = _out, None, None
    return out


def _opts(ll, pub=False, tk=False, vp=False, rb=False):
    return (ENGINE_OPTS + (("ll",) if ll else ()) + (("pub",) if pub else ()) + (TK_OPTS if tk else ())
            + (("vp", "vs") if pub and vp else ()) + (("pg",) if _PG else ()) + (("rb",) if rb else ()))


def _key(idx, rows, maxt, ll, pub, tk=False, rb=False):
    return ((idx, rows, maxt, ll, pub) + (("tk",) if tk else ()) + (("vp",) if pub and _VP else ())
            + (("pg",) if _PG else ()) + (("rb",) if rb else ()))


def _runner(dev, rows, maxt, ll, pub=False, tk=False, rb=False):
    key = _key(dev.index, rows, maxt, ll, pub, tk, rb)
    if key not in _R:
        from sglang.kernels.ops.moe.q38fce_front import FceFrontRunner

        _R[key] = FceFrontRunner(dev, rows, maxt, opts=_opts(ll, pub, tk, "vp" in key, rb))
        logger.info("FC engine runner: rows=%d ll=%d pub=%d tk=%d rb=%d opts=%s", rows, ll, pub, tk, rb,
                    ",".join(sorted(_R[key].k.opts)))
    return _R[key]


def prepare(*, rows, tile, maxt, quant_info, moe_kwargs, hidden_states):
    """Called by decode_front.run before the front launch (consumes the arm): (runner, arm, ll, pub, tk) when the
    engine runs for this call, else None (served FC1 / FC2). pub (MOEC8, q38_fin_f): the engine publishes into the
    finalize rings and the folded finalize runs reduce-only. tk (MOEC10): the engine routes from the staging rows."""
    global _arm
    a, _arm = _arm, None
    if a is None or rows not in ROWS or tile != 8 or quant_info.local_num_experts != 128:
        return None
    x = hidden_states
    if x.dtype != torch.bfloat16 or x.stride(1) != 1 or x.stride(0) % 8 or x.shape[1] != 2560:
        return None
    xq, xsf = moe_kwargs["hidden_states"], moe_kwargs["hidden_states_scale"]
    if xq.numel() != rows * 1280 or xsf.numel() != rows * 160 or not xq.is_contiguous() or not xsf.is_contiguous():
        return None
    ll = _LL
    capturing = torch.cuda.is_current_stream_capturing()
    # MOEC13: the gate runner is the non-pub runner of the family this call launches (under tk the warmup never builds
    # the plain one, so gating on it sent every tk capture to the served FC1 / FC2)
    tkf = _TK and ll and rows in TK_ROWS
    r = _R.get(_key(x.device.index, rows, maxt, ll, False, tkf))
    if (r is None or not r.ready(quant_info.w13_weight)) and capturing:
        _miss(rows, ll, tkf)
        return None  # buffers, compile and tensor maps outside any capture (the capture's warmup runs eagerly first)
    pub = ll and q38_fin_f.prepare(rows, quant_info)
    if ll and not capturing:  # the publishing engine compiles in the warmup too
        _runner(x.device, rows, maxt, ll, True).precompile(quant_info.w13_weight, quant_info.w2_weight, x.stride(0))
    if pub:
        rp = _R.get(_key(x.device.index, rows, maxt, ll, True))
        pub = rp is not None and rp.ready(quant_info.w13_weight)
    tk = ll and rows in TK_ROWS
    if tk and _TK and not capturing:  # both tk engines (pub or not) compile in the warmup
        for p_ in {False, bool(pub or ll)}:
            _runner(x.device, rows, maxt, ll, p_, True).precompile(quant_info.w13_weight, quant_info.w2_weight,
                                                                   x.stride(0))
    if tk:
        rt = _R.get(_key(x.device.index, rows, maxt, ll, pub, True))
        tk = _TK and rt is not None and rt.ready(quant_info.w13_weight)
    rs = _R.get(_key(x.device.index, rows, maxt, ll, pub, tk))
    if (rs is None or not rs.ready(quant_info.w13_weight)) and capturing:
        _miss(rows, ll, tk)
        return None  # the selected runner too: never built or compiled inside a capture
    rep = None
    if _RB and ll and _TK and rows in TK_ROWS:  # eager calls never publish (no armed hcpf): compile rb there anyway
        from sglang.srt.layers.moe.moe_runner import q38_rb

        rep = q38_rb.get(quant_info.w13_weight)
        if rep is None and not capturing and "rb-none" not in _seen:
            _seen.add("rb-none")
            logger.warning("Q38_MOE_RB on but no 512-expert copy for this layer's w13; EP engine")
        if rep is not None and not capturing:
            _runner(x.device, rows, maxt, ll, True, True, True).precompile(rep[0], rep[2], x.stride(0))
        rr = _R.get(_key(x.device.index, rows, maxt, ll, True, True, True)) if rep is not None else None
        if not (pub and tk) or rr is None or not rr.ready(rep[0]):
            rep = None  # EP engine for this call
    return _runner(x.device, rows, maxt, ll, pub, tk, rep is not None), a, ll, pub, tk, rep


def _miss(rows, ll, tk):
    if ("miss", rows, ll, tk) not in _seen:
        _seen.add(("miss", rows, ll, tk))
        logger.warning("FC engine capture miss rows=%d ll=%d tk=%d: runner not ready, this capture keeps the served FC1 / FC2",
                       rows, ll, tk)


def front_early(plan):
    """decode_front's trigger mode for this call (None: the served default)."""
    return FRONT_EARLY if plan is not None else None


def front_tk(plan) -> bool:
    """The front's tk flag (MOEC10): leave the staging rows to the engine, LL header only."""
    return bool(plan is not None and plan[4])


def front_ctrl(plan) -> int:
    """The front's ctrl_ptr: the engine's ctrl words under 2a-LL (its next launch tag), else 0."""
    return plan[0].ctrl.data_ptr() if plan is not None and plan[2] else 0


def run(plan, *, rows, tile, maxt, p2t, cte, ctl, nct, quant_info, moe_kwargs, hidden_states, tids=None, stage=None,
        local_start=0):
    """Called by decode_front.run right after the front launch: the engine's g2 (FC2 rows at the front's e2p; under
    pub nothing is written there: the finalize takes q38_fin_f's rings)."""
    global _out
    r, (wgu, wd, norm), ll, pub, tk, rep = plan
    xq, xsf = moe_kwargs["hidden_states"], moe_kwargs["hidden_states_scale"]
    kw = {"pub": q38_fin_f.table(quant_info.w13_weight, tids)} if pub else {}
    if tk:  # rb: the engine's local_start slot carries this rank's index (its union cut)
        kw.update(stage=stage, local_start=local_start // 128 if rep is not None else local_start)
    w = rep if rep is not None else (quant_info.w13_weight, quant_info.w13_weight_scale, quant_info.w2_weight,
                                     quant_info.w2_weight_scale, quant_info.g1_alphas, quant_info.g2_alphas)
    g2, sh = r(*w, norm, hidden_states, wgu, wd, p2t, cte, ctl, nct, xq, xsf, **kw)
    _out = sh
    if rep is not None and ("rb", rows) not in _seen and torch.cuda.is_current_stream_capturing():
        _seen.add(("rb", rows))
        logger.info("Q38_MOE_RB_ENGAGED rank=%d rows=%d opts=%s", local_start // 128, rows, ",".join(sorted(r.k.opts)))
    return g2
