"""L49 (SGLANG_Q38_HC_OUT_PROJ_FOLD=1): TRT's DP_OUT_PROJ_INJECT at the MoE-side HC site of decode rows (17..96 by default,
SGLANG_Q38_HC_OUT_PROJ_FOLD_ROWS=lo:hi). The GDN out_proj runs as mid_mm_inject, which writes hc' = bf16(hc + 2 sigmoid(gate) b),
y = bf16(hc' (1 + w)) and fp32 sums of squares instead of b; the FFN read is tc_first_ss + up_gate_mean(rstd). Three
launches replace out_proj + hc_inject_norm + tc_first + up_gate_mean. Kernels: l49_trt (TRT 96033e95, logit-gate form)."""
import os

import torch

from sglang.kernels.ops.gemm.mid_rows.mid_rows_mm import mid_mm_inject
from sglang.kernels.ops.gemm.mid_rows import hc_decode_tc_first as _tf
from sglang.kernels.ops.gemm.mid_rows import hc_up_gate_mean as _ug
from sglang.kernels.ops.gemm.hc_mix_splitk import hc_wide_weights
from sglang.kernels.ops.gemm.mid_rows import mid_plan
from sglang.srt.layers.q38_dp import hc_tm64 as _tm64

LO, HI = (int(v) for v in os.environ.get("SGLANG_Q38_HC_OUT_PROJ_FOLD_ROWS", "17:96").split(":"))
weight = None  # the armed out_proj weight: unquant's bf16 dispatch hands that GEMM to gemm()
_arm = None  # (mid plan, hc, gate logits, norm weight)
_out = None  # (unwritten projection output, hc', y, ss)
_pend = None  # (y, ss) for the FFN read
_n = [0]
# L42 (SGLANG_Q38_HC_UP_GATE_RELEASE=1): the FFN read releases its dependents early, as the unfolded read does under L65.
_UGREL = os.environ.get("SGLANG_Q38_HC_UP_GATE_RELEASE", "0") == "1" and os.environ.get("SGLANG_Q38_HC_PDL_CHAIN", "0") == "1"
_ugrel_seen = set()
# HC3 L49R (SGLANG_Q38_HC_FOLD_L49R=1): the FFN read on the plain form's push plans (`hc_first_ss_push`: HCK3 / HCF
# 64-row M tiles) and the S8 up/mean policy on rstd (W64 `wide` to 64 rows, `wide` tm128 above), releasing its
# dependents as the unfolded read does (L65). Pair with SGLANG_Q38_HC_FOLD_EPI_PRE=1 (mid_mm_inject's preload).
_L49R = os.environ.get("SGLANG_Q38_HC_FOLD_L49R", "0") == "1"
_L65 = os.environ.get("SGLANG_Q38_HC_PDL_CHAIN", "0") == "1"


def arm(w_out, hc, gate, norm_w):
    global weight, _arm
    mp = mid_plan(hc.shape[0], w_out.shape[0], w_out.shape[1])
    if mp is not None:
        weight, _arm = w_out, (mp, hc, gate, norm_w)


def gemm(x, w):
    global weight, _out
    weight = None
    (mpad, plan), hc, gate, norm_w = _arm
    hc2, y, ss = mid_mm_inject(x.contiguous(), w, plan, hc, gate, norm_w, mpad=mpad, inject_logit=True)
    _out = (torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device), hc2, y, ss)
    return _out[0]


def combine(block):
    """(hc', y) when `block` is the folded projection's output; None (disarmed) when the GEMM did not fold."""
    global weight, _arm, _out, _pend
    out, weight, _arm, _out = _out, None, None, None
    if out is None:
        return None
    if block is not out[0]:
        raise RuntimeError("L49 HC fold: the out_proj output changed before its write-back")
    _pend = out[2:]
    return out[1:3]


def mix(normed, mlp_hc):
    """(mixed, gate logits) of the FFN read when `normed` is the fold's y; else None."""
    global _pend
    if _pend is None or normed is not _pend[0]:
        return None
    (y, ss), _pend = _pend, None
    rows, c = y.shape[0], mlp_hc.hc_count
    w_down = mlp_hc.input_mix_weight_down.weight
    w_cat, _ = hc_wide_weights(w_down.data, mlp_hc.block_inject_weight.weight)
    if _L49R:
        low, gate, rstd = _tf.hc_first_ss_push(y, ss, w_cat, w_down.shape[0], c, mlp_hc.hc_norm.variance_epsilon,
                                               inject_logit=True)
        rel = _L65 and 1 <= rows <= 512
        # The unfolded read's up/mean policy (hc_tm64.up_gate_mean / midw_up_gate_mean): `wide` tm128 above 64 rows,
        # at 64 or fewer `wide` only with HC2's UP_W64.
        wide = rows > 64 or _tm64.UP_W64
        mixed = _ug.hc_up_gate_mean(low, mlp_hc.input_mix_weight_up.weight, y, c, 32, wide=wide, release_early=rel,
                                    tm=64 if rows <= 64 else 128, rstd=rstd)
    else:
        plan = _tf.ss_plan(rows, 64 if rows <= 64 else 128, False, False)
        low, gate, rstd = _tf.hc_first_ss(y, ss, w_cat, w_down.shape[0], c, mlp_hc.hc_norm.variance_epsilon, plan, inject_logit=True)
        rel = _UGREL and 1 <= rows <= 512
        mixed = _ug.hc_up_gate_mean(low, mlp_hc.input_mix_weight_up.weight, y, c, _ug._BLOCK_H, tm=64, rstd=rstd, release_early=rel)
    if rel and rows not in _ugrel_seen:
        _ugrel_seen.add(rows)
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        print(f"L42_UGREL_ENGAGED rank={rank} rows={rows}", flush=True)
    _n[0] += 1
    if _n[0] in (1, 2000):
        print(f"L49_HCFOLD_ENGAGED rows={rows} n={_n[0]} l49r={int(_L49R)}", flush=True)
    return mixed, gate
