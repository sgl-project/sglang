# L42 12-09: TensorRT-LLM's 64-row M tile for the HC mixer halves at attention-DP decode rows (5..64), as TRT's
# DEP8 plans run them. Kernels are the vendored TRT-LLM ones (l49_trt); this module only adds a TC-first launcher
# that passes inject_logit (TRT's public one does not). GB300 micro (lanes/L42/hc/mb_hctm64.py): -0.7 us (TC first)
# and -0.87 us (up gate mean) a launch at 8..64 rows, outputs bitwise the 128-row kernels'.
import os

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack

from sglang.srt.layers.q38_dp.cute_ptr import make_ptr
from sglang.kernels.ops.gemm.mid_rows import hc_decode_tc_first as _tc
from sglang.kernels.ops.gemm.mid_rows import hc_up_gate_mean as _ug
from sglang.kernels.ops.gemm.mid_rows import hc_up_gate_swap as _swap

ENABLED = os.environ.get("SGLANG_Q38_HC_TM64", "0") == "1"
# Below 5 rows the 128-row plan splits K 10 ways and the 64-row one 16: not bitwise, keep the 128-row kernel.
LO, HI = 5, _tc.TILE64_MAX_ROWS
_COMPILED: dict = {}
_logged: set = set()
_logged_swap: set = set()


def takes(rows: int) -> bool:
    return ENABLED and LO <= rows <= HI


# HCDEP (SGLANG_Q38_HC_TM64X2=1): two 64-row M tiles on the 8-way K split at 65..128 rows (`_tc._TILE64X2`).
# Another K split than the 128-row tile's 16-way: Q2 (accumulation order), not bitwise.
ENABLED_X2 = os.environ.get("SGLANG_Q38_HC_TM64X2", "0") == "1"
LO_X2, HI_X2 = _tc.TILE64X2_ROWS


def takes_x2(rows: int) -> bool:
    return ENABLED_X2 and LO_X2 <= rows <= HI_X2


# HCK (SGLANG_Q38_HC_TC_PUSH=1): TC first's K-slice reduce as a push (bulk copies into each K rank's
# receive buffer + one mbarrier) instead of cluster barrier + remote loads. Same sums in the same order:
# bitwise the default. Acts wherever this module's TC first runs (TM64 5..64 rows, TM64X2 65..128).
PUSH = os.environ.get("SGLANG_Q38_HC_TC_PUSH", "0") == "1"
# HCK (SGLANG_Q38_HC_UP_BH16_MIN_ROWS=N, default 0 = off): the up/mean on 16-column hidden slices (160 CTAs a
# 64-row tile instead of 80) at >= N rows. Each output is formed by the same statements: bitwise.
UP_BH16_MIN_ROWS = int(os.environ.get("SGLANG_Q38_HC_UP_BH16_MIN_ROWS", "0"))
# HCK (SGLANG_Q38_HC_TC_X2_BN32_MIN_ROWS=N, default 0 = off): TM64X2's TC first on 32-column N tiles (176 CTAs in
# 8-CTA clusters instead of 112) at >= N rows. Same K split and order: bitwise.
X2_BN32_MIN_ROWS = int(os.environ.get("SGLANG_Q38_HC_TC_X2_BN32_MIN_ROWS", "0"))


# HCF (SGLANG_Q38_HC_MIDW=1, default off): at 129..256 rows (two 128-row M tiles on the 48x8 plan) TC first as
# mid_rows' push form of the same plan and the up/mean as mid_rows' 8-warp `wide` epilogue (block_h 32, tm 128).
# Same tiles, K split, sum order and epilogue statements: bitwise the default (hcf/README.md, 192 / 208 rows).
MIDW = os.environ.get("SGLANG_Q38_HC_MIDW", "0") == "1"
MIDW_LO = max(129, int(os.environ.get("SGLANG_Q38_HC_MIDW_MIN_ROWS", "129")))
MIDW_HI = _tc.MAX_ROWS
_MIDW_TILE = (48, 8)
# HCF (SGLANG_Q38_HC_MIDW_T64=1, with MIDW): TC first on 64-row M tiles, same 8-way K split and order (bitwise):
# 48x8 at 129..192 rows (3 tiles, 168 CTAs), 80x8 at 193..256 (4 tiles, 160 CTAs; 48x8 would need 224 = two waves).
MIDW_T64 = os.environ.get("SGLANG_Q38_HC_MIDW_T64", "0") == "1"


# HCK3 (SGLANG_Q38_HC_K3=1, default off; acts where TM64 / TM64X2 run, 5..128 rows): TC first as the push form of
# the same plan (5..64: 48x16 tm64; 65..128: 48x8 tm64 with 128-wide k-tiles, 8 MMAs a stage) and, at 65..128 rows, the
# up/mean as the 128-row `wide` kernel (80 CTAs a tile instead of 160). Same K split, MMA K order, sum order and
# epilogue statements: bitwise the default (hck/README.md §HCK3: -0.6..-0.8 us/site at 48..128 rows).
K3 = os.environ.get("SGLANG_Q38_HC_K3", "0") == "1"
# HC2 (SGLANG_Q38_HC_UP_W64=1, default off): the up/mean at 5..64 rows on the eight-warp `wide` epilogue (warps w and
# w + 4 split each stream's 32 columns; 4 warps carried the MUFU-bound epilogue). Same statements per element: bitwise.
UP_W64 = os.environ.get("SGLANG_Q38_HC_UP_W64", "0") == "1"
K3_X2_KMUL = int(os.environ.get("SGLANG_Q38_HC_K3_X2_KMUL", "8"))
# HC5 (SGLANG_Q38_HC_UP_SWAP=1, default off): the up/mean at 1..UP_SWAP_MAX_ROWS (<= 96) rows with the up GEMM's
# operands swapped (weights the M = 128 A operand in TMEM, rows N): mid_rows/hc_up_gate_swap.py, bitwise W64 / K3.
UP_SWAP = os.environ.get("SGLANG_Q38_HC_UP_SWAP", "0") == "1"
UP_SWAP_MAX_ROWS = min(96, int(os.environ.get("SGLANG_Q38_HC_UP_SWAP_MAX_ROWS", "96")))
# hc5-ab1: in-server the swap wins at 80 rows (-0.106 ms/step @20 req) but loses at 48-64 rows (+0.06..+0.12)
UP_SWAP_MIN_ROWS = int(os.environ.get("SGLANG_Q38_HC_UP_SWAP_MIN_ROWS", "0"))


# R1C (STEPJ R1 fix c; default off; acts where TM64X2 runs, 65..128 rows): SGLANG_Q38_HC_R1C_K1=1 runs TC first as
# mid_rows hc_r1c's 48x16 tm128 push (TM64's 16-way K split and 112 CTAs, K-rank slices sized to the real rows);
# SGLANG_Q38_HC_R1C_K2=1 runs the up/mean as the 128-row `wide` kernel with its epilogue spread over all eight warps.
# K1: bitwise the 128-row default plan, so Q2 against TM64X2's 8-way split; K2: bitwise the `wide` kernel.
# K1 value: `t128` (or 1) = the 16-way plan; `x2` = K3's TM64X2 plan (bitwise K3) with row-sized slices + interleaved reduce.
R1C_K1 = {"0": "", "1": "t128"}.get(os.environ.get("SGLANG_Q38_HC_R1C_K1", "0"), os.environ.get("SGLANG_Q38_HC_R1C_K1"))
# SGLANG_Q38_HC_R1C_K2=cap: the same `wide` kernel with its ring cut to its 5 K tiles (320 -> ~224 KB smem; bitwise).
R1C_K2 = {"0": ""}.get(os.environ.get("SGLANG_Q38_HC_R1C_K2", "0"), os.environ.get("SGLANG_Q38_HC_R1C_K2"))


def takes_midw(rows: int) -> bool:
    return MIDW and MIDW_LO <= rows <= MIDW_HI


def _launcher(hc, rank, n_cols, k, inject_logit, ptrs, tile=None, stamp=False, tm=64, push=None, kmul=4):
    bn, ks = tile or _tc._TILE64
    push = PUSH if push is None else push
    key = (bn, ks, hc, rank, n_cols, k, inject_logit, stamp, push, tm, kmul)
    fn = _COMPILED.get(key)
    if fn is None:
        kern = _tc.HcDecodeTcFirstKernel(bn, ks, hc, rank, n_cols, k, True, tm=tm, inject_logit=inject_logit,
                                         stamp=stamp, push=push, kmul=kmul)
        gmem = cute.AddressSpace.gmem
        cptrs = [
            make_ptr(cutlass.BFloat16, ptrs[0], gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, ptrs[1], gmem, assumed_align=16),
            from_dlpack(ptrs[2], assumed_align=16).mark_layout_dynamic(leading_dim=1),
            make_ptr(cutlass.BFloat16, ptrs[3], gmem, assumed_align=2),
            make_ptr(cutlass.Float32, ptrs[4] if len(ptrs) > 4 else ptrs[1], gmem, assumed_align=16),
            make_ptr(cutlass.Float32, ptrs[1], gmem, assumed_align=16),
        ]
        fn = cute.compile(kern, _tc.MAX_ROWS, *cptrs,
                          stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                          options="--opt-level 2 --enable-tvm-ffi")
        _COMPILED[key] = fn
    return fn


def tc_first(normed, w_cat, rank, hc_count, inject_logit=True, x2=False, stamp=None):
    """sglang.srt.layers.q38_dp.hc_tc_first's contract on the 64-row tile: normed [T, K] bf16 (5 <= T <= 64), w_cat [rank + hc, K]."""
    rows, k = normed.shape
    if x2 and R1C_K1 and stamp is None:
        from sglang.kernels.ops.gemm.mid_rows import hc_r1c as _r1c

        low, inject = _r1c.tc_first(normed, w_cat, rank, hc_count, inject_logit=inject_logit, plan=R1C_K1)
        if rows not in _logged:
            _logged.add(rows)
            __import__("logging").getLogger("sglang._l42ext.l42_hc.tm64").warning(
                f"R1C_HC_ENGAGED rows={rows} tc={R1C_K1} up={'r1c' if R1C_K2 else ('bh32w_t128' if K3 else 'x2')}")
        return low, inject
    low = torch.empty((rows, rank), dtype=normed.dtype, device=normed.device)
    inject = torch.empty((rows, hc_count), dtype=normed.dtype, device=normed.device)
    first = w_cat.t()
    ptrs = (normed.data_ptr(), first.data_ptr(), low, inject.data_ptr())
    tile = _tc._TILE64X2 if x2 else None
    if x2 and X2_BN32_MIN_ROWS and rows >= X2_BN32_MIN_ROWS and not K3:
        tile = (32, _tc._TILE64X2[1])
    if K3 and stamp is None:
        kmul = K3_X2_KMUL if x2 else 4
        _launcher(hc_count, rank, rank + hc_count, k, inject_logit, ptrs, tile, push=True, kmul=kmul)(
            rows, *ptrs, ptrs[1], ptrs[1])
        if rows not in _logged:
            _logged.add(rows)
            __import__("logging").getLogger("sglang._l42ext.l42_hc.tm64").warning(
                f"HCK3_HC_ENGAGED rows={rows} tc={(tile or _tc._TILE64)[0]}x{(tile or _tc._TILE64)[1]}t64p"
                f"k{16 * kmul} up={'bh32w_t128' if x2 else 'bh32_t64'}")
        return low, inject
    if stamp is not None:  # HCK: stamp buffer on the (unused in the plain form) `ss` pointer
        sp = stamp.data_ptr()
        _launcher(hc_count, rank, rank + hc_count, k, inject_logit, (*ptrs, sp), tile, True)(rows, *ptrs, sp, ptrs[1])
    else:
        _launcher(hc_count, rank, rank + hc_count, k, inject_logit, ptrs, tile)(rows, *ptrs, ptrs[1], ptrs[1])
    if rows not in _logged:
        _logged.add(rows)
        __import__("logging").getLogger("sglang._l42ext.l42_hc.tm64").warning(f"L42_HC_TM64{'X2' if x2 else ''}_ENGAGED rows={rows}")  # L69: logger adds the DP rank tag the per-rank gate counts
        if PUSH or UP_BH16_MIN_ROWS or X2_BN32_MIN_ROWS:
            __import__("logging").getLogger("sglang._l42ext.l42_hc.tm64").warning(
                f"HCK_HC_ENGAGED rows={rows} push={int(PUSH)} tc_bn={(tile or _tc._TILE64)[0]} "
                f"up_bh16={int(bool(UP_BH16_MIN_ROWS) and rows >= UP_BH16_MIN_ROWS)}")
    return low, inject


def up_gate_mean(low, w_up, normed, hc_count, block_h, release_early=False, stamp=None):
    """sglang.srt.layers.q38_dp.hc_up_gate_mean's contract on the 64-row tile (mixed is a [:rows] view of whole 64-row tiles)."""
    if UP_SWAP and stamp is None and UP_SWAP_MIN_ROWS <= low.shape[0] <= UP_SWAP_MAX_ROWS:
        if low.shape[0] not in _logged_swap:
            _logged_swap.add(low.shape[0])
            __import__("logging").getLogger("sglang._l42ext.l42_hc.tm64").warning(
                f"HC5_UPSWAP_ENGAGED rows={low.shape[0]} n={_swap.n_for(low.shape[0])}")
        return _swap.hc_up_gate_swap(low, w_up, normed, hc_count, release_early=release_early)
    if R1C_K2 and stamp is None and low.shape[0] > HI:  # R1C: the `wide` kernel, epilogue on all eight warps
        from sglang.kernels.ops.gemm.mid_rows import hc_r1c as _r1c

        if R1C_K2 == "cap":
            return _r1c.up_gate_mean_cap(low, w_up, normed, hc_count, release_early=release_early)
        return _r1c.up_gate_mean(low, w_up, normed, hc_count, release_early=release_early)
    if K3 and stamp is None and low.shape[0] > HI:  # HCK3: TM64X2 rows on the 128-row `wide` kernel (80 CTAs a tile)
        return _ug.hc_up_gate_mean(low, w_up.t(), normed, hc_count, 32, wide=True, release_early=release_early, tm=128)
    if UP_W64 and stamp is None:  # HC2: the 64-row tile on the eight-warp `wide` epilogue (bitwise)
        return _ug.hc_up_gate_mean(low, w_up.t(), normed, hc_count, 32, wide=True, release_early=release_early, tm=64)
    if UP_BH16_MIN_ROWS and low.shape[0] >= UP_BH16_MIN_ROWS and not K3:
        block_h = 16
    kw = {} if stamp is None else {"stamp": stamp}  # HCK bench only (the stamped up/mean kernel lives in hck/files)
    return _ug.hc_up_gate_mean(low, w_up.t(), normed, hc_count, block_h, release_early=release_early, tm=64, **kw)


def midw_tc_first(normed, w_cat, rank, hc_count, inject_logit=True):
    """sglang.srt.layers.q38_dp.hc_tc_first's contract at 129..256 rows (SGLANG_Q38_HC_MIDW): the 48x8 plan, push reduce."""
    rows, k = normed.shape
    low = torch.empty((rows, rank), dtype=normed.dtype, device=normed.device)
    inject = torch.empty((rows, hc_count), dtype=normed.dtype, device=normed.device)
    ptrs = (normed.data_ptr(), w_cat.t().data_ptr(), low, inject.data_ptr())
    tile, tm = (((48, 8) if rows <= 192 else (80, 8)), 64) if MIDW_T64 else (_MIDW_TILE, 128)
    _launcher(hc_count, rank, rank + hc_count, k, inject_logit, ptrs, tile, tm=tm, push=True)(
        rows, *ptrs, ptrs[1], ptrs[1])
    if rows not in _logged:
        _logged.add(rows)
        __import__("logging").getLogger("sglang._l42ext.l42_hc.tm64").warning(
            f"HCF_MIDW_ENGAGED rows={rows} tc={tile[0]}x{tile[1]}t{tm}p up=bh32w")
    return low, inject


def midw_up_gate_mean(low, w_up, normed, hc_count, release_early=False):
    """sglang.srt.layers.q38_dp.hc_up_gate_mean's contract at 129..256 rows (SGLANG_Q38_HC_MIDW): `wide` epilogue."""
    return _ug.hc_up_gate_mean(low, w_up.t(), normed, hc_count, 32, wide=True, release_early=release_early, tm=128)


# HC2 (SGLANG_Q38_HC_K1F=1, default off): the attention-side site (`_hc_inject_norm` + TC first + up/mean) as K1F +
# up/mean: the write-back and norm folded into TC first (mid_rows `HcDecodeTcFirstFoldKernel`; plans `FOLD_PLANS`,
# 64-row M tiles, 16-way K) and the up/mean on the deferred-rstd form (`rstd=`; tm64 4 warps up to 64 rows, the
# 128-row `wide` kernel at 65..128). The write-back is bitwise inject_norm's; low / gate / mixed are the deferred-rstd
# form (TRT `Qwen4ExpHcDecodeTcFirstSs` + `mid_mm_inject`): rounding level, not bitwise.
K1F = os.environ.get("SGLANG_Q38_HC_K1F", "0") == "1"
K1F_LO = max(1, int(os.environ.get("SGLANG_Q38_HC_K1F_MIN_ROWS", "5")))
K1F_TW = int(os.environ.get("SGLANG_Q38_HC_K1F_TW", "8"))  # transform warps: 4, 8 (best measured) or 16
K1F_HI = min(_tc.FOLD_MAX_ROWS, int(os.environ.get("SGLANG_Q38_HC_K1F_MAX_ROWS", str(_tc.FOLD_MAX_ROWS))))


_logged_k1f: set = set()


def takes_k1f(rows: int) -> bool:
    return K1F and K1F_LO <= rows <= K1F_HI


def k1f_site(hc, block, gate_logits, norm_weight, eps, w_cat, w_up, hc_count, release_early=False, fma=True,
             tw=None, diag="", plan=None):
    """The A-site read: `hc [T, C*H]`, `block [T, H]`, `gate_logits [T, C]` bf16 -> `(x, mixed, z)`: the write-back
    (inject_norm's `hc_out`), the mix input `[T, H]` and this read's injection logits."""
    rows = hc.shape[0]
    lowrank = w_cat.shape[0] - hc_count
    x, a, low, z, rstd = _tc.hc_first_fold(hc, block, gate_logits, norm_weight, w_cat, lowrank, hc_count, eps,
                                           plan=plan, fma=fma, tw=K1F_TW if tw is None else tw, diag=diag)
    if rows > HI:
        mixed = _ug.hc_up_gate_mean(low, w_up.t(), a, hc_count, 32, wide=True, release_early=release_early, tm=128,
                                    rstd=rstd)
    else:
        mixed = _ug.hc_up_gate_mean(low, w_up.t(), a, hc_count, 32, release_early=release_early, tm=64, rstd=rstd)
    if rows not in _logged_k1f:
        _logged_k1f.add(rows)
        bn, ks = _tc.fold_plan(rows)
        __import__("logging").getLogger("sglang._l42ext.l42_hc.tm64").warning(
            f"HC2_K1F_ENGAGED rows={rows} tc={bn}x{ks}t64f up={'bh32w_t128' if rows > HI else 'bh32_t64'}_ss")
    return x, mixed, z
