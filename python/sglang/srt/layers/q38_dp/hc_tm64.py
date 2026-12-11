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

ENABLED = os.environ.get("SGLANG_Q38_HC_TM64", "0") == "1"
# Below 5 rows the 128-row plan splits K 10 ways and the 64-row one 16: not bitwise, keep the 128-row kernel.
LO, HI = 5, _tc.TILE64_MAX_ROWS
_COMPILED: dict = {}
_logged: set = set()


def takes(rows: int) -> bool:
    return ENABLED and LO <= rows <= HI


def _launcher(hc, rank, n_cols, k, inject_logit, ptrs):
    bn, ks = _tc._TILE64
    key = (bn, ks, hc, rank, n_cols, k, inject_logit)
    fn = _COMPILED.get(key)
    if fn is None:
        kern = _tc.HcDecodeTcFirstKernel(bn, ks, hc, rank, n_cols, k, True, tm=64, inject_logit=inject_logit)
        gmem = cute.AddressSpace.gmem
        cptrs = [
            make_ptr(cutlass.BFloat16, ptrs[0], gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, ptrs[1], gmem, assumed_align=16),
            from_dlpack(ptrs[2], assumed_align=16).mark_layout_dynamic(leading_dim=1),
            make_ptr(cutlass.BFloat16, ptrs[3], gmem, assumed_align=2),
            make_ptr(cutlass.Float32, ptrs[1], gmem, assumed_align=16),
            make_ptr(cutlass.Float32, ptrs[1], gmem, assumed_align=16),
        ]
        fn = cute.compile(kern, _tc.MAX_ROWS, *cptrs,
                          stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                          options="--opt-level 2 --enable-tvm-ffi")
        _COMPILED[key] = fn
    return fn


def tc_first(normed, w_cat, rank, hc_count, inject_logit=True):
    """sglang.srt.layers.q38_dp.hc_tc_first's contract on the 64-row tile: normed [T, K] bf16 (5 <= T <= 64), w_cat [rank + hc, K]."""
    rows, k = normed.shape
    low = torch.empty((rows, rank), dtype=normed.dtype, device=normed.device)
    inject = torch.empty((rows, hc_count), dtype=normed.dtype, device=normed.device)
    first = w_cat.t()
    ptrs = (normed.data_ptr(), first.data_ptr(), low, inject.data_ptr())
    _launcher(hc_count, rank, rank + hc_count, k, inject_logit, ptrs)(rows, *ptrs, ptrs[1], ptrs[1])
    if rows not in _logged:
        _logged.add(rows)
        __import__("logging").getLogger("sglang._l42ext.l42_hc.tm64").warning(f"L42_HC_TM64_ENGAGED rows={rows}")  # L69: logger adds the DP rank tag the per-rank gate counts
    return low, inject


def up_gate_mean(low, w_up, normed, hc_count, block_h, release_early=False):
    """sglang.srt.layers.q38_dp.hc_up_gate_mean's contract on the 64-row tile (mixed is a [:rows] view of whole 64-row tiles)."""
    return _ug.hc_up_gate_mean(low, w_up.t(), normed, hc_count, block_h, release_early=release_early, tm=64)
