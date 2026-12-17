"""Per-(M, N, K) kernel choice for dense BF16 decode GEMMs (TRTGAP L3/gemmtac; the GB300 hook sets the TEP4 table, off elsewhere).

``SGLANG_Q38_GEMMTAC_FILE`` names a JSON file ``{"entries": [{"m", "n", "k", "kind", ...}]}`` measured by
gemm_sweep.py under CUDA graphs with cold weights. ``kind`` is ``cublaslt`` (``algo``: a 64-byte serialized
cublasLtMatmulAlgo_t, hex), ``splitk`` (``tactic``: SplitKTactic fields), ``warp_splitk`` (WarpSplitKTactic fields),
``tgv`` (``tactic``: TGV id), ``cublas`` (torch.mm, cuBLAS heuristic) or ``mid`` (``plan``: mid_rows Plan fields, ``mpad``). Listed keys replace the stock
dispatch; others, bias / addend calls and non-contiguous operands keep it. A key's first eager call is checked once
against F.linear (relative max error <= 2e-2, the kernels change the K reduction order); a failure keeps stock for
good. A key first seen under graph capture keeps stock in that graph. ``SGLANG_Q38_GEMMTAC_LOG=1`` also logs every
(M, N, K) the hooks see once (GEMMTAC_SEEN), with or without a file.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Optional

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_PATH = os.environ.get("SGLANG_Q38_GEMMTAC_FILE", "")
_LOG = os.environ.get("SGLANG_Q38_GEMMTAC_LOG", "0") == "1"
_entries: Optional[dict] = None
_runners: dict = {}
_seen: set = set()
_lt = None


def active() -> bool:
    return bool(_PATH) or _LOG


def _load() -> dict:
    global _entries
    if _entries is None:
        _entries = {}
        if _PATH:
            with open(_PATH) as f:
                for e in json.load(f)["entries"]:
                    _entries[(int(e["m"]), int(e["n"]), int(e["k"]))] = e
            logger.info("GEMMTAC on: %d keys from %s", len(_entries), _PATH)
    return _entries


def _runner(e: dict, device: torch.device, n: int, k: int):
    kind = e["kind"]
    if kind == "cublaslt":
        global _lt
        if _lt is None:
            from flashinfer.jit.gemm import gen_mm_bf16_cublaslt_module

            _lt = gen_mm_bf16_cublaslt_module().build_and_load()
        ws = torch.empty(int(e.get("workspace", 32 << 20)), dtype=torch.uint8, device=device)
        algo = torch.frombuffer(bytearray(bytes.fromhex(e["algo"])), dtype=torch.uint8).clone()
        def run(x, w, out):
            with torch.cuda.device(x.device):  # as bf16_gemm_pins: the handle of the current stream
                handle = torch.cuda.current_blas_handle()
            _lt.mm_bf16_cublaslt_run_with_algo(x, w, None, out, ws, handle, algo, 0)
            return out

        return run, True
    if kind == "cublas":  # cuBLAS heuristic (F.linear's choice), e.g. where mid_rows is the stock route
        return (lambda x, w, out: torch.mm(x, w.t(), out=out)), True
    if kind == "splitk":
        from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk import SplitKTactic, run_splitk_dense

        t = SplitKTactic(*e["tactic"])
        return (lambda x, w, out: (run_splitk_dense(x, w.T, None, out, True, t), out)[1]), True
    if kind == "warp_splitk":
        try:
            from flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk import WarpSplitKTactic, run_warp_splitk_dense
        except ImportError:
            from sglang.kernels.ops.gemm.dense_bf16_gemm_warp_splitk import WarpSplitKTactic, run_warp_splitk_dense
        t = WarpSplitKTactic(*e["tactic"])
        return (lambda x, w, out: (run_warp_splitk_dense(x, w.T, out, True, t, None), out)[1]), True
    if kind == "tgv":
        from sglang.kernels.ops.gemm import cutedsl_bf16_gemm as tg

        t = int(e["tactic"])
        return (lambda x, w, out: (tg._run_tgv(x, w.t(), None, out, True, t), out)[1]), True
    if kind == "mid":
        from sglang.kernels.ops.gemm.mid_rows.mid_rows_mm import Plan, mid_mm_raw

        p, mp = Plan(*e["plan"]), int(e["mpad"])
        return (lambda x, w, out: mid_mm_raw(x, w, p, mpad=mp, pdl=True)), False
    raise ValueError(f"unknown kind {kind}")


def _get(x: torch.Tensor, w: torch.Tensor, need_out: bool, route: str):
    m, (n, k) = x.shape[0], w.shape
    if _LOG and (m, n, k, route) not in _seen:
        _seen.add((m, n, k, route))
        logger.info("GEMMTAC_SEEN m=%d n=%d k=%d route=%s capture=%d", m, n, k, route,
                    int(torch.cuda.is_current_stream_capturing()))
    e = _load().get((m, n, k))
    if e is None:
        return None
    key = (x.device.index, m, n, k)
    if key not in _runners:
        if torch.cuda.is_current_stream_capturing():
            logger.warning("GEMMTAC m=%d n=%d k=%d first seen under capture: stock in this graph", m, n, k)
            return None
        try:
            run, writes_out = _runner(e, x.device, n, k)
            gen = torch.Generator(device=x.device).manual_seed(0x6E7 + m)
            xt = torch.randn((m, k), device=x.device, generator=gen).to(torch.bfloat16)
            got = run(xt, w, torch.empty((m, n), dtype=torch.bfloat16, device=x.device))
            ref = F.linear(xt, w).float()
            err = (got.float() - ref).abs().max().item() / max(ref.abs().max().item(), 1e-6)
            ok = err <= 2e-2
            logger.info("GEMMTAC_CHECK m=%d n=%d k=%d kind=%s rel_err=%.3g ok=%d", m, n, k, e["kind"], err, int(ok))
            _runners[key] = (run, writes_out) if ok else None
            if ok:
                logger.info("GEMMTAC_ENGAGED m=%d n=%d k=%d kind=%s %s", m, n, k, e["kind"],
                            e.get("tactic", e.get("plan", "")))
        except Exception as ex:  # noqa: BLE001 - bad tactic / no module: stock for good
            logger.warning("GEMMTAC m=%d n=%d k=%d %s refused, stock kept: %r", m, n, k, e["kind"], ex)
            _runners[key] = None
    r = _runners[key]
    if r is None or (need_out and not r[1]):
        return None
    return r


def gemm(x: torch.Tensor, w: torch.Tensor) -> Optional[torch.Tensor]:
    """``x @ w.T`` on the listed kernel, or None for the stock dispatch."""
    if x.ndim != 2 or not x.is_contiguous() or not w.is_contiguous() or x.dtype != torch.bfloat16:
        return None
    r = _get(x, w, False, "dispatch")
    if r is None:
        return None
    return r[0](x, w, torch.empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16, device=x.device))


def gemm_into(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> Optional[torch.Tensor]:
    if x.ndim != 2 or not x.is_contiguous() or not w.is_contiguous() or x.dtype != torch.bfloat16:
        return None
    r = _get(x, w, True, "into")
    if r is None:
        return None
    return r[0](x, w, out)
