"""D3 decode MoE on a DEP rank (SGLANG_Q38_D3_DEP=1, default off).

A DEP rank runs the MoE over the gathered rows with its own window of n_exp local experts (128 at DEP4, 64 at DEP8).
With this key, the L44 route front (flashinfer_trtllm._l44_front_moe) builds its tables at tile 32 and the rank's
FC1 + FC2 run in D3 (kernels/ops/moe/q38_tcg_moe.py, n_exp local experts, die split at n_exp / 2) instead of the
trtllm-gen DA body. At load, each layer's local expert weights are placed 50/50 on the two dies (K39's VMM
allocator). D3 writes bf16 FC2 rows at the front's permuted positions, so the deferred finalize (rs_inject) is
unchanged. D3's FC1 accumulates in a different order from trtllm-gen (rare one-step FP4 code flips): nearly
equivalent (Q2), not bitwise. SGLANG_Q38_D3_DEP_MIN_ROWS / _MAX_ROWS bound the gathered rows; SGLANG_Q38_D3_OPTS
as for the TP1 D3 (grp=1, split=N, prew=1).
P' (PFRONT1, `SGLANG_Q38_D3_OPTS=route=1`, default off): the packed gather ranks each local pick inside its expert
(atomic counts) and D3 builds its tile tables from those ranks (`run_routed`), so the route front does not run.
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_Q38_D3_DEP", "0") == "1"
MIN_ROWS = int(os.environ.get("SGLANG_Q38_D3_DEP_MIN_ROWS", "1"))
MAX_ROWS = int(os.environ.get("SGLANG_Q38_D3_DEP_MAX_ROWS", "1024"))
_OPTS = dict(kv.split("=") for kv in os.environ.get("SGLANG_Q38_D3_OPTS", "").split(",") if kv)
_NSLOT = 64  # prew: one ctrl / flag slot per MoE layer (48 layers)
_TENSORS = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
ROUTE = _OPTS.get("route", "0") == "1"

_layers: dict = {}  # w13 data_ptr -> layer (placed at load)
_ok: dict = {}
_slots: dict = {}
_runner = None


@functools.lru_cache(maxsize=None)
def _log_once(message: str) -> None:
    logger.info(message)


def place_layer(layer) -> bool:
    """Move a DEP rank's local expert weights into LD-split VMM ranges (local experts [0, n/2) on LD 0, the rest on
    LD 1). In place of the parameters' storage; shapes, dtypes and bytes unchanged."""
    from sglang.srt.layers.moe.moe_runner import k39_die_local as dl

    n = getattr(layer, "num_local_experts", None)
    if n not in (64, 128) or getattr(layer, "num_experts", None) != 512:
        return False
    params = [getattr(layer, name) for name in _TENSORS]
    if any(p.shape[0] != n or not p.is_contiguous() for p in params):
        logger.warning("D3 DEP: layer %s not placed (layout)", getattr(layer, "layer_id", "?"))
        return False
    mod = dl._module()
    for p in params:
        t = p.data
        nbytes = t.numel() * t.element_size()
        base, c0, c1, o0, o1, gran = mod.ld_alloc2(nbytes)
        if (o0, o1) != (0, 1):
            raise RuntimeError(f"D3 DEP: LD ordinals {o0}/{o1}")
        dst = mod.from_ptr(base, nbytes)
        dst.copy_(t.view(torch.uint8).reshape(-1))
        dl._keep.append((base, dst))
        dl._bytes[0] += c0
        dl._bytes[1] += c1
        p.data = dst.view(t.dtype).view(t.shape)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    _layers[layer.w13_weight.data_ptr()] = layer
    if len(_layers) == 1:
        logger.info("D3 DEP: local experts 0-%d on LD 0, %d-%d on LD 1 (VMM, granularity %d)", n // 2 - 1, n // 2,
                    n - 1, gran)
    return True


def _check(kw, nl) -> Optional[str]:
    w13 = kw["gemm1_weights"]
    layer = _layers.get(w13.data_ptr())
    if layer is None:
        return "weights not die-placed"
    if layer.w2_weight.data_ptr() != kw["gemm2_weights"].data_ptr():
        return "w2 is not the placed layer's"
    if tuple(w13.shape[:2]) != (nl, 1280) or tuple(kw["gemm2_weights"].shape[:2]) != (nl, 2560):
        return f"shapes {tuple(w13.shape)} / {tuple(kw['gemm2_weights'].shape)}"
    if kw.get("intermediate_size") != 640 or kw.get("per_token_scale") is not None:
        return "intermediate size / per-token scale"
    if any(kw.get(k) is not None for k in ("gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit", "gemm1_bias",
                                             "gemm2_bias")):
        return "gemm1 alpha / beta / clamp or a bias set"
    a1, a2, c = kw["output1_scale_gate_scalar"], kw["output2_scale_scalar"], kw["output1_scale_scalar"]
    if any(t is None or t.dtype != torch.float32 or t.numel() != nl or not t.is_contiguous() for t in (a1, a2, c)):
        return "per-expert alphas"
    w2q = getattr(layer, "w2_input_scale_quant", None)
    if w2q is None or w2q.numel() != 1 or w2q.dtype != torch.float32:
        return "no scalar fp32 w2_input_scale_quant"
    # the kernel scales up with the gate alpha: g1_scale_c must be w2q * g1_alphas exactly
    if not torch.equal(c.reshape(-1), (w2q.reshape(1) * a1.reshape(-1))):
        return "g1_scale_c != w2_input_scale_quant * g1_alphas"
    return None


def _get_runner(kw, nl, dev):
    global _runner
    if _runner is None:
        from sglang.kernels.ops.moe import q38_tcg_moe as tk
        from sglang.srt.layers.moe.moe_runner.q38_d3_moe import _die_table

        prew = _OPTS.get("prew", "0") == "1"
        layer = _layers[kw["gemm1_weights"].data_ptr()]
        _runner = tk.TcgRunner(dev, _die_table(dev), kw["output1_scale_gate_scalar"], kw["output2_scale_scalar"],
                               layer.w2_input_scale_quant.reshape(1), grp=_OPTS.get("grp", "0") == "1",
                               split=int(_OPTS.get("split", 0)), prew=prew, nslot=_NSLOT if prew else 1, n_exp=nl,
                               p2s=_OPTS.get("p2s", "0") == "1")
        logger.info("D3 DEP: runner %s rows %d-%d (SGLANG_Q38_D3_DEP)", _runner.info(), MIN_ROWS, MAX_ROWS)
    if _runner.k.ne != nl:
        raise RuntimeError(f"D3 DEP: runner built for {_runner.k.ne} local experts, layer has {nl}")
    return _runner


_route_runner = None


def run_routed(kw, erk, cnt, rows: int, nl: int):
    """P': FC1 + FC2 with the tables built in D3 from the pack's ranks `erk` and counts `cnt` (no route front), PDL
    behind the pack. Same weights / alphas as `run`. Returns (bf16 FC2 rows at the permuted positions, e2p int32
    [rows * 10], -1 = not local)."""
    global _route_runner
    w13 = kw["gemm1_weights"]
    key = w13.data_ptr()
    if _route_runner is None:
        from sglang.kernels.ops.moe import q38_tcg_moe as tk
        from sglang.srt.layers.moe.moe_runner.q38_d3_moe import _die_table

        _route_runner = tk.TcgRunner(w13.device, _die_table(w13.device), kw["output1_scale_gate_scalar"],
                                     kw["output2_scale_scalar"], _layers[key].w2_input_scale_quant.reshape(1),
                                     n_exp=nl, route=True, ts=os.environ.get("DRESB_TS") == "1")
        logger.info("D3 DEP route (P'): runner %s", _route_runner.info())
    r = _route_runner
    if r.k.ne != nl:
        raise RuntimeError(f"D3 DEP route: runner built for {r.k.ne} local experts, layer has {nl}")
    g2 = r(w13, kw["gemm1_weights_scale"], kw["gemm2_weights"], kw["gemm2_weights_scale"], kw["hidden_states"],
           kw["hidden_states_scale"], None, a1=kw["output1_scale_gate_scalar"], a2=kw["output2_scale_scalar"],
           norm=_layers[key].w2_input_scale_quant, erk=erk, cnt=cnt, rows=rows)
    _log_once(f"D3 DEP route engaged: rows={rows} local={nl}")
    return g2, r.e2p[: rows * 10]


def ready_routed(kw, rows: int, nl: int) -> bool:
    """Whether this call can take the route mode (the pack ranked its picks; D3 builds the tables)."""
    from sglang.kernels.ops.moe import q38_tcg_moe as tk

    return tk.route_tiles(rows, nl) <= tk.P2S_TILES and ready(kw, rows, nl, tk.route_tiles(rows, nl), route=True)


def ready(kw, rows: int, nl: int, max_tiles: int, route: bool = False) -> bool:
    """Whether this call can take D3 (the caller then builds tile-32 tables and calls run)."""
    from sglang.kernels.ops.moe import q38_tcg_moe as tk

    if not (MIN_ROWS <= rows <= MAX_ROWS):
        return False
    key = kw["gemm1_weights"].data_ptr()
    capturing = torch.cuda.is_current_stream_capturing()
    if key not in _ok:
        if capturing:
            _log_once("D3 DEP not taken: first call of a layer under graph capture")
            return False
        reason = _check(kw, nl)
        if reason is None and max_tiles > tk.NVMAX:
            reason = f"{max_tiles} routing tiles > {tk.NVMAX}"
        x, xs = kw["hidden_states"], kw["hidden_states_scale"]
        if reason is None and not (x.is_contiguous() and tuple(x.shape) == (rows, 1280) and xs.is_contiguous()
                                   and tuple(xs.shape) == (rows, 160)):
            reason = f"activation layout {tuple(x.shape)} / {tuple(xs.shape)}"
        if reason is not None:
            _log_once(f"D3 DEP not taken: {reason}")
        _ok[key] = reason is None
    if not _ok[key]:
        return False
    r = _route_runner if route else _runner
    if capturing and (r is None or r.compiled is None or key not in r.tmaps):
        _log_once(f"D3 DEP not taken (route={route}): runner / layer descriptors not built before graph capture")
        return False
    if capturing and not route and _OPTS.get("prew", "0") == "1" and key not in _slots:
        return False
    return True


def wrote(g2) -> bool:
    """Whether `g2` is D3's output (D3 releases its PDL dependents only after its own griddepcontrol.wait)."""
    return _runner is not None and g2.data_ptr() == _runner.g2.data_ptr()


def run(kw, md, rows: int, nl: int) -> torch.Tensor:
    """FC1 + FC2 of the rank's local experts from the front's tile-32 tables `md`; the bf16 FC2 rows (all D3 rows)."""
    w13 = kw["gemm1_weights"]
    key = w13.data_ptr()
    r = _get_runner(kw, nl, w13.device)
    slot = 0
    if r.nslot > 1:
        slot = _slots.setdefault(key, len(_slots))
        if slot >= r.nslot:
            raise RuntimeError("D3 DEP: more MoE layers than prew slots")
    g2 = r(w13, kw["gemm1_weights_scale"], kw["gemm2_weights"], kw["gemm2_weights_scale"], kw["hidden_states"],
           kw["hidden_states_scale"], md, slot=slot, a1=kw["output1_scale_gate_scalar"], a2=kw["output2_scale_scalar"],
           norm=_layers[key].w2_input_scale_quant)
    _log_once(f"D3 DEP engaged: rows={rows} local={nl} range {MIN_ROWS}-{MAX_ROWS} opts {_OPTS}")
    return g2
