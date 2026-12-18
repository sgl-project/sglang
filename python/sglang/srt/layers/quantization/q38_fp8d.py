"""FP8D (Qwen3.8-FN on Rubin): W8A8 FP8 attention, indexer and GDN projections in prefill.

Precedent: amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8 serves "*linear_attn.*" and "*self_attn.*" with
e4m3 weights per output channel and e4m3 activations per token (dynamic). Weights are quantized here at load
with that checkpoint's exact formula, so they are bit-equal to AMD's (q38fn-rubin-solis/k-fp8d/precedent_check.py).

The BF16 weights stay for decode, verify and the MTP draft (their fused kernels take BF16). Rows >= MIN_ROWS
(prefill chunks; c256 verify has at most 1024 rows) take the FP8 copy. SGLANG_Q38_FP8D=1 turns it on.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch

from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

ENABLED = os.environ.get("SGLANG_Q38_FP8D", "0") == "1"
MIN_ROWS = int(os.environ.get("SGLANG_Q38_FP8D_MIN_ROWS", "1025"))
# prims: FlashInfer PrimsTS CuTe DSL GEMM (per-token x per-channel, SM100/103/107); torch: _scaled_mm rowwise.
GEMM = os.environ.get("SGLANG_Q38_FP8D_GEMM", "prims")
# split: GDN in_proj as two GEMMs (qkvz, ba) into contiguous outputs, as the BF16 path does above 1024 rows;
# fused: one N = 16480 GEMM, returned as row-strided views (the layout of the BF16 path at <= 1024 rows).
INPROJ = os.environ.get("SGLANG_Q38_FP8D_INPROJ", "split")
# FP8G: PrimsTS hands out CLC tiles M-fastest, so each N column of clusters re-streams A (ncu: 3x the DRAM bytes of
# cuBLASLt). > 0 compiles a copy of its kernel.py that walks groups of this many M-clusters with N fastest; the per-tile
# math is unchanged (bit-exact). 0 keeps the image's kernel.
GROUP_M = int(os.environ.get("SGLANG_Q38_FP8G_GROUP_M", "0"))

_FP8 = torch.float8_e4m3fn
_FP8_MAX = 448.0
# PrimsTS stages each CTA pair's whole N tile of weight scales (cluster_n x tile_n <= 4 x 256 floats) with no N
# bound check, so scale vectors carry a zero tail to a multiple of this; views starting on it stay covered.
_SCALE_PAD = 1024
logger = logging.getLogger(__name__)
# Graph-capture states (True / False) whose first FP8 GEMM in a forward was logged.
_LOGGED = set()
# The same for the GDNP fused norm + quant (the shared FP8 GEMM line fires first on in_proj).
_GNQ_LOGGED = set()


def _log_first_forward(path: str, rows: int) -> None:
    """One line per state, so a server log shows FP8D engaged (captured, or run eagerly)."""
    if len(_LOGGED) == 2:
        return
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing not in _LOGGED:
        _LOGGED.add(capturing)
        logger.info(
            "Q38_FP8D first FP8 GEMM in a forward (%s): %s, %d rows",
            "captured into a CUDA graph" if capturing else "eager",
            path,
            rows,
        )


def quantize_weight_amd_exact(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """[N, K] bf16 -> ([N, K] e4m3, [N] f32 scale). AMD Quark's export: scale = amax * f32(1/448) is stored,
    and the codes are e4m3(bf16(w / bf16(scale))). All-zero rows get scale 0 and zero codes."""
    assert w.dim() == 2 and w.dtype == torch.bfloat16
    amax = w.abs().amax(dim=1, keepdim=True).float()
    scale = amax * (1.0 / _FP8_MAX)
    div = torch.where(scale > 0, scale, torch.ones_like(scale)).to(w.dtype)
    q = (w / div).clamp(-_FP8_MAX, _FP8_MAX).to(_FP8)
    n = w.shape[0]
    padded = torch.zeros(-(-n // _SCALE_PAD) * _SCALE_PAD, dtype=torch.float32, device=w.device)
    padded[:n] = scale.view(-1)
    return q.contiguous(), padded[:n]


def rows_ok(x) -> bool:
    # SGLANG_Q38_FP8D_RUN=0 serves attached layers on their BF16 weights; read per call (prefill-sized inputs
    # only, so in eager or at graph capture), so the same-server A/B rig can flip FP8D under prefill dual capture.
    return (
        isinstance(x, torch.Tensor)
        and x.dim() == 2
        and x.shape[0] >= MIN_ROWS
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and os.environ.get("SGLANG_Q38_FP8D_RUN", "1") == "1"
    )


def quant_act(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-token e4m3: ([M, K] e4m3, [M] f32), scale = amax / 448."""
    from sglang.kernels.ops.quantization.per_token_quant_fp8 import per_token_quant_fp8

    x = x.contiguous()
    q = torch.empty(x.shape, dtype=_FP8, device=x.device)
    s = torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device)
    per_token_quant_fp8(x, q, s)
    return q, s.view(-1)


_PK_TILE_IDX = """
pk_group_m = {group_m}  # sglang q38_fp8d SGLANG_Q38_FP8G_GROUP_M


@cute.jit
def _pk_tile_idx(tile_idx):
    bx, by, bz = tile_idx
    if cutlass.const_expr(use_clc_dynamic_scheduler and pk_group_m > 0):
        csm = cluster_shape_mnk[0]
        csn = cluster_shape_mnk[1]
        gx, gy, _ = cute.arch.grid_dim()
        ncm = gx // csm
        ncn = gy // csn
        lin = bx // csm + (by // csn) * ncm
        grp = lin // (ncn * pk_group_m)
        idx = lin - grp * (ncn * pk_group_m)
        gsz = ncm - grp * pk_group_m
        if gsz > pk_group_m:
            gsz = cutlass.Int32(pk_group_m)
        cm = grp * pk_group_m + idx % gsz
        cn = idx // gsz
        bx = cm * csm + bx % csm
        by = cn * csn + by % csn
    return bx, by, bz


"""
_GROUP_RASTER_ON = False


def _prims_group_raster() -> None:
    """Point PrimsTS's per-config kernel loader at a copy of kernel.py whose tile index (read by the load and the
    epilogue coordinates) is remapped to the grouped raster. Configs compiled before this call keep the image order."""
    global _GROUP_RASTER_ON
    import importlib.util
    import tempfile
    import types
    from pathlib import Path

    from flashinfer.prims_ts.gemm import api

    src = Path(api.__file__).with_name("kernel.py")
    text = src.read_text()
    tile_idx = "stage_info.work_tile.tile_idx"
    sites = ("self.bx, self.by, self.bz = " + tile_idx, "        bx, by, bz = " + tile_idx + "\n")
    anchor = "########################################################\n# Host runners and CLI"
    assert all(text.count(x) == 1 for x in sites + (anchor,)), "PrimsTS kernel.py no longer matches FP8G"
    for x in sites:
        text = text.replace(x, x.replace(tile_idx, f"_pk_tile_idx({tile_idx})"))
    text = text.replace(anchor, _PK_TILE_IDX.format(group_m=GROUP_M) + anchor)
    base = Path(os.environ.get("FLASHINFER_WORKSPACE_BASE") or tempfile.gettempdir())
    dst = base / f"q38_fp8g_g{GROUP_M}" / "kernel.py"
    if not dst.exists() or dst.read_text() != text:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(text)
        os.replace(tmp, dst)
    real = importlib.util

    def spec_from_file_location(name, location=None, *args, **kwargs):
        if location is not None and Path(location) == src:
            location = dst
        return real.spec_from_file_location(name, location, *args, **kwargs)

    api.importlib = types.SimpleNamespace(
        util=types.SimpleNamespace(
            spec_from_file_location=spec_from_file_location, module_from_spec=real.module_from_spec
        )
    )
    _GROUP_RASTER_ON = True
    logger.info("Q38_FP8G PrimsTS grouped raster: %d M-clusters per group (%s)", GROUP_M, dst)


# FP8T: SGLANG_Q38_FP8T="N[@minM]=cm,cn,tile_n,tile_k,stages,epi_warps,tma_store,sched;..." pins a PrimsTS tactic per
# weight width N (rows >= minM). Tile, stage, cluster and epilogue choices do not change the per-element math
# (bit-identical). Parsed once per distinct value.
_FP8T = {}


def _fp8t_config(n: int, m: int):
    spec = os.environ.get("SGLANG_Q38_FP8T", "")
    if not spec:
        return None
    table = _FP8T.get(spec)
    if table is None:
        import flashinfer.prims_ts.gemm.api as api
        from flashinfer.prims_ts.gemm.config import PrimsTsGemmConfig

        cc = torch.cuda.get_device_capability()
        table = {}
        for item in spec.split(";"):
            key, tac = item.split("=")
            n_, _, min_m = key.partition("@")
            cm, cn, tn, tk, st, w, tma, sched = tac.split(",")
            st = int(st)
            allowed = st in (1, 2, 4, 5, 6)
            cfg = PrimsTsGemmConfig(
                arch=cc[0] * 10 + cc[1], operand_format="fp8_e4m3", output_format="bf16", epilogue="linear",
                has_bias=False, head_dim=None, is_neox=None, tile_n=int(tn), tile_k=int(tk),
                cluster_shape=(int(cm), int(cn), 1), scheduler="clc_dynamic" if sched == "c" else "static",
                epilogue_warps=int(w), ab_stages=st if allowed else 6, use_tma_store=tma == "1",
                shape_bucket=None if allowed else (st, 0, 0))
            if not allowed:  # FlashInfer validates stages against {1,2,4,5,6}; deeper rings are set on the module
                if GROUP_M > 0 and not _GROUP_RASTER_ON:
                    _prims_group_raster()
                api._load_kernel(cfg).ab_stages = st
            table.setdefault(int(n_), []).append((int(min_m or 0), cfg))
        _FP8T[spec] = table
        logger.info("Q38_FP8T PrimsTS tactic pins: %s", spec)
    for min_m, cfg in table.get(n, ()):
        if m >= min_m:
            return cfg
    return None


def gemm_q(xq, xs, wq, ws, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """bf16 [M, N] = (xq * xs[:, None]) @ (wq * ws[:, None]).T, FP32 accumulation."""
    if GEMM == "prims":
        from flashinfer.gemm import fp8_linear

        if GROUP_M > 0 and not _GROUP_RASTER_ON:
            _prims_group_raster()

        cfg = _fp8t_config(wq.shape[0], xq.shape[0])
        if cfg is not None:
            return fp8_linear(xq, wq, xs, ws, out_dtype=torch.bfloat16, out=out, config=cfg)
        return fp8_linear(xq, wq, xs, ws, out_dtype=torch.bfloat16, out=out)
    y = torch._scaled_mm(
        xq, wq.t(), scale_a=xs.view(-1, 1), scale_b=ws.view(1, -1), out_dtype=torch.bfloat16
    )
    if out is not None:
        out.copy_(y)
        return out
    return y


def gemm(x: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
    xq, xs = quant_act(x)
    return gemm_q(xq, xs, wq, ws)


class Fp8dLinearMethod(UnquantizedLinearMethod):
    """UnquantizedLinearMethod (isinstance gates keep holding) whose apply takes the layer's FP8 copy for
    prefill-sized inputs. Layers without a copy, and smaller inputs, run the BF16 path unchanged."""

    def apply(self, layer, x, bias=None):
        fp8d = layer.__dict__.get("_q38_fp8d")
        if isinstance(x, tuple):
            # (e4m3 codes, per-token scales) from a producer with the quant fused (gdn_out_norm_quant)
            assert fp8d is not None and bias is None
            return gemm_q(x[0], x[1], *fp8d)
        if fp8d is not None and bias is None and rows_ok(x):
            _log_first_forward("linear", x.shape[0])
            return gemm(x, *fp8d)
        return super().apply(layer, x, bias)


def _attach_linear(linear, weight: Optional[torch.Tensor] = None) -> int:
    if type(linear.quant_method) is UnquantizedLinearMethod:
        linear.quant_method.__class__ = Fp8dLinearMethod
    assert isinstance(linear.quant_method, Fp8dLinearMethod), type(linear.quant_method)
    w = linear.weight if weight is None else weight
    linear._q38_fp8d = quantize_weight_amd_exact(w.data)
    return linear._q38_fp8d[0].numel()


def attach(model: torch.nn.Module) -> None:
    """After load: FP8 copies for every target-model GDN in_proj / out_proj and QSA qkv / index_qk / o_proj.
    The MTP draft layers stay BF16 (draft served as shipped)."""
    if not ENABLED:
        return
    from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet
    from sglang.srt.utils import logger

    nbytes, layers, by_k, gdn_norm = 0, 0, {}, None
    for module in model.modules():
        if getattr(module, "_q38_mtp_is_nextn", False) or getattr(module, "is_nextn", False):
            continue
        if isinstance(module, Qwen3_5GatedDeltaNet):
            assert module.attn_tp_size == 1, "FP8D supports attention TP1 only"
            gdn_norm = gdn_norm or (module.norm, module.num_v_heads)
            w = torch.cat([module.in_proj_qkvz.weight.data, module.in_proj_ba.weight.data], 0)
            module._q38_fp8d_inproj = quantize_weight_amd_exact(w)
            module._q38_fp8d_qkvz_width = module.in_proj_qkvz.weight.shape[0]
            assert module._q38_fp8d_qkvz_width % _SCALE_PAD == 0  # the split ba GEMM reads ws[w:] past its 96 rows
            nbytes += w.numel() + _attach_linear(module.out_proj)
            by_k.setdefault(w.shape[1], module._q38_fp8d_inproj)
            by_k.setdefault(module.out_proj._q38_fp8d[0].shape[1], module.out_proj._q38_fp8d)
            layers += 1
        elif getattr(module, "is_qsa", False) and hasattr(module, "qkv_proj"):
            nbytes += _attach_linear(module.qkv_proj)
            nbytes += _attach_linear(module.indexer.index_qk_proj)
            nbytes += _attach_linear(module.o_proj)
            layers += 1
    # Compile the GEMM and the quant JIT now, not inside the first prefill graph capture.
    for k, (wq, ws) in by_k.items():
        gemm(torch.zeros(MIN_ROWS, k, dtype=torch.bfloat16, device=wq.device), wq, ws)
    if gdn_norm is not None and (
        norm_quant_on() or "SGLANG_Q38_GDNP_NORM_QUANT" in os.environ.get("SGLANG_TRTL16_AB_ENV", "")
    ):
        from sglang.kernels.ops.attention.fla import gdn_gnorm_quant as gnq

        norm, heads = gdn_norm
        z = torch.zeros(MIN_ROWS, heads, norm.weight.numel(), dtype=torch.bfloat16, device=norm.weight.device)
        gnq.gated_rmsnorm_sigmoid_quant_fp8(z.view(-1, z.shape[-1]), norm.weight, z, norm.eps)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    logger.info(
        "Q38_FP8D attached layers=%d fp8_bytes=%.2f GB min_rows=%d gemm=%s inproj=%s",
        layers, nbytes / 1e9, MIN_ROWS, GEMM, INPROJ,
    )


def gdn_in_proj(gdn, hidden_states: torch.Tensor):
    """GDN (qkvz, ba) for a prefill-sized input: one activation quant, FP8 GEMM(s)."""
    wq, ws = gdn._q38_fp8d_inproj
    w = gdn._q38_fp8d_qkvz_width
    _log_first_forward("GDN in_proj", hidden_states.shape[0])
    xq, xs = quant_act(hidden_states)
    if INPROJ == "fused":
        out = gemm_q(xq, xs, wq, ws)
        return out[:, :w], out[:, w:]
    return gemm_q(xq, xs, wq[:w], ws[:w]), gemm_q(xq, xs, wq[w:], ws[w:])


def norm_quant_on() -> bool:
    """SGLANG_Q38_GDNP_NORM_QUANT=1 (default off; needs FP8D on and running): the GDN prefill gated RMSNorm writes
    out_proj's e4m3 codes and per-token scales itself (gdn_gnorm_quant), bit-identical to the norm, then quant_act.
    Read per call (prefill only), so the same-server A/B rig can flip it under prefill graph dual capture."""
    return (
        ENABLED
        and os.environ.get("SGLANG_Q38_GDNP_NORM_QUANT", "0") == "1"
        and os.environ.get("SGLANG_Q38_FP8D_RUN", "1") == "1"
    )


def gdn_out_norm_quant(gdn, x: torch.Tensor, z: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """(codes, scales) for gdn.out_proj = quant_act(gdn.norm(x, z)) in one launch, or None when out_proj would
    not take the FP8 path for these rows (x [T * H, 128], z the strided [T, H, 128] prefill view)."""
    norm = gdn.norm
    if (
        gdn.out_proj.__dict__.get("_q38_fp8d") is None
        or z.dim() != 3
        or z.shape[0] < MIN_ROWS
        or not (norm.activation == "sigmoid" and norm.norm_before_gate and norm.group_size is None)
        or norm.bias is not None
    ):
        return None
    from sglang.kernels.ops.attention.fla import gdn_gnorm_quant as gnq

    if not gnq.supported(x, norm.weight, z):
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing not in _GNQ_LOGGED:
        _GNQ_LOGGED.add(capturing)
        logger.info("Q38 GDNP fused gated RMSNorm + FP8 quant first call (%s): %d rows",
                    "captured into a CUDA graph" if capturing else "eager", z.shape[0])
    return gnq.gated_rmsnorm_sigmoid_quant_fp8(x, norm.weight, z, norm.eps)
