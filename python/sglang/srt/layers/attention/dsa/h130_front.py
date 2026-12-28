"""H130: the DSA verify-layer front chain (boundary end -> logits start), bit-exact schedule changes.

SGLANG_OPT_DSA_KPOOL_WRITE_ONE_LAUNCH=1  the k-pool tail write + compress (Triton _kpool_write_tail_and_maybe_compress_par_kernel) as one
                         CUDA launch with PDL behind the k LayerNorm (h130_kpool.cu). Bit-identical to the Triton kernel:
                         a self-check against it runs at the first eager call; on any mismatch the Triton kernel stays.
SGLANG_OPT_DSA_TOPK_METADATA_ONCE_PER_FORWARD=1   the q-independent top-k / paged-MQA metadata (_h26_topk_meta) is built once per forward (first DSA
                         layer) and reused by the later layers: its inputs are the forward's shared metadata only.
SGLANG_OPT_DSA_INDEXER_K_CHAIN_AFTER_FUSED_A=1 the prelaunched k chain (H89 KG GEMM -> k LayerNorm -> k-pool write) is forked after fused_a and
                         captured after the IQ kernel, so its 256-CTA GEMM no longer shares the SMs with fused_a.
"""

import logging
import os

import torch

logger = logging.getLogger(__name__)


def _on(name: str) -> bool:
    return os.environ.get(name, "0").strip() not in ("", "0")


KPOOL = _on("SGLANG_OPT_DSA_KPOOL_WRITE_ONE_LAUNCH")
META = _on("SGLANG_OPT_DSA_TOPK_METADATA_ONCE_PER_FORWARD")
KAFTER = _on("SGLANG_OPT_DSA_INDEXER_K_CHAIN_AFTER_FUSED_A")
# KAFTER=2: the KG GEMM after fused_a runs on FlashInfer warp split-K with KG_STAGES ring stages (16 CTAs, small SMEM)
# so it co-runs with the IQ kernel instead of waiting for its SMs (accumulation order differs from the direct GEMM: Q2)
KAFTER_MODE = int(os.environ.get("SGLANG_OPT_DSA_INDEXER_K_CHAIN_AFTER_FUSED_A", "0") or 0) if KAFTER else 0
KG_STAGES = int(os.environ.get("SGLANG_OPT_DSA_INDEXER_FUSED_K_GATE_GEMM_STAGES", "3") or 3)
_PDL = os.environ.get("SGLANG_OPT_DSA_KPOOL_WRITE_ONE_LAUNCH_PDL", "1").strip() not in ("", "0")
_EXT = {}
_STATE = {"checked": None}


def _ext(v: int):
    """Build variant v: bit 0 = H130_ACC_FMA, bit 1 = H130_EX2_FTZ."""
    if v in _EXT:
        return _EXT[v]
    try:
        from torch.utils.cpp_extension import load

        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "h130_kpool.cu")
        bdir = os.path.join(os.environ.get("SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ_BUILD_DIR", "/tmp/sglang_h89_iq"), f"h130kp{v}")
        os.makedirs(bdir, exist_ok=True)
        _EXT[v] = load(
            name=f"h130_kpool_{v}",
            sources=[src],
            extra_cuda_cflags=[
                "-O3", "-gencode=arch=compute_103a,code=sm_103a", f"-DH130_ACC_FMA={v & 1}", f"-DH130_EX2_FTZ={v >> 1}",
            ],
            build_directory=bdir,
            verbose=False,
        )
    except Exception as e:  # pragma: no cover
        logger.warning("H130 kpool kernel unavailable: %r", e)
        _EXT[v] = None
    return _EXT[v]


def _launch(ext, a, pdl=True):
    ext.kpool(
        a["key"], a["score"], a["tail_k"], a["tail_score"], a["ape"], a["req"], a["write_start"], a["tail_start"],
        a["write_loc"], a["out_cache_loc"], a["eff_n"], a["buf_fp8"], a["buf_fp32"], a["N"], a["pool"], a["page"],
        a["buf_numel"], a["s_off"], a["round_scale"], a["max_closed"], pdl,
    )


def _synthetic_cases(a):
    """Random inputs shaped like the served call (every write_start phase mod POOL, padded rows), on fresh buffers."""
    dev = a["key"].device
    N, pool = a["N"], a["pool"]
    g = torch.Generator(device=dev)
    g.manual_seed(130)
    cases = []
    for ws in range(0, 2 * pool + 1):
        c = dict(a)
        c["key"] = (torch.randn(a["key"].shape, generator=g, device=dev) * 2).to(a["key"].dtype)
        c["score"] = (torch.randn(a["score"].shape, generator=g, device=dev) * 3).to(a["score"].dtype)
        c["tail_k"] = (torch.randn(a["tail_k"].shape, generator=g, device=dev)).to(a["tail_k"].dtype)
        c["tail_score"] = (torch.randn(a["tail_score"].shape, generator=g, device=dev) * 3).to(a["tail_score"].dtype)
        bs = a["req"].shape[0]
        c["req"] = torch.zeros_like(a["req"])
        c["write_start"] = torch.full_like(a["write_start"], 3 * pool + ws)
        c["tail_start"] = torch.full_like(a["tail_start"], (3 * pool + ws) // pool * pool)
        c["out_cache_loc"] = torch.ones_like(a["out_cache_loc"])
        nloc = a["write_loc"].numel()
        c["write_loc"] = (torch.arange(nloc, device=dev, dtype=a["write_loc"].dtype) * 3 + 5).view_as(a["write_loc"])
        if a["eff_n"] is not None:
            c["eff_n"] = torch.full_like(a["eff_n"], max(1, N - (ws % 3)))
        npages = int(c["write_loc"].max().item()) // a["page"] + 1
        c["buf_fp8"] = torch.zeros((npages, a["buf_numel"]), dtype=torch.float8_e4m3fn, device=dev)
        c["buf_fp32"] = c["buf_fp8"].view(torch.uint8).view(torch.float32)
        c["req"] = c["req"][:bs]
        cases.append(c)
    return cases


def _check(triton_fn, a) -> int:
    """Return the build variant whose outputs equal Triton's bit for bit on synthetic cases, or -1."""
    for acc_fma in (0, 1, 2, 3):
        ext = _ext(acc_fma)
        if ext is None:
            continue
        ok = True
        for c in _synthetic_cases(a):
            ref = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in c.items()}
            ref["buf_fp32"] = ref["buf_fp8"].view(torch.uint8).view(torch.float32)
            out = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in c.items()}
            out["buf_fp32"] = out["buf_fp8"].view(torch.uint8).view(torch.float32)
            triton_fn(ref)
            _launch(ext, out, pdl=False)
            torch.cuda.synchronize()
            for k in ("tail_k", "tail_score", "buf_fp8"):
                if not torch.equal(ref[k].view(torch.uint8), out[k].view(torch.uint8)):
                    ok = False
                    break
            if not ok:
                break
        logger.info("H130 kpool self-check build %d: %s", acc_fma, "bit-identical" if ok else "MISMATCH")
        if ok:
            return acc_fma
    return -1


def kpool_usable(a) -> bool:
    if not KPOOL:
        return False
    if not 1 <= int(a["N"]) <= 16:
        return False
    if a["preshuffle"] or a["pool"] not in (1, 2, 4, 8, 16) or a["key"].shape[1] != 128 or a["key"].stride(1) != 1:
        return False
    if a["score"].stride(1) != 1 or a["tail_k"].stride(2) != 1 or a["tail_score"].stride() != a["tail_k"].stride():
        return False
    return True


def kpool_run(triton_fn, a) -> bool:
    """Run the CUDA k-pool write if it is checked bit-identical; returns False to let the caller run Triton."""
    if not kpool_usable(a):
        return False
    if _STATE["checked"] is None:
        if torch.cuda.is_current_stream_capturing():
            return False  # the check needs eager launches; the warmup forwards before capture run it
        try:
            _STATE["checked"] = _check(triton_fn, a)
        except Exception as e:  # pragma: no cover
            logger.warning("H130 kpool self-check failed to run: %r", e)
            _STATE["checked"] = -1
        if _STATE["checked"] < 0:
            logger.warning("H130 kpool: no bit-identical build, Triton kept")
    if _STATE["checked"] < 0:
        return False
    _launch(_EXT[_STATE["checked"]], a, pdl=_PDL)
    return True


# ---- META: per-forward cache of the q-independent top-k / MQA metadata ----
# Keyed on the forward's shared attention metadata object (DSAIndexerMetadata is rebuilt per layer, its attn_metadata
# is the backend's forward_metadata) and the forward batch; an entry is reused only by a later (higher) layer id, so
# the first DSA layer of every forward / capture rebuilds it.
# H143 XMETA (SGLANG_OPT_DSA_DRAFT_EXTEND_EARLY_TOPK_METADATA=1): the draft model's forward builds this metadata on the meta stream at its
# start (before eh_proj and the attention front) in draft extend; the indexer takes it in place of building it at the
# indexer start. Same calls, same inputs (the forward's shared metadata): bitwise; only the schedule moves.
XMETA = _on("SGLANG_OPT_DSA_DRAFT_EXTEND_EARLY_TOPK_METADATA")
XMETA_MODE = int(os.environ.get("SGLANG_OPT_DSA_DRAFT_EXTEND_EARLY_TOPK_METADATA", "0") or 0) if XMETA else 0


def xmeta_record_stream(x, stream) -> None:
    """Eager steps: keep the early-built tensors (allocated on the fork stream) alive for the consumer stream."""
    if isinstance(x, torch.Tensor):
        x.record_stream(stream)
    elif isinstance(x, dict):
        for v in x.values():
            xmeta_record_stream(v, stream)
    elif isinstance(x, (list, tuple)):
        for v in x:
            xmeta_record_stream(v, stream)


XMETA_CHECK = _on("SGLANG_OPT_DSA_DRAFT_EXTEND_EARLY_TOPK_METADATA_CHECK")
_XCHK = {"n": 0, "bad": 0}


def _same(a, b) -> bool:
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.shape == b.shape and \
            a.dtype == b.dtype and bool(torch.equal(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b if not hasattr(a, "__dict__") else type(a) is type(b)


def xmeta_check(early: dict, inline: dict) -> None:
    """Eager-call self-check: the early-built metadata equals the indexer-start build, tensor for tensor."""
    _XCHK["n"] += 1
    if not _same(early, inline):
        _XCHK["bad"] += 1
        logger.warning("H143 XMETA check MISMATCH (%d of %d)", _XCHK["bad"], _XCHK["n"])
    if _XCHK["n"] in (1, 10, 50, 200) or (_XCHK["bad"] and _XCHK["bad"] < 3):
        logger.info("H143 XMETA check: %d equal of %d eager calls", _XCHK["n"] - _XCHK["bad"], _XCHK["n"])


def xmeta_put(metadata, forward_batch, pre: dict, ev) -> None:
    am = getattr(metadata, "attn_metadata", None)
    if am is not None:
        object.__setattr__(am, "_h143x_meta", (id(forward_batch), pre, ev))


def xmeta_take(metadata, forward_batch):
    """(pre, event) posted by xmeta_put for this forward, consumed once; else None."""
    am = getattr(metadata, "attn_metadata", None)
    c = am.__dict__.get("_h143x_meta") if am is not None and hasattr(am, "__dict__") else None
    if c is None or c[0] != id(forward_batch):
        return None
    object.__setattr__(am, "_h143x_meta", None)
    return c[1], c[2]


def meta_get(metadata, forward_batch, layer_id: int):
    if not META:
        return None
    am = getattr(metadata, "attn_metadata", None)
    c = am.__dict__.get("_h130_meta") if am is not None and hasattr(am, "__dict__") else None
    if c is None or c[0] >= layer_id or c[1] != id(forward_batch):
        return None
    return c[2], c[3]


def meta_put(metadata, forward_batch, layer_id: int, pre: dict, ev) -> None:
    if not META:
        return
    am = getattr(metadata, "attn_metadata", None)
    if am is None:
        return
    # attn_metadata is a frozen dataclass (as dsa_indexer_hip's _fp4_logits_plans cache does)
    object.__setattr__(am, "_h130_meta", (layer_id, id(forward_batch), pre, ev))
