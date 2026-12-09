"""SM103 BF16 decode GEMM dispatch and CTA-capped shared-expert GEMM routing.

Provides pure-BF16 (FP32 accumulation, single BF16 rounding) SM103 dispatch for
small-M decode projections and CTA-capped cluster split-K routing for shared-expert
GEMMs executed concurrently with routed MoE.

All paths are opt-in and default-off via ``sglang.srt.environ.envs``:
  - ``SGLANG_SM103_BF16_DECODE_GEMM=1``: Enable SM103 BF16 decode GEMM dispatch
    for M <= 64 (and M = 65..128 when ``SGLANG_SM103_BF16_DECODE_GEMM_EXTENDED_M``
    is enabled) across FlashInfer direct / warp split-K / cluster split-K / TGV
    CuteDSL kernels.
  - ``SGLANG_SM103_BF16_DECODE_GEMM_EXTENDED_M=0``: Optional kill-switch for the
    M = 65..128 table when ``SGLANG_SM103_BF16_DECODE_GEMM=1``.
  - ``SGLANG_SM103_SHARED_EXPERT_CTA_CAP=1``: Route shared-expert BF16 GEMMs
    through CTA-capped cluster split-K (32/48/64 CTAs) with contiguity, 32-byte
    alignment, and tactic-validation guards so aux-stream shared experts do not
    starve concurrent routed MoE kernels.
  - ``SGLANG_SM103_SHARED_EXPERT_CTA_CAP_SPLIT``: Optional positive integer
    override for the K=6144 gate_up split-K factor (CTAs = (N // mma_m) * split_k).
"""

from __future__ import annotations

import functools
import logging
from typing import Any, Optional, Tuple

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Entry format: (backend, tactic, pdl) or None (fall back to stock/cuBLAS).
# Backends:
#   - "fi_direct": FlashInfer dense_bf16_gemm_direct.DirectTactic(*tactic)
#   - "fi_warp":   FlashInfer dense_bf16_gemm_warp_splitk.WarpSplitKTactic(*tactic)
#   - "fi_splitk": FlashInfer dense_bf16_gemm_sm100_splitk.SplitKTactic(*tactic)
#   - "fi_tgv":    FlashInfer tgv_gemm_cute_ext (or SGLang cutedsl_bf16_gemm) tactic id
Entry = Optional[Tuple[str, Any, bool]]

# SM103 BF16 decode dispatch table (M = 1..64).
# Each bucket key M serves (prev_M + 1)..M.
_SM103_DECODE_TABLE: dict[tuple[int, int], dict[int, Entry]] = {
    # Indexer wk + weights_proj (TP1 / TP4)
    (160, 6144): {
        8: ("fi_direct", (192, 1, 8), True),
        16: ("fi_direct", (192, 2, 8), True),
        32: ("fi_warp", (16, 8, 256, 16, 2), True),
        48: None,
        64: None,
    },
    # fused_qkv_a (TP1 / TP4)
    (2624, 6144): {
        8: ("fi_warp", (32, 8, 256, 10, 2), True),
        16: ("fi_warp", (32, 16, 256, 9, 2), True),
        32: ("fi_splitk", (64, 32, 3, 8), True),
        48: ("fi_tgv", 18, True),
        64: ("fi_tgv", 21, True),
    },
    # fused qkv_a + indexer wk + weights_proj
    (2784, 6144): {
        8: ("fi_warp", (32, 8, 256, 11, 2), True),
        16: ("fi_warp", (32, 16, 256, 9, 2), True),
        32: ("fi_splitk", (64, 32, 3, 8), True),
        48: ("fi_tgv", 18, True),
        64: ("fi_tgv", 21, True),
    },
    # q_b_proj TP4 / indexer wq_b
    (4096, 2048): {
        8: ("fi_warp", (32, 8, 256, 8, 2), True),
        16: ("fi_warp", (32, 16, 256, 7, 2), True),
        32: ("fi_warp", (32, 16, 128, 7, 2), True),
        48: ("fi_tgv", 21, True),
        64: ("fi_tgv", 21, True),
    },
    # o_proj TP4
    (6144, 4096): {
        8: ("fi_warp", (16, 8, 256, 6, 2), True),
        16: ("fi_warp", (32, 16, 128, 8, 2), True),
        32: ("fi_tgv", 21, True),
        48: ("fi_tgv", 23, True),
        64: ("fi_tgv", 23, True),
    },
    # Dense MLP down + draft eh_proj
    (6144, 12288): {
        8: ("fi_warp", (16, 8, 256, 6, 2), True),
        16: ("fi_tgv", 18, True),
        32: ("fi_tgv", 21, True),
        48: ("fi_tgv", 23, True),
        64: ("fi_tgv", 23, True),
    },
    # o_proj TP1 (target + draft)
    (6144, 16384): {
        8: ("fi_splitk", (128, 8, 2, 6), True),
        16: ("fi_splitk", (64, 16, 2, 5), True),
        32: ("fi_tgv", 21, True),
        48: ("fi_tgv", 23, True),
        64: ("fi_tgv", 23, True),
    },
    # Fused q_b + wq_b TP4 / q_b TP2
    (8192, 2048): {
        16: ("fi_warp", (32, 16, 128, 7, 1), True),
        32: None,
        48: ("fi_tgv", 23, True),
        64: ("fi_tgv", 23, True),
    },
    # q_b_proj TP1
    (16384, 2048): {
        8: ("fi_warp", (32, 8, 128, 5, 1), True),
        16: ("fi_warp", (32, 16, 128, 3, 2), True),
        32: None,
        48: None,
        64: None,
    },
    # Fused q_b + wq_b TP1
    (20480, 2048): {
        8: ("fi_warp", (32, 8, 256, 2, 1), True),
        16: None,
        32: None,
        48: None,
        64: None,
    },
}

# Extended M = 65..128 table for TP4 MLA projections at medium batch sizes.
_SM103_DECODE_TABLE_EXT: dict[tuple[int, int], dict[int, Entry]] = {
    # (4096, 2048) and (8192, 2048) remain on cuBLAS at M > 64.
    (6144, 4096): {128: ("fi_tgv", 24, True)},  # o_proj TP4
}

# CTA-capped shared-expert GEMM plan: (N, K) -> (mma_m, split_k).
# CTA count = (N // mma_m) * split_k:
#   (4096, 6144) TP1 gate_up : 32 CTAs
#   (6144, 2048) TP1 down    : 48 CTAs
#   (1024, 6144) TP4 gate_up : 64 CTAs (overridable via SGLANG_SM103_SHARED_EXPERT_CTA_CAP_SPLIT)
#   (6144,  512) TP4 down    : 48 CTAs
_SHARED_CAP: dict[tuple[int, int], tuple[int, int]] = {
    (4096, 6144): (128, 1),
    (6144, 2048): (128, 1),
    (1024, 6144): (64, 4),
    (6144, 512): (128, 1),
}

_SHARED_MAX_STAGES = 6
_SHARED_MAX_M = 64
_DECODE_EXT_MAX_M = 128

# Runtime caches (per-device SM103 capability and validated dispatch plans).
_SM103_CACHE: dict[int, bool] = {}
_VALIDATED_DECODE_CACHE: dict[tuple[int, int, int, int, bool], Entry] = {}
_VALIDATED_SHARED_CACHE: dict[
    tuple[int, int, int, int, Optional[int]], Optional[tuple[Any, Any]]
] = {}
_LOGGED_KEYS: set[str] = set()


def decode_gemm_enabled() -> bool:
    return envs.SGLANG_SM103_BF16_DECODE_GEMM.get()


def decode_gemm_extended_m_enabled() -> bool:
    return (
        decode_gemm_enabled()
        and envs.SGLANG_SM103_BF16_DECODE_GEMM_EXTENDED_M.get()
    )


def shared_expert_cta_cap_enabled() -> bool:
    return envs.SGLANG_SM103_SHARED_EXPERT_CTA_CAP.get()


def shared_expert_cta_cap_split_override() -> Optional[int]:
    val = envs.SGLANG_SM103_SHARED_EXPERT_CTA_CAP_SPLIT.get()
    return val if val > 0 else None


def shared_cap_ctas(n: int, mma_m: int, split_k: int) -> int:
    """Return total CTA count launched by a CTA-capped shared-expert plan."""
    return (n // mma_m) * split_k


def lookup_decode_entry(
    m: int,
    n: int,
    k: int,
    *,
    include_extended_m: bool = True,
) -> Entry:
    """Pure-Python table lookup for SM103 BF16 decode GEMM dispatch (M in 1..128)."""
    if m <= 0:
        return None
    rows = _SM103_DECODE_TABLE.get((n, k))
    if rows is None:
        if not include_extended_m:
            return None
        ext = _SM103_DECODE_TABLE_EXT.get((n, k))
        if ext is None:
            return None
        merged = ext
    else:
        if include_extended_m and (n, k) in _SM103_DECODE_TABLE_EXT:
            merged = {**rows, **_SM103_DECODE_TABLE_EXT[(n, k)]}
        else:
            merged = rows
    for bucket in sorted(merged):
        if m <= bucket:
            return merged[bucket]
    return None


def lookup_shared_cap(
    m: int,
    n: int,
    k: int,
    *,
    split_override: Optional[int] = None,
    supported_mma_n: Tuple[int, ...] = (8, 16, 32, 48, 64),
) -> Optional[Tuple[int, int, int, int]]:
    """Pure-Python lookup for CTA-capped shared-expert GEMM plan.

    Returns ``(mma_m, mma_n, split_k, max_k_stages)`` or ``None``.
    """
    if m <= 0 or m > _SHARED_MAX_M:
        return None
    cap = _SHARED_CAP.get((n, k))
    if cap is None:
        return None
    mma_m, split_k = cap
    if split_override is not None and split_override > 0 and k == 6144:
        split_k = split_override
    if k % 128 != 0 or (k // 128) % split_k != 0:
        return None
    mma_n = next((t for t in sorted(supported_mma_n) if t >= m), None)
    if mma_n is None:
        return None
    k_stages = min(_SHARED_MAX_STAGES, max(1, (k // 128) // split_k))
    return (mma_m, mma_n, split_k, k_stages)


def is_sm103_device(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _SM103_CACHE.get(idx)
    if cached is not None:
        return cached
    try:
        cap = torch.cuda.get_device_capability(idx)
        ok = cap == (10, 3)
    except Exception:
        ok = False
    _SM103_CACHE[idx] = ok
    return ok


@functools.lru_cache(maxsize=1)
def _load_kernels() -> dict[str, Any]:
    """Load FlashInfer BF16 decode GEMM kernels with SGLang fallbacks."""
    mods: dict[str, Any] = {
        "splitk": None,
        "warp": None,
        "direct": None,
        "tgv": None,
        "sgl_tgv": None,
    }
    try:
        from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as fi_splitk

        mods["splitk"] = fi_splitk
    except Exception:
        try:
            from sglang.kernels.ops.gemm import (
                dense_bf16_gemm_sm100_splitk_epilogue as sgl_splitk,
            )

            mods["splitk"] = sgl_splitk
        except Exception:
            pass

    try:
        from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as fi_warp

        mods["warp"] = fi_warp
    except Exception:
        try:
            from sglang.kernels.ops.gemm import (
                dense_bf16_gemm_warp_splitk as sgl_warp,
            )

            mods["warp"] = sgl_warp
        except Exception:
            pass

    try:
        from flashinfer.gemm.kernels import dense_bf16_gemm_direct as fi_direct

        mods["direct"] = fi_direct
    except Exception:
        pass

    try:
        from flashinfer.gemm.kernels import tgv_gemm_cute_ext as fi_tgv

        mods["tgv"] = fi_tgv
    except Exception:
        pass

    try:
        from sglang.kernels.ops.gemm import cutedsl_bf16_gemm as sgl_tgv

        mods["sgl_tgv"] = sgl_tgv
    except Exception:
        pass

    return mods


def _validate_decode_entry(entry: Entry, m: int, n: int, k: int) -> Entry:
    if entry is None:
        return None
    mods = _load_kernels()
    backend, tactic, pdl = entry
    try:
        if backend == "fi_splitk":
            mod = mods["splitk"]
            if mod is None:
                return None
            mod.validate_tactic(mod.SplitKTactic(*tactic), m, n, k)
            return entry
        if backend == "fi_warp":
            mod = mods["warp"]
            if mod is None:
                return None
            mod.validate_tactic(mod.WarpSplitKTactic(*tactic), m, n, k)
            return entry
        if backend == "fi_direct":
            mod = mods["direct"]
            if mod is None:
                return None
            mod.validate_tactic(mod.DirectTactic(*tactic), m, n, k)
            return entry
        if backend == "fi_tgv":
            tid = int(tactic)
            fi_tgv = mods["tgv"]
            if fi_tgv is not None:
                limit = getattr(fi_tgv, "_TGV_CUTE_EXT_FIRST_SM107_TACTIC", 128)
                if 0 <= tid < limit:
                    return ("fi_tgv", tid, pdl)
            sgl_tgv = mods["sgl_tgv"]
            if sgl_tgv is not None:
                configs = getattr(sgl_tgv, "_TGV_CUTE_EXT_TACTIC_CONFIGS", None)
                if configs is None or 0 <= tid < len(configs):
                    return ("sgl_tgv", tid, pdl)
            return None
    except (TypeError, ValueError, AttributeError):
        return None
    return None


def _resolve_decode_entry(
    dev_idx: int, m: int, n: int, k: int, include_extended_m: bool
) -> Entry:
    key = (dev_idx, m, n, k, include_extended_m)
    if key in _VALIDATED_DECODE_CACHE:
        return _VALIDATED_DECODE_CACHE[key]
    raw = lookup_decode_entry(m, n, k, include_extended_m=include_extended_m)
    validated = _validate_decode_entry(raw, m, n, k)
    _VALIDATED_DECODE_CACHE[key] = validated
    return validated


def _resolve_shared_cap_tactic(
    dev_idx: int, m: int, n: int, k: int, split_override: Optional[int]
) -> Optional[tuple[Any, Any]]:
    key = (dev_idx, m, n, k, split_override)
    if key in _VALIDATED_SHARED_CACHE:
        return _VALIDATED_SHARED_CACHE[key]
    mod = _load_kernels().get("splitk")
    if mod is None:
        _VALIDATED_SHARED_CACHE[key] = None
        return None
    supported_mma_n = tuple(getattr(mod, "_SUPPORTED_MMA_N", (8, 16, 32)))
    cfg = lookup_shared_cap(
        m, n, k, split_override=split_override, supported_mma_n=supported_mma_n
    )
    if cfg is None:
        _VALIDATED_SHARED_CACHE[key] = None
        return None
    mma_m, mma_n, split_k, k_stages = cfg
    try:
        smem_fn = getattr(mod, "_smem_capacity_bytes", None)
        smem_cap = (
            smem_fn(dev_idx)
            if callable(smem_fn)
            else getattr(mod, "_SMEM_CAPACITY_BYTES", 227 * 1024)
        )
        max_stages_fn = getattr(mod, "_max_ab_stages_for", None)
        if callable(max_stages_fn):
            probe = mod.SplitKTactic(mma_m, mma_n, split_k, 1)
            stages = min(k_stages, max_stages_fn(probe, smem_cap))
        else:
            stages = k_stages
        min_stages = getattr(mod, "_MIN_AB_STAGES", 2)
        if stages < min_stages:
            _VALIDATED_SHARED_CACHE[key] = None
            return None
        tactic = mod.SplitKTactic(mma_m, mma_n, split_k, stages)
        mod.validate_tactic(tactic, m, n, k)
        res = (mod, tactic)
    except Exception:
        res = None
    _VALIDATED_SHARED_CACHE[key] = res
    return res


def _check_tensor_guards(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> Optional[tuple[torch.Tensor, int, int, int]]:
    """Strict safety guards preventing illegal-address errors on TMA/split-K loads."""
    if bias is not None:
        return None
    if not (x.is_cuda and weight.is_cuda):
        return None
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    if weight.ndim != 2 or x.ndim < 2:
        return None
    if not (x.is_contiguous() and weight.is_contiguous()):
        return None
    if (x.data_ptr() & 31) != 0 or (weight.data_ptr() & 31) != 0:
        return None
    k = weight.shape[1]
    if x.shape[-1] != k:
        return None
    m = x.numel() // k
    if m <= 0 or m > _DECODE_EXT_MAX_M:
        return None
    n = weight.shape[0]
    x_2d = x.view(m, k)
    return x_2d, m, n, k


def _run_entry(
    entry: Tuple[str, Any, bool],
    x_2d: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    mods = _load_kernels()
    backend, tactic, pdl = entry
    m, _ = x_2d.shape
    n = weight.shape[0]
    if backend == "sgl_tgv":
        return mods["sgl_tgv"].cutedsl_bf16_gemm(x_2d, weight, None, tactic=int(tactic))
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x_2d.device)
    b = weight.t()
    if backend == "fi_splitk":
        mod = mods["splitk"]
        mod.run_splitk_dense(x_2d, b, None, out, pdl, mod.SplitKTactic(*tactic))
    elif backend == "fi_warp":
        mod = mods["warp"]
        mod.run_warp_splitk_dense(x_2d, b, out, pdl, mod.WarpSplitKTactic(*tactic))
    elif backend == "fi_direct":
        mod = mods["direct"]
        mod.run_direct_dense(x_2d, b, out, pdl, mod.DirectTactic(*tactic))
    elif backend == "fi_tgv":
        mods["tgv"].run_tgv_cute_ext(x_2d, b, None, out, pdl, int(tactic))
    else:
        raise ValueError(f"unknown sm103_bf16_decode_gemm backend: {backend}")
    return out


def _log_once(key: str, msg: str, *args: Any) -> None:
    if key not in _LOGGED_KEYS:
        _LOGGED_KEYS.add(key)
        logger.info(msg, *args)


def try_sm103_bf16_decode_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    addend: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Attempt SM103 BF16 decode GEMM or CTA-capped shared-expert dispatch.

    Returns the output tensor (matching ``x.shape[:-1] + (weight.shape[0],)``) if
    handled, or ``None`` to fall back cleanly to the default dispatch path.
    """
    ext_on = decode_gemm_enabled()
    sh_on = shared_expert_cta_cap_enabled()
    if not ext_on and not sh_on:
        return None
    checked = _check_tensor_guards(x, weight, bias)
    if checked is None:
        return None
    x_2d, m, n, k = checked
    if not is_sm103_device(x_2d.device):
        return None
    dev_idx = (
        x_2d.device.index
        if x_2d.device.index is not None
        else torch.cuda.current_device()
    )

    # 1. CTA-capped shared-expert GEMM takes priority on its configured shapes so
    #    aux-stream shared-expert launches do not saturate SMs against routed MoE.
    if sh_on and (n, k) in _SHARED_CAP and m <= _SHARED_MAX_M:
        resolved = _resolve_shared_cap_tactic(
            dev_idx, m, n, k, shared_expert_cta_cap_split_override()
        )
        if resolved is not None:
            mod, tactic = resolved
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x_2d.device)
            mod.run_splitk_dense(x_2d, weight.t(), None, out, True, tactic)
            _log_once(
                f"shcap_{n}_{k}_{tactic}",
                "sm103_bf16_decode_gemm: CTA-capped shared expert engaged for "
                "(%d,%d) m=%d tactic=%s (%d CTAs)",
                n,
                k,
                m,
                tactic,
                shared_cap_ctas(n, tactic.mma_m, tactic.split_k),
            )
            out = out.view(*x.shape[:-1], n)
            return out if addend is None else out.add_(addend)

    # 2. SM103 BF16 decode dispatch table (M <= 64, and optionally M = 65..128).
    if ext_on:
        include_extended_m = decode_gemm_extended_m_enabled()
        entry = _resolve_decode_entry(dev_idx, m, n, k, include_extended_m)
        if entry is not None:
            out = _run_entry(entry, x_2d, weight)
            _log_once(
                f"ext_{n}_{k}_{entry[0]}_{entry[1]}",
                "sm103_bf16_decode_gemm: engaged %s tactic=%s for (%d,%d) m=%d",
                entry[0],
                entry[1],
                n,
                k,
                m,
            )
            out = out.view(*x.shape[:-1], n)
            return out if addend is None else out.add_(addend)

    return None
