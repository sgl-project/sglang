"""Zero-host-sync GPU-conditional Tensor-Core exact fallback for ``fp8_indexer_exact_topk``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

from .fp8_indexer import FP8_INDEXER_NUM_HEADS, is_fp8_indexer_supported
from .topk_candidates import SUPPORTED_TOPK

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Persistent flat FP32 scratch (512 MiB = 128M floats -> 256 slots/batch at <=512K keys,
# 128 at 1M; up to 64 zero-sync UMMA batches cover all <=8,192 rows on Tensor Cores).
_FB_LOGITS_ELEMS = 128 * 1024 * 1024
_MAX_FB_SLOTS = 256
_FAST_TIE_CAP = 1024
_FB_LOGITS_SCRATCH: dict[int, torch.Tensor] = {}
_FB_AUX_SCRATCH: dict[
    int,
    tuple[
        int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ],
] = {}


def _fb_logits_scratch(device: torch.device, min_elems: int) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _FB_LOGITS_SCRATCH.get(dev_idx)
    need = max(_FB_LOGITS_ELEMS, min_elems)
    if buf is None or buf.numel() < need:
        buf = torch.empty((need,), dtype=torch.float32, device=device)
        _FB_LOGITS_SCRATCH[dev_idx] = buf
    return buf


def _fb_aux_scratch(
    device: torch.device, min_slots: int, topk: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Persistent self-cleaning auxiliary buffers for 8-CTA/row exact radix top-k."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    need_slots = max(_MAX_FB_SLOTS, min_slots)
    entry = _FB_AUX_SCRATCH.get(dev_idx)
    if entry is None or entry[0] < need_slots or entry[1] < topk:
        slots = max(need_slots, entry[0] if entry is not None else 0)
        cap_k = max(topk, entry[1] if entry is not None else 2048)
        g_hist12 = torch.zeros((slots * 4096,), dtype=torch.int32, device=device)
        g_meta = torch.zeros((slots * 4,), dtype=torch.int32, device=device)
        g_counters = torch.zeros((slots * 4,), dtype=torch.int32, device=device)
        g_ids = torch.empty((slots * cap_k,), dtype=torch.int32, device=device)
        g_ties = torch.empty((slots * _FAST_TIE_CAP,), dtype=torch.int64, device=device)
        entry = (slots, cap_k, g_hist12, g_meta, g_counters, g_ids, g_ties)
        _FB_AUX_SCRATCH[dev_idx] = entry
    return entry[2], entry[3], entry[4], entry[5], entry[6]


@cache_once
def _jit_fp8_indexer_exact_fallback_module(num_heads: int, topk: int) -> Module:
    if not is_fp8_indexer_supported():
        raise RuntimeError("fp8_indexer_exact_fallback requires CUDA SM100")
    if num_heads not in FP8_INDEXER_NUM_HEADS:
        raise RuntimeError(
            f"num_heads must be one of {FP8_INDEXER_NUM_HEADS}, got {num_heads}"
        )
    if topk not in SUPPORTED_TOPK:
        raise RuntimeError(f"topk must be one of {SUPPORTED_TOPK}, got {topk}")
    args = make_cpp_args(num_heads, topk)
    return load_jit(
        "dsa_prefill_fp8_indexer_exact_fallback_v2",
        *args,
        cuda_files=["dsa/litetopk_prefill/fp8_indexer_exact_fallback.cuh"],
        cuda_wrappers=[("run", f"Fp8IndexerExactFallbackKernel<{args}>::run")],
    )


def compute_eff_slots(rows: int, num_keys: int, max_slots: Optional[int] = None) -> int:
    """UMMA fallback slots per zero-sync batch fitting the persistent logits scratch."""
    if rows <= 0 or num_keys <= 0:
        return 0
    if max_slots is None:
        return min(rows, _MAX_FB_SLOTS, max(1, _FB_LOGITS_ELEMS // num_keys))
    return min(rows, max(0, int(max_slots)))


def fp8_indexer_exact_fallback(
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    kv_fp8: torch.Tensor,
    kv_scale: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    bad_rows: torch.Tensor,
    bad_count: torch.Tensor,
    out: torch.Tensor,
    *,
    out_offsets: Optional[torch.Tensor] = None,
    max_slots: Optional[int] = None,
) -> None:
    """Zero-host-sync GPU-conditional exact top-k recomputation for flagged rows."""
    rows, num_heads = q_fp8.shape[:2]
    num_keys = kv_fp8.shape[0]
    topk = out.shape[1]
    if rows == 0 or num_keys == 0:
        return
    eff_slots = compute_eff_slots(rows, num_keys, max_slots=max_slots)
    fb_logits = _fb_logits_scratch(q_fp8.device, max(1, eff_slots * num_keys))
    g_hist12, g_meta, g_counters, g_ids, g_ties = _fb_aux_scratch(
        q_fp8.device, max(1, eff_slots), topk
    )
    module = _jit_fp8_indexer_exact_fallback_module(num_heads, topk)
    module.run(
        q_fp8,
        weights,
        kv_fp8,
        kv_scale,
        ks,
        ke,
        out_offsets,
        bad_rows,
        bad_count,
        fb_logits,
        g_hist12,
        g_meta,
        g_counters,
        g_ids,
        g_ties,
        out,
        eff_slots,
    )
