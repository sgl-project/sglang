"""H27 per-step glue fusions for the EAGLE topk-1 decode step (opt-in, bitwise identical).

Each switch replaces a chain of small launches or copy-engine transfers with fewer launches that
write the same bytes to the same places:

* ``SGLANG_OPT_DSA_DRAFT_SIBLING_METADATA_FUSED_COPY``: the draft multi-step DSA backend's replay metadata for steps 2..K-1
  (one fused base copy plus ~10 small copies per sibling, i.e. ~11 CUDA-graph memcpy nodes each) become
  one ``fused_metadata_copy_multi`` launch per three siblings plus one ``try_small_copy`` launch.
* ``SGLANG_OPT_SPEC_HOST_INTS_AS_KERNEL_ARGS``: host-list uploads on the decode prelude (the KV-length pair of
  ``eagle_prepare_for_decode``, the mamba track positions) travel as kernel arguments instead of
  copy-engine H2D transfers; the mamba slot gather is one kernel.
* ``SGLANG_OPT_SPEC_DRAFT_GLUE_CHECK``: on eager (non-captured) calls, run the original path too and compare every
  destination byte (diagnostic; slow).
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


def _on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


SIBLING_COPY = _on("SGLANG_OPT_DSA_DRAFT_SIBLING_METADATA_FUSED_COPY")
HOST_INTS = _on("SGLANG_OPT_SPEC_HOST_INTS_AS_KERNEL_ARGS")
CHECK = _on("SGLANG_OPT_SPEC_DRAFT_GLUE_CHECK")

_logged = set()
_check_stats = {"checked": 0, "mismatch": 0}


def _log_once(key: str, msg: str, *args) -> None:
    if key not in _logged:
        _logged.add(key)
        logger.info("H27 glue: " + msg, *args)


def _capturing() -> bool:
    return torch.cuda.is_current_stream_capturing()


# --------------------------------------------------------------------------------------------
# Sibling replay metadata (draft decode steps 2..K-1)
# --------------------------------------------------------------------------------------------


def _derived_pairs(backend, metadata, src_metadata, bs) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """The (dst, src) copies ``_copy_replay_metadata_from_sibling`` issues after the base copy,
    in its order. Mirrors dsa_metadata_manager.py exactly (CUDA, decode)."""
    pairs = []
    if metadata.paged_mqa_schedule_metadata is not None:
        pairs.append((metadata.paged_mqa_schedule_metadata, src_metadata.paged_mqa_schedule_metadata))
    if metadata.topk_v2_plan is not None:
        pairs.append((metadata.topk_v2_plan, src_metadata.topk_v2_plan))
    seqlens_32_2d = metadata.cache_seqlens_int32.contiguous().view(bs, 1)
    if metadata.paged_mqa_ctx_lens_2d is None:
        object.__setattr__(metadata, "paged_mqa_ctx_lens_2d", seqlens_32_2d)
    else:
        pairs.append((metadata.paged_mqa_ctx_lens_2d, seqlens_32_2d))
    if backend.dsa_index_kpool <= 1:
        return pairs
    for name in (
        "pooled_cache_seqlens_int32",
        "pooled_real_page_table",
        "pooled_paged_mqa_schedule_metadata",
        "pooled_topk_v2_plan",
    ):
        dst = getattr(metadata, name)
        if dst is not None:
            pairs.append((dst, getattr(src_metadata, name)))
    dst_plan, src_plan = metadata.kpool_write_plan, src_metadata.kpool_write_plan
    if dst_plan is None:
        return pairs
    for name in ("req", "write_start", "tail_logical_start", "write_loc"):
        pairs.append((getattr(dst_plan, name), getattr(src_plan, name)))
    for name in (
        "pool_seqlens_per_q",
        "seqlens_per_q",
        "pool_schedule_metadata",
        "effective_n_per_batch",
        "pool_topk_v2_plan",
    ):
        dst = getattr(dst_plan, name)
        if dst is not None:
            pairs.append((dst, getattr(src_plan, name)))
    return pairs


def _base_dsts(metadata, precomputed):
    return (
        metadata.cache_seqlens_int32,
        metadata.cu_seqlens_k,
        metadata.page_table_1,
        metadata.dsa_cache_seqlens_int32,
        metadata.dsa_cu_seqlens_k,
        metadata.real_page_table if precomputed.real_page_table is not None else None,
        None,
        None,
    )


def _all_dst_tensors(metadatas, pairs, precomputed):
    out = []
    for md in metadatas:
        out += [t for t in _base_dsts(md, precomputed) if t is not None]
    out += [d for d, _ in pairs]
    return out


def fused_sibling_copy(first, siblings: Sequence, bs: int, precomputed, forward_mode) -> bool:
    """Replay metadata of ``siblings`` from ``first`` (already refreshed for this replay) in two
    launches. Returns False (nothing done) when any precondition of the original fast path or of
    the fused kernels does not hold; the caller then runs the original per-sibling path."""
    if not SIBLING_COPY or not siblings:
        return False
    from sglang.srt.utils import is_cuda, is_hip

    if not is_cuda() or is_hip() or not forward_mode.is_decode_or_idle():
        return False
    if precomputed.flashmla_metadata is not None:
        return False
    src_md = first.decode_cuda_graph_metadata.get(bs)
    if src_md is None or first.forward_metadata is not src_md:
        return False
    mds = []
    for b in siblings:
        md = b.decode_cuda_graph_metadata.get(bs)
        if md is None or not b._sibling_replay_metadata_compatible(md, src_md):
            return False
        mds.append(md)
    # One stride per launch in the multi kernel: every destination must share the geometry.
    pt_cols = {md.page_table_1.shape[1] for md in mds}
    if len(pt_cols) != 1 or any(md.page_table_1.stride(1) != 1 for md in mds):
        return False
    if precomputed.real_page_table is not None:
        if any(md.real_page_table is None for md in mds):
            return False
        if len({md.real_page_table.stride(0) for md in mds}) != 1:
            return False

    check = CHECK and not _capturing()
    if check:
        before = [t.clone() for t in _all_dst_tensors(mds, [], precomputed)]

    from sglang.kernels.ops.attention.dsa.fused_metadata_copy import (
        fused_metadata_copy_multi_cuda,
    )
    from sglang.kernels.ops.memory.small_copy import try_small_copy

    for b in siblings:
        b.set_dsa_prefill_impl(forward_batch=None)
    # Base buffers: the single-backend decode copy of each sibling, three destinations per launch
    # (a short last group repeats its last destination: same thread, same value, same address).
    for i in range(0, len(mds), 3):
        group = list(mds[i : i + 3])
        while len(group) < 3:
            group.append(group[-1])
        dst_args = []
        for md in group:
            dst_args += list(_base_dsts(md, precomputed))
        fused_metadata_copy_multi_cuda(
            precomputed.cache_seqlens,
            precomputed.cu_seqlens_k,
            precomputed.page_indices,
            precomputed.dsa_cache_seqlens,
            precomputed.dsa_cu_seqlens_k,
            precomputed.real_page_table,
            None,
            None,
            *dst_args,
            bs,
            precomputed.max_len,
            precomputed.seqlens_expanded_size,
        )
    pairs = []
    for b, md in zip(siblings, mds):
        pairs += _derived_pairs(b, md, src_md, bs)
    if pairs:
        dsts = [d for d, _ in pairs]
        srcs = [s for _, s in pairs]
        if try_small_copy(dsts, srcs):
            _log_once("sib", "sibling replay metadata: %d siblings, base in %d launch(es), %d derived copies in one launch", len(mds), (len(mds) + 2) // 3, len(pairs))
        else:
            _log_once("sib_pc", "sibling replay metadata: derived copies per tensor (%d)", len(pairs))
            for d, s in pairs:
                d.copy_(s)
    for b, md in zip(siblings, mds):
        b.forward_metadata = md

    if check:
        fused_out = [t.clone() for t in _all_dst_tensors(mds, pairs, precomputed)]
        # Restore and run the original path, then compare every destination byte.
        for t, v in zip(_all_dst_tensors(mds, [], precomputed), before):
            t.copy_(v)
        for b in siblings:
            b._copy_replay_metadata_from_sibling(
                src_backend=first, bs=bs, precomputed=precomputed, forward_mode=forward_mode
            )
        orig_out = _all_dst_tensors(mds, pairs, precomputed)
        _compare("sibling", fused_out, orig_out)
    return True


def _compare(tag: str, got: List[torch.Tensor], ref: List[torch.Tensor]) -> None:
    bad = [i for i, (g, r) in enumerate(zip(got, ref)) if g.shape != r.shape or not torch.equal(g, r)]
    _check_stats["checked"] += 1
    if bad:
        _check_stats["mismatch"] += 1
        logger.warning("H27 CHECK %s: MISMATCH in %d/%d tensors (idx %s)", tag, len(bad), len(got), bad[:8])
    if _check_stats["checked"] in (1, 10, 100, 1000) or bad:
        logger.info("H27 CHECK %s: %d checked, %d mismatched", tag, _check_stats["checked"], _check_stats["mismatch"])


# --------------------------------------------------------------------------------------------
# Host ints as kernel arguments
# --------------------------------------------------------------------------------------------


def host_ints_to_device(values_lists: Sequence[Sequence[int]], dtype: torch.dtype, device) -> List[torch.Tensor]:
    """``[torch.tensor(v, dtype=dtype).to(device) for v in values_lists]`` in one kernel launch."""
    from sglang.kernels.ops.memory.small_copy import write_host_ints

    outs = [torch.empty(len(v), dtype=dtype, device=device) for v in values_lists]
    nonempty = [(o, v) for o, v in zip(outs, values_lists) if len(v)]
    if nonempty:
        write_host_ints(tuple(o for o, _ in nonempty), tuple(tuple(int(x) for x in v) for _, v in nonempty))
    return outs


@triton.jit
def _mamba_track_kernel(mapping, stride0, stride1, req_pool_indices, out, encoded_pos):
    for i in tl.static_range(len(encoded_pos)):
        pos = encoded_pos[i] >> 4
        row = tl.load(req_pool_indices + i).to(tl.int64)
        # The original reads mapping[row, clamp(pos, 0)] and masks negative positions to 0.
        v = tl.load(mapping + row * stride0 + tl.maximum(pos, 0).to(tl.int64) * stride1)
        v = tl.where(pos >= 0, v, tl.zeros_like(v))
        tl.store(out + i, v)


def gather_mamba_track_indices_host(mapping: torch.Tensor, req_pool_indices: torch.Tensor, positions: List[int]) -> Optional[torch.Tensor]:
    """``torch.where(pos >= 0, mapping[rpi, pos.clamp(min=0)], 0)`` with ``pos`` a host list, in one
    launch (positions as kernel arguments). None when the shapes do not fit."""
    bs = len(positions)
    if (
        bs == 0
        or bs > 64
        or mapping.dim() != 2
        or mapping.dtype not in (torch.int32, torch.int64)
        or req_pool_indices.dim() != 1
        or req_pool_indices.shape[0] != bs
        or not req_pool_indices.is_cuda
    ):
        return None
    from sglang.srt.speculative import h79_glue

    deferred = h79_glue.maybe_defer_mamba_track(mapping, req_pool_indices, positions)
    if deferred is not None:
        # H79: the step graph's prelude launch does this gather (or h79_glue.flush does).
        return deferred
    out = torch.empty(bs, dtype=mapping.dtype, device=mapping.device)
    # Same encoding as write_host_ints: odd and never 1, so one compiled kernel per bs.
    enc = tuple(16 * int(p) + 3 for p in positions)
    _mamba_track_kernel[(1,)](mapping, mapping.stride(0), mapping.stride(1), req_pool_indices, out, enc, num_warps=1)
    return out


# --------------------------------------------------------------------------------------------
# Row argmax with torch.argmax's semantics (first NaN wins, else first maximum), two launches
# --------------------------------------------------------------------------------------------

ARGMAX = _on("SGLANG_OPT_SPEC_SPLIT_ROW_ARGMAX")
_ARGMAX_BLOCK = 4096


@triton.jit
def _argmax_stage1(x_ptr, row_stride, n, pval_ptr, pidx_ptr, pnan_ptr, nblk, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + row.to(tl.int64) * row_stride + offs, mask=mask, other=float("-inf")).to(tl.float32)
    big = 2147483647
    isn = (x != x) & mask
    any_nan = tl.max(isn.to(tl.int32), axis=0)
    nan_idx = tl.min(tl.where(isn, offs, big), axis=0)
    xm = tl.where(isn, float("-inf"), x)
    m = tl.max(xm, axis=0)
    max_idx = tl.min(tl.where((xm == m) & mask, offs, big), axis=0)
    o = row * nblk + blk
    tl.store(pval_ptr + o, m)
    tl.store(pidx_ptr + o, tl.where(any_nan > 0, nan_idx, max_idx))
    tl.store(pnan_ptr + o, any_nan)


@triton.jit
def _argmax_stage2(pval_ptr, pidx_ptr, pnan_ptr, out_ptr, nblk, NB: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, NB)
    mask = j < nblk
    v = tl.load(pval_ptr + row * nblk + j, mask=mask, other=float("-inf"))
    idx = tl.load(pidx_ptr + row * nblk + j, mask=mask, other=2147483647)
    nn = tl.load(pnan_ptr + row * nblk + j, mask=mask, other=0)
    big = 2147483647
    any_nan = tl.max(nn, axis=0)
    nan_idx = tl.min(tl.where(nn > 0, idx, big), axis=0)
    m = tl.max(v, axis=0)
    max_idx = tl.min(tl.where((v == m) & mask, idx, big), axis=0)
    tl.store(out_ptr + row, tl.where(any_nan > 0, nan_idx, max_idx).to(tl.int64))


def argmax_rows_keepdim(logits: torch.Tensor) -> Optional[torch.Tensor]:
    """``torch.argmax(logits, dim=-1, keepdim=True)`` for a 2-D CUDA tensor in two launches
    (no semaphore memset); None when the shape does not fit."""
    if (
        logits.dim() != 2
        or not logits.is_cuda
        or logits.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or logits.stride(1) != 1
        or logits.shape[0] == 0
        or logits.shape[1] == 0
        or logits.shape[1] >= 2**31 - 1
    ):
        return None
    bs, n = logits.shape
    nblk = triton.cdiv(n, _ARGMAX_BLOCK)
    if nblk > 1024:
        return None
    dev = logits.device
    pval = torch.empty(bs * nblk, dtype=torch.float32, device=dev)
    pidx = torch.empty(bs * nblk, dtype=torch.int32, device=dev)
    pnan = torch.empty(bs * nblk, dtype=torch.int32, device=dev)
    out = torch.empty((bs, 1), dtype=torch.int64, device=dev)
    _argmax_stage1[(bs, nblk)](logits, logits.stride(0), n, pval, pidx, pnan, nblk, BLOCK=_ARGMAX_BLOCK, num_warps=8)
    _argmax_stage2[(bs,)](pval, pidx, pnan, out, nblk, NB=triton.next_power_of_2(nblk), num_warps=1)
    if CHECK and not _capturing():
        _compare("argmax", [out], [torch.argmax(logits, dim=-1, keepdim=True)])
    return out
