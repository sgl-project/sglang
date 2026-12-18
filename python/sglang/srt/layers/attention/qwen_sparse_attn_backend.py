"""Sparse-attention backend for Qwen4-Exp models with an indexer.

The backend is installed as the full-attention side of Qwen4-Exp's hybrid backend;
linear-attention layers continue to use GDN.
"""

from __future__ import annotations

import logging
import math
import os
from copy import copy
from functools import lru_cache
from typing import Dict, Optional, Tuple

import msgspec
import torch
import torch.nn.functional as F

from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.qsa import tma_prefill as qsa_tma_prefill
from sglang.srt.layers.attention.qsa import union_prefill as qsa_union_prefill
from sglang.srt.layers.attention.qsa import pool_decode as qsa_pool_decode
from sglang.srt.layers.attention.qsa.config import (
    is_qwen_qsa,
    parse_qsa_profile,
)
from sglang.srt.layers.attention.qsa.fused_kv import fused_kv_prepare
from sglang.srt.layers.attention.qsa.kernel import (
    expand_qsa_block_indices,
    qsa_sparse_attention,
)
from sglang.srt.layers.attention.qsa.metadata import (
    QSAIndexerMetadata,
    build_group_ring_slots,
    build_pending_ring_slots,
    build_rope_position_matrix,
    compressed_decode_view,
)
from sglang.srt.layers.attention.qsa.mtp_lookup import DeferredMtpSparseIndices
from sglang.srt.layers.attention.qsa.sparse_attn import (
    pack_qsa_prefill_kv,
    qwen_sparse_fa2_cu_seqlens_triton,
    qwen_sparse_kv_extraction_compact_triton,
    qwen_sparse_valid_counts_triton,
    sparse_gqa_fwd_interface_triton,
    sparse_gqa_fwd_interface_triton_ck,
    sparse_gqa_packed_decode_triton,
    sparse_gqa_paged_prefill_triton,
)
from sglang.srt.layers.attention.verify_mask import VerifyMask, maybe_create_verify_mask
from sglang.srt.layers.cp.utils import (
    ContextParallelStrategyKind,
    cp_materialize_global_token_order,
    get_cp_strategy,
    is_cp_active,
)
from sglang.srt.layers.dp_attention import is_sm103_tep, is_sm107_tep
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MHATokenToKVPool
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_parallel, get_spec, get_stream
from sglang.srt.utils import is_hip, is_sm100_supported, is_sm103, is_sm107, is_sm120
from sglang.srt.utils.common import async_h2d

logger = logging.getLogger(__name__)


_TRTLLM_SPARSE_PAGE_SIZE = 64
# HANG1: the sparse decode FMHA reads valid_counts / packed K/V that the kernel right before it writes, and the
# trtllm-gen kernel reads seq_lens before its PDL wait; a PDL launch next to an early-triggering producer can hang
# it at a count change (new request). SGLANG_Q38_QSA_FMHA_PDL=1 restores the PDL launch (A/B only).
_QSA_FMHA_PDL = os.environ.get("SGLANG_Q38_QSA_FMHA_PDL", "0") == "1"
_Q38_ATTN_CORE_V1 = os.environ.get("Q38_ATTN_CORE_V1", "0") == "1"
_Q38C_ATTN_CORE_TP4 = os.environ.get("SGLANG_Q38C_ATTN_CORE_TP4", "0") == "1"
_Q38C_GLUE_MERGE = os.environ.get("SGLANG_Q38C_GLUE_MERGE", "0") == "1"
# SGLANG_QSA_UNION_PREFILL_OUT_ALIAS (default off): the union prefill kernel stores its result
# straight into forward_batch._attn_output, the buffer the prefill graph's eager attention break
# hands the backend (radix_attention._eager_attention), so that break's [rows, heads * 256] D2D copy
# of the result is skipped (its data_ptr check). Same kernel, same values: bitwise.
_QSA_UNION_PREFILL_OUT_ALIAS = os.environ.get(
    "SGLANG_QSA_UNION_PREFILL_OUT_ALIAS", "0"
).strip().lower() in ("1", "true", "yes", "on")
_QSA_UNION_OUT_ALIAS_LOGGED = [False]
# PKERN8 (SGLANG_Q38_UNION_DEFER_EXPAND, default off): a prefill select may leave its top-k output unwritten for the
# K57 union build (qsa/prefill_select.py); every other reader of the top-k here writes it first (_flush_expand).
_DEFER_EXPAND = os.environ.get("SGLANG_Q38_UNION_DEFER_EXPAND", "0").strip() == "1"


def _flush_expand() -> None:
    if _DEFER_EXPAND:
        from sglang.srt.layers.attention.qsa import prefill_select

        prefill_select.flush_expand()


# Opt-in, read once. MTP draft decode: the native deferred lookup (SGLANG_Q38C_LOOKUP_NATIVE)
# at any batch, not only one request; _qsa_fused_kv_prepare already resolves it per row.
_QSA_MTP_LOOKUP_BATCHED = os.environ.get("SGLANG_ENABLE_QSA_MTP_LOOKUP_BATCHED", "0") == "1"
# Default off, read once: MTP draft decode steps on an FP8 pool read the borrowed selection
# straight from the pool (qsa/pool_decode.k14_mtp_lookup_pool_decode) instead of pack + trtllm.
_K14_MTP_POOL_DECODE = os.environ.get("SGLANG_K14_MTP_POOL_DECODE", "0") == "1"
# QSA4 (default off): K14 also at TEP (attention TP 4); K14F: the BF16 k/v cast rides the K14 write and
# the output gate rides its merge (byte-equal to the stock casts / fused_sigmoid_mul).
_QSA4_K14_TEP = os.environ.get("SGLANG_QSA4_K14_TEP", "0") == "1"
_QSA4_K14F = os.environ.get("SGLANG_QSA4_K14F", "0") == "1"
# Rubin TEP (is_sm107_tep), all bitwise to the stock casts / launches:
# - DEX: the MTP draft extend attends on the target verify's E4M3 pool path; its split-K reads the expanded token
#   selection in place of the block ids, and its rope launch stores the new K/V (split-K reads q after its PDL wait).
# - DDX: the MTP draft decode passes on pool_decode_e4m3's lookup mode (cast write, split-K over the borrowed
#   selection + drafted tail, merge with the output gate) instead of casts + pack + trtllm; its q/k norm-rope launch
#   also stores the new K/V into the E4M3 pool (rope_kv_write_target).
# Rubin TEP: pool_decode_e4m3's split-K prefetches the row's req_to_token entries to L2 before its PDL wait
# (verify, DEX, DDX; map_pf, the same bits).


def _k14_tp_ok() -> bool:
    return get_parallel().tp_size == 1 or (_QSA4_K14_TEP and is_sm103_tep())
# L44, default off, read once: the verify/draft fallback hands BF16 K/V to _qsa_fused_kv_prepare, which
# casts them while it writes the pool and packs (bitwise the stock k.to/v.to), saving two torch casts a layer.
_L44_KV_CAST_IN_PREPARE = os.environ.get("SGLANG_Q38_QSA_KV_CAST_IN_PREPARE", "0") == "1"
# SGLANG_L44_ELFOLD (default off): MTP draft decode keeps BF16 k/v into _qsa_fused_kv_prepare (needs
# SGLANG_Q38_QSA_KV_CAST_IN_PREPARE); draft extend writes them with one E4M3 cast write instead of 2 casts + store.
_L44_ELFOLD = os.environ.get("SGLANG_L44_ELFOLD", "0") == "1"
_L44_ELFOLD_LOGGED = set()
# SGLANG_Q38_PREFILL_KV_CASTSTORE=1 (PKERN8 KV1, default off): target prefill (EXTEND / MIXED) BF16 k/v go into
# the FP8 pool through one cast write (pool_decode.write_kv_e4m3_rows) instead of two casts + store_cache; bitwise.
_PF_CASTSTORE = os.environ.get("SGLANG_Q38_PREFILL_KV_CASTSTORE", "0") == "1"


def _pf_caststore_on() -> bool:
    return _PF_CASTSTORE


# SGLANG_Q38_DRAFT_KV_DEFER (default off, read once): ELFOLD's draft-decode half alone
# (BF16 k/v into _qsa_fused_kv_prepare), for renders whose DRAFT_ENTRY_CAT refuses ELFOLD's entry fold.
_DRAFT_KV_DEFER = os.environ.get("SGLANG_Q38_DRAFT_KV_DEFER", "0") == "1"
_DRAFT_KV_DEFER_LOGGED = set()


def _l44_elfold_once(part, rows):
    if (part, rows) not in _L44_ELFOLD_LOGGED:  # once per row count, at graph capture
        _L44_ELFOLD_LOGGED.add((part, rows))
        logger.info("L44_ELFOLD_ENGAGED part=%s rows=%d", part, rows)
# Default 0 = off, read once: cap on the context tokens one union-prefill pack holds; larger batches
# are packed and attended in request groups (see _qsa_union_chunk_prefill). 2097152 = 2 GiB per BF16 K or V.
_K14_UNION_PACK_MAX_TOKENS = int(os.environ.get("SGLANG_K14_UNION_PACK_MAX_TOKENS", "0") or 0)
# Default 0 = off, read once: cap in MiB on the BF16 K + V one chunk-prefill pack holds, on every
# kernel path (union, TMA, stock). Past it the batch is packed and attended in request groups; see
# _k31_grouped_chunk_prefill. 1024 = 512K context tokens at 2 KV heads x 256 dims.
_K31_PACK_MAX_MB = int(os.environ.get("SGLANG_QSA_PREFILL_PACK_MAX_MB", "0") or 0)
_K31_LOGGED: set = set()
# Default off, read once; needs SGLANG_K14_DRAFT_EXTEND_PRUNE=1 in the model: the MTP draft extend
# attends only each request's select_index row (qsa/pool_decode.k14_selected_rows_attend).
_K14_EXTEND_SELECT = (
    os.environ.get("SGLANG_K14_DRAFT_EXTEND_SELECT_ATTN", "0") == "1"
    and os.environ.get("SGLANG_K14_DRAFT_EXTEND_PRUNE", "0") == "1"
)
# MTP draft-extend: the seed capture as one kernel at any batch (the image's is one request).
_QSA_MTP_CAPTURE_BATCHED = os.environ.get("SGLANG_ENABLE_QSA_MTP_CAPTURE_BATCHED", "0") == "1"
# Verify pool decode: the attention output gate rides the split-K merge (bit-identical).
_QSA_POOL_MERGE_GATE = os.environ.get("SGLANG_ENABLE_QSA_POOL_MERGE_GATE", "0") == "1"
_QSA_MTP_BATCHED_LOGGED = set()


def _qkf_materialize(qkf):
    """QSA12 QKF fallback: the stock q/k norm-rope launch into the model's placeholders."""
    from sglang.srt.layers.attention.qsa import pool_decode_e4m3_qkf

    _log_qsa_mtp_batched_once("QSA12 QKF materialize (stock launch)", qkf.q_gate.shape[0])
    pool_decode_e4m3_qkf.materialize(qkf)


def _log_qsa_mtp_batched_once(what: str, rows: int) -> None:
    if what not in _QSA_MTP_BATCHED_LOGGED:
        _QSA_MTP_BATCHED_LOGGED.add(what)
        logger.info("QSA %s: fused path engaged (first rows=%d)", what, rows)


def _stream_capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _last_rows_of_runs(*, extend_lens, pool_ids, num_rows: int) -> list:
    """Host twin of ``is_last.nonzero()`` in capture_mtp_sparse_indices.

    Rows are laid out as ``repeat_interleave(arange(bs), extend_lens)`` cut to the
    first ``num_rows``; a row is last when the next row's request-pool id differs,
    and the final row always is. Built from host lists, so no device read.
    """
    limit = min(int(num_rows), sum(extend_lens))
    rows = []
    start = 0
    # (pool id, last row inside the limit) of the previous non-empty request
    prev = None
    for extend_len, pool_id in zip(extend_lens, pool_ids):
        if extend_len <= 0:
            continue
        if start >= limit:
            break
        if prev is not None and prev[0] != pool_id:
            rows.append(prev[1])
        start += extend_len
        prev = (pool_id, min(start, limit) - 1)
    if prev is not None:
        rows.append(prev[1])
    return rows


# Measured at 4-32 verify rows; larger batches keep fused_kv_prepare + trtllm.
_QSA_POOL_DECODE_MAX_ROWS = 64
# Row cap of the GB300 TEP E4M3 pool verify path.
_QSA_POOL_E4M3_MAX_ROWS = 64
# Opt-in FP8 pool-read verify attention (qsa/pool_union_decode.py); off by default, read once.
# L57 (opt-in): a target verify over an E4M3 pool runs TRT's CuTe split-K sparse GQA (qsa/l57_gqa_splitk_cute.py,
# vendored qsa_sparse_gqa_splitk_cute) on the pool in place: req_to_token as a one-token block table, the expanded
# selection, the output gate in its merge. 1 = groups past eight q heads a KV head (DEP8 24/2); 2 = every group.
_L57_TRTS_GQA = int(os.environ.get("SGLANG_Q38_QSA_TRT_SPLITK_GQA", "0") or 0)
_L57_TRTS_MAX_ROWS = int(os.environ.get("SGLANG_Q38_QSA_TRT_SPLITK_GQA_MAX_ROWS", "128") or 128)
_QSA_GROUP_ATTN_TP = os.environ.get("SGLANG_Q38_QSA_GROUP_ATTN_TP", "0") == "1"


def _qsa_attn_tp1() -> bool:
    """TP1 attention: whole-model TP 1, or attention-DP ranks with attention TP 1 (SGLANG_Q38_QSA_GROUP_ATTN_TP)."""
    p = get_parallel()
    return (p.attn_tp_size if _QSA_GROUP_ATTN_TP else p.tp_size) == 1


_L57_TRT_TOPK_CHECK = int(os.environ.get("SGLANG_L57_TRT_TOPK_CHECK", "0") or 0)
_l57_check_done = []
_l57_trts_logged = set()
_QSA_FP8_POOL_VERIFY = os.environ.get("SGLANG_QSA_FP8_POOL_VERIFY", "").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
# Its attention kernel warp-specialized (qsa/pool_union_ws.py); off by default, read once.
_QSA_FP8_POOL_VERIFY_WS = os.environ.get("SGLANG_QSA_FP8_POOL_VERIFY_WS", "").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
# The MTP draft extend on the verify's pool-union path (qsa/draft_extend_union.py); read once.
_QSA_DRAFT_EXTEND_UNION = envs.SGLANG_ENABLE_QSA_DRAFT_EXTEND_UNION.get()
_DRAFT_EXTEND_UNION_LOGGED: set = set()


def _k31_request_groups(sequence_lens, cap: int) -> list:
    """Consecutive (start, end) request ranges whose contexts sum to at most ``cap`` tokens; a request
    longer than ``cap`` is a group of its own."""
    groups, start, tok = [], 0, 0
    for i, n in enumerate(sequence_lens):
        if i > start and tok + n > cap:
            groups.append((start, i))
            start, tok = i, 0
        tok += n
    groups.append((start, len(sequence_lens)))
    return groups


def _k31_triton_ck(q, k, v, indices, cu_q, cu_k, kv_lens, scale, *, max_q: int, config_rows: int):
    """``sparse_gqa_fwd_interface_triton_ck`` with its tile config picked for ``config_rows`` query rows
    (the whole batch's) instead of this call's, so every request group runs the batch's tile."""
    from sglang.srt.layers.attention.qsa.sparse_attn import (
        _get_best_config,
        _sparse_gqa_chunk_prefill,
    )

    import triton

    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    block_n, warps, stages = _get_best_config(config_rows)
    out = torch.empty_like(q)
    _sparse_gqa_chunk_prefill[(max_q, (cu_q.shape[0] - 1) * num_kv_heads)](
        q, k, v, out, indices, cu_q, cu_k, kv_lens, scale, indices.shape[-1],
        *q.stride(), *k.stride(), *v.stride(), *out.stride(),
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=max(16, triton.next_power_of_2(group_size)),
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        SLOT_INDICES=False,
        num_warps=warps,
        num_stages=stages,
    )
    return out


def _qsa_union_prefill_for(device):
    """SGLANG_ENABLE_QSA_UNION_PREFILL's kernel module: union_prefill_sm103 on GB300 (64-token tiles fit its
    shared memory), union_prefill everywhere else."""
    if torch.cuda.get_device_capability(device) == (10, 3):
        from sglang.srt.layers.attention.qsa import union_prefill_sm103

        return union_prefill_sm103
    return qsa_union_prefill


@lru_cache(maxsize=1)
def _qsa_pool_decode_enabled() -> bool:
    """SGLANG_QSA_POOL_DECODE=0 restores fused_kv_prepare + trtllm decode for
    block-index (verify/decode) rows."""
    return os.environ.get("SGLANG_QSA_POOL_DECODE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
        "",
    )


@lru_cache(maxsize=1)
def _resolve_trtllm_sparse_decode():
    """FlashInfer paged decode for the post-gather sparse attention;
    the FA4 varlen fallback runs a prefill-shaped kernel at decode row counts."""
    # This path is numerically validated on SM100 and SM120. Do not widen it
    # to every SM12x device: it silently corrupts long-context decode on
    # SM121/GB10.
    if not (is_sm100_supported() or is_sm120()):
        return None
    try:
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
    except ImportError:
        return None
    return trtllm_batch_decode_with_kv_cache


@lru_cache(maxsize=1)
def _resolve_flash_attn_varlen_func():
    from sglang.srt.utils import is_hip, is_sm121

    if is_sm121():
        from sglang.kernels.ops.attention import (
            qwen38_qsa_sm121_varlen,
        )

        return qwen38_qsa_sm121_varlen
    if is_hip():
        # ROCm ships neither flash_attn (FA2) nor flash-attn-4; aiter provides an
        # FA2-compatible varlen kernel (CK) with the same call signature. Fall
        # through to the flash_attn probes below if aiter is unavailable.
        try:
            from aiter import flash_attn_varlen_func as aiter_varlen_func
        except ImportError:
            aiter_varlen_func = None
        if aiter_varlen_func is not None:

            def flash_attn_varlen_func(*args, **kwargs):
                output = aiter_varlen_func(*args, **kwargs)
                # aiter returns a tuple when return_lse/return_attn_probs is set.
                return output[0] if isinstance(output, tuple) else output

            return flash_attn_varlen_func
    try:
        from flash_attn import flash_attn_varlen_func

        return flash_attn_varlen_func
    except ImportError:
        pass
    try:
        from flash_attn.cute.interface import flash_attn_varlen_func as cute_varlen_func

        def flash_attn_varlen_func(*args, **kwargs):
            output = cute_varlen_func(*args, **kwargs)
            # The cute interface returns (out, lse); lse is None here.
            return output[0] if isinstance(output, tuple) else output

        return flash_attn_varlen_func
    except ImportError as exc:
        raise ImportError(
            "QSA decode requires flash_attn (FA2), flash-attn-4 (FA4 cute), "
            "or aiter (ROCm) for its packed varlen fallback."
        ) from exc


def _gather_cp_kv(
    layer, k: torch.Tensor, v: torch.Tensor, forward_batch
) -> Tuple[torch.Tensor, torch.Tensor]:
    """All-gather this rank's new K/V rows into global token order."""
    k = k.reshape(-1, layer.tp_k_head_num, layer.qk_head_dim)
    v = v.reshape(-1, layer.tp_v_head_num, layer.v_head_dim)
    k_width = k.shape[1] * k.shape[2]
    v_width = v.shape[1] * v.shape[2]
    kv_local = torch.cat([k.flatten(1), v.flatten(1)], dim=-1)
    kv_full = cp_materialize_global_token_order(kv_local, forward_batch)
    k_full, v_full = kv_full.split([k_width, v_width], dim=-1)
    k_full = k_full.reshape(-1, k.shape[1], k.shape[2]).contiguous()
    v_full = v_full.reshape(-1, v.shape[1], v.shape[2]).contiguous()
    return k_full, v_full


class QwenSparseAttnMetadata(msgspec.Struct, frozen=True):
    """Per-forward metadata consumed by core sparse attention."""

    sequence_lengths: torch.Tensor
    token_to_batch_idx: torch.Tensor
    token_slot_table: torch.Tensor
    indexer_metadata: QSAIndexerMetadata
    row_req_pool_indices: Optional[torch.Tensor] = None
    is_cuda_graph: bool = False
    fa2_valid_counts: Optional[torch.Tensor] = None
    fa2_cu_seqlens_k: Optional[torch.Tensor] = None
    fa2_cu_seqlens_q: Optional[torch.Tensor] = None


class QSAMTPSharedSparseIndices:
    """Draft-extend top-k reused by one MTP iteration's decode steps,
    causally valid because a draft moves at most speculative_num_steps positions.
    Row ``num_requests`` is the trash row for padded/degenerate requests."""

    def __init__(
        self, *, layer_ids, num_requests, token_topk, tail_width, device
    ) -> None:
        self.layer_slots = {int(l): i for i, l in enumerate(sorted(layer_ids))}
        self.tail_width = tail_width
        self.trash_row = num_requests
        # Logical index 0 keeps never-captured rows (graph warmup dummies)
        # attending exactly the first token instead of an empty/invalid set.
        self.indices = torch.zeros(
            (len(self.layer_slots), num_requests + 1, token_topk + tail_width),
            dtype=torch.int32,
            device=device,
        )
        self.captured_len = torch.ones(
            (len(self.layer_slots), num_requests + 1),
            dtype=torch.int32,
            device=device,
        )
        self._tail_offsets = torch.arange(tail_width, device=device)

    def capture(
        self,
        topk_indices: torch.Tensor,
        req_pool_indices: torch.Tensor,
        captured_lens: torch.Tensor,
        layer_id: int,
    ) -> None:
        slot = self.layer_slots[int(layer_id)]
        rows = req_pool_indices.to(torch.long)
        self.indices[slot, :, : topk_indices.shape[1]].index_copy_(
            0, rows, topk_indices.to(self.indices.dtype)
        )
        self.captured_len[slot].index_copy_(0, rows, captured_lens.to(torch.int32))

    def lookup(
        self,
        req_pool_indices: torch.Tensor,
        current_positions: torch.Tensor,
        layer_id: int,
    ) -> torch.Tensor:
        """Frozen selection plus a tail of positions drafted since the capture;
        tail slots past current_position hold -1, which downstream drops."""
        slot = self.layer_slots[int(layer_id)]
        rows = req_pool_indices.to(torch.long)
        out = self.indices[slot, rows]
        base = self.captured_len[slot, rows].to(torch.int64)
        tail = base.unsqueeze(1) + self._tail_offsets.unsqueeze(0)
        valid = tail <= current_positions.to(torch.int64).unsqueeze(1)
        out[:, out.shape[1] - self.tail_width :] = torch.where(valid, tail, -1).to(
            out.dtype
        )
        return out


class QwenSparseAttnBackend(AttentionBackend):
    """QSA backend using trtllm-gen decode with a packed FA2/FA4 fallback."""

    # Every seq_lens_cpu read here has a device fallback (one readback);
    # the graphed decode path never reads it, so opting out is safe.
    needs_cpu_seq_lens: bool = False

    def __init__(self, runner=None) -> None:
        self.runner = runner
        self.token_to_kv_pool = getattr(runner, "token_to_kv_pool", None)
        self._fused_kv_pool_eligible = self._supports_fused_kv_pool(
            self.token_to_kv_pool
        )
        self.device = getattr(runner, "device", None)
        model_config = getattr(runner, "model_config", None)
        config = getattr(model_config, "hf_text_config", None)
        if config is None:
            config = getattr(model_config, "hf_config", None)
        self.qsa_profile = parse_qsa_profile(config)
        self._q38c_lookup_native = (
            os.environ.get("SGLANG_Q38C_LOOKUP_NATIVE", "0") == "1"
            and getattr(config, "hidden_size", None) == 2560
            and getattr(config, "hc_count", None) == 4
            and (
                get_parallel().tp_size == 1
                or (get_parallel().tp_size == 4
                    and os.environ.get("SGLANG_Q38C_MK_MTP", "0") == "1")
                # SGLANG_Q38_DRAFT_GLUE: DP attention packs the draft's KV per rank, as TP1 does
                or (os.environ.get("SGLANG_Q38_DRAFT_GLUE", "0") == "1"
                    and get_parallel().attn_tp_size == 1)
            )
            and get_spec().speculative_num_steps == 3
            and get_spec().speculative_eagle_topk == 1
            and self._fused_kv_pool_eligible
            and is_sm100_supported()
        )
        self.max_context_len = int(getattr(model_config, "context_len", 0))
        self.compress_ratio = (
            self.qsa_profile.compress_ratio
            if self.qsa_profile is not None
            else int(getattr(config, "indexer_compress_ratio", 4))
        )
        req_pool = getattr(runner, "req_to_token_pool", None)
        self.req_to_token = getattr(req_pool, "req_to_token", None)
        self.req_to_token_pool = req_pool
        self.forward_metadata: Optional[QwenSparseAttnMetadata] = None
        self._cuda_graph_metadata: Dict[
            Tuple[ForwardMode, int], QwenSparseAttnMetadata
        ] = {}
        self._cuda_graph_max_tokens = 0
        self._fa2_scratch: Dict[
            Tuple[int, int, torch.dtype, torch.device],
            Tuple[torch.Tensor, torch.Tensor],
        ] = {}
        self._graph_seq_lens = None
        self._graph_token_to_batch = None
        self._graph_cu_seqlens_q = None
        self._graph_fa2_valid_counts = None
        self._graph_fa2_cu_seqlens_k = None
        self._graph_write_locs = None
        self._graph_compressed_page_table = None
        self._graph_compressed_lengths = None
        self._graph_prefix_lengths = None
        self._graph_dummy_token_slot_table = None
        self._graph_dummy_out_cache_loc = None
        self._graph_row_req_pool_indices = None
        self._trtllm_sparse_tables = {}
        self._mtp_shared_sparse_indices = None
        self._trtllm_workspace = None
        self._trtllm_counters = {}
        self._graph_extend_lens = None
        self._graph_extend_lens_pin = None
        self._verify_mask = None
        # (layer_id, k_full, v_full) of the prefill-CP K/V gather prefetch_cp_kv
        # started; that layer's _forward_extend_cp joins it.
        self._cp_kv_pending: Optional[Tuple[int, torch.Tensor, torch.Tensor]] = None
        self._prefill_host_path = envs.SGLANG_ENABLE_QSA_PREFILL_HOST_PATH.get()
        # (indexer metadata, host extend lens, host pool ids) of the last extend
        # metadata built here; capture_mtp_sparse_indices uses it only for that
        # same metadata object.
        self._mtp_anchor_host_src = None
        # GB300 / Rubin prefill: [key, q side, k side] of forward_extend's
        # layer-invariant inputs; see _prefill_layer_meta.
        self._layer_meta: Optional[list] = None

    @staticmethod
    def _is_speculative_paged_mode(forward_mode) -> bool:
        if forward_mode is None:
            return False
        return forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2()

    def _require_chain_speculation(self, forward_mode, spec_info) -> None:
        if forward_mode is None or not forward_mode.is_target_verify():
            return
        if int(getattr(spec_info, "topk", 1) or 1) != 1:
            raise NotImplementedError(
                "Qwen QSA target verification supports only speculative_eagle_topk=1"
            )
        draft_tokens = int(getattr(spec_info, "draft_token_num", 0) or 0)
        if draft_tokens > self.compress_ratio:
            # The pending-group ring keys state by position % ratio; a verify
            # window wider than the ratio would collide within one forward.
            raise NotImplementedError(
                "Qwen QSA requires speculative_num_draft_tokens <= the QSA "
                f"compress ratio ({self.compress_ratio}): the pending "
                f"index-key ring holds one group; got {draft_tokens}"
            )

    @staticmethod
    def _speculative_max_row_length(forward_batch, sequence_lengths) -> int:
        """Sync-free host-side over-bound for the token-slot gather width:
        request length plus the draft window covers every speculative row."""
        seq_lens_cpu = forward_batch.seq_lens_cpu
        if seq_lens_cpu is None or seq_lens_cpu.numel() == 0:
            logger.warning_once(
                "QSA speculative metadata without CPU request lengths: the "
                "token-slot bound reads them back once per forward"
            )
            return max(1, int(sequence_lengths.max()))
        spec_info = forward_batch.spec_info
        # Target verify exposes ``draft_token_num`` while draft-extend exposes
        # ``num_tokens_per_req``. Both modes use this gather-width bound.
        draft_window = int(
            getattr(
                spec_info,
                "draft_token_num",
                getattr(spec_info, "num_tokens_per_req", 0),
            )
            or 0
        )
        return max(1, int(seq_lens_cpu.max()) + draft_window)

    @staticmethod
    def _speculative_row_to_request(forward_batch, num_rows: int) -> torch.Tensor:
        batch_size = int(forward_batch.req_pool_indices.numel())
        if batch_size == 0:
            if num_rows == 0:
                return torch.zeros(
                    0,
                    dtype=torch.long,
                    device=forward_batch.req_pool_indices.device,
                )
            raise ValueError(
                "QSA speculative query rows cannot be mapped to an empty batch: "
                f"rows={num_rows}"
            )
        extend_seq_lens = getattr(forward_batch, "extend_seq_lens", None)
        if extend_seq_lens is not None:
            # DP token padding rows belong to no request; alias them to request row 0,
            # as the CUDA-graph layout does, so gathers stay in bounds.
            repeats = extend_seq_lens[:batch_size].to(dtype=torch.long)
            real_rows = int(repeats.sum().item())
            if real_rows > num_rows:
                raise ValueError(
                    "QSA speculative query rows are fewer than the extend "
                    f"mapping: rows={num_rows}, mapped={real_rows}"
                )
            row_to_request = torch.repeat_interleave(
                torch.arange(
                    batch_size,
                    dtype=torch.long,
                    device=forward_batch.req_pool_indices.device,
                ),
                repeats,
            )
            padding = num_rows - real_rows
            if padding:
                row_to_request = torch.cat(
                    [
                        row_to_request,
                        row_to_request.new_zeros(padding),
                    ]
                )
            return row_to_request
        if num_rows % batch_size != 0:
            raise ValueError(
                "QSA speculative query rows cannot be mapped to requests: "
                f"rows={num_rows}, batch={batch_size}"
            )
        return torch.arange(
            batch_size,
            dtype=torch.long,
            device=forward_batch.req_pool_indices.device,
        ).repeat_interleave(num_rows // batch_size)

    @staticmethod
    def _as_cpu_int_tensor(values, size: int) -> torch.Tensor:
        if isinstance(values, torch.Tensor):
            return values[:size].detach().cpu().to(torch.int32)
        return torch.tensor(values[:size], dtype=torch.int32)

    @classmethod
    def _graph_speculative_layout(
        cls,
        bs: int,
        num_tokens: int,
        req_pool_indices: torch.Tensor,
        seq_lens_cpu,
        forward_mode,
        spec_info,
        num_padding: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base_lengths = cls._as_cpu_int_tensor(seq_lens_cpu, bs)
        if forward_mode.is_target_verify():
            extend_len = int(spec_info.draft_token_num)
            extend_lengths = torch.full((bs,), extend_len, dtype=torch.int32)
        else:
            extend_lengths_cpu = getattr(spec_info, "extend_seq_lens_cpu", None)
            if extend_lengths_cpu is not None:
                extend_lengths = cls._as_cpu_int_tensor(extend_lengths_cpu, bs)
                if extend_lengths.numel() < bs:
                    extend_lengths = torch.cat(
                        [
                            extend_lengths,
                            torch.zeros(bs - extend_lengths.numel(), dtype=torch.int32),
                        ]
                    )
            else:
                extend_lengths = torch.full(
                    (bs,), num_tokens // max(bs, 1), dtype=torch.int32
                )
        num_padding = max(0, min(int(num_padding), bs))
        if num_padding:
            extend_lengths = extend_lengths.clone()
            extend_lengths[bs - num_padding :] = 0
        effective_lengths = (
            base_lengths + extend_lengths
            if forward_mode.is_target_verify()
            else base_lengths
        )

        row_lengths = []
        row_prefix_lengths = []
        for seq_len, extend_len in zip(
            effective_lengths.tolist(), extend_lengths.tolist()
        ):
            prefix_len = max(int(seq_len) - int(extend_len), 0)
            row_lengths.append(
                torch.arange(
                    prefix_len + 1,
                    prefix_len + int(extend_len) + 1,
                    dtype=torch.int32,
                ).clamp_max(int(seq_len))
            )
            row_prefix_lengths.append(
                torch.full((int(extend_len),), prefix_len, dtype=torch.int32)
            )
        row_lengths = (
            torch.cat(row_lengths) if row_lengths else torch.empty(0, dtype=torch.int32)
        )
        row_prefix_lengths = (
            torch.cat(row_prefix_lengths)
            if row_prefix_lengths
            else torch.empty(0, dtype=torch.int32)
        )
        actual_rows = row_lengths.numel()
        if actual_rows > num_tokens:
            raise ValueError(
                "QSA CUDA graph speculative layout has inconsistent token count: "
                f"capacity={num_tokens}, actual={actual_rows}"
            )
        repeats = extend_lengths.to(device=req_pool_indices.device, dtype=torch.long)
        row_req_pool_indices = torch.repeat_interleave(req_pool_indices[:bs], repeats)
        # A draft-extend replay may hold fewer accepted rows than the captured shape;
        # the runner packs real rows first, so give the tail inert metadata.
        padding = num_tokens - actual_rows
        if padding:
            row_lengths = torch.cat(
                [row_lengths, torch.ones(padding, dtype=torch.int32)]
            )
            row_prefix_lengths = torch.cat(
                [row_prefix_lengths, torch.zeros(padding, dtype=torch.int32)]
            )
            dummy_req = (
                req_pool_indices[0]
                if req_pool_indices.numel()
                else torch.zeros((), dtype=torch.int32, device=req_pool_indices.device)
            )
            row_req_pool_indices = torch.cat(
                [
                    row_req_pool_indices,
                    dummy_req.to(row_req_pool_indices.dtype).expand(padding),
                ]
            )
        return row_lengths, row_req_pool_indices, row_prefix_lengths

    def _empty_metadata(self, forward_batch) -> QwenSparseAttnMetadata:
        """Well-formed zero-row metadata for IDLE/zero-request forwards."""

        device = forward_batch.seq_lens.device
        sequence_lengths = torch.zeros(0, dtype=torch.int32, device=device)
        token_to_batch_idx = torch.zeros(0, dtype=torch.int32, device=device)
        token_slot_table = torch.zeros((0, 1), dtype=torch.int32, device=device)
        out_cache_loc = getattr(forward_batch, "out_cache_loc", None)
        if out_cache_loc is None:
            out_cache_loc = torch.zeros(0, dtype=torch.int64, device=device)
        indexer_metadata = QSAIndexerMetadata(
            sequence_lengths=sequence_lengths,
            token_to_batch_idx=token_to_batch_idx,
            token_slot_table=token_slot_table,
            out_cache_loc=out_cache_loc,
            token_to_kv_pool=self.token_to_kv_pool,
            compress_ratio=self.token_to_kv_pool.qsa_compress_ratio,
            block_topk=self.token_to_kv_pool.qsa_block_topk,
        )
        return QwenSparseAttnMetadata(
            sequence_lengths=sequence_lengths,
            token_to_batch_idx=token_to_batch_idx,
            token_slot_table=token_slot_table,
            indexer_metadata=indexer_metadata,
            row_req_pool_indices=torch.zeros(0, dtype=torch.int32, device=device),
        )

    @staticmethod
    def _qsa_write_plan(
        *,
        token_slot_table,
        start_blocks,
        end_blocks,
        capacity,
        compress_ratio,
        row_token_starts=None,
        prefix_lens=None,
    ):
        """Compact per-row block ranges into ``capacity`` write entries,
        a shape-derived bound (no sync); padding writes the inert reserved slot 0."""
        device = token_slot_table.device
        # The table width is a host-side bound;
        # assert on device so a short table fails loudly without a sync.
        torch._assert_async(
            (end_blocks * compress_ratio <= token_slot_table.shape[1]).all()
        )
        counts = (end_blocks - start_blocks).clamp_min(0)
        ends = torch.cumsum(counts, 0)
        starts = ends - counts
        entries = torch.arange(capacity, dtype=torch.long, device=device)
        # Which row owns each compacted entry, and its ordinal within the row.
        rows = torch.searchsorted(ends, entries, right=True)
        valid = entries < ends[-1] if counts.numel() else entries < 0
        rows = torch.where(valid, rows.clamp_max(max(counts.numel() - 1, 0)), 0)
        blocks = torch.where(valid, start_blocks[rows] + entries - starts[rows], 0)
        write_locs = torch.where(
            valid,
            token_slot_table[rows, blocks * compress_ratio].long() // compress_ratio,
            torch.zeros_like(blocks),
        ).to(torch.int32)
        group_end_positions = blocks * compress_ratio + (compress_ratio - 1)
        member_rows = None
        if row_token_starts is not None:
            # member_rows index this forward's packed token rows;
            # the chunk is group-aligned, so a group starts at block * ratio - prefix.
            member_rows = torch.where(
                valid,
                row_token_starts[rows] + blocks * compress_ratio - prefix_lens[rows],
                torch.zeros_like(blocks),
            )
        return write_locs, group_end_positions, rows, member_rows

    def _qsa_build_write_plan(
        self,
        *,
        forward_batch,
        speculative_paged: bool,
        token_slot_table,
        sequence_lengths,
    ):
        ratio = self.token_to_kv_pool.qsa_compress_ratio
        lengths = sequence_lengths.long()
        end_blocks = lengths // ratio
        if forward_batch.forward_mode.is_decode() or speculative_paged:
            # A paged row compresses exactly the block its length completes;
            # its members come from the per-request pending ring.
            start_blocks = end_blocks - (lengths % ratio == 0).long()
            return self._qsa_write_plan(
                token_slot_table=token_slot_table,
                start_blocks=start_blocks,
                end_blocks=end_blocks,
                capacity=int(lengths.numel()),
                compress_ratio=ratio,
            )
        extend_lens = forward_batch.extend_seq_lens
        if extend_lens is None:
            raise ValueError("QSA extend write plan requires extend_seq_lens")
        extend_lens = extend_lens.long()[: lengths.numel()]
        prefix_lens = (lengths - extend_lens).clamp_min(0)
        # Prefix sharing is page-granular and the page is a ratio
        # multiple, so a matched prefix always covers whole groups. A
        # misaligned prefix would leave a shared group half-written.
        torch._assert_async((prefix_lens % ratio == 0).all())
        # Each row spans at most ceil(extend_len / ratio) blocks, so the
        # token count and row count bound the plan without a sync.
        capacity = int(forward_batch.input_ids.numel()) // ratio + int(lengths.numel())
        row_token_starts = torch.cumsum(extend_lens, 0) - extend_lens
        return self._qsa_write_plan(
            token_slot_table=token_slot_table,
            start_blocks=prefix_lens // ratio,
            end_blocks=end_blocks,
            capacity=capacity,
            compress_ratio=ratio,
            row_token_starts=row_token_starts,
            prefix_lens=prefix_lens,
        )

    def _metadata_from_forward_batch(self, forward_batch) -> QwenSparseAttnMetadata:
        self._require_chain_speculation(
            forward_batch.forward_mode,
            getattr(forward_batch, "spec_info", None),
        )
        if self.device is None:
            self.device = forward_batch.seq_lens.device
        if not self.max_context_len:
            self.max_context_len = self.req_to_token.shape[1]
        if forward_batch.forward_mode.is_idle() or forward_batch.seq_lens.numel() == 0:
            # DP idle forwards reach metadata init even though layers skip attention;
            # so do the zero-row DECODE steps the MTP wrapper makes of them.
            return self._empty_metadata(forward_batch)
        original_mode = getattr(forward_batch, "_original_forward_mode", None)
        if original_mode is not None and self._is_speculative_paged_mode(original_mode):
            # DP MAX_LEN pseudo-extend sets extend_seq_lens == 1 per request,
            # losing the draft fan-out this mapping needs.
            raise ValueError(
                "QSA cannot build metadata for DP MAX_LEN pseudo-extend of "
                f"speculative mode {original_mode}: token rows would be "
                "mis-mapped to requests"
            )
        speculative_paged = self._is_speculative_paged_mode(forward_batch.forward_mode)
        prefill_sequence_lengths_cpu = None
        if speculative_paged:
            logical_positions = forward_batch.positions
            if logical_positions.ndim == 2:
                logical_positions = logical_positions[0]
            logical_positions = logical_positions.flatten()
            sequence_lengths = (logical_positions + 1).to(torch.int32)
            row_to_request = self._speculative_row_to_request(
                forward_batch, logical_positions.numel()
            )
            row_req_pool_indices = forward_batch.req_pool_indices.index_select(
                0, row_to_request
            )
            max_length = self._speculative_max_row_length(
                forward_batch, sequence_lengths
            )
            token_slot_table = self.req_to_token[
                row_req_pool_indices.long(), :max_length
            ].to(torch.int32)
            token_to_batch_idx = torch.arange(
                sequence_lengths.numel(),
                device=sequence_lengths.device,
                dtype=torch.int32,
            )
        else:
            sequence_lengths = forward_batch.seq_lens.to(torch.int32)
            batch_size = sequence_lengths.numel()
            if forward_batch.seq_lens_cpu is not None:
                max_length = int(forward_batch.seq_lens_cpu[:batch_size].max())
            else:
                max_length = int(sequence_lengths.max())
            row_req_pool_indices = forward_batch.req_pool_indices[:batch_size]
            token_slot_table = self.req_to_token[
                row_req_pool_indices.long(), :max_length
            ].to(torch.int32)
            positions = forward_batch.positions
            num_position_tokens = (
                positions.shape[-1] if positions.ndim == 2 else positions.numel()
            )
            if forward_batch.forward_mode.is_decode():
                if num_position_tokens != batch_size:
                    raise ValueError(
                        "QSA decode requires exactly one query row per request: "
                        f"rows={num_position_tokens}, batch={batch_size}"
                    )
                token_to_batch_idx = torch.arange(
                    batch_size,
                    device=sequence_lengths.device,
                    dtype=torch.int32,
                )
            else:
                extend_seq_lens = forward_batch.extend_seq_lens
                if extend_seq_lens is None:
                    raise ValueError("QSA extend metadata requires extend_seq_lens")
                # A host output_size keeps repeat_interleave from reading its
                # length back from the device; None keeps that read.
                token_to_batch_idx = torch.repeat_interleave(
                    torch.arange(
                        batch_size,
                        device=sequence_lengths.device,
                        dtype=torch.int32,
                    ),
                    extend_seq_lens.to(torch.long),
                    output_size=self._host_extend_rows(
                        forward_batch=forward_batch,
                        extend_seq_lens=extend_seq_lens,
                        batch_size=batch_size,
                    ),
                )
                # More mapped rows than physical would index past them;
                # fewer is fine (DP MAX_LEN padding is trimmed downstream).
                if token_to_batch_idx.numel() > num_position_tokens:
                    raise ValueError(
                        "QSA extend request mapping exceeds token rows: "
                        f"mapping={token_to_batch_idx.numel()}, "
                        f"positions={num_position_tokens}"
                    )
                if forward_batch.seq_lens_cpu is not None:
                    prefill_sequence_lengths_cpu = tuple(
                        forward_batch.seq_lens_cpu[:batch_size].tolist()
                    )
        decode_page_table = None
        decode_lengths = None
        decode_logical_positions = None
        pending_ring_slots = None
        compress_group_ring_locs = None
        extend_rope_matrix = None
        write_locs, group_positions, group_sequence_ids, group_member_rows = (
            self._qsa_build_write_plan(
                forward_batch=forward_batch,
                speculative_paged=speculative_paged,
                token_slot_table=token_slot_table,
                sequence_lengths=sequence_lengths,
            )
        )
        decode_like = speculative_paged or forward_batch.forward_mode.is_decode()
        if decode_like:
            decode_logical_positions = (
                logical_positions.to(torch.int32)
                if speculative_paged
                else sequence_lengths - 1
            )
            ring_logical_positions = decode_logical_positions
        else:
            extend_positions = forward_batch.positions
            if extend_positions.ndim == 2:
                extend_positions = extend_positions[0]
            ring_logical_positions = extend_positions.flatten()[
                : token_to_batch_idx.numel()
            ]
        if not self.should_reuse_mtp_sparse_indices(forward_batch):
            if decode_like:
                pool = self.token_to_kv_pool
                decode_page_table, decode_lengths = compressed_decode_view(
                    compressed_page_size=pool.qsa_compressed_page_size,
                    compress_ratio=pool.qsa_compress_ratio,
                    sequence_lengths=sequence_lengths,
                    token_slot_table=token_slot_table,
                )
            pending_ring_slots = build_pending_ring_slots(
                token_to_batch_idx=token_to_batch_idx,
                req_pool_indices=row_req_pool_indices,
                sequence_lengths=sequence_lengths,
                logical_positions=ring_logical_positions,
                compress_ratio=self.compress_ratio,
                is_extend=group_member_rows is not None,
            )
            if write_locs.numel():
                if group_member_rows is not None:
                    rope_source = (
                        forward_batch.mrope_positions
                        if forward_batch.mrope_positions is not None
                        else forward_batch.positions
                    )
                    extend_rope_matrix = build_rope_position_matrix(
                        rope_source, token_to_batch_idx.numel()
                    )
                else:
                    compress_group_ring_locs = build_group_ring_slots(
                        req_pool_indices=row_req_pool_indices,
                        group_end_positions=group_positions.long(),
                        sequence_ids=group_sequence_ids.long(),
                        compress_ratio=self.compress_ratio,
                    )
        indexer_metadata = QSAIndexerMetadata(
            sequence_lengths=sequence_lengths,
            token_to_batch_idx=token_to_batch_idx,
            token_slot_table=token_slot_table,
            out_cache_loc=forward_batch.out_cache_loc,
            token_to_kv_pool=self.token_to_kv_pool,
            compress_ratio=self.token_to_kv_pool.qsa_compress_ratio,
            block_topk=self.token_to_kv_pool.qsa_block_topk,
            req_pool_indices=row_req_pool_indices,
            write_locs=write_locs,
            compress_group_positions=group_positions,
            compress_sequence_ids=group_sequence_ids,
            compress_member_rows=group_member_rows,
            decode_page_table=decode_page_table,
            decode_lengths=decode_lengths,
            decode_logical_positions=decode_logical_positions,
            pending_ring_slots=pending_ring_slots,
            compress_group_ring_locs=compress_group_ring_locs,
            extend_rope_matrix=extend_rope_matrix,
            defer_block_expansion=(
                self._can_defer_block_expansion(forward_batch.forward_mode)
                and decode_logical_positions is not None
            ),
            prefill_sequence_lengths_cpu=prefill_sequence_lengths_cpu,
        )
        if self._prefill_host_path and self._mtp_shared_sparse_indices is not None:
            self._mtp_anchor_host_src = (
                None
                if decode_like
                else self._mtp_anchor_host_source(
                    forward_batch=forward_batch,
                    indexer_metadata=indexer_metadata,
                    batch_size=row_req_pool_indices.shape[0],
                )
            )
        return QwenSparseAttnMetadata(
            sequence_lengths=sequence_lengths,
            token_to_batch_idx=token_to_batch_idx,
            token_slot_table=token_slot_table,
            indexer_metadata=indexer_metadata,
            row_req_pool_indices=row_req_pool_indices,
        )

    def _host_extend_rows(self, *, forward_batch, extend_seq_lens, batch_size: int):
        """Total extend rows from the host lens the device lens were copied from;
        None when the host path is off, the host list does not line up with the
        device tensor, or a graph is being captured."""
        host_lens = forward_batch.extend_seq_lens_cpu
        if (
            not self._prefill_host_path
            or host_lens is None
            or len(host_lens) != batch_size
            or extend_seq_lens.dim() != 1
            or extend_seq_lens.shape[0] != batch_size
            or _stream_capturing()
        ):
            return None
        return sum(int(x) for x in host_lens)

    @staticmethod
    def _mtp_anchor_host_source(*, forward_batch, indexer_metadata, batch_size: int):
        """Host copies of what capture_mtp_sparse_indices' eager path reads on the
        device: the extend lens behind token_to_batch_idx and each request's pool id."""
        host_lens = forward_batch.extend_seq_lens_cpu
        host_pool = forward_batch.req_pool_indices_cpu
        extend_seq_lens = forward_batch.extend_seq_lens
        if (
            host_lens is None
            or host_pool is None
            or extend_seq_lens is None
            or len(host_lens) != batch_size
            or extend_seq_lens.dim() != 1
            or extend_seq_lens.shape[0] != batch_size
            or host_pool.dim() != 1
            or host_pool.shape[0] < batch_size
        ):
            return None
        return (
            indexer_metadata,
            tuple(int(x) for x in host_lens),
            tuple(int(x) for x in host_pool[:batch_size].tolist()),
        )

    def _mtp_anchor_host_rows(self, metadata, num_rows: int):
        """The seed rows of capture_mtp_sparse_indices' eager path, from host lists;
        None unless this metadata's host lists were recorded."""
        src = self._mtp_anchor_host_src
        if (
            not self._prefill_host_path
            or src is None
            or src[0] is not metadata
            or _stream_capturing()
        ):
            return None
        return _last_rows_of_runs(
            extend_lens=src[1], pool_ids=src[2], num_rows=num_rows
        )

    def init_forward_metadata(self, forward_batch):
        if self._cp_kv_pending is not None:
            # Left by a forward that failed before its attention: join it
            # before this stream issues further collectives on the CP group.
            torch.cuda.current_stream().wait_stream(get_stream("qsa_cp_kv"))
            self._cp_kv_pending = None
        if forward_batch.forward_mode.is_idle():
            self.forward_metadata = None
            return
        self.forward_metadata = self._metadata_from_forward_batch(forward_batch)

    def init_forward_metadata_out_graph(
        self,
        forward_batch,
        in_capture: bool = False,
    ):
        if in_capture:
            num_tokens = (
                forward_batch.input_ids.shape[0]
                if self._is_speculative_paged_mode(forward_batch.forward_mode)
                else forward_batch.batch_size
            )
            self._capture_cuda_graph_metadata(
                bs=forward_batch.batch_size,
                num_tokens=num_tokens,
                req_pool_indices=forward_batch.req_pool_indices,
                seq_lens=forward_batch.seq_lens,
                forward_mode=forward_batch.forward_mode,
                spec_info=forward_batch.spec_info,
            )
        else:
            num_padding = getattr(forward_batch, "num_padding", None)
            self._replay_cuda_graph_metadata(
                bs=forward_batch.batch_size,
                req_pool_indices=forward_batch.req_pool_indices,
                seq_lens=forward_batch.seq_lens,
                forward_mode=forward_batch.forward_mode,
                spec_info=forward_batch.spec_info,
                seq_lens_cpu=forward_batch.seq_lens_cpu,
                num_padding=num_padding if num_padding is not None else 0,
            )

    @property
    def verify_mask(self) -> Optional[VerifyMask]:
        return self._verify_mask

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        if self.device is None:
            raise RuntimeError(
                "QSA backend requires a ModelRunner to initialize CUDA graph state"
            )
        if is_sm103_tep() and (qsa_pool_decode.FUSED_FP8_KV_WRITE or _QSA4_K14F or is_sm107_tep()):
            # The cast-write check must run before capture, or the stock casts stay in the graph.
            pool = self.token_to_kv_pool or getattr(self.runner, "token_to_kv_pool", None)
            mapping = getattr(pool, "full_attention_layer_id_mapping", None)
            if mapping and self._supports_fused_kv_pool(pool):
                kv = pool.layer_router.read(next(iter(mapping)))
                qsa_pool_decode.write_new_kv_e4m3_ok(kv.key(), kv.value())
        self._verify_mask = maybe_create_verify_mask(
            is_draft_runner=self.runner is not None and self.runner.is_draft_worker,
            skip_prefill=False,
            max_bs=max_bs,
            max_context_len=self.max_context_len,
            num_draft_tokens=get_spec().speculative_num_draft_tokens,
            device=self.device,
            is_read=False,
        )
        self._cuda_graph_max_tokens = max_num_tokens
        max_blocks = math.ceil(self.max_context_len / self.compress_ratio)
        max_pages = max(
            1,
            math.ceil(max_blocks / self.token_to_kv_pool.qsa_compressed_page_size),
        )
        self._graph_seq_lens = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_token_to_batch = torch.arange(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_cu_seqlens_q = torch.arange(
            max_num_tokens + 1, dtype=torch.int32, device=self.device
        )
        self._graph_fa2_valid_counts = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_fa2_cu_seqlens_k = torch.zeros(
            max_num_tokens + 1, dtype=torch.int32, device=self.device
        )
        self._graph_write_locs = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_compressed_page_table = torch.zeros(
            (max_num_tokens, max_pages), dtype=torch.int32, device=self.device
        )
        self._graph_compressed_lengths = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_prefix_lengths = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_dummy_token_slot_table = torch.zeros(
            (max_num_tokens, 1), dtype=torch.int32, device=self.device
        )
        self._graph_dummy_out_cache_loc = torch.zeros(
            max_num_tokens, dtype=torch.int64, device=self.device
        )
        self._graph_row_req_pool_indices = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_logical_positions = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_state_slots = torch.zeros(
            max_num_tokens, dtype=torch.int64, device=self.device
        )
        self._graph_ring_group_locs = torch.zeros(
            (max_num_tokens, self.compress_ratio),
            dtype=torch.int32,
            device=self.device,
        )
        # Two pinned halves: when a replay refills the pinned buffer,
        # the previous async HtoD copy from it may still be queued.
        self._graph_extend_lens = torch.zeros(
            max_bs, dtype=torch.int32, device=self.device
        )
        self._graph_extend_lens_pin = [
            torch.zeros(max_bs, dtype=torch.int32, pin_memory=True) for _ in range(2)
        ]
        self._extend_lens_pin_idx = 0

    def _capture_cuda_graph_metadata(
        self,
        *,
        bs,
        num_tokens,
        req_pool_indices,
        seq_lens,
        forward_mode,
        spec_info,
    ) -> None:
        self._require_chain_speculation(forward_mode, spec_info)
        if self.token_to_kv_pool is None:
            self.token_to_kv_pool = getattr(self.runner, "token_to_kv_pool", None)
            self._fused_kv_pool_eligible = self._supports_fused_kv_pool(
                self.token_to_kv_pool
            )
        if self.req_to_token is None:
            req_pool = getattr(self.runner, "req_to_token_pool", None)
            self.req_to_token = getattr(req_pool, "req_to_token", None)
            self.req_to_token_pool = req_pool
        if self._graph_seq_lens is None or self.token_to_kv_pool is None:
            raise RuntimeError("QSA CUDA graph state is not initialized")
        pool = self.token_to_kv_pool
        speculative_paged = self._is_speculative_paged_mode(forward_mode)
        metadata_rows = num_tokens if speculative_paged else bs
        if speculative_paged:
            row_lengths, row_req_pool_indices, row_prefix_lengths = (
                self._graph_speculative_layout(
                    bs,
                    num_tokens,
                    req_pool_indices,
                    seq_lens[:bs].detach().cpu(),
                    forward_mode,
                    spec_info,
                    num_padding=bs,
                )
            )
            self._graph_prefix_lengths[:metadata_rows].copy_(
                row_prefix_lengths.to(device=self.device)
            )
            self._graph_seq_lens[:metadata_rows].copy_(
                row_lengths.to(device=self.device)
            )
            self._graph_row_req_pool_indices[:metadata_rows].copy_(
                row_req_pool_indices.to(torch.int32)
            )
        else:
            self._graph_seq_lens[:bs].copy_(seq_lens[:bs].to(torch.int32))
            self._graph_row_req_pool_indices[:bs].copy_(
                req_pool_indices[:bs].to(torch.int32)
            )
            self._graph_prefix_lengths[:bs].copy_(
                (seq_lens[:bs] - 1).clamp_min(0).to(torch.int32)
            )
        indexer_metadata = QSAIndexerMetadata(
            sequence_lengths=self._graph_seq_lens[:metadata_rows],
            token_to_batch_idx=self._graph_token_to_batch[:metadata_rows],
            token_slot_table=self._graph_dummy_token_slot_table[:metadata_rows],
            out_cache_loc=self._graph_dummy_out_cache_loc[:metadata_rows],
            token_to_kv_pool=pool,
            compress_ratio=pool.qsa_compress_ratio,
            block_topk=pool.qsa_block_topk,
            req_pool_indices=self._graph_row_req_pool_indices[:metadata_rows],
            is_cuda_graph=True,
            graph_write_locs=self._graph_write_locs[:metadata_rows],
            graph_compressed_page_table=self._graph_compressed_page_table[
                :metadata_rows
            ],
            graph_compressed_lengths=self._graph_compressed_lengths[:metadata_rows],
            graph_prefix_lengths=self._graph_prefix_lengths[:metadata_rows],
            decode_logical_positions=self._graph_logical_positions[:metadata_rows],
            pending_ring_slots=self._graph_state_slots[:metadata_rows],
            graph_ring_group_locs=self._graph_ring_group_locs[:metadata_rows],
            defer_block_expansion=self._can_defer_block_expansion(forward_mode),
        )
        metadata = QwenSparseAttnMetadata(
            sequence_lengths=self._graph_seq_lens[:metadata_rows],
            token_to_batch_idx=self._graph_token_to_batch[:metadata_rows],
            token_slot_table=self._graph_dummy_token_slot_table[:metadata_rows],
            indexer_metadata=indexer_metadata,
            row_req_pool_indices=self._graph_row_req_pool_indices[:metadata_rows],
            is_cuda_graph=True,
            fa2_valid_counts=self._graph_fa2_valid_counts[:metadata_rows],
            fa2_cu_seqlens_k=self._graph_fa2_cu_seqlens_k[: metadata_rows + 1],
            fa2_cu_seqlens_q=self._graph_cu_seqlens_q[: metadata_rows + 1],
        )
        self._cuda_graph_metadata[(forward_mode, bs)] = metadata
        self.forward_metadata = metadata

    def _replay_cuda_graph_metadata(
        self,
        *,
        bs,
        req_pool_indices,
        seq_lens,
        forward_mode,
        spec_info,
        seq_lens_cpu,
        num_padding: int = 0,
    ) -> None:
        self._require_chain_speculation(forward_mode, spec_info)
        metadata = self._cuda_graph_metadata[(forward_mode, bs)]
        # Compressed addressing is arithmetic over req_to_token; pure reads below.
        if self._can_replay_with_gpu_kernels(metadata, seq_lens):
            self._replay_cuda_graph_metadata_gpu(
                metadata,
                bs=bs,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                forward_mode=forward_mode,
                spec_info=spec_info,
                seq_lens_cpu=seq_lens_cpu,
                num_padding=num_padding,
            )
            self.forward_metadata = metadata
            return
        if seq_lens_cpu is None:
            # Host-fallback staging only (non-CUDA pools): an explicit
            # slow-path readback, never the serving path.
            seq_lens_cpu = seq_lens[:bs].cpu()
        if self._is_speculative_paged_mode(forward_mode):
            row_lengths, row_req_pool_indices, row_prefix_lengths = (
                self._graph_speculative_layout(
                    bs,
                    metadata.sequence_lengths.numel(),
                    req_pool_indices,
                    seq_lens_cpu,
                    forward_mode,
                    spec_info,
                    num_padding=num_padding or 0,
                )
            )
            metadata.sequence_lengths.copy_(row_lengths.to(device=self.device))
            metadata.row_req_pool_indices.copy_(row_req_pool_indices.to(torch.int32))
            metadata.indexer_metadata.graph_prefix_lengths.copy_(
                row_prefix_lengths.to(device=self.device)
            )
        else:
            metadata.sequence_lengths.copy_(seq_lens[:bs].to(torch.int32))
            metadata.row_req_pool_indices.copy_(req_pool_indices[:bs].to(torch.int32))
            metadata.indexer_metadata.graph_prefix_lengths.copy_(
                (seq_lens[:bs] - 1).clamp_min(0).to(torch.int32)
            )
        self._update_qsa_cuda_graph_metadata(
            metadata.indexer_metadata, metadata.row_req_pool_indices
        )
        self.forward_metadata = metadata

    def _can_replay_with_gpu_kernels(self, metadata, seq_lens) -> bool:
        if self.req_to_token is None:
            return False
        from sglang.srt.layers.attention.qsa.graph_metadata import (
            supports_graph_metadata_kernels,
        )

        return seq_lens.is_cuda and supports_graph_metadata_kernels(
            metadata.indexer_metadata.token_to_kv_pool, seq_lens.device
        )

    def _stage_extend_lens(self, spec_info, bs: int, num_tokens: int):

        extend_lens = getattr(spec_info, "extend_seq_lens_tensor", None)
        if extend_lens is not None and extend_lens.numel() >= bs:
            return extend_lens[:bs]
        pin = self._graph_extend_lens_pin[self._extend_lens_pin_idx]
        self._extend_lens_pin_idx = 1 - self._extend_lens_pin_idx
        values = getattr(spec_info, "extend_seq_lens_cpu", None)
        if values is None:
            # Mirrors the legacy fallback: an even per-request share of the
            # captured token capacity.
            pin[:bs].fill_(num_tokens // max(bs, 1))
        elif isinstance(values, torch.Tensor):
            pin[:bs].copy_(values[:bs].to(torch.int32))
        else:
            pin[:bs].copy_(torch.tensor(values[:bs], dtype=torch.int32))
        staged = self._graph_extend_lens
        staged[:bs].copy_(pin[:bs], non_blocking=True)
        return staged[:bs]

    def _replay_cuda_graph_metadata_gpu(
        self,
        metadata,
        *,
        bs,
        req_pool_indices,
        seq_lens,
        forward_mode,
        spec_info,
        seq_lens_cpu,
        num_padding: int = 0,
        seq_offset: int = 0,
    ) -> None:
        """Sync-free replay refresh: nothing here may read back to the host,
        since launch_graph_metadata rebuilds every per-row graph buffer on device."""

        from sglang.srt.layers.attention.qsa.graph_metadata import (
            launch_graph_metadata,
        )

        indexer = metadata.indexer_metadata
        pool = indexer.token_to_kv_pool
        speculative = self._is_speculative_paged_mode(forward_mode)
        num_rows = metadata.sequence_lengths.numel() if speculative else bs
        num_padding = max(0, min(int(num_padding or 0), bs))
        if bs <= 0 or num_rows <= 0:
            return

        if speculative:
            if forward_mode.is_target_verify():
                mode = 1
                extend_lens = None
                extend_len = int(spec_info.draft_token_num)
            else:
                mode = 2
                extend_len = 0
                extend_lens = self._stage_extend_lens(spec_info, bs, num_rows)
        else:
            mode = 0
            extend_lens = None
            extend_len = 0
        launch_graph_metadata(
            mode=mode,
            bs=bs,
            num_rows=num_rows,
            seq_lens=seq_lens,
            req_pool_indices=req_pool_indices,
            extend_lens=extend_lens,
            extend_len=extend_len,
            num_padding=num_padding,
            metadata=metadata,
            req_to_token=self.req_to_token,
            pool=pool,
            seq_offset=seq_offset,
        )

    def _update_qsa_cuda_graph_metadata(
        self, metadata: QSAIndexerMetadata, req_pool_indices: torch.Tensor
    ) -> None:
        """Replay refresh for pools/devices without the graph_metadata kernels."""
        if self.req_to_token is None:
            raise RuntimeError("QSA req_to_token table is not initialized")
        pool = metadata.token_to_kv_pool
        lengths = metadata.sequence_lengths.long()
        req_indices = req_pool_indices.long()
        ratio = metadata.compress_ratio
        full_page = pool.qsa_compressed_page_size * ratio

        current_positions = (lengths - 1).clamp_min(0)
        compressed_lengths = torch.div(lengths, ratio, rounding_mode="floor")
        metadata.graph_compressed_lengths.copy_(compressed_lengths.to(torch.int32))

        # Boundary rows write their group's slot (last raw slot // ratio);
        # every other row keeps the inert reserved slot 0.
        boundary = (lengths % ratio == 0) & (lengths > 0)
        last_locs = self.req_to_token[req_indices, current_positions].long()
        write_locs = torch.where(
            boundary,
            last_locs // ratio,
            torch.zeros_like(lengths),
        )
        metadata.graph_write_locs.copy_(write_locs.to(torch.int32))

        metadata.decode_logical_positions.copy_(current_positions.to(torch.int32))
        metadata.pending_ring_slots.copy_(
            build_pending_ring_slots(
                token_to_batch_idx=metadata.token_to_batch_idx,
                req_pool_indices=req_pool_indices,
                sequence_lengths=metadata.sequence_lengths,
                logical_positions=current_positions,
                compress_ratio=ratio,
                is_extend=False,
            )
        )
        metadata.graph_ring_group_locs.copy_(
            build_group_ring_slots(
                req_pool_indices=req_pool_indices,
                group_end_positions=current_positions,
                sequence_ids=metadata.token_to_batch_idx.long(),
                compress_ratio=ratio,
            ).to(torch.int32)
        )

        # Page-table entries are full-KV page ids from the token-slot rows.
        page_table = metadata.graph_compressed_page_table
        max_pages = page_table.shape[1]
        row_width_pages = self.req_to_token.shape[1] // full_page
        num_pages = min(max_pages, row_width_pages)
        table = (
            self.req_to_token[req_indices, : num_pages * full_page : full_page].long()
            // full_page
        ).clamp_min(0)
        page_table[:, :num_pages].copy_(table.to(torch.int32))

    def get_indexer_metadata(self, layer_id: int, forward_batch):
        if self.forward_metadata is None:
            self.init_forward_metadata(forward_batch)
        assert self.forward_metadata is not None
        return self.forward_metadata.indexer_metadata

    def set_mtp_shared_sparse_indices(self, state) -> None:
        self._mtp_shared_sparse_indices = state

    def should_reuse_mtp_sparse_indices(self, forward_batch) -> bool:
        """Draft decode steps reuse the draft-extend selection."""
        return (
            self._mtp_shared_sparse_indices is not None
            and forward_batch.forward_mode.is_decode()
        )

    def should_capture_mtp_sparse_indices(self, forward_batch) -> bool:
        """Capture on both draft-extend flavors (a DP MAX_LEN rewrite is neither):
        DRAFT_EXTEND_V2, and the draft runner's plain post-prefill EXTEND."""
        if self._mtp_shared_sparse_indices is None:
            return False
        if forward_batch._original_forward_mode is not None:
            return False
        mode = forward_batch.forward_mode
        return mode.is_draft_extend_v2() or mode.is_extend_without_speculative()

    def capture_mtp_sparse_indices(
        self, topk_indices: torch.Tensor, forward_batch, layer_id: int, metadata=None
    ) -> None:
        """Store each request's final accepted row as the iteration seed."""
        if topk_indices.shape[0] == 0:
            return
        _flush_expand()
        if metadata is None:
            metadata = self.get_indexer_metadata(layer_id, forward_batch)
        if metadata.is_cuda_graph or forward_batch.forward_mode.is_draft_extend_v2():
            self._capture_mtp_sparse_indices_from_extend_lens(
                topk_indices, forward_batch, metadata, layer_id
            )
            return
        if metadata.req_pool_indices is None or metadata.req_pool_indices.numel() == 0:
            return
        state = self._mtp_shared_sparse_indices
        row_to_req = metadata.get_token_to_batch_idx().long()
        row_req_pool_indices = metadata.req_pool_indices[
            row_to_req[: topk_indices.shape[0]]
        ]
        host_rows = self._mtp_anchor_host_rows(metadata, topk_indices.shape[0])
        if host_rows is not None:
            anchor_rows = async_h2d(
                host_rows, dtype=torch.long, device=row_req_pool_indices.device
            )
        else:
            is_last = torch.ones_like(row_req_pool_indices, dtype=torch.bool)
            if row_req_pool_indices.numel() > 1:
                is_last[:-1] = row_req_pool_indices[:-1] != row_req_pool_indices[1:]
            anchor_rows = is_last.nonzero().flatten()
        req_rows = row_req_pool_indices[anchor_rows]
        captured_lens = metadata.get_seqlens_expanded()[anchor_rows]
        state.capture(topk_indices[anchor_rows], req_rows, captured_lens, layer_id)

    @staticmethod
    def _capture_extend_seq_lens(forward_batch) -> torch.Tensor:
        """Same resolution order as _stage_extend_lens,
        so the capture and in-graph layout read the same replay-refreshed buffer."""
        spec_info = getattr(forward_batch, "spec_info", None)
        extend_seq_lens = getattr(spec_info, "extend_seq_lens_tensor", None)
        if extend_seq_lens is None:
            extend_seq_lens = getattr(forward_batch, "extend_seq_lens", None)
        if extend_seq_lens is None:
            raise RuntimeError(
                "QSA draft-extend capture requires GPU extend lengths "
                "(spec_info.extend_seq_lens_tensor or "
                "forward_batch.extend_seq_lens)"
            )
        return extend_seq_lens

    def _capture_mtp_sparse_indices_from_extend_lens(
        self, topk_indices, forward_batch, metadata, layer_id: int
    ) -> None:
        """DRAFT_EXTEND_V2 packs each request as [front rows][draft-window rows],
        so its last accepted row is block_end - (window - front - num_accept);
        rows with no real request (zero extend, padding slot 0) go to the trash row."""

        state = self._mtp_shared_sparse_indices
        bs = int(forward_batch.batch_size)
        if bs == 0 or forward_batch.req_pool_indices.numel() < bs:
            return
        if (
            _Q38C_GLUE_MERGE
            and bs == 1
            and getattr(forward_batch.spec_info, "num_accept_tokens", None) is not None
        ):
            from sglang.kernels.ops.speculative.mtp_capture_metadata import (
                try_capture_metadata,
            )

            if try_capture_metadata(
                topk_indices,
                self._capture_extend_seq_lens(forward_batch)[:bs],
                forward_batch.spec_info.num_accept_tokens[:bs],
                forward_batch.req_pool_indices[:bs],
                metadata.get_seqlens_expanded(),
                state.indices[state.layer_slots[int(layer_id)]],
                state.captured_len[state.layer_slots[int(layer_id)]],
                forward_batch.spec_info.num_front_tokens,
                state.trash_row,
            ):
                if not getattr(self, "_q38c_glue_merge_logged", False):
                    logger.info("Q38C seed capture merge active: bs=1 rows=%s cols=%s",
                                topk_indices.shape[0], topk_indices.shape[1])
                    self._q38c_glue_merge_logged = True
                return
        if _QSA_MTP_CAPTURE_BATCHED:
            from sglang.kernels.ops.speculative.mtp_capture_metadata import (
                try_capture_metadata_batched,
            )

            slot = state.layer_slots[int(layer_id)]
            num_accept = getattr(forward_batch.spec_info, "num_accept_tokens", None)
            has_accept = num_accept is not None and num_accept.numel() >= bs
            if try_capture_metadata_batched(
                topk_indices,
                self._capture_extend_seq_lens(forward_batch)[:bs],
                num_accept[:bs] if has_accept else None,
                int(forward_batch.spec_info.num_front_tokens) if has_accept else 0,
                forward_batch.req_pool_indices[:bs],
                metadata.sequence_lengths,
                metadata.get_token_to_batch_idx(),
                state.indices[slot],
                state.captured_len[slot],
                state.trash_row,
            ):
                _log_qsa_mtp_batched_once("MTP capture batched", bs)
                return
        request_extend_lens = self._capture_extend_seq_lens(forward_batch)[:bs].long()
        block_ends = request_extend_lens.cumsum(0) - 1
        spec_info = forward_batch.spec_info
        num_accept_tokens = getattr(spec_info, "num_accept_tokens", None)
        if num_accept_tokens is not None and num_accept_tokens.numel() >= bs:
            # Only EagleDraftExtendInput carries accept counts;
            # prefill-side EXTEND has no draft window, so its rows end at the seed.
            front_tokens = int(spec_info.num_front_tokens)
            anchor_rows = block_ends - (
                request_extend_lens - front_tokens - num_accept_tokens[:bs].long()
            )
        else:
            anchor_rows = block_ends
        anchor_rows = anchor_rows.clamp(min=0, max=topk_indices.shape[0] - 1)
        req_pool_rows = forward_batch.req_pool_indices[:bs].long()
        req_rows = torch.where(
            (request_extend_lens > 0) & (req_pool_rows > 0),
            req_pool_rows,
            state.trash_row,
        )
        captured_lens = metadata.get_seqlens_expanded()[anchor_rows]
        state.capture(
            topk_indices.index_select(0, anchor_rows),
            req_rows,
            captured_lens,
            layer_id,
        )

    def lookup_mtp_sparse_indices(self, forward_batch, layer_id: int) -> torch.Tensor:
        metadata = self.get_indexer_metadata(layer_id, forward_batch)
        logical_positions = metadata.decode_logical_positions
        if logical_positions is None:
            logical_positions = metadata.get_seqlens_expanded() - 1
        num_requests = forward_batch.req_pool_indices.numel()
        if (
            self._q38c_lookup_native
            and forward_batch.forward_mode.is_decode()
            and (
                (num_requests == 1 and logical_positions.numel() == 1)
                or (
                    _QSA_MTP_LOOKUP_BATCHED
                    and num_requests > 1
                    and logical_positions.numel() == num_requests
                )
            )
        ):
            if num_requests > 1:
                _log_qsa_mtp_batched_once("MTP lookup batched", num_requests)
            state = self._mtp_shared_sparse_indices
            slot = state.layer_slots[int(layer_id)]
            return DeferredMtpSparseIndices(
                state.indices[slot],
                state.captured_len[slot],
                forward_batch.req_pool_indices,
                logical_positions,
                state._tail_offsets,
            )
        return self._mtp_shared_sparse_indices.lookup(
            forward_batch.req_pool_indices,
            logical_positions,
            layer_id,
        )

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def _resolve_metadata(self, forward_batch) -> QwenSparseAttnMetadata:
        if self.forward_metadata is None:
            self.init_forward_metadata(forward_batch)
        assert self.forward_metadata is not None
        return self.forward_metadata

    @staticmethod
    def _logical_to_physical(
        logical_indices: torch.Tensor, metadata: QwenSparseAttnMetadata
    ) -> torch.Tensor:
        sequence_ids = metadata.token_to_batch_idx.long()
        if sequence_ids.numel() != logical_indices.shape[0]:
            raise ValueError("QSA top-k rows do not match query rows")
        row_lengths = metadata.sequence_lengths.to(torch.int32).index_select(
            0, sequence_ids
        )
        valid = (logical_indices >= 0) & (logical_indices < row_lengths.unsqueeze(1))
        safe = logical_indices.clamp(
            min=0, max=metadata.token_slot_table.shape[1] - 1
        ).long()
        slots = metadata.token_slot_table[sequence_ids[:, None], safe]
        return torch.where(valid, slots, torch.full_like(slots, -1)).to(torch.int32)

    @staticmethod
    def _supports_fused_kv_pool(pool):
        if type(pool) in (HybridLinearKVPool, QSATokenToKVPool):
            storage = pool.full_kv_pool
        elif type(pool) is MHATokenToKVPool:
            storage = pool
        else:
            return False
        return (
            type(storage) is MHATokenToKVPool
            and not storage.is_quantized_kv_cache
            and storage.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        )

    def _can_defer_block_expansion(self, forward_mode):
        return (
            self._fused_kv_pool_eligible
            and self.qsa_profile is not None
            and self.compress_ratio == 4
            and self.qsa_profile.block_topk == 512
            and (forward_mode.is_decode() or forward_mode.is_target_verify())
        )

    def _uses_block_indices(self, indices):
        return (
            self.qsa_profile is not None
            and indices.shape[1] == self.qsa_profile.block_topk
        )

    def _expand_block_indices(self, indices, metadata):
        if not self._uses_block_indices(indices):
            return indices
        indexer = metadata.indexer_metadata
        return expand_qsa_block_indices(
            indices,
            indexer.decode_logical_positions,
            indexer.get_seqlens_int32(),
            self.compress_ratio,
            self.qsa_profile.budget,
        )

    def get_mtp_front_plan(self, layer, forward_batch, indices):
        """M1 TP4-only plan; no projection or KV mutation on fallback."""
        if not (
            self._fused_kv_pool_eligible
            and forward_batch.forward_mode.is_decode()
            and isinstance(indices, DeferredMtpSparseIndices)
            and indices.shape == (1, self.token_to_kv_pool.qsa_token_topk
                                      + self.compress_ratio - 1 + indices.tail_width)
            and self.token_to_kv_pool.qsa_token_topk == 2048
            and self.compress_ratio == 4 and indices.tail_width == 4
            and layer.tp_q_head_num == 6 and layer.tp_k_head_num == 1
            and layer.head_dim == 256
            and forward_batch.req_pool_indices.numel() == 1
            and forward_batch.out_cache_loc.numel() == 1
            and is_sm100_supported()
            and _resolve_trtllm_sparse_decode() is not None
        ):
            return None
        kc = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        vc = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
        if not (kc.dtype == vc.dtype == torch.bfloat16
                and kc.shape == vc.shape and kc.shape[1:] == (1, 256)
                and kc.is_contiguous() and vc.is_contiguous()):
            return None
        metadata = self._resolve_metadata(forward_batch)
        if metadata.sequence_lengths.numel() != 1:
            return None
        if metadata.is_cuda_graph:
            counts = metadata.fa2_valid_counts
            if counts is None:
                return None
        else:
            counts = torch.empty(1, dtype=torch.int32, device=kc.device)
        stride = (indices.shape[1] + _TRTLLM_SPARSE_PAGE_SIZE - 1) // _TRTLLM_SPARSE_PAGE_SIZE * _TRTLLM_SPARSE_PAGE_SIZE
        capacity = self._cuda_graph_max_tokens if metadata.is_cuda_graph else 1
        pk, pv = self._get_fa2_scratch(capacity * stride, 1, 256, kc.dtype, kc.device)
        if not getattr(self, "_q38_mtp_front_logged", False):
            logger.info("Q38C MK MTP front active: M1 Q6/KV1 BF16 Deferred T=%s stride=%s",
                        indices.shape[1], stride)
            self._q38_mtp_front_logged = True
        from sglang.kernels.ops.speculative.q38_mk_mtp.front import MtpFrontPlan

        return MtpFrontPlan(
            kc, vc, forward_batch.out_cache_loc, self.req_to_token_pool.req_to_token,
            metadata.row_req_pool_indices if metadata.row_req_pool_indices is not None
            else forward_batch.req_pool_indices,
            indices, metadata.sequence_lengths, counts, pk[:stride], pv[:stride],
        )

    def _fused_kv_prefix(self, q, k, v, layer, forward_batch, indices, defer_fp8_cast=False):
        """Native v1 pool/shape gate shared with the pre-join store.

        defer_fp8_cast (SGLANG_QSA_FUSED_FP8_KV_WRITE, target verify only): BF16 k/v bound for an
        FP8 (E4M3) pool are returned uncast when their [rows, heads, 256] views already have the
        strides the gate below requires, which their stock casts would have as well; the caller
        then casts them in the pool write, or with the stock .to() before any other consumer.
        """
        if not self._fused_kv_pool_eligible or not q.is_cuda or k is None or v is None:
            return None
        mode = forward_batch.forward_mode
        if mode.is_decode():
            width = 1
        elif mode.is_target_verify():
            width = int(forward_batch.spec_info.draft_token_num)
        else:
            return None
        trtllm_decode = _resolve_trtllm_sparse_decode()
        if trtllm_decode is None:
            return None
        pool = self.token_to_kv_pool
        loc = forward_batch.out_cache_loc
        rows = indices.shape[0]
        if (
            width <= 0
            or width > 4
            or rows == 0
            or rows % width
            or rows != forward_batch.req_pool_indices.numel() * width
            or not isinstance(loc, torch.Tensor)
            or loc.ndim != 1
            or loc.numel() != rows
            or not loc.is_contiguous()
            or k.shape[0] != rows
            or v.shape[0] != rows
            or q.shape[0] != rows
        ):
            return None
        kc = pool.layer_router.read(layer.layer_id).key()
        vc = pool.layer_router.read(layer.layer_id).value()
        if (
            kc.ndim != 3
            or vc.shape != kc.shape
            or not kc.is_contiguous()
            or not vc.is_contiguous()
            or kc.shape[-1] != 256
            or vc.dtype != kc.dtype
            or q.dtype != torch.bfloat16
        ):
            return None
        k = k.reshape(rows, kc.shape[1], 256)
        v = v.reshape(rows, kc.shape[1], 256)
        if not (
            defer_fp8_cast
            and k.dtype == v.dtype == torch.bfloat16
            and k.stride(1) == v.stride(1) == 256
            and k.stride(2) == v.stride(2) == 1
            and qsa_pool_decode.write_new_kv_e4m3_ok(kc, vc)
        ):
            k = k.to(kc.dtype)
            v = v.to(vc.dtype)
        if (
            k.stride(1) != 256
            or v.stride(1) != 256
            or k.stride(2) != 1
            or v.stride(2) != 1
        ):
            return None
        metadata = self._resolve_metadata(forward_batch)
        if metadata.sequence_lengths.numel() != rows:
            return None
        return width, rows, loc, kc, vc, k, v, metadata

    def _prestore_observe(self, layer, forward_batch, rows, result, reason, consumer="none"):
        from sglang.srt.layers.attention.qsa.observability import observe
        from sglang.srt.model_executor.runner import get_is_capture_mode

        observe(
            "KV_PRESTORE", layer.layer_id, forward_batch, rows,
            result=result, reason=reason, consumer=consumer,
            graph=get_is_capture_mode(),
            capturing=torch.cuda.is_current_stream_capturing(),
        )

    def rope_kv_write_target(self, layer, forward_batch, rows):
        """(k_cache, v_cache, loc) when the q/k norm-rope launch should also write the new K/V into
        the E4M3 pool (GB300 TEP target verify); None keeps the normal write."""
        mode = forward_batch.forward_mode
        if not (
            is_sm103_tep()
            and (mode.is_target_verify()
                 or (is_sm107_tep() and mode.is_decode() and forward_batch.spec_info is not None)
                 or (is_sm107_tep() and mode.is_draft_extend_v2()))
            and int(getattr(forward_batch.spec_info, "topk", 1) or 1) == 1
            and rows <= _QSA_POOL_E4M3_MAX_ROWS
        ):
            return None
        loc = forward_batch.out_cache_loc
        if not isinstance(loc, torch.Tensor) or loc.ndim != 1 or loc.numel() != rows or not loc.is_contiguous():
            return None
        kv = self.token_to_kv_pool.layer_router.read(layer.layer_id)
        kc, vc = kv.key(), kv.value()
        if not (kc.dtype == vc.dtype == torch.float8_e4m3fn and kc.ndim == 3 and kc.shape[-1] == 256
                and vc.shape == kc.shape and kc.is_contiguous() and vc.is_contiguous()):
            return None
        return kc, vc, loc

    def q38_prestore_new_kv(self, q, k, v, layer, forward_batch, indices, output_gate=None):
        """Consumer gate for pre-storing the new KV, adapted to FN's TP4 core.

        Return true only when the downstream core/pool can consume kv_prestored.
        All other paths keep their native persistence, including TRTLLM fallback.
        """
        if not forward_batch.forward_mode.is_target_verify():
            self._prestore_observe(layer, forward_batch, q.shape[0], "FALLBACK", "not_target_verify")
            return False
        prefix = self._fused_kv_prefix(q, k, v, layer, forward_batch, indices)
        if prefix is None:
            self._prestore_observe(layer, forward_batch, q.shape[0], "FALLBACK", "fused_kv_prefix_ineligible")
            return False
        width, rows, loc, kc, vc, k, v, metadata = prefix
        indexer = metadata.indexer_metadata
        if not (
            is_sm100_supported()
            and kc.dtype == torch.bfloat16
            and self._uses_block_indices(indices)
            and indexer is not None
            and indexer.decode_logical_positions is not None
        ):
            self._prestore_observe(layer, forward_batch, q.shape[0], "FALLBACK", "dtype_or_indexer_gate")
            return False
        row_requests = metadata.row_req_pool_indices
        if row_requests is None:
            row_requests = forward_batch.req_pool_indices
        if row_requests.numel() != rows:
            self._prestore_observe(layer, forward_batch, q.shape[0], "FALLBACK", "row_request_shape_mismatch")
            return False
        # This is the exact specialized-consumer geometry. A pool path is
        # TP1-only in v1: do not infer that TP4 fallback consumes this flag.
        core_common = (
            int(getattr(forward_batch.spec_info, "topk", 1) or 1) == 1
            and rows == width == 4
            and metadata.is_cuda_graph
            and self.compress_ratio == 4
            and indices.shape == (4, 512)
            and layer.head_dim == 256
        )
        core_tp4 = (
            core_common and _Q38C_ATTN_CORE_TP4
            and layer.tp_q_head_num == 6 and kc.shape[1] == 1
            and output_gate is not None and output_gate.dtype == torch.bfloat16
        )
        core_tp1 = (
            core_common and _Q38_ATTN_CORE_V1
            and layer.tp_q_head_num == 24 and kc.shape[1] == 2
        )
        pool_tp1 = (
            get_parallel().tp_size == 1
            and rows <= _QSA_POOL_DECODE_MAX_ROWS
            and _qsa_pool_decode_enabled()
        )
        if not (core_tp4 or core_tp1 or pool_tp1):
            self._prestore_observe(layer, forward_batch, q.shape[0], "FALLBACK", "no_eligible_consumer")
            return False
        if not getattr(self, "_q38_prestore_logged", False):
            logger.info("Q38_KV_PRESTORE_ACTIVE rows=%s consumer=%s", rows,
                        "tp4-core" if core_tp4 else "tp1-core" if core_tp1 else "tp1-pool")
            self._q38_prestore_logged = True
        self._prestore_observe(
            layer, forward_batch, rows, "ACTIVE", "eligible",
            "tp4-core" if core_tp4 else "tp1-core" if core_tp1 else "tp1-pool",
        )
        heads = kc.shape[1]
        if core_tp4:
            from sglang.kernels.ops.attention.q38c_attn_core_tp4 import _store_tp4, _PDL_SMALL
            _store_tp4[(rows, heads)](
                kc, vc, k, v, loc, kc.stride(0), vc.stride(0), k.stride(0), v.stride(0), heads, 256,
                num_warps=4, launch_pdl=_PDL_SMALL, PDL_SMALL=_PDL_SMALL,
            )
        else:
            from sglang.kernels.ops.attention.qsa_tcgen05_v1 import _store
            _store[(rows, heads)](
                kc, vc, k, v, loc, kc.stride(0), vc.stride(0), k.stride(0), v.stride(0), heads, 256,
                num_warps=4,
            )
        return True

    def _pool_e4m3_verify(
        self, q, k, v, layer, forward_batch, metadata, indexer, indices, kc, vc, loc, rows, width,
        output_gate, kv_prestored, tok_in=False, q_post=False, qkf=None,
    ):
        """GB300 TEP target verify over an E4M3 pool: the selected K/V are read in place (split-K,
        then a merge that applies the output gate) instead of pack + trtllm decode + sigmoid_mul."""
        row_requests = metadata.row_req_pool_indices
        if row_requests is None:
            row_requests = forward_batch.req_pool_indices
        merge_gate = None
        if (
            output_gate is not None
            and output_gate.dtype == torch.bfloat16
            and output_gate.shape[0] == rows
            and output_gate.stride(-1) == 1
            and output_gate.numel() == rows * layer.tp_q_head_num * layer.head_dim
        ):
            merge_gate = output_gate.view(rows, layer.tp_q_head_num, layer.head_dim)
        write_new = not kv_prestored
        if write_new and k.dtype != kc.dtype:
            # Deferred by _fused_kv_prefix (SGLANG_QSA_FUSED_FP8_KV_WRITE): one cast write.
            qsa_pool_decode.write_new_kv_e4m3(
                kc, vc, k.reshape(rows, -1), v.reshape(rows, -1), loc, rows, kc.shape[1],
                kc.shape[2], True, {"launch_pdl": True},
            )
            write_new = False
        from sglang.srt.layers.attention.qsa import pool_decode_e4m3

        q3 = q.reshape(rows, layer.tp_q_head_num, layer.head_dim)
        ib = (indices.shape[1] - self.compress_ratio + 1) // self.compress_ratio if tok_in else indices.shape[1]
        if tok_in and not pool_decode_e4m3.supports(q3, kc, rows, self.compress_ratio, ib):
            from sglang.srt.layers.attention.qsa import draft_extend_union

            indices = draft_extend_union.block_indices_of(indices, ratio=self.compress_ratio, block_topk=ib)
            tok_in = False
        if qkf is not None:
            from sglang.srt.layers.attention.qsa import pool_decode_e4m3_qkf

            if (kv_prestored and merge_gate is not None and rows <= pool_decode_e4m3_qkf.MAX_ROWS
                    and pool_decode_e4m3.supports(q3, kc, rows, self.compress_ratio, ib)):
                output = pool_decode_e4m3_qkf.sparse_decode_e4m3_qkf(
                    qkf, kc, vc, self.req_to_token_pool.req_to_token, row_requests.to(torch.int32),
                    indices if tok_in else indices.to(torch.int32).contiguous(), metadata.sequence_lengths,
                    indexer.decode_logical_positions, loc.to(torch.int64), layer.scaling,
                    ratio=self.compress_ratio, token_indices=tok_in, map_pf=is_sm107_tep(),
                )
                _log_qsa_mtp_batched_once("QSA12 QKF fold %s tok_in=%s" % (forward_batch.forward_mode, tok_in), rows)
                return output, True
            _qkf_materialize(qkf)
        if pool_decode_e4m3.supports(q3, kc, rows, self.compress_ratio, ib):
            if write_new:
                k3 = k.reshape(rows, -1)
                v3 = v.reshape(rows, -1)
                qsa_pool_decode._qsa_write_new_kv[(rows, kc.shape[1])](
                    kc, vc, k3, v3, loc, k3.stride(0), v3.stride(0), kc.shape[1], kc.shape[2],
                    True, num_warps=1, launch_pdl=True,
                )
            output = pool_decode_e4m3.sparse_decode_e4m3(
                q3, kc, vc, self.req_to_token_pool.req_to_token, row_requests.to(torch.int32),
                indices if tok_in else indices.to(torch.int32).contiguous(), metadata.sequence_lengths,
                indexer.decode_logical_positions, loc.to(torch.int64), layer.scaling,
                ratio=self.compress_ratio, gate=merge_gate, token_indices=tok_in, q_post=q_post, map_pf=is_sm107_tep(),
            )
        else:
            from sglang.srt.layers.attention.qsa.pool_decode import qsa_pool_sparse_decode

            output = qsa_pool_sparse_decode(
                q3, kc, vc, k, v, loc, self.req_to_token_pool.req_to_token, row_requests,
                indices.to(torch.int32).contiguous(), metadata.sequence_lengths,
                indexer.decode_logical_positions, width, layer.scaling,
                ratio=self.compress_ratio, write_new_kv=write_new, gate=merge_gate,
            )
        if merge_gate is not None:
            return output, True
        return output

    def _try_fused_kv_attention(self, q, k, v, layer, forward_batch, indices, output_gate=None, kv_prestored=False,
                                qkf=None):
        prefix = self._fused_kv_prefix(
            q, k, v, layer, forward_batch, indices,
            defer_fp8_cast=(
                qsa_pool_decode.FUSED_FP8_KV_WRITE
                and forward_batch.forward_mode.is_target_verify()
            )
            or (
                (_L44_ELFOLD or _DRAFT_KV_DEFER)
                and _L44_KV_CAST_IN_PREPARE
                and forward_batch.forward_mode.is_decode()
                and not (_K14_MTP_POOL_DECODE and _k14_tp_ok())
            )
            or (
                _QSA4_K14F
                and _K14_MTP_POOL_DECODE
                and forward_batch.forward_mode.is_decode()
                and isinstance(indices, DeferredMtpSparseIndices)
                and not kv_prestored
                and _k14_tp_ok()
            )
            or (
                is_sm107_tep()
                and forward_batch.forward_mode.is_decode()
                and isinstance(indices, DeferredMtpSparseIndices)
                and is_sm103_tep()
            ),
        )
        if prefix is None:
            return None
        width, rows, loc, kc, vc, k, v, metadata = prefix
        mode = forward_batch.forward_mode
        trtllm_decode = _resolve_trtllm_sparse_decode()
        # Fused attention-core path. Preserve FN selection/scheduling,
        # current-KV persistence and chain fresh/tail semantics.
        # Other modes/shapes/precisions keep the existing implementation.
        indexer = metadata.indexer_metadata
        if (
            _Q38C_ATTN_CORE_TP4
            and is_sm100_supported()
            and mode.is_target_verify()
            and int(getattr(forward_batch.spec_info, "topk", 1) or 1) == 1
            and rows == width == 4
            and metadata.is_cuda_graph
            and self.compress_ratio == 4
            and self._uses_block_indices(indices)
            and indices.shape == (4, 512)
            and layer.tp_q_head_num == 6
            and layer.head_dim == 256
            and kc.shape[1] == 1
            and kc.dtype == vc.dtype == torch.bfloat16
            and output_gate is not None
            and output_gate.dtype == torch.bfloat16
            and indexer is not None
            and indexer.decode_logical_positions is not None
        ):
            row_requests = metadata.row_req_pool_indices
            if row_requests is None:
                row_requests = forward_batch.req_pool_indices
            if row_requests.numel() == rows:
                from sglang.kernels.ops.attention.q38c_attn_core_tp4 import run_gated

                output = run_gated(
                    q.reshape(rows, 6, 256), kc, vc, k, v, loc,
                    self.req_to_token_pool.req_to_token, row_requests,
                    indices.to(torch.int32).contiguous(), metadata.sequence_lengths,
                    indexer.decode_logical_positions, layer.scaling,
                    gate=output_gate, width=width, store_new_kv=not kv_prestored,
                )
                return output.reshape(rows, -1), True
        if (
            _Q38_ATTN_CORE_V1
            and is_sm100_supported()
            and mode.is_target_verify()
            and int(getattr(forward_batch.spec_info, "topk", 1) or 1) == 1
            and rows == width == 4
            and metadata.is_cuda_graph
            and self.compress_ratio == 4
            and self._uses_block_indices(indices)
            and indices.shape == (4, 512)
            and layer.tp_q_head_num == 24
            and layer.head_dim == 256
            and kc.shape[1] == 2
            and kc.dtype == torch.bfloat16
            and vc.dtype == torch.bfloat16
            and indexer is not None
            and indexer.decode_logical_positions is not None
        ):
            from sglang.kernels.ops.attention.qsa_tcgen05_v1 import run

            row_requests = metadata.row_req_pool_indices
            if row_requests is None:
                row_requests = forward_batch.req_pool_indices
            if row_requests.numel() == rows:
                gate_kwargs = {}
                if output_gate is not None:
                    from sglang.kernels.ops.attention.qsa_gate_epilogue_v2 import run_gated
                    run = run_gated
                    gate_kwargs["gate"] = output_gate
                output = run(
                    q.reshape(rows, layer.tp_q_head_num, layer.head_dim),
                    kc, vc, k, v, loc,
                    self.req_to_token_pool.req_to_token,
                    row_requests,
                    indices.to(torch.int32).contiguous(),
                    metadata.sequence_lengths,
                    indexer.decode_logical_positions,
                    layer.scaling,
                    width=width,
                    store_new_kv=not kv_prestored,
                    **gate_kwargs,
                )
                if output_gate is not None:
                    return output.reshape(rows, -1), True
                return output.reshape(rows, -1)
        if (
            is_sm103_tep()
            and mode.is_target_verify()
            and int(getattr(forward_batch.spec_info, "topk", 1) or 1) == 1
            and rows <= _QSA_POOL_E4M3_MAX_ROWS
            and kc.dtype == vc.dtype == torch.float8_e4m3fn
            and q.dtype == torch.bfloat16
            and self._uses_block_indices(indices)
            and indexer is not None
            and indexer.decode_logical_positions is not None
        ):
            return self._pool_e4m3_verify(
                q, k, v, layer, forward_batch, metadata, indexer, indices, kc, vc, loc, rows, width,
                output_gate, kv_prestored, qkf=qkf,
            )
        if (
            get_parallel().tp_size == 1
            and is_sm100_supported()
            and rows <= _QSA_POOL_DECODE_MAX_ROWS
            and _qsa_pool_decode_enabled()
            and kc.dtype == torch.bfloat16
            and self._uses_block_indices(indices)
            and indexer is not None
            and indexer.decode_logical_positions is not None
        ):
            # Read the selected K/V straight from the pool (split-K + merge)
            # instead of packing them for trtllm decode; same selection,
            # chain and tail semantics as fused_kv_prepare.
            from sglang.srt.layers.attention.qsa.pool_decode import (
                qsa_pool_sparse_decode,
            )

            row_requests = metadata.row_req_pool_indices
            if row_requests is None:
                row_requests = forward_batch.req_pool_indices
            merge_gate = None
            if (
                _QSA_POOL_MERGE_GATE
                and output_gate is not None
                and output_gate.dtype == torch.bfloat16
                and output_gate.shape[0] == rows
                and output_gate.stride(-1) == 1
                and output_gate.numel() == rows * layer.tp_q_head_num * layer.head_dim
            ):
                # The model's CUDA gate is [rows, heads * dim]; the merge reads [rows, heads, dim].
                merge_gate = output_gate.view(rows, layer.tp_q_head_num, layer.head_dim)
            output = qsa_pool_sparse_decode(
                q.reshape(rows, layer.tp_q_head_num, layer.head_dim),
                kc,
                vc,
                k,
                v,
                loc,
                self.req_to_token_pool.req_to_token,
                row_requests,
                indices.to(torch.int32).contiguous(),
                metadata.sequence_lengths,
                indexer.decode_logical_positions,
                width,
                layer.scaling,
                ratio=self.compress_ratio,
                write_new_kv=not kv_prestored,
                gate=merge_gate,
            )
            if merge_gate is not None:
                _log_qsa_mtp_batched_once("pool merge gate", rows)
                return output, True
            return output
        if (
            _L57_TRTS_GQA
            and mode.is_target_verify()
            and is_sm100_supported()
            and int(getattr(forward_batch.spec_info, "topk", 1) or 1) == 1
            and rows <= _L57_TRTS_MAX_ROWS
            and kc.dtype == vc.dtype == torch.float8_e4m3fn
            and q.dtype == torch.bfloat16
            and (_L57_TRTS_GQA == 2 or layer.tp_q_head_num // kc.shape[1] > 8)
            and self._uses_block_indices(indices)
            and indexer is not None
            and indexer.decode_logical_positions is not None
        ):
            return self._l57_trts_verify(q, k, v, kc, vc, loc, layer, forward_batch, metadata, indices,
                                         output_gate, kv_prestored)
        if (
            _QSA_FP8_POOL_VERIFY
            and mode.is_target_verify()
            and _qsa_attn_tp1()
            and is_sm100_supported()
            and int(getattr(forward_batch.spec_info, "topk", 1) or 1) == 1
            and _qsa_pool_decode_enabled()
            and self._uses_block_indices(indices)
            and indexer is not None
            and indexer.decode_logical_positions is not None
        ):
            from sglang.srt.layers.attention.qsa import pool_union_decode as union

            if union.admits(rows, kc.dtype, q.dtype):
                return self._qsa_fp8_pool_verify(
                    union, q, k, v, kc, vc, loc, layer, forward_batch, metadata,
                    indices, width, kv_prestored,
                )
        if (
            is_sm107_tep()
            and mode.is_decode()
            and isinstance(indices, DeferredMtpSparseIndices)
            and is_sm103_tep()
        ):
            ddx_out = self._qsa4_ddx(q, k, v, kc, vc, loc, layer, forward_batch, metadata, indices, rows,
                                     output_gate, kv_prestored, qkf=qkf)
            if ddx_out is not None:
                return ddx_out
        k14 = (
            _K14_MTP_POOL_DECODE
            and mode.is_decode()
            and isinstance(indices, DeferredMtpSparseIndices)
            and _k14_tp_ok()
            and is_sm100_supported()
            and not kv_prestored
            and qsa_pool_decode.k14_admits(rows, kc, q, width)
        )
        if k.dtype != kc.dtype and not (k14 and _QSA4_K14F) and not (  # deferred casts: the stock casts
            _L44_KV_CAST_IN_PREPARE
            and not (_K14_MTP_POOL_DECODE and mode.is_decode() and _k14_tp_ok())
            and k.stride(-1) == v.stride(-1) == 1
            and (k.dim() == 2 or k.stride(-2) == v.stride(-2) == kc.shape[-1])
        ):
            k = k.to(kc.dtype)
            v = v.to(vc.dtype)
        if _L44_ELFOLD and k.dtype != kc.dtype and mode.is_decode():
            _l44_elfold_once("cast", rows)
        elif _DRAFT_KV_DEFER and k.dtype != kc.dtype and mode.is_decode() and rows not in _DRAFT_KV_DEFER_LOGGED:
            _DRAFT_KV_DEFER_LOGGED.add(rows)  # once per row count, at graph capture
            logger.info("DRAFT_KV_DEFER_ENGAGED rows=%d", rows)
        if k14:
            # MTP draft decode read straight from the FP8 pool (no packed copy).
            row_requests = metadata.row_req_pool_indices
            if row_requests is None:
                row_requests = forward_batch.req_pool_indices
            merge_gate = None
            if (
                _QSA4_K14F
                and output_gate is not None
                and output_gate.dtype == torch.bfloat16
                and output_gate.shape[0] == rows
                and output_gate.stride(-1) == 1
                and output_gate.numel() == rows * layer.tp_q_head_num * layer.head_dim
            ):
                merge_gate = output_gate.view(rows, layer.tp_q_head_num, layer.head_dim)
            _log_qsa_mtp_batched_once("K14 MTP pool decode", rows)
            if _QSA4_K14_TEP and get_parallel().tp_size != 1:
                _log_qsa_mtp_batched_once(
                    "QSA4 K14 TEP cast=%s gate=%s" % (k.dtype != kc.dtype, merge_gate is not None), rows)
            output = qsa_pool_decode.k14_mtp_lookup_pool_decode(
                q, kc, vc, k, v, loc, self.req_to_token_pool.req_to_token, row_requests,
                indices, metadata.sequence_lengths, layer.scaling, gate=merge_gate,
            )
            if merge_gate is not None:
                return output, True
            return output
        return self._forward_trtllm_sparse(
            q.reshape(rows, layer.tp_q_head_num, layer.head_dim),
            kc,
            vc,
            layer,
            forward_batch,
            metadata,
            (
                indices
                if isinstance(indices, DeferredMtpSparseIndices)
                else indices.to(torch.int32).contiguous()
            ),
            trtllm_decode,
            new_kv=(k, v, loc, width),
        )

    def _qsa4_ddx(self, q, k, v, kc, vc, loc, layer, forward_batch, metadata, indices, rows, output_gate,
                  prestored=False, qkf=None):
        """DDX (Rubin TEP): an MTP draft decode pass over the E4M3 pool in place: one cast write of the
        new K/V, then pool_decode_e4m3's lookup split-K (the stock packer's attended set) and the merge with the
        output gate. None (stock path) when the kernel does not serve the shape."""
        from sglang.srt.layers.attention.qsa import pool_decode_e4m3

        q3 = q.reshape(rows, layer.tp_q_head_num, layer.head_dim)
        if not (
            kc.dtype == vc.dtype == torch.float8_e4m3fn
            and k.dtype in (torch.bfloat16, kc.dtype)
            and v.dtype == k.dtype
            and metadata.sequence_lengths.dtype == torch.int32
            and loc.dtype == torch.int64
            and pool_decode_e4m3.supports_lookup(q3, kc, indices)
            and (prestored or k.dtype == kc.dtype or qsa_pool_decode.write_new_kv_e4m3_ok(kc, vc))
        ):
            if ("ddx-fallback", rows) not in _QSA_MTP_BATCHED_LOGGED:
                _QSA_MTP_BATCHED_LOGGED.add(("ddx-fallback", rows))
                logger.warning("QSA draft decode fallback rows=%d: stock pack + trtllm (kc %s k %s seqlens %s loc %s)", rows,
                               kc.dtype, k.dtype, metadata.sequence_lengths.dtype, loc.dtype)
            if qkf is not None:
                _qkf_materialize(qkf)
            return None
        row_requests = metadata.row_req_pool_indices
        if row_requests is None:
            row_requests = forward_batch.req_pool_indices
        merge_gate = None
        if (
            output_gate is not None
            and output_gate.dtype == torch.bfloat16
            and output_gate.shape[0] == rows
            and output_gate.stride(-1) == 1
            and output_gate.numel() == rows * layer.tp_q_head_num * layer.head_dim
        ):
            merge_gate = output_gate.view(rows, layer.tp_q_head_num, layer.head_dim)
        if qkf is not None:
            from sglang.srt.layers.attention.qsa import pool_decode_e4m3_qkf

            if prestored and merge_gate is not None and rows <= pool_decode_e4m3_qkf.MAX_ROWS:
                output = pool_decode_e4m3_qkf.sparse_decode_e4m3_lookup_qkf(
                    qkf, kc, vc, self.req_to_token_pool.req_to_token, row_requests, indices,
                    metadata.sequence_lengths, loc, layer.scaling, map_pf=is_sm107_tep(),
                )
                _log_qsa_mtp_batched_once("QSA12 QKF fold draft decode", rows)
                return output, True
            _qkf_materialize(qkf)
        k2, v2 = k.reshape(rows, -1), v.reshape(rows, -1)
        if prestored:  # QSA5 DDXF: the rope launch stored the new K/V
            pass
        elif k.dtype != kc.dtype:
            qsa_pool_decode.write_new_kv_e4m3(kc, vc, k2, v2, loc, rows, kc.shape[1], kc.shape[2], True,
                                              {"launch_pdl": True})
        else:
            qsa_pool_decode._qsa_write_new_kv[(rows, kc.shape[1])](
                kc, vc, k2, v2, loc, k2.stride(0), v2.stride(0), kc.shape[1], kc.shape[2], True,
                num_warps=1, launch_pdl=True,
            )
        _log_qsa_mtp_batched_once("QSA4 DDX cast=%s gate=%s prestored=%s" % (
            k.dtype != kc.dtype, merge_gate is not None, prestored), rows)
        output = pool_decode_e4m3.sparse_decode_e4m3_lookup(
            q3, kc, vc, self.req_to_token_pool.req_to_token, row_requests, indices, metadata.sequence_lengths, loc,
            layer.scaling, gate=merge_gate, q_post=prestored, map_pf=is_sm107_tep(),
        )
        if merge_gate is not None:
            return output, True
        return output

    def _l57_trts_verify(self, q, k, v, kc, vc, loc, layer, forward_batch, metadata, indices, output_gate,
                         kv_prestored):
        """SGLANG_Q38_QSA_TRT_SPLITK_GQA: the verify's sparse GQA on TRT's split-K kernel over the E4M3 pool in place."""
        from sglang.srt.layers.attention.qsa import gqa_splitk_cute as trts
        from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices

        rows = indices.shape[0]
        row_requests = metadata.row_req_pool_indices
        if row_requests is None:
            row_requests = forward_batch.req_pool_indices
        if not kv_prestored:
            if k.dtype != kc.dtype:  # deferred by _fused_kv_prefix (SGLANG_QSA_FUSED_FP8_KV_WRITE): one cast write
                qsa_pool_decode.write_new_kv_e4m3(
                    kc, vc, k.reshape(rows, -1), v.reshape(rows, -1), loc, rows, kc.shape[1], kc.shape[2], True,
                    {"launch_pdl": True},
                )
            else:
                k3, v3 = k.reshape(rows, -1), v.reshape(rows, -1)
                qsa_pool_decode._qsa_write_new_kv[(rows, kc.shape[1])](
                    kc, vc, k3, v3, loc, k3.stride(0), v3.stride(0), kc.shape[1], kc.shape[2], True,
                    num_warps=1, launch_pdl=True,
                )
        sel = getattr(indices, "_draft_extend_tokens", None)  # SGLANG_Q38_QSA_TRT_VERIFY_TOPK: the top-k launch already expanded
        if sel is None or _L57_TRT_TOPK_CHECK > len(_l57_check_done):
            own = expand_qsa_block_indices(
                indices, metadata.indexer_metadata.decode_logical_positions, metadata.sequence_lengths,
                self.compress_ratio, indices.shape[1] * self.compress_ratio,
            ).to(torch.int32)
            if sel is not None and not torch.cuda.is_current_stream_capturing():
                _l57_check_done.append(1)
                same = (sel.sort(dim=1).values == own.sort(dim=1).values).all(dim=1)
                logger.info("L57 trt topk check %d/%d rows=%d token sets equal %d/%d",
                            len(_l57_check_done), _L57_TRT_TOPK_CHECK, rows, int(same.sum()), rows)
            if sel is None:
                sel = own
        gate = None
        if (
            output_gate is not None
            and output_gate.dtype == torch.bfloat16
            and output_gate.shape[0] == rows
            and output_gate.stride(-1) == 1
            and output_gate.numel() == rows * layer.tp_q_head_num * layer.head_dim
        ):
            gate = output_gate.reshape(rows, layer.tp_q_head_num * layer.head_dim)
        q3 = q.reshape(rows, layer.tp_q_head_num, layer.head_dim)
        out = trts.sparse_gqa_decode(
            q3, kc.unsqueeze(2), vc.unsqueeze(2), self.req_to_token_pool.req_to_token, sel,
            row_requests, 1, layer.scaling, output_gate=gate, max_rows=_L57_TRTS_MAX_ROWS,
        ).reshape(rows, -1)
        key = (rows, getattr(indices, "_draft_extend_tokens", None) is not None)
        if key not in _l57_trts_logged:
            _l57_trts_logged.add(key)
            logger.info("L57 trts splitk engaged rows=%d q_heads=%d kv_heads=%d width=%d gate=%s pre_sel=%s",
                        rows, layer.tp_q_head_num, kc.shape[1], sel.shape[1], gate is not None,
                        getattr(indices, "_draft_extend_tokens", None) is not None)
        if output_gate is not None:
            if gate is None:
                return out, False
            return out, True
        return out

    def _qsa_fp8_pool_verify(
        self, union, q, k, v, kc, vc, loc, layer, forward_batch, metadata, indices, width,
        kv_prestored,
    ):
        """SGLANG_QSA_FP8_POOL_VERIFY: a topk-1 verify's sparse attention read from an FP8
        pool, each request's union of rows once. k/v are already cast to the pool dtype; E4M3
        widens to BF16 exactly with no k/v scale, as trtllm reads the packed rows
        (bmm1_scale = layer.scaling, bmm2_scale = 1.0)."""
        rows = indices.shape[0]
        row_requests = metadata.row_req_pool_indices
        if row_requests is None:
            row_requests = forward_batch.req_pool_indices
        union.log_engaged(rows, width, kc.shape[1], q.device)
        verify = union.qsa_pool_union_decode
        if _QSA_FP8_POOL_VERIFY_WS:
            if torch.cuda.get_device_capability(q.device) == (10, 3):
                # GB300's ring and split choice; every other device keeps pool_union_ws.
                from sglang.srt.layers.attention.qsa import (
                    pool_union_ws_sm103 as pool_union_ws,
                )
            else:
                from sglang.srt.layers.attention.qsa import pool_union_ws

            verify = pool_union_ws.qsa_pool_union_decode_ws
        return verify(
            q.reshape(rows, layer.tp_q_head_num, layer.head_dim),
            kc,
            vc,
            k,
            v,
            loc,
            self.req_to_token_pool.req_to_token,
            row_requests,
            indices.to(torch.int32).contiguous(),
            metadata.sequence_lengths,
            metadata.indexer_metadata.decode_logical_positions,
            width,
            layer.scaling,
            ratio=self.compress_ratio,
            write_new_kv=not kv_prestored,
            **union.LAUNCH,
        )

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer,
        forward_batch,
        save_kv_cache: bool = True,
        topk_indices: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if topk_indices is None:
            raise ValueError("QSA sparse attention requires topk_indices")
        qkf = kwargs.get("q38_qkf")  # QSA12 QKF: q / k / gate still to be produced (fold or materialize)
        cp = getattr(forward_batch, "attn_cp_metadata", None) is not None and is_cp_active(forward_batch)
        if _DEFER_EXPAND and (
            cp
            or not save_kv_cache
            or not q.is_cuda
            or self._is_speculative_paged_mode(forward_batch.forward_mode)
            or topk_indices.dtype != torch.int32
            or not topk_indices.is_contiguous()
        ):
            _flush_expand()  # only the prefill union path below reads the block ids instead
        if cp:
            if qkf is not None:
                _qkf_materialize(qkf)
            return self._forward_extend_cp(
                q, k, v, layer, forward_batch, topk_indices, save_kv_cache
            )
        if save_kv_cache:
            fused_output = self._try_fused_kv_attention(
                q, k, v, layer, forward_batch, topk_indices,
                output_gate=kwargs.get("q38_output_gate"),
                kv_prestored=bool(kwargs.get("q38_kv_prestored", False)),
                qkf=qkf,
            )
            if fused_output is not None:
                return fused_output
            prestored = bool(kwargs.get("q38_kv_prestored", False))
            if is_sm107_tep():
                dex_output = self._qsa4_dex(q, k, v, layer, forward_batch, topk_indices,
                                            kwargs.get("q38_output_gate"), prestored=prestored, qkf=qkf)
                if dex_output is not None:
                    return dex_output
        if qkf is not None and not qkf.used:
            _qkf_materialize(qkf)
        if save_kv_cache:
            if _QSA_DRAFT_EXTEND_UNION and not kwargs.get("q38_kv_prestored", False):
                union_output = self._qsa_draft_extend_union(q, k, v, layer, forward_batch, topk_indices)
                if union_output is not None:
                    return union_output
            if not ((_L44_ELFOLD or _PF_CASTSTORE)
                    and self._l44_elfold_store(k, v, layer, forward_batch)):
                self.kv_layers.layer(layer.layer_id).store(
                    layer, forward_batch.out_cache_loc, k, v
                )
        q = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        num_output_rows = q.shape[0]
        num_valid_rows = topk_indices.shape[0]
        if num_valid_rows > num_output_rows:
            raise ValueError(
                "QSA top-k rows exceed query rows: "
                f"topk={num_valid_rows}, query={num_output_rows}"
            )
        # DP attention may pad q beyond the indexer's query rows.
        # The kernels see only valid rows; the output is zero-padded to q's row count.
        q = q[:num_valid_rows]
        if self._is_speculative_paged_mode(forward_batch.forward_mode):
            output = self._forward_paged_attention(
                q, layer, forward_batch, topk_indices
            )
            return self._pad_extend_output(output, num_output_rows)
        if not q.is_cuda:
            metadata = self._resolve_metadata(forward_batch)
            slots = self._logical_to_physical(topk_indices, metadata)
            pool = self.token_to_kv_pool
            output = qsa_sparse_attention(
                q,
                pool.layer_router.read(layer.layer_id).key(),
                pool.layer_router.read(layer.layer_id).value(),
                slots,
                layer.scaling,
            )
            return self._pad_extend_output(output, num_output_rows)

        topk_indices = topk_indices.to(torch.int32).contiguous()
        layer_meta = (
            self._prefill_layer_meta(forward_batch)
            if (is_sm103() or is_sm107()) and not torch.cuda.is_current_stream_capturing()
            else None
        )
        if layer_meta is not None and layer_meta[1] is not None:
            extend_lens, sequence_lens, prefix_lens, cu_seqlens_q = layer_meta[1]
        else:
            extend_lens = [int(x) for x in forward_batch.extend_seq_lens_cpu]
            sequence_lens = [int(x) for x in forward_batch.seq_lens_cpu]
            prefix_lens = [
                sequence_lens[i] - extend_lens[i] for i in range(len(extend_lens))
            ]
            cu_seqlens_q = F.pad(
                forward_batch.extend_seq_lens.to(q.device, dtype=torch.int32).cumsum(0),
                (1, 0),
            ).contiguous()
            if layer_meta is not None:
                layer_meta[1] = (extend_lens, sequence_lens, prefix_lens, cu_seqlens_q)
        union_out = (
            self._union_prefill_out(q, forward_batch, num_output_rows)
            if qsa_union_prefill.ENABLED and _QSA_UNION_PREFILL_OUT_ALIAS
            else None
        )
        if not any(prefix_lens):
            if qsa_union_prefill.ENABLED:
                output = self._qsa_union_cold_prefill(
                    q=q.contiguous(),
                    out=union_out,
                    k=k[:num_valid_rows].contiguous(),
                    v=v[:num_valid_rows].contiguous(),
                    layer=layer,
                    forward_batch=forward_batch,
                    topk_indices=topk_indices,
                    cu_seqlens_q=cu_seqlens_q,
                    extend_lens=extend_lens,
                    sequence_lens=sequence_lens,
                )
                if output is not None:
                    return self._pad_extend_output(output, num_output_rows)
            _flush_expand()
            output = sparse_gqa_fwd_interface_triton(
                q.contiguous(),
                k[:num_valid_rows].contiguous(),
                v[:num_valid_rows].contiguous(),
                max(sequence_lens, default=1),
                topk_indices,
                cu_seqlens_q,
                layer.scaling,
            )
            return self._pad_extend_output(output, num_output_rows)

        # Current-chunk K/V has already been committed to the cache above.
        pool = self.token_to_kv_pool
        max_q = None
        if layer_meta is not None and layer_meta[2] is not None:
            sequence_lens_tensor, cu_seqlens_k, max_q = layer_meta[2]
        else:
            if self._prefill_host_path and not torch.cuda.is_current_stream_capturing():
                # Staged in pinned memory, so the copy does not drain the stream; max_q
                # is the host max of the lens cu_seqlens_q is built from.
                sequence_lens_tensor = async_h2d(
                    sequence_lens, dtype=torch.int32, device=q.device
                )
                if len(extend_lens) == forward_batch.extend_seq_lens.shape[0]:
                    max_q = max(extend_lens)
            else:
                sequence_lens_tensor = torch.tensor(
                    sequence_lens, dtype=torch.int32, device=q.device
                )
            cu_seqlens_k = F.pad(sequence_lens_tensor.cumsum(0), (1, 0)).contiguous()
            if layer_meta is not None:
                layer_meta[2] = (sequence_lens_tensor, cu_seqlens_k, max_q)
        if _K31_PACK_MAX_MB > 0:
            output = self._k31_grouped_chunk_prefill(
                q=q.contiguous(),
                out=union_out,
                layer=layer,
                forward_batch=forward_batch,
                topk_indices=topk_indices,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                extend_lens=extend_lens,
                sequence_lens=sequence_lens,
                sequence_lens_tensor=sequence_lens_tensor,
                max_q=max_q,
            )
            if output is not None:
                return self._pad_extend_output(output, num_output_rows)
        if qsa_union_prefill.ENABLED:
            output = self._qsa_union_chunk_prefill(
                q=q.contiguous(),
                out=union_out,
                layer=layer,
                forward_batch=forward_batch,
                topk_indices=topk_indices,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                extend_lens=extend_lens,
                sequence_lens=sequence_lens,
                sequence_lens_tensor=sequence_lens_tensor,
                max_q=max_q,
            )
            if output is not None:
                return self._pad_extend_output(output, num_output_rows)
        _flush_expand()
        if qsa_tma_prefill.ENABLED:
            output = self._qsa_tma_chunk_prefill(
                q=q.contiguous(),
                layer=layer,
                forward_batch=forward_batch,
                topk_indices=topk_indices,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                sequence_lens=sequence_lens,
                sequence_lens_tensor=sequence_lens_tensor,
                max_q=max_q,
            )
            if output is not None:
                return self._pad_extend_output(output, num_output_rows)
        packed_k, packed_v = pack_qsa_prefill_kv(
            k=pool.layer_router.read(layer.layer_id).key(),
            v=pool.layer_router.read(layer.layer_id).value(),
            req_to_token=self.req_to_token_pool.req_to_token,
            req_indices=forward_batch.req_pool_indices,
            cu_k=cu_seqlens_k,
            total_k=sum(sequence_lens),
            max_k=max(sequence_lens, default=1),
            output_dtype=q.dtype,
        )
        output = sparse_gqa_fwd_interface_triton_ck(
            q.contiguous(),
            packed_k,
            packed_v,
            topk_indices,
            cu_seqlens_q,
            cu_seqlens_k,
            sequence_lens_tensor,
            layer.scaling,
            max_q=max_q,
        )
        return self._pad_extend_output(output, num_output_rows)

    def _l44_elfold_store(self, k, v, layer, forward_batch):
        """SGLANG_L44_ELFOLD: a draft extend's BF16 k/v go into the FP8 pool through one cast write
        (_qsa_write_new_kv_e4m3, checked equal to torch's cast) instead of two casts + store_kvcache.
        False keeps the stock store."""
        loc = forward_batch.out_cache_loc
        mode = forward_batch.forward_mode
        prefill = mode.is_extend_or_draft_extend_or_mixed() and _pf_caststore_on()
        if not (
            (prefill or (_L44_ELFOLD and mode.is_draft_extend_v2()))
            and self._fused_kv_pool_eligible
            and k is not None
            and v is not None
            and k.is_cuda
            and k.dtype == v.dtype == torch.bfloat16
            and isinstance(loc, torch.Tensor)
            and loc.ndim == 1
            and loc.is_contiguous()
            and 0 < loc.numel() == k.shape[0] == v.shape[0]
        ):
            return False
        kc = self.token_to_kv_pool.layer_router.read(layer.layer_id).key()
        vc = self.token_to_kv_pool.layer_router.read(layer.layer_id).value()
        if not (
            kc.ndim == 3
            and vc.shape == kc.shape
            and kc.is_contiguous()
            and vc.is_contiguous()
            and kc.dtype == vc.dtype == torch.float8_e4m3fn
        ):
            return False
        rows, (heads, dim) = loc.numel(), kc.shape[1:]
        flat = []
        for t in (k, v):
            if t.numel() != rows * heads * dim or t.stride(-1) != 1:
                return False
            if t.dim() == 3 and not (t.shape[1:] == (heads, dim) and t.stride(1) == dim):
                return False
            if t.dim() not in (2, 3):
                return False
            flat.append(t.as_strided((rows, heads * dim), (t.stride(0), 1)))
        if not qsa_pool_decode.write_new_kv_e4m3_ok(kc, vc):
            return False
        if prefill:
            if (heads * dim) & (heads * dim - 1):
                return False
            qsa_pool_decode.write_kv_e4m3_rows(kc, vc, flat[0], flat[1], loc, rows, heads * dim)
            if "prefill" not in _L44_ELFOLD_LOGGED:
                _L44_ELFOLD_LOGGED.add("prefill")
                logger.info("Q38_PREFILL_KV_CASTSTORE engaged rows=%d width=%d", rows, heads * dim)
            return True
        qsa_pool_decode._qsa_write_new_kv_e4m3[(rows, heads)](
            kc, vc, flat[0], flat[1], loc, flat[0].stride(0), flat[1].stride(0), heads, dim, False,
            num_warps=1,
        )
        _l44_elfold_once("cast", rows)
        return True

    def _k14_extend_selected(self, q, k, v, kc, vc, loc, layer, forward_batch, metadata, indices, rows):
        """SGLANG_K14_DRAFT_EXTEND_SELECT_ATTN (with SGLANG_K14_DRAFT_EXTEND_PRUNE): write every row's new
        K/V, then attend only each request's select_index row (the one the lm_head and the next draft step
        read) over its valid selected tokens, read from the FP8 pool. Returns [B, QH*256] and marks the
        batch (forward_batch._k14_attn_selected) so the layer gathers the gate and the streams to those rows;
        None keeps the union path."""
        select = getattr(forward_batch.spec_info, "select_index", None)
        if (
            select is None
            or getattr(forward_batch, "_q38_full_tail", False)
            or select.numel() >= rows
            # the model gathers the streams only above 128 rows (no HC gate partials there)
            or rows <= 128
            or not qsa_pool_decode.k14_admits(select.numel(), kc, q, 1)
        ):
            return None
        kv_heads = kc.shape[1]
        pdl_kw = {"launch_pdl": True}
        nk = k.reshape(rows, kv_heads * 256)
        nv = v.reshape(rows, kv_heads * 256)
        if k.dtype == kc.dtype:
            qsa_pool_decode._qsa_write_new_kv[(rows, kv_heads)](
                kc, vc, nk, nv, loc, nk.stride(0), nv.stride(0), kv_heads, 256, True, num_warps=1, **pdl_kw
            )
        else:
            qsa_pool_decode.write_new_kv_e4m3(kc, vc, nk, nv, loc, rows, kv_heads, 256, True, pdl_kw)
        select = select.to(torch.int64)
        if rows not in _DRAFT_EXTEND_UNION_LOGGED:
            _DRAFT_EXTEND_UNION_LOGGED.add(rows)
            logger.info("K14 draft-extend selected-row attention engaged rows=%d selected=%d", rows, select.numel())
        output = qsa_pool_decode.k14_selected_rows_attend(
            q.reshape(rows, layer.tp_q_head_num, layer.head_dim).index_select(0, select),
            kc,
            vc,
            loc.index_select(0, select),
            self.req_to_token_pool.req_to_token,
            metadata.row_req_pool_indices.index_select(0, select),
            indices.index_select(0, select),
            metadata.sequence_lengths.index_select(0, select),
            layer.scaling,
        )
        forward_batch._k14_attn_selected = True
        return output

    def _qsa4_dex(self, q, k, v, layer, forward_batch, indices, output_gate, prestored=False, qkf=None):
        """DEX (Rubin TEP): a CUDA-graph spec-v2 draft extend (four rows per request in position order,
        as target verify) attends on the verify's E4M3 pool path (_pool_e4m3_verify: write the new K/V, split-K over
        the block selection + the uncompressed tail, merge with the output gate) instead of store +
        _forward_paged_attention (valid counts, _compact_kv, trtllm decode) + fused_sigmoid_mul. The block selection
        is draft_extend_union.block_indices_of(indices); same attended set (see draft_extend_union). None keeps the
        stock path."""
        from sglang.srt.layers.attention.qsa import draft_extend_union

        ratio = self.compress_ratio
        profile = self.qsa_profile
        mode = forward_batch.forward_mode
        if not (
            mode.is_draft_extend_v2()
            and is_sm103_tep()
            and self._fused_kv_pool_eligible
            and q.is_cuda
            and q.dtype == torch.bfloat16
            and k is not None
            and v is not None
            and int(getattr(forward_batch.spec_info, "topk", 1) or 1) == 1
            and isinstance(indices, torch.Tensor)
            and profile is not None
            and profile.budget == profile.block_topk * ratio
            and indices.dim() == 2
            and indices.shape[1] == profile.budget + ratio - 1
        ):
            return None
        rows = indices.shape[0]
        metadata = self._resolve_metadata(forward_batch)
        indexer = metadata.indexer_metadata
        loc = forward_batch.out_cache_loc
        width = draft_extend_union.WIDTH
        if rows != forward_batch.req_pool_indices.numel() * width:
            # MTP k4/k5 (untested): the draft extend's num_tokens_per_req (k + 1) rows a request; k3 keeps 4.
            width = int(getattr(forward_batch.spec_info, "num_tokens_per_req", 0) or 0) or width
        if not (
            metadata.is_cuda_graph
            and 0 < rows <= _QSA_POOL_E4M3_MAX_ROWS
            and q.shape[0] == rows
            and rows == forward_batch.req_pool_indices.numel() * width
            and indexer is not None
            and indexer.decode_logical_positions is not None
            and metadata.row_req_pool_indices is not None
            and metadata.row_req_pool_indices.numel() == rows
            and metadata.sequence_lengths.numel() == rows
            and isinstance(loc, torch.Tensor)
            and loc.ndim == 1
            and loc.numel() == rows
            and loc.is_contiguous()
        ):
            return None
        kc = self.token_to_kv_pool.layer_router.read(layer.layer_id).key()
        vc = self.token_to_kv_pool.layer_router.read(layer.layer_id).value()
        if not (
            kc.ndim == 3
            and vc.shape == kc.shape
            and kc.is_contiguous()
            and vc.is_contiguous()
            and kc.shape[-1] == 256
            and kc.dtype == vc.dtype == torch.float8_e4m3fn
        ):
            return None
        if not prestored:
            k = k.reshape(rows, kc.shape[1], 256)
            v = v.reshape(rows, kc.shape[1], 256)
            if not (
                k.dtype == v.dtype == torch.bfloat16
                and k.stride(1) == v.stride(1) == 256
                and k.stride(2) == v.stride(2) == 1
                and qsa_pool_decode.write_new_kv_e4m3_ok(kc, vc)
            ):
                k = k.to(kc.dtype)
                v = v.to(vc.dtype)
            if k.stride(1) != 256 or v.stride(1) != 256 or k.stride(2) != 1 or v.stride(2) != 1:
                return None
        tok_in = is_sm107_tep() and indices.dtype == torch.int32 and indices.is_contiguous()
        blocks = indices if tok_in else draft_extend_union.block_indices_of(
            indices, ratio=ratio, block_topk=profile.block_topk)
        _log_qsa_mtp_batched_once(
            "QSA4 DEX draft extend on the E4M3 pool path (cast=%s gate=%s tok_in=%s prestored=%s)"
            % (not prestored and k.dtype != kc.dtype, output_gate is not None, tok_in, prestored), rows)
        # prestored (QSA5 DEXF): the rope launch stored the new K/V and may be the split-K's PDL predecessor, so q
        # is read after the wait.
        return self._pool_e4m3_verify(
            q, k, v, layer, forward_batch, metadata, indexer, blocks, kc, vc, loc, rows,
            width, output_gate, prestored, tok_in=tok_in, q_post=prestored, qkf=qkf,
        )

    def _qsa_draft_extend_union(self, q, k, v, layer, forward_batch, indices):
        """SGLANG_ENABLE_QSA_DRAFT_EXTEND_UNION: a CUDA-graph spec-v2 draft extend (four rows per request in
        position order) stores its new K/V and attends on the verify's FP8 pool-union path
        (qsa/draft_extend_union.py), in place of store + _forward_paged_attention; None keeps the stock path."""
        from sglang.srt.layers.attention.qsa import draft_extend_union

        ratio = self.compress_ratio
        profile = self.qsa_profile
        if not (
            forward_batch.forward_mode.is_draft_extend_v2()
            and self._fused_kv_pool_eligible
            and q.is_cuda
            and k is not None
            and v is not None
            and _qsa_attn_tp1()
            and is_sm100_supported()
            and isinstance(indices, torch.Tensor)
            and profile is not None
            and profile.budget == profile.block_topk * ratio
            and indices.dim() == 2
            and indices.shape[1] == profile.budget + ratio - 1
        ):
            return None
        rows = indices.shape[0]
        metadata = self._resolve_metadata(forward_batch)
        indexer = metadata.indexer_metadata
        loc = forward_batch.out_cache_loc
        if not (
            metadata.is_cuda_graph
            and q.shape[0] == rows
            and rows == forward_batch.req_pool_indices.numel() * draft_extend_union.WIDTH
            and indexer is not None
            and indexer.decode_logical_positions is not None
            and metadata.row_req_pool_indices is not None
            and metadata.row_req_pool_indices.numel() == rows
            and metadata.sequence_lengths.numel() == rows
            and isinstance(loc, torch.Tensor)
            and loc.ndim == 1
            and loc.numel() == rows
            and loc.is_contiguous()
        ):
            return None
        kc = self.token_to_kv_pool.layer_router.read(layer.layer_id).key()
        vc = self.token_to_kv_pool.layer_router.read(layer.layer_id).value()
        if not (
            kc.ndim == 3
            and vc.shape == kc.shape
            and kc.is_contiguous()
            and vc.is_contiguous()
            and kc.shape[-1] == 256
            and vc.dtype == kc.dtype
            and draft_extend_union.admits(rows, kc.dtype, q.dtype)
        ):
            return None
        k = k.reshape(rows, kc.shape[1], 256)
        v = v.reshape(rows, kc.shape[1], 256)
        if not (
            qsa_pool_decode.FUSED_FP8_KV_WRITE
            and k.dtype == v.dtype == torch.bfloat16
            and k.stride(1) == v.stride(1) == 256
            and k.stride(2) == v.stride(2) == 1
            and qsa_pool_decode.write_new_kv_e4m3_ok(kc, vc)
        ):
            k = k.to(kc.dtype)
            v = v.to(vc.dtype)
        if k.stride(1) != 256 or v.stride(1) != 256 or k.stride(2) != 1 or v.stride(2) != 1:
            return None
        if _K14_EXTEND_SELECT:
            selected = self._k14_extend_selected(q, k, v, kc, vc, loc, layer, forward_batch, metadata, indices, rows)
            if selected is not None:
                return selected
        if rows not in _DRAFT_EXTEND_UNION_LOGGED:  # once per row count, at graph capture
            _DRAFT_EXTEND_UNION_LOGGED.add(rows)
            logger.info(
                "SGLANG_ENABLE_QSA_DRAFT_EXTEND_UNION engaged rows=%d requests=%d kv_heads=%d kv_write=%s",
                rows, rows // draft_extend_union.WIDTH, kc.shape[1],
                "e4m3_fused" if k.dtype != kc.dtype else "cast",
            )
        return draft_extend_union.attend(
            q=q.reshape(rows, layer.tp_q_head_num, layer.head_dim),
            k_new=k,
            v_new=v,
            k_cache=kc,
            v_cache=vc,
            loc=loc,
            req_to_token=self.req_to_token_pool.req_to_token,
            row_requests=metadata.row_req_pool_indices,
            token_indices=indices,
            sequence_lens=metadata.sequence_lengths,
            query_positions=indexer.decode_logical_positions,
            scale=layer.scaling,
            ratio=ratio,
            block_topk=profile.block_topk,
        )

    def _k31_grouped_chunk_prefill(
        self,
        *,
        q,
        layer,
        forward_batch,
        topk_indices,
        cu_seqlens_q,
        cu_seqlens_k,
        extend_lens,
        sequence_lens,
        sequence_lens_tensor,
        max_q,
        out=None,
    ):
        """SGLANG_QSA_PREFILL_PACK_MAX_MB=N (default off): a chunk prefill whose BF16 K + V pack
        would pass N MiB is packed and attended in consecutive request groups under N (a request is
        never split), so the pack peaks at max(N MiB, the longest request's) instead of the whole
        batch's contexts (a multi-million-token batch's pack can otherwise run the MTP draft extend out of memory).

        Bitwise to one pass: the pack copies per token; each kernel computes a (row, KV head) from its
        own request's packed rows only; and every group runs the kernel and tile the one-pass code
        picks for the whole batch (union with the batch's kv_max; TMA, or stock with the tile of the
        batch's row count). None keeps the one-pass code."""
        n = len(sequence_lens)
        if (
            n < 2
            or torch.cuda.is_current_stream_capturing()
            or len(extend_lens) != n
            or sum(extend_lens) != q.shape[0]
            or topk_indices.shape[0] != q.shape[0]
            or forward_batch.req_pool_indices.numel() != n
            or cu_seqlens_q.numel() != n + 1
            or cu_seqlens_k.numel() != n + 1
        ):
            return None
        layer_kv = self.token_to_kv_pool.layer_router.read(layer.layer_id)
        heads, dim = layer_kv.key().shape[1:]
        cap = max(1, (_K31_PACK_MAX_MB << 20) // (2 * heads * dim * q.element_size()))
        total_k = sum(sequence_lens)
        if total_k <= cap:
            return None
        rows = q.shape[0]
        kv_max = max(sequence_lens)
        if qsa_union_prefill.ENABLED and qsa_union_prefill.applies(
            q,
            topk_indices,
            kv_heads=heads,
            kv_dtype=q.dtype,
            extend_lens=extend_lens,
            kv_max=kv_max,
            total_k=total_k,
        ):
            path = "union"
        elif qsa_tma_prefill.ENABLED and max_q is not None:
            path = "tma"  # or stock where the TMA kernel does not apply (decided on the first pack)
        else:
            path = "stock"
        if path != "union":
            _flush_expand()
        groups = _k31_request_groups(sequence_lens, cap)
        if path not in _K31_LOGGED:
            _K31_LOGGED.add(path)
            logger.info(
                "K31 prefill pack in %d request groups (path %s, cap %d MiB = %d tokens, total %d tokens, "
                "%d requests, %d rows) (SGLANG_QSA_PREFILL_PACK_MAX_MB)",
                len(groups), path, _K31_PACK_MAX_MB, cap, total_k, n, rows,
            )
        q_off, k_off = [0], [0]
        for e, s in zip(extend_lens, sequence_lens):
            q_off.append(q_off[-1] + int(e))
            k_off.append(k_off[-1] + int(s))
        result = out if out is not None and path == "union" else torch.empty_like(q)
        grid_q = max_q if max_q is not None else max(extend_lens)
        req = forward_batch.req_pool_indices
        use_tma = None
        for r0, r1 in groups:
            q0, q1 = q_off[r0], q_off[r1]
            cu_q = cu_seqlens_q[r0 : r1 + 1] - q0
            cu_k = cu_seqlens_k[r0 : r1 + 1] - k_off[r0]
            if path == "union":
                o = self._qsa_union_chunk_prefill_one(
                    q=q[q0:q1],
                    layer=layer,
                    req_indices=req[r0:r1],
                    topk_indices=topk_indices[q0:q1],
                    cu_seqlens_q=cu_q,
                    cu_seqlens_k=cu_k,
                    extend_lens=extend_lens[r0:r1],
                    sequence_lens=sequence_lens[r0:r1],
                    sequence_lens_tensor=sequence_lens_tensor[r0:r1],
                    max_q=max_q,
                    out=result[q0:q1],
                    kv_max=kv_max,
                )
                if o is None:
                    raise RuntimeError("K31 union prefill group fell back after the batch was admitted")
            else:
                packed_k, packed_v = pack_qsa_prefill_kv(
                    k=layer_kv.key(),
                    v=layer_kv.value(),
                    req_to_token=self.req_to_token_pool.req_to_token,
                    req_indices=req[r0:r1],
                    cu_k=cu_k,
                    total_k=k_off[r1] - k_off[r0],
                    max_k=kv_max,
                    output_dtype=q.dtype,
                )
                if use_tma is None:
                    # the one-pass choice: _get_best_config of the batch's rows, the pack's layout
                    use_tma = path == "tma" and qsa_tma_prefill.applies(
                        q, packed_k, packed_v, topk_indices
                    )
                kernel_args = (
                    q[q0:q1],
                    packed_k,
                    packed_v,
                    topk_indices[q0:q1],
                    cu_q,
                    cu_k,
                    sequence_lens_tensor[r0:r1],
                    layer.scaling,
                )
                if use_tma:
                    o = qsa_tma_prefill.chunk_prefill(*kernel_args, max_q=grid_q)
                else:
                    o = _k31_triton_ck(*kernel_args, max_q=grid_q, config_rows=rows)
                # free this group's pack before the next group packs
                del kernel_args, packed_k, packed_v
            if o.data_ptr() != result[q0:q1].data_ptr():
                result[q0:q1].copy_(o.view(result[q0:q1].shape))
        return result

    def _qsa_union_chunk_prefill(
        self,
        *,
        q,
        layer,
        forward_batch,
        topk_indices,
        cu_seqlens_q,
        cu_seqlens_k,
        extend_lens,
        sequence_lens,
        sequence_lens_tensor,
        max_q,
        out=None,
    ):
        """SGLANG_ENABLE_QSA_UNION_PREFILL: the stock pack, then row-group union attention on
        tcgen05 (qsa/union_prefill.py; not bitwise). None keeps the code below.

        SGLANG_K14_UNION_PACK_MAX_TOKENS=N (default off): a batch whose contexts sum past N
        tokens is packed and attended in consecutive request groups of at most N context tokens
        (a request is never split), so the BF16 pack peaks at N rows instead of every context of
        the batch. Bitwise to one pass: the pack is per token, the union groups are per request,
        and every group keeps the batch's kv_max (same union capacity and bitmap width)."""
        cap = _K14_UNION_PACK_MAX_TOKENS
        if (
            cap <= 0
            or torch.cuda.is_current_stream_capturing()
            or len(sequence_lens) < 2
            or sum(sequence_lens) <= cap
            or len(extend_lens) != len(sequence_lens)
            or sum(int(n) for n in extend_lens) != q.shape[0]
            or forward_batch.req_pool_indices.numel() != len(sequence_lens)
            or cu_seqlens_q.numel() != len(sequence_lens) + 1
            or cu_seqlens_k.numel() != len(sequence_lens) + 1
        ):
            return self._qsa_union_chunk_prefill_one(
                q=q, layer=layer, req_indices=forward_batch.req_pool_indices,
                topk_indices=topk_indices, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
                extend_lens=extend_lens, sequence_lens=sequence_lens,
                sequence_lens_tensor=sequence_lens_tensor, max_q=max_q, out=out,
            )
        kv_max = max(sequence_lens, default=1)
        if not qsa_union_prefill.applies(
            q, topk_indices,
            kv_heads=self.token_to_kv_pool.layer_router.read(layer.layer_id).key().shape[1],
            kv_dtype=q.dtype, extend_lens=extend_lens, kv_max=kv_max, total_k=sum(sequence_lens),
        ):
            return None
        groups, start, tok = [], 0, 0
        for i, n in enumerate(sequence_lens):
            if i > start and tok + n > cap:
                groups.append((start, i))
                start, tok = i, 0
            tok += n
        groups.append((start, len(sequence_lens)))
        if not getattr(self, "_k14_pack_logged", False):
            self._k14_pack_logged = True
            logger.info("K14 union prefill pack in %d request groups (cap %d tokens, total %d, %d requests)",
                        len(groups), cap, sum(sequence_lens), len(sequence_lens))
        result = out
        q_off = [0]
        for n in extend_lens:
            q_off.append(q_off[-1] + int(n))
        k_off = [0]
        for n in sequence_lens:
            k_off.append(k_off[-1] + int(n))
        for r0, r1 in groups:
            q0, q1 = q_off[r0], q_off[r1]
            group_out = None if result is None else result[q0:q1]
            o = self._qsa_union_chunk_prefill_one(
                q=q[q0:q1], layer=layer, req_indices=forward_batch.req_pool_indices[r0:r1],
                topk_indices=topk_indices[q0:q1],
                cu_seqlens_q=cu_seqlens_q[r0:r1 + 1] - q0,
                cu_seqlens_k=cu_seqlens_k[r0:r1 + 1] - k_off[r0],
                extend_lens=extend_lens[r0:r1], sequence_lens=sequence_lens[r0:r1],
                sequence_lens_tensor=sequence_lens_tensor[r0:r1], max_q=max_q, out=group_out,
                kv_max=kv_max,
            )
            if o is None:
                raise RuntimeError("K14 union prefill group fell back after the batch was admitted")
            if result is None:
                result = o.new_empty((q.shape[0],) + tuple(o.shape[1:]))
            if o.data_ptr() != result[q0:q1].data_ptr():
                result[q0:q1].copy_(o.view(result[q0:q1].shape))
        return result

    def _qsa_union_chunk_prefill_one(
        self,
        *,
        q,
        layer,
        req_indices,
        topk_indices,
        cu_seqlens_q,
        cu_seqlens_k,
        extend_lens,
        sequence_lens,
        sequence_lens_tensor,
        max_q,
        out=None,
        kv_max=None,
    ):
        if torch.cuda.is_current_stream_capturing():
            return None
        layer_kv = self.token_to_kv_pool.layer_router.read(layer.layer_id)
        grouped = kv_max is not None  # a request group of a batch that passed applies() whole
        if kv_max is None:
            kv_max = max(sequence_lens, default=1)
        total_k = sum(sequence_lens)
        if not grouped and not qsa_union_prefill.applies(
            q,
            topk_indices,
            kv_heads=layer_kv.key().shape[1],
            kv_dtype=q.dtype,
            extend_lens=extend_lens,
            kv_max=kv_max,
            total_k=total_k,
        ):
            return None
        packed_k, packed_v = pack_qsa_prefill_kv(
            k=layer_kv.key(),
            v=layer_kv.value(),
            req_to_token=self.req_to_token_pool.req_to_token,
            req_indices=req_indices,
            cu_k=cu_seqlens_k,
            total_k=total_k,
            max_k=kv_max,
            output_dtype=q.dtype,
        )
        kernel_args = (
            q,
            packed_k,
            packed_v,
            topk_indices,
            cu_seqlens_q,
            cu_seqlens_k,
            sequence_lens_tensor,
            layer.scaling,
        )
        if not qsa_union_prefill.kv_ok(packed_k, packed_v):
            _flush_expand()
            return sparse_gqa_fwd_interface_triton_ck(*kernel_args, max_q=max_q)
        up = _qsa_union_prefill_for(q.device)
        if up is not qsa_union_prefill:
            _flush_expand()  # only qsa_union_prefill takes the block ids
        up.log_once(q, packed_k, topk_indices)

        def run_ref():
            if max_q is not None and qsa_tma_prefill.applies(
                q, packed_k, packed_v, topk_indices
            ):
                return qsa_tma_prefill.chunk_prefill(*kernel_args, max_q=max_q)
            return sparse_gqa_fwd_interface_triton_ck(*kernel_args, max_q=max_q)

        return qsa_union_prefill.checked(
            lambda: up.union_prefill(
                *kernel_args, extend_lens=extend_lens, kv_max=kv_max, out=out
            ),
            run_ref,
            q.shape[0],
            kv_max,
            "replaced",
        )

    def _qsa_union_cold_prefill(
        self,
        *,
        q,
        k,
        v,
        layer,
        forward_batch,
        topk_indices,
        cu_seqlens_q,
        extend_lens,
        sequence_lens,
        out=None,
    ):
        """SGLANG_ENABLE_QSA_UNION_PREFILL on a pass without cached prefixes: the chunk's own K/V
        are the context. None keeps the stock kernel."""
        if torch.cuda.is_current_stream_capturing():
            return None
        kv_max = max(extend_lens, default=1)
        if not qsa_union_prefill.applies(
            q,
            topk_indices,
            kv_heads=k.shape[1],
            kv_dtype=k.dtype,
            extend_lens=extend_lens,
            kv_max=kv_max,
            total_k=k.shape[0],
        ):
            return None
        if k.ndim != 3 or v.dtype != k.dtype or not qsa_union_prefill.kv_ok(k, v):
            return None
        up = _qsa_union_prefill_for(q.device)
        if up is not qsa_union_prefill:
            _flush_expand()  # only qsa_union_prefill takes the block ids
        up.log_once(q, k, topk_indices)
        kv_lens = forward_batch.extend_seq_lens.to(q.device, dtype=torch.int32)
        return qsa_union_prefill.checked(
            lambda: up.union_prefill(
                q,
                k,
                v,
                topk_indices,
                cu_seqlens_q,
                cu_seqlens_q,
                kv_lens,
                layer.scaling,
                extend_lens=extend_lens,
                kv_max=kv_max,
                out=out,
            ),
            lambda: sparse_gqa_fwd_interface_triton(
                q,
                k,
                v,
                max(sequence_lens, default=1),
                topk_indices,
                cu_seqlens_q,
                layer.scaling,
            ),
            q.shape[0],
            kv_max,
            "stock",
        )

    def _qsa_tma_chunk_prefill(
        self,
        *,
        q,
        layer,
        forward_batch,
        topk_indices,
        cu_seqlens_q,
        cu_seqlens_k,
        sequence_lens,
        sequence_lens_tensor,
        max_q,
    ):
        """SGLANG_ENABLE_QSA_TMA_PREFILL: the stock pack, then the stock kernel's
        arithmetic with TMA-gathered K/V (qsa/tma_prefill.py; bitwise equal).
        None keeps the stock code below."""
        # The grid needs a host max_q; only the prefill host path supplies one.
        if max_q is None or torch.cuda.is_current_stream_capturing():
            return None
        layer_kv = self.token_to_kv_pool.layer_router.read(layer.layer_id)
        kv_max = max(sequence_lens, default=1)
        packed_k, packed_v = pack_qsa_prefill_kv(
            k=layer_kv.key(),
            v=layer_kv.value(),
            req_to_token=self.req_to_token_pool.req_to_token,
            req_indices=forward_batch.req_pool_indices,
            cu_k=cu_seqlens_k,
            total_k=sum(sequence_lens),
            max_k=kv_max,
            output_dtype=q.dtype,
        )
        kernel_args = (
            q,
            packed_k,
            packed_v,
            topk_indices,
            cu_seqlens_q,
            cu_seqlens_k,
            sequence_lens_tensor,
            layer.scaling,
        )
        if not qsa_tma_prefill.applies(q, packed_k, packed_v, topk_indices):
            return sparse_gqa_fwd_interface_triton_ck(*kernel_args, max_q=max_q)
        qsa_tma_prefill.log_once(q, packed_k, topk_indices)
        return qsa_tma_prefill.checked(
            lambda: qsa_tma_prefill.chunk_prefill(*kernel_args, max_q=max_q),
            lambda: sparse_gqa_fwd_interface_triton_ck(*kernel_args, max_q=max_q),
            q.shape[0],
            kv_max,
        )

    def prefetch_cp_kv(self, layer, k: torch.Tensor, v: torch.Tensor, forward_batch):
        """Run ``layer``'s prefill-CP K/V gather on a side stream; the layer's
        forward_extend then joins it instead of gathering inline.

        Call it before the CP indexer on every rank, so the K/V gather precedes
        the index-key gather on the CP group. ``k``/``v``
        must be the tensors later passed to the layer's attention, unmodified:
        the side stream reads them until that join. Stream waits in both
        directions around the gathered K/V's reads replace record_stream."""
        assert self._cp_kv_pending is None, "unjoined QSA CP K/V prefetch"
        stream = get_stream("qsa_cp_kv")
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            k_full, v_full = _gather_cp_kv(layer, k, v, forward_batch)
        self._cp_kv_pending = (layer.layer_id, k_full, v_full)

    def _forward_extend_cp(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer,
        forward_batch,
        topk_indices: torch.Tensor,
        save_kv_cache: bool,
    ) -> torch.Tensor:
        """Prefill CP: this rank holds the query rows of its two zigzag blocks
        (all heads) and the K/V of the same rows. All-gather new K/V into global
        token order (also written to the KV pool so decode sees every token),
        prepend each request's cached prefix from the replicated local KV pool,
        then run the chunk-prefill sparse kernel with one entry per zigzag
        block: q rows are contiguous per block, ``kv_lens`` is the block's
        absolute end position (bottom-right causal), ``cu_k`` is the request's
        base row in the packed full K/V, and ``topk_indices`` are per-request
        logical positions exactly as in the non-CP path."""
        strategy = get_cp_strategy()
        if strategy is None or strategy.kind != ContextParallelStrategyKind.ZIGZAG:
            strategy_name = strategy.name if strategy is not None else "none"
            raise NotImplementedError(
                "QSA prefill CP only supports the zigzag strategy; "
                f"got {strategy_name}."
            )
        meta = forward_batch.attn_cp_metadata
        q = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        num_output_rows = q.shape[0]
        pending, self._cp_kv_pending = self._cp_kv_pending, None
        if pending is not None:
            torch.cuda.current_stream().wait_stream(get_stream("qsa_cp_kv"))
            layer_id, k_full, v_full = pending
            assert layer_id == layer.layer_id, "unjoined QSA CP K/V prefetch"
        else:
            k_full, v_full = _gather_cp_kv(layer, k, v, forward_batch)
        metadata = self._resolve_metadata(forward_batch)
        if save_kv_cache:
            # out_cache_loc was trimmed to the full extend token count by
            # prepare_cp_forward; write all new tokens on every rank.
            self.kv_layers.layer(layer.layer_id).store(
                layer, forward_batch.out_cache_loc, k_full, v_full
            )
        num_local_rows = int(meta.total_q_prev_tokens + meta.total_q_next_tokens)
        q = q[:num_local_rows].contiguous()
        indices = topk_indices[:num_local_rows].to(torch.int32).contiguous()
        seq_lens = [int(x) for x in forward_batch.seq_lens_cpu[: meta.bs]]
        extend_lens = [int(x) for x in forward_batch.extend_seq_lens_cpu[: meta.bs]]
        prefix_lens = [seq - extend for seq, extend in zip(seq_lens, extend_lens)]
        if any(prefix_lens) and save_kv_cache and q.is_cuda:
            # Every selected token, prefix or new, is in the pool now (the
            # gathered new K/V was just written), so read it in place instead of
            # packing each request's whole context per layer.
            pool = self.token_to_kv_pool
            output = sparse_gqa_paged_prefill_triton(
                q,
                pool.layer_router.read(layer.layer_id).key(),
                pool.layer_router.read(layer.layer_id).value(),
                metadata.token_slot_table[: meta.bs],
                indices,
                meta.cu_seqlens_q_combined_tensor,
                meta.kv_len_combined_tensor,
                layer.scaling,
                max_q=meta.max_seqlen_q_combined,
            )
            if pending is not None:
                # Keep the prefetched K/V alive through the cache write above.
                get_stream("qsa_cp_kv").wait_stream(torch.cuda.current_stream())
            return self._pad_extend_output(output, num_output_rows)
        if any(prefix_lens):
            # The all-gather contains only new tokens. Prefix K/V is already
            # replicated on each CP rank; pack prefix + new tokens per request
            # so absolute logical top-k indices address the full context.
            pool = self.token_to_kv_pool
            k_buffer = pool.layer_router.read(layer.layer_id).key()
            v_buffer = pool.layer_router.read(layer.layer_id).value()
            # Row i holds request i's req_to_token slots; indexing it by row
            # avoids a device sync on req_pool_indices in every layer.
            slot_table = metadata.token_slot_table
            k_parts, v_parts = [], []
            extend_start = 0
            for row, (prefix_len, extend_len) in enumerate(
                zip(prefix_lens, extend_lens)
            ):
                if prefix_len:
                    slots = slot_table[row, :prefix_len].long()
                    # QSA stores K/V without scales; casting also supports an
                    # FP8 prefix alongside the unquantized new tokens.
                    k_parts.append(k_buffer.index_select(0, slots).to(k_full.dtype))
                    v_parts.append(v_buffer.index_select(0, slots).to(v_full.dtype))
                extend_end = extend_start + extend_len
                k_parts.append(k_full[extend_start:extend_end])
                v_parts.append(v_full[extend_start:extend_end])
                extend_start = extend_end
            # Use gathered new K/V even when save_kv_cache=False; those rows
            # need not have been written to the cache by the caller.
            k_full, v_full = torch.cat(k_parts), torch.cat(v_parts)
        # one entry per (request, prev block) then per (request, next block);
        # the kernel reads cu_k[e] as the request's K base row only.
        # Built on device: a host list -> device copy would sync every layer.
        device_seq_lens = metadata.sequence_lengths[: meta.bs]
        k_base = torch.cumsum(device_seq_lens, 0, dtype=torch.int32) - device_seq_lens
        cu_k = torch.cat([k_base, k_base])
        output = sparse_gqa_fwd_interface_triton_ck(
            q,
            k_full,
            v_full,
            indices,
            meta.cu_seqlens_q_combined_tensor,
            cu_k,
            meta.kv_len_combined_tensor,
            layer.scaling,
            max_q=meta.max_seqlen_q_combined,
        )
        if pending is not None:
            # The gathered K/V live in the side stream's pool; order their
            # release there (unmap, cudaFreeAsync) after this stream's reads.
            get_stream("qsa_cp_kv").wait_stream(torch.cuda.current_stream())
        return self._pad_extend_output(output, num_output_rows)

    def _prefill_layer_meta(self, forward_batch) -> Optional[list]:
        """forward_extend's host lens and cu_seqlens depend only on the batch: the forward's
        first QSA layer fills [key, q side, k side] and the others reuse it. The key holds
        this forward's metadata and length objects, so a later forward cannot match it."""
        if self.forward_metadata is None:
            return None
        key = (
            self.forward_metadata,
            forward_batch.extend_seq_lens,
            forward_batch.extend_seq_lens_cpu,
            forward_batch.seq_lens_cpu,
        )
        meta = self._layer_meta
        if meta is None or any(a is not b for a, b in zip(meta[0], key)):
            meta = self._layer_meta = [key, None, None]
        return meta

    @staticmethod
    def _union_prefill_out(q, forward_batch, num_output_rows):
        """SGLANG_QSA_UNION_PREFILL_OUT_ALIAS: forward_batch._attn_output as the union
        kernel's [rows, heads, 256] output, when it is exactly q's rows (no DP padding)
        in q's dtype and contiguous; else None (a new tensor, then the stock copy)."""
        out = forward_batch._attn_output
        if (
            out is None
            or q.shape[0] != num_output_rows
            or out.shape[0] != q.shape[0]
            or out.numel() != q.numel()
            or out.dtype != q.dtype
            or out.device != q.device
            or not out.is_contiguous()
        ):
            return None
        if not _QSA_UNION_OUT_ALIAS_LOGGED[0]:
            _QSA_UNION_OUT_ALIAS_LOGGED[0] = True
            logger.info(
                "QSA union prefill writes the attention output buffer in place "
                "(SGLANG_QSA_UNION_PREFILL_OUT_ALIAS; rows=%d heads=%d)",
                q.shape[0],
                q.shape[1],
            )
        return out.view(q.shape)

    @staticmethod
    def _pad_extend_output(output: torch.Tensor, num_rows: int) -> torch.Tensor:
        output = output.reshape(output.shape[0], -1)
        if output.shape[0] == num_rows:
            return output
        if output.shape[0] > num_rows:
            raise ValueError(
                "QSA attention output rows exceed padded query rows: "
                f"output={output.shape[0]}, query={num_rows}"
            )
        padded = output.new_zeros((num_rows, output.shape[1]))
        padded[: output.shape[0]].copy_(output)
        return padded

    def _get_fa2_scratch(
        self,
        capacity: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (num_kv_heads, head_dim, dtype, device)
        buffers = self._fa2_scratch.get(key)
        if buffers is None or buffers[0].shape[0] < capacity:
            shape = (capacity, num_kv_heads, head_dim)
            # Zeroed once: a row is packed only up to its last visible page, so
            # bytes past it are never written and must not be NaN garbage.
            buffers = (
                torch.zeros(shape, dtype=dtype, device=device),
                torch.zeros(shape, dtype=dtype, device=device),
            )
            self._fa2_scratch[key] = buffers
        return buffers[0][:capacity], buffers[1][:capacity]

    def _get_trtllm_sparse_tables(self, batch, pages_per_row, page, device):
        key = (batch, pages_per_row, device)
        cached = self._trtllm_sparse_tables.get(key)
        if cached is None:
            stride = pages_per_row * page
            cu = torch.arange(batch + 1, dtype=torch.int32, device=device) * stride
            block_tables = (
                torch.arange(batch, dtype=torch.int32, device=device)[:, None]
                * pages_per_row
                + torch.arange(pages_per_row, dtype=torch.int32, device=device)[None, :]
            ).contiguous()
            cached = (cu, block_tables)
            self._trtllm_sparse_tables[key] = cached
        return cached

    def _forward_trtllm_sparse(
        self,
        q: torch.Tensor,
        k_buffer: torch.Tensor,
        v_buffer: torch.Tensor,
        layer,
        forward_batch,
        metadata,
        topk_indices: torch.Tensor,
        trtllm_decode,
        new_kv=None,
        prepared_kv=None,
    ) -> torch.Tensor:
        """Pack selected KV at page-aligned row strides for FlashInfer's paged decode,
        driven by a static arange block table and the per-row valid counts."""
        batch, topk = topk_indices.shape
        compress_ratio = (
            self.compress_ratio if self._uses_block_indices(topk_indices) else 1
        )
        topk = topk * compress_ratio + compress_ratio - 1
        page = _TRTLLM_SPARSE_PAGE_SIZE
        pages_per_row = (topk + page - 1) // page
        stride = pages_per_row * page
        device = q.device
        sequence_lens = metadata.sequence_lengths
        if metadata.is_cuda_graph:
            valid_counts = metadata.fa2_valid_counts
            if valid_counts is None:
                raise RuntimeError("QSA CUDA graph metadata is incomplete")
        else:
            valid_counts = torch.empty(batch, dtype=torch.int32, device=device)
        cu_strided, block_tables = self._get_trtllm_sparse_tables(
            batch, pages_per_row, page, device
        )
        capacity_rows = self._cuda_graph_max_tokens if metadata.is_cuda_graph else batch
        # TRTLLM-gen takes BF16 q with FP8-E4M3 KV, so an FP8 pool stays FP8 here;
        # validated on SM10x only, SM120 keeps the BF16 scratch.
        packed_dtype = (
            k_buffer.dtype
            if k_buffer.dtype == torch.float8_e4m3fn and is_sm100_supported()
            else q.dtype
        )
        packed_k, packed_v = self._get_fa2_scratch(
            max(capacity_rows, batch) * stride,
            k_buffer.shape[1],
            k_buffer.shape[2],
            packed_dtype,
            k_buffer.device,
        )
        if prepared_kv is not None:
            valid_counts, packed_k, packed_v = prepared_kv
        elif new_kv is not None:
            k, v, loc, width = new_kv
            row_requests = metadata.row_req_pool_indices
            if row_requests is None:
                row_requests = forward_batch.req_pool_indices
            fused_kv_prepare(
                k_buffer,
                v_buffer,
                k,
                v,
                loc,
                self.req_to_token_pool.req_to_token,
                row_requests,
                topk_indices,
                sequence_lens,
                valid_counts,
                packed_k[: batch * stride],
                packed_v[: batch * stride],
                width,
                compress_ratio=compress_ratio,
                chain_positions=True,
                query_positions=(
                    metadata.indexer_metadata.decode_logical_positions
                    if compress_ratio > 1
                    else None
                ),
                # trtllm_decode reads each row only up to valid_counts.
                visible_page_size=page,
            )
        else:
            qwen_sparse_valid_counts_triton(
                sequence_lens, topk_indices, valid_counts, batch, topk
            )
            qwen_sparse_kv_extraction_compact_triton(
                k_buffer,
                v_buffer,
                self.req_to_token_pool.req_to_token,
                (
                    metadata.row_req_pool_indices
                    if metadata.row_req_pool_indices is not None
                    else forward_batch.req_pool_indices
                ),
                topk_indices,
                sequence_lens,
                cu_strided,
                packed_k,
                packed_v,
                batch,
                topk,
                zero_fill_cols=stride,
            )
        num_kv_heads = k_buffer.shape[1]
        head_dim = k_buffer.shape[2]
        kc = (
            packed_k[: batch * stride]
            .view(-1, page, num_kv_heads, head_dim)
            .permute(0, 2, 1, 3)
        )
        vc = (
            packed_v[: batch * stride]
            .view(-1, page, num_kv_heads, head_dim)
            .permute(0, 2, 1, 3)
        )
        if self._trtllm_workspace is None:
            self._trtllm_workspace = torch.zeros(
                128 * 1024 * 1024, dtype=torch.uint8, device=device
            )
        from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

        key = (batch, q.shape[1], device)
        if key not in self._trtllm_counters:
            size = get_trtllm_gen_multi_ctas_kv_counter_bytes(
                batch,
                q.shape[1],
                torch.cuda.get_device_properties(device).multi_processor_count,
            )
            self._trtllm_counters[key] = torch.zeros(
                size, dtype=torch.uint8, device=device
            )
        output = trtllm_decode(
            query=q.contiguous(),
            kv_cache=(kc, vc),
            workspace_buffer=self._trtllm_workspace,
            block_tables=block_tables,
            seq_lens=valid_counts,
            max_seq_len=stride,
            bmm1_scale=layer.scaling,
            bmm2_scale=1.0,
            multi_ctas_kv_counter_buffer=self._trtllm_counters[key],
            enable_pdl=_QSA_FMHA_PDL,
        )
        return output.reshape(q.shape[0], -1)

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer,
        forward_batch,
        save_kv_cache: bool = True,
        topk_indices: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if topk_indices is None:
            raise ValueError("QSA sparse attention requires topk_indices")
        qkf = kwargs.get("q38_qkf")  # QSA12 QKF: q / k / gate still to be produced (fold or materialize)
        prepared = kwargs.get("q38_mtp_prepared")
        if prepared is not None:
            if qkf is not None:
                _qkf_materialize(qkf)
            # The fused front already persisted current KV and packed selection.
            # Keep native FMHA, workspace, counters and ordinary completion.
            return self._forward_trtllm_sparse(
                q.reshape(-1, layer.tp_q_head_num, layer.head_dim),
                self.token_to_kv_pool.get_key_buffer(layer.layer_id),
                self.token_to_kv_pool.get_value_buffer(layer.layer_id),
                layer, forward_batch, self._resolve_metadata(forward_batch),
                topk_indices, _resolve_trtllm_sparse_decode(), prepared_kv=prepared,
            )
        if save_kv_cache:
            fused_output = self._try_fused_kv_attention(
                q, k, v, layer, forward_batch, topk_indices,
                output_gate=kwargs.get("q38_output_gate") if (_QSA4_K14F or is_sm107_tep()) else None,
                kv_prestored=bool(kwargs.get("q38_kv_prestored", False)),
                qkf=qkf,
            )
            if fused_output is not None:
                return fused_output
            if qkf is not None and not qkf.used:
                _qkf_materialize(qkf)
            self.kv_layers.layer(layer.layer_id).store(
                layer, forward_batch.out_cache_loc, k, v
            )
        q = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        if isinstance(topk_indices, DeferredMtpSparseIndices):
            topk_indices = topk_indices.materialize()
        return self._forward_paged_attention(q, layer, forward_batch, topk_indices)

    def _forward_paged_attention(
        self,
        q: torch.Tensor,
        layer,
        forward_batch,
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        pool = self.token_to_kv_pool
        k_buffer = pool.layer_router.read(layer.layer_id).key()
        v_buffer = pool.layer_router.read(layer.layer_id).value()
        metadata = self._resolve_metadata(forward_batch)
        topk_indices = self._expand_block_indices(topk_indices, metadata)
        if not q.is_cuda:
            slots = self._logical_to_physical(topk_indices, metadata)
            output = qsa_sparse_attention(q, k_buffer, v_buffer, slots, layer.scaling)
            return output.reshape(q.shape[0], -1)

        topk_indices = topk_indices.to(torch.int32).contiguous()
        trtllm_decode = _resolve_trtllm_sparse_decode()
        if trtllm_decode is not None:
            return self._forward_trtllm_sparse(
                q,
                k_buffer,
                v_buffer,
                layer,
                forward_batch,
                metadata,
                topk_indices,
                trtllm_decode,
            )

        batch, topk = topk_indices.shape
        sequence_lens = metadata.sequence_lengths
        if metadata.is_cuda_graph:
            valid_counts = metadata.fa2_valid_counts
            cu_seqlens_k = metadata.fa2_cu_seqlens_k
            cu_seqlens_q = metadata.fa2_cu_seqlens_q
            if valid_counts is None or cu_seqlens_k is None or cu_seqlens_q is None:
                raise RuntimeError("QSA CUDA graph FA2 metadata is incomplete")
        else:
            valid_counts = torch.empty(batch, dtype=torch.int32, device=q.device)
            cu_seqlens_k = torch.empty(batch + 1, dtype=torch.int32, device=q.device)
            cu_seqlens_q = torch.arange(batch + 1, dtype=torch.int32, device=q.device)
        qwen_sparse_fa2_cu_seqlens_triton(
            sequence_lens,
            topk_indices,
            valid_counts,
            cu_seqlens_k,
            batch,
            topk,
        )
        scratch_capacity = (
            self._cuda_graph_max_tokens * topk
            if metadata.is_cuda_graph
            else batch * topk
        )
        packed_k, packed_v = self._get_fa2_scratch(
            scratch_capacity,
            k_buffer.shape[1],
            k_buffer.shape[2],
            q.dtype,
            k_buffer.device,
        )
        qwen_sparse_kv_extraction_compact_triton(
            k_buffer,
            v_buffer,
            self.req_to_token_pool.req_to_token,
            (
                metadata.row_req_pool_indices
                if metadata.row_req_pool_indices is not None
                else forward_batch.req_pool_indices
            ),
            topk_indices,
            sequence_lens,
            cu_seqlens_k,
            packed_k,
            packed_v,
            batch,
            topk,
        )
        if is_hip():
            relative_indices = torch.arange(
                topk, dtype=torch.int32, device=q.device
            ).expand(batch, -1)
            relative_indices = relative_indices.masked_fill(
                relative_indices >= valid_counts[:, None], -1
            ).contiguous()
            output = sparse_gqa_packed_decode_triton(
                q.contiguous(),
                packed_k,
                packed_v,
                relative_indices,
                cu_seqlens_q,
                cu_seqlens_k,
                valid_counts,
                layer.scaling,
            )
            return output.reshape(q.shape[0], -1)

        flash_attn_varlen_func = _resolve_flash_attn_varlen_func()
        output = flash_attn_varlen_func(
            q=q,
            k=packed_k,
            v=packed_v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=1,
            max_seqlen_k=topk,
            softmax_scale=layer.scaling,
            causal=True,
        )
        return output.reshape(q.shape[0], -1)


class QwenSparseMultiStepDraftBackend:
    """Per-step QSA metadata for consecutive Qwen4-Exp MTP draft decoding."""

    needs_cpu_seq_lens: bool = False

    def __init__(self, model_runner, topk: int, speculative_num_steps: int):
        if topk != 1:
            raise NotImplementedError(
                "Qwen4-Exp QSA MTP currently supports speculative_eagle_topk=1"
            )
        self.model_runner = model_runner
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self._draft_graph_metadata_args = {}
        self.attn_backends = [
            QwenSparseAttnBackend(model_runner)
            for _ in range(speculative_num_steps - 1)
        ]

    @staticmethod
    def _as_cpu_lengths(seq_lens_cpu, seq_lens: torch.Tensor) -> torch.Tensor:
        if seq_lens_cpu is None:
            return seq_lens.detach().cpu().to(torch.int32)
        if isinstance(seq_lens_cpu, torch.Tensor):
            return seq_lens_cpu.to(dtype=torch.int32)
        return torch.tensor(seq_lens_cpu, dtype=torch.int32)

    def _step_out_cache_loc(self, forward_batch, step: int):
        """Mirror EagleDraftWorker.draft_forward's per-step out_cache_loc slice;
        a mismatch makes every QSA step write into the first ``batch_size`` slots."""

        out_cache_loc = getattr(forward_batch, "out_cache_loc", None)
        steps = self.speculative_num_steps
        batch_rows = int(
            getattr(
                forward_batch,
                "batch_size",
                forward_batch.seq_lens.numel(),
            )
        )
        if out_cache_loc is None or steps <= 1:
            return out_cache_loc
        if out_cache_loc.numel() != batch_rows * self.topk * steps:
            # Idle/zero-row and non-draft batches do not use the interleaved layout.
            return out_cache_loc
        # Same expression chain as EagleDraftWorker.draft_forward (views only).
        return (
            out_cache_loc.reshape(batch_rows, self.topk, steps)
            .permute(2, 0, 1)
            .reshape(steps, -1)[step]
        )

    def _make_step_forward_batch(self, forward_batch, step: int, num_padding: int = 0):
        step_forward_batch = copy(forward_batch)
        step_forward_batch.forward_mode = ForwardMode.DECODE
        step_forward_batch.seq_lens = (forward_batch.seq_lens + step + 1).to(
            torch.int32
        )
        if forward_batch.seq_lens_cpu is None:
            # GPU-only serving: downstream metadata paths derive host bounds
            # from batch shape; do not force a per-step D2H here.
            step_forward_batch.seq_lens_cpu = None
        else:
            step_forward_batch.seq_lens_cpu = self._as_cpu_lengths(
                forward_batch.seq_lens_cpu, forward_batch.seq_lens
            ) + (step + 1)
        num_padding = max(
            0,
            min(int(num_padding), int(step_forward_batch.seq_lens.numel())),
        )
        if num_padding:
            step_forward_batch.seq_lens = step_forward_batch.seq_lens.clone()
            step_forward_batch.seq_lens[-num_padding:] = 1
            if step_forward_batch.seq_lens_cpu is not None:
                step_forward_batch.seq_lens_cpu = (
                    step_forward_batch.seq_lens_cpu.clone()
                )
                step_forward_batch.seq_lens_cpu[-num_padding:] = 1
        step_forward_batch.batch_size = int(step_forward_batch.seq_lens.numel())
        step_forward_batch.out_cache_loc = self._step_out_cache_loc(forward_batch, step)
        return step_forward_batch

    def set_mtp_shared_sparse_indices(self, state) -> None:
        for backend in self.attn_backends:
            backend.set_mtp_shared_sparse_indices(state)

    def init_forward_metadata(self, forward_batch):
        num_padding = 0
        if (
            forward_batch.global_num_tokens_cpu is not None
            and not forward_batch.forward_mode.is_idle()
        ):
            # The eager draft forward is DP-padded after this plan; plan the padded
            # rows here as the graph replay does (pool row 0, slot 0, length 1).
            bs = forward_batch.batch_size
            padded_bs = (
                forward_batch.mlp_sync_padded_num_tokens(self.model_runner) // self.topk
            )
            num_padding = padded_bs - bs
            if num_padding > 0:
                forward_batch = self._pad_plan_batch(forward_batch, padded_bs)
        for step, backend in enumerate(self.attn_backends):
            backend.init_forward_metadata(
                self._make_step_forward_batch(forward_batch, step, num_padding)
            )

    def _pad_plan_batch(self, forward_batch, padded_bs: int):
        """A planning copy padded with the values prepare_mlp_sync_batch appends."""
        bs = forward_batch.batch_size
        pad = forward_batch._pad_tensor_to_size
        plan = copy(forward_batch)
        plan.batch_size = padded_bs
        plan.req_pool_indices = pad(forward_batch.req_pool_indices, padded_bs)
        plan.seq_lens = pad(forward_batch.seq_lens, padded_bs, value=1)
        if forward_batch.seq_lens_cpu is not None:
            plan.seq_lens_cpu = pad(forward_batch.seq_lens_cpu, padded_bs, value=1)
        plan.positions = pad(forward_batch.positions, padded_bs * self.topk)
        width = forward_batch.out_cache_loc.numel() // bs
        plan.out_cache_loc = pad(forward_batch.out_cache_loc, padded_bs * width)
        return plan

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        self._draft_graph_metadata_args = {}
        for backend in self.attn_backends:
            backend.init_cuda_graph_state(max_bs, max_num_tokens)

    def init_forward_metadata_out_graph(self, forward_batch, in_capture: bool = False):
        if in_capture:
            self._draft_graph_metadata_args = {}
            for step, backend in enumerate(self.attn_backends):
                # Warmup must not write via shared req_pool_idx 0;
                # pad every capture row to stay below the first compression boundary.
                step_batch = self._make_step_forward_batch(
                    forward_batch,
                    step,
                    num_padding=forward_batch.batch_size,
                )
                backend._capture_cuda_graph_metadata(
                    bs=step_batch.batch_size,
                    num_tokens=step_batch.batch_size,
                    req_pool_indices=step_batch.req_pool_indices,
                    seq_lens=step_batch.seq_lens,
                    forward_mode=ForwardMode.DECODE,
                    spec_info=step_batch.spec_info,
                )
            return

        num_padding = getattr(forward_batch, "num_padding", None)
        num_padding = num_padding if num_padding is not None else 0
        if forward_batch.seq_lens.is_cuda and self.attn_backends:
            from sglang.srt.layers.attention.qsa.graph_metadata import (
                launch_draft_graph_metadata,
                prepare_draft_graph_metadata,
            )

            bs = forward_batch.batch_size
            cached = self._draft_graph_metadata_args.get(bs)
            if cached is None:
                metadata = tuple(
                    backend._cuda_graph_metadata[(ForwardMode.DECODE, bs)]
                    for backend in self.attn_backends
                )
                first = self.attn_backends[0]
                if all(
                    backend.req_to_token is first.req_to_token
                    and backend._can_replay_with_gpu_kernels(m, forward_batch.seq_lens)
                    and m.indexer_metadata.token_to_kv_pool
                    is metadata[0].indexer_metadata.token_to_kv_pool
                    and m.sequence_lengths.numel() == bs
                    and m.indexer_metadata.graph_compressed_page_table.shape
                    == metadata[0].indexer_metadata.graph_compressed_page_table.shape
                    for backend, m in zip(self.attn_backends, metadata)
                ):
                    args = prepare_draft_graph_metadata(
                        metadata,
                        first.req_to_token,
                        metadata[0].indexer_metadata.token_to_kv_pool,
                    )
                    cached = (metadata, args)
                    self._draft_graph_metadata_args[bs] = cached
            if cached is not None:
                metadata, args = cached
                launch_draft_graph_metadata(
                    args,
                    forward_batch.seq_lens,
                    forward_batch.req_pool_indices,
                    bs,
                    num_padding,
                )
                for backend, m in zip(self.attn_backends, metadata):
                    backend.forward_metadata = m
                return
        for step, backend in enumerate(self.attn_backends):
            metadata = (
                backend._cuda_graph_metadata[
                    (ForwardMode.DECODE, forward_batch.batch_size)
                ]
                if forward_batch.seq_lens.is_cuda
                else None
            )
            if metadata is not None and backend._can_replay_with_gpu_kernels(
                metadata, forward_batch.seq_lens
            ):
                backend._replay_cuda_graph_metadata_gpu(
                    metadata,
                    bs=forward_batch.batch_size,
                    req_pool_indices=forward_batch.req_pool_indices,
                    seq_lens=forward_batch.seq_lens,
                    forward_mode=ForwardMode.DECODE,
                    spec_info=forward_batch.spec_info,
                    seq_lens_cpu=forward_batch.seq_lens_cpu,
                    num_padding=num_padding,
                    seq_offset=step + 1,
                )
                backend.forward_metadata = metadata
                continue
            step_batch = self._make_step_forward_batch(
                forward_batch, step, num_padding=num_padding
            )
            backend._replay_cuda_graph_metadata(
                bs=step_batch.batch_size,
                req_pool_indices=step_batch.req_pool_indices,
                seq_lens=step_batch.seq_lens,
                forward_mode=ForwardMode.DECODE,
                spec_info=step_batch.spec_info,
                seq_lens_cpu=step_batch.seq_lens_cpu,
                num_padding=num_padding,
            )

    def init_forward_metadata_in_graph(self, forward_batch) -> None:
        pass


__all__ = [
    "is_qwen_qsa",
    "QwenSparseAttnMetadata",
    "QwenSparseAttnBackend",
    "QwenSparseMultiStepDraftBackend",
]
