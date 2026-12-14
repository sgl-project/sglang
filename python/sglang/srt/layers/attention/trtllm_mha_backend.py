from __future__ import annotations

"""
Support attention backend for TRTLLM MHA kernels from flashinfer.

Prefill dispatch:
  - SM90 / SM120: trtllm_fmha_v2_prefill (Q_PAGED_KV_NHD layout)
  - SM100:        trtllm_batch_context_with_kv_cache (HND layout)

Decode: uses XQA on SM90 and SM120, TRTLLM-GEN on SM100.

Sliding window and attention sink features are supported.
"""

import contextlib
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.ops.attention.trtllm_mha_graph_metadata import (
    Q_MODE_NONE,
    Q_MODE_STRIDED,
    update_draft_step_seqlens,
    update_trtllm_mha_graph_metadata,
)
from sglang.kernels.ops.attention.trtllm_mha_page_table import (
    build_trtllm_mha_page_table,
)
from sglang.kernels.ops.attention.utils import canonicalize_stride
from sglang.srt.environ import envs
from sglang.srt.layers.attention import (
    trtllm_mha_prims_ts_early,
    trtllm_mha_prims_ts_fi,
)
from sglang.srt.layers.attention.base_attn_backend import (
    SharedReadEnds,
    resolve_window_kv_pool,
)
from sglang.srt.layers.attention.flashinfer_backend import (
    FlashInferAttnBackend,
    FlashInferMultiStepDraftBackend,
)
from sglang.srt.layers.attention.trtllm_ctx_kv_split import (
    few_q_tiles as ctx_few_q_tiles,
)
from sglang.srt.layers.attention.trtllm_mha_decode_groups import (
    DecodeGroupPlans,
    run_planned_groups,
)
from sglang.srt.layers.attention.trtllm_mha_prims_ts import (
    SUPPORTED_COMPUTE_CAPABILITIES as _PRIMS_TS_COMPUTE_CAPABILITIES,
)
from sglang.srt.layers.attention.trtllm_mha_prims_ts import (
    PrimsTSFamily,
    PrimsTSVerifyAttention,
    parse_batch_kv_stages,
    parse_batch_splits,
    prims_ts_window_split_supported,
)
from sglang.srt.layers.attention.trtllm_mla_backend import (
    make_persistent_multi_ctas_kv_counter_buffer,
)
from sglang.srt.layers.attention.verify_mask import VerifyMask, maybe_create_verify_mask
from sglang.srt.layers.cp.base import CPAttentionBackendKind, get_cp_strategy
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    KVCacheAttentionAccessKind,
)
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv_cache_dtype import pool_layer_kv_dtype
from sglang.srt.mem_cache.layout.paged_view import paged_kv_view
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, window_write_locs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import (
    get_buffer,
    get_exec,
    get_parallel,
    get_platform,
    get_schedule,
    get_spec,
    max_prefill_buffer_tokens,
    max_speculative_num_draft_tokens,
)
from sglang.srt.speculative.ragged_verify import build_ragged_target_verify_geometry
from sglang.srt.utils import is_flashinfer_available, print_info_once

logger = logging.getLogger(__name__)

if is_flashinfer_available():
    import flashinfer

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.dflash_draft_ring import DFlashDraftKVRing
    from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
    from sglang.srt.speculative.spec_info import SpecInput

# Constants
# Default workspace size in MB for TRTLLM MHA
# Can be configured via SGLANG_FLASHINFER_WORKSPACE_SIZE environment variable
DEFAULT_WORKSPACE_SIZE_MB = 512
# flashinfer's XQA decode keeps its multi-block semaphores in the first 8 MiB
# of the workspace and needs them zero at every launch.
_XQA_SEMAPHORE_BYTES = 8 * 1024 * 1024
# Cached tokens per dequantized BF16 scratch cache of a BF16-Q global-layer extend over
# FP8 K/V (_bf16q_fp8kv_context; requests are grouped under it, a longer request gets
# its own group).
_BF16Q_FP8KV_SCRATCH_TOKENS = 262144
# SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_STAGES=auto: per-batch kv_stages of the
# BF16 SWA Prims-TS family (Ergo TP8 per-rank shape: 8 q / 1 KV head, window 511,
# verify q_len 4-8) from a GB300 L0 cold sweep (us per call, auto
# 4 stages -> table): B<=16 automatic (within noise), B24 8.01 -> 7.58,
# B32 8.08 -> 7.63, B48 8.21 -> 7.89, B64 8.50 -> 8.31 (6 stages); B65-95 automatic
# (not swept; the tile_q switch lies there); B96 10.95 -> 10.81, B128 11.85 -> 11.52
# (3 stages). VR (10, 7) keeps the automatic plan until its own sweep.
_SWA_BF16_KV_STAGES_BY_CC = {(10, 3): "16:0,64:6,95:0,100000:3"}
# STAGES=auto by (compute capability, per-rank KV heads), over the table above: GB300
# at 2 KV heads (TEP4 / TP4: 16 q / 2 KV heads) keeps the automatic plan at every
# batch. The 1-KV-head table's 6-stage B17-64 entry with the automatic two KV instances
# overflows shared memory there on FlashInfer 0.7.7 (TEP4 servers at MRR > 16 needed
# SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_STAGES=100000:0, which is this entry).
_SWA_BF16_KV_STAGES_BY_CC_KVH = {((10, 3), 2): ""}
# SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_SPLITS=vt / vts: per-batch plans of the BF16
# SWA Prims-TS family keyed by (compute capability, per-rank KV heads). VR L0 cold
# sweep (FlashInfer 0.7.7, Ergo TP8: 8 q / 1 KV head, window 511, us
# per call, automatic plan -> table). "vt" keeps one split: one KV instance + 6 KV
# stages to B20 (q_len 8: B1 5.54 -> 5.35, B4 6.20 -> 5.51, B8 6.32 -> 5.62, B12
# 6.37 -> 5.70; q_len 7 alike), one KV instance B21 and up (B26 7.66 -> 6.44, B50
# 8.97 -> 6.89, B83 10.30 -> 8.51, B105 11.53 -> 9.11).
_SWA_BF16_VT_SPLITS = {
    ((10, 7), 1): "20:1:num_insts_kv=1+kv_stages=6,100000:1:num_insts_kv=1",
    # GB300: the "vts" tables below without their window splits (what "vts" runs on a
    # FlashInfer without patch 0005), not swept as a table: the vts one-split plan of
    # its first unsplit batches extended down to B1, as on VR. GB300 L0
    # (us per call, automatic unsplit -> one KV instance + 6 stages):
    # TP8 q_len 7 B4-7 7.22-7.28 -> 6.51-6.58, B8 q_len 8 7.33 -> 6.60-6.64; TEP4
    # q_len 7 B4-7 7.38-7.60 -> 6.71-7.04. B1-3 one split was not swept on GB300.
    ((10, 3), 1): "40:1:num_insts_kv=1+kv_stages=6,100000:1:num_insts_kv=1+kv_stages=4",
    ((10, 3), 2): "16:1:num_insts_kv=1+kv_stages=6,100000:1:num_insts_kv=1+kv_stages=4",
}
# "vts" adds window splits where they win (cluster SMEM merge of BF16 partials with
# an FP32 merge; needs FlashInfer patch 0005): B1-4 5 splits + 6 stages 4.79-4.99
# (vt 5.34-5.51), B5-8 5 splits tile_q 16 5.15-5.28 (vt 5.54-5.61), B9+ the vt plans.
_SWA_BF16_VTS_SPLITS = {
    ((10, 7), 1): "4:5:num_insts_kv=1+kv_stages=6,8:5:num_insts_kv=1+tile_size_q=16,"
    "20:1:num_insts_kv=1+kv_stages=6,100000:1:num_insts_kv=1",
    # GB300 L0 (FI 0.7.7 + patch 0005, us per call,
    # automatic -> vts; q_len 8 and 7, tile_q 16 entries applied at q_len 7 too). TP8 (1
    # KV head): B1-3 the automatic 5 splits (5.05-5.77); B4-7 5 splits tile_q 16, q_len 7
    # 6.14-6.37 (automatic skips them there: 7.22-7.28), q_len 8 = automatic 6.04-6.23;
    # B8-40 one KV instance + 6 stages, B8 7.33 -> 6.60, B16 7.70 -> 6.88, B32 7.89 ->
    # 7.59 (q_len 7 B32 7.99 -> 7.65); B41-76 one KV instance + 4 stages, B48 9.44 ->
    # 9.33, B64 10.22 -> 9.56, B76 11.27 -> 9.73; from B77 trtllm-gen (SWA_TG_BS).
    ((10, 3), 1): "3:5:num_insts_kv=1,7:5:num_insts_kv=1+tile_size_q=16,"
    "40:1:num_insts_kv=1+kv_stages=6,100000:1:num_insts_kv=1+kv_stages=4",
    # TEP4 (2 KV heads), tuned at q_len 7 (block 6): B1 the automatic 5 splits (5.18);
    # B2-3 5 splits tile_q 16 6.18 / 6.32 (automatic 5.89 / 9.84; q_len 8 6.05 / 6.20 vs
    # 9.17 / 9.96); B4-5 3 splits tile_q 16 6.86 / 6.96 (q_len 8 6.71 / 6.84 vs 10.1 /
    # 10.6); B6-16 one KV instance + 6 stages 6.85-8.08 (automatic 7.52-8.54); B17-38
    # one KV instance + 4 stages 8.08-10.23 (automatic 8.31-11.48); from B39 trtllm-gen.
    # At q_len 8 the B6-7 entry is slow (17.9 / 20.4 vs automatic 10.7 / 11.2): no
    # q_len-8 TEP4 server family runs at batch 6-7 (TEP4 block 7 servers run MRR <= 4).
    ((10, 3), 2): "1:5:num_insts_kv=1,3:5:num_insts_kv=1+tile_size_q=16,"
    "5:3:num_insts_kv=1+tile_size_q=16,16:1:num_insts_kv=1+kv_stages=6,"
    "100000:1:num_insts_kv=1+kv_stages=4",
}
# Compute capabilities whose vt / vts tables apply tile_q 16 entries at every q_len
# (GB300 L0 on FI 0.7.7: TP8 q_len 7 B4-7 6.14-6.37 us applied vs 7.22-7.28 skipped).
_SWA_BF16_VT_ANY_Q_LEN = {(10, 7), (10, 3)}
# SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_SPLITS=auto: per-batch window splits of the
# BF16 SWA Prims-TS family by compute capability (any KV head count), from the GB300
# L0 cold sweep at q_len 8 (TP8 shape; us per call,
# unsplit -> table, FP8 SWA in brackets): 5 splits of one 128-token tile each cover
# the 511-token window; B1 5.94 -> 5.08 (4.94), B2 6.02 -> 5.06 (5.00), B3 6.04 ->
# 5.34 (5.04); B4-7 also take tile_q 16 so the 5-CTA clusters fit one wave (28
# resident on 152 SMs): B4 6.10 -> 5.48 (5.06), B5 6.13 -> 5.67 (5.10), B6 6.14 ->
# 5.72 (5.09), B7 6.33 -> 6.10 (5.16). B8 and up stay unsplit. At an odd q_len
# (block 6 -> 7) the tile_q 16 entry is 1-4% slower than unsplit (half-empty last Q
# tile), so B4-7 stay unsplit there (PrimsTSFamily._split_entry). VR
# (10, 7) has no entry ("auto" = one split). Needs patch 0005; on stock
# FlashInfer 0.7.7 the entries run one split with their fields.
_SWA_BF16_WINDOW_SPLITS_BY_CC = {
    (10, 3): "3:5:num_insts_kv=1,7:5:num_insts_kv=1+tile_size_q=16"
}
# SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_TG_BS=vt: inclusive batch ranges whose BF16 SWA
# verify runs on trtllm-gen. From B107 the Prims-TS window plan (tile_q 32, 2 CTAs a
# request) needs a second wave on 212 SMs (one KV instance 12.03-13.93 us, automatic
# 15.44-20.42) while trtllm-gen runs its persistent Q64/KV256 kernel (9.65-10.79,
# same outputs); q_len 7 alike (B107 12.34 vs 9.58). VR L0.
# GB300: the window plan (tile_q 32) leaves one wave at TP8 B77 (152 SMs) / TEP4 B39;
# trtllm-gen's persistent Q64/KV256 kernel above: TP8 B80 14.39 -> 11.51, B128 15.28 ->
# 12.94; TEP4 B40 14.72 -> 11.56, B64 16.04 -> 12.81 (us per call, best Prims-TS plan).
_SWA_BF16_VT_TG_BS = {
    ((10, 7), 1): ((107, 1 << 30),),
    ((10, 3), 1): ((77, 1 << 30),),
    ((10, 3), 2): ((39, 1 << 30),),
}
# SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_DRAFT: the draft runner's Prims-TS verify plan.
_PRIMS_TS_DRAFT_SPLITS = 32
_PRIMS_TS_DRAFT_CONFIG_FIELDS = (("tile_size_q", 16), ("kv_stages", 6))

# Reuse this workspace buffer across all TRTLLM MHA wrappers


def _native_fp4_decode_output_capacity(
    max_running_requests: int,
    max_draft_tokens: Optional[int],
    max_cuda_graph_bs: Optional[int] = None,
) -> int:
    """Maximum FP8 output rows for eager/graph decode and target verify."""
    request_capacity = max(max_running_requests, max_cuda_graph_bs or 0)
    return request_capacity * max(1, max_draft_tokens or 1)


def _native_fp4_prefill_output_capacity(
    max_context_len: int,
    max_prefill_tokens: int,
    chunked_prefill_limit: int,
) -> int:
    """Maximum FP8 output rows for one admitted prefill batch."""
    if chunked_prefill_limit > 0:
        return chunked_prefill_limit
    return max(max_context_len, max_prefill_tokens)


# Query rows per CTA (upper bound) whose partial O (FP32) and (max, sum) float2 a
# trtllm-gen multi-CTA KV split keeps in the workspace.
_KV_SPLIT_SCRATCH_ROWS_PER_CTA = 128


def _full_attn_kv_split_sm_count(
    *,
    splits: int,
    batch_size: int,
    num_kv_heads: int,
    device_sm_count: int,
    max_split_ctas: int,
    exact: bool = False,
) -> Optional[int]:
    """The SM count that makes trtllm-gen split each (request, KV head) into
    ``splits`` CTAs, capped at ``max_split_ctas`` CTAs in total; None where
    FlashInfer's own choice, max(1, sm_count // (batch * kv_heads)), is as high
    (``exact``: None only where it is equal; fewer splits are applied too)."""
    base_ctas = batch_size * num_kv_heads
    splits = min(splits, max_split_ctas // base_ctas)
    if exact:
        if splits < 1 or max(1, device_sm_count // base_ctas) == splits:
            return None
        return splits * base_ctas
    if splits < 2 or device_sm_count // base_ctas >= splits:
        return None
    return splits * base_ctas


# SGLANG_OPT_TRTLLM_MHA_FULL_ATTN_KV_SPLITS_TABLE: the KV split count of the
# full-attention (global) trtllm-gen target verify per base CTA count (batch x KV heads
# per rank), applied exactly (also below FlashInfer's own choice), in place of the fixed
# SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS. "auto" takes the per-GPU table below.
# GB300 (10, 3), 152 SMs, BF16 Q x FP8 KV (k_only), 8 query rows per request, us per
# layer, fixed floor 32 -> row:
# base 1 (TP8 B1): 152 splits 34.4 (200K) / 27.4 (20K) -> 64: 32.2 / 16.4.
# base 5 (TP8 B5): 32 splits 78.3 (200K each) / 68.9 (20K-380K) -> 48: 64.5 / 53.6.
# base 6 (TP8 B6): 32 splits 79.5 / 81.6 -> FlashInfer's 25 (one wave): 56.3 / 82.9.
# base 10 (TP8 B10): 32 splits 116.5 / 96.6 -> 24: 102.4 / 89.4.
# base 48 (TEP4 B24, 2 KV heads): 32 splits 424.7 / 426.0 -> 12: 387.3 / 407.2.
# Other counts (TEP4 B4-B16 = base 8-32, TP8 B2-B4, B8, B12, B16) measured best at or
# near the floor's choice. VR (10, 7) has no table ("auto" keeps the fixed split).
_FULL_ATTN_KV_SPLIT_TABLE_BY_CC: dict = {
    (10, 3): "1:64,5:48,6:25,10:24,48:12",
}


def _parse_full_attn_kv_split_table(spec: str, cc) -> tuple:
    """'lo-hi:S,...' (base CTAs = batch x KV heads; 'n:S' for one count) -> ((lo, hi,
    S), ...); 'auto' = the table of this compute capability (empty when there is none)."""
    spec = spec.strip()
    if spec == "auto":
        spec = _FULL_ATTN_KV_SPLIT_TABLE_BY_CC.get(cc, "")
    rows = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        rng, _, s = part.partition(":")
        lo, _, hi = rng.partition("-")
        try:
            lo, hi, s = int(lo), int(hi or lo), int(s)
        except ValueError:
            raise ValueError(
                "SGLANG_OPT_TRTLLM_MHA_FULL_ATTN_KV_SPLITS_TABLE takes 'lo-hi:S,...', "
                f"got {spec!r}"
            ) from None
        if lo < 1 or hi < lo or s < 1:
            raise ValueError(
                f"SGLANG_OPT_TRTLLM_MHA_FULL_ATTN_KV_SPLITS_TABLE row {part!r}: need "
                "1 <= lo <= hi, S >= 1"
            )
        rows.append((lo, hi, s))
    return tuple(rows)


def _full_attn_kv_split_from_table(table: tuple, base_ctas: int) -> Optional[int]:
    for lo, hi, s in table:
        if lo <= base_ctas <= hi:
            return s
    return None


@contextlib.contextmanager
def _trtllm_decode_sm_count(sm_count: int):
    # FlashInfer has no per-call KV split yet; it reads get_device_sm_count per call.
    original = flashinfer.decode.get_device_sm_count
    flashinfer.decode.get_device_sm_count = lambda device: sm_count
    try:
        yield
    finally:
        flashinfer.decode.get_device_sm_count = original


def _trtllm_native_nvfp4_kv_buffer(token_to_kv_pool, layer_id: int):
    """Return the pool-owned buffers in TRT-LLM GenMHA's native layout."""
    kv = token_to_kv_pool.layer_router.read(layer_id)
    pool = kv.view
    local_layer_id = kv.view_layer_id - pool.start_layer
    if pool.native_k_scale_buffer is None or pool.native_v_scale_buffer is None:
        raise RuntimeError(
            "TRT-LLM native FP4 KV cache requested from a pool without native scales."
        )
    k_scale = pool.native_k_scale_buffer[local_layer_id]
    v_scale = pool.native_v_scale_buffer[local_layer_id]
    scale_view_dtype = pool.quant_method.scale_buffer_view_dtype()
    if scale_view_dtype is not None:
        k_scale = k_scale.view(scale_view_dtype)
        v_scale = v_scale.view(scale_view_dtype)
    return (
        pool.k_buffer[local_layer_id],
        pool.v_buffer[local_layer_id],
        k_scale,
        v_scale,
    )


class FusedKVWriteTarget(NamedTuple):
    """`TRTLLMHAAttnBackend.fused_kv_write_target`: a layer's [num_slots, kv_dim]
    K/V cache views (FP8 E4M3, or BF16 for a BF16 window sub-pool), its write ids,
    and the float32 [1] scales FP8 K/V are divided by (unused for BF16)."""

    k_cache: torch.Tensor
    v_cache: torch.Tensor
    cache_loc: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor


@dataclass
class TRTLLMMHAMetadata:
    # Sequence lengths for the forward batch
    cache_seqlens_int32: torch.Tensor = None
    # Maximum sequence length for query
    max_seq_len_q: int = 1
    # Cumulative sequence lengths for `query
    cu_seqlens_q: torch.Tensor = None
    # Cumulative sequence lengths for key
    cu_seqlens_k: torch.Tensor = None
    # Page table, the index of KV Cache Tables/Blocks
    page_table: torch.Tensor = None
    # Page table for SWA layers (translated from full pool indices to SWA pool indices)
    swa_page_table: torch.Tensor = None
    # CP zigzag treats prev/next halves as a synthetic 2 * batch_size batch.
    zigzag_page_table: torch.Tensor = None
    zigzag_swa_page_table: torch.Tensor = None
    # full->SWA translated out_cache_loc (SWA KV-store write target)
    swa_out_cache_loc: torch.Tensor = None
    is_ragged_verify: bool = False
    # ENCODER_ONLY target-verify (bidirectional attention over the window):
    # bs*L single-token decode rows whose kv length spans the whole window,
    # so each token attends the full window despite the causal decode kernel.
    encoder_cache_seqlens: torch.Tensor = None
    encoder_page_table: torch.Tensor = None
    encoder_row_map: torch.Tensor = None
    # Prefix before trailing one-token requests; -1 means there is no decode tail.
    mixed_prefill_reqs: int = -1
    mixed_prefill_tokens: int = 0
    # fmha_v2 prefill: the (row, column) of each page-table entry the batch
    # reads, in copy order, and the block table over that copy.
    fmha_v2_copy_rows: torch.Tensor = None
    fmha_v2_copy_cols: torch.Tensor = None
    fmha_v2_block_table: torch.Tensor = None
    # Per-forward memoization of pre-expanded [B, 2, M] fmha_v2 block tables
    fmha_v2_block_tables: Optional[dict] = None
    # Per-forward decision for the global context layers (None = not decided yet;
    # True = trtllm-gen generation kernels; False = the context kernel).
    ctx_use_gen_kernel: Optional[bool] = None


class TRTLLMHAAttnBackend(FlashInferAttnBackend):
    """TRTLLM MHA attention kernel from flashinfer."""

    # Build the page table on-device from seq_lens (incl. the SWA-translated table
    # via the full->SWA lookup; see _fill_page_table_device), so we never need the
    # seq_lens_cpu D2H sync; opt out of it, matching trtllm_mla / triton.
    needs_cpu_seq_lens: bool = False

    supports_ragged_verify_graph: bool = True
    # Set in __init__ when decode length-group plans are reused within a forward.
    decode_split_hoist: bool = False
    _decode_group_plans: Optional[DecodeGroupPlans] = None
    _draft_kv_ring: Optional[DFlashDraftKVRing] = None
    _ring_page_cols: Optional[torch.Tensor] = None
    _encoder_only_reads_swa: bool = False
    # BF16-Q policy (set in _init_q_precision_policy) and the window sub-pool's KV
    # dtype (None: the global one's).
    _q_strict: bool = True
    _bf16q_fp8kv_transform: str = "k_only"
    swa_data_type: Optional[torch.dtype] = None
    _pf_sm_count: Optional[int] = None
    _encoder_verify_kv_splits: int = 0
    _full_attn_kv_split_table: tuple = ()
    # Set in __init__ when SGLANG_TRTLLM_MHA_PRIMS_TS_* moves verify calls to Prims-TS.
    _prims_ts: Optional[PrimsTSVerifyAttention] = None
    _swa_tg_spec: str = ""
    _prims_ts_padded_rows: bool = False
    # SGLANG_OPT_BQV_VERIFY: (kernel module, KV heads per rank) when on (_init_bqv).
    _bqv: Optional[tuple] = None
    _bqv_served: bool = False

    def shared_read_ends(self, fm: ForwardMode) -> SharedReadEnds:
        # Prefill metadata init snapshots all scheduler-shared inputs pre-replay.
        if fm == ForwardMode.EXTEND:
            return SharedReadEnds.PRE_REPLAY
        # Only metadata prep reads req_to_token in a draft-extend graph; the
        # model kernels consume the backend-owned page table after it.
        if (
            fm.is_draft_extend_v2()
            and envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get()
            and envs.SGLANG_ENABLE_NV_MEGA_PDDEC_RUNTIME_OPTIMIZATION.get()
        ):
            return SharedReadEnds.IN_REPLAY
        return super().shared_read_ends(fm)

    def __init__(
        self,
        model_runner: ModelRunner,
        skip_prefill: bool = False,
        kv_indptr_buf: Optional[torch.Tensor] = None,
        kv_last_page_len_buf: Optional[torch.Tensor] = None,
        speculative_step_id: int = 0,
        window_kv_indptr_buf: Optional[torch.Tensor] = None,
    ):
        # Capture workspace size before super().__init__() to preserve user's
        # SGLANG_FLASHINFER_WORKSPACE_SIZE setting (may be overridden by parent)
        env_var = envs.SGLANG_FLASHINFER_WORKSPACE_SIZE
        workspace_size_bytes = (
            env_var.get()
            if env_var.is_set()
            else DEFAULT_WORKSPACE_SIZE_MB * 1024 * 1024
        )

        super().__init__(
            model_runner,
            skip_prefill,
            kv_indptr_buf,
            kv_last_page_len_buf,
            window_kv_indptr_buf=window_kv_indptr_buf,
        )
        self.prefill_kv_access = self.kv_cache_quant_method.resolve_attention_access(
            "prefill", "trtllm_mha"
        )
        self.decode_kv_access = self.kv_cache_quant_method.resolve_attention_access(
            "decode", "trtllm_mha"
        )
        prefill_is_trtllm_mha = (
            model_runner.prefill_attention_backend_str == "trtllm_mha"
        )
        decode_is_trtllm_mha = model_runner.decode_attention_backend_str == "trtllm_mha"
        if prefill_is_trtllm_mha:
            self._check_prefill_kv_access()
        if decode_is_trtllm_mha:
            self._check_decode_kv_access()
        self.prefill_uses_native_fp4 = (
            prefill_is_trtllm_mha
            and self.prefill_kv_access.kind == KVCacheAttentionAccessKind.NATIVE_FP4
        )
        self.decode_uses_native_fp4 = (
            decode_is_trtllm_mha
            and self.decode_kv_access.kind == KVCacheAttentionAccessKind.NATIVE_FP4
        )
        self.is_nvfp4_kvcache = (
            self.prefill_uses_native_fp4
            and self.prefill_kv_access.scale_recipe == "nvfp4"
        ) or (
            self.decode_uses_native_fp4
            and self.decode_kv_access.scale_recipe == "nvfp4"
        )

        config = model_runner.model_config

        # MHA-specific dimensions
        self.hidden_size = config.hidden_size

        # Runtime parameters
        self.data_type = model_runner.kv_cache_dtype
        self.q_data_type = model_runner.dtype
        self.page_size = self._kernel_page_size(model_runner)
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.device = model_runner.device

        # XQA (SM90/SM120) consumes the legacy linear NVFP4 scale layout and
        # BF16 Q/O. TRT-LLM GenMHA (SM100) consumes physical HND scales and
        # requires FP8 Q/O.
        self.is_xqa_impl = get_platform().is_sm90 or get_platform().is_sm120
        if self.prefill_uses_native_fp4 and self.is_xqa_impl:
            raise ValueError(
                "Native NVFP4 prefill with trtllm_mha requires SM100 "
                "TRT-LLM GenMHA. Use --prefill-attention-backend flashinfer "
                "with XQA on SM90/SM120."
            )
        self.uses_trtllm_gen_native_fp4 = self.is_nvfp4_kvcache and not self.is_xqa_impl

        # Speculative decoding
        # Only support topk <= 1 for now.
        self.topk = get_spec().speculative_eagle_topk or 0
        self.speculative_step_id = speculative_step_id
        self.target_verify_metadata = {}
        self.speculative_num_draft_tokens = get_spec().speculative_num_draft_tokens
        self.is_draft_runner = model_runner.is_draft_worker
        self._verify_mask: Optional[VerifyMask] = None

        self._nvfp4_fp8_output = None
        if self.uses_trtllm_gen_native_fp4:
            prefill_limit = 0
            if self.prefill_uses_native_fp4 and not skip_prefill:
                # Includes PP dynamic-chunk growth and piecewise capture bounds.
                prefill_limit = _native_fp4_prefill_output_capacity(
                    self.max_kv_len,
                    get_schedule().max_prefill_tokens or 0,
                    max_prefill_buffer_tokens(),
                )
            decode_limit = 0
            if self.decode_uses_native_fp4:
                # TARGET_VERIFY submits one query row per draft token. Use the
                # widest adaptive-spec candidate too: the output buffer is
                # shared by eager execution and every captured CUDA graph.
                decode_limit = _native_fp4_decode_output_capacity(
                    model_runner.max_running_requests,
                    max_speculative_num_draft_tokens(),
                    get_exec().graph.cuda_graph_config.decode.max_bs,
                )
            max_native_tokens = max(prefill_limit, decode_limit)
            num_q_heads = config.num_attention_heads // get_parallel().attn_tp_size
            self._nvfp4_fp8_output = get_buffer(
                f"trtllm_mha_nvfp4_output_{max_native_tokens}_"
                f"{num_q_heads}_{config.head_dim}",
                lambda: torch.empty(
                    (max_native_tokens, num_q_heads, config.head_dim),
                    dtype=torch.float8_e4m3fn,
                    device=self.device,
                ),
            )

        # Workspace allocation
        self.workspace_size = workspace_size_bytes
        semaphore_bytes = _XQA_SEMAPHORE_BYTES if self.is_xqa_impl else 0
        # Allocate buffers
        self.workspace_buffer = get_buffer(
            "trtllm_mha_zero_workspace",
            lambda: torch.zeros(
                semaphore_bytes + self.workspace_size,
                dtype=torch.uint8,
                device=model_runner.device,
            ),
        )
        self.fmha_v2_workspace_buffer = self.workspace_buffer[semaphore_bytes:]

        # CUDA graph state
        self.decode_cuda_graph_metadata = {}

        # True iff ENCODER_ONLY (bidirectional) layers need the expanded
        # TARGET_VERIFY metadata (TRTLLMMHAMetadata.encoder_*). GenMHA with
        # FP8/BF16 output folds the verify window into the GQA group instead.
        self.expand_encoder_only_verify = (
            self.is_xqa_impl or self.uses_trtllm_gen_native_fp4
        ) and any(
            getattr(module, "attn_type", None) == AttentionType.ENCODER_ONLY
            for module in model_runner.model.modules()
        )

        # SWA hybrid models split the KV cache into full and SWA pools with
        # separate index spaces; SWA layers need a translated page_table.
        self._swa_kv_pool = resolve_window_kv_pool(model_runner)
        # Raw full->swa index mapping tensor for the fused cuda-graph
        # metadata kernel (gather + // page_size happen on device). The unified
        # pool has no token-level mapping, so this is a static-pool mechanism.
        if self._swa_kv_pool is not None and not self.runner_ids.is_translating:
            self._swa_full_to_swa_mapping = self._swa_kv_pool.full_to_swa_index_mapping
            assert self._swa_full_to_swa_mapping is not None, (
                "SWA pool must register full_to_swa_index_mapping before "
                "TRTLLMHAAttnBackend is constructed"
            )
        else:
            self._swa_full_to_swa_mapping = None
        self._encoder_only_reads_swa = self._encoder_only_reads_window_table(
            model_runner.model
        )
        # SGLANG_OPT_SWA_KV_CACHE_DTYPE: the window sub-pool may hold another dtype
        # than the full one (BF16 SWA K/V next to FP8 global K/V). Layers of that
        # sub-pool take their KV dtype and descales from it (layer_kv_dtype).
        self.swa_data_type = (
            getattr(self._swa_kv_pool, "swa_dtype", None) or self.data_type
        )

        # Static page-table width (upper bound). The CUDA-graph path builds the
        # page table on-device sized to this constant, so it never reads a runtime
        # max. See _fill_page_table_device.
        self.max_num_pages = (self.max_kv_len + self.page_size - 1) // self.page_size

        # Forward metadata
        self.forward_metadata: Optional[TRTLLMMHAMetadata] = None

        # Init backend (XQA or TRTLLM-GEN)
        # We need to specify q_type and out_type for different backend
        # XQA: (q_type must be bf16)
        #   KV bf16: q_type = bf16, out_type=model_runner.dtype
        #   KV fp8: q_type = bf16, out_type=model_runner.dtype
        # TRTLLM-GEN:
        #   KV bf16: q_type = bf16, out_type=model_runner.dtype
        #   KV fp8: q_type = fp8, out_type=model_runner.dtype
        # fmha_v2 prefill kernel supports SM90 and SM120
        self.use_fmha_v2 = get_platform().is_sm90 or get_platform().is_sm120
        # trtllm-gen serves page_size >= 128 only through its dynamic
        # tokens-per-page kernels, which exist solely for GQA with equal QK/V
        # head dims (power-of-2 pages). Mirror that precondition here so an
        # unsupported combo fails at construction instead of as a
        # "Missing TRTLLM-GEN kernel" error during CUDA-graph capture.
        # XQA (SM90/SM120 decode) has native page-128 kernels; no check needed.
        if self.page_size >= 128 and not self.is_xqa_impl:
            attn_tp_size = get_parallel().attn_tp_size
            num_q_heads = config.num_attention_heads // attn_tp_size
            num_kv_heads = config.get_num_kv_heads(attn_tp_size)
            if (
                num_q_heads // num_kv_heads <= 1
                or config.head_dim != config.v_head_dim
                or self.page_size & (self.page_size - 1) != 0
            ):
                raise ValueError(
                    f"trtllm_mha with page_size={self.page_size} requires "
                    f"trtllm-gen's dynamic tokens-per-page kernels, which only "
                    f"support GQA (q heads per kv head > 1, got "
                    f"{num_q_heads}/{num_kv_heads}) with equal QK/V head dims "
                    f"(got {config.head_dim}/{config.v_head_dim}) and a "
                    f"power-of-2 page size. Use --page-size 64 instead."
                )

        # Owned here, and sized for the widest batch this backend can see, so
        # FlashInfer does not allocate and zero a fresh counter buffer per
        # attention layer inside the captured decode graph.
        self._multi_ctas_kv_counter_buffer = (
            make_persistent_multi_ctas_kv_counter_buffer(
                torch.device(self.device),
                num_q_heads=config.num_attention_heads,
                max_batch_size=(model_runner.max_running_requests + 1)
                * max(1, self.speculative_num_draft_tokens or 1),
            )
        )
        # Same reason for the fused FP8 KV-cache write's fallback scales: it
        # needs float32 [1] tensors, and layers without checkpoint kv scales
        # would otherwise have torch.ones() build them on every call.
        self._default_kv_scale = get_buffer(
            "trtllm_mha_default_kv_scale",
            lambda: torch.ones(1, dtype=torch.float32, device=self.device),
        )
        self._init_q_precision_policy()
        self.decode_seq_len_splits = envs.SGLANG_TRTLLM_MHA_DECODE_SEQ_LEN_SPLITS.get()
        if self.decode_seq_len_splits < 1:
            raise ValueError(
                "SGLANG_TRTLLM_MHA_DECODE_SEQ_LEN_SPLITS must be at least 1, "
                f"got {self.decode_seq_len_splits}"
            )
        # TRTLLM-GEN (SM100) only; the XQA decode kernels pick their own split.
        self._full_attn_kv_splits = (
            0 if self.is_xqa_impl else envs.SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS.get()
        )
        # Draft (ENCODER_ONLY) verify rows: the same mechanism, separate knob.
        self._encoder_verify_kv_splits = (
            0
            if self.is_xqa_impl
            else envs.SGLANG_TRTLLM_MHA_ENCODER_VERIFY_KV_SPLITS.get()
        )
        # SGLANG_OPT_TRTLLM_MHA_FULL_ATTN_KV_SPLITS_TABLE: per-base-CTA-count splits of
        # the global target verify (GB300 table under "auto"; none on VR).
        table_spec = (
            ""
            if self.is_xqa_impl
            else envs.SGLANG_OPT_TRTLLM_MHA_FULL_ATTN_KV_SPLITS_TABLE.get().strip()
        )
        self._full_attn_kv_split_table = (
            _parse_full_attn_kv_split_table(
                table_spec,
                (
                    tuple(torch.cuda.get_device_capability(torch.device(self.device)))
                    if table_spec == "auto"
                    else None
                ),
            )
            if table_spec
            else ()
        )
        if (
            self._full_attn_kv_splits > 1
            or self._encoder_verify_kv_splits > 1
            or self._full_attn_kv_split_table
        ):
            self._init_full_attn_kv_splits(v_head_dim=config.v_head_dim)
        self.decode_split_hoist = (
            self.decode_seq_len_splits > 1
            and envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get()
            and envs.SGLANG_ENABLE_NV_MEGA_PDDEC_RUNTIME_OPTIMIZATION.get()
        )
        self._decode_group_plans = (
            DecodeGroupPlans() if self.decode_split_hoist else None
        )
        self._xqa_spec_dec_mask = None
        if self.is_xqa_impl and self.speculative_num_draft_tokens:
            draft_len = self.speculative_num_draft_tokens
            max_bs = model_runner.max_running_requests + 1
            words_per_row = (draft_len + 31) // 32 * 2
            row = torch.arange(draft_len, dtype=torch.int32)[:, None]
            word = torch.arange(words_per_row, dtype=torch.int32)[None, :]
            bits = (row + 1 - 16 * word).clamp(0, 16)
            mask = ((1 << bits) - 1).to(torch.uint16)
            self._xqa_spec_dec_mask = (
                mask.unsqueeze(0).expand(max_bs, -1, -1).contiguous().to(self.device)
            )
        # SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_TG_BS: BF16 SWA verify batch ranges served
        # by trtllm-gen instead of the Prims-TS SWA family.
        self._swa_tg_spec = envs.SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_TG_BS.get().strip()
        if self._swa_tg_spec not in ("", "vt"):
            raise ValueError(
                "SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_TG_BS must be '' or vt, got "
                f"{self._swa_tg_spec!r}"
            )
        self._swa_tg_by_kv_heads: dict = {}
        # SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_PADDED_ROWS: eager verify metadata takes q_len
        # from spec_info, and Prims-TS serves Q with MLP-sync pad rows.
        self._prims_ts_padded_rows = (
            envs.SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_PADDED_ROWS.get()
        )
        self._prims_ts = self._init_prims_ts(model_runner)
        self._bqv = self._init_bqv(model_runner)

    def layer_kv_dtype(self, layer: RadixAttention) -> torch.dtype:
        """KV cache dtype of ``layer``'s sub-pool: the window sub-pool's
        (SGLANG_OPT_SWA_KV_CACHE_DTYPE) for a window layer, else ``data_type``
        (--kv-cache-dtype, the global pool's)."""
        if self.swa_data_type in (None, self.data_type):
            return self.data_type
        return pool_layer_kv_dtype(self._swa_kv_pool, layer.layer_id)

    def _init_q_precision_policy(self) -> None:
        """BF16-Q policy state (SGLANG_ATTN_Q_BF16_STRICT,
        SGLANG_ATTN_BF16Q_FP8KV_TRANSFORM) and its start-up checks."""
        self._q_strict = envs.SGLANG_ATTN_Q_BF16_STRICT.get()
        mode = envs.SGLANG_ATTN_BF16Q_FP8KV_TRANSFORM.get().strip() or "k_only"
        if mode not in ("k_only", "separate_kv"):
            raise ValueError(
                "SGLANG_ATTN_BF16Q_FP8KV_TRANSFORM must be k_only or separate_kv, "
                f"got {mode!r}"
            )
        self._bf16q_fp8kv_transform = mode
        if (
            self._q_strict
            and not self.is_xqa_impl
            and (self.decode_uses_native_fp4 or self.prefill_uses_native_fp4)
        ):
            raise RuntimeError(
                "SGLANG_ATTN_Q_BF16_STRICT: native FP4 KV on trtllm-gen takes an FP8 "
                "attention query; only a BF16 query is allowed."
            )
        if self.is_draft_runner and self.data_type not in (
            torch.bfloat16,
            torch.float16,
        ):
            logger.warning(
                "Draft runner KV cache is %s: the InferenceX draft-model precision rule "
                "keeps the framework default for the draft (BF16 for the Ergo DSpark "
                "draft; --speculative-draft-kv-cache-dtype bf16).",
                self.data_type,
            )
        has_fp8_kv = torch.float8_e4m3fn in (self.data_type, self.swa_data_type)
        if (
            mode == "k_only"
            and has_fp8_kv
            and not self.is_xqa_impl
            and getattr(self, "device", None) is not None
            and torch.device(self.device).type == "cuda"
            and torch.cuda.is_available()
        ):
            # FlashInfer's K-only cubins read V through an unswizzled TMA box (wrong
            # attention output); install the host-side fix and self-test it, or refuse
            # to start.
            from sglang.srt.layers.attention.trtllm_gen_konly_fix import (
                ensure_konly_fmha,
            )

            ensure_konly_fmha(torch.device(self.device))
        print_info_once(
            "TRTLLM MHA attention query: BF16 everywhere (decode, verify, extend); "
            + (
                f"FP8 K/V read as BF16Q/FP8KV ({mode} on the generation kernels, "
                "global-layer prefill auto); "
                if has_fp8_kv
                else ""
            )
            + f"STRICT {'on' if self._q_strict else 'off'}."
        )

    def _check_attn_q(self, q: torch.Tensor, site: str) -> None:
        """SGLANG_ATTN_Q_BF16_STRICT: refuse a non-model-dtype (FP8) attention query."""
        if self._q_strict and q.dtype != self.q_data_type:
            raise RuntimeError(
                f"SGLANG_ATTN_Q_BF16_STRICT: trtllm_mha {site} would run attention "
                f"with a {q.dtype} query (model dtype {self.q_data_type}); the "
                "InferenceX Ergo precision policy allows only a BF16 attention query."
            )

    def _bf16q_fp8kv_kwargs(self, query: torch.Tensor, kv_cache) -> dict:
        """trtllm_batch_decode_with_kv_cache's transform mode for a BF16 Q over FP8
        K/V (SGLANG_ATTN_BF16Q_FP8KV_TRANSFORM); {} for any other dtype pair."""
        k_cache = kv_cache[0] if isinstance(kv_cache, (tuple, list)) else kv_cache
        if (
            query.dtype == torch.bfloat16
            and k_cache.dtype == torch.float8_e4m3fn
            and not self.is_xqa_impl
        ):
            return {"bf16q_fp8kv_transform_mode": self._bf16q_fp8kv_transform}
        return {}

    def _prims_ts_kv_ok(self, kv_dtype: torch.dtype) -> bool:
        """Whether verify layers on a ``kv_dtype`` sub-pool have a Prims-TS path:
        FP8 E4M3, or BF16 on the target runner with a BF16 model on trtllm-gen
        (the draft runner's BF16 pool goes through SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_DRAFT)."""
        if kv_dtype == torch.float8_e4m3fn:
            return True
        return (
            kv_dtype == torch.bfloat16
            and self.q_data_type == torch.bfloat16
            and not self.is_xqa_impl
            and not self.is_draft_runner
        )

    def _swa_bf16_kv_stages(self, kv_heads: int = 1) -> tuple:
        """PrimsTSFamily.batch_config_fields of the BF16 SWA family
        (SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_STAGES; "auto": this GPU's table at
        ``kv_heads`` KV heads per rank, () where there is none, e.g. VR)."""
        spec = envs.SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_STAGES.get().strip()
        if spec == "auto":
            cc = tuple(torch.cuda.get_device_capability(self.device))
            spec = _SWA_BF16_KV_STAGES_BY_CC_KVH.get(
                (cc, kv_heads), _SWA_BF16_KV_STAGES_BY_CC.get(cc, "")
            )
        return parse_batch_kv_stages(spec)

    def _swa_bf16_window_splits(self, strict: bool = False, kv_heads: int = 1) -> dict:
        """PrimsTSFamily fields of the BF16 SWA family's per-batch window splits
        (SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_SPLITS): {} when the table is
        empty. On a FlashInfer that cannot plan a window split (stock 0.7.7, no
        patch 0005) the table's split entries run one split with their plan
        fields ("vts": the "vt" table)."""
        spec = envs.SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_SPLITS.get().strip()
        cc = tuple(torch.cuda.get_device_capability(self.device))
        any_q = {}
        if spec in ("vt", "vts") and cc in _SWA_BF16_VT_ANY_Q_LEN:
            any_q = dict(split_entries_any_q_len=True)
        if spec == "auto":
            # This GPU's window-split table (GB300); "" (one split) elsewhere, VR too.
            spec = _SWA_BF16_WINDOW_SPLITS_BY_CC.get(cc, "")
        name = spec if spec in ("vt", "vts") else ""
        can_split = prims_ts_window_split_supported()
        if name:
            if name == "vts" and not can_split:
                name = "vt"
            spec = (_SWA_BF16_VT_SPLITS if name == "vt" else _SWA_BF16_VTS_SPLITS).get(
                (cc, kv_heads), ""
            )
            if not spec:
                if strict:
                    raise RuntimeError(
                        f"SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_STRICT: no code-{name} BF16 SWA "
                        f"split table for compute capability {cc} at {kv_heads} KV "
                        "heads per rank."
                    )
                logger.warning(
                    "SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_SPLITS=%s: no table for "
                    "%s at %d KV heads per rank; the BF16 SWA family keeps one split.",
                    name,
                    cc,
                    kv_heads,
                )
        table = parse_batch_splits(spec)
        if any(splits > 1 for _, splits, _ in table) and not can_split:
            one_split = tuple((b, 1, fields) for b, _, fields in table)
            logger.warning(
                "SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_SPLITS: %s cannot plan a "
                "sliding-window KV split (the cluster SMEM merge with PDL needs "
                "FlashInfer patch 0005); the BF16 SWA family runs %s.",
                trtllm_mha_prims_ts_fi.describe(),
                one_split,
            )
            table = one_split
        if not any(splits > 1 for _, splits, _ in table):
            # One split everywhere: only the per-batch plan fields apply (no reducer).
            if any(fields for _, _, fields in table):
                return dict(batch_splits=table, **any_q)
            return {}
        # One KV loop iteration per split at least: a window holds a few tiles.
        return dict(
            batch_splits=table,
            split_kv_mode="cluster_smem_reduction",
            min_loop_iters=1,
            **any_q,
        )

    def _init_prims_ts(self, model_runner: ModelRunner):
        """Prims-TS verify attention for the families the SGLANG_TRTLLM_MHA_PRIMS_TS_*
        flags enable and this model has layers for; None when there are none."""
        # SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_DRAFT: the draft runner's own (BF16 KV)
        # DECODER verify layers, with the draft's split / tile / stage plan.
        draft = (
            envs.SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_DRAFT.get()
            and self.is_draft_runner
            and self.data_type == torch.bfloat16
            and self.q_data_type == torch.bfloat16
        )
        wanted = {
            "target": envs.SGLANG_TRTLLM_MHA_PRIMS_TS_TARGET.get() or draft,
            "swa": envs.SGLANG_TRTLLM_MHA_PRIMS_TS_SWA.get() or draft,
        }
        if not any(wanted.values()) or not self.speculative_num_draft_tokens:
            return None
        swa_data_type = self.swa_data_type or self.data_type
        reason = None
        if self.is_xqa_impl or (
            tuple(torch.cuda.get_device_capability(self.device))
            not in _PRIMS_TS_COMPUTE_CAPABILITIES
        ):
            reason = "it needs an SM100-family GPU"
        elif not trtllm_mha_prims_ts_fi.available():
            reason = trtllm_mha_prims_ts_fi.describe()
        elif draft:
            pass  # BF16 Q/KV (checked above)
        elif self.is_nvfp4_kvcache or not any(
            self._prims_ts_kv_ok(dtype) for dtype in (self.data_type, swa_data_type)
        ):
            reason = "it needs an FP8 (e4m3) or BF16 KV cache (BF16 model)"
        elif self.decode_seq_len_splits != 1:
            reason = "SGLANG_TRTLLM_MHA_DECODE_SEQ_LEN_SPLITS is above 1"
        elif envs.SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR.get() is not None:
            reason = "SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR is set"
        elif self.expand_encoder_only_verify:
            # Prims-TS handles only DECODER layers and has not been validated next
            # to the expanded ENCODER_ONLY verify metadata.
            reason = "the ENCODER_ONLY verify rows are expanded"
        strict = envs.SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_STRICT.get()
        # STRICT guards the families a runner was asked to run: the target runner
        # always, the draft runner only when SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_DRAFT asks
        # for its Prims-TS draft family. Without that flag the draft runner's verify is
        # trtllm-gen by design (the TARGET / SWA flags name the target model's
        # layers), so its "unavailable" is not a fallback and must not raise.
        if reason is not None:
            if strict and (
                not self.is_draft_runner
                or envs.SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_DRAFT.get()
            ):
                raise RuntimeError(
                    "SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_STRICT: Prims-TS verify attention "
                    f"is unavailable ({reason})."
                )
            logger.warning(
                "SGLANG_TRTLLM_MHA_PRIMS_TS_* ignored (trtllm-gen verify): %s.", reason
            )
            return None

        splits = {
            "target": envs.SGLANG_TRTLLM_MHA_PRIMS_TS_TARGET_SPLITS.get(),
            "swa": 0,  # one CTA per Q tile unless a window-split table applies
        }
        split_kv_mode, config_fields = "", ()
        if draft:
            # 32 forced splits per (request, KV head), standalone reducer, 16-row Q
            # tiles (four Q-tile CTAs per split over the 56 grouped rows), 6 KV
            # stages (Prims-TS's default is 4).
            splits = {"target": _PRIMS_TS_DRAFT_SPLITS, "swa": _PRIMS_TS_DRAFT_SPLITS}
            split_kv_mode = "gmem_reduction_with_separate_kernel"
            config_fields = _PRIMS_TS_DRAFT_CONFIG_FIELDS
        reducer = envs.SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_REDUCER.get().strip()
        if reducer:
            from sglang.srt.layers.attention.trtllm_mha_prims_ts_reducer import (
                parse_reducer_mode,
            )

            if parse_reducer_mode(reducer) is None:  # raises on a malformed mode
                reducer = ""
        # SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_PDL: launch ordering only.
        launch_fields = (
            (("use_pdl", True),)
            if envs.SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_PDL.get()
            else ()
        )
        # SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_EARLY_TRIGGER: release the PDL dependents right
        # after the acquire (FlashInfer patch 0004's config field when present, else
        # trtllm_mha_prims_ts_early on stock FlashInfer).
        early_trigger = envs.SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_EARLY_TRIGGER.get()
        early_mode = ""
        if early_trigger:
            if not launch_fields:
                logger.warning(
                    "SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_EARLY_TRIGGER needs "
                    "SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_PDL (the release follows the PDL "
                    "acquire): Prims-TS keeps its tail release."
                )
                early_trigger = False
            elif trtllm_mha_prims_ts_early.config_has_field():
                launch_fields += (("early_launch_dependents", True),)
                early_trigger, early_mode = False, "FlashInfer early_launch_dependents"
            elif why := trtllm_mha_prims_ts_early.supported():
                logger.warning(
                    "SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_EARLY_TRIGGER: the early release "
                    "cannot be applied to this FlashInfer (%s); Prims-TS keeps plain "
                    "PDL with its tail release.",
                    why,
                )
                early_trigger = False
            else:
                early_mode = "sglang release after the PDL acquire"
        families: dict[str, PrimsTSFamily] = {}
        skipped: set[str] = set()  # families not planned here (logged once)
        for module in model_runner.model.modules():
            if not isinstance(module, RadixAttention):
                continue
            if module.attn_type != AttentionType.DECODER:
                continue
            window = module.sliding_window_size
            name = "swa" if window >= 0 else "target"
            if (
                not wanted[name]
                or name in families
                or name in skipped
                or module.head_dim != module.v_head_dim
            ):
                continue
            # Per-family KV dtype: the global (target) family on the full pool
            # (--kv-cache-dtype), the SWA family on the window sub-pool
            # (SGLANG_OPT_SWA_KV_CACHE_DTYPE). The query is always the model's
            # BF16 (SGLANG_ATTN_Q_BF16_STRICT policy).
            if draft:
                family = dict(q_dtype=torch.bfloat16, kv_dtype=torch.bfloat16)
            else:
                kv_dtype = swa_data_type if name == "swa" else self.data_type
                if not self._prims_ts_kv_ok(kv_dtype):
                    if strict:
                        raise RuntimeError(
                            "SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_STRICT: no Prims-TS "
                            f"{name} verify path for a {kv_dtype} KV cache here."
                        )
                    logger.warning(
                        "Prims-TS %s verify attention off: no Prims-TS path for a "
                        "%s KV cache here (trtllm-gen verify).",
                        name,
                        kv_dtype,
                    )
                    skipped.add(name)
                    continue
                if self.q_data_type != kv_dtype:
                    # BF16 Q over FP8 K/V: trtllm-gen's BF16Q/FP8KV generation
                    # kernels (Prims-TS's TransformKv plans measured 4.4-7.3x slower
                    # than its FP8-Q plans and trtllm-gen 1.26-1.63x, GB300 L0 12-11).
                    logger.info(
                        "Prims-TS %s family not planned: BF16-Q %s verify over FP8 K/V "
                        "runs on trtllm-gen.",
                        name,
                        name,
                    )
                    skipped.add(name)
                    continue
                family = dict(q_dtype=self.q_data_type, kv_dtype=kv_dtype)
                if name == "swa" and kv_dtype == torch.bfloat16:
                    family["batch_config_fields"] = self._swa_bf16_kv_stages(
                        module.tp_k_head_num
                    )
                    family.update(
                        self._swa_bf16_window_splits(strict, module.tp_k_head_num)
                    )
            family.setdefault("split_kv_mode", split_kv_mode)
            families[name] = PrimsTSFamily(
                name=name,
                mask_type="causal",
                window_left=window,
                num_qo_heads=module.tp_q_head_num,
                num_kv_heads=module.tp_k_head_num,
                head_dim=module.head_dim,
                splits=max(0, splits[name]),
                config_fields=config_fields,
                launch_fields=launch_fields,
                early_trigger=early_trigger,
                reducer=reducer,
                **family,
            )
        if not families:
            return None
        try:
            prims_ts = PrimsTSVerifyAttention(
                list(families.values()),
                device=torch.device(self.device),
                page_size=self.page_size,
                max_kv_len=self.max_num_pages * self.page_size,
                q_dtype=self.q_data_type,
                kv_dtype=self.data_type,
                out_dtype=self.q_data_type,
                strict=strict,
                padded_rows=self._prims_ts_padded_rows,
            )
        except Exception as e:  # noqa: BLE001 - experimental FlashInfer API
            if strict:
                raise
            logger.warning(
                "SGLANG_TRTLLM_MHA_PRIMS_TS_* ignored (trtllm-gen verify): %r", e
            )
            return None
        print_info_once(
            (
                "TRTLLM MHA draft verify attention on Prims-TS (BF16, "
                f"{split_kv_mode}, {dict(config_fields)}): "
                if draft
                else "TRTLLM MHA verify attention on Prims-TS: "
            )
            + ", ".join(
                f"{f.name} ({f.mask_type}, window_left {f.window_left}, splits "
                f"{f.splits or 'auto'}"
                + (
                    f", per batch {f.split_kv_mode or 'one split'} "
                    + ",".join(
                        f"B<={b}:{n}" + (f"{dict(fl)}" if fl else "")
                        for b, n, fl in f.batch_splits
                    )
                    if f.batch_splits
                    else ""
                )
                + f", Q {str(f.q_dtype).replace('torch.', '')} / KV "
                f"{str(f.kv_dtype).replace('torch.', '')})"
                for f in families.values()
            )
            + (
                "; requested launch fields "
                + ", ".join(f"{k}={v}" for k, v in launch_fields)
                + " (a plan may drop use_pdl; each family's plan line shows the planned ones)"
                if launch_fields
                else ""
            )
            + (f"; split-KV reducer {reducer}" if reducer else "")
            + (f"; early PDL release: {early_mode}" if early_mode else "")
        )
        return prims_ts

    def _bf16q_fp8kv_k_only(self) -> bool:
        """Whether BF16 Q over FP8 K/V runs with k_only semantics (P E4M3 x V E4M3), the
        only transform the bqv kernel implements: SGLANG_ATTN_BF16Q_FP8KV_TRANSFORM of the
        BF16-Q attention policy (``_bf16q_fp8kv_transform``, default k_only)."""
        return getattr(self, "_bf16q_fp8kv_transform", "k_only") == "k_only"

    def _init_bqv(self, model_runner: ModelRunner):
        """SGLANG_OPT_BQV_VERIFY: (kernel module, KV heads per rank) for the target
        runner's global-layer verify, or None (off / not applicable)."""
        if not envs.SGLANG_OPT_BQV_VERIFY.get() or self.is_draft_runner:
            return None
        cc = tuple(torch.cuda.get_device_capability(self.device))
        config = model_runner.model_config
        attn_tp_size = get_parallel().attn_tp_size
        kv_heads = config.get_num_kv_heads(attn_tp_size)
        why = None
        if cc not in ((10, 0), (10, 3), (10, 7)):
            why = f"compute capability {cc}"
        elif self.data_type != torch.float8_e4m3fn:
            why = f"global-layer KV cache {self.data_type}"
        elif self.q_data_type != torch.bfloat16:
            why = "attention query is not BF16"
        elif not self._bf16q_fp8kv_k_only():
            why = "SGLANG_ATTN_BF16Q_FP8KV_TRANSFORM is not k_only (the kernel's P is E4M3)"
        elif self.page_size != 64 or config.head_dim != 128 or kv_heads not in (1, 2):
            why = f"page {self.page_size}, head dim {config.head_dim}, {kv_heads} KV heads"
        elif config.num_attention_heads // attn_tp_size != 8 * kv_heads:
            why = "the kernel needs 8 q heads per KV head"
        if why is not None:
            logger.warning("SGLANG_OPT_BQV_VERIFY ignored: %s.", why)
            return None
        from sglang.srt.layers.attention.bf16q_fp8kv_verify import verify_attention

        logger.info(
            "SGLANG_OPT_BQV_VERIFY: global-layer target verify on the bqv BF16-Q x FP8-KV "
            "kernel (k_only: P E4M3 x V E4M3, batches all, %d KV heads per rank).",
            kv_heads,
        )
        return verify_attention, kv_heads

    def _bqv_precompile(self, q_tokens: int) -> None:
        """Compile the bqv variants a target-verify graph of width q_tokens can launch
        (one work item, several, many) before CUDA graph capture."""
        mod, kv_heads = self._bqv
        if not 1 <= q_tokens <= mod.MAX_QT:
            return
        for reqs in sorted({1, 2, -(-mod.MERGE_ROWS_MIN_ITEMS // kv_heads)}):
            mod.compile_verify(q_tokens, reqs, kv_heads)

    def _run_bqv_verify(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        page_table: torch.Tensor,
        layer: RadixAttention,
        bmm1_scale,
        bmm2_scale,
    ) -> Optional[torch.Tensor]:
        """SGLANG_OPT_BQV_VERIFY: a global layer's fixed-q-len target verify with BF16 Q
        over FP8 K/V on the bqv kernel, [tokens, q heads * dim] BF16. None: not covered
        (the caller's verify path runs)."""
        metadata = self.forward_metadata
        if (
            metadata.is_ragged_verify
            or layer.attn_type != AttentionType.DECODER
            or layer.sliding_window_size >= 0
            or q.dtype != torch.bfloat16
            or k_cache.dtype != torch.float8_e4m3fn
            or not isinstance(bmm1_scale, float)
            or not isinstance(bmm2_scale, float)
        ):
            return None
        mod, _ = self._bqv
        seq_lens = metadata.cache_seqlens_int32
        bs = seq_lens.shape[0]
        q2 = q.reshape(-1, layer.tp_q_head_num * layer.head_dim)
        # bqv derives the verify width from rows // bs. Serve only when that is the
        # metadata's width: an eager verify Q may carry MLP-sync pad rows (rows > bs *
        # q_len), and below attn_tp requests rows // bs would overstate q_len and shift
        # the causal window.
        q_len = metadata.max_seq_len_q
        try:
            k4 = mod.paged_view(k_cache, layer.tp_k_head_num)
            v4 = mod.paged_view(v_cache, layer.tp_v_head_num)
            why = (
                mod.unsupported(k4, v4, q_len, layer.tp_q_head_num, bs)
                if q2.shape[0] == bs * q_len
                else f"{q2.shape[0]} verify tokens for {bs} requests x q_len {q_len}"
            )
        except ValueError as e:
            why = str(e)
        if why is None and page_table.stride(-1) != 1:
            why = "page table rows not contiguous"
        if why is not None:
            logger.warning_once("SGLANG_OPT_BQV_VERIFY: call not covered (%s).", why)
            return None
        if not q2.is_contiguous() or q2.data_ptr() % 32:
            q2 = q2.clone(memory_format=torch.contiguous_format)
        out = torch.empty_like(q2)
        if not self._bqv_served:
            self._bqv_served = True
            logger.info(
                "SGLANG_OPT_BQV_VERIFY: serving global-layer target verify (first call: "
                "%d requests x %d tokens, %d KV heads, k_only).",
                bs,
                q2.shape[0] // bs,
                layer.tp_k_head_num,
            )
        # Scale = q * k descale * layer scaling (bmm1), output scale = v descale (bmm2).
        return mod.vs_verify_attn(
            q2,
            k4,
            v4,
            page_table[:bs],
            seq_lens,
            out,
            bmm1_scale,
            1.0,
            bmm2_scale,
        )

    def _init_full_attn_kv_splits(self, *, v_head_dim: int) -> None:
        self._full_attn_kv_split_min_bs = max(
            1, envs.SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS_MIN_BS.get()
        )
        self._device_sm_count = flashinfer.utils.get_device_sm_count(
            torch.device(self.device)
        )
        # Every split CTA keeps its partials within half the workspace and takes
        # one int32 semaphore of the counter buffer (counted in multiples of 8).
        scratch_bytes_per_cta = _KV_SPLIT_SCRATCH_ROWS_PER_CTA * (8 + 4 * v_head_dim)
        self._full_attn_kv_split_max_ctas = min(
            self.workspace_buffer.numel() // 2 // scratch_bytes_per_cta,  # uint8
            self._multi_ctas_kv_counter_buffer.numel() // 4 // 8 * 8,
        )
        if self._full_attn_kv_splits > 1:
            print_info_once(
                f"TRTLLM MHA full-attention decode: {self._full_attn_kv_splits} KV "
                f"splits per (request, KV head) at batch >= "
                f"{self._full_attn_kv_split_min_bs}."
            )
        if self._full_attn_kv_split_table:
            print_info_once(
                "TRTLLM MHA full-attention decode: KV splits by base CTAs (batch x KV "
                "heads), exact (SGLANG_OPT_TRTLLM_MHA_FULL_ATTN_KV_SPLITS_TABLE): "
                + ", ".join(
                    f"{lo}-{hi}:{s}" for lo, hi, s in self._full_attn_kv_split_table
                )
                + "; other counts keep the fixed split."
            )
        if self._encoder_verify_kv_splits > 1:
            print_info_once(
                "TRTLLM MHA ENCODER_ONLY verify (draft) decode: "
                f"{self._encoder_verify_kv_splits} KV splits per (row, KV head)."
            )

    def _full_attn_kv_split_scope(
        self,
        *,
        window_left: int,
        batch_size: int,
        kv_cache,
        splits: Optional[int] = None,
        min_bs: Optional[int] = None,
    ):
        """The SM-count scope of one trtllm-gen decode call under
        SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS (or, with ``splits``/``min_bs``, another
        knob's split count); a no-op on sliding-window layers."""
        if splits is None and self._full_attn_kv_split_table and window_left < 0:
            # SGLANG_OPT_TRTLLM_MHA_FULL_ATTN_KV_SPLITS_TABLE: a listed base CTA count
            # takes its split exactly, at any batch; other counts keep the fixed split.
            k_cache = kv_cache[0] if isinstance(kv_cache, (tuple, list)) else kv_cache
            num_kv_heads = k_cache.shape[-3]  # HND paged cache
            table_splits = _full_attn_kv_split_from_table(
                self._full_attn_kv_split_table, batch_size * num_kv_heads
            )
            if table_splits is not None:
                sm_count = _full_attn_kv_split_sm_count(
                    splits=table_splits,
                    batch_size=batch_size,
                    num_kv_heads=num_kv_heads,
                    device_sm_count=self._device_sm_count,
                    max_split_ctas=self._full_attn_kv_split_max_ctas,
                    exact=True,
                )
                if sm_count is None:
                    return contextlib.nullcontext()
                return _trtllm_decode_sm_count(sm_count)
        if splits is None:
            splits = self._full_attn_kv_splits
        if splits < 2 or window_left >= 0:
            return contextlib.nullcontext()
        if min_bs is None:
            min_bs = self._full_attn_kv_split_min_bs
        if batch_size < min_bs:
            return contextlib.nullcontext()
        k_cache = kv_cache[0] if isinstance(kv_cache, (tuple, list)) else kv_cache
        sm_count = _full_attn_kv_split_sm_count(
            splits=splits,
            batch_size=batch_size,
            num_kv_heads=k_cache.shape[-3],  # HND paged cache
            device_sm_count=self._device_sm_count,
            max_split_ctas=self._full_attn_kv_split_max_ctas,
        )
        if sm_count is None:
            return contextlib.nullcontext()
        return _trtllm_decode_sm_count(sm_count)

    def _fmha_v2_paged_inputs(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        page_table: torch.Tensor,
    ):
        """Build (qkv, block_tables) for trtllm_fmha_v2_prefill.

        The kernel addresses K and V blocks from k_cache's base pointer via
        int32 block offsets. When K and V are contiguous and V sits at a
        block-aligned offset from K (the fused pool halves), pass them with
        pre-expanded [B, 2, M] offsets, avoiding an expensive copy of KV caches.
        """
        block_bytes = k_cache.stride(0) * k_cache.element_size()
        delta, rem = divmod(v_cache.data_ptr() - k_cache.data_ptr(), block_bytes)
        if (
            rem != 0
            or not 0 < delta < torch.iinfo(torch.int32).max // 2
            or not (k_cache.is_contiguous() and v_cache.is_contiguous())
        ):
            logger.warning_once(
                "fmha_v2 prefill: K/V caches are not contiguous block-aligned halves "
                "of one allocation, so every prefill copies the batch's KV pages (slow)."
            )
            paged_kv, block_tables = self._fmha_v2_paged_kv(
                k_cache, v_cache, page_table
            )
            return (q, paged_kv), block_tables

        tables = self.forward_metadata.fmha_v2_block_tables
        if tables is None:
            tables = self.forward_metadata.fmha_v2_block_tables = {}
        key = (page_table.data_ptr(), tuple(page_table.shape), delta)
        expanded = tables.get(key)
        if expanded is None:
            expanded = tables[key] = torch.stack(
                [page_table, page_table + delta], dim=1
            )
        return (q, (k_cache, v_cache)), expanded

    def _check_decode_kv_access(self) -> None:
        supported_kinds = {
            KVCacheAttentionAccessKind.PLAIN,
            KVCacheAttentionAccessKind.NATIVE_FP4,
        }
        if (
            self.decode_kv_access is not None
            and self.decode_kv_access.kind in supported_kinds
        ):
            return

        method_name = getattr(self.kv_cache_quant_method, "name", "unknown")
        available = self.kv_cache_quant_method.describe_attention_accesses("decode")
        raise ValueError(
            f"KV cache method {method_name!r} does not support decode with "
            f"trtllm_mha. Available decode accesses: {available}."
        )

    def _check_prefill_kv_access(self) -> None:
        supported_kinds = {
            KVCacheAttentionAccessKind.PLAIN,
            KVCacheAttentionAccessKind.NATIVE_FP4,
        }
        if (
            self.prefill_kv_access is not None
            and self.prefill_kv_access.kind in supported_kinds
        ):
            return

        method_name = getattr(self.kv_cache_quant_method, "name", "unknown")
        available = self.kv_cache_quant_method.describe_attention_accesses("prefill")
        raise ValueError(
            f"KV cache method {method_name!r} does not support prefill with "
            f"trtllm_mha. Available prefill accesses: {available}."
        )

    def _nvfp4_output_view(self, q: torch.Tensor) -> torch.Tensor:
        if self._nvfp4_fp8_output is None:
            raise RuntimeError("Native NVFP4 output buffer was not initialized.")
        if q.shape[0] > self._nvfp4_fp8_output.shape[0]:
            raise RuntimeError(
                "TRT-LLM NVFP4 attention received more query tokens than its "
                f"preallocated FP8 output buffer: {q.shape[0]} > "
                f"{self._nvfp4_fp8_output.shape[0]}. Increase "
                "--chunked-prefill-size, --max-running-requests, or the "
                "speculative/CUDA-graph output capacity."
            )
        return self._nvfp4_fp8_output[: q.shape[0]].view_as(q)

    def _forward_extend_uses_native_fp4(self, forward_batch: ForwardBatch) -> bool:
        """Whether this extend-family call must consume physical NVFP4.

        A hybrid backend can route TARGET_VERIFY to its decode child. That
        child's normal extend role belongs to FlashInfer, so its prefill flag
        is false even though this particular verify call must use the native
        GenMHA decode layout.
        """
        return self.uses_trtllm_gen_native_fp4 and (
            self.prefill_uses_native_fp4
            or (
                self.decode_uses_native_fp4
                and forward_batch.forward_mode.is_target_verify()
            )
        )

    def _swa_tg_ranges_for(self, kv_heads: int) -> tuple:
        """SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_TG_BS=vt -> this GPU's ((lo, hi), ...)
        inclusive batch ranges for an SWA layer with ``kv_heads`` KV heads per rank
        (() when there is none)."""
        cached = self._swa_tg_by_kv_heads.get(kv_heads)
        if cached is not None:
            return cached
        cc = tuple(torch.cuda.get_device_capability(self.device))
        ranges = _SWA_BF16_VT_TG_BS.get((cc, kv_heads), ())
        self._swa_tg_by_kv_heads[kv_heads] = ranges
        logger.info(
            "BF16 SWA verify at %d KV heads per rank: trtllm-gen at batch ranges %s, "
            "Prims-TS elsewhere (SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_TG_BS=%s, cc %s).",
            kv_heads,
            ranges or "none",
            self._swa_tg_spec,
            cc,
        )
        return ranges

    def _run_prims_ts_verify(
        self,
        q: torch.Tensor,
        kv_cache,
        page_table: torch.Tensor,
        layer: RadixAttention,
        bmm1_scale,
        bmm2_scale,
    ) -> Optional[torch.Tensor]:
        """A fixed-q-len target-verify call on Prims-TS: one causal seq_len_q=L
        call per request for the target's layers. None: run trtllm-gen instead."""
        metadata = self.forward_metadata
        if metadata.is_ragged_verify or layer.attn_type != AttentionType.DECODER:
            return None
        family = "swa" if layer.sliding_window_size >= 0 else "target"
        if (
            family == "swa"
            and self._swa_tg_spec
            and not self.is_draft_runner
            and self.swa_data_type == torch.bfloat16
        ):
            bs = metadata.cache_seqlens_int32.shape[0]
            if any(
                lo <= bs <= hi
                for lo, hi in self._swa_tg_ranges_for(layer.tp_k_head_num)
            ):
                return None  # trtllm-gen persistent kernel (SWA_TG_BS)
        return self._prims_ts.run(
            family,
            q,
            kv_cache,
            metadata.cache_seqlens_int32,
            page_table,
            q_len=metadata.max_seq_len_q,
            num_qo_heads=layer.tp_q_head_num,
            num_kv_heads=layer.tp_k_head_num,
            head_dim=layer.head_dim,
            window_left=layer.sliding_window_size,
            softmax_scale=bmm1_scale,
            output_scale=bmm2_scale,
        )

    def _finalize_nvfp4_output(
        self, output: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if output.dtype == self.q_data_type:
            return output
        model_output = forward_batch._attn_output
        if model_output is not None and model_output.numel() == output.numel():
            model_output = model_output.view_as(output)
            model_output.copy_(output)
            return model_output
        return output.to(self.q_data_type)

    @staticmethod
    def _kernel_page_size(model_runner: ModelRunner) -> int:
        """Kernel page size: a page over 128 tokens is read as 64-token pages."""
        page_size = model_runner.page_size
        if page_size <= 128:
            return page_size
        assert page_size % 64 == 0, f"{page_size=} is not a multiple of 64"
        if model_runner.runner_ids.is_translating:
            raise ValueError(
                f"trtllm_mha cannot read {page_size}-token pages from a unified "
                "KV pool. Drop --enable-unified-memory."
            )
        if getattr(model_runner.token_to_kv_pool, "use_hnd", False):
            raise ValueError(
                f"trtllm_mha reads {page_size}-token pages as 64-token pages, "
                "which needs the NHD KV layout. Unset SGLANG_USE_HND_KVCACHE."
            )
        return 64

    def _encoder_only_page_table(self, metadata: TRTLLMMHAMetadata) -> torch.Tensor:
        if self._encoder_only_reads_swa:
            return metadata.swa_page_table
        return metadata.page_table

    def _alloc_swa_page_table(
        self, max_bs: int, max_num_pages: int
    ) -> Optional[torch.Tensor]:
        """Allocate a SWA page_table buffer, or return None for non-SWA models."""
        if self._swa_kv_pool is None:
            return None
        return torch.zeros(max_bs, max_num_pages, dtype=torch.int32, device=self.device)

    def _fill_page_table_device(
        self,
        metadata: TRTLLMMHAMetadata,
        req_pool_indices: torch.Tensor,
        cache_seqlens: torch.Tensor,
    ):
        """Build the page table on-device from per-request KV lengths (no sync).

        Fills ``metadata.page_table`` (a [bs, max_num_pages] buffer) in place with
        block ids derived from ``cache_seqlens`` (a GPU tensor); for SWA models it
        also fills ``metadata.swa_page_table`` via the full->SWA lookup. The Triton
        kernel self-guards per request on the device-side length, so the grid and
        buffer width use the static ``max_num_pages`` upper bound while the actual
        writes stay bounded by ``cache_seqlens`` — no host-side max / D2H sync.
        """
        has_swa = self._swa_kv_pool is not None
        build_trtllm_mha_page_table(
            req_to_token=self.req_to_token,
            req_pool_indices=req_pool_indices,
            cache_seqlens=cache_seqlens,
            page_table=metadata.page_table,
            page_size=self.page_size,
            swa_page_table=metadata.swa_page_table if has_swa else None,
            full_to_swa=self._swa_full_to_swa_mapping if has_swa else None,
        )

    def set_draft_kv_ring(self, ring: DFlashDraftKVRing) -> None:
        if not ring.paged or self._swa_kv_pool is not None:
            raise ValueError("trtllm_mha reads only a paged ring on a plain MHA pool.")
        self._draft_kv_ring = ring
        self._ring_page_cols = (
            torch.arange(self.max_num_pages, device=self.device) % ring.pages_per_req
        ).to(torch.int32)

    def _ring_seq_lens(
        self,
        forward_mode: ForwardMode,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> torch.Tensor:
        # The draft only runs TARGET_VERIFY; other modes (warmup, autotune) just
        # stay inside the ring through its page table.
        ring = self._draft_kv_ring
        if ring is None or not forward_mode.is_target_verify():
            return seq_lens
        return ring.relative_seq_lens(req_pool_indices, seq_lens)

    def _fill_ring_page_table(
        self, req_pool_indices: torch.Tensor, page_table: torch.Tensor
    ) -> None:
        self._draft_kv_ring.fill_page_table(
            req_pool_indices, self._ring_page_cols, page_table
        )

    def _is_window_layer(self, layer: RadixAttention) -> bool:
        return self._swa_kv_pool.layer_router.plays(
            layer.layer_id, IdSpaceKind.SLIDING_WINDOW
        )

    def _encoder_only_reads_window_table(self, model: torch.nn.Module) -> bool:
        # ENCODER_ONLY verify rows read one page table for all their layers.
        if not (
            self.runner_ids.is_fused_draft
            and self.expand_encoder_only_verify
            and self._swa_kv_pool is not None
        ):
            return False
        on_window = {
            self._is_window_layer(module)
            for module in model.modules()
            if isinstance(module, RadixAttention)
            and module.attn_type == AttentionType.ENCODER_ONLY
        }
        if on_window == {True, False}:
            raise ValueError(
                "trtllm_mha reads one page table for ENCODER_ONLY verify, but this "
                "fused draft has ENCODER_ONLY layers on both the window and full bands."
            )
        return on_window == {True}

    def _get_layer_cache_loc(
        self,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        """Return cache locations in the correct index space for the given layer."""
        if self._swa_kv_pool is not None:
            if self._is_window_layer(layer):
                swa_loc = self.forward_metadata.swa_out_cache_loc
                assert (
                    swa_loc is not None
                    and swa_loc.shape[0] >= forward_batch.out_cache_loc.shape[0]
                ), (
                    "SWA write locs missing or too short: init_forward_metadata "
                    "must translate out_cache_loc once; a per-layer gather of "
                    "the live mapping would race the scheduler after the WAR "
                    "fence releases"
                )
                # Piecewise prefill narrows out_cache_loc per attention call;
                # the snapshot keeps the padded batch length.
                return swa_loc[: forward_batch.out_cache_loc.shape[0]]
        return forward_batch.out_cache_loc

    def _bind_swa_page_table(
        self, metadata: TRTLLMMHAMetadata, source: dict, key: str, bs: int
    ):
        """Bind a pre-allocated SWA page_table slice to metadata for CUDA graph."""
        buf = source.get(key)
        if buf is not None:
            metadata.swa_page_table = buf[:bs, :]

    def _get_layer_page_table(
        self, layer: RadixAttention, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        """Return the correct page_table for the given layer (SWA or full)."""
        swa_pt = self.forward_metadata.swa_page_table
        if swa_pt is not None:
            if self._is_window_layer(layer):
                return swa_pt
        return self.forward_metadata.page_table

    def _maybe_build_cp_zigzag_page_tables(
        self,
        metadata: TRTLLMMHAMetadata,
        forward_batch: ForwardBatch,
    ) -> None:
        """Duplicate request rows once for the combined prev-then-next CP launch."""
        if not is_cp_active(forward_batch):
            return

        # TODO: Avoid materializing duplicated page tables to reduce zigzag CP
        # page-table memory usage.
        metadata.zigzag_page_table = torch.cat(
            (metadata.page_table, metadata.page_table), dim=0
        )
        if metadata.swa_page_table is not None:
            metadata.zigzag_swa_page_table = torch.cat(
                (metadata.swa_page_table, metadata.swa_page_table), dim=0
            )

    @staticmethod
    def _get_scalar_scale(
        layer: RadixAttention,
        float_attr: str,
        scale_attr: str,
    ) -> float:
        scale = getattr(layer, float_attr, None)
        if scale is None:
            scale = getattr(layer, scale_attr, None)
        if scale is None:
            return 1.0
        if isinstance(scale, torch.Tensor):
            logger.warning_once(
                "Ignoring tensor %s for TRT-LLM MHA FP8 KV cache scale. "
                "Expected %s to be populated with a Python scalar.",
                scale_attr,
                float_attr,
            )
            return 1.0
        scale = float(scale)
        return scale if scale > 0.0 else 1.0

    def _get_bmm_scales(
        self, layer: RadixAttention, q_scale: float | torch.Tensor = 1.0
    ) -> tuple[float | torch.Tensor, float]:
        """Return FlashInfer TRT-LLM MHA BMM scales.

        The FP8 paths store Q/K/V as values divided by their per-tensor scales.
        FlashInfer applies bmm1_scale to QK and bmm2_scale to PV, so FP8 reads
        need Q and K descales in BMM1 and V descale in BMM2. Non-FP8 KV cache
        entries are already in model dtype (per layer: a BF16 window sub-pool next
        to an FP8 full pool reads without descales).
        """
        if self.layer_kv_dtype(layer) != torch.float8_e4m3fn:
            return layer.scaling, 1.0

        k_scale = self._get_scalar_scale(layer, "k_scale_float", "k_scale")
        v_scale = self._get_scalar_scale(layer, "v_scale_float", "v_scale")
        return q_scale * k_scale * layer.scaling, v_scale

    def init_cuda_graph_state(
        self,
        max_bs: int,
        max_num_tokens: int,
        kv_indices_buf: Optional[torch.Tensor] = None,
    ):
        """Initialize CUDA graph state for TRTLLM MHA."""
        max_num_pages = self.max_num_pages
        self.decode_cuda_graph_metadata = {
            "cache_seqlens": torch.zeros(max_bs, dtype=torch.int32, device=self.device),
            "cu_seqlens_q": torch.arange(
                max_bs + 1, dtype=torch.int32, device=self.device
            ),
            "cu_seqlens_k": torch.zeros(
                max_bs + 1, dtype=torch.int32, device=self.device
            ),
            "page_table": torch.zeros(
                max_bs,
                max_num_pages,
                dtype=torch.int32,
                device=self.device,
            ),
            "swa_page_table": self._alloc_swa_page_table(max_bs, max_num_pages),
        }

        # SWA write-target buffer; bound as a [:num_tokens] view in
        # _build_cuda_graph_metadata and refilled by the fused metadata kernel.
        self.cuda_graph_swa_out_cache_loc = (
            torch.zeros(max_num_tokens, dtype=torch.int64, device=self.device)
            if self.use_sliding_window_kv_pool
            else None
        )

        if (
            self.speculative_num_draft_tokens is not None
            and self.speculative_num_draft_tokens > 0
        ):
            self.decode_cuda_graph_metadata["page_table_draft_decode"] = torch.zeros(
                max_bs,
                max_num_pages,
                dtype=torch.int32,
                device=self.device,
            )
            self.decode_cuda_graph_metadata["swa_page_table_draft_decode"] = (
                self._alloc_swa_page_table(max_bs, max_num_pages)
            )

            self.target_verify_metadata = {
                "cache_seqlens": torch.zeros(
                    max_bs, dtype=torch.int32, device=self.device
                ),
                # Static uniform preset (Q_MODE_NONE: the fused kernel never
                # rewrites it). Ragged verify overwrites the [:bs+1] slice
                # eagerly on every capture/replay-prep, and the ragged-verify
                # mode is fixed for the whole server run, so the two never mix.
                "cu_seqlens_q": torch.arange(
                    0,
                    max_bs * self.speculative_num_draft_tokens + 1,
                    step=self.speculative_num_draft_tokens,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "cu_seqlens_k": torch.zeros(
                    max_bs + 1, dtype=torch.int32, device=self.device
                ),
                "page_table": torch.zeros(
                    max_bs,
                    max_num_pages,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "swa_page_table": self._alloc_swa_page_table(max_bs, max_num_pages),
            }
            if self.expand_encoder_only_verify:
                max_verify_rows = max_bs * self.speculative_num_draft_tokens
                self.target_verify_metadata["encoder_cache_seqlens"] = torch.zeros(
                    max_verify_rows, dtype=torch.int32, device=self.device
                )
                self.target_verify_metadata["encoder_page_table"] = torch.zeros(
                    max_verify_rows,
                    max_num_pages,
                    dtype=torch.int32,
                    device=self.device,
                )

            self.draft_extend_metadata = {
                "cache_seqlens": torch.zeros(
                    max_bs, dtype=torch.int32, device=self.device
                ),
                "cu_seqlens_q": torch.zeros(
                    max_bs + 1,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "cu_seqlens_k": torch.zeros(
                    max_bs + 1, dtype=torch.int32, device=self.device
                ),
                "page_table": torch.zeros(
                    max_bs,
                    max_num_pages,
                    dtype=torch.int32,
                    device=self.device,
                ),
                "swa_page_table": self._alloc_swa_page_table(max_bs, max_num_pages),
            }
            if self._bqv is not None:
                # The graph width (max_num_tokens // max_bs) is this runner's verify q_len.
                for q_len in {
                    max_num_tokens // max_bs,
                    self.speculative_num_draft_tokens,
                }:
                    self._bqv_precompile(q_len or 0)
        if self._prims_ts is not None:
            # One zeroed scratch for every per-batch plan (they run on one
            # stream); an eager batch above max_bs plans its own. The graph
            # width (max_num_tokens // max_bs) is this runner's verify q_len:
            # the DSpark block size + 1 for the target.
            self._prims_ts.reserve_workspace(max_bs, max_num_tokens // max_bs)
        self._verify_mask = self._unread_verify_mask(max_bs)

    def _unread_verify_mask(self, max_bs: int) -> Optional[VerifyMask]:
        # Target verify runs the decode kernel, causal within each request's rows; a
        # topk-1 chain needs no mask (SGLANG_OPT_TRTLLM_MHA_CHAIN_VERIFY), while a tree would.
        if not envs.SGLANG_OPT_TRTLLM_MHA_CHAIN_VERIFY.get() or self.topk > 1:
            return None
        return maybe_create_verify_mask(
            is_draft_runner=self.is_draft_runner,
            skip_prefill=self.skip_prefill,
            max_bs=max_bs,
            max_kv_len=self.max_kv_len,
            num_draft_tokens=self.speculative_num_draft_tokens,
            device=self.device,
            is_read=False,
        )

    @property
    def verify_mask(self) -> Optional[VerifyMask]:
        return self._verify_mask

    def _build_cuda_graph_metadata(
        self,
        bs: int,
        num_tokens: int,
        forward_mode: ForwardMode,
        spec_info,
        device: torch.device,
        ragged_verify_layout: Optional[RaggedVerifyLayout],
    ) -> TRTLLMMHAMetadata:
        """Create TRTLLMMHAMetadata with pre-allocated buffer slice refs, stored in the dict."""
        metadata = TRTLLMMHAMetadata()

        if forward_mode.is_decode_or_idle():
            if spec_info is not None:
                # Draft Decode (topk = 1)
                metadata.cache_seqlens_int32 = self.decode_cuda_graph_metadata[
                    "cache_seqlens"
                ][:bs]
                metadata.cu_seqlens_q = self.decode_cuda_graph_metadata["cu_seqlens_q"][
                    : bs + 1
                ]
                metadata.cu_seqlens_k = self.decode_cuda_graph_metadata["cu_seqlens_k"][
                    : bs + 1
                ]
                metadata.page_table = self.decode_cuda_graph_metadata[
                    "page_table_draft_decode"
                ][:bs, :]
                self._bind_swa_page_table(
                    metadata,
                    self.decode_cuda_graph_metadata,
                    "swa_page_table_draft_decode",
                    bs,
                )
                self.decode_cuda_graph_metadata[bs] = metadata
            else:
                # Normal Decode
                metadata.cache_seqlens_int32 = self.decode_cuda_graph_metadata[
                    "cache_seqlens"
                ][:bs]
                # All variants read/write the backend-owned storage, including
                # the in-graph refresh recorded before attention.
                metadata.cu_seqlens_q = self.decode_cuda_graph_metadata["cu_seqlens_q"][
                    : bs + 1
                ]
                metadata.cu_seqlens_k = self.decode_cuda_graph_metadata["cu_seqlens_k"][
                    : bs + 1
                ]
                metadata.page_table = self.decode_cuda_graph_metadata["page_table"][
                    :bs, :
                ]
                self._bind_swa_page_table(
                    metadata,
                    self.decode_cuda_graph_metadata,
                    "swa_page_table",
                    bs,
                )
                self.decode_cuda_graph_metadata[bs] = metadata
        elif forward_mode.is_target_verify():
            # Target Verify (topk = 1)
            metadata.cache_seqlens_int32 = self.target_verify_metadata["cache_seqlens"][
                :bs
            ]
            metadata.cu_seqlens_q = self.target_verify_metadata["cu_seqlens_q"][
                : bs + 1
            ]
            metadata.cu_seqlens_k = self.target_verify_metadata["cu_seqlens_k"][
                : bs + 1
            ]
            metadata.is_ragged_verify = ragged_verify_layout is not None
            metadata.max_seq_len_q = (
                self.speculative_num_draft_tokens
                if metadata.is_ragged_verify
                else num_tokens // bs
            )
            metadata.page_table = self.target_verify_metadata["page_table"][:bs, :]
            self._bind_swa_page_table(
                metadata,
                self.target_verify_metadata,
                "swa_page_table",
                bs,
            )
            if self._needs_encoder_only_expand(forward_mode, metadata):
                verify_rows = bs * metadata.max_seq_len_q
                # Static per-capture row map (expanded row i -> request i // L);
                # the recorded refresh in _apply_cuda_graph_metadata uses it.
                row_map_key = ("encoder_row_map", metadata.max_seq_len_q)
                row_map = self.target_verify_metadata.get(row_map_key)
                if row_map is None:
                    # Keep capture-time gather indices alive across variants.
                    row_map = (
                        torch.arange(
                            self.target_verify_metadata[
                                "encoder_cache_seqlens"
                            ].numel(),
                            device=device,
                        )
                        // metadata.max_seq_len_q
                    )
                    self.target_verify_metadata[row_map_key] = row_map
                metadata.encoder_row_map = row_map[:verify_rows]
                metadata.encoder_cache_seqlens = self.target_verify_metadata[
                    "encoder_cache_seqlens"
                ][:verify_rows]
                metadata.encoder_page_table = self.target_verify_metadata[
                    "encoder_page_table"
                ][:verify_rows, :]
            self.target_verify_metadata[bs] = metadata
        elif forward_mode.is_draft_extend_v2():
            num_tokens_per_req = spec_info.num_tokens_per_req
            metadata.cache_seqlens_int32 = self.draft_extend_metadata["cache_seqlens"][
                :bs
            ]
            metadata.cu_seqlens_q = self.draft_extend_metadata["cu_seqlens_q"][: bs + 1]
            metadata.cu_seqlens_k = self.draft_extend_metadata["cu_seqlens_k"][: bs + 1]
            metadata.max_seq_len_q = num_tokens_per_req
            metadata.page_table = self.draft_extend_metadata["page_table"][:bs, :]
            self._bind_swa_page_table(
                metadata,
                self.draft_extend_metadata,
                "swa_page_table",
                bs,
            )
            self.draft_extend_metadata[bs] = metadata

        # Bind the SWA write-target buffer slice (refilled by in-graph metadata).
        if self.use_sliding_window_kv_pool:
            metadata.swa_out_cache_loc = self.cuda_graph_swa_out_cache_loc[:num_tokens]

        return metadata

    def _needs_encoder_only_expand(
        self, forward_mode: ForwardMode, metadata: TRTLLMMHAMetadata
    ) -> bool:
        # The single gate for building the expanded ENCODER_ONLY verify
        # metadata; forward() consumes it per-layer where attn_type is ENCODER_ONLY.
        return (
            self.expand_encoder_only_verify
            and forward_mode.is_target_verify()
            and not metadata.is_ragged_verify
        )

    def _apply_cuda_graph_metadata(
        self,
        bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
        out_cache_loc: Optional[torch.Tensor] = None,
        ragged_verify_layout: Optional[RaggedVerifyLayout] = None,
    ):
        """Shared capture+replay body for the cuda-graph init path.

        One fused triton kernel (update_trtllm_mha_graph_metadata) rebuilds
        cache_seqlens, cu_seqlens_k/q, the page table(s), and swa_out_cache_loc.
        The previous aten-op implementation issued ~25 host dispatches per graph
        replay, whose per-rank jitter was paid as spin time inside the first
        all-reduce of every replayed graph.

        The page table is rewritten to the static ``max_num_pages`` width (the
        same upper bound ``_fill_page_table_device`` uses); the kernel
        bounds the actual KV reads by the on-device ``cache_seqlens``, so no
        runtime host max / seq_lens_cpu D2H sync is needed.

        Public entry: :py:meth:`init_forward_metadata_in_graph`.
        """
        seq_lens = seq_lens[:bs]
        req_pool_indices = req_pool_indices[:bs]
        seq_lens = self._ring_seq_lens(forward_mode, req_pool_indices, seq_lens)

        metadata = None
        seqlen_offset = 0
        cu_seqlens_q = None
        qlens = None
        q_stride = 0
        q_mode = Q_MODE_NONE
        if forward_mode.is_decode_or_idle():
            if spec_info is not None:
                # Draft Decode
                # Here we only support topk = 1 for now.
                metadata = self.decode_cuda_graph_metadata[bs]
                seqlen_offset = self.speculative_step_id + 1
            else:
                # Normal Decode
                metadata = self.decode_cuda_graph_metadata[bs]
        elif forward_mode.is_target_verify():
            # Here we only support topk = 1 for now.
            metadata = self.target_verify_metadata[bs]
            if ragged_verify_layout is not None:
                # Ragged verify: the per-request k-extension is not a
                # uniform scalar seqlen_offset, so the fused kernel cannot
                # rebuild this metadata. It is written eagerly on every
                # capture/replay-prep in init_forward_metadata_out_graph;
                # record nothing here.
                return
            seqlen_offset = metadata.max_seq_len_q
        elif forward_mode.is_draft_extend_v2():
            metadata = self.draft_extend_metadata[bs]
            # Static per-request query width, fixed by the captured graph shape.
            # Do not inspect replay-time tensors here; this body is recorded into
            # the CUDA graph.
            num_tokens_per_req = metadata.max_seq_len_q
            cu_seqlens_q = metadata.cu_seqlens_q
            q_stride = num_tokens_per_req
            q_mode = Q_MODE_STRIDED
        else:
            raise ValueError(
                "TRTLLM-MHA CUDA graph metadata build got an unsupported forward "
                f"mode: {forward_mode}"
            )

        assert metadata is not None
        # Static upper-bound page-table width (see docstring); the kernel
        # bounds real KV reads by cache_seqlens, so this is a fixed loop
        # bound only — never a host max / seq_lens_cpu D2H sync.
        max_seq_pages = self.max_num_pages
        unified = self.runner_ids.is_translating
        ring = self._draft_kv_ring is not None
        update_trtllm_mha_graph_metadata(
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            req_to_token=self.req_to_token,
            cache_seqlens=metadata.cache_seqlens_int32,
            cu_seqlens_k=metadata.cu_seqlens_k,
            page_table=None if unified or ring else metadata.page_table,
            bs=bs,
            seqlen_offset=seqlen_offset,
            max_seq_pages=max_seq_pages,
            page_size=self.page_size,
            swa_mapping=self._swa_full_to_swa_mapping,
            swa_page_table=None if unified else metadata.swa_page_table,
            out_cache_loc=out_cache_loc,
            swa_out_cache_loc=None if unified else metadata.swa_out_cache_loc,
            cu_seqlens_q=cu_seqlens_q,
            qlens=qlens,
            q_stride=q_stride,
            q_mode=q_mode,
            skip_page_table=unified or ring,
            **(
                {"page_parallel": True}
                if envs.SGLANG_OPT_TRTLLM_MHA_META_PAGE_PARALLEL.get()
                else {}
            ),
        )
        if ring:
            self._fill_ring_page_table(req_pool_indices, metadata.page_table)

        if self._needs_encoder_only_expand(forward_mode, metadata):
            # Recorded into the graph: refresh the expanded rows from the
            # freshly rebuilt base metadata.
            metadata.encoder_cache_seqlens.copy_(
                metadata.cache_seqlens_int32[metadata.encoder_row_map]
            )
            metadata.encoder_page_table.copy_(
                self._encoder_only_page_table(metadata)[metadata.encoder_row_map]
            )

        self.forward_metadata = metadata

    def update_verify_buffers_to_fill_after_draft(
        self, spec_info: SpecInput, cuda_graph_bs: Optional[int]
    ):
        pass

    def get_cuda_graph_seq_len_fill_value(self) -> int:
        """Get the fill value for sequence lengths in CUDA graph."""
        return 1

    def _should_use_fused_fp8_path(
        self,
        save_kv_cache: bool,
        k: torch.Tensor,
        forward_batch: ForwardBatch,
        layer: RadixAttention,
    ) -> bool:
        """Check if we should use the fused FP8 KV cache write path (``layer``'s
        sub-pool is FP8)."""
        return (
            not is_cp_active(forward_batch)
            and save_kv_cache
            and k is not None
            and self.layer_kv_dtype(layer) == torch.float8_e4m3fn
        )

    def _fused_fp8_qkv_kv_cache(
        self,
        q: torch.Tensor | None,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor | None:
        from sglang.kernels.ops.kvcache.fused_fp8_qkv_kv_cache import (
            fused_fp8_qkv_kv_cache,
        )

        cache_loc = self._get_layer_cache_loc(layer, forward_batch)
        k_cache, v_cache = self.kv_layers.read(layer.layer_id).kv()
        # Layers without checkpoint KV scales fall back to the backend-owned
        # float32 ones tensor; letting the op synthesize one costs a fill
        # kernel per layer per forward, baked into the captured graph.
        return fused_fp8_qkv_kv_cache(
            q=q,
            k=k,
            v=v,
            k_cache=k_cache,
            v_cache=v_cache,
            cache_loc=cache_loc,
            k_scale=(
                layer.k_scale if layer.k_scale is not None else self._default_kv_scale
            ),
            v_scale=(
                layer.v_scale if layer.v_scale is not None else self._default_kv_scale
            ),
        )

    def fused_kv_write_target(
        self,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        *,
        extend: bool = False,
    ) -> Optional[FusedKVWriteTarget]:
        """Where decode / target verify stores ``layer``'s K/V, for a producer that
        fuses that store into its own kernel (Ergo's q/k norm,
        SGLANG_ERGO_FUSE_QK_NORM_ROPE_KV) and then calls the layer with
        ``save_kv_cache=False``. The cache dtype is the layer's sub-pool's (FP8, or
        a BF16 window sub-pool next to an FP8 full one). None when the store would
        not be a plain per-token write of that cache. With ``extend``, a plain
        EXTEND pass on the trtllm-gen context kernel instead
        (SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV)."""
        mode = forward_batch.forward_mode
        if extend:
            if (
                mode != ForwardMode.EXTEND
                or self.use_fmha_v2
                or self._forward_extend_uses_native_fp4(forward_batch)
            ):
                return None
        elif not (mode.is_decode() or mode.is_target_verify()):
            return None
        if is_cp_active(forward_batch) or self.is_nvfp4_kvcache:
            return None
        kv_dtype = pool_layer_kv_dtype(self.token_to_kv_pool, layer.layer_id)
        bf16_ok = (
            kv_dtype == torch.bfloat16
            and self.q_data_type == torch.bfloat16
            and not self.is_xqa_impl
            and not self.is_draft_runner
        )
        if kv_dtype != torch.float8_e4m3fn and not bf16_ok:
            return None
        kv_dim = layer.tp_k_head_num * layer.head_dim
        if layer.tp_v_head_num * layer.v_head_dim != kv_dim:
            return None
        k_cache, v_cache = self.kv_layers.read(layer.layer_id).kv()
        k_scale = layer.k_scale if layer.k_scale is not None else self._default_kv_scale
        v_scale = layer.v_scale if layer.v_scale is not None else self._default_kv_scale
        return FusedKVWriteTarget(
            k_cache=k_cache.view(-1, kv_dim),
            v_cache=v_cache.view(-1, kv_dim),
            cache_loc=self._get_layer_cache_loc(layer, forward_batch),
            k_scale=k_scale.to(torch.float32).reshape(1),
            v_scale=v_scale.to(torch.float32).reshape(1),
        )

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        if self.decode_split_hoist:
            self._decode_group_plans.reset()
        bs = forward_batch.batch_size
        forward_mode = forward_batch.forward_mode
        spec_info = forward_batch.spec_info

        if (
            forward_mode.is_target_verify()
            and forward_batch.ragged_verify_layout is not None
        ):
            self._assert_ragged_verify_supported()

        if in_capture:
            num_tokens = forward_batch.positions.numel()
            if (
                self._prims_ts is not None
                and forward_mode.is_target_verify()
                and forward_batch.ragged_verify_layout is None
            ):
                # Plan (and on first use JIT-compile) this graph's Prims-TS
                # calls before it is captured; a failure falls back here.
                self._prims_ts.prepare(bs, num_tokens // bs)
            self._build_cuda_graph_metadata(
                bs,
                num_tokens,
                forward_mode,
                spec_info,
                forward_batch.seq_lens.device,
                ragged_verify_layout=forward_batch.ragged_verify_layout,
            )

        if forward_mode.is_decode_or_idle():
            self.forward_metadata = self.decode_cuda_graph_metadata[bs]
        elif forward_mode.is_target_verify():
            self.forward_metadata = self.target_verify_metadata[bs]
            ragged_layout = forward_batch.ragged_verify_layout
            if ragged_layout is not None:
                self._write_ragged_verify_graph_metadata(
                    self.forward_metadata,
                    forward_batch,
                    ragged_layout,
                    bs,
                    in_capture=in_capture,
                )
        elif forward_mode.is_draft_extend_v2():
            self.forward_metadata = self.draft_extend_metadata[bs]
        else:
            raise ValueError(
                f"Invalid forward mode: {forward_mode=} for CUDA Graph replay."
            )

        if self.runner_ids.is_translating:
            # Unified pool: refill this mode's own page table (this runs
            # out-of-graph on BOTH capture and every replay-prep; the recorded
            # fused kernel skips its page-table writes so the graph reads the
            # refreshed content through pointers baked at capture).
            metadata = self.forward_metadata
            # The kernels bound their page-table reads by `cache_seqlens_int32`
            # (the fused metadata call above wrote it); the plan's table
            # reaches that far, a target verify's draft tail included.
            self.runner_ids.copy_page_table(
                forward_batch.iteration_ids, out=metadata.page_table[:bs]
            )
            if metadata.swa_page_table is not None:
                self.runner_ids.copy_page_table(
                    forward_batch.iteration_ids,
                    out=metadata.swa_page_table[:bs],
                    kind=IdSpaceKind.SLIDING_WINDOW,
                )
            # A capture batch carries no prepared write loc; zeros are the
            # page-0 sink.
            if (
                self.use_sliding_window_kv_pool
                and forward_batch.out_cache_loc is not None
            ):
                n = forward_batch.out_cache_loc.shape[0]
                self.cuda_graph_swa_out_cache_loc[n:].zero_()
                if in_capture:
                    self.cuda_graph_swa_out_cache_loc[:n].zero_()
                else:
                    self.cuda_graph_swa_out_cache_loc[:n].copy_(
                        self.runner_ids.write_ids(
                            forward_batch, IdSpaceKind.SLIDING_WINDOW
                        )
                    )

    def _assert_ragged_verify_supported(self) -> None:
        if self.is_xqa_impl:
            raise NotImplementedError(
                "Compact ragged verify (variable-length cum_seq_lens_q) "
                "requires the trtllm-gen decode kernel; the xqa impl (sm90 / sm120) "
                "rejects it. Disable SGLANG_RAGGED_VERIFY_MODE for this configuration."
            )

    def _write_ragged_verify_graph_metadata(
        self,
        metadata: TRTLLMMHAMetadata,
        forward_batch: ForwardBatch,
        ragged_layout: RaggedVerifyLayout,
        bs: int,
        in_capture: bool = False,
    ) -> None:
        """Eagerly rebuild the target-verify graph metadata for ragged verify.

        The per-request verify lengths make the k-extension non-uniform, which
        the fused in-graph kernel cannot express (scalar ``seqlen_offset``
        only), so this runs out-of-graph on every capture/replay-prep and
        ``_apply_cuda_graph_metadata`` records nothing for ragged batches.
        """
        seq_lens = forward_batch.seq_lens[:bs]
        req_pool_indices = forward_batch.req_pool_indices[:bs]
        seq_lens = self._ring_seq_lens(
            forward_batch.forward_mode, req_pool_indices, seq_lens
        )
        padded_layout = ragged_layout.padded_to_bucket(padded_bs=bs)
        geometry = build_ragged_target_verify_geometry(
            seq_lens=seq_lens, layout=padded_layout
        )
        metadata.cache_seqlens_int32.copy_(geometry.cache_seqlens_int32)
        metadata.cu_seqlens_q.copy_(geometry.cu_seqlens_q)
        metadata.cu_seqlens_k[1:].copy_(
            torch.cumsum(metadata.cache_seqlens_int32, dim=0, dtype=torch.int32)
        )
        if self._draft_kv_ring is not None:
            self._fill_ring_page_table(req_pool_indices, metadata.page_table)
        else:
            self._fill_page_table_device(
                metadata, req_pool_indices, metadata.cache_seqlens_int32
            )
        # The fused in-graph kernel also skips ragged batches, so refill the
        # SWA write-target buffer here, from the plan.
        if self.use_sliding_window_kv_pool and forward_batch.out_cache_loc is not None:
            n = forward_batch.out_cache_loc.shape[0]
            self.cuda_graph_swa_out_cache_loc[n:].zero_()
            if in_capture:
                self.cuda_graph_swa_out_cache_loc[:n].zero_()
            else:
                self.cuda_graph_swa_out_cache_loc[:n].copy_(
                    self.runner_ids.write_ids(forward_batch, IdSpaceKind.SLIDING_WINDOW)
                )

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        if self.decode_split_hoist:
            self._decode_group_plans.reset()
        self._apply_cuda_graph_metadata(
            bs=forward_batch.batch_size,
            req_pool_indices=forward_batch.req_pool_indices,
            seq_lens=forward_batch.seq_lens,
            forward_mode=forward_batch.forward_mode,
            spec_info=forward_batch.spec_info,
            out_cache_loc=forward_batch.out_cache_loc,
            ragged_verify_layout=forward_batch.ragged_verify_layout,
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        """Initialize the metadata for a forward pass."""

        if self.decode_split_hoist:
            self._decode_group_plans.reset()

        metadata = TRTLLMMHAMetadata()
        seqlens_in_batch = self._ring_seq_lens(
            forward_batch.forward_mode,
            forward_batch.req_pool_indices,
            forward_batch.seq_lens,
        )
        batch_size = forward_batch.batch_size
        device = seqlens_in_batch.device

        if forward_batch.forward_mode.is_decode_or_idle():
            if forward_batch.spec_info is not None:
                # Draft Decode
                # Here we only support topk = 1 for now.
                metadata.cache_seqlens_int32 = (
                    seqlens_in_batch + (self.speculative_step_id + 1)
                ).to(torch.int32)
                metadata.cu_seqlens_q = torch.arange(
                    0, batch_size + 1, dtype=torch.int32, device=device
                )
                metadata.cu_seqlens_k = torch.nn.functional.pad(
                    torch.cumsum(
                        metadata.cache_seqlens_int32, dim=0, dtype=torch.int32
                    ),
                    (1, 0),
                )
            else:
                # Normal Decode
                metadata.cache_seqlens_int32 = seqlens_in_batch.to(torch.int32)
                metadata.cu_seqlens_q = torch.arange(
                    0, batch_size + 1, dtype=torch.int32, device=device
                )
                metadata.cu_seqlens_k = torch.nn.functional.pad(
                    torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0)
                )
        elif forward_batch.forward_mode.is_target_verify():
            ragged_layout = forward_batch.ragged_verify_layout
            if ragged_layout is not None:
                self._assert_ragged_verify_supported()
                geometry = build_ragged_target_verify_geometry(
                    seq_lens=seqlens_in_batch, layout=ragged_layout
                )
                metadata.cache_seqlens_int32 = geometry.cache_seqlens_int32
                # Device-only layouts carry no host lens; the verify window
                # is a valid varlen upper bound.
                metadata.max_seq_len_q = (
                    geometry.max_seq_len_q
                    if geometry.max_seq_len_q is not None
                    else self.speculative_num_draft_tokens
                )
                metadata.cu_seqlens_q = geometry.cu_seqlens_q
                metadata.cu_seqlens_k = geometry.cu_seqlens_k
                metadata.is_ragged_verify = True
            else:
                tokens_per_req = forward_batch.input_ids.shape[0] // batch_size
                if self._prims_ts_padded_rows:
                    # The eager MLP-sync prep pads input_ids to a multiple of
                    # attn_tp_size; rows // batch is the verify width only while the
                    # pad is shorter than the batch. spec_info carries the width.
                    spec_w = getattr(forward_batch.spec_info, "num_tokens_per_req", -1)
                    if (
                        isinstance(spec_w, int)
                        and 0 < spec_w
                        and batch_size * spec_w <= forward_batch.input_ids.shape[0]
                    ):
                        tokens_per_req = spec_w
                if self._prims_ts is not None:
                    self._prims_ts.prepare(batch_size, tokens_per_req)
                metadata.cache_seqlens_int32 = (seqlens_in_batch + tokens_per_req).to(
                    torch.int32
                )
                metadata.max_seq_len_q = tokens_per_req
                metadata.cu_seqlens_q = torch.arange(
                    0,
                    batch_size * tokens_per_req + 1,
                    tokens_per_req,
                    dtype=torch.int32,
                    device=device,
                )
                metadata.cu_seqlens_k = torch.nn.functional.pad(
                    torch.cumsum(
                        metadata.cache_seqlens_int32, dim=0, dtype=torch.int32
                    ),
                    (1, 0),
                )

        else:
            metadata.cache_seqlens_int32 = seqlens_in_batch.to(torch.int32)
            metadata.cu_seqlens_k = torch.nn.functional.pad(
                torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0)
            )
            # Query-side max length, sourced from the host-resident extend lengths
            # (sync-free); for plain prefill these equal the full seq lens.
            metadata.max_seq_len_q = int(max(forward_batch.extend_seq_lens_cpu))
            if (
                forward_batch.forward_mode.is_extend()
                and forward_batch.spec_info is None
            ):
                lengths = forward_batch.extend_seq_lens_cpu
                prefix = len(lengths)
                while prefix and lengths[prefix - 1] == 1:
                    prefix -= 1
                if prefix < len(lengths):
                    metadata.mixed_prefill_reqs = prefix
                    metadata.mixed_prefill_tokens = sum(lengths[:prefix])
            if (
                forward_batch.extend_prefix_lens_cpu is not None
                and any(forward_batch.extend_prefix_lens_cpu)
            ) or forward_batch.forward_mode.is_draft_extend_v2():
                extend_seq_lens = forward_batch.extend_seq_lens
                metadata.cu_seqlens_q = torch.nn.functional.pad(
                    torch.cumsum(extend_seq_lens, dim=0, dtype=torch.int32), (1, 0)
                )
            else:
                metadata.cu_seqlens_q = metadata.cu_seqlens_k
            if self.use_fmha_v2 and not forward_batch.forward_mode.is_draft_extend_v2():
                self._init_fmha_v2_batch_pages(metadata, forward_batch)

        kv_view = self.runner_ids.read_table(
            forward_batch.iteration_ids, rows=forward_batch.batch_size
        )
        if kv_view.is_translated:
            # No fill kernel: the kernels bound their reads by cache_seqlens.
            # XQA and fmha_v2 take a page table's row length from its width and
            # ignore its strides. A captured reader that built the plan's table
            # first left it as a view into its own wider buffer, so pack it.
            metadata.page_table = kv_view.ids.contiguous()
            metadata.swa_page_table = (
                self.runner_ids.read_table(
                    forward_batch.iteration_ids,
                    kind=IdSpaceKind.SLIDING_WINDOW,
                    rows=forward_batch.batch_size,
                ).ids.contiguous()
                if self.runner_ids.space(IdSpaceKind.SLIDING_WINDOW) is not None
                else None
            )
        else:
            has_swa = self._swa_kv_pool is not None
            metadata.page_table = torch.empty(
                (batch_size, self.max_num_pages), dtype=torch.int32, device=device
            )
            metadata.swa_page_table = (
                torch.empty(
                    (batch_size, self.max_num_pages), dtype=torch.int32, device=device
                )
                if has_swa
                else None
            )
            if self._draft_kv_ring is not None:
                self._fill_ring_page_table(
                    forward_batch.req_pool_indices, metadata.page_table
                )
            else:
                self._fill_page_table_device(
                    metadata,
                    forward_batch.req_pool_indices,
                    metadata.cache_seqlens_int32,
                )
        self._maybe_build_cp_zigzag_page_tables(metadata, forward_batch)

        if self._needs_encoder_only_expand(forward_batch.forward_mode, metadata):
            row_map = (
                torch.arange(batch_size * metadata.max_seq_len_q, device=device)
                // metadata.max_seq_len_q
            )
            metadata.encoder_row_map = row_map
            metadata.encoder_cache_seqlens = metadata.cache_seqlens_int32[row_map]
            metadata.encoder_page_table = self._encoder_only_page_table(metadata)[
                row_map
            ]

        # int64 scatter index (unlike the int32 read page table above).
        if self.use_sliding_window_kv_pool and forward_batch.out_cache_loc is not None:
            metadata.swa_out_cache_loc = self.runner_ids.write_ids(
                forward_batch, IdSpaceKind.SLIDING_WINDOW
            )

        self.forward_metadata = metadata

    def _init_fmha_v2_batch_pages(
        self, metadata: TRTLLMMHAMetadata, forward_batch: ForwardBatch
    ) -> None:
        """Index the pages this batch reads, for the fmha_v2 prefill copy.

        Sized by the host seq_lens, which are live only alongside seq_lens_sum
        (a GPU-only batch keeps a stale seq_lens_cpu); without them the prefill
        copies the whole pool.
        """
        seq_lens_cpu = forward_batch.seq_lens_cpu
        if (
            forward_batch.seq_lens_sum is None
            or seq_lens_cpu is None
            or seq_lens_cpu.numel() == 0
        ):
            return
        host_pages = (seq_lens_cpu + self.page_size - 1) // self.page_size
        total_pages = int(host_pages.sum())
        if total_pages == 0:
            return
        num_pages = (
            (metadata.cache_seqlens_int32 + self.page_size - 1) // self.page_size
        ).to(torch.int64)
        device = num_pages.device
        # Row r's pages land in copy rows [first[r], first[r] + num_pages[r]).
        first = torch.cumsum(num_pages, 0) - num_pages
        rows = torch.repeat_interleave(num_pages, output_size=total_pages)
        metadata.fmha_v2_copy_rows = rows
        metadata.fmha_v2_copy_cols = (
            torch.arange(total_pages, device=device) - first[rows]
        )
        # Past a row's last page, entries only need to stay in range.
        metadata.fmha_v2_block_table = (
            (first[:, None] + torch.arange(int(host_pages.max()), device=device))
            .clamp_(max=total_pages - 1)
            .to(torch.int32)
        )

    def _fmha_v2_paged_kv(
        self, k_cache: torch.Tensor, v_cache: torch.Tensor, page_table: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """K and V as the [pages, 2, page_size, heads, head_dim] tensor fmha_v2
        takes, and the block table that addresses it.

        fmha_v2 derives strides from shapes, so this is a copy: of the batch's
        pages only, unless they are no fewer than the pool's.
        """
        metadata = self.forward_metadata
        rows = metadata.fmha_v2_copy_rows
        if rows is None or rows.numel() >= k_cache.shape[0]:
            return torch.stack([k_cache, v_cache], dim=1), page_table
        pages = page_table[rows, metadata.fmha_v2_copy_cols]
        paged_kv = k_cache.new_empty((rows.numel(), 2, *k_cache.shape[1:]))
        torch.index_select(k_cache, 0, pages, out=paged_kv[:, 0])
        torch.index_select(v_cache, 0, pages, out=paged_kv[:, 1])
        return paged_kv, metadata.fmha_v2_block_table

    def _reshape_paged_kv_cache(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        layer: RadixAttention,
        head_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k_cache = paged_kv_view(
            k_cache, self.page_size, layer.tp_k_head_num, head_dim
        ).permute(0, 2, 1, 3)
        v_cache = paged_kv_view(
            v_cache, self.page_size, layer.tp_v_head_num, head_dim
        ).permute(0, 2, 1, 3)
        if layer.tp_k_head_num == 1:
            k_cache = canonicalize_stride(k_cache)
        if layer.tp_v_head_num == 1:
            v_cache = canonicalize_stride(v_cache)
        return k_cache, v_cache

    def _get_nvfp4_bmm_scales(self, layer: RadixAttention) -> tuple[float, float]:
        assert self.is_nvfp4_kvcache
        return self.kv_cache_quant_method.get_bmm_scales(layer.layer_id)

    def _run_fixed_q_len_decode(
        self,
        query: torch.Tensor,
        kv_cache,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        bmm1_scale,
        bmm2_scale,
        window_left: int,
        sinks: Optional[torch.Tensor],
        q_len_per_req: int = 1,
        kv_cache_sf=None,
        out: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run decode, optionally sorting and splitting requests by KV length."""

        resolved_out_dtype = (
            out_dtype
            if out_dtype is not None
            else (out.dtype if out is not None else self.q_data_type)
        )

        def run_group(group_query, group_block_tables, group_seq_lens, group_out=None):
            kwargs = self._bf16q_fp8kv_kwargs(group_query, kv_cache)
            if q_len_per_req != 1:
                kwargs["q_len_per_req"] = q_len_per_req
            if mask is not None:
                kwargs["mask"] = mask[: group_seq_lens.shape[0]]
            with self._full_attn_kv_split_scope(
                window_left=window_left,
                batch_size=group_query.shape[0] // q_len_per_req,  # as FlashInfer
                kv_cache=kv_cache,
            ):
                return flashinfer.decode.trtllm_batch_decode_with_kv_cache(
                    query=group_query,
                    kv_cache=kv_cache,
                    workspace_buffer=self.workspace_buffer,
                    block_tables=group_block_tables,
                    seq_lens=group_seq_lens,
                    max_seq_len=self.max_kv_len,
                    bmm1_scale=bmm1_scale,
                    bmm2_scale=bmm2_scale,
                    window_left=window_left,
                    sinks=sinks,
                    skip_softmax_threshold_scale_factor=envs.SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR.get(),
                    out=group_out,
                    out_dtype=None if group_out is not None else resolved_out_dtype,
                    kv_cache_sf=kv_cache_sf,
                    multi_ctas_kv_counter_buffer=self._multi_ctas_kv_counter_buffer,
                    **kwargs,
                )

        num_requests = seq_lens.shape[0]
        # A sliding-window layer reads at most window_left + 1 tokens per request, so
        # its requests are already balanced and length groups only add launches.
        num_splits = (
            1 if window_left >= 0 else min(self.decode_seq_len_splits, num_requests)
        )
        if num_splits == 1:
            return run_group(query, block_tables, seq_lens, out)

        if self.decode_split_hoist:
            plan = self._decode_group_plans.get(
                block_tables=block_tables, seq_lens=seq_lens
            )
            return run_planned_groups(
                query=query,
                plan=plan,
                num_splits=num_splits,
                q_len_per_req=q_len_per_req,
                out=out,
                out_dtype=resolved_out_dtype,
                run_group=run_group,
            )

        order = torch.argsort(seq_lens)
        query_by_request = query.view(
            num_requests, q_len_per_req, query.shape[-2], query.shape[-1]
        )
        output_by_request = (
            out.view_as(query_by_request)
            if out is not None
            else torch.empty(
                query_by_request.shape,
                dtype=resolved_out_dtype,
                device=query.device,
            )
        )
        for indices in torch.tensor_split(order, num_splits):
            group_output = run_group(
                query_by_request.index_select(0, indices).reshape(
                    -1, query.shape[-2], query.shape[-1]
                ),
                block_tables.index_select(0, indices),
                seq_lens.index_select(0, indices),
            )
            output_by_request.index_copy_(
                0,
                indices,
                group_output.view(-1, q_len_per_req, query.shape[-2], query.shape[-1]),
            )
        return output_by_request.view(-1, query.shape[-2], query.shape[-1])

    def _get_nvfp4_decode_kv_cache(
        self, layer: RadixAttention
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
    ]:
        assert self.is_nvfp4_kvcache
        if self.is_xqa_impl:
            k_fp4, v_fp4, k_scale, v_scale = self.token_to_kv_pool.get_raw_kv_buffer(
                layer.layer_id
            )
        else:
            k_fp4, v_fp4, k_scale, v_scale = _trtllm_native_nvfp4_kv_buffer(
                self.token_to_kv_pool, layer.layer_id
            )
        kv_cache = self._reshape_paged_kv_cache(
            k_fp4, v_fp4, layer, layer.head_dim // 2
        )
        if self.is_xqa_impl:
            kv_cache_block_scales = self._reshape_paged_kv_cache(
                k_scale, v_scale, layer, layer.head_dim // 16
            )
        else:
            # SM100 native scale buffers are already physical HND with
            # contiguous [page-token, block-scale] dimensions. V is
            # four-token interleaved.
            kv_cache_block_scales = (k_scale, v_scale)
        return kv_cache, kv_cache_block_scales

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        """Run forward for decode using TRTLLM MHA kernel."""

        use_fused_fp8_path = self._should_use_fused_fp8_path(
            save_kv_cache, k, forward_batch, layer
        )

        if use_fused_fp8_path:
            # K/V only: Q stays in the model dtype (BF16 attention query).
            self._fused_fp8_qkv_kv_cache(None, k, v, layer, forward_batch)
            k = None
            v = None
        else:
            if save_kv_cache and k is not None:
                self.kv_layers.layer(layer.layer_id).store(
                    layer,
                    KVWriteLoc.for_batch(
                        forward_batch,
                        window_locs=window_write_locs(
                            self.runner_ids, self.forward_metadata.swa_out_cache_loc
                        ),
                    ),
                    k,
                    v,
                    *self._kv_write_scales(layer),
                )

        # BF16 Q next to FP8 and BF16 K/V (XQA and trtllm-gen alike; trtllm-gen reads
        # FP8 K/V through its BF16Q/FP8KV generation kernels). FP8 Q only for native
        # NVFP4 KV on trtllm-gen, refused by SGLANG_ATTN_Q_BF16_STRICT.
        q_scale = 1.0
        if self.decode_uses_native_fp4 and not self.is_xqa_impl:
            # SM100 TRT-LLM GenMHA requires FP8 Q for native NVFP4 KV.
            q = q.to(torch.float8_e4m3fn)
        self._check_attn_q(q, "decode")
        if self.is_xqa_impl:
            q = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
        else:
            q = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)

        if self.is_nvfp4_kvcache:
            kv_cache, kv_cache_block_scales = self._get_nvfp4_decode_kv_cache(layer)
        else:
            k_cache, v_cache = self.kv_layers.read(layer.layer_id).kv()
            kv_cache = self._reshape_paged_kv_cache(
                k_cache, v_cache, layer, layer.head_dim
            )
            kv_cache_block_scales = None

        if self.is_nvfp4_kvcache:
            k_scale, v_scale = self._get_nvfp4_bmm_scales(layer)
            bmm1_scale = q_scale * k_scale * layer.scaling
            bmm2_scale = v_scale
        else:
            bmm1_scale, bmm2_scale = self._get_bmm_scales(layer, q_scale)
        attention_sink = kwargs.get("sinks", None)

        page_table = self._get_layer_page_table(layer, forward_batch)
        native_out = (
            self._nvfp4_output_view(q)
            if self.decode_uses_native_fp4 and not self.is_xqa_impl
            else None
        )
        o = self._run_fixed_q_len_decode(
            q,
            kv_cache,
            page_table,
            self.forward_metadata.cache_seqlens_int32,
            bmm1_scale=bmm1_scale,
            bmm2_scale=bmm2_scale,
            window_left=layer.sliding_window_size,
            sinks=attention_sink,
            out=native_out,
            out_dtype=(
                None
                if self.decode_uses_native_fp4 and not self.is_xqa_impl
                else self.q_data_type
            ),
            kv_cache_sf=kv_cache_block_scales,
        )
        if self.decode_uses_native_fp4 and not self.is_xqa_impl:
            o = self._finalize_nvfp4_output(o, forward_batch)

        return o.view(-1, layer.tp_q_head_num * layer.head_dim)

    def _extend_seq_lens_cpu(
        self, forward_batch: ForwardBatch, cache_seqlens: torch.Tensor
    ):
        """Host KV lengths matching ``cache_seqlens`` when it is the batch's
        ``cache_seqlens_int32`` or a leading slice of it (the mixed prefill head) and the
        batch carries host lengths for all of it, else None (the caller reads them from
        the device)."""
        full = self.forward_metadata.cache_seqlens_int32
        cpu = forward_batch.seq_lens_cpu
        if (
            cpu is None
            or full is None
            or cache_seqlens.data_ptr() != full.data_ptr()
            or cpu.shape[0] != full.shape[0]
        ):
            return None
        return [int(x) for x in cpu[: cache_seqlens.shape[0]].tolist()]

    def _bf16q_fp8kv_context(
        self,
        q: torch.Tensor,
        kv_cache,
        block_tables: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_kv: torch.Tensor,
        max_seqlen_q: int,
        *,
        bmm1_scale,
        bmm2_scale,
        window_left: int,
        sinks,
        out: Optional[torch.Tensor],
        causal: bool,
        seq_lens_cpu=None,
    ) -> torch.Tensor:
        """Context attention of a BF16 Q over FP8 E4M3 paged K/V: each group of
        requests (whole requests, at most _BF16Q_FP8KV_SCRATCH_TOKENS cached tokens
        unless one request is longer) has its pages gathered and dequantized (exact)
        into a contiguous BF16 scratch cache, then runs on trtllm-gen's BF16 context
        kernel with the same BMM scales (the K/V scales stay in them, as for the FP8
        cache)."""
        from sglang.kernels.ops.attention.fp8_kv_page_dequant import (
            gather_dequant_fp8_pages,
        )

        k_cache, v_cache = kv_cache
        if seq_lens_cpu is None:
            seq_lens_cpu = [int(x) for x in cache_seqlens.tolist()]
        batch = len(seq_lens_cpu)
        if out is None:
            out = torch.empty(q.shape, dtype=self.q_data_type, device=q.device)
        budget = _BF16Q_FP8KV_SCRATCH_TOKENS
        groups, start, tokens = [], 0, 0
        for i, n in enumerate(seq_lens_cpu):
            if i > start and tokens + n > budget:
                groups.append((start, i))
                start, tokens = i, 0
            tokens += n
        groups.append((start, batch))
        cu_q_cpu = None if len(groups) == 1 else [int(x) for x in cu_seqlens_q.tolist()]
        for r0, r1 in groups:
            k_bf16, v_bf16, tables = gather_dequant_fp8_pages(
                k_cache,
                v_cache,
                block_tables[r0:r1],
                cache_seqlens[r0:r1],
                seq_lens_cpu[r0:r1],
            )
            if cu_q_cpu is None:
                q_g, out_g, cu_q, cu_kv = q, out, cu_seqlens_q, cu_seqlens_kv
            else:
                t0, t1 = cu_q_cpu[r0], cu_q_cpu[r1]
                q_g, out_g = q[t0:t1], out[t0:t1]
                cu_q = cu_seqlens_q[r0 : r1 + 1] - t0
                cu_kv = cu_seqlens_kv[r0 : r1 + 1] - cu_seqlens_kv[r0]
            flashinfer.prefill.trtllm_batch_context_with_kv_cache(
                query=q_g,
                kv_cache=(k_bf16, v_bf16),
                workspace_buffer=self.workspace_buffer,
                block_tables=tables,
                seq_lens=cache_seqlens[r0:r1],
                max_q_len=max_seqlen_q,
                max_kv_len=self.max_kv_len,
                bmm1_scale=bmm1_scale,
                bmm2_scale=bmm2_scale,
                batch_size=r1 - r0,
                cum_seq_lens_q=cu_q,
                cum_seq_lens_kv=cu_kv,
                window_left=window_left,
                sinks=sinks,
                skip_softmax_threshold_scale_factor=envs.SGLANG_SKIP_SOFTMAX_PREFILL_THRESHOLD_SCALE_FACTOR.get(),
                out=out_g,
                out_dtype=self.q_data_type,
                causal=causal,
            )
        return out

    def _pf_ctx_use_gen_kernel(
        self, forward_batch: ForwardBatch, num_q_heads: int, num_tokens: int
    ) -> bool:
        """Decide once per forward whether the global context layers run on the
        generation kernels (few Q tiles over a long cached prefix)."""
        md = self.forward_metadata
        if md.ctx_use_gen_kernel is not None:
            return md.ctx_use_gen_kernel
        q_lens = forward_batch.extend_seq_lens_cpu
        prefix_lens = forward_batch.extend_prefix_lens_cpu
        if self._pf_sm_count is None:
            self._pf_sm_count = torch.cuda.get_device_properties(
                torch.device(self.device)
            ).multi_processor_count
        use = bool(
            forward_batch.forward_mode.is_extend()
            and not forward_batch.forward_mode.is_draft_extend_v2()
            and self._draft_kv_ring is None
            and q_lens is not None
            and prefix_lens is not None
            and len(q_lens) == len(prefix_lens) == forward_batch.batch_size
            and sum(q_lens) == num_tokens
            and (
                forward_batch.seq_lens_cpu is None
                or [int(x) for x in forward_batch.seq_lens_cpu.tolist()]
                == [int(p) + int(n) for p, n in zip(prefix_lens, q_lens)]
            )
            and ctx_few_q_tiles(
                q_lens,
                prefix_lens,
                num_q_heads=num_q_heads,
                sm_count=self._pf_sm_count,
            )
        )
        md.ctx_use_gen_kernel = use
        return use

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
        **kwargs,
    ):
        cp_active = is_cp_active(forward_batch)
        uses_native_fp4 = self._forward_extend_uses_native_fp4(forward_batch)
        if uses_native_fp4 and cp_active:
            raise NotImplementedError(
                "Native NVFP4 TRT-LLM prefill does not yet support context parallelism."
            )

        # The fused path writes rank-local K/V directly to cache. CP needs
        # the strategy to gather K/V into full logical token order first.
        use_fused_fp8_path = self._should_use_fused_fp8_path(
            save_kv_cache, k, forward_batch, layer
        )

        if use_fused_fp8_path:
            # K/V only: Q stays in the model dtype (BF16 attention query).
            self._fused_fp8_qkv_kv_cache(None, k, v, layer, forward_batch)
            k = None
            v = None
        else:
            if save_kv_cache and k is not None:
                if cp_active:
                    cp_strategy = get_cp_strategy()
                    assert cp_strategy is not None
                    cp_strategy.materialize_full_kv(
                        forward_batch,
                        layer,
                        k,
                        v,
                        window_locs=window_write_locs(
                            self.runner_ids, self.forward_metadata.swa_out_cache_loc
                        ),
                    )
                else:
                    self.kv_layers.layer(layer.layer_id).store(
                        layer,
                        KVWriteLoc.for_batch(
                            forward_batch,
                            window_locs=window_write_locs(
                                self.runner_ids, self.forward_metadata.swa_out_cache_loc
                            ),
                        ),
                        k,
                        v,
                        *self._kv_write_scales(layer),
                    )

        uses_decode_kernel = (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        )

        # BF16 Q next to FP8 and BF16 K/V (trtllm-gen reads FP8 K/V through its
        # BF16Q/FP8KV generation kernels, or a dequantized BF16 copy for the context
        # kernel). FP8 Q only for native NVFP4 KV and the SM90/SM120 fmha_v2 FP8
        # context (not Ergo platforms), both refused by SGLANG_ATTN_Q_BF16_STRICT.
        q_scale = 1.0
        if uses_native_fp4:
            q = q.to(torch.float8_e4m3fn)
        elif (
            self.is_xqa_impl
            and not uses_decode_kernel
            and self.layer_kv_dtype(layer) == torch.float8_e4m3fn
        ):
            q = q.to(torch.float8_e4m3fn)
        self._check_attn_q(
            q,
            (
                "target verify"
                if forward_batch.forward_mode.is_target_verify()
                else ("draft extend" if uses_decode_kernel else "extend")
            ),
        )
        if self.use_fmha_v2:
            q = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
        else:
            q = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)

        kv_pool_is_hnd = False
        if uses_native_fp4:
            kv_cache, kv_cache_block_scales = self._get_nvfp4_decode_kv_cache(layer)
            k_cache, v_cache = kv_cache
        else:
            k_cache_raw, v_cache_raw = self.kv_layers.read(layer.layer_id).kv()
            if not self.use_fmha_v2 or uses_decode_kernel:
                # Decode and SM100 batch_context kernels require HND layout.
                k_cache, v_cache = self._reshape_paged_kv_cache(
                    k_cache_raw, v_cache_raw, layer, layer.head_dim
                )
            elif k_cache_raw.dim() == 4:
                # Same test as paged_kv_view: SGLANG_USE_HND_KVCACHE pools are
                # [pages, heads, page, dim]; NHD pools are per-slot rows.
                # fmha_v2 reads HND pool buffers as-is; they are already contiguous.
                kv_pool_is_hnd = True
                hnd_shape = (layer.tp_k_head_num, self.page_size, layer.head_dim)
                assert k_cache_raw.shape[1:] == v_cache_raw.shape[1:] == hnd_shape, (
                    f"expected HND buffers [pages, *{hnd_shape}], got "
                    f"{tuple(k_cache_raw.shape)} / {tuple(v_cache_raw.shape)}"
                )
                k_cache, v_cache = k_cache_raw, v_cache_raw
            else:
                k_cache = paged_kv_view(
                    k_cache_raw, self.page_size, layer.tp_k_head_num, layer.head_dim
                )
                v_cache = paged_kv_view(
                    v_cache_raw, self.page_size, layer.tp_v_head_num, layer.head_dim
                )

            kv_cache = (k_cache, v_cache)
            kv_cache_block_scales = None
        # sink: additional value per head in the denominator of the softmax.
        attention_sink = kwargs.get("sinks", None)
        if uses_native_fp4:
            k_scale, v_scale = self._get_nvfp4_bmm_scales(layer)
            bmm1_scale = q_scale * k_scale * layer.scaling
            bmm2_scale = v_scale
        else:
            bmm1_scale, bmm2_scale = self._get_bmm_scales(layer, q_scale)

        page_table = self._get_layer_page_table(layer, forward_batch)
        native_out = self._nvfp4_output_view(q) if uses_native_fp4 else None

        # Hook point: a global-layer target-verify kernel (SGLANG_OPT_BQV_VERIFY)
        # sets ``o`` here, ahead of Prims-TS and trtllm-gen.
        o = None
        if (
            self._bqv is not None
            and forward_batch.forward_mode.is_target_verify()
            and not uses_native_fp4
            and attention_sink is None
        ):
            # SGLANG_OPT_BQV_VERIFY: BF16-Q global-layer verify on the bqv kernel.
            o = self._run_bqv_verify(
                q, k_cache, v_cache, page_table, layer, bmm1_scale, bmm2_scale
            )
        if (
            o is None
            and uses_decode_kernel
            and self._prims_ts is not None
            and forward_batch.forward_mode.is_target_verify()
            and not uses_native_fp4
            and attention_sink is None
        ):
            o = self._run_prims_ts_verify(
                q, kv_cache, page_table, layer, bmm1_scale, bmm2_scale
            )

        if o is not None:
            pass  # bqv or Prims-TS served this verify call
        elif uses_decode_kernel:
            if (
                forward_batch.forward_mode.is_target_verify()
                and layer.attn_type == AttentionType.ENCODER_ONLY
            ):
                # ENCODER_ONLY layers need bidirectional attention over the
                # verify window; the spec-decode kernel is causal in-window, so
                # run single-token rows over the full window instead (the
                # window's K/V are already in the pool).
                assert not self.forward_metadata.is_ragged_verify, (
                    "ENCODER_ONLY target_verify does not support ragged verify layouts"
                )
                if self.expand_encoder_only_verify:
                    assert self.forward_metadata.encoder_cache_seqlens is not None, (
                        "ENCODER_ONLY target_verify requires the expanded decode "
                        "metadata (built only on the draft worker)"
                    )
                    encoder_q = q
                    encoder_page_table = self.forward_metadata.encoder_page_table
                    encoder_seq_lens = self.forward_metadata.encoder_cache_seqlens
                    encoder_sinks = attention_sink
                else:
                    # One row per request: the window's tokens join the GQA
                    # group, so each request's K/V is read once, not per token.
                    bs = forward_batch.batch_size
                    window = self.forward_metadata.max_seq_len_q
                    kv_heads = layer.tp_k_head_num
                    group = layer.tp_q_head_num // kv_heads
                    encoder_q = (
                        q.reshape(bs, window, kv_heads, group, layer.head_dim)
                        .transpose(1, 2)
                        .reshape(bs, -1, layer.head_dim)
                    )
                    encoder_page_table = page_table
                    encoder_seq_lens = self.forward_metadata.cache_seqlens_int32
                    encoder_sinks = (
                        None
                        if attention_sink is None
                        else attention_sink.reshape(kv_heads, 1, group)
                        .expand(-1, window, -1)
                        .reshape(-1)
                    )
                # FlashInfer sees one q_len-1 row per encoder_q entry (bs*L
                # expanded rows, or bs folded rows) and splits each (row, KV head)
                # into only sm_count // (rows * kv_heads) CTAs;
                # SGLANG_TRTLLM_MHA_ENCODER_VERIFY_KV_SPLITS raises that (default off).
                with self._full_attn_kv_split_scope(
                    window_left=layer.sliding_window_size,
                    batch_size=encoder_q.shape[0],
                    kv_cache=kv_cache,
                    splits=self._encoder_verify_kv_splits,
                    min_bs=1,
                ):
                    o = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
                        query=encoder_q,
                        kv_cache=kv_cache,
                        workspace_buffer=self.workspace_buffer,
                        block_tables=encoder_page_table,
                        seq_lens=encoder_seq_lens,
                        max_seq_len=self.max_kv_len,
                        bmm1_scale=bmm1_scale,
                        bmm2_scale=bmm2_scale,
                        window_left=layer.sliding_window_size,
                        sinks=encoder_sinks,
                        skip_softmax_threshold_scale_factor=envs.SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR.get(),
                        out=native_out,
                        out_dtype=(None if uses_native_fp4 else self.q_data_type),
                        kv_cache_sf=kv_cache_block_scales,
                        q_len_per_req=1,
                        multi_ctas_kv_counter_buffer=self._multi_ctas_kv_counter_buffer,
                        **self._bf16q_fp8kv_kwargs(encoder_q, kv_cache),
                    )
                if not self.expand_encoder_only_verify:
                    o = (
                        o.reshape(bs, kv_heads, window, group, layer.head_dim)
                        .transpose(1, 2)
                        .reshape(q.shape)
                    )
            elif self.forward_metadata.is_ragged_verify:
                o = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
                    query=q,
                    kv_cache=kv_cache,
                    workspace_buffer=self.workspace_buffer,
                    block_tables=page_table,
                    seq_lens=self.forward_metadata.cache_seqlens_int32,
                    max_seq_len=self.max_kv_len,
                    bmm1_scale=bmm1_scale,
                    bmm2_scale=bmm2_scale,
                    window_left=layer.sliding_window_size,
                    sinks=attention_sink,
                    skip_softmax_threshold_scale_factor=envs.SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR.get(),
                    out=native_out,
                    out_dtype=(None if uses_native_fp4 else self.q_data_type),
                    kv_cache_sf=kv_cache_block_scales,
                    q_len_per_req=None,
                    max_q_len=self.forward_metadata.max_seq_len_q,
                    cum_seq_lens_q=self.forward_metadata.cu_seqlens_q,
                    multi_ctas_kv_counter_buffer=self._multi_ctas_kv_counter_buffer,
                    **self._bf16q_fp8kv_kwargs(q, kv_cache),
                )
            else:
                mask = (
                    self._xqa_spec_dec_mask
                    if self.forward_metadata.max_seq_len_q > 1
                    else None
                )
                o = self._run_fixed_q_len_decode(
                    q,
                    kv_cache,
                    page_table,
                    self.forward_metadata.cache_seqlens_int32,
                    bmm1_scale=bmm1_scale,
                    bmm2_scale=bmm2_scale,
                    window_left=layer.sliding_window_size,
                    sinks=attention_sink,
                    out=native_out,
                    out_dtype=(None if uses_native_fp4 else self.q_data_type),
                    kv_cache_sf=kv_cache_block_scales,
                    q_len_per_req=self.forward_metadata.max_seq_len_q,
                    mask=mask,
                )
        elif self.use_fmha_v2 and not cp_active:
            # CP must go through cp_strategy.run_attention (per-shard
            # masking); the plain-causal fmha_v2 call below would be wrong.
            qkv, fmha_v2_block_tables = self._fmha_v2_paged_inputs(
                q=q, k_cache=k_cache, v_cache=v_cache, page_table=page_table
            )
            out = forward_batch._attn_output
            o = flashinfer.prefill.trtllm_fmha_v2_prefill(
                qkv,
                input_layout="Q_PAGED_KV_HND" if kv_pool_is_hnd else "Q_PAGED_KV_NHD",
                workspace_buffer=self.fmha_v2_workspace_buffer,
                seq_lens=self.forward_metadata.cache_seqlens_int32,
                max_q_len=self.forward_metadata.max_seq_len_q,
                max_kv_len=self.max_kv_len,
                bmm1_scale=bmm1_scale,
                bmm2_scale=bmm2_scale,
                batch_size=forward_batch.batch_size,
                cum_seq_lens_q=self.forward_metadata.cu_seqlens_q,
                cum_seq_lens_kv=self.forward_metadata.cu_seqlens_k,
                block_tables=fmha_v2_block_tables,
                out=None if out is None else out.view_as(q),
                out_dtype=self.q_data_type,
                mask_mode=(
                    "padding"
                    if layer.attn_type == AttentionType.ENCODER_ONLY
                    else "causal"
                ),
                window_left=layer.sliding_window_size,
                sinks=attention_sink,
                skip_softmax_threshold_scale_factor=envs.SGLANG_SKIP_SOFTMAX_PREFILL_THRESHOLD_SCALE_FACTOR.get()
                or 0.0,
            )
        else:
            pf_global = layer.sliding_window_size in (None, -1)
            # BF16 Q over an FP8 K/V sub-pool (the global layers): no context cubin.
            bf16q_fp8kv = (
                not uses_native_fp4
                and q.dtype == torch.bfloat16
                and self.layer_kv_dtype(layer) == torch.float8_e4m3fn
            )

            def _trtllm_context_attn(
                q_chunk,
                cu_seqlens_q,
                cache_seqlens,
                max_seqlen_q,
                *,
                cu_seqlens_kv,
                use_zigzag_page_table=False,
                out=None,
                page_table_override=None,
            ):
                block_tables = (
                    page_table if page_table_override is None else page_table_override
                )
                if use_zigzag_page_table:
                    block_tables = self.forward_metadata.zigzag_page_table
                    zigzag_swa_pt = self.forward_metadata.zigzag_swa_page_table
                    if zigzag_swa_pt is not None:
                        if self._is_window_layer(layer):
                            block_tables = zigzag_swa_pt
                if bf16q_fp8kv:
                    # No trtllm-gen context cubin takes a BF16 Q over FP8 K/V: the
                    # batch's pages, dequantized to a BF16 scratch cache, on the BF16
                    # context kernel.
                    return self._bf16q_fp8kv_context(
                        q_chunk,
                        kv_cache,
                        block_tables,
                        cache_seqlens,
                        cu_seqlens_q,
                        cu_seqlens_kv,
                        max_seqlen_q,
                        bmm1_scale=bmm1_scale,
                        bmm2_scale=bmm2_scale,
                        window_left=layer.sliding_window_size,
                        sinks=attention_sink,
                        out=out,
                        causal=layer.attn_type != AttentionType.ENCODER_ONLY,
                        seq_lens_cpu=(
                            None
                            if cp_active
                            else self._extend_seq_lens_cpu(forward_batch, cache_seqlens)
                        ),
                    )
                return flashinfer.prefill.trtllm_batch_context_with_kv_cache(
                    query=q_chunk,
                    kv_cache=kv_cache,
                    workspace_buffer=self.workspace_buffer,
                    block_tables=block_tables,
                    seq_lens=cache_seqlens,
                    max_q_len=max_seqlen_q,
                    max_kv_len=self.max_kv_len,
                    bmm1_scale=bmm1_scale,
                    bmm2_scale=bmm2_scale,
                    batch_size=cu_seqlens_q.shape[0] - 1,
                    cum_seq_lens_q=cu_seqlens_q,
                    cum_seq_lens_kv=cu_seqlens_kv,
                    window_left=layer.sliding_window_size,
                    sinks=attention_sink,
                    skip_softmax_threshold_scale_factor=envs.SGLANG_SKIP_SOFTMAX_PREFILL_THRESHOLD_SCALE_FACTOR.get(),
                    out=out,
                    out_dtype=(None if uses_native_fp4 else self.q_data_type),
                    kv_cache_sf=kv_cache_block_scales,
                    causal=layer.attn_type != AttentionType.ENCODER_ONLY,
                )

            if cp_active:
                cp_strategy = get_cp_strategy()
                assert cp_strategy is not None
                o = cp_strategy.run_attention(
                    q,
                    forward_batch,
                    self.device,
                    _trtllm_context_attn,
                    attention_backend=CPAttentionBackendKind.TRTLLM_MHA,
                )
            else:
                out = native_out if uses_native_fp4 else forward_batch._attn_output
                if out is not None:
                    out = out.view_as(q)
                prefix_reqs = self.forward_metadata.mixed_prefill_reqs
                prefix_tokens = self.forward_metadata.mixed_prefill_tokens
                # FMHA-v2 platforms (SM90/SM120) never get here, so the FP8 tail
                # runs on trtllm-gen only and never hands an FP8 Q to XQA.
                if (
                    prefix_reqs >= 0
                    and self.layer_kv_dtype(layer)
                    in (torch.float16, torch.bfloat16, torch.float8_e4m3fn)
                    and (q.dtype == self.layer_kv_dtype(layer) or bf16q_fp8kv)
                    and layer.attn_type == AttentionType.DECODER
                ):
                    if out is None:
                        # FP8 Q/KV still produces attention output in model dtype.
                        out = torch.empty_like(q, dtype=self.q_data_type)
                    if prefix_reqs:
                        _trtllm_context_attn(
                            q[:prefix_tokens],
                            self.forward_metadata.cu_seqlens_q[: prefix_reqs + 1],
                            self.forward_metadata.cache_seqlens_int32[:prefix_reqs],
                            self.forward_metadata.max_seq_len_q,
                            cu_seqlens_kv=self.forward_metadata.cu_seqlens_k[
                                : prefix_reqs + 1
                            ],
                            out=out[:prefix_tokens],
                            page_table_override=page_table[:prefix_reqs],
                        )
                    # Eager DP batches can pad Q without adding requests.
                    tail_end = prefix_tokens + (
                        self.forward_metadata.cache_seqlens_int32.shape[0] - prefix_reqs
                    )
                    self._run_fixed_q_len_decode(
                        q[prefix_tokens:tail_end],
                        kv_cache,
                        page_table[prefix_reqs:],
                        self.forward_metadata.cache_seqlens_int32[prefix_reqs:],
                        bmm1_scale=bmm1_scale,
                        bmm2_scale=bmm2_scale,
                        window_left=layer.sliding_window_size,
                        sinks=attention_sink,
                        out=out[prefix_tokens:tail_end],
                    )
                    o = out
                else:
                    # Hook point: a global-layer extend kernel (SGLANG_OPT_XK_EXTEND)
                    # sets ``o`` here, ahead of the generation / context kernels.
                    o = None
                    # Global-layer EXTEND: few Q tiles over a long cached prefix run on
                    # the generation kernels (GB300 L0 12-11 with BF16 Q over FP8 K/V:
                    # 1K on 200K 0.90 vs 2.40 ms, 256 on 400K 0.43 vs 4.48 ms); larger
                    # extends on the gathered BF16 context kernel (generation kernels
                    # 1.4-1.5x slower there).
                    gen_ok = (
                        o is None
                        and pf_global
                        and not uses_native_fp4
                        and attention_sink is None
                        and kv_cache_block_scales is None
                        and layer.attn_type == AttentionType.DECODER
                        and (q.dtype == self.data_type or bf16q_fp8kv)
                    )
                    use_gen = (
                        gen_ok
                        and bf16q_fp8kv
                        and self._pf_ctx_use_gen_kernel(
                            forward_batch, layer.tp_q_head_num, q.shape[0]
                        )
                    )
                    if use_gen:
                        # Stock trtllm-gen generation kernels with ragged causal Q and
                        # multi-CTA KV (the ragged-verify call), tokens x heads grouped.
                        o = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
                            query=q,
                            kv_cache=kv_cache,
                            workspace_buffer=self.workspace_buffer,
                            block_tables=page_table,
                            seq_lens=self.forward_metadata.cache_seqlens_int32,
                            max_seq_len=self.max_kv_len,
                            bmm1_scale=bmm1_scale,
                            bmm2_scale=bmm2_scale,
                            window_left=-1,
                            out=out,
                            out_dtype=self.q_data_type,
                            backend="trtllm-gen",
                            q_len_per_req=None,
                            max_q_len=self.forward_metadata.max_seq_len_q,
                            cum_seq_lens_q=self.forward_metadata.cu_seqlens_q,
                            multi_ctas_kv_counter_buffer=self._multi_ctas_kv_counter_buffer,
                            **self._bf16q_fp8kv_kwargs(q, kv_cache),
                        )
                    elif o is None:
                        o = _trtllm_context_attn(
                            q,
                            self.forward_metadata.cu_seqlens_q,
                            self.forward_metadata.cache_seqlens_int32,
                            self.forward_metadata.max_seq_len_q,
                            cu_seqlens_kv=self.forward_metadata.cu_seqlens_k,
                            out=out,
                        )

        if uses_native_fp4:
            o = self._finalize_nvfp4_output(o, forward_batch)
        return o.reshape(-1, layer.tp_q_head_num * layer.head_dim)


class TRTLLMHAAttnMultiStepDraftBackend(FlashInferMultiStepDraftBackend):
    """Multi-step TRTLLM MHA attention kernel used by EAGLE."""

    # Per-step backends build the page table on-device (sync-free); mirror that so
    # decide_needs_cpu_seq_lens sees a consistent target + draft value.
    needs_cpu_seq_lens: bool = False
    # Set in __init__ when the step backends can share one page table and length plan.
    _share_draft_metadata: bool = False
    _shared_draft_metadata: Optional[tuple] = None

    def __init__(
        self, model_runner: ModelRunner, topk: int, speculative_num_steps: int
    ):
        super().__init__(model_runner, topk, speculative_num_steps)
        for i in range(self.speculative_num_steps - 1):
            # As the parent's step backends: a window model's step plans its
            # window rail on a wrapper of its own.
            self.attn_backends[i] = TRTLLMHAAttnBackend(
                model_runner,
                skip_prefill=True,
                kv_indptr_buf=self.kv_indptr[i],
                kv_last_page_len_buf=self.kv_last_page_len,
                speculative_step_id=i,
                window_kv_indptr_buf=(
                    self.window_kv_indptr[i] if self.window_rail else None
                ),
            )
        steps = self.speculative_num_steps - 1
        self._share_draft_metadata = self._can_share_draft_metadata(
            self.attn_backends, steps
        )
        self._shared_draft_metadata = None

    @staticmethod
    def _can_share_draft_metadata(attn_backends, steps: int) -> bool:
        return (
            envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get()
            and steps > 1
            and all(
                not backend.use_sliding_window_kv_pool
                and not backend.runner_ids.is_translating
                for backend in attn_backends[:steps]
            )
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        # Each step writes its window layers at its own slice of the draft's
        # write ids, never a prefix of every step's.
        for i in range(self.speculative_num_steps - 1):
            with self._step_writes(forward_batch, i):
                self.attn_backends[i].init_forward_metadata(forward_batch)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends[i].init_cuda_graph_state(max_bs, max_num_tokens)
        self._shared_draft_metadata = None
        steps = self.speculative_num_steps - 1
        if not self._share_draft_metadata:
            return
        device = self.attn_backends[0].device
        lens = torch.zeros(steps, max_bs, dtype=torch.int32, device=device)
        cu_lens = torch.zeros(steps, max_bs + 1, dtype=torch.int32, device=device)
        last = self.attn_backends[steps - 1].decode_cuda_graph_metadata
        for i in range(steps):
            m = self.attn_backends[i].decode_cuda_graph_metadata
            m["cache_seqlens"], m["cu_seqlens_k"] = lens[i], cu_lens[i]
            m["page_table_draft_decode"] = last["page_table_draft_decode"]
        self._shared_draft_metadata = (lens, cu_lens)

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        from sglang.srt.model_executor.forward_batch_info import build_inner_fb_view

        assert forward_batch.spec_info is not None
        assert forward_batch.spec_info.is_draft_input()

        # TRTLLM-MHA uses encoder_lens from the original fb for inner dispatch
        # (FlashInfer parent forces encoder_lens=None instead).
        inner_fb = build_inner_fb_view(
            forward_batch,
            bs=forward_batch.batch_size,
            forward_mode=ForwardMode.DECODE,
            encoder_lens=forward_batch.encoder_lens,
        )
        for i in range(self.speculative_num_steps - 1):
            with self._step_writes(inner_fb, i):
                self.attn_backends[i].init_forward_metadata_out_graph(
                    inner_fb, in_capture=in_capture
                )

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        from sglang.srt.model_executor.forward_batch_info import build_inner_fb_view

        assert forward_batch.spec_info is not None
        assert forward_batch.spec_info.is_draft_input()

        inner_fb = build_inner_fb_view(
            forward_batch,
            bs=forward_batch.batch_size,
            forward_mode=ForwardMode.DECODE,
            encoder_lens=forward_batch.encoder_lens,
        )
        steps = self.speculative_num_steps - 1
        if self._shared_draft_metadata is None:
            for i in range(steps):
                with self._step_writes(inner_fb, i):
                    self.attn_backends[i].init_forward_metadata_in_graph(inner_fb)
            return
        # The last step's update writes the shared page table at the longest length (each
        # step reads only its own live prefix); one launch writes the other steps' lengths.
        with self._step_writes(inner_fb, steps - 1):
            self.attn_backends[steps - 1].init_forward_metadata_in_graph(inner_fb)
        lens, cu_lens = self._shared_draft_metadata
        bs = forward_batch.batch_size
        update_draft_step_seqlens(
            seq_lens=inner_fb.seq_lens,
            cache_seqlens=lens,
            cu_seqlens_k=cu_lens,
            bs=bs,
            steps=steps - 1,
            first_offset=1,
        )
        # These steps skip their own metadata init; discard eager warmup plans
        # so each graph records its own grouping tensors.
        for i in range(steps - 1):
            b = self.attn_backends[i]
            if b.decode_split_hoist:
                b._decode_group_plans.reset()
            b.forward_metadata = b.decode_cuda_graph_metadata[bs]
