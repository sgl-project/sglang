"""GB300 (SM103) environment defaults for Qwen4-Exp (Qwen3.8-FN).

The kernel and scheduling switches below are the values the GB300 deployments of
this model run with, keyed on the server's layout. Each is set only when the
environment does not already name it, and only on SM103, so every other device
keeps its defaults. SGLANG_QWEN4_EXP_GB300_DEFAULTS=0 turns the whole set off.
Rubin (SM107) takes its own set for the layouts in _RUBIN_LAYOUT_DEFAULTS (the TP/EP decode
set first, plus _RUBIN_TP_C1_DEFAULTS at --max-running-requests 1, then the GB300 _TP values; the
aggregated TP1, PD prefill, PD decode on one GPU (_RUBIN_TP1_DECODE_DEFAULTS, not the aggregated _TP1 set)
and DP-attention decode sets alone); _DP_SMALL keeps the values its recipe names.
"""

import logging
import os
from typing import Any

from sglang.srt.arg_groups.overrides import declare_resolution, resolving_view
from sglang.srt.configs.model_config import is_qwen4_exp
from sglang.srt.connector import ConnectorType, parse_connector_type
from sglang.srt.utils.hf_transformers_utils import get_config

logger = logging.getLogger(__name__)

_TP1 = "tp1"  # aggregated, one GPU
_PREFILL = "prefill"  # PD prefill worker
_DP = "dp"  # decode with DP attention
_DP_SMALL = "dp_small"  # decode with DP attention, at most 16 running requests per rank
_TP = "tp"  # decode over TP/EP without DP attention
_TP1_DECODE = "tp1_decode"  # Rubin only: PD decode worker on one GPU (GB300 serves it as _TP1)
# Per-rank running requests up to which a DP-attention decode runs the small-batch set.
_SMALL_BATCH_PER_RANK = 16
# Per-rank running requests up to which a DP-attention decode above the small-batch set also takes the
# MoE route-front tables and the K21 draft-extend scorer (tuned at 32 requests per rank).
_MID_BATCH_PER_RANK = 32
# The master switch: SGLANG_QWEN4_EXP_GB300_DEFAULTS=0 applies none of the defaults below.
_MASTER_SWITCH = "SGLANG_QWEN4_EXP_GB300_DEFAULTS"
# NVFP4 MoE tactics for the TP1 shape, applied after each autotune pass (see layers/moe/flashinfer_tactic_pins.py).
_MOE_TACTIC_PIN_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "layers", "moe", "tactic_pins", "qwen38next_nvfp4_gb300_moe.json.py",
)
# Dense BF16 GEMM kernel per (M, N, K) for the TEP4 decode shapes (layers/q38_gemmtac.py), measured on GB300.
_GEMMTAC_TEP4_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "layers", "moe", "tactic_pins", "qwen38next_bf16_gb300_tep4_gemmtac.json.py",
)

_GB300_ENV_DEFAULTS = (
    # Every layout.
    ((_TP1, _PREFILL, _DP, _DP_SMALL, _TP), {
        "FLASHINFER_TOPK_ALGO": "default",
        "SGLANG_BF16_GEMM_PIN_FILE": "qwen38next_bf16_gb300_gemm_pins.json.py",
        "SGLANG_ENABLE_MROPE_TEXT_DEVICE_POSITIONS": "1",
        "SGLANG_FORWARD_HELPER_STREAM_PRIORITY": "-1",
        "SGLANG_GDN_PREFILL_SYNC_FREE_METADATA": "1",
        "SGLANG_HC_BOUNDARY_K37": "3114",
        "SGLANG_HC_BOUNDARY_KS_MAX_ROWS": "320",
        "SGLANG_HC_BOUNDARY_KS_V4": "10",
        "SGLANG_HC_MIX_SPLITK_MAX_ROWS": "512",
        "SGLANG_HC_MIX_WIDE_SM103_SPLIT2": "1",
        "SGLANG_K46_PLE_TAIL": "1",
        "SGLANG_K46_QSA_ROPE_NOSYNC": "1",
        "SGLANG_PLB_STREAM_PRIORITY": "-1",
        "SGLANG_PLE_COMPRESS": "1",
        "SGLANG_PLE_COMPRESS_WARPS": "8",
        "SGLANG_PLE_GATHER_PROGRAMS": "64",
        "SGLANG_PLE_GATHER_ROWS": "32",
        "SGLANG_PLE_PINNED_HUGEPAGE": "1",
        "SGLANG_Q35MF_EDGE_SPARSE_VERIFY_SAMPLING": "1",
        "SGLANG_Q38C_EXTEND_FASTPATH": "1",
        "SGLANG_Q38C_ROUTER_K4": "1",
        "SGLANG_Q38C_ROUTER_WIDE": "0",
        "SGLANG_QSA_FP8_POOL_VERIFY": "1",
        "SGLANG_QSA_GROUPED4_VERIFY_CHAIN_CTAS": "128",
        "SGLANG_QSA_GROUPED4_VERIFY_PIPELINE_STAGES": "2",
        "SGLANG_QSA_K10_FP8_CHAIN_CTAS": "64",
        "SGLANG_QSA_K10_FP8_FAST": "1",
        "SGLANG_X_HC_EXTEND_MIN_ROWS": "33",
    }),
    # Every layout but the aggregated single GPU.
    ((_PREFILL, _DP, _DP_SMALL, _TP), {
        "SGLANG_ENABLE_GDN_UCACHE_PD": "1",
    }),
    # Every layout but TP/EP decode.
    ((_TP1, _PREFILL, _DP, _DP_SMALL), {
        "MC_FORCE_MNNVL": "1",
        "SGLANG_Q38C_MK_QSA": "0",
        "SGLANG_QSA_SPLIT_TOPK": "0",
        "SGLANG_QWEN_MOE_FUSED_FINALIZE_GATE_MAX_TOKENS": "24576",
    }),
    # Every decoding server.
    ((_TP1, _DP, _DP_SMALL, _TP), {
        "FLASHINFER_ROUTING_FORCE_BLOCK_PER_TOKEN": "0",
        "Q38_GDN_FRONT": "1",
        "Q38_GDN_PDL": "1",
        "SGLANG_ENABLE_GDN_UCACHE_FLUSH_FIRST": "1",
        "SGLANG_ENABLE_GDN_UCACHE_FP16_KEY_RING": "1",
        "SGLANG_ENABLE_GDN_UCACHE_FRONT": "1",
        "SGLANG_ENABLE_GDN_UCACHE_FUSED_NORM": "1",
        "SGLANG_ENABLE_GDN_UCACHE_PDL": "1",
        "SGLANG_ENABLE_GDN_UCACHE_REQUEST_RINGS": "1",
        "SGLANG_ENABLE_GDN_UCACHE_STRIDED_QKV": "1",
        "SGLANG_ENABLE_GDN_VERIFY_CONV_RETILE": "1",
        "SGLANG_ENABLE_GDN_VERIFY_NORM_RETILE": "1",
        "SGLANG_ENABLE_Q38_FUSED_ROUTING": "1",
        "SGLANG_ENABLE_Q38_PLE_VERIFY_PREPARE_BATCHED": "1",
        "SGLANG_ENABLE_QSA_DRAFT_EXTEND_UNION": "1",
        "SGLANG_ENABLE_QSA_GROUPED4_DRAFT_EXTEND": "1",
        "SGLANG_ENABLE_QSA_GROUPED4_VERIFY": "1",
        "SGLANG_ENABLE_QSA_GROUPED4_VERIFY_CHAIN": "1",
        "SGLANG_ENABLE_QSA_MTP_CAPTURE_BATCHED": "1",
        "SGLANG_ENABLE_QSA_MTP_LOOKUP_BATCHED": "1",
        "SGLANG_GDN_TILED_COMMIT": "1",
        "SGLANG_PLE_FUSED_VERIFY_CONV": "1",
        "SGLANG_Q38C_LOOKUP_NATIVE": "1",
        "SGLANG_Q38_FUSED_ROUTING_MAX_ROWS": "512",
        "SGLANG_QSA_DECODE_CTAS_PER_ROW_LEVELS": "1,256",
        "SGLANG_QSA_FP8_POOL_VERIFY_UNION_WARPS": "16",
        "SGLANG_QSA_FP8_POOL_VERIFY_WS": "1",
        "SGLANG_QSA_FP8_POOL_VERIFY_WS_PDL": "1",
        "SGLANG_QSA_FUSED_FP8_KV_WRITE": "1",
        "SGLANG_QSA_GROUPED4_VERIFY_CTAS": "256",
        "SGLANG_QSA_GROUPED_SCORE_MAX_REQUESTS": "256",
        "SGLANG_QSA_K21_TOPK_ZERO_STARTS": "1",
        "SGLANG_QSA_K21_VSCORE": "1",
        "SGLANG_QSA_K21_VSCORE_EPI": "1",
        "SGLANG_QSA_K21_VSCORE_PERSIST": "1",
        "SGLANG_QSA_K21_VSCORE_STAGES": "6",
        "SGLANG_QSA_K6_VERIFY_TOPK_WIDE": "onepass",
        "SGLANG_QSA_VERIFY_TOPK": "sampled",
        "SGLANG_SPEC_ROW_ARGMAX": "1",
    }),
    # Disaggregated (PD) workers.
    ((_PREFILL, _DP, _DP_SMALL), {
        "SGLANG_MOONCAKE_CUSTOM_MEM_POOL": "True",
    }),
    # Multi-GPU decoding servers.
    ((_DP, _DP_SMALL, _TP), {
        "SGLANG_TRTL16_PREALLOC_NO_SYNC": "1",
    }),
    # Decoding servers but TP/EP decode.
    ((_TP1, _DP, _DP_SMALL), {
        "SGLANG_GDN_FUSED_VERIFY_GLUE": "0",
    }),
    # Every server that runs prefill.
    ((_TP1, _PREFILL, _TP), {
        "SGLANG_CAUSAL_CONV1D_FWD_CONFIG": "8,256,2,2",
        "SGLANG_ENABLE_GDN_PREFILL_CP_SPLIT": "1",
        "SGLANG_ENABLE_GDN_PREFILL_SPARSE_CHECKPOINTS": "1",
        "SGLANG_ENABLE_QSA_PREFILL_FAST_SELECT": "1",
        "SGLANG_ENABLE_QSA_PREFILL_HOST_PATH": "1",
        "SGLANG_ENABLE_QSA_PREFILL_SCALE_FOLD": "1",
        "SGLANG_ENABLE_QSA_TMA_PREFILL": "1",
        "SGLANG_ENABLE_QSA_UNION_PREFILL": "1",
        "SGLANG_ENABLE_QWEN_MOE_PREFILL_AUTOTUNE": "1",
        "SGLANG_GDN_PREFILL_ALPHA_FUSED": "1",
        "SGLANG_GDN_PREFILL_CP_SPLIT_MIN_LEN": "8192",
        "SGLANG_GDN_PREFILL_GNORM_CUDA": "1",
        "SGLANG_HC_FUSED_FIRST_MIN_ROWS": "1024",
        "SGLANG_HC_RSTD_PREFILL_MIN_ROWS": "1024",
        "SGLANG_HC_UP_GATE_TC_MIN_ROWS": "2048",
        "SGLANG_HICACHE_BATCH_COPY_THRESHOLD": "4096",
        "SGLANG_HICACHE_HOST_MEMORY_RESERVE_GB": "5",
        "SGLANG_HICACHE_LOAD_BACK_DEVICE_ORDERED": "1",
        "SGLANG_HICACHE_MAMBA_SLOT_STATE_ASYNC": "1",
        "SGLANG_HICACHE_WRITE_BACK_DEVICE_ORDERED": "1",
        "SGLANG_HICACHE_WRITE_BACK_RELEASE_FENCE": "1",
        "SGLANG_K46_EXPAND": "1",
        "SGLANG_PERFPF_SPF_AGE_CAP": "1",
        "SGLANG_PLE_PREFILL_FUSED_GATE": "1",
        "SGLANG_QSA_PREFILL_FAST_SELECT_TOPK": "onepass",
        "SGLANG_QSA_PREFILL_FAST_SELECT_WIDE_LOGITS_MB": "512",
        "SGLANG_QSA_PREFILL_PACK_MAX_MB": "2048",
        "SGLANG_QSA_PREFILL_TOPK_BRIDGE_DIRECT": "1",
        "SGLANG_QSA_TOPK_ONEPASS_CTAS_PER_SM": "4",
        "SGLANG_QSA_TOPK_ONEPASS_UNROLL": "2",
        "SGLANG_QSA_UNION_PREFILL_CPASYNC": "1",
        "SGLANG_QSA_UNION_PREFILL_OUT_ALIAS": "1",
        "SGLANG_QSA_UNION_PREFILL_RESCALE_LOG2": "64",
        "SGLANG_S8_CHUNK_PAGE_ALIGN": "1",
    }),
    # Multi-GPU decode with at most 16 running requests per attention rank.
    ((_DP_SMALL, _TP), {
        "SGLANG_ENABLE_QSA_POOL_MERGE_GATE": "1",
        "SGLANG_PERFLL_HOST_ENV_FREEZE": "1",
        "SGLANG_PERFLL_HOST_FIELD_COPY": "1",
        "SGLANG_PERFLL_HOST_FILL_PLAN": "1",
        "SGLANG_PERFLL_HOST_GRAPH_INPUTS": "1",
        "SGLANG_PERFLL_HOST_JIT_INDEX": "1",
        "SGLANG_PERFLL_HOST_OUT_POOL": "1",
        "SGLANG_Q35MF_SPEC_RELAY_BYPASS": "1",
    }),
    # The aggregated single-GPU server (PD prefill matched the scored runs without pins).
    ((_TP1,), {
        "SGLANG_FLASHINFER_TACTIC_PIN_FILE": _MOE_TACTIC_PIN_FILE,
        "SGLANG_Q38_MERGE_ROUTER_GATEUP": "1",
    }),
    # Single-GPU servers that run prefill.
    ((_TP1, _PREFILL), {
        "SGLANG_ENABLE_GDN_PREFILL_FUSED_STATE_COPY": "1",
        "SGLANG_ENABLE_GDN_PREFILL_FUSED_TRACK": "1",
        "SGLANG_FUSED_QK_NORM_ROPE_ROWS": "1",
        "SGLANG_GDN_PREFILL_CONV_RETILE": "1",
        "SGLANG_HICACHE_BLOCK_QUOTA": "8",
        "SGLANG_HICACHE_GROUPED_DEVICE_FREES": "1",
        "SGLANG_HICACHE_LOAD_BLOCK_QUOTA": "8",
        "SGLANG_HICACHE_MAMBA_LOAD_BLOCK_QUOTA": "8",
        "SGLANG_HICACHE_SUBAGENT_HOST_EVICT_FIRST": "1",
        "SGLANG_HICACHE_WRITE_BACK_BATCHED_EVICTION": "1",
        "SGLANG_OPT_HICACHE_PINNED_INDEX_H2D": "1",
        "SGLANG_PERFPF_SPF_AGE_ROUNDS": "3",
        "SGLANG_PERFPF_SPF_CHUNK_MIN_PCT": "100",
        "SGLANG_PERFPF_SPF_MATCH_EVERY": "4",
        "SGLANG_PLE_FUSED_EXTEND_CONV": "1",
        "SGLANG_PLE_FUSED_EXTEND_CONV_CUDNN_SHAPES": "1",
        "SGLANG_QSA_K19_FLOOR_SELECT": "1",
        "SGLANG_QSA_K19_MAX_CAPACITY": "49152",
        "SGLANG_QSA_K38_FB": "1",
        "SGLANG_QSA_K38_FB_COMPACT": "1",
        "SGLANG_QSA_PREFILL_PACK_ROWS": "1",
        "SGLANG_QSA_PREFILL_SCORER_TC": "1",
        "SGLANG_QSA_PREFILL_STREAM_TOPK": "1",
        "SGLANG_QWEN_MOE_SHARED_NO_CLONE": "1",
        "SGLANG_S11_WRITE_BACK_INDEX_STREAM": "1",
        "SGLANG_S12_SUBAGENT_IDLE_MARK_S": "30",
        "SGLANG_S6_SUBAGENT_FIRST_PROMPT_MAX": "32768",
        "SGLANG_S8_MAMBA_SNAPSHOT_D2H": "1",
        "SGLANG_S8_MAMBA_SNAPSHOT_FUSED": "1",
    }),
    # Aggregated servers.
    ((_TP1, _TP), {
        "SGLANG_QSA_FP8_POOL_VERIFY_WS_SPLITS": "2",
    }),
    # DP-attention decode above 16 running requests per rank.
    ((_DP,), {
        "SGLANG_QSA_FP8_POOL_VERIFY_MIN_ROWS": "48",
    }),
    # DP-attention decode with at most 16 running requests per rank.
    ((_DP_SMALL,), {
        "SGLANG_QSA_FP8_POOL_VERIFY_MIN_ROWS": "32",
    }),
    # PD prefill workers.
    ((_PREFILL,), {
        "SGLANG_PERFPF_TRANSFER_SHARD_BY_ROOM": "1",
    }),
    # TP/EP decode without DP attention.
    ((_TP,), {
        "Q38_ATTN_CORE_V1": "1",
        "Q38_ATTN_GATE_V2": "1",
        "Q38_GDN_COMMIT_BV32": "1",
        "Q38_GDN_INPROJ_CONV": "1",
        "Q38_GDN_NORM_EARLY": "1",
        "Q38_GDN_OUTPROJ_BATCHSPLIT": "1",
        "Q38_GDN_STATE_PREFETCH": "1",
        "Q38_MTP_STEP_INPUT_FOLD": "1",
        "Q38_QSA_EARLY_INDEXER": "0",
        "Q38_QSA_PDL_INDEX": "1",
        "Q38_SHARED_OUT": "1",
        "SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH": "1",
        "SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND": "1",
        "SGLANG_ENABLE_MULTI_CTA_VERIFY_SAMPLING": "1",
        "SGLANG_ENABLE_SM107_BF16_SMALLM_NONBITWISE_LOWM_ROUTES": "1",
        "SGLANG_ENABLE_SM107_BF16_SMALLM_NONBITWISE_ROUTES": "1",
        "SGLANG_ENABLE_SM107_BF16_SMALLM_ROUTES": "1",
        "SGLANG_ENABLE_SM107_SHARED_EXPERT_FUSED_ACT": "1",
        "SGLANG_GDN_FUSED_VERIFY_GLUE": "1",
        "SGLANG_GDN_FUSED_VERIFY_GLUE_MAX_BS": "8",
        "SGLANG_GREEDY_DRAFT_FASTPATH": "1",
        "SGLANG_HC_FUSED_COMBINE_MAX_ROWS": "128",
        "SGLANG_MOE_FINALIZE_GATE_COLUMN_CHUNK": "1024",
        "SGLANG_PERFLL_GLUE_META_SPLIT": "1",
        "SGLANG_PERFLL_HOST_D2H_RING": "1",
        "SGLANG_PERFLL_HOST_DECODE_ALLOC": "1",
        "SGLANG_PERFLL_HOST_HC_PIGGYBACK": "1",
        "SGLANG_PERFLL_HOST_INDEX_OPS": "1",
        "SGLANG_PERFLL_HOST_LINK_SPIN": "1",
        "SGLANG_PERFLL_HOST_PIN_MAIN": "1",
        "SGLANG_PERFLL_HOST_RESULT_COPY": "1",
        "SGLANG_PERFLL_HOST_SAMPLING_COPY": "1",
        "SGLANG_PERFLL_HOST_SB_SNAPSHOT": "1",
        "SGLANG_PERFLL_HOST_SIM_PREDRAW": "1",
        "SGLANG_PERFLL_HOST_WAIT_EVENTS": "1",
        "SGLANG_PERFLL_HOST_ZMQ_EVENTS": "1",
        "SGLANG_PERFLL_STEP2": "3",
        "SGLANG_PERFLL_STEP5A": "1",
        "SGLANG_PERFLL_STEP5A_BONUS_I64": "1",
        "SGLANG_PERFLL_STEP5A_DRAFT_LOCS": "1",
        "SGLANG_PERFLL_STEP5A_SEQ_LENS": "1",
        "SGLANG_PERFPF_GDN_GRAPH_FLASHINFER": "1",
        "SGLANG_PERFPF_SCHED_GC_FREEZE": "1",
        "SGLANG_PERFPF_SPF_AGE_ROUNDS": "8",
        "SGLANG_PERFPF_SPF_CHUNK_MIN_PCT": "50",
        "SGLANG_PLUGINS": "q38_shared_down_tgv",
        "SGLANG_PST_SPEC_EXTEND_LAYOUT": "1",
        "SGLANG_Q35MF_BK_VEC_COPY": "1",
        "SGLANG_Q35MF_COMMIT_CUDA": "1",
        "SGLANG_Q35MF_DRAFT_SHARED_METADATA": "1",
        "SGLANG_Q35MF_EDGE_CHAIN_TREE": "1",
        "SGLANG_Q35MF_EDGE_PACKED_VERIFY_BCAST": "1",
        "SGLANG_Q35MF_FUSED_ACCEPT": "1",
        "SGLANG_Q35MF_MKH_N3B": "1",
        "SGLANG_Q35MF_MKH_N3C": "1",
        "SGLANG_Q35MF_SHARDED_VERIFY": "1",
        "SGLANG_Q38C_GDN_FRONT12": "1",
        "SGLANG_Q38C_GLUE_MERGE": "1",
        "SGLANG_Q38C_HC_CLUSTER_M4ONLY": "1",
        "SGLANG_Q38C_HC_DISABLE_CLUSTER": "1",
        "SGLANG_Q38C_HC_P2_M16_GATE": "1",
        "SGLANG_Q38C_HC_PARTS": "2",
        "SGLANG_Q38C_MK_GDN": "1",
        "SGLANG_Q38C_MK_GDN_WIDE": "1",
        "SGLANG_Q38C_MK_MTP": "1",
        "SGLANG_Q38C_MK_QSA": "1",
        "SGLANG_Q38C_PDL_SMALL": "1",
        "SGLANG_Q38C_QSA_PDL_FIX": "1",
        "SGLANG_Q38C_SCORE_Q4": "1",
        "SGLANG_Q38C_SCORE_Q4_N16": "1",
        "SGLANG_Q38C_SCORE_SHORT32": "1",
        "SGLANG_Q38C_TOPK_SHORT_SCAN": "1",
        "SGLANG_Q38C_TOPK_ZERO_START": "1",
        "SGLANG_Q38_GEMMTAC_FILE": _GEMMTAC_TEP4_FILE,
        "SGLANG_Q38_HC_SMALLM16": "1",
        "SGLANG_QSA_GROUPED_SCORE": "1",
        "SGLANG_QSA_POOL_DECODE": "1",
        "SGLANG_QSA_QPF": "1",
        "SGLANG_QSA_QPF_SRC_DIR": "/tmp/sglang-qsa-qpf",
        "SGLANG_QSA_SPLIT_TOPK": "1",
        "SGLANG_QWEN_MOE_FUSED_FINALIZE_GATE": "1",
        "SGLANG_QWEN_MOE_FUSED_FINALIZE_GATE_MAX_TOKENS": "16384",
        "SGLANG_QWEN_MOE_NVFP4_PREQUANT_OVERLAP": "1",
    }),
    # PD workers (prefill and DP-attention decode).
    ((_PREFILL, _DP, _DP_SMALL,), {
        "SGLANG_GC_FREEZE_INTERVAL_S": "1",
        "SGLANG_Q38_DRAFT_EXTEND_LAST_ROW": "1",
        "SGLANG_Q38_GATE_EARLY_PDL": "1",
        "SGLANG_Q38_HC_PDL_CHAIN": "1",
        "SGLANG_Q38_MOE_TILE32_ROWS": "768:1024",
    }),
    # DP-attention decode: Lamport DP collectives, packed MoE gather, HC folds, head shard, TRT QSA kernels.
    ((_DP, _DP_SMALL,), {
        "SGLANG_Q38_DP_LAMPORT": "1",
        "SGLANG_Q38_DP_OWNER_TOPK": "1",
        "SGLANG_Q38_DP_PACKED_GATHER": "1",
        "SGLANG_Q38_DP_PACKED_GATHER_MAX_ROWS": "208",
        "SGLANG_Q38_DP_RS_FINALIZE": "1",
        "SGLANG_Q38_DP_RS_FINALIZE_FIT": "1",
        "SGLANG_Q38_DP_RS_FINALIZE_SPLIT": "1",
        "SGLANG_Q38_DP_RS_INJECT": "1",
        "SGLANG_Q38_DP_RS_INJECT_LOGIT": "1",
        "SGLANG_Q38_HC_ATTN_TP_GATE": "1",
        "SGLANG_Q38_HC_INJECT_NORM": "1",
        "SGLANG_Q38_HC_INJECT_NORM_ANY_A2A": "1",
        "SGLANG_Q38_HC_OUT_PROJ_FOLD": "1",
        "SGLANG_Q38_HC_TC_FIRST": "1",
        "SGLANG_Q38_HC_UP_GATE_MEAN": "trt",
        "SGLANG_Q38_HEAD_SHARD": "1",
        "SGLANG_Q38_HEAD_SHARD_K": "20",
        "SGLANG_Q38_HEAD_SHARD_MERGE": "1",
        "SGLANG_Q38_HEAD_SHARD_OVER_PINS": "1",
        "SGLANG_Q38_HEAD_SHARD_PEER": "1",
        "SGLANG_Q38_HEAD_SHARD_TOPK1": "1",
        "SGLANG_Q38_INJECT_PDL_TRIGGER": "1",
        "SGLANG_Q38_MID_ROWS_GEMM": "1",
        "SGLANG_Q38_MID_ROWS_INPROJ_MAX_ROWS": "256",
        "SGLANG_Q38_MOE_DEFAULT_TACTIC": "fp8_block:1024",
        "SGLANG_Q38_QSA_DENSE16_SCORER": "1",
        "SGLANG_Q38_QSA_GROUP_ATTN_TP": "1",
        "SGLANG_Q38_QSA_K21_MIN_REQUESTS": "3",
        "SGLANG_Q38_QSA_TRT_DECODE_TOPK": "1",
        "SGLANG_Q38_QSA_TRT_VERIFY": "1",
        "SGLANG_Q38_QSA_TRT_VERIFY_GLUE": "1",
        "SGLANG_Q38_QSA_VERIFY_SCORE_ROWS4": "1",
        "SGLANG_Q38_QSA_VERIFY_SCORE_ROWS4_EARLY": "0",
        "SGLANG_Q38_ROUTER_NOPDL_MIN_M": "128",
        "SGLANG_Q38_SHARED_EXPERT_FOLD": "1",
    }),
    # DP-attention decode above 16 running requests per rank.
    ((_DP,), {
        "SGLANG_Q38_HC_INJECT_NORM_MIN_ROWS": "12",
        "SGLANG_Q38_HC_OUT_PROJ_FOLD_ROWS": "17:128",
    }),
    # DP-attention decode with at most 16 running requests per rank.
    ((_DP_SMALL,), {
        "SGLANG_Q38_DP_START_CONST": "1",
        "SGLANG_Q38_DRAFT_EXTEND_NO_GRAPH_INPUTS": "1",
        "SGLANG_Q38_DRAFT_GLUE": "1",
        "SGLANG_Q38_GDN_VERIFY_CONV_EPILOGUE": "1",
        "SGLANG_Q38_HC_INJECT_NORM_MIN_ROWS": "5",
        "SGLANG_Q38_HC_OUT_PROJ_FOLD_ROWS": "12:128",
        "SGLANG_Q38_HC_QSA_FOLD": "1",
        "SGLANG_Q38_HC_TM64": "1",
        "SGLANG_Q38_HC_UP_GATE_RELEASE": "1",
        "SGLANG_Q38_HEAD_GEMM_FOLD": "1",
        "SGLANG_Q38_LOAD_FAST": "1",
        "SGLANG_Q38_LOAD_KEY_FILTER": "1",
        "SGLANG_Q38_LOAD_SLAB": "1",
        "SGLANG_Q38_MID_ROWS_OUT_MIN_ROWS": "12",
        "SGLANG_Q38_MID_ROWS_ROUTER": "1",
        "SGLANG_Q38_MOE_LOWM_FC2": "1",
        "SGLANG_Q38_MOE_ROUTE_FRONT_EP_TILES": "1",
        "SGLANG_Q38_MOE_ROUTE_FRONT_ROWS": "32,64,96,128,160,192,224,256,288,320,352,384,416,448,480,512,544,576",
        "SGLANG_Q38_MOE_ROUTE_FRONT_SMALL_ROWS": "32,64,96,128,160,192,224,256,288,320,352,384,416,448,480,512,544,576",
        "SGLANG_Q38_MOE_ROUTE_FRONT_SMALL_TACTICS": "32:8:67,64:8:77,96:8:80,128:16:66,160:32:102,192:16:94,224:16:67,256:32:107,288:16:92,320:16:76,352:16:72,384:16:67,416:64:14,448:64:14,480:64:14,512:64:14,544:32:294,576:32:317",
        "SGLANG_Q38_MOE_ROUTE_FRONT_TACTICS": "32:8:67,64:8:77,96:8:80,128:16:66,160:32:102,192:16:94,224:16:67,256:32:107,288:16:92,320:16:76,352:16:72,384:16:67,416:64:14,448:64:14,480:64:14,512:64:14,544:32:294,576:32:317",
        "SGLANG_Q38_QSA_BLOCK_TABLE_CACHE": "1",
        "SGLANG_Q38_QSA_DRAFT_EXTEND_GLUE": "1",
        "SGLANG_Q38_QSA_K21_DRAFT_EXTEND": "1",
        "SGLANG_Q38_QSA_K21_PDL": "1",
        "SGLANG_Q38_QSA_KV_CAST_IN_PREPARE": "1",
        "SGLANG_Q38_QSA_TRT_PROLOGUE": "1",
        "SGLANG_Q38_QSA_TRT_SPLITK_GQA": "1",
        "SGLANG_Q38_QSA_TRT_VERIFY_TOPK": "1",
        "SGLANG_Q38_SHARED_EXPERT_FIRST": "1",
        "SGLANG_Q38_SPEC_FEWER_LAUNCHES": "1",
        "SGLANG_Q38_SPEC_FUSED_STASH": "1",
        "SGLANG_Q38_SPEC_GLUE": "1",
        "SGLANG_Q38_SPEC_SCALAR_CACHE": "1",
    }),
    # Aggregated single GPU.
    ((_TP1,), {
        "SGLANG_HICACHE_COMPRESS": "kv,idx",
        "SGLANG_HICACHE_COMPRESS_DEC_CTAS": "64",
        "SGLANG_HICACHE_COMPRESS_TABLES": "runtime",
        "SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT": "1",
        "SGLANG_OPT_MAMBA_HOST_ONLY_CONCURRENT_FETCH": "1",
    }),
)


# Rubin TP/EP decode: these win over the GB300 values of the same names. The Rubin TEP decode kernels
# that need no switch are gated in code (dp_attention.is_sm107_tep).
# Rubin TEP at --max-running-requests 1 only: RB engages on rows-4 verify alone and its copies cost ~64.5 GiB/GPU of KV.
_RUBIN_TP_C1_DEFAULTS = {
    # Rank-balanced MoE: every EP rank holds all 512 experts and runs a quarter of each verify step's routed union
    # (same bits as EP). 0 turns it off.
    "SGLANG_Q38_MOE_RB": "1",
    # Fold-score (FG) launches the block top-k after its PDL wait, not at entry (same ids). 0 turns it off.
    "SGLANG_QSA_FG_LATE_TRIGGER": "1",
}

_RUBIN_TP_DEFAULTS = {
    "SGLANG_BF16_GEMM_PIN_FILE": "qwen38next_bf16_vr200_gemm_pins.json.py",
    # Greedy-draft fast paths stay off: rejection sampling needs the draft probabilities.
    "SGLANG_GREEDY_DRAFT_FASTPATH": "0",
    # The draft fast paths that also serve rejection sampling: sharded draft sampler (SDS), extend top-1 graph,
    # merged extend + draft graph, G3 fold, RS-mode graph coverage. Same draft tokens as the stock path when RS is off.
    "SGLANG_Q10_SDS": "1",
    "SGLANG_SPEC_ROW_ARGMAX": "0",
    # The forced-acceptance pre-draw runs only under synthetic acceptance (SIMULATE_ACC_LEN > 0), so it could only
    # help the synthetic measurement mode; the GB300 _TP set turns it on.
    "SGLANG_PERFLL_HOST_SIM_PREDRAW": "0",
    "SGLANG_ENABLE_GDN_PREFILL_SPARSE_CHECKPOINTS": "0",
    # The GB300 _TP set turns the SM107 small-M BF16 route pack on. Rubin TEP was measured without it (the route
    # module refused FlashInfer's split-K source), so it stays off; the non-bitwise classes are not checked here.
    "SGLANG_ENABLE_SM107_BF16_SMALLM_ROUTES": "0",
    "SGLANG_ENABLE_SM107_SHARED_EXPERT_FUSED_ACT": "0",
    "SGLANG_ENABLE_SM107_BF16_SMALLM_NONBITWISE_ROUTES": "0",
    "SGLANG_ENABLE_SM107_BF16_SMALLM_NONBITWISE_LOWM_ROUTES": "0",
    "SGLANG_Q38_DRAFT_EXTEND_LAST_ROW": "1",
    "SGLANG_Q38_GATE_EARLY_PDL": "1",
    "SGLANG_Q38_QSA_K21_DRAFT_EXTEND": "1",
    "SGLANG_Q38_SPEC_GLUE": "1",
    "SGLANG_Q38_SPEC_SCALAR_CACHE": "1",
    "SGLANG_Q38_LMHEAD_WSK": "1",
    "SGLANG_Q38_LMHEAD_WSK_LD": "1",
    "SGLANG_Q38_CTX_ALL_GPUS": "1",
    "SGLANG_TRTLLM_MOE_SM107_PDL_EP": "1",
    # Fused verify sampling K1 on a 4-row tile with the gathered keys kept in registers (same bits as the served K1).
    "SGLANG_TSEL4_K1SLIM": "NGLA",
    # Post-verify graph inputs staged during the verify forward (same copies, earlier; undone if the key changes).
    "SGLANG_TSEL2_PRESTAGE": "1",
    # HC up' gate tail: fast-form store first, served redo only in a warp with an out-of-range sigmoid (same bits).
    "SGLANG_HCX5_UT": "132",
    # QSA block top-k with a one-round SBI selection (same ids as the served SBI).
    "SGLANG_SBI1R": "1",
    # Stock's padded PLE extend conv OOMs TEP4 B128 prefill (17 seqs to a 14656-token longest: 4.75 GiB x3);
    # the fused conv is stock's bytes and needs only the [T, C] rows.
    "SGLANG_PLE_FUSED_EXTEND_CONV": "1",
    "SGLANG_PLE_FUSED_EXTEND_CONV_CUDNN_SHAPES": "1",
}


# Rubin prefill kernels of the measured V2.1 stack: the T c256 agg server (_TP1) and the PD prefill servers
# (_PREFILL). Each is bit-identical to the stock prefill path except BF16_COMBINE (BF16 combine, agentx.md Q11).
_RUBIN_PREFILL_STACK = {
    # FP8D prefill GEMMs (with SGLANG_Q38_FP8D=1): grouped tile raster and per-N PrimsTS tactic pins.
    "SGLANG_Q38_FP8G_GROUP_M": "1",
    "SGLANG_Q38_FP8T": "16384=2,2,256,128,6,4,1,c;13312=2,2,256,128,6,4,1,c;2560=2,2,256,128,6,4,1,c",
    # GDN prefill: gnorm + FP8D quant in one kernel; conv strip v3 (with SGLANG_GDN_PREFILL_CONV_V2=l2).
    "SGLANG_Q38_GDNP_NORM_QUANT": "1",
    "SGLANG_GDN_PREFILL_CONV_V3": "1",
    # HC: K18 for the unprepared reads (first layer, after a PLE add) at >= SGLANG_HC_RSTD_PREFILL_MIN_ROWS rows.
    "SGLANG_Q38_HC_RSTD_READ": "1",
    # Prefill MoE: 256-row sort with GEMM1 and GEMM2 2-CTA (>= 16384 rows), GEMM2 early index, two C stages,
    # 4 store warps, and the BF16 combine (shared gate folded into the shared SwiGLU) on the BF16 reduce path.
    "SGLANG_Q38_MOE_PREFILL_T256": "2",
    "SGLANG_Q38_MOE_PREFILL_FC2_NB": "1",
    "SGLANG_Q38_MOE_PREFILL_FC2_EIDX": "1",
    "SGLANG_Q38_MOE_PREFILL_FC2_C2": "1",
    "SGLANG_Q38_MOE_PREFILL_FC2_SW": "4",
    "SGLANG_Q38_MOE_PREFILL_BF16_COMBINE": "2",
    "SGLANG_Q38_MOE_PREFILL_BF16_SW": "2",
    # QSA prefill: gate read in place, warp q_prep, one cast write for the FP8 KV store, gate + o_proj FP8D quant in
    # one kernel, K57 union build from the select's block ids with the expand deferred.
    "SGLANG_Q38_QK_GATE_INPLACE": "1",
    "SGLANG_Q38_QPREP_WARP": "1",
    "SGLANG_Q38_PREFILL_KV_CASTSTORE": "1",
    "SGLANG_Q38_GATE_QUANT": "1",
    "SGLANG_Q38_UNION_BLOCKS": "1",
    "SGLANG_Q38_UNION_DEFER_EXPAND": "1",
    # QSA K19 select: batched append + grouped select loads, N2 skip, cfg 32,4,4 from 32K rows, and K19 for batches
    # whose longest row sees up to 98304 blocks (393,216 tokens; past the stock 49152 the whole batch runs N2).
    "SGLANG_QSA_K19_APPEND": "4",
    "SGLANG_QSA_K19_FBSKIP": "1",
    "SGLANG_QSA_K19_WIDE_MIN_ROWS": "32768",
    "SGLANG_QSA_K19_MAX_CAPACITY": "98304",
    # HiCache Mamba backup: 32 copy blocks per backup (stock 2).
    "SGLANG_HICACHE_MAMBA_BACKUP_BLOCK_QUOTA": "32",
}

# Rubin aggregated single-GPU server (_TP1): the values of the measured c256 throughput deployment. The
# recipe keeps only host-specific and lossy settings (NUMA binding, host-tier sizes, the prebuilt TreeCore, FP8D).
_RUBIN_TP1_MOE_TACTIC_PIN_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "layers", "moe", "tactic_pins", "qwen38next_nvfp4_vr200_moe.json.py",
)
_RUBIN_TP1_DEFAULTS = {
    "FLASHINFER_ROUTING_FORCE_BLOCK_PER_TOKEN": "0",
    "FLASHINFER_TOPK_ALGO": "filtered",
    "Q38_GDN_FRONT": "1",
    "Q38_GDN_PDL": "1",
    "SGLANG_BF16_GEMM_PIN_FILE": "qwen38next_bf16_vr200_gemm_pins.json.py",
    "SGLANG_CAUSAL_CONV1D_FWD_CONFIG": "8,256,2,2",
    "SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH": "1",
    "SGLANG_ENABLE_GDN_PREFILL_CP_SPLIT": "1",
    "SGLANG_ENABLE_GDN_PREFILL_FUSED_STATE_COPY": "1",
    "SGLANG_ENABLE_GDN_PREFILL_FUSED_TRACK": "1",
    "SGLANG_ENABLE_GDN_PREFILL_SPARSE_CHECKPOINTS": "1",
    "SGLANG_ENABLE_GDN_UCACHE_FLUSH_FIRST": "1",
    "SGLANG_ENABLE_GDN_UCACHE_FP16_KEY_RING": "1",
    "SGLANG_ENABLE_GDN_UCACHE_FRONT": "1",
    "SGLANG_ENABLE_GDN_UCACHE_FUSED_NORM": "1",
    "SGLANG_ENABLE_GDN_UCACHE_PDL": "1",
    "SGLANG_ENABLE_GDN_UCACHE_REQUEST_RINGS": "1",
    "SGLANG_ENABLE_GDN_UCACHE_STRIDED_QKV": "1",
    "SGLANG_ENABLE_GDN_VERIFY_CONV_RETILE": "1",
    "SGLANG_ENABLE_GDN_VERIFY_NORM_RETILE": "1",
    "SGLANG_ENABLE_MROPE_TEXT_DEVICE_POSITIONS": "1",
    "SGLANG_ENABLE_POST_VERIFY_LATE_JOIN": "1",
    "SGLANG_ENABLE_Q38_FUSED_ROUTING": "1",
    "SGLANG_ENABLE_Q38_PLE_VERIFY_PREPARE_BATCHED": "1",
    "SGLANG_ENABLE_QSA_DRAFT_EXTEND_UNION": "1",
    "SGLANG_ENABLE_QSA_GROUPED4_DRAFT_EXTEND": "1",
    "SGLANG_ENABLE_QSA_GROUPED4_VERIFY": "1",
    "SGLANG_ENABLE_QSA_GROUPED4_VERIFY_CHAIN": "1",
    "SGLANG_ENABLE_QSA_MTP_CAPTURE_BATCHED": "1",
    "SGLANG_ENABLE_QSA_MTP_LOOKUP_BATCHED": "1",
    "SGLANG_ENABLE_QSA_PREFILL_FAST_SELECT": "1",
    "SGLANG_ENABLE_QSA_PREFILL_HOST_PATH": "1",
    "SGLANG_ENABLE_QSA_PREFILL_SCALE_FOLD": "1",
    "SGLANG_ENABLE_QSA_TMA_PREFILL": "1",
    "SGLANG_ENABLE_QSA_UNION_PREFILL": "1",
    "SGLANG_ENABLE_QWEN_MOE_PREFILL_AUTOTUNE": "1",
    "SGLANG_FLASHINFER_TACTIC_PIN_FILE": _RUBIN_TP1_MOE_TACTIC_PIN_FILE,
    "SGLANG_FORWARD_HELPER_STREAM_PRIORITY": "-1",
    "SGLANG_FUSED_QK_NORM_ROPE_ROWS": "1",
    "SGLANG_GDN_CP_K9": "1",
    "SGLANG_GDN_PREFILL_ALPHA_FUSED": "1",
    "SGLANG_GDN_PREFILL_CONV_RETILE": "1",
    "SGLANG_GDN_PREFILL_CONV_V2": "l2",
    "SGLANG_GDN_PREFILL_GNORM_CUDA": "1",
    "SGLANG_GDN_PREFILL_SM107": "1",
    "SGLANG_GDN_PREFILL_SYNC_FREE_METADATA": "1",
    "SGLANG_GDN_TILED_COMMIT": "1",
    "SGLANG_HC_BOUNDARY_K37": "3114",
    "SGLANG_HC_BOUNDARY_KS_MAX_ROWS": "384",
    "SGLANG_HC_BOUNDARY_KS_V4": "10",
    "SGLANG_HC_FUSED_FIRST_MIN_ROWS": "1024",
    "SGLANG_HC_MIX_SPLITK_MAX_ROWS": "512",
    "SGLANG_HC_RSTD_PREFILL_MIN_ROWS": "1024",
    "SGLANG_HICACHE_BATCH_COPY_THRESHOLD": "4096",
    "SGLANG_HICACHE_BLOCK_QUOTA": "8",
    "SGLANG_HICACHE_COMPRESS": "kv,idx",
    "SGLANG_HICACHE_COMPRESS_TABLES": "runtime",
    "SGLANG_HICACHE_GROUPED_DEVICE_FREES": "1",
    "SGLANG_HICACHE_HOST_MEMORY_RESERVE_GB": "5",
    "SGLANG_HICACHE_LOAD_BACK_DEVICE_ORDERED": "1",
    "SGLANG_HICACHE_LOAD_BLOCK_QUOTA": "8",
    "SGLANG_HICACHE_MAMBA_LOAD_BLOCK_QUOTA": "8",
    "SGLANG_HICACHE_MAMBA_SLOT_STATE_ASYNC": "1",
    "SGLANG_HICACHE_SUBAGENT_HOST_EVICT_FIRST": "1",
    "SGLANG_HICACHE_WRITE_BACK_BATCHED_EVICTION": "1",
    "SGLANG_HICACHE_WRITE_BACK_DEVICE_ORDERED": "1",
    "SGLANG_HICACHE_WRITE_BACK_RELEASE_FENCE": "1",
    "SGLANG_K14_DRAFT_EXTEND_PRUNE": "1",
    "SGLANG_K14_DRAFT_EXTEND_SELECT_ATTN": "1",
    "SGLANG_K14_MTP_POOL_DECODE": "1",
    "SGLANG_K39_MOE_DIE_LOCAL": "1",
    "SGLANG_K46_EXPAND": "1",
    "SGLANG_K46_MTP_FP8_TACTIC": "128,7",
    "SGLANG_K46_PLE_TAIL": "1",
    "SGLANG_K46_QSA_ROPE_NOSYNC": "1",
    "SGLANG_OPT_HICACHE_PINNED_INDEX_H2D": "1",
    "SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT": "1",
    "SGLANG_OPT_MAMBA_HOST_ONLY_CONCURRENT_FETCH": "1",
    "SGLANG_PLB_STREAM_PRIORITY": "-1",
    "SGLANG_PLE_COMPRESS": "1",
    "SGLANG_PLE_COMPRESS_WARPS": "8",
    "SGLANG_PLE_FUSED_EXTEND_CONV": "1",
    "SGLANG_PLE_FUSED_EXTEND_CONV_CUDNN_SHAPES": "1",
    "SGLANG_PLE_FUSED_VERIFY_CONV": "1",
    "SGLANG_PLE_GATHER_PROGRAMS": "64",
    "SGLANG_PLE_GATHER_ROWS": "32",
    "SGLANG_PLE_PINNED_HUGEPAGE": "1",
    "SGLANG_PLE_PREFILL_FUSED_GATE": "1",
    "SGLANG_POST_VERIFY_MAX_GRAPH_KEYS": "512",
    "SGLANG_Q35MF_EDGE_SPARSE_VERIFY_SAMPLING": "1",
    "SGLANG_Q38C_EXTEND_FASTPATH": "1",
    "SGLANG_Q38C_LOOKUP_NATIVE": "1",
    "SGLANG_Q38C_ROUTER_K4": "1",
    "SGLANG_Q38_FUSED_ROUTING_MAX_ROWS": "512",
    "SGLANG_Q38_ROUTING_WIDE_MIN_ROWS": "257",
    "SGLANG_QSA_DECODE_CTAS_PER_ROW_LEVELS": "1,256",
    "SGLANG_QSA_FP8_POOL_VERIFY": "1",
    "SGLANG_QSA_FP8_POOL_VERIFY_MAX_ROWS": "1024",
    "SGLANG_QSA_FP8_POOL_VERIFY_UNION_WARPS": "16",
    "SGLANG_QSA_FP8_POOL_VERIFY_WS": "1",
    "SGLANG_QSA_FP8_POOL_VERIFY_WS_PDL": "1",
    "SGLANG_QSA_FP8_POOL_VERIFY_WS_SPLITS": "2",
    "SGLANG_QSA_FUSED_FP8_KV_WRITE": "1",
    "SGLANG_QSA_GROUPED4_VERIFY_CHAIN_CTAS": "128",
    "SGLANG_QSA_GROUPED4_VERIFY_CTAS": "256",
    "SGLANG_QSA_GROUPED4_VERIFY_PIPELINE_STAGES": "2",
    "SGLANG_QSA_GROUPED_SCORE_MAX_REQUESTS": "256",
    "SGLANG_QSA_K10_FP8_CHAIN_CTAS": "64",
    "SGLANG_QSA_K10_FP8_FAST": "1",
    "SGLANG_QSA_K19_FLOOR_SELECT": "1",
    "SGLANG_QSA_K21B_WS_RESCALE_LOG2": "64",
    "SGLANG_QSA_K21_TOPK_ZERO_STARTS": "1",
    "SGLANG_QSA_K21_VSCORE": "1",
    "SGLANG_QSA_K21_VSCORE_PERSIST": "1",
    "SGLANG_QSA_K21_VSCORE_STAGES": "6",
    "SGLANG_QSA_K38_FB": "1",
    "SGLANG_QSA_K38_FB_COMPACT": "1",
    "SGLANG_QSA_K6B_UNION_BM": "1",
    "SGLANG_QSA_K6C_WS4": "1",
    "SGLANG_QSA_K6_VERIFY_TOPK_WIDE": "onepass",
    "SGLANG_QSA_K6_WS_SPLITS_BY_REQ": "0:2,54:3,71:1,107:2,140:1",
    "SGLANG_QSA_PREFILL_FAST_SELECT_TOPK": "onepass",
    "SGLANG_QSA_PREFILL_FAST_SELECT_WIDE_LOGITS_MB": "1024",
    "SGLANG_QSA_PREFILL_PACK_MAX_MB": "2048",
    "SGLANG_QSA_PREFILL_PACK_ROWS": "1",
    "SGLANG_QSA_PREFILL_SCORER_TC": "1",
    "SGLANG_QSA_PREFILL_STREAM_TOPK": "1",
    "SGLANG_QSA_PREFILL_TOPK_BRIDGE_DIRECT": "1",
    "SGLANG_QSA_SPLIT_TOPK": "0",
    "SGLANG_QSA_UNION_PREFILL_OUT_ALIAS": "1",
    "SGLANG_QSA_UNION_PREFILL_RESCALE_LOG2": "64",
    "SGLANG_QSA_UNION_PREFILL_ROWTILE": "1",
    "SGLANG_QSA_VERIFY_TOPK": "sampled",
    "SGLANG_QWEN_MOE_FUSED_FINALIZE_GATE_MAX_TOKENS": "16384",
    "SGLANG_QWEN_MOE_PREFILL_CUTE_TRTLLM": "1",
    "SGLANG_QWEN_MOE_SHARED_NO_CLONE": "1",
    "SGLANG_S11_WRITE_BACK_INDEX_STREAM": "1",
    "SGLANG_S12_SUBAGENT_IDLE_MARK_S": "30",
    "SGLANG_S6_SUBAGENT_FIRST_PROMPT_MAX": "32768",
    "SGLANG_S8_CHUNK_PAGE_ALIGN": "1",
    "SGLANG_S8_MAMBA_SNAPSHOT_D2H": "1",
    "SGLANG_S8_MAMBA_SNAPSHOT_FUSED": "1",
    "SGLANG_SPEC_ROW_ARGMAX": "0",
    "SGLANG_X_HC_EXTEND_MIN_ROWS": "33",
    **_RUBIN_PREFILL_STACK,
}

# Rubin PD prefill (_PREFILL, TP1 under prefill_complete) and DP-attention decode (_DP, DEP4 at 64 requests per
# rank): the values of the measured C940 / C680 / C375 PD deployments. The recipes keep only host-specific,
# transport and lossy settings (NUMA binding, host-tier sizes, Mooncake / L3 provisioning, the TreeCore, FP8D).
# _PREFILL also turns on the PD serving paths that are off in code: RB3 (a parked prefill's KV send leaves from the
# bootstrap thread), the victim-scoped write-back fence, and the 64K-chunk PLE conv envelope.
_TACTIC_PIN_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "layers", "moe", "tactic_pins", "nvl72"
)
_RUBIN_PREFILL_MOE_TACTIC_PIN_FILE = os.path.join(_TACTIC_PIN_DIR, "pd-prefill-moe-p32k.json.py")
_RUBIN_DP_MOE_TACTIC_PIN_FILE = os.path.join(_TACTIC_PIN_DIR, "dep4-decode-moe-inproj.json.py")
_RUBIN_PREFILL_DEFAULTS = {
    "FLASHINFER_ROUTING_FORCE_BLOCK_PER_TOKEN": "0",
    "FLASHINFER_TOPK_ALGO": "filtered",
    "SGLANG_BF16_GEMM_PIN_FILE": "qwen38next_bf16_vr200_gemm_pins.json.py",
    "SGLANG_CAUSAL_CONV1D_FWD_CONFIG": "8,256,2,2",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "100000",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "100000",
    "SGLANG_ENABLE_GDN_PREFILL_CP_SPLIT": "1",
    "SGLANG_ENABLE_GDN_PREFILL_FUSED_STATE_COPY": "1",
    "SGLANG_ENABLE_GDN_PREFILL_FUSED_TRACK": "1",
    "SGLANG_ENABLE_GDN_PREFILL_SPARSE_CHECKPOINTS": "1",
    "SGLANG_ENABLE_GDN_UCACHE_PD": "1",
    "SGLANG_ENABLE_MROPE_TEXT_DEVICE_POSITIONS": "1",
    "SGLANG_ENABLE_QSA_PREFILL_FAST_SELECT": "1",
    "SGLANG_ENABLE_QSA_PREFILL_HOST_PATH": "1",
    "SGLANG_ENABLE_QSA_PREFILL_SCALE_FOLD": "1",
    "SGLANG_ENABLE_QSA_TMA_PREFILL": "1",
    "SGLANG_ENABLE_QSA_UNION_PREFILL": "1",
    "SGLANG_ENABLE_QWEN_MOE_PREFILL_AUTOTUNE": "1",
    "SGLANG_FLASHINFER_TACTIC_PIN_FILE": _RUBIN_PREFILL_MOE_TACTIC_PIN_FILE,
    "SGLANG_FUSED_QK_NORM_ROPE_ROWS": "1",
    "SGLANG_GDN_CP_K9": "1",
    "SGLANG_GDN_PREFILL_ALPHA_FUSED": "1",
    "SGLANG_GDN_PREFILL_CONV_RETILE": "1",
    "SGLANG_GDN_PREFILL_CONV_V2": "l2",
    "SGLANG_GDN_PREFILL_GNORM_CUDA": "1",
    "SGLANG_GDN_PREFILL_SM107": "1",
    "SGLANG_GDN_PREFILL_SYNC_FREE_METADATA": "1",
    "SGLANG_HC_FUSED_FIRST_MIN_ROWS": "1024",
    "SGLANG_HC_MIX_SPLITK_MAX_ROWS": "512",
    "SGLANG_HC_RSTD_PREFILL_MIN_ROWS": "1024",
    "SGLANG_HICACHE_BATCH_COPY_THRESHOLD": "4096",
    "SGLANG_HICACHE_BLOCK_QUOTA": "8",
    "SGLANG_HICACHE_GROUPED_DEVICE_FREES": "1",
    "SGLANG_HICACHE_LOAD_BACK_DEVICE_ORDERED": "1",
    "SGLANG_HICACHE_LOAD_BLOCK_QUOTA": "8",
    "SGLANG_HICACHE_MAMBA_LOAD_BLOCK_QUOTA": "8",
    "SGLANG_HICACHE_MAMBA_SLOT_STATE_ASYNC": "1",
    "SGLANG_HICACHE_SUBAGENT_HOST_EVICT_FIRST": "1",
    "SGLANG_HICACHE_WRITE_BACK_BATCHED_EVICTION": "1",
    "SGLANG_HICACHE_WRITE_BACK_DEVICE_ORDERED": "1",
    "SGLANG_HICACHE_WRITE_BACK_RELEASE_FENCE": "1",
    "SGLANG_HICACHE_WRITE_BACK_VICTIM_FENCE": "1",
    "SGLANG_K46_EXPAND": "1",
    "SGLANG_K46_PLE_TAIL": "1",
    "SGLANG_K46_QSA_ROPE_NOSYNC": "1",
    "SGLANG_OPT_HICACHE_PINNED_INDEX_H2D": "1",
    "SGLANG_PERFPF_SPF_AGE_CAP": "1",
    "SGLANG_PERFPF_SPF_AGE_ROUNDS": "48",
    "SGLANG_PERFPF_SPF_CHUNK_MIN_PCT": "50",
    "SGLANG_PERFPF_TRANSFER_SHARD_BY_ROOM": "1",
    "SGLANG_PLE_COMPRESS": "1",
    "SGLANG_PLE_COMPRESS_WARPS": "8",
    "SGLANG_PLE_FUSED_EXTEND_CONV": "1",
    "SGLANG_PLE_FUSED_EXTEND_CONV_CUDNN_SHAPES": "1",
    "SGLANG_PLE_FUSED_EXTEND_CONV_CUDNN_SHAPES_MAX_ROW": "65536",
    "SGLANG_PLE_GATHER_PROGRAMS": "64",
    "SGLANG_PLE_GATHER_ROWS": "32",
    "SGLANG_PLE_PINNED_HUGEPAGE": "1",
    "SGLANG_PLE_PREFILL_FUSED_GATE": "1",
    "SGLANG_Q35MF_EDGE_SPARSE_VERIFY_SAMPLING": "1",
    "SGLANG_Q38C_EXTEND_FASTPATH": "1",
    "SGLANG_Q38C_MK_QSA": "0",
    "SGLANG_Q38C_ROUTER_K4": "1",
    "SGLANG_Q38C_ROUTER_WIDE": "0",
    "SGLANG_Q38_RB3": "1",
    "SGLANG_QSA_FP8_POOL_VERIFY": "1",
    "SGLANG_QSA_GROUPED4_VERIFY_CHAIN_CTAS": "128",
    "SGLANG_QSA_GROUPED4_VERIFY_PIPELINE_STAGES": "2",
    "SGLANG_QSA_K10_FP8_FAST": "1",
    "SGLANG_QSA_K19_FLOOR_SELECT": "1",
    "SGLANG_QSA_K38_FB": "1",
    "SGLANG_QSA_K38_FB_COMPACT": "1",
    "SGLANG_QSA_PREFILL_FAST_SELECT_TOPK": "onepass",
    "SGLANG_QSA_PREFILL_FAST_SELECT_WIDE_LOGITS_MB": "1024",
    "SGLANG_QSA_PREFILL_PACK_MAX_MB": "2048",
    "SGLANG_QSA_PREFILL_PACK_ROWS": "1",
    "SGLANG_QSA_PREFILL_SCORER_TC": "1",
    "SGLANG_QSA_PREFILL_STREAM_TOPK": "1",
    "SGLANG_QSA_PREFILL_TOPK_BRIDGE_DIRECT": "1",
    "SGLANG_QSA_UNION_PREFILL_OUT_ALIAS": "1",
    "SGLANG_QSA_UNION_PREFILL_RESCALE_LOG2": "64",
    "SGLANG_QSA_UNION_PREFILL_ROWTILE": "1",
    "SGLANG_QWEN_MOE_FUSED_FINALIZE_GATE_MAX_TOKENS": "32768",
    "SGLANG_QWEN_MOE_PREFILL_CUTE_RUBIN": "0",
    "SGLANG_QWEN_MOE_PREFILL_CUTE_TRTLLM": "1",
    "SGLANG_QWEN_MOE_PREFILL_CUTE_TRTLLM_MIN_ROWS": "1",
    "SGLANG_QWEN_MOE_SHARED_NO_CLONE": "1",
    "SGLANG_S11_WRITE_BACK_INDEX_STREAM": "1",
    "SGLANG_S12_SUBAGENT_IDLE_MARK_S": "30",
    "SGLANG_S6_SUBAGENT_FIRST_PROMPT_MAX": "32768",
    "SGLANG_S8_CHUNK_PAGE_ALIGN": "1",
    "SGLANG_X_HC_EXTEND_MIN_ROWS": "33",
    # K19 wide sampling of the measured PD prefill renders (a denser floor sample at stride 24 / 32; same
    # selected set), then the V2.1 prefill kernel stack shared with _TP1.
    "SGLANG_QSA_K19_WIDE_SAMPLING": "24,2048;32,2048",
    # PLE layer of the measured PD prefill renders (the T server ran without them): conv + SiLU + K46 tail in one
    # pass, the weight scale as a scalar, the 3-wide n-gram cummax unrolled (all bitwise), and the key / query norm,
    # gate and conv norm in one kernel (gate sum order differs from torch's reduce, Q2).
    "SGLANG_Q38_PLE_CONV_TAIL": "1",
    "SGLANG_Q38_PLE_SCALE_SCALAR": "1",
    "SGLANG_Q38_PLE_SMALL_CUMMAX": "1",
    "SGLANG_Q38_PLE_GATE_CHAIN": "1",
    **_RUBIN_PREFILL_STACK,
}

# Rubin DP-attention decode (_DP, more than _SMALL_BATCH_PER_RANK running requests per rank): the decode servers of the
# measured PD points (DEP4: tp 4, attn-dp 4, ep 4, V2.3 stack). Q10: the greedy-only draft keys (DRAFT_BF16_TOP1) are
# not here and the greedy draft fast path stays off. The recipe keeps host, transfer and benchmark settings, except
# the two PD timeouts and the QPF source dir that the PD decode servers of C940 / C680 / C375 ran with.
# SGLANG_USE_ATTN_TP_NGRAM stays off: each rank pins its TP shard of the PLE table. A full per-rank table needs the
# node's shared /dev/shm copy, whose movable pages the GPU gather read back as all-ones (D crash, 12-18).
_RUBIN_DP_DEFAULTS = {
    "SGLANG_FLASHINFER_TACTIC_PIN_FILE": _RUBIN_DP_MOE_TACTIC_PIN_FILE,
    "FLASHINFER_ROUTING_FORCE_BLOCK_PER_TOKEN": "0",
    "FLASHINFER_TOPK_ALGO": "filtered",
    "Q38_GDN_FRONT": "1",
    "Q38_GDN_PDL": "1",
    "SGLANG_BF16_GEMM_PIN_FILE": "qwen38next_bf16_vr200_gemm_pins.json.py",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "100000",
    "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "100000",
    "SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH": "1",
    "SGLANG_ENABLE_GDN_UCACHE_FLUSH_FIRST": "0",
    "SGLANG_ENABLE_GDN_UCACHE_FP16_KEY_RING": "1",
    "SGLANG_ENABLE_GDN_UCACHE_FRONT": "1",
    "SGLANG_ENABLE_GDN_UCACHE_FUSED_CONV": "1",
    "SGLANG_ENABLE_GDN_UCACHE_FUSED_NORM": "1",
    "SGLANG_ENABLE_GDN_UCACHE_PD": "1",
    "SGLANG_ENABLE_GDN_UCACHE_PDL": "1",
    "SGLANG_ENABLE_GDN_UCACHE_REQUEST_RINGS": "1",
    "SGLANG_ENABLE_GDN_UCACHE_STRIDED_QKV": "1",
    "SGLANG_ENABLE_GDN_VERIFY_CONV_RETILE": "1",
    "SGLANG_ENABLE_GDN_VERIFY_NORM_RETILE": "1",
    "SGLANG_ENABLE_MROPE_TEXT_DEVICE_POSITIONS": "1",
    "SGLANG_ENABLE_PLE_STATE_INDEX_MASK": "1",
    "SGLANG_ENABLE_POST_VERIFY_LATE_JOIN": "1",
    "SGLANG_ENABLE_Q38_FUSED_ROUTING": "1",
    "SGLANG_ENABLE_Q38_PLE_VERIFY_PREPARE_BATCHED": "1",
    "SGLANG_ENABLE_QSA_DRAFT_EXTEND_UNION": "1",
    "SGLANG_ENABLE_QSA_GROUPED4_DRAFT_EXTEND": "1",
    "SGLANG_ENABLE_QSA_GROUPED4_VERIFY": "1",
    "SGLANG_ENABLE_QSA_GROUPED4_VERIFY_CHAIN": "1",
    "SGLANG_ENABLE_QSA_MTP_CAPTURE_BATCHED": "1",
    "SGLANG_ENABLE_QSA_MTP_LOOKUP_BATCHED": "1",
    "SGLANG_FORWARD_HELPER_STREAM_PRIORITY": "-1",
    "SGLANG_FUSED_QK_NORM_ROPE_ROWS": "1",
    "SGLANG_GC_FREEZE_INTERVAL_S": "1",
    "SGLANG_GDN_FUSED_VERIFY_GLUE": "0",
    "SGLANG_GDN_PREFILL_SYNC_FREE_METADATA": "1",
    "SGLANG_GDN_TILED_COMMIT": "1",
    "SGLANG_GDN_UCACHE_FUSED_CONV_MIN_BATCH": "24",
    "SGLANG_GDN_UCACHE_HPC1_MAX_WAVES": "1.85",
    "SGLANG_GDN_UCACHE_HPC1_MIN_BATCH": "24",
    "SGLANG_GREEDY_DRAFT_FASTPATH": "0",
    "SGLANG_HC_BOUNDARY_KS_MAX_ROWS": "320",
    "SGLANG_HC_FUSED_COMBINE_MAX_ROWS": "128",
    "SGLANG_HC_MIX_SPLITK_MAX_ROWS": "512",
    "SGLANG_K14_DRAFT_EXTEND_PRUNE": "1",
    "SGLANG_K14_DRAFT_EXTEND_SELECT_ATTN": "1",
    "SGLANG_K14_MTP_POOL_DECODE": "1",
    "SGLANG_K46_EXPAND": "1",
    "SGLANG_K46_MTP_FP8_TACTIC": "128,7",
    "SGLANG_K46_PLE_TAIL": "1",
    "SGLANG_K46_QSA_ROPE_NOSYNC": "1",
    "SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE": "0",
    "SGLANG_PERFLL_HOST_DECODE_ALLOC": "1",
    "SGLANG_PERFLL_HOST_ENV_FREEZE": "1",
    "SGLANG_PERFLL_HOST_FIELD_COPY": "1",
    "SGLANG_PERFLL_HOST_FILL_PLAN": "1",
    "SGLANG_PERFLL_HOST_GRAPH_INPUTS": "1",
    "SGLANG_PERFLL_HOST_INDEX_OPS": "1",
    "SGLANG_PERFLL_HOST_JIT_INDEX": "1",
    "SGLANG_PERFLL_HOST_OUT_POOL": "1",
    "SGLANG_PERFPF_SCHED_GC_FREEZE": "1",
    "SGLANG_PLB_STREAM_PRIORITY": "-1",
    "SGLANG_PLE_COMPRESS": "1",
    "SGLANG_PLE_COMPRESS_WARPS": "8",
    "SGLANG_PLE_FUSED_VERIFY_CONV": "1",
    "SGLANG_PLE_GATHER_PROGRAMS": "64",
    "SGLANG_PLE_GATHER_ROWS": "32",
    "SGLANG_PLE_PINNED_HUGEPAGE": "1",
    "SGLANG_POST_VERIFY_MAX_GRAPH_KEYS": "512",
    "SGLANG_Q35MF_BK_VEC_COPY": "1",
    "SGLANG_Q35MF_EDGE_SPARSE_VERIFY_SAMPLING": "1",
    "SGLANG_Q35MF_SPEC_RELAY_BYPASS": "1",
    "SGLANG_Q38C_EXTEND_FASTPATH": "1",
    "SGLANG_Q38C_LOOKUP_NATIVE": "1",
    "SGLANG_Q38C_MK_QSA": "0",
    "SGLANG_Q38C_ROUTER_K4": "1",
    "SGLANG_Q38C_ROUTER_WIDE": "0",
    "SGLANG_Q38C_TOPK_ZERO_START": "1",
    "SGLANG_Q38_D3_DEP": "1",
    "SGLANG_Q38_D3_DEP_MAX_ROWS": "1408",
    "SGLANG_Q38_DP_LAMPORT": "1",
    "SGLANG_Q38_DP_OWNER_TOPK": "1",
    "SGLANG_Q38_DP_PACKED_GATHER": "1",
    "SGLANG_Q38_DP_PACKED_GATHER_MAX_ROWS": "352",
    "SGLANG_Q38_DP_PACK_PDL": "1",
    "SGLANG_Q38_DP_PACK_PX": "1",
    "SGLANG_Q38_DP_RS_FINALIZE": "1",
    "SGLANG_Q38_DP_RS_FINALIZE_FIT": "1",
    "SGLANG_Q38_DP_RS_FINALIZE_SPLIT": "1",
    "SGLANG_Q38_DP_RS_FIN_HOIST": "1",
    "SGLANG_Q38_DP_RS_FIN_PUBFIRST": "1",
    "SGLANG_Q38_DP_RS_INJECT": "1",
    "SGLANG_Q38_DP_RS_INJECT_LOGIT": "1",
    "SGLANG_Q38_DP_START_CONST": "1",
    "SGLANG_Q38_DRAFT_ENTRY_CAT": "mm",
    "SGLANG_Q38_DRAFT_ENTRY_GATHER": "1",
    "SGLANG_Q38_DRAFT_EXTEND_LAST_ROW": "1",
    "SGLANG_Q38_DRAFT_EXTEND_NO_GRAPH_INPUTS": "1",
    "SGLANG_Q38_DRAFT_FP8_DFIN": "1",
    "SGLANG_Q38_DRAFT_GLUE": "1",
    "SGLANG_Q38_DRAFT_KV_DEFER": "1",
    "SGLANG_Q38_EAGER2_R1": "1",
    "SGLANG_Q38_EAGER2_R3": "1",
    "SGLANG_Q38_FRONT_FX": "1",
    "SGLANG_Q38_FUSED_ROUTING_MAX_ROWS": "512",
    "SGLANG_Q38_GATE_EARLY_PDL": "1",
    "SGLANG_Q38_GDN_CONV_EPI_FAST": "1",
    "SGLANG_Q38_GDN_VERIFY_CONV_EPILOGUE": "1",
    "SGLANG_Q38_GDN_VERIFY_CONV_EPI_ROWS": "17-64",
    "SGLANG_Q38_HC_ATTN_TP_GATE": "1",
    "SGLANG_Q38_HC_FOLD_EPI_PRE": "9",
    "SGLANG_Q38_HC_FOLD_L49R": "1",
    "SGLANG_Q38_HC_INJ2": "1",
    "SGLANG_Q38_HC_INJECT_NORM": "1",
    "SGLANG_Q38_HC_INJECT_NORM_ANY_A2A": "1",
    "SGLANG_Q38_HC_INJECT_NORM_MIN_ROWS": "12",
    "SGLANG_Q38_HC_K3": "1",
    "SGLANG_Q38_HC_MIDW": "1",
    "SGLANG_Q38_HC_MIDW_T64": "1",
    "SGLANG_Q38_HC_OUT_PROJ_FOLD": "1",
    "SGLANG_Q38_HC_OUT_PROJ_FOLD_ROWS": "17:64",
    "SGLANG_Q38_HC_PDL_CHAIN": "1",
    "SGLANG_Q38_HC_R1C_K1": "x2",
    "SGLANG_Q38_HC_R1C_K2": "cap",
    "SGLANG_Q38_HC_SS_PUSH_LANES": "4",
    "SGLANG_Q38_HC_SS_PUSH_TMA": "1",
    "SGLANG_Q38_HC_TC_FIRST": "1",
    "SGLANG_Q38_HC_TC_MAX_ROWS": "384",
    "SGLANG_Q38_HC_TM64": "1",
    "SGLANG_Q38_HC_TM64X2": "1",
    "SGLANG_Q38_HC_UP_GATE_MEAN": "trt",
    "SGLANG_Q38_HC_UP_SWAP": "1",
    "SGLANG_Q38_HC_UP_SWAP_SMEM_MIN": "232448",
    "SGLANG_Q38_HC_UP_SWAP_WCP_ROWS": "64",
    "SGLANG_Q38_HC_UP_W64": "1",
    "SGLANG_Q38_HEAD_SHARD_DIE_LOCAL": "1",
    "SGLANG_Q38_HEAD_SHARD_DRAFT": "1",
    "SGLANG_Q38_HEAD_SHARD_OVER_PINS": "1",
    "SGLANG_Q38_HEAD_SHARD_PEER": "1",
    "SGLANG_Q38_INJECT_PDL_TRIGGER": "1",
    "SGLANG_Q38_LMHEAD_DIE_LOCAL": "1",
    "SGLANG_Q38_LOGIT_TOPK": "1",
    "SGLANG_Q38_LOGIT_TOPK_V2": "1",
    "SGLANG_Q38_MG_TAIL": "1",
    "SGLANG_Q38_MID_ROWS_GEMM": "1",
    "SGLANG_Q38_MID_ROWS_INPROJ_DEEP": "1",
    "SGLANG_Q38_MID_ROWS_INPROJ_MAX_ROWS": "256",
    "SGLANG_Q38_MID_ROWS_OUT_80_STAGES": "8",
    "SGLANG_Q38_MID_ROWS_RING107": "2",
    "SGLANG_Q38_MID_ROWS_ROUTER_RT": "32",
    "SGLANG_Q38_MOE_ROUTE_FRONT_ROWS": "16,32,48,64,80,96,112,128,144,160,176,192,208,224,240,256,272,288,304,320,336,352,368,384,400,416,432,448,464,480,496,512,576,640,704,768,832,896,960,1024,1088,1152,1216,1280,1344,1408",
    "SGLANG_Q38_MOE_ROUTE_FRONT_TACTICS": "16:8:111,32:8:111,48:8:111,64:8:111,80:8:111,96:8:111,112:8:111,128:16:93,144:16:93,160:16:93,176:16:93,192:32:125,208:32:125,224:32:125,240:32:125,256:32:125,272:32:125,288:32:125,304:32:125,320:32:125,336:32:125,352:32:125,368:32:125,384:32:125,400:32:125,416:32:125,432:32:125,448:32:125,464:32:125,480:32:125,496:32:125,512:32:125,576:32:125,640:32:125,704:32:125,768:32:125,832:32:125,896:32:350,960:32:350,1024:32:350,1088:32:350,1152:32:350,1216:32:350,1280:32:350,1344:32:350,1408:32:350",
    "SGLANG_Q38_MOE_TILE32_ROWS": "192:1280",
    "SGLANG_Q38_MTP_LAMPORT_REGION": "1",
    "SGLANG_Q38_PLE_AB_SYMM": "1",
    "SGLANG_Q38_PLE_SHARED_DP_ROLE": "1",
    "SGLANG_Q38_QSAF_TRT_BLKSEL": "1",
    "SGLANG_Q38_QSAV4_TOPK": "1",
    "SGLANG_Q38_QSAV6_BM": "1",
    "SGLANG_Q38_QSA_BLOCK_TABLE_CACHE": "1",
    "SGLANG_Q38_QSA_DRAFT_EXTEND_GLUE": "1",
    "SGLANG_Q38_QSA_GROUP_ATTN_TP": "1",
    "SGLANG_Q38_QSA_K21_DRAFT_EXTEND": "1",
    "SGLANG_Q38_QSA_K21_MIN_REQUESTS": "3",
    "SGLANG_Q38_QSA_K21_PDL": "1",
    "SGLANG_Q38_QSA_KV_CAST_IN_PREPARE": "1",
    "SGLANG_Q38_QSA_TRT_VERIFY": "1",
    "SGLANG_Q38_QSA_TRT_VERIFY_GLUE": "1",
    "SGLANG_Q38_QSA_VERIFY_DYN_REQ": "1",
    "SGLANG_Q38_ROUTER_NOPDL_MIN_M": "128",
    "SGLANG_Q38_SHARED_EXPERT_FIRST": "1",
    "SGLANG_Q38_SHARED_EXPERT_FOLD": "1",
    "SGLANG_Q38_SHARED_ROUTED_FIRST": "1",
    "SGLANG_Q38_SPEC_FEWER_LAUNCHES": "1",
    "SGLANG_Q38_SPEC_FUSED_STASH": "1",
    "SGLANG_Q38_SPEC_GLUE": "1",
    "SGLANG_Q38_SPEC_SCALAR_CACHE": "1",
    "SGLANG_Q38_VERIFY_BF16_TOPK": "1",
    "SGLANG_QSAD_GATE_EXACT": "1",
    "SGLANG_QSA_DECODE_CTAS_PER_ROW_LEVELS": "1,256",
    "SGLANG_QSA_FP8_POOL_VERIFY": "1",
    "SGLANG_QSA_FP8_POOL_VERIFY_MAX_ROWS": "1024",
    "SGLANG_QSA_FP8_POOL_VERIFY_MIN_ROWS": "32",
    "SGLANG_QSA_FP8_POOL_VERIFY_UNION_WARPS": "16",
    "SGLANG_QSA_FP8_POOL_VERIFY_WS": "1",
    "SGLANG_QSA_FP8_POOL_VERIFY_WS_PDL": "1",
    "SGLANG_QSA_FP8_POOL_VERIFY_WS_SPLITS": "2",
    "SGLANG_QSA_FUSED_FP8_KV_WRITE": "1",
    "SGLANG_QSA_GROUPED4_VERIFY_CHAIN_CTAS": "128",
    "SGLANG_QSA_GROUPED4_VERIFY_CTAS": "256",
    "SGLANG_QSA_GROUPED4_VERIFY_PIPELINE_STAGES": "2",
    "SGLANG_QSA_GROUPED_SCORE_MAX_REQUESTS": "256",
    "SGLANG_QSA_K10_FP8_CHAIN_CTAS": "64",
    "SGLANG_QSA_K10_FP8_FAST": "1",
    "SGLANG_QSA_K19_FLOOR_SELECT": "1",
    "SGLANG_QSA_K19_MAX_CAPACITY": "49152",
    "SGLANG_QSA_K21B_WS_RESCALE_LOG2": "64",
    "SGLANG_QSA_K21_TOPK_ZERO_STARTS": "1",
    "SGLANG_QSA_K21_VSCORE": "1",
    "SGLANG_QSA_K21_VSCORE_EPI": "1",
    "SGLANG_QSA_K21_VSCORE_PERSIST": "1",
    "SGLANG_QSA_K21_VSCORE_STAGES": "6",
    "SGLANG_QSA_K38_FB": "1",
    "SGLANG_QSA_K38_FB_COMPACT": "1",
    "SGLANG_QSA_K6B_UNION_BM": "1",
    "SGLANG_QSA_K6C_WS4": "1",
    "SGLANG_QSA_K6_VERIFY_TOPK_WIDE": "onepass",
    "SGLANG_QSA_K6_WS_SPLITS_BY_REQ": "0:2,54:3,71:1,107:2,140:1",
    "SGLANG_QSA_QPF": "1",
    "SGLANG_QSA_QPF_SRC_DIR": "/tmp/sglang-qsa-qpf",  # QPF raises without a node-local source dir
    "SGLANG_QSA_SPLIT_TOPK": "0",
    "SGLANG_QSA_VERIFY_TOPK": "sampled",
    "SGLANG_QWEN_MOE_FUSED_FINALIZE_GATE_MAX_TOKENS": "576",
    "SGLANG_QWEN_MOE_SHARED_NO_CLONE": "1",
    "SGLANG_SPEC_ROW_ARGMAX": "0",
    "SGLANG_TRTL16_PREALLOC_NO_SYNC": "1",
    "SGLANG_TRTLLM_MOE_SM107_PDL_EP": "1",
    "SGLANG_X_HC_EXTEND_MIN_ROWS": "33",
}

# Rubin PD decode worker on one GPU (_TP1_DECODE): the MK TP1 decode of the measured c80 1P7D point, in its compliant
# form. Q10 and the failed logprob probe keep the greedy-only MK_MTP and the low-M BF16 route classes off; the MK QSA
# score kernel and the QSA KV prestore are left out because neither engages with an FP8 KV pool and FP8 indexer.
_RUBIN_TP1_DECODE_MOE_TACTIC_PIN_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "layers", "moe", "tactic_pins", "nvl72", "agg-decode-moe.json.py",
)
_RUBIN_TP1_DECODE_DEFAULTS = {
    "FLASHINFER_ROUTING_FORCE_BLOCK_PER_TOKEN": "0",
    "MC_FORCE_MNNVL": "1",
    "Q38_ATTN_CORE_V1": "1",
    "Q38_ATTN_GATE_V2": "1",
    "Q38_GDN_COMMIT_BV32": "1",
    "Q38_GDN_FRONT": "1",
    "Q38_GDN_INPROJ_CONV": "1",
    "Q38_GDN_NORM_EARLY": "1",
    "Q38_GDN_OUTPROJ_BATCHSPLIT": "1",
    "Q38_GDN_PDL": "1",
    "Q38_GDN_STATE_PREFETCH": "1",
    "Q38_MTP_STEP_INPUT_FOLD": "1",
    "Q38_QSA_PDL_INDEX": "1",
    "Q38_SHARED_OUT": "1",
    "SGLANG_CAUSAL_CONV1D_FWD_CONFIG": "8,256,2,2",
    "SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH": "1",
    "SGLANG_ENABLE_GDN_PREFILL_SPARSE_CHECKPOINTS": "0",
    "SGLANG_ENABLE_GDN_VERIFY_CONV_RETILE": "1",
    "SGLANG_ENABLE_GDN_VERIFY_NORM_RETILE": "1",
    # The Rubin _PREFILL set ships the GDN state under this key, which adds the state dtype to the PD handshake tag;
    # the decoder must name it too or the KV dtype check refuses the pair. No u-cache here, so it changes only the tag.
    "SGLANG_ENABLE_GDN_UCACHE_PD": "1",
    "SGLANG_ENABLE_MROPE_TEXT_DEVICE_POSITIONS": "1",
    "SGLANG_ENABLE_MULTI_CTA_VERIFY_SAMPLING": "1",
    "SGLANG_ENABLE_Q38_FUSED_ROUTING": "1",
    "SGLANG_ENABLE_Q38_PLE_VERIFY_PREPARE_BATCHED": "1",
    "SGLANG_ENABLE_QSA_MTP_CAPTURE_BATCHED": "1",
    "SGLANG_ENABLE_QSA_MTP_LOOKUP_BATCHED": "1",
    "SGLANG_ENABLE_QSA_POOL_MERGE_GATE": "1",
    "SGLANG_ENABLE_QSA_PREFILL_FAST_SELECT": "1",
    "SGLANG_ENABLE_QSA_PREFILL_HOST_PATH": "1",
    "SGLANG_ENABLE_QSA_PREFILL_SCALE_FOLD": "1",
    "SGLANG_ENABLE_QSA_TMA_PREFILL": "1",
    "SGLANG_ENABLE_QSA_UNION_PREFILL": "1",
    "SGLANG_ENABLE_QWEN_MOE_PREFILL_AUTOTUNE": "1",
    "SGLANG_ENABLE_SM107_BF16_SMALLM_NONBITWISE_LOWM_ROUTES": "0",
    "SGLANG_ENABLE_SM107_BF16_SMALLM_NONBITWISE_ROUTES": "0",
    "SGLANG_ENABLE_SM107_BF16_SMALLM_ROUTES": "1",
    "SGLANG_ENABLE_SM107_SHARED_EXPERT_FUSED_ACT": "1",
    "SGLANG_FLASHINFER_TACTIC_PIN_FILE": _RUBIN_TP1_DECODE_MOE_TACTIC_PIN_FILE,
    "SGLANG_GDN_CP_K9": "1",
    "SGLANG_GDN_FUSED_VERIFY_GLUE": "1",
    "SGLANG_GDN_FUSED_VERIFY_GLUE_MAX_BS": "8",
    "SGLANG_GDN_PREFILL_ALPHA_FUSED": "1",
    "SGLANG_GDN_PREFILL_GNORM_CUDA": "1",
    "SGLANG_GDN_PREFILL_SM107": "1",
    "SGLANG_GDN_PREFILL_SYNC_FREE_METADATA": "1",
    "SGLANG_GDN_TILED_COMMIT": "1",
    "SGLANG_GREEDY_DRAFT_FASTPATH": "0",
    "SGLANG_HC_FUSED_COMBINE_MAX_ROWS": "128",
    "SGLANG_HC_FUSED_FIRST_MIN_ROWS": "1024",
    "SGLANG_HC_RSTD_PREFILL_MIN_ROWS": "1024",
    "SGLANG_HICACHE_BATCH_COPY_THRESHOLD": "4096",
    "SGLANG_HICACHE_HOST_MEMORY_RESERVE_GB": "5",
    "SGLANG_HICACHE_LOAD_BACK_DEVICE_ORDERED": "1",
    "SGLANG_HICACHE_MAMBA_SLOT_STATE_ASYNC": "1",
    "SGLANG_HICACHE_WRITE_BACK_DEVICE_ORDERED": "1",
    "SGLANG_HICACHE_WRITE_BACK_RELEASE_FENCE": "1",
    "SGLANG_K46_EXPAND": "1",
    "SGLANG_K46_MTP_FP8_TACTIC": "128,7",
    "SGLANG_K46_PLE_TAIL": "1",
    "SGLANG_K46_QSA_ROPE_NOSYNC": "1",
    "SGLANG_MOE_FINALIZE_GATE_COLUMN_CHUNK": "1024",
    "SGLANG_MOONCAKE_CUSTOM_MEM_POOL": "True",
    "SGLANG_PERFLL_GLUE_META_SPLIT": "1",
    "SGLANG_PERFLL_HOST_D2H_RING": "1",
    "SGLANG_PERFLL_HOST_DECODE_ALLOC": "1",
    "SGLANG_PERFLL_HOST_ENV_FREEZE": "1",
    "SGLANG_PERFLL_HOST_FIELD_COPY": "1",
    "SGLANG_PERFLL_HOST_FILL_PLAN": "1",
    "SGLANG_PERFLL_HOST_GRAPH_INPUTS": "1",
    "SGLANG_PERFLL_HOST_HC_PIGGYBACK": "1",
    "SGLANG_PERFLL_HOST_INDEX_OPS": "1",
    "SGLANG_PERFLL_HOST_JIT_INDEX": "1",
    "SGLANG_PERFLL_HOST_LINK_SPIN": "1",
    "SGLANG_PERFLL_HOST_OUT_POOL": "1",
    "SGLANG_PERFLL_HOST_PIN_MAIN": "1",
    "SGLANG_PERFLL_HOST_RESULT_COPY": "1",
    "SGLANG_PERFLL_HOST_SAMPLING_COPY": "1",
    "SGLANG_PERFLL_HOST_SB_SNAPSHOT": "1",
    # Synthetic-acceptance-only pre-draw (see _RUBIN_TP_DEFAULTS): off.
    "SGLANG_PERFLL_HOST_SIM_PREDRAW": "0",
    "SGLANG_PERFLL_HOST_WAIT_EVENTS": "1",
    "SGLANG_PERFLL_HOST_ZMQ_EVENTS": "1",
    "SGLANG_PERFLL_STEP2": "3",
    "SGLANG_PERFLL_STEP5A": "1",
    "SGLANG_PERFLL_STEP5A_BONUS_I64": "1",
    "SGLANG_PERFLL_STEP5A_DRAFT_LOCS": "1",
    "SGLANG_PERFLL_STEP5A_SEQ_LENS": "1",
    "SGLANG_PERFPF_GDN_GRAPH_FLASHINFER": "1",
    "SGLANG_PERFPF_SCHED_GC_FREEZE": "1",
    "SGLANG_PERFPF_SPF_AGE_CAP": "1",
    "SGLANG_PERFPF_SPF_AGE_ROUNDS": "8",
    "SGLANG_PERFPF_SPF_CHUNK_MIN_PCT": "50",
    "SGLANG_PLE_COMPRESS": "1",
    "SGLANG_PLE_COMPRESS_WARPS": "8",
    "SGLANG_PLE_FUSED_VERIFY_CONV": "1",
    "SGLANG_PLE_GATHER_PROGRAMS": "64",
    "SGLANG_PLE_GATHER_ROWS": "32",
    "SGLANG_PLE_PINNED_HUGEPAGE": "1",
    "SGLANG_PLE_PREFILL_FUSED_GATE": "1",
    "SGLANG_PLUGINS": "q38_shared_down_tgv",
    "SGLANG_PST_SPEC_EXTEND_LAYOUT": "1",
    "SGLANG_Q35MF_BK_VEC_COPY": "1",
    "SGLANG_Q35MF_COMMIT_CUDA": "1",
    "SGLANG_Q35MF_DRAFT_SHARED_METADATA": "1",
    "SGLANG_Q35MF_EDGE_CHAIN_TREE": "1",
    "SGLANG_Q35MF_EDGE_PACKED_VERIFY_BCAST": "1",
    "SGLANG_Q35MF_EDGE_SPARSE_VERIFY_SAMPLING": "1",
    "SGLANG_Q35MF_FUSED_ACCEPT": "1",
    "SGLANG_Q35MF_MKH_N3B": "1",
    "SGLANG_Q35MF_MKH_N3C": "1",
    "SGLANG_Q35MF_SPEC_RELAY_BYPASS": "1",
    "SGLANG_Q38C_EXTEND_FASTPATH": "1",
    "SGLANG_Q38C_GDN_FRONT12": "1",
    "SGLANG_Q38C_HC_CLUSTER_M4ONLY": "1",
    "SGLANG_Q38C_LOOKUP_NATIVE": "1",
    "SGLANG_Q38C_MK_GDN": "1",
    "SGLANG_Q38C_MK_MTP": "0",
    "SGLANG_Q38C_QSA_PDL_FIX": "1",
    "SGLANG_Q38C_SCORE_Q4": "1",
    "SGLANG_Q38C_SCORE_Q4_N16": "1",
    "SGLANG_Q38C_TOPK_ZERO_START": "1",
    "SGLANG_Q38_HC_SMALLM16": "1",
    "SGLANG_Q38_LMHEAD_DIE_LOCAL": "1",
    "SGLANG_Q38_QKV_T32": "0",
    "SGLANG_Q38_TP1_LOWM_ROUTES": "0",
    "SGLANG_QSA_GROUPED_SCORE": "1",
    "SGLANG_QSA_PREFILL_FAST_SELECT_TOPK": "onepass",
    "SGLANG_QSA_PREFILL_FAST_SELECT_WIDE_LOGITS_MB": "1024",
    "SGLANG_QSA_PREFILL_PACK_MAX_MB": "2048",
    "SGLANG_QSA_PREFILL_TOPK_BRIDGE_DIRECT": "1",
    "SGLANG_QSA_QPF": "1",
    "SGLANG_QSA_QPF_SRC_DIR": "/tmp/sglang-qsa-qpf",
    "SGLANG_QSA_SPLIT_TOPK": "1",
    "SGLANG_QSA_UNION_PREFILL_OUT_ALIAS": "1",
    "SGLANG_QSA_UNION_PREFILL_RESCALE_LOG2": "64",
    "SGLANG_QSA_UNION_PREFILL_ROWTILE": "1",
    "SGLANG_QWEN_MOE_FUSED_FINALIZE_GATE_MAX_TOKENS": "16384",
    "SGLANG_QWEN_MOE_NVFP4_PREQUANT_OVERLAP": "1",
    "SGLANG_QWEN_MOE_PREFILL_CUTE_TRTLLM": "1",
    "SGLANG_S8_CHUNK_PAGE_ALIGN": "1",
    "SGLANG_SPEC_ROW_ARGMAX": "0",
    "SGLANG_X_HC_EXTEND_MIN_ROWS": "33",
}
# _TP1_DECODE at --max-running-requests 1: 16 extra decode slots, so a D at cap 1 can receive up to 16 requests from
# the prefill while it decodes one (the PD default reserves 2).
_RUBIN_TP1_DECODE_C1_EXTRA_SLOTS = 16
# _DP as a PD decode server: the main process's GC thresholds of the measured C940 / C680 / C375 decode servers. Their
# in-flight prompt-id lists reach the 1 s SGLANG_GC_FREEZE_INTERVAL_S freeze before a young collection walks them.
_RUBIN_DP_DECODE_GC_THRESHOLD = (50000, 50, 1000)

# Rubin takes only the layouts named here; _TP also takes the GB300 _TP values below its own.
_RUBIN_LAYOUT_DEFAULTS = {
    _TP: _RUBIN_TP_DEFAULTS,
    _TP1: _RUBIN_TP1_DEFAULTS,
    _TP1_DECODE: _RUBIN_TP1_DECODE_DEFAULTS,
    _PREFILL: _RUBIN_PREFILL_DEFAULTS,
    _DP: _RUBIN_DP_DEFAULTS,
}


# DP-attention decode (_DP) with at most _MID_BATCH_PER_RANK running requests per rank.
_DP_MID_DEFAULTS = {
    "SGLANG_Q38_MOE_ROUTE_FRONT_ROWS": "48,64,80,96,112,128,144,160,176,192,208,224,240,256,320,384,448,512,576,640,704,768,832",
    "SGLANG_Q38_MOE_ROUTE_FRONT_SMALL_ROWS": "16,32",
    "SGLANG_Q38_MOE_ROUTE_FRONT_SMALL_TACTICS": "16:8:307,32:16:67",
    "SGLANG_Q38_MOE_ROUTE_FRONT_TACTICS": "48:8:307,64:8:307,80:8:307,96:16:92,112:16:92,128:16:95,144:16:92,160:16:92,176:16:92,192:16:92,208:16:92,224:16:92,240:16:92,256:16:93,320:32:317,384:32:317,448:32:316,512:32:316,576:64:83,640:64:83,704:64:83,768:64:83,832:64:83",
    "SGLANG_Q38_QSA_K21_DRAFT_EXTEND": "1",
}


def _layout(cfg: Any) -> str:
    if cfg.disaggregation_mode == "prefill":
        return _PREFILL
    if _dp_size(cfg) > 1:
        return _DP_SMALL if _per_rank_requests(cfg) <= _SMALL_BATCH_PER_RANK else _DP
    return _TP if cfg.tp_size > 1 else _TP1


def _rubin_layout(cfg: Any) -> str:
    layout = _layout(cfg)
    return _TP1_DECODE if layout == _TP1 and cfg.disaggregation_mode == "decode" else layout


def _dp_size(cfg: Any) -> int:
    return cfg.attn_dp_size if cfg.attn_dp_size > 1 else (
        cfg.dp_size if cfg.enable_dp_attention else 1
    )


def _per_rank_requests(cfg: Any) -> float:
    """Running requests per attention-DP rank (inf when --max-running-requests is unset)."""
    mrr = cfg.max_running_requests
    return float("inf") if mrr is None else mrr // _dp_size(cfg)


def apply_qwen4_exp_gb300_env_defaults(server_args: Any) -> None:
    """Qwen4-Exp GB300 environment defaults; an explicit value in the environment wins."""
    cfg = resolving_view(server_args)
    if parse_connector_type(cfg.model_path) == ConnectorType.INSTANCE:
        return
    hf_config = get_config(
        cfg.model_path,
        trust_remote_code=cfg.trust_remote_code,
        revision=cfg.revision,
        model_config_parser=cfg.model_config_parser,
    )
    if not is_qwen4_exp(hf_config):
        return
    from sglang.srt.utils import is_sm103, is_sm107

    rubin = is_sm107()
    if not (is_sm103() or rubin):
        return
    if os.environ.get(_MASTER_SWITCH, "1") == "0":
        logger.info(f"Qwen4-Exp GB300 environment defaults: off ({_MASTER_SWITCH}=0).")
        return
    layout = _rubin_layout(cfg) if rubin else _layout(cfg)
    if rubin and layout not in _RUBIN_LAYOUT_DEFAULTS:
        return
    sets = [_RUBIN_LAYOUT_DEFAULTS[layout]] if rubin else []
    if rubin and layout == _TP and _per_rank_requests(cfg) <= 1:
        sets.append(_RUBIN_TP_C1_DEFAULTS)
    if (
        rubin
        and layout == _TP1_DECODE
        and _per_rank_requests(cfg) <= 1
        and cfg.disaggregation_decode_extra_slots is None
    ):
        declare_resolution(
            server_args,
            "apply_qwen4_exp_gb300_env_defaults",
            disaggregation_decode_extra_slots=_RUBIN_TP1_DECODE_C1_EXTRA_SLOTS,
        )
    if (
        rubin
        and layout == _DP
        and cfg.disaggregation_mode == "decode"
        and cfg.gc_threshold is None
    ):
        declare_resolution(
            server_args,
            "apply_qwen4_exp_gb300_env_defaults",
            gc_threshold=list(_RUBIN_DP_DECODE_GC_THRESHOLD),
        )
    if not rubin or layout == _TP:
        sets += [defaults for layouts, defaults in _GB300_ENV_DEFAULTS if layout in layouts]
    if not rubin and layout == _DP and _per_rank_requests(cfg) <= _MID_BATCH_PER_RANK:
        sets.append(_DP_MID_DEFAULTS)
    applied = 0
    for defaults in sets:
        for name, value in defaults.items():
            if name not in os.environ:
                os.environ[name] = value
                applied += 1
    logger.info(f"Qwen4-Exp {'Rubin' if rubin else 'GB300'} ({layout}) environment defaults: {applied} set.")
