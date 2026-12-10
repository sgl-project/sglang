"""GB300 (SM103) environment defaults for Qwen4-Exp (Qwen3.8-FN).

The kernel and scheduling switches below are the values the GB300 deployments of
this model run with, keyed on the server's layout. Each is set only when the
environment does not already name it, and only on SM103, so every other device
keeps its defaults.
"""

import logging
import os
from typing import Any

from sglang.srt.arg_groups.overrides import resolving_view
from sglang.srt.configs.model_config import is_qwen4_exp
from sglang.srt.connector import ConnectorType, parse_connector_type
from sglang.srt.utils.hf_transformers_utils import get_config

logger = logging.getLogger(__name__)

_TP1 = "tp1"  # aggregated, one GPU
_PREFILL = "prefill"  # PD prefill worker
_DP = "dp"  # decode with DP attention
_DP_SMALL = "dp_small"  # decode with DP attention, at most 16 running requests per rank
_TP = "tp"  # decode over TP/EP without DP attention
# Per-rank running requests up to which a DP-attention decode runs the small-batch set.
_SMALL_BATCH_PER_RANK = 16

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
        "Q38_MTP_FULL_INPUT_FOLD": "1",
        "Q38_MTP_POSTVERIFY_FUSED_ACCEPT": "1",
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
        "SGLANG_Q38C_DRAFT_BF16_TOP1": "1",
        "SGLANG_Q38C_EXTEND_TOP1_GRAPH": "1",
        "SGLANG_Q38C_GDN_FRONT12": "1",
        "SGLANG_Q38C_GLUE_MERGE": "1",
        "SGLANG_Q38C_HC_CLUSTER_M4ONLY": "1",
        "SGLANG_Q38C_HC_DISABLE_CLUSTER": "1",
        "SGLANG_Q38C_HC_P2_M16_GATE": "1",
        "SGLANG_Q38C_HC_PARTS": "2",
        "SGLANG_Q38C_LOOP_GLUE": "1",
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
    # Aggregated single GPU.
    ((_TP1,), {
        "SGLANG_HICACHE_COMPRESS": "kv,idx",
        "SGLANG_HICACHE_COMPRESS_DEC_CTAS": "64",
        "SGLANG_HICACHE_COMPRESS_TABLES": "runtime",
        "SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT": "1",
        "SGLANG_OPT_MAMBA_HOST_ONLY_CONCURRENT_FETCH": "1",
    }),
)


def _layout(cfg: Any) -> str:
    if cfg.disaggregation_mode == "prefill":
        return _PREFILL
    dp = cfg.attn_dp_size if cfg.attn_dp_size > 1 else (
        cfg.dp_size if cfg.enable_dp_attention else 1
    )
    if dp > 1:
        mrr = cfg.max_running_requests
        small = mrr is not None and mrr // dp <= _SMALL_BATCH_PER_RANK
        return _DP_SMALL if small else _DP
    return _TP if cfg.tp_size > 1 else _TP1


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
    from sglang.srt.utils import is_sm103

    if not is_sm103():
        return
    layout = _layout(cfg)
    applied = 0
    for layouts, defaults in _GB300_ENV_DEFAULTS:
        if layout not in layouts:
            continue
        for name, value in defaults.items():
            if name not in os.environ:
                os.environ[name] = value
                applied += 1
    logger.info(f"Qwen4-Exp GB300 ({layout}) environment defaults: {applied} set.")
