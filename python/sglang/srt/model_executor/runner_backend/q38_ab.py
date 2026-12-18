"""One-boot decode A/B (TOOLS5; BOOT3 design, depstack/README.md §4). Off unless SGLANG_Q38_AB_ARMS is set.

SGLANG_Q38_AB_ARMS: JSON list of env overlays on the boot env, one per arm (a null value unsets the key). Every
decode-phase graph (target verify, draft, draft extend) is captured once per arm with that arm's overlay applied, and
stored under ShapeKey.ab = arm (FullCudaGraphBackend); runners keep building ab = 0 keys and the backend maps them.
The arm of a decode round follows SGLANG_Q38_AB_BLOCK rounds per block in A B .. B A order, counted per rank at the
target-verify load, so all DP ranks switch on the same round with no signal. SGLANG_Q38_AB_PIN_FILE (node-local)
holding an arm index pins that arm. Each block logs `Q38_AB_BLOCK arm= bs= rounds= ms=` (mean round period from the
CPU tick clock, the first SGLANG_Q38_AB_SKIP rounds after a switch left out). Only keys in KEYS may be toggled.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import replace

logger = logging.getLogger(__name__)

_ARMS = [dict(a) for a in json.loads(os.environ.get("SGLANG_Q38_AB_ARMS") or "[]")]
ACTIVE = bool(_ARMS)
BLOCK = int(os.environ.get("SGLANG_Q38_AB_BLOCK") or 40)
SKIP = int(os.environ.get("SGLANG_Q38_AB_SKIP") or 4)
_PIN = os.environ.get("SGLANG_Q38_AB_PIN_FILE", "")
# TOOLS16: SGLANG_Q38_AB_SEQ "i,j,..." replaces the default palindrome 0..n-1,n-1..0 (one arm index per block)
_SEQ = [int(x) for x in (os.environ.get("SGLANG_Q38_AB_SEQ") or "").split(",") if x.strip()] or (
    list(range(len(_ARMS))) + list(reversed(range(len(_ARMS)))))
# TOOLS16: SGLANG_Q38_AB_CAPTURE_ORDER "i,j,..." (a permutation of the arms) replaces capture order 0..n-1 per shape
_CAPORD = [int(x) for x in (os.environ.get("SGLANG_Q38_AB_CAPTURE_ORDER") or "").split(",") if x.strip()] or list(
    range(len(_ARMS)))
_BOOT: dict = {}  # boot values of the toggled keys, read at the first capture (after any env-default hooks)
_GAP_S = 0.25  # a longer tick gap is idle time, not a round: it closes the block


def _b(default="0"):
    return lambda v: (default if v is None else v) == "1"


def _rows(v):
    return tuple(int(x) for x in ((v if v is not None else "") or "17-48").split("-"))


# env key -> [(module, attribute, parser of the raw value)]: each parser repeats the module's own import-time expression;
# prepare() checks that at the boot env before any capture.
_PX = "sglang.kernels.ops.attention.q38_gdn_front.promote_x"
_MR = "sglang.kernels.ops.gemm.mid_rows"
_HC = "sglang.srt.layers.q38_dp.hc_tm64"
_S1 = "sglang.srt.layers.attention.qsa.qsaf_stage1"
_QI = "sglang.srt.layers.attention.qsa.qsa_indexer"
_EPI = "SGLANG_Q38_GDN_VERIFY_CONV_EPILOGUE"
_HF = "sglang.srt.layers.q38_dp.hc_fold"
_TF = f"{_MR}.hc_decode_tc_first"
_FD = "sglang.srt.layers.quantization.q38_fp8d"


def _fold(v):
    return sys.modules.get(_HF) if v == "1" else None


def _pfold(v):
    return sys.modules.get("sglang.srt.layers.q38_hcpf") if v == "1" else None


def _fold_rows(v):
    return tuple(int(x) for x in ("17:96" if v is None else v).split(":"))


_K, _A = "sglang.kernels.ops.", "sglang.srt.layers.attention.qsa."
_PDL_EARLY_MODS = [_K + "speculative.topk1", _K + "speculative.mtp_capture_metadata", _A + "kernel", _A + "sparse_attn",
                   _A + "fused_kv"]
_PDL_MODS = _PDL_EARLY_MODS + [
    _K + m for m in ("mamba.qwen4_short_conv", "attention.q38c_attn_core_tp4", "elementwise.elementwise",
                     "embeddings.qwen4_ngram", "attention.fused_qk_rmsnorm_rope_gate", "elementwise.qwen4_gate",
                     "speculative.q38_mk_mtp.metadata", "activation.softcap")] + ["sglang.srt.models.qwen4_exp"]

KEYS = {
    # ISL2 (lab): Rubin TEP tiled GDN commit warps (ship 4; 1 = M20) and the merged graph's draft metadata in line
    # after the extend (M20) instead of on a branch at the graph start (ship)
    "SGLANG_ISL2_LAB_COMMIT_WARPS": [("sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode",
                                      "_TILED_COMMIT_WARPS_SM107_TEP", lambda v: int(("4" if v is None else v) or 4))],
    "SGLANG_ISL2_LAB_META_LATE": [("sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner",
                                   "_ISL2_LAB_META_LATE", _b())],
    "SGLANG_ISL2_LAB_R3ONE": [("sglang.srt.model_executor.cuda_graph_buffer_registry", "_ISL2_LAB_R3ONE", _b())],
    # GLUE8: PLE prep / gather (1) and the hidden-independent PLE chain (2) on the PLE prefetch stream
    "SGLANG_GLUE8_PLE_EARLY": [("sglang.srt.models.qwen4_exp", "_GLUE8_PLE_EARLY",
                                lambda v: int(("0" if v is None else v) or 0))],
    "SGLANG_KAUD1_SK_TACTIC": [],  # KAUD1: split-K tactic overrides "m,n,k=tactic;..." (unquant dispatch, per call)
    _EPI: [(_PX, "GDN_VERIFY_CONV_EPILOGUE", _b()), ("sglang.srt.models.qwen3_5", "_GDN_VERIFY_CONV_EPILOGUE", _b()),
           ("sglang.srt.layers.attention.hybrid_linear_attn_backend", "GDN_VERIFY_CONV_EPILOGUE", _b()),
           ("sglang.srt.layers.attention.linear.gdn_backend", "GDN_VERIFY_CONV_EPILOGUE", _b())],
    "SGLANG_Q38_GDN_VERIFY_CONV_EPI_ROWS": [(_PX, "_MIN_ROWS", lambda v: _rows(v)[0]),
                                            (_PX, "_MAX_ROWS", lambda v: _rows(v)[1])],
    "SGLANG_Q38_GDN_CONV_EPI_FAST": [(f"{_MR}.mid_rows_mm", "CONV_EPI_FAST", _b())],
    "SGLANG_Q38_HC_UP_W64": [(_HC, "UP_W64", _b())],
    "SGLANG_Q38_HC_K3": [(_HC, "K3", _b())],
    "SGLANG_Q38_HC_MIDW": [(_HC, "MIDW", _b())],
    "SGLANG_Q38_HC_MIDW_T64": [(_HC, "MIDW_T64", _b())],
    "SGLANG_Q38_HC_INJ2": [("sglang.kernels.ops.gemm.hc_mix_splitk", "_INJ2", _b())],
    "SGLANG_Q38_QSAF_TRT_BLKSEL": [("sglang.srt.layers.attention.qsa.pool_union_ws_sm103", "_BLKSEL",
                                    lambda v: int(("0" if v is None else v) or 0))],
    "SGLANG_Q38_QSAF_STAGE1": [(_QI, "_QSAF_STAGE1", _b()), (_S1, "ENABLED", _b())],
    "SGLANG_QSA4_FS": [(_QI, "_QSA4_FS", _b())],  # QSA4: fold + rows4 score in one launch (TEP verify)
    "SGLANG_QSA11_FG": [(_QI, "_QSA11_FG", _b())],  # QSA11: FS on a fixed grid (fold_score_fg.py)
    "SGLANG_QSA11_FG_CTAS": [(_QI, "_QSA11_FG_CTAS", lambda v: int(("48" if v is None else v) or 48))],
    "SGLANG_QSA11_FG_PV": [(_QI, "_QSA11_FG_PV", lambda v: int(("3" if v is None else v) or 3))],
    # QSA4: K14 MTP draft decode at TEP, and its fused cast + gate form
    "SGLANG_K14_MTP_POOL_DECODE": [("sglang.srt.layers.attention.qwen_sparse_attn_backend", "_K14_MTP_POOL_DECODE", _b())],
    "SGLANG_QSA4_K14_TEP": [("sglang.srt.layers.attention.qwen_sparse_attn_backend", "_QSA4_K14_TEP", _b())],
    "SGLANG_QSA4_K14F": [("sglang.srt.layers.attention.qwen_sparse_attn_backend", "_QSA4_K14F", _b()),
                         ("sglang.srt.models.qwen4_exp", "_QSA4_K14F", _b())],
    "SGLANG_QSA4_DEX": [("sglang.srt.layers.attention.qwen_sparse_attn_backend", "_QSA4_DEX", _b()),
                        ("sglang.srt.models.qwen4_exp", "_QSA4_DEX", _b())],
    "SGLANG_QSA4_DDX": [("sglang.srt.layers.attention.qwen_sparse_attn_backend", "_QSA4_DDX", _b()),
                        ("sglang.srt.models.qwen4_exp", "_QSA4_DDX", _b())],
    "SGLANG_QSA5_DEXT": [("sglang.srt.layers.attention.qwen_sparse_attn_backend", "_QSA5_DEXT", _b())],
    "SGLANG_QSA5_DDXF": [("sglang.srt.layers.attention.qwen_sparse_attn_backend", "_QSA5_DDXF", _b())],
    "SGLANG_QSA5_DEXF": [("sglang.srt.layers.attention.qwen_sparse_attn_backend", "_QSA5_DEXF", _b())],
    "SGLANG_QSA5_DCAP": [("sglang.srt.models.qwen4_exp", "_QSA5_DCAP", _b())],
    "SGLANG_QSA5_MAPPF": [("sglang.srt.layers.attention.qwen_sparse_attn_backend", "_QSA5_MAPPF", _b())],
    "SGLANG_TOPK1_FAST": [("sglang.srt.layers.attention.qsa.cluster_topk", "_TOPK1", _b())],
    "SGLANG_TOPK1_OPT": [("sglang.srt.layers.attention.qsa.cluster_topk", "_TOPK1_OPT",
                          lambda v: int(("0" if v is None else v) or 0))],
    "SGLANG_Q38_QSAF_STAGE1_REQ": [(_QI, "_QSAF_STAGE1_REQ", lambda v: tuple(
        int(x) for x in ((v if v is not None else "") or "0-1048576").split("-")))],
    "SGLANG_Q38_QSAF_STAGE1_KC_MULT": [(_S1, "KC_MULT", lambda v: float(("3" if v is None else v) or 3))],
    "SGLANG_Q38_QSAF_STAGE1_STATS": [(_S1, "STATS", _b())],
    "SGLANG_Q38_QSAF_STAGE1_MIN_REQUESTS": [(_S1, "MIN_REQUESTS", lambda v: int(("13" if v is None else v) or 13))],
    "SGLANG_Q38_QSAF_STAGE1_MAX_REQUESTS": [(_S1, "MAX_REQUESTS", lambda v: int(("64" if v is None else v) or 64))],
    "SGLANG_Q38_MID_ROWS_ROUTER": [(_MR, "_MID_ROUTER", _b())],
    "SGLANG_Q38_MID_ROWS_ROUTER_MAX_ROWS": [(_MR, "MID_ROUTER_MAX_ROWS", lambda v: int("256" if v is None else v))],
    "SGLANG_Q38_MID_ROWS_ROUTER_NS": [(_MR, "_MID_ROUTER_NS", lambda v: tuple(
        int(x) for x in ("512,640" if v is None else v).split(",")))],
    "SGLANG_Q38_MID_ROWS_ROUTER_RT": [(_MR, "_MID_ROUTER_RT", lambda v: int("0" if v is None else v))],
    "SGLANG_Q38_MID_ROWS_OUT_KS8": [],  # _OUT table: _ks8() below
    "SGLANG_Q38_SHARED_EXPERT_FIRST": [("sglang.srt.models.qwen2_moe", "_SHARED_EXPERT_FIRST", _b()),
                                       ("sglang.srt.layers.q38_dp.packed_moe", "SHARED_FIRST", _b())],
    "SGLANG_Q38_HEAD_SHARD_DIE_LOCAL": [("sglang.srt.layers.q38_dp.head_shard_peer", "_DIE_LOCAL", _b())],
    # L49 fold (HC3 L49R): the call sites test their module-level _HC_FOLD handle
    "SGLANG_Q38_HC_OUT_PROJ_FOLD": [("sglang.srt.models.qwen4_exp", "_HC_FOLD", _fold),
                                    ("sglang.srt.layers.quantization.unquant", "_HC_FOLD", _fold)],
    "SGLANG_Q38_HC_OUT_PROJ_FOLD_ROWS": [(_HF, "LO", lambda v: _fold_rows(v)[0]), (_HF, "HI", lambda v: _fold_rows(v)[1])],
    "SGLANG_Q38_HC_FOLD_L49R": [(_HF, "_L49R", _b())],
    "SGLANG_Q38_HC_FOLD_EPI_PRE": [(f"{_MR}.mid_rows_mm", "INJ_PRE", _b())],
    "SGLANG_Q38_HC_SS_PUSH_LANES": [(_TF, "SS_PUSH_LANES", lambda v: int("1" if v is None else v))],
    "SGLANG_Q38_HC_SS_PUSH_TMA": [(_TF, "SS_PUSH_TMA", _b())],
    "SGLANG_Q38_MID_ROWS_INPROJ_CTA2": [],  # _INPROJ table: _cta2() below (DENSE3 tree)
    # EAGER1 / EAGER2 (as in the depstack ds10 tree 62536d6d4aa): module constants read per call
    "SGLANG_Q38_EAGER_EH": [("sglang.srt.speculative.eagle_worker_v2", "_EAGER_EH", _b())],
    "SGLANG_Q38_EAGER_H2D": [("sglang.srt.speculative.eagle_utils", "_EAGER_H2D", _b())],
    "SGLANG_Q38_EAGER2_R1": [("sglang.kernels.ops.speculative.eager2_prep", "R1", _b())],
    "SGLANG_Q38_EAGER2_R3": [("sglang.kernels.ops.speculative.eager2_prep", "R3", _b())],
    "SGLANG_Q38_EAGER2_R2": [("sglang.kernels.ops.speculative.eager2_prep", "R2", _b())],
    "SGLANG_Q38_EAGER2_R1S": [("sglang.kernels.ops.speculative.eager2_prep", "R1S", _b())],
    "SGLANG_Q38_EAGER2_TRACK": [("sglang.kernels.ops.speculative.eager2_prep", "TRACK", _b())],
    # LLK2 QSA KV prestore (qwen4_exp reads it per call; get_bool_env_var semantics)
    "SGLANG_QSA_QPF_KV_PRESTORE": [("sglang.srt.models.qwen4_exp", "_Q38_QSA_KV_PRESTORE",
                                    lambda v: (v or "false").lower() in ("true", "1"))],
    # LLMK1 GDN front split-K: q38_mkgdn_front reads os.environ per call; its compile key holds split and stages
    "SGLANG_Q38_GDN_FRONT_SPLITK": [],
    "SGLANG_Q38_GDN_FRONT_SPLITK_TP1": [],
    "SGLANG_Q38_GDN_FRONT_SPLITK_MIN_ROWS": [],
    "SGLANG_Q38_GDN_FRONT_SPLITK_STAGES": [],
    # GDN1: q38_mkgdn_front (CONV_PRE) and q38_mkgdn.core (EARLY_HIST, NO_O) read these per call, in their compile keys
    "SGLANG_Q38_GDN_FRONT_CONV_PRE": [],
    "SGLANG_GDN3_OUT_TACTIC": [],  # GDN3: GDN out_proj split-K tactic (unquant dispatch, per call)
    # PDLR1: pub split-K GEMM releases its PDL dependents after its own griddepcontrol.wait (per call, compile key)
    "SGLANG_PDLR1_TAW": [],
    "SGLANG_Q38_MK_GDN_EARLY_HIST": [],
    "SGLANG_Q38_MK_GDN_NO_O": [],
    # LLGF1 FP8 front (llgf1/ovl): q38_mkgdn_front reads these per call; e4m3 weights from FP8DD1's gdn_in copies,
    # so boot SGLANG_Q38_FP8DD=1 (SGLANG_Q38_FP8DD_ATTACH may be just gdn_in); without a copy it stays BF16
    "SGLANG_Q38_GDN_FRONT_FP8": [],
    "SGLANG_Q38_GDN_FRONT_FP8_ROWS": [],
    "SGLANG_Q38_GDN_FRONT_FP8_STAGES": [],
    # LLGF1 HC real smem (llgf1/ovl dense_bf16_gemm_sm100_splitk_epilogue.py): _get_compiled_splitk_kernel reads it per
    # call; HC down/up launch with the smem they allocate instead of the whole SM (same code and bits)
    "SGLANG_Q38_HC_REAL_SMEM": [],
    # LLHC2 form c (llhc2/ovl): the qwen4_exp read / write-back sites test their module-level _HCPF handle per call
    "SGLANG_Q38_HC_PFOLD": [("sglang.srt.models.qwen4_exp", "_HCPF", _pfold)],
    # SKEW1 split-K PDL trigger before the weight TMA loop (dense_bf16_gemm_sm100_splitk{,_epilogue}.py,
    # sm107_bf16_smallm._cluster_out): read per call, part of every compile-cache key on those paths
    "SGLANG_Q38_SPLITK_EARLY_TRIGGER": [],
    # TOPX1 S1: TEP4 verify argmax keys (sharded_target_tokens reads both per call; bitwise by design): LL exchange
    # instead of the NCCL key all-gather, and split keys with the fused reduce
    "SGLANG_PERFLL_VERIFY_LL_KEYS": [("sglang.srt.speculative.sharded_verify", "_LL_KEYS", _b())],
    "SGLANG_PERFLL_VERIFY_KEY_SPLIT": [("sglang.srt.speculative.sharded_verify", "_SPLIT", _b())],
    # TOPX1 E1: on a replicated embedding (boot SGLANG_ENABLE_EMBED_REPLICATION=1), "1" redoes the sharded lookup + AR
    "SGLANG_Q38_EMBED_SHARD_EMU": [("sglang.srt.layers.vocab_parallel_embedding", "_Q38_EMBED_SHARD_EMU", _b())],
    # AR1 PUB1 split-K GEMM publish + reduce-only TP sum (linear.py / unquant.py / tep_tp_sum.py read it per call;
    # compile happens at eager calls with the key on, so boot it at 1)
    "SGLANG_Q38_TEP_PUB": [],
    # HCK2: hcpf_kern P' fold gate before the cluster poll (finalize) / branch-free after it (TP sum); bitwise
    "SGLANG_Q38_HC_GE": [],
    # AR1 D6: Qwen4 MTP draft FP8 block-scale experts on the fused finalize all-reduce (read per call)
    "SGLANG_Q38_DRAFT_FP8_DEFER": [],
    # MTPENG2 D2a: the D6 draft's FP8 experts behind the MoE front (q38_mtp_moe reads it per call)
    "SGLANG_MTPENG1_MOE": [],
    # LLK2 TP1 small-M route pack (fork a179ecd41a6): route_for reads TP1_SERVE per call, _mtp_fc reads _MTP_FC_ROUTE
    "SGLANG_Q38_TP1_LOWM_ROUTES": [("sglang.srt.layers.quantization.sm107_bf16_smallm", "TP1_SERVE", _b())],
    "SGLANG_Q38_MTP_FC_ROUTE": [("sglang.srt.models.qwen4_exp_mtp", "_MTP_FC_ROUTE", _b())],
    # LLQSA1 QK1: route_for reads _QKV_T32 per call (TP1 attn_qkv warp route, output tile 16 -> 32, same bits)
    "SGLANG_Q38_QKV_T32": [("sglang.srt.layers.quantization.sm107_bf16_smallm", "_QKV_T32", _b())],
    # LLQSA1 SP1: qsa_indexer reads _QSA_SCORE_PDL per call; boot SGLANG_QSA_QPF_EARLY_TRIGGER=1 in both arms
    "SGLANG_QSA_SCORE_PDL": [("sglang.srt.layers.attention.qsa.qsa_indexer", "_QSA_SCORE_PDL", _b())],
    # LLHC1 HC island (q38fn-rubin-llhc1-mk): the combine sites test _LLHC1_ISLAND per call
    "SGLANG_LLHC1_ISLAND": [("sglang.srt.layers.hyperconnection", "_LLHC1_ISLAND", _b())],
    # TP1 b>=2 GDN verify: qwen3_5._fused_verify_glue_eligible reads os.environ per call; "0" hands rows 8/12 to the
    # MK front + core (LLMK1)
    "SGLANG_GDN_FUSED_VERIFY_GLUE": [],
    # R1C tree (q38fn-rubin-r1c): hc_tm64 reads both at call time; hc_r1c compiles per plan on first use
    "SGLANG_Q38_HC_R1C_K1": [(_HC, "R1C_K1", lambda v: {"0": "", "1": "t128"}.get("0" if v is None else v, v))],
    "SGLANG_Q38_HC_R1C_K2": [(_HC, "R1C_K2", lambda v: {"0": ""}.get("0" if v is None else v, v))],
    # FP8DD1 (fp8dd1/ovl q38_fp8d.py): decode FP8 dense route, read per call; copies attached at load only when booted at 1
    "SGLANG_Q38_FP8DD": [(_FD, "DD", _b())],
    "SGLANG_Q38_FP8DD_OPS": [(_FD, "DD_OPS", lambda v: frozenset(("gdn_in,qsa_in" if v is None else v).split(",")))],
    "Q38_GDN_INPROJ_CONV": [],
    # LLK3 I1a fused MTP input kernel: _fuse_residual_linear_shared reads _I1A per call
    "SGLANG_Q38_MTP_I1A": [("sglang.srt.models.qwen4_exp_mtp", "_I1A", _b())],
    "SGLANG_LLK3_I1A_IMPL": [("sglang.kernels.ops.speculative.q38_mtp_input_fused", "IMPL", lambda v: v or "warp")],
    # LLK3 I1b extend-boundary fold: run_once reads _EXTEND_FOLD at each capture (0 native argmax, 1 fold, 2 + BF16 logits)
    "SGLANG_Q38_EXTEND_FOLD": [("sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner", "_EXTEND_FOLD",
                                lambda v: int(v or 0))],
    # LLK3 PDL glue: every module that copies pdl_small.ENABLED / EARLY at import reads it again per launch
    "SGLANG_Q38C_PDL_SMALL": [(m, "_PDL_SMALL", _b()) for m in _PDL_MODS],
    "SGLANG_LLK3_PDL_EARLY": [(m, "_PDL_EARLY", _b()) for m in _PDL_EARLY_MODS],
    "SGLANG_Q38_GATE_EARLY_PDL": [("sglang.kernels.ops.elementwise.elementwise", "_GATE_EARLY_PDL", _b())],
    # HCK1 HC up gate-epilogue prefetch (dense_bf16_gemm_sm100_splitk_epilogue.py): read per call, compile-cache key
    "SGLANG_Q38_HC_UPF": [],
    # HCK2 (hck2/ovl): hcpf_splitk reads these per call (compile-cache key): down' live-row gather (1) /
    # reduce-scatter (2), and the interleaved exact sigmoid of the down' silu and up' gate (SGF); bitwise
    "SGLANG_Q38_HC_RS": [],
    "SGLANG_Q38_HC_SGF": [],
    # HCK2 SKS: branch-free exact sigmoid in the split-K silu / gate epilogues (read per call); bitwise
    "SGLANG_Q38_SK_SGF": [],
    # HANG1: the QSA sparse decode FMHA PDL launch (0 = fix, launched without PDL; 1 = old PDL launch, A/B only)
    "SGLANG_Q38_QSA_FMHA_PDL": [("sglang.srt.layers.attention.qwen_sparse_attn_backend", "_QSA_FMHA_PDL", _b())],
    # GLUE1 (q38fn-rubin-glue1): read per call through os.environ (the post-verify graph key carries both)
    "SGLANG_Q38_RACE_ARGMAX": [],
    "SGLANG_Q38_TOP20_V2": [],
    "SGLANG_TAIL1_TOP20": [],
    # HCK2 ARD: q38_hcpf.tp_sum (SR fold sites) skips the TP-sum fold; the next down' polls the slot (read per call)
    "SGLANG_Q38_HC_ARD": [],
    # HCK5/HCK6 ARD v2 variants (hcpf_ard.run_splitk_dense_silu_ard reads them per call, compile-cache key): leaf push
    # during the fold, bank-spread tree layout, gate dots before the rstd barrier (all bitwise); k TMEM accumulators (Q2)
    "SGLANG_HCK5_LEAF": [],
    "SGLANG_HCK6_TSW": [],
    "SGLANG_HCK6_GE": [],
    "SGLANG_HCK5_ACC": [],
    "SGLANG_HCK6_PW": [],
    # HCX1: hcpf_splitk reads these per call (compile-cache key): down' / up' B operand by plain loads (BLD), up'
    # skips its zero pad MMAs (PADK, k_real from q38_hcpf); both bitwise
    "SGLANG_HCX1_BLD": [],
    "SGLANG_HCX1_PADK": [],
    # HCX1 TS: up' weights to TMEM before the grid wait, A-from-TMEM MMAs (hcpf_splitk, read per call); bitwise
    "SGLANG_HCX1_TS": [],
    # HCX2 GSH: up' gate sigmoids gathered by warp shuffles (hcpf_splitk, read per call); bitwise
    "SGLANG_HCX2_GSH": [],
    # HCX3 DX: fold down direct send (1) + gate rows spread over bx (8) (hcpf_splitk, read per call); bitwise
    "SGLANG_HCX3_DX": [],
    # QSA12 QKF: the MTP draft-decode split-K folds the q/k norm-rope + new-K/V store (qwen4_exp reads it per call)
    "SGLANG_QSA12_QKF": [],
    # DRAFTS1: the MTP layer's HC fold (B+C), its first read (A), the target's terminal-mix fold (read per call)
    "SGLANG_Q38_DRAFT_HCPF": [],
    "SGLANG_Q38_DRAFT_HCPF_A": [],
    "SGLANG_Q38_HCPF_VHEAD": [],
    # SAMP1: race select pushes keys, K1 (poll + final + accept), K2 (finish + commit + window); read per call
    "SGLANG_SAMP1_FUSE": [],
    # SAMP2 7030a2f1: race verify skips the redundant VerifyTreeGreedy after K1; RERUN=1 restores it (read per call)
    "SGLANG_SAMP2_VTG_RERUN": [],
    # GLUE1: L44 spec glue (boot at 1: spec_glue imports only when on); every module copies the flag at import
    "SGLANG_Q38_SPEC_GLUE": [(m, "_SPEC_GLUE", _b()) for m in (
        "sglang.srt.model_executor.cuda_graph_buffer_registry", "sglang.srt.model_executor.forward_batch_info",
        "sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner",
        "sglang.srt.speculative.eagle_draft_cuda_graph_runner", "sglang.srt.layers.vocab_parallel_embedding",
        "sglang.srt.models.qwen4_exp")] + [("sglang.kernels.ops.memory.spec_glue", "ENABLED", _b())],
    # MOEC1: trtllm-gen FC1 / FC2 PDL at MoE TP 1 (TEP4); the SM107 gate reads _EP at each capture
    "SGLANG_TRTLLM_MOE_SM107_PDL_EP": [("sglang.srt.layers.moe.moe_runner.flashinfer_trtllm_pdl", "_EP", _b())],
    # MOEC2: shared act + down kernel, MoE decode front early trigger mode, shared gate early launch (read at capture)
    "SGLANG_Q38_SHARED_DOWN_ACT": [("sglang.srt.models.qwen2_moe", "_Q38_SHARED_DOWN", _b())],
    "SGLANG_Q38_FRONT_EARLY": [("sglang.srt.layers.moe.moe_runner.decode_front", "_EARLY", lambda v: int(v or 0))],
    "SGLANG_Q38_FCE": [("sglang.srt.layers.moe.moe_runner.q38_fce", "_FCE", lambda v: v == "1")],
    # MOEC7 2a-LL: front -> FC engine hand-off through LL words (decode_front.run reads _LL per call via prepare)
    "SGLANG_Q38_FCE_LL": [("sglang.srt.layers.moe.moe_runner.q38_fce", "_LL", lambda v: v == "1")],
    "SGLANG_Q38_FCE_TK": [("sglang.srt.layers.moe.moe_runner.q38_fce", "_TK", lambda v: v == "1")],
    # TEP8H vectorized pub (with FIN_F): q38_fce reads _VP per call (prepare); its runner key carries it
    "SGLANG_Q38_FCE_VPUB": [("sglang.srt.layers.moe.moe_runner.q38_fce", "_VP", lambda v: v == "1")],
    # DRAFTX1: the draft-extend prune cut before o_proj (1) / HCPF in the extend with no prune (2); read per call
    "SGLANG_DRAFTX1_PRUNE": [],
    # MOEC8 finalize F form: the LL engine publishes into the finalize rings, the folded finalize is reduce-only
    "SGLANG_Q38_FIN_F": [("sglang.srt.layers.moe.moe_runner.q38_fin_f", "_F", lambda v: v == "1")],
    "SGLANG_Q38_SHARED_GATE_EARLY": [("sglang.kernels.ops.moe.shared_expert_gate", "_EARLY", _b())],
    # GLUE2: L44 scalar cache (forward_batch_info imports scalar_cache only when booted at 1; both read per call)
    "SGLANG_Q38_SPEC_SCALAR_CACHE": [("sglang.srt.model_executor.forward_batch_info", "_L44_SC", _b()),
                                     ("sglang.srt.model_executor.scalar_cache", "ENABLED", _b())],
    # GLUE2: with SGLANG_PERFLL_RS_D1 booted on, "1" makes the round ignore the post-verify graph's extend inputs and
    # publish (eager copy + publish, the "rsoff" path); the graph still writes them
    "SGLANG_Q38_RS_D1_OFF": [("sglang.srt.speculative.eagle_worker_v2", "_RS_D1_OFF", _b())],
    # GLUE2: N3B's verify track-index reuse under the lazy spec track plan (prepare_mamba_track_for_verify, per call)
    "SGLANG_Q38_N3B_LAZY": [("sglang.srt.speculative.spec_utils", "_N3B_LAZY", _b())],
    # GLUE3 (q38fn-rubin-glue3): read per call through os.environ inside the captured draft / draft-extend forwards
    "SGLANG_Q38_G3_FIN_FOLD": [],
    "SGLANG_Q38_G3_LLFUSE": [],
    "SGLANG_Q38_G3_SEL": [],
    "SGLANG_Q38_G3_ROOTK": [],  # read at capture (FullCudaGraphBackend._capture_one), per arm
    # GLUE4 (q38fn-rubin-glue4): read at the draft-extend runner's capture, per arm (merged extend + next draft graph)
    "SGLANG_Q38_G4_MERGE": [],
    # GLUE5: post-verify graph stages the draft extend inputs (SGLANG_PERFLL_RS_D1 booted; "0" = stock), and the
    # pv1 -> extend -> next draft composed launch (needs SGLANG_GLUE5_KEEP=1 booted)
    "SGLANG_GLUE5_RSD1": [],
    "SGLANG_GLUE5_COMPOSE": [],
}
# Boot-time state the arms cannot change: the boot value must already allow every arm (checked in prepare()).
_BOOT_ON = {_EPI: "xsave rows and the backend's support check are made at boot",
            "SGLANG_Q38_HEAD_SHARD_DIE_LOCAL": "the die-local shard copy is placed at load",
            "SGLANG_Q38_TP1_LOWM_ROUTES": "the TP1 keys are installed and checked against stock at load",
            "SGLANG_Q38_HC_OUT_PROJ_FOLD": "hc_fold is imported at boot only when on",
            "SGLANG_Q38_HC_PFOLD": "q38_hcpf is imported at boot only when on",
            "SGLANG_Q38_FP8DD": "the FP8 copies are attached at load only when on",
            "SGLANG_Q38_SPEC_GLUE": "spec_glue and its constants import only when on at boot",
            "SGLANG_Q38_SPEC_SCALAR_CACHE": "forward_batch_info imports scalar_cache only when on at boot"}

_cur = 0
_round = 0
_switch_round = 0
_ready = False
_out0 = None  # mid_rows._OUT at boot (KS8 off)
_in0 = None  # mid_rows._INPROJ at boot (CTA2 off)
_blk = None  # [arm, bs, block index, intervals counted, t_first, t_last, ticks after the first, first round]
_last_t = 0.0
_pin_seen = (None, None)
_LOGGED: set = set()


def _ks8(table):
    """mid_rows' SGLANG_Q38_MID_ROWS_OUT_KS8 rewrite of its _OUT table (same expression as the module's import)."""
    plan = type(table[0][3])
    return tuple((lo, hi, mp, plan(8, 4, 9, 2) if (hi <= 28 or 49 <= lo <= 96) else p) for lo, hi, mp, p in table)


def _cta2(table):
    """sglang-d3f mid_rows' SGLANG_Q38_MID_ROWS_INPROJ_CTA2 rewrite of _INPROJ (same expression as its import)."""
    plan = type(table[-1][2])
    return table[:-1] + ((144, "fine", table[-1][2]), (224, "fine32", plan(1, 4, 7, 1, 16, 0, 1)), table[-1])


def _set(key, value):
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = value
    for mod, attr, parse in KEYS[key]:
        if mod in sys.modules:
            setattr(sys.modules[mod], attr, parse(value))
    if key.startswith(("SGLANG_Q38_GDN_VERIFY_CONV_EPI_ROWS", "SGLANG_Q38_MID_ROWS")) and _PX in sys.modules:
        sys.modules[_PX].verify_conv_epilogue_rows_ok.cache_clear()  # rows_ok also reads mid_plan (router, _OUT)
    if key == "SGLANG_Q38_QSAF_STAGE1_KC_MULT" and _S1 in sys.modules:
        sys.modules[_S1]._PLANS.clear()  # plans hold KC (kc_for reads KC_MULT); workspaces are keyed by KC
    if key == "SGLANG_Q38_MID_ROWS_OUT_KS8" and _MR in sys.modules:
        sys.modules[_MR]._OUT = _ks8(_out0) if value == "1" else _out0
    if key.startswith("SGLANG_Q38_HC_R1C_K") and _HC in sys.modules:
        sys.modules[_HC]._logged.clear()  # R1C_HC_ENGAGED logs once per rows: once per arm at its capture
    if key == "SGLANG_Q38_MID_ROWS_INPROJ_CTA2" and _MR in sys.modules:
        sys.modules[_MR]._INPROJ = _cta2(_in0) if value == "1" else _in0


def prepare():
    """At the first decode capture: unknown keys and boot-time conflicts fail the boot; parsers checked at boot env."""
    global _ready, _out0, _in0
    if _ready:
        return
    _BOOT.update({k: os.environ.get(k) for a in _ARMS for k in a})
    assert all(0 <= i < len(_ARMS) for i in _SEQ), f"SGLANG_Q38_AB_SEQ {_SEQ}: index outside 0..{len(_ARMS) - 1}"
    assert sorted(_CAPORD) == list(range(len(_ARMS))), f"SGLANG_Q38_AB_CAPTURE_ORDER {_CAPORD}: not a permutation"
    bad = sorted({k for a in _ARMS for k in a} - set(KEYS))
    assert not bad, f"SGLANG_Q38_AB_ARMS: keys with no refresh hook {bad}; allowed: {sorted(KEYS)}"
    for k, why in _BOOT_ON.items():
        if any(k in a for a in _ARMS):
            assert _BOOT[k] == "1", f"SGLANG_Q38_AB_ARMS toggles {k}: boot it at 1 ({why})"
    rows = [_rows(a["SGLANG_Q38_GDN_VERIFY_CONV_EPI_ROWS"])[1] for a in _ARMS if "SGLANG_Q38_GDN_VERIFY_CONV_EPI_ROWS" in a]
    assert not rows or max(rows) <= _rows(_BOOT["SGLANG_Q38_GDN_VERIFY_CONV_EPI_ROWS"])[1], (
        "an arm's EPI_ROWS exceeds the boot value, which sized xsave")
    if any("SGLANG_Q38_MID_ROWS_OUT_KS8" in a for a in _ARMS):
        assert _BOOT["SGLANG_Q38_MID_ROWS_OUT_KS8"] != "1", "boot SGLANG_Q38_MID_ROWS_OUT_KS8 off (it rewrites _OUT)"
        import sglang.kernels.ops.gemm.mid_rows as mr  # noqa: F401

        _out0 = sys.modules[_MR]._OUT
    if any("SGLANG_Q38_MID_ROWS_INPROJ_CTA2" in a for a in _ARMS):
        assert _BOOT["SGLANG_Q38_MID_ROWS_INPROJ_CTA2"] != "1" and os.environ.get("SGLANG_Q38_MID_ROWS_NMW2") != "1", (
            "boot SGLANG_Q38_MID_ROWS_INPROJ_CTA2 and _NMW2 off (they rewrite _INPROJ)")
        import sglang.kernels.ops.gemm.mid_rows as mr  # noqa: F401,F811

        _in0 = sys.modules[_MR]._INPROJ
    for k in {k for a in _ARMS for k in a}:
        for mod, attr, parse in KEYS[k]:
            if mod in sys.modules:
                got, want = getattr(sys.modules[mod], attr), parse(os.environ.get(k))
                assert got == want, f"q38_ab parser for {k} disagrees with {mod}.{attr}: {got!r} vs {want!r}"
    _ready = True
    apply(0)  # the server rests on arm 0 from the first capture on
    logger.info("Q38_AB on: %d arms %s, block %d rounds, skip %d, pin file %r, capture order %s, seq %s", len(_ARMS),
                _ARMS, BLOCK, SKIP, _PIN, _CAPORD, _SEQ)


def apply(i: int) -> None:
    global _cur
    for k in _BOOT:
        _set(k, _ARMS[i][k] if k in _ARMS[i] else _BOOT[k])
    _cur = i


def capture_arms(runner, shape_key):
    """Arms to capture this shape for: every arm for a decode-phase runner (prefill graphs keep arm 0)."""
    if not ACTIVE or shape_key.ab or not any(c.__name__ == "DecodeCudaGraphRunner" for c in type(runner).__mro__):
        return None
    assert not getattr(runner, "ragged_verify_mode", False), "q38_ab counts rounds on the static verify path only"
    prepare()
    if type(runner).__name__ not in _LOGGED:
        _LOGGED.add(type(runner).__name__)
        logger.info("Q38_AB capture %s: %d arms per shape", type(runner).__name__, len(_ARMS))
    return [(i, replace(shape_key, ab=i)) for i in _CAPORD]


def replay_key(shape_key, graphs):
    if not ACTIVE or _cur == 0 or shape_key.ab:
        return shape_key
    k = replace(shape_key, ab=_cur)
    hit = k in graphs
    tag = ("replay", shape_key.variant_label, _cur, hit)
    if tag not in _LOGGED:  # once per (graph label, arm): proves which arms replay their own graph
        _LOGGED.add(tag)
        logger.info("Q38_AB_REPLAY label=%s arm=%d own_graph=%s", shape_key.variant_label, _cur, hit)
    return k if hit else shape_key


def _pinned():
    global _pin_seen
    try:
        st = os.stat(_PIN)
    except OSError:
        return None
    if _pin_seen[0] != st.st_mtime_ns:
        with open(_PIN) as f:
            txt = f.read().strip()
        _pin_seen = (st.st_mtime_ns, int(txt) if txt.isdigit() else None)
    return _pin_seen[1]


def _close():
    global _blk
    b = _blk
    if b and b[3] > 0:
        logger.info("Q38_AB_BLOCK arm=%d bs=%d rounds=%d ms=%.4f blk=%d r0=%d", b[0], b[1], b[3],
                    1e3 * (b[5] - b[4]) / b[3], b[2], b[7])  # r0: first round (ranks must agree)
    _blk = None


def tick(bs: int) -> None:
    """One target-verify round starts (every rank, before its replay): pick its arm, keep the block clock."""
    global _round, _switch_round, _blk, _last_t
    if not _ready:
        return
    t = time.perf_counter()
    if not _round:  # capture is over: a hook whose module never loaded would be a silent no-op
        gone = sorted({f"{k}: {m}" for k in _BOOT for m, _, _ in KEYS[k] if m not in sys.modules})
        if gone:
            logger.warning("Q38_AB WARN toggled keys whose module is not loaded (no-op there): %s", gone)
    gap = t - _last_t
    _last_t = t
    _round += 1
    want = _pinned() if _PIN else None
    if want is None or not 0 <= want < len(_ARMS):
        want = _SEQ[(_round // BLOCK) % len(_SEQ)]
    if _blk is not None and (gap > _GAP_S or bs != _blk[1] or want != _cur):
        _close()
    if want != _cur:
        apply(want)
        _switch_round = _round
    if _blk is None:
        _blk = [_cur, bs, _round // BLOCK, 0, t, t, 0, _round]
        return
    _blk[6] += 1  # intervals after this block's first tick; the first SKIP (switch transient) are left out
    if _blk[6] == SKIP:
        _blk[4] = t
    elif _blk[6] > SKIP:
        _blk[3] += 1
        _blk[5] = t


def log_tag(interval: int) -> str:
    """The arm of a decode log line whose interval saw no switch, else 'x'."""
    return str(_cur) if _round - _switch_round >= interval + 2 else "x"
