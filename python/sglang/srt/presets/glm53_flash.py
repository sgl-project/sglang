"""SGLANG_GLM53_FLASH_PRESET: one decode env var per GLM-5.3-Flash NVFP4 GB300 AgentX submission point.

Each preset expands to a set of optimization switches. An explicit matching
SGLANG_GLM53_FLASH_PROFILE supplies the additional GB300 kernel defaults.
The recipe keeps infra / serving env (NCCL_*, MC_*, DYN_*, NVSHMEM_*,
SGLANG_DISAGGREGATION_*, SGLANG_MOONCAKE_*, timeouts, threading, CUTE_DSL_ARCH, HF_*), capacity knobs, the
precision pins, the warmup switches, SGLANG_SIMULATE_ACC_* and prefill settings.

Expansion happens when sglang.srt.environ is imported (the first sglang import of every process, before sglang or
sgl-nvidia-mega reads a switch) with os.environ.setdefault: an explicitly set variable wins, and the scheduler, TP
workers and any spawned child inherit the expanded values through the environment.

Stdlib only: this module is imported from sglang.srt.environ.
"""

import os

PRESET_ENV = "SGLANG_GLM53_FLASH_PRESET"

# A preset supplies defaults for switches. It does not identify the kernel
# implementation: TP16 reuses the TP8 preset, and C61 decode runs on TP4.
# Bind the implementation once before any module imports or JIT compilation.
PROFILE_ENV = "SGLANG_GLM53_FLASH_PROFILE"
_SELECTED = os.environ.get(PROFILE_ENV)
PROFILE = "c61" if _SELECTED is None else _SELECTED
_TOPOLOGIES = {
    "tp4-c1": {("null", 4): "gb300-tp4-c1"},
    "tp8-c1": {("null", 8): "gb300-tp8-c1"},
    "tp16-c1": {("null", 16): "gb300-tp8-c1"},
    "c61": {("prefill", 2): "", ("decode", 4): "gb300-tp4-c48"},
}
if PROFILE not in _TOPOLOGIES:
    raise ValueError(f"Invalid {PROFILE_ENV}={PROFILE!r}, expected one of {sorted(_TOPOLOGIES)}")

TP4_C1 = PROFILE == "tp4-c1"
TP8_C1 = PROFILE == "tp8-c1"
TP16_C1 = PROFILE == "tp16-c1"
C1 = PROFILE != "c61"
TP_C1 = {"c61": 0, "tp4-c1": 4, "tp8-c1": 8, "tp16-c1": 16}[PROFILE]
_DISPATCH_EVENTS = set()


def log_dispatch_once(event, file, **details):
    """Report CPU-side selection or launch once during warmup, without a device sync."""
    if _SELECTED is None or event in _DISPATCH_EVENTS:
        return
    _DISPATCH_EVENTS.add(event)
    # First graph capture can happen after profiling starts. Keep timed
    # diagnostics to initialization and use the existing replay counters.
    if "SGLANG_SIMULATE_ACC_LEN" in os.environ and event not in (
        "topology",
        "worker",
        "draft_head",
        "draft_packed_bound",
    ):
        return
    fields = " ".join(f"{key}={value}" for key, value in details.items())
    print(
        f"[agentx-sgl] event={event} profile={PROFILE} pid={os.getpid()} file={file} {fields}",
        flush=True,
    )


def validate_topology(tp_size, role, *, rank=None):
    """Check resolved server settings, including the worker's actual parallel context."""
    if os.environ.get(PROFILE_ENV) != _SELECTED:
        raise ValueError(f"{PROFILE_ENV} changed after import. Launch a fresh worker.")
    if _SELECTED is None:
        return  # Ordinary SGLang launch, preserve the existing default tree.
    preset = RESOLVED[0] if RESOLVED else ""
    if (
        preset != os.environ.get(PRESET_ENV, "").strip()
        or _TOPOLOGIES[PROFILE].get((role, tp_size)) != preset
    ):
        raise ValueError(
            f"{PROFILE_ENV}={PROFILE} is incompatible with tp={tp_size} "
            f"role={role} {PRESET_ENV}={preset!r}. Expected {_TOPOLOGIES[PROFILE]}"
        )
    log_dispatch_once(
        "topology" if rank is None else "worker",
        __file__,
        tp=tp_size,
        role=role,
        preset=preset or "none",
        rank=rank,
    )


# Shared by all five presets.
_COMMON = {
    "SGLANG_EAGLE_DRAFT_NOSEED_CUDA_GRAPH": "1",
    "SGLANG_OPT_SPEC_CHAIN_TOPP_SAMPLING": "1",
    "SGLANG_OPT_EH_NORM_SM103": "1",
    "SGLANG_OPT_EH_NORM_SM103_HALF_WARPS": "4",
    "SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION": "1",
    "SGLANG_ENABLE_METADATA_GLUE_GRAPH": "0",
    "SGLANG_SPEC_DRAFT_ARGMAX_EXCHANGE": "1",
    "SGLANG_SPEC_DRAFT_TOPK1_SINK": "1",
    "SGLANG_SPEC_DRAFT_INPUT_NO_COPY": "1",
    "SGLANG_NEXTN_MOE_DEFER_FINALIZE": "1",
    "SGLANG_OPT_MULTIMEM_AG_MNNVL": "1",
    "SGLANG_OPT_BF16_TGV_H4096_DISPATCH": "1",
    "SGLANG_NVIDIA_MEGA_MOE_FUSED_ROUTE_MAX_M": "4",
    "SGLANG_NVIDIA_MEGA_GEMM_PLAN_TP4_SHAPES": "1",
    "SGLANG_OPT_INDEXER_HEAD_GATE_FUSED": "1",
    "SGLANG_NVIDIA_MEGA_LM_HEAD_FI": "1",
    "SGLANG_NVIDIA_MEGAKERNEL_SPEC_STEP_GRAPH": "1",
    "SGLANG_NVIDIA_MEGA_ARMHC_CLUSTER": "1",
    "SGLANG_NVIDIA_MEGA_ARMHC_EARLY_PDL": "1",
    "SGLANG_NVIDIA_MEGA_KDA_CLUSTER_FOLD_GATE_PROJ": "1",
    "SGLANG_OPT_DSA_ABSORB_UNDER_INDEXER": "1",
    "SGLANG_OPT_DSA_QFP8_ON_ALT": "1",
    "SGLANG_OPT_DSA_NOPE_PT_FUSED": "1",
    "SGLANG_OPT_INDEXER_QPATH_FUSED": "1",
    "SGLANG_OPT_INDEXER_HEAD_GATE_SIDE": "1",
    "SGLANG_ENABLE_EMBED_REPLICATION": "1",
    "SGLANG_OPT_DSA_ABSORB_DRAFT": "1",
    "SGLANG_NVIDIA_MEGA_MOE_FUSED_INPUT_QUANT": "1",
    "SGLANG_NVIDIA_MEGA_MOE_FAST_PACK": "1",
    "SGLANG_NVIDIA_MEGA_MOE_RING_DEPTH": "3",
    "SGLANG_NVIDIA_MEGA_L2_PREFETCH": "1",
    "SGLANG_NVIDIA_MEGA_L2_PREFETCH_ISSUER": "pl2",
    "SGLANG_NVIDIA_MEGA_L2_PREFETCH_CTAS": "0",
    "SGLANG_NVIDIA_MEGA_L2_PREFETCH_MODE": "strided",
    "SGLANG_NVIDIA_MEGA_L2_PREFETCH_MB": "26",
    "SGLANG_NVIDIA_MEGA_L2_PREFETCH_POINTS": "attn",
    "SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH": "0",
    "SGLANG_NVIDIA_MEGAKERNEL_SPEC_STEP_GRAPH_CHAIN_VERIFY": "1",
    "SGLANG_SPEC_STEP_GRAPH_FUSED_INPUT_COPY": "1",
    "SGLANG_NVIDIA_MEGAKERNEL_SPEC_STEP_GRAPH_PD_DECODE": "1",
    "SGLANG_NVIDIA_MEGA_MOE_FLASH_MAX_M": "32",
    "SGLANG_OPT_DSA_DRAFT_SIBLING_METADATA_FUSED_COPY": "1",
    "SGLANG_OPT_SPEC_HOST_INTS_AS_KERNEL_ARGS": "1",
    "SGLANG_OPT_SPEC_SPLIT_ROW_ARGMAX": "1",
    "SGLANG_NVIDIA_MEGA_ARMHC_FAST_SINKHORN": "0",
    "SGLANG_NVIDIA_MEGA_ARMHC_DEFER_SINKHORN": "1",
    "SGLANG_OPT_DSA_TOPK_PADDED_PAGE_TABLE": "1",
    "SGLANG_OPT_DSA_KPOOL_WRITE_PER_POOL": "1",
    "SGLANG_NVIDIA_MEGA_ARMHC_CLUSTER_RPC_MAX_M": "28",
    "SGLANG_NVIDIA_MEGA_KDA_VERIFY_TUNED_SCHEDULES": "1",
    "SGLANG_OPT_BF16_GLM_TP4_TACTICS": "1",
    "SGLANG_NVIDIA_MEGA_ARMHC_PUSH_TAIL": "1",
    "SGLANG_OPT_DSA_INDEXER_STREAM_SCHED": "1",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST": "1",
    "SGLANG_NVIDIA_MEGA_MOE_QUANT_BEFORE_WAIT": "1",
    "SGLANG_NVIDIA_MEGA_ARMHC_XFIRST": "1",
    "SGLANG_OPT_DSA_DECODE_ABSORB_SPLIT_STREAMS": "1",
    "SGLANG_OPT_DSA_INDEXER_PRELAUNCH": "1",
    "SGLANG_OPT_INDEXER_HEAD_GATE_UNROLL": "1",
}



class Preset:
    def __init__(self, name, doc, flags):
        self.name, self.__doc__, self.flags = name, doc, dict(flags)


PRESETS = {}


def _add(name, doc, flags):
    PRESETS[name] = Preset(name, doc, flags)

_add(
    "gb300-tp4-c44",
    """#3 v-r3n12b-int12pd-c44: GB300, 1 prefill tray (2x TP2) + 5 TP4 decode workers, concurrency 44.
    The base TP4 decode stack: the megakernel step graph, the ARMHC cluster all-reduce + mHC, the KDA cluster
    and persistent verify kernels, the flash MoE, the L2 weight prefetch, the DSA indexer / absorb fusions and
    stream schedule, chain top-p verify, and the BF16 GLM TP4 tactics.""",
    {
        **_COMMON,
    },
)
_add(
    "gb300-tp4-c48",
    """#1 v-r3n3c48-int13b: GB300, 1 prefill tray (2x TP2) + 3 TP4 decode workers, concurrency 48.
    gb300-tp4-c44 + the DSA stage-metadata kernel + the BF16 GLM TP4 big-M tactics.""",
    {
        **_COMMON,
        "SGLANG_OPT_DSA_STAGE_METADATA_KERNEL": "1",
        "SGLANG_OPT_BF16_GLM_TP4_TACTICS_BIGM": "1",
    },
)
_add(
    "gb300-tp4-c1",
    """#6 v-c1tp4pd1: GB300, 1 prefill tray (1x TP4) + 1 TP4 decode worker, concurrency 1.
    gb300-tp4-c48 + the mega fused MoE router.""",
    {
        **_COMMON,
        "SGLANG_OPT_DSA_STAGE_METADATA_KERNEL": "1",
        "SGLANG_OPT_BF16_GLM_TP4_TACTICS_BIGM": "1",
        "SGLANG_NVIDIA_MEGA_MOE_ROUTER_FUSED": "1",
    },
)
_add(
    "gb300-tp8-c1-base",
    """#8 v-c1i18d-1w: GB300, 1 prefill tray (1x TP4) + 1 TP8 decode worker (2 trays, MNNVL), concurrency 1.
    The base TP8 c1 switch set (the int-18d build); gb300-tp8-c1 extends it.
    gb300-tp4-c1 + the TP8 set: ARMHC TP8 cluster + parallel lane poll, FlashInfer eh_proj / lm_head / fused_a at
    TP8, the KDA persist PB/GOFF build options, the S8 step-graph glue (KDA conv commit, prelude, publish,
    stream-ordered seq lens, grouped draft copy, ring commit), the S9 draft-extend top-1 / seed rows / DSA
    chain-verify tree, the fused sparse MLA core with the merge in W_UV, the one-pass verify logits and the
    S12 NextN draft fusions.""",
    {
        **_COMMON,
        "SGLANG_OPT_DSA_STAGE_METADATA_KERNEL": "1",
        "SGLANG_OPT_BF16_GLM_TP4_TACTICS_BIGM": "1",
        "SGLANG_NVIDIA_MEGA_MOE_ROUTER_FUSED": "1",
        "SGLANG_NVIDIA_MEGA_ARMHC_TP8_CLUSTER": "1",
        "SGLANG_OPT_MLA_FUSED_A_FLASHINFER": "1",
        "SGLANG_NVIDIA_MEGA_EH_PROJ_TP8_FI": "1",
        "SGLANG_NVIDIA_MEGA_LM_HEAD_FI_ALL_SHAPES": "1",
        "SGLANG_OPT_DRAFT_EXTEND_GRAPH_TOP1_PROPOSAL": "1",
        "SGLANG_OPT_DSA_SEED_ROWS_INDEX_SELECT": "1",
        "SGLANG_OPT_DSA_CHAIN_VERIFY_TREE": "1",
        "SGLANG_OPT_DSA_FUSED_SPARSE_MLA": "1",
        "SGLANG_OPT_DSA_FUSED_SPARSE_MLA_W_UV": "1",
        "SGLANG_OPT_KDA_CONV_COMMIT_ONE_LAUNCH": "1",
        "SGLANG_OPT_SPEC_STEP_GRAPH_FUSED_PRELUDE": "1",
        "SGLANG_OPT_SPEC_STEP_GRAPH_PUBLISH_IN_GRAPH": "1",
        "SGLANG_OPT_SPEC_STREAM_ORDERED_SEQ_LENS": "1",
        "SGLANG_OPT_SPEC_STEP_GRAPH_PRELUDE_TRACK_SLOT_GATHER": "1",
        "SGLANG_OPT_SPEC_DRAFT_DECODE_GROUPED_COPY": "1",
        "SGLANG_OPT_SPEC_STEP_GRAPH_RING_COMMIT_ONE_LAUNCH": "1",
        "SGLANG_NVIDIA_MEGA_ARMHC_PARALLEL_LANE_POLL": "1",
        "SGLANG_OPT_DSA_VERIFY_LOGITS_ONE_PASS": "1",
        "SGLANG_NVIDIA_MEGA_KDA_PERSIST_BATCHED_K_POLL": "1",
        "SGLANG_NVIDIA_MEGA_KDA_PERSIST_GATE_OFF_CRITICAL_PATH": "1",
        "SGLANG_OPT_NEXTN_EMBED_EH_NORM_FUSED": "1",
        "SGLANG_OPT_NEXTN_DRAFT_AR_FUSION": "1",
        "SGLANG_OPT_NEXTN_LAZY_ZERO_BUFFER": "1",
    },
)
_add(
    "gb300-tp8-c1",
    """The full TP8 c1 switch set (the int-18n build). Served as #9 v-c1i18n-2w-b2 (GB300, 1 prefill tray
    (1x TP4) + 2 TP8 decode workers (4 trays), concurrency 1, frontend --router-session-affinity-mode soft)
    and as #9-1P1D (the same with one TP8 decode worker). The preset names the flag set, not the worker count.
    gb300-tp8-c1-base + ARMHC parallel poll + parallel tail, KDA persist acquire-exit ticket, MoE SMEM expert
    scales + skip exit cluster barrier, fused sparse MLA W_UV=2 + bulk KV gather, B1 dynamic-tile verify
    logits, the S14 indexer q chain (deferred KV-norm join, fused q proj + norm, fused k gate GEMM), FlashInfer
    autotune side stream, the S15 NextN draft hop (no extend) + attention front + inline draft q chain, the S16
    draft MoE in one launch, the NVFP4 CuTe-DSL low-latency GEMM up to M 8, the S18 mHC terminal fused norm
    and the small embedding gather.""",
    {
        **_COMMON,
        "SGLANG_OPT_DSA_STAGE_METADATA_KERNEL": "1",
        "SGLANG_OPT_BF16_GLM_TP4_TACTICS_BIGM": "1",
        "SGLANG_NVIDIA_MEGA_MOE_ROUTER_FUSED": "1",
        "SGLANG_NVIDIA_MEGA_ARMHC_TP8_CLUSTER": "1",
        "SGLANG_OPT_MLA_FUSED_A_FLASHINFER": "1",
        "SGLANG_NVIDIA_MEGA_EH_PROJ_TP8_FI": "1",
        "SGLANG_NVIDIA_MEGA_LM_HEAD_FI_ALL_SHAPES": "1",
        "SGLANG_OPT_DRAFT_EXTEND_GRAPH_TOP1_PROPOSAL": "1",
        "SGLANG_OPT_DSA_SEED_ROWS_INDEX_SELECT": "1",
        "SGLANG_OPT_DSA_CHAIN_VERIFY_TREE": "1",
        "SGLANG_OPT_DSA_FUSED_SPARSE_MLA": "1",
        "SGLANG_OPT_DSA_FUSED_SPARSE_MLA_W_UV": "2",
        "SGLANG_OPT_KDA_CONV_COMMIT_ONE_LAUNCH": "1",
        "SGLANG_OPT_SPEC_STEP_GRAPH_FUSED_PRELUDE": "1",
        "SGLANG_OPT_SPEC_STEP_GRAPH_PUBLISH_IN_GRAPH": "1",
        "SGLANG_OPT_SPEC_STREAM_ORDERED_SEQ_LENS": "1",
        "SGLANG_OPT_SPEC_STEP_GRAPH_PRELUDE_TRACK_SLOT_GATHER": "1",
        "SGLANG_OPT_SPEC_DRAFT_DECODE_GROUPED_COPY": "1",
        "SGLANG_OPT_SPEC_STEP_GRAPH_RING_COMMIT_ONE_LAUNCH": "1",
        "SGLANG_NVIDIA_MEGA_ARMHC_PARALLEL_LANE_POLL": "1",
        "SGLANG_OPT_DSA_VERIFY_LOGITS_ONE_PASS": "1",
        "SGLANG_NVIDIA_MEGA_KDA_PERSIST_BATCHED_K_POLL": "1",
        "SGLANG_NVIDIA_MEGA_KDA_PERSIST_GATE_OFF_CRITICAL_PATH": "1",
        "SGLANG_NVIDIA_MEGA_KDA_PERSIST_ACQUIRE_EXIT_TICKET": "1",
        "SGLANG_OPT_NEXTN_EMBED_EH_NORM_FUSED": "1",
        "SGLANG_OPT_NEXTN_DRAFT_AR_FUSION": "1",
        "SGLANG_OPT_NEXTN_LAZY_ZERO_BUFFER": "1",
        "SGLANG_OPT_DSA_DEFER_KV_NORM_JOIN": "1",
        "SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ": "1",
        "SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ_BUILD_DIR": "/tmp/sglang_h89_iq",
        "SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ_NORM": "1",
        "SGLANG_OPT_DSA_INDEXER_FUSED_K_GATE_GEMM": "1",
        "SGLANG_OPT_FLASHINFER_AUTOTUNE_SIDE_STREAM": "1",
        "SGLANG_OPT_NEXTN_DRAFT_HOP": "1",
        "SGLANG_OPT_NEXTN_DRAFT_HOP_EXTEND": "0",
        "SGLANG_NVIDIA_MEGA_ARMHC_PARALLEL_TAIL": "1",
        "SGLANG_OPT_DSA_VERIFY_LOGITS_B1_DYNAMIC_TILES": "1",
        "SGLANG_OPT_NEXTN_DRAFT_MOE_ONE_LAUNCH": "1",
        "SGLANG_OPT_DSA_FUSED_SPARSE_MLA_BULK_KV_GATHER": "1",
        "SGLANG_NVIDIA_MEGA_MOE_SMEM_EXPERT_SCALES": "1",
        "SGLANG_NVIDIA_MEGA_MOE_SKIP_EXIT_CLUSTER_BARRIER": "1",
        "SGLANG_NVIDIA_MEGA_ARMHC_PARALLEL_POLL": "1",
        "SGLANG_OPT_NVFP4_CUTEDSL_LL_MAX_M": "8",
        "SGLANG_OPT_NEXTN_DRAFT_ATTN_FRONT": "1",
        "SGLANG_OPT_DSA_DRAFT_DECODE_Q_CHAIN_INLINE": "1",
        "SGLANG_OPT_MHC_TERMINAL_FUSED_NORM": "1",
        "SGLANG_OPT_SMALL_EMBEDDING_GATHER": "1",
    },
)


_DECODE_DEFAULTS = {
    "SGLANG_NVIDIA_MEGAKERNEL_GLM5_NEXT_MOE_EARLY_FC1": "1",
    "SGLANG_NVIDIA_MEGAKERNEL_GLM5_NEXT_VERIFY_ROUTER": "1",
    "SGLANG_NVIDIA_MEGA_DRAFT_EXTEND_FUSED_ROW_SELECT": "1",
    "SGLANG_OPT_DSA_B1_STAGE": "1",
    "SGLANG_OPT_DSA_PAD_MTP_SEED": "1",
    "SGLANG_OPT_DSA_TP4_QPATH": "warp",
    "SGLANG_OPT_KDA_FUSE_CONV_COMMIT": "1",
    "SGLANG_OPT_KPOOL_VERIFY_LN_SM103": "1",
    "SGLANG_OPT_NEXTN_DRAFT_AR_FUSION_EXTEND": "1",
    "SGLANG_OPT_SPEC_CHAIN_TOPP_FINISH": "1",
    "SGLANG_OPT_SPEC_LAZY_KV_LENS_UPLOAD": "1",
    "SGLANG_OPT_SPEC_PACKED_READBACK": "1",
    "SGLANG_OPT_SPEC_STEP_GRAPH_PRELUDE_FOLD": "1",
    "SGLANG_OPT_SPEC_STEP_GRAPH_RING_PUBLISH": "1",
}

_C1_DEFAULTS = {
    **_DECODE_DEFAULTS,
    "SGLANG_NVIDIA_MEGAKERNEL_GLM5_NEXT_ROUTE_PRELOAD": "1",
    "SGLANG_NVIDIA_MEGAKERNEL_SPEC_STEP_GRAPH_PD_DECODE": "0",
    "SGLANG_NVIDIA_MEGA_L2_PREFETCH_TILED": "1",
    "SGLANG_NVIDIA_MEGA_VERIFY_GATE_WARP": "1",
    "SGLANG_OPT_DSA_ABSORB_PAIR_CAST": "1",
    "SGLANG_OPT_DSA_DRAFT_EXTEND_ABSORB_ONE_LAUNCH": "1",
    "SGLANG_OPT_DSA_DRAFT_SHARED_PREFIX": "1",
    "SGLANG_OPT_DSA_EXTEND_POOLED_TABLE": "1",
    "SGLANG_OPT_DSA_MUV_ROWS": "3",
    "SGLANG_OPT_DSA_MUV_WARP": "1",
    "SGLANG_OPT_DSA_TP4_KPOOL_NORM_WRITE": "1",
    "SGLANG_OPT_DSA_TP4_KPOOL_PRELAUNCH": "1",
    "SGLANG_OPT_DSA_TP4_QA6": "norm",
    "SGLANG_OPT_DSA_TP4_SPLIT_DRAFT": "1",
    "SGLANG_OPT_DSA_VERIFY_ABSORB_ONE_LAUNCH": "1",
    "SGLANG_OPT_DSA_VERIFY_ABSORB_ONE_LAUNCH_CONFIG": "4,11,0,0,0",
    "SGLANG_OPT_DSA_VERIFY_LOGITS_NEXT_N_LAYOUT": "0",
    "SGLANG_OPT_FUSE_DRAFT_DSA_SEED": "1",
    "SGLANG_OPT_GLM5_B1_SHARED_TABLE": "1",
    "SGLANG_OPT_GLM5_TP4_PACKED_KPOOL": "5",
    "SGLANG_OPT_NEXTN_DRAFT_MOE_ONE_LAUNCH": "0",
    "SGLANG_OPT_SPEC_CHAIN_TOPP_WARP": "1",
    "SGLANG_OPT_SPEC_FAST_CHAIN_ACCEPT": "1",
    "SGLANG_OPT_TP4_DRAFT_L2_MIB": "0",
}

_WIDE_C1_DEFAULTS = {
    **_C1_DEFAULTS,
    "SGLANG_GLM5_NEXT_INDEXED_EH_TP4": "0",
    "SGLANG_NVIDIA_MEGAKERNEL_TP4_MHC_PIPE": "0",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST_FUSED_TP4": "0",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST_PACKET6_SYNC": "0",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST_TP8_LDM": "4",
    "SGLANG_NVIDIA_MEGA_TP4_MHC_RELAY": "0",
    "SGLANG_OPT_DSA_DEFER_KV_NORM_JOIN": "0",
    "SGLANG_OPT_DSA_INDEXER_FUSED_K_GATE_GEMM": "0",
    "SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ": "0",
    "SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ_NORM": "0",
    "SGLANG_OPT_DSA_TP4_DIRECT": "0",
    "SGLANG_OPT_DSA_TP4_PACKED_MUV": "0",
    "SGLANG_OPT_DSA_WIDE_DRAFT_EXTEND": "1",
    "SGLANG_OPT_DSA_WIDE_QA6": "1",
    "SGLANG_OPT_GLM53_DENSE_M6": "0",
    "SGLANG_OPT_GLM_VERIFY_B1_SM103": "0",
    "SGLANG_OPT_NEXTN_BF16_MOE_TP4": "0",
    "SGLANG_OPT_NEXTN_BF16_MOE_WIDE": "1",
    "SGLANG_OPT_NEXTN_DRAFT_HOP_TP4_M1": "0",
    "SGLANG_OPT_NEXTN_EH_TABLE": "0",
    "SGLANG_OPT_NEXTN_TP4_M1_SCHEDULE": "0",
    "SGLANG_OPT_NVFP4_DENSE_MLP_ONE_LAUNCH": "1",
    "SGLANG_OPT_TP4_DRAFT_PACK_WARPS": "0",
    "SGLANG_OPT_TP4_DRAFT_TOP1": "0",
    "SGLANG_TOPK_V2_MODE": "1",
}

_TP4_C1 = {
    **_C1_DEFAULTS,
    "SGLANG_GLM5_NEXT_INDEXED_EH_TP4": "pdl",
    "SGLANG_NVIDIA_MEGAKERNEL_TP4_MHC_PIPE": "1",
    "SGLANG_NVIDIA_MEGA_ARMHC_PARALLEL_LANE_POLL": "1",
    "SGLANG_NVIDIA_MEGA_ARMHC_PARALLEL_POLL": "1",
    "SGLANG_NVIDIA_MEGA_ARMHC_PARALLEL_TAIL": "1",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST_ACQUIRE_EXIT_TICKET": "1",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST_BATCHED_K_POLL": "1",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST_FUSED_TP4": "1",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST_GATE_OFF_CRITICAL_PATH": "1",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST_OUTPUT_LDM": "4",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST_PACKET6_SYNC": "1",
    "SGLANG_NVIDIA_MEGA_TP4_MHC_RELAY": "1",
    "SGLANG_NVIDIA_MEGA_VERIFY_GATE_TP4_PREFETCH": "1",
    "SGLANG_OPT_DRAFT_EXTEND_GRAPH_TOP1_PROPOSAL": "1",
    "SGLANG_OPT_DSA_CHAIN_VERIFY_TREE": "1",
    "SGLANG_OPT_DSA_DRAFT_DECODE_Q_CHAIN_INLINE": "1",
    "SGLANG_OPT_DSA_FUSED_SPARSE_MLA": "1",
    "SGLANG_OPT_DSA_FUSED_SPARSE_MLA_BULK_KV_GATHER": "1",
    "SGLANG_OPT_DSA_FUSED_SPARSE_MLA_W_UV": "2",
    "SGLANG_OPT_DSA_SEED_ROWS_INDEX_SELECT": "1",
    "SGLANG_OPT_DSA_TP4_DIRECT": "1",
    "SGLANG_OPT_DSA_TP4_PACKED_MUV": "1",
    "SGLANG_OPT_DSA_VERIFY_LOGITS_B1_DYNAMIC_TILES": "0",
    "SGLANG_OPT_DSA_VERIFY_LOGITS_ONE_PASS": "0",
    "SGLANG_OPT_GLM53_DENSE_M6": "1",
    "SGLANG_OPT_GLM53_DENSE_M6_TP4_ONE_LAUNCH": "5",
    "SGLANG_OPT_GLM_VERIFY_B1_SM103": "striped",
    "SGLANG_OPT_KDA_COMMIT_BLOCK_V": "16",
    "SGLANG_OPT_KDA_CONV_COMMIT_ONE_LAUNCH": "1",
    "SGLANG_OPT_MHC_TERMINAL_FUSED_NORM": "1",
    "SGLANG_OPT_NEXTN_BF16_MOE_TP4": "1",
    "SGLANG_OPT_NEXTN_DRAFT_AR_FUSION": "1",
    "SGLANG_OPT_NEXTN_DRAFT_ATTN_FRONT": "1",
    "SGLANG_OPT_NEXTN_DRAFT_HOP": "1",
    "SGLANG_OPT_NEXTN_DRAFT_HOP_EXTEND": "0",
    "SGLANG_OPT_NEXTN_DRAFT_HOP_TP4_M1": "7",
    "SGLANG_OPT_NEXTN_EH_TABLE": "1",
    "SGLANG_OPT_NEXTN_EMBED_EH_NORM_FUSED": "1",
    "SGLANG_OPT_NEXTN_LAZY_ZERO_BUFFER": "1",
    "SGLANG_OPT_NEXTN_TP4_M1_SCHEDULE": "1",
    "SGLANG_OPT_SMALL_EMBEDDING_GATHER": "1",
    "SGLANG_OPT_SPEC_DRAFT_DECODE_GROUPED_COPY": "1",
    "SGLANG_OPT_SPEC_STEP_GRAPH_FUSED_PRELUDE": "1",
    "SGLANG_OPT_SPEC_STEP_GRAPH_PRELUDE_TRACK_SLOT_GATHER": "1",
    "SGLANG_OPT_SPEC_STEP_GRAPH_PUBLISH_IN_GRAPH": "1",
    "SGLANG_OPT_SPEC_STEP_GRAPH_RING_COMMIT_ONE_LAUNCH": "1",
    "SGLANG_OPT_SPEC_STREAM_ORDERED_SEQ_LENS": "1",
    "SGLANG_OPT_TP4_DRAFT_L2_RELEASE": "0",
    "SGLANG_OPT_TP4_DRAFT_PACK_WARPS": "1",
    "SGLANG_OPT_TP4_DRAFT_TOP1": "8",
}

_TP8_C1 = {
    **_WIDE_C1_DEFAULTS,
    "SGLANG_NVIDIA_MEGAKERNEL_GLM5_NEXT_MOE_EARLY_TP8": "1",
    "SGLANG_NVIDIA_MEGA_ARMHC_TP8_RELAY": "1",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST_FUSED_TP8": "1",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST_MCAST8": "1",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST_TMA_TP8": "2",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST_TP8_VB": "1",
    "SGLANG_NVIDIA_MEGA_VERIFY_GATE_TP8_PREFETCH": "1",
    "SGLANG_OPT_DSA_TP8_DIRECT_R6": "1",
    "SGLANG_OPT_DSA_TP8_PACKED_MUV": "1",
    "SGLANG_OPT_GLM_TP8_SHARED_M6_ADAPTIVE": "1",
    "SGLANG_OPT_KDA_COMMIT_BLOCK_V": "16",
    "SGLANG_OPT_NEXTN_EH_TABLE8": "1",
    "SGLANG_OPT_NEXTN_H86_MULTICAST": "1",
    "SGLANG_OPT_SYMM_MEM_ALL_GATHER_PUSH": "0",
    "SGLANG_OPT_SYMM_MEM_ALL_GATHER_PUSH_BLOCKS": "16",
    "SGLANG_OPT_TP8_DRAFT_TOP1": "4",
    "SGLANG_OPT_TP8_VERIFY_GATHER_BLOCKS": "16",
}

_TP16_C1 = {
    **_WIDE_C1_DEFAULTS,
    "SGLANG_NVIDIA_MEGAKERNEL_GLM5_NEXT_MOE_EARLY_TP16": "1",
    "SGLANG_NVIDIA_MEGAKERNEL_GLM5_NEXT_TP16": "1",
    "SGLANG_NVIDIA_MEGA_ARMHC_TP16_CLUSTER": "1",
    "SGLANG_NVIDIA_MEGA_ARMHC_TP8_CLUSTER": "0",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST_FUSED_TP16": "1",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST_FUSED_TP8": "0",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST_MCAST16": "1",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST_TMA_TP16": "1",
    "SGLANG_NVIDIA_MEGA_VERIFY_GATE_TP16_PREFETCH": "1",
    "SGLANG_OPT_DSA_TP16_PACKED_MUV": "1",
    "SGLANG_OPT_KDA_COMMIT_BLOCK_V": "8",
    "SGLANG_OPT_NEXTN_EH_TABLE16": "1",
    "SGLANG_OPT_NVFP4_DENSE_MLP_ONE_LAUNCH_TP16": "1",
    "SGLANG_OPT_TP16_DRAFT_PACK_WARPS": "0",
}

_C61_DECODE = {
    **_DECODE_DEFAULTS,
    "SGLANG_NVIDIA_MEGAKERNEL_GLM5_NEXT_MOE_TP4_BATCH": "1",
    "SGLANG_NVIDIA_MEGAKERNEL_GLM_NEXT_QUANT_ROUTE": "1",
    "SGLANG_NVIDIA_MEGAKERNEL_TP4_MHC_PIPE": "1",
    "SGLANG_NVIDIA_MEGA_ARMHC_PARALLEL_TAIL": "1",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST_ACQUIRE_EXIT_TICKET": "1",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST_BATCHED_K_POLL": "1",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST_FUSED_TP4": "1",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST_GATE_OFF_CRITICAL_PATH": "1",
    "SGLANG_NVIDIA_MEGA_KDA_PERSIST_PACKET6": "1",
    "SGLANG_NVIDIA_MEGA_LM_HEAD_TGV_VERIFY": "1",
    "SGLANG_NVIDIA_MEGA_MOE_ROUTER_FUSED": "1",
    "SGLANG_NVIDIA_MEGA_TP4_DRAFT_ROWS": "4",
    "SGLANG_NVIDIA_MEGA_TP4_MHC_MULTI_DIRECT": "1",
    "SGLANG_NVIDIA_MEGA_TP4_MHC_RELAY": "1",
    "SGLANG_NVIDIA_MEGA_TP4_MHC_RPC_PUSH": "1",
    "SGLANG_NVIDIA_MEGA_TP4_MHC_WIDE": "1",
    "SGLANG_NVIDIA_MEGA_VERIFY_GATE_QUANT_12": "1",
    "SGLANG_OPT_DRAFT_EXTEND_GRAPH_TOP1_PROPOSAL": "1",
    "SGLANG_OPT_DSA_BATCH_STAGE": "1",
    "SGLANG_OPT_DSA_TP4_BATCH_LN": "1",
    "SGLANG_OPT_DSA_TP4_BATCH_PAIR": "1",
    "SGLANG_OPT_GLM53_DENSE_TP4": "1",
    "SGLANG_OPT_GLM_VERIFY_BATCH_SM103": "1",
    "SGLANG_OPT_KDA_COMMIT_BLOCK_V": "8",
    "SGLANG_OPT_KDA_CONV_COMMIT_MAX_BATCH": "5",
    "SGLANG_OPT_NEXTN_BF16_MOE_TP4": "1",
    "SGLANG_OPT_NEXTN_DRAFT_AR_FUSION": "1",
    "SGLANG_OPT_NEXTN_DRAFT_ATTN_FRONT": "1",
    "SGLANG_OPT_NEXTN_DRAFT_FRONT_MMA": "2",
    "SGLANG_OPT_NEXTN_TP4_BATCH": "1",
    "SGLANG_OPT_NEXTN_TP4_M1_SCHEDULE": "1",
    "SGLANG_OPT_SPEC_CHAIN_TOPP_MAX_BATCH": "5",
    "SGLANG_OPT_SPEC_DRAFT_DECODE_GROUPED_COPY": "1",
    "SGLANG_OPT_SPEC_PD_WIDE_STAGE": "1",
    "SGLANG_OPT_SPEC_STEP_GRAPH_FUSED_PRELUDE": "1",
    "SGLANG_OPT_SPEC_STEP_GRAPH_PRELUDE_TRACK_SLOT_GATHER": "1",
    "SGLANG_OPT_SPEC_STEP_GRAPH_PUBLISH_IN_GRAPH": "1",
    "SGLANG_OPT_SPEC_STEP_GRAPH_RING_COMMIT_ONE_LAUNCH": "1",
    "SGLANG_OPT_SPEC_STREAM_ORDERED_SEQ_LENS": "1",
    "SGLANG_OPT_TP4_DRAFT_L2_MIB": "56",
    "SGLANG_OPT_TP4_DRAFT_PACK_WARPS": "4",
    "SGLANG_OPT_TP4_DRAFT_TOP1": "8",
}

# TP8 and TP16 share a preset but select different kernel families. Keep
# these additions scoped to an explicit profile and its matching preset.
_PROFILE_DEFAULTS = {
    "tp4-c1": _TP4_C1,
    "tp8-c1": _TP8_C1,
    "tp16-c1": _TP16_C1,
    "c61": _C61_DECODE,
}


# Filled by apply_preset_from_env(): (name, [(key, preset value, effective value)]) or None.
RESOLVED = None


def apply_preset_from_env(environ=None):
    """Expand SGLANG_GLM53_FLASH_PRESET into environ with setdefault. Idempotent; raises on an unknown preset."""
    global RESOLVED
    environ = os.environ if environ is None else environ
    name = environ.get(PRESET_ENV, "").strip()
    if not name:
        return None
    if name not in PRESETS:
        raise ValueError(f"{PRESET_ENV}={name!r} is not a preset; choose one of {sorted(PRESETS)}")
    rows = []
    flags = PRESETS[name].flags
    profile = environ.get(PROFILE_ENV)
    if profile in _PROFILE_DEFAULTS and name in _TOPOLOGIES[profile].values():
        flags = {**flags, **_PROFILE_DEFAULTS[profile]}
    for key, value in flags.items():
        rows.append((key, value, environ.setdefault(key, value)))
    RESOLVED = (name, rows)
    return RESOLVED


def startup_line():
    """The one startup log line: the preset and every key=value it resolved; '(explicit, preset X)' marks a
    value that an explicitly set variable overrides."""
    if RESOLVED is None:
        return None
    name, rows = RESOLVED
    parts = [k + "=" + eff + ("" if eff == val else f" (explicit, preset {val})") for k, val, eff in rows]
    n_over = sum(eff != val for _, val, eff in rows)
    return f"{PRESET_ENV}={name}: {len(rows)} switches, {n_over} overridden: " + " ".join(parts)
