# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 SM90 optimizations: one switch and the subsystems it turns on.

``SGLANG_OPT_DSV41_SM90=1`` enables the H20-tuned DeepSeek-V4.1 optimization stack.
While unset/off, or for another model or non-SM90 GPU, the active subsystem set is
empty and every caller stays on the upstream path.

Fine-grained controls:
- ``SGLANG_OPT_DSV41_SM90_DISABLE``: comma-separated subsystem names to exclude
  (for ablations and triage).
- ``SGLANG_OPT_DSV41_SM90_LOSSY``: comma-separated non-bitwise opt-in paths; when
  unset, resolves to ``DEFAULT_LOSSY`` for the serving role (empty for ``mix`` and
  ``prefill``, keeping single-node serving 100% bitwise lossless by default).
- ``SGLANG_OPT_DSV41_DP_LOCAL_ROUTER``: per-option override to add or drop
  ``dp_local_router`` when attention-DP is active.

Launch-time defaults are declared in ``_LAUNCH_ENV`` scoped by execution topology
(``prefill``, ``decode``, ``tp_mix``, ``dp_mix``) and exported with ``setdefault``
semantics so explicit user environment variables always win.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterable
from typing import Any, Literal

import msgspec

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_disagg, get_flags, get_parallel
from sglang.srt.utils.device import is_sm90_supported

logger = logging.getLogger(__name__)

# One name per ported subsystem, as accepted by SGLANG_OPT_DSV41_SM90_DISABLE.
SUBSYSTEMS: tuple[str, ...] = (
    "startup",
    "moe",
    "fp8_gemm",
    "indexer",
    "cp",
    "mhc",
    "attn_proj",
    "prefill_graph",
    "mix_decode",
    "decode",
    "lm_head",
    "runtime",
    "pd",
    "epd",
)

# Non-bitwise opt-in paths; active when named by SGLANG_OPT_DSV41_SM90_LOSSY
# or the serving role's DEFAULT_LOSSY.
LOSSY_OPTIONS: tuple[str, ...] = (
    # Quantize target LM head logits in FP8 (e4m3, 128x128 block scales).
    "fp8_lm_head_target",
    # Decode/DP-mix: each DP rank routes its own rows; the router GEMM's
    # accumulation order depends on row count unless
    # SGLANG_OPT_DSV41_ROW_INVARIANT_ROUTER=1 pins SPLIT=2 across M=1..2048.
    "dp_local_router",
    # Decode/DP-mix: split-K swap-AB rows with fixed-order FP32 K partials.
    "dp_swapab_split",
)

# Role-specific defaults when SGLANG_OPT_DSV41_SM90_LOSSY is unset;
# set SGLANG_OPT_DSV41_SM90_LOSSY="" to disable all non-bitwise options.
DEFAULT_LOSSY: dict[str, tuple[str, ...]] = {
    "decode": ("fp8_lm_head_target", "dp_local_router", "dp_swapab_split"),
}

ROLES: tuple[str, ...] = ("mix", "prefill", "decode", "encoder")

LaunchScope = Literal["prefill", "decode", "tp_mix", "dp_mix"]
LAUNCH_SCOPES: tuple[LaunchScope, ...] = ("prefill", "decode", "tp_mix", "dp_mix")

_PREFILL_ONLY: tuple[LaunchScope, ...] = ("prefill",)
_DECODE_ONLY: tuple[LaunchScope, ...] = ("decode",)
_TP_MIX_AND_PREFILL: tuple[LaunchScope, ...] = ("prefill", "tp_mix")
_DP_DECODE: tuple[LaunchScope, ...] = ("decode", "dp_mix")
_PREFILL_AND_MIX: tuple[LaunchScope, ...] = ("prefill", "tp_mix", "dp_mix")
_DECODE_AND_MIX: tuple[LaunchScope, ...] = ("decode", "tp_mix", "dp_mix")
_ALL_ENGINES: tuple[LaunchScope, ...] = ("prefill", "decode", "tp_mix", "dp_mix")

_DP_LOCAL_ROUTER_ENV = "SGLANG_OPT_DSV41_DP_LOCAL_ROUTER"
_ROW_INVARIANT_ROUTER_ENV = "SGLANG_OPT_DSV41_ROW_INVARIANT_ROUTER"
_ENV_TRUTHY = ("1", "true", "yes", "y", "on")
_ENV_FALSY = ("0", "false", "no", "n", "off")
_MODEL_TYPE = "deepseek_v41"


class _LaunchEnvSpec(msgspec.Struct, frozen=True):
    """Declarative launch-time environment default managed by the SM90 switch."""

    name: str
    value: str | Callable[[], str]
    subsystems: tuple[str, ...]
    scopes: tuple[LaunchScope, ...]
    requires_lossy: tuple[str, ...] = ()
    treat_empty_as_unset: bool = False
    external: bool = False  # CUDA/NCCL driver var outside sglang.srt.environ


def _env_group(
    subsystem: str,
    scopes: tuple[LaunchScope, ...],
    entries: dict[str, str],
    *,
    external: bool = False,
) -> tuple[_LaunchEnvSpec, ...]:
    """Expand a subsystem/scope mapping into immutable ``_LaunchEnvSpec`` entries."""
    return tuple(
        _LaunchEnvSpec(
            name=name,
            value=value,
            subsystems=(subsystem,),
            scopes=scopes,
            external=external,
        )
        for name, value in entries.items()
    )


def _default_prefill_disagg_queue_size() -> str:
    """Cap the prefill Mooncake queue size at 8 without exceeding Mooncake's
    transfer_thread_pool_size assertion on smaller containers."""
    raw_tp = os.environ.get("SGLANG_DISAGGREGATION_THREAD_POOL_SIZE", "").strip()
    if raw_tp:
        try:
            tp_size = max(1, int(raw_tp))
        except ValueError:
            tp_size = 4
    else:
        tp_size = min(max(4, int(0.5 * (os.cpu_count() or 1)) // 8), 12)
    return str(min(8, tp_size))


# Declarative launch-env registry grouped by architectural domain.
# Exported in the launcher before spawning workers; explicit user env always wins.
_LAUNCH_ENV: tuple[_LaunchEnvSpec, ...] = (
    # --- 1. Startup, host memory, and external CUDA / NCCL transport ---
    *_env_group(
        "startup",
        _PREFILL_AND_MIX,
        {"SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS": "4"},
    ),
    *_env_group("startup", _ALL_ENGINES, {"SGLANG_SORT_WEIGHT_FILES": "1"}),
    _LaunchEnvSpec(
        "CUDA_SCALE_LAUNCH_QUEUES",
        "4x",
        ("runtime",),
        _PREFILL_AND_MIX,
        external=True,
    ),
    # NCCL reads NCCL_PROTO during communicator init inside spawned workers.
    _LaunchEnvSpec("NCCL_PROTO", "LL128", ("cp",), _PREFILL_AND_MIX, external=True),
    _LaunchEnvSpec("NCCL_PROTO", "LL128", ("decode",), _DECODE_AND_MIX, external=True),
    # Custom all-reduce v2 pull-block count: full 78 SMs on H20 TP/CP, 32 on DP.
    _LaunchEnvSpec(
        "SGLANG_CUSTOM_ALL_REDUCE_V2_PULL_BLOCKS",
        "78",
        ("cp",),
        _TP_MIX_AND_PREFILL,
    ),
    _LaunchEnvSpec(
        "SGLANG_CUSTOM_ALL_REDUCE_V2_PULL_BLOCKS",
        "32",
        ("decode",),
        _DP_DECODE,
    ),
    # --- 2. MoE, Humming W4A8, router, and deterministic SM90 mHC ---
    *_env_group(
        "moe",
        _ALL_ENGINES,
        {"SGLANG_HUMMING_INPUT_QUANT_CONFIG": '{"dtype": "float8e4m3"}'},
    ),
    *_env_group(
        "moe",
        _PREFILL_AND_MIX,
        {
            "SGLANG_OPT_DSV41_H20_SILU_ROW_QUANT_FAST": "1",
            "SGLANG_OPT_DSV41_PREFILL_SILU_MUL_K288": "1",
        },
    ),
    *_env_group(
        "moe",
        _DECODE_AND_MIX,
        {
            "SGLANG_OPT_DSV41_H20_SILU_MUL_B32_V2": "1",
            "SGLANG_OPT_DSV41_SHARE_HUMMING_HIST": "1",
            "SGLANG_OPT_DSV41_H20_HUMMING_SURGEON_V25": "1",
        },
    ),
    *_env_group("moe", _DP_DECODE, {"SGLANG_OPT_DSV41_DRAFT_DP_LOCAL_ROUTER": "1"}),
    # Uniform SPLIT=2 row-invariant Gluon router: always on for decode role;
    # on single-node DP mix only when dp_local_router is opted in (avoids
    # extra chunked Gluon launches on long prefill chunks when lossless).
    _LaunchEnvSpec(
        _ROW_INVARIANT_ROUTER_ENV,
        "1",
        ("moe",),
        _DECODE_ONLY,
    ),
    _LaunchEnvSpec(
        _ROW_INVARIANT_ROUTER_ENV,
        "1",
        ("moe",),
        ("dp_mix",),
        requires_lossy=("dp_local_router",),
    ),
    *_env_group("mhc", _ALL_ENGINES, {"SGLANG_OPT_DSV41_MHC_STATS_REG_REUSE": "1"}),
    *_env_group(
        "mhc",
        _DP_DECODE,
        {
            "SGLANG_OPT_DSV41_DECODE_FUSED_MOE_SCATTER_MHC": "1",
            "SGLANG_OPT_DSV41_MOE_SCATTER_THREADS": "512",
            "SGLANG_OPT_DSV41_MOE_SCATTER_PREFETCH_SHARED": "1",
        },
    ),
    # --- 3. FP8 block32 SwapAB GEMMs, attention projections, and LM head ---
    *_env_group(
        "fp8_gemm",
        _ALL_ENGINES,
        {
            "SGLANG_OPT_DSV41_H20_SWAPAB_TUNED_V3": "1",
            "SGLANG_OPT_DSV41_H20_SWAPAB_EXTENDED": "1",
        },
    ),
    *_env_group(
        "fp8_gemm",
        _DECODE_AND_MIX,
        {
            "SGLANG_OPT_DSV41_H20_SWAPAB_TUNED_V4": "1",
            "SGLANG_OPT_DSV41_H20_SWAPAB_SPLIT_V5": "1",
            "SGLANG_OPT_DSV41_H20_SWAPAB_DECODE_TUNED": "1",
            "SGLANG_OPT_DSV41_H20_SWAPAB_W11": "1",
        },
    ),
    *_env_group(
        "fp8_gemm",
        _DP_DECODE,
        {
            "SGLANG_OPT_DSV41_H20_SWAPAB_V4_CONDITIONAL": "1",
            "SGLANG_OPT_DSV41_SWAPAB_SKIP_EMPTY_TILES": "1",
        },
    ),
    *_env_group(
        "attn_proj",
        _PREFILL_AND_MIX,
        {
            "SGLANG_OPT_DSV41_Q8KV8_BORN_FP8_Q": "1",
            "SGLANG_OPT_DSV41_Q_ROPE_ROWS_TUNED": "1",
        },
    ),
    *_env_group(
        "lm_head", _DECODE_AND_MIX, {"SGLANG_OPT_DSV41_H20_FP8_LM_HEAD_V2": "1"}
    ),
    *_env_group(
        "lm_head",
        _DP_DECODE,
        {"SGLANG_OPT_DSV41_LM_HEAD_SKIP_EMPTY_TILES": "1"},
    ),
    # --- 4. SM90 prefill and decode indexers ---
    *_env_group(
        "indexer",
        _PREFILL_AND_MIX,
        {
            "SGLANG_OPT_DSV41_BATCHED_TAIL_INDEXER": "1",
            "SGLANG_OPT_DSV41_SM90_INDEX_PLAN_REUSE": "1",
            "SGLANG_OPT_DSV41_KEYS_MAJOR_BF16_OUT": "1",
            "SGLANG_OPT_DSV41_KEYS_MAJOR_PREFIX_CACHE": "1",
            "SGLANG_OPT_DSV41_MIXED_BATCH_INDEX": "1",
            "SGLANG_OPT_DSV41_PREFILL_INDEXER_SKIP_INVIS": "1",
        },
    ),
    *_env_group(
        "indexer",
        _DECODE_AND_MIX,
        {
            "SGLANG_OPT_DSV41_VERIFY_INDEXER_BF16_K_REUSE": "1",
            "SGLANG_OPT_DSV41_INDEXER_H20_LIVE_PAIRS": "1",
            "SGLANG_OPT_DSV41_INDEXER_CTAS_PER_SM": "3",
            "SGLANG_OPT_DSV41_INDEXER_PRESCORE_HOIST": "1",
            "SGLANG_OPT_DSV41_INDEXER_CAND_DBUF": "1",
            "SGLANG_OPT_DSV41_DECODE_INDEXER_BF16_SCORES": "1",
        },
    ),
    # --- 5. CP8 / DP8 prefill symmetric-memory overlap & prefill CUDA graphs ---
    *_env_group(
        "prefill_graph",
        _PREFILL_AND_MIX,
        {
            "SGLANG_DSV4_PG_ROWS": "FULL:1024,HEAD:1024,TAIL:512",
            "SGLANG_DSV4_PG_MAX_GRAPHS": "128",
            "SGLANG_DSV4_PG_MIN_FREE_GB": "1.5",
            "SGLANG_DSV4_PG_BUCKET": "64",
            "SGLANG_OPT_DSV41_TAIL_GRAPH_HYGIENE": "1",
            "SGLANG_OPT_DSV41_PER_REQ_TAIL_SKIP": "1",
            "SGLANG_OPT_DSV41_SHM_PREFILL_GRAPH_VOTES": "1",
            "SGLANG_OPT_DSV41_PREFILL_GRAPH_LOCAL_SHORTCIRCUIT": "1",
        },
    ),
    *_env_group(
        "cp",
        _PREFILL_AND_MIX,
        {
            "SGLANG_DSV4_CP_HOIST_LOWRATIO": "1",
            "SGLANG_DSV4_CP_ORDER_INDEX_CACHE": "1",
            "SGLANG_DSV4_CP_FUSED_C2": "1",
            "SGLANG_OPT_DSV41_CP_PULL_COMM": "1",
            "SGLANG_OPT_DSV41_CP_TWO_PHASE_MOE_PULL": "1",
            "SGLANG_OPT_DSV41_CP_PREFILL_MERGED_WQB_INDEXER": "1",
            "SGLANG_OPT_DSV41_CP_TAIL_PULL_COMM": "1",
            "SGLANG_OPT_DSV41_CP_VEC_MOE_SCATTER": "1",
            "SGLANG_OPT_DSV41_C2_COMPACT_WK": "1",
            "SGLANG_OPT_DSV41_CP_DUAL_FP8_QUANT": "1",
            "SGLANG_OPT_DSV41_CP_PREFILL_INTRA_OVERLAP": "1",
            "SGLANG_OPT_DSV41_CP_COALESCED_SHARED_EXPERT": "1",
            "SGLANG_OPT_DSV41_CP_SCATTER_FAST": "1",
            "SGLANG_OPT_DSV41_CP_PIPELINED_GATHER": "1",
            "SGLANG_OPT_DSV41_CP_RAGGED_DUAL_QUANT": "1",
            "SGLANG_OPT_DSV41_CP_FUSED_SUM_SLOTS_MHC": "1",
        },
    ),
    # --- 6. Decode DP8 3-plane NVLink, FlashMLA, Q8KV8 MLA, and DSpark verify ---
    *_env_group(
        "decode",
        _DECODE_AND_MIX,
        {
            "SGLANG_OPT_DSV41_BLOCKWISE_REJECTION": "1",
            "SGLANG_OPT_DSV41_FAST_MIXED_VERIFY": "1",
            "SGLANG_OPT_DSV41_SPARSE_TOPK_VERIFY": "1",
            "SGLANG_DSPARK_OPT_INT8_MARKOV_WALK": "1",
            "SGLANG_OPT_DSV41_MARKOV_GREEDY_FAST": "1",
            "SGLANG_OPT_DSPARK_BATCH_VOCAB_GATHER": "1",
            "SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE": "1",
            "SGLANG_OPT_DSV41_DSPARK_MID_FOLD": "1",
            "SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS": "1",
            "SGLANG_OPT_DSV41_DSPARK_DRAFT_PREP_FORK": "1",
            "SGLANG_OPT_DSV41_H20_FLASHMLA_SWA_NOSPLIT": "1",
            "SGLANG_OPT_DSV41_H20_FLASHMLA_COST_TUNED": "1",
            "SGLANG_OPT_DSV41_MIXED_SPARSE_ACCEPT_GRAPH": "1",
            "SGLANG_OPT_DSV41_CHAIN_RENORM_GRAPH_MAX_BS": "32",
            "SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH": "1",
            "SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH": "1",
            "SGLANG_OPT_DSV41_DEDUP_COMMIT_KV_PROJ": "1",
            "SGLANG_OPT_DSV41_INDEPENDENT_SMALL_K_PARTITION": "1",
            "SGLANG_OPT_DSV41_DECODE_FAST_REPLAY_PREP": "1",
            "SGLANG_OPT_DSV41_FLASHMLA_SKIP_GHOST_ROWS": "1",
            "SGLANG_OPT_DSV41_DECODE_MICRO_HYGIENE": "1",
            "SGLANG_OPT_DSV41_DECODE_SPARSE_MLA_Q8KV8": "1",
        },
    ),
    *_env_group(
        "decode",
        _DP_DECODE,
        {
            "SGLANG_OPT_DP_SPARSE_COST_BALANCE": "1",
            "SGLANG_OPT_DP_KV_BUCKET_BALANCE": "1",
            "SGLANG_OPT_DP_SPARSE_TIGHT_BALANCE": "1",
            "SGLANG_OPT_DSV41_DP_STATIC_VERIFY_EPILOGUE": "1",
            "SGLANG_OPT_DSV41_DP_POST_FOLD": "1",
            "SGLANG_OPT_DSV41_DP_TOPK_2PLANE_AG": "1",
            "SGLANG_OPT_DSV41_DP_TOPK_3PLANE_AG": "1",
            "SGLANG_OPT_DSV41_DP_TOPK_3PLANE_LIVE_PREFIX_AG": "1",
            "SGLANG_OPT_DSV41_NVLINK_LIVE_PREFIX_AG": "1",
            "SGLANG_OPT_DSV41_FUSE_PAD_SENTINELS": "1",
            "SGLANG_OPT_DSV41_FAST_INPUT_IDS_AG": "1",
            # Ragged-verify DP tier knobs: inert under SGLANG_RAGGED_VERIFY_MODE=static,
            # active when the deployment opts into SGLANG_RAGGED_VERIFY_MODE=compact.
            "SGLANG_DSPARK_PD_DP_TIER_GATHER": "1",
            "SGLANG_DSPARK_DP_TIER_POLICY": "complex",
            "SGLANG_OPT_DSV41_SHM_TIER_GATHER": "1",
        },
    ),
    # --- 7. Scheduler host-prep, HiCache, SWA eviction, PD, and EPD ---
    *_env_group(
        "runtime",
        _ALL_ENGINES,
        {
            "SGLANG_OPT_SCHEDULER_SHM_SYNC": "1",
            "SGLANG_OPT_FREEZE_ENV_READS": "1",
        },
    ),
    # Deployment templates sometimes export SGLANG_OPT_SWA_WINDOW_EVICTION="" instead
    # of unsetting it; treat empty string as unset so the default still applies.
    _LaunchEnvSpec(
        "SGLANG_OPT_SWA_WINDOW_EVICTION",
        "1",
        ("runtime",),
        _PREFILL_AND_MIX,
        treat_empty_as_unset=True,
    ),
    *_env_group(
        "runtime",
        _PREFILL_AND_MIX,
        {
            "SGLANG_HOST_POOL_ASSERTS": "0",
            "SGLANG_OPT_ENGRAM_EXTEND_HASH": "1",
            "SGLANG_OPT_DSV41_ENGRAM_PERSISTENT_SCATTER": "1",
            "SGLANG_OPT_DSV41_RUST_TREECORE_BOUNDED_REPLAY": "1",
            "SGLANG_OPT_DSV41_FAST_REQ_BROADCAST": "1",
            "SGLANG_OPT_DSV41_SPF_MATCH_WINDOW": "16",
            "SGLANG_OPT_SPF_RECLAIM_CHUNK_BUDGET": "1",
            "SGLANG_OPT_DSV41_PREFILL_FAST_SPF_REUSE": "1",
            "SGLANG_OPT_DSV41_COALESCED_SWA_FREE": "1",
            "SGLANG_OPT_DSV41_REUSE_PINNED_EXTEND_META": "1",
            "SGLANG_OPT_DSV41_PREALLOC_KV_ALLOC_EXTEND": "1",
        },
    ),
    *_env_group(
        "runtime",
        _DECODE_AND_MIX,
        {
            "SGLANG_OPT_SMALL_FIELD_COPY_VECTORIZED": "1",
            "SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW": "1",
        },
    ),
    *_env_group(
        "runtime",
        _PREFILL_ONLY,
        {
            "SGLANG_OPT_HICACHE_ON_DEMAND_LOAD": "1",
            "SGLANG_HICACHE_WRITE_BACK_STAGING_PAGES": "256",
        },
    ),
    *_env_group(
        "pd",
        _PREFILL_ONLY,
        {
            "SGLANG_OPT_DSV41_PREFILL_DEFER_WAR_BARRIER": "1",
            "SGLANG_OPT_DSV41_PREFILL_ASYNC_PREP": "1",
            "SGLANG_ENABLE_DISAGG_PREFILL_CONTINUOUS_INPUT_POLLING": "1",
            "SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING": "1",
            "SGLANG_OPT_DSV41_PD_ELIDE_POLLED_COPY_WAIT": "1",
            "SGLANG_OPT_DSV41_PD_RETRY_ON_RETIRE": "1",
            "SGLANG_OPT_DSV41_PREFILL_DEPTH2_INTAKE": "1",
            "SGLANG_OPT_DSV41_PREFILL_DEPTH2_INTAKE_SAFE": "1",
            "SGLANG_OPT_DSV41_SCOPED_WAITING_BOOTSTRAP_POLL": "1",
            "SGLANG_OPT_DSV41_PARKED_CHUNK_BYPASS": "1",
            "SGLANG_OPT_DSV41_PREFILL_FAST_FAKE_SEND": "1",
            "SGLANG_OPT_DSV41_DEFER_PREFIX_SEND_AFTER_H2D": "1",
            "SGLANG_OPT_DSV41_PREFILL_HOST_METADATA_WRITE": "1",
            "SGLANG_OPT_DSV41_PREFILL_BATCH_POLL_HEALTH": "1",
        },
    ),
    _LaunchEnvSpec(
        "SGLANG_DISAGGREGATION_QUEUE_SIZE",
        _default_prefill_disagg_queue_size,
        ("pd",),
        _PREFILL_ONLY,
    ),
    *_env_group(
        "pd",
        _DECODE_ONLY,
        {
            "SGLANG_OPT_DSV41_DECODE_ASYNC_PREP": "1",
            "SGLANG_OPT_DSV41_DECODE_ASYNC_PREALLOC_META": "1",
        },
    ),
    # Consumed by the disaggregated encoder receiver running on prefill workers.
    *_env_group(
        "epd",
        _PREFILL_ONLY,
        {
            "SGLANG_OPT_DSV41_ENCODER_CPU_MM_HASH": "1",
            "SGLANG_OPT_DSV41_ENCODER_ZEROCOPY_ZMQ": "1",
        },
    ),
)


class Dsv41Sm90Selection(msgspec.Struct, frozen=True):
    subsystems: frozenset[str] = frozenset()
    lossy: frozenset[str] = frozenset()
    role: str = ""
    # Why the set is empty although the switch is on; "" otherwise.
    off_reason: str = ""


def _parse_names(
    *, names: Iterable[str], allowed: tuple[str, ...], env_name: str
) -> frozenset[str]:
    unknown = sorted(set(names) - set(allowed))
    if unknown:
        raise ValueError(
            f"{env_name}: unknown name(s) {unknown}; expected a subset of {list(allowed)}"
        )
    return frozenset(names)


def _role(*, disaggregation_mode: str, encoder_only: bool) -> str:
    if encoder_only:
        return "encoder"
    if disaggregation_mode in ("prefill", "decode"):
        return disaggregation_mode
    return "mix"


def _launch_scope(*, role: str, attn_dp_size: int) -> LaunchScope | None:
    if role == "prefill":
        return "prefill"
    if role == "decode":
        return "decode"
    if role == "mix":
        return "dp_mix" if attn_dp_size > 1 else "tp_mix"
    return None


def resolve_dsv41_sm90(
    *,
    enabled: bool,
    model_type: str,
    sm90: bool,
    disable: tuple[str, ...],
    lossy: tuple[str, ...],
    disaggregation_mode: str,
    encoder_only: bool,
) -> Dsv41Sm90Selection:
    if not enabled:
        return Dsv41Sm90Selection()
    disabled = _parse_names(
        names=disable, allowed=SUBSYSTEMS, env_name="SGLANG_OPT_DSV41_SM90_DISABLE"
    )
    lossy_on = _parse_names(
        names=lossy, allowed=LOSSY_OPTIONS, env_name="SGLANG_OPT_DSV41_SM90_LOSSY"
    )
    if model_type != _MODEL_TYPE:
        return Dsv41Sm90Selection(off_reason=f"model_type {model_type!r}")
    if not sm90:
        return Dsv41Sm90Selection(off_reason="not an SM90 device")
    return Dsv41Sm90Selection(
        subsystems=frozenset(SUBSYSTEMS) - disabled,
        lossy=lossy_on,
        role=_role(disaggregation_mode=disaggregation_mode, encoder_only=encoder_only),
    )


def _apply_dp_local_router_override(
    *,
    lossy: tuple[str, ...],
    disable: tuple[str, ...],
    role: str,
    attn_dp_size: int = 1,
) -> tuple[str, ...]:
    dp_capable = role == "decode" or (role == "mix" and attn_dp_size > 1)
    if "moe" in disable or not dp_capable:
        return tuple(name for name in lossy if name != "dp_local_router")
    raw = os.environ.get(_DP_LOCAL_ROUTER_ENV, "").strip().lower()
    if raw in _ENV_FALSY:
        return tuple(name for name in lossy if name != "dp_local_router")
    if raw in _ENV_TRUTHY and "dp_local_router" not in lossy:
        return (*lossy, "dp_local_router")
    return tuple(lossy)


def resolve_dsv41_sm90_from_env(
    *,
    model_config: Any,
    disaggregation_mode: str,
    encoder_only: bool,
    attn_dp_size: int = 1,
) -> Dsv41Sm90Selection:
    """Resolve the active SM90 selection from environment variables for this model
    and GPU. Server-arg resolution queries this before workers materialize flags."""
    enabled = envs.SGLANG_OPT_DSV41_SM90.get()
    if not enabled:
        return Dsv41Sm90Selection()
    role = _role(disaggregation_mode=disaggregation_mode, encoder_only=encoder_only)
    lossy_env = envs.SGLANG_OPT_DSV41_SM90_LOSSY
    disable = envs.SGLANG_OPT_DSV41_SM90_DISABLE.get()
    lossy = lossy_env.get() if lossy_env.is_set() else DEFAULT_LOSSY.get(role, ())
    return resolve_dsv41_sm90(
        enabled=enabled,
        model_type=model_config.hf_config.model_type,
        sm90=is_sm90_supported(),
        disable=disable,
        lossy=_apply_dp_local_router_override(
            lossy=lossy, disable=disable, role=role, attn_dp_size=attn_dp_size
        ),
        disaggregation_mode=disaggregation_mode,
        encoder_only=encoder_only,
    )


def apply_dsv41_sm90_launch_env(
    *,
    model_config: Any,
    disaggregation_mode: str,
    encoder_only: bool,
    attn_dp_size: int = 1,
) -> None:
    """Export this scope's ``_LAUNCH_ENV`` defaults in the launcher before spawning
    child workers. Any user-supplied env value always takes precedence."""
    selection = resolve_dsv41_sm90_from_env(
        model_config=model_config,
        disaggregation_mode=disaggregation_mode,
        encoder_only=encoder_only,
        attn_dp_size=attn_dp_size,
    )
    scope = _launch_scope(role=selection.role, attn_dp_size=attn_dp_size)
    if scope is None or not selection.subsystems:
        return

    applied = 0
    kept_user = 0
    for spec in _LAUNCH_ENV:
        if scope not in spec.scopes:
            continue
        if not any(sub in selection.subsystems for sub in spec.subsystems):
            continue
        if spec.requires_lossy and not all(
            opt in selection.lossy for opt in spec.requires_lossy
        ):
            continue
        existing = os.environ.get(spec.name)
        if existing is not None and not (
            spec.treat_empty_as_unset and existing.strip() == ""
        ):
            kept_user += 1
            continue
        os.environ[spec.name] = spec.value() if callable(spec.value) else spec.value
        applied += 1

    logger.debug(
        "dsv41_sm90 launch env: scope=%s applied=%d kept_user=%d",
        scope,
        applied,
        kept_user,
    )


def initialize_dsv41_sm90(*, model_config: Any) -> None:
    """Materialize ``flags.dsv41_sm90`` once per worker at layer-runtime init."""
    disagg = get_disagg()
    parallel = get_parallel()
    selection = resolve_dsv41_sm90_from_env(
        model_config=model_config,
        disaggregation_mode=disagg.disaggregation_mode,
        encoder_only=disagg.encoder_only,
        attn_dp_size=parallel.attn_dp_size,
    )
    lossy = selection.lossy
    if "dp_local_router" in lossy:
        if not (parallel.attn_dp_size > 1 and parallel.attn_tp_size == 1):
            lossy = lossy - {"dp_local_router"}
    flags = get_flags().dsv41_sm90
    flags.subsystems = selection.subsystems
    flags.lossy = lossy
    flags.role = selection.role
    if selection.off_reason:
        logger.warning(
            "SGLANG_OPT_DSV41_SM90 is set but stays off: %s", selection.off_reason
        )
    elif selection.subsystems:
        logger.info(
            "DeepSeek-V4.1 SM90 optimizations on: role=%s, disabled=%s, lossy=%s",
            selection.role,
            sorted(set(SUBSYSTEMS) - selection.subsystems),
            sorted(lossy),
        )


def dsv41_sm90_on(subsystem: str) -> bool:
    assert subsystem in SUBSYSTEMS, subsystem
    return subsystem in get_flags().dsv41_sm90.subsystems


def dsv41_sm90_lossy(option: str) -> bool:
    assert option in LOSSY_OPTIONS, option
    return option in get_flags().dsv41_sm90.lossy


def dsv41_sm90_role() -> str:
    return get_flags().dsv41_sm90.role


def dsv41_sm90_is_decode_or_dp_mix() -> bool:
    """True when this worker runs attention-DP decode paths (disaggregated decode
    role, or single-node mix with ``attn_dp_size > 1``)."""
    role = dsv41_sm90_role()
    return role == "decode" or (role == "mix" and get_parallel().attn_dp_size > 1)


def dsv41_sm90_row_invariant_router() -> bool:
    """Whether the uniform-SPLIT=2 row-invariant SM90 Gluon router (M=1..2048)
    is active for the DeepSeek-V4.1 MoE subsystem."""
    if not dsv41_sm90_on("moe"):
        return False
    if os.environ.get("SGLANG_OPT_DSV41_SM90_GLUON_ROUTER", "1") == "0":
        return False
    return os.environ.get(_ROW_INVARIANT_ROUTER_ENV, "0").strip().lower() in _ENV_TRUTHY
