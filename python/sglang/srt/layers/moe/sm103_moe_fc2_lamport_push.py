"""SM103 MoE FC2-epilogue direct NVLink Lamport combine push + SwapAB route-tile pinning.

Bit-exact with the fused finalize+combine tail (`sm103_moe_fc2_lamport_push.cu` and `k1_moex_tail.cu`),
preserving strictly lossless BF16 MoE combine and pure-BF16 speculative draft layers.

Wraps only FlashInfer `moe_swap_ab.launch_finalize_gemm` (FC2) with an isolated kernel cache,
composing cleanly with `sm103_moe_fc1_prefetch` (which wraps only `launch_gather_gemm` FC1).

Opt-in environment variables (all default OFF):
  - SGLANG_SM103_MOE_FC2_LAMPORT_PUSH               : `0` (off, default) | `1` (on) — push
                                                      single-local-expert rows directly from the
                                                      CuTeDSL FC2 epilogue into peer combine landing
                                                      buffers / `own_out`, skipping dense HBM writes
                                                      and skipping them in `sm103_fc2_push_fin_push`
                                                      (`skip_single=1`).
  - SGLANG_SM103_MOE_FC2_LAMPORT_PUSH_MIN_T         : Minimum `tokens_per_rank` to engage (default `0`).
  - SGLANG_SM103_MOE_FC2_LAMPORT_PUSH_WAVE          : `1` (default) | `0` — use the one-wave
                                                      `sm103_fc2_push_fin_push_wave` kernel whenever
                                                      grid <= 4 CTAs/SM.
  - SGLANG_SM103_MOE_FC2_LAMPORT_PUSH_WAVE_MAX_T    : Largest `tokens_per_rank` eligible for the
                                                      one-wave kernel (default `0` = no limit).
  - SGLANG_SM103_MOE_FC2_LAMPORT_PUSH_RESERVE_BYTES : Extra SMEM reserve in bytes for PDL
                                                      co-residency of the combine tail during FC2
                                                      (default `16384`).
  - SGLANG_SM103_MOE_FC2_LAMPORT_PUSH_FORCE_STATIC  : `1` (default) | `0` — force static schedule
                                                      (`use_clc_scheduler=False`) on FC2 when active
                                                      so the idle scheduler warp produces the push
                                                      metadata ring.
  - SGLANG_SM103_MOE_SWAPAB_ROUTE_TILE              : `0` (off/stock, default) | `16` | `32` | `64` | `128`
                                                      — pin the FlashInfer CuteDSL SwapAB MoE route
                                                      tile tactic on the A2A path.
  - SGLANG_SM103_MOE_SWAPAB_ROUTE_TILE_MAX_M        : Largest dispatched token count (`ep * T`) that
                                                      uses the pinned SwapAB tactic (default `0` = no limit).
  - SGLANG_SM103_MOE_FC2_LAMPORT_PUSH_DEBUG         : Diagnostic mode (`""` | `"noprod"` | `"nopush"` | `"noring"`).
"""
from __future__ import annotations

import ast
import contextlib
import functools
import hashlib
import importlib.util
import inspect
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, Callable, Iterator, NamedTuple, Optional, Sequence

try:
    import torch
except ImportError:  # pragma: no cover - allow pure-Python CPU L0 tests without torch
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_THIS_DIR = Path(__file__).resolve().parent
_CSRC = (
    _THIS_DIR / "sm103_moe_fc2_lamport_push.cu"
    if (_THIS_DIR / "sm103_moe_fc2_lamport_push.cu").is_file()
    else _THIS_DIR.parent / "csrc" / "sm103_moe_fc2_lamport_push.cu"
)

ENV_FC2_PUSH = "SGLANG_SM103_MOE_FC2_LAMPORT_PUSH"
ENV_FC2_PUSH_MIN_T = "SGLANG_SM103_MOE_FC2_LAMPORT_PUSH_MIN_T"
ENV_FC2_PUSH_WAVE = "SGLANG_SM103_MOE_FC2_LAMPORT_PUSH_WAVE"
ENV_FC2_PUSH_WAVE_MAX_T = "SGLANG_SM103_MOE_FC2_LAMPORT_PUSH_WAVE_MAX_T"
ENV_FC2_PUSH_RESERVE = "SGLANG_SM103_MOE_FC2_LAMPORT_PUSH_RESERVE_BYTES"
ENV_FC2_PUSH_FORCE_STATIC = "SGLANG_SM103_MOE_FC2_LAMPORT_PUSH_FORCE_STATIC"
ENV_CUTE_ROUTE_TILE = "SGLANG_SM103_MOE_SWAPAB_ROUTE_TILE"
ENV_CUTE_ROUTE_TILE_MAX_M = "SGLANG_SM103_MOE_SWAPAB_ROUTE_TILE_MAX_M"
ENV_FC2_PUSH_DEBUG = "SGLANG_SM103_MOE_FC2_LAMPORT_PUSH_DEBUG"
SUPPORTED_CUTE_ROUTE_TILES = (16, 32, 64, 128)

FC2_PUSH_STAGES = 2
FC2_PUSH_STAGING_BYTES = 4 * 32 * 64  # 8192 B: 4 epilogue warps x 32 rows x 64 B (XOR-swizzled)
DEFAULT_FC2_PUSH_RESERVE_BYTES = 16384  # 16 KB reserve -> route_tile=64 operand stages 9 -> 8
SM100_SMEM_CAPACITY_BYTES = 232448  # cutlass utils.get_smem_capacity_in_bytes("sm_100")

_FC2_PUSH_LOCK = threading.RLock()
_FC2_PUSH_HOOK_INSTALLED = False
_ORIG_LAUNCH_FINALIZE_GEMM: Any = None
_FC2_PUSH_KERNEL_CLS: Any = None
_FC2_PUSH_KERNEL_CACHE: dict[tuple, Any] = {}
_LOGGED_KEYS: set[Any] = set()

# Per-step handshake between moe_sort -> launch_finalize_gemm -> moe_unpermute -> try_fused_combine.
# Single-process per EP rank (mirrors k1_moe_a2a active dispatcher state).
_LAST_MOE_SORT: list[Optional[tuple[int, Any]]] = [None]  # (p2e_ptr, e2p_tensor)
_ACTIVE_FC2_PUSH: dict[int, tuple[int, int, int, bool]] = {}  # id(disp) -> (out_ptr, e2p_ptr, own_addr, frecv)
_STASHED_FC2_PUSH_OWN: dict[int, tuple[int, bool]] = {}  # id(disp) -> (own_addr, frecv)
_FC2_PUSH_TARGET_RESOLVER: list[Optional[Callable[..., Optional["Fc2PushTarget"]]]] = [None]
_FC2_PUSH_OVERRIDE_ACTIVE: list[bool] = [False]
_FC2_PUSH_OVERRIDE_ENABLED: list[bool] = [False]
_LAST_FALLBACK_REASON: list[Optional[str]] = [None]


class Fc2PushTarget(NamedTuple):
    """Runtime Lamport combine destination descriptors passed to the FC2 push FC2 epilogue."""

    ep: int
    rank: int
    mask_addr: int  # ws0 + rank * stride + mask_offset (uint64[T])
    land_addr: int  # ws0 + combine_landing_offset (rank 0 landing base; + s * stride for peer s)
    stride: int  # bytes between rank workspace slices
    own_addr: int  # combine input buffer [ep * T, H] bf16
    idx: Any = None  # expanded_idx_to_permuted_idx [ep * T, top_k] int32 contiguous
    frecv: bool = False


def _log_once(key: Any, msg: str, *args: Any) -> None:
    if key in _LOGGED_KEYS:
        return
    _LOGGED_KEYS.add(key)
    logger.info(msg, *args)


# ---------------------------------------------------------------------------
# Configuration parsing (pure Python; CPU-testable without GPU)
# ---------------------------------------------------------------------------


def parse_bool_env(raw: Optional[str], *, default: bool = False) -> bool:
    if raw is None:
        return default
    text = raw.strip().lower()
    if text == "":
        return default
    if text in ("1", "on", "true", "yes"):
        return True
    if text in ("0", "off", "false", "no"):
        return False
    raise ValueError(f"Expected boolean flag 0|1, got {raw!r}")


def parse_fc2_push_config(
    *,
    raw_enable: Optional[str] = None,
    raw_min_t: Optional[str] = None,
    raw_wave: Optional[str] = None,
    raw_reserve: Optional[str] = None,
    raw_force_static: Optional[str] = None,
    raw_debug: Optional[str] = None,
    raw_wave_max_t: Optional[str] = None,
    raw_route_tile: Optional[str] = None,
    raw_route_tile_max_m: Optional[str] = None,
) -> dict[str, Any]:
    """Parse all FC2 Lamport push env knobs into a validated config dict."""
    enabled = parse_bool_env(raw_enable, default=False)
    min_t_s = (raw_min_t or "0").strip() or "0"
    min_t = int(min_t_s)
    if min_t < 0:
        raise ValueError(f"{ENV_FC2_PUSH_MIN_T} must be >= 0, got {min_t}")

    wave = parse_bool_env(raw_wave, default=True)
    wave_max_t = int((raw_wave_max_t or "0").strip() or "0")
    if wave_max_t < 0:
        raise ValueError(f"{ENV_FC2_PUSH_WAVE_MAX_T} must be >= 0, got {wave_max_t}")

    reserve_s = (raw_reserve or str(DEFAULT_FC2_PUSH_RESERVE_BYTES)).strip() or str(
        DEFAULT_FC2_PUSH_RESERVE_BYTES
    )
    reserve_bytes = int(reserve_s)
    if reserve_bytes < 0 or (reserve_bytes % 16) != 0:
        raise ValueError(
            f"{ENV_FC2_PUSH_RESERVE} must be a non-negative multiple of 16, got {reserve_bytes}"
        )

    force_static = parse_bool_env(raw_force_static, default=True)

    rt_raw = (raw_route_tile or "0").strip().lower() or "0"
    if rt_raw in ("0", "off", "false", "none"):
        route_tile = 0
    else:
        route_tile = int(rt_raw)
        if route_tile not in SUPPORTED_CUTE_ROUTE_TILES:
            raise ValueError(
                f"{ENV_CUTE_ROUTE_TILE}={raw_route_tile!r}: expected 0 or one of "
                f"{SUPPORTED_CUTE_ROUTE_TILES}"
            )
    route_tile_max_m = int((raw_route_tile_max_m or "0").strip() or "0")
    if route_tile_max_m < 0:
        raise ValueError(f"{ENV_CUTE_ROUTE_TILE_MAX_M} must be >= 0, got {route_tile_max_m}")

    debug = (raw_debug or "").strip().lower()
    if debug not in ("", "noprod", "nopush", "noring"):
        raise ValueError(
            f"{ENV_FC2_PUSH_DEBUG}={debug!r}: expected '', 'noprod', 'nopush', or 'noring'"
        )

    return {
        "enabled": enabled,
        "min_t": min_t,
        "wave": wave,
        "wave_max_t": wave_max_t,
        "reserve_bytes": reserve_bytes,
        "force_static": force_static,
        "route_tile": route_tile,
        "route_tile_max_m": route_tile_max_m,
        "debug": debug,
    }


@functools.cache
def get_fc2_push_cfg() -> dict[str, Any]:
    try:
        cfg = parse_fc2_push_config(
            raw_enable=os.environ.get(ENV_FC2_PUSH),
            raw_min_t=os.environ.get(ENV_FC2_PUSH_MIN_T),
            raw_wave=os.environ.get(ENV_FC2_PUSH_WAVE),
            raw_reserve=os.environ.get(ENV_FC2_PUSH_RESERVE),
            raw_force_static=os.environ.get(ENV_FC2_PUSH_FORCE_STATIC),
            raw_debug=os.environ.get(ENV_FC2_PUSH_DEBUG),
            raw_wave_max_t=os.environ.get(ENV_FC2_PUSH_WAVE_MAX_T),
            raw_route_tile=os.environ.get(ENV_CUTE_ROUTE_TILE),
            raw_route_tile_max_m=os.environ.get(ENV_CUTE_ROUTE_TILE_MAX_M),
        )
    except ValueError as exc:
        logger.warning("sm103_moe_fc2_lamport_push: invalid env config (%s); disabling FC2 push", exc)
        return {
            "enabled": False,
            "min_t": 0,
            "wave": True,
            "wave_max_t": 0,
            "reserve_bytes": DEFAULT_FC2_PUSH_RESERVE_BYTES,
            "force_static": True,
            "route_tile": 0,
            "route_tile_max_m": 0,
            "debug": "",
        }
    if cfg["enabled"]:
        _log_once(
            "fc2_push_cfg",
            "sm103_moe_fc2_lamport_push: FC2 Lamport push enabled (min_t=%d, wave=%s, wave_max_t=%d, reserve=%d B, force_static=%s, route_tile=%d, route_tile_max_m=%d, debug=%r)",
            cfg["min_t"],
            cfg["wave"],
            cfg["wave_max_t"],
            cfg["reserve_bytes"],
            cfg["force_static"],
            cfg["route_tile"],
            cfg["route_tile_max_m"],
            cfg["debug"],
        )
    return cfg


def swap_ab_tactic_for_route_tile(route_tile: int, *, use_clc: bool = False) -> tuple:
    """Build a canonical FlashInfer 5-tuple SwapAB tactic for `route_tile`.

    Tactic layout:
      - FC1: `((128, tile), (1, 1), False)`, `k_steps = 4` for `tile >= 64` (keeps an 8-stage
        ring instead of auto `k_steps=8`), `None` for `tile < 64`.
      - FC2: `((256, tile), (2, 1), False)`, `k_steps = None` (2-CTA M256).
      - `use_clc = False` (static schedule; FC1 can still be overridden via `SGLANG_SM103_MOE_WS_FC1`).
    """
    tile = int(route_tile)
    if tile not in SUPPORTED_CUTE_ROUTE_TILES:
        raise ValueError(
            f"Unsupported SwapAB route_tile={tile}; expected one of {SUPPORTED_CUTE_ROUTE_TILES}"
        )
    k1 = 4 if tile >= 64 else None
    return (
        tile,
        ((128, tile), (1, 1), False),
        ((256, tile), (2, 1), False),
        (k1, None),
        bool(use_clc),
    )


def resolve_swap_ab_tactic(wrapper: Any = None, num_tokens: Optional[int] = None) -> Optional[tuple]:
    """Return pinned SwapAB tactic when `SGLANG_SM103_MOE_SWAPAB_ROUTE_TILE` is set, else `None`.

    Safe no-op (`None`) when env var is unset/0, when `wrapper` is not a W4A4 SwapAB wrapper, or
    when `num_tokens` exceeds `SGLANG_SM103_MOE_SWAPAB_ROUTE_TILE_MAX_M`.
    """
    cfg = get_fc2_push_cfg()
    tile = int(cfg["route_tile"])
    if tile == 0:
        return None
    max_m = int(cfg["route_tile_max_m"])
    if max_m > 0 and num_tokens is not None and int(num_tokens) > max_m:
        _log_once(
            ("route_tile_skip", int(num_tokens)),
            "sm103_moe_fc2_lamport_push: route tile pin skipped (m=%d > %s=%d; default tactic)",
            int(num_tokens),
            ENV_CUTE_ROUTE_TILE_MAX_M,
            max_m,
        )
        return None
    if wrapper is not None:
        if not getattr(wrapper, "swap_ab", False):
            return None
        if getattr(wrapper, "quant_mode", "w4a4") != "w4a4":
            return None
        if getattr(wrapper, "routing_weights_before_fc2", False):
            return None
    tactic = swap_ab_tactic_for_route_tile(tile)
    _log_once(
        ("route_tile_tactic", tile),
        "sm103_moe_fc2_lamport_push: SGLANG_SM103_MOE_SWAPAB_ROUTE_TILE=%d pinning SwapAB tactic -> %s",
        tile,
        tactic,
    )
    return tactic


def fc2_push_enabled() -> bool:
    if _FC2_PUSH_OVERRIDE_ACTIVE[0]:
        return _FC2_PUSH_OVERRIDE_ENABLED[0]
    return bool(get_fc2_push_cfg()["enabled"])


def last_fallback_reason() -> Optional[str]:
    """Return the most recent FC2 push fallback reason string (or None if last call engaged/inactive)."""
    return _LAST_FALLBACK_REASON[0]


def clear_config_caches() -> None:
    """Reset cached env-var configs & one-time log dedup keys (for tests)."""
    get_fc2_push_cfg.cache_clear()
    _LOGGED_KEYS.clear()
    _LAST_FALLBACK_REASON[0] = None


# ---------------------------------------------------------------------------
# Pure-Python FC2 push geometry, SMEM planner, Lamport sentinel & partition math
# ---------------------------------------------------------------------------


def fc2_push_meta_rows(route_tile: int) -> int:
    return max(32, int(route_tile))


def fc2_push_scratch_bytes(route_tile: int, reserve_bytes: int = DEFAULT_FC2_PUSH_RESERVE_BYTES) -> int:
    """Total epilogue_scratch bytes reserved by FC2 push (staging + 2-stage ring + mbarriers + reserve)."""
    return FC2_PUSH_STAGING_BYTES + FC2_PUSH_STAGES * fc2_push_meta_rows(route_tile) * 16 + 64 + int(reserve_bytes)


def compute_fc2_push_smem_stages(
    *,
    mma_m: int = 256,
    route_tile: int = 64,
    tile_k: int = 256,
    reserve_bytes: int = DEFAULT_FC2_PUSH_RESERVE_BYTES,
    enable_fc2_push: bool = True,
    operand_alignment: int = 1024,
    capacity: int = SM100_SMEM_CAPACITY_BYTES,
) -> dict[str, int]:
    """Mirror Sm100BlockScaledGroupedGemmKernel's SMEM stage calculation for NVFP4 FC2.

    Verifies that at route_tile=64, M256, tile_k=256, reserving 16 KB (`DEFAULT_FC2_PUSH_RESERVE_BYTES`)
    drops operand stages cleanly from `9 -> 8` for PDL co-residency of `finPush`.
    """
    channel_tiles = max(1, mma_m // 256)
    cta_group_size = mma_m // channel_tiles // 128
    allocated_n = max(32, route_tile)
    # NVFP4 weights (4-bit) + NVFP4 activations (4-bit) + E4M3 SF16 scales (8-bit)
    stage_bytes = (
        128 * tile_k * 4 // 8 * channel_tiles
        + (allocated_n // cta_group_size) * tile_k * 4 // 8
        + (128 * tile_k // 16) * (channel_tiles + max(1, allocated_n // 128))
    )
    acc_stages = 2
    min_scratch = fc2_push_scratch_bytes(route_tile, reserve_bytes) if enable_fc2_push else 0
    scratch_bytes = max(128 * 4, min_scratch)

    def _meta_bytes(stages: int) -> int:
        return (((stages * 2 + acc_stages * 2) * 8 + 4 + 127) // 128) * 128 + operand_alignment

    stages = (capacity - scratch_bytes) // stage_bytes
    while stages > 0 and (stages * stage_bytes + scratch_bytes + _meta_bytes(stages) > capacity):
        stages -= 1
    return {
        "stage_bytes": stage_bytes,
        "scratch_bytes": scratch_bytes,
        "num_stages": stages,
        "used_bytes": stages * stage_bytes + scratch_bytes + _meta_bytes(stages),
        "free_bytes": capacity - (stages * stage_bytes + scratch_bytes + _meta_bytes(stages)),
    }


def canon_bf16_lane(u16: int) -> int:
    """Canonicalize one bf16 16-bit lane: 0xFFFF -> 0x7FFF (avoiding Lamport sentinel)."""
    v = u16 & 0xFFFF
    return 0x7FFF if v == 0xFFFF else v


def canon_bf16x2_word_ptx_formula(word: int, canon_mask: int = 0xFFFFFFFF) -> int:
    """Exact bit-level formula executed by `_fc2_push_partial_word` inline PTX:

        t = ((v & 0x7FFF7FFF) + 0x00010001) & v & 0x80008000 & canon_mask
        out = v ^ t

    Maps every 0xFFFF bf16 lane to 0x7FFF when canon_mask==0xFFFFFFFF, with zero cross-lane carry,
    and leaves every other bit pattern untouched (identity when canon_mask==0).
    """
    v = word & 0xFFFFFFFF
    m = canon_mask & 0xFFFFFFFF
    t = ((v & 0x7FFF7FFF) + 0x00010001) & 0xFFFFFFFF
    t = t & v & 0x80008000 & m
    return (v ^ t) & 0xFFFFFFFF


def compute_lamport_row_byte_offset(
    *,
    source_rank: int,
    slot: int,
    ep_rank: int,
    tokens_per_rank: int,
    hidden_size: int,
    land_addr: int,
    ws_stride: int,
    own_addr: int,
) -> tuple[int, int]:
    """Compute `(mode, dest_row_addr)` matching BOTH `_fc2_push_produce` AND `sm103_moe_fc2_lamport_push.cu`.

    mode 1: remote peer `source_rank != ep_rank` -> `land_addr + source_rank * ws_stride + (ep_rank * T + slot) * H * 2`
    mode 2: own rank `source_rank == ep_rank`    -> `own_addr + (ep_rank * T + slot) * H * 2`
    """
    row_bytes = hidden_size * 2
    offset = (ep_rank * tokens_per_rank + slot) * row_bytes
    if source_rank == ep_rank:
        return 2, own_addr + offset
    return 1, land_addr + source_rank * ws_stride + offset


def classify_fc2_push_partition(
    e2p: Sequence[Sequence[int]],
    recv_source_mask: Sequence[int],
    *,
    ep_rank: int,
    ep_size: int,
    tokens_per_rank: int,
) -> dict[str, list[tuple[int, int]]]:
    """Partition all receive rows `(s, t)` into FC2 push-pushed vs `finPush(skip_single=1)` sets.

    Verifies the exact disjoint partition invariant between `_fc2_push_produce` and `sm103_moe_fc2_lamport_push.cu`:
      - Masked rows (`(recv_source_mask[t] >> s) & 1 != 0`):
          * `valid_k_count == 1`: pushed by FC2 epilogue (`pushed_own` if `s == ep_rank` else `pushed_remote`),
            skipped by `finPush(skip_single=1)`.
          * `valid_k_count >= 2`: dense-written by FC2 (`mode=0`), finalized + pushed by `finPush`.
          * `valid_k_count == 0`: no permuted row in FC2, zero-row pushed by `finPush`.
      - Unmasked rows (`(recv_source_mask[t] >> s) & 1 == 0`): ignored by BOTH FC2 push and `finPush`.
    """
    pushed_remote: list[tuple[int, int]] = []
    pushed_own: list[tuple[int, int]] = []
    finpush_multi_k: list[tuple[int, int]] = []
    finpush_zero_k: list[tuple[int, int]] = []
    unmasked: list[tuple[int, int]] = []

    for s in range(ep_size):
        for t in range(tokens_per_rank):
            r = s * tokens_per_rank + t
            bit = (int(recv_source_mask[t]) >> s) & 1
            if bit == 0:
                unmasked.append((s, t))
                continue
            valid_cnt = sum(1 for pi in e2p[r] if int(pi) >= 0)
            if valid_cnt == 1:
                if s == ep_rank:
                    pushed_own.append((s, t))
                else:
                    pushed_remote.append((s, t))
            elif valid_cnt >= 2:
                finpush_multi_k.append((s, t))
            else:
                finpush_zero_k.append((s, t))

    return {
        "pushed_remote": pushed_remote,
        "pushed_own": pushed_own,
        "finpush_multi_k": finpush_multi_k,
        "finpush_zero_k": finpush_zero_k,
        "unmasked": unmasked,
    }


def can_use_wave_finpush(tokens_per_rank: int, hidden_size: int, sm_count: int) -> bool:
    """True iff one-wave `finPushWaveKernel` grid fits in one resident wave (`<= 4` CTAs/SM)."""
    return tokens_per_rank > 0 and hidden_size % 1024 == 0 and (
        tokens_per_rank * (hidden_size // 1024) <= 4 * sm_count
    )


# ---------------------------------------------------------------------------
# FlashInfer `moe_swap_ab_kernel.py` FC2 push source transform
# ---------------------------------------------------------------------------

_FC2_PUSH_PTX_AND_CONSTS = '''
# ---- SM103 FC2 Lamport push: FC2-epilogue direct Lamport combine push helpers ----

@dsl_user_op
def _fc2_push_partial_word(word, w, canon_mask, *, loc=None, ip=None):
    """FC2 push: one bf16x2 FC2 word (x_lo, x_hi) -> bf16x2 one-k partial matching sm103_moe_fc2_lamport_push:
    exact bf16->f32, fma.rn.ftz.f32x2(w, x, +0), cvt.rn.bf16x2.f32, and remote 0xFFFF -> 0x7FFF."""
    return cutlass.Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Uint32(word).ir_value(loc=loc, ip=ip),
                cutlass.Float32(w).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(canon_mask).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .b32 xl, xh, t; .reg .b64 xv, wv, zv, pv; .reg .f32 pl, ph;"
            " shl.b32 xl, $1, 16; and.b32 xh, $1, 0xFFFF0000;"
            " mov.b64 xv, {xl, xh}; mov.b64 wv, {$2, $2}; mov.b64 zv, 0;"
            " fma.rn.ftz.f32x2 pv, wv, xv, zv;"
            " mov.b64 {pl, ph}, pv;"
            " cvt.rn.bf16x2.f32 $0, ph, pl;"
            " and.b32 t, $0, 0x7FFF7FFF; add.u32 t, t, 0x00010001; and.b32 t, t, $0;"
            " and.b32 t, t, 0x80008000; and.b32 t, t, $3; xor.b32 $0, $0, t; }",
            "=r,r,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fc2_push_store_v4(address, w0, w1, w2, w3, *, loc=None, ip=None):
    """FC2 push: 16-byte Lamport vector store (`st.volatile.global.v4.u32`), 32-bit single-copy atomic."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(address).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
        ],
        "st.volatile.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


_FC2_PUSH_STAGES = 2
_FC2_PUSH_STAGING_BYTES = 4 * 32 * 64
_FC2_PUSH_DEPENDENT_RESERVE = 16384


def _fc2_push_meta_rows(route_tile):
    return max(32, route_tile)


def _fc2_push_scratch_bytes(route_tile):
    return _FC2_PUSH_STAGING_BYTES + _FC2_PUSH_STAGES * _fc2_push_meta_rows(route_tile) * 16 + 64

'''

_FC2_PUSH_EPILOGUE_METHODS = '''    @cute.jit
    def _fc2_push_row(self, meta, row, channel_start):
        """FC2 push: (mode, route weight, destination incl. CTA channel offset) from metadata ring."""
        if cutlass.const_expr(self.fc2_push_debug == "noring"):
            return cutlass.Int32(0), cutlass.Float32(0.0), cutlass.Int64(channel_start * 2)
        mode = meta[row * 4]
        scale = cute.recast_tensor(meta, cutlass.Float32)[row * 4 + 1]
        dest = (cutlass.Int64(meta[row * 4 + 3]) << cutlass.Int64(32)) | (
            cutlass.Int64(meta[row * 4 + 2]) & cutlass.Int64(0xFFFFFFFF)
        )
        return mode, scale, dest + cutlass.Int64(channel_start * 2)

    @cute.jit
    def _fc2_push_push(
        self, converted, mode, scale, staging, st_mode, st_dest, channel_ok, tidx
    ):
        """FC2 push: warp-local XOR-swizzled transpose + st.volatile.global.v4.u32 combine push."""
        warp = (tidx // 32) % 4
        lane = tidx % 32
        words = cute.make_rmem_tensor((16,), cutlass.Uint32)
        for i in cutlass.range_constexpr(16):
            words[i] = cutlass.Uint32(0)
        if mode != 0:
            xw = cute.recast_tensor(converted, cutlass.Uint32)
            canon_mask = cutlass.Uint32(
                cutlass.select_(mode == 1, cutlass.Uint32(0xFFFFFFFF), cutlass.Uint32(0))
            )
            for i in cutlass.range_constexpr(16):
                words[i] = _fc2_push_partial_word(xw[i], scale, canon_mask)
        stage = cute.make_tensor(
            staging.iterator + cute.assume(warp * 512, divby=512), cute.make_layout((512,))
        )
        if mode != 0:
            for j in cutlass.range_constexpr(4):
                slot = j ^ ((lane >> 1) & 3)
                cute.autovec_copy(
                    cute.make_tensor(words.iterator + j * 4, cute.make_layout((4,))),
                    cute.make_tensor(
                        stage.iterator + cute.assume(lane * 16 + slot * 4, divby=4),
                        cute.make_layout((4,)),
                    ),
                )
        cute.arch.sync_warp()
        chunk = lane % 4
        for i in cutlass.range_constexpr(4):
            src = i * 8 + lane // 4
            row_mode = st_mode[i]
            row_dest = st_dest[i]
            if (row_mode != 0) & channel_ok:
                vec = cute.make_rmem_tensor((4,), cutlass.Uint32)
                slot = chunk ^ ((src >> 1) & 3)
                cute.autovec_copy(
                    cute.make_tensor(
                        stage.iterator + cute.assume(src * 16 + slot * 4, divby=4),
                        cute.make_layout((4,)),
                    ),
                    vec,
                )
                _fc2_push_store_v4(
                    row_dest + cutlass.Int64(warp * 64 + chunk * 16),
                    vec[0],
                    vec[1],
                    vec[2],
                    vec[3],
                )
        cute.arch.sync_warp()

'''

_FC2_PUSH_PRODUCE_METHOD = '''    @cute.jit
    def _fc2_push_produce(
        self,
        meta,
        token_mapping,
        token_final_scales,
        fc2_push_idx,
        fc2_push_mask,
        fc2_push_land,
        fc2_push_stride,
        fc2_push_own,
        fc2_push_rank,
        row_bytes,
        route_start,
        valid,
        lane,
    ):
        """FC2 push: scheduler warp computes tile push metadata into ring stage `meta` (4 Int32/row).

        Matches `sm103_moe_fc2_lamport_push.cu`: pushes iff receive row r = s*T+t has bit s set in
        `recv_source_mask[t]` AND `fc2_push_idx[r][0..top_k)` has exactly one valid (`>= 0`) entry.
        Mode 1 = remote peer Lamport combine landing row; mode 2 = own combine input buffer;
        mode 0 = write dense permuted GEMM2 row as usual.
        """
        tokens_per_rank = cutlass.Int32(token_final_scales.shape[0]) // cutlass.Int32(self.fc2_push)
        num_expanded = cutlass.Int32(token_final_scales.shape[0]) * self.top_k
        metaf = cute.recast_tensor(meta, cutlass.Float32)
        n = _fc2_push_meta_rows(self.route_tile) // 32
        expanded = cute.make_rmem_tensor((n,), cutlass.Int32)
        for j in cutlass.range_constexpr(n):
            expanded[j] = cutlass.Int32(-1)
            if j * 32 + lane < valid:
                expanded[j] = token_mapping[route_start + j * 32 + lane]
        receive = cute.make_rmem_tensor((n,), cutlass.Int32)
        kslot = cute.make_rmem_tensor((n,), cutlass.Int32)
        live = cute.make_rmem_tensor((n,), cutlass.Int32)
        idx_rows = cute.make_rmem_tensor((n, self.top_k), cutlass.Int32)
        masks = cute.make_rmem_tensor((n,), cutlass.Int64)
        scales = cute.make_rmem_tensor((n,), cutlass.Float32)
        for j in cutlass.range_constexpr(n):
            e = expanded[j]
            ok = (e >= 0) & (e < num_expanded)
            e = cutlass.select_(ok, e, cutlass.Int32(0))
            rr = e // self.top_k
            receive[j] = rr
            kslot[j] = e - rr * self.top_k
            live[j] = cutlass.select_(ok, cutlass.Int32(1), cutlass.Int32(0))
            cute.autovec_copy(
                cute.make_tensor(
                    fc2_push_idx.iterator + cute.assume(rr * self.top_k, divby=self.top_k),
                    cute.make_layout((self.top_k,)),
                ),
                idx_rows[j, None],
            )
            masks[j] = fc2_push_mask[rr - (rr // tokens_per_rank) * tokens_per_rank]
            scales[j] = cutlass.Float32(token_final_scales[rr, kslot[j]])
        for j in cutlass.range_constexpr(n):
            r = j * 32 + lane
            rr = receive[j]
            count = cutlass.Int32(0)
            for jj in cutlass.range_constexpr(self.top_k):
                if idx_rows[j, jj] >= 0:
                    count = count + 1
            source = rr // tokens_per_rank
            slot = rr - source * tokens_per_rank
            bit = (masks[j] >> cutlass.Int64(source)) & cutlass.Int64(1)
            mode = cutlass.Int32(0)
            dest = cutlass.Int64(0)
            if (live[j] != 0) & (count == 1) & (bit != cutlass.Int64(0)):
                offset = cutlass.Int64(fc2_push_rank * tokens_per_rank + slot) * cutlass.Int64(row_bytes)
                if source == fc2_push_rank:
                    mode = cutlass.Int32(2)
                    dest = fc2_push_own + offset
                else:
                    mode = cutlass.Int32(1)
                    dest = fc2_push_land + cutlass.Int64(source) * fc2_push_stride + offset
            meta[r * 4] = mode
            metaf[r * 4 + 1] = scales[j]
            meta[r * 4 + 2] = cutlass.Int32(dest & cutlass.Int64(0xFFFFFFFF))
            meta[r * 4 + 3] = cutlass.Int32(dest >> cutlass.Int64(32))

'''


def _replace_exact(src: str, old: str, new: str, tag: str) -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise RuntimeError(f"fc2_push transform [{tag}]: expected 1 occurrence, found {cnt}")
    return src.replace(old, new, 1)


def transform_moe_swap_ab_kernel_for_fc2_push(src: str) -> str:
    """Transform stock FlashInfer `moe_swap_ab_kernel.py` to support FC2 Lamport push FC2 push.

    Preserves 100% of FlashInfer's SM103 `native_mma_k=96` mainloop, TMEM layout, and
    non-FC2 push codepaths while injecting:
      - `_fc2_push_partial_word` (bit-exact `fma.rn.ftz.f32x2` + `cvt.rn.bf16x2.f32` + `0xFFFF->0x7FFF`)
      - `_fc2_push_store_v4` (`st.volatile.global.v4.u32`)
      - 2-stage metadata ring produced by the idle static-schedule `schedule_warp`
      - 16 KB (`_FC2_PUSH_DEPENDENT_RESERVE`) SMEM reserve dropping `route_tile=64` stages `9 -> 8`
      - Warp-local XOR-swizzled 32x64 B staging + dense-write skip for pushed single-k rows.
    """
    out = src

    # 1. Rewrite both parent-relative (`from ..`) and sibling-relative (`from .`) imports
    #    so the disk-cached `.py` module imports cleanly from any cache directory.
    out = re.sub(
        r"^from \.\.([A-Za-z_][A-Za-z0-9_.]*) import\b",
        r"from flashinfer.fused_moe.cute_dsl.\1 import",
        out,
        flags=re.MULTILINE,
    )
    out = re.sub(
        r"^from \.([A-Za-z_][A-Za-z0-9_.]*) import\b",
        r"from flashinfer.fused_moe.cute_dsl.blackwell.\1 import",
        out,
        flags=re.MULTILINE,
    )

    # 2. Ensure `T` is imported alongside `dsl_user_op` from `cutlass.cutlass_dsl`.
    if "from cutlass.cutlass_dsl import T, dsl_user_op" not in out:
        out = _replace_exact(
            out,
            "from cutlass.cutlass_dsl import dsl_user_op",
            "from cutlass.cutlass_dsl import T, dsl_user_op",
            "import_T",
        )

    # 3. Inject FC2 push inline PTX ops & constants right before Sm100BlockScaledMoeEpilogue.
    out = _replace_exact(
        out,
        "class Sm100BlockScaledMoeEpilogue:",
        _FC2_PUSH_PTX_AND_CONSTS + "class Sm100BlockScaledMoeEpilogue:",
        "inject_fc2_push_ptx_helpers",
    )

    # 4. Initialize `self.fc2_push_ep = 0` and `self.fc2_push_debug = ""` on Sm100BlockScaledMoeEpilogue.
    out = _replace_exact(
        out,
        "        self.bulk_stages = 0",
        '        self.bulk_stages = 0\n        self.fc2_push_ep = 0\n        self.fc2_push_debug = ""',
        "epilogue_init_fc2_push_attrs",
    )

    # 5. Inject `_fc2_push_row` and `_fc2_push_push` right before `_scale_pack_transpose`.
    out = _replace_exact(
        out,
        "    @cute.jit\n    def _scale_pack_transpose(",
        _FC2_PUSH_EPILOGUE_METHODS + "    @cute.jit\n    def _scale_pack_transpose(",
        "inject_epilogue_fc2_push_methods",
    )

    # 6. Extend `_run_token_group` signature & BF16 scatter branch for dense skip + `_fc2_push_push`.
    out = _replace_exact(
        out,
        """        release_acc: cutlass.Constexpr = False,
        acc_pipeline=None,
        acc_state=None,
    ):""",
        """        release_acc: cutlass.Constexpr = False,
        acc_pipeline=None,
        acc_state=None,
        fc2_push_mode=None,
        fc2_push_scale=None,
        fc2_push_staging=None,
        fc2_push_st_mode=None,
        fc2_push_st_dest=None,
    ):""",
        "run_token_group_sig",
    )

    out = _replace_exact(
        out,
        """            if token_start + lane < valid_tokens:
                output_row = route_start + token_start + lane
                if cutlass.const_expr(self.scatter_output):
                    output_row = fc2_output_row
                for half in cutlass.range_constexpr(2):
                    channel = channel_start + warp * 32 + half * 16
                    if channel < output_tensor.shape[1]:
                        values = cute.make_tensor(
                            converted.iterator + half * 16, cute.make_layout((16,))
                        )
                        self._store_converted(
                            values, output_tensor, output_row, channel
                        )""",
        """            dense = token_start + lane < valid_tokens
            if cutlass.const_expr(self.fc2_push_ep > 0):
                dense = dense & (fc2_push_mode == 0)
            if dense:
                output_row = route_start + token_start + lane
                if cutlass.const_expr(self.scatter_output):
                    output_row = fc2_output_row
                for half in cutlass.range_constexpr(2):
                    channel = channel_start + warp * 32 + half * 16
                    if channel < output_tensor.shape[1]:
                        values = cute.make_tensor(
                            converted.iterator + half * 16, cute.make_layout((16,))
                        )
                        self._store_converted(
                            values, output_tensor, output_row, channel
                        )
            if cutlass.const_expr(self.fc2_push_ep > 0 and self.fc2_push_debug != "nopush"):
                self._fc2_push_push(
                    converted,
                    fc2_push_mode,
                    fc2_push_scale,
                    fc2_push_staging,
                    fc2_push_st_mode,
                    fc2_push_st_dest,
                    channel_start < output_tensor.shape[1],
                    tidx,
                )""",
        "run_token_group_fc2_push_push",
    )

    # 7. Extend `Sm100BlockScaledMoeEpilogue.run` with `fc2_push_meta=None` and up-front metadata load.
    out = _replace_exact(
        out,
        """        acc_pipeline=None,
        acc_state=None,
        tma_output=None,
    ):""",
        """        acc_pipeline=None,
        acc_state=None,
        tma_output=None,
        fc2_push_meta=None,
    ):""",
        "epilogue_run_sig",
    )

    out = _replace_exact(
        out,
        """            uniform_scale = alpha
            if cutlass.const_expr(
                self.final_scale_dtype in (cutlass.BFloat16, cutlass.Float16)
            ):
                uniform_scale = cutlass.Float32(self.final_scale_dtype(uniform_scale))
            for group in cutlass.range_constexpr(groups):
                if group * 32 < valid_tokens:
                    self._run_token_group(
                        acc_tensor,
                        output_tensor,
                        output_sf_tensor,
                        alpha,
                        norm_const,
                        per_token_scale,
                        token_mapping,
                        channel_start,
                        route_start,
                        valid_tokens,
                        tidx,
                        smem_scratch,
                        group * 32,
                        (
                            output_rows[group]
                            if cutlass.const_expr(self.use_fused_finalize)
                            else route_start + group * 32 + lane
                        ),
                        (
                            output_scales[group]
                            if cutlass.const_expr(
                                self.use_per_token_scale or self.use_fused_finalize
                            )
                            else uniform_scale
                        ),
                    )""",
        """            uniform_scale = alpha
            if cutlass.const_expr(
                self.final_scale_dtype in (cutlass.BFloat16, cutlass.Float16)
            ):
                uniform_scale = cutlass.Float32(self.final_scale_dtype(uniform_scale))
            fc2_push_staging = None
            own_mode = None
            own_scale = None
            st_mode = None
            st_dest = None
            if cutlass.const_expr(self.fc2_push_ep > 0):
                fc2_push_staging = cute.make_tensor(
                    cute.recast_ptr(smem_scratch, dtype=cutlass.Uint32),
                    cute.make_layout((_FC2_PUSH_STAGING_BYTES // 4,)),
                )
                own_mode = cute.make_rmem_tensor((groups,), cutlass.Int32)
                own_scale = cute.make_rmem_tensor((groups,), cutlass.Float32)
                st_mode = cute.make_rmem_tensor((groups, 4), cutlass.Int32)
                st_dest = cute.make_rmem_tensor((groups, 4), cutlass.Int64)
                for group in cutlass.range_constexpr(groups):
                    m_, s_, _d = self._fc2_push_row(fc2_push_meta, group * 32 + lane, channel_start)
                    own_mode[group] = m_
                    own_scale[group] = s_
                    for i in cutlass.range_constexpr(4):
                        m2, _s2, d2 = self._fc2_push_row(
                            fc2_push_meta, group * 32 + i * 8 + lane // 4, channel_start
                        )
                        st_mode[group, i] = m2
                        st_dest[group, i] = d2
            for group in cutlass.range_constexpr(groups):
                fc2_push_mode = None
                fc2_push_scale = None
                fc2_push_st_mode = None
                fc2_push_st_dest = None
                if cutlass.const_expr(self.fc2_push_ep > 0):
                    fc2_push_mode = own_mode[group]
                    fc2_push_scale = own_scale[group]
                    fc2_push_st_mode = st_mode[group, None]
                    fc2_push_st_dest = st_dest[group, None]
                if group * 32 < valid_tokens:
                    self._run_token_group(
                        acc_tensor,
                        output_tensor,
                        output_sf_tensor,
                        alpha,
                        norm_const,
                        per_token_scale,
                        token_mapping,
                        channel_start,
                        route_start,
                        valid_tokens,
                        tidx,
                        smem_scratch,
                        group * 32,
                        (
                            output_rows[group]
                            if cutlass.const_expr(self.use_fused_finalize)
                            else route_start + group * 32 + lane
                        ),
                        (
                            output_scales[group]
                            if cutlass.const_expr(
                                self.use_per_token_scale or self.use_fused_finalize
                            )
                            else uniform_scale
                        ),
                        fc2_push_mode=fc2_push_mode,
                        fc2_push_scale=fc2_push_scale,
                        fc2_push_staging=fc2_push_staging,
                        fc2_push_st_mode=fc2_push_st_mode,
                        fc2_push_st_dest=fc2_push_st_dest,
                    )""",
        "epilogue_run_fc2_push_meta",
    )

    # 8. Extend `Sm100BlockScaledGroupedGemmKernel.__init__` with `fc2_push`, `fc2_push_reserve_bytes`, `fc2_push_debug`.
    out = _replace_exact(
        out,
        """        activation_cache_policy=0,
        enable_iket=False,
    ):""",
        """        activation_cache_policy=0,
        enable_iket=False,
        fc2_push=0,
        fc2_push_reserve_bytes=_FC2_PUSH_DEPENDENT_RESERVE,
        fc2_push_debug="",
    ):
        self.fc2_push = int(fc2_push or 0)
        if self.fc2_push and (
            not scatter_output
            or use_fused_finalize
            or activation_type is not None
            or output_dtype is not cutlass.BFloat16
            or generate_sfc
            or use_per_token_scale
            or mma_tiler_mnk[1] >= 128
            or mma_tiler_mnk[0] not in (128, 256, 512)
            or not (1 <= top_k <= 8)
            or not (1 < self.fc2_push <= 64)
            or use_clc_scheduler
        ):
            raise ValueError(
                "FC2 push needs an unfused BF16 FC2 (scatter epilogue, route_tile < 128, "
                "top_k <= 8, static schedule) and 2..64 EP ranks"
            )
        self.fc2_push_scratch_bytes = (
            _fc2_push_scratch_bytes(mma_tiler_mnk[1]) + int(fc2_push_reserve_bytes)
            if self.fc2_push
            else 0
        )
        self.fc2_push_debug = str(fc2_push_debug or "") if self.fc2_push else "" """,
        "kernel_init_fc2_push_args",
    )

    # Wire `min_scratch_bytes=self.fc2_push_scratch_bytes` into `_select_k_steps` call in `__init__`.
    out = _replace_exact(
        out,
        """            k_steps = self._select_k_steps(
                mma_tiler_mnk,
                activation_dtype,
                weight_dtype,
                sf_vec_size,
                num_stages,
                overlap_activation_accumulators,
                max_release_cols,
                self.bulk_output_bytes,
                use_clc_scheduler,
                num_tile_info_stages,
                self.operand_alignment,
                self.gather_input,
            )""",
        """            k_steps = self._select_k_steps(
                mma_tiler_mnk,
                activation_dtype,
                weight_dtype,
                sf_vec_size,
                num_stages,
                overlap_activation_accumulators,
                max_release_cols,
                self.bulk_output_bytes,
                use_clc_scheduler,
                num_tile_info_stages,
                self.operand_alignment,
                self.gather_input,
                min_scratch_bytes=self.fc2_push_scratch_bytes,
            )""",
        "kernel_init_select_k_steps",
    )

    # Attach `fc2_push_ep` and `fc2_push_debug` onto `self.epilogue` right after epilogue construction.
    out = _replace_exact(
        out,
        """            sf_dtype=sf_dtype,
            generate_sfc=generate_sfc,
        )""",
        """            sf_dtype=sf_dtype,
            generate_sfc=generate_sfc,
        )
        self.epilogue.fc2_push_ep = self.fc2_push
        self.epilogue.fc2_push_debug = self.fc2_push_debug""",
        "kernel_init_epilogue_fc2_push",
    )

    # 9. Thread `min_scratch_bytes=0` through SMEM planners (`_epilogue_storage`,
    #    `_operand_stage_capacity`, `_k_stage_capacity`, `_select_k_steps`, `_configure_pipeline_storage`).
    out = _replace_exact(
        out,
        """    @staticmethod
    def _epilogue_storage(available_bytes, element_bytes):
        if element_bytes:
            # Supported TMEM/stmatrix slabs, in preference order.
            for tokens, stages in ((64, 2), (32, 1)):
                scratch_bytes = tokens * 128 * stages * element_bytes
                if scratch_bytes <= available_bytes:
                    return tokens, stages, scratch_bytes
        return 0, 0, 128 * 4""",
        """    @staticmethod
    def _epilogue_storage(available_bytes, element_bytes, min_scratch_bytes=0):
        if element_bytes:
            # Supported TMEM/stmatrix slabs, in preference order.
            for tokens, stages in ((64, 2), (32, 1)):
                scratch_bytes = tokens * 128 * stages * element_bytes
                if scratch_bytes <= available_bytes:
                    return tokens, stages, max(scratch_bytes, min_scratch_bytes)
        return 0, 0, max(128 * 4, min_scratch_bytes)""",
        "epilogue_storage_min_scratch",
    )

    out = _replace_exact(
        out,
        """    def _operand_stage_capacity(
        cls,
        stage_bytes,
        bulk_output_bytes,
        acc_stages,
        use_clc_scheduler,
        num_tile_info_stages,
        operand_alignment=128,
        gather_input=False,
    ):""",
        """    def _operand_stage_capacity(
        cls,
        stage_bytes,
        bulk_output_bytes,
        acc_stages,
        use_clc_scheduler,
        num_tile_info_stages,
        operand_alignment=128,
        gather_input=False,
        min_scratch_bytes=0,
    ):""",
        "operand_stage_capacity_sig",
    )

    out = _replace_exact(
        out,
        "        _, _, scratch_bytes = cls._epilogue_storage(available, bulk_output_bytes)",
        "        _, _, scratch_bytes = cls._epilogue_storage(available, bulk_output_bytes, min_scratch_bytes)",
        "operand_stage_capacity_body",
    )

    out = _replace_exact(
        out,
        """    def _k_stage_capacity(
        cls,
        mma_tiler_mnk,
        activation_dtype,
        weight_dtype,
        sf_vec_size,
        max_release_cols,
        bulk_output_bytes,
        use_clc_scheduler,
        num_tile_info_stages,
        operand_alignment=128,
        gather_input=False,
    ):""",
        """    def _k_stage_capacity(
        cls,
        mma_tiler_mnk,
        activation_dtype,
        weight_dtype,
        sf_vec_size,
        max_release_cols,
        bulk_output_bytes,
        use_clc_scheduler,
        num_tile_info_stages,
        operand_alignment=128,
        gather_input=False,
        min_scratch_bytes=0,
    ):""",
        "k_stage_capacity_sig",
    )

    out = _replace_exact(
        out,
        """        return cls._operand_stage_capacity(
            stage_bytes,
            bulk_output_bytes,
            acc_stages,
            use_clc_scheduler,
            num_tile_info_stages,
            operand_alignment,
            gather_input,
        ), can_overlap""",
        """        return cls._operand_stage_capacity(
            stage_bytes,
            bulk_output_bytes,
            acc_stages,
            use_clc_scheduler,
            num_tile_info_stages,
            operand_alignment,
            gather_input,
            min_scratch_bytes,
        ), can_overlap""",
        "k_stage_capacity_body",
    )

    out = _replace_exact(
        out,
        """    def _select_k_steps(
        cls,
        mma_tiler_mnk,
        activation_dtype,
        weight_dtype,
        sf_vec_size,
        num_stages,
        overlap_activation_accumulators,
        max_release_cols,
        bulk_output_bytes,
        use_clc_scheduler,
        num_tile_info_stages,
        operand_alignment=128,
        gather_input=False,
    ):""",
        """    def _select_k_steps(
        cls,
        mma_tiler_mnk,
        activation_dtype,
        weight_dtype,
        sf_vec_size,
        num_stages,
        overlap_activation_accumulators,
        max_release_cols,
        bulk_output_bytes,
        use_clc_scheduler,
        num_tile_info_stages,
        operand_alignment=128,
        gather_input=False,
        min_scratch_bytes=0,
    ):""",
        "select_k_steps_sig",
    )

    out = _replace_exact(
        out,
        """            stage_capacity, can_overlap = cls._k_stage_capacity(
                (logical_m, route_tile, tile_k),
                activation_dtype,
                weight_dtype,
                sf_vec_size,
                max_release_cols,
                bulk_output_bytes,
                use_clc_scheduler,
                num_tile_info_stages,
                operand_alignment,
                gather_input,
            )""",
        """            stage_capacity, can_overlap = cls._k_stage_capacity(
                (logical_m, route_tile, tile_k),
                activation_dtype,
                weight_dtype,
                sf_vec_size,
                max_release_cols,
                bulk_output_bytes,
                use_clc_scheduler,
                num_tile_info_stages,
                operand_alignment,
                gather_input,
                min_scratch_bytes,
            )""",
        "select_k_steps_body",
    )

    out = _replace_exact(
        out,
        """            num_stages = self._operand_stage_capacity(
                stage_bytes,
                self.bulk_output_bytes,
                self.acc_stages,
                self.use_clc_scheduler,
                self.num_tile_info_stages,
                self.operand_alignment,
                self.gather_input,
            )""",
        """            num_stages = self._operand_stage_capacity(
                stage_bytes,
                self.bulk_output_bytes,
                self.acc_stages,
                self.use_clc_scheduler,
                self.num_tile_info_stages,
                self.operand_alignment,
                self.gather_input,
                self.fc2_push_scratch_bytes,
            )""",
        "configure_pipeline_storage_stages",
    )

    out = _replace_exact(
        out,
        """        (self.epilogue.bulk_tokens, self.epilogue.bulk_stages, scratch_bytes) = (
            self._epilogue_storage(available, self.bulk_output_bytes)
        )""",
        """        (self.epilogue.bulk_tokens, self.epilogue.bulk_stages, scratch_bytes) = (
            self._epilogue_storage(available, self.bulk_output_bytes, self.fc2_push_scratch_bytes)
        )""",
        "configure_pipeline_storage_scratch",
    )

    # 10. Thread FC2 push runtime arguments through `wrapper` -> `__call__` -> `kernel`.
    out = _replace_exact(
        out,
        """        num_experts: cutlass.Constexpr,
        num_tokens: cutlass.Int64,
        stream: cuda.CUstream,
    ):""",
        """        num_experts: cutlass.Constexpr,
        num_tokens: cutlass.Int64,
        fc2_push_idx_ptr: Optional[cute.Pointer],
        fc2_push_mask_ptr: Optional[cute.Pointer],
        fc2_push_land: cutlass.Int64,
        fc2_push_stride: cutlass.Int64,
        fc2_push_own: cutlass.Int64,
        fc2_push_rank: cutlass.Int32,
        stream: cuda.CUstream,
    ):""",
        "wrapper_sig",
    )

    out = _replace_exact(
        out,
        """            per_token_scale,
            clamped_relu2_limit,
            stream,
        )""",
        """            per_token_scale,
            clamped_relu2_limit,
            cute.make_tensor(fc2_push_idx_ptr, cute.make_layout((num_tokens * self.top_k,)))
            if cutlass.const_expr(self.fc2_push > 0)
            else None,
            cute.make_tensor(fc2_push_mask_ptr, cute.make_layout((num_tokens // self.fc2_push,)))
            if cutlass.const_expr(self.fc2_push > 0)
            else None,
            fc2_push_land,
            fc2_push_stride,
            fc2_push_own,
            fc2_push_rank,
            stream,
        )""",
        "wrapper_call_self",
    )

    out = _replace_exact(
        out,
        """        per_token_scale,
        clamped_relu2_limit,
        stream,
    ):""",
        """        per_token_scale,
        clamped_relu2_limit,
        fc2_push_idx,
        fc2_push_mask,
        fc2_push_land,
        fc2_push_stride,
        fc2_push_own,
        fc2_push_rank,
        stream,
    ):""",
        "dunder_call_sig",
    )

    out = _replace_exact(
        out,
        """            clamped_relu2_limit,
            sched_params,
        ).launch(""",
        """            clamped_relu2_limit,
            sched_params,
            fc2_push_idx,
            fc2_push_mask,
            fc2_push_land,
            fc2_push_stride,
            fc2_push_own,
            fc2_push_rank,
        ).launch(""",
        "dunder_call_launch_kernel",
    )

    out = _replace_exact(
        out,
        """        clamped_relu2_limit,
        sched_params,
    ):""",
        """        clamped_relu2_limit,
        sched_params,
        fc2_push_idx,
        fc2_push_mask,
        fc2_push_land,
        fc2_push_stride,
        fc2_push_own,
        fc2_push_rank,
    ):""",
        "kernel_sig",
    )

    # 11. Inject `_fc2_push_produce` method on `Sm100BlockScaledGroupedGemmKernel`.
    out = _replace_exact(
        out,
        "    @cute.jit\n    def next_work(",
        _FC2_PUSH_PRODUCE_METHOD + "    @cute.jit\n    def next_work(",
        "inject_fc2_push_produce",
    )

    # 12. Create `fc2_push_pipe` + `fc2_push_meta_base` in `storage.epilogue_scratch`.
    out = _replace_exact(
        out,
        "        # Publish all pipeline barriers once before any role can use them.",
        """        fc2_push_pipe = None
        fc2_push_meta_base = None
        if cutlass.const_expr(self.fc2_push > 0):
            meta_rows = _fc2_push_meta_rows(self.route_tile)
            fc2_push_meta_base = cute.recast_ptr(
                storage.epilogue_scratch.data_ptr() + _FC2_PUSH_STAGING_BYTES // 4,
                dtype=cutlass.Int32,
            )
            fc2_push_pipe = pipeline.PipelineAsync.create(
                barrier_storage=cute.recast_ptr(
                    storage.epilogue_scratch.data_ptr()
                    + (_FC2_PUSH_STAGING_BYTES + _FC2_PUSH_STAGES * meta_rows * 16) // 4,
                    dtype=cutlass.Int64,
                ),
                num_stages=_FC2_PUSH_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
                defer_sync=True,
            )
        # Publish all pipeline barriers once before any role can use them.""",
        "kernel_init_fc2_push_pipe",
    )

    # 13. Scheduler warp produces FC2 push metadata ring under static schedule.
    out = _replace_exact(
        out,
        """            if warp == self.schedule_warp:
                if cutlass.const_expr(self.use_clc_scheduler):""",
        """            if warp == self.schedule_warp:
                if cutlass.const_expr(
                    self.fc2_push > 0 and not self.use_clc_scheduler and self.fc2_push_debug != "noring"
                ):
                    if cutlass.const_expr(self.enable_pdl):
                        griddepcontrol_wait()
                    fc2_push_total = num_tiles[0] * total_m_tiles
                    fc2_push_prod = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, _FC2_PUSH_STAGES
                    )
                    meta_rows = _fc2_push_meta_rows(self.route_tile)
                    fc2_push_tile = block
                    while fc2_push_tile < fc2_push_total:
                        fc2_push_route = fc2_push_tile // total_m_tiles
                        fc2_push_start = fc2_push_route * self.route_tile
                        fc2_push_valid = cutlass.min(
                            self.route_tile, mn_limit[fc2_push_route] - fc2_push_start
                        )
                        fc2_push_pipe.producer_acquire(fc2_push_prod)
                        fc2_push_stage = cute.make_tensor(
                            fc2_push_meta_base
                            + cute.assume(fc2_push_prod.index * meta_rows * 4, divby=4),
                            cute.make_layout((meta_rows * 4,)),
                        )
                        if cutlass.const_expr(self.fc2_push_debug == "noprod"):
                            for j in cutlass.range_constexpr(meta_rows // 32):
                                fc2_push_stage[(j * 32 + tidx % 32) * 4] = cutlass.Int32(0)
                        else:
                            self._fc2_push_produce(
                                fc2_push_stage,
                                token_mapping,
                                token_final_scales,
                                fc2_push_idx,
                                fc2_push_mask,
                                fc2_push_land,
                                fc2_push_stride,
                                fc2_push_own,
                                fc2_push_rank,
                                output.shape[1] * 2,
                                fc2_push_start,
                                fc2_push_valid,
                                tidx % 32,
                            )
                        fc2_push_pipe.producer_commit(fc2_push_prod)
                        fc2_push_prod.advance()
                        fc2_push_tile = fc2_push_tile + grid
                if cutlass.const_expr(self.use_clc_scheduler):""",
        "kernel_schedule_warp_fc2_push_producer",
    )

    # 14. Epilogue warpgroup consumes FC2 push metadata ring and passes `fc2_push_meta` into `Epilogue.run`.
    out = _replace_exact(
        out,
        """            tile, scheduled_expert, scheduled_valid, info_state = self.next_work(
                info_pipe, info_state, sInfo, block, total_tiles
            )
            while tile >= 0:
                route_idx = tile // total_m_tiles
                channel_start = (
                    tile % total_m_tiles
                ) * self.mma_m * self.channel_tiles + cta_rank * 128""",
        """            tile, scheduled_expert, scheduled_valid, info_state = self.next_work(
                info_pipe, info_state, sInfo, block, total_tiles
            )
            fc2_push_cons = None
            if cutlass.const_expr(self.fc2_push > 0):
                fc2_push_cons = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, _FC2_PUSH_STAGES
                )
            while tile >= 0:
                route_idx = tile // total_m_tiles
                channel_start = (
                    tile % total_m_tiles
                ) * self.mma_m * self.channel_tiles + cta_rank * 128""",
        "kernel_epilogue_fc2_push_cons_init",
    )

    out = _replace_exact(
        out,
        """                if cutlass.const_expr(self.enable_iket):
                    _iket.range_push("epi_acc_wait")
                acc_pipe.consumer_wait(consumer)""",
        """                if cutlass.const_expr(self.enable_iket):
                    _iket.range_push("epi_acc_wait")
                fc2_push_meta = None
                if cutlass.const_expr(self.fc2_push > 0 and self.fc2_push_debug != "noring"):
                    meta_rows = _fc2_push_meta_rows(self.route_tile)
                    fc2_push_pipe.consumer_wait(fc2_push_cons)
                    fc2_push_meta = cute.make_tensor(
                        fc2_push_meta_base
                        + cute.assume(fc2_push_cons.index * meta_rows * 4, divby=4),
                        cute.make_layout((meta_rows * 4,)),
                    )
                acc_pipe.consumer_wait(consumer)""",
        "kernel_epilogue_fc2_push_wait",
    )

    out = _replace_exact(
        out,
        """                            acc_pipe,
                            consumer,
                            tma_output,
                        )
                cute.arch.fence_view_async_tmem_load()
                if cutlass.const_expr(not self.overlap_acc):
                    acc_pipe.consumer_release(consumer)""",
        """                            acc_pipe,
                            consumer,
                            tma_output,
                            fc2_push_meta,
                        )
                cute.arch.fence_view_async_tmem_load()
                if cutlass.const_expr(not self.overlap_acc):
                    acc_pipe.consumer_release(consumer)
                if cutlass.const_expr(self.fc2_push > 0 and self.fc2_push_debug != "noring"):
                    fc2_push_pipe.consumer_release(fc2_push_cons)
                    fc2_push_cons.advance()""",
        "kernel_epilogue_fc2_push_pass_and_release",
    )

    # Validate Python AST before writing to disk.
    ast.parse(out)
    return out


# ---------------------------------------------------------------------------
# Disk-cached CuTeDSL FC2 push kernel loader & `sm103_moe_fc2_lamport_push.cu` JIT loader
# ---------------------------------------------------------------------------


def _fc2_push_cache_dir() -> Path:
    base = os.environ.get("FLASHINFER_WORKSPACE_BASE")
    if base:
        d = Path(base) / "sm103_moe_fc2_lamport_push"
    else:
        d = Path.home() / ".cache" / "sm103_moe_fc2_lamport_push"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _build_fc2_push_kernel_class() -> Any:
    """Atomically disk-cache & import FC2 push-transformed FlashInfer `Sm100BlockScaledGroupedGemmKernel`."""
    global _FC2_PUSH_KERNEL_CLS
    if _FC2_PUSH_KERNEL_CLS is not None:
        return _FC2_PUSH_KERNEL_CLS

    import flashinfer.fused_moe.cute_dsl.blackwell.moe_swap_ab_kernel as fi_kern

    src_path = Path(inspect.getsourcefile(fi_kern) or fi_kern.__file__)
    orig_src = src_path.read_text(encoding="utf-8")
    fc2_push_src = transform_moe_swap_ab_kernel_for_fc2_push(orig_src)

    digest = hashlib.sha256(fc2_push_src.encode("utf-8")).hexdigest()[:12]
    cache_file = _fc2_push_cache_dir() / f"sm103_fc2_push_moe_swap_ab_kernel_{digest}.py"
    if not cache_file.is_file():
        tmp_file = cache_file.with_suffix(f".{os.getpid()}.tmp")
        tmp_file.write_text(fc2_push_src, encoding="utf-8")
        os.replace(tmp_file, cache_file)

    mod_name = f"_sm103_fc2_push_kernel_{digest}"
    spec = importlib.util.spec_from_file_location(mod_name, str(cache_file))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load FC2 push kernel module from {cache_file}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _FC2_PUSH_KERNEL_CLS = mod.Sm100BlockScaledGroupedGemmKernel
    _log_once(
        "fc2_push_kernel_built",
        "sm103_moe_fc2_lamport_push: built FlashInfer FC2 push SwapAB FC2 kernel (%s)",
        cache_file.name,
    )
    return _FC2_PUSH_KERNEL_CLS


@functools.cache
def _moex_fc2_push_module():
    """Eagerly JIT-compile `sm103_moe_fc2_lamport_push.cu` with FlashInfer's TVM-FFI toolchain (MAX_JOBS=8)."""
    os.environ.setdefault("MAX_JOBS", "8")
    os.environ.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", "8")

    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    if not _CSRC.is_file():
        raise FileNotFoundError(f"sm103_moe_fc2_lamport_push CUDA source not found at {_CSRC}")

    digest = hashlib.sha256(_CSRC.read_bytes()).hexdigest()[:10]
    spec = gen_jit_spec(
        f"sm103_moe_fc2_lamport_push_{digest}",
        [_CSRC],
        extra_cuda_cflags=current_compilation_context.get_nvcc_flags_list(),
        extra_include_paths=[str(jit_env.FLASHINFER_CSRC_DIR), str(_CSRC.parent)],
    )
    return spec.build_and_load()


@functools.cache
def _sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


# ---------------------------------------------------------------------------
# Direct FC2 push FC2 launcher (isolated `_FC2_PUSH_KERNEL_CACHE`, isolated from FC1 prefetch)
# ---------------------------------------------------------------------------


def _fc2_push_eligibility_reason(
    *,
    use_fused_finalize: bool,
    out_dtype: str,
    a_per_token_scale: Any,
    mma_tiler_mn: tuple[int, int],
    use_clc_scheduler: bool,
    topk: int,
    fc2_push: Fc2PushTarget,
    force_static: bool,
) -> Optional[str]:
    """Return `None` if eligible for FC2 push FC2, or a concise reason string on fallback."""
    if use_fused_finalize:
        return "use_fused_finalize=True"
    if out_dtype != "bfloat16":
        return f"out_dtype={out_dtype!r}!=bfloat16"
    if a_per_token_scale is not None:
        return "a_per_token_scale_not_none"
    if mma_tiler_mn[0] not in (128, 256, 512):
        return f"mma_m={mma_tiler_mn[0]}_unsupported"
    if mma_tiler_mn[1] >= 128:
        return (
            f"route_tile>=128(route_tile={mma_tiler_mn[1]}; "
            f"set {ENV_CUTE_ROUTE_TILE}=64)"
        )
    if use_clc_scheduler and not force_static:
        return f"clc_scheduler_active({ENV_FC2_PUSH_FORCE_STATIC}=0)"
    if not (1 <= topk <= 8):
        return f"topk={topk}_unsupported"
    if not (1 < fc2_push.ep <= 64):
        return f"ep={fc2_push.ep}_out_of_range"
    if fc2_push.idx is None:
        return "fc2_push_idx_none"
    return None


def _fc2_push_eligible_for_call(
    *,
    use_fused_finalize: bool,
    out_dtype: str,
    a_per_token_scale: Any,
    mma_tiler_mn: tuple[int, int],
    use_clc_scheduler: bool,
    topk: int,
    fc2_push: Fc2PushTarget,
    force_static: bool,
) -> bool:
    return (
        _fc2_push_eligibility_reason(
            use_fused_finalize=use_fused_finalize,
            out_dtype=out_dtype,
            a_per_token_scale=a_per_token_scale,
            mma_tiler_mn=mma_tiler_mn,
            use_clc_scheduler=use_clc_scheduler,
            topk=topk,
            fc2_push=fc2_push,
            force_static=force_static,
        )
        is None
    )


def _run_fc2_push_finalize_gemm(
    *,
    a: Any,
    b: Any,
    a_scale: Any,
    b_scale: Any,
    alpha: Any,
    tile_idx_to_expert_idx: Any,
    num_non_exiting_tiles: Any,
    tile_idx_to_mn_limit: Any,
    permuted_idx_to_expanded_idx: Any,
    token_final_scales: Any,
    a_dtype: str,
    b_dtype: str,
    out: Optional[Any],
    sf_dtype: str,
    out_dtype: str,
    sf_vec_size: int,
    mma_tiler_mn: tuple[int, int],
    cluster_shape_mn: tuple[int, int],
    sm_count: Optional[int],
    enable_pdl: bool,
    k_steps: Optional[int],
    fc2_push: Fc2PushTarget,
    reserve_bytes: int,
    fc2_push_debug: str,
) -> Any:
    """Compile (cached in `_FC2_PUSH_KERNEL_CACHE`) and launch the FC2 push FC2 kernel."""
    import cutlass
    import cutlass.cute as cute
    from flashinfer.cute_dsl.utils import (
        current_cuda_stream,
        cutlass_to_torch_dtype,
        get_cutlass_dtype,
        get_num_sm,
        make_ptr,
        torch_to_cutlass_dtype,
    )
    from flashinfer.fused_moe.cute_dsl.blackwell import moe_swap_ab as fi_swapab
    from flashinfer.utils import get_compute_capability

    fi_swapab._check_gemm_inputs(a, b, a_dtype, b_dtype, None, k_steps)
    activation_dtype = get_cutlass_dtype(a_dtype)
    weight_dtype = get_cutlass_dtype(b_dtype)
    sf_dtype_c = get_cutlass_dtype(sf_dtype)
    output_dtype = get_cutlass_dtype(out_dtype)

    if token_final_scales.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise TypeError(f"Unsupported routing weight dtype: {token_final_scales.dtype}")
    if output_dtype is not cutlass.BFloat16:
        raise ValueError(f"FC2 push FC2 requires bfloat16 output, got {out_dtype}")

    seq_len, topk = int(token_final_scales.shape[0]), int(token_final_scales.shape[1])
    channels = int(b.shape[1])
    output_rows = int(permuted_idx_to_expanded_idx.numel())
    if out is None:
        out = torch.empty(
            (output_rows, channels),
            dtype=cutlass_to_torch_dtype(output_dtype),
            device=a.device,
        )
    else:
        expected_out_dtype = cutlass_to_torch_dtype(output_dtype)
        if out.shape != (output_rows, channels):
            raise ValueError(f"out must have shape ({output_rows}, {channels}), got {tuple(out.shape)}")
        if out.dtype != expected_out_dtype or out.device != a.device or not out.is_contiguous():
            raise ValueError("out must be contiguous BF16 on the same CUDA device")

    kernel_cls = _build_fc2_push_kernel_class()
    reduction = int(b.shape[2]) * (2 if weight_dtype is cutlass.Float4E2M1FN else 1)
    experts = int(b.shape[0])
    routes = output_rows
    scale_dtype = torch_to_cutlass_dtype(token_final_scales.dtype)

    if not kernel_cls.can_implement(
        m=channels,
        n=routes,
        k=reduction,
        output_dtype=output_dtype,
        activation_dtype=activation_dtype,
        weight_dtype=weight_dtype,
        sf_dtype=sf_dtype_c,
        sf_vec_size=sf_vec_size,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        k_steps=k_steps,
    ):
        raise ValueError("FC2 push FC2 shape/tiler not supported by Sm100BlockScaledGroupedGemmKernel")

    def _ptr(t: Any, dt: Any, align: int = 16) -> Any:
        if t is None:
            return None
        return make_ptr(dt, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)

    stream = current_cuda_stream()
    pointers = (
        _ptr(b, weight_dtype, 32),
        _ptr(b_scale, sf_dtype_c),
        _ptr(a, activation_dtype, 32),
        _ptr(a_scale, sf_dtype_c, 16),
        _ptr(out, output_dtype, 32),
        None,  # output_sf
        _ptr(alpha, cutlass.Float32),
        None,  # norm_const
        _ptr(permuted_idx_to_expanded_idx, cutlass.Int32),
        _ptr(tile_idx_to_expert_idx, cutlass.Int32),
        _ptr(tile_idx_to_mn_limit, cutlass.Int32),
        _ptr(num_non_exiting_tiles, cutlass.Int32),
        _ptr(token_final_scales, scale_dtype),
        None,  # per_token_scale
        None,  # clamped_relu2_limit
    )

    idx_flat = fc2_push.idx if fc2_push.idx.is_contiguous() else fc2_push.idx.contiguous()
    fc2_push_args = (
        make_ptr(cutlass.Int32, idx_flat.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int64, int(fc2_push.mask_addr), cute.AddressSpace.gmem, assumed_align=8),
        int(fc2_push.land_addr),
        int(fc2_push.stride),
        int(fc2_push.own_addr),
        int(fc2_push.rank),
    )

    device_sms = get_num_sm(a.device)
    num_sms = device_sms if sm_count is None else sm_count
    activation_cache_hint = 0x14F0000000000000  # "evict_last" (matches FlashInfer FC2)

    key = (
        a.device.index,
        mma_tiler_mn,
        cluster_shape_mn,
        output_dtype,
        activation_dtype,
        weight_dtype,
        sf_dtype_c,
        sf_vec_size,
        scale_dtype,
        channels,
        reduction,
        experts,
        num_sms,
        topk,
        k_steps,
        enable_pdl,
        int(fc2_push.ep),
        int(reserve_bytes),
        str(fc2_push_debug),
    )

    with _FC2_PUSH_LOCK:
        compiled = _FC2_PUSH_KERNEL_CACHE.get(key)
        if compiled is None:
            tile_k, native_mma_k = (
                (256, 64)
                if activation_dtype is cutlass.Float4E2M1FN
                and weight_dtype is cutlass.Float4E2M1FN
                else (128, 32)
            )
            if (
                native_mma_k == 64
                and sf_vec_size == 16
                and get_compute_capability(a.device) == (10, 3)
            ):
                native_mma_k = 96
            mma_m, route_tile = mma_tiler_mn
            kernel = kernel_cls(
                mma_tiler_mnk=(mma_m, route_tile, tile_k),
                activation_type=None,
                activation_dtype=activation_dtype,
                weight_dtype=weight_dtype,
                sf_dtype=sf_dtype_c,
                sf_vec_size=sf_vec_size,
                native_mma_k=native_mma_k,
                gather_input=False,
                scatter_output=True,
                per_token_scale_is_routed=True,
                k_steps=k_steps,
                num_stages=None,
                overlap_activation_accumulators=False,
                pdl_signal_at="producer_exit",
                use_clc_scheduler=False,
                num_tile_info_stages=1,
                prefetch_weights_before_wait=enable_pdl,
                publish_routing_before_signal=False,
                activation_cache_policy=activation_cache_hint,
                generate_sfc=False,
                output_dtype=output_dtype,
                final_scale_dtype=scale_dtype,
                top_k=topk,
                swiglu_alpha=1.0,
                swiglu_beta=0.0,
                swiglu_limit=0.0,
                situ_beta=None,
                situ_linear_beta=None,
                use_per_token_scale=False,
                use_fused_finalize=False,
                enable_pdl=enable_pdl,
                max_active_clusters=num_sms,
                fc2_push=int(fc2_push.ep),
                fc2_push_reserve_bytes=int(reserve_bytes),
                fc2_push_debug=str(fc2_push_debug),
            )
            args = (*pointers, channels, routes, reduction, experts, seq_len, *fc2_push_args)
            compiled = cute.compile(kernel.wrapper, *args, stream=stream)
            _FC2_PUSH_KERNEL_CACHE[key] = compiled

    compiled(*pointers, routes, seq_len, *fc2_push_args, stream=stream)
    return out


# ---------------------------------------------------------------------------
# SGLang k1_moe_a2a step-state handshake & target resolution
# ---------------------------------------------------------------------------


def record_moe_sort_result(e2p: Any, p2e: Any) -> None:
    """Record `(p2e.data_ptr(), e2p)` right when `moe_sort` (or CuteSlot) returns."""
    if e2p is not None and p2e is not None:
        _LAST_MOE_SORT[0] = (int(p2e.data_ptr()), e2p)


def clear_step_state() -> None:
    """Clear transient per-layer step state when a dispatcher finishes or aborts."""
    _LAST_MOE_SORT[0] = None
    _ACTIVE_FC2_PUSH.clear()
    _LAST_FALLBACK_REASON[0] = None


def set_target_resolver(fn: Optional[Callable[..., Optional[Fc2PushTarget]]]) -> None:
    """Register a custom Fc2PushTarget resolver (used by tests or non-SGLang harnesses)."""
    _FC2_PUSH_TARGET_RESOLVER[0] = fn


def _default_sglang_resolver(
    *,
    p2e: Any,
    token_final_scales: Any,
    hidden_size: int,
    cfg: dict[str, Any],
) -> tuple[Optional[Any], Optional[Fc2PushTarget], Optional[str]]:
    """Resolve an `Fc2PushTarget` from SGLang's active `k1_moe_a2a` dispatcher if eligible.

    Returns `(dispatcher, target, fallback_reason)`.
    """
    try:
        from sglang.srt.layers.moe import k1_moe_a2a as _k1
    except Exception:
        return None, None, "import_k1_moe_a2a_failed"

    if not _k1.moex_tail_enabled():
        return None, None, "moex_tail_disabled"
    if _k1._is_tuning():
        return None, None, "autotuning"
    disp = _k1._ACTIVE_DISPATCHER[0]
    if disp is None:
        return None, None, "no_active_dispatcher"
    comm = getattr(disp, "active_moe_a2a", None)
    rnd = getattr(comm, "_round", None) if comm is not None else None
    if rnd is None or not (rnd.get("sentinel", False) or rnd.get("lamport", False)):
        return None, None, "no_lamport_round"
    if comm.config.enable_rank_mask:
        return None, None, "rank_mask_enabled"
    if comm.config.use_low_precision_combine:
        return None, None, "low_precision_combine_enabled"

    last_sort = _LAST_MOE_SORT[0]
    if last_sort is None:
        return None, None, "moe_sort_missing"
    if last_sort[0] != int(p2e.data_ptr()):
        return None, None, "moe_sort_p2e_mismatch"
    e2p = last_sort[1]

    T = int(rnd["tokens_per_rank"])
    ep = int(comm.ep_size)
    rank = int(comm.ep_rank)
    if T <= 0 or T > 1024 or T < int(cfg["min_t"]):
        return None, None, f"tokens_per_rank_out_of_range(T={T}, min_t={int(cfg['min_t'])})"
    if not (1 < ep <= 64):
        return None, None, f"ep_out_of_range(ep={ep})"
    if hidden_size % 1024 != 0:
        return None, None, f"hidden_size_not_mult_1024(H={hidden_size})"

    num_tokens = ep * T
    if (
        e2p.dtype != torch.int32
        or not e2p.is_contiguous()
        or e2p.dim() != 2
        or e2p.shape[0] != num_tokens
        or e2p.shape[1] not in (1, 2, 4, 6, 8)
    ):
        return None, None, f"e2p_layout_mismatch(shape={tuple(e2p.shape)}, dtype={e2p.dtype})"
    top_k = int(e2p.shape[1])
    if (
        token_final_scales.dtype not in (torch.float32, torch.bfloat16)
        or not token_final_scales.is_contiguous()
        or tuple(token_final_scales.shape) != (num_tokens, top_k)
    ):
        return (
            None,
            None,
            f"scales_layout_mismatch(shape={tuple(token_final_scales.shape)}, dtype={token_final_scales.dtype})",
        )

    ws = comm.workspace
    if ws.dim() != 2 or ws.shape[0] != ep or ws.dtype != torch.uint8:
        return None, None, f"workspace_layout_mismatch(shape={tuple(ws.shape)}, dtype={ws.dtype})"

    own_out = comm.get_combine_input_buffer(torch.bfloat16)
    if (
        own_out is None
        or own_out.dtype != torch.bfloat16
        or not own_out.is_contiguous()
        or tuple(own_out.shape) != (num_tokens, hidden_size)
    ):
        return (
            None,
            None,
            f"own_out_layout_mismatch(own_out={'None' if own_out is None else tuple(own_out.shape)})",
        )

    lay = _k1.fi_layout(comm, top_k, hidden_size)
    base = int(ws.data_ptr())
    stride = int(ws.stride(0))
    return (
        disp,
        Fc2PushTarget(
            ep=ep,
            rank=rank,
            mask_addr=base + rank * stride + int(lay.mask),
            land_addr=base + int(lay.combine_landing),
            stride=stride,
            own_addr=int(own_out.data_ptr()),
            idx=e2p,
            frecv="frecv" in rnd,
        ),
        None,
    )


def on_moe_unpermute(
    dispatcher: Any,
    permuted_input: Any,
    e2p: Any,
    *,
    fits_moex_tail: bool,
) -> bool:
    """Match an FC2 push FC2 push to `k1_moe_a2a._hooked_moe_unpermute` and stash `own_addr`."""
    if dispatcher is None:
        return False
    pushed = _ACTIVE_FC2_PUSH.pop(id(dispatcher), None)
    if pushed is None:
        return False
    out_ptr, e2p_ptr, own_addr, frecv = pushed
    if int(permuted_input.data_ptr()) != out_ptr or int(e2p.data_ptr()) != e2p_ptr:
        raise RuntimeError(
            "sm103_moe_fc2_lamport_push: FC2 push-pushed FC2 output/e2p mismatch at moe_unpermute"
        )
    if not fits_moex_tail:
        raise RuntimeError(
            "sm103_moe_fc2_lamport_push: FC2 push-pushed FC2 call failed _fits_moex_tail check"
        )
    _STASHED_FC2_PUSH_OWN[id(dispatcher)] = (own_addr, frecv)
    return True


def pop_stashed_fc2_push(dispatcher: Any) -> Optional[tuple[int, bool]]:
    """Pop `(fc2_push_own_addr, frecv)` for `dispatcher` inside `k1_moe_a2a.try_fused_combine`."""
    return _STASHED_FC2_PUSH_OWN.pop(id(dispatcher), None)


def run_fin_push_skip_single(
    *,
    permuted_input: Any,
    topk_scales: Any,
    e2p: Any,
    own_out: Any,
    workspace: Any,
    combine_landing: int,
    mask_offset: int,
    counters: Any,
    ep_rank: int,
    ep_size: int,
    tokens_per_rank: int,
    enable_pdl: bool,
    output: Any,
    local_num_tokens: int,
    state_offset: int,
    ttr_offset: int,
    timeout_cycles: int,
    shared_tensor: Optional[Any],
    skip_single: bool = True,
    use_wave: Optional[bool] = None,
) -> str:
    """Launch `sm103_fc2_push_fin_push_wave` (if eligible) or 4-lane `sm103_fc2_push_fin_push` with `skip_single`."""
    mod = _moex_fc2_push_module()
    cfg = get_fc2_push_cfg()
    H = int(own_out.shape[1])
    if use_wave is None:
        want_wave = cfg["wave"] and (
            cfg["wave_max_t"] == 0 or tokens_per_rank <= cfg["wave_max_t"]
        )
    else:
        want_wave = bool(use_wave)
    dev_idx = (
        permuted_input.device.index
        if permuted_input.device.index is not None
        else torch.cuda.current_device()
    )
    if want_wave and can_use_wave_finpush(tokens_per_rank, H, _sm_count(dev_idx)):
        mod.sm103_fc2_push_fin_push_wave(
            permuted_input,
            topk_scales,
            e2p,
            own_out,
            workspace,
            combine_landing,
            mask_offset,
            counters,
            ep_rank,
            ep_size,
            tokens_per_rank,
            1,  # ksplit == 1
            enable_pdl,
            output,
            local_num_tokens,
            state_offset,
            ttr_offset,
            timeout_cycles,
            shared_tensor,
            skip_single,
        )
        _log_once(("finpush", "wave", tokens_per_rank), "sm103_moe_fc2_lamport_push: finPush path=wave T=%d", tokens_per_rank)
        return "wave"

    mod.sm103_fc2_push_fin_push(
        permuted_input,
        topk_scales,
        e2p,
        own_out,
        workspace,
        combine_landing,
        mask_offset,
        counters,
        ep_rank,
        ep_size,
        tokens_per_rank,
        1,  # ksplit == 1
        own_out,  # unused when dry=False
        False,  # dry
        enable_pdl,
        output,
        local_num_tokens,
        True,  # full=True
        state_offset,
        ttr_offset,
        timeout_cycles,
        shared_tensor,
        skip_single,
    )
    _log_once(("finpush", "4lane", tokens_per_rank), "sm103_moe_fc2_lamport_push: finPush path=4lane T=%d", tokens_per_rank)
    return "4lane"


# ---------------------------------------------------------------------------
# FlashInfer `launch_finalize_gemm` wrapper (FC2 ONLY — isolated from FC1 prefetch)
# ---------------------------------------------------------------------------


def _bind_finalize_args(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(_ORIG_LAUNCH_FINALIZE_GEMM)
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()
    return dict(bound.arguments)


def _log_fc2_push_fallback(
    reason: str,
    *,
    seq_len: int,
    hidden_size: int,
    mma_tiler_mn: tuple[int, int],
    topk: int,
    use_fused_finalize: bool,
    use_clc_scheduler: bool,
) -> None:
    """Record and log (once per reason+shape) why an enabled FC2 push FC2 call fell back."""
    _LAST_FALLBACK_REASON[0] = reason
    dedup_key = (
        ("fc2_push_fallback", reason, mma_tiler_mn)
        if reason == "autotuning"
        else ("fc2_push_fallback", reason, seq_len, mma_tiler_mn)
    )
    _log_once(
        dedup_key,
        "sm103_moe_fc2_lamport_push: FC2 Lamport push fallback reason: %s (seq_len=%d, H=%d, tiler=%s, topk=%d, fused_fin=%s, clc=%s)",
        reason,
        seq_len,
        hidden_size,
        mma_tiler_mn,
        topk,
        use_fused_finalize,
        use_clc_scheduler,
    )


def _wrapped_launch_finalize_gemm(*args: Any, **kwargs: Any) -> Any:
    explicit_fc2_push: Optional[Fc2PushTarget] = kwargs.pop("fc2_push", None)
    cfg = get_fc2_push_cfg()

    if explicit_fc2_push is None and not fc2_push_enabled():
        return _ORIG_LAUNCH_FINALIZE_GEMM(*args, **kwargs)

    bound = _bind_finalize_args(args, kwargs)
    b = bound["b"]
    p2e = bound["permuted_idx_to_expanded_idx"]
    token_final_scales = bound["token_final_scales"]
    use_fused_finalize = bool(bound["use_fused_finalize"])
    out_dtype = str(bound["out_dtype"])
    a_per_token_scale = bound["a_per_token_scale"]
    mma_tiler_mn = (int(bound["mma_tiler_mn"][0]), int(bound["mma_tiler_mn"][1]))
    use_clc_scheduler = bool(bound["use_clc_scheduler"])
    seq_len = int(token_final_scales.shape[0])
    topk = int(token_final_scales.shape[1])
    hidden_size = int(b.shape[1])

    disp = None
    fc2_push = explicit_fc2_push
    fallback_reason: Optional[str] = None
    if fc2_push is None:
        resolver = _FC2_PUSH_TARGET_RESOLVER[0]
        if resolver is not None:
            fc2_push = resolver(
                p2e=p2e,
                token_final_scales=token_final_scales,
                hidden_size=hidden_size,
                cfg=cfg,
            )
            if fc2_push is None:
                fallback_reason = "custom_resolver_returned_none"
        else:
            disp, fc2_push, fallback_reason = _default_sglang_resolver(
                p2e=p2e,
                token_final_scales=token_final_scales,
                hidden_size=hidden_size,
                cfg=cfg,
            )

    if fc2_push is not None:
        fallback_reason = _fc2_push_eligibility_reason(
            use_fused_finalize=use_fused_finalize,
            out_dtype=out_dtype,
            a_per_token_scale=a_per_token_scale,
            mma_tiler_mn=mma_tiler_mn,
            use_clc_scheduler=use_clc_scheduler,
            topk=topk,
            fc2_push=fc2_push,
            force_static=bool(cfg["force_static"]),
        )

    if fc2_push is None or fallback_reason is not None:
        _log_fc2_push_fallback(
            fallback_reason or "fc2_push_ineligible",
            seq_len=seq_len,
            hidden_size=hidden_size,
            mma_tiler_mn=mma_tiler_mn,
            topk=topk,
            use_fused_finalize=use_fused_finalize,
            use_clc_scheduler=use_clc_scheduler,
        )
        return _ORIG_LAUNCH_FINALIZE_GEMM(*args, **kwargs)

    _LAST_FALLBACK_REASON[0] = None
    out = _run_fc2_push_finalize_gemm(
        a=bound["a"],
        b=b,
        a_scale=bound["a_scale"],
        b_scale=bound["b_scale"],
        alpha=bound["alpha"],
        tile_idx_to_expert_idx=bound["tile_idx_to_expert_idx"],
        num_non_exiting_tiles=bound["num_non_exiting_tiles"],
        tile_idx_to_mn_limit=bound["tile_idx_to_mn_limit"],
        permuted_idx_to_expanded_idx=p2e,
        token_final_scales=token_final_scales,
        a_dtype=str(bound["a_dtype"]),
        b_dtype=str(bound["b_dtype"]),
        out=bound["out"],
        sf_dtype=str(bound["sf_dtype"]),
        out_dtype=out_dtype,
        sf_vec_size=int(bound["sf_vec_size"]),
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=(int(bound["cluster_shape_mn"][0]), int(bound["cluster_shape_mn"][1])),
        sm_count=bound["sm_count"],
        enable_pdl=bool(bound["enable_pdl"]),
        k_steps=bound["k_steps"],
        fc2_push=fc2_push,
        reserve_bytes=int(cfg["reserve_bytes"]),
        fc2_push_debug=str(cfg["debug"]),
    )

    if disp is not None:
        _ACTIVE_FC2_PUSH[id(disp)] = (
            int(out.data_ptr()),
            int(fc2_push.idx.data_ptr()),
            int(fc2_push.own_addr),
            bool(fc2_push.frecv),
        )

    capturing = bool(torch is not None and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    _log_once(
        ("fc2_push_engaged", int(fc2_push.ep), int(token_final_scales.shape[0]) // int(fc2_push.ep), mma_tiler_mn, capturing, bool(fc2_push.frecv)),
        "sm103_moe_fc2_lamport_push: FC2 Lamport push ENGAGED on FC2 (ep=%d, T=%d, tiler=%s, mode=%s, frecv=%s)",
        int(fc2_push.ep),
        int(token_final_scales.shape[0]) // int(fc2_push.ep),
        mma_tiler_mn,
        "capture" if capturing else "eager",
        bool(fc2_push.frecv),
    )
    return out


def install_fc2_push_fc2_hook(*, force: bool = False) -> bool:
    """Install idempotent FC2 push hook on FlashInfer `moe_swap_ab.launch_finalize_gemm` (FC2).

    `launch_gather_gemm` (FC1, sm103_moe_fc1_prefetch) is completely untouched!
    """
    global _FC2_PUSH_HOOK_INSTALLED, _ORIG_LAUNCH_FINALIZE_GEMM

    if not force and not fc2_push_enabled():
        return False

    with _FC2_PUSH_LOCK:
        if _FC2_PUSH_HOOK_INSTALLED:
            _build_fc2_push_kernel_class()
            return True

        import flashinfer.fused_moe.cute_dsl.blackwell.moe_swap_ab as fi_swapab

        orig = fi_swapab.launch_finalize_gemm
        _ORIG_LAUNCH_FINALIZE_GEMM = orig

        # Eagerly build the FC2 push kernel module outside any CUDA graph capture.
        _build_fc2_push_kernel_class()

        fi_swapab.launch_finalize_gemm = _wrapped_launch_finalize_gemm

        # Update any module that imported `launch_finalize_gemm` by value.
        for mod_path in (
            "flashinfer.fused_moe.cute_dsl.fused_moe",
            "flashinfer.fused_moe.cute_dsl.blackwell",
        ):
            try:
                m = __import__(mod_path, fromlist=["launch_finalize_gemm"])
                if getattr(m, "launch_finalize_gemm", None) is orig:
                    setattr(m, "launch_finalize_gemm", _wrapped_launch_finalize_gemm)
            except Exception:
                pass

        _FC2_PUSH_HOOK_INSTALLED = True
        return True


def warm() -> None:
    """Eagerly compile `sm103_moe_fc2_lamport_push.cu` and install FC2 push FC2 hook OUTSIDE graph capture."""
    if not fc2_push_enabled():
        return
    install_fc2_push_fc2_hook(force=True)
    if torch is not None and torch.cuda.is_available():
        _moex_fc2_push_module()


@contextlib.contextmanager
def fc2_push_override(enabled: bool) -> Iterator[None]:
    """Context manager to toggle FC2 push FC2 in-process (for A/B microbenchmarks)."""
    prev_active = _FC2_PUSH_OVERRIDE_ACTIVE[0]
    prev_val = _FC2_PUSH_OVERRIDE_ENABLED[0]
    _FC2_PUSH_OVERRIDE_ACTIVE[0] = True
    _FC2_PUSH_OVERRIDE_ENABLED[0] = bool(enabled)
    try:
        yield
    finally:
        _FC2_PUSH_OVERRIDE_ACTIVE[0] = prev_active
        _FC2_PUSH_OVERRIDE_ENABLED[0] = prev_val
