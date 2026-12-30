# SPDX-License-Identifier: Apache-2.0
"""ManifoldKV v4/v5 planar head-major paged KV-cache format, presets, SWAR S4D-2b++,
APC-safe P=16 Causal Anchor-Pages, FP64-reanchored Dual-Band DC, online Value-Coherence,
NoPE/high-gain erasure-zeroing guard, absorbed R_v, and 2-plane Manifold-Nested demotion.

Physical SGLang `kv_cache` has shape `(num_blocks, block_size, num_kv_heads, slot_size)`
(`uint8`), viewed zero-copy as `(num_blocks * n_sub, num_kv_heads, sub_bytes)`.

Effective compression vs BF16/FP16 (`4*D` B/head/tok) at `block_size >= 64` (`sub_blk = 64`)
or `P=16, M=4` Causal Anchor-Pages:
  - `manifold_2b2b`:       76 B (D=128, 6.74x) / 148 B (D=256, 6.92x)
  - `manifold_s4d_2b2b`:   76 B (D=128, 6.74x) / 148 B (D=256, 6.92x)
  - `manifold_4b_s4d2b`:  108 B (D=128, 4.74x) / 212 B (D=256, 4.83x)
  - `manifold_4b4b`:      140 B (D=128, 3.66x) / 276 B (D=256, 3.71x)
  - `manifold_5b5b_fp16`: 172 B (D=128, 2.98x) / 340 B (D=256, 3.01x)
"""

from __future__ import annotations

import math
import os
import weakref
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.nn.functional as F

# Exact optimal N(0, 1) Lloyd-Max distortion delta_b = E[(Z - Q_b(Z))^2]
LM_DELTA: dict[int, float] = {
    2: 0.11748021,
    4: 0.00949700,
    5: 0.00250467,
}
S4D_DELTA: float = 0.0986
S4D_DEBIASED_GAIN: float = 1.0 / (1.0 - S4D_DELTA)

# P=16, M=4 APC-safe Causal Anchor-Page constants
ANCHOR_PAGE_SIZE: int = 16
ANCHOR_MACRO_PERIOD: int = 4

# Physical 2-plane Manifold-Nested precision tiers
TIER_K4V4: int = 0  # Plane 0 + Plane 1-K + Plane 1-V (144 B/h/t at D=128)
TIER_K4V2: int = 1  # Plane 0 + Plane 1-K             (110 B/h/t at D=128)
TIER_K2V2: int = 2  # Plane 0 only                    ( 76 B/h/t at D=128)

# Bounded prefill dequant scratch slab caps (NEVER scales with max_context_len)
DEFAULT_DEQUANT_SLAB_TOKENS: int = 2048
MAX_DEQUANT_SLAB_TOKENS: int = 4096
DEFAULT_DEQUANT_SLAB_BYTES: int = 16 * 1024 * 1024  # 16 MiB K+V BF16 combined
MAX_DEQUANT_SLAB_BYTES: int = 32 * 1024 * 1024  # 32 MiB absolute hard ceiling

NUM_EXACT_SINKS = 4
_SCALE_CLAMP = 65504.0

# Exact symmetric N(0, 1) Lloyd-Max centroids (Max 1960 / Panter-Dite)
_SYMMETRIC_CB_2: tuple[float, ...] = (
    -1.5104176,
    -0.4527800,
    0.4527800,
    1.5104176,
)
_SYMMETRIC_CB_4: tuple[float, ...] = (
    -2.7325926,
    -2.0690169,
    -1.6180494,
    -1.2561598,
    -0.9423438,
    -0.6567580,
    -0.3880492,
    -0.1283978,
    0.1283978,
    0.3880492,
    0.6567580,
    0.9423438,
    1.2561598,
    1.6180494,
    2.0690169,
    2.7325926,
)
_SYMMETRIC_CB_5: tuple[float, ...] = (
    -3.2607325,
    -2.6911196,
    -2.3177394,
    -2.0287284,
    -1.7872332,
    -1.5762281,
    -1.3863403,
    -1.2118044,
    -1.0487833,
    -0.8945651,
    -0.7471357,
    -0.6049336,
    -0.4666995,
    -0.3313783,
    -0.1980518,
    -0.0658897,
    0.0658897,
    0.1980518,
    0.3313783,
    0.4666995,
    0.6049336,
    0.7471357,
    0.8945651,
    1.0487833,
    1.2118044,
    1.3863403,
    1.5762281,
    1.7872332,
    2.0287284,
    2.3177394,
    2.6911196,
    3.2607325,
)

# Signed-4D 16-Shape (S4D-2b) positive-orthant 4D codebook (exact 2.00 bpw):
#   byte = (sign_bits << 4) | shape_idx, bit (4+j)=1 iff coord j < 0.
_S4D_PARAMS: tuple[float, ...] = (
    0.3606643,  # a0: orbit 0 (1)
    0.4364638,  # b0: orbit 1 low
    1.1860672,  # b1: orbit 1 spike (4)
    0.5284678,  # c0: orbit 2 low
    1.4812199,  # c1: orbit 2 double spike (6)
    0.5920911,  # d0: orbit 3 low
    2.3034594,  # d1: orbit 3 tall spike (4)
    1.4932555,  # e0: orbit 4 outer shell (1)
)

_LM_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
_CB_FP16_CACHE: dict[tuple[int, str], torch.Tensor] = {}
_CB_FP8_CACHE: dict[tuple[int, str], torch.Tensor] = {}
_UNPACK_CB_F32_CACHE: dict[tuple[int, str], torch.Tensor] = {}
_S4D_SHAPES_CACHE: dict[str, torch.Tensor] = {}
_S4D_LUT_F32_CACHE: dict[str, torch.Tensor] = {}
_S4D_LUT_FP16_CACHE: dict[str, torch.Tensor] = {}
_S4D_LUT_FP8_CACHE: dict[str, torch.Tensor] = {}
_S4D_SWAR_FP8_CACHE: dict[str, torch.Tensor] = {}
_S4D_SWAR_FP16_CACHE: dict[str, torch.Tensor] = {}
_S4D_SWAR_F32_CACHE: dict[str, torch.Tensor] = {}
_R_CAST_CACHE: dict[tuple[int, str, torch.dtype], tuple[Any, torch.Tensor]] = {}
_R_T_CAST_CACHE: dict[tuple[int, str, torch.dtype], tuple[Any, torch.Tensor]] = {}
_R_KV_PAIR_CACHE: dict[
    tuple[int, int, str, torch.dtype], tuple[Any, Any, torch.Tensor]
] = {}
_DUAL_BAND_QAB_CACHE: dict[
    tuple[int, str, int],
    tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}
_FP8_MMA_CAP_CACHE: dict[int, bool] = {}


def _env_first(*names: str, default: str = "") -> str:
    for name in names:
        val = os.environ.get(name)
        if val is not None and val.strip() != "":
            return val.strip()
    return default


def _env_bool(*names: str, default: bool = False) -> bool:
    raw = _env_first(*names).lower()
    if raw in ("1", "true", "yes"):
        return True
    if raw in ("0", "false", "no"):
        return False
    return default


def is_scratch_prefill_enabled() -> bool:
    """True when fast bounded-slab chunk-and-merge FlashAttention prefill is active.

    Default is ON (`<= 16 MiB` single shared flat BF16 slab per device, charged
    before KV-pool sizing so `mem_fraction_static >= 0.95` never OOMs). Set
    `SGLANG_MANIFOLD_USE_SCRATCH_PREFILL=0` to force 0 B direct Triton prefill.
    """
    raw = _env_first(
        "SGLANG_MANIFOLD_USE_SCRATCH_PREFILL", "MANIFOLD_USE_SCRATCH_PREFILL"
    ).lower()
    return raw not in ("0", "false", "no", "off")


def resolve_dequant_slab_bytes(max_slab_bytes: int | None = None) -> int:
    """Return the strictly bounded byte budget for the single shared BF16 prefill slab.

    Defaults to 16 MiB (4096 tokens for Hk=8, D=128) and is strictly capped at
    `<= 32 MiB` regardless of `max_context_len` or hostile env values.
    """
    cap = MAX_DEQUANT_SLAB_BYTES
    if max_slab_bytes is not None and int(max_slab_bytes) > 0:
        cap = min(cap, int(max_slab_bytes))
    env_mib = _env_first(
        "SGLANG_MANIFOLD_DEQUANT_SLAB_MIB", "MANIFOLD_DEQUANT_SLAB_MIB"
    )
    if env_mib:
        try:
            mib = int(float(env_mib))
            if mib > 0:
                return max(1024 * 1024, min(mib * 1024 * 1024, cap))
        except ValueError:
            pass
    return min(DEFAULT_DEQUANT_SLAB_BYTES, cap)


def resolve_dequant_slab_tokens(
    max_num_batched_tokens: int | None = None,
    *,
    block_size: int = 64,
    requested: int | None = None,
    num_kv_heads: int | None = None,
    head_size: int | None = None,
    max_slab_bytes: int | None = None,
) -> int:
    """Return a strictly bounded dequant slab size (in tokens), ALWAYS `<= 4096`,
    capped to `max_num_batched_tokens` when provided, and capped to `<= 16–32 MiB`
    total BF16 K+V bytes when `(num_kv_heads, head_size)` are provided.
    Never scales with `max_context_len`."""
    cap = MAX_DEQUANT_SLAB_TOKENS
    if max_num_batched_tokens is not None and int(max_num_batched_tokens) > 0:
        cap = min(cap, int(max_num_batched_tokens))
    bs = max(1, int(block_size))
    if (
        num_kv_heads is not None
        and head_size is not None
        and int(num_kv_heads) > 0
        and int(head_size) > 0
    ):
        byte_cap = resolve_dequant_slab_bytes(max_slab_bytes)
        bytes_per_tok = 2 * int(num_kv_heads) * int(head_size) * 2  # K + V BF16
        tok_by_bytes = max(1, byte_cap // max(1, bytes_per_tok))
        if tok_by_bytes >= bs:
            tok_by_bytes = (tok_by_bytes // bs) * bs
        cap = min(cap, tok_by_bytes)
    env_raw = _env_first(
        "SGLANG_MANIFOLD_DEQUANT_SLAB_TOKENS", "MANIFOLD_DEQUANT_SLAB_TOKENS"
    )
    if env_raw.isdigit() and int(env_raw) > 0:
        target = min(int(env_raw), cap)
    elif requested is not None and int(requested) > 0:
        target = min(int(requested), cap)
    elif max_num_batched_tokens is not None and int(max_num_batched_tokens) > 0:
        target = cap
    elif num_kv_heads is not None and head_size is not None:
        target = cap
    else:
        target = min(DEFAULT_DEQUANT_SLAB_TOKENS, cap)
    if target >= bs:
        target = (target // bs) * bs
    return max(1, min(target, cap, MAX_DEQUANT_SLAB_TOKENS))


def manifold_prefill_scratch_bytes(
    num_kv_heads: int,
    head_dim: int,
    *,
    block_size: int = 64,
    max_context_len: int = 0,
    max_num_batched_tokens: int | None = None,
    max_slab_bytes: int | None = None,
) -> int:
    """Exact byte size of the single shared BF16 prefill scratch slab per device.

    Returns 0 when zero-scratch direct Triton prefill is selected
    (`SGLANG_MANIFOLD_USE_SCRATCH_PREFILL=0`) or when `head_dim > 256` (FA2
    ineligible). Strictly bounded `<= 16 MiB` default / `<= 32 MiB` ceiling.
    """
    if (
        not is_scratch_prefill_enabled()
        or int(num_kv_heads) <= 0
        or int(head_dim) <= 0
        or int(head_dim) > 256
    ):
        return 0
    slab_cap = resolve_dequant_slab_tokens(
        max_num_batched_tokens=max_num_batched_tokens,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_dim,
        max_slab_bytes=max_slab_bytes,
    )
    bs = max(1, int(block_size))
    alloc_len = (
        min(((int(max_context_len) + bs - 1) // bs) * bs, slab_cap)
        if int(max_context_len) > 0
        else slab_cap
    )
    byte_cap = resolve_dequant_slab_bytes(max_slab_bytes)
    return min(byte_cap, 2 * alloc_len * int(num_kv_heads) * int(head_dim) * 2)


def is_anchor_page_16_enabled() -> bool:
    """True when APC-safe `P=16` Causal Anchor-Page mode (`M=4`) is enabled."""
    if _env_bool("SGLANG_MANIFOLD_ANCHOR_PAGE_16", "MANIFOLD_ANCHOR_PAGE_16"):
        return True
    return os.environ.get("MANIFOLD_KV_PAGE_SIZE", "").strip() == "16"


def is_dual_band_dc_enabled() -> bool:
    """True when live FP64-reanchored Dual-Band DC is enabled."""
    return _env_bool("SGLANG_MANIFOLD_DUAL_BAND_DC", "MANIFOLD_DUAL_BAND_DC")


def is_auto_demote_enabled() -> bool:
    """True when physical 2-plane `Manifold-Nested` Auto-Demotion is enabled."""
    return _env_bool("SGLANG_MANIFOLD_AUTO_DEMOTE", "MANIFOLD_AUTO_DEMOTE")


def get_auto_demote_config() -> dict[str, float | int]:
    """Read automatic KV-pressure demotion watermarks and tier caps from env.

    Default cap is `TIER_K4V2` (`K4V4 -> K4V2`); `TIER_K2V2` requires explicit
    opt-in via `SGLANG_MANIFOLD_ALLOW_K2_DEMOTE=1` or `MAX_DEMOTE_TIER=k2v2`.
    """

    def _env_float(
        names: tuple[str, ...], default: float, lo: float = 0.01, hi: float = 0.995
    ) -> float:
        raw = _env_first(*names)
        if not raw:
            return default
        try:
            return max(lo, min(hi, float(raw)))
        except ValueError:
            return default

    def _env_int(names: tuple[str, ...], default: int, lo: int = 0) -> int:
        raw = _env_first(*names)
        if not raw:
            return default
        try:
            return max(lo, int(raw))
        except ValueError:
            return default

    hwm = _env_float(
        ("SGLANG_MANIFOLD_DEMOTE_HIGH_WATER", "MANIFOLD_DEMOTE_HIGH_WATER"), 0.85
    )
    cwm = _env_float(
        ("SGLANG_MANIFOLD_DEMOTE_CRITICAL_WATER", "MANIFOLD_DEMOTE_CRITICAL_WATER"),
        0.95,
    )
    if cwm < hwm:
        cwm = min(0.995, hwm + 0.05)
    allow_k2 = _env_bool(
        "SGLANG_MANIFOLD_ALLOW_K2_DEMOTE", "MANIFOLD_ALLOW_K2_DEMOTE"
    )
    raw_tier = _env_first(
        "SGLANG_MANIFOLD_MAX_DEMOTE_TIER", "MANIFOLD_MAX_DEMOTE_TIER"
    ).lower()
    if raw_tier in ("k2v2", "2", "tier_k2v2"):
        max_tier = TIER_K2V2
    elif raw_tier in ("k4v2", "1", "tier_k4v2"):
        max_tier = TIER_K4V2
    elif raw_tier in ("k4v4", "0", "tier_k4v4"):
        max_tier = TIER_K4V4
    else:
        max_tier = TIER_K2V2 if allow_k2 else TIER_K4V2
    return {
        "high_water_mark": hwm,
        "critical_water_mark": cwm,
        "protected_recent_turns": _env_int(
            (
                "SGLANG_MANIFOLD_PROTECTED_RECENT_TURNS",
                "MANIFOLD_PROTECTED_RECENT_TURNS",
            ),
            8,
        ),
        "protected_recent_pages": _env_int(
            (
                "SGLANG_MANIFOLD_PROTECTED_RECENT_PAGES",
                "MANIFOLD_PROTECTED_RECENT_PAGES",
            ),
            32,
        ),
        "max_demote_tier": max_tier,
    }


def is_absorbed_rv_enabled(layer: object | None = None) -> bool:
    """True when `R_v`/`R_v^T` is absorbed into `W_V`/`W_O` (0 online V/O rotation
    GEMMs)."""
    if layer is not None:
        flag = getattr(layer, "_mkv_absorbed_rv", None)
        if flag is not None:
            return bool(flag)
    return _env_bool("MANIFOLD_KV_ABSORBED_RV", "SGLANG_MANIFOLD_ABSORBED_RV")


def resolve_local_tail_enabled(
    preset_name: str | None,
    *,
    has_spec_decode: bool = False,
    auto_demote: bool = False,
) -> bool:
    """Resolve `SGLANG_MANIFOLD_LOCAL_TAIL` / `MANIFOLD_LOCAL_TAIL` (default `auto`).

    In `auto` mode, enables the per-layer exact BF16 tail ring only where it helps
    (`<= 2`-bit K or V presets, speculative decode, or auto-demotion), eliminating
    unnecessary tail VRAM overhead on 4-bit / 5-bit presets.
    """
    raw = _env_first(
        "SGLANG_MANIFOLD_LOCAL_TAIL", "MANIFOLD_LOCAL_TAIL", default="auto"
    ).lower()
    if raw in ("0", "false", "no"):
        return False
    if raw in ("1", "true", "yes"):
        return True
    if preset_name is not None and preset_name.lower() in MANIFOLD_PRESETS:
        p = MANIFOLD_PRESETS[preset_name.lower()]
        return bool(p.k_bits <= 2 or p.v_bits <= 2 or has_spec_decode or auto_demote)
    return True


@dataclass(frozen=True)
class ManifoldPreset:
    name: str
    k_bits: int
    v_bits: int
    fp16_scales: bool = True
    k_unbiased: bool = True
    v_unbiased: bool = False
    use_proj_exact: bool = True
    v_use_proj_exact: bool = False
    use_dc_gate: bool = True
    use_s4d: bool = False
    k_use_s4d: bool | None = None
    v_use_s4d: bool | None = None
    v_use_coherence: bool = False

    def __post_init__(self) -> None:
        if self.k_use_s4d is None:
            object.__setattr__(self, "k_use_s4d", self.use_s4d)
        if self.v_use_s4d is None:
            object.__setattr__(self, "v_use_s4d", self.use_s4d)

    @property
    def is_s4d_k(self) -> bool:
        return bool(self.k_use_s4d)

    @property
    def is_s4d_v(self) -> bool:
        return bool(self.v_use_s4d)

    @property
    def is_asymmetric(self) -> bool:
        return (self.k_bits != self.v_bits) or (self.is_s4d_k != self.is_s4d_v)

    @property
    def scale_bytes(self) -> int:
        return 2

    @property
    def scale_dtype(self) -> torch.dtype:
        return torch.float16


MANIFOLD_PRESETS: dict[str, ManifoldPreset] = {
    "manifold_2b2b": ManifoldPreset("manifold_2b2b", k_bits=2, v_bits=2),
    "manifold_s4d_2b2b": ManifoldPreset(
        "manifold_s4d_2b2b", k_bits=2, v_bits=2, use_s4d=True
    ),
    "manifold_4b_s4d2b": ManifoldPreset(
        "manifold_4b_s4d2b",
        k_bits=4,
        v_bits=2,
        use_s4d=False,
        k_use_s4d=False,
        v_use_s4d=True,
    ),
    "manifold_4b4b": ManifoldPreset("manifold_4b4b", k_bits=4, v_bits=4),
    "manifold_5b5b_fp16": ManifoldPreset("manifold_5b5b_fp16", k_bits=5, v_bits=5),
}


def get_manifold_preset(
    kv_cache_dtype: str, *, is_hybrid: bool = False
) -> ManifoldPreset:
    key = kv_cache_dtype.lower().strip().replace("-", "_")
    if key not in MANIFOLD_PRESETS:
        raise ValueError(
            f"Unknown ManifoldKV dtype {kv_cache_dtype!r}. "
            f"Valid presets: {list(MANIFOLD_PRESETS)}"
        )
    preset = MANIFOLD_PRESETS[key]
    v_mode = _env_first(
        "SGLANG_MANIFOLD_VALUE_SCALE", "MANIFOLD_VALUE_SCALE", default="auto"
    ).lower()
    coh_env = _env_bool(
        "SGLANG_MANIFOLD_VALUE_COHERENCE", "MANIFOLD_VALUE_COHERENCE"
    )
    if v_mode in ("coherence", "online", "cb_star") or coh_env:
        return replace(
            preset, v_use_proj_exact=False, v_unbiased=False, v_use_coherence=True
        )
    if v_mode in ("proj", "proj_exact", "s_star") or (v_mode == "auto" and is_hybrid):
        return replace(
            preset, v_use_proj_exact=True, v_unbiased=True, v_use_coherence=False
        )
    return preset


def dc_subblock_size(block_size: int) -> int:
    """Choose planar DC sub-block size dividing `block_size` (64 in production)."""
    if block_size >= 64 and block_size % 64 == 0:
        return 64
    if block_size >= 32 and block_size % 32 == 0:
        return 32
    if block_size >= 16 and block_size % 16 == 0:
        return 16
    return block_size


def subblock_layout(
    head_dim: int, preset: ManifoldPreset, sub_blk: int = 64
) -> dict[str, tuple[int, int]]:
    """Return byte `(start, end)` offsets inside ONE planar `(phys_sub, kv_head)`
    buffer."""
    if head_dim % 8 != 0:
        raise ValueError(f"ManifoldKV requires head_dim % 8 == 0, got {head_dim}")
    k_pack = (head_dim * preset.k_bits) // 8
    v_pack = (head_dim * preset.v_bits) // 8
    o = 0
    out: dict[str, tuple[int, int]] = {}
    for name, sz in (
        ("k_codes", sub_blk * k_pack),
        ("v_codes", sub_blk * v_pack),
        ("k_sc", sub_blk * 2),
        ("v_sc", sub_blk * 2),
        ("k_mu", head_dim * 2),
        ("v_mu", head_dim * 2),
    ):
        out[name] = (o, o + sz)
        o += sz
    return out


def anchor_page_layout(
    head_dim: int, preset: ManifoldPreset, page_size: int = ANCHOR_PAGE_SIZE
) -> dict[str, tuple[int, int]]:
    """Byte `[start, end)` layout of one homogeneous `P=16` Causal Anchor-Page payload.

    DC means `(k_mu, v_mu)` live in the separate anchor DC sideband slab
    `anchor_dc_slab[phys_anc, Hk, 2, D]` (amortized over `M=4` pages = `4 B/h/t`).
    """
    if head_dim % 8 != 0:
        raise ValueError(f"ManifoldKV requires head_dim % 8 == 0, got {head_dim}")
    k_pack = (head_dim * preset.k_bits) // 8
    v_pack = (head_dim * preset.v_bits) // 8
    o = 0
    out: dict[str, tuple[int, int]] = {}
    for name, sz in (
        ("k_codes", page_size * k_pack),
        ("v_codes", page_size * v_pack),
        ("k_sc", page_size * 2),
        ("v_sc", page_size * 2),
    ):
        out[name] = (o, o + sz)
        o += sz
    out["total"] = (0, o)
    return out


def anchor_page_slot_size(
    head_dim: int,
    preset: ManifoldPreset | str,
    page_size: int = ANCHOR_PAGE_SIZE,
) -> int:
    """Per-(token, head) bytes inside a `P=16` Causal Anchor-Page (4-byte aligned)."""
    if isinstance(preset, str):
        preset = get_manifold_preset(preset)
    raw = anchor_page_layout(head_dim, preset, page_size=page_size)["total"][1]
    return (((raw + page_size - 1) // page_size + 3) // 4) * 4


def anchor_page_amortized_bytes_per_head_per_token(
    head_dim: int,
    preset: ManifoldPreset | str,
    page_size: int = ANCHOR_PAGE_SIZE,
    macro_period: int = ANCHOR_MACRO_PERIOD,
) -> float:
    """Total amortized wire rate (payload + anchor DC sideband) for `P=16, M=4`."""
    if isinstance(preset, str):
        preset = get_manifold_preset(preset)
    payload_per_tok = (head_dim * preset.k_bits) // 8 + (
        head_dim * preset.v_bits
    ) // 8 + 4
    dc_per_tok = (4.0 * head_dim) / float(page_size * macro_period)
    return float(payload_per_tok) + dc_per_tok


def slot_offsets(head_dim: int, preset: ManifoldPreset) -> dict[str, tuple[int, int]]:
    """Legacy per-token offsets (kept for compatibility); planar ops use
    `subblock_layout`."""
    if head_dim % 8 != 0:
        raise ValueError(f"ManifoldKV requires head_dim % 8 == 0, got {head_dim}")
    k_cb = (head_dim * preset.k_bits) // 8
    v_cb = (head_dim * preset.v_bits) // 8
    sb = preset.scale_bytes
    o = 0
    out: dict[str, tuple[int, int]] = {}
    for name, sz in (
        ("k_codes", k_cb),
        ("k_sc", sb),
        ("v_codes", v_cb),
        ("v_sc", sb),
    ):
        out[name] = (o, o + sz)
        o += sz
    return out


def slot_size(head_dim: int, preset: ManifoldPreset | str, block_size: int = 64) -> int:
    """Total 4-byte-aligned byte size per (token, kv_head) including amortized FP16 DC
    means."""
    if isinstance(preset, str):
        preset = get_manifold_preset(preset)
    sub_blk = dc_subblock_size(block_size)
    layout = subblock_layout(head_dim, preset, sub_blk=sub_blk)
    raw_sub = layout["v_mu"][1]
    per_tok = (raw_sub + sub_blk - 1) // sub_blk
    return ((per_tok + 3) // 4) * 4


def subblock_has_dc_space(
    head_dim: int, preset: ManifoldPreset, sub_blk: int, slot_bytes: int
) -> bool:
    """Check whether `sub_blk * slot_bytes` holds planar codes, scales, and FP16 DC
    means."""
    return (
        sub_blk * slot_bytes
        >= subblock_layout(head_dim, preset, sub_blk=sub_blk)["v_mu"][1]
    )


def _is_graph_capturing(device: torch.device) -> bool:
    if device.type == "cuda":
        return torch.cuda.is_current_stream_capturing()
    if device.type == "xpu":
        fn = getattr(torch.xpu, "is_current_stream_capturing", None)
        return bool(fn()) if fn is not None else False
    return False


def _supports_fp8_mma_device(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    if _env_bool("SGLANG_MANIFOLD_DISABLE_FP8_MMA", "MANIFOLD_DISABLE_FP8_MMA"):
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cap = _FP8_MMA_CAP_CACHE.get(idx)
    if cap is None:
        major, minor = torch.cuda.get_device_capability(idx)
        cap = (major, minor) >= (8, 9) and hasattr(torch, "float8_e4m3fn")
        _FP8_MMA_CAP_CACHE[idx] = cap
    return cap


def pack_scale_gate_u16(sc: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Pack positive FP16 scale (bits 0..14) + 1-bit DC gate (bit 15) into uint16."""
    sc_f16 = (
        torch.nan_to_num(sc.abs(), nan=0.0, posinf=65504.0, neginf=0.0)
        .clamp(0.0, 65504.0)
        .to(torch.float16)
        .contiguous()
    )
    sc_i32 = sc_f16.view(torch.int16).to(torch.int32) & 0x7FFF
    g_mask = gate.to(torch.int32) << 15
    return (sc_i32 | g_mask).to(torch.int16).view(torch.uint16)


def unpack_scale_gate_u16(u16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack `(positive_fp32_scale, float32_gate_0_or_1)` from uint16."""
    ui = u16.contiguous().view(torch.int16).to(torch.int32)
    gate = ((ui >> 15) & 1).to(torch.float32)
    mag_i16 = (ui & 0x7FFF).to(torch.int16)
    sc = mag_i16.view(torch.float16).float()
    return sc, gate


def get_lloyd_max_codebook(
    bits: int, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact symmetric `(centroids[2^b], thresholds[2^b - 1])` for N(0, 1)."""
    dev = torch.device(device)
    key = (bits, str(dev))
    if key in _LM_CACHE:
        return _LM_CACHE[key]
    if bits == 2:
        c = torch.tensor(_SYMMETRIC_CB_2, device=dev, dtype=torch.float32)
    elif bits == 4:
        c = torch.tensor(_SYMMETRIC_CB_4, device=dev, dtype=torch.float32)
    elif bits == 5:
        c = torch.tensor(_SYMMETRIC_CB_5, device=dev, dtype=torch.float32)
    else:
        raise ValueError(
            f"Unsupported ManifoldKV bit-width {bits}; expected 2, 4, or 5"
        )
    t = 0.5 * (c[:-1] + c[1:])
    res = (c, t)
    if not _is_graph_capturing(dev):
        _LM_CACHE[key] = res
    return res


def get_lloyd_max_5b_pos(
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the 16 positive magnitudes and 15 positive thresholds for 4+1 bit-sliced
    5-bit LM."""
    cb, _ = get_lloyd_max_codebook(5, device)
    cb_pos = cb[16:].contiguous()
    thr_pos = (0.5 * (cb_pos[:-1] + cb_pos[1:])).contiguous()
    return cb_pos, thr_pos


def get_unpack_cb_f32(bits: int, device: torch.device | str) -> torch.Tensor:
    """Return F32 unpack codebook (for 5-bit: `[+pos[16], -pos[16]]` matching 4+1 layout)."""
    dev = torch.device(device)
    key = (bits, str(dev))
    t = _UNPACK_CB_F32_CACHE.get(key)
    if t is None:
        if bits == 5:
            cb_pos, _ = get_lloyd_max_5b_pos(dev)
            t = torch.cat([cb_pos, -cb_pos]).contiguous()
        else:
            t = get_lloyd_max_codebook(bits, dev)[0].contiguous()
        if not _is_graph_capturing(dev):
            _UNPACK_CB_F32_CACHE[key] = t
    return t


def get_cb_fp16(bits: int, device: torch.device | str) -> torch.Tensor:
    dev = torch.device(device)
    key = (bits, str(dev))
    t = _CB_FP16_CACHE.get(key)
    if t is None:
        if bits == 5:
            cb_pos, _ = get_lloyd_max_5b_pos(dev)
            t = torch.cat([cb_pos, -cb_pos]).to(torch.float16).contiguous()
        else:
            t = get_lloyd_max_codebook(bits, dev)[0].to(torch.float16).contiguous()
        if not _is_graph_capturing(dev):
            _CB_FP16_CACHE[key] = t
    return t


def get_cb_fp8(bits: int, device: torch.device | str) -> torch.Tensor:
    dev = torch.device(device)
    key = (bits, str(dev))
    t = _CB_FP8_CACHE.get(key)
    if t is None:
        t = get_lloyd_max_codebook(bits, dev)[0].to(torch.float8_e4m3fn).contiguous()
        if not _is_graph_capturing(dev):
            _CB_FP8_CACHE[key] = t
    return t


def get_s4d_shapes_f32(device: torch.device | str) -> torch.Tensor:
    dev = torch.device(device)
    key = str(dev)
    t = _S4D_SHAPES_CACHE.get(key)
    if t is None:
        a0, b0, b1, c0, c1, d0, d1, e0 = _S4D_PARAMS
        t = torch.tensor(
            [
                [a0, a0, a0, a0],
                [b1, b0, b0, b0],
                [b0, b1, b0, b0],
                [b0, b0, b1, b0],
                [b0, b0, b0, b1],
                [c1, c1, c0, c0],
                [c1, c0, c1, c0],
                [c1, c0, c0, c1],
                [c0, c1, c1, c0],
                [c0, c1, c0, c1],
                [c0, c0, c1, c1],
                [d1, d0, d0, d0],
                [d0, d1, d0, d0],
                [d0, d0, d1, d0],
                [d0, d0, d0, d1],
                [e0, e0, e0, e0],
            ],
            device=dev,
            dtype=torch.float32,
        ).contiguous()
        if not _is_graph_capturing(dev):
            _S4D_SHAPES_CACHE[key] = t
    return t


def get_s4d_lut_f32(device: torch.device | str) -> torch.Tensor:
    dev = torch.device(device)
    key = str(dev)
    t = _S4D_LUT_F32_CACHE.get(key)
    if t is None:
        shapes = get_s4d_shapes_f32(dev)
        b = torch.arange(256, device=dev, dtype=torch.int64)
        shape_idx = b & 15
        sgn = torch.stack(
            [torch.where(((b >> (4 + j)) & 1) == 1, -1.0, 1.0) for j in range(4)],
            dim=-1,
        )
        t = (sgn * shapes[shape_idx]).contiguous()
        if not _is_graph_capturing(dev):
            _S4D_LUT_F32_CACHE[key] = t
    return t


def get_s4d_lut_fp16(device: torch.device | str) -> torch.Tensor:
    dev = torch.device(device)
    key = str(dev)
    t = _S4D_LUT_FP16_CACHE.get(key)
    if t is None:
        t = get_s4d_lut_f32(dev).to(torch.float16).contiguous()
        if not _is_graph_capturing(dev):
            _S4D_LUT_FP16_CACHE[key] = t
    return t


def get_s4d_lut_fp8(device: torch.device | str) -> torch.Tensor:
    dev = torch.device(device)
    key = str(dev)
    t = _S4D_LUT_FP8_CACHE.get(key)
    if t is None:
        t = get_s4d_lut_f32(dev).to(torch.float8_e4m3fn).contiguous()
        if not _is_graph_capturing(dev):
            _S4D_LUT_FP8_CACHE[key] = t
    return t


def get_s4d_swar_fp8(device: torch.device | str) -> torch.Tensor:
    """16-shape packed FP8x4 SWAR table (`int32[16]`, 64 bytes = 1 L1 cache line)."""
    dev = torch.device(device)
    key = str(dev)
    t = _S4D_SWAR_FP8_CACHE.get(key)
    if t is None:
        shapes_fp8 = get_s4d_shapes_f32(dev).to(torch.float8_e4m3fn).contiguous()
        b = shapes_fp8.view(torch.uint8).to(torch.int64)
        packed = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16) | (b[:, 3] << 24)
        t = packed.to(torch.int32).contiguous()
        if not _is_graph_capturing(dev):
            _S4D_SWAR_FP8_CACHE[key] = t
    return t


def get_s4d_swar_fp16(device: torch.device | str) -> torch.Tensor:
    """16-shape packed FP16x2 SWAR table (`int32[16, 2]`, 128 bytes = 1 L1 cache line)."""
    dev = torch.device(device)
    key = str(dev)
    t = _S4D_SWAR_FP16_CACHE.get(key)
    if t is None:
        shapes_f16 = get_s4d_shapes_f32(dev).to(torch.float16).contiguous()
        u16 = shapes_f16.view(torch.int16).to(torch.int64) & 0xFFFF
        w01 = u16[:, 0] | (u16[:, 1] << 16)
        w23 = u16[:, 2] | (u16[:, 3] << 16)
        t = torch.stack([w01, w23], dim=-1).to(torch.int32).contiguous()
        if not _is_graph_capturing(dev):
            _S4D_SWAR_FP16_CACHE[key] = t
    return t


def get_s4d_swar_f32(device: torch.device | str) -> torch.Tensor:
    """16-shape positive FP32 bit-pattern SWAR table (`int32[16, 4]`, 256 bytes)."""
    dev = torch.device(device)
    key = str(dev)
    t = _S4D_SWAR_F32_CACHE.get(key)
    if t is None:
        t = get_s4d_shapes_f32(dev).contiguous().view(torch.int32).contiguous()
        if not _is_graph_capturing(dev):
            _S4D_SWAR_F32_CACHE[key] = t
    return t


def s4d_decode_swar_fp8_torch(packed: torch.Tensor) -> torch.Tensor:
    """Exact 16-shape SWAR sign-XOR S4D-2b decode -> `(..., D)` float8_e4m3fn."""
    dev = packed.device
    shapes_u32 = get_s4d_swar_fp8(dev).to(torch.int64) & 0xFFFFFFFF
    raw = packed.to(torch.int64) & 0xFF
    shape_w = shapes_u32[raw & 0xF]
    sgn = (raw >> 4) & 0xF
    sign_w = ((sgn * 0x00204081) & 0x01010101) << 7
    fp8x4 = shape_w ^ sign_w
    bytes_4 = torch.stack(
        [
            (fp8x4 & 0xFF).to(torch.uint8),
            ((fp8x4 >> 8) & 0xFF).to(torch.uint8),
            ((fp8x4 >> 16) & 0xFF).to(torch.uint8),
            ((fp8x4 >> 24) & 0xFF).to(torch.uint8),
        ],
        dim=-1,
    )
    return (
        bytes_4.reshape(*packed.shape[:-1], packed.shape[-1] * 4)
        .contiguous()
        .view(torch.float8_e4m3fn)
    )


def s4d_encode_4d(x_norm: torch.Tensor) -> torch.Tensor:
    """Encode `(..., D)` unit-RMS tensor into `(..., D // 4)` uint8 S4D-2b codes."""
    *lead, D = x_norm.shape
    xf = torch.nan_to_num(x_norm.float(), nan=0.0, posinf=0.0, neginf=0.0).reshape(
        *lead, D // 4, 4
    )
    shapes = get_s4d_shapes_f32(xf.device)
    shapes_sq = shapes.square().sum(dim=-1)
    dist = shapes_sq - 2.0 * torch.matmul(xf.abs(), shapes.T)
    shape_idx = dist.argmin(dim=-1)
    neg = (xf < 0.0).to(torch.int64)
    sign_bits = (
        neg[..., 0] | (neg[..., 1] << 1) | (neg[..., 2] << 2) | (neg[..., 3] << 3)
    )
    return ((sign_bits << 4) | shape_idx).to(torch.uint8).contiguous()


def s4d_decode_4d(packed: torch.Tensor) -> torch.Tensor:
    """Decode `(..., D // 4)` uint8 S4D-2b codes into `(..., D)` float32."""
    lut = get_s4d_lut_f32(packed.device)
    vals = lut[packed.to(torch.int64)]
    return vals.reshape(*packed.shape[:-1], packed.shape[-1] * 4)


def s4d_encode_cosine_optimal(
    y: torch.Tensor,
    gain_grid: tuple[float, ...] = (0.85, 0.93, 1.00, 1.08, 1.18),
    coord_descent_steps: int = 2,
) -> torch.Tensor:
    """`S4D-2b++` cosine-optimal radial-scale encode search (0 extra bytes, 0 decode
    cost)."""
    D = y.shape[-1]
    if D % 4 != 0:
        raise ValueError(f"head_dim {D} must be divisible by 4")
    if y.numel() == 0:
        return torch.empty(
            (*y.shape[:-1], D // 4), dtype=torch.uint8, device=y.device
        )
    yf = torch.nan_to_num(y.float(), nan=0.0, posinf=0.0, neginf=0.0)
    lead = yf.shape[:-1]
    flat = yf.reshape(-1, D)
    rms = flat.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
    y_norm = flat / rms

    best_codes = torch.zeros(
        (flat.shape[0], D // 4), dtype=torch.uint8, device=yf.device
    )
    best_score = torch.full((flat.shape[0],), -1.0, dtype=torch.float32, device=yf.device)

    def _eval_and_keep(inv_lambda: torch.Tensor) -> None:
        nonlocal best_codes, best_score
        codes = s4d_encode_4d(y_norm * inv_lambda)
        q = s4d_decode_4d(codes)
        qy = (q * y_norm).sum(dim=-1)
        q2 = q.square().sum(dim=-1).clamp_min(1e-12)
        score = torch.where(qy > 0.0, (qy * qy) / q2, torch.zeros_like(qy))
        better = score > best_score
        best_codes = torch.where(better.unsqueeze(-1), codes, best_codes)
        best_score = torch.where(better, score, best_score)

    grid = gain_grid if len(gain_grid) > 0 else (1.0,)
    for lam in grid:
        inv_l = torch.full(
            (flat.shape[0], 1), 1.0 / max(float(lam), 1e-6), device=yf.device
        )
        _eval_and_keep(inv_l)

    for _ in range(max(0, int(coord_descent_steps))):
        q_best = s4d_decode_4d(best_codes)
        qy = (q_best * y_norm).sum(dim=-1, keepdim=True)
        q2 = q_best.square().sum(dim=-1, keepdim=True).clamp_min(1e-12)
        lam_opt = (qy / q2).clamp(0.25, 4.0)
        _eval_and_keep(1.0 / lam_opt)

    return best_codes.reshape(*lead, D // 4).contiguous()


def compute_online_v_coherence_scale(
    y: torch.Tensor, y_hat_ols: torch.Tensor
) -> torch.Tensor:
    """Online per-block Value-coherence optimal multiplier `c_b*` (Prop. 1(3)).

    Args:
        y: `[B, ..., D]` centered rotated Value residuals.
        y_hat_ols: `[B, ..., D]` OLS reconstructions `s_ols * q_t`.

    Returns:
        `c_b*` tensor of shape `y.shape[1:-1]` (one scalar per head) in
        `[1, 1/(1-delta_b)]`.
    """
    yf = torch.nan_to_num(y.float(), nan=0.0, posinf=0.0, neginf=0.0)
    yhf = torch.nan_to_num(y_hat_ols.float(), nan=0.0, posinf=0.0, neginf=0.0)
    tot_y_sq = yf.square().sum(dim=(0, -1))
    err_sq = (yf - yhf).square().sum(dim=(0, -1))
    delta_b = (err_sq / tot_y_sq.clamp_min(1e-12)).clamp(0.0, 0.5)
    one_m_d = (1.0 - delta_b).clamp_min(1e-3)
    sum_y = yf.sum(dim=0)
    rho_v = sum_y.square().sum(dim=-1) / tot_y_sq.clamp_min(1e-12)
    eta = yhf - one_m_d.unsqueeze(0).unsqueeze(-1) * yf
    tot_eta_sq = eta.square().sum(dim=(0, -1))
    rho_eta = eta.sum(dim=0).square().sum(dim=-1) / tot_eta_sq.clamp_min(1e-12)
    denom = one_m_d + delta_b * (rho_eta / rho_v.clamp_min(1.0))
    c_star = (1.0 / denom.clamp_min(1e-3)).clamp(min=1.0)
    c_star = torch.minimum(c_star, 1.0 / one_m_d)
    return torch.where(tot_y_sq > 1e-12, c_star, torch.ones_like(c_star))


def build_rht_matrix(
    head_dim: int, device: torch.device | str, seed: int = 1337
) -> torch.Tensor:
    """Build deterministic frozen Haar-orthogonal rotation matrix `Q in O(D)`."""
    if head_dim <= 0 or (head_dim & (head_dim - 1)) != 0:
        raise ValueError(f"ManifoldKV requires power-of-two head_dim, got {head_dim}")
    g = torch.Generator(device="cpu").manual_seed(seed + head_dim)
    M = torch.randn((head_dim, head_dim), generator=g, dtype=torch.float64)
    Q, R = torch.linalg.qr(M)
    signs = torch.sign(torch.diag(R))
    signs[signs == 0] = 1.0
    Q = Q * signs.unsqueeze(0)
    return Q.to(device=torch.device(device), dtype=torch.float32).contiguous()


def cast_r(
    R: torch.Tensor, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    key = (id(R), str(device), dtype)
    entry = _R_CAST_CACHE.get(key)
    if entry is not None:
        ref, cached = entry
        if (isinstance(ref, weakref.ReferenceType) and ref() is R) or ref is R:
            return cached
    out = R.to(device=device, dtype=dtype).contiguous()
    if not _is_graph_capturing(device):
        if len(_R_CAST_CACHE) >= 256:
            _R_CAST_CACHE.clear()
        try:
            ref_obj: Any = weakref.ref(R)
        except TypeError:
            ref_obj = R
        _R_CAST_CACHE[key] = (ref_obj, out)
    return out


def cast_r_t(
    R: torch.Tensor, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    key = (id(R), str(device), dtype)
    entry = _R_T_CAST_CACHE.get(key)
    if entry is not None:
        ref, cached = entry
        if (isinstance(ref, weakref.ReferenceType) and ref() is R) or ref is R:
            return cached
    out = R.to(device=device, dtype=dtype).T.contiguous()
    if not _is_graph_capturing(device):
        if len(_R_T_CAST_CACHE) >= 256:
            _R_T_CAST_CACHE.clear()
        try:
            ref_obj: Any = weakref.ref(R)
        except TypeError:
            ref_obj = R
        _R_T_CAST_CACHE[key] = (ref_obj, out)
    return out


def cast_r_kv_pair(
    R_k: torch.Tensor, R_v: torch.Tensor, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    key = (id(R_k), id(R_v), str(device), dtype)
    entry = _R_KV_PAIR_CACHE.get(key)
    if entry is not None:
        rk_ref, rv_ref, cached = entry
        rk_ok = (isinstance(rk_ref, weakref.ReferenceType) and rk_ref() is R_k) or (
            rk_ref is R_k
        )
        rv_ok = (isinstance(rv_ref, weakref.ReferenceType) and rv_ref() is R_v) or (
            rv_ref is R_v
        )
        if rk_ok and rv_ok:
            return cached
    pair = torch.stack(
        [
            R_k.to(device=device, dtype=dtype).contiguous(),
            R_v.to(device=device, dtype=dtype).contiguous(),
        ],
        dim=0,
    ).contiguous()
    if not _is_graph_capturing(device):
        if len(_R_KV_PAIR_CACHE) >= 256:
            _R_KV_PAIR_CACHE.clear()
        try:
            rk_obj: Any = weakref.ref(R_k)
            rv_obj: Any = weakref.ref(R_v)
        except TypeError:
            rk_obj, rv_obj = R_k, R_v
        _R_KV_PAIR_CACHE[key] = (rk_obj, rv_obj, pair)
    return pair


def rotate_kv_pair(
    key: torch.Tensor,
    value: torch.Tensor,
    R_k: torch.Tensor,
    R_v: torch.Tensor,
    work_dtype: torch.dtype,
    *,
    absorbed_rv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate `(key, value)` `[N, Hk, D]` -> `(k_rot, v_rot)` in `work_dtype`.

    When `absorbed_rv=True`, `value` is already in rotated space (`W_V' = R_v^T W_V`),
    skipping the V rotation GEMM completely.
    """
    dev = key.device
    if absorbed_rv:
        rk = cast_r(R_k, dev, work_dtype)
        k_rot = torch.matmul(key.to(work_dtype), rk).contiguous()
        v_rot = (
            value
            if (value.dtype == work_dtype and value.is_contiguous())
            else value.to(work_dtype).contiguous()
        )
        return k_rot, v_rot
    if R_k is R_v:
        r = cast_r(R_v, dev, work_dtype)
        if key.shape == value.shape:
            kv = torch.stack([key.to(work_dtype), value.to(work_dtype)], dim=0)
            rot = torch.matmul(kv, r)
            return rot[0].contiguous(), rot[1].contiguous()
        return (
            torch.matmul(key.to(work_dtype), r).contiguous(),
            torch.matmul(value.to(work_dtype), r).contiguous(),
        )
    if key.shape == value.shape:
        pair_r = cast_r_kv_pair(R_k, R_v, dev, work_dtype)
        N, Hk, D = key.shape
        kv_2d = torch.stack(
            [key.to(work_dtype).reshape(N * Hk, D), value.to(work_dtype).reshape(N * Hk, D)],
            dim=0,
        )
        rot = torch.bmm(kv_2d, pair_r)
        return rot[0].view(N, Hk, D).contiguous(), rot[1].view(N, Hk, D).contiguous()
    rk = cast_r(R_k, dev, work_dtype)
    rv = cast_r(R_v, dev, work_dtype)
    return (
        torch.matmul(key.to(work_dtype), rk).contiguous(),
        torch.matmul(value.to(work_dtype), rv).contiguous(),
    )


def prewarm_manifold_device_caches(
    device: torch.device,
    preset: ManifoldPreset,
    R_v: torch.Tensor,
    R_k: torch.Tensor | None = None,
    R_q: torch.Tensor | None = None,
    active_dtype: torch.dtype | None = None,
) -> None:
    """Eagerly populate active-dtype codebook/SWAR-LUT and rotation-cast caches before
    CUDA/XPU graph capture without wasting VRAM on unused FP16/BF16 duplicates."""
    if _is_graph_capturing(device):
        return
    if preset.is_s4d_k or preset.is_s4d_v:
        get_s4d_shapes_f32(device)
        get_s4d_swar_f32(device)
        get_s4d_swar_fp16(device)
        get_s4d_lut_f32(device)
        get_s4d_lut_fp16(device)
        if _supports_fp8_mma_device(device):
            get_s4d_swar_fp8(device)
            get_s4d_lut_fp8(device)
    for bits, is_s4d in (
        (preset.k_bits, preset.is_s4d_k),
        (preset.v_bits, preset.is_s4d_v),
    ):
        if not is_s4d:
            get_lloyd_max_codebook(bits, device)
            get_unpack_cb_f32(bits, device)
            get_cb_fp16(bits, device)
            if bits in (2, 4) and _supports_fp8_mma_device(device):
                get_cb_fp8(bits, device)
    cast_r_t(R_v, device, torch.float32)
    if active_dtype in (torch.bfloat16, torch.float16):
        warm_dtypes: tuple[torch.dtype, ...] = (active_dtype, torch.float32)
    else:
        warm_dtypes = (torch.bfloat16, torch.float16, torch.float32)
    distinct_rk = R_k is not None and R_k is not R_v
    for dt in warm_dtypes:
        cast_r(R_v, device, dt)
        cast_r_t(R_v, device, dt)
        if distinct_rk:
            assert R_k is not None
            cast_r(R_k, device, dt)
            cast_r_kv_pair(R_k, R_v, device, dt)
        if R_q is not None and R_q is not R_v:
            cast_r(R_q, device, dt)


def _rope_pair_rms(
    g: torch.Tensor, rotary_dim: int, is_neox_style: bool = True
) -> torch.Tensor:
    gf = g.detach().float().reshape(-1)
    out = gf.abs().clone()
    rdim = min(max(int(rotary_dim), 0), gf.numel())
    rdim -= rdim & 1
    if rdim > 0:
        if is_neox_style:
            half = rdim // 2
            g0 = gf[:half]
            g1 = gf[half:rdim]
            bar = torch.sqrt(0.5 * (g0 * g0 + g1 * g1))
            out[:half] = bar
            out[half:rdim] = bar
        else:
            even = gf[0:rdim:2]
            odd = gf[1:rdim:2]
            bar = torch.sqrt(0.5 * (even * even + odd * odd))
            out[0:rdim:2] = bar
            out[1:rdim:2] = bar
    return out


def compute_postrope_cs_precond(
    k_norm_w: torch.Tensor,
    q_norm_w: torch.Tensor,
    rotary_dim: int,
    is_neox_style: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact 0-byte post-RoPE Cauchy-Schwarz diagonal preconditioner
    `d_q = sqrt(bar{g}_k / bar{g}_q)` and `d_k_inv = 1 / d_q` so
    `<(d_q * q) R, (d_k_inv * k) R> = <q, k>` identically for every RoPE angle."""
    bar_gk = _rope_pair_rms(k_norm_w, rotary_dim, is_neox_style=is_neox_style)
    bar_gq = _rope_pair_rms(q_norm_w, rotary_dim, is_neox_style=is_neox_style).to(
        bar_gk.device
    )
    d_q = torch.sqrt(bar_gk.clamp_min(1e-6) / bar_gq.clamp_min(1e-6)).clamp(0.25, 4.0)
    d_k_inv = torch.where(bar_gk > 1e-8, 1.0 / d_q, torch.zeros_like(d_q))
    return d_q, d_k_inv


def _is_unit_offset_norm(norm_mod: object, w: torch.Tensor | None) -> bool:
    if hasattr(norm_mod, "scale_shift"):
        try:
            return float(getattr(norm_mod, "scale_shift")) != 0.0
        except (TypeError, ValueError):
            pass
    if getattr(norm_mod, "add_unit_offset", False):
        return True
    if w is not None and getattr(w, "dummy_weight_value", None) == 0.0:
        return True
    cls_name = type(norm_mod).__name__.lower()
    return any(tok in cls_name for tok in ("gemma", "qwen3_5", "qwen3next"))


def _effective_qk_norm_weight(norm_mod: object, D: int) -> torch.Tensor | None:
    """Return effective per-channel affine gain `g` of a Q/K norm module."""
    w = getattr(norm_mod, "weight", None)
    if w is not None and w.numel() != D:
        return None
    if w is None and not callable(norm_mod):
        return None

    eps = float(
        getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 0.0)) or 0.0
    )
    unit_hint = _is_unit_offset_norm(norm_mod, w)

    if (
        callable(norm_mod)
        and D >= 2
        and (D % 2 == 0)
        and (w is None or w.device.type != "meta")
    ):
        dev = w.device if w is not None else torch.device("cpu")
        dt = w.dtype if (w is not None and w.is_floating_point()) else torch.float32
        try:
            with torch.no_grad():
                v = torch.empty((1, D), device=dev, dtype=dt)
                v[0, 0::2] = 1.0
                v[0, 1::2] = -1.0
                y_pos = norm_mod(v.clone())
                if isinstance(y_pos, tuple):
                    y_pos = y_pos[0]
                y_neg = norm_mod((-v).clone())
                if isinstance(y_neg, tuple):
                    y_neg = y_neg[0]
                if y_pos.numel() == D and y_neg.numel() == D:
                    g_probe = (
                        0.5
                        * (y_pos.float() - y_neg.float()).reshape(D)
                        * v.float().reshape(D)
                        * ((1.0 + eps) ** 0.5)
                    )
                    if torch.isfinite(g_probe).all():
                        if w is None:
                            return g_probe.detach()
                        wf = w.detach().float().reshape(D)
                        err_direct = (
                            ((g_probe - wf).abs() / wf.abs().clamp_min(1.0))
                            .median()
                            .item()
                        )
                        err_unit = (
                            (
                                (g_probe - (wf + 1.0)).abs()
                                / (wf + 1.0).abs().clamp_min(1.0)
                            )
                            .median()
                            .item()
                        )
                        if abs(err_unit - err_direct) < 1e-4:
                            return wf + 1.0 if unit_hint else wf
                        if err_unit < 0.05 and err_unit < err_direct:
                            return wf + 1.0
                        if err_direct < 0.05:
                            return wf
                        return g_probe.detach()
        except Exception:
            pass

    if w is None:
        return None
    wf = w.detach().float().reshape(D)
    return wf + 1.0 if unit_hint else wf


_ATTN_LAYER_TYPES = frozenset(
    {"full_attention", "attention", "sliding_attention", "swa"}
)


def _detect_hybrid_attention_model(model: torch.nn.Module) -> bool:
    """Detect mixed-mixer hybrid architectures (Mamba/GDN/ShortConv + Attention)."""
    cfg = getattr(model, "config", None)
    if cfg is not None:
        layer_types = getattr(cfg, "layer_types", None)
        if isinstance(layer_types, (list, tuple)) and layer_types:
            unique_types = {str(t).lower() for t in layer_types}
            has_attn = any(t in _ATTN_LAYER_TYPES for t in unique_types)
            has_non_attn = any(t not in _ATTN_LAYER_TYPES for t in unique_types)
            if has_attn and has_non_attn:
                return True
        if getattr(cfg, "hybrid_override_pattern", None):
            return True
    return False


def attach_manifold_qk_norm_weights(model: torch.nn.Module) -> int:
    """Attach effective `(k_norm_gain, q_norm_gain, rotary_dim)` to every Attention
    layer whose parent module defines QK-norm, and tag layers with `_mkv_is_hybrid`
    on mixed-mixer hybrid models for automatic Value scaling selection."""
    is_hybrid = _detect_hybrid_attention_model(model)
    cfg = getattr(model, "config", None)
    p_rot = getattr(cfg, "partial_rotary_factor", None) if cfg is not None else None
    attached = 0
    for mod in model.modules():
        attn = getattr(mod, "attn", None)
        if attn is not None and is_hybrid:
            attn._mkv_is_hybrid = True
        k_norm = getattr(mod, "k_norm", None)
        q_norm = getattr(mod, "q_norm", None)
        if attn is None or k_norm is None or q_norm is None:
            continue
        kw_raw = getattr(k_norm, "weight", None)
        D = getattr(
            attn,
            "qk_head_dim",
            getattr(
                attn,
                "head_dim",
                getattr(attn, "head_size", kw_raw.numel() if kw_raw is not None else 0),
            ),
        )
        if not isinstance(D, int) or D <= 0:
            continue
        kw = _effective_qk_norm_weight(k_norm, D)
        qw = _effective_qk_norm_weight(q_norm, D)
        if kw is None or qw is None:
            continue
        rotary_emb = getattr(mod, "rotary_emb", None) or getattr(
            model, "rotary_emb", None
        )
        if rotary_emb is not None:
            rotary_dim = getattr(rotary_emb, "rotary_dim", D)
            is_neox = bool(getattr(rotary_emb, "is_neox_style", True))
        else:
            rot_dim_attr = getattr(mod, "rotary_dim", None)
            if isinstance(rot_dim_attr, int) and rot_dim_attr > 0:
                rotary_dim = rot_dim_attr
            elif isinstance(p_rot, (int, float)) and 0.0 < float(p_rot) < 1.0:
                rotary_dim = int(round(D * float(p_rot)))
            else:
                rotary_dim = D
            is_neox = bool(getattr(mod, "is_neox_style", True))
        attn._mkv_qk_norm = (kw.detach(), qw.detach(), int(rotary_dim))
        attn._mkv_qk_norm_neox = is_neox
        attached += 1
    return attached


def absorb_value_rotation_into_model(
    model: torch.nn.Module,
    *,
    head_dim: int | None = None,
    rotation_matrix: torch.Tensor | None = None,
    seed: int = 1337,
) -> int:
    """Absorb orthogonal `R_v` / `R_v^T` directly into `W_V` (`v_proj` or `qkv_proj`)
    and `W_O` (`o_proj`) so `ManifoldAttnBackend` skips BOTH online V/O rotation GEMMs
    automatically (`MANIFOLD_KV_ABSORBED_RV=1`). Idempotent."""
    cfg = getattr(model, "config", None)
    absorbed = 0
    r_cache: dict[tuple[int, str], torch.Tensor] = {}

    def _get_R(D: int, dev: torch.device) -> torch.Tensor:
        if rotation_matrix is not None:
            return rotation_matrix.to(device=dev, dtype=torch.float32)
        key = (D, str(dev))
        mat = r_cache.get(key)
        if mat is None:
            mat = build_rht_matrix(D, dev, seed=seed)
            r_cache[key] = mat
        return mat

    with torch.no_grad():
        for mod in model.modules():
            if getattr(mod, "_mkv_absorbed_rv", False):
                continue
            o_proj = getattr(mod, "o_proj", None)
            if o_proj is None or getattr(o_proj, "weight", None) is None:
                continue
            v_proj = getattr(mod, "v_proj", None)
            qkv_proj = getattr(mod, "qkv_proj", None)
            if (v_proj is None or getattr(v_proj, "weight", None) is None) and (
                qkv_proj is None or getattr(qkv_proj, "weight", None) is None
            ):
                continue
            attn = getattr(mod, "attn", None)
            D = (
                head_dim
                or getattr(attn, "qk_head_dim", None)
                or getattr(attn, "head_dim", None)
                or getattr(attn, "head_size", None)
                or getattr(mod, "head_dim", None)
                or (getattr(cfg, "head_dim", None) if cfg is not None else None)
            )
            if D is None and cfg is not None:
                hs = getattr(cfg, "hidden_size", None)
                nh = getattr(cfg, "num_attention_heads", None)
                if hs and nh:
                    D = int(hs) // int(nh)
            if not isinstance(D, int) or D <= 0:
                continue
            if o_proj.weight.shape[1] % D != 0:
                continue
            Hq = o_proj.weight.shape[1] // D
            R = _get_R(D, o_proj.weight.device)

            if v_proj is not None and getattr(v_proj, "weight", None) is not None:
                wv = v_proj.weight
                if wv.shape[0] % D != 0:
                    continue
                Hk = wv.shape[0] // D
                d_in = wv.shape[1]
                R_v_dev = _get_R(D, wv.device)
                RT_v = R_v_dev.T.contiguous()
                wv_new = torch.matmul(
                    RT_v.unsqueeze(0), wv.float().view(Hk, D, d_in)
                ).reshape(Hk * D, d_in)
                wv.copy_(wv_new.to(wv.dtype))
                if getattr(v_proj, "bias", None) is not None and v_proj.bias is not None:
                    bv = v_proj.bias
                    bv_new = torch.matmul(
                        bv.float().view(Hk, D), R_v_dev
                    ).reshape(Hk * D)
                    bv.copy_(bv_new.to(bv.dtype))
            elif qkv_proj is not None and getattr(qkv_proj, "weight", None) is not None:
                wqkv = qkv_proj.weight
                out_sizes = getattr(qkv_proj, "output_sizes", None)
                if out_sizes is not None and len(out_sizes) >= 3:
                    v_start = int(out_sizes[0]) + int(out_sizes[1])
                    v_sz = int(out_sizes[2])
                else:
                    Hk_cfg = (
                        getattr(attn, "tp_k_head_num", None)
                        or getattr(attn, "num_kv_heads", None)
                        or getattr(mod, "num_key_value_heads", None)
                        or getattr(mod, "num_kv_heads", None)
                        or (
                            getattr(cfg, "num_key_value_heads", None)
                            if cfg is not None
                            else None
                        )
                        or Hq
                    )
                    v_sz = int(Hk_cfg) * D
                    v_start = wqkv.shape[0] - v_sz
                if (
                    v_start < 0
                    or v_sz <= 0
                    or v_sz % D != 0
                    or v_start + v_sz > wqkv.shape[0]
                ):
                    continue
                Hk = v_sz // D
                d_in = wqkv.shape[1]
                R_v_dev = _get_R(D, wqkv.device)
                RT_v = R_v_dev.T.contiguous()
                wv_3d = wqkv[v_start : v_start + v_sz].float().view(Hk, D, d_in)
                wv_new = torch.matmul(RT_v.unsqueeze(0), wv_3d).reshape(v_sz, d_in)
                wqkv[v_start : v_start + v_sz].copy_(wv_new.to(wqkv.dtype))
                if (
                    getattr(qkv_proj, "bias", None) is not None
                    and qkv_proj.bias is not None
                ):
                    bqkv = qkv_proj.bias
                    bv_new = torch.matmul(
                        bqkv[v_start : v_start + v_sz].float().view(Hk, D), R_v_dev
                    ).reshape(v_sz)
                    bqkv[v_start : v_start + v_sz].copy_(bv_new.to(bqkv.dtype))

            wo = o_proj.weight
            d_out = wo.shape[0]
            wo_new = torch.matmul(wo.float().view(d_out, Hq, D), R).reshape(
                d_out, Hq * D
            )
            wo.copy_(wo_new.to(wo.dtype))

            mod._mkv_absorbed_rv = True
            if attn is not None:
                attn._mkv_absorbed_rv = True
            absorbed += 1

    if absorbed > 0:
        model.absorbed_manifold_rv = True
    return absorbed


# ---------------------------------------------------------------------------
# ManifoldKV v5: NoPE / High-Gain Erasure-Zeroing Guard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NoPEHighGainPolicy:
    """NoPE / High-Gain Erasure-Zeroing Guard policy.

    On NoPE layers (`rope_theta == 0`) or high post-QK-norm gain layers
    (`gain_index = gamma^2 * (gqa_ratio / 8) * (128 / head_dim) > 4.0`):
      - skips fast-band RoPE phase ALU on NoPE layers (`skip_fast_band_phase_alu=True`)
      - enforces exact erasure-zeroing scales `s_t*` / `c_b*`
      - locks global NoPE / high-gain Keys at `>= 4` bits (`min_key_bits=4`)
      - caps auto-demotion at `TIER_K4V2` (`max_demote_tier=TIER_K4V2`).
    """

    is_nope: bool
    is_high_gain: bool
    gain_index: float
    skip_fast_band_phase_alu: bool
    enforce_erasure_zeroing: bool
    min_key_bits: int
    max_demote_tier: int


def detect_nope_high_gain_sensitivity(
    rope_theta: float | None,
    qk_scale_factor: float = 1.0,
    gqa_ratio: float = 8.0,
    head_dim: int = 128,
    *,
    high_gain_threshold: float = 4.0,
) -> NoPEHighGainPolicy:
    """Compute the ManifoldKV v5 NoPE / High-Gain Erasure-Zeroing policy for a layer."""
    hd = max(1.0, float(head_dim))
    gamma = float(qk_scale_factor)
    gqa = max(1.0, float(gqa_ratio))
    is_nope = rope_theta is not None and float(rope_theta) == 0.0
    gain_index = (gamma * gamma) * (gqa / 8.0) * (128.0 / hd)
    is_high_gain = gain_index > float(high_gain_threshold)
    protect_keys = is_nope or is_high_gain
    return NoPEHighGainPolicy(
        is_nope=is_nope,
        is_high_gain=is_high_gain,
        gain_index=gain_index,
        skip_fast_band_phase_alu=is_nope,
        enforce_erasure_zeroing=protect_keys,
        min_key_bits=4 if protect_keys else 2,
        max_demote_tier=TIER_K4V2 if protect_keys else TIER_K2V2,
    )


# ---------------------------------------------------------------------------
# ManifoldKV v4/v5: FP64-Reanchored APC-Safe Dual-Band DC
# ---------------------------------------------------------------------------


def rope_inv_freq(
    rotary_dim: int,
    base: float = 10000.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Standard RoPE angular frequencies `omega_m = base^(-2m / rotary_dim)`."""
    rd = int(rotary_dim)
    if rd < 0 or (rd % 2) != 0:
        raise ValueError(f"rotary_dim must be even non-negative, got {rd}")
    if rd == 0:
        return torch.empty((0,), dtype=torch.float32, device=device)
    m = torch.arange(0, rd // 2, dtype=torch.float64, device=device)
    omega = float(base) ** (-2.0 * m / float(rd))
    return omega.to(torch.float32)


def select_fast_rope_pairs(
    rotary_dim: int,
    block_size: int = 64,
    base: float = 10000.0,
    max_fast_pairs: int = 16,
    threshold: float = math.pi / 2.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Select fast-band RoPE pair indices `m` where `B * omega_m > threshold`."""
    omega = rope_inv_freq(rotary_dim, base=base, device=device)
    idx = torch.nonzero((float(block_size) * omega) > float(threshold), as_tuple=False).reshape(-1)
    if max_fast_pairs is not None and idx.numel() > int(max_fast_pairs):
        idx = idx[: int(max_fast_pairs)]
    return idx.to(torch.int64)


@dataclass
class DualBandCarrier:
    """APC-canonical fast-band pre-RoPE positional carrier (`M_fast <= 16` pairs)."""

    c_fast: torch.Tensor  # (H, M_fast, 2) float16
    fast_pair_indices: torch.Tensor  # (M_fast,) int64
    omega_fast: torch.Tensor  # (M_fast,) float32
    active_mask: torch.Tensor  # (H,) bool
    rotary_dim: int
    is_neox_style: bool = True

    @property
    def num_fast_pairs(self) -> int:
        return int(self.fast_pair_indices.numel())

    @property
    def state_bytes_per_head(self) -> int:
        return 4 * self.num_fast_pairs


def _extract_rope_pairs(
    x: torch.Tensor,
    pair_indices: torch.Tensor,
    rotary_dim: int,
    is_neox_style: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    idx = pair_indices.to(x.device, dtype=torch.int64)
    if is_neox_style:
        half = rotary_dim // 2
        return x.index_select(-1, idx), x.index_select(-1, idx + half)
    return x.index_select(-1, 2 * idx), x.index_select(-1, 2 * idx + 1)


def _scatter_add_rope_pairs(
    x: torch.Tensor,
    delta_re: torch.Tensor,
    delta_im: torch.Tensor,
    pair_indices: torch.Tensor,
    rotary_dim: int,
    is_neox_style: bool = True,
) -> torch.Tensor:
    out = x.clone()
    if pair_indices.numel() == 0:
        return out
    idx = pair_indices.to(x.device, dtype=torch.int64)
    if is_neox_style:
        half = rotary_dim // 2
        out[..., idx] = out[..., idx] + delta_re
        out[..., idx + half] = out[..., idx + half] + delta_im
    else:
        out[..., 2 * idx] = out[..., 2 * idx] + delta_re
        out[..., 2 * idx + 1] = out[..., 2 * idx + 1] + delta_im
    return out


def estimate_fast_carrier_from_bias(
    k_bias: torch.Tensor,
    rotary_dim: int,
    block_size: int = 64,
    base: float = 10000.0,
    max_fast_pairs: int = 16,
    is_neox_style: bool = True,
    threshold: float = math.pi / 2.0,
) -> DualBandCarrier:
    """Case A (biased `k_proj`): APC-invariant fast-band carrier from `k_proj.bias`."""
    kb = torch.nan_to_num(
        k_bias.detach().float(), nan=0.0, posinf=_SCALE_CLAMP, neginf=-_SCALE_CLAMP
    )
    if kb.dim() == 1:
        kb = kb.unsqueeze(0)
    H = kb.shape[0]
    idx = select_fast_rope_pairs(
        rotary_dim,
        block_size=block_size,
        base=base,
        max_fast_pairs=max_fast_pairs,
        threshold=threshold,
        device=kb.device,
    )
    omega_all = rope_inv_freq(rotary_dim, base=base, device=kb.device)
    omega_fast = (
        omega_all[idx] if idx.numel() > 0 else torch.empty((0,), device=kb.device)
    )
    if idx.numel() == 0:
        c_fast = torch.zeros((H, 0, 2), dtype=torch.float16, device=kb.device)
        active = torch.zeros((H,), dtype=torch.bool, device=kb.device)
    else:
        re, im = _extract_rope_pairs(kb, idx, rotary_dim, is_neox_style=is_neox_style)
        c_fast = (
            torch.stack([re, im], dim=-1)
            .clamp(-_SCALE_CLAMP, _SCALE_CLAMP)
            .to(torch.float16)
        )
        active = c_fast.float().square().sum(dim=(1, 2)) > 1e-12
    return DualBandCarrier(
        c_fast=c_fast.contiguous(),
        fast_pair_indices=idx,
        omega_fast=omega_fast,
        active_mask=active,
        rotary_dim=int(rotary_dim),
        is_neox_style=bool(is_neox_style),
    )


def estimate_fast_carrier_from_block0(
    k_block0: torch.Tensor,
    positions0: torch.Tensor | None = None,
    rotary_dim: int | None = None,
    block_size: int = 64,
    base: float = 10000.0,
    max_fast_pairs: int = 16,
    sink_count: int = 4,
    is_neox_style: bool = True,
    norm_guard_ratio: float = 0.95,
    threshold: float = math.pi / 2.0,
) -> DualBandCarrier:
    """Case B (unbiased / QK-norm): APC-canonical fast-band carrier from Block 0."""
    B0, H, D = k_block0.shape
    rd = D if rotary_dim is None else int(rotary_dim)
    kf = torch.nan_to_num(
        k_block0.float(), nan=0.0, posinf=_SCALE_CLAMP, neginf=-_SCALE_CLAMP
    )
    dev = kf.device
    idx = select_fast_rope_pairs(
        rd,
        block_size=block_size,
        base=base,
        max_fast_pairs=max_fast_pairs,
        threshold=threshold,
        device=dev,
    )
    omega_all = rope_inv_freq(rd, base=base, device=dev)
    omega_fast = (
        omega_all[idx] if idx.numel() > 0 else torch.empty((0,), device=dev)
    )
    if idx.numel() == 0 or B0 == 0:
        return DualBandCarrier(
            c_fast=torch.zeros((H, idx.numel(), 2), dtype=torch.float16, device=dev),
            fast_pair_indices=idx,
            omega_fast=omega_fast,
            active_mask=torch.zeros((H,), dtype=torch.bool, device=dev),
            rotary_dim=rd,
            is_neox_style=bool(is_neox_style),
        )
    pos = (
        torch.arange(B0, device=dev, dtype=torch.float64)
        if positions0 is None
        else positions0.to(device=dev, dtype=torch.float64).reshape(B0)
    )
    start = min(max(int(sink_count), 0), max(B0 - 1, 0))
    k_use = kf[start:]
    pos_use = pos[start:]
    re, im = _extract_rope_pairs(k_use, idx, rd, is_neox_style=is_neox_style)
    theta = torch.remainder(
        pos_use[:, None] * omega_fast.to(torch.float64)[None, :], 2.0 * math.pi
    )
    cos_t = torch.cos(theta).to(torch.float32).unsqueeze(1)
    sin_t = torch.sin(theta).to(torch.float32).unsqueeze(1)
    pre_re = re * cos_t + im * sin_t
    pre_im = -re * sin_t + im * cos_t
    c_fp16 = (
        torch.stack([pre_re.mean(dim=0), pre_im.mean(dim=0)], dim=-1)
        .clamp(-_SCALE_CLAMP, _SCALE_CLAMP)
        .to(torch.float16)
    )
    cf = c_fp16.float()
    rot_re = cf[..., 0].unsqueeze(0) * cos_t - cf[..., 1].unsqueeze(0) * sin_t
    rot_im = cf[..., 0].unsqueeze(0) * sin_t + cf[..., 1].unsqueeze(0) * cos_t
    orig_e = (re.square() + im.square()).sum(dim=(0, 2))
    res_e = ((re - rot_re).square() + (im - rot_im).square()).sum(dim=(0, 2))
    active = (orig_e > 1e-12) & (res_e < float(norm_guard_ratio) * orig_e)
    c_fp16 = torch.where(active[:, None, None], c_fp16, torch.zeros_like(c_fp16))
    return DualBandCarrier(
        c_fast=c_fp16.contiguous(),
        fast_pair_indices=idx,
        omega_fast=omega_fast,
        active_mask=active,
        rotary_dim=rd,
        is_neox_style=bool(is_neox_style),
    )


def _apply_fast_carrier_delta(
    k_post_rope: torch.Tensor,
    positions: torch.Tensor,
    carrier: DualBandCarrier,
    sign: float,
) -> torch.Tensor:
    if carrier.num_fast_pairs == 0 or k_post_rope.shape[0] == 0:
        return k_post_rope.float().clone()
    kf = torch.nan_to_num(
        k_post_rope.float(), nan=0.0, posinf=_SCALE_CLAMP, neginf=-_SCALE_CLAMP
    )
    dev = kf.device
    T = kf.shape[0]
    pos = positions.to(device=dev, dtype=torch.float64).reshape(T)
    omega = carrier.omega_fast.to(device=dev, dtype=torch.float64)
    theta = torch.remainder(pos[:, None] * omega[None, :], 2.0 * math.pi)
    cos_t = torch.cos(theta).to(torch.float32).unsqueeze(1)
    sin_t = torch.sin(theta).to(torch.float32).unsqueeze(1)
    cf = carrier.c_fast.to(device=dev, dtype=torch.float32)
    mask = carrier.active_mask.to(device=dev).view(-1, 1, 1)
    cf = torch.where(mask, cf, torch.zeros_like(cf))
    c_re = cf[:, :, 0].unsqueeze(0)
    c_im = cf[:, :, 1].unsqueeze(0)
    rot_re = (c_re * cos_t - c_im * sin_t) * float(sign)
    rot_im = (c_re * sin_t + c_im * cos_t) * float(sign)
    return _scatter_add_rope_pairs(
        kf,
        rot_re,
        rot_im,
        carrier.fast_pair_indices,
        carrier.rotary_dim,
        carrier.is_neox_style,
    )


def subtract_fast_carrier_post_rope(
    k_post_rope: torch.Tensor,
    positions: torch.Tensor,
    carrier: DualBandCarrier,
) -> torch.Tensor:
    return _apply_fast_carrier_delta(k_post_rope, positions, carrier, sign=-1.0)


def add_fast_carrier_post_rope(
    k_post_rope: torch.Tensor,
    positions: torch.Tensor,
    carrier: DualBandCarrier,
) -> torch.Tensor:
    return _apply_fast_carrier_delta(k_post_rope, positions, carrier, sign=+1.0)


def is_dual_band_active(carrier: object | None) -> bool:
    if carrier is None:
        return False
    cached = getattr(carrier, "_mkv_any_active", None)
    if cached is not None:
        return bool(cached)
    if int(getattr(carrier, "num_fast_pairs", 0)) <= 0:
        return False
    mask = getattr(carrier, "active_mask", None)
    if mask is None:
        res = True
    elif isinstance(mask, torch.Tensor):
        if _is_graph_capturing(mask.device):
            return True
        res = bool(mask.any().item())
    else:
        res = bool(mask)
    try:
        object.__setattr__(carrier, "_mkv_any_active", res)
    except Exception:
        pass
    return res


def prewarm_dual_band_carrier(
    carrier: object | None, device: torch.device, num_heads: int
) -> None:
    """Cache GPU-resident Dual-Band carrier tensors before CUDA-graph capture."""
    if carrier is None or _is_graph_capturing(device):
        return
    if not is_dual_band_active(carrier):
        return
    M = int(getattr(carrier, "num_fast_pairs", 0))
    if M <= 0 or M > 16:
        return
    key = (id(carrier), str(device), int(num_heads))
    entry = _DUAL_BAND_QAB_CACHE.get(key)
    if entry is not None:
        ref = entry[0]
        if (isinstance(ref, weakref.ReferenceType) and ref() is carrier) or ref is carrier:
            return
    cf = carrier.c_fast.to(device=device, dtype=torch.float32)  # type: ignore[attr-defined]
    mask = carrier.active_mask.to(device=device).view(-1, 1, 1)  # type: ignore[attr-defined]
    cf = torch.where(mask, cf, torch.zeros_like(cf))
    Hk = cf.shape[0]
    num_kv_groups = max(1, int(num_heads) // Hk)
    cf_q = cf.repeat_interleave(num_kv_groups, dim=0)
    c_re_q = cf_q[:, :, 0].contiguous()
    c_im_q = cf_q[:, :, 1].contiguous()
    omega_f64 = torch.zeros((16,), device=device, dtype=torch.float64)
    omega_f64[:M] = carrier.omega_fast.to(device=device, dtype=torch.float64)  # type: ignore[attr-defined]
    pair_idx_dev = carrier.fast_pair_indices.to(device=device)  # type: ignore[attr-defined]
    if len(_DUAL_BAND_QAB_CACHE) >= 256:
        _DUAL_BAND_QAB_CACHE.clear()
    try:
        ref_obj: Any = weakref.ref(carrier)
    except TypeError:
        ref_obj = carrier
    _DUAL_BAND_QAB_CACHE[key] = (
        ref_obj,
        c_re_q,
        c_im_q,
        omega_f64.contiguous(),
        pair_idx_dev,
    )


def prepare_dual_band_q_ab(
    query: torch.Tensor,
    carrier: object | None,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Precompute `(db_a, db_b, omega_f64)` padded to `M_PAD=16` for Triton kernels."""
    if not is_dual_band_active(carrier):
        return None
    dev = query.device
    M = int(carrier.num_fast_pairs)  # type: ignore[attr-defined]
    if M <= 0 or M > 16:
        return None
    qf = torch.nan_to_num(query.float(), nan=0.0, posinf=0.0, neginf=0.0)
    Hq = qf.shape[-2]
    key = (id(carrier), str(dev), int(Hq))
    entry = _DUAL_BAND_QAB_CACHE.get(key)
    cached_ok = False
    if entry is not None:
        ref = entry[0]
        if (isinstance(ref, weakref.ReferenceType) and ref() is carrier) or ref is carrier:
            cached_ok = True
            _, c_re_q, c_im_q, omega_f64, pair_idx = entry
    if not cached_ok:
        cf = carrier.c_fast.to(device=dev, dtype=torch.float32)  # type: ignore[attr-defined]
        mask = carrier.active_mask.to(device=dev).view(-1, 1, 1)  # type: ignore[attr-defined]
        cf = torch.where(mask, cf, torch.zeros_like(cf))
        Hk = cf.shape[0]
        num_kv_groups = max(1, Hq // Hk)
        cf_q = cf.repeat_interleave(num_kv_groups, dim=0)
        c_re_q = cf_q[:, :, 0].contiguous()
        c_im_q = cf_q[:, :, 1].contiguous()
        omega_f64 = torch.zeros((16,), device=dev, dtype=torch.float64)
        omega_f64[:M] = carrier.omega_fast.to(device=dev, dtype=torch.float64)  # type: ignore[attr-defined]
        omega_f64 = omega_f64.contiguous()
        pair_idx = carrier.fast_pair_indices.to(device=dev)  # type: ignore[attr-defined]
        if not _is_graph_capturing(dev):
            if len(_DUAL_BAND_QAB_CACHE) >= 256:
                _DUAL_BAND_QAB_CACHE.clear()
            try:
                ref_obj: Any = weakref.ref(carrier)
            except TypeError:
                ref_obj = carrier
            _DUAL_BAND_QAB_CACHE[key] = (
                ref_obj,
                c_re_q,
                c_im_q,
                omega_f64,
                pair_idx,
            )
    q_re, q_im = _extract_rope_pairs(
        qf,
        pair_idx,
        carrier.rotary_dim,  # type: ignore[attr-defined]
        is_neox_style=carrier.is_neox_style,  # type: ignore[attr-defined]
    )
    lead_ones = (1,) * (qf.ndim - 2)
    c_re = c_re_q.view(*lead_ones, Hq, M)
    c_im = c_im_q.view(*lead_ones, Hq, M)
    a_raw = (q_re * c_re + q_im * c_im) * float(scale)
    b_raw = (-q_re * c_im + q_im * c_re) * float(scale)
    if M == 16:
        return a_raw.contiguous(), b_raw.contiguous(), omega_f64
    db_a = torch.zeros((*qf.shape[:-1], 16), device=dev, dtype=torch.float32)
    db_b = torch.zeros_like(db_a)
    db_a[..., :M] = a_raw
    db_b[..., :M] = b_raw
    return db_a.contiguous(), db_b.contiguous(), omega_f64


def dual_band_phase_reanchored(
    pos_base: int,
    n_steps: int,
    omega: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Re-anchor Dual-Band DC phase `(cos(w*pos_base), sin(w*pos_base))` in FP64 at page
    base so phase error stays `< 1e-6` even at `pos_base = 900_000+`."""
    dev = omega.device
    w64 = omega.detach().to(torch.float64)
    theta0 = torch.remainder(w64 * float(pos_base), 2.0 * math.pi)
    u = torch.cos(theta0).to(torch.float32)
    v = torch.sin(theta0).to(torch.float32)
    cw = torch.cos(w64).to(torch.float32)
    sw = torch.sin(w64).to(torch.float32)
    us = torch.empty((n_steps, w64.numel()), device=dev, dtype=torch.float32)
    vs = torch.empty((n_steps, w64.numel()), device=dev, dtype=torch.float32)
    for step in range(n_steps):
        us[step] = u
        vs[step] = v
        u_next = u * cw - v * sw
        v_next = u * sw + v * cw
        u, v = u_next, v_next
    return us, vs


def dual_band_carrier_logit_addback(
    q_postrope: torch.Tensor,
    c_fast: torch.Tensor,
    omega_fast: torch.Tensor,
    pos_base: int,
    n_steps: int,
) -> torch.Tensor:
    """Exact phase-reanchored fast-band carrier logit add-back over
    `[pos_base .. pos_base + n_steps)`."""
    qf = q_postrope.float()
    cf = c_fast.float().to(qf.device)
    q0, q1 = qf[..., 0::2], qf[..., 1::2]
    c0, c1 = cf[0::2], cf[1::2]
    a_q = q0 * c0 + q1 * c1
    b_q = -q0 * c1 + q1 * c0
    u, v = dual_band_phase_reanchored(pos_base, n_steps, omega_fast.to(qf.device))
    return torch.matmul(a_q, u.T) + torch.matmul(b_q, v.T)


def dual_band_carrier_logit_addback_heads(
    query: torch.Tensor,
    carrier: object,
    pos_base: int,
    n_steps: int,
) -> torch.Tensor:
    """Multi-head GQA FP64-reanchored fast-band carrier logit add-back."""
    dev = query.device
    if n_steps <= 0 or not is_dual_band_active(carrier):
        return torch.zeros(
            (*query.shape[:-1], max(0, n_steps)), device=dev, dtype=torch.float32
        )
    qf = torch.nan_to_num(query.float(), nan=0.0, posinf=0.0, neginf=0.0)
    q_re, q_im = _extract_rope_pairs(
        qf,
        carrier.fast_pair_indices,  # type: ignore[attr-defined]
        carrier.rotary_dim,  # type: ignore[attr-defined]
        is_neox_style=carrier.is_neox_style,  # type: ignore[attr-defined]
    )
    M = q_re.shape[-1]
    cf = carrier.c_fast.to(device=dev, dtype=torch.float32)  # type: ignore[attr-defined]
    mask = carrier.active_mask.to(device=dev).view(-1, 1, 1)  # type: ignore[attr-defined]
    cf = torch.where(mask, cf, torch.zeros_like(cf))
    Hk = cf.shape[0]
    Hq = qf.shape[-2]
    cf_q = cf.repeat_interleave(max(1, Hq // Hk), dim=0)
    lead_ones = (1,) * (qf.ndim - 2)
    c_re = cf_q[:, :, 0].view(*lead_ones, Hq, M)
    c_im = cf_q[:, :, 1].view(*lead_ones, Hq, M)
    a_q = q_re * c_re + q_im * c_im
    b_q = -q_re * c_im + q_im * c_re
    omega = carrier.omega_fast.to(device=dev)  # type: ignore[attr-defined]
    out = torch.empty((*qf.shape[:-1], n_steps), device=dev, dtype=torch.float32)
    for off in range(0, n_steps, 64):
        chunk = min(64, n_steps - off)
        u, v = dual_band_phase_reanchored(int(pos_base) + off, chunk, omega)
        out[..., off : off + chunk] = torch.matmul(a_q, u.T) + torch.matmul(b_q, v.T)
    return out


def _extract_rope_params(
    mod: torch.nn.Module, model: torch.nn.Module, head_dim: int
) -> tuple[int, float, bool]:
    cfg = getattr(model, "config", None)
    rot_emb = (
        getattr(mod, "rotary_emb", None)
        or getattr(model, "rotary_emb", None)
        or getattr(getattr(model, "model", None), "rotary_emb", None)
    )
    if rot_emb is not None:
        rot_dim = int(getattr(rot_emb, "rotary_dim", head_dim) or head_dim)
        is_neox = bool(getattr(rot_emb, "is_neox_style", True))
        base = getattr(rot_emb, "base", getattr(rot_emb, "rope_theta", None))
    else:
        p_rot = getattr(cfg, "partial_rotary_factor", None) if cfg is not None else None
        rot_dim_attr = getattr(mod, "rotary_dim", None)
        if isinstance(rot_dim_attr, int) and rot_dim_attr > 0:
            rot_dim = rot_dim_attr
        elif isinstance(p_rot, (int, float)) and 0.0 < float(p_rot) < 1.0:
            rot_dim = int(round(head_dim * float(p_rot)))
        else:
            rot_dim = head_dim
        is_neox = bool(getattr(mod, "is_neox_style", True))
        base = None
    if base is None and cfg is not None:
        base = getattr(cfg, "rope_theta", None)
        if base is None and isinstance(getattr(cfg, "rope_parameters", None), dict):
            base = cfg.rope_parameters.get("rope_theta")
    return int(rot_dim), (float(base) if base is not None else 10000.0), bool(is_neox)


def attach_manifold_dual_band_carriers(
    model: torch.nn.Module,
    *,
    block_size: int = 64,
    max_fast_pairs: int = 16,
) -> int:
    """Attach Case-A Dual-Band DC `c_fast` carriers from `k_proj.bias`/`qkv_proj.bias`
    and RoPE metadata to every attention layer."""
    cfg = getattr(model, "config", None)
    attached = 0
    for mod in model.modules():
        attn = getattr(mod, "attn", None)
        has_proj = (
            getattr(mod, "k_proj", None) is not None
            or getattr(mod, "qkv_proj", None) is not None
        )
        if attn is None and not has_proj:
            continue
        target = attn if attn is not None else mod
        D = (
            getattr(target, "qk_head_dim", None)
            or getattr(target, "head_dim", None)
            or getattr(target, "head_size", None)
            or getattr(mod, "head_dim", None)
        )
        if D is None and cfg is not None:
            D = getattr(cfg, "head_dim", None)
            if D is None:
                hs = getattr(cfg, "hidden_size", None)
                nh = getattr(cfg, "num_attention_heads", None)
                if hs and nh:
                    D = int(hs) // int(nh)
        if not isinstance(D, int) or D <= 0:
            continue
        Hk = (
            getattr(target, "tp_k_head_num", None)
            or getattr(target, "num_kv_heads", None)
            or getattr(mod, "num_key_value_heads", None)
            or (getattr(cfg, "num_key_value_heads", None) if cfg is not None else None)
            or (getattr(cfg, "num_attention_heads", None) if cfg is not None else None)
        )
        Hq = (
            getattr(target, "tp_q_head_num", None)
            or getattr(target, "num_heads", None)
            or (getattr(cfg, "num_attention_heads", None) if cfg is not None else None)
            or Hk
        )
        rot_dim, rope_base, is_neox = _extract_rope_params(mod, model, D)
        target._mkv_rope_params = (rot_dim, rope_base, is_neox)
        if getattr(model, "absorbed_manifold_rv", False) or getattr(
            mod, "_mkv_absorbed_rv", False
        ):
            target._mkv_absorbed_rv = True

        k_bias: torch.Tensor | None = None
        k_proj = getattr(mod, "k_proj", None)
        if k_proj is not None and getattr(k_proj, "bias", None) is not None:
            k_bias = k_proj.bias
        elif getattr(mod, "qkv_proj", None) is not None:
            qkv = mod.qkv_proj
            b = getattr(qkv, "bias", None)
            if b is not None:
                out_sizes = getattr(qkv, "output_sizes", None)
                if out_sizes is not None and len(out_sizes) >= 3:
                    q_sz, k_sz = int(out_sizes[0]), int(out_sizes[1])
                    if b.numel() >= q_sz + k_sz:
                        k_bias = b[q_sz : q_sz + k_sz]
                elif Hq is not None and Hk is not None:
                    q_sz, k_sz = int(Hq) * D, int(Hk) * D
                    if b.numel() >= q_sz + k_sz:
                        k_bias = b[q_sz : q_sz + k_sz]
        if k_bias is not None and k_bias.numel() % D == 0 and rope_base != 0.0:
            n_kh = k_bias.numel() // D
            target._mkv_dual_band_carrier = estimate_fast_carrier_from_bias(
                k_bias.detach().reshape(n_kh, D),
                rotary_dim=rot_dim,
                block_size=block_size,
                base=rope_base,
                max_fast_pairs=max_fast_pairs,
                is_neox_style=is_neox,
            )
            target._mkv_dual_band_source = "bias"
            attached += 1
    return attached


# ---------------------------------------------------------------------------
# ManifoldKV v4/v5: Physical 2-Plane Manifold-Nested Auto-Demotion
# ---------------------------------------------------------------------------


@dataclass
class NestedPlane0Block:
    k_codes0: torch.Tensor  # (P, Hk, D//4) uint8
    v_codes0: torch.Tensor  # (P, Hk, D//4) uint8
    k_sc0: torch.Tensor  # (P, Hk) uint16
    v_sc0: torch.Tensor  # (P, Hk) uint16
    k_mu: torch.Tensor  # (Hk, D) float16
    v_mu: torch.Tensor  # (Hk, D) float16
    length: int


@dataclass
class NestedPlane1Side:
    codes1: torch.Tensor  # (P, Hk, D//4) uint8
    sc1: torch.Tensor  # (P, Hk) float16
    length: int


@dataclass
class NestedBlockEncoding:
    """Physical 2-plane `Manifold-Nested` block (`S4D-2b + S4D-2b`)."""

    plane0: NestedPlane0Block
    plane1_k: NestedPlane1Side | None
    plane1_v: NestedPlane1Side | None

    @property
    def tier(self) -> int:
        if self.plane1_k is not None and self.plane1_v is not None:
            return TIER_K4V4
        if self.plane1_k is not None:
            return TIER_K4V2
        return TIER_K2V2

    def physical_bytes(self) -> int:
        total = 0
        for t in (
            self.plane0.k_codes0,
            self.plane0.v_codes0,
            self.plane0.k_sc0,
            self.plane0.v_sc0,
            self.plane0.k_mu,
            self.plane0.v_mu,
        ):
            total += int(t.numel()) * int(t.element_size())
        for side in (self.plane1_k, self.plane1_v):
            if side is not None:
                total += int(side.codes1.numel()) * int(side.codes1.element_size())
                total += int(side.sc1.numel()) * int(side.sc1.element_size())
        return total


def _nested_encode_rotated_tensors(
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    *,
    sink_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    k_rf = torch.nan_to_num(k_rot.float(), nan=0.0, posinf=65504.0, neginf=-65504.0)
    v_rf = torch.nan_to_num(v_rot.float(), nan=0.0, posinf=65504.0, neginf=-65504.0)
    if sink_mask is not None:
        m = (
            (~sink_mask.to(device=k_rf.device, dtype=torch.bool))
            .unsqueeze(-1)
            .unsqueeze(-1)
        )
    else:
        kn = k_rf.square().sum(dim=-1).sqrt()
        m = (
            kn <= 3.0 * kn.median(dim=0, keepdim=True).values.clamp_min(1e-6)
        ).unsqueeze(-1)
    cnt = m.float().sum(dim=0).clamp_min(1.0)
    k_mu = (
        torch.nan_to_num(
            torch.where(m, k_rf, 0.0).sum(dim=0) / cnt,
            nan=0.0,
            posinf=65504.0,
            neginf=-65504.0,
        )
        .clamp(-65504.0, 65504.0)
        .to(torch.float16)
        .contiguous()
    )
    v_mu = (
        torch.nan_to_num(
            torch.where(m, v_rf, 0.0).sum(dim=0) / cnt,
            nan=0.0,
            posinf=65504.0,
            neginf=-65504.0,
        )
        .clamp(-65504.0, 65504.0)
        .to(torch.float16)
        .contiguous()
    )
    kd, vd = k_rf - k_mu.float().unsqueeze(0), v_rf - v_mu.float().unsqueeze(0)
    gk = (kd.square().sum(dim=-1) < k_rf.square().sum(dim=-1)).to(torch.uint8)
    gv = (vd.square().sum(dim=-1) < v_rf.square().sum(dim=-1)).to(torch.uint8)
    yk = torch.where(gk.unsqueeze(-1).bool(), kd, k_rf)
    yv = torch.where(gv.unsqueeze(-1).bool(), vd, v_rf)

    def _enc_plane(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y_c = torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        rms = (y_c.square().mean(dim=-1, keepdim=True) + 1e-12).sqrt()
        codes = s4d_encode_4d(y_c / rms)
        q_z = s4d_decode_4d(codes)
        sc_ols = (y_c * q_z).sum(dim=-1, keepdim=True) / q_z.square().sum(
            dim=-1, keepdim=True
        ).add(1e-12)
        return codes, sc_ols.squeeze(-1), sc_ols * q_z

    kc0, ksc0_ols, yk0 = _enc_plane(yk)
    vc0, vsc0_ols, yv0 = _enc_plane(yv)
    ek, ev = yk - yk0, yv - yv0
    kc1, ksc1_ols, ek1 = _enc_plane(ek)
    vc1, vsc1_ols, _ = _enc_plane(ev)

    yk_comb = yk0 + ek1
    comb_dot = (yk * yk_comb).sum(dim=-1)
    yk_sq = yk.square().sum(dim=-1)
    ek_dot = (yk * ek1).sum(dim=-1).clamp_min(1e-12)
    extra = (yk_sq - comb_dot).clamp(min=-0.25 * ek_dot, max=0.5 * ek_dot)
    ksc1_adj = torch.where(
        (yk_sq > 1e-12) & (ek_dot > 1e-9),
        ksc1_ols * (1.0 + extra / ek_dot),
        ksc1_ols,
    ).clamp_min(0.0)

    k_sc0_u16 = pack_scale_gate_u16(ksc0_ols, gk).contiguous()
    v_sc0_u16 = pack_scale_gate_u16(vsc0_ols, gv).contiguous()
    ksc1_f16 = (
        torch.nan_to_num(ksc1_adj.abs(), nan=0.0, posinf=65504.0, neginf=0.0)
        .clamp(0.0, 65504.0)
        .to(torch.float16)
        .contiguous()
    )
    vsc1_f16 = (
        torch.nan_to_num(vsc1_ols.abs(), nan=0.0, posinf=65504.0, neginf=0.0)
        .clamp(0.0, 65504.0)
        .to(torch.float16)
        .contiguous()
    )
    return (
        kc0.contiguous(),
        vc0.contiguous(),
        k_sc0_u16,
        v_sc0_u16,
        k_mu,
        v_mu,
        kc1.contiguous(),
        ksc1_f16,
        vc1.contiguous(),
        vsc1_f16,
    )


def manifold_nested_encode_rotated_block(
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    *,
    sink_mask: torch.Tensor | None = None,
) -> NestedBlockEncoding:
    P = int(k_rot.shape[0])
    kc0, vc0, k_sc0, v_sc0, k_mu, v_mu, kc1, ksc1, vc1, vsc1 = (
        _nested_encode_rotated_tensors(k_rot, v_rot, sink_mask=sink_mask)
    )
    return NestedBlockEncoding(
        plane0=NestedPlane0Block(kc0, vc0, k_sc0, v_sc0, k_mu, v_mu, P),
        plane1_k=NestedPlane1Side(kc1, ksc1, P),
        plane1_v=NestedPlane1Side(vc1, vsc1, P),
    )


def manifold_nested_encode_page(
    k_page: torch.Tensor,
    v_page: torch.Tensor,
    R_mat: torch.Tensor,
    *,
    R_k_mat: torch.Tensor | None = None,
    sink_mask: torch.Tensor | None = None,
    dual_band_carrier: DualBandCarrier | None = None,
    start_pos: int = 0,
    positions: torch.Tensor | None = None,
    absorbed_rv: bool = False,
) -> NestedBlockEncoding:
    """Encode `[P, Hk, D]` page into physical 2-plane `Manifold-Nested` block."""
    P = int(k_page.shape[0])
    k_eff = k_page
    if is_dual_band_active(dual_band_carrier) and dual_band_carrier is not None:
        pos = (
            positions.to(device=k_page.device, dtype=torch.int64)
            if positions is not None
            else torch.arange(
                int(start_pos),
                int(start_pos) + P,
                device=k_page.device,
                dtype=torch.int64,
            )
        )
        k_eff = subtract_fast_carrier_post_rope(k_page, pos, dual_band_carrier).to(
            k_page.dtype
        )
    R_k_eff = R_k_mat if R_k_mat is not None else R_mat
    k_rot, v_rot = rotate_kv_pair(
        k_eff, v_page, R_k_eff, R_mat, torch.float32, absorbed_rv=absorbed_rv
    )
    return manifold_nested_encode_rotated_block(k_rot, v_rot, sink_mask=sink_mask)


def manifold_nested_dequant_page(
    page: NestedBlockEncoding,
    tier: int,
    R_mat: torch.Tensor,
    *,
    R_k_inv_mat: torch.Tensor | None = None,
    rotated_space: bool = False,
    out_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct one `Manifold-Nested` page at `tier in {TIER_K4V4, TIER_K4V2, TIER_K2V2}`."""
    p0 = page.plane0
    k_sc0, g_k = unpack_scale_gate_u16(p0.k_sc0)
    v_sc0, g_v = unpack_scale_gate_u16(p0.v_sc0)
    k_q0 = s4d_decode_4d(p0.k_codes0)
    v_q0 = s4d_decode_4d(p0.v_codes0)
    has_k1 = (tier in (TIER_K4V4, TIER_K4V2)) and (page.plane1_k is not None)
    has_v1 = (tier == TIER_K4V4) and (page.plane1_v is not None)
    if has_k1 and page.plane1_k is not None:
        k_res = (
            k_q0 * k_sc0.unsqueeze(-1)
            + s4d_decode_4d(page.plane1_k.codes1) * page.plane1_k.sc1.float().unsqueeze(-1)
        )
    else:
        k_res = k_q0 * (k_sc0 * S4D_DEBIASED_GAIN).unsqueeze(-1)
    if has_v1 and page.plane1_v is not None:
        v_res = (
            v_q0 * v_sc0.unsqueeze(-1)
            + s4d_decode_4d(page.plane1_v.codes1) * page.plane1_v.sc1.float().unsqueeze(-1)
        )
    else:
        v_res = v_q0 * v_sc0.unsqueeze(-1)
    k_rot = k_res + torch.where(g_k.unsqueeze(-1) > 0.0, p0.k_mu.float().unsqueeze(0), 0.0)
    v_rot = v_res + torch.where(g_v.unsqueeze(-1) > 0.0, p0.v_mu.float().unsqueeze(0), 0.0)
    if rotated_space:
        return k_rot.to(out_dtype), v_rot.to(out_dtype)
    R_T = cast_r_t(R_mat, k_rot.device, torch.float32)
    R_k_inv = (
        R_k_inv_mat.to(device=k_rot.device, dtype=torch.float32)
        if R_k_inv_mat is not None
        else R_T
    )
    return torch.matmul(k_rot, R_k_inv).to(out_dtype), torch.matmul(v_rot, R_T).to(
        out_dtype
    )


def manifold_nested_decode_attention(
    query: torch.Tensor,
    pages: list[NestedBlockEncoding],
    page_tiers: list[int],
    R_mat: torch.Tensor,
    scale: float,
    *,
    R_q_mat: torch.Tensor | None = None,
    dual_band_carrier: DualBandCarrier | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
    kv_len: int | None = None,
    tail_k_rot: torch.Tensor | None = None,
    tail_v_rot: torch.Tensor | None = None,
    exact_sink_k: torch.Tensor | None = None,
    exact_sink_v: torch.Tensor | None = None,
    sliding_window: int | None = None,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode attention over mixed-tier `Manifold-Nested` pages (`K4V4`/`K4V2`/`K2V2`)."""
    Hq, _ = query.shape
    has_tail = (
        tail_k_rot is not None
        and tail_v_rot is not None
        and tail_k_rot.shape[0] > 0
    )
    if not pages and not has_tail:
        return torch.zeros_like(query)
    R_q = cast_r(R_q_mat if R_q_mat is not None else R_mat, query.device, torch.float32)
    ks: list[torch.Tensor] = []
    vs: list[torch.Tensor] = []
    for page, tier in zip(pages, page_tiers):
        kp, vp = manifold_nested_dequant_page(
            page, tier, R_mat, rotated_space=True, out_dtype=torch.float32
        )
        ks.append(kp)
        vs.append(vp)
    if has_tail:
        assert tail_k_rot is not None and tail_v_rot is not None
        ks.append(tail_k_rot.to(device=query.device, dtype=torch.float32))
        vs.append(tail_v_rot.to(device=query.device, dtype=torch.float32))
    k_all = torch.cat(ks, dim=0)
    v_all = torch.cat(vs, dim=0)
    if kv_len is not None and 0 < kv_len < k_all.shape[0]:
        k_all = k_all[:kv_len]
        v_all = v_all[:kv_len]
    if exact_sink_k is not None and exact_sink_v is not None and k_all.shape[0] > 0:
        ns = min(int(exact_sink_k.shape[0]), int(k_all.shape[0]))
        if ns > 0:
            k_all = k_all.clone()
            v_all = v_all.clone()
            k_all[:ns] = torch.nan_to_num(
                exact_sink_k[:ns].to(device=k_all.device, dtype=torch.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            v_all[:ns] = torch.nan_to_num(
                exact_sink_v[:ns].to(device=v_all.device, dtype=torch.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
    Hk = k_all.shape[1]
    kh = k_all.transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    vh = v_all.transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
    q_rot = torch.matmul(query.float().unsqueeze(0), R_q).squeeze(0).unsqueeze(1)
    logits = torch.bmm(q_rot, kh.transpose(1, 2)).squeeze(1) * scale
    if is_dual_band_active(dual_band_carrier) and dual_band_carrier is not None:
        logits = (
            logits
            + dual_band_carrier_logit_addback_heads(
                query, dual_band_carrier, int(pos_offset), k_all.shape[0]
            )
            * scale
        )
    if (
        sliding_window is not None
        and sliding_window > 0
        and k_all.shape[0] > sliding_window
    ):
        logits[:, : k_all.shape[0] - sliding_window] = float("-inf")
    if sinks is not None:
        sc = sinks.to(device=query.device, dtype=torch.float32).view(Hq, 1)
        probs = F.softmax(torch.cat([logits, sc], dim=-1), dim=-1)[..., :-1]
    else:
        probs = F.softmax(logits, dim=-1)
    ob_rot = torch.bmm(probs.unsqueeze(1), vh).squeeze(1)
    if absorbed_rv:
        return ob_rot.to(query.dtype)
    R_vT = cast_r_t(R_mat, query.device, torch.float32)
    return torch.matmul(ob_rot, R_vT).to(query.dtype)


class ManifoldNestedDemotionController:
    """In-place O(1) runtime demotion controller for 2-plane `Manifold-Nested`
    (`K4V4 -> K4V2` default cap; `K2V2` opt-in / emergency OOM)."""

    def __init__(
        self,
        max_pages: int,
        device: torch.device | str = "cpu",
        *,
        high_water_mark: float = 0.85,
        critical_water_mark: float = 0.95,
        protected_recent_turns: int = 8,
        protected_recent_pages: int = 32,
        max_demote_tier: int = TIER_K4V2,
    ) -> None:
        if max_demote_tier not in (TIER_K4V4, TIER_K4V2, TIER_K2V2):
            raise ValueError(f"invalid max_demote_tier {max_demote_tier!r}")
        self.max_pages = max(1, int(max_pages))
        self.device = torch.device(device)
        self.high_water_mark = float(high_water_mark)
        self.critical_water_mark = float(critical_water_mark)
        self.protected_recent_turns = max(0, int(protected_recent_turns))
        self.protected_recent_pages = max(0, int(protected_recent_pages))
        self.max_demote_tier = int(max_demote_tier)
        self.tiers = torch.full(
            (self.max_pages,), TIER_K4V4, device=self.device, dtype=torch.int32
        )
        self._tiers_py: list[int] = [TIER_K4V4] * self.max_pages
        self.k1_blocks = torch.full(
            (self.max_pages,), -1, device=self.device, dtype=torch.int32
        )
        self.v1_blocks = torch.full(
            (self.max_pages,), -1, device=self.device, dtype=torch.int32
        )
        self._k1_py: list[int] = [-1] * self.max_pages
        self._v1_py: list[int] = [-1] * self.max_pages
        self._pages: dict[int, NestedBlockEncoding] = {}
        self.freed_block_ids: list[int] = []
        self.num_demoted_pages: int = 0
        self.total_demotions_k4v2: int = 0
        self.total_demotions_k2v2: int = 0

    def ensure_capacity(self, num_pages: int) -> None:
        if num_pages <= self.max_pages:
            return
        new_cap = max(int(num_pages), self.max_pages * 2)
        new_tiers = torch.full(
            (new_cap,), TIER_K4V4, device=self.device, dtype=torch.int32
        )
        new_k1 = torch.full((new_cap,), -1, device=self.device, dtype=torch.int32)
        new_v1 = torch.full((new_cap,), -1, device=self.device, dtype=torch.int32)
        new_tiers[: self.max_pages].copy_(self.tiers)
        new_k1[: self.max_pages].copy_(self.k1_blocks)
        new_v1[: self.max_pages].copy_(self.v1_blocks)
        self.tiers, self.k1_blocks, self.v1_blocks = new_tiers, new_k1, new_v1
        grow = new_cap - self.max_pages
        self._tiers_py.extend([TIER_K4V4] * grow)
        self._k1_py.extend([-1] * grow)
        self._v1_py.extend([-1] * grow)
        self.max_pages = new_cap

    def register_page(
        self,
        page_idx: int,
        page_obj: NestedBlockEncoding | None = None,
        *,
        k1_blk_id: int = -1,
        v1_blk_id: int = -1,
        tier: int = TIER_K4V4,
    ) -> None:
        if page_idx >= self.max_pages:
            self.ensure_capacity(page_idx + 1)
        prev = self._tiers_py[page_idx]
        new_t = int(tier)
        if prev != TIER_K4V4 and new_t == TIER_K4V4:
            self.num_demoted_pages = max(0, self.num_demoted_pages - 1)
        elif prev == TIER_K4V4 and new_t != TIER_K4V4:
            self.num_demoted_pages += 1
        self.tiers[page_idx] = new_t
        self._tiers_py[page_idx] = new_t
        self.k1_blocks[page_idx] = int(k1_blk_id)
        self._k1_py[page_idx] = int(k1_blk_id)
        self.v1_blocks[page_idx] = int(v1_blk_id)
        self._v1_py[page_idx] = int(v1_blk_id)
        if page_obj is not None:
            self._pages[page_idx] = page_obj

    def get_tier(self, page_idx: int) -> int:
        return self._tiers_py[int(page_idx)]

    def get_page(self, page_idx: int) -> NestedBlockEncoding | None:
        return self._pages.get(int(page_idx))

    def physical_bytes(self, page_indices: list[int] | None = None) -> int:
        if page_indices is not None:
            seen: set[int] = set()
            total = 0
            for pid in page_indices:
                ipid = int(pid)
                if ipid in seen:
                    continue
                seen.add(ipid)
                p = self._pages.get(ipid)
                if p is not None:
                    total += p.physical_bytes()
            return total
        return sum(p.physical_bytes() for p in self._pages.values())

    def demote_pages(
        self,
        page_indices: list[int],
        target_tier: int,
        *,
        emergency_oom: bool = False,
    ) -> list[int]:
        if target_tier not in (TIER_K4V4, TIER_K4V2, TIER_K2V2):
            raise ValueError(f"invalid target_tier {target_tier!r}")
        eff_target = target_tier if emergency_oom else min(target_tier, self.max_demote_tier)
        freed: list[int] = []
        for pid in page_indices:
            if not (0 <= pid < self.max_pages):
                continue
            cur = self._tiers_py[pid]
            if eff_target <= cur:
                continue
            if cur == TIER_K4V4 and eff_target > TIER_K4V4:
                self.num_demoted_pages += 1
            if eff_target >= TIER_K4V2 and cur < TIER_K4V2:
                v1 = self._v1_py[pid]
                if v1 >= 0:
                    freed.append(v1)
                    self.v1_blocks[pid] = -1
                    self._v1_py[pid] = -1
                self.total_demotions_k4v2 += 1
            if eff_target >= TIER_K2V2 and cur < TIER_K2V2:
                k1 = self._k1_py[pid]
                if k1 >= 0:
                    freed.append(k1)
                    self.k1_blocks[pid] = -1
                    self._k1_py[pid] = -1
                self.total_demotions_k2v2 += 1
            self.tiers[pid] = int(eff_target)
            self._tiers_py[pid] = int(eff_target)
            page = self._pages.get(pid)
            if page is not None:
                if eff_target >= TIER_K4V2:
                    page.plane1_v = None
                if eff_target >= TIER_K2V2:
                    page.plane1_k = None
        if freed:
            self.freed_block_ids.extend(freed)
        return freed

    def demote_under_pressure(
        self,
        seq_page_indices: list[int],
        free_ratio: float,
        *,
        protect_recent_pages: int = 2,
        low_watermark: float = 0.15,
        critical_watermark: float = 0.05,
        emergency_oom: bool = False,
    ) -> list[int]:
        if free_ratio >= low_watermark:
            return []
        target = TIER_K2V2 if free_ratio < critical_watermark else TIER_K4V2
        cutoff = max(0, len(seq_page_indices) - max(0, int(protect_recent_pages)))
        return self.demote_pages(
            seq_page_indices[:cutoff], target, emergency_oom=emergency_oom
        )


def pack_bits(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack integer codes `[..., D]` (`D % 8 == 0`) into `[..., D * bits // 8]`
    uint8."""
    c = codes.to(torch.uint8)
    *lead, D = c.shape
    if bits == 2:
        g = c.reshape(*lead, D // 4, 4)
        return (
            g[..., 0] | (g[..., 1] << 2) | (g[..., 2] << 4) | (g[..., 3] << 6)
        ).contiguous()
    if bits == 4:
        g = c.reshape(*lead, D // 2, 2)
        return (g[..., 0] | (g[..., 1] << 4)).contiguous()
    if bits == 5:
        is_neg = c < 16
        mag = torch.where(is_neg, (15 - c), (c - 16)).to(torch.uint8)
        mg = mag.reshape(*lead, D // 2, 2)
        mag4 = (mg[..., 0] | (mg[..., 1] << 4)).contiguous()
        sg = is_neg.to(torch.uint8).reshape(*lead, D // 8, 8)
        sgn1 = (
            sg[..., 0]
            | (sg[..., 1] << 1)
            | (sg[..., 2] << 2)
            | (sg[..., 3] << 3)
            | (sg[..., 4] << 4)
            | (sg[..., 5] << 5)
            | (sg[..., 6] << 6)
            | (sg[..., 7] << 7)
        ).contiguous()
        return torch.cat([mag4, sgn1], dim=-1).contiguous()
    raise ValueError(f"Unsupported bit-width {bits}; expected 2, 4, or 5")


def unpack_bits(packed: torch.Tensor, bits: int, D: int) -> torch.Tensor:
    """Unpack `[..., D * bits // 8]` uint8 back to `[..., D]` long codes."""
    p = packed.to(torch.uint8)
    *lead, _ = p.shape
    if bits == 2:
        c0 = p & 0x03
        c1 = (p >> 2) & 0x03
        c2 = (p >> 4) & 0x03
        c3 = (p >> 6) & 0x03
        return torch.stack([c0, c1, c2, c3], dim=-1).reshape(*lead, D).to(torch.long)
    if bits == 4:
        c0 = p & 0x0F
        c1 = (p >> 4) & 0x0F
        return torch.stack([c0, c1], dim=-1).reshape(*lead, D).to(torch.long)
    if bits == 5:
        half_d = D // 2
        mag4 = p[..., :half_d]
        sgn1 = p[..., half_d : half_d + (D // 8)]
        m0 = mag4 & 0x0F
        m1 = (mag4 >> 4) & 0x0F
        mag = torch.stack([m0, m1], dim=-1).reshape(*lead, D).to(torch.long)
        sbits = [((sgn1 >> i) & 1) for i in range(8)]
        is_neg = torch.stack(sbits, dim=-1).reshape(*lead, D).to(torch.bool)
        return torch.where(is_neg, 15 - mag, 16 + mag)
    raise ValueError(f"Unsupported bit-width {bits}; expected 2, 4, or 5")
