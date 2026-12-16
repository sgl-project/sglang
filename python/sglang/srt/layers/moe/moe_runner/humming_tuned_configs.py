"""Measured humming MoE tile tables for the DeepSeek-V4.1 SM90 path (dsv41_sm90 "moe").

A table file maps a layer key (expert count, padded w13/w2 GEMM shapes, dtypes, gemm type) to
the w13 and w2 tuning lists humming takes: ``[[lo_rows, hi_rows, config], ...]`` applying to
``lo_rows < rows <= hi_rows`` with rows = tokens * top_k. The tables were measured per GPU with
a humming header overlay (humming_overlay.py) and live in
``humming_configs/device_name=<GPU>,humming_overlay=<overlay>[,<variant>].json``; a variant file
re-picks rows for one role (or the DSpark draft MoE) and holds only the keys it re-picks.
Each file's ``meta`` records where and how it was measured.
"""

from __future__ import annotations

import functools
import json
import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)

TUNED_CONFIG_DIR = os.path.join(os.path.dirname(__file__), "humming_configs")
# humming's own tables end at 1 << 30 (humming.tune.base.DeviceHeuristics.get_configs).
MAX_ROWS = 1 << 30

# Variant tables a role reads before the overlay's main table, first match wins: draft holds
# only the DSpark draft MoE keys; prefill/decode hold the 96GB H20 role-tuned target tables.
ROLE_VARIANTS = {
    "mix": ("draft",),
    "prefill": ("prefill", "draft"),
    "decode": ("decode", "draft"),
    "encoder": (),
}

# A device whose missing files are read from another device's: the 78-SM H20 and
# H20-3e share the same die/tile winners. Each device prefers its own file first
# and falls back to the sibling when an explicit variant file is absent.
DEVICE_ALIASES = {
    "NVIDIA H20": "NVIDIA H20-3e",
    "NVIDIA H20-3e": "NVIDIA H20",
}

TuningTable = list[list[Any]]


def tuned_layer_key(*, w13_meta, w2_meta, gemm_type: str) -> str:
    # Shapes are the padded kernel shapes; the scale layout changes smem use and legal tiles.
    return (
        f"E={w13_meta.num_experts},"
        f"w13={w13_meta.shape_n}x{w13_meta.shape_k},"
        f"w2={w2_meta.shape_n}x{w2_meta.shape_k},"
        f"a={w13_meta.a_dtype}/g{w13_meta.input_scale_group_size},"
        f"b={w13_meta.b_dtype}/{w13_meta.bs_dtype}/g{w13_meta.weight_scale_group_size},"
        f"gemm={gemm_type}"
    )


def tuned_config_path(
    device_name: str, overlay: str, variant: Optional[str] = None
) -> str:
    device_name = device_name.replace(" ", "_").replace("/", "_")
    suffix = f",humming_overlay={overlay}" + (f",{variant}" if variant else "")
    return os.path.join(TUNED_CONFIG_DIR, f"device_name={device_name}{suffix}.json")


def validate_tables(w13: TuningTable, w2: TuningTable) -> Optional[str]:
    """Why the pair is unusable, or None: each table must tile (0, MAX_ROWS] without gaps
    (the humming launcher asserts on an uncovered row count)."""
    for name, table in (("w13", w13), ("w2", w2)):
        prev_hi = 0
        for lo, hi, _ in table:
            if lo != prev_hi or hi <= lo:
                return f"{name} ranges are not contiguous at ({lo}, {hi}]"
            prev_hi = hi
        if prev_hi != MAX_ROWS:
            return f"{name} ends at {prev_hi}, not {MAX_ROWS}"
    return None


@functools.cache
def _load_tables(path: str) -> dict[str, dict[str, TuningTable]]:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)["tables"]


def _lookup_file(path: str, key: str) -> Optional[tuple[TuningTable, TuningTable]]:
    entry = _load_tables(path).get(key)
    if entry is None:
        return None
    error = validate_tables(entry["w13"], entry["w2"])
    if error is not None:
        logger.warning(f"Ignoring tuned humming MoE tables for {key}: {error}")
        return None
    logger.info(f"Using tuned humming MoE tables for {key} from {path}")
    return entry["w13"], entry["w2"]


_TARGET_TP8_FP4_KEY = (
    "E=384,w13=576x5120,w2=5120x320,"
    "a=float8e4m3/g0,b=float4e2m1/float8e8m0/g32,gemm=indexed"
)
_DRAFT_TP8_FP4_KEY = (
    "E=128,w13=576x5120,w2=5120x320,"
    "a=float8e4m3/g0,b=float4e2m1/float8e8m0/g32,gemm=indexed"
)


def _apply_h20_surgeon_v25_deltas(
    key: str, tables: tuple[TuningTable, TuningTable]
) -> tuple[TuningTable, TuningTable]:
    """Apply verified H20/H20-3e SM90 SASS-surgeon TuningConfig deltas for v0_1_18_h20_v25.

    Target MoE (E=384, top_k=6):
    - w13 (942, 4800] splits at 3840 (M=640): <=3840 uses num_ctas_per_sm=4 (s6c4),
      >3840 uses num_stages=5, num_ctas_per_sm=6 (s5c6, REG=56, 6 CTAs/SM);
      evict_weights_first stays strictly False on all w13 rows (CUDA 13.0 ptxas safety).
    - w13 (4800, 15048]: BM=32 num_ctas_per_sm=6 num_stages=3 num_sms=2048 split=False
      (-0.30..-0.74 ms/40L sustained TDP, 0 bitdiff; keeps exact 4800 BM=16->BM=32 split).
    - w2 (546, 4800]: wgmma_split_issue_wait=False, evict_weights_first=True (L2::evict_first
      on weights + L2::evict_last on indexed epilogue stores).
    - w2 (4800, 15048]: num_sms=2048, wgmma_split_issue_wait=False, evict_weights_first=False
      (CUDA 13.0 ptxas forbids evict_weights_first=True on [32, 128, 64]).

    Draft MoE (E=128, top_k=3):
    - w13 (1329, 3762]: [32, 64, 128] c4 s6 sms=234 split=False;
      (3762, 4224]: [32, 64, 128] c6 s3 sms=1024 split=False; >4224 keeps BM=64.
    - w2 (1329, 3762]: [32, 128, 64] c6 s5 sms=468 split=False (evict=False);
      (3762, 4224]: [32, 128, 64] c6 s5 sms=1024 split=False (evict=False); >4224 keeps BM=64.
    """
    if key == _DRAFT_TP8_FP4_KEY:
        w13_in, w2_in = tables
        draft_w13_mid = {
            "block_shape": [32, 64, 128],
            "mma_type": "wgmma",
            "num_ctas_per_sm": 4,
            "num_sms": 234,
            "num_stages": 6,
            "use_f16_accum": False,
            "use_stream_k": False,
            "warp_shape": [32, 16, 128],
            "wgmma_split_issue_wait": False,
        }
        draft_w13_hi = {
            "block_shape": [32, 64, 128],
            "mma_type": "wgmma",
            "num_ctas_per_sm": 6,
            "num_sms": 1024,
            "num_stages": 3,
            "use_f16_accum": False,
            "use_stream_k": False,
            "warp_shape": [32, 16, 128],
            "wgmma_split_issue_wait": False,
        }
        draft_w2_mid = {
            "block_shape": [32, 128, 64],
            "mma_type": "wgmma",
            "num_ctas_per_sm": 6,
            "num_sms": 468,
            "num_stages": 5,
            "use_f16_accum": False,
            "use_stream_k": False,
            "warp_shape": [32, 32, 64],
            "wgmma_split_issue_wait": False,
        }
        draft_w2_hi = {
            "block_shape": [32, 128, 64],
            "mma_type": "wgmma",
            "num_ctas_per_sm": 6,
            "num_sms": 1024,
            "num_stages": 5,
            "use_f16_accum": False,
            "use_stream_k": False,
            "warp_shape": [32, 32, 64],
            "wgmma_split_issue_wait": False,
        }
        w13_out: TuningTable = []
        for lo, hi, cfg in w13_in:
            if lo >= 1329 and hi <= 3762 and cfg.get("block_shape") == [32, 64, 128]:
                w13_out.append([lo, hi, dict(draft_w13_mid)])
            elif lo == 3762 and hi == 5322 and cfg.get("block_shape") == [64, 64, 128]:
                w13_out.append([3762, 4224, dict(draft_w13_hi)])
                c_keep = dict(cfg)
                c_keep.pop("evict_weights_first", None)
                w13_out.append([4224, 5322, c_keep])
            else:
                c_copy = dict(cfg)
                c_copy.pop("evict_weights_first", None)
                w13_out.append([lo, hi, c_copy])
        w2_out: TuningTable = []
        for lo, hi, cfg in w2_in:
            if lo >= 1329 and hi <= 3762 and cfg.get("block_shape") == [32, 128, 64]:
                w2_out.append([lo, hi, dict(draft_w2_mid)])
            elif lo == 3762 and hi == 5322 and cfg.get("block_shape") == [64, 128, 64]:
                w2_out.append([3762, 4224, dict(draft_w2_hi)])
                c_keep = dict(cfg)
                c_keep.pop("evict_weights_first", None)
                w2_out.append([4224, 5322, c_keep])
            else:
                c_copy = dict(cfg)
                c_copy.pop("evict_weights_first", None)
                w2_out.append([lo, hi, c_copy])
        assert validate_tables(w13_out, w2_out) is None
        return w13_out, w2_out

    if key != _TARGET_TP8_FP4_KEY:
        return tables
    w13_in, w2_in = tables
    w13_out = []
    for lo, hi, cfg in w13_in:
        if lo == 942 and hi == 4800 and cfg.get("block_shape") == [16, 64, 128]:
            c_low = dict(cfg)
            c_low["num_ctas_per_sm"] = 4
            c_low["num_stages"] = 6
            c_low.pop("evict_weights_first", None)
            c_high = dict(cfg)
            c_high["num_ctas_per_sm"] = 6
            c_high["num_stages"] = 5
            c_high.pop("evict_weights_first", None)
            w13_out.append([942, 3840, c_low])
            w13_out.append([3840, 4800, c_high])
        elif lo == 4800 and hi == 15048 and cfg.get("block_shape") == [32, 64, 128]:
            c_hi = dict(cfg)
            c_hi["num_ctas_per_sm"] = 6
            c_hi["num_stages"] = 3
            c_hi["num_sms"] = 2048
            c_hi["wgmma_split_issue_wait"] = False
            c_hi.pop("producer_stage_unroll", None)
            c_hi.pop("evict_weights_first", None)
            w13_out.append([lo, hi, c_hi])
        else:
            c_copy = dict(cfg)
            c_copy.pop("evict_weights_first", None)
            w13_out.append([lo, hi, c_copy])
    w2_out = []
    for lo, hi, cfg in w2_in:
        c_copy = dict(cfg)
        if lo == 546 and hi == 4800 and cfg.get("block_shape") == [16, 256, 64]:
            c_copy["wgmma_split_issue_wait"] = False
            c_copy["evict_weights_first"] = True
        elif lo == 4800 and hi == 15048 and cfg.get("block_shape") == [32, 128, 64]:
            c_copy["num_sms"] = 2048
            c_copy["wgmma_split_issue_wait"] = False
            c_copy.pop("evict_weights_first", None)
        w2_out.append([lo, hi, c_copy])
    assert validate_tables(w13_out, w2_out) is None
    return w13_out, w2_out


_H20_MIX_TARGET_SPLIT_ROW = 15048


def _merge_h20_mix_target_tables(
    decode_tables: tuple[TuningTable, TuningTable],
    prefill_tables: tuple[TuningTable, TuningTable],
    *,
    split_row: int = _H20_MIX_TARGET_SPLIT_ROW,
) -> tuple[TuningTable, TuningTable]:
    """Combine H20 decode target tiles (rows <= split_row, M <= 2508) with
    H20 prefill target tiles (rows > split_row, M > 2508)."""
    merged: list[TuningTable] = []
    for dec_tbl, pref_tbl in zip(decode_tables, prefill_tables):
        out: TuningTable = []
        for lo, hi, cfg in dec_tbl:
            if lo >= split_row:
                break
            out.append([lo, min(hi, split_row), dict(cfg)])
        for lo, hi, cfg in pref_tbl:
            if hi <= split_row:
                continue
            out.append([max(lo, split_row), hi, dict(cfg)])
        merged.append(out)
    w13_out, w2_out = merged
    assert validate_tables(w13_out, w2_out) is None
    return w13_out, w2_out


@functools.cache
def _lookup_tuned_tables_cached(
    key: str,
    device_name: str,
    role: str,
    overlay: Optional[str],
    use_h20_role_tables: bool,
) -> Optional[tuple[TuningTable, TuningTable]]:
    if overlay is None:
        return None
    is_surgeon_v25 = overlay == "v0_1_18_h20_v25"
    config_overlay = "v0_1_18_narrow" if is_surgeon_v25 else overlay
    devices = [device_name] + (
        [DEVICE_ALIASES[device_name]] if device_name in DEVICE_ALIASES else []
    )
    if (
        role == "mix"
        and use_h20_role_tables
        and device_name in ("NVIDIA H20", "NVIDIA H20-3e")
        and key == _TARGET_TP8_FP4_KEY
    ):
        decode_tables = None
        prefill_tables = None
        for device in devices:
            if decode_tables is None:
                decode_tables = _lookup_file(
                    tuned_config_path(device, config_overlay, "decode"), key
                )
            if prefill_tables is None:
                prefill_tables = _lookup_file(
                    tuned_config_path(device, config_overlay, "prefill"), key
                )
        if decode_tables is not None and prefill_tables is not None:
            if is_surgeon_v25:
                decode_tables = _apply_h20_surgeon_v25_deltas(key, decode_tables)
            return _merge_h20_mix_target_tables(decode_tables, prefill_tables)
    for variant in (*ROLE_VARIANTS[role], None):
        if variant in ("decode", "prefill") and not use_h20_role_tables:
            continue
        for device in devices:
            tables = _lookup_file(
                tuned_config_path(device, config_overlay, variant), key
            )
            if tables is not None:
                if (
                    is_surgeon_v25
                    and role in ("decode", "mix")
                    and variant in ("decode", "draft")
                    and device_name in ("NVIDIA H20", "NVIDIA H20-3e")
                ):
                    return _apply_h20_surgeon_v25_deltas(key, tables)
                return tables
    logger.info(f"No tuned humming MoE tables for {key} on {device_name}")
    return None


def lookup_tuned_tables(
    *, key: str, device_name: str, role: str, overlay: Optional[str]
) -> Optional[tuple[TuningTable, TuningTable]]:
    """The (w13, w2) tables for a layer key, or None for humming's heuristics.

    ``overlay`` names the installed overlay. A device reads its own file before its
    DEVICE_ALIASES one."""
    use_h20_role_tables = (
        os.environ.get("SGLANG_OPT_DSV41_H20_DECODE_HUMMING_BM16", "1") != "0"
    )
    return _lookup_tuned_tables_cached(
        key,
        device_name,
        role,
        overlay,
        use_h20_role_tables,
    )


lookup_tuned_tables.cache_clear = _lookup_tuned_tables_cached.cache_clear  # type: ignore[attr-defined]
