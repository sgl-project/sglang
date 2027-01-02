"""SM103 MoE FC1 weight prefetch + warp-specialized FC1 scheduler (`clc` / `mmaj` / `clc+mmaj`).

Bit-exact by construction (`cp.async.bulk.prefetch.L2.global` is a pure L2 cache hint; `mmaj`
reorders FC1 persistent tiles in m-tile-major order matching the prefetch schedule) and preserves
lossless BF16 MoE combine and pure-BF16 speculative draft layers.

Opt-in environment variables (all default OFF):
  - SGLANG_SM103_MOE_FC1_PREFETCH        : Paced side-stream L2 FC1 weight+scale prefetch
                                           overlapped with MoE A2A dispatch.
                                           Format: `0` (off) | `1` (defaults) |
                                           `<m_tiles>[:<tbps>[:<ctas>[:<budget_us>[:<m_first>]]]]`
                                           Defaults when enabled: `3:2.0:16:11.0:0`
                                           (3 m-tiles; 2.0 TB/s cap; 16 CTAs; 11 us globaltimer
                                           budget; 16 KB `cp.async.bulk.prefetch.L2.global` chunks).
  - SGLANG_SM103_MOE_FC1_PREFETCH_CLK_GHZ: SM clock in cycles/ns for pacing (default `1.95`).
  - SGLANG_SM103_MOE_WS_FC1              : FlashInfer CuteDSL SwapAB FC1 persistent scheduler
                                           override: `0` (off/stock) | `clc` | `mmaj` | `clc+mmaj`.
  - SGLANG_SM103_MOE_FC1_PREFETCH_MAX_T  : Largest tokens-per-rank T that engages prefetch or
                                           FC1 scheduler override (default `64`).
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
from typing import Any, Iterator, Optional

try:
    import torch
except ImportError:  # pragma: no cover - allow pure-Python CPU L0 tests without torch
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_THIS_DIR = Path(__file__).resolve().parent
_CSRC = (
    _THIS_DIR / "sm103_moe_fc1_prefetch.cu"
    if (_THIS_DIR / "sm103_moe_fc1_prefetch.cu").is_file()
    else _THIS_DIR.parent / "csrc" / "sm103_moe_fc1_prefetch.cu"
)

ENV_FC1_PREFETCH = "SGLANG_SM103_MOE_FC1_PREFETCH"
ENV_FC1_PREFETCH_CLK_GHZ = "SGLANG_SM103_MOE_FC1_PREFETCH_CLK_GHZ"
ENV_WS_FC1 = "SGLANG_SM103_MOE_WS_FC1"
ENV_FC1_PREFETCH_MAX_T = "SGLANG_SM103_MOE_FC1_PREFETCH_MAX_T"

DEFAULT_MAX_T = 64
DEFAULT_CHUNK_BYTES = 16384
DEFAULT_FC1_PREFETCH_FIELDS = (3, 2.0, 16, 11.0, 0)  # m_tiles, tbps, ctas, budget_us, m_first
DEFAULT_CLK_GHZ = 1.95

_WS_FC1_SPECS: dict[str, dict[str, Any]] = {
    "clc": {"spec": "clc", "use_clc_scheduler": True, "unit_order": "route"},
    "mmaj": {"spec": "mmaj", "use_clc_scheduler": False, "unit_order": "mmaj"},
    "clc+mmaj": {"spec": "clc+mmaj", "use_clc_scheduler": True, "unit_order": "mmaj"},
}

_SIDE_STREAMS: dict[int, Any] = {}
_LOGGED_KEYS: set[Any] = set()

# ws_fc1 hook state
_WS_FC1_HOOK_INSTALLED = False
_WS_FC1_LOCK = threading.RLock()
_ORIG_LAUNCH_GATHER_GEMM: Any = None
_ORIG_LAUNCH_CLC_POS: Optional[int] = None
_ORIG_SUPPORTS_UNIT_ORDER = False
_MMAJ_KERNEL_CLS: Any = None
_MMAJ_KERNEL_CACHE: dict[tuple, Any] = {}
_WS_FC1_OVERRIDE_SPEC: list[Optional[dict[str, Any]]] = [None]
_WS_FC1_OVERRIDE_ACTIVE: list[bool] = [False]
# T recorded by launch_for_dispatcher, consumed by the next FC1 launch on the same thread.
_DISPATCH_T = threading.local()


def _log_once(key: Any, msg: str, *args: Any) -> None:
    if key in _LOGGED_KEYS:
        return
    _LOGGED_KEYS.add(key)
    logger.info(msg, *args)


# ---------------------------------------------------------------------------
# Configuration parsing (pure Python; CPU-testable without GPU)
# ---------------------------------------------------------------------------


def parse_fc1_prefetch_config(
    raw: Optional[str],
    *,
    clk_ghz: Optional[float] = None,
    chunk: int = DEFAULT_CHUNK_BYTES,
) -> Optional[dict[str, Any]]:
    """Parse `SGLANG_SM103_MOE_FC1_PREFETCH` string -> config dict or None (disabled)."""
    text = (raw or "0").strip().lower() or "0"
    if text in ("0", "off", "false", "none"):
        return None
    if chunk < 16 or (chunk % 16) != 0:
        raise ValueError(f"chunk must be a positive multiple of 16, got {chunk}")

    parts = text.split(":")
    if parts[0] in ("1", "on", "true"):
        parts = parts[1:]

    if len(parts) > len(DEFAULT_FC1_PREFETCH_FIELDS):
        raise ValueError(
            f"{ENV_FC1_PREFETCH}={raw!r}: expected at most {len(DEFAULT_FC1_PREFETCH_FIELDS)} "
            f"colon-separated fields (m_tiles:tbps:ctas:budget_us:m_first)"
        )

    vals: list[float] = list(DEFAULT_FC1_PREFETCH_FIELDS)
    for idx, tok in enumerate(parts):
        tok_s = tok.strip()
        if tok_s != "":
            try:
                vals[idx] = float(tok_s)
            except ValueError as exc:
                raise ValueError(
                    f"{ENV_FC1_PREFETCH}={raw!r}: non-numeric field #{idx} ({tok!r})"
                ) from exc

    m_tiles = int(vals[0])
    tbps = float(vals[1])
    ctas = int(vals[2])
    budget_us = float(vals[3])
    m_first = int(vals[4])

    if (
        m_tiles <= 0
        or float(m_tiles) != vals[0]
        or ctas <= 0
        or ctas > 1024
        or float(ctas) != vals[2]
        or tbps < 0.0
        or budget_us < 0.0
        or m_first < 0
        or float(m_first) != vals[4]
    ):
        raise ValueError(f"{ENV_FC1_PREFETCH}={raw!r}: invalid field value")

    if clk_ghz is None:
        clk_raw = os.environ.get(ENV_FC1_PREFETCH_CLK_GHZ, "").strip()
        clk = float(clk_raw) if clk_raw else DEFAULT_CLK_GHZ
    else:
        clk = float(clk_ghz)
    if clk <= 0.0:
        raise ValueError(f"{ENV_FC1_PREFETCH_CLK_GHZ}={clk!r}: must be > 0")

    # Pacing cycles per chunk per CTA:
    #   per_cta_bytes_per_ns = tbps * 1e3 / ctas
    #   ns_per_chunk = chunk / per_cta_bytes_per_ns
    #   cyc = int(ns_per_chunk * clk)
    cyc = int(chunk / (tbps * 1e3 / ctas) * clk) if tbps > 0.0 else 0

    return {
        "m_tiles": m_tiles,
        "tbps": tbps,
        "ctas": ctas,
        "budget_us": budget_us,
        "budget_ns": int(round(budget_us * 1000.0)),
        "m_first": m_first,
        "clk_ghz": clk,
        "cyc": cyc,
        "chunk": chunk,
    }


def parse_ws_fc1_config(raw: Optional[str]) -> Optional[dict[str, Any]]:
    """Parse `SGLANG_SM103_MOE_WS_FC1` string -> spec dict or None (stock)."""
    text = (raw or "0").strip().lower() or "0"
    if text in ("0", "off", "false", "none", "stock"):
        return None
    norm = text.replace("_", "+").replace(" ", "")
    if norm == "mmaj+clc":
        norm = "clc+mmaj"
    spec = _WS_FC1_SPECS.get(norm)
    if spec is None:
        raise ValueError(
            f"{ENV_WS_FC1}={raw!r}: expected 0 | clc | mmaj | clc+mmaj"
        )
    return dict(spec)


@functools.cache
def get_fc1_prefetch_cfg() -> Optional[dict[str, Any]]:
    raw = os.environ.get(ENV_FC1_PREFETCH, "0")
    try:
        cfg = parse_fc1_prefetch_config(raw)
    except ValueError as exc:
        logger.warning("%s; disabling fc1_prefetch", exc)
        return None
    if cfg is not None:
        _log_once(
            "fc1_prefetch_cfg",
            "sm103_moe_fc1_prefetch: enabled m_tiles=[%d,%d), %.2f TB/s over %d CTAs "
            "(%d cycles / %d B chunk @ %.2f GHz), budget=%.1f us",
            cfg["m_first"],
            cfg["m_first"] + cfg["m_tiles"],
            cfg["tbps"],
            cfg["ctas"],
            cfg["cyc"],
            cfg["chunk"],
            cfg["clk_ghz"],
            cfg["budget_us"],
        )
    return cfg


@functools.cache
def get_ws_fc1_cfg() -> Optional[dict[str, Any]]:
    raw = os.environ.get(ENV_WS_FC1, "0")
    try:
        spec = parse_ws_fc1_config(raw)
    except ValueError as exc:
        logger.warning("%s; using stock FC1 schedule", exc)
        return None
    if spec is not None:
        _log_once(
            "ws_fc1_cfg",
            "sm103_moe_fc1_prefetch: ws_fc1 enabled spec=%s (use_clc_scheduler=%s, unit_order=%s)",
            spec["spec"],
            spec["use_clc_scheduler"],
            spec["unit_order"],
        )
    return spec


@functools.cache
def get_max_t() -> int:
    raw = os.environ.get(ENV_FC1_PREFETCH_MAX_T, "").strip()
    try:
        max_t = int(raw) if raw else DEFAULT_MAX_T
    except ValueError:
        logger.warning("%s=%r is not an int; using %d", ENV_FC1_PREFETCH_MAX_T, raw, DEFAULT_MAX_T)
        max_t = DEFAULT_MAX_T
    return max_t


def clear_config_caches() -> None:
    """Reset cached env-var configs (for tests)."""
    get_fc1_prefetch_cfg.cache_clear()
    get_ws_fc1_cfg.cache_clear()
    get_max_t.cache_clear()


# ---------------------------------------------------------------------------
# Pure-Python m-tile byte-offset & mmaj bijection geometry helpers
# ---------------------------------------------------------------------------


def compute_mtile_plan(
    num_local_experts: int,
    rows: int,
    hidden_size: int,
    m_tiles: int,
    *,
    m_first: int = 0,
    chunk: int = DEFAULT_CHUNK_BYTES,
) -> dict[str, Any]:
    """Compute exact m-tile-major byte offsets matching `sm103_moe_fc1_prefetch.cu`.

    For NVFP4 FC1 weights:
      - w1:    [E, rows, H/2]  uint8 contiguous (rows = 2 * I)
      - w1_sf: [E, rows, H/16] 1-byte contiguous 128x4-swizzled physical layout
    """
    if num_local_experts < 0:
        raise ValueError(f"num_local_experts must be >= 0, got {num_local_experts}")
    if rows <= 0 or (rows % 128) != 0:
        raise ValueError(f"rows must be a positive multiple of 128, got {rows}")
    if hidden_size <= 0 or (hidden_size % 16) != 0:
        raise ValueError(f"hidden_size must be a positive multiple of 16, got {hidden_size}")
    if m_first < 0 or m_tiles < 0 or (m_first + m_tiles) * 128 > rows:
        raise ValueError(
            f"m-tile range [{m_first}, {m_first + m_tiles}) out of bounds for rows={rows}"
        )
    row_bytes = hidden_size // 2
    sf_row_bytes = hidden_size // 16
    w_es = rows * row_bytes
    sf_es = rows * sf_row_bytes
    w_tb = 128 * row_bytes
    sf_tb = 128 * sf_row_bytes
    if chunk < 16 or (chunk % 16) != 0 or (w_tb % chunk) != 0 or (sf_tb % chunk) != 0:
        raise ValueError(
            f"chunk={chunk} must be a multiple of 16 dividing w_tb={w_tb} and sf_tb={sf_tb}"
        )

    chunks_w = w_tb // chunk
    chunks_sf = sf_tb // chunk
    total_tiles = m_tiles * num_local_experts
    tiles: list[dict[str, int]] = []
    for tile_idx in range(total_tiles):
        mt = tile_idx // num_local_experts
        e = tile_idx - mt * num_local_experts
        m = m_first + mt
        tiles.append(
            {
                "tile_idx": tile_idx,
                "m_tile": m,
                "expert": e,
                "w_offset": e * w_es + m * w_tb,
                "sf_offset": e * sf_es + m * sf_tb,
                "w_bytes": w_tb,
                "sf_bytes": sf_tb,
            }
        )

    total_bytes = total_tiles * (w_tb + sf_tb)
    return {
        "num_local_experts": num_local_experts,
        "rows": rows,
        "hidden_size": hidden_size,
        "total_m_tiles_per_expert": rows // 128,
        "row_bytes": row_bytes,
        "sf_row_bytes": sf_row_bytes,
        "w_es": w_es,
        "sf_es": sf_es,
        "w_tb": w_tb,
        "sf_tb": sf_tb,
        "chunk": chunk,
        "chunks_w": chunks_w,
        "chunks_sf": chunks_sf,
        "chunks_per_tile": chunks_w + chunks_sf,
        "m_first": m_first,
        "m_tiles": m_tiles,
        "total_tiles": total_tiles,
        "total_bytes": total_bytes,
        "total_mb": total_bytes / 1e6,
        "tiles": tiles,
    }


def compute_mmaj_unit_order(num_routed_tiles: int, total_m_tiles: int) -> list[tuple[int, int, int]]:
    """Exact schedule-index -> (unit, route_idx, m_tile) mapping of `ws_fc1` `mmaj`."""
    if num_routed_tiles <= 0 or total_m_tiles <= 0:
        return []
    total = num_routed_tiles * total_m_tiles
    out: list[tuple[int, int, int]] = []
    for tile in range(total):
        unit = (tile % num_routed_tiles) * total_m_tiles + (tile // num_routed_tiles)
        route_idx = unit // total_m_tiles
        m_tile = unit % total_m_tiles
        out.append((unit, route_idx, m_tile))
    return out


# ---------------------------------------------------------------------------
# Zero-copy FC1 weight & scale tensor view extraction
# ---------------------------------------------------------------------------


def extract_fc1_weight_views(
    w13_weight: Any,
    w13_sf: Any,
    *,
    chunk: int = DEFAULT_CHUNK_BYTES,
    require_alignment: bool = True,
) -> Optional[tuple[Any, Any]]:
    """Extract zero-copy contiguous uint8 views `(w1 [E, 2I, H/2], sf [E, 2I, H/16])`.

    Accepts `w13_sf` in EITHER:
      - 3D contiguous swizzled layout `[E, 2I, H/16]` (`w13_blockscale_swizzled`), OR
      - 6D FlashInfer MMA strided view `(32, 4, m_tiles, 4, k_tiles, E)`
        (`w13_blockscale_mma` from `convert_sf_to_mma_layout`), whose underlying physical
        storage `(E, m_tiles, k_tiles, 32, 4, 4)` is byte-identical to contiguous
        `[E, 2I, H/16]` (128-row m-tile is a single contiguous run of `128 * H/16` bytes!).
    """
    if torch is None or w13_weight is None or w13_sf is None:
        return None
    if not isinstance(w13_weight, torch.Tensor) or not isinstance(w13_sf, torch.Tensor):
        return None
    if w13_weight.dim() != 3 or w13_weight.element_size() != 1 or not w13_weight.is_contiguous():
        return None

    E, rows, row_b = (int(w13_weight.shape[0]), int(w13_weight.shape[1]), int(w13_weight.shape[2]))
    if E <= 0 or rows <= 0 or (rows % 128) != 0 or (row_b % 8) != 0:
        return None
    sf_row_b = row_b // 8  # (H/2) / 8 = H/16
    if (128 * row_b) % chunk != 0 or (128 * sf_row_b) % chunk != 0:
        return None
    if w13_sf.element_size() != 1:
        return None

    w1_u8 = w13_weight.view(torch.uint8) if w13_weight.dtype != torch.uint8 else w13_weight
    sf_u8: Any = None

    if w13_sf.dim() == 3:
        if (
            tuple(w13_sf.shape) == (E, rows, sf_row_b)
            and w13_sf.is_contiguous()
        ):
            sf_u8 = w13_sf.view(torch.uint8)
    elif w13_sf.dim() == 6:
        m_tiles = rows // 128
        if sf_row_b % 4 == 0:
            k_tiles = sf_row_b // 4
            if tuple(w13_sf.shape) == (32, 4, m_tiles, 4, k_tiles, E):
                # Inverse of convert_sf_to_mma_layout's .permute(3, 4, 1, 5, 2, 0)
                phys = w13_sf.permute(5, 2, 4, 0, 1, 3)
                if phys.is_contiguous() and phys.data_ptr() == w13_sf.data_ptr():
                    sf_u8 = phys.view(torch.uint8).view(E, rows, sf_row_b)

    if sf_u8 is None:
        return None

    if require_alignment:
        if (w1_u8.data_ptr() % 16) != 0 or (sf_u8.data_ptr() % 16) != 0:
            return None

    return w1_u8, sf_u8


# ---------------------------------------------------------------------------
# JIT build & side-stream launch (CUDA graph capture-safe)
# ---------------------------------------------------------------------------


@functools.cache
def _module():
    """Eagerly JIT-compile `sm103_moe_fc1_prefetch.cu` with FlashInfer's TVM-FFI toolchain (MAX_JOBS=8)."""
    os.environ.setdefault("MAX_JOBS", "8")
    os.environ.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", "8")

    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    if not _CSRC.is_file():
        raise FileNotFoundError(f"sm103_moe_fc1_prefetch CUDA source not found at {_CSRC}")

    digest = hashlib.sha256(_CSRC.read_bytes()).hexdigest()[:10]
    nvcc_flags = list(current_compilation_context.get_nvcc_flags_list())
    if not any("sm_103" in f or "compute_103" in f or "gencode" in f for f in nvcc_flags):
        nvcc_flags.append("-gencode=arch=compute_103a,code=sm_103a")

    spec = gen_jit_spec(
        f"sm103_moe_fc1_prefetch_{digest}",
        [_CSRC],
        extra_cuda_cflags=nvcc_flags,
        extra_include_paths=[str(jit_env.FLASHINFER_CSRC_DIR), str(_CSRC.parent)],
    )
    return spec.build_and_load()


def _side_stream(device: Any) -> Any:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    s = _SIDE_STREAMS.get(idx)
    if s is None:
        s = torch.cuda.Stream(device=device)
        _SIDE_STREAMS[idx] = s
    return s


def warm() -> None:
    """Eagerly compile `sm103_moe_fc1_prefetch.cu` and install `ws_fc1` hooks OUTSIDE CUDA graph capture."""
    if get_ws_fc1_cfg() is not None:
        install_ws_fc1_hook()
    cfg = get_fc1_prefetch_cfg()
    if cfg is not None:
        if torch is not None and torch.cuda.is_available():
            _module()
            _side_stream(torch.device("cuda", torch.cuda.current_device()))


def attach_layer(layer: Any) -> bool:
    """Attach zero-copy FC1 `(w1_u8, sf_u8)` views onto `layer.dispatcher` for side-stream prefetch.

    Called from `ensure_cutedsl_wrapper(layer)` during warmup (outside CUDA graph capture).
    Prefers `layer.w13_blockscale_mma` so we prefetch the exact allocation consumed by SwapAB FC1.
    """
    cfg = get_fc1_prefetch_cfg()
    if cfg is None:
        return False
    dispatcher = getattr(layer, "dispatcher", None)
    if dispatcher is None:
        return False
    if getattr(dispatcher, "_sm103_fc1_prefetch_w", None) is not None:
        return True

    w13 = getattr(layer, "w13_weight", None)
    sf_mma = getattr(layer, "w13_blockscale_mma", None)
    sf_swiz = getattr(layer, "w13_blockscale_swizzled", None)

    views = extract_fc1_weight_views(w13, sf_mma, chunk=cfg["chunk"])
    if views is None:
        views = extract_fc1_weight_views(w13, sf_swiz, chunk=cfg["chunk"])
    if views is None:
        _log_once(
            ("attach_skip", id(type(layer))),
            "sm103_moe_fc1_prefetch: skipped attach (unsupported w13/sf layout: w13=%s, sf_mma=%s)",
            tuple(w13.shape) if w13 is not None else None,
            tuple(sf_mma.shape) if sf_mma is not None else None,
        )
        dispatcher._sm103_fc1_prefetch_w = None
        return False

    w1_u8, sf_u8 = views
    total_m = int(w1_u8.shape[1]) // 128
    if cfg["m_first"] + cfg["m_tiles"] > total_m:
        logger.warning(
            "sm103_moe_fc1_prefetch: m_tiles [%d, %d) exceeds layer's %d m-tiles; disabling for layer",
            cfg["m_first"],
            cfg["m_first"] + cfg["m_tiles"],
            total_m,
        )
        dispatcher._sm103_fc1_prefetch_w = None
        return False

    dispatcher._sm103_fc1_prefetch_w = (w1_u8, sf_u8)
    _log_once(
        ("attached", int(w1_u8.shape[0]), int(w1_u8.shape[1]), int(w1_u8.shape[2])),
        "sm103_moe_fc1_prefetch: attached FC1 weights (E=%d, 2I=%d, H/2=%d, %.2f MB prefetch for m_tiles=%d)",
        int(w1_u8.shape[0]),
        int(w1_u8.shape[1]),
        int(w1_u8.shape[2]),
        cfg["m_tiles"] * int(w1_u8.shape[0]) * 128 * (int(w1_u8.shape[2]) + int(sf_u8.shape[2])) / 1e6,
        cfg["m_tiles"],
    )
    return True


def launch_prefetch(
    w1_u8: Any,
    sf_u8: Any,
    cfg: dict[str, Any],
    *,
    side_stream: Optional[Any] = None,
    pending_ev_list: Optional[list[Any]] = None,
) -> Optional[Any]:
    """Fork current stream -> side stream, launch `sm103_moe_fc1_prefetch`, return `done` event.

    CUDA graph capture-safe: zero dynamic host tensor allocations, pure event fork/record.
    If `pending_ev_list` is provided, appends `done` for deferred join (e.g. `dispatcher pending event list`).
    """
    import tvm_ffi

    main = torch.cuda.current_stream(w1_u8.device)
    side = side_stream if side_stream is not None else _side_stream(w1_u8.device)
    fork = torch.cuda.Event()
    fork.record(main)
    side.wait_event(fork)
    with tvm_ffi.use_torch_stream(torch.cuda.stream(side)):
        _module().sm103_moe_fc1_prefetch(
            w1_u8,
            sf_u8,
            cfg["m_first"],
            cfg["m_tiles"],
            cfg["ctas"],
            cfg["chunk"],
            cfg["cyc"],
            cfg["budget_ns"],
        )
    done = torch.cuda.Event()
    done.record(side)
    if pending_ev_list is not None:
        pending_ev_list.append(done)
    return done


def launch_for_dispatcher(
    dispatcher: Any,
    tokens_per_rank: int,
    pending_ev_list: list[Any],
    *,
    allow_side_stream: bool = True,
) -> bool:
    """Launch paced L2 FC1 prefetch on side stream right before MoE A2A dispatch.

    Returns True iff prefetch was launched. Never stalls FC1; its `done` event is appended to
    `pending_ev_list` (`dispatcher pending event list`) and joined by `k1_moe_a2a.join_pending()`.
    """
    T = int(tokens_per_rank)
    _DISPATCH_T.t = T
    cfg = get_fc1_prefetch_cfg()
    if cfg is None or not allow_side_stream:
        return False
    if T > get_max_t():
        _log_once(("fc1_prefetch_skip_T", T), "sm103_moe_fc1_prefetch: skipped (T=%d > max_t=%d)", T, get_max_t())
        return False
    w = getattr(dispatcher, "_sm103_fc1_prefetch_w", None)
    if w is None:
        return False
    w1_u8, sf_u8 = w
    capturing = torch.cuda.is_current_stream_capturing()
    launch_prefetch(w1_u8, sf_u8, cfg, pending_ev_list=pending_ev_list)
    _log_once(
        ("launched", int(w1_u8.shape[0]), int(tokens_per_rank), bool(capturing)),
        "sm103_moe_fc1_prefetch: ENGAGED (E=%d, m_tiles=%d, %.2f MB, T=%d, mode=%s)",
        int(w1_u8.shape[0]),
        cfg["m_tiles"],
        cfg["m_tiles"] * int(w1_u8.shape[0]) * 128 * (int(w1_u8.shape[2]) + int(sf_u8.shape[2])) / 1e6,
        int(tokens_per_rank),
        "capture" if capturing else "eager",
    )
    return True


# ---------------------------------------------------------------------------
# ws_fc1 (`clc` | `mmaj` | `clc+mmaj`) for FlashInfer SwapAB FC1
# ---------------------------------------------------------------------------

_MMAJ_UNIT_METHOD = '''    @cute.jit
    def _unit(self, tile, total_m_tiles, num_routed_tiles):
        # m-tile-major unit bijection matching sm103_moe_fc1_prefetch.
        unit = tile
        if cutlass.const_expr(self.unit_mmaj):
            unit = (tile % num_routed_tiles) * total_m_tiles + tile // num_routed_tiles
        return unit

'''


def transform_moe_swap_ab_kernel_for_mmaj(src: str) -> str:
    """Transform stock FlashInfer `moe_swap_ab_kernel.py` source to enable `unit_mmaj=True`.

    Preserves 100% of FlashInfer's MMA instructions (`native_mma_k=96` on SM103),
    SwiGLU epilogue, NVFP4 output quant, and `__init__` signature so outputs are strictly
    bit-exact vs stock SwapAB FC1.
    """
    out = src

    # 1. Rewrite relative imports so the cached .py file imports cleanly from any cache directory.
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

    # 2. Set `self.unit_mmaj = True` inside Sm100BlockScaledGroupedGemmKernel.__init__
    if "self.unit_mmaj" not in out:
        init_anchor = "        self.use_clc_scheduler = use_clc_scheduler"
        cnt = out.count(init_anchor)
        if cnt != 1:
            raise RuntimeError(
                f"mmaj transform: expected 1 occurrence of '{init_anchor}', found {cnt}"
            )
        out = out.replace(
            init_anchor,
            init_anchor + "\n        self.unit_mmaj = True",
            1,
        )

    # 3. Inject `@cute.jit def _unit(...)` right before `def next_work(`
    if "def _unit(" not in out:
        nw_anchor = "    @cute.jit\n    def next_work("
        cnt = out.count(nw_anchor)
        if cnt != 1:
            raise RuntimeError(
                f"mmaj transform: expected 1 occurrence of 'def next_work(', found {cnt}"
            )
        out = out.replace(nw_anchor, _MMAJ_UNIT_METHOD + nw_anchor, 1)

    # 4. Patch CLC scheduler warp (x = m-tile fastest -> linear sched_tile -> m-tile-major route).
    #    Handles both Form A (`sched_tile` already hoisted before `is_routed`) and Form B
    #    (stock FlashInfer where `next_tile = route * total_m_tiles + ...` is computed
    #    inside `if is_routed:`).
    clc_form_a = re.compile(
        r"(?P<ind>[ \t]+)route = work\.tile_idx\[1\]\n"
        r"(?P<sched>(?P=ind)sched_tile = (?:\([^)]*\)|[^\n]+))\n"
        r"(?P=ind)is_routed = route < num_routed_tiles"
    )
    clc_form_b = re.compile(
        r"(?P<ind>[ \t]+)route = work\.tile_idx\[1\]\n"
        r"(?P=ind)is_routed = route < num_routed_tiles\n"
        r"(?P<mid>[\s\S]*?"
        r"(?P=ind)if is_routed:\n)"
        r"(?P<nt_ind>[ \t]+)next_tile = \(\s*route \* total_m_tiles\s*\+\s*work\.tile_idx\[0\] // self\.cta_group_size\s*\)"
        r"|(?P<ind2>[ \t]+)route = work\.tile_idx\[1\]\n"
        r"(?P=ind2)is_routed = route < num_routed_tiles\n"
        r"(?P<mid2>[\s\S]*?"
        r"(?P=ind2)if is_routed:\n)"
        r"(?P<nt_ind2>[ \t]+)next_tile = route \* total_m_tiles \+ work\.tile_idx\[0\] // self\.cta_group_size"
    )

    matches_a = list(clc_form_a.finditer(out))
    if len(matches_a) == 1:

        def _repl_clc_a(m: re.Match[str]) -> str:
            ind = m.group("ind")
            sched = m.group("sched")
            return (
                f"{ind}route = work.tile_idx[1]\n"
                f"{sched}\n"
                f"{ind}if cutlass.const_expr(self.unit_mmaj):\n"
                f"{ind}    route = sched_tile % cutlass.max(num_routed_tiles, 1)\n"
                f"{ind}is_routed = route < num_routed_tiles\n"
                f"{ind}if cutlass.const_expr(self.unit_mmaj):\n"
                f"{ind}    is_routed = sched_tile < total_tiles"
            )

        out = clc_form_a.sub(_repl_clc_a, out, count=1)
    else:
        matches_b = list(clc_form_b.finditer(out))
        if len(matches_b) != 1:
            raise RuntimeError(
                f"mmaj transform: expected 1 CLC scheduler block (Form A or Form B), "
                f"found A={len(matches_a)} B={len(matches_b)}"
            )

        def _repl_clc_b(m: re.Match[str]) -> str:
            ind = m.group("ind") or m.group("ind2")
            mid = m.group("mid") or m.group("mid2")
            nt_ind = m.group("nt_ind") or m.group("nt_ind2")
            return (
                f"{ind}route = work.tile_idx[1]\n"
                f"{ind}sched_tile = (\n"
                f"{ind}    route * total_m_tiles\n"
                f"{ind}    + work.tile_idx[0] // self.cta_group_size\n"
                f"{ind})\n"
                f"{ind}if cutlass.const_expr(self.unit_mmaj):\n"
                f"{ind}    route = sched_tile % cutlass.max(num_routed_tiles, 1)\n"
                f"{ind}is_routed = route < num_routed_tiles\n"
                f"{ind}if cutlass.const_expr(self.unit_mmaj):\n"
                f"{ind}    is_routed = sched_tile < total_tiles\n"
                f"{mid}"
                f"{nt_ind}next_tile = sched_tile"
            )

        out = clc_form_b.sub(_repl_clc_b, out, count=1)

    # 5. Patch all consumer warps' `route_idx = tile // total_m_tiles`
    #    (weight warp, activation warp, MMA warp, epilogue warpgroup, gather warpgroup -> 5 sites)
    route_pat = re.compile(r"^(?P<ind>[ \t]+)route_idx = tile // total_m_tiles$", re.MULTILINE)
    route_count = len(route_pat.findall(out))
    if route_count < 4 or route_count > 6:
        raise RuntimeError(
            f"mmaj transform: expected 4..6 'route_idx = tile // total_m_tiles' sites, "
            f"found {route_count}"
        )
    out = route_pat.sub(
        r"\g<ind>unit = self._unit(tile, total_m_tiles, num_routed_tiles)\n"
        r"\g<ind>route_idx = unit // total_m_tiles",
        out,
    )

    # 6. Patch weight warp's `self.load_weight_stage(..., tile, total_m_tiles, ...)` -> pass `unit`
    lws_pat = re.compile(
        r"(self\.load_weight_stage\([^)]*?,\s*)tile(,\s*total_m_tiles,)"
    )
    lws_matches = list(lws_pat.finditer(out))
    if len(lws_matches) != 1:
        raise RuntimeError(
            f"mmaj transform: expected 1 self.load_weight_stage(..., tile, total_m_tiles, ...) "
            f"call, found {len(lws_matches)}"
        )
    out = lws_pat.sub(r"\1unit\2", out, count=1)

    # 7. Patch epilogue `channel_start = (tile % total_m_tiles) * ...` -> `(unit % total_m_tiles)`
    ch_pat = re.compile(
        r"(channel_start = \(\s*)tile % total_m_tiles(\s*\))"
    )
    ch_matches = list(ch_pat.finditer(out))
    if len(ch_matches) != 1:
        raise RuntimeError(
            f"mmaj transform: expected 1 epilogue channel_start (tile % total_m_tiles), "
            f"found {len(ch_matches)}"
        )
    out = ch_pat.sub(r"\1unit % total_m_tiles\2", out, count=1)

    # Verify valid Python syntax before writing to disk.
    ast.parse(out)
    return out


def _mmaj_cache_dir() -> Path:
    base = os.environ.get("FLASHINFER_WORKSPACE_BASE")
    if base:
        d = Path(base) / "sm103_moe_fc1_mmaj"
    else:
        d = Path.home() / ".cache" / "sm103_moe_fc1_mmaj"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _build_mmaj_kernel_class() -> Any:
    """Build & import `Sm100BlockScaledGroupedGemmKernel` with `unit_mmaj=True` from FlashInfer."""
    global _MMAJ_KERNEL_CLS
    if _MMAJ_KERNEL_CLS is not None:
        return _MMAJ_KERNEL_CLS

    import flashinfer.fused_moe.cute_dsl.blackwell.moe_swap_ab_kernel as fi_kern

    src_path = Path(inspect.getsourcefile(fi_kern) or fi_kern.__file__)
    orig_src = src_path.read_text(encoding="utf-8")
    mmaj_src = transform_moe_swap_ab_kernel_for_mmaj(orig_src)

    digest = hashlib.sha256(mmaj_src.encode("utf-8")).hexdigest()[:12]
    cache_file = _mmaj_cache_dir() / f"sm103_mmaj_moe_swap_ab_kernel_{digest}.py"
    if not cache_file.is_file():
        tmp_file = cache_file.with_suffix(f".{os.getpid()}.tmp")
        tmp_file.write_text(mmaj_src, encoding="utf-8")
        os.replace(tmp_file, cache_file)

    mod_name = f"_sm103_moe_fc1_mmaj_kernel_{digest}"
    spec = importlib.util.spec_from_file_location(mod_name, str(cache_file))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load mmaj kernel module from {cache_file}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _MMAJ_KERNEL_CLS = mod.Sm100BlockScaledGroupedGemmKernel
    _log_once(
        "mmaj_built",
        "sm103_moe_fc1_prefetch: built FlashInfer mmaj SwapAB FC1 kernel (%s)",
        cache_file.name,
    )
    return _MMAJ_KERNEL_CLS


def _active_ws_fc1_spec() -> Optional[dict[str, Any]]:
    if _WS_FC1_OVERRIDE_ACTIVE[0]:
        return _WS_FC1_OVERRIDE_SPEC[0]
    return get_ws_fc1_cfg()


def _set_kw_or_pos(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    name: str,
    pos_idx: Optional[int],
    value: Any,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    if pos_idx is not None and len(args) > pos_idx:
        args_list = list(args)
        args_list[pos_idx] = value
        new_kwargs = dict(kwargs)
        new_kwargs.pop(name, None)
        return tuple(args_list), new_kwargs
    new_kwargs = dict(kwargs)
    new_kwargs[name] = value
    return args, new_kwargs


def _wrapped_launch_gather_gemm(*args: Any, **kwargs: Any) -> Any:
    spec = _active_ws_fc1_spec()
    if spec is None:
        return _ORIG_LAUNCH_GATHER_GEMM(*args, **kwargs)
    T = None
    if not _WS_FC1_OVERRIDE_ACTIVE[0]:
        T = getattr(_DISPATCH_T, "t", None)
        _DISPATCH_T.t = None
        if T is None or T > get_max_t():
            _log_once(
                ("ws_fc1_stock_T", T),
                "sm103_moe_fc1_prefetch: ws_fc1 stock schedule (T=%s, max_t=%d)",
                T,
                get_max_t(),
            )
            return _ORIG_LAUNCH_GATHER_GEMM(*args, **kwargs)

    want_clc = bool(spec["use_clc_scheduler"])
    want_order = str(spec["unit_order"])

    new_args, new_kwargs = _set_kw_or_pos(
        args, kwargs, "use_clc_scheduler", _ORIG_LAUNCH_CLC_POS, want_clc
    )

    if _ORIG_SUPPORTS_UNIT_ORDER:
        new_kwargs["unit_order"] = want_order
        _log_once(
            ("ws_fc1_engaged_native", spec["spec"], T),
            "sm103_moe_fc1_prefetch: ws_fc1 native engaged (spec=%s, clc=%s, unit_order=%s, T=%s)",
            spec["spec"],
            want_clc,
            want_order,
            T,
        )
        return _ORIG_LAUNCH_GATHER_GEMM(*new_args, **new_kwargs)

    if want_order != "mmaj":
        _log_once(
            ("ws_fc1_engaged_clc", spec["spec"], T),
            "sm103_moe_fc1_prefetch: ws_fc1 engaged (spec=%s, clc=%s, unit_order=route, T=%s)",
            spec["spec"],
            want_clc,
            T,
        )
        return _ORIG_LAUNCH_GATHER_GEMM(*new_args, **new_kwargs)

    import flashinfer.fused_moe.cute_dsl.blackwell.moe_swap_ab as fi_swapab

    mmaj_cls = _build_mmaj_kernel_class()
    _log_once(
        ("ws_fc1_engaged_mmaj", spec["spec"], T),
        "sm103_moe_fc1_prefetch: ws_fc1 engaged (spec=%s, clc=%s, unit_order=mmaj via 0.7.4 wrapper, T=%s)",
        spec["spec"],
        want_clc,
        T,
    )
    with _WS_FC1_LOCK:
        orig_cls = fi_swapab.Sm100BlockScaledGroupedGemmKernel
        orig_cache = fi_swapab._blockscaled_kernel_cache
        fi_swapab.Sm100BlockScaledGroupedGemmKernel = mmaj_cls
        fi_swapab._blockscaled_kernel_cache = _MMAJ_KERNEL_CACHE
        try:
            return _ORIG_LAUNCH_GATHER_GEMM(*new_args, **new_kwargs)
        finally:
            fi_swapab.Sm100BlockScaledGroupedGemmKernel = orig_cls
            fi_swapab._blockscaled_kernel_cache = orig_cache


def install_ws_fc1_hook(*, force: bool = False) -> bool:
    """Install idempotent ws_fc1 hook on FlashInfer `moe_swap_ab.launch_gather_gemm`.

    FC2 (`launch_finalize_gemm`) is untouched.
    """
    global _WS_FC1_HOOK_INSTALLED, _ORIG_LAUNCH_GATHER_GEMM, _ORIG_LAUNCH_CLC_POS
    global _ORIG_SUPPORTS_UNIT_ORDER

    spec = _active_ws_fc1_spec()
    if not force and spec is None:
        return False

    with _WS_FC1_LOCK:
        if _WS_FC1_HOOK_INSTALLED:
            if spec is not None and spec["unit_order"] == "mmaj" and not _ORIG_SUPPORTS_UNIT_ORDER:
                _build_mmaj_kernel_class()
            return True

        import flashinfer.fused_moe.cute_dsl.blackwell.moe_swap_ab as fi_swapab

        orig = fi_swapab.launch_gather_gemm
        sig = inspect.signature(orig)
        params = list(sig.parameters.keys())
        _ORIG_LAUNCH_GATHER_GEMM = orig
        _ORIG_LAUNCH_CLC_POS = (
            params.index("use_clc_scheduler") if "use_clc_scheduler" in params else None
        )
        _ORIG_SUPPORTS_UNIT_ORDER = "unit_order" in params

        # Eagerly build the mmaj kernel module outside any CUDA graph capture.
        if (
            (spec is not None and spec["unit_order"] == "mmaj")
            or force
        ) and not _ORIG_SUPPORTS_UNIT_ORDER:
            _build_mmaj_kernel_class()

        fi_swapab.launch_gather_gemm = _wrapped_launch_gather_gemm

        # Also update any module that imported `launch_gather_gemm` by value.
        for mod_path in (
            "flashinfer.fused_moe.cute_dsl.fused_moe",
            "flashinfer.fused_moe.cute_dsl.blackwell",
        ):
            try:
                m = __import__(mod_path, fromlist=["launch_gather_gemm"])
                if getattr(m, "launch_gather_gemm", None) is orig:
                    setattr(m, "launch_gather_gemm", _wrapped_launch_gather_gemm)
            except Exception:
                pass

        _WS_FC1_HOOK_INSTALLED = True
        return True


@contextlib.contextmanager
def ws_fc1_override(mode: Optional[str]) -> Iterator[None]:
    """Context manager to override ws_fc1 schedule in-process (for A/B microbenchmarks).

    `mode=None` or `"0"` forces stock route-major FC1; `"clc"`, `"mmaj"`, `"clc+mmaj"` select
    the corresponding schedule.
    """
    parsed = parse_ws_fc1_config(mode)
    install_ws_fc1_hook(force=True)
    prev_active = _WS_FC1_OVERRIDE_ACTIVE[0]
    prev_spec = _WS_FC1_OVERRIDE_SPEC[0]
    _WS_FC1_OVERRIDE_ACTIVE[0] = True
    _WS_FC1_OVERRIDE_SPEC[0] = parsed
    try:
        yield
    finally:
        _WS_FC1_OVERRIDE_ACTIVE[0] = prev_active
        _WS_FC1_OVERRIDE_SPEC[0] = prev_spec
