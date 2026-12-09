# SPDX-License-Identifier: Apache-2.0
"""2-Token 128-Row 2-CTA tcgen05 Prefill Sparse MLA Union Kernel.

Pairs adjacent prefill tokens `(2p, 2p + 1)` into a single 128-head (2-CTA `tcgen05` M=128)
FlashInfer `0.7.4` `prims_ts` sparse MLA tile over the UNION of their top-2048 KV selections:
  - CTA rank 0 holds token `2p`'s 64 heads and masks union entries with bit 30 (`0x40000000`).
  - CTA rank 1 holds token `2p + 1`'s 64 heads and masks union entries with bit 29 (`0x20000000`).
  - Gather decode strips both flags (`raw & 0x1FFFFFFF`), mapping sentinel `-1` / `0x7FFFFFFF`
    to `0x1FFFFFFF` (out-of-bounds TMA coordinate -> hardware zero-fill).
  - Plain non-union entries (`row < 2^29`) have bits 29 and 30 == `0`, so stock `prims_ts`
    decode/prefill calls in the same process remain 100% bit-identical.

Env gates (default OFF):
  - `SGLANG_DSA_PREFILL_UNION_2CTA`            : `"0"` (default, off) | `"1"` (on)
  - `SGLANG_DSA_PREFILL_UNION_2CTA_MIN_TOKENS` : minimum prefill token count `T` (default `"256"`)
  - `SGLANG_DSA_PREFILL_UNION_2CTA_MAX_PAIRS`  : max pairs per planned bucket (default `"4096"`)

Precision & build properties:
  - Pure FP8 E4M3 native KV cache (`576 B = 512 NoPE + 64 RoPE`), FP8 E4M3 query, lossless
    BF16 `[T, 64, 512]` output; explicitly refuses `nvfp4_ds_mla` / NVFP4 KV cache.
  - Zero `cupy` dependency (clean TVM-FFI C++17 `smla_prefill_union_build.cu` with `MAX_JOBS=8` +
    pure-PyTorch vectorized fallback).
  - Clean auto-detect + warning fallback if FlashInfer `0.7.4` `prims_ts` layout differs.
"""

from __future__ import annotations

import ast
import bisect
import functools
import hashlib
import importlib
import importlib.util
import inspect
import logging
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

try:
    import torch
except ImportError:  # pragma: no cover - allow pure-Python CPU L0 tests without torch
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# Membership flag ABI & architecture constants (FP8 64-head MLA)
FLAG_NOT_T0 = 1 << 30       # 0x40000000 -> masked by CTA rank 0 (token 2p)
FLAG_NOT_T1 = 1 << 29       # 0x20000000 -> masked by CTA rank 1 (token 2p+1)
GATHER_ROW_MASK = 0x1FFFFFFF
SENTINEL_MASK31 = 0x7FFFFFFF
UNION_CAP = 4096            # 2 x top-2048
MAX_KERNEL_TOPK = 2048
PAIR_BUCKETS_BASE = (128, 256, 512, 1024, 2048, 4096)
SUPPORTED_CAPABILITIES = frozenset({(10, 0), (10, 3), (10, 7)})
D_NOPE = 512
D_ROPE = 64
D_QK = 576
REQUIRED_HEADS = 64
UNION_HEADS = 128

ENV_ENABLE = "SGLANG_DSA_PREFILL_UNION_2CTA"
ENV_MIN_TOKENS = "SGLANG_DSA_PREFILL_UNION_2CTA_MIN_TOKENS"
ENV_MAX_PAIRS = "SGLANG_DSA_PREFILL_UNION_2CTA_MAX_PAIRS"

DEFAULT_MIN_TOKENS = 256
DEFAULT_MAX_PAIRS = 4096

_THIS_DIR = Path(__file__).resolve().parent
_CSRC = (
    _THIS_DIR / "smla_prefill_union_build.cu"
    if (_THIS_DIR / "smla_prefill_union_build.cu").is_file()
    else _THIS_DIR.parent / "csrc" / "smla_prefill_union_build.cu"
)

_PATCH_LOCK = threading.RLock()
_PRIMS_TS_PATCH_STATE: dict[str, Any] = {
    "attempted": False,
    "ok": False,
    "reason": None,
    "digest": None,
    "cache_files": (),
}
_INSTANCES: dict[tuple[str, int, int, int], "UnionSparseMLA"] = {}
_LOGGED_KEYS: set[Any] = set()
_VERSIONS = [0, 0]  # [step_version, topk_version]
_STATS = {"calls": 0, "tokens": 0, "odd_tails": 0}


def _log_once(key: Any, level: int, msg: str, *args: Any) -> None:
    if key in _LOGGED_KEYS:
        return
    _LOGGED_KEYS.add(key)
    logger.log(level, msg, *args)


# ---------------------------------------------------------------------------
# Env parsing & pure-Python scheduling/eligibility math (CPU-testable in L0)
# ---------------------------------------------------------------------------


def is_enabled(env: Optional[dict[str, str]] = None) -> bool:
    if env is None:
        from sglang.srt.environ import envs

        return envs.SGLANG_DSA_PREFILL_UNION_2CTA.get()
    raw = env.get(ENV_ENABLE, "0").strip().lower()
    return raw in ("1", "true", "on", "yes")


def get_min_tokens(env: Optional[dict[str, str]] = None) -> int:
    if env is None:
        from sglang.srt.environ import envs

        val = envs.SGLANG_DSA_PREFILL_UNION_2CTA_MIN_TOKENS.get()
    else:
        raw = env.get(ENV_MIN_TOKENS, "").strip()
        val = int(raw) if raw else DEFAULT_MIN_TOKENS
    if val < 2:
        raise ValueError(f"{ENV_MIN_TOKENS}={val} must be >= 2")
    return val


def get_max_pairs(env: Optional[dict[str, str]] = None) -> int:
    if env is None:
        from sglang.srt.environ import envs

        val = envs.SGLANG_DSA_PREFILL_UNION_2CTA_MAX_PAIRS.get()
    else:
        raw = env.get(ENV_MAX_PAIRS, "").strip()
        val = int(raw) if raw else DEFAULT_MAX_PAIRS
    if val < 128:
        raise ValueError(f"{ENV_MAX_PAIRS}={val} must be >= 128")
    return val


def compute_pair_buckets(max_pairs: int = DEFAULT_MAX_PAIRS) -> tuple[int, ...]:
    """Pair capacities >= 128 so FlashInfer prims_ts always selects the 2-CTA H128 family."""
    cap = max(128, int(max_pairs))
    buckets = tuple(c for c in PAIR_BUCKETS_BASE if c <= cap)
    if not buckets:
        buckets = (128,)
    if buckets[-1] < cap:
        buckets = buckets + (cap,)
    return buckets


def plan_token_split(
    num_tokens: int,
    max_pairs: int = DEFAULT_MAX_PAIRS,
) -> dict[str, Any]:
    """Split `T` tokens into even pair chunks + optional odd last-token tail `[Te, T)`."""
    if num_tokens < 0:
        raise ValueError(f"num_tokens must be >= 0, got {num_tokens}")
    buckets = compute_pair_buckets(max_pairs)
    top = buckets[-1]
    te = num_tokens - (num_tokens & 1)
    step = 2 * top
    chunks: list[dict[str, int]] = []
    for s0 in range(0, te, step):
        e0 = min(te, s0 + step)
        pairs = (e0 - s0) // 2
        capacity = buckets[bisect.bisect_left(buckets, pairs)]
        chunks.append(
            {
                "tok_start": s0,
                "tok_end": e0,
                "pairs": pairs,
                "bucket_capacity": capacity,
            }
        )
    odd_tail = (te, num_tokens) if (num_tokens & 1) else None
    return {
        "num_tokens": num_tokens,
        "even_tokens": te,
        "total_pairs": te // 2,
        "buckets": buckets,
        "chunks": chunks,
        "odd_tail": odd_tail,
    }


def check_smla_union_eligibility(
    *,
    is_prefill: bool,
    is_target_verify: bool,
    is_draft_extend: bool,
    dcp_active: bool,
    hisparse_enabled: bool,
    dsa_kv_nvfp4: bool,
    q_dtype_name: str,
    batch_size: int,
    num_heads: int,
    head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    kv_cache_dim: int,
    k_scale: float,
    topk_width: int,
    q_pad_rows: int = 0,
    device_capability: Optional[tuple[int, int]] = None,
    cap: int = UNION_CAP,
    env: Optional[dict[str, str]] = None,
) -> Optional[str]:
    """Pure-Python precision + shape/mode gate. Returns `None` if eligible, else skip reason."""
    if not is_enabled(env):
        return "disabled"
    if not is_prefill:
        return "not_prefill"
    if is_target_verify or is_draft_extend:
        return "speculative_verify_or_draft_extend"
    if dcp_active:
        return "dcp_active"
    if hisparse_enabled:
        return "hisparse_active"
    if dsa_kv_nvfp4:
        return "nvfp4_kv_disallowed_check13"
    if device_capability is not None and tuple(device_capability) not in SUPPORTED_CAPABILITIES:
        return f"unsupported_sm_{device_capability}"
    if q_dtype_name not in ("float8_e4m3fn", "torch.float8_e4m3fn"):
        return f"q_dtype_{q_dtype_name}"
    if num_heads != REQUIRED_HEADS:
        return f"num_heads_{num_heads}"
    if head_dim != D_QK or kv_lora_rank != D_NOPE or qk_rope_head_dim != D_ROPE or kv_cache_dim != D_QK:
        return f"mla_dims_{kv_lora_rank}_{qk_rope_head_dim}_{kv_cache_dim}_{head_dim}"
    if k_scale != 1.0:
        return f"k_scale_{k_scale}"
    if q_pad_rows != 0:
        return f"q_pad_rows_{q_pad_rows}"
    if topk_width <= 0 or topk_width * 2 > cap:
        return f"topk_width_{topk_width}_cap_{cap}"
    min_tok = get_min_tokens(env)
    if batch_size < min_tok:
        return f"batch_size_{batch_size}_lt_{min_tok}"
    return None


# ---------------------------------------------------------------------------
# Pure-Python reference union builder & bit-29/30 mask/gather semantics (L0)
# ---------------------------------------------------------------------------


def build_union_ref(
    topk_rows: Sequence[Sequence[int]],
    counts: Sequence[int],
    cap: int = UNION_CAP,
) -> tuple[list[list[int]], list[int]]:
    """Pure-Python exact reference matching `smla_union_build2` set & bit-29/30 semantics.

    Returns `(union_rows, ulen)` where every valid entry `e` encodes:
      - `row = e & 0x1FFFFFFF`
      - bit 30 (`0x40000000`) set iff `row` is NOT in token `2p`
      - bit 29 (`0x20000000`) set iff `row` is NOT in token `2p + 1`
      - entries `[ulen[p]..cap)` are padded with `-1`.
    """
    t = len(topk_rows)
    if t % 2 != 0:
        raise ValueError(f"build_union_ref requires even T, got {t}")
    if len(counts) != t:
        raise ValueError(f"counts length {len(counts)} != T {t}")

    out: list[list[int]] = []
    ulens: list[int] = []
    for p in range(t // 2):
        r0 = topk_rows[2 * p]
        r1 = topk_rows[2 * p + 1]
        c0 = max(0, min(int(counts[2 * p]), len(r0)))
        c1 = max(0, min(int(counts[2 * p + 1]), len(r1)))
        s0: list[int] = []
        seen0: set[int] = set()
        for i in range(c0):
            k = int(r0[i])
            if k >= 0 and k not in seen0:
                if k >= (1 << 29):
                    raise ValueError(f"Physical KV row {k} exceeds 29-bit domain")
                seen0.add(k)
                s0.append(k)
        seen1: set[int] = set()
        only1: list[int] = []
        for i in range(c1):
            k = int(r1[i])
            if k >= 0 and k not in seen1:
                if k >= (1 << 29):
                    raise ValueError(f"Physical KV row {k} exceeds 29-bit domain")
                seen1.add(k)
                if k not in seen0:
                    only1.append(k)
        entries: list[int] = []
        for k in only1:
            entries.append(k | FLAG_NOT_T0)
        for k in s0:
            entries.append(k if k in seen1 else (k | FLAG_NOT_T1))
        n = min(len(entries), cap)
        row_out = entries[:n] + [-1] * (cap - n)
        out.append(row_out)
        ulens.append(n)
    return out, ulens


def simulate_2cta_decode_and_mask(
    entry: int,
    token_pos: int,
    length: int,
    cta_rank: int,
) -> tuple[int, bool]:
    """Exact bit-level simulation of patched `decode_sparse_quad` + `read_sparse_mask`.

    Returns `(gather_row, is_masked)`.
    """
    if cta_rank not in (0, 1):
        raise ValueError(f"cta_rank must be 0 or 1, got {cta_rank}")
    raw_u32 = entry & 0xFFFFFFFF
    gather_row = raw_u32 & GATHER_ROW_MASK
    cta_flag = FLAG_NOT_T0 >> cta_rank
    is_sentinel = (raw_u32 & SENTINEL_MASK31) == SENTINEL_MASK31
    is_oob = token_pos >= length
    is_other_only = (raw_u32 & cta_flag) != 0
    return gather_row, bool(is_sentinel or is_oob or is_other_only)


# ---------------------------------------------------------------------------
# FlashInfer 0.7.4 prims_ts source transformers + atomic disk cache
# ---------------------------------------------------------------------------


def _rewrite_relative_imports(src: str, package_name: str) -> str:
    """Rewrite `from .foo` / `from ..foo` imports so disk-cached modules import standalone."""
    pkg_parts = package_name.split(".")

    def _repl(match: re.Match[str]) -> str:
        dots = match.group(1)
        mod = match.group(2) or ""
        up = len(dots) - 1
        if up > len(pkg_parts):
            return match.group(0)
        base = pkg_parts[: len(pkg_parts) - up]
        target = ".".join([*base, mod]) if mod else ".".join(base)
        return f"from {target} import"

    return re.sub(
        r"^from (\.+)([A-Za-z_][A-Za-z0-9_.]*)? import\b",
        _repl,
        src,
        flags=re.MULTILINE,
    )


def _line_col_to_offset(src: str, lineno: int, col_offset: int) -> int:
    """Convert 1-based AST `(lineno, utf8_byte_col)` to a 0-based `str` char offset."""
    lines = src.splitlines(keepends=True)
    line_start = sum(len(line) for line in lines[: lineno - 1])
    line_bytes = lines[lineno - 1].encode("utf-8")
    col_chars = len(line_bytes[:col_offset].decode("utf-8"))
    return line_start + col_chars


def _extract_vote_ballot_pred(assign: ast.Assign) -> Optional[tuple[str, ast.expr]]:
    """Extract `(target_name, pred_expr)` from `<name> = Int32(cute.arch.vote_ballot_sync(<pred>))`."""
    if len(assign.targets) != 1 or not isinstance(assign.targets[0], ast.Name):
        return None
    target_name = assign.targets[0].id
    if target_name not in ("low_bits", "high_bits"):
        return None
    outer = assign.value
    if not (
        isinstance(outer, ast.Call)
        and isinstance(outer.func, ast.Name)
        and outer.func.id == "Int32"
        and len(outer.args) == 1
        and not outer.keywords
    ):
        return None
    inner = outer.args[0]
    if not (
        isinstance(inner, ast.Call)
        and isinstance(inner.func, ast.Attribute)
        and inner.func.attr == "vote_ballot_sync"
        and len(inner.args) == 1
    ):
        return None
    return target_name, inner.args[0]


def _is_cta_flag_mask_pred(node: ast.expr, var_name: str) -> bool:
    """Return True iff `node` is `((<var_name> & cta_flag) != Int32(0))`."""
    if not (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], ast.NotEq)
        and len(node.comparators) == 1
    ):
        return False
    lhs = node.left
    rhs = node.comparators[0]
    if not (
        isinstance(lhs, ast.BinOp)
        and isinstance(lhs.op, ast.BitAnd)
        and isinstance(lhs.left, ast.Name)
        and lhs.left.id == var_name
        and isinstance(lhs.right, ast.Name)
        and lhs.right.id == "cta_flag"
    ):
        return False
    return (
        isinstance(rhs, ast.Call)
        and isinstance(rhs.func, ast.Name)
        and rhs.func.id == "Int32"
        and len(rhs.args) == 1
        and isinstance(rhs.args[0], ast.Constant)
        and rhs.args[0].value == 0
    )


def _has_top_level_cta_flag_bitor(pred: ast.expr, var_name: str) -> bool:
    """Check that `((<var_name> & cta_flag) != Int32(0))` is a TOP-LEVEL `|` disjunct of `pred`."""
    stack = [pred]
    while stack:
        cur = stack.pop()
        if isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.BitOr):
            stack.append(cur.left)
            stack.append(cur.right)
        elif _is_cta_flag_mask_pred(cur, var_name):
            return True
    return False


def _find_read_sparse_mask_fn(tree: ast.AST) -> ast.FunctionDef:
    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "read_sparse_mask"
    ]
    if not matches:
        raise RuntimeError(
            "smla_prefill_union: def read_sparse_mask not found in throughput_2cta resources"
        )
    if len(matches) != 1:
        raise RuntimeError(
            f"smla_prefill_union: expected 1 read_sparse_mask definition, found {len(matches)}"
        )
    return matches[0]


def _verify_read_sparse_mask_ast(tree: ast.AST) -> None:
    """Post-condition AST check: `cta_flag` precedes `low_bits`/`high_bits` and is a top-level `|`."""
    fn = _find_read_sparse_mask_fn(tree)
    cta_idx: Optional[int] = None
    low_idx: Optional[int] = None
    high_idx: Optional[int] = None
    low_pred: Optional[ast.expr] = None
    high_pred: Optional[ast.expr] = None

    for idx, stmt in enumerate(fn.body):
        if not isinstance(stmt, ast.Assign):
            continue
        if (
            len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == "cta_flag"
        ):
            cta_idx = idx
            continue
        vb = _extract_vote_ballot_pred(stmt)
        if vb is None:
            continue
        name, pred = vb
        if name == "low_bits":
            low_idx, low_pred = idx, pred
        elif name == "high_bits":
            high_idx, high_pred = idx, pred

    if cta_idx is None or low_idx is None or high_idx is None or low_pred is None or high_pred is None:
        raise RuntimeError(
            "smla_prefill_union: transformed read_sparse_mask missing cta_flag/low_bits/high_bits"
        )
    if not (cta_idx < low_idx and cta_idx < high_idx):
        raise RuntimeError("smla_prefill_union: cta_flag must be assigned before low_bits and high_bits")
    if not _has_top_level_cta_flag_bitor(low_pred, "low"):
        raise RuntimeError(
            "smla_prefill_union: low_bits vote_ballot_sync missing top-level `| ((low & cta_flag) != Int32(0))`"
        )
    if not _has_top_level_cta_flag_bitor(high_pred, "high"):
        raise RuntimeError(
            "smla_prefill_union: high_bits vote_ballot_sync missing top-level `| ((high & cta_flag) != Int32(0))`"
        )


def transform_prims_ts_gather_source(
    src: str,
    package_name: str = "flashinfer.attention.prims_ts.kernels.mla_decode.helpers",
) -> str:
    """Transform FlashInfer 0.7.4 `gather.py` so `decode_sparse_quad` strips bits 29-30.

    Replaces `raw[j] & Int32(0x7FFFFFFF)` inside `decode_sparse_quad` with
    `raw[j] & Int32(0x1FFFFFFF)`. Idempotent if already transformed.
    """
    out = _rewrite_relative_imports(src, package_name)

    fn_re = re.compile(
        r"(def decode_sparse_quad\b[\s\S]*?)(?=\n(?:@|def |class )|\Z)"
    )
    m = fn_re.search(out)
    if m is None:
        raise RuntimeError("smla_prefill_union: def decode_sparse_quad not found in gather.py")
    fn_body = m.group(1)

    if "0x1FFFFFFF" in fn_body:
        if "0x7FFFFFFF" in fn_body:
            raise RuntimeError(
                "smla_prefill_union: decode_sparse_quad contains both 0x1FFFFFFF and 0x7FFFFFFF"
            )
        ast.parse(out)
        return out

    pat = re.compile(r"raw\[j\]\s*&\s*Int32\(\s*0x7[fF]{7}\s*\)")
    if pat.search(fn_body):
        new_fn = pat.sub("raw[j] & Int32(0x1FFFFFFF)", fn_body, count=1)
    else:
        # Fallback: replace any Int32(0x7FFFFFFF) mask inside decode_sparse_quad
        pat2 = re.compile(r"&\s*Int32\(\s*0x7[fF]{7}\s*\)")
        if not pat2.search(fn_body):
            raise RuntimeError(
                "smla_prefill_union: decode_sparse_quad does not contain expected 0x7FFFFFFF mask"
            )
        new_fn = pat2.sub("& Int32(0x1FFFFFFF)", fn_body, count=1)

    out = out[: m.start(1)] + new_fn + out[m.end(1) :]
    ast.parse(out)
    return out


def transform_prims_ts_2cta_resources_source(
    src: str,
    package_name: str = "flashinfer.attention.prims_ts.kernels.mla_decode.throughput_2cta",
) -> str:
    """Transform FlashInfer 0.7.4 `throughput_2cta/resources.py` `read_sparse_mask` via AST spans.

    Injects:
        cta_flag = Int32(0x40000000) >> cute.arch.make_warp_uniform(
            cute.arch.block_idx_in_cluster()
        )
    and appends top-level `| ((low & cta_flag) != Int32(0))` and
    `| ((high & cta_flag) != Int32(0))` to the full predicate arguments of
    `cute.arch.vote_ballot_sync(...)` (never using regex matching across nested parens).
    Idempotent if already cleanly transformed; raises if malformed.
    """
    out = _rewrite_relative_imports(src, package_name)
    tree = ast.parse(out)
    fn = _find_read_sparse_mask_fn(tree)

    has_cta_flag = any(
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == "cta_flag"
        for stmt in fn.body
    )

    low_assign: Optional[ast.Assign] = None
    high_assign: Optional[ast.Assign] = None
    low_pred: Optional[ast.expr] = None
    high_pred: Optional[ast.expr] = None
    for stmt in fn.body:
        if not isinstance(stmt, ast.Assign):
            continue
        vb = _extract_vote_ballot_pred(stmt)
        if vb is None:
            continue
        name, pred = vb
        if name == "low_bits":
            low_assign, low_pred = stmt, pred
        elif name == "high_bits":
            high_assign, high_pred = stmt, pred

    if low_assign is None or high_assign is None or low_pred is None or high_pred is None:
        raise RuntimeError(
            "smla_prefill_union: read_sparse_mask missing expected low_bits/high_bits vote_ballot_sync"
        )

    if has_cta_flag:
        # Already transformed: verify exact AST semantics (reject malformed placements!)
        _verify_read_sparse_mask_ast(tree)
        return out

    lines = out.splitlines(keepends=True)
    first_assign = low_assign if low_assign.lineno <= high_assign.lineno else high_assign
    assign_line = lines[first_assign.lineno - 1]
    body_ind = assign_line[: len(assign_line) - len(assign_line.lstrip(" \t"))]
    first_assign_start = _line_col_to_offset(out, first_assign.lineno, first_assign.col_offset)

    cta_stmt = (
        f"cta_flag = Int32(0x40000000) >> cute.arch.make_warp_uniform(\n"
        f"{body_ind}    cute.arch.block_idx_in_cluster()\n"
        f"{body_ind})\n"
        f"{body_ind}"
    )

    edits: list[tuple[int, int, str]] = [
        (first_assign_start, first_assign_start, cta_stmt),
    ]
    for pred_node, var_name in ((low_pred, "low"), (high_pred, "high")):
        assert pred_node.end_lineno is not None and pred_node.end_col_offset is not None
        p_start = _line_col_to_offset(out, pred_node.lineno, pred_node.col_offset)
        p_end = _line_col_to_offset(out, pred_node.end_lineno, pred_node.end_col_offset)
        orig_pred_src = out[p_start:p_end]
        pred_line = lines[pred_node.lineno - 1]
        pred_ind = pred_line[: len(pred_line) - len(pred_line.lstrip(" \t"))]
        new_pred_src = (
            f"({orig_pred_src})\n"
            f"{pred_ind}| (({var_name} & cta_flag) != Int32(0))"
        )
        edits.append((p_start, p_end, new_pred_src))

    # Apply edits in reverse offset order so earlier spans stay valid
    edits.sort(key=lambda item: (item[0], item[1]), reverse=True)
    for start, end, repl in edits:
        out = out[:start] + repl + out[end:]

    _verify_read_sparse_mask_ast(ast.parse(out))
    return out


def _union_cache_dir() -> Path:
    base = os.environ.get("FLASHINFER_WORKSPACE_BASE")
    if base:
        d = Path(base) / "smla_prefill_union"
    else:
        d = Path.home() / ".cache" / "smla_prefill_union"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _atomic_write_module(stem: str, source: str) -> tuple[Path, str]:
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:12]
    cache_file = _union_cache_dir() / f"{stem}_{digest}.py"
    if not cache_file.is_file():
        tmp_file = cache_file.with_suffix(f".{os.getpid()}.tmp")
        tmp_file.write_text(source, encoding="utf-8")
        os.replace(tmp_file, cache_file)
    return cache_file, digest


def _load_module_from_path(mod_name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load cached module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def discover_prims_ts_targets() -> tuple[Optional[str], Optional[str]]:
    """Auto-detect FlashInfer 0.7.4 prims_ts gather & 2-CTA resource module names."""
    canonical_gather = "flashinfer.attention.prims_ts.kernels.mla_decode.helpers.gather"
    canonical_res = "flashinfer.attention.prims_ts.kernels.mla_decode.throughput_2cta.resources"

    gather_mod_name: Optional[str] = None
    res_mod_name: Optional[str] = None

    try:
        m = importlib.import_module(canonical_gather)
        if hasattr(m, "decode_sparse_quad"):
            gather_mod_name = canonical_gather
    except Exception:  # noqa: BLE001
        pass

    try:
        m = importlib.import_module(canonical_res)
        src = inspect.getsource(m)
        if "def read_sparse_mask(" in src:
            res_mod_name = canonical_res
    except Exception:  # noqa: BLE001
        pass

    if gather_mod_name and res_mod_name:
        return gather_mod_name, res_mod_name

    # Fallback: scan installed flashinfer.attention.prims_ts tree for renamed modules.
    try:
        pkg = importlib.import_module("flashinfer.attention.prims_ts")
        pkg_root = Path(inspect.getsourcefile(pkg) or pkg.__file__).resolve().parent
    except Exception:  # noqa: BLE001
        return gather_mod_name, res_mod_name

    res_candidates: list[tuple[int, str]] = []
    for py_file in sorted(pkg_root.rglob("*.py")):
        try:
            text = py_file.read_text(encoding="utf-8")
        except OSError:
            continue
        rel = py_file.relative_to(pkg_root).with_suffix("")
        dotted = "flashinfer.attention.prims_ts." + ".".join(rel.parts)
        if gather_mod_name is None and "def decode_sparse_quad(" in text:
            gather_mod_name = dotted
        if res_mod_name is None and "def read_sparse_mask(" in text:
            # Prefer 2cta / throughput resource module over any other match
            priority = 0 if ("2cta" in dotted.lower() or "throughput" in dotted.lower()) else 1
            res_candidates.append((priority, dotted))

    if res_mod_name is None and res_candidates:
        res_candidates.sort()
        res_mod_name = res_candidates[0][1]

    return gather_mod_name, res_mod_name


def ensure_prims_ts_union_patched() -> bool:
    """Patch FlashInfer 0.7.4 `prims_ts` for 2-token union bit-29/30 masking (idempotent).

    Writes transformed modules atomically to disk so CuTeDSL `inspect.getsource()` sees the
    patched source, binds `decode_sparse_quad` and `read_sparse_mask`, and salts
    `flashinfer.attention.prims_ts._compile_cache` so stale unpatched cubins are never loaded.
    Returns `True` on success, or logs a clear warning and returns `False` on fallback.
    """
    with _PATCH_LOCK:
        if _PRIMS_TS_PATCH_STATE["attempted"]:
            return bool(_PRIMS_TS_PATCH_STATE["ok"])
        _PRIMS_TS_PATCH_STATE["attempted"] = True

        try:
            gather_name, res_name = discover_prims_ts_targets()
            if not gather_name or not res_name:
                reason = (
                    f"could not locate FlashInfer prims_ts union targets "
                    f"(gather={gather_name}, res_2cta={res_name})"
                )
                _PRIMS_TS_PATCH_STATE["reason"] = reason
                logger.warning(
                    "smla_prefill_union: %s; falling back to stock per-token kernel",
                    reason,
                )
                return False

            gather_mod = importlib.import_module(gather_name)
            res_mod = importlib.import_module(res_name)

            gather_path = Path(inspect.getsourcefile(gather_mod) or gather_mod.__file__).resolve()
            res_path = Path(inspect.getsourcefile(res_mod) or res_mod.__file__).resolve()

            gather_pkg = gather_name.rsplit(".", 1)[0]
            res_pkg = res_name.rsplit(".", 1)[0]

            gather_patched_src = transform_prims_ts_gather_source(
                gather_path.read_text(encoding="utf-8"),
                package_name=gather_pkg,
            )
            res_patched_src = transform_prims_ts_2cta_resources_source(
                res_path.read_text(encoding="utf-8"),
                package_name=res_pkg,
            )

            gather_file, g_dig = _atomic_write_module("smla_union_prims_ts_gather", gather_patched_src)
            res_file, r_dig = _atomic_write_module("smla_union_prims_ts_2cta_resources", res_patched_src)

            patched_gather_mod = _load_module_from_path(
                f"_smla_union_prims_ts_gather_{g_dig}", gather_file
            )
            patched_res_mod = _load_module_from_path(
                f"_smla_union_prims_ts_2cta_res_{r_dig}", res_file
            )

            # 1. Bind decode_sparse_quad onto FlashInfer's gather module (and any loaded
            #    prims_ts submodules that imported it by value).
            if not hasattr(patched_gather_mod, "decode_sparse_quad"):
                raise RuntimeError("Patched gather module missing decode_sparse_quad")
            orig_decode = getattr(gather_mod, "decode_sparse_quad", None)
            new_decode = patched_gather_mod.decode_sparse_quad
            gather_mod.decode_sparse_quad = new_decode
            if orig_decode is not None:
                for mod_name, mod in list(sys.modules.items()):
                    if (
                        mod is not None
                        and mod_name.startswith("flashinfer.attention.prims_ts")
                        and getattr(mod, "decode_sparse_quad", None) is orig_decode
                    ):
                        setattr(mod, "decode_sparse_quad", new_decode)

            # 2. Bind read_sparse_mask onto the owning class in throughput_2cta resources
            #    (and refresh any class-level registry dicts holding the old descriptor).
            bound_classes: list[str] = []
            for attr_name, obj in vars(res_mod).items():
                if isinstance(obj, type) and "read_sparse_mask" in obj.__dict__:
                    patched_cls = getattr(patched_res_mod, attr_name, None)
                    if patched_cls is None or "read_sparse_mask" not in patched_cls.__dict__:
                        raise RuntimeError(
                            f"Patched resources module missing {attr_name}.read_sparse_mask"
                        )
                    orig_attr = obj.__dict__["read_sparse_mask"]
                    new_attr = patched_cls.__dict__["read_sparse_mask"]
                    setattr(obj, "read_sparse_mask", new_attr)
                    for cls_key, cls_val in list(obj.__dict__.items()):
                        if cls_key == "read_sparse_mask":
                            continue
                        if isinstance(cls_val, dict):
                            for k, v in list(cls_val.items()):
                                if v is orig_attr:
                                    cls_val[k] = new_attr
                    bound_classes.append(attr_name)

            if not bound_classes:
                raise RuntimeError(
                    f"No class defining read_sparse_mask found in {res_name}"
                )

            # 3. Salt FlashInfer prims_ts persistent compile cache so stale unpatched
            #    cubins from disk can NEVER be loaded for 2-CTA union plans!
            salt = f"smla_prefill_union_{g_dig}_{r_dig}"
            try:
                cc_mod = importlib.import_module("flashinfer.attention.prims_ts._compile_cache")
                if hasattr(cc_mod, "_kernel_source_files"):
                    orig_files_fn = cc_mod._kernel_source_files
                    if not getattr(orig_files_fn, "_smla_union_wrapped", False):
                        extra_files = (str(gather_file), str(res_file))

                        @functools.cache
                        def _wrapped_kernel_source_files() -> tuple[str, ...]:
                            return tuple(orig_files_fn()) + extra_files

                        _wrapped_kernel_source_files._smla_union_wrapped = True  # type: ignore[attr-defined]
                        cc_mod._kernel_source_files = _wrapped_kernel_source_files
                if hasattr(cc_mod, "build_and_load_attention_kernel"):
                    orig_build = cc_mod.build_and_load_attention_kernel
                    if not getattr(orig_build, "_smla_union_wrapped", False):

                        def _wrapped_build(
                            family: str,
                            kind: str,
                            spec: object,
                            options: str,
                            compile_fn: Callable[[], Any],
                            *,
                            extra: tuple = (),
                        ) -> Any:
                            return orig_build(
                                family,
                                kind,
                                spec,
                                options,
                                compile_fn,
                                extra=(*extra, salt),
                            )

                        _wrapped_build._smla_union_wrapped = True  # type: ignore[attr-defined]
                        cc_mod.build_and_load_attention_kernel = _wrapped_build
                        # Also rebind modules (e.g. mla_decode) that imported it by value
                        for mod_name, mod in list(sys.modules.items()):
                            if (
                                mod is not None
                                and mod_name.startswith("flashinfer.attention.prims_ts")
                                and getattr(mod, "build_and_load_attention_kernel", None) is orig_build
                            ):
                                setattr(mod, "build_and_load_attention_kernel", _wrapped_build)
            except Exception as cc_exc:  # noqa: BLE001
                logger.warning(
                    "smla_prefill_union: could not salt prims_ts _compile_cache (%s); continuing",
                    cc_exc,
                )

            _PRIMS_TS_PATCH_STATE.update(
                {
                    "ok": True,
                    "reason": None,
                    "digest": salt,
                    "cache_files": (str(gather_file), str(res_file)),
                }
            )
            logger.info(
                "smla_prefill_union: patched FlashInfer prims_ts "
                "(gather=%s, res=%s classes=%s, cache_salt=%s)",
                gather_name,
                res_name,
                ",".join(bound_classes),
                salt,
            )
            return True
        except Exception as exc:  # noqa: BLE001
            _PRIMS_TS_PATCH_STATE["reason"] = str(exc)
            logger.warning(
                "smla_prefill_union: failed to patch FlashInfer prims_ts (%s); "
                "falling back to stock per-token kernel",
                exc,
            )
            return False


# ---------------------------------------------------------------------------
# TVM-FFI C++17 union builder (zero cupy, MAX_JOBS=8) + PyTorch fallback
# ---------------------------------------------------------------------------


@functools.cache
def _get_union_tvm_module() -> Any:
    """JIT-compile `smla_prefill_union_build.cu` via FlashInfer's TVM-FFI toolchain (`MAX_JOBS=8`)."""
    os.environ.setdefault("MAX_JOBS", "8")
    os.environ.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", "8")

    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    if not _CSRC.is_file():
        raise FileNotFoundError(f"smla_prefill_union_build CUDA source not found at {_CSRC}")

    digest = hashlib.sha256(_CSRC.read_bytes()).hexdigest()[:10]
    nvcc_flags = list(current_compilation_context.get_nvcc_flags_list())
    if not any("-std=" in f for f in nvcc_flags):
        nvcc_flags.append("-std=c++17")

    spec = gen_jit_spec(
        f"smla_prefill_union_build_{digest}",
        [_CSRC],
        extra_cuda_cflags=nvcc_flags,
        extra_include_paths=[str(jit_env.FLASHINFER_CSRC_DIR), str(_CSRC.parent)],
    )
    return spec.build_and_load()


def build_union_torch(
    topk: "torch.Tensor",
    counts: "torch.Tensor",
    cap: int = UNION_CAP,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Vectorized pure-PyTorch union builder (CPU/GPU fallback; identical bit-29/30 flags)."""
    assert torch is not None
    T, K = topk.shape
    assert T % 2 == 0, f"T must be even, got {T}"
    dev = topk.device
    P = T // 2
    if P == 0:
        return (
            torch.empty((0, cap), dtype=torch.int32, device=dev),
            torch.empty((0,), dtype=torch.int32, device=dev),
        )
    big = 1 << 62
    counts_i32 = counts.to(dtype=torch.int32, device=dev)
    pos = torch.arange(K, device=dev, dtype=torch.int32)
    valid = (topk >= 0) & (pos[None, :] < counts_i32.view(-1, 1))
    src = (torch.arange(T, device=dev, dtype=torch.int64) & 1).view(-1, 1)
    key = torch.where(valid, topk.to(torch.int64) * 2 + src, torch.full_like(src, big))
    key = key.view(P, 2 * K)
    key, _ = torch.sort(key, dim=1)
    live = key < big
    slot = key >> 1
    s = key & 1
    same = live[:, 1:] & live[:, :-1] & (slot[:, 1:] == slot[:, :-1])
    prev_same = torch.zeros_like(live)
    prev_same[:, 1:] = same
    next_same = torch.zeros_like(live)
    next_same[:, :-1] = same
    first = live & ~prev_same
    in0 = (s == 0) | next_same
    in1 = (s == 1) | next_same
    entry = (
        slot
        | ((~in0).to(torch.int64) << 30)
        | ((~in1).to(torch.int64) << 29)
    ).to(torch.int32)
    idx = torch.cumsum(first.to(torch.int32), dim=1) - 1
    ulen = first.sum(dim=1, dtype=torch.int32).clamp(max=cap)
    out = torch.full((P, cap + 1), -1, dtype=torch.int32, device=dev)
    tgt = torch.where(
        first & (idx < cap),
        idx.to(torch.int64),
        torch.full_like(idx, cap, dtype=torch.int64),
    )
    out.scatter_(1, tgt, entry)
    return out[:, :cap].contiguous(), ulen


def build_union_cuda2(
    topk: "torch.Tensor",
    counts: "torch.Tensor",
    cap: int = UNION_CAP,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Build 2-token union index lists using TVM-FFI C++17 `smla_union_build2` (fallback to torch)."""
    assert torch is not None
    T, K = topk.shape
    assert T % 2 == 0, f"T must be even, got {T}"
    topk_c = topk if (topk.dtype == torch.int32 and topk.is_contiguous()) else topk.to(torch.int32).contiguous()
    counts_c = (
        counts
        if (counts.dtype == torch.int32 and counts.is_contiguous())
        else counts.to(torch.int32).contiguous()
    )
    P = T // 2
    if not topk_c.is_cuda or K > MAX_KERNEL_TOPK:
        return build_union_torch(topk_c, counts_c, cap=cap)

    out = torch.empty((P, cap), dtype=torch.int32, device=topk_c.device)
    ulen = torch.empty((P,), dtype=torch.int32, device=topk_c.device)
    if P == 0:
        return out, ulen

    try:
        mod = _get_union_tvm_module()
        mod.smla_union_build2(topk_c, counts_c, out, ulen)
        return out, ulen
    except Exception as exc:  # noqa: BLE001
        _log_once(
            ("union_tvm_fallback", str(exc)),
            logging.WARNING,
            "smla_prefill_union: TVM-FFI smla_union_build2 unavailable (%s); using torch fallback",
            exc,
        )
        return build_union_torch(topk_c, counts_c, cap=cap)


# ---------------------------------------------------------------------------
# UnionSparseMLA planner/runner (heads=128, max_topk=4096, 2-CTA tcgen05)
# ---------------------------------------------------------------------------


def bump_step() -> None:
    _VERSIONS[0] += 1


def bump_topk_version() -> None:
    _VERSIONS[1] += 1


class UnionSparseMLA:
    """Planned 2-token 128-head 2-CTA FlashInfer `prims_ts` sparse MLA runner."""

    def __init__(
        self,
        device: "torch.device",
        cap: int = UNION_CAP,
        max_pairs: Optional[int] = None,
    ) -> None:
        assert torch is not None
        if not ensure_prims_ts_union_patched():
            raise RuntimeError(
                f"FlashInfer prims_ts union patch unavailable: {_PRIMS_TS_PATCH_STATE['reason']}"
            )

        from flashinfer.attention.prims_ts import (
            BatchSparseMLADecodePagedTSWrapper,
            get_prims_ts_sparse_mla_decode_workspace_size,
        )

        if device.index is None:
            device = torch.device(device.type, torch.cuda.current_device())

        self.device = device
        self.cap = int(cap)
        self.max_pairs = get_max_pairs() if max_pairs is None else int(max_pairs)
        self.buckets = compute_pair_buckets(self.max_pairs)
        self.builds = 0
        self.reuses = 0

        # Union-list cache state (holds strong refs to key tensors so id/ptr cannot alias)
        self._cache_meta_key: Any = None
        self._cache_refs: tuple[Any, ...] = ()
        self._cache_lists: list[tuple["torch.Tensor", "torch.Tensor"]] = []

        plan_kwargs = dict(
            max_topk=self.cap,
            max_q_len=1,
            packed_query=True,
            q_dtype=torch.float8_e4m3fn,
            qk_rope_head_dim=D_ROPE,
            kv_cache_format="native",
            return_lse=False,
        )
        ws_size = max(
            get_prims_ts_sparse_mla_decode_workspace_size(
                device, rows, UNION_HEADS, **plan_kwargs
            )
            for rows in self.buckets
        )
        self.workspace = torch.empty(ws_size, dtype=torch.uint8, device=device)
        self.plans: dict[int, tuple[Any, "torch.Tensor"]] = {}
        for rows in self.buckets:
            wrapper = BatchSparseMLADecodePagedTSWrapper(self.workspace)
            wrapper.plan(device, rows, UNION_HEADS, **plan_kwargs)
            qo = torch.arange(rows + 1, dtype=torch.int32, device=device)
            self.plans[rows] = (wrapper, qo)

        # Warm-compile the TVM-FFI union builder eagerly before serving/capture
        try:
            _get_union_tvm_module()
        except Exception as exc:  # noqa: BLE001
            _log_once(
                ("union_eager_build", str(exc)),
                logging.WARNING,
                "smla_prefill_union: eager TVM-FFI union builder compile skipped (%s)",
                exc,
            )

    def invalidate_cache(self) -> None:
        self._cache_meta_key = None
        self._cache_refs = ()
        self._cache_lists = []

    def union_of(
        self, topk: "torch.Tensor", counts: "torch.Tensor"
    ) -> tuple["torch.Tensor", "torch.Tensor"]:
        return build_union_cuda2(topk, counts, cap=self.cap)

    def run_pairs(
        self,
        q2: "torch.Tensor",
        kv_rows: "torch.Tensor",
        union: "torch.Tensor",
        ulen: "torch.Tensor",
        softmax_scale: float,
        output_scale: float,
        out2: "torch.Tensor",
    ) -> None:
        """Run 2-CTA H=128 sparse MLA on `q2 [P, 128, 576]` FP8 -> `out2 [P, 128, 512]` BF16."""
        P = int(q2.shape[0])
        top = self.buckets[-1]
        for start in range(0, P, top):
            end = min(P, start + top)
            n = end - start
            capacity = self.buckets[bisect.bisect_left(self.buckets, n)]
            wrapper, qo = self.plans[capacity]
            if n < capacity:
                qo = qo.clamp(max=n)
            wrapper.run(
                q2[start:end],
                kv_rows,
                union[start:end],
                ulen[start:end],
                qo_indptr=qo,
                softmax_scale=softmax_scale,
                output_scale=output_scale,
                out=out2[start:end],
                lse=None,
                validate=False,
            )

    def run(
        self,
        q: "torch.Tensor",
        kv_rows: "torch.Tensor",
        topk: "torch.Tensor",
        counts: "torch.Tensor",
        softmax_scale: float,
        output_scale: float,
        out: "torch.Tensor",
        odd_tail_fn: Optional[Callable[[int, int], None]] = None,
        cache_key: Any = None,
        cache_refs: tuple[Any, ...] = (),
    ) -> "torch.Tensor":
        """Run 2-token union sparse MLA on `q [T, 64, 576]` FP8 -> `out [T, 64, 512]` BF16.

        If `T` is odd, routes the trailing `[T - 1, T)` token through `odd_tail_fn(Te, T)`.
        """
        T, H, D = q.shape
        assert H == REQUIRED_HEADS, f"Expected H={REQUIRED_HEADS}, got {H}"
        Te = T - (T & 1)
        step = 2 * self.buckets[-1]

        full_key = (
            _VERSIONS[0],
            _VERSIONS[1],
            T,
            int(topk.shape[1]),
            cache_key,
        )
        refs_match = (
            cache_key is not None
            and full_key == self._cache_meta_key
            and len(cache_refs) == len(self._cache_refs)
            and all(a is b for a, b in zip(cache_refs, self._cache_refs))
        )

        if refs_match:
            self.reuses += 1
        else:
            self.invalidate_cache()
            lists = [
                self.union_of(
                    topk[s0 : min(Te, s0 + step)],
                    counts[s0 : min(Te, s0 + step)],
                )
                for s0 in range(0, Te, step)
            ]
            if cache_key is not None:
                self._cache_meta_key = full_key
                self._cache_refs = tuple(cache_refs)
                self._cache_lists = lists
            else:
                self._cache_lists = lists
            self.builds += 1

        q_contig = q if q.is_contiguous() else q.contiguous()
        for ci, s0 in enumerate(range(0, Te, step)):
            e0 = min(Te, s0 + step)
            union, ulen = self._cache_lists[ci]
            pairs = (e0 - s0) // 2
            self.run_pairs(
                q_contig[s0:e0].view(pairs, UNION_HEADS, D),
                kv_rows,
                union,
                ulen,
                softmax_scale,
                output_scale,
                out[s0:e0].view(pairs, UNION_HEADS, out.shape[-1]),
            )

        if T & 1:
            if odd_tail_fn is None:
                raise RuntimeError("Odd T requires odd_tail_fn fallback to per-token kernel")
            odd_tail_fn(Te, T)
            _STATS["odd_tails"] += 1

        return out


def get_union_sparse_mla(
    device: "torch.device",
    *,
    cap: int = UNION_CAP,
    max_pairs: Optional[int] = None,
) -> UnionSparseMLA:
    assert torch is not None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    mp = get_max_pairs() if max_pairs is None else int(max_pairs)
    key = (device.type, dev_idx, int(cap), mp)
    inst = _INSTANCES.get(key)
    if inst is None:
        inst = UnionSparseMLA(torch.device(device.type, dev_idx), cap=cap, max_pairs=mp)
        _INSTANCES[key] = inst
    return inst


# ---------------------------------------------------------------------------
# SGLang DeepseekSparseAttnBackend hooks (env-gated, zero-conflict)
# ---------------------------------------------------------------------------


def prepare_for_backend(backend: Any, model_runner: Any) -> None:
    """Hook called at the end of `DeepseekSparseAttnBackend.__init__`."""
    del model_runner
    backend._smla_prefill_union_enabled = False
    if not is_enabled():
        return
    if getattr(backend, "dsa_kv_nvfp4", False):
        logger.info(
            "smla_prefill_union: disabled (nvfp4_ds_mla KV cache is unsupported; FP8 KV required)"
        )
        return
    if (
        getattr(backend, "num_q_heads", 0) != REQUIRED_HEADS
        or getattr(backend, "kv_lora_rank", 0) != D_NOPE
        or getattr(backend, "qk_rope_head_dim", 0) != D_ROPE
        or getattr(backend, "kv_cache_dim", 0) != D_QK
    ):
        logger.info(
            "smla_prefill_union: disabled (shape mismatch: heads=%s, kv_lora=%s, rope=%s, kv_dim=%s)",
            getattr(backend, "num_q_heads", None),
            getattr(backend, "kv_lora_rank", None),
            getattr(backend, "qk_rope_head_dim", None),
            getattr(backend, "kv_cache_dim", None),
        )
        return
    if getattr(backend, "attn_dcp_size", 1) > 1 or getattr(backend, "dsa_shards_index_k", False):
        logger.info("smla_prefill_union: disabled (DCP active)")
        return
    if getattr(backend, "hisparse_coordinator", None) is not None:
        logger.info("smla_prefill_union: disabled (HiSparse active)")
        return
    cap = getattr(backend, "device_capability", None)
    if cap is not None and tuple(cap) not in SUPPORTED_CAPABILITIES:
        logger.info("smla_prefill_union: disabled (unsupported SM capability %s)", cap)
        return

    try:
        dev = getattr(backend, "device", None)
        if torch is not None:
            dev_obj = torch.device(dev) if dev is not None else torch.device("cuda")
            get_union_sparse_mla(dev_obj)
        backend._smla_prefill_union_enabled = True
        logger.info(
            "smla_prefill_union: enabled (min_tokens=%d, max_pairs=%d, buckets=%s)",
            get_min_tokens(),
            get_max_pairs(),
            compute_pair_buckets(get_max_pairs()),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "smla_prefill_union: eager prepare failed (%s); falling back to stock prefill kernel",
            exc,
        )
        backend._smla_prefill_union_enabled = False


def try_smla_prefill_union_forward(
    *,
    backend: Any,
    q_all: Any,
    kv_cache: Any,
    page_table_1: Any,
    seq_lens: Any,
    metadata: Any,
    forward_batch: Any,
    layer: Any,
    k_scale: float,
    bmm1_scale: float,
    sparse_mla_top_k: int,
    sparse_mla_top_k_lens: Any,
    shared_topk_indices: Any,
    is_prefill: bool,
    dcp_active: bool,
    use_prims_ts: bool,
    row_plan: Any,
    restore_live_rows: Callable[[Any, Any], Any],
) -> Optional[Any]:
    """Prefill hook called in `DeepseekSparseAttnBackend._forward_trtllm`.

    Returns BF16 `[T, 64, 512]` output when engaged, or `None` to fall straight through
    to the stock `_forward_prims_ts` / `trtllm-gen` path.
    """
    if not getattr(backend, "_smla_prefill_union_enabled", False):
        return None

    fm = getattr(forward_batch, "forward_mode", None)
    is_verify = bool(fm is not None and callable(getattr(fm, "is_target_verify", None)) and fm.is_target_verify())
    is_draft = bool(fm is not None and callable(getattr(fm, "is_draft_extend_v2", None)) and fm.is_draft_extend_v2())

    batch_size, num_heads, head_dim = (
        int(q_all.shape[0]),
        int(q_all.shape[1]),
        int(q_all.shape[2]),
    )
    reason = check_smla_union_eligibility(
        is_prefill=is_prefill,
        is_target_verify=is_verify,
        is_draft_extend=is_draft,
        dcp_active=dcp_active,
        hisparse_enabled=getattr(backend, "hisparse_coordinator", None) is not None,
        dsa_kv_nvfp4=bool(getattr(backend, "dsa_kv_nvfp4", False)),
        q_dtype_name=str(q_all.dtype).replace("torch.", ""),
        batch_size=batch_size,
        num_heads=num_heads,
        head_dim=head_dim,
        kv_lora_rank=int(getattr(backend, "kv_lora_rank", 0)),
        qk_rope_head_dim=int(getattr(backend, "qk_rope_head_dim", 0)),
        kv_cache_dim=int(getattr(backend, "kv_cache_dim", 0)),
        k_scale=float(k_scale),
        topk_width=int(page_table_1.shape[1]),
        q_pad_rows=int(getattr(row_plan, "q_pad_rows", 0)),
        device_capability=getattr(backend, "device_capability", None),
    )
    if reason is not None:
        return None

    try:
        union = get_union_sparse_mla(q_all.device)
    except Exception as exc:  # noqa: BLE001
        _log_once(
            ("union_runtime_err", str(exc)),
            logging.WARNING,
            "smla_prefill_union: unavailable at runtime (%s); falling back",
            exc,
        )
        return None

    kv_rows = kv_cache.view(torch.float8_e4m3fn).view(-1, head_dim)
    lengths = metadata.cache_seqlens_int32 if seq_lens is None else seq_lens
    lengths = lengths[:batch_size]
    valid_counts = torch.clamp(lengths, max=int(page_table_1.shape[1])).to(torch.int32)
    out = q_all.new_empty((batch_size, num_heads, D_NOPE), dtype=torch.bfloat16)

    def _odd_tail(lo: int, hi: int) -> None:
        if use_prims_ts and getattr(backend, "_prims_ts", None) is not None:
            o_tail, _ = backend._prims_ts.forward(
                q=q_all[lo:hi],
                kv_cache=kv_cache,
                indices=page_table_1[lo:hi],
                lengths=valid_counts[lo:hi],
                sm_scale=layer.scaling,
                kv_scale=k_scale,
            )
            out[lo:hi].copy_(o_tail)
            return

        import flashinfer.decode
        from sglang.srt.environ import envs

        tail_n = hi - lo
        q_tail = q_all[lo:hi].contiguous().view(tail_n, 1, num_heads, head_dim)
        kv_4d = kv_cache.view(-1, 1, backend.physical_page_size, backend.kv_cache_dim)
        bt_tail = page_table_1[lo:hi].unsqueeze(1)
        sl_tail = lengths[lo:hi]
        mc_buf = backend._multi_ctas_kv_counter_for(tail_n)
        o_tail = flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
            query=q_tail,
            kv_cache=kv_4d,
            workspace_buffer=backend.workspace_buffer,
            qk_nope_head_dim=backend.qk_nope_head_dim,
            kv_lora_rank=backend.kv_lora_rank,
            qk_rope_head_dim=backend.qk_rope_head_dim,
            block_tables=bt_tail,
            seq_lens=sl_tail,
            max_seq_len=metadata.max_seq_len_k,
            sparse_mla_top_k=sparse_mla_top_k,
            bmm1_scale=bmm1_scale,
            backend="trtllm-gen",
            skip_softmax_threshold_scale_factor=envs.SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR.get(),
            sparse_mla_top_k_lens=(
                None if sparse_mla_top_k_lens is None else sparse_mla_top_k_lens[lo:hi]
            ),
            multi_ctas_kv_counter_buffer=mc_buf,
        )
        out[lo:hi].copy_(o_tail.view(tail_n, num_heads, D_NOPE))

    # Cache union lists across layers that share the exact same indexer step
    # (strong refs to metadata & shared_topk_indices prevent pointer aliasing).
    is_capturing = bool(
        torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    )
    if shared_topk_indices is not None and not is_capturing:
        c_key = (
            getattr(shared_topk_indices, "_version", -1),
            int(kv_cache.stride(0)),
            int(getattr(backend, "physical_page_size", 1)),
            int(page_table_1.shape[1]),
        )
        c_refs = (metadata, shared_topk_indices)
    else:
        c_key = None
        c_refs = ()

    union.run(
        q_all,
        kv_rows,
        page_table_1,
        valid_counts,
        softmax_scale=float(layer.scaling) * float(k_scale),
        output_scale=float(k_scale),
        out=out,
        odd_tail_fn=_odd_tail,
        cache_key=c_key,
        cache_refs=c_refs,
    )

    _STATS["calls"] += 1
    _STATS["tokens"] += batch_size
    if _STATS["calls"] == 1 or _STATS["calls"] % 20000 == 0:
        logger.info(
            "smla_prefill_union: engaged (calls=%d tokens=%d odd_tails=%d "
            "this_T=%d union_builds=%d union_reuses=%d)",
            _STATS["calls"],
            _STATS["tokens"],
            _STATS["odd_tails"],
            batch_size,
            union.builds,
            union.reuses,
        )
    return restore_live_rows(out, row_plan)
