"""Model-agnostic dynamic answer-reserve thinking budget & periodic loop guard.

Unlike ``--enable-strict-thinking`` (which attaches a ``ReasonerGrammarObject`` to
every unconstrained request so ``facts.edits_logits`` and ``needs_host_tree`` stay
``True`` on every speculative verify step) or ``CustomLogitProcessor`` (which
truncates speculative commits when uncommitted IDs are not supported),
``ThinkGuard`` evaluates bounded O(1) tail checks on CPU inside
``SchedulerBatchResultProcessor._maybe_update_reasoning_tokens`` after real token
commits.

On normal decode and speculative verify steps (while no request in the batch has
armed a force-close), ``SamplingFacts.think_guard`` is ``False``, no permanent
grammar or logit processor is attached, and speculative fast paths (such as
in-graph folded acceptance, post-verify graphs, and sharded verify) remain
eligible. Only on the 1-2 step(s) required to emit ``think_end_ids`` does
``SamplingFacts.think_guard`` turn ``True``, synchronizing with in-flight overlap
tokens via ``sampling_barrier()`` (or scheduler sync on barrier-less steps) and
forcing ``think_end_ids`` in ``SamplingPipeline`` right before ``_sanitize_stage``.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from sglang.srt.environ import envs, is_env_read_frozen
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.token_sequence_matcher import TokenSequenceMatcher

logger = logging.getLogger(__name__)

# Common newline token IDs across DeepSeek-V4/R1 (201) and Qwen/GLM/Llama (198, 13).
DEFAULT_NEWLINE_TOKEN_IDS: Tuple[int, ...] = (201, 198, 13)


@dataclass(frozen=True)
class ThinkGuardConfig:
    enabled: bool = False
    budget_enabled: bool = True
    answer_reserve_ratio: float = 0.25
    min_answer_tokens: int = 512
    # 0 means no fixed ceiling beyond dynamic answer reserve; honors SGLANG_MAX_THINK_TOKENS >= 0.
    hard_max_think_tokens: int = 0
    global_max_think_tokens: int = -1
    newline_snap_margin: int = 32
    loop_enabled: bool = True
    single_tok_min_count: int = 32
    short_pat_min_count: int = 6
    med_pat_min_count: int = 4
    long_pat_min_count: int = 3
    max_pattern_len: int = 64
    tail_scan_window: int = 256
    ngram_window: int = 128
    ngram_size: int = 4
    ngram_max_unique_ratio: float = 0.25
    max_info_logs: int = 32

    @classmethod
    def from_envs(cls) -> ThinkGuardConfig:
        return cls(
            enabled=bool(envs.SGLANG_THINK_GUARD_ENABLE.get()),
            budget_enabled=bool(envs.SGLANG_THINK_BUDGET_ENABLE.get()),
            answer_reserve_ratio=max(
                0.0,
                min(0.90, float(envs.SGLANG_THINK_ANSWER_RESERVE_RATIO.get())),
            ),
            min_answer_tokens=max(0, int(envs.SGLANG_THINK_MIN_ANSWER_TOKENS.get())),
            hard_max_think_tokens=max(0, int(envs.SGLANG_THINK_MAX_TOKENS.get())),
            global_max_think_tokens=int(envs.SGLANG_MAX_THINK_TOKENS.get()),
            newline_snap_margin=max(
                0, int(envs.SGLANG_THINK_NEWLINE_SNAP_MARGIN.get())
            ),
            loop_enabled=bool(envs.SGLANG_THINK_LOOP_ENABLE.get()),
            single_tok_min_count=max(
                8, int(envs.SGLANG_THINK_LOOP_SINGLE_MIN_COUNT.get())
            ),
            short_pat_min_count=max(
                3, int(envs.SGLANG_THINK_LOOP_SHORT_MIN_COUNT.get())
            ),
            med_pat_min_count=max(3, int(envs.SGLANG_THINK_LOOP_MED_MIN_COUNT.get())),
            long_pat_min_count=max(3, int(envs.SGLANG_THINK_LOOP_LONG_MIN_COUNT.get())),
            max_pattern_len=max(8, int(envs.SGLANG_THINK_LOOP_MAX_PAT.get())),
            tail_scan_window=max(64, int(envs.SGLANG_THINK_TAIL_WINDOW.get())),
            ngram_window=max(64, int(envs.SGLANG_THINK_LOOP_4GRAM_WINDOW.get())),
            ngram_size=4,
            ngram_max_unique_ratio=max(
                0.0,
                min(
                    0.50,
                    float(envs.SGLANG_THINK_LOOP_4GRAM_MAX_UNIQUE_RATIO.get()),
                ),
            ),
            max_info_logs=max(0, int(envs.SGLANG_THINK_GUARD_MAX_LOGS.get())),
        )


_ENV_WATCH_KEYS: Tuple[str, ...] = (
    "SGLANG_THINK_GUARD_ENABLE",
    "SGLANG_THINK_BUDGET_ENABLE",
    "SGLANG_THINK_ANSWER_RESERVE_RATIO",
    "SGLANG_THINK_MIN_ANSWER_TOKENS",
    "SGLANG_THINK_MAX_TOKENS",
    "SGLANG_MAX_THINK_TOKENS",
    "SGLANG_THINK_NEWLINE_SNAP_MARGIN",
    "SGLANG_THINK_LOOP_ENABLE",
    "SGLANG_THINK_LOOP_SINGLE_MIN_COUNT",
    "SGLANG_THINK_LOOP_SHORT_MIN_COUNT",
    "SGLANG_THINK_LOOP_MED_MIN_COUNT",
    "SGLANG_THINK_LOOP_LONG_MIN_COUNT",
    "SGLANG_THINK_LOOP_MAX_PAT",
    "SGLANG_THINK_TAIL_WINDOW",
    "SGLANG_THINK_LOOP_4GRAM_WINDOW",
    "SGLANG_THINK_LOOP_4GRAM_MAX_UNIQUE_RATIO",
    "SGLANG_THINK_GUARD_MAX_LOGS",
)

_CACHED_CFG: Optional[ThinkGuardConfig] = None
_CACHED_ENV_KEY: Optional[Tuple[Optional[str], ...]] = None
_WARNED_UNSUPPORTED_SPEC: bool = False

_STATS: Dict[str, int] = {
    "armed_total": 0,
    "armed_budget": 0,
    "armed_loop": 0,
    "forced_verify_steps": 0,
    "forced_decode_steps": 0,
    "cancelled_by_overlap_natural_close": 0,
    "retract_resets": 0,
}


def _is_log_rank_zero() -> bool:
    try:
        return get_parallel().tp_rank == 0
    except Exception:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank() == 0
        return True


def get_think_guard_config() -> ThinkGuardConfig:
    global _CACHED_CFG, _CACHED_ENV_KEY
    if _CACHED_CFG is not None and is_env_read_frozen("SGLANG_THINK_GUARD_ENABLE"):
        return _CACHED_CFG
    key = tuple(os.environ.get(k) for k in _ENV_WATCH_KEYS)
    if _CACHED_CFG is None or key != _CACHED_ENV_KEY:
        _CACHED_CFG = ThinkGuardConfig.from_envs()
        _CACHED_ENV_KEY = key
    return _CACHED_CFG


def get_think_guard_stats() -> Dict[str, int]:
    return dict(_STATS)


def reset_think_guard_stats() -> None:
    global _WARNED_UNSUPPORTED_SPEC
    for k in _STATS:
        _STATS[k] = 0
    _WARNED_UNSUPPORTED_SPEC = False


def compute_effective_think_budget(
    sampling_params: Any,
    cfg: Optional[ThinkGuardConfig] = None,
) -> Optional[int]:
    """Compute the maximum ``<think>`` token budget for a request.

    Priority:
      1. Explicit integer ``thinking_budget`` (or ``max_thinking_tokens``) in
         ``sampling_params.custom_params`` (>= 0), clamped against any
         operator-configured server hard caps (``SGLANG_MAX_THINK_TOKENS`` >= 0
         and/or ``SGLANG_THINK_MAX_TOKENS`` > 0).
      2. Dynamic answer-reserve budget derived from ``sampling_params.max_new_tokens``,
         similarly capped by the server hard caps.
    """
    if cfg is None:
        cfg = get_think_guard_config()

    hard_caps: List[int] = []
    if cfg.global_max_think_tokens >= 0:
        hard_caps.append(cfg.global_max_think_tokens)
    if cfg.hard_max_think_tokens > 0:
        hard_caps.append(cfg.hard_max_think_tokens)

    custom_params = getattr(sampling_params, "custom_params", None)
    if isinstance(custom_params, dict):
        for key in ("thinking_budget", "max_thinking_tokens"):
            explicit = custom_params.get(key)
            if (
                isinstance(explicit, int)
                and not isinstance(explicit, bool)
                and explicit >= 0
            ):
                return min([explicit, *hard_caps])

    caps = list(hard_caps)
    if cfg.budget_enabled:
        max_new = getattr(sampling_params, "max_new_tokens", None)
        if isinstance(max_new, int) and not isinstance(max_new, bool) and max_new > 0:
            if max_new <= 16:
                reserve = max(1, max_new // 2)
            else:
                ratio_reserve = int(max_new * cfg.answer_reserve_ratio)
                floor_reserve = min(cfg.min_answer_tokens, max_new // 2)
                reserve = max(ratio_reserve, floor_reserve)
            caps.append(max(1, max_new - reserve))

    return min(caps) if caps else None


def detect_thinking_loop(
    tail_tokens: Sequence[int],
    cfg: Optional[ThinkGuardConfig] = None,
) -> Optional[str]:
    """Detect contiguous periodic cycles or extreme 4-gram collapse in ``<think>`` tail."""
    if cfg is None:
        cfg = get_think_guard_config()
    if not cfg.loop_enabled:
        return None

    n = len(tail_tokens)
    if n < 16:
        return None

    max_pat = min(cfg.max_pattern_len, n // 3)
    for pat_len in range(1, max_pat + 1):
        if pat_len == 1:
            min_rep = cfg.single_tok_min_count
        elif pat_len <= 6:
            min_rep = cfg.short_pat_min_count
        elif pat_len <= 32:
            min_rep = cfg.med_pat_min_count
        else:
            min_rep = cfg.long_pat_min_count

        if pat_len * min_rep > n:
            continue

        last_tok = tail_tokens[-1]
        anchor_ok = True
        for r in range(1, min_rep):
            if tail_tokens[-1 - r * pat_len] != last_tok:
                anchor_ok = False
                break
        if not anchor_ok:
            continue

        unit = tail_tokens[n - pat_len :]
        if pat_len == 1:
            return f"loop:period=1x{min_rep}"
        if all(tok == last_tok for tok in unit):
            continue

        matched_all = True
        for r in range(1, min_rep):
            start = n - (r + 1) * pat_len
            if tail_tokens[start : start + pat_len] != unit:
                matched_all = False
                break
        if matched_all:
            return f"loop:period={pat_len}x{min_rep}"

    w = cfg.ngram_window
    k = cfg.ngram_size
    if cfg.ngram_max_unique_ratio > 0.0 and n >= w and w > k:
        win = tail_tokens[n - w :]
        total_ngrams = w - k + 1
        max_unique = int(total_ngrams * cfg.ngram_max_unique_ratio)
        seen = set()
        collapsed = True
        for idx in range(total_ngrams):
            seen.add((win[idx], win[idx + 1], win[idx + 2], win[idx + 3]))
            if len(seen) > max_unique:
                collapsed = False
                break
        if collapsed:
            return f"loop:4gram_unique={len(seen)}/{total_ngrams}"

    return None


def advance_seq_match(
    end_seq: Tuple[int, ...],
    matched: int,
    tokens: Sequence[int],
    *,
    matcher: Optional[TokenSequenceMatcher] = None,
) -> Tuple[int, bool]:
    """Advance prefix match state of ``end_seq`` across ``tokens`` (exact KMP semantics)."""
    m = len(end_seq)
    if m == 0:
        return 0, True
    cur = max(0, min(int(matched), m))
    if cur == m or not tokens:
        return cur, cur >= m
    if m == 1:
        target = end_seq[0]
        for tok in tokens:
            if int(tok) == target:
                return 1, True
        return 0, False

    kmp = matcher if matcher is not None else TokenSequenceMatcher(end_seq)
    for tok in tokens:
        cur = kmp.advance(cur, int(tok))
        if cur >= m:
            return m, True
    return cur, False


def maybe_arm_think_guard(
    req: Any,
    think_end_ids: Optional[Sequence[int]],
    *,
    self_opened: bool = False,
    spec_supports_logit_edits: bool = True,
    newline_token_ids: Sequence[int] = DEFAULT_NEWLINE_TOKEN_IDS,
    cfg: Optional[ThinkGuardConfig] = None,
) -> bool:
    """Evaluate ThinkGuard triggers after ``req`` commits reasoning tokens."""
    global _WARNED_UNSUPPORTED_SPEC
    if cfg is None:
        cfg = get_think_guard_config()
    if not cfg.enabled:
        return False

    if not spec_supports_logit_edits:
        if not _WARNED_UNSUPPORTED_SPEC and _is_log_rank_zero():
            logger.warning(
                "[ThinkGuard] Skipping force-close because the active speculative "
                "algorithm does not support logit adjustments."
            )
            _WARNED_UNSUPPORTED_SPEC = True
        return False

    if getattr(req, "_is_reasoning_over", False):
        if getattr(req, "_think_guard_active", False):
            req._think_guard_active = False
        return False

    if not think_end_ids:
        return False

    if not (
        getattr(req, "require_reasoning", False)
        or (self_opened and getattr(req, "reasoning_tokens", 0) > 0)
    ):
        return False

    if getattr(req, "_think_guard_fired_reason", None) is not None:
        return False

    if getattr(req, "to_finish", None) is not None or (
        callable(getattr(req, "finished", None)) and req.finished()
    ):
        return False

    sampling_params = getattr(req, "sampling_params", None)
    if sampling_params is not None and getattr(sampling_params, "ignore_eos", False):
        return False

    grammar = getattr(req, "grammar", None)
    if grammar is not None and not hasattr(grammar, "think_end_ids"):
        return False

    reasoning_tokens = int(getattr(req, "reasoning_tokens", 0))
    output_ids = getattr(req, "output_ids", None)
    reason: Optional[str] = None
    is_budget_fire = False

    budget = (
        compute_effective_think_budget(sampling_params, cfg)
        if sampling_params is not None
        else None
    )
    if budget is not None:
        if reasoning_tokens >= budget:
            reason = f"budget:{reasoning_tokens}>={budget}"
            is_budget_fire = True
        elif cfg.newline_snap_margin > 0 and budget >= 64 and output_ids:
            snap = min(cfg.newline_snap_margin, max(1, budget // 16))
            if (
                reasoning_tokens >= budget - snap
                and int(output_ids[-1]) in newline_token_ids
            ):
                reason = f"budget_newline_snap:{reasoning_tokens}/{budget}"
                is_budget_fire = True

    if reason is None and cfg.loop_enabled and reasoning_tokens >= 16 and output_ids:
        n_out = len(output_ids)
        n_tail = min(n_out, reasoning_tokens, cfg.tail_scan_window)
        if n_tail >= 16:
            tail_list = list(output_ids[n_out - n_tail :])
            reason = detect_thinking_loop(tail_list, cfg)

    if reason is None:
        return False

    end_seq = tuple(int(t) for t in think_end_ids)
    matched = int(getattr(req, "_think_end_match_len", 0))
    if matched >= len(end_seq):
        return False

    matcher = getattr(req, "_think_end_matcher", None)
    if matcher is None or getattr(matcher, "pattern", None) != end_seq:
        matcher = TokenSequenceMatcher(end_seq)

    req._think_guard_end_seq = end_seq
    req._think_guard_matcher = matcher
    req._think_guard_active = True
    req._think_guard_fired_reason = reason

    _STATS["armed_total"] += 1
    if is_budget_fire:
        _STATS["armed_budget"] += 1
    else:
        _STATS["armed_loop"] += 1

    if _STATS["armed_total"] <= cfg.max_info_logs and _is_log_rank_zero():
        logger.info(
            "[ThinkGuard] Armed force-close on req=%s (%s): reasoning_tokens=%d, "
            "max_new_tokens=%s, force_ids=%s",
            getattr(req, "rid", "?"),
            reason,
            reasoning_tokens,
            getattr(sampling_params, "max_new_tokens", None),
            list(end_seq[matched:]),
        )
    return True


def is_req_think_guard_active(req: Any) -> bool:
    return bool(getattr(req, "_think_guard_active", False))


def batch_has_active_think_guard(reqs: Optional[Sequence[Any]]) -> bool:
    """Fast O(bs) check returning True iff at least one request needs ``</think>`` forcing."""
    if not reqs:
        return False
    for req in reqs:
        if getattr(req, "_think_guard_active", False):
            return True
    return False


def _resolve_remaining_close_ids(
    req: Any,
    uncommitted_tokens: Sequence[int],
) -> Optional[List[int]]:
    """Derive remaining ``think_end_ids`` strictly from committed KMP state + uncommitted overlap tokens."""
    if not getattr(req, "_think_guard_active", False):
        return None
    if getattr(req, "_is_reasoning_over", False):
        req._think_guard_active = False
        return None

    end_seq: Optional[Tuple[int, ...]] = getattr(req, "_think_guard_end_seq", None)
    if not end_seq:
        req._think_guard_active = False
        return None

    committed_matched = int(getattr(req, "_think_end_match_len", 0))
    if committed_matched >= len(end_seq):
        req._think_guard_active = False
        return None

    if uncommitted_tokens:
        matcher = getattr(req, "_think_guard_matcher", None)
        cur_matched, completed = advance_seq_match(
            end_seq,
            committed_matched,
            uncommitted_tokens,
            matcher=matcher,
        )
        if completed:
            req._think_guard_active = False
            _STATS["cancelled_by_overlap_natural_close"] += 1
            return None
        return list(end_seq[cur_matched:])

    return list(end_seq[committed_matched:])


def _force_single_token_on_row(
    logits_2d: torch.Tensor,
    row_idx: int,
    token_id: int,
) -> None:
    width = logits_2d.shape[-1]
    logits_2d[row_idx, :] = -float("inf")
    if 0 <= token_id < width:
        logits_2d[row_idx, token_id] = 0.0


def _collect_tree_descendants(
    child_row: Sequence[int],
    sib_row: Sequence[int],
    start_nodes: Sequence[int],
    max_nodes: int,
) -> List[int]:
    """Return all descendant node indices strictly below ``start_nodes`` in a verify tree."""
    descendants: List[int] = []
    seen = set(int(u) for u in start_nodes)
    stack: List[int] = []
    for u in start_nodes:
        if 0 <= u < len(child_row):
            first_c = int(child_row[u])
            if first_c >= 0:
                stack.append(first_c)
    while stack and len(seen) <= max_nodes + len(start_nodes):
        node = stack.pop()
        if node < 0 or node >= max_nodes or node in seen:
            continue
        seen.add(node)
        descendants.append(node)
        sib = int(sib_row[node]) if node < len(sib_row) else -1
        if sib >= 0:
            stack.append(sib)
        ch = int(child_row[node]) if node < len(child_row) else -1
        if ch >= 0:
            stack.append(ch)
    return descendants


def apply_think_guard_to_verify_logits(
    reqs: Sequence[Any],
    verify_ids_2d: torch.Tensor,
    target_logits: torch.Tensor,
    *,
    stride: int,
    barrier: Optional[Any] = None,
    pending_output_ids: Optional[Mapping[Any, List[int]]] = None,
    next_child: Optional[torch.Tensor] = None,
    next_sibling: Optional[torch.Tensor] = None,
    logprob_logits: Optional[torch.Tensor] = None,
) -> int:
    """Force ``think_end_ids`` onto gathered speculative verify logits (block or tree)."""
    if not batch_has_active_think_guard(reqs):
        return 0

    if pending_output_ids is not None:
        pending_map: Mapping[Any, List[int]] = pending_output_ids
    else:
        pending_map = (barrier() if callable(barrier) else {}) or {}

    bs = len(reqs)
    logits_flat = target_logits.view(bs * stride, -1)
    vocab_width = logits_flat.shape[-1]
    lp_flat = (
        logprob_logits.view(bs * stride, -1)
        if logprob_logits is not None and logprob_logits is not target_logits
        else None
    )

    def _force_row(row_idx: int, tok: int) -> None:
        _force_single_token_on_row(logits_flat, row_idx, tok)
        if lp_flat is not None:
            _force_single_token_on_row(lp_flat, row_idx, tok)

    def _mask_tok_on_rows(rows: Sequence[int], tok: int) -> None:
        if not rows or not (0 <= tok < vocab_width):
            return
        for r in rows:
            logits_flat[r, tok] = -float("inf")
            if lp_flat is not None:
                lp_flat[r, tok] = -float("inf")

    modified = 0
    for r_idx, req in enumerate(reqs):
        if not getattr(req, "_think_guard_active", False):
            continue
        rem = _resolve_remaining_close_ids(req, pending_map.get(req, ()))
        if not rem:
            continue

        base_row = r_idx * stride
        if len(rem) == 1:
            tok = int(rem[0])
            _force_row(base_row, tok)
            if stride > 1 and 0 <= tok < vocab_width:
                logits_flat[base_row + 1 : base_row + stride, tok] = -float("inf")
                if lp_flat is not None:
                    lp_flat[base_row + 1 : base_row + stride, tok] = -float("inf")
            req._think_guard_active = False
            modified += 1
        elif next_child is None:
            # Linear block verification (DSPARK / DFLASH / DFLY)
            cand_row = verify_ids_2d[r_idx].tolist()
            k = 0
            _force_row(base_row, int(rem[0]))
            while (
                k + 1 < len(rem)
                and k + 1 < stride
                and k + 1 < len(cand_row)
                and int(cand_row[k + 1]) == int(rem[k])
            ):
                k += 1
                _force_row(base_row + k, int(rem[k]))
            consumed = k + 1
            if consumed >= len(rem):
                last_tok = int(rem[-1])
                if base_row + consumed < base_row + stride and 0 <= last_tok < vocab_width:
                    logits_flat[
                        base_row + consumed : base_row + stride, last_tok
                    ] = -float("inf")
                    if lp_flat is not None:
                        lp_flat[
                            base_row + consumed : base_row + stride, last_tok
                        ] = -float("inf")
                req._think_guard_active = False
            modified += 1
        else:
            # Branching tree verification (EAGLE / NEXTN / MultiLayerEagle / Standalone / NGRAM)
            cand_row = verify_ids_2d[r_idx].tolist()
            child_row = next_child[r_idx].tolist()
            sib_row = (
                next_sibling[r_idx].tolist()
                if next_sibling is not None
                else [-1] * len(child_row)
            )
            cur_nodes = [0]
            k = 0
            _force_row(base_row, int(rem[0]))
            while k + 1 < len(rem):
                matched_children: List[int] = []
                visited = set(cur_nodes)
                for u in cur_nodes:
                    c = int(child_row[u]) if 0 <= u < len(child_row) else -1
                    hops = 0
                    while 0 < c < stride and c not in visited and hops < stride:
                        visited.add(c)
                        hops += 1
                        if c < len(cand_row) and int(cand_row[c]) == int(rem[k]):
                            matched_children.append(c)
                        c = int(sib_row[c]) if c < len(sib_row) else -1
                if not matched_children:
                    break
                k += 1
                for c in matched_children:
                    _force_row(base_row + c, int(rem[k]))
                cur_nodes = matched_children
            consumed = k + 1
            if consumed >= len(rem):
                desc = _collect_tree_descendants(
                    child_row, sib_row, cur_nodes, stride
                )
                _mask_tok_on_rows([base_row + d for d in desc], int(rem[-1]))
                req._think_guard_active = False
            modified += 1

    if modified > 0:
        _STATS["forced_verify_steps"] += 1
    return modified


def apply_think_guard_to_decode_logits(
    reqs: Sequence[Any],
    next_token_logits: Optional[torch.Tensor],
    *,
    pending_output_ids: Optional[Mapping[Any, List[int]]] = None,
    logprob_logits: Optional[torch.Tensor] = None,
) -> int:
    """Force ``think_end_ids`` onto gathered non-speculative ``next_token_logits``."""
    if not batch_has_active_think_guard(reqs):
        return 0
    if next_token_logits is None or next_token_logits.shape[0] != len(reqs):
        shape = None if next_token_logits is None else tuple(next_token_logits.shape)
        logger.warning(
            "[ThinkGuard] Clearing armed state due to decode logits row mismatch: "
            "logits_shape=%s, num_reqs=%d",
            shape,
            len(reqs),
        )
        for req in reqs:
            if getattr(req, "_think_guard_active", False):
                req._think_guard_active = False
        return 0

    pending_map = pending_output_ids or {}
    lp_2d = (
        logprob_logits
        if logprob_logits is not None and logprob_logits is not next_token_logits
        else None
    )

    modified = 0
    for r_idx, req in enumerate(reqs):
        if not getattr(req, "_think_guard_active", False):
            continue
        rem = _resolve_remaining_close_ids(req, pending_map.get(req, ()))
        if not rem:
            continue
        tok = int(rem[0])
        _force_single_token_on_row(next_token_logits, r_idx, tok)
        if lp_2d is not None:
            _force_single_token_on_row(lp_2d, r_idx, tok)
        if len(rem) <= 1:
            req._think_guard_active = False
        modified += 1

    if modified > 0:
        _STATS["forced_decode_steps"] += 1
    return modified


def reset_think_guard_on_retract(req: Any) -> None:
    """Reset transient ThinkGuard state when a request is retracted by the scheduler."""
    had_state = (
        getattr(req, "_think_guard_active", False)
        or getattr(req, "_think_guard_fired_reason", None) is not None
    )
    req._think_guard_active = False
    req._think_guard_fired_reason = None
    req._think_guard_end_seq = None
    req._think_guard_matcher = None
    if had_state:
        _STATS["retract_resets"] += 1
