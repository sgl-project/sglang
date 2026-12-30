"""Zero-hot-path-overhead thinking loop & dynamic answer-reserve budget guard.

Unlike ``--enable-strict-thinking`` (which attaches a ``ReasonerGrammarObject`` to
every unconstrained request and forces ``facts.edits_logits = True`` / host-tree
construction on every speculative verify step) or ``CustomLogitProcessor`` (which
cuts speculative verification to first-row-only commits when uncommitted IDs are
not supported), ``ThinkGuard`` runs O(1) bounded tail checks on CPU inside
``BatchResultProcessor`` after ``req.update_reasoning_tokens(...)``.

On normal decode steps (when no request in the batch has armed a force-close),
zero tensor operations run, ``needs_host_tree`` remains ``False``, and DSPARK
``fold_eligible`` remains ``True`` (preserving in-graph folded acceptance). Only
on the 1-2 step(s) required to emit ``think_end_ids`` does the batch query
``sampling_barrier()`` (to avoid duplicate ``</think>`` emission under overlap
scheduling) and force ``think_end_ids`` onto the step's target logits.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Common newline token IDs across DeepSeek-V4/R1 (201) and Qwen/GLM/Llama (198, 13).
DEFAULT_NEWLINE_TOKEN_IDS: Tuple[int, ...] = (201, 198, 13)


@dataclass(frozen=True)
class ThinkGuardConfig:
    enabled: bool = False
    budget_enabled: bool = True
    answer_reserve_ratio: float = 0.25
    min_answer_tokens: int = 512
    hard_max_think_tokens: int = 12000
    newline_snap_margin: int = 32
    loop_enabled: bool = True
    single_tok_min_count: int = 16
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


_STATS: Dict[str, int] = {
    "armed_total": 0,
    "armed_budget": 0,
    "armed_loop": 0,
    "forced_verify_steps": 0,
    "forced_decode_steps": 0,
    "cancelled_by_overlap_natural_close": 0,
    "retract_resets": 0,
}


def get_think_guard_config() -> ThinkGuardConfig:
    return ThinkGuardConfig.from_envs()


def get_think_guard_stats() -> Dict[str, int]:
    return dict(_STATS)


def reset_think_guard_stats() -> None:
    for k in _STATS:
        _STATS[k] = 0


def compute_effective_think_budget(
    sampling_params: Any,
    cfg: Optional[ThinkGuardConfig] = None,
) -> Optional[int]:
    """Compute the maximum ``<think>`` token budget for a request."""
    if cfg is None:
        cfg = get_think_guard_config()

    custom_params = getattr(sampling_params, "custom_params", None)
    if isinstance(custom_params, dict):
        for key in ("thinking_budget", "max_thinking_tokens"):
            explicit = custom_params.get(key)
            if (
                isinstance(explicit, int)
                and not isinstance(explicit, bool)
                and explicit >= 0
            ):
                return explicit

    if not cfg.budget_enabled:
        return None

    max_new = getattr(sampling_params, "max_new_tokens", None)
    dyn_budget: Optional[int] = None
    if isinstance(max_new, int) and not isinstance(max_new, bool) and max_new > 0:
        if max_new <= 16:
            reserve = max(1, max_new // 2)
        else:
            ratio_reserve = int(max_new * cfg.answer_reserve_ratio)
            floor_reserve = min(cfg.min_answer_tokens, max_new // 2)
            reserve = max(ratio_reserve, floor_reserve)
        dyn_budget = max(1, max_new - reserve)

    if cfg.hard_max_think_tokens > 0:
        if dyn_budget is None:
            return cfg.hard_max_think_tokens
        return min(dyn_budget, cfg.hard_max_think_tokens)
    return dyn_budget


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


def _kmp_table(pattern: Tuple[int, ...]) -> List[int]:
    m = len(pattern)
    lps = [0] * m
    length = 0
    i = 1
    while i < m:
        if pattern[i] == pattern[length]:
            length += 1
            lps[i] = length
            i += 1
        elif length != 0:
            length = lps[length - 1]
        else:
            lps[i] = 0
            i += 1
    return lps


def advance_seq_match(
    end_seq: Tuple[int, ...],
    matched: int,
    tokens: Sequence[int],
) -> Tuple[int, bool]:
    """Advance prefix match state of ``end_seq`` across ``tokens`` (exact KMP semantics)."""
    m = len(end_seq)
    if m == 0:
        return 0, True
    if not tokens:
        return matched, matched >= m
    if m == 1:
        target = end_seq[0]
        for tok in tokens:
            if tok == target:
                return 1, True
        return 0, False

    lps = _kmp_table(end_seq)
    cur = max(0, min(int(matched), m))
    if cur == m:
        return m, True
    for tok in tokens:
        while cur > 0 and end_seq[cur] != tok:
            cur = lps[cur - 1]
        if end_seq[cur] == tok:
            cur += 1
            if cur == m:
                return m, True
    return cur, False


def maybe_arm_think_guard(
    req: Any,
    think_end_ids: Optional[Sequence[int]],
    *,
    self_opened: bool = False,
    newline_token_ids: Sequence[int] = DEFAULT_NEWLINE_TOKEN_IDS,
    cfg: Optional[ThinkGuardConfig] = None,
) -> bool:
    """Evaluate ThinkGuard triggers after ``req`` updates its reasoning token count."""
    if cfg is None:
        if not envs.SGLANG_THINK_GUARD_ENABLE.get():
            return False
        cfg = get_think_guard_config()
    elif not cfg.enabled:
        return False

    if getattr(req, "_is_reasoning_over", False):
        if getattr(req, "_think_guard_pending_ids", None) is not None:
            req._think_guard_pending_ids = None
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

    rem = list(end_seq[matched:])
    req._think_guard_end_seq = end_seq
    req._think_guard_pending_ids = rem
    req._think_guard_fired_reason = reason

    _STATS["armed_total"] += 1
    if is_budget_fire:
        _STATS["armed_budget"] += 1
    else:
        _STATS["armed_loop"] += 1

    if _STATS["armed_total"] <= cfg.max_info_logs:
        logger.info(
            "[ThinkGuard] Armed force-close on req=%s (%s): reasoning_tokens=%d, "
            "max_new_tokens=%s, force_ids=%s",
            getattr(req, "rid", "?"),
            reason,
            reasoning_tokens,
            getattr(sampling_params, "max_new_tokens", None),
            rem,
        )
    return True


def batch_has_active_think_guard(reqs: Optional[Sequence[Any]]) -> bool:
    """Fast O(bs) check returning True iff at least one request needs ``</think>`` forcing."""
    if not reqs:
        return False
    for req in reqs:
        if getattr(req, "_think_guard_pending_ids", None):
            return True
    return False


def _resolve_remaining_close_ids(
    req: Any,
    uncommitted_tokens: Sequence[int],
) -> Optional[List[int]]:
    pending = getattr(req, "_think_guard_pending_ids", None)
    if not pending:
        return None
    if getattr(req, "_is_reasoning_over", False):
        req._think_guard_pending_ids = None
        return None

    end_seq: Tuple[int, ...] = getattr(req, "_think_guard_end_seq", None) or tuple(
        int(x) for x in pending
    )
    if uncommitted_tokens:
        base_matched = len(end_seq) - len(pending)
        if base_matched < 0:
            base_matched = int(getattr(req, "_think_end_match_len", 0))
        new_matched, completed = advance_seq_match(
            end_seq, base_matched, uncommitted_tokens
        )
        if completed:
            req._think_guard_pending_ids = None
            _STATS["cancelled_by_overlap_natural_close"] += 1
            return None
        return list(end_seq[new_matched:])

    return list(pending)


def _force_single_token_on_row(
    logits_2d: torch.Tensor,
    row_idx: int,
    token_id: int,
    *,
    v_start: int = 0,
    v_end: Optional[int] = None,
) -> None:
    width = logits_2d.shape[-1]
    end = (v_start + width) if v_end is None else v_end
    logits_2d[row_idx, :] = -float("inf")
    if v_start <= token_id < end:
        logits_2d[row_idx, token_id - v_start] = 0.0


def apply_think_guard_to_verify_logits(
    reqs: Sequence[Any],
    verify_ids_2d: torch.Tensor,
    target_logits: torch.Tensor,
    *,
    stride: int,
    barrier: Optional[Any] = None,
    vocab_slice: Optional[Tuple[int, int]] = None,
) -> int:
    """Force ``think_end_ids`` onto speculative verify ``target_logits`` for armed requests."""
    if not batch_has_active_think_guard(reqs):
        return 0

    pending_map: Mapping[Any, List[int]] = (
        barrier() if callable(barrier) else {}
    ) or {}

    bs = len(reqs)
    logits_flat = target_logits.view(bs * stride, -1)
    v_start = 0 if vocab_slice is None else int(vocab_slice[0])
    v_end = (
        (v_start + logits_flat.shape[-1])
        if vocab_slice is None
        else int(vocab_slice[1])
    )

    modified = 0
    for r_idx, req in enumerate(reqs):
        if not getattr(req, "_think_guard_pending_ids", None):
            continue
        rem = _resolve_remaining_close_ids(req, pending_map.get(req, ()))
        if not rem:
            continue

        base_row = r_idx * stride
        if len(rem) == 1:
            tok = int(rem[0])
            _force_single_token_on_row(
                logits_flat, base_row, tok, v_start=v_start, v_end=v_end
            )
            if stride > 1 and v_start <= tok < v_end:
                logits_flat[base_row + 1 : base_row + stride, tok - v_start] = -float(
                    "inf"
                )
            req._think_guard_pending_ids = None
            modified += 1
        else:
            cand_row = verify_ids_2d[r_idx].tolist()
            k = 0
            _force_single_token_on_row(
                logits_flat, base_row, int(rem[0]), v_start=v_start, v_end=v_end
            )
            while (
                k + 1 < len(rem)
                and k + 1 < stride
                and k + 1 < len(cand_row)
                and int(cand_row[k + 1]) == int(rem[k])
            ):
                k += 1
                _force_single_token_on_row(
                    logits_flat,
                    base_row + k,
                    int(rem[k]),
                    v_start=v_start,
                    v_end=v_end,
                )
            consumed = k + 1
            if consumed >= len(rem):
                last_tok = int(rem[-1])
                if (
                    base_row + consumed < base_row + stride
                    and v_start <= last_tok < v_end
                ):
                    logits_flat[
                        base_row + consumed : base_row + stride, last_tok - v_start
                    ] = -float("inf")
                req._think_guard_pending_ids = None
            else:
                req._think_guard_pending_ids = rem[consumed:]
            modified += 1

    if modified > 0:
        _STATS["forced_verify_steps"] += 1
    return modified


def apply_think_guard_to_decode_logits(
    reqs: Sequence[Any],
    next_token_logits: torch.Tensor,
    *,
    pending_output_ids: Optional[Mapping[Any, List[int]]] = None,
    vocab_slice: Optional[Tuple[int, int]] = None,
) -> int:
    """Force ``think_end_ids`` onto non-speculative ``next_token_logits`` for armed requests."""
    if not batch_has_active_think_guard(reqs):
        return 0
    if next_token_logits is None or next_token_logits.shape[0] != len(reqs):
        return 0

    pending_map = pending_output_ids or {}
    v_start = 0 if vocab_slice is None else int(vocab_slice[0])
    v_end = (
        (v_start + next_token_logits.shape[-1])
        if vocab_slice is None
        else int(vocab_slice[1])
    )

    modified = 0
    for r_idx, req in enumerate(reqs):
        if not getattr(req, "_think_guard_pending_ids", None):
            continue
        rem = _resolve_remaining_close_ids(req, pending_map.get(req, ()))
        if not rem:
            continue
        _force_single_token_on_row(
            next_token_logits, r_idx, int(rem[0]), v_start=v_start, v_end=v_end
        )
        req._think_guard_pending_ids = rem[1:] or None
        modified += 1

    if modified > 0:
        _STATS["forced_decode_steps"] += 1
    return modified


def reset_think_guard_on_retract(req: Any) -> None:
    """Reset transient ThinkGuard state when a request is retracted by the scheduler."""
    had_state = (
        getattr(req, "_think_guard_pending_ids", None) is not None
        or getattr(req, "_think_guard_fired_reason", None) is not None
    )
    req._think_guard_pending_ids = None
    req._think_guard_fired_reason = None
    req._think_guard_end_seq = None
    if had_state:
        _STATS["retract_resets"] += 1
