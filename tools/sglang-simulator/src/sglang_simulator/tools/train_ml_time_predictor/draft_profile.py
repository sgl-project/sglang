"""Fit speculative decoding acceptance profiles from collected schedule batches.

Pure functional core: selects among pooled, two-phase, and per-step prefix
histograms using BIC-penalized log-likelihood so small or stationary calibration
sets automatically fall back to simpler distributions without hand tuning.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

# Numeric ForwardMode values matching train.py (DECODE=2, TARGET_VERIFY=5, DRAFT_EXTEND_V2=6).
_DECODE_MODES = frozenset({2, 5, 6})
_LEADER_RE = re.compile(r"(?:^TP0[.-]|-ADP\d+)")
_PP_RANK_RE = re.compile(r"(?:^|[.-])PP(\d+)(?:[.-]|$)")


@dataclass(frozen=True)
class DraftProfileFit:
    """Selected speculative acceptance profile ready for ``spec_correct_drafts_histogram``."""

    kind: str  # "pooled", "two_phase", or "per_step"
    config: list[int] | dict
    width: int
    num_requests: int
    num_steps: int
    bic: float
    log_likelihood: float
    pooled_bic: float
    scope: str = "unspecified"
    source_files: tuple[str, ...] = ()
    matched_rids: int | None = None

    def to_summary_dict(self) -> dict:
        out = {
            "kind": self.kind,
            "scope": self.scope,
            "width": self.width,
            "num_requests": self.num_requests,
            "num_steps": self.num_steps,
            "bic": self.bic,
            "pooled_bic": self.pooled_bic,
            "log_likelihood": self.log_likelihood,
            "spec_correct_drafts_histogram": self.config,
        }
        if self.source_files:
            out["source_files"] = list(self.source_files)
        if self.matched_rids is not None:
            out["matched_rids"] = self.matched_rids
        return out


def _histogram(values: Iterable[int], width: int) -> list[int]:
    counts = [0] * width
    for value in values:
        if 1 <= value <= width:
            counts[value - 1] += 1
    return counts


def _multinomial_log_likelihood(counts: Sequence[int]) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    return sum(n * math.log(n / total) for n in counts if n > 0)


def _bic(log_likelihood: float, df: int, n_samples: int) -> float:
    return -2.0 * log_likelihood + df * math.log(max(n_samples, 1))


def _normalize_indexed_sequences(
    sequences: Sequence[Sequence[int] | Mapping[int, int]], width: int
) -> list[dict[int, int]]:
    """Normalize dense sequences or sparse 0-based step maps into valid step maps."""
    normalized: list[dict[int, int]] = []
    for seq in sequences:
        if isinstance(seq, Mapping):
            items = {
                int(step_idx): int(val)
                for step_idx, val in seq.items()
                if int(step_idx) >= 0 and 1 <= int(val) <= width
            }
        else:
            items = {
                step_idx: int(val)
                for step_idx, val in enumerate(seq)
                if 1 <= int(val) <= width
            }
        if items:
            normalized.append(items)
    return normalized


def fit_draft_profile(
    sequences: Sequence[Sequence[int] | Mapping[int, int]],
    width: int,
    *,
    max_prefix_steps: int = 12,
    min_step_samples: int = 30,
    scope: str = "unspecified",
    source_files: Sequence[str] = (),
    matched_rids: int | None = None,
) -> DraftProfileFit:
    """Select the lowest-BIC acceptance distribution across pooled, two-phase, and per-step.

    ``sequences`` may contain either dense 0-based lists ``[c_0, c_1, ...]`` or
    sparse ``{step_idx: committed}`` mappings (0-based verify step index) so
    requests whose earliest recorded ``verify_ct`` is > 1 never shift into
    prefix step 0 while still contributing to steady-state statistics.
    """
    if width < 2:
        raise ValueError(f"draft profile width must be >= 2; got {width}")
    if max_prefix_steps < 0:
        raise ValueError(f"max_prefix_steps must be >= 0; got {max_prefix_steps}")
    if min_step_samples <= 0:
        raise ValueError(f"min_step_samples must be > 0; got {min_step_samples}")

    nonempty = _normalize_indexed_sequences(sequences, width)
    if not nonempty:
        raise ValueError("fit_draft_profile requires at least one committed step")

    whole = _histogram((v for seq in nonempty for v in seq.values()), width)
    total_steps = sum(whole)
    if total_steps <= 0:
        raise ValueError(
            "fit_draft_profile requires at least one valid committed count"
        )

    df_per_hist = width - 1
    pooled_ll = _multinomial_log_likelihood(whole)
    pooled_bic = _bic(pooled_ll, df_per_hist, total_steps)
    src_tuple = tuple(source_files)
    best = DraftProfileFit(
        kind="pooled",
        config=whole,
        width=width,
        num_requests=len(nonempty),
        num_steps=total_steps,
        bic=pooled_bic,
        log_likelihood=pooled_ll,
        pooled_bic=pooled_bic,
        scope=scope,
        source_files=src_tuple,
        matched_rids=matched_rids,
    )

    step0_count = sum(1 for seq in nonempty if 0 in seq)
    if max_prefix_steps == 0 or step0_count < min_step_samples:
        return best

    step_hists = [
        _histogram((seq[idx] for seq in nonempty if idx in seq), width)
        for idx in range(max_prefix_steps)
    ]

    cum_init = [0] * width
    per_step_ll = 0.0
    per_step_valid = True
    for k in range(1, max_prefix_steps + 1):
        step_hist = step_hists[k - 1]
        step_n = sum(step_hist)
        cum_init = [a + b for a, b in zip(cum_init, step_hist)]
        tail = [w - c for w, c in zip(whole, cum_init)]
        init_n = sum(cum_init)
        tail_n = sum(tail)
        if tail_n < min_step_samples:
            break

        tail_ll = _multinomial_log_likelihood(tail)

        # Candidate 1: two-phase (shared initial_histogram across steps 1..k).
        if init_n >= min_step_samples:
            two_ll = _multinomial_log_likelihood(cum_init) + tail_ll
            two_bic = _bic(two_ll, 2 * df_per_hist, total_steps)
            if two_bic < best.bic:
                best = DraftProfileFit(
                    kind="two_phase",
                    config={
                        "initial_steps": k,
                        "initial_histogram": list(cum_init),
                        "histogram": list(tail),
                    },
                    width=width,
                    num_requests=len(nonempty),
                    num_steps=total_steps,
                    bic=two_bic,
                    log_likelihood=two_ll,
                    pooled_bic=pooled_bic,
                    scope=scope,
                    source_files=src_tuple,
                    matched_rids=matched_rids,
                )

        # Candidate 2: per-step initial_histograms (distinct histogram per step 1..k).
        if step_n < min_step_samples:
            per_step_valid = False
        if per_step_valid:
            per_step_ll += _multinomial_log_likelihood(step_hist)
            if k >= 2:
                ps_ll = per_step_ll + tail_ll
                ps_bic = _bic(ps_ll, (k + 1) * df_per_hist, total_steps)
                if ps_bic < best.bic:
                    best = DraftProfileFit(
                        kind="per_step",
                        config={
                            "initial_histograms": [list(h) for h in step_hists[:k]],
                            "histogram": list(tail),
                        },
                        width=width,
                        num_requests=len(nonempty),
                        num_steps=total_steps,
                        bic=ps_bic,
                        log_likelihood=ps_ll,
                        pooled_bic=pooled_bic,
                        scope=scope,
                        source_files=src_tuple,
                        matched_rids=matched_rids,
                    )

    return best


def _pp_rank_from_filename(path: Path) -> int | None:
    match = _PP_RANK_RE.search(path.name)
    return int(match.group(1)) if match else None


def discover_schedule_files(
    data_root: Path | str | Sequence[Path | str],
    *,
    pp_rank: int | None = None,
) -> list[Path]:
    """Discover leader schedule_batch trace files from file or directory roots."""
    roots = (
        [Path(data_root).expanduser()]
        if isinstance(data_root, (str, Path))
        else [Path(r).expanduser() for r in data_root]
    )
    explicit_files: set[Path] = set()
    dir_files: set[Path] = set()
    for root in roots:
        resolved = root.resolve()
        if resolved.is_file():
            explicit_files.add(resolved)
        elif resolved.is_dir():
            dir_files.update(resolved.rglob("*.schedule_batch.jsonl"))
    dir_leaders = [p for p in sorted(dir_files) if _LEADER_RE.search(p.name)]
    candidates = sorted(explicit_files | set(dir_leaders or dir_files))
    if pp_rank is not None:
        candidates = [
            p
            for p in candidates
            if (rank := _pp_rank_from_filename(p)) is None or rank == pp_rank
        ]
    return candidates


def extract_committed_step_maps(
    schedule_batch_paths: Iterable[Path],
    *,
    allowed_rids: set[str] | None = None,
    pp_rank: int | None = None,
    width: int | None = None,
) -> tuple[list[dict[int, int]], int]:
    """Extract 0-based step-indexed committed token counts from speculative decode traces.

    TP peers inside the same directory are deduplicated by ``(parent_dir, rid,
    verify_ct)``, while distinct collection directories reusing the same RID
    remain independent requests. Plain non-speculative decode rows are excluded
    so they never contaminate the zero-accept bin. When ``pp_rank`` is given,
    rows are filtered with the same ``row.get("pp_rank", file_pp_rank)`` rule
    used by latency model training. Retained rows must agree on one verify
    width. Infer from committed counts only if no width is available.
    """
    if width is not None and width < 2:
        raise ValueError(f"draft profile width must be >= 2; got {width}")
    # Keyed by (collection_dir, rid) -> {step_idx: committed}
    per_req: dict[tuple[Path, str], dict[int, int]] = defaultdict(dict)
    # Fallback sequential counter for legacy spec traces without verify_ct
    unindexed: dict[tuple[Path, str], list[tuple[tuple[int, int], int]]] = defaultdict(
        list
    )
    max_committed = 0
    row_seq = 0
    for path in sorted(schedule_batch_paths):
        run_dir = path.parent.resolve()
        file_pp_rank = _pp_rank_from_filename(path)
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                row_seq += 1
                row_pp_rank = row.get("pp_rank", file_pp_rank)
                if row_pp_rank is not None and (
                    type(row_pp_rank) is not int or row_pp_rank < 0
                ):
                    raise ValueError(f"invalid pp_rank: {row_pp_rank!r}")
                if pp_rank is not None and row_pp_rank != pp_rank:
                    continue
                mode = row.get("forward_mode")
                if mode not in _DECODE_MODES:
                    continue
                infos = row.get("request_infos") or ()
                if not infos:
                    continue
                counts = row.get("committed") or row.get("accept_lens")
                if not counts or len(counts) != len(infos):
                    continue
                raw_width = row.get("verify_width")
                if raw_width is not None and int(raw_width) == 0:
                    continue
                row_width = int(raw_width or 0)
                has_accept_lens = bool(row.get("accept_lens"))
                row_is_spec = row_width >= 2 or has_accept_lens or mode in (5, 6)
                verify_cts = row.get("verify_ct")
                step_id = int(row.get("step_id", row_seq))
                for idx, (info, committed) in enumerate(zip(infos, counts)):
                    rid = str(info["rid"])
                    if allowed_rids is not None and rid not in allowed_rids:
                        continue
                    vc = (
                        int(verify_cts[idx])
                        if verify_cts and idx < len(verify_cts)
                        else 0
                    )
                    if not row_is_spec and vc <= 0:
                        continue
                    c = int(committed)
                    if c <= 0:
                        continue
                    if row_width:
                        if width is not None and row_width != width:
                            raise ValueError(
                                f"Conflicting verify_width values {width} and "
                                f"{row_width} in {path}. Fit one width at a time."
                            )
                        width = row_width
                    max_committed = max(max_committed, c)
                    req_key = (run_dir, rid)
                    if vc > 0:
                        per_req[req_key].setdefault(vc - 1, c)
                    else:
                        unindexed[req_key].append(((step_id, row_seq), c))

    for req_key, entries in unindexed.items():
        if req_key in per_req:
            continue
        ordered = [c for _, c in sorted(entries, key=lambda item: item[0])]
        per_req[req_key] = {i: c for i, c in enumerate(ordered)}

    step_maps = [steps for _, steps in sorted(per_req.items()) if steps]
    if width is not None and max_committed > width:
        raise ValueError(
            f"Committed count {max_committed} exceeds verify_width {width}"
        )
    return step_maps, width or max_committed


def load_rids_file(path: Path | str) -> set[str]:
    """Load allowed request IDs from a plain-text list or JSONL records file."""
    rids: set[str] = set()
    with Path(path).expanduser().open(encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("{"):
                item = json.loads(line)
                rid = item.get("rid") or item.get("request_id")
                if rid is not None:
                    rids.add(str(rid))
            else:
                rids.add(line)
    return rids


def fit_draft_profile_from_root(
    data_root: Path | str | Sequence[Path | str],
    *,
    allowed_rids: set[str] | None = None,
    pp_rank: int | None = None,
    width: int | None = None,
    max_prefix_steps: int = 12,
    min_step_samples: int = 30,
    scope: str | None = None,
) -> DraftProfileFit | None:
    """Discover leader decode schedule_batch traces under ``data_root`` and fit a profile."""
    candidates = discover_schedule_files(data_root, pp_rank=pp_rank)
    if not candidates:
        return None
    step_maps, resolved_width = extract_committed_step_maps(
        candidates,
        allowed_rids=allowed_rids,
        pp_rank=pp_rank,
        width=width,
    )
    if not step_maps or resolved_width < 2:
        return None
    width = resolved_width
    resolved_scope = scope or (
        "filtered_rids" if allowed_rids is not None else "all_rids"
    )
    return fit_draft_profile(
        step_maps,
        width,
        max_prefix_steps=max_prefix_steps,
        min_step_samples=min_step_samples,
        scope=resolved_scope,
        source_files=[str(p) for p in candidates],
        matched_rids=len(step_maps) if allowed_rids is not None else None,
    )
