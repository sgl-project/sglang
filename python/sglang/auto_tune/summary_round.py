"""Summarize the raw results of the all-reduce timed benchmark into one table per mode and a JSON summary.

    python -m sglang.auto_tune.summary_round <raw dir> [<raw dir> ...] --output-dir out

A raw dir is the raw results dir of the runs, or one ``<backend>_<mode>`` directory in it (see ``round``). Every CSV
found is used. A CSV is one round of a backend in a mode (the launcher's ``--n-rounds`` gives several, each started in a
shuffled order) and holds the kept calls of every size. The rounds are pooled. Rounds whose meta files differ (tp size,
gfx arch, aiter pin, sglang pin, QuickReduce options, or the timing parameters, see ``META_KEYS`` in ``round``) are not
pooled: the summary stops and names what differs. A CSV without a ``.meta.json`` has no known setup: it is pooled, and
listed in a warning, except a graph one, whose ``ingraph_calls`` is unknown.

For each mode, ``summary_<mode>.csv`` has one row per backend and size:

    backend          the full class name of the communicator
    size             message size in bytes
    timing           microseconds per all-reduce, the last arrival: per call ``max(t1) - max(t0)`` over the ranks,
                     from the last rank's start to the last rank's end, divided by the calls it timed (1 in eager,
                     ``ingraph_calls`` of the meta file in graph mode), and the median of that over the calls and
                     rounds. A rank that started early only waits for the others, and that wait is not the backend's
    p90              the 90th percentile of the same values: the tail a decode step can run into
    n_rounds         how many CSV files (rounds) the row pools
    n_calls          how many timed calls the row pools, over the rounds
    precision_error  the largest ``precision_error`` of the rows over the rounds and ranks
    median_error     the median ``precision_error`` over the rounds and ranks
    lossy            ``precision_error`` is above ``--max-precision-error``

and ``summary_<mode>.json`` holds:

    metadata           timestamp, mode, architecture, partition, tp_size, aiter_pin, sglang_pin, qr_env, fly_algorithm,
                       allow_lossy
    champions_by_size  per-size {size, champion, runner_up, timing_champion, timing_runner_up,
                       median_error_champion, median_error_runner_up, gain_pct}
    openers            per champion, how the tuner opened it (``ScannedParams``): the server opens it the same way
    notes              why backends are absent or ran with defaults (from ``notes.jsonl``), counted over rounds

A lossy backend does not compete unless ``--allow-lossy``, and the ones the filter left out are printed under the
table, with how often they beat the champion anyway. The champion is the backend with the smallest ``timing`` (ties
go to the smaller name), the runner-up is the next by ``timing``, and ``gain_pct`` is how much faster the champion is
than the runner-up, in percent of the runner-up's timing.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sglang.auto_tune.round import (
    COLUMNS,
    csv_files,
    merge_meta,
    read_meta,
    read_notes,
)

SUMMARY_COLUMNS = (
    "backend",
    "size",
    "timing",
    "p90",
    "n_rounds",
    "n_calls",
    "precision_error",
    "median_error",
    "lossy",
)

CHAMPION_COLUMNS = (
    "size",
    "champion",
    "runner_up",
    "timing_champion",
    "timing_runner_up",
    "median_error_champion",
    "median_error_runner_up",
    "gain_pct",
)


def _quantile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile matching pandas ``Series.quantile(q)``."""
    ordered = sorted(values)
    n = len(ordered)
    if n == 1:
        return ordered[0]
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _last_arrival(
    csv_path: Path, mode: str
) -> Tuple[List[Tuple[int, float, str]], Dict[int, List[float]]]:
    """Read one raw CSV.

    Returns ``(calls, errors_by_size)`` where ``calls`` has ``(size, timing_us, run_id)`` per
    ``(size, iter)`` at the last arrival, and ``errors_by_size`` has one ``precision_error``
    per ``(size, device)`` in this CSV (so pooling across rounds gives the true ``(rank, round)``
    distribution).
    """
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = [column for column in COLUMNS if column not in fieldnames]
        if missing:
            raise ValueError(
                f"{csv_path} lacks the columns {missing}: it was not written by this version of the worker"
            )
        calls_per_iter = 1
        if mode == "graph":
            meta = read_meta(csv_path)
            if "ingraph_calls" not in meta:
                raise ValueError(
                    f"{csv_path} has no .meta.json, so the all-reduces in one graph replay are unknown"
                )
            calls_per_iter = int(meta["ingraph_calls"])

        t0_max: Dict[Tuple[int, int], float] = {}
        t1_max: Dict[Tuple[int, int], float] = {}
        rank_errors: Dict[Tuple[int, str], float] = {}
        for row in reader:
            size = int(row["size"])
            iteration = int(row["iter"])
            t0 = float(row["t0"])
            t1 = float(row["t1"])
            err = float(row["precision_error"])
            device = row["device"]
            key = (size, iteration)
            if key not in t0_max or t0 > t0_max[key]:
                t0_max[key] = t0
            if key not in t1_max or t1 > t1_max[key]:
                t1_max[key] = t1
            err_key = (size, device)
            if err_key not in rank_errors or err > rank_errors[err_key]:
                rank_errors[err_key] = err

    run_id = str(csv_path)
    calls = [
        (size, (t1_max[key] - t0_max[key]) * 1e6 / calls_per_iter, run_id)
        for key in t0_max
        for size in (key[0],)
    ]
    errors_by_size: Dict[int, List[float]] = defaultdict(list)
    for (size, _), err in rank_errors.items():
        errors_by_size[size].append(err)
    return calls, errors_by_size


def summarize(
    raw_dirs: Sequence[str | Path], max_precision_error: float
) -> Dict[str, List[Dict[str, Any]]]:
    """mode -> list of summary row dicts sorted by ``(size, timing, backend)``."""
    timings: Dict[str, Dict[Tuple[str, int], List[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    runs_seen: Dict[str, Dict[Tuple[str, int], set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    errors: Dict[str, Dict[Tuple[str, int], List[float]]] = defaultdict(
        lambda: defaultdict(list)
    )

    found_any = False
    for backend, mode, csv_path in csv_files(raw_dirs):
        found_any = True
        calls, errors_by_size = _last_arrival(csv_path, mode)
        for size, timing_us, run_id in calls:
            key = (backend, size)
            timings[mode][key].append(timing_us)
            runs_seen[mode][key].add(run_id)
        for size, errs in errors_by_size.items():
            errors[mode][(backend, size)].extend(errs)

    if not found_any:
        return {}

    result: Dict[str, List[Dict[str, Any]]] = {}
    for mode, by_key in timings.items():
        rows: List[Dict[str, Any]] = []
        for (backend, size), values in by_key.items():
            errs = errors[mode].get((backend, size), [0.0])
            worst_err = max(errs)
            rows.append(
                {
                    "backend": backend,
                    "size": size,
                    "timing": statistics.median(values),
                    "p90": _quantile(values, 0.9),
                    "n_rounds": len(runs_seen[mode][(backend, size)]),
                    "n_calls": len(values),
                    "precision_error": worst_err,
                    "median_error": statistics.median(errs),
                    "lossy": worst_err > max_precision_error,
                }
            )
        rows.sort(key=lambda r: (r["size"], r["timing"], r["backend"]))
        result[mode] = rows
    return result


def _setups(raw_dirs: Sequence[str | Path]) -> Dict[str, Dict[str, str]]:
    """mode -> the one setup its raw CSVs were measured in. ValueError when they differ."""
    metas: Dict[str, List[Dict[str, str]]] = {}
    for _, mode, csv_path in csv_files(raw_dirs):
        metas.setdefault(mode, []).append(read_meta(csv_path))
    merged = {}
    for mode, found in metas.items():
        try:
            merged[mode] = merge_meta(found)
        except ValueError as error:
            raise ValueError(f"{mode}: {error}") from None
    return merged


def _openers(raw_dirs: Sequence[str | Path]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """mode -> backend -> how the worker opened it. ValueError when two rounds opened it differently."""
    openers: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for backend, mode, csv_path in csv_files(raw_dirs):
        opener = read_meta(csv_path).get("opener")
        if opener is None:
            continue
        if openers[mode].setdefault(backend, opener) != opener:
            raise ValueError(f"{mode}: {backend} was opened differently between rounds")
    return openers


def _csvs_without_meta(raw_dirs: Sequence[str | Path]) -> List[Path]:
    """The raw CSVs with no ``.meta.json``, whose setup is unknown and so does not constrain the pool."""
    return [
        csv_path for _, _, csv_path in csv_files(raw_dirs) if not read_meta(csv_path)
    ]


def _notes_table(raw_dirs: Sequence[str | Path]) -> List[Dict[str, Any]]:
    """Why backends are missing or ran degraded: a row per backend, mode, stage and reason, counted over rounds."""
    found = read_notes(raw_dirs)
    if not found:
        return []
    counts: Counter[Tuple[str, str, str, str]] = Counter()
    for note in found:
        counts[
            (
                str(note.get("backend") or ""),
                str(note.get("mode") or ""),
                str(note.get("stage") or ""),
                str(note.get("reason") or ""),
            )
        ] += 1
    return [
        {
            "backend": backend,
            "mode": mode,
            "stage": stage,
            "reason": reason,
            "count": count,
        }
        for (backend, mode, stage, reason), count in sorted(counts.items())
    ]


def _champions(
    summary: Sequence[Dict[str, Any]], allow_lossy: bool
) -> List[Dict[str, Any]]:
    """Per size the champion and runner-up by ``timing``, sizes ascending. See the module docstring."""
    by_size: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for row in summary:
        if allow_lossy or not row["lossy"]:
            by_size[int(row["size"])].append(row)

    rows: List[Dict[str, Any]] = []
    for size in sorted(by_size):
        ranked = sorted(by_size[size], key=lambda r: (r["timing"], r["backend"]))
        champ = ranked[0]
        second = ranked[1] if len(ranked) > 1 else None
        t_champ = float(champ["timing"])
        t_second = None if second is None else float(second["timing"])
        rows.append(
            {
                "size": size,
                "champion": str(champ["backend"]),
                "runner_up": None if second is None else str(second["backend"]),
                "timing_champion": t_champ,
                "timing_runner_up": t_second,
                "median_error_champion": float(champ["median_error"]),
                "median_error_runner_up": (
                    None if second is None else float(second["median_error"])
                ),
                "gain_pct": (
                    None if t_second is None else (t_second - t_champ) / t_second * 100
                ),
            }
        )
    return rows


def _summary_json(
    mode: str,
    champions: Sequence[Dict[str, Any]],
    setup: Dict[str, str],
    openers: Dict[str, Dict[str, Any]],
    allow_lossy: bool,
    notes: Sequence[Dict[str, Any]],
    timestamp: str,
) -> Dict[str, Any]:
    """One JSON payload per mode: metadata, per-size champion/runner-up records, openers, and notes."""
    winners = dict.fromkeys(row["champion"] for row in champions)
    mode_notes = [n for n in notes if n["mode"] in ("", mode)]
    return {
        "metadata": {
            "timestamp": timestamp,
            "mode": mode,
            "architecture": setup.get("gfx", ""),
            "partition": setup.get("partition", ""),
            "tp_size": setup.get("tp_size", ""),
            "aiter_pin": setup.get("aiter_pin", ""),
            "sglang_pin": setup.get("sglang_pin", ""),
            "qr_env": {
                "qr_quant": setup.get("qr_quant", ""),
                "qr_cast_bf16_to_fp16": setup.get("qr_cast_bf16_to_fp16", ""),
            },
            "fly_algorithm": setup.get("fly_algorithm", ""),
            "allow_lossy": allow_lossy,
        },
        "champions_by_size": list(champions),
        "openers": {name: openers[name] for name in winners if name in openers},
        "notes": mode_notes,
    }


def _excluded(
    summary: Sequence[Dict[str, Any]], champions: Sequence[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Per backend the lossy filter kept out of the champion table: how wrong it is and where it was faster anyway."""
    best_by_size = {
        int(row["size"]): float(row["timing_champion"]) for row in champions
    }
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in summary:
        if row["lossy"]:
            grouped[str(row["backend"])].append(row)

    rows: List[Dict[str, Any]] = []
    for backend, items in grouped.items():
        gains = [
            (best_by_size[int(r["size"])] - float(r["timing"]))
            / best_by_size[int(r["size"])]
            * 100
            for r in items
            if int(r["size"]) in best_by_size
        ]
        rows.append(
            {
                "backend": backend,
                "sizes": len(items),
                "precision_error": max(float(r["precision_error"]) for r in items),
                "faster_at": sum(1 for g in gains if g > 0),
                "best_gain_pct": max(gains) if gains else float("nan"),
            }
        )
    rows.sort(key=lambda r: (-r["faster_at"], r["backend"]))
    return rows


def _format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return "nan" if math.isnan(value) else f"{value:.6g}"
    return str(value)


def _format_table(rows: Sequence[Dict[str, Any]], columns: Sequence[str]) -> str:
    rendered = [[_format_cell(row.get(col)) for col in columns] for row in rows]
    widths = [
        max(len(col), *(len(r[i]) for r in rendered)) if rendered else len(col)
        for i, col in enumerate(columns)
    ]
    lines = ["  ".join(col.ljust(w) for col, w in zip(columns, widths))]
    for r in rendered:
        lines.append("  ".join(val.ljust(w) for val, w in zip(r, widths)))
    return "\n".join(lines)


def _write_csv(
    path: Path, rows: Sequence[Dict[str, Any]], columns: Sequence[str]
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "raw_dirs", nargs="+", help="raw results dirs, or <backend>_<mode> directories"
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="where summary_<mode>.csv and summary_<mode>.json go",
    )
    parser.add_argument(
        "--max-precision-error",
        type=float,
        default=0.02,
        help="A backend whose precision_error, the relative L2 error against a float32 all-reduce or between its "
        "graph and its eager calls, exceeds this is lossy. Default 0.02.",
    )
    parser.add_argument(
        "--allow-lossy",
        action="store_true",
        help="Let lossy backends compete for the champion.",
    )
    args = parser.parse_args(argv)

    notes = _notes_table(args.raw_dirs)
    try:
        summaries = summarize(args.raw_dirs, args.max_precision_error)
        modes_setup = _setups(args.raw_dirs)
        openers = _openers(args.raw_dirs)
    except ValueError as error:
        sys.exit(
            f"{error}. Summarize the raw directories of one setup and one version at a time."
        )
    if not summaries:
        if notes:
            print(
                _format_table(notes, ("backend", "mode", "stage", "reason", "count")),
                file=sys.stderr,
            )
        sys.exit(
            "no raw results found: expected <backend>_<eager|graph> directories with CSV files"
        )
    unknown = _csvs_without_meta(args.raw_dirs)
    if unknown:
        print(
            f"WARNING: {len(unknown)} raw CSV(s) have no .meta.json, so their setup is unknown and was not checked "
            "against the others (a CSV copied without its meta file):",
            file=sys.stderr,
        )
        for csv_path in unknown:
            print(f"  {csv_path}", file=sys.stderr)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for mode, summary in summaries.items():
        table = _champions(summary, args.allow_lossy)
        excluded = [] if args.allow_lossy else _excluded(summary, table)
        all_sizes = {int(r["size"]) for r in summary}
        champ_sizes = {int(r["size"]) for r in table}
        for size in sorted(all_sizes - champ_sizes):
            print(
                f"{mode}: no champion at {size} bytes, every backend there is lossy (--allow-lossy)",
                file=sys.stderr,
            )
        csv_out = out / f"summary_{mode}.csv"
        _write_csv(csv_out, summary, SUMMARY_COLUMNS)
        payload = _summary_json(
            mode,
            table,
            modes_setup.get(mode, {}),
            openers.get(mode, {}),
            args.allow_lossy,
            notes,
            timestamp,
        )
        json_path = out / f"summary_{mode}.json"
        json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\n{mode}: champion and runner-up (microseconds per call)")
        print(_format_table(table, CHAMPION_COLUMNS))
        if excluded:
            print(
                f"\n{mode}: left out of that table as lossy, precision_error above {args.max_precision_error}. "
                "faster_at counts the sizes where the backend beat the champion above, best_gain_pct is its "
                "largest lead there, and --allow-lossy lets them compete."
            )
            print(
                _format_table(
                    excluded,
                    (
                        "backend",
                        "sizes",
                        "precision_error",
                        "faster_at",
                        "best_gain_pct",
                    ),
                )
            )
        print(f"wrote {csv_out} and {json_path}")
    if notes:
        print(
            "\nWhy backends are missing or ran with defaults (notes.jsonl of the raw results):"
        )
        print(_format_table(notes, ("backend", "mode", "stage", "reason", "count")))


if __name__ == "__main__":
    main()
