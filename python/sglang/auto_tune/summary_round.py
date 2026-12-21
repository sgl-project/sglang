"""Summarize the raw results of the all-reduce timed benchmark into one table per mode and the champions.

    python -m sglang.auto_tune.summary_round <raw dir> [<raw dir> ...] --output-dir out

A raw dir is the raw results dir of the runs, or one ``<backend>_<mode>`` directory in it (see ``round``). Every CSV
found is used. A CSV is one round of a backend in a mode (the launcher's ``--n-rounds`` gives several, each started in a
shuffled order) and holds the kept calls of every size. The rounds are pooled. Rounds whose meta files differ (tp size,
gfx arch, aiter pin, QuickReduce options, or the timing parameters, see ``META_KEYS`` in ``round``) are not pooled: the
summary stops and names what differs. A CSV without a ``.meta.json`` has no known setup: it is pooled, and listed in a
warning, except a graph one, whose ``ingraph_calls`` is unknown.

``notes.csv`` says why backends are absent or ran with defaults, from the ``notes.jsonl`` the launcher and the workers
wrote into the raw results dir (see ``add_note`` in ``round``): one row per backend, mode, stage and reason, with a
count.

For each mode, ``summary_<mode>.csv`` has one row per backend and size:

    backend  the full class name of the communicator
    size     message size in bytes
    timing   microseconds per all-reduce, the last arrival: per call ``max(t1) - max(t0)`` over the ranks, from the
             last rank's start to the last rank's end, divided by the calls it timed (1 in eager, ``ingraph_calls`` of
             the meta file in graph mode), and the median of that over the calls and rounds. A rank that started
             early only waits for the others, and that wait is not the backend's
    p90      the 90th percentile of the same values: the tail a decode step can run into
    n_rounds how many CSV files (rounds) the row pools
    n_calls  how many timed calls the row pools, over the rounds
    precision_error  the largest ``precision_error`` of the rows over the rounds and ranks
    lossy    ``precision_error`` is above ``--max-precision-error``

and ``champions_<mode>.csv`` has one row per size:

    size  champion  timing_champion  runner_up  timing_runner_up  third  timing_third  gain_pct  <the setup: tp_size, ...>

A lossy backend does not compete unless ``--allow-lossy``, and the ones the filter left out are printed under the
table, with how often they beat the champion anyway. The champion is the backend with the smallest ``timing`` (ties
go to the smaller name), the runner-up and the third are the next two by ``timing``, and ``gain_pct`` is how much
faster the champion is than the runner-up, in percent of the runner-up's timing. A size that fewer backends ran has
the missing places empty.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from sglang.auto_tune.round import (
    COLUMNS,
    META_KEYS,
    csv_files,
    merge_meta,
    read_meta,
    read_notes,
)


def _last_arrival(csv: Path, mode: str) -> pd.DataFrame:
    """Per (size, iter) of one CSV, the ``timing``: microseconds per all-reduce at the last arrival."""
    raw = pd.read_csv(csv)
    missing = [column for column in COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(
            f"{csv} lacks the columns {missing}: it was not written by this version of the worker"
        )
    calls = 1
    if mode == "graph":
        meta = read_meta(csv)
        if "ingraph_calls" not in meta:
            raise ValueError(
                f"{csv} has no .meta.json, so the all-reduces in one graph replay are unknown"
            )
        calls = int(meta["ingraph_calls"])
    grouped = raw.groupby(["size", "iter"])
    timing = (grouped["t1"].max() - grouped["t0"].max()) * 1e6 / calls
    worst = raw.groupby("size")["precision_error"].max()
    median_err = raw.groupby("size")["precision_error"].median().rename("median_error")
    return (
        timing.rename("timing")
        .reset_index()
        .join(worst, on="size")
        .join(median_err, on="size")
        .assign(run=str(csv))
    )


def summarize(
    raw_dirs: Sequence[str | Path], max_precision_error: float
) -> Dict[str, pd.DataFrame]:
    """mode -> the summary frame, from every raw CSV under ``raw_dirs``."""
    pooled = [
        _last_arrival(csv, mode).assign(backend=backend, mode=mode)
        for backend, mode, csv in csv_files(raw_dirs)
    ]
    if not pooled:
        return {}
    everything = pd.concat(pooled, ignore_index=True)
    result = {}
    for mode, frame in everything.groupby("mode"):
        by_row = frame.groupby(["backend", "size"])
        table = pd.DataFrame(
            {
                "timing": by_row["timing"].median(),
                "p90": by_row["timing"].quantile(0.9),
                "n_rounds": by_row["run"].nunique(),
                "n_calls": by_row["timing"].size(),
                "precision_error": by_row["precision_error"].max(),
                "median_error": by_row["median_error"].median(),
            }
        ).reset_index()
        table["lossy"] = table["precision_error"] > max_precision_error
        ordered = table.sort_values(["size", "timing", "backend"]).reset_index(
            drop=True
        )
        result[str(mode)] = ordered
    return result


def _setups(raw_dirs: Sequence[str | Path]) -> Dict[str, Dict[str, str]]:
    """mode -> the one setup its raw CSVs were measured in. ValueError when they differ."""
    metas: Dict[str, List[Dict[str, str]]] = {}
    for _, mode, csv in csv_files(raw_dirs):
        metas.setdefault(mode, []).append(read_meta(csv))
    merged = {}
    for mode, found in metas.items():
        try:
            merged[mode] = merge_meta(found)
        except ValueError as error:
            raise ValueError(f"{mode}: {error}") from None
    return merged


def _csvs_without_meta(raw_dirs: Sequence[str | Path]) -> List[Path]:
    """The raw CSVs with no ``.meta.json``, whose setup is unknown and so does not constrain the pool."""
    return [csv for _, _, csv in csv_files(raw_dirs) if not read_meta(csv)]


def _notes_table(raw_dirs: Sequence[str | Path]) -> pd.DataFrame:
    """Why backends are missing or ran degraded: a row per backend, mode, stage and reason, counted over rounds."""
    columns = ["backend", "mode", "stage", "reason"]
    found = read_notes(raw_dirs)
    if not found:
        return pd.DataFrame(columns=[*columns, "count"])
    frame = pd.DataFrame(found).fillna("")[columns]
    return frame.groupby(columns, sort=True).size().rename("count").reset_index()


def _champions(summary: pd.DataFrame, allow_lossy: bool) -> pd.DataFrame:
    """Per size the champion and runner-up by ``timing``, sizes ascending. See the module docstring."""
    places = (
        ("champion", "timing_champion", "median_error_champion"),
        ("runner_up", "timing_runner_up", "median_error_runner_up"),
    )
    candidates = summary if allow_lossy else summary[~summary["lossy"]]
    rows = []
    for size, group in candidates.groupby("size"):
        ranked = group.sort_values(["timing", "backend"]).reset_index(drop=True)
        placed = [row for _, row in ranked.iterrows()]
        row: Dict[str, Any] = {"size": int(size)}
        for (name, timing, err), backend in zip(places, placed + [None] * len(places)):
            row[name] = None if backend is None else str(backend["backend"])
            row[timing] = None if backend is None else float(backend["timing"])
            row[err] = None if backend is None else float(backend["median_error"])
        second = row["timing_runner_up"]
        row["gain_pct"] = (
            None
            if second is None
            else (second - row["timing_champion"]) / second * 100
        )
        rows.append(row)
    columns = [
        "size",
        "champion",
        "runner_up",
        "timing_champion",
        "timing_runner_up",
        "median_error_champion",
        "median_error_runner_up",
        "gain_pct",
    ]
    return pd.DataFrame(rows, columns=columns)


def _summary_json(
    mode: str,
    champions: pd.DataFrame,
    setup: Dict[str, str],
    allow_lossy: bool,
    notes: pd.DataFrame,
    timestamp: str,
) -> Dict[str, Any]:
    """One JSON payload per mode: metadata, per-size champion/runner-up records, and notes."""
    mode_notes = (
        notes[(notes["mode"] == "") | (notes["mode"] == mode)]
        if not notes.empty
        else notes
    )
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
            "allow_lossy": allow_lossy,
        },
        "champions_by_size": [
            {
                "size": int(row["size"]),
                "champion": None if pd.isna(row["champion"]) else str(row["champion"]),
                "runner_up": (
                    None if pd.isna(row["runner_up"]) else str(row["runner_up"])
                ),
                "timing_champion": (
                    None
                    if pd.isna(row["timing_champion"])
                    else float(row["timing_champion"])
                ),
                "timing_runner_up": (
                    None
                    if pd.isna(row["timing_runner_up"])
                    else float(row["timing_runner_up"])
                ),
                "median_error_champion": (
                    None
                    if pd.isna(row["median_error_champion"])
                    else float(row["median_error_champion"])
                ),
                "median_error_runner_up": (
                    None
                    if pd.isna(row["median_error_runner_up"])
                    else float(row["median_error_runner_up"])
                ),
                "gain_pct": (
                    None if pd.isna(row["gain_pct"]) else float(row["gain_pct"])
                ),
            }
            for _, row in champions.iterrows()
        ],
        "notes": mode_notes.to_dict(orient="records") if not mode_notes.empty else [],
    }


def _excluded(summary: pd.DataFrame, champions: pd.DataFrame) -> pd.DataFrame:
    """Per backend the lossy filter kept out of the champion table: how wrong it is and where it was faster anyway.

    ``sizes`` is how many sizes it ran, ``faster_at`` how many of them it beat the champion at and ``best_gain_pct``
    by how much at its best size. Its per-size timings stay in ``summary_<mode>.csv``.
    """
    lossy = summary[summary["lossy"]].copy()
    best = champions.set_index("size")["timing_champion"].reindex(lossy["size"])
    lossy["gain_pct"] = (
        (best.to_numpy() - lossy["timing"].to_numpy()) / best.to_numpy() * 100
    )
    table = lossy.groupby("backend").agg(
        sizes=("size", "count"),
        precision_error=("precision_error", "max"),
        faster_at=("gain_pct", lambda gains: int((gains > 0).sum())),
        best_gain_pct=("gain_pct", "max"),
    )  # fmt: skip
    return table.reset_index().sort_values(
        ["faster_at", "backend"], ascending=[False, True]
    )


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "raw_dirs", nargs="+", help="raw results dirs, or <backend>_<mode> directories"
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="where summary_<mode>.csv and champions_<mode>.csv go",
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
    except ValueError as error:
        sys.exit(
            f"{error}. Summarize the raw directories of one setup and one version at a time."
        )
    if not summaries:
        if not notes.empty:
            print(notes.to_string(index=False), file=sys.stderr)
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
        for csv in unknown:
            print(f"  {csv}", file=sys.stderr)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for mode, summary in summaries.items():
        table = _champions(summary, args.allow_lossy)
        excluded = pd.DataFrame() if args.allow_lossy else _excluded(summary, table)
        for size in sorted(set(summary["size"]) - set(table["size"])):
            print(
                f"{mode}: no champion at {size} bytes, every backend there is lossy (--allow-lossy)",
                file=sys.stderr,
            )
        summary.to_csv(out / f"summary_{mode}.csv", index=False)
        payload = _summary_json(
            mode,
            table,
            modes_setup.get(mode, {}),
            args.allow_lossy,
            notes,
            timestamp,
        )
        json_path = out / f"summary_{mode}.json"
        json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\n{mode}: champion and runner-up (microseconds per call)")
        print(table.to_string(index=False))
        if not excluded.empty:
            print(
                f"\n{mode}: left out of that table as lossy, precision_error above {args.max_precision_error}. "
                f"faster_at counts the sizes where the backend beat the champion above, best_gain_pct is its "
                f"largest lead there, and --allow-lossy lets them compete."
            )
            print(excluded.to_string(index=False))
        print(f"wrote {out / f'summary_{mode}.csv'} and {json_path}")
    if not notes.empty:
        print(
            "\nWhy backends are missing or ran with defaults (notes.jsonl of the raw results):"
        )
        print(notes.to_string(index=False))


if __name__ == "__main__":
    main()
