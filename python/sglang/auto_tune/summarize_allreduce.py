"""Summarize the raw results of the all-reduce timed benchmark into one table per mode and the champions.

    python -m sglang.auto_tune.summarize_allreduce <raw dir> [<raw dir> ...] --output-dir out

A raw dir is the raw results dir of the runs, or one ``<backend>_<mode>`` directory in it (see ``raw_results``). Every
CSV found is used, so the repeated runs of a backend, which the launcher starts in a rotated order, are pooled.

For each mode, ``summary_<mode>.csv`` has one row per backend and size:

    backend  the full class name of the communicator
    size     message size in bytes
    timing   microseconds per all-reduce: the median over all iterations of the slowest rank's t1 - t0 in that
             iteration (divided by the calls between t0 and t1, 1 in eager and the graph's call count in graph mode)
    p90      the 90th percentile of the same per-iteration values: the tail a decode step can run into
    runs     how many CSV files (runs) the row pools

and ``champions_<mode>.csv`` has one row per size: the champion, the runner-up and their timings, both from ``timing``.
A size that only one backend ran has no runner-up.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

from sglang.auto_tune.raw_results import RawResults

_SUMMARY_COLUMNS = ["backend", "size", "timing", "p90", "runs"]
_CHAMPION_COLUMNS = ["size", "champion", "timing_champion", "runner_up", "timing_runner_up"]


class Summary:
    """Turns raw iteration frames into the summary and champion tables."""

    @staticmethod
    def per_iteration(raw: pd.DataFrame) -> pd.DataFrame:
        """One row per (size, it): microseconds per call of the slowest rank in that iteration."""
        duration = (raw["t1"] - raw["t0"]) * 1e6 / raw["calls"]
        return duration.groupby([raw["size"], raw["it"]]).max().rename("duration").reset_index()

    @staticmethod
    def summaries(raw_dirs: List[str | Path]) -> Dict[str, pd.DataFrame]:
        """mode -> the summary frame, from every raw CSV under ``raw_dirs``."""
        pooled = []
        for backend, mode, csv, raw in RawResults.read(raw_dirs):
            durations = Summary.per_iteration(raw)
            pooled.append(durations.assign(backend=backend, mode=mode, run=str(csv)))
        if not pooled:
            return {}
        everything = pd.concat(pooled, ignore_index=True)
        result = {}
        for mode, frame in everything.groupby("mode"):
            grouped = frame.groupby(["backend", "size"])["duration"]
            table = pd.DataFrame(
                {
                    "timing": grouped.median(),
                    "p90": grouped.quantile(0.9),
                    "runs": frame.groupby(["backend", "size"])["run"].nunique(),
                }
            ).reset_index()
            result[str(mode)] = table.sort_values(["size", "timing", "backend"]).reset_index(drop=True)[_SUMMARY_COLUMNS]
        return result

    @staticmethod
    def champions(summary: pd.DataFrame) -> pd.DataFrame:
        """Per size the champion and the runner-up by ``timing``. Ties go to the smaller backend name."""
        rows = []
        for size, group in summary.groupby("size"):
            ranked = group.sort_values(["timing", "backend"]).reset_index(drop=True)
            second = ranked.iloc[1] if len(ranked) > 1 else None
            rows.append(
                {
                    "size": size,
                    "champion": ranked.loc[0, "backend"],
                    "timing_champion": ranked.loc[0, "timing"],
                    "runner_up": second["backend"] if second is not None else None,
                    "timing_runner_up": second["timing"] if second is not None else None,
                }
            )
        return pd.DataFrame(rows, columns=_CHAMPION_COLUMNS)


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("raw_dirs", nargs="+", help="raw results dirs, or <backend>_<mode> directories")
    parser.add_argument("--output-dir", default=".", help="where summary_<mode>.csv and champions_<mode>.csv go")
    args = parser.parse_args(argv)

    summaries = Summary.summaries(args.raw_dirs)
    if not summaries:
        sys.exit("no raw results found: expected <backend>_<eager|graph> directories with CSV files")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for mode, summary in summaries.items():
        champions = Summary.champions(summary)
        summary.to_csv(out / f"summary_{mode}.csv", index=False)
        champions.to_csv(out / f"champions_{mode}.csv", index=False)
        print(f"\n{mode}: champions and runner-ups (microseconds per call)")
        print(champions.to_string(index=False))
        print(f"wrote {out / f'summary_{mode}.csv'} and {out / f'champions_{mode}.csv'}")


if __name__ == "__main__":
    main()
