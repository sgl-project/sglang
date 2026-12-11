"""Summarize the raw results of the all-reduce timed benchmark into one table per mode and the champions.

    python -m sglang.auto_tune.summarize_allreduce <raw dir> [<raw dir> ...] --output-dir out

A raw dir is the raw results dir of the runs, or one ``<backend>_<mode>`` directory in it (see ``raw_results``). Every
CSV found is used. A CSV is one run of a backend in a mode (``--n-runs`` of the launcher gives several, each started
in a shuffled order) and holds its ``--n-iter`` back-to-back iterations, told apart by the ``timestamp`` column. The
runs and iterations are pooled. Runs measured in different setups (tp size, gfx arch, aiter pin,
QuickReduce options, see ``run_meta``) are not pooled: the summary stops and names what differs.

For each mode, ``summary_<mode>.csv`` has one row per backend and size:

    backend  the full class name of the communicator
    size     message size in bytes
    timing   microseconds per all-reduce: the median over all timed calls of all iterations and runs, on the basis
             below, divided by the calls the row timed (1 in eager, the graph's call count in graph mode)
    p90      the 90th percentile of the same values: the tail a decode step can run into
    basis    where ``timing`` and ``p90`` come from, the same for every row of a mode. ``device``: the CUDA-event
             span of the call in the queue-filled pass, which holds no synchronize and no launch gap, so it
             resolves the small sizes. ``host``: ``max(t1) - max(t0)`` over the ranks, from the last rank's
             arrival to the last rank's end, used when any row of the mode has no device time. A rank that left
             the barrier early only waits, and that wait is not the backend's, hence the last arrival
    host     the median host time per all-reduce, always, so the two bases can be compared
    n_runs   how many CSV files (runs) the row pools
    n_iter   the most iterations (told apart by the timestamp column) one of those CSVs holds. It is the launcher's
             ``--n-iter`` unless the torchrun raised and wrote only the iterations that had finished
    rel_l2   the largest relative L2 error against a float32 all-reduce over the iterations, runs and ranks (empty
             for raw results written before the check existed)
    graph_rel_l2  the same for a graph replay against the eager calls it captured, the check of the path graph
             mode times (empty in eager mode and for older raw results)
    lossy    ``rel_l2`` or ``graph_rel_l2`` is above ``--max-rel-l2``

and ``champions_<mode>.csv`` has one row per size:

    size  champion  timing_champion  runner_up  timing_runner_up  gain_pct  <the setup: tp_size, gfx, ...>

A lossy backend does not compete unless ``--allow-lossy``. The champion is the backend with the smallest ``timing``
(ties go to the smaller name), except that it must beat the champion of the size below by ``--min-gain`` percent to
replace it, so that neighbouring sizes do not flip on noise. ``gain_pct`` is how much faster the champion is than the
runner-up, in percent of the runner-up's timing; it is negative when the previous champion was kept although another
backend was a little faster. A size that only one backend ran has no runner-up.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

from sglang.auto_tune.raw_results import RawResults
from sglang.auto_tune.run_meta import RunMeta

_SUMMARY_COLUMNS = [
    "backend",
    "size",
    "timing",
    "p90",
    "basis",
    "host",
    "n_runs",
    "n_iter",
    "rel_l2",
    "graph_rel_l2",
    "lossy",
]
_CHAMPION_COLUMNS = [
    "size",
    "champion",
    "timing_champion",
    "runner_up",
    "timing_runner_up",
    "gain_pct",
]
DEFAULT_MAX_REL_L2 = 0.02
DEFAULT_MIN_GAIN_PCT = 3.0


class Summary:
    """Turns raw iteration frames into the summary and champion tables."""

    @staticmethod
    def per_iteration(raw: pd.DataFrame) -> pd.DataFrame:
        """One row per (timestamp, size, it): the microseconds per call of that iteration, on both bases.

        ``host`` runs from the last rank's arrival to the last rank's end, ``device`` is the largest ``dev_us`` of
        the ranks, and both are divided by the calls the row timed. ``device`` is NaN for an iteration the device
        pass dropped, and for a CSV written without that pass or before the column existed.

        ``it`` restarts in every iteration, the ``timestamp`` column tells the iterations of a CSV apart.
        A CSV written before that column existed is one iteration.
        """
        if "timestamp" not in raw.columns:
            raw = raw.assign(timestamp="")
        if "dev_us" not in raw.columns:
            raw = raw.assign(dev_us=float("nan"))
        grouped = raw.groupby(["timestamp", "size", "it"])
        calls = grouped["calls"].max()
        host = (grouped["t1"].max() - grouped["t0"].max()) * 1e6 / calls
        return pd.DataFrame(
            {"host": host, "device": grouped["dev_us"].max() / calls}
        ).reset_index()

    @staticmethod
    def accuracy(raw: pd.DataFrame) -> pd.DataFrame:
        """One row per size: the largest error of each accuracy column over the ranks.

        A column the CSV does not have is NaN: the eager check is older than the graph one, and a CSV may predate
        both.
        """
        columns = ["rel_l2", "graph_rel_l2"]
        absent = {
            column: float("nan") for column in columns if column not in raw.columns
        }
        return raw.assign(**absent).groupby("size")[columns].max().reset_index()

    @staticmethod
    def summaries(
        raw_dirs: List[str | Path], max_rel_l2: float = DEFAULT_MAX_REL_L2
    ) -> Dict[str, pd.DataFrame]:
        """mode -> the summary frame, from every raw CSV under ``raw_dirs``."""
        pooled, errors = [], []
        for backend, mode, csv, raw in RawResults.read(raw_dirs):
            durations = Summary.per_iteration(raw)
            pooled.append(durations.assign(backend=backend, mode=mode, run=str(csv)))
            errors.append(Summary.accuracy(raw).assign(backend=backend, mode=mode))
        if not pooled:
            return {}
        everything = pd.concat(pooled, ignore_index=True)
        accuracy = pd.concat(errors, ignore_index=True)
        result = {}
        for mode, frame in everything.groupby("mode"):
            by_row = frame.groupby(["backend", "size"])
            by_row_run = frame.groupby(["backend", "size", "run"])
            host = by_row["host"].median()
            # One basis for the whole mode: a device time of one backend and a host time of another are not
            # comparable, and the champion is picked by comparing them.
            basis = "device" if by_row["device"].median().notna().all() else "host"
            grouped = by_row[basis]
            worst = (
                accuracy[accuracy["mode"] == mode]
                .groupby(["backend", "size"])[["rel_l2", "graph_rel_l2"]]
                .max()
            )
            table = (
                pd.DataFrame(
                    {
                        "timing": grouped.median(),
                        "p90": grouped.quantile(0.9),
                        "basis": basis,
                        "host": host,
                        "n_runs": by_row["run"].nunique(),
                        "n_iter": by_row_run["timestamp"]
                        .nunique()
                        .groupby(["backend", "size"])
                        .max(),
                    }
                )
                .join(worst)
                .reset_index()
            )
            table["lossy"] = (table["rel_l2"] > max_rel_l2) | (
                table["graph_rel_l2"] > max_rel_l2
            )
            ordered = table.sort_values(["size", "timing", "backend"]).reset_index(
                drop=True
            )
            result[str(mode)] = ordered[_SUMMARY_COLUMNS]
        return result

    @staticmethod
    def setups(raw_dirs: List[str | Path]) -> Dict[str, Dict[str, str]]:
        """mode -> the one setup its raw CSVs were measured in. ValueError when they differ."""
        metas: Dict[str, List[Dict[str, str]]] = {}
        for _, mode, csv in RawResults.files(raw_dirs):
            metas.setdefault(mode, []).append(RawResults.read_meta(csv))
        merged = {}
        for mode, found in metas.items():
            try:
                merged[mode] = RunMeta.merge(found)
            except ValueError as error:
                raise ValueError(f"{mode}: {error}") from None
        return merged

    @staticmethod
    def champions(
        summary: pd.DataFrame,
        min_gain_pct: float = DEFAULT_MIN_GAIN_PCT,
        allow_lossy: bool = False,
    ) -> pd.DataFrame:
        """Per size the champion and the runner-up by ``timing``, sizes ascending. See the module docstring."""
        candidates = summary if allow_lossy else summary[~summary["lossy"]]
        rows = []
        previous = None
        for size, group in candidates.groupby("size"):
            ranked = group.sort_values(["timing", "backend"]).reset_index(drop=True)
            champion = ranked.iloc[0]
            if previous is not None and champion["backend"] != previous:
                kept = ranked[ranked["backend"] == previous]
                held = kept.iloc[0]["timing"] if len(kept) else None
                if (
                    held is not None
                    and (held - champion["timing"]) / held * 100 < min_gain_pct
                ):
                    champion = kept.iloc[0]
            others = ranked[ranked["backend"] != champion["backend"]]
            second = others.iloc[0] if len(others) else None
            rows.append(
                {
                    "size": size,
                    "champion": champion["backend"],
                    "timing_champion": champion["timing"],
                    "runner_up": second["backend"] if second is not None else None,
                    "timing_runner_up": second["timing"]
                    if second is not None
                    else None,
                    "gain_pct": (second["timing"] - champion["timing"])
                    / second["timing"]
                    * 100
                    if second is not None
                    else float("nan"),
                }
            )
            previous = champion["backend"]
        return pd.DataFrame(rows, columns=_CHAMPION_COLUMNS)


def main(argv: List[str] | None = None) -> None:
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
        "--max-rel-l2",
        type=float,
        default=DEFAULT_MAX_REL_L2,
        help="A backend whose relative L2 error, against a float32 all-reduce or between its graph and its eager "
        f"calls, exceeds this is lossy. Default {DEFAULT_MAX_REL_L2}.",
    )
    parser.add_argument(
        "--allow-lossy",
        action="store_true",
        help="Let lossy backends compete for the champion.",
    )
    parser.add_argument(
        "--min-gain",
        type=float,
        default=DEFAULT_MIN_GAIN_PCT,
        help="Percent a new champion must beat the champion of the size below by to replace it. "
        f"Default {DEFAULT_MIN_GAIN_PCT}, 0 turns it off.",
    )
    args = parser.parse_args(argv)

    summaries = Summary.summaries(args.raw_dirs, args.max_rel_l2)
    if not summaries:
        sys.exit(
            "no raw results found: expected <backend>_<eager|graph> directories with CSV files"
        )
    try:
        setups = Summary.setups(args.raw_dirs)
    except ValueError as error:
        sys.exit(f"{error}. Summarize the raw directories of one setup at a time.")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for mode, summary in summaries.items():
        champions = Summary.champions(summary, args.min_gain, args.allow_lossy)
        for size in sorted(set(summary["size"]) - set(champions["size"])):
            print(
                f"{mode}: no champion at {size} bytes, every backend there is lossy (--allow-lossy)",
                file=sys.stderr,
            )
        for key in RunMeta.KEYS:
            champions[key] = setups.get(mode, {}).get(key, "")
        summary.to_csv(out / f"summary_{mode}.csv", index=False)
        champions.to_csv(out / f"champions_{mode}.csv", index=False)
        print(f"\n{mode}: champions and runner-ups (microseconds per call)")
        print(champions.drop(columns=list(RunMeta.KEYS)).to_string(index=False))
        print(
            f"wrote {out / f'summary_{mode}.csv'} and {out / f'champions_{mode}.csv'}"
        )


if __name__ == "__main__":
    main()
