"""The raw results of the all-reduce timed benchmark: where they are written and how they are read back.

One ``timed_benchmark`` process (a torchrun) times one backend in one mode ``--n-iter`` times back to back, keeps the
``iterations`` frame of all its ranks for every round in memory, and writes one CSV when the last round is done. The
layout is

    <raw results dir>/<backend>_<mode>/<backend>_<timestamp>.csv

``backend`` is the full class name the scan returns, for example
``aiter.dist.device_communicators.custom_all_reduce.CustomAllreduce``, and ``mode`` is ``eager`` or ``graph``. The
file name's timestamp is when the CSV was written. Repeated runs of the same backend and mode add files to the same
directory. The frame has one row per timed call and rank:

    timestamp  when the round that timed the row ended, ``YYYY-MM-DDTHH:MM:SS.mmm`` local time: the same on every
               row of a round, and what tells the ``--n-iter`` rounds of a CSV apart
    it     call number within the size, from 0, restarting in every round
    rank   the rank that timed it
    size   the message size in bytes
    t0     time.perf_counter() seconds before the call, with the device idle
    t1     time.perf_counter() seconds after the call, once the device finished
    calls  all-reduces between t0 and t1: 1 eager, ``--ingraph-calls`` for a graph replay
    dev_us   microseconds the same ``calls`` took on the device, measured in a second pass with the launch queue
             kept ahead of the GPU, so no synchronize and no launch gap is in it. Empty for the first call of
             every burst and for a run started with ``--no-device-time``
    rel_l2   the backend's output against a float32 ``dist.all_reduce`` of the same input: ||out - ref|| / ||ref||
             (``inf`` when the output is not finite), the same on every row of a rank and size
    max_abs  the largest absolute difference of that comparison
    graph_rel_l2, graph_max_abs
             the same two numbers for a graph replay against the same calls launched eagerly, which is the path
             graph mode times. Empty in eager mode

Beside every CSV is ``<csv name>.meta.json`` with the setup the run measured (see ``run_meta``): tp size, gfx arch,
partition mode, aiter pin and the QuickReduce and FlyDSL options.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import pandas as pd

from sglang.auto_tune.allreduce_tuner import MODES

COLUMNS = (
    "timestamp",
    "it",
    "rank",
    "size",
    "t0",
    "t1",
    "calls",
    "dev_us",
    "rel_l2",
    "max_abs",
    "graph_rel_l2",
    "graph_max_abs",
)
_BACKEND_NAME = re.compile(r"[\w.\-]+")


class RawResults:
    """The layout of the raw results on disk."""

    @staticmethod
    def directory(raw_dir: str | Path, backend: str, mode: str) -> Path:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if not _BACKEND_NAME.fullmatch(backend):
            raise ValueError(
                f"backend {backend!r} is not a class name that can name a directory"
            )
        return Path(raw_dir) / f"{backend}_{mode}"

    @staticmethod
    def timestamp(now: Optional[float] = None) -> str:
        """``now`` (default: the current time) as ``YYYY-MM-DDTHH:MM:SS.mmm`` local time, the ``timestamp`` column."""
        seconds = time.time() if now is None else now
        return (
            time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(seconds))
            + f".{int(seconds * 1000) % 1000:03d}"
        )

    @staticmethod
    def write(
        iterations: pd.DataFrame,
        raw_dir: str | Path,
        backend: str,
        mode: str,
        now: Optional[float] = None,
    ) -> Path:
        """Write ``iterations`` as ``<raw_dir>/<backend>_<mode>/<backend>_<timestamp>.csv`` and return the path.

        Without a ``timestamp`` column in ``iterations``, every row gets ``now`` (default: the current time) as it.
        """
        if "timestamp" not in iterations.columns:
            iterations = iterations.assign(timestamp=RawResults.timestamp(now))
        missing = [column for column in COLUMNS if column not in iterations.columns]
        if missing:
            raise ValueError(f"the iterations frame lacks the columns {missing}")
        frame = iterations.loc[:, list(COLUMNS)]
        folder = RawResults.directory(raw_dir, backend, mode)
        folder.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%S", time.localtime(now))
        path = folder / f"{backend}_{stamp}.csv"
        # mode "x": two runs in the same second must not overwrite each other's data
        frame.to_csv(path, index=False, mode="x")
        return path

    @staticmethod
    def files(paths: List[str | Path]) -> Iterator[Tuple[str, str, Path]]:
        """(backend, mode, csv path) of every raw CSV under ``paths``.

        A path is a ``<backend>_<mode>`` directory, or a directory of such directories, for example the raw results
        dir itself. A directory whose name does not end in ``_eager`` or ``_graph`` is not a result and is skipped.
        """
        for path in map(Path, paths):
            folders = (
                [path]
                if any(path.glob("*.csv"))
                else sorted(p for p in path.iterdir() if p.is_dir())
            )
            for folder in folders:
                backend, _, mode = folder.name.rpartition("_")
                if mode not in MODES or not backend:
                    continue
                for csv in sorted(folder.glob("*.csv")):
                    yield backend, mode, csv

    @staticmethod
    def read(paths: List[str | Path]) -> Iterator[Tuple[str, str, Path, pd.DataFrame]]:
        """(backend, mode, csv path, frame) of every raw CSV under ``paths``, see ``files``.

        A CSV written before a column existed does not have it: the accuracy columns and ``dev_us`` are both
        younger than the format, so a reader must cope with either missing.
        """
        for backend, mode, csv in RawResults.files(paths):
            yield backend, mode, csv, pd.read_csv(csv)

    @staticmethod
    def write_meta(csv: Path, meta: Dict[str, str]) -> Path:
        """Write the setup of the run beside its CSV, as ``<csv name>.meta.json``."""
        path = csv.with_name(csv.name + ".meta.json")
        path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        return path

    @staticmethod
    def read_meta(csv: Path) -> Dict[str, str]:
        """The setup written beside ``csv``, empty for a CSV that has none."""
        path = csv.with_name(csv.name + ".meta.json")
        return json.loads(path.read_text()) if path.is_file() else {}
