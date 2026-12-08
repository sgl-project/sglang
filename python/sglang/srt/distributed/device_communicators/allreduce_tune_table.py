"""Load an all-reduce tune table and pick a communicator class for a message size.

``python -m sglang.auto_tune.summarize_allreduce`` writes ``champions_<mode>.csv``
for each mode it found raw results for. The columns are ``size`` (message size in
bytes), ``champion``, ``timing_champion``, ``runner_up`` and ``timing_runner_up``.
The server reads ``size`` and ``champion``. ``champion`` is the full class name the
tuner timed, for example
``sglang.srt.distributed.device_communicators.pynccl.PyNcclCommunicator``. The
server opens one communicator per class and calls the collective that class
defines; ``tuned_allreduce`` finds that collective from the class itself.

A file named ``champions_eager.csv`` goes in ``SGLANG_TUNED_EAGER_CONFIG``; a file
named ``champions_graph.csv`` goes in ``SGLANG_TUNED_GRAPH_CONFIG``. The mode is
read from the ``_eager`` / ``_graph`` suffix of the file name, and a file in the
other variable is used with a warning. Either variable may be unset, which keeps
the built-in order for that stage.

Message sizes at runtime are not the handful of sizes that were measured, so
a call uses the largest measured size that does not exceed the tensor. A
tensor smaller than every row uses the smallest row.

The CSV does not record the tensor-parallel size, the QuickReduce codec or the
FlyDSL schedule it was measured with. ``QuickAllReduce`` reads its codec from
``ROCM_QUICK_REDUCE_QUANTIZATION`` / ``AITER_QUICK_REDUCE_QUANTIZATION`` at
construction, so export the same value the tuner ran with. FlyDSL opens as
``mesh``.
"""

from __future__ import annotations

import csv
import logging
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# One read and one log per (path, world size). Several groups share a table.
_LOAD_CACHE: Dict[Tuple[str, int], Optional["AllreduceTuneTable"]] = {}

# Groups whose all-reduce is the tensor-parallel reduction the tuner measured.
TUNE_TABLE_GROUPS = frozenset({"tp", "attention_tp", "moe_tp", "shared_experts_tp"})


@dataclass(frozen=True)
class TuneRow:
    size_bytes: int
    class_name: str
    dtype: str


class AllreduceTuneTable:
    def __init__(
        self,
        rows: Sequence[TuneRow],
        tp_size: Optional[int],
        mode: Optional[str],
        source: str,
        qr_quant: Optional[str] = None,
        qr_cast_bf16_to_fp16: Optional[bool] = None,
        fly_algorithm: str = "mesh",
    ) -> None:
        self.rows: Tuple[TuneRow, ...] = tuple(
            sorted(rows, key=lambda row: row.size_bytes)
        )
        self.tp_size: Optional[int] = tp_size
        self.mode: Optional[str] = mode
        self.source: str = source
        self.qr_quant: Optional[str] = qr_quant
        self.qr_cast_bf16_to_fp16: Optional[bool] = qr_cast_bf16_to_fp16
        self.fly_algorithm: str = fly_algorithm
        self._cache: Dict[Tuple[int, str], str] = {}

    def class_names(self) -> Tuple[str, ...]:
        """Full class names named by at least one row, smallest size first."""
        return tuple(dict.fromkeys(row.class_name for row in self.rows))

    def class_for(self, nbytes: int, dtype: str) -> str:
        key = (nbytes, dtype)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        matched = [row for row in self.rows if not row.dtype or row.dtype == dtype]
        rows = matched or list(self.rows)
        chosen = rows[0]
        for row in rows:
            if row.size_bytes <= nbytes:
                chosen = row
            else:
                break
        self._cache[key] = chosen.class_name
        return chosen.class_name


_REQUIRED_COLUMNS = ("size", "champion")
_MODE_SUFFIX = re.compile(r"_(eager|graph)\.csv$")


def load_allreduce_tune_table(
    path: Optional[str],
    world_size: int,
    expected_mode: str,
) -> Optional[AllreduceTuneTable]:
    """Read one ``champions_<mode>.csv``. ``expected_mode`` is ``"eager"`` or ``"graph"``."""
    if not path:
        return None
    key = (path, world_size)
    if key in _LOAD_CACHE:
        return _LOAD_CACHE[key]
    _LOAD_CACHE[key] = None
    if not os.path.isfile(path):
        logger.warning(
            "[AR] Tune table %s does not exist. Using the built-in order.", path
        )
        return None

    rows: List[TuneRow] = []
    try:
        with open(path, newline="") as fh:
            reader = csv.DictReader(fh)
            missing = [name for name in _REQUIRED_COLUMNS if name not in (reader.fieldnames or [])]
            if missing:
                logger.warning(
                    "[AR] Tune table %s has no %s column. Using the built-in order.",
                    path,
                    ", ".join(missing),
                )
                return None
            for entry in reader:
                try:
                    champion = (entry["champion"] or "").strip()
                    if not champion:
                        raise ValueError("empty champion")
                    rows.append(
                        TuneRow(
                            size_bytes=int(entry["size"]),
                            class_name=champion,
                            dtype="",
                        )
                    )
                except (TypeError, ValueError) as exc:
                    logger.warning(
                        "[AR] Skipping row %d of tune table %s: %s",
                        reader.line_num,
                        path,
                        exc,
                    )
    except (OSError, csv.Error) as exc:
        logger.warning("[AR] Could not read tune table %s: %s", path, exc)
        return None
    if not rows:
        logger.warning(
            "[AR] Tune table %s has no rows. Using the built-in order.", path
        )
        return None

    named = _MODE_SUFFIX.search(os.path.basename(path))
    mode = named.group(1) if named else None
    if mode is not None and mode != expected_mode:
        # Still used: the file is the user's choice. The warning is there
        # because eager and graph timings of AITER differ by the copy-in.
        logger.warning(
            "[AR] Tune table %s was measured in %s mode but is set as the %s "
            "table.",
            path,
            mode,
            expected_mode,
        )

    table = AllreduceTuneTable(rows, None, mode, path)
    logger.info(
        "[AR] %s tune table %s: %s",
        expected_mode,
        path,
        ", ".join(f"{row.size_bytes}B->{row.class_name}" for row in table.rows),
    )
    _LOAD_CACHE[key] = table
    return table
