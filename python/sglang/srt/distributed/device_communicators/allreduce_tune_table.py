"""Load an all-reduce tune table and pick a communicator class for a message size.

``python -m sglang.auto_tune.summary_round`` writes ``champions_<mode>.csv`` for
each mode it found raw results for. The columns are ``size`` (message size in
bytes), ``champion``, ``timing_champion``, ``runner_up``, ``timing_runner_up``,
``third``, ``timing_third`` and ``gain_pct``. The server reads ``size`` and
``champion``, and ignores the rest.

``champion`` is the full class name the tuner timed, for example
``sglang.srt.distributed.device_communicators.pynccl.PyNcclCommunicator``, and
``<class name>@<regime>`` for a class the tuner ran at two regimes, such as
``...quick_all_reduce.QuickAllReduce@FP``. ``tuned_allreduce`` splits that name:
it opens one communicator per class and regime the table names, so one table may
hold both codecs of QuickReduce, and finds the collective from the class itself.

A file named ``champions_eager.csv`` goes in ``SGLANG_TUNED_EAGER_CONFIG``; a file
named ``champions_graph.csv`` goes in ``SGLANG_TUNED_GRAPH_CONFIG``. The mode is
read from the ``_eager`` / ``_graph`` suffix of the file name, and a file in the
other variable is used with a warning. Either variable may be unset, which keeps
the built-in order for that stage.

Message sizes at runtime are not the handful of sizes that were measured, so
a call uses the largest measured size that does not exceed the tensor. A
tensor smaller than every row uses the smallest row.

The tuner also writes the setup it measured in, as constant columns after
``gain_pct``: ``tp_size``, ``gfx``, ``partition``, ``aiter_pin``, ``qr_quant``,
``qr_cast_bf16_to_fp16`` and ``fly_algorithm``. When they are there, a table for
another ``tp_size`` or another ``gfx`` arch is refused, and ``qr_quant``,
``qr_cast_bf16_to_fp16`` and ``fly_algorithm`` are kept beside the champions:
``QuickAllReduce`` reads its codec from the environment at construction, and a
champion without an ``@`` regime does not carry the codec, nor does any name
carry the FlyDSL schedule (``mesh`` or ``ring``) that ``QuickAllReduceInt4`` and
``FlyQuickAllReduce`` take. A CSV without them is still read: QuickReduce then
uses the codec of its own regime, or the one the server's environment sets, and
FlyDSL opens as ``mesh``. ``partition`` and ``aiter_pin`` are logged, not
checked.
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
    champion: str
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

    def champions(self) -> Tuple[str, ...]:
        """Champions named by at least one row, smallest size first, as the CSV spells them."""
        return tuple(dict.fromkeys(row.champion for row in self.rows))

    def champion_for(self, nbytes: int, dtype: str) -> str:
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
        self._cache[key] = chosen.champion
        return chosen.champion


_REQUIRED_COLUMNS = ("size", "champion")
_SETUP_KEYS = (
    "tp_size",
    "gfx",
    "partition",
    "aiter_pin",
    "qr_quant",
    "qr_cast_bf16_to_fp16",
    "fly_algorithm",
)
_MODE_SUFFIX = re.compile(r"_(eager|graph)\.csv$")


def _current_gfx() -> str:
    """GPU architecture of this process, for example ``gfx950``. Empty when it cannot be told."""
    try:
        import torch

        if torch.version.hip is None or not torch.cuda.is_available():
            return ""
        return torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    except (ImportError, RuntimeError):
        return ""


def _setup(entry: Dict[str, str], key: str) -> Optional[str]:
    """One column of the setup the tuner recorded, None when the CSV has no such column or it is empty."""
    value = (entry.get(key) or "").strip()
    return value or None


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
    setup: Dict[str, str] = {}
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
                if not setup:
                    setup = {key: value for key in _SETUP_KEYS if (value := _setup(entry, key))}
                try:
                    champion = (entry["champion"] or "").strip()
                    if not champion:
                        raise ValueError("empty champion")
                    rows.append(
                        TuneRow(
                            size_bytes=int(entry["size"]),
                            champion=champion,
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

    try:
        tp_size = int(setup["tp_size"]) if "tp_size" in setup else None
        qr_cast = None if "qr_cast_bf16_to_fp16" not in setup else bool(int(setup["qr_cast_bf16_to_fp16"]))
    except ValueError as exc:
        logger.warning("[AR] Tune table %s has a bad setup column: %s. Using the built-in order.", path, exc)
        return None
    if tp_size is not None and tp_size != world_size:
        logger.warning(
            "[AR] Tune table %s is for tp=%s, this group has world size %s. "
            "Using the built-in order.",
            path,
            tp_size,
            world_size,
        )
        return None
    gfx = _current_gfx()
    if "gfx" in setup and gfx and setup["gfx"] != gfx:
        logger.warning(
            "[AR] Tune table %s was measured on %s, this GPU is %s. "
            "Using the built-in order.",
            path,
            setup["gfx"],
            gfx,
        )
        return None
    fly_algorithm = setup.get("fly_algorithm", "mesh")
    if fly_algorithm not in ("mesh", "ring"):
        logger.warning(
            "[AR] Tune table %s has fly_algorithm=%s. FlyDSL opens as mesh.",
            path,
            fly_algorithm,
        )
        fly_algorithm = "mesh"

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

    table = AllreduceTuneTable(
        rows,
        tp_size,
        mode,
        path,
        qr_quant=setup.get("qr_quant"),
        qr_cast_bf16_to_fp16=qr_cast,
        fly_algorithm=fly_algorithm,
    )
    logger.info(
        "[AR] %s tune table %s (setup: %s): %s",
        expected_mode,
        path,
        ", ".join(f"{key}={value}" for key, value in setup.items()) or "not recorded",
        ", ".join(f"{row.size_bytes}B->{row.champion}" for row in table.rows),
    )
    _LOAD_CACHE[key] = table
    return table
