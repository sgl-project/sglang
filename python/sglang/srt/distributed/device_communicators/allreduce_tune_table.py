"""Read the all-reduce tune table the tuner writes: which communicator won at which message size.

``python -m sglang.auto_tune.summary_round`` writes one ``summary_<mode>.json`` per mode. The
eager one goes in ``SGLANG_TUNED_EAGER_CONFIG``, the graph one in ``SGLANG_TUNED_GRAPH_CONFIG``.
The server reads

    metadata            ``mode``, ``tp_size``, ``architecture``, ``fly_algorithm`` and the pins
    champions_by_size   ``size`` in bytes and ``champion`` of every row
    openers             per champion, the ``ScannedParams`` the tuner opened it with

A table that does not fit this process is refused as a whole, with a warning, and the built-in
all-reduce order stays. A table measured on another AITER or SGLang commit is used, with one
warning per pin. ``tuned_allreduce`` opens the champions and runs them.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import logging
import os
from typing import Any, Dict, Optional, Tuple

import msgspec
import torch

from sglang.auto_tune.scan_comms import tree_commit

logger = logging.getLogger(__name__)


class TuneTable(msgspec.Struct, frozen=True):
    """One mode's champions, smallest size first."""

    source: str
    fly_algorithm: str
    pins: Dict[str, str]  # package -> commit it was measured on
    rows: Tuple[Tuple[int, str], ...]  # (size in bytes, champion)
    openers: Dict[str, Dict[str, Any]]  # champion -> ScannedParams


def _architecture() -> str:
    """This GPU as the tuner records it, "" when there is none to ask."""
    if torch.version.hip is None:
        return "cuda"
    if not torch.cuda.is_available():
        return ""
    device = torch.cuda.current_device()
    return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]


@functools.cache
def _running_commit(package: str) -> str:
    """The commit of the checkout ``package`` is imported from, "unknown" outside a git tree."""
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.origin:
        return "unknown"
    return tree_commit(os.path.dirname(os.path.realpath(spec.origin))) or "unknown"


def _warn_on_other_pins(table: TuneTable) -> None:
    """Warn once per process and pin when the table was measured on another commit than the one running.

    The path is left out, so the eager and the graph table of one sweep give one warning per pin.
    """
    for package, measured in table.pins.items():
        running = _running_commit(package)
        if measured != running:
            logger.warning_once(
                "[AR] The all-reduce tune table was measured on %s %s, this server runs %s. "
                "Its champions may not be the fastest here.",
                package,
                measured,
                running,
            )


def _parse(path: str, world_size: int, mode: str) -> TuneTable:
    """The table in ``path``. ValueError says why it cannot be used here."""
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    try:
        setup = payload["metadata"]
        rows = tuple(
            sorted(
                (int(row["size"]), str(row["champion"]))
                for row in payload["champions_by_size"]
            )
        )
        # Absent from a summary of raw results older than the openers.
        openers = payload.get("openers", {})
        measured = {key: str(setup[key]) for key in ("mode", "tp_size", "architecture")}
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError(
            f"it is not a summary_<mode>.json of the tuner: {error!r}"
        ) from None
    if not rows:
        raise ValueError("it has no champions")
    here = {
        "mode": mode,
        "tp_size": str(world_size),
        "architecture": _architecture() or measured["architecture"],
    }
    differing = [
        f"{key} {measured[key] or 'unknown'}, not {here[key]}"
        for key in here
        if measured[key] != here[key]
    ]
    if differing:
        raise ValueError(f"it was measured for {'; '.join(differing)}")
    unopenable = sorted({name for _, name in rows} - set(openers))
    if unopenable:
        raise ValueError(
            f"it does not say how to open {', '.join(unopenable)}: run the tuner again"
        )
    pins = {
        package: setup.get(f"{package}_pin") or "unknown"
        for package in ("aiter", "sglang")
    }
    return TuneTable(path, setup.get("fly_algorithm") or "mesh", pins, rows, openers)


def load_tune_table(
    path: Optional[str], world_size: int, mode: str
) -> Optional[TuneTable]:
    """The ``mode`` table in ``path``, None when it is unset or cannot be used here."""
    if not path:
        return None
    try:
        table = _parse(path, world_size, mode)
    except (OSError, ValueError) as error:
        logger.warning(
            "[AR] Not using the %s tune table %s: %s. The built-in order stays.",
            mode,
            path,
            error,
        )
        return None
    _warn_on_other_pins(table)
    return table
