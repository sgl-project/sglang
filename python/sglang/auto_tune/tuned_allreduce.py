# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project

"""Run the all-reduce the tuner found fastest for each message size.

``python -m sglang.auto_tune.summary_round`` writes one ``summary_<mode>.json`` per mode. The
eager one goes in ``SGLANG_TUNED_EAGER_CONFIG``, the graph one in ``SGLANG_TUNED_GRAPH_CONFIG``.
``TunedAllReduce`` loads those JSON files directly into ``msgspec.Struct`` schemas, checks that
each table fits this process, and opens the champions through the tuner's own adapters
(``sglang.auto_tune.all_reduce_backends``) so the server runs each class the way it was timed.
"""

from __future__ import annotations

import bisect
import contextlib
import functools
import importlib.util
import json
import logging
import os
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple, Union

import msgspec
import torch
from torch.distributed import ProcessGroup

from sglang.auto_tune.all_reduce_backends import AllReduceBackend, agree, open_backend
from sglang.auto_tune.scan_comms import tree_commit
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Groups whose all-reduce is the tensor-parallel reduction the tuner measured.
TUNED_GROUPS = frozenset({"tp", "attention_tp", "moe_tp", "shared_experts_tp"})


class _Metadata(msgspec.Struct):
    mode: str
    tp_size: Union[int, str]
    architecture: str
    fly_algorithm: Optional[str] = None
    aiter_pin: Optional[str] = None
    sglang_pin: Optional[str] = None


class _ChampionRow(msgspec.Struct):
    size: int
    champion: str


class _SummaryFile(msgspec.Struct):
    metadata: _Metadata
    champions_by_size: Tuple[_ChampionRow, ...]
    # Absent from a summary of raw results older than the openers.
    openers: Dict[str, Dict[str, Any]] = msgspec.field(default_factory=dict)
    source: str = ""

    @property
    def rows(self) -> Tuple[Tuple[int, str], ...]:
        return tuple(
            sorted((row.size, row.champion) for row in self.champions_by_size)
        )

    @property
    def fly_algorithm(self) -> str:
        return self.metadata.fly_algorithm or "mesh"

    @property
    def pins(self) -> Dict[str, str]:
        return {
            "aiter": self.metadata.aiter_pin or "unknown",
            "sglang": self.metadata.sglang_pin or "unknown",
        }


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


def _warn_on_other_pins(summary: _SummaryFile) -> None:
    """Warn once per process and pin when the table was measured on another commit than the one running.

    The path is left out, so the eager and the graph table of one sweep give one warning per pin.
    """
    for package, measured in summary.pins.items():
        running = _running_commit(package)
        if measured != running:
            logger.warning_once(
                "[AR] The all-reduce tune table was measured on %s %s, this server runs %s. "
                "Its champions may not be the fastest here.",
                package,
                measured,
                running,
            )


def _parse(path: str, world_size: int, mode: str) -> _SummaryFile:
    """The summary in ``path``. ValueError says why it cannot be used here."""
    with open(path, "rb") as handle:
        raw = handle.read()
    try:
        summary = msgspec.json.decode(raw, type=_SummaryFile)
    except msgspec.DecodeError as error:
        raise ValueError(
            f"it is not a summary_<mode>.json of the tuner: {error!r}"
        ) from None
    summary.source = path
    rows = summary.rows
    if not rows:
        raise ValueError("it has no champions")
    measured = {
        "mode": str(summary.metadata.mode),
        "tp_size": str(summary.metadata.tp_size),
        "architecture": str(summary.metadata.architecture),
    }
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
    unopenable = sorted({name for _, name in rows} - set(summary.openers))
    if unopenable:
        raise ValueError(
            f"it does not say how to open {', '.join(unopenable)}: run the tuner again"
        )
    return summary


def load_tune_table(
    path: Optional[str], world_size: int, mode: str
) -> Optional[_SummaryFile]:
    """The ``mode`` summary in ``path``, None when it is unset or cannot be used here."""
    if not path:
        return None
    try:
        summary = _parse(path, world_size, mode)
    except (OSError, ValueError) as error:
        logger.warning(
            "[AR] Not using the %s tune table %s: %s. The built-in order stays.",
            mode,
            path,
            error,
        )
        return None
    _warn_on_other_pins(summary)
    return summary


class BackendBySize:
    """``by_size[nbytes]``: the backend of the largest measured size that does not exceed ``nbytes``.

    A message smaller than every measured size takes the smallest one. None where the champion
    could not be opened.
    """

    def __init__(
        self, summary: _SummaryFile, opened: Mapping[str, Optional[AllReduceBackend]]
    ) -> None:
        rows = summary.rows
        self._sizes = [size for size, _ in rows]
        self._backends = [opened[champion] for _, champion in rows]

    def __getitem__(self, nbytes: int) -> Optional[AllReduceBackend]:
        return self._backends[max(bisect.bisect_right(self._sizes, nbytes) - 1, 0)]


class TunedAllReduce:
    """The opened champions of one process group, for eager calls and for calls captured into a graph."""

    def __init__(
        self,
        eager: Optional[_SummaryFile],
        graph: Optional[_SummaryFile],
        cpu_group: ProcessGroup,
        device: torch.device,
    ) -> None:
        self._cpu_group = cpu_group
        self._device = device
        # By how it is opened: a champion of both tables is one communicator, so the graph
        # registers the buffers of the object that eager calls use.
        self._opened: Dict[str, Optional[AllReduceBackend]] = {}
        self._declined: set[str] = set()
        self._eager = self._open(eager)
        self._graph = self._open(graph)

    @classmethod
    def from_env(
        cls,
        group_name: str,
        world_size: int,
        cpu_group: ProcessGroup,
        device: torch.device,
    ) -> Optional[TunedAllReduce]:
        """The tables the environment names, None when this group has none to use.

        Collective when a table is named.
        """
        if group_name not in TUNED_GROUPS or world_size == 1:
            return None
        tables: List[Optional[_SummaryFile]] = []
        for path, mode in (
            (envs.SGLANG_TUNED_EAGER_CONFIG.get(), "eager"),
            (envs.SGLANG_TUNED_GRAPH_CONFIG.get(), "graph"),
        ):
            table = load_tune_table(path, world_size, mode)
            # Opening is collective, so a table only some ranks could read is used by none.
            if path and not agree(table is not None, cpu_group):
                table = None
            tables.append(table)
        if not any(tables):
            return None
        return cls(tables[0], tables[1], cpu_group, device)

    def _open(self, summary: Optional[_SummaryFile]) -> Optional[BackendBySize]:
        if summary is None:
            return None
        rows = summary.rows
        by_champion: Dict[str, Optional[AllReduceBackend]] = {}
        for champion in dict.fromkeys(name for _, name in rows):
            params = summary.openers[champion]
            key = json.dumps([params, summary.fly_algorithm], sort_keys=True)
            if key not in self._opened:
                self._opened[key] = self._open_champion(champion, summary)
            by_champion[champion] = self._opened[key]
        logger.info(
            "[AR] Tune table %s: %s",
            summary.source,
            ", ".join(
                f"{size}B->{champion if by_champion[champion] else 'built-in order'}"
                for size, champion in rows
            ),
        )
        return BackendBySize(summary, by_champion)

    def _open_champion(
        self, champion: str, summary: _SummaryFile
    ) -> Optional[AllReduceBackend]:
        backend, why = open_backend(
            summary.openers[champion],
            self._cpu_group,
            self._device,
            summary.fly_algorithm,
        )
        if backend is not None:
            try:
                # Compiled now: a kernel must not be built inside a graph capture.
                backend.prepare()
            except Exception as error:
                why = f"prepare raised {type(error).__name__}: {error}"
            if agree(not why, self._cpu_group):
                return backend
            backend.close()
            why = why or "another rank could not prepare it"
        logger.warning(
            "[AR] %s of %s did not open: %s", champion, summary.source, why
        )
        return None

    def _by_size(self) -> Optional[BackendBySize]:
        """The table of this call. Warm-up calls inside a capture scope are eager ones."""
        capturing = torch.cuda.is_current_stream_capturing()
        return self._graph if capturing else self._eager

    def accepts(self, tensor: torch.Tensor) -> bool:
        """Whether ``call`` can reduce ``tensor``; if not, the caller keeps its built-in order."""
        by_size = self._by_size()
        backend = None if by_size is None else by_size[tensor.nbytes]
        if backend is None:
            return False
        why = backend.check(tensor)
        if why is not None and backend.name not in self._declined:
            self._declined.add(backend.name)
            logger.info(
                "[AR] %s: %s. Using the built-in order there.", backend.name, why
            )
        return why is None

    def call(self, tensor: torch.Tensor) -> torch.Tensor:
        """Reduce a tensor ``accepts`` took, out of place."""
        return self._by_size()[tensor.nbytes].call(tensor)

    @contextlib.contextmanager
    def capture(self) -> Iterator[None]:
        """The capture scopes of all opened communicators, for the time a graph is captured."""
        with contextlib.ExitStack() as scopes:
            for backend in filter(None, self._opened.values()):
                scopes.enter_context(backend.capture())
            yield

    def close(self) -> None:
        for backend in filter(None, self._opened.values()):
            backend.close()
        self._opened.clear()
        self._eager = self._graph = None
