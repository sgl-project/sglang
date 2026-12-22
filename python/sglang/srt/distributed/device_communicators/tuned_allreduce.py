# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project

"""Run the all-reduce the tuner found fastest for each message size.

``TunedAllReduce`` opens the champions of the eager and the graph tune table through the
tuner's own adapters (``sglang.auto_tune.all_reduce_backends``), so the server runs a class the
way it was timed. Which class that is matters only while it is opened: a call is
``by_size[nbytes].call(tensor)``.
"""

from __future__ import annotations

import bisect
import contextlib
import json
import logging
from typing import Dict, Iterator, List, Mapping, Optional

import torch
from torch.distributed import ProcessGroup

from sglang.auto_tune.all_reduce_backends import AllReduceBackend, agree, open_backend
from sglang.srt.distributed.device_communicators.allreduce_tune_table import (
    TuneTable,
    load_tune_table,
)
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Groups whose all-reduce is the tensor-parallel reduction the tuner measured.
TUNED_GROUPS = frozenset({"tp", "attention_tp", "moe_tp", "shared_experts_tp"})


class BackendBySize:
    """``by_size[nbytes]``: the backend of the largest measured size that does not exceed ``nbytes``.

    A message smaller than every measured size takes the smallest one. None where the champion
    could not be opened.
    """

    def __init__(
        self, table: TuneTable, opened: Mapping[str, Optional[AllReduceBackend]]
    ) -> None:
        self._sizes = [size for size, _ in table.rows]
        self._backends = [opened[champion] for _, champion in table.rows]

    def __getitem__(self, nbytes: int) -> Optional[AllReduceBackend]:
        return self._backends[max(bisect.bisect_right(self._sizes, nbytes) - 1, 0)]


class TunedAllReduce:
    """The opened champions of one process group, for eager calls and for calls captured into a graph."""

    def __init__(
        self,
        eager: Optional[TuneTable],
        graph: Optional[TuneTable],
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
        tables: List[Optional[TuneTable]] = []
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

    def _open(self, table: Optional[TuneTable]) -> Optional[BackendBySize]:
        if table is None:
            return None
        by_champion: Dict[str, Optional[AllReduceBackend]] = {}
        for champion in dict.fromkeys(name for _, name in table.rows):
            params = table.openers[champion]
            key = json.dumps([params, table.fly_algorithm], sort_keys=True)
            if key not in self._opened:
                self._opened[key] = self._open_champion(champion, table)
            by_champion[champion] = self._opened[key]
        logger.info(
            "[AR] Tune table %s: %s",
            table.source,
            ", ".join(
                f"{size}B->{champion if by_champion[champion] else 'built-in order'}"
                for size, champion in table.rows
            ),
        )
        return BackendBySize(table, by_champion)

    def _open_champion(
        self, champion: str, table: TuneTable
    ) -> Optional[AllReduceBackend]:
        backend, why = open_backend(
            table.openers[champion],
            self._cpu_group,
            self._device,
            table.fly_algorithm,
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
        logger.warning("[AR] %s of %s did not open: %s", champion, table.source, why)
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
