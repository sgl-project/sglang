# SPDX-License-Identifier: Apache-2.0
"""Replay global expert IDs with contiguous StandardDispatcher placement."""

import re
from dataclasses import dataclass
from itertools import cycle, islice
from pathlib import Path

import torch


@dataclass(frozen=True)
class EPReplay:
    rank: int
    size: int
    local_routed: int
    shared: int = 0

    def __post_init__(self):
        if not 0 <= self.rank < self.size:
            raise ValueError("--ep-rank must be in [0, --ep-size)")
        if self.local_routed < 1 or self.shared < 0:
            raise ValueError("Invalid expert counts")

    def map_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """Return local IDs, retaining the -1 sentinel and replicated shared tail."""
        total = self.size * self.local_routed
        if ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Saved expert IDs must be int32 or int64")
        if torch.any((ids < -1) | (ids >= total + self.shared)):
            raise ValueError("Expert ID outside the configured global expert range")
        start = self.rank * self.local_routed
        local = torch.where(
            (ids >= start) & (ids < start + self.local_routed), ids - start, -1
        )
        if self.shared:
            local = torch.where(ids >= total, ids - total + self.local_routed, local)
        return local


def load_samples(
    directory,
    rows: int,
    topk: int,
    device,
    replay: EPReplay | None = None,
    num_samples: int = 100,
) -> list[torch.Tensor]:
    """Load snapshots in capture order and reuse them to fill short runs."""
    paths = []
    for path in Path(directory).glob("topk_ids_layer*_idx*.pt"):
        m = re.fullmatch(r"topk_ids_layer(\d+)_idx(\d+)\.pt", path.name)
        if m:
            paths.append((int(m[2]), int(m[1]), path))
    if not paths:
        raise ValueError(f"No expert ID snapshots found in {directory}")
    samples = []
    for _, _, path in sorted(paths)[:num_samples]:
        ids = torch.load(path, map_location="cpu", weights_only=True)
        if (
            not isinstance(ids, torch.Tensor)
            or ids.ndim != 2
            or ids.size(1) < topk
            or (replay is not None and ids.size(1) != topk)
            or ids.size(0) < rows
        ):
            width = "exactly" if replay is not None else "at least"
            raise ValueError(
                f"{path} must have at least {rows} rows and {width} {topk} columns"
            )
        ids = ids[:rows, :topk]
        if replay is not None:
            try:
                ids = replay.map_ids(ids)
            except ValueError as error:
                raise ValueError(f"{path}: {error}") from error
        elif ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{path} must contain int32 or int64 expert IDs")
        samples.append(ids.to(device=device, dtype=torch.int32).contiguous())
    return list(islice(cycle(samples), num_samples))
