"""Packed score storage and immutable HTTP snapshots, independent of scoring."""

from array import array
from dataclasses import dataclass

import numpy as np


class Scores:
    def __init__(self, width):
        self.width = width
        self.values = array("f")
        self.valid = bytearray()
        self.valid_count = 0

    def put(self, index, value):
        self.put_batch(index, value.unsqueeze(0))

    def put_batch(self, index, values):
        if index < 0:
            values, index = values[-index:], 0
        if not len(values):
            return
        values = values.detach().float().cpu().numpy()
        if values.ndim != 2 or values.shape[1] != self.width:
            raise ValueError("Score width does not match declared outputs")
        end = index + len(values)
        extra = max(0, end - len(self.valid))
        self.valid.extend(bytes(extra))
        self.values.extend(array("f", [0.0]) * (extra * self.width))
        valid = np.frombuffer(self.valid, dtype=np.uint8)[index:end]
        take = ~valid.astype(bool) & np.isfinite(values).all(axis=1)
        target = np.frombuffer(self.values, dtype=np.float32).reshape(-1, self.width)
        target[index:end][take] = values[take]
        valid[take] = 1
        self.valid_count += int(take.sum())

    def snapshot(self, start, end):
        stop = min(end, len(self.valid))
        return (
            self.values[start * self.width : stop * self.width].tobytes(),
            bytes(self.valid[start:stop]),
        )

    def render(self, count):
        return render_scores(*self.snapshot(0, count), self.width, count)

    def invalidate(self, start):
        start = max(0, start)
        self.valid_count -= sum(self.valid[start:])
        self.valid[start:] = bytes(max(0, len(self.valid) - start))


def render_scores(values, valid, width, count):
    rows = np.frombuffer(values, dtype=np.float32).reshape(-1, width).tolist()
    mask = np.frombuffer(valid, dtype=np.uint8).astype(bool).tolist()
    rows = [row if ok else None for row, ok in zip(rows, mask, strict=True)]
    rows.extend([None] * (count - len(rows)))
    mask.extend([False] * (count - len(mask)))
    return {"scores": rows, "valid": mask}


@dataclass(frozen=True)
class Snapshot:
    metadata: dict
    count: int
    monitors: tuple

    def render(self):
        return {
            **self.metadata,
            "monitors": {
                name: {
                    "outputs": outputs,
                    **render_scores(values, valid, len(outputs), self.count),
                }
                for name, outputs, values, valid in self.monitors
            },
        }
