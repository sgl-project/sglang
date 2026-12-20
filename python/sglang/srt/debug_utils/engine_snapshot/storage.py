"""Publish complete steps before launch. Recovery needs no exit handler."""

import json
import os
import shutil
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from safetensors.torch import save_file

VERSION = 2


def atomic_write(path: Path, value):
    tmp = path.with_name("." + path.name + ".tmp")
    if path.suffix == ".safetensors":
        save_file(value, str(tmp))
    else:
        tmp.write_text(json.dumps(value, allow_nan=False) + "\n")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(path.read_text())


class Store:
    """Single writer. A new process always gets its own private directory."""

    def __init__(self, root, keep, config):
        if keep < 1:
            raise ValueError("--engine-snapshot-steps must be positive")
        root = Path(root).resolve()
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.run = Path(tempfile.mkdtemp(prefix="run-", dir=root))
        self.keep = keep
        self.history = deque()
        self.number = 0
        self._cleaner = ThreadPoolExecutor(max_workers=1, thread_name_prefix="snapshot")
        self._cleanup = None
        atomic_write(self.run / "engine.json", dict(version=VERSION, **config))

    def close(self):
        self._cleaner.shutdown()
        if self._cleanup is not None:
            self._cleanup.result()

    def commit(self, metadata, tensors):
        self.number += 1
        path = self.run / f"step-{self.number:08d}"
        pending = self.run / f".{path.name}.pending"
        pending.mkdir()
        # Link from the last retained step before eviction, even when keep=1.
        incremental = "base" in metadata.get("kv", {})
        if incremental:
            os.link(self._base, pending / "base.safetensors")
        atomic_write(pending / "state.safetensors", tensors)
        atomic_write(pending / "batch.json", metadata)
        pending.rename(path)
        self._base = path / ("base.safetensors" if incremental else "state.safetensors")
        self.history.append(path)
        # Never evict the last usable snapshot until its replacement is visible.
        if len(self.history) > self.keep:
            old = self.history.popleft()
            retired = self.run / f".{old.name}.retired"
            old.rename(retired)
            # Bound the backlog to one directory and propagate cleanup errors.
            if self._cleanup is not None:
                self._cleanup.result()
            self._cleanup = self._cleaner.submit(shutil.rmtree, retired)
        return path


def steps(run, step=None):
    found = sorted(run.glob("step-[0-9]*"))
    if step is not None:
        found = [p for p in found if p.name == f"step-{step:08d}"]
    if not found:
        raise ValueError(f"No committed snapshot for step {step} in {run}")
    return found
