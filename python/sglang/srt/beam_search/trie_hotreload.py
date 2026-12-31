"""Scheduler-owned SID epochs. Only the loader runs off the scheduler thread."""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Optional

import msgspec
import torch

from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
from sglang.srt.managers.io_struct import ReloadSIDTrieReqInput, ReloadSIDTrieReqOutput


class TrieEpoch(msgspec.Struct):
    version: str
    constraint: BeamTrieConstraint
    readers: int = 0


def _stage(
    path: str, current: BeamTrieConstraint, stream: Optional[torch.cuda.Stream]
) -> BeamTrieConstraint:
    device = current.root_mask.device
    if stream is None:
        return BeamTrieConstraint.load(current.config, device, catalog_path=path)

    with torch.cuda.stream(stream):
        candidate = BeamTrieConstraint.load(current.config, device, catalog_path=path)
    # The scheduler only sees a completed future after every copy succeeded.
    stream.synchronize()
    return candidate


class TrieCatalog:
    def __init__(self, initial: BeamTrieConstraint):
        self.active_slot = 0
        self.slots: list[Optional[TrieEpoch]] = [TrieEpoch("bundled", initial), None]
        self.stream: Optional[torch.cuda.Stream] = None
        self.loader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sid-trie")
        self.pending: Optional[Future[BeamTrieConstraint]] = None

    @property
    def active(self) -> TrieEpoch:
        epoch = self.slots[self.active_slot]
        assert epoch is not None
        return epoch

    def start(self, req: ReloadSIDTrieReqInput) -> Optional[ReloadSIDTrieReqOutput]:
        retired = self.slots[1 - self.active_slot]
        if self.pending is not None or (retired is not None and retired.readers):
            return self._reply("SID trie staging slot is busy")
        if req.version == self.active.version:
            return self._reply("SID trie version already active")
        self.started = time.monotonic()
        device = self.active.constraint.root_mask.device
        if device.type == "cuda" and self.stream is None:
            self.stream = torch.cuda.Stream(device=device)
        if retired is not None:
            # Retiring the last group can precede completion of its GPU work.
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            self.slots[1 - self.active_slot] = None
        self.request = req
        self.pending = self.loader.submit(
            _stage, req.path, self.active.constraint, self.stream
        )
        return None

    def _reply(self, error: str, elapsed: float = 0) -> ReloadSIDTrieReqOutput:
        return ReloadSIDTrieReqOutput(
            success=not error,
            message=error,
            previous_version=self.active.version,
            active_version=self.active.version if error else self.request.version,
            reload_ms=elapsed,
        )

    def poll(self) -> Optional[ReloadSIDTrieReqOutput]:
        if self.pending is None or not self.pending.done():
            return None
        future, self.pending = self.pending, None
        elapsed = (time.monotonic() - self.started) * 1000
        error = future.exception()
        if error is not None:
            return self._reply(f"SID trie load failed: {error}", elapsed)
        candidate = future.result()
        reply = self._reply("", elapsed)
        self.slots[1 - self.active_slot] = TrieEpoch(self.request.version, candidate)
        self.active_slot = 1 - self.active_slot
        return reply
