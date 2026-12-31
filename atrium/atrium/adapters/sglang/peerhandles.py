# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Remote registrations live through accepted loads and every transfer that can still use them."""

import logging
import weakref

from .rankstate import OWNER_BOOT_FIELD

log = logging.getLogger("atrium.sglang.mover")
RETIRED_LONG = 100_000


class PeerHandle:
    """Held by the current descriptor, accepted sources, and their notify groups or WRITE jobs."""

    def __init__(self, boot=None, key=None):
        self.boot, self.key = boot, key
        self.connections = []
        self.current = True
        self.kept = False  # (pinned for good by a demotion whose WRITE may still land: never released)
        self.cut = [False]

    def complete(self, descriptor, names, write_name):
        self.names, self.write_name = names, write_name
        self.descriptor = {k: v for k, v in descriptor.items()
                           if k not in ("mapping", "names", "write_name", "cut", OWNER_BOOT_FIELD, "key")}

    def snapshot(self):
        return {**self.descriptor, OWNER_BOOT_FIELD: self.boot, "key": self.key, "names": self.names,
                "write_name": self.write_name, "cut": self.cut, "mapping": self}


class PeerHandles:
    def __init__(self, stats=None):
        self.entries = {}
        self.retiring = set()
        self.checks = {}
        self.stats = {} if stats is None else stats

    def _held(self, entry):
        checks = self.checks.get(entry, 0) + 1
        self.checks[entry] = checks
        if checks == RETIRED_LONG:
            self.stats["imports_retired_open_long"] = self.stats.get("imports_retired_open_long", 0) + 1
            log.warning("ATRIUM_SGL mover: the import %s of a replaced process is still open after %s checks: "
                        "an accepted load, a transfer or a fenced binding holds it", entry[1], checks)

    def track(self, handle, nic, key):
        nic.retain_remote(key)
        entry = (nic, key)
        if entry not in handle.connections:
            handle.connections.append(entry)
            refs = self.entries.setdefault(entry, [])
            refs[:] = [ref for ref in refs if ref() is not None]
            refs.append(weakref.ref(handle, lambda _, entry=entry, pending=self.retiring: pending.add(entry)))

    def retire(self, handle):
        handle.current = False
        self.retiring.update(handle.connections)

    def reap(self):
        """Pool thread only. A live connect helper or a fenced binding postpones removal."""
        for nic, key in list(self.retiring):
            refs = [ref for ref in self.entries.get((nic, key), ()) if ref() is not None]
            self.entries[nic, key] = refs
            handles = [ref() for ref in refs]
            if any(handle.current or handle.kept for handle in handles if handle is not None):
                self.retiring.discard((nic, key))
                self.checks.pop((nic, key), None)
                continue
            if refs:
                self._held((nic, key))
                continue
            try:
                if not nic.release_remote(key):
                    self._held((nic, key))
                    continue
            except Exception:
                log.exception("ATRIUM_SGL mover: remote registration %s could not be retired", key)
                self._held((nic, key))
                continue
            self.entries.pop((nic, key), None)
            self.retiring.discard((nic, key))
            self.checks.pop((nic, key), None)
        self.stats["imports_retired_open"] = len(self.retiring)


def keep_sources(group, sources):
    """Before posting, move accepted mappings into the group through its last transfer's quiet."""
    descriptors = [d for src in sources if src.handles for d in src.handles.values() if "mapping" in d]
    handles = [d["mapping"] for d in descriptors]
    if handles:
        group.peer_handles = (group.peer_handles or ()) + tuple(handles)
        for d in descriptors:
            d.pop("mapping", None)
