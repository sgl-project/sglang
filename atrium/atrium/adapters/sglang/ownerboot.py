# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bind a non-pipeline load before SGLang commits to consuming its external prefix."""
import dataclasses
import logging

import numpy as np

from atrium.service.ownerboots import merge_owner_boots

from .loads import ARENA_SHIFT
from .rankstate import OWNER_BOOT_FIELD

log = logging.getLogger("atrium.sglang.p")


def bind_plan(core, rid, plan):
    """An unauthorized prefix is a miss, while load() can still return False to the engine.

    Snapshot work scales with sources and host pages; host sources deduplicate arena IDs with np.unique
    on the scheduler thread.
    """
    try:
        reason = "malformed"
        try:
            grants = (source.owner_boots if source.owner_boots is not None else {}
                      for source in (*plan.sources, *(plan.snaps or ())))
            merge_owner_boots(grants)
        except TypeError as exc:
            raise KeyError(str(exc)) from exc
        except ValueError as exc:
            reason = "conflict"
            raise KeyError(str(exc)) from exc
        sources = []
        for source in (*plan.sources, *(plan.snaps or ())):  # (snapshot loads: the same grants, window pages)
            reason = "unknown_owner"
            arena_owners = None
            if source.kind == "gpu":
                owners = [source.peer]
            else:
                arena_owners = {int(idx): source.peer or core.mover.arenas[int(idx)]
                                for idx in np.unique(source.src_pages >> ARENA_SHIFT)}
                owners = arena_owners.values()
            handles = {}
            for owner in owners:
                refusal = core.mover.read_refusal(owner)
                reason = "boot_mismatch" if refusal == "boot" else refusal
                if refusal:
                    raise KeyError(f"{owner}: its connection is {reason}")
                grant = source.owner_boots.get(owner) if source.owner_boots is not None else None
                reason = "unknown_owner"
                d = core.mover.peers[owner]
                if "mapping" in d:
                    d = d["mapping"].snapshot()
                if owner != core.mover.name:
                    reason = "no_grant"
                    if grant is None:
                        raise KeyError(f"{owner} is not granted")
                    reason = "boot_mismatch"
                    if d.get(OWNER_BOOT_FIELD) != grant:
                        raise KeyError(f"{owner} is granted under boot {grant}, its handle maps boot "
                                       f"{d.get(OWNER_BOOT_FIELD)}")
                handles[owner] = dict(d, names=d["names"])
            sources.append(dataclasses.replace(source, handles=handles, arena_owners=arena_owners))
        if plan.snaps is None:
            return dataclasses.replace(plan, sources=sources)
        k = len(plan.sources)
        return dataclasses.replace(plan, sources=sources[:k], snaps=sources[k:])
    except (KeyError, ValueError) as exc:
        core.used.add(rid)
        core.rank.exec_landed(rid, False)
        core.stats["owner_boot_miss"] += 1
        core.stats["owner_boot_miss_" + reason] += 1
        if core.stats["owner_boot_miss"] <= 20:
            log.warning("ATRIUM_SGL P: a read is not granted: %s (%s)", reason, exc)
        return None
