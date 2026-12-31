# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Who the directory waits for before it is built.

``--expect-timeout-s S`` (opt-in; unset: the directory waits for ``--expect`` hellos however long that takes): ``S``
seconds after the first hello the directory is built with the members that came, and the log names what it misses by
role (``missing``). A member that says hello later is late, as one past ``--expect`` always was.

A device daemon (hello ``optional``) is not one of the ``--expect`` members: once those came, the directory waits at most
``--optional-wait-s`` more for ``--expect-optional`` of them, so one that crashed or hangs costs its arena alone."""

import collections
import gc
import os
from typing import List

from atrium.service import protocol as P

__all__ = ["complete", "expect_tick", "missing"]

OPTIONAL_SILENT_S = 20.0  # (a device daemon beats every second)


def missing(parts, expect: int) -> List[str]:
    """What a directory built without every expected member lacks: the members that came by role, and per host the GPU
    devices (or, for host daemons, the NUMA nodes) that the same role has on its other hosts and not there. A host
    whose processes never said hello cannot be named: the count says how many are missing in all."""
    by_role = collections.Counter(p.role for p in parts)
    roles = ", ".join(f"{r} {n}" for r, n in sorted(by_role.items()))
    lines = [f"{len(parts)} of {expect} members said hello ({roles}): {max(expect - len(parts), 0)} missing"]
    for role in sorted(by_role):
        hostd = role == P.HOSTD
        seen = collections.defaultdict(set)
        for p in parts:
            if p.role == role:
                seen[p.host].add(p.numa if hostd else p.device)
        every = set().union(*seen.values())
        for host in sorted(seen):
            for k in sorted(every - seen[host], key=str):
                what = f"host daemon of NUMA node {k}, hostd-{host}-{k}" if hostd else f"{role} rank of GPU {k}"
                lines.append(f"missing on {host}: {what} (other hosts have one)")
    return lines


def complete(svc, now: float) -> bool:
    """Whether the directory is built now: every ``--expect`` member came, and every optional one or their wait ended."""
    optional = sum(p.optional for p in svc.parts.values())
    if len(svc.parts) - optional < svc.expect:
        return False
    svc.t_expect = now if svc.t_expect is None else svc.t_expect
    return optional >= svc.expect_optional or now - svc.t_expect >= svc.optional_wait_s


def build(svc, now: float, out: list) -> list:
    """The directory, and READY to every member. A device daemon that went silent since its hello is left out: every
    engine would connect to memory nobody holds. ATRIUM_SVC_GC_AT_BUILD=1: right after the build, one full collection,
    gc.freeze() of what survived it and a generation-2 threshold of 100000 (one line ATRIUM_SVC_GC_AT_BUILD)."""
    from atrium.service.facts import Refusal

    for p in [p for p in svc.parts.values() if p.optional and now - svc.last_seen[p.name] > OPTIONAL_SILENT_S]:
        del svc.parts[p.name]
        svc.counters["optional_silent"] += 1
    n = sum(p.optional for p in svc.parts.values())
    if n < svc.expect_optional:
        svc.counters["optional_missing"] = svc.expect_optional - n
        print(f"[atrium-svc] WARNING: built with {n} of {svc.expect_optional} optional members (device daemons)",
              flush=True)
    try:
        svc._build()
    except Refusal as exc:  # (what the declared facts make wrong together: no partial build retried)
        svc._refuse_deployment(str(exc), out)
        return out
    if os.environ.get("ATRIUM_SVC_GC_AT_BUILD") == "1":  # (what the build made, out of the collector's view)
        gc.collect()
        gc.freeze()
        gc.set_threshold(*gc.get_threshold()[:2], 100000)
        print("ATRIUM_SVC_GC_AT_BUILD gen2=100000 frozen=" + str(gc.get_freeze_count()), flush=True)
    for q in svc.parts.values():
        out.append((q.name, svc._ready_msg(q)))
    svc._config_line()
    return out


def expect_tick(svc, now: float, out: list) -> list:
    """The service's tick before the directory is built: once ``expect_timeout_s`` passed since the first hello, the
    directory is built with the members that came and every one is sent its READY. Only host daemons so far: it keeps
    waiting (the directory needs GPU workers)."""
    if svc.expect_optional and complete(svc, now):
        return build(svc, now, out)
    wait = svc.expect_timeout_s
    if wait is None or svc.t_first is None or now - svc.t_first < wait:
        return out
    parts = list(svc.parts.values())
    if not any(p.role != P.HOSTD for p in parts):
        if not svc.counters["expect_timeout_no_gpu"]:
            print(f"[atrium-svc] WARNING: --expect-timeout-s {wait:g} passed with only host daemons: still waiting "
                  f"for a GPU worker", flush=True)
        svc.counters["expect_timeout_no_gpu"] += 1
        return out
    svc.counters["expect_timeout"] = 1
    svc.counters["expect_missing"] = max(svc.expect - len(parts), 0)
    for line in missing(parts, svc.expect):
        print(f"[atrium-svc] WARNING: --expect-timeout-s {wait:g}: built without every member: {line}", flush=True)
    return build(svc, now, out)
