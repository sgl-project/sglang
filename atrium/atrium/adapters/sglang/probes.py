# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Probes of a mover's sources (a mixin of ``mover.SglMover``).

Right after it connects to a peer, a process reads a few bytes of each kind of memory the peer offers (its HBM pool,
its arena) into a scratch page, over every agent that posts, and prints ``ATRIUM_PROBE stage=<k> src=<peer>/<hbm|host>
ok <ms>`` or ``... FAIL <reason> <ms>``; once every source READY announced has an answer, ``ATRIUM_PROBE_DONE ok=<n>
fail=<m> stage=<k> name=<this process>`` (again when a later READY or a peer's new metadata changed the set). A source
whose connection or probe failed is ``unreachable``: a read or a demotion naming it raises before anything is posted,
so the batch is a clean miss; it is tried again only when the peer says hello with new metadata. A read that did not
end by its deadline has its sources probed again (``read_ended``). ``ATRIUM_SGL_NIC_PROBE=0`` turns the probes off."""

import ctypes
import logging
import time
from typing import List, Optional, Tuple

import numpy as np

from atrium.mover.nic import release

from .arenamem import cuda_rt
from .agentlock import NO_LOCK, AgentFenced
from .loads import host_mem
from .settings import ProbeSettings

log = logging.getLogger("atrium.sglang.mover")

PROBE_BYTES = 65536  # a probe reads at most this much of a source's first buffer


class Probes:
    """The probes of ``SglMover``."""

    def _open_probe(self) -> None:
        """The scratch the probes read into, registered with every agent of this process that posts: 64 KB of
        this GPU's memory when it can be had (the reads of a prefill stage and the writes of a decode rank use VRAM: a
        probe into host memory says nothing about that registration), else of host memory."""
        try:
            rt = cuda_rt()
            _, cur = rt.cudaGetDevice()
            rt.cudaSetDevice(self.device)
            try:
                err, ptr = rt.cudaMalloc(PROBE_BYTES)
            finally:
                rt.cudaSetDevice(cur)
            if err != rt.cudaError_t.cudaSuccess:
                raise RuntimeError(str(err))
            registered = []
            self._probe_pending = (rt, int(ptr), registered)
            for nic, _, _ in self._probe_agents():
                nic.register_slots(int(ptr), PROBE_BYTES, 1, "VRAM", self.device)
                registered.append(nic)
            self._probe_buf, self._probe_mem = (int(ptr), None), ("VRAM", self.device)
            self._probe_pending = None
        except Exception as e:  # noqa: BLE001 - no CUDA runtime, no memory, or it cannot be registered: host memory
            import mmap

            self._rollback_probe()
            if not isinstance(e, ImportError):
                log.warning("ATRIUM_SGL mover %s: probes read into host memory (%r)", self.name, e)
            m = mmap.mmap(-1, PROBE_BYTES, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | mmap.MAP_POPULATE)
            self._probe_buf, self._probe_mem = (ctypes.addressof(ctypes.c_char.from_buffer(m)), m), ("DRAM", 0)
            for nic, _, _ in self._probe_agents():
                nic.register_slots(self._probe_buf[0], PROBE_BYTES, 1, "DRAM")

    def _rollback_probe(self) -> None:
        """Undo scratch registration before falling back; keep failed removals for close to retry."""
        if self._probe_pending is None:
            return
        rt, ptr, registered = self._probe_pending
        while registered:
            registered[0].deregister([(ptr, PROBE_BYTES)], "VRAM", self.device)
            registered.pop(0)
        _, cur = rt.cudaGetDevice()
        rt.cudaSetDevice(self.device)
        try:
            (err,) = rt.cudaFree(ptr)
            if err != rt.cudaError_t.cudaSuccess:
                raise RuntimeError(str(err))
            self._probe_pending = None
        finally:
            rt.cudaSetDevice(cur)

    def _probe_agents(self) -> List[tuple]:
        """Every agent of this process that posts: (agent, its names of the peers, label)."""
        out = [(self.nic, self._peer_names, "")]
        out += [(nic, names, f"poster {i + 2}") for i, (nic, names) in
                enumerate(zip(self.posters[1:], self._poster_names))]
        if self.wnic is not None:
            out.append((self.wnic, self._wnames, "writer"))
        return out

    def _probe_read(self, name, regions: dict, bounds, rkind: str, rdev: int, nic=None,
                    timeout_s: Optional[float] = None, mapping=None) -> Tuple[bool, str]:
        """Read the start of a peer's first buffer into the scratch over the connection ``name`` of ``nic`` (default:
        the first agent): (ok, why). ``timeout_s``: default the NIC connect time-out when it is above 0
        (``TRTLLM_ATRIUM_NIC_CONNECT_TIMEOUT_S``; 0 is no limit there), else 30 s."""
        nic = self.nic if nic is None else nic
        base, pb, _ = next(iter(regions.values()))
        nbytes = min(int(pb), PROBE_BYTES)
        if timeout_s is None:
            timeout_s = ProbeSettings.read("connect_timeout_s")
        t_end = time.monotonic() + timeout_s
        kind, dev = self._probe_mem
        group = None
        if mapping is not None:
            hub = self.hub()
            group = (getattr(hub, "_background", None) or hub).group(1, deadline_s=timeout_s, background=True)
            group.peer_handles = (mapping,)
            ent = group.reserve(0, nic.agent, nbytes)
        try:
            # hung: a failed post that may have sent leaves bytes landing in the scratch, harmless (no probe reads
            # its bytes, and it is never freed once open), so it fails the probe (UnquietWrite) and nothing stops
            h = self.native_post(nic, "READ", (np.asarray([self._probe_buf[0]], np.int64),
                                               np.asarray([nbytes], np.int64)),
                                 kind, dev, np.asarray([int(base)], np.int64), rkind, name, rdev, bounds, True)
            if group is not None:
                group.bind(ent, h)
                nic.detach(h)
                group.arm()
                state = group.wait(timeout_s)
                return state == "done", "" if state == "done" else f"READ ended {state}"
            while True:
                st = nic.state(h)
                if st != "PROC":
                    return st == "DONE", "" if st == "DONE" else f"READ ended {st}"
                if time.monotonic() > t_end:
                    nic.detach(h)  # (released here: a drain of its peer must not wait on it)
                    try:
                        with getattr(nic, "calls", NO_LOCK):
                            release(nic.agent, h)
                    except AgentFenced:  # (kept: released at a later reap, once the agent takes calls again)
                        self.hub().defer_release(nic.agent, h)
                    return False, "READ did not end in time"
                time.sleep(5e-4)
        except Exception as e:  # noqa: BLE001 - the probe's answer
            if group is not None:
                group.unreserve(ent, nbytes)
                group.cancel()
            return False, repr(e)

    def _probe_all(self, peer: str, regions: dict, bounds, rkind: str, rdev: int,
                   timeout_s: Optional[float] = None) -> Tuple[bool, str]:
        """``_probe_read`` over every agent connected to ``peer`` (the first one must be): the first failure, named
        by its agent, or (True, "")."""
        descriptor = self.peers.get(peer, {})
        mapping = descriptor.get("mapping")
        frozen = descriptor.get("names")
        for i, (nic, names, label) in enumerate(self._probe_agents()):
            name = names.get(peer)
            if name is not None and frozen:
                name = descriptor.get("write_name") if label == "writer" else frozen[i]
            if name is None:
                if label:
                    continue  # (an agent that is not connected to this peer posts nothing to it)
                return False, self.unreachable.get(peer, "not connected")
            ok, why = self._probe_read(name, regions, bounds, rkind, rdev, nic, timeout_s, mapping)
            if not ok:
                return False, f"{label}: {why}" if label else why
        return True, ""

    def _stage_label(self):
        return self.stage if self.role == "ctx" and self.stage is not None else self.role

    def _probe(self, peer: str, d: dict) -> None:
        """Probe the kinds of memory of ``peer`` known now and not read yet over its current connection (module
        doc). A failure makes the peer unreachable."""
        if self._probe_buf is None or self.nic is None or self._nic_stuck:
            return
        for kind, regions, bounds, (rkind, rdev) in (("hbm", d["hbm"], d["hbm_bounds"], ("VRAM", d["device"])),
                                                     ("host", d["host"], d["host_bounds"], host_mem(d))):
            if not regions or kind in d.setdefault("probed", set()):
                continue
            d["probed"].add(kind)
            name, t0 = self._peer_names.get(peer), time.monotonic()
            ok, why = self._probe_all(peer, regions, bounds, rkind, rdev)
            ms = 1e3 * (time.monotonic() - t0)
            self.probes[f"{peer}/{kind}"] = (ok, why, round(ms, 1))
            print(f"ATRIUM_PROBE stage={self._stage_label()} src={peer}/{kind} " + ("ok" if ok else "FAIL " + "_".join(
                why.split())) + f" {ms:.1f}", flush=True)
            if not ok:
                self.stats["probe_failures"] += 1
                if name is not None:
                    self._cut(peer, f"probe of its {kind}: {why}")
        self._probe_report()

    def _cut(self, peer: str, why: str, *, retiring: bool = False) -> None:
        """``peer`` is unreachable from now on (until it comes back with new metadata): nothing is posted to it."""
        cut = self.peers.get(peer, {}).get("cut")
        if not retiring and cut is not None:
            cut[0] = True
        self.unreachable[peer] = why
        self._peer_names.pop(peer, None)
        self._wnames.pop(peer, None)
        for names in self._poster_names:
            names.pop(peer, None)

    def unreadable(self) -> dict:
        """What this process cannot read or write now: ``stuck``, why an agent of this process is unusable ("":
        none; with one, every read and write is refused), ``peers``: {peer: why} of the sources and arenas it cannot
        reach."""
        out = {"stuck": self._nic_stuck, "peers": dict(self.unreachable)}
        if self._pending_peers:
            out["pending"] = {peer: self._pending_checks.get(peer, 0) for peer in self._pending_peers}
        return out

    def _note_group(self, group, peers) -> None:
        g = self._group_peers
        g.setdefault(id(group), set()).update(peers)
        g.move_to_end(id(group))
        while len(g) > 256:
            g.popitem(last=False)

    def read_ended(self, group) -> List[str]:
        """To be called when ``group``'s reads did not end in time (state "deadline"): every source it read is
        probed again over every agent with a short time-out (``ATRIUM_SGL_NIC_REPROBE_S``, 2 s) and one that does
        not answer is unreachable from now on, so the next read naming it is refused at once instead of hanging
        for another deadline. A source that answers takes about a millisecond, one that does not the time-out; the
        whole call stops probing after ``ATRIUM_SGL_NIC_REPROBE_TOTAL_S`` (10 s: the reads queued behind it must
        still be posted within their own deadline) and leaves the rest as they are. Returns the peers cut
        (``unreadable`` lists them)."""
        peers = self._group_peers.pop(id(group), ())
        if not peers or group.state() != "deadline" or self._nic_stuck:
            return []  # (isolated agents probe nothing: no peer is cut for what is this process's own state)
        timeout_s = ProbeSettings.read("reprobe_s")
        t_end = time.monotonic() + ProbeSettings.read("reprobe_total_s")
        cut = []
        for peer in sorted(peers):
            d = self.peers.get(peer)
            if d is None or peer in self.unreachable:
                continue
            if time.monotonic() >= t_end:
                break
            for kind, regions, bounds, (rkind, rdev) in (("hbm", d["hbm"], d["hbm_bounds"], ("VRAM", d["device"])),
                                                         ("host", d["host"], d["host_bounds"], host_mem(d))):
                if not regions:
                    continue
                t0 = time.monotonic()
                ok, why = self._probe_all(peer, regions, bounds, rkind, rdev, timeout_s)
                if ok:
                    continue
                ms = 1e3 * (time.monotonic() - t0)
                self.probes[f"{peer}/{kind}"] = (False, why, round(ms, 1))
                print(f"ATRIUM_PROBE stage={self._stage_label()} src={peer}/{kind} FAIL " + "_".join(
                      f"after a read that did not end: {why}".split()) + f" {ms:.1f}", flush=True)
                self.stats["probe_failures"] += 1
                self._cut(peer, f"a read did not end, then the probe of its {kind}: {why}")
                cut.append(peer)
                break
        return cut

    def _probe_report(self) -> None:
        """The summary line, once every source READY announced has an answer (again when the answers changed)."""
        exp = self._probe_expect
        if not exp or not exp <= self.probes.keys():
            return
        said = tuple(sorted((k, self.probes[k][0]) for k in exp))
        if said == self._probe_said:
            return
        self._probe_said = said
        ok = sum(1 for _, v in said if v)
        print(f"ATRIUM_PROBE_DONE ok={ok} fail={len(said) - ok} stage={self._stage_label()} name={self.name}",
              flush=True)
