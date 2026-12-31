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
"""The directory service's process: its command line (``parser``), the ZeroMQ loop that feeds
``AtriumService.handle`` and ``tick``, the console that drops what it cannot write, the stats lines, and the
address file the workers read. ``python3 -m atrium.service`` runs ``main``."""

import argparse
import functools
import gc
import json
import os
import queue
import signal
import socket
import sys
import threading
import time
from typing import Optional

from atrium.metrics.gcpause import GcPauses
from atrium.service import protocol as P
from atrium.service import settings
from atrium.service.detail import Control
from atrium.service.inbox import Inbox
from atrium.service.service import AtriumService


def _my_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return socket.gethostbyname(socket.gethostname())


def _gc_freeze() -> None:
    """--gc-mode freeze: one full collection of what is not frozen yet, then everything that survived it is taken out
    of the collector's view (gc.freeze). A full collection walks every container it tracks: under Python's own
    schedule that is the whole directory (its key index, every run's key list), and every message waits for it. Frozen
    objects are still freed by their reference counts; only a reference cycle among them is never collected, so the
    core keeps its long-lived objects out of cycles (an ended request lets go of its lease)."""
    gc.collect()
    gc.freeze()


#: generation 2's threshold under --gc-mode paced and young: CPython's generational collector (3.12, 3.13) runs a
#: full collection by itself only once this many generation-1 collections have run since the last one, so never
NO_AUTO_FULL = 2 ** 31 - 1


def _gc_start(mode: str) -> None:
    """Once the service is built, before its loop. --gc-mode young: one full collection, gc.freeze() of what
    survives, and a third threshold no count reaches, so a full collection never runs again and a collection walks
    only the young generations. Exact only for a process that makes no reference cycles: a cycle that reaches the old
    generation is never freed. Every other mode leaves the collector as Python set it."""
    if mode == "young":
        gc.collect()
        gc.freeze()
        t0, t1, _ = gc.get_threshold()
        gc.set_threshold(t0, t1, NO_AUTO_FULL)


class GcSteps:
    """The service's own collector steps (--gc-mode): none (auto; young, whose one step is _gc_start), or one
    collect-and-freeze once the directory is built and then every ``every_s`` (freeze, paced). With paced, Python never
    starts a full collection by itself: each full collection is a step, and walks only what survived its young
    collections since the previous step. Under freeze, Python's own full collections also come whenever the objects
    promoted since the last one reach a quarter of what the last one kept, and each walks everything not yet frozen."""

    def __init__(self, mode: str, every_s: float):
        self.mode, self.every_s, self.last = mode, every_s, None

    def step(self, now: float, built: bool) -> None:
        if self.mode in ("auto", "young") or not built or self.last is not None and now - self.last < self.every_s:
            return
        if self.last is None and self.mode == "paced":
            t0, t1, _ = gc.get_threshold()
            gc.set_threshold(t0, t1, NO_AUTO_FULL)
        self.last = now
        _gc_freeze()


def _rss_mb() -> float:
    """This process's resident memory (Linux /proc; 0 elsewhere): with --gc-mode freeze, a frozen cycle would show
    here as growth."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except (OSError, ValueError, IndexError):
        return 0.0


class _LossyStream:
    """The service's console (stdout / stderr), where a failed write is counted and dropped instead of raised.

    The console is a log, usually redirected to a file on a shared filesystem. When that filesystem refuses writes
    (a full disk or project quota), print() raises OSError at its flush, including inside the handlers that report
    an error. Every engine of the deployment depends on the directory, so a log that cannot be written must cost
    log lines, never the deployment. `lost` counts the failed writes and flushes; the stats show it."""

    def __init__(self, stream):
        self._s = stream
        self.lost = 0

    def write(self, text):
        try:
            return self._s.write(text)
        except OSError:
            self.lost += 1
            return len(text)

    def flush(self):
        try:
            self._s.flush()
        except OSError:
            self.lost += 1

    def __getattr__(self, name):
        return getattr(self._s, name)


def _append_stats(path: str, text: str) -> bool:
    """Stats lines appended to --stats-file; False when the filesystem refused them (counted by the caller, the
    service keeps serving)."""
    try:
        with open(path, "a") as f:
            f.write(text)
        return True
    except OSError:
        return False


class _StatsWriter:
    """--stats-file, written by one thread of its own: a shared filesystem stalls single appends for tens to hundreds
    of ms, and the loop must not wait for them. The loop only puts a line, or the job that makes one (a callable that
    returns the line, or None for none: ``StatsLine.build``), into a bounded queue; when the queue is full (the
    filesystem has stalled for ``DEPTH`` lines), it is dropped and counted (``dropped``), never waited for. ``errors``:
    the lines that could not be made or written, whatever the error (the first one is printed); the thread goes on with
    the next ones. No lock is held while a line is made or written. ``path`` None: the jobs run, nothing is written.
    Whichever way the loop ends (SIGTERM included), the queued lines get a bounded time (``flush``) before the process
    ends."""

    #: lines queued at most
    DEPTH = 64

    def __init__(self, path: Optional[str]):
        self.path, self.q, self.dropped, self.errors = path, queue.Queue(self.DEPTH), 0, 0
        threading.Thread(target=self._run, name="atrium-stats-writer", daemon=True).start()

    def put(self, line) -> None:
        try:
            self.q.put_nowait(line)
        except queue.Full:
            self.dropped += 1

    def flush(self, timeout: float) -> bool:
        """At exit: waits at most ``timeout`` s for the queued lines to be written; True when they were."""
        with self.q.all_tasks_done:
            return self.q.all_tasks_done.wait_for(lambda: not self.q.unfinished_tasks, timeout)

    def _run(self) -> None:
        while True:
            items = [self.q.get()]
            while True:  # (the lines queued while the last append ran: one append)
                try:
                    items.append(self.q.get_nowait())
                except queue.Empty:
                    break
            lines, exc = [], None
            for item in items:
                try:
                    line = item() if callable(item) else item
                except Exception as e:  # noqa: BLE001  (any error costs its line, never the thread)
                    line, exc = False, e
                if line is False:
                    self._lost(1, exc)
                elif line is not None:
                    lines.append(line)
            if lines and self.path is not None:
                try:
                    ok, exc = _append_stats(self.path, "".join(lines)), None
                except Exception as e:  # noqa: BLE001  (any error costs its lines, never the thread)
                    ok, exc = False, e
                if not ok:
                    self._lost(len(lines), exc)
            for _ in items:
                self.q.task_done()

    def _lost(self, n: int, exc) -> None:
        if not self.errors:  # (the first lines lost are printed, the later ones only counted)
            print(f"[atrium-svc] ERROR writing the stats file {self.path}: {n} line(s) lost"
                  + (f" ({exc!r})" if exc is not None else "") + "; lost lines count as stats_write_error",
                  flush=True)
        self.errors += n


class StatsLine:
    """One stats line in two parts. ``snap(now)``, on the loop thread, copies what the line reports at this moment:
    the service's counters and gauges (``AtriumService.stats_snap``), --stats-detail's window (``Detail.take``), the
    process's CPU time and its collector's counts; no serialisation. ``build(job)``, on the stats writer's thread,
    makes the record of the copies (the window's percentiles included), prints the console lines and returns (the
    record, its JSON line): the same line as when both parts ran on the loop, with the values of its snap's moment.
    The loop runs a line as ``begin(now)`` and then ``step`` until ``job`` is None: the snap, then --stats-detail's
    pool report walk in units of ``REPORT_UNIT`` copies (``Directory.pool_report_steps``), then the line goes to the
    writer; no unit holds the loop for a whole walk."""

    #: copies the pool report reads per unit (a few hundred microseconds)
    REPORT_UNIT = 512

    def __init__(self, svc, gc_mode: str, out=None, err=None, control=None, cpu0: float = 0.0, writer=None):
        self.svc, self.gc_mode, self.out, self.err, self.control, self.cpu0 = svc, gc_mode, out, err, control, cpu0
        self.writer, self.gcp, self.job = writer, GcPauses.get(), None
        self.built = None  # (--stats-detail: the last line's build on the writer's thread, wall and thread CPU s)

    def begin(self, now: float) -> None:
        self.job = self._units(now)

    def step(self) -> None:
        """The next unit of the line begun (``job`` None after its last)."""
        try:
            next(self.job)
        except StopIteration:
            self.job = None

    def _units(self, now: float):
        job = self.snap(now, report=False)
        d = job[1].get("detail")
        if d is not None and "waiting_refs" in d:
            yield
            d["report"] = yield from self.svc.core.pool_report_steps(d.pop("waiting_refs"), self.REPORT_UNIT)
        self.writer.put(functools.partial(self.line, job))

    def snap(self, now: float, report: bool = True) -> tuple:
        svc, detail, w = self.svc, self.svc._detail, self.writer
        raw = detail.take(svc.nmsg, now) if detail is not None else None
        if w is not None:  # (the writer's counts so far: lines refused, lines dropped while it stalled)
            for k, n in (("stats_write_error", w.errors), ("stats_lines_dropped", w.dropped)):
                if n:
                    svc.counters[k] = n
        snap = svc.stats_snap(report)
        extra = {"process_cpu_s": time.process_time() - self.cpu0, "t": time.time(),
                 "gc": self.gcp.summary() | {"mode": self.gc_mode},
                 "console_lost": sum(s.lost for s in (self.out, self.err) if s is not None)}
        if self.control is not None:
            extra["control"] = self.control.summary()
        if detail is not None and self.built is not None:
            extra["built"] = self.built
        return raw, snap, extra

    def build(self, job: tuple) -> tuple:
        raw, snap, extra = job
        svc, detail = self.svc, self.svc._detail
        win = None
        if detail is not None:
            win = detail.make(raw)
            if detail.line():
                print(f"[atrium-svc] {detail.line()}", flush=True)
        st = svc.stats_build(snap, win)
        st["process_cpu_s"], st["t"], st["gc"] = extra["process_cpu_s"], extra["t"], extra["gc"]
        st["rss_mb"] = round(_rss_mb())
        st["console_lost"] = extra["console_lost"]
        if "control" in extra:
            st["control"] = extra["control"]
        if "built" in extra:  # (the previous line's build, on the writer's thread)
            st["stats_build_ms"] = {"wall": round(extra["built"][0] * 1e3, 3), "cpu": round(extra["built"][1] * 1e3, 3)}
        c = st["counters"]
        text = (f"[atrium-svc] admits {c.get('admits', 0)} hits {c.get('plan_hits', 0)} "
                f"hit_blocks {c.get('plan_hit_blocks', 0)} prefills {c.get('prefills', 0)} "
                f"claims {c.get('claims', 0)} open {st['reqs_open']} moves {st['moves_open']} "
                f"stale {st.get('moves_stale', 0)} cpu/admit {st.get('cpu_ms_per_admit', 0):.2f} ms "
                f"process cpu {st['process_cpu_s']:.1f} s "
                f"gc2 {st['gc']['g2']['n']} max {st['gc']['g2']['max_ms']:.0f} ms\n")
        cc = st.get("core") or {}
        if c.get("staged_ok") or c.get("staged_failed"):  # (prefix streaming: how its pieces were staged)
            text += (f"[atrium-svc] prefix stream: staged ok {c.get('staged_ok', 0)} not ok "
                     f"{c.get('staged_failed', 0)}; stage moves main {cc.get('stage_moves_main', 0)} ctx push "
                     f"{cc.get('stage_moves_ctx_push', 0)}; pieces without a host source: passive "
                     f"{cc.get('stage_source_passive', 0)} gpu {cc.get('stage_source_gpu', 0)} other "
                     f"{cc.get('stage_source_other', 0)}\n")
        if c.get("claim_given_up"):  # (given-up claims since the start; their pages each gen holds now)
            text += (f"[atrium-svc] given-up claims {c['claim_given_up']} "
                     f"({c.get('claim_given_up_pages', 0)} pages, "
                     f"{c.get('claim_given_up_returned_pages', 0)} of them since reported lost); pages held now "
                     f"{st.get('claim_given_up_pages_now', {})}\n")
        print(text, end="", flush=True)  # (one write: the loop thread prints too)
        return st, json.dumps(st, default=str) + "\n"

    def line(self, job: tuple) -> str:
        """``build``'s JSON line (the stats writer's job); with --stats-detail its wall and thread CPU time go into the
        next line (``stats_build_ms``)."""
        if self.svc._detail is None:
            return self.build(job)[1]
        w0, c0 = time.perf_counter(), time.thread_time()
        text = self.build(job)[1]
        self.built = (time.perf_counter() - w0, time.thread_time() - c0)
        return text


def tick_step(svc) -> str:
    """--stats-detail's name of the loop step the next tick call runs: its unit (tick_parts, tick_reqs, ...), or
    "tick" before the build (the quorum's)."""
    return "tick" if svc.core is None else svc._tick_units[svc.tick_unit].__name__.lstrip("_")


def write_address_file(path: str, addr: str, token: Optional[str] = None) -> None:
    """The file the workers read the directory's address from (client.resolve_service): the address on its first line
    (alone: readers that take its first field keep working), then ``token=<value>`` when the directory has a
    deployment token. Replaced atomically."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(addr + "\n" + (f"token={token}\n" if token is not None else ""))
    os.replace(tmp, path)


def _probe_period(v: str) -> float:
    s = float(v)
    if s != 0 and not s >= Control.MIN_S:
        raise argparse.ArgumentTypeError(f"{v}: 0 (off) or at least {Control.MIN_S} s")
    return s


def parser() -> argparse.ArgumentParser:
    """The service's command line."""
    ap = argparse.ArgumentParser(description="atrium directory service")
    ap.add_argument("--bind", default="tcp://0.0.0.0:8790")
    ap.add_argument("--address-file", default="")
    ap.add_argument("--token", default=os.environ.get("ATRIUM_DEPLOY_TOKEN", ""),
                    help="deployment token (default ATRIUM_DEPLOY_TOKEN; empty: none, no check): a worker's hello must "
                         "carry it, others are refused; written to --address-file after the address. auto: a random "
                         "one (workers then read it from --address-file: it does not guard a shared address file, a "
                         "token the launcher gives the directory and every worker does)")
    ap.add_argument("--expect", type=int, required=True)
    ap.add_argument("--expect-timeout-s", type=float, default=None,
                    help="build the directory with the members that came this long after the first hello, naming what "
                         "is missing by role (default: wait for --expect hellos however long)")
    ap.add_argument("--expect-optional", type=int, default=0,
                    help="device daemons (atrium.hostd --device-stage) of the deployment; --expect does not count them")
    ap.add_argument("--optional-wait-s", type=float, default=60.0,
                    help="how long the directory waits for them once every --expect member came")
    ap.add_argument("--policy", default="value", choices=("value", "lru"))
    ap.add_argument("--claim-timeout-s", type=float, default=300.0)
    ap.add_argument("--rank-timeout-s", type=float, default=0.0,
                    help="a rank silent this long is lost: its copies are dropped (0: only on bye or a new process)")
    ap.add_argument("--given-up-alert-frac", type=float, default=0.1,
                    help="one alert line when the pages of a gen's given-up claims, held there until it reports them "
                         "lost, degrades, is reset or restarts, cross this fraction of its pool (again after they fell "
                         "below; 0: none)")
    ap.add_argument("--host-timeout-s", type=float, default=30.0,
                    help="a host daemon (atrium.hostd) silent this long is lost: its arena's copies are dropped "
                         "(0: only on bye or a new process)")
    ap.add_argument("--dedupe-wait-s", type=float, default=None,  # (the dedupe values: the workload's, its profile's)
                    help="with --set dedupe=1: longest an admit waits for the request computing its next blocks")
    ap.add_argument("--dedupe-max-per-rank", type=int, default=None,
                    help="with --set dedupe=1: waiting admits a ctx rank holds at most (each takes a late-bind place; "
                         "staged admits, of queued requests, do not count)")
    ap.add_argument("--dedupe-min-tokens", type=int, default=None,
                    help="with --set dedupe=1: an admit waits only for at least this many tokens")
    ap.add_argument("--lease-timeout-s", type=float, default=300.0)
    ap.add_argument("--tick-s", type=float, default=0.5)
    ap.add_argument("--rewind-tokens", type=int, default=1024)
    ap.add_argument("--log-s", type=float, default=30.0)
    ap.add_argument("--stats-file", default="")
    ap.add_argument("--stats-detail", action="store_true",
                    help="detailed stats: per log period the messages per second and handle() times (a line of its "
                         "own), per message type and loop step its time's count, p50, p99 and max, the inbox wait "
                         "(with --pick-lane-first) and the longest item (atrium/service/detail.py), per stats line the "
                         "pool report (O(runs + requests)), the open leases, the bytes moving, each move reason's "
                         "bytes per destination; off: none of it is kept")
    ap.add_argument("--control-probe-s", type=_probe_period, default=0.0,
                    help="at most every this many seconds (0.1 or more), while no message waits, time one fixed "
                         "micro-op (a fixed 2,000-key blob's key list and a dict probe of fixed keys) and put its "
                         "times in the stats record's control field: a host-speed reference "
                         "(atrium/service/detail.py Control); 0: off")
    ap.add_argument("--tail-trace-ms", type=float, default=0.0,
                    help="one line, start and end in epoch ms (wall clock), per message handled "
                         "and garbage collection longer than this many ms, and per full collection (service/"
                         "tailtrace.py); 0 (off): nothing is installed; adds no waits, locks or messages")
    ap.add_argument("--pick-grant-trail", action="store_true",
                    help="log ADVICE sources and bounded removal history only for PLANs shorter than the pick; "
                         "off: no history or hooks; adds no waits, locks or messages")
    ap.add_argument("--validate-export-epoch", action="store_true",
                    help="validated reads: a read of a copy whose owner exports with an epoch "
                         "(capability export_epoch) is granted only with the epoch its bytes were reported under, and "
                         "only to a reader that checks it; off: every read as before")
    ap.add_argument("--gen-pool", action="store_true", help="gen VRAM pool: prompt FA stays in gen HBM, read over NICs")
    ap.add_argument("--gen", default="auto", choices=("auto", "pool", "none"),
                    help="gen servers in the pool (pool), not (none: they run without atrium), or none exactly when "
                         "no gen worker says hello (auto)")
    ap.add_argument("--instance-main", default="ctx", choices=("ctx", "gen"),
                    help="where the main copy of a request handed to an attention-TP gen instance stays: on the ctx "
                         "side, the gen nodes' host arenas taking ctx demotions (ctx); or on the instance (gen): ctx "
                         "ranks gather its head slices from its HBM over the NIC, and its members write its units out "
                         "whole into its nodes' host memory, which the ctx side shares (the ctx side keeps no copy of "
                         "a handed-off prompt)")
    ap.add_argument("--gc-mode", default="auto", choices=("auto", "freeze", "young", "paced"),
                    help="Python's garbage collector: its own schedule (auto: a full collection walks the whole "
                         "directory and every message waits for it), or freeze: once the directory is built and then "
                         "every --gc-freeze-s, one full collection of what is not frozen yet and gc.freeze() of what "
                         "survives it, so no collection walks the directory again; Python's own full collections "
                         "still come between two steps, each walking all that is not frozen yet. young: at the start, "
                         "one full collection and gc.freeze(), then no full collection ever (CPython's generational "
                         "collector; exact while the service makes no reference cycles: _gc_start). paced: freeze, "
                         "and Python starts no full collection by itself, so every object is walked by one full "
                         "collection at most (a step's), and a step's pause is what survived since the previous one "
                         "(GcSteps)")
    ap.add_argument("--gc-freeze-s", type=float, default=60.0,
                    help="with --gc-mode freeze or paced: seconds between two collect-and-freeze steps (each one "
                         "walks only what was made since the last one)")
    ap.add_argument("--pick-lane-first", action="store_true",
                    help="handle a received message of a prefill rank's pick lane (a picked ADMIT, its stages' "
                         "destination receipts and read reports) before the received messages of other kinds, each "
                         "sender's own messages kept in order (atrium/service/inbox.py); off: arrival order")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="a core switch (PolicyConfig / PathConfig field), e.g. --set ladder=1 --set hot_window_s=10")
    ap.add_argument("--profile", action="append", default=[], metavar="KEY",
                    help="a deployment profile (python3 -m atrium.profiles explain KEY): a key, engine/model/system/"
                         "ctx/gen/workload, or one facet, DIMENSION=VALUE (workload=agentx); repeatable, a later one "
                         "wins. Its policy.* and path.* values apply as --set, its service.* values as their flags; an "
                         "explicit --set or flag wins. Each value is printed with its source. Its <role>.rank.* values "
                         "are compared with the settings each rank's hello reports: every difference is logged and in "
                         "the stats (rank_settings), none is applied")
    return ap


def service(ap: argparse.ArgumentParser, a: argparse.Namespace, argv, token: Optional[str]):
    """(the AtriumService of a parsed command line, the start-up lines of its settings). With --profile, the profile's
    values apply first (settings.resolve) and its ranks' values are what their hellos are compared with (reported,
    never applied: ranksettings.py). A setting refused raises ValueError."""
    sets, said = settings.resolve(ap, a, argv)  # (--profile's values first; --set and explicit flags win)
    ranks = settings.rank_profile(a.profile) if a.profile else None
    svc = AtriumService(a.expect, policy=a.policy, claim_timeout_s=a.claim_timeout_s,
                        lease_timeout_s=a.lease_timeout_s, rewind_tokens=a.rewind_tokens,
                        gen_pool=a.gen_pool,
                        sets=sets, rank_timeout_s=a.rank_timeout_s, gen=a.gen,
                        given_up_alert_frac=a.given_up_alert_frac,
                        instance_main=a.instance_main, host_timeout_s=a.host_timeout_s, token=token,
                        dedupe_wait_s=a.dedupe_wait_s, dedupe_min_tokens=a.dedupe_min_tokens,
                        dedupe_max_per_rank=a.dedupe_max_per_rank, expect_timeout_s=a.expect_timeout_s,
                        stats_detail=a.stats_detail,
                        pick_grant_trail=a.pick_grant_trail, expect_optional=a.expect_optional,
                        optional_wait_s=a.optional_wait_s,
                        validate_export_epoch=a.validate_export_epoch, rank_profile=ranks, profile=a.profile)
    return svc, said


def tail_trace(svc, ms):
    """--tail-trace-ms: installs the tail trace. Off (0): nothing is installed."""
    if ms <= 0:
        return None
    from atrium.service.tailtrace import TailTrace

    return TailTrace(svc, ms)


def main(argv=None):
    ap = parser()
    a = ap.parse_args(argv)
    token = a.token.strip() or None
    if token == "auto":
        if not a.address_file:
            ap.error("--token auto needs --address-file (workers read the token there)")
        import secrets

        token = secrets.token_hex(16)
    if token is not None and any(c.isspace() for c in token):
        ap.error("--token: no whitespace")
    import zmq

    out, err = _LossyStream(sys.stdout), _LossyStream(sys.stderr)
    sys.stdout, sys.stderr = out, err

    try:
        svc, said = service(ap, a, argv, token)
    except ValueError as exc:  # (a --set the service refuses, a profile that does not load, ...): exit status 2
        ap.error(str(exc))
    for line in said:
        print(f"[atrium-svc] {line}", flush=True)
    svc.tick_sliced = True  # (each tick call one unit: the loop runs the next ones between messages)
    _gc_start(a.gc_mode)
    ctx = zmq.Context()
    sock = ctx.socket(zmq.ROUTER)
    sock.setsockopt(zmq.ROUTER_MANDATORY, 0)
    sock.setsockopt(zmq.ROUTER_HANDOVER, 1)  # a worker that reconnects under its name takes the name over
    sock.setsockopt(zmq.SNDHWM, 0)
    sock.setsockopt(zmq.RCVHWM, 0)
    sock.bind(a.bind)
    port = sock.getsockopt(zmq.LAST_ENDPOINT).decode().rsplit(":", 1)[1]
    addr = f"{_my_ip()}:{port}"
    if a.address_file:
        write_address_file(a.address_file, addr, token)
    print(f"[atrium-svc] listening on {addr} (expect {a.expect} workers)"
          + (f", deployment token {token}" if token is not None else ""), flush=True)
    poller = zmq.Poller()
    poller.register(sock, zmq.POLLIN)
    t_tick = t_log = time.monotonic()
    if svc._detail is not None:
        svc._detail.window(svc.nmsg, t_log)  # (the first window starts now)
    GcPauses.get()  # (the collector's pauses timed from here on)
    gc_steps = GcSteps(a.gc_mode, a.gc_freeze_s)  # (the first step comes once the directory is built)
    control = Control(a.control_probe_s, time.perf_counter) if a.control_probe_s > 0 else None
    cpu0 = time.process_time()

    mx_in = svc._mx.counter_id("service_bytes_in") if svc._mx is not None else 0
    mx_out = svc._mx.counter_id("service_bytes_out") if svc._mx is not None else 0

    def send(outs):
        for name, m in outs:
            data = P.encode(m)
            if svc._mx is not None:
                svc._mx.count(mx_out, len(data))
            sock.send_multipart([svc.route(name).encode(), data])

    if os.environ.get("ATRIUM_SGL_P_GRANT_TRACE", "0") == "1":
        from atrium.service.granttiming import ServiceTrace

        def send_trace(name, data):
            if svc._mx is not None:
                svc._mx.count(mx_out, len(data))
            sock.send_multipart([svc.route(name).encode(), data])

        trace = ServiceTrace(svc, send, send_trace, os.environ.get("TRTLLM_ATRIUM_NATIVE_DIR"))
        send = trace.send

    def failed(raw, ident, exc):  # (one bad message must not take the deployment down)
        svc.counters["handler_error"] += 1
        print(f"[atrium-svc] ERROR handling {raw[:80]!r} from {ident!r}: {exc!r}", flush=True)
        import traceback

        traceback.print_exc()

    inbox = Inbox(True) if a.pick_lane_first else None

    def pending(i=inbox, p=poller) -> bool:  # (defaults, not closure cells: main's own loads stay plain locals)
        return bool(i) or bool(p.poll(0))

    detail = svc._detail
    writer = _StatsWriter(a.stats_file or None)  # (without a file: it makes the stats lines and prints them)
    stats = StatsLine(svc, a.gc_mode, out, err, control, cpu0, writer)

    def waiting():  # (with --pick-lane-first, a message taken off the socket waits in the inbox)
        return inbox or sock.getsockopt(zmq.EVENTS) & zmq.POLLIN

    tail_trace(svc, a.tail_trace_ms)
    # (SIGTERM, with a stats file and no handler of the caller's: the loop ends after its pass; a caller's own
    # handler, a wrapper's, is left in place. On every way out the queued stats lines get up to 1 s)
    term = []
    if a.stats_file and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL:
        signal.signal(signal.SIGTERM, lambda signum, frame: term.append(signum))
    try:
        while not term:
            ev = dict(poller.poll(timeout=0 if inbox or svc.tick_unit else int(a.tick_s * 1000)))
            now = time.monotonic()
            if sock in ev and inbox is None:
                for _ in range(1000):
                    try:
                        ident, raw = sock.recv_multipart(zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    # each message's own time: one per poll stamped a busy batch's late messages up to 46 ms before
                    # they were handled, before the gen's admission that sent the claim
                    now = time.monotonic()
                    try:
                        if svc._mx is not None:
                            svc._mx.count(mx_in, len(raw))
                        msg = P.decode(raw)
                        send(svc.receive(ident.decode(), msg, now))
                    except Exception as exc:  # noqa: BLE001
                        failed(raw, ident, exc)
            elif inbox is not None and (sock in ev or inbox):
                for _ in range(1000):
                    while True:  # (all that came, then the next in the inbox's order: Inbox)
                        try:
                            ident, raw = sock.recv_multipart(zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        t_in = time.perf_counter() if detail is not None else None  # (its inbox wait starts)
                        try:
                            if svc._mx is not None:
                                svc._mx.count(mx_in, len(raw))
                            msg = P.decode(raw)
                            inbox.put(ident, msg.get("t"), (ident, raw, msg, t_in))
                        except Exception as exc:  # noqa: BLE001
                            failed(raw, ident, exc)
                    if not inbox:
                        break
                    ident, raw, msg, t_in = inbox.take()
                    now = time.monotonic()
                    if detail is not None:
                        detail.t_in = t_in
                    try:
                        send(svc.receive(ident.decode(), msg, now))
                    except Exception as exc:  # noqa: BLE001
                        failed(raw, ident, exc)
            if svc.tick_unit or now - t_tick >= a.tick_s:
                if not svc.tick_unit:
                    t_tick = now
                while True:  # (a unit of the tick, and the next ones while no message waits)
                    try:
                        k, t0 = (tick_step(svc), time.perf_counter()) if detail is not None else (None, 0.0)
                        outs = svc.tick(now)
                        t1 = time.perf_counter() if detail is not None else 0.0
                        send(svc.stamp(outs))
                        if detail is not None:
                            detail.ran_tick(k, t1 - t0)
                    except Exception as exc:  # noqa: BLE001  (it ends its tick: AtriumService.tick)
                        svc.counters["tick_error"] += 1
                        print(f"[atrium-svc] ERROR in tick: {exc!r}", flush=True)
                    if not svc.tick_unit or waiting():
                        break
                    now = time.monotonic()
            gc_steps.step(now, svc.core is not None)
            if control is not None:
                control.maybe(now, pending)  # (idle only: no message waits behind it)
            if stats.job is None and now - t_log >= a.log_s:
                t_log = now
                stats.begin(now)
            while stats.job is not None:  # (a unit, and the next ones while no message waits; made on the writer's)
                t0 = time.perf_counter() if detail is not None else 0.0
                stats.step()
                if detail is not None:  # (the line's own units: in the next window)
                    detail.ran("stats", time.perf_counter() - t0)
                if waiting():
                    break
    finally:
        writer.flush(1.0)
    if term:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.raise_signal(signal.SIGTERM)  # (the process ends as SIGTERM ended it before)
