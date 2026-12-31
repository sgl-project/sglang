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
"""The atrium directory service: one process per deployment wrapping the engine-agnostic atrium core.

What it adds to the core (``atrium.core.directory.Directory``):

- **Participants and locations.** Every GPU worker process says hello with its layout, KV pool capacity, the FABRIC
  export of its GPU pools and its host arena. A GPU is one core location; the arenas of a node together are the node's
  host location. The directory is built once ``--expect`` workers said hello.
- **Host slots.** Host arenas are passive memory: this service hands out their slots (one allocator per arena and
  lifecycle; a unified arena: one chunk allocator its lifecycles share) when it orders a move to a host and takes them
  back when the core drops a host copy. No engine round trip is needed to drop host data; leases keep the core from
  dropping what a reader reads.
- **Slots of every copy.** The engine's per-block slots go to the core with every call that makes a copy
  (``publish_*``, ``transfer_main``, ``complete``), so every Drop and Move the core emits names the engine pages.
- **Requests.** Keys arrive once (``admit``); later messages name the request id. Orders are routed to the process
  that owns the source (moves) or the location (drops).
- **Host-to-host moves.** A host that has to make room moves its lowest-value units to another node's host when that
  one has room (core demote target "host"), over the NIC: the process owning the destination arena reads them (or,
  towards a generation node, a context process owning the source arena writes them). No GPU is crossed. Only when
  every arena owner has a NIC agent; otherwise a full host drops.
- **Host daemons.** A generation node whose GPU processes run without atrium still lends its host memory: an
  ``atrium.hostd`` per NUMA node says hello with role ``host`` and its NIC-registered arena. The service carves the
  arena whole-head (READY ``carve``) and counts it in its node's host location, a passive one: the ctx ranks write and
  read it over the NIC, and nothing moves between two passive hosts. A host daemon whose FREE heartbeats stop for
  ``host_timeout_s`` is lost like a worker.
- **Ordering.** A gen's claim that arrives before the ctx's prefill report is buffered; an admission whose load reads
  the destination of a move still in flight (a gen spilling to its host) is answered when that move completes.
- **A request admitted again on another rank.** The earlier admission is kept under another core id (an orphan,
  found by (request, rank)) until its rank frees it; the new one is admitted as usual.
- **Prefix streaming** (opt-in: a ctx that declares ``prefix_release``, gens that declare ``gen_prefix_landing``): a
  request's prefix staged into its bound generation node's host, its early release, and its gen's own landing under a
  grant that holds both copies (``prefixstream.py``).

Where it lives: this module holds the state (``AtriumService.__init__``), the entry points (``handle``, ``tick``)
and the stats; the rest are mixins of ``AtriumService``, one per part of the protocol: ``membership.py`` (hellos, the
build, READY, a participant's loss), ``flow.py`` (a request's admission, prefill report, claim and end) and
``orders.py`` (the core's orders routed to the processes that run them, and their results), ``facts.py`` (what the
participants declare about their engines and nodes in their hellos), ``instance.py`` (groups of processes that each
hold a part of every block: attention-TP instances, pipeline-parallel ctx servers), ``epochs.py`` and ``ownerboots.py``
(validated reads under export epochs and owner boots, opt-in), ``prefixstream.py`` (prefix streaming, opt-in);
``detail.py`` (the detailed stats, ``--stats-detail``). ``records.py`` holds a participant's and a request's records,
``main.py`` the process (command line, ZeroMQ loop, stats file).

Standalone: imports numpy, pyzmq, msgpack and the core, no engine. Run as ``python3 -m atrium.service`` (the atrium
repository on PYTHONPATH, or installed) or as a script (``python3 <repo>/atrium/service/service.py``).
"""

import collections
import itertools
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

if not __package__:  # run as a script: the repository root on the path
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from atrium import metrics  # noqa: E402
from atrium.metrics import schema as MS  # noqa: E402
from atrium.service import protocol as P  # noqa: E402
from atrium.service.detail import Detail  # noqa: E402
from atrium.service.epochs import ExportEpochs  # noqa: E402
from atrium.service.facts import EngineFacts  # noqa: E402
from atrium.service.flow import RequestFlow  # noqa: E402
from atrium.service.claimland import ClaimLanding  # noqa: E402
from atrium.service.ctxtier import CtxTier  # noqa: E402
from atrium.service.hostslots import Arena  # noqa: E402
from atrium.service.instance import Hist, Instances  # noqa: E402
from atrium.service.latelease import LateLeases  # noqa: E402
from atrium.service.membership import Membership  # noqa: E402
from atrium.service import coreimpl, hungmoves, quorum  # noqa: E402
from atrium.service.orders import Orders  # noqa: E402
from atrium.service.ownerboots import OwnerBoots  # noqa: E402
from atrium.service.pickreads import PickReads  # noqa: E402
from atrium.service.prefixstream import PrefixStream  # noqa: E402
from atrium.service.rankoffers import RankOffers  # noqa: E402
from atrium.service.ranksettings import RankSettings  # noqa: E402
from atrium.service.records import Participant, SReq, _core  # noqa: E402
from atrium.service.slotgens import SlotGens  # noqa: E402
from atrium.service.yieldoffer import YieldOffers  # noqa: E402

__all__ = ["AtriumService"]

#: messages the service answers whoever sends them (operators' tools; a rank's hello / bye / clock)
_ANY_SENDER = frozenset((P.HELLO, P.BYE, P.CONFIG, P.CLOCK))
#: the requests a tick's CLAIM TIMEOUT line names (it counts them all: one line per tick, however many)
CLAIM_TIMEOUT_NAMED = 4
#: the fields of a hello its ATRIUM_HELLO line shows, and the fields no ATRIUM_HELLO or ATRIUM_READY line shows (NIXL
#: metadata and addresses)
HELLO_LOGGED = ("name", "role", "host", "numa", "device", "rank", "groups", "boot", "capabilities", "instance",
                "pool_capacity", "kv_logical", "kv_bufs", "nic", "arena")
NOT_LOGGED = frozenset(("meta", "meta2", "blob", "dram_bounds", "bounds", "export", "bufs"))


def _compact(value):
    """``value`` as an ATRIUM_HELLO or ATRIUM_READY line shows it: without NOT_LOGGED fields, bytes as ``<bytes>``."""
    if isinstance(value, dict):
        return {k: _compact(v) for k, v in value.items() if k not in NOT_LOGGED}
    if isinstance(value, (list, tuple)):
        return [_compact(v) for v in value]
    if isinstance(value, bytes):
        return "<bytes>"
    return value


class AtriumService(YieldOffers, Membership, RequestFlow, ClaimLanding, Orders, EngineFacts, CtxTier, LateLeases, Instances,
                    ExportEpochs, OwnerBoots, PrefixStream, RankOffers, SlotGens, PickReads):
    """The service's state machine. ``handle(name, msg, now)`` returns ``[(participant name, message)]`` to send;
    ``tick(now)`` likewise. Transport-free, so tests drive it directly."""

    def __init__(self, expect: int, policy: str = "value", claim_timeout_s: float = 300.0,
                 lease_timeout_s: Optional[float] = 300.0, rewind_tokens: int = 1024,
                 watermarks: Optional[dict] = None, host_moves: bool = True, gen_pool: bool = False,
                 ctx_pool: bool = False, sets: Optional[dict] = None, rank_timeout_s: float = 0.0,
                 gen: str = "auto", instance_main: str = "ctx", host_timeout_s: float = 30.0,
                 token: Optional[str] = None, dedupe_wait_s: Optional[float] = None,
                 dedupe_min_tokens: Optional[int] = None, dedupe_max_per_rank: Optional[int] = None,
                 expect_timeout_s: Optional[float] = None, stats_detail: bool = False,
                 validate_export_epoch: bool = False,
                 rank_profile: Optional[dict] = None, profile: Sequence[str] = (), given_up_alert_frac: float = 0.1,
                 pick_grant_trail: bool = False, expect_optional: int = 0, optional_wait_s: float = 60.0):
        #: the hellos the directory waits for, and how long after the first one it builds with who came (quorum.py)
        self.expect, self.expect_timeout_s, self.t_first = int(expect), expect_timeout_s, None
        self.expect_optional, self.optional_wait_s, self.t_expect = int(expect_optional), float(optional_wait_s), None
        self.refused_deployment = None  # why the build refused the deployment (facts.Refusal): every hello is refused
        #: the deployment token (None: none): a hello whose token is not this one is refused (REFUSED), so a worker of
        #: another deployment (a shared or stale address file) never joins this pool; None and a hello without one:
        #: no check
        self.token = token or None
        #: where the main copy of a request handed to an attention-TP instance stays.
        #: "ctx" (the default): on the ctx side -- the members do not claim; nothing is held, spilled or
        #: read on the gen GPUs; their host arenas are plain host arenas of the gen nodes, which the ctx ranks write and
        #: read whole-head over the NIC. "gen": it moves to the instance (claims, holds, spills to its host domain as
        #: head slices, which the ctx ranks stage and gather)
        if instance_main not in ("ctx", "gen"):
            raise ValueError(f"instance_main must be ctx or gen, not {instance_main!r}")
        self.instance_main = instance_main
        #: are the generation servers in the pool? "pool": a context-only request's hand-off waits for the
        #: gen's claim (its prompt FA main copy moves there); "none": the gen servers run without atrium (a TEP gen),
        #: so a context-only request ends where its ctx frees it and its main copies stay on the ctx side (that GPU,
        #: then its hosts); "auto": "none" exactly when no gen participant said hello
        if gen not in ("auto", "pool", "none"):
            raise ValueError(f"gen must be auto, pool or none, not {gen!r}")
        self.gen_mode = gen
        self.gen_none = False  # set by _build
        self.host_moves = bool(host_moves)
        #: gen VRAM pool (core gen_finish="stay" + paths.gen_read_via_nic): the prompt FA stays in gen HBM after
        #: decode as the main copy, a ctx reads it over the NIC (GPUDirect RDMA on the gen GPU's own rail)
        self.gen_pool = bool(gen_pool)
        #: ctx VRAM pool (core ctx_pool): ctx HBM takes at-rest units from hosts (C2C) and gens (NIC)
        self.ctx_pool = bool(ctx_pool)
        self.excluded_wait_s = 1.5  # an admit cut at a gen main copy waits this long for the spill (see _on_admit)
        self.parked: list = []  # [(name, admit message)] admits waiting for a spill
        #: in-flight dedupe (core --set dedupe=1): an admit whose next >= dedupe_min_tokens tokens a registered
        #: request is computing right now waits (at most dedupe_wait_s, below the rank's 10 s admit timeout) for that
        #: request's prefill report, then is looked up again (once): it lands those blocks instead of computing them
        self.dedupe_wait_s = dedupe_wait_s
        self.dedupe_min_tokens = dedupe_min_tokens
        self.dedupe_max_per_rank = dedupe_max_per_rank  # a parked admit holds one of its rank's late-bind places
        self.dd_parked: Dict[str, list] = {}  # core ref computing the blocks -> [(name, admit message)]
        self.trace_keys = int(os.environ.get("ATRIUM_TRACE_KEYS", "0") or 0)  # see protocol.trace_pick
        #: other core switches by name (PolicyConfig or PathConfig fields), e.g. {"ladder": True}
        aliases = _core()[0].KEY_ALIASES  # old key names (deployment templates) map to the current ones
        self.sets = {aliases.get(k, k): v for k, v in (sets or {}).items()}
        # some switches never reach a running service: an oracle's knowledge of the future (kind=oracle,
        # oracle_level), rules switched off for a study (ablate), and the reuse predictor, whose bucket edges were
        # fixed from earlier runs of a workload and which reads a request's max_tokens (reuse_model=predict) until it
        # is rewritten causal and online
        bad = sorted(k for k in self.sets if k in SIM_ONLY_SETS)
        if bad:
            raise ValueError(f"--set {', '.join(bad)}: simulator-only (an oracle's knowledge of the future, or a rule "
                             f"switched off for a study); use --policy value|lru")
        fact = sorted(k for k in self.sets if k in FACT_SETS)
        if fact:
            raise ValueError(f"--set {fact[0]}: {FACT_SETS[fact[0]]}")
        if self.sets.get("reuse_model") == "predict":
            raise ValueError("--set reuse_model=predict: the reuse predictor is simulator-only (its bucket edges are "
                             "fixed from earlier runs and it reads max_tokens)")
        # a feature turned on needs its workload priors (the core's, and the dedupe values here): refused at start,
        # where an error stops the service (at the first hello it is only logged)
        cc = _core()[0]
        pc, names = cc.PolicyConfig(), {"dedupe", *cc.PRIORS, *(n for f in cc.PRIORS.values() for n in f)}
        cc.set_fields({k: v for k, v in self.sets.items() if k in names}, pc)
        missing = cc.unset_priors(pc)
        if pc.dedupe and None in (self.dedupe_wait_s, self.dedupe_min_tokens, self.dedupe_max_per_rank):
            missing["dedupe"] = [k for k in DEDUPE if getattr(self, k) is None]
        if missing:
            raise ValueError(cc.priors_error(missing))
        #: ATRIUM_SVC_IMPL, read here once: the core the build makes the directory of (coreimpl.py)
        self.core_impl = coreimpl.chosen()
        self.host_moves_on = False
        self.fabric_known = False  # the hellos declared every node's NVLink fabric domain (assign_fabric)
        self.gen_nodes: set = set()
        self.instances: Dict[str, list] = {}  # attention-TP instance name -> member participants (member order)
        self._sealed: tuple = ()  # the instances' locations and host domains (lookups do not read them)
        #: ctx locations lookups never read: a ctx whose copies are its engine's own, a ctx group (no reader gathers
        #: its members' parts)
        self._ctx_unread: tuple = ()
        self._ctx_unread_set: frozenset = frozenset()  # (the same, for membership tests)
        self._rejoining: Dict[str, set] = {}  # ctx group -> its members back since it was lost (_group_rejoin)
        # (ctx group leader, request) -> its ended plans whose lease waits for their members' LANDED, oldest first
        self._landing: Dict[tuple, list] = {}
        self.features: list = []  # (feature, on / off, reason) the build decided (_feature_table)
        self.no_domain: dict = {}  # instance -> its members without a host arena (no host domain)
        #: instance measurements: spills, the next turn's arrival, parked admits (ms); only with instance members
        self.inst_ms: Dict[str, object] = collections.defaultdict(Hist)
        self._chain_end: "collections.OrderedDict[bytes, float]" = collections.OrderedDict()  # last prompt key -> t
        self._parked_at: "collections.OrderedDict[bytes, float]" = collections.OrderedDict()  # cut key -> first park
        self.policy = policy
        self.claim_timeout_s = float(claim_timeout_s)
        #: a participant silent this long is lost (0: only an explicit bye or a new process under its name). Ranks send
        #: a FREE report every second; a pool thread can block for tens of seconds (a peer import waits up to 30 s)
        self.rank_timeout_s = float(rank_timeout_s)
        #: a host daemon silent this long (it sends FREE every second) is lost, its arena with it (0: never)
        self.host_timeout_s = float(host_timeout_s)
        #: one alert line when the pages of a gen's given-up claims cross this fraction of its pool (0: none)
        self.given_up_alert_frac = float(given_up_alert_frac)
        self.hostd_nodes: set = set()  # nodes whose host location is host daemons' arenas
        self._carve_bufs = None  # the KV buffers host daemons' arenas are carved by (CAP_ARENA_REGIONS; None: whole-head)
        self._carve_lg = None  # their layer groups {key: lg} (CAP_GROUPED_REGIONS; None: all full attention)
        self.last_seen: Dict[str, float] = {}
        self.lease_timeout_s = lease_timeout_s
        self.rewind_tokens = int(rewind_tokens)
        self.watermarks = watermarks
        self.parts: Dict[str, Participant] = {}
        #: name -> (incarnation, routing id) of the worker's current socket (receive; protocol.route_id); the routing
        #: ids each name's route moved away from (never applied again); per name and boot id, the newest (mono, n) routed
        self.routes: Dict[str, tuple] = {}
        self.superseded: Dict[str, set] = collections.defaultdict(set)
        self.route_top: Dict[str, dict] = collections.defaultdict(dict)
        #: connection tokens (#64): this service lifetime's id, and per name the participant a token was issued for
        #: and the token ([session, n], in its WELCOME and READY; every other frame of a versioned socket carries it)
        self.session = int.from_bytes(os.urandom(6), "big")
        self._token_ids = itertools.count(1)
        self.tokens: Dict[str, tuple] = {}
        self.by_loc: Dict[int, Participant] = {}
        self.host_locs: Dict[int, object] = {}  # node -> host Location
        self.arenas: List[Arena] = []
        self.arenas_of_node: Dict[int, List[Arena]] = {}
        self.core = None
        self.cfg = None
        self.fa_lg = self.win_lg = None
        self.lc_of_lg: Dict[int, str] = {}
        self.reqs: Dict[str, SReq] = {}
        self.orphans: Dict[tuple, SReq] = {}  # (request, ctx rank name) -> an earlier admission on another rank
        self.claimed_early: Dict[tuple, tuple] = {}  # claim_at_landing: claims waiting for their report (claimland.py)
        # move id -> (Move, dst global slots (None: a pull, its rank reports them), the participant that runs it)
        self.moves: Dict[int, tuple] = {}
        #: a host -> host move whose destination spans several arenas of its node runs as one read per destination
        #: arena, each by that arena's owner (a NIC read lands in the reader's own registered arena only), and so does
        #: a move out of a GPU whose rank writes one arena per order (CAP_OWN_ARENA), all by that rank (spillparts.py):
        #: part id -> the move's id; the move's id -> {"mv": the move, "left": part ids still running, "ok": every part
        #: ended well, "dst": all its destination slots, "stale": the parts' stale source pages}. Part ids (in
        #: self.moves too) are above every core move id.
        self.part_of: Dict[int, int] = {}
        self.split_moves: Dict[int, dict] = {}
        self.hung_moves: Dict[int, tuple] = {}  # (move_deadline_s) moves reported hung, until they end: hungmoves.py
        self.kept_until: Dict[int, float] = {}  # moves of a lost writer that reports them later: until when (hungmoves.py)
        self.carried_boot: Dict[int, object] = {}  # moves a writer's new process carries: the boot that received them
        self._part_ids = itertools.count(1 << 50)
        self.waiting_on_move: Dict[int, List[SReq]] = collections.defaultdict(list)
        # checksum mode's digest maps hold every block key ever computed: capped, oldest first out (a key whose digest
        # is gone is not checked; uncapped, the node running the service and the frontend grew by ~74 GiB in an hour)
        cap = int(os.environ.get("ATRIUM_SVC_DIGESTS_MAX", "1000000"))
        self.digests: Dict[bytes, int] = _Capped(cap)
        # other valid digests of a key: every recomputation's bytes (batch-dependent MoE numerics differ in the last
        # bits). The directory keeps one copy where computations of a key meet (hand-off and spill dedupe onto a copy
        # that is already there, rebased landings), so any of them may be the bytes a later landing reads (seen on
        # hardware: landings refused, whole chains read from a gen host main copy that held an earlier computation than
        # the digest a later request's claim had set). The first digest stays; at most digest_alts_max others, oldest
        # out first.
        self.digests_alt: Dict[bytes, list] = _Capped(cap)
        self.digest_alts_max = 15
        # checksum mode: key -> (request, how, when, which process) that set it
        self.digest_src: Dict[bytes, tuple] = _Capped(cap)
        self.snap_digests: Dict[tuple, int] = _Capped(max(1, cap // 5))
        #: moves to a host whose slots are still held by moves out of it (the core counts the room as soon as it
        #: orders those): (Move, first try), retried when a move ends and on ticks, aborted after slot_wait_s
        self.slot_waits: List[tuple] = []
        self.slot_wait_s = 30.0
        #: local reclaim (core gen_rest_reserve / gen_offer): per gen rank, the last offer sent (its slots; None once an
        #: unoffer's ok answer took units out of it: _secured); the questions to gen ranks about offered copies an
        #: admitted request reads: id (< 0) -> (request, lease, gen participant)
        self.offer_sent: Dict[str, bytes] = {}
        self.offer_units: Dict[str, dict] = {}  # ctx_hold: per rank, unit id -> its copies' (a, b) as last sent
        #: (rank, "fa" / "snap") an unoffer took units out of the offer of, until its next offer of that kind goes
        #: out: None, or (since, units) once an ok answer left units offered in the core that the rank had taken out
        #: (_secured; their time until that offer is stale_offer_unit_s)
        self.offer_taken: Dict[tuple, object] = {}
        self.secures: Dict[int, tuple] = {}
        self._secure_ids = itertools.count(1)
        #: the pins asked of gen ranks for the running pages a plan reads (Location.read_pins, flow._secure), answered
        #: or not, until their lease ends and the rank is told (ORDERS unpin): id (< 0) -> (lease, gen participant,
        #: slots)
        self.read_pins: Dict[int, tuple] = {}
        #: move_leased: plans told to read blocks from a moved copy (PLAN replace), until their ctx answers: id ->
        #: (lease, run, a, b, old location, new location)
        self.replans: Dict[int, tuple] = {}
        self._replan_ids = itertools.count(1)
        #: void_pinned_s: plans told they are void (PLAN void with "n") until their ctx answers: id -> (request, lease,
        #: bytes it holds where room was short); gen locations short of pages: location -> (since when, shortfall)
        self.voids: Dict[int, tuple] = {}
        self.void_kept: Dict[int, object] = {}  # leases whose ctx answered it had taken the plan: id -> lease
        self.short_since: Dict[object, tuple] = {}
        self._plan_ids = itertools.count(1)  # CAP_PLAN_ID: the id of every plan answered to a ctx that declares it
        #: lease_at_read, lease_at_pick: what the ADMIT "probe" at each queued request's arrival found, until its admit
        #: or CTX_FREE: (ctx, request) -> resume blocks (a lost ctx's go: Membership._lose)
        self.probes: Dict[tuple, int] = {}
        self.fanned: Dict[int, list] = {}  # lease_at_pick: a void or replace to several readers: n -> [left, ok, all]
        self._now = 0.0
        self._claims_waiting: dict = {}  # records whose claim waits for its prefill report (claimland.py)
        self._claim_releases: List[tuple] = []  # zero claim ACKs by claim id that _given_up queued (flow.py)
        self._aborted: List[int] = []  # moves given up while routing: admissions waiting on them are answered
        #: moves out of pages their rank released on its own: their DONE fails (facts.py); a mark goes with its move's
        #: entry (orders._unlist_move)
        self.void_moves: set = set()
        self.counters = collections.Counter()
        #: unified host arenas: per node, the free bytes and number of partly used chunks per lifecycle
        self.frag: Dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
        self._frag_cid: Dict[str, int] = {}
        self._mx = metrics.get()  # ATRIUM_METRICS; the directory built in _build attaches its own hooks
        if self._mx is not None:
            self._mx.proc = "service"
            self._mx.update_meta(svc_stamps="message")  # (metrics/align.py: stamps before it are per poll batch)
            self._mx_cpu = MS.H["service_cpu_ns"]
            self._mx_cpu_t: Dict[str, int] = {}
        self.tp_ready_seen: dict[str, dict] = {}  # instance -> member index -> process boot
        self.tp_go_sent: dict[str, tuple] = {}  # instance -> boots of the cohort last given GO
        self.cpu = collections.Counter()  # message type -> CPU seconds
        self.wall = collections.Counter()
        self.nmsg = collections.Counter()
        #: --stats-detail: the load per log period, the pool report, ... (detail.py); None: none of it is kept
        self._detail = Detail(self.parts) if stats_detail else None
        #: --validate-export-epoch: reads of copies whose owner exports with an epoch are granted with their labels
        #: (epochs.py); off: no label is made and every message is as before
        self.validate_epoch = bool(validate_export_epoch)
        #: the plans that read running requests' pages (their pins) and landed in the last RECENT_READ_S, (time, ref,
        #: ranges), for a lost report that comes after their landing (the gen frees before it reports: _void_readers)
        self._landed_reads: collections.deque = collections.deque()
        self._epoch_init()
        self._gens_init()  # (read_at_pick: host-slot generations, slotgens.py)
        self._ps_init()  # (prefix streaming: requests staged, released or landed by their gen; prefixstream.py)
        #: --profile: the ranks' settings (their hellos') against the profile's <role>.rank.* values, {role: {variable:
        #: (value, file:line)}} (ranksettings.py): logged and in the stats, never decided on; None: no profile
        self._rank_settings = RankSettings(rank_profile, profile) if rank_profile is not None else None
        if pick_grant_trail:
            from atrium.service.granttrail import PickGrantTrail

            self._pick_grant_trail = PickGrantTrail(self)

    # ------------------------------------------------------------------------------------------ entry points
    def receive(self, ident: str, msg: dict, now: float) -> List[tuple]:
        """A frame from the routing id ``ident`` (#64). Any frame but a HELLO of a versioned socket acts only with the
        connection token this service lifetime issued to the name's current participant (``stamp``): a frame queued
        from an earlier lifetime, or sent before its process read its WELCOME, never does, whatever the route and the
        clocks; without one and with no route for the name, it is answered RESET (the service restarted). Then it is
        applied only from the name's current socket, after ``_reroute`` let it move the route there (a superseded
        socket of the same process carries a valid token: the route stops it). Otherwise dropped and counted, with no
        answer. ``handle`` never sees the token."""
        name, inc = P.route_of(ident)
        t = msg.get("t")
        key = msg.pop("ctok", None)
        cur = self.routes.get(name)
        if inc is not None and t != P.HELLO:
            issued = self.tokens.get(name)
            if issued is None or issued[0] is not self.parts.get(name) or key != issued[1]:
                if cur is None:
                    self.counters["reset_sent"] += 1
                    return [(ident, {"t": P.RESET})]  # (to that socket: route(ident) is ident itself)
                self.counters["frames_without_current_token_dropped"] += 1
                return []
        out: List[tuple] = []
        if cur is None or cur[1] != ident:
            why = self._reroute(name, inc, ident, cur, t, now, out)
            if why:
                self.counters[why] += 1
                return out
        if t == P.HELLO:  # (one line per hello, before it is handled)
            print("ATRIUM_HELLO " + json.dumps(_compact({k: msg.get(k) for k in HELLO_LOGGED})), flush=True)
        return self.stamp(out + self.handle(name, msg, now))

    def stamp(self, out: List[tuple]) -> List[tuple]:
        """Every WELCOME and READY carries the connection token of its participant: issued the first time one goes to
        that participant (a HELLO that replaced it issues a new one, and the old one stops acting at once). Each READY
        is logged in one line (ATRIUM_READY)."""
        for name, m in out:
            if m.get("t") == P.READY:
                print("ATRIUM_READY " + json.dumps(_compact({"name": name, **m})), flush=True)
            if m.get("t") in (P.WELCOME, P.READY):
                p = self.parts.get(name)
                if p is None:
                    continue
                issued = self.tokens.get(name)
                if issued is None or issued[0] is not p:
                    issued = self.tokens[name] = (p, [self.session, next(self._token_ids)])
                m["ctok"] = issued[1]
        return out

    def _reroute(self, name: str, inc, ident: str, cur, t, now: float, out: List[tuple]) -> Optional[str]:
        """Move ``name``'s route to ``ident``, or say why its frame is dropped. Once the route left a routing id, no frame
        of it is applied again. The route moves to: the next socket of the current one's process (same boot id and
        start, a higher socket count: any frame; a rank loses its old incarnation there, a host daemon keeps its state);
        a HELLO of another process: newer by ``protocol.newer``, or with no clock compared while the name has no live
        participant; any frame while the name has no route yet (the service restarted: a non-HELLO is answered RESET).
        Every move retires the id the route left. A socket older on its boot id than one already routed
        (CLOCK_MONOTONIC and the socket count never step back within a boot) is dropped whatever its payload, as is a
        bare name (a worker of the parent version) once the name has a versioned route."""
        if ident in self.superseded.get(name, ()):
            return "old_connection_frames_dropped"
        p = self.parts.get(name)
        absent = p is None or p.lost
        same = False
        if inc is None:
            if cur is not None and cur[0] is not None:
                return "bare_id_frames_dropped"
        elif cur is not None:
            same = cur[0] is not None and inc[:3] == cur[0][:3]
            top = self.route_top[name].get(inc[0])
            if same and inc[3] < cur[0][3] or not same and top is not None and (inc[1], inc[3]) < top:
                return "old_connection_frames_dropped"
            if not same and t != P.HELLO:
                return "frames_before_hello_dropped"
            if not same and not absent and cur[0] is not None and not P.newer(inc, cur[0]):
                return "hello_from_older_process_refused"
        if cur is not None:
            self.counters["connections_replaced"] += 1
            self.superseded[name].add(cur[1])
            self.counters["routes_superseded"] += 1
            if same and not absent and p.role != P.HOSTD:
                if self.core is None:
                    del self.parts[name]  # (before the build: it is counted again at its hello)
                else:
                    self._lose(p, "reconnected", now, out)
        if inc is not None:
            top = self.route_top[name].get(inc[0])
            self.route_top[name][inc[0]] = max(top, (inc[1], inc[3])) if top is not None else (inc[1], inc[3])
        self.routes[name] = (inc, ident)
        return None

    def route(self, name: str) -> str:
        """The routing id to send ``name``'s messages to (its current socket)."""
        r = self.routes.get(name)
        return name if r is None else r[1]

    def handle(self, name: str, msg: dict, now: float) -> List[tuple]:
        t = msg.get("t")
        c0, w0 = time.process_time(), time.perf_counter()
        self._now = now
        out: List[tuple] = []
        try:
            fn = getattr(self, f"_on_{t}", None)
            p = self.parts.get(name)
            if t not in _ANY_SENDER and (p is None or p.lost):
                # a process the directory does not know (the service restarted) or declared lost: it lets go of what it
                # holds for the pool and says hello again
                self.counters["reset_sent"] += 1
                out.append((name, {"t": P.RESET}))
            elif fn is None:
                self.counters[f"unknown_msg_{t}"] += 1
            else:
                self.last_seen[name] = now
                fn(name, msg, now, out)
                if self._aborted:
                    self._resolve_aborted(out)
                if self._claim_releases:
                    out.extend(self._claim_releases)
                    self._claim_releases.clear()
                if self._yread_ends:  # (d_yield READ_END: reads in flight this message ended, offered now)
                    self._yield_ends(now, out)
                if t == P.HELLO and self._rank_settings is not None and name in self.parts:
                    self._rank_settings.hello(name, msg)
                    self._report_settings()
        finally:
            dc = time.process_time() - c0
            dw = time.perf_counter() - w0
            self.cpu[t] += dc
            self.wall[t] += dw
            self.nmsg[t] += 1
            if self._detail is not None:
                self._detail.note(t, dw, out, msg, name, w0, dc)
            if self._mx is not None:
                ns = int(dc * 1e9)
                self._mx.hist(self._mx_cpu, ns)
                hid = self._mx_cpu_t.get(t)
                if hid is None:
                    hid = self._mx_cpu_t[t] = self._mx.hist_id(f"service_{t}_cpu_ns", "ns")
                self._mx.hist(hid, ns)
        return out

    def tick(self, now: float) -> List[tuple]:
        """The periodic work: whole, or with ``tick_sliced`` (the service's loop) its next unit only; the first unit
        begins a tick, and ``tick_unit`` is not 0 while one is under way (the loop runs the next units between
        messages). In a row at one ``now``, the units are the whole tick: the same work in the same order, each part
        routing its own output as it did."""
        out = self._tick_next(now)
        while self.tick_unit and not self.tick_sliced:
            out += self._tick_next(now)
        return out

    def _tick_next(self, now: float) -> List[tuple]:
        out: List[tuple] = []
        if self.core is None:
            return quorum.expect_tick(self, now, out)
        i = self.tick_unit
        if not i and self._rank_settings is not None:
            self._report_settings()  # (a build at a tick: its lines come at the next)
        c0 = time.process_time()
        self._now = now
        units, self.tick_unit = self._tick_units, 0  # (a unit that raises ends its tick, as it ended the whole one)
        units[i](self, now, out)
        self.tick_unit = (i + 1) % len(units)
        self.cpu["tick"] += time.process_time() - c0
        if not self.tick_unit:
            self.nmsg["tick"] += 1
        if self._detail is not None:
            self._detail.sent(out)
        return out

    def _tick_parts(self, now, out) -> None:
        if self.rank_timeout_s > 0 or (self.hostd_nodes and self.host_timeout_s > 0):
            for p in list(self.parts.values()):
                limit = self.host_timeout_s if p.role == P.HOSTD else self.rank_timeout_s
                if limit > 0 and now - self.last_seen.setdefault(p.name, now) > limit:
                    if not p.lost:
                        self._lose(p, "silent", now, out)
                    elif self._waiting(p):
                        self._rejoin_left(p, "silent")  # (it waits, lost, for its group: silent, it is gone too)
            self._resolve_aborted(out)
        if self.kept_until:
            hungmoves.expire_kept(self, now, out)
        self._expire_snap_drops(now, out)
        self._retry_slot_waits(out)
        if any(p.declares(P.CAP_LONG_QUEUES) for p in self.parts.values()):
            self._renew_queued(now)

    def _tick_reqs(self, now, out) -> None:
        lost: List[tuple] = []
        for r in list(self.reqs.values()):
            if r.claim_deadline is not None and now >= r.claim_deadline and not r.finished:
                self._claim_timeout(r, now, out, lost)
            elif r.claim_deadline is not None and now >= r.claim_deadline:
                self._ctx_free_missing(r)
            if (r.gen_done_pending is not None and now - r.gen_done_pending >= self.claim_timeout_s
                    and r.pending_claim is not None):
                # the prefill report never came: nothing becomes a main copy there
                self.counters["gen_done_buffer_timeout"] += 1
                self._given_up(r, "timeout")
        for r in [r for r in self.orphans.values() if not r.finished and r.claim_deadline is not None
                  and now >= r.claim_deadline]:  # (freed for a gen, then admitted again elsewhere: #59)
            self._claim_timeout(r, now, out, lost)
        if lost:
            self._claim_timeouts_logged(lost, now)
        if self.cfg.policy.ctx_private_copies:
            for r in [r for r in self.orphans.values() if r.finished and r.claim_deadline is not None
                      and now >= r.claim_deadline]:
                self._ctx_free_missing(r)  # (an orphan kept for its ctx's release, too)
        if any(ar.chunks is not None for ar in self.arenas):
            self._host_frag(now, out)

    def _tick_core(self, now, out) -> None:
        self._route(self.core.tick(now), out)

    def _tick_after(self, now, out) -> None:
        if self.short_since or self.voids or self.void_kept:
            self._void_pinned(now, out)  # (reaps ended records even after the shortage cleared; sends only under it)
        if self.secures:
            self._pins_unanswered(now, out)  # (one whose lease ended unanswered too: its plan still waits)
        if self.read_pins:
            self._unpin_ended(out)  # (leases that ended other than by their LANDED: a miss, a void, a time-out, a loss)
        if self._noted_leases:
            self._noted_ends(out)  # (the plans that read a lost arena's slots: their leases' ends, however they end)
        if self._ps:
            self._ps_tick(now, out)  # (prefix streaming: grants the tick ended, staging whose request ended)
        self._resolve_aborted(out)
        if self._claim_releases:
            out.extend(self._claim_releases)
            self._claim_releases.clear()
        if self._yread_ends:  # (the tick's lease time-outs and grant deadlines)
            self._yield_ends(now, out)
        self._retry_parked(now, out)
        if self.dd_parked:
            self._dedupe_expire(now, out)

    #: the periodic work's units, in order (the core's tick is one: its room making settles once, then is routed)
    _tick_units = (_tick_parts, _tick_reqs, _tick_core, _tick_after)
    #: the unit the next tick runs (0: the next one begins a tick)
    tick_unit = 0
    #: a tick call runs one unit (the service's loop), not the whole tick
    tick_sliced = False

    def _claim_timeout(self, r, now, out, lost: list) -> None:
        """No CLAIM came for r within claim_timeout_s of its CTX_FREE: it ends. Only a gen lost on the way leaves a
        claim missing (a request with nothing to claim ends at its CTX_FREE), so the tick logs it (``lost``)."""
        self.counters["claim_timeout"] += 1
        lost.append((r.ref, r.k, r.ctx.name if r.ctx else None, r.claim_deadline - self.claim_timeout_s))
        r.claim_deadline = None
        self._finish(r, now, out)

    def _claim_timeouts_logged(self, lost: list, now: float) -> None:
        """One CLAIM TIMEOUT line per tick: how many requests it ended, and the first CLAIM_TIMEOUT_NAMED of them."""
        named = "; ".join(f"{ref}: k {k}, ctx {ctx}, freed for a gen at {round(freed, 1)}, no claim in "
                          f"{round(now - freed)} s" for ref, k, ctx, freed in lost[:CLAIM_TIMEOUT_NAMED])
        more = len(lost) - CLAIM_TIMEOUT_NAMED
        print(f"[atrium-svc] CLAIM TIMEOUT {len(lost)} request(s) (service clock): {named}"
              + (f"; {more} more" if more > 0 else ""), flush=True)

    def _report_settings(self) -> None:
        """--profile: the ranks' settings that differ from the profile's, logged once the directory is built (every
        rank expected said hello), then a later rank's at its hello (ranksettings.py)."""
        if self.core is not None:
            for line in self._rank_settings.flush():
                print(f"[atrium-svc] {line}", flush=True)

    def _log_bad(self, r, name, i, now) -> None:
        """Checksum mismatch at a landing (position i of r's chain): where the directory has that block, and which
        request set its digest how and when."""
        try:
            key = r.keys[i]
            copies = self.core.block_copies(key, i)
            print(f"[atrium-svc] LANDING BAD {r.ref} on {name} at position {i}: copies {copies}, digest set by "
                  f"{self.digest_src.get(key)}, alternatives {len(self.digests_alt.get(key) or ())}, now "
                  f"{round(now, 1)}", flush=True)
        except Exception as exc:  # noqa: BLE001 - a diagnostic
            print(f"[atrium-svc] LANDING BAD {r.ref}: {exc!r}", flush=True)

    def _retry_parked(self, now, out) -> None:
        """Admits parked behind a gen main copy: asked again (after a request ended or a rank was lost, and every tick);
        one past its wait is answered with what is there."""
        if not self.parked:
            return
        parked, self.parked = self.parked, []
        for name, msg in parked:
            self._on_admit(name, msg, now, out)

    @property
    def ready(self) -> bool:
        return self.core is not None

    def _on_clock(self, name, msg, now, out):
        p = self.parts.get(name)
        if msg.get("keep") is not None and (p is None or p.lost):
            hungmoves.renew(self, name, msg["keep"], now)  # (a writer that holds its hello: CAP_MOVES_SURVIVE)
        if msg.get("joined") and (p is None or p.lost):
            # a rank that believes the directory knows it, which this one does not (it restarted, or declared the rank
            # lost): it learns so from its ping, not only from its next request
            self.counters["reset_sent"] += 1
            out.append((name, {"t": P.RESET}))
            return
        out.append((name, {"t": P.CLOCK, "c0": msg.get("c0"), "s": time.monotonic()}))

    # ------------------------------------------------------------------------------------------ slots helpers
    def _copy_slots(self, run, a, b, loc) -> Optional[np.ndarray]:
        """Slots of blocks [a, b) of `run` at location `loc` (main copy or not), from the copies there."""
        return self.core.copy_slots(run, a, b, loc)

    def _src_slots(self, mv) -> Optional[np.ndarray]:
        """Source slots of a move: the source copy's (FA) or the snapshot's; None when not all of them are known."""
        return self.core.move_src_slots(mv)

    def _path_segs(self, keys, n=None) -> list:
        """(run, lo, hi): the chain positions [lo, hi) each run of the trie covers on the path of keys[:n]."""
        return self.core.path_segments(keys, n)

    def _tracked(self, keys, k, loc, reported) -> np.ndarray:
        """Positions [0, k) whose directory copy at `loc` has exactly the reported page: the engine keeps those and
        lets the others go (they duplicate a copy the directory already has there, or were not recorded). Only a
        run's positions on this path count: past them an ancestor run holds a sibling branch's blocks at the same chain
        positions (with gen-pool main copies or secondary copies on one GPU a fork's pages were let go while the
        directory kept them)."""
        return self.core.tracked(keys, k, loc, reported)

    @staticmethod
    def _ranges(mask: np.ndarray) -> bytes:
        """[a0, b0, a1, b1, ...] of the True runs of a mask, packed."""
        m = np.concatenate(([False], mask, [False]))
        d = np.flatnonzero(np.diff(m.astype(np.int8)))
        return P.pack(d)

    # ------------------------------------------------------------------------------------------ stats
    def stats(self) -> dict:
        """The stats record now: ``stats_build(stats_snap())``."""
        return self.stats_build(self.stats_snap())

    def stats_snap(self, report: bool = True) -> dict:
        """The loop thread's part of a stats record: copies of the counters and the gauges of this moment
        (``stats_build`` makes the record of them, on any thread: main.py builds and writes it on the stats writer's).
        ``report``: --stats-detail's pool report too (``Detail.snap``)."""
        s = {"counters": dict(self.counters), "cpu": dict(self.cpu), "wall": dict(self.wall), "msgs": dict(self.nmsg),
             "reqs_open": len(self.reqs), "orphans": len(self.orphans), "moves_open": len(self.moves)}
        if self._epoch_labels:  # (the label table: one entry per distinct label, kept for the service's life)
            s["epoch_labels"] = len(self._epoch_labels)
        if s["counters"].get("claim_given_up"):  # (per gen, the given-up claims' pages it holds now)
            s["claim_given_up_pages_now"] = {p.name: p.given_up_pages for p in self.parts.values() if p.given_up_pages}
        if self.core is not None:
            # moves out older than move_stale_s, not reported yet (no longer counted as free at their sources)
            s["moves_stale"] = self.core.moves_stale()
        if self.frag:
            s["host_frag"] = {str(n): dict(c) for n, c in self.frag.items()}
        if self.core is not None:
            s["core"] = dict(self.core.counters)
            s["core_calls"] = dict(self.core.calls)
            s["unique"] = {loc.name: [hb, sb] for loc, (hb, sb) in self.core.unique_bytes().items()}
            s["host_free_slots"] = {a.idx: {lg: al.free for lg, al in a.alloc.items()} for a in self.arenas}
            # the directory's view of every location, per pool, in bytes: fill = used / cap
            s["pools"] = self.core.pool_gauges()
            if self.core.pc.host_pool:
                s["host_pool"] = self.core.host_pool_gauges()  # (per pool host and arena pool: empty, secondary bytes)
        if self.inst_ms:
            s["inst_ms"] = {k: (v.n, v.max, list(v.v)) for k, v in sorted(self.inst_ms.items())}
        if any(p.role == P.HOSTD for p in self.parts.values()):
            s["hostd"] = {p.name: {"node": p.node, "lost": p.lost, "empty": p.arena is None, **(p.health or {})}
                          for p in self.parts.values() if p.role == P.HOSTD}
        if self._detail is not None:
            s["detail"] = self._detail.snap(self, report)
        if self._rank_settings is not None:
            s["rank_settings"] = self._rank_settings.stats()
        return s

    def stats_build(self, snap: dict, win: Optional[dict] = None) -> dict:
        """The stats record of ``stats_snap``'s copies (``win``: --stats-detail's window, default its last one)."""
        cpu = snap["cpu"]
        s = {"counters": snap["counters"], "cpu_ms": {k: v * 1e3 for k, v in cpu.items()},
             "wall_ms": {k: v * 1e3 for k, v in snap["wall"].items()}, "msgs": snap["msgs"]}
        for k in ("reqs_open", "orphans", "moves_open", "epoch_labels", "claim_given_up_pages_now", "moves_stale",
                  "host_frag", "core", "core_calls", "unique", "host_free_slots", "pools", "host_pool", "hostd"):
            if k in snap:
                s[k] = snap[k]
        if "core" in snap:
            adm = max(1, snap["counters"].get("admits", 0))
            s["cpu_ms_per_admit"] = sum(cpu.values()) * 1e3 / adm
        if "inst_ms" in snap:
            s["inst_ms"] = {k: Hist.summarize(n, mx, np.array(v, float)) for k, (n, mx, v) in snap["inst_ms"].items()}
        if "detail" in snap:
            s.update(self._detail.build(snap["detail"], win))
        if "rank_settings" in snap:
            s["rank_settings"] = snap["rank_settings"]
        return s


class _Capped(dict):
    """A dict of at most ``cap`` keys: inserting a new key past it drops the oldest inserted one (FIFO by insertion)."""

    def __init__(self, cap: int):
        super().__init__()
        self.cap = max(1, int(cap))
        self.evicted = 0

    def __setitem__(self, key, value):
        if key not in self and len(self) >= self.cap:
            del self[next(iter(self))]
            self.evicted += 1
        super().__setitem__(key, value)

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]


#: the in-flight dedupe's workload priors (AtriumService keywords and flags; unset: from the workload's profile)
DEDUPE = ("dedupe_wait_s", "dedupe_min_tokens", "dedupe_max_per_rank")
#: PolicyConfig fields that restate an engine fact: the service sets them from the hellos, never by name
FACT_SETS = {"ctx_private_copies": "an engine fact, which the ctx ranks declare in their hello (capabilities "
                                   "private_copies); the service sets the core's switch from it"}
#: PolicyConfig fields a running service refuses in --set
SIM_ONLY_SETS = frozenset({"kind", "oracle_level", "ablate"})


if __name__ == "__main__":  # (run as a script)
    from atrium.service.main import main

    main()
