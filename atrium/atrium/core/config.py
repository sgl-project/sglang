"""Configuration: lifecycles, locations, policy constants. Nothing workload- or deployment-specific lives in code;
a model's values only fill these objects. A workload's priors (PRIORS) are unset here: a workload profile sets them,
and a feature that reads them refuses to run without them."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

GPU, HOST = "gpu", "host"
CTX, GEN, NONE = "ctx", "gen", "none"
SHARED = "*"  # capacity pool shared by all lifecycles
GiB = 2 ** 30
# old key names of PolicyConfig / PathConfig fields, still accepted by the service's --set
# (launch recipes written before the rename still pass them): handoff_home is the old name of handoff_main
KEY_ALIASES = {"handoff_home": "handoff_main"}
READVICE = "readvice"  # (the switch's name, for what names it: facts.ENGINE_NEEDS, tests)


@dataclass(frozen=True)
class LifeCycle:
    """One KV lifecycle (layer group). `page_bytes` = bytes of one block of `tokens_per_block` tokens.
    `window_tokens` None = full attention (kept for the whole prefix); else a sliding window."""
    name: str
    window_tokens: Optional[int]
    page_bytes: int


@dataclass
class Location:
    """A place that holds KV. `capacity`: bytes shared by all lifecycles, or {lifecycle name: bytes} (a lifecycle not
    named uses the SHARED entry); logical bytes (every head of every layer once), whatever the location's layout.
    A GPU location is one GPU, or one attention-TP instance (`device` None: its member GPUs hold head slices)."""
    kind: str  # GPU | HOST
    node: int
    device: Optional[int] = None
    role: str = NONE  # CTX | GEN | NONE
    capacity: object = 0
    id: int = -1  # set by the directory
    name: str = ""
    #: its copies are in a layout other locations cannot read or take as they are (an attention-TP instance and its
    #: host domain: head slices): units here move only to a location whose `exclusive` is this one, or are dropped
    sealed: bool = False
    #: the only location whose units this one takes (the host domain of an instance takes only the instance's own
    #: spills); None: any location's
    exclusive: object = None
    #: lookups may read its copies (False: an attention-TP instance's GPU pages that its readers cannot reach: its
    #: members' pools not registered with their NIC agents). A request that ends on an unreadable GEN location spills
    #: its prompt whatever ``gen_finish`` says: a main copy is never left at rest where nobody can read it
    readable: bool = True
    #: its copies are head slices of whole blocks (an attention-TP generation instance's GPU pages): a reader gathers
    #: them into whole pages, and its own processes write a unit out whole into host memory (each member its part of
    #: every buffer, at that part's place in the whole block). Its units therefore move only into host locations,
    #: never into another GPU, and a reader that cannot gather (a generation rank's prefix landing) never takes one
    sliced: bool = False
    #: no process of its own moves bytes into or out of it (a generation node's host memory that atrium.hostd only
    #: registers with the NICs): the process at the other end writes or reads it, so units never move between two
    #: passive locations
    passive: bool = False
    #: the NVLink fabric domain of its node: nodes of one domain reach each other's GPU and host memory over NVLink,
    #: nodes of two domains only over the NICs (paths.py). The service sets it from the hellos; one domain for all
    #: when they do not say (the default). A host location whose node's host memory other nodes cannot map (the
    #: hello's ``host_fabric`` False) has a domain of its own (service/domains.py)
    fabric: object = 0
    #: its FA copies do not count as used bytes (LocState.working holds them): the engine's own free report is the
    #: location's occupancy (a ctx GPU whose copies are working copies registered with a request's plan long before
    #: its engine holds the pages, as a queue of plans on an engine whose pool is its own). A move into it still
    #: reserves its room there, and what a move brought in or took away counts until the engine's next report, the
    #: first to hold the change (LocState.landed, .left)
    uncounted: bool = False
    #: a gen whose engine may free a running request's pages before a read of them ends and whose reads carry no
    #: validated export epoch (the service sets it: service/facts.py): a lease that reads a running request's copy here
    #: names those ranges (Lease.pins); the caller has the location's process keep them until it ends, or grants
    #: their read under a check its reader makes after it
    read_pins: bool = False
    #: such a gen whose process keeps no pinned pages (the service sets it: service/facts.py): a plan stops before a
    #: running request's copy here (Directory._excluded_cut, counter lookup_cut_gen_running)
    running_unread: bool = False
    #: a `read_pins` gen read under the post-read counter instead of a pin (the service sets it: service/epochs.py,
    #: "Counted reads"): a gen-landing grant leases a running request's copy here too, naming it (Lease.pins)
    read_counted: bool = False
    #: the physical machine it is on, where its node is not that (a service that makes a node of a process's arena:
    #: one host location per arena on one machine); None: its node. A GPU's "host_same_node" demotion targets are the
    #: host locations of its machine
    machine: object = None
    #: a passive host location whose every arena the GPU processes of its node may map (a host daemon's memfd, lent
    #: to them: protocol CAP_HOSTD_SHARED): a GPU location of its node that maps such arenas (``maps_shared``) reads it
    #: over C2C (paths.py); writes into it stay NIC writes
    shared: bool = False
    #: a GPU location whose process maps the lent arenas of its node's host daemons (protocol CAP_MAPS_HOSTD_SHARED)
    maps_shared: bool = False

    def __post_init__(self):
        if not self.name:
            self.name = f"{self.role if self.kind == GPU else 'host'}{self.node}" + (
                f".{self.device}" if self.device is not None else "")

    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return self is other

    def __repr__(self):
        return f"Loc({self.name})"


#: rules without a knob of their own that PolicyConfig.ablate can switch off: "superseded_first" (superseded window
#: snapshots go before everything else, reclaim_order d3 and LRU), "dead_after_h" (d3: units idle beyond H next),
#: "value_order" (lowest value per byte first; off: oldest first)
ABLATE = ("superseded_first", "dead_after_h", "value_order")

#: the switch of D's rest path (PolicyConfig.gen_rest_host): its name wherever a setting names it
GEN_REST_HOST = "gen_rest_host"
#: PolicyConfig.host_secondary_once's name wherever a setting names it (a host's secondary copies counted once)
HOST_SECONDARY_ONCE = "host_secondary_once"
#: PolicyConfig.engine_pages_once's name wherever a setting names it (a copy on pages its engine holds counted once)
ENGINE_PAGES_ONCE = "engine_pages_once"
#: PolicyConfig.gen_free_now's name wherever a setting names it (a gen GPU's low watermark reads its free bytes now)
GEN_FREE_NOW = "gen_free_now"
#: PolicyConfig.gen_flip_ready's name wherever a setting names it (a gen GPU's process drops its secondary copies)
GEN_FLIP_READY = "gen_flip_ready"
#: the switch by which a gen's landing grant reads past the trie into the P tier (PolicyConfig.gen_land_tier): its name
#: wherever a setting names it
GEN_LAND_TIER = "gen_land_tier"
#: the switch by which no write takes a landed entry's kept host copy a read holds (PolicyConfig.tier_kept_held): its
#: name wherever a setting names it
TIER_KEPT_HELD = "tier_kept_held"
#: the switch by which a lookup that reads a kept host copy makes it the last one a write takes
#: (PolicyConfig.tier_kept_lru): its name wherever a setting names it
TIER_KEPT_LRU = "tier_kept_lru"
#: the switch by which readvice keeps a tier ctx's queued ADVICE true, its own-tier hints too
#: (PolicyConfig.tier_readvice): its name wherever a setting names it
TIER_READVICE = "tier_readvice"


@dataclass
class PolicyConfig:
    kind: str = "value"  # "value" | "lru" | "oracle" (oracle: knows each unit's next use; an upper bound)
    # rules switched off, for the per-rule ablation tests and studies: any of ABLATE.
    # Rules with a knob of their own are switched off by it (ladder, hot_window_s, green, ctx_pool_reserve, ...).
    ablate: tuple = ()
    # oracle only (upper bounds that split the gap to a perfect cache): "full" = size- and cost-aware Belady; "time" =
    # the current value's cost per byte over the true seconds to the next use, dead units first; "alive" = a perfect
    # alive / dead classifier on top of the current value function and order
    oracle_level: str = "full"
    # recompute cost (ms) of n new tokens after p cached tokens: a*n/1e3 + b*n*(p + n/2)/1e9
    a_ms_per_ktok: float = 40.63
    b_ms_per_gpair: float = 313.4
    reuse_quantile: float = 0.99  # H = this quantile of observed reuse ages
    reuse_min_samples: int = 200  # below this many samples p_reuse = 1 (no information yet)
    age_bins: tuple = tuple([0.0] + [10 ** (k / 20) for k in range(-20, 101)])  # 0.1 s .. 1e5 s, log spaced
    floor: Optional[float] = None  # p_reuse of units older than H; None = 1 - reuse_quantile
    victim_scan: int = 32  # candidates examined (oldest first) per list per scan under the value policy
    victim_batch: int = 8  # victims taken from one scan before rescanning (the rest of a scan is stale)
    # also a random sample of this many runs and snapshots per scan (0: none): the oldest-first scans above never
    # see a young unit, so a value signal that marks young units cheap (cold one-shot chains) needs the sample
    victim_sample: int = 0
    # snapshot that has a newer snapshot further along its chain: weight on its reuse probability. None = learn it
    # online (share of snapshot hits that land on superseded snapshots).
    superseded_weight: Optional[float] = None
    # reuse probability model: "survival" = share of observed reuse ages beyond the unit's age (above, with the age
    # ladder rules on top when `ladder`).
    reuse_model: str = "survival"
    # reuse_model "predict" (policy.ReusePredictor): online logistic P(resumed through again within
    # predict_label_s) from engine-visible run features; observations: predict_census_k random runs every
    # predict_census_s; used once predict_min_resolved labels resolved. max_context_tokens: the model's context limit
    # (a chain near it must end or be truncated).
    # the prediction enters the value as survival-model p x P(used again)^predict_gamma (the survival model keeps the
    # timing: a unit used in 5 s outranks one used in 5 min).
    predict_gamma: float = 1.0
    predict_label_s: float = 900.0
    predict_census_s: float = 10.0
    predict_census_k: int = 64
    predict_min_resolved: int = 500
    predict_interactions: bool = False  # also idle x class / turns / length features
    max_context_tokens: int = 262144
    # a cold chain (a reuse-predictor feature): created by a request that resumed less than cold_frac of its prompt and
    # not resumed through since. (Value multipliers for cold chains and stale branches were tried and removed: no
    # effect, alone or together.)
    cold_frac: float = 0.1
    # watermarks: free fraction per role (low, high); below low the location demotes until it reaches high
    watermarks: dict = field(default_factory=lambda: {CTX: (0.10, 0.15), GEN: (0.06, 0.10), NONE: (0.02, 0.04)})
    # (low, high) of the gen GPUs, replacing watermarks[GEN] (a service command line cannot set a dict:
    # --set gen_watermarks=0.10,0.15); () = watermarks[GEN]
    gen_watermarks: tuple = ()
    # (low, high) of the ctx GPUs, replacing watermarks[CTX] (--set ctx_watermarks=0.05,0.10); () = watermarks[CTX]
    ctx_watermarks: tuple = ()
    # (low, high) of the hosts, replacing watermarks[NONE] (--set host_watermarks=0.04,0.06); () = watermarks[NONE]
    host_watermarks: tuple = ()
    # (HOST_SECONDARY_ONCE) a host's secondary copies count as used once (capacity.HeldSecondary): its engine reports
    # their slots in use (a unified arena's whole free chunks), so its external bytes leave them out (capacity - free -
    # used - secondary: the free slots of partly used chunks), and its free bytes (the watermarks, a target's room)
    # are its empty slots. Off: external held them as well, so over() counted them twice and reclaimed them once the
    # whole free chunks fell below their bytes, however far above the watermarks the host was
    host_secondary_once: bool = False
    # (ENGINE_PAGES_ONCE) a copy the directory makes on pages its engine holds already (a claim's main copy at the gen,
    # a published prefill or snapshot: LocState.add_fa's `engine`) moves its bytes from external to used in the same
    # call, so the free bytes stay the engine's last report until the next one. Off: external kept them until the next
    # report (about a second), the watermarks counted them twice and the gen demoted at rest units, a finished
    # request's among them, for bytes that were never in use twice
    engine_pages_once: bool = False
    # (GEN_FREE_NOW) a gen GPU's low watermark reads the free bytes its engine has now (its report, less a claim's
    # shortfall); the bytes of its moves out still in flight (outgoing) count only in how much room to make: below the
    # low watermark room is made for high - (free + outgoing), so no unit is ordered twice. Off: outgoing counted as
    # free in the check too, so a gen whose moves were in flight stayed below its low watermark with no order until
    # they ended
    gen_free_now: bool = False
    # (needs evict_global; hostpool.py) the hosts a location demotes to form one pool: units go to empty slots only,
    # and below the low watermark the pool drops to the high one in one order (host_pool_order). "strict": a slot held
    # for the P tier is no room while a target has some; "loose": it is, as for the directory
    host_pool: str = ""
    # the pool's drop order (poolorder.py): "flip_first" plain secondary copies, secondary snapshots, flip sources (host
    # copies of blocks whose main copy is in decode HBM), main units; "class" main units before flip sources; "lru"
    # the four classes' next units merged by last use; "flip_first_snap_lru" plain, flip sources, then secondary
    # snapshots and main units merged by last use; "value" (kind lru) flip_first's classes, all runs of the drop's hosts
    # in the directory's own order, exactly (poolvalue.py). "strict": a write drops the order's first-pass classes
    # (plain, and secondary snapshots or flip sources as the order puts them before main units) at its targets before
    # it takes a slot a P-tier victim not landed yet holds; with the P tier on and no pool a host drops its backups in
    # these classes too (tierevict.py), its first-pass ones before its victims not landed
    host_pool_order: str = "flip_first"
    # (host_pool) what the watermark counts as room: "empty" slots only, or "secondary" (also secondary copies, which
    # have their main copy elsewhere; not secondary snapshots, the only copy of their window state); placement takes
    # empty slots first either way
    host_pool_room: str = "empty"
    # a move target's room counted its own outgoing moves as free (bytes that have not left yet), so a host that was
    # moving units out kept taking new ones beyond its physical slots (seen on hardware: a host booked 823 GiB against
    # 677 GiB of slots; demotions waited for host slots and the gen could not free pages). strict_room 1: a
    # target never takes units beyond its capacity (its outgoing counts against the watermark margin only), and a
    # location whose demotions only lack room that a target's pending moves out will free waits for them (the
    # watermark retries) instead of dropping now.
    strict_room: bool = False
    # a location's planned moves out count as free room there (their bytes are about to leave). A move its mover never
    # reports (a stuck peer) counted for good, and the location never made room again however full it got (seen on
    # hardware: 5 GB of moves to a generation node's host arenas never ended and a ctx GPU's window pool stayed 98 %
    # full). A move older than this stops counting (counted: move_stale); it may still end. None: never.
    move_stale_s: Optional[float] = 120.0
    # `move_deadline_s` (0: off): a transfer in flight longer than this fails at its mover, and a move still open past
    # move_stale_s stops pinning its source. A mover whose reads hang (seen on hardware: one ctx node completed no
    # incoming transfer for half an hour) otherwise kept every unit it was moving pinned at its source: the gen host
    # those units were leaving could not make room, and a gen GPU waiting for that room ran out of pages. With it:
    # - the service sends it to every rank (READY); a rank whose move or landing is still in flight after it reports
    #   the move failed ("hung") or the landing not landed, and keeps the destination (host slots, lent pages, the
    #   receive cache) apart until the transfer ends ("ended": the service frees the host slots then);
    # - the directory gives up a move still open past move_stale_s (a mover that never reports): the source stays the
    #   main copy, can be dropped or moved again; a late DONE of it frees its destination only.
    move_deadline_s: float = 0.0
    # a gen's spill that a reader's lease put off, or whose move was given up, is planned again at the next tick
    # (Directory._respill). Past Directory.RESPILL_TRIES moves of it given up in a row the next plan waits
    # respill_base_s * 2^(given up - RESPILL_TRIES), at most respill_cap_s, as one that found no room does; a reader's
    # end there or room at a target brings it forward, never sooner than respill_base_s after the last plan
    respill_base_s: float = 1.0
    respill_cap_s: float = 30.0
    # where at-rest units of a role may be demoted to: "host", "host_same_node", "ctx", "gen" (and, for the gens'
    # gen_demote_targets, "host_nogpu", "host_ctx"); among them the cheapest by the PathConfig weights is tried first
    # (Directory.path_cost)
    demote_targets: dict = field(default_factory=lambda: {CTX: ("host",), GEN: ("host_same_node",),
                                                          NONE: ("host",)})
    # at decode end, the gen spills the request's at-rest FA to its own node's host ("spill") or keeps it ("stay")
    gen_finish: str = "spill"
    # D's rest path (GEN_REST_HOST): at a request's end on a gen, its at-rest FA and window snapshots there are spilled
    # whatever gen_finish says, each to the cheapest demotion target with room (the gen's own host over C2C, then
    # another host over the NIC straight from the gen's HBM); what finds no room stays for the watermarks
    gen_rest_host: bool = False
    lease_timeout_s: Optional[float] = None  # a lease older than this stops protecting (None: never)
    # prefix streaming (core/staging.py): how long a gen-landing grant holds a request's two copies of its prefix (the
    # staged copy in its generation node's host and the main copy) once it opens, at the context's early release or
    # at the generation server's admission. It ends earlier at the generation server's terminal report. The bound
    # covers the generation server's admission wait and its landing, both rungs of the ladder (the staged copy, then
    # the main copy); past it the copies go back to the policy, and a landing that has not ended takes the router's
    # retry through a ctx (k = 0). It is set below a stuck transfer's error time (NIC errors take tens of seconds) and
    # below the lease time-out, which would end the grant's lease first
    gen_land_deadline_s: float = 60.0
    # a ctx's release of a request's prefix (a gen's GEN_ADMIT released, or the ctx's own RELEASE, whichever comes
    # first) also takes the main copies at that ctx of what the request held there that nobody else holds (a P-tier
    # hit its engine adopted), before the gen's grant: each passes to a copy that survives, else the chain is cut
    # there; so that the grant reads no page that engine freed, nor stops at one its request still pins. Off: they
    # stay main at the ctx
    release_by_gen_mains: bool = False
    # (GEN_LAND_TIER; needs ctx_tier_evict, and the service's ctx_tier_peers) a gen's landing grant reads on past the
    # trie through the P tier: a landed entry's held host copy, else its main copy in P HBM (named, not held: the gen
    # reads it from each P member and checks the members' words after the read), and a victim's held host copy, queued
    # or in flight. A held host copy it reads is lent to the grant: no write takes its slots until the grant settles.
    # Off: the grant stops at the first block the trie does not hold, and the landing fails (rung 4)
    gen_land_tier: bool = False
    # (TIER_KEPT_HELD; needs ctx_tier_evict) a lease that reads a landed entry's kept host copy borrows its run until it
    # is released (core/tierlent.py): a write takes the next copy (tier_evict_skipped_held). Off: held or not
    tier_kept_held: bool = False
    # (TIER_KEPT_LRU; needs ctx_tier_evict) an observed lookup that reads a landed entry's kept host copy makes it the
    # newest kept copy at its host (O(1)), so the writes take the kept copies in the tier-off LRU order. Off: by the
    # order they landed in, a read or not
    tier_kept_lru: bool = False
    # (needs ctx_tier_evict) a tier entry whose blocks got a main copy outside the tier (a request read them and
    # published them) is a second copy: its P pages rank below every first copy. Off: it ranks as just used
    tier_second_first: bool = False
    # (needs ctx_tier_evict; with read_at_pick and tier_readvice) an ADVICE or READVICE that names a peer's P-tier rows
    # makes their entry used now and sends its rank to its P in that call (core tierchain.tier_touch, the service's
    # readvice _touch), as an observed lookup's hit does at the next tick, so that P's prefill takes its lower pages
    # first while the request waits. Off: a READVICE's lookup touches nothing, and an ADVICE's rank waits for the tick
    tier_advice_touch: bool = False
    # (the service's; the SGLang hit prefix) a ctx that declares prefix_release reports its prefill with the blocks
    # [0, n) its engine freed after its forward ("released"): the directory records nothing of the request at the ctx
    # (no copy of the freed blocks, none of the tail its engine hands to the gen, no pin), so its sources at rest stay
    # the policy's while it waits for its gen; the gen's grant, from its GEN_ADMIT to its LANDED, is the only hold, and
    # its claim registers the chain at the gen. Off: the report registers the request at the ctx until the hand-off
    release_at_prefill: bool = False
    # FA main copy after hand-off: "gen" = the receiving gen for the whole prefix (spec); "ctx" (an untested option of
    # attention-TP instances) = no block moves: the main copy stays on the ctx side (where the next turn reads it cheapest) and the gen holds a
    # working copy that becomes a secondary copy at rest (with `copies`): a capacity tier, flipped to (flip_targets)
    # when the ctx side has no room, dropped first under the gen's pressure (the instance's HBM as a capacity tier)
    handoff_main: str = "gen"
    # a gen's claim of a request whose ctx has not reported its prefill yet registers at once: the gen's pages are
    # the main copy from the moment they landed, its GEN_DONE ends the request then, and the late prefill report is
    # only checked against the claim (its digests, its k: the smaller one) and its window snapshots published.
    # Off: the claim, and a GEN_DONE after it, wait for that report
    claim_at_landing: bool = False
    # roles whose GPU locations are demotion targets for flips only (a main copy onto a secondary copy there, no
    # bytes), when no demotion target has room: an attention-TP instance takes no bytes from another location (its
    # copies are head slices), and a main copy there is read back as a gather over the NICs
    flip_targets: tuple = ()
    max_moves_per_call: int = 256
    # evict_global: drops and moves that make room, at most this many between two ticks (all calls together); past
    # it a unit waits for the next tick (Directory._room_budget)
    room_ops_per_tick: int = 1024

    # ---------------------------------------------------------------- policy switches (defaults = the base policy)
    # ctx VRAM as a pool tier: ctx GPUs accept at-rest FA main copies demoted from hosts (C2C / fabric / NIC) and,
    # with paths.gen_read_via_nic only, from gens (never over the gen's NVLink); a ctx demotes to hosts as before.
    # `ctx_pool_reserve`: free fraction (above the high watermark / green line) a ctx keeps when the unit comes from
    # another tier, so host <-> ctx do not trade units back and forth.
    ctx_pool: bool = False
    ctx_pool_reserve: float = 0.05
    # `ctx_pool_cap` (bytes, 0: off): what a ctx GPU holds for the pool alone (at-rest FA main copies no request pins +
    # secondary copies) stays at most this: no unit from another tier goes there beyond it, and above it the GPU makes
    # room (a residency cap; e.g. a calibration that mirrors a deployment whose ctx GPUs hold only a few GiB at rest)
    ctx_pool_cap: float = 0.0
    # `ctx_pool_room` (with ctx_pool): ctx HBM takes host overflow only, its room checked where the bytes go. A ctx
    # GPU's KV pool is split (FA pages / window pages); without this a unit from a host is checked in its tightest pool,
    # on hardware its window pool, while its FA pool kept ~40 % free (DWDP16: 300-460 GiB above the accept line). With
    # it, a host's unit is checked in the pools its bytes go to (FA units: the FA pool; snapshots: the window pool),
    # each against its high watermark + ctx_pool_reserve, and a gen GPU gets no ctx target (with gen_read_via_nic it has
    # one): gen units moved into ctx HBM bypass their hosts and are dropped there on the engine's demand, so the
    # per-pool check comes only with the gen exclusion. Only on a ctx GPU whose rank gives pages back ahead of a
    # prefill (HELLO reclaim: Directory.ctx_reclaims)
    ctx_pool_room: bool = False
    # `ctx_victim_tier` (with ctx_pool, for ranks declaring ctx_tier): only the exact host main ranges of an ordinary
    # permanent capacity drop may enter the tier, using landing credit available now. The host drops normally;
    # source reuse voids the rescue before the writer receives its slots. Tier entries have a separate index.
    # `ctx_tier_inflight`: admission cap in bytes (one oversized unit may start when none is in flight).
    # `ctx_tier_drain`: accepted for compatibility, inert; no tick or landing grant selects host victims.
    ctx_victim_tier: bool = False
    # The chain tier: a victim's copy lands in its P's free pages, then its lowest pages ranked at or below it, picked
    # when the pull starts; completed P pages share one value order. Needs ctx_tier_evict.
    ctx_tier_chain: bool = False
    # (needs ctx_tier_chain; tierchain.TierSpread) a victim's place in all P HBM: every P's free pages before any
    # landed page (the source's node's P when its free pages take the whole victim, else the P with the most), and
    # once no P has one, the lowest-ranked landed pages of all P instances. Off: its first P's free and own pages
    ctx_tier_spread: bool = False
    # (needs ctx_pool, ctx_victim_tier and ctx_tier_chain) chain eviction: a host's ordinary capacity drop keeps its
    # victim's slots while the victim is copied into the lowest-value place in all P HBM; a write into the host takes
    # those slots back at once (landed copies first, then queued, then in flight), so no write waits.
    ctx_tier_evict: bool = False
    # (needs ctx_tier_evict) a chain pull its P refused for value (its DONE "refused") keeps its victim's host copy: the
    # victim goes back to the head of its host's queue and is planned again at the next P FREE, not at that P
    # (tier_pull_refused_requeued). Off: the refusal drops the host copy at once (tier_evict_failed_abort)
    ctx_tier_requeue_refused: bool = False
    ctx_tier_inflight: float = 16.0 * 2 ** 30
    ctx_tier_drain: Tuple[float, ...] = ()
    # Peers permit another eligible tier destination; home is the last reader's location. Every choice needs credit.
    ctx_tier_peers: bool = False
    ctx_tier_home: bool = True
    # Idle permits one pull at a time and marks it at_once (slices back to back). Pace is bytes per second into one
    # location, every layer once; zero disables pacing. A victim that cannot start now is dropped, never held.
    # Neither applies to the chain tier (nor does ctx_tier_inflight).
    ctx_tier_idle: bool = False
    ctx_tier_pace: float = 0.0
    # Grant negotiates fenced landing permission. GRANT adds credit only; an exact permanent drop consumes it.
    # Ahead is the target empty landing inventory in bytes, every layer once; zero uses the largest requested unit.
    # The chain tier reads neither: its copies need no credit.
    ctx_tier_grant: bool = False
    ctx_tier_ahead: float = 0.0
    # Retained for compatibility: tier rescues always release host slots at the ordinary drop and never create waits.
    ctx_tier_no_wait: bool = False
    # `planned_apart`: the working copies a plan's loads make at a location (Directory.acquire) count in a part of used
    # of their own, planned, until the lease's release (the landing reported, or given up) or the request's end. Room
    # decisions there (tight, pool_free, over, the watermarks) count them only as far as the location's last reported
    # demand reaches (report_free's shortfall: what its engine allocates within its claim horizon, the landings about
    # to start among it), and the engine's other holdings are derived without them (its free bytes include them). With
    # a landing queue held back, planned landings counted whole made the FA pool the tightest beyond its capacity and
    # every report demoted units for pages nobody was about to allocate
    planned_apart: bool = False
    # secondary copies: after a move / hand-off the source keeps a *secondary* copy that lives only in free space
    # (never counted as capacity, dropped the moment an allocation needs the bytes). Loads read the nearest valid copy;
    # demotions and decode-end spills flip the main copy onto a secondary copy at a target with room instead of moving
    # bytes.
    copies: bool = False
    # where secondary copies may live ("ctx", "gen", "host"): an engine whose ctx scheduler cannot count secondary pages
    # as free (TensorRT-LLM's first-chunk page budget) keeps them on gens and hosts only
    copies_at: tuple = ("ctx", "gen", "host")
    # (with copies) a gen GPU keeps the copy a hand-off, a move's end or a flip leaves there as a secondary copy (copies_at
    # or not) unless it is below its low watermark, and its watermarks count secondary copies as held (its keeper
    # returns their pages only once the directory drops them): below the low one it drops them first, least recently
    # used first (a touch, a probe's credit or a READVICE's, moves a run's to the end), then makes room as before. A
    # pool host's order already drops them first (host_pool_order) and counts them as held (host_pool_room "empty")
    secondary_held: bool = False
    # (with copies) a flip may also go onto a host's copy that readers lease (a plan waiting on the same prefix): leased,
    # it is no secondary copy meanwhile, and off, the prefix is copied to a host again at its request's end
    flip_leased: bool = True
    # green line: "watermark", the only one: fixed free fractions (the watermarks above). The forecast green line was
    # removed
    green: str = "watermark"
    # reclaim order: "value" = lowest value per byte; "d3" = superseded snapshots, then units idle beyond H, then
    # lowest value per byte
    reclaim_order: str = "value"
    # age ladder. hot_window_s: at-rest units younger than this are not demoted out of a GPU while older ones can
    # go; beyond max_idle_s + idle_margin_s a unit is "probably dead" (p_reuse x dead_factor); a chain whose session
    # showed capped idle gaps (a lookup idle >= cap_seen_frac x max_idle_s) is held at cap_return_p while its age
    # approaches the cap within cap_lead_s. Every one is a workload prior (the client's idle cap, the share of chains
    # that come back near it): unset here, set by the workload's profile (AgentX: 10, 300, 30, 60, 0.38, 0.1, 0.9).
    ladder: bool = False
    hot_window_s: Optional[float] = None
    max_idle_s: Optional[float] = None
    idle_margin_s: Optional[float] = None
    cap_lead_s: Optional[float] = None
    cap_return_p: Optional[float] = None
    dead_factor: Optional[float] = None
    cap_seen_frac: Optional[float] = None
    # fork-point snapshots: a request whose match runs past its resume point snapshots the window at the match end (the
    # fork point) during its own prefill; fork snapshots are valued by the learned hazard P(next use | k uses, idle t).
    # fork_min_blocks: smallest recompute a fork snapshot must save
    fork_snapshots: bool = False
    fork_min_blocks: int = 8
    # The hazard's priors are the workload's (unset here; AgentX: 0.25 / 0.58 / 0.63 / 0.69, weight 20, 10 s, 335 s):
    # fork_prior: P(next use | k = 1, 2, 3, >= 4 uses), as pseudo-counts of weight fork_prior_weight; the inter-use
    # gap's median and p90, the prior of its survival.
    fork_prior: Tuple[float, ...] = ()
    fork_prior_weight: Optional[float] = None
    fork_gap_median_s: Optional[float] = None
    fork_gap_p90_s: Optional[float] = None
    # in-flight dedupe: lookup reports (Plan.pending_ref / pending_blocks) a registered request that is computing the
    # chain's next blocks right now (parallel sub-agents forked from one parent arrive ~1 s apart); the caller may
    # wait for its prefill end and look up again instead of computing the same blocks twice
    dedupe: bool = False
    # local reclaim on generation GPUs: the engine never waits for the pool. gen_rest_reserve (bytes): what a gen GPU
    # holds for the pool alone (main copies no request pins + secondary copies) is kept below (1 - its low watermark) x
    # FA capacity - gen_rest_reserve, so the engine always has room for its attention-DP pad reserve and one worst-case
    # generation-init (0: off). gen_offer (bytes): what a gen GPU offers its process to drop on its own the moment the
    # engine lacks pages (Directory.offer): every secondary copy, and at-rest main copies (tails: idle beyond H first,
    # then lowest value) up to this many bytes (0: gen_rest_reserve); a read of an offered main copy waits until its
    # process confirmed it
    gen_rest_reserve: float = 0.0
    gen_offer: float = 0.0
    # (GEN_FLIP_READY) a gen GPU's process may drop its secondary copies on its own, the moment its engine lacks pages,
    # without asking (ORDERS "offer" lists them and no main copy; it reports them lost): each has its main copy
    # elsewhere, so no hit is lost. With copies and "gen" in copies_at a demotion leaves the gen's copy as a secondary
    # one, so below its low watermark the gen's next victims are copied ahead and a claim takes their pages in the same
    # step. Off: a claim short of pages waits for the directory's drop orders
    gen_flip_ready: bool = False
    # ctx_hold (with ctx_pool, for a ctx rank whose engine asks for pages before it lacks them: HELLO "reclaim"): its
    # GPU keeps the pool's units until its engine needs their pages
    # instead of handing them back to the (full) hosts on every claim. Every at-rest tail there that is worth less than
    # what its cheapest demotion target would drop to take it is offered to its process; the demand its FREE
    # reports carry counts net of the bytes offered (its pool thread drops offered units when its free pages fall below
    # that demand, its executor on a deficit). And make_room, its targets full, drops a unit held here alone when it is
    # worth less than what a target would lose to take one (Directory._cheaper_here). Off: nothing is offered to a ctx
    # rank (its pool's units leave by the directory's demotions)
    ctx_hold: bool = False
    # what a wait can gain: "own" = only what the computing request's own snapshots will let the waiting one resume
    # from (its end snapshot with its rewind tail, its fork points: what TensorRT-LLM supports); "snap" = the computing
    # request also snapshots where the waiting one's chain leaves it (a bound: the
    # engine would need a mid-prefill snapshot request for it). A lookup reports a computing request only for the
    # blocks a wait can gain.
    dedupe_reach: str = "own"

    # ---------------------------------------------------------------- switches for another engine (ENGINE_SWITCHES)
    # a load whose source is a gen GPU copy with a move out in flight reads that copy at once (its lease keeps the
    # copy until the read ends, the move completes under it) instead of the move's destination once it lands: a gen
    # whose HBM other ranks read over the NICs (gen_read_via_nic), for a reader that will not wait for the move
    load_moving_source: bool = False
    # a gen GPU short of pages whose at-rest copies are all leased (a wave of plans names them and waits in their ctx
    # ranks' queues) demotes leased main copies too, under their readers: once the move lands, the caller points each
    # reader that has not started at the new copy (readers_of, lease_add) and ends its lease on the old one
    # (lease_remove), so the gen's pages go when the move lands, not when the last reader has read them
    move_leased: bool = False
    # seconds (0: off) a gen GPU may stay short of pages, with no move out of it in flight, before the service voids
    # queued plans whose leases hold its pages or the pages of its demotion targets (newest plan first, until their
    # bytes cover the shortfall): PLAN void with "n" to a ctx that answers it (CAP_PLAN_VOID_ACK); an ok answer ends
    # the plan's lease (its request computes), any other answer or none leaves the lease as it was
    void_pinned_s: float = 0.0
    # a ctx engine admits a queued request only shortly before its read (READY tells it, CAP_ADMIT_AT_READ): the
    # requests further back hold no lease while they wait, and the lookup at the late admit leases only what is still
    # there (the service counts it against the ADMIT "probe" sent at the arrival)
    lease_at_read: bool = False
    # a ctx engine admits a request only when its scheduler picked it into a batch (READY tells it, CAP_ADMIT_AT_PICK):
    # a queued request holds nothing, its ADMIT "probe" at the arrival is answered ADVICE (what a plan would resume at),
    # and the lease of the lookup at the pick lasts from the read to its LANDED. Supersedes lease_at_read for such a ctx
    lease_at_pick: bool = False
    # with lease_at_pick: a queued request's ADVICE is kept true while it waits. A drop of a unit it reads, or a change
    # that may lengthen it, looks it up again, and a new resume point is sent as READVICE (still a hint: nothing is
    # held, the lookup at the pick grants); its engine sizes the request at its pick by the last one
    # (service/readvice.py, installed at the build only when on)
    readvice: bool = False
    # (TIER_READVICE; with readvice, lease_at_pick and the service's ctx_tier_chain, else the service idles it) readvice
    # for a ctx that reads its P tier at its pick: the tier's probes and messages are looked at too, a READVICE also
    # replaces the ADVICE's own-tier hints ("own_tier", from the new plan: what landed in the ctx's own tier since is
    # adopted at its pick, not cut there), a victim that lands in the tier names the queued plans whose next block it
    # holds, and a request retried without the tier is not advised again. Off: readvice looks at no tier ctx's ADVICE
    tier_readvice: bool = False
    # with lease_at_pick: a ctx reads a picked request's blocks without waiting for the service, under post-read
    # counters alone (no lease): every host slot has a generation that each write into it moves before its data, and a
    # reader checks after its data (atrium/mover/slotgens.py; the service's slotgens.py)
    read_at_pick: bool = False
    # (with read_at_pick) what a picked request's engine reads at its pick is held while it is read: one lease more on
    # each source, from the pick's ADMIT to the last reading stage's report of its read's end (or the first failed
    # one) or the request's end, so no drop, move or release takes it meanwhile; a hold is never broken: a room path
    # skips held ranges as any busy unit (core/transferholds.py)
    transfer_holds: bool = False
    # (with transfer_holds) the pick's ADMIT that takes a hold and names the tier rows its stage 0 took as the
    # request's pages ("lead") drops those rows and tells the later stages of its ctx (LEAD_PICK) to read that plan
    # into their pages of them now, instead of at their own picks k iterations later: the hold then ends at the last
    # stage's last byte (adapters/sglang/leadclaim.py)
    lead_pick_reads: bool = False
    # (with transfer_holds and readvice) each ADVICE and READVICE of a queued request carries its sequence number "v",
    # and the plan it names is kept under it while the request waits; its pick's ADMIT echoes the v its engine bound,
    # and the hold takes that plan, so what is held is what is read (a READVICE that crossed the pick no longer moves
    # the hold onto sources nobody reads). A part of that plan gone by then: nothing is held and that read fails, as
    # before (transfer_hold_part_gone). Off: the hold takes the last plan sent (service/readvice.py read_plan)
    hold_read_plan: bool = False
    # (read_at_pick) a peer tier page is read under its SID word: every chain-tier owner that exports page words (its
    # read_epoch "page_address"; ATRIUM_SGL_P_TIER_SID_WORDS) keeps each parked page's word at its SID + 1 and stores
    # 0 at any take, and READY "tier_sid_words" tells it and every reader that declares page_tokens. A grant of its
    # pages then carries no hold, a reader checks each page it read against its plan's SIDs, and no take moves a hold
    # slot or relabels the pages that stay (no TIER_LABELS). An owner without page words, or a reader without
    # page_tokens or not reading at its pick: no grant (tier_peer_refused_sid_words). Off: hold slots as before
    tier_sid_words: bool = False
    # LRU's eviction in two classes, (X, start) in seconds (kind "lru" and the workload's idle cap: PRIORS): a chain
    # only its creator used goes first once that request ended X s ago, as does anything idle beyond max_idle_s +
    # idle_margin_s; a chain with a capped gap (a lookup idle >= cap_seen_frac x max_idle_s) goes last while idle in
    # [start, max_idle_s + idle_margin_s); the rest by last use. () = plain LRU (core/evicthint.py)
    evict_hint: Tuple[float, ...] = ()
    # (with evict_hint; idle without it) its ordinary class by the return density measured for the chain's length band
    # at its idle age, lowest first, then by last use; no workload prior (core/evictvalue.py)
    evict_value: bool = False
    # (kind "lru"; evict_hint, evict_value unread) the order by session, no workload prior (core/evictsession.py)
    evict_session: bool = False
    evict_session_cost: bool = False  # its density times the prompt's recompute cost (a_ms_per_ktok, b_ms_per_gpair)
    # a location with several demotion targets, none with room: drop the least valuable units among the location and
    # all its targets until one takes the unit (with more than two, the victim scan also takes each one's oldest
    # units), when none of the targets demotes on (the last tier); a target that does (a host or ctx GPU of the ctx
    # pool) makes room by its own demotions. Default: room is made at the cheapest target only, which turns over alone
    evict_global: bool = False
    # (needs host_pool and kind lru; core/onepool.py) all host memory is one pool: a gen GPU reaches every host, its own
    # first by path cost, so the host pool has one reach set for every gen; a gen's own scans read its runs by last use,
    # a busy run parked out of them (and out of the pool's heaps) until it changes, with no skip limit
    one_pool: bool = False
    # (needs one_pool) one least-recently-used order over a gen's units at rest and the pool: a write that makes the
    # pool drop goes only while the pool's next unit is a backup or a unique unit no older than the gen's first; else
    # that first unit goes, at the gen (with ctx_tier_evict, into the P tier from there)
    one_pool_lru: bool = False
    # (with gen_finish "stay" and secondary copies) at a request's end the blocks of its prefix that still have a
    # secondary copy at a demotion target of its gen go back onto that copy (no bytes move, the gen keeps a secondary
    # copy); the rest stays on the gen
    flip_at_finish: bool = False
    # a flip may also go onto a secondary copy at any host, not only at a demotion target of the location (no bytes
    # move, so who may write where does not matter): a conversation's next turn may run on a gen whose own host does
    # not hold its prefix
    flip_anywhere: bool = False
    # demotion targets of the gen GPUs, replacing demote_targets[GEN] (a service command line cannot set a dict:
    # --set gen_demote_targets=host_same_node,host_nogpu); () = demote_targets[GEN]. "host_nogpu": the host memory of
    # each node without GPUs (no GPU location here and no role declared for it); "host_ctx": the host memory of each
    # node whose GPU locations are all ctx GPUs (without any, whose role is declared ctx)
    gen_demote_targets: Tuple[str, ...] = ()
    # a lost main copy (drop_location: a process died, or lost part of its arena) first passes to a readable copy of
    # its blocks that survives elsewhere, is not offered and holds its bytes, on a host or a GPU (one at rest first,
    # then a request's working copy whose pages its engine reported, a ctx GPU's last); only blocks with none cut their
    # chain. With handoff_main "gen" a decoding request's copy is the main copy of its whole prefix, shared
    # blocks included (on an unreadable gen without copies: of the blocks that had none at rest elsewhere): losing
    # that request otherwise drops them and every chain below them
    lost_main_handover: bool = False
    # a ctx GPU's cache is its engine's own (a request on it uses what that cache still holds; nothing else reads
    # it): the directory does not reclaim the secondary snapshots there for room, nor check them against the
    # location's capacity (its engine's report is its occupancy). Needs "ctx" out of copies_at
    ctx_private_copies: bool = False


#: switches made for an engine, or a layout, that none of the capability classes the adapters declare has (their
#: caps.py CLASSES), and what each needs. Each is off by default and in every one of those classes.
#: An adapter whose class needs one declares it in its own caps.SWITCHES and turns it on through its profile.
#: The service checks
#: what each needs when it builds the directory (service/facts.py ENGINE_NEEDS: idle where it does not hold), and the
#: engine dimension owns it in profiles (atrium/profiles/names.py OWNERS)
ENGINE_SWITCHES = {
    "load_moving_source": "gen HBM that other ranks read over the NICs (PathConfig.gen_read_via_nic) and a reader "
                          "that does not wait for a move to land",
    "move_leased": "readers that can be pointed at a moved copy before they start reading (the service tells them; "
                   "Directory.readers_of, lease_add, lease_remove)",
    "void_pinned_s": "readers that answer whether they let go of a plan they had not started (the service asks them, "
                     "PLAN void with n; REPLANNED)",
    "lease_at_read": "a ctx engine that admits a queued request only shortly before it reads it (the service tells it "
                     "in READY; ADMIT probe at the arrival)",
    "lease_at_pick": "a ctx engine that admits a request only when its scheduler picks it into a batch (the service "
                     "tells it in READY; ADMIT probe at the arrival, answered ADVICE)",
    "readvice": "a ctx engine that admits at its pick (lease_at_pick) and replaces a queued request's ADVICE by a "
                "later one (READVICE)",
    "read_at_pick": "a ctx engine that admits at its pick (lease_at_pick), and processes that each keep host-slot "
                    "generations (they write them before a slot's data, and check them after reading it)",
    "transfer_holds": "reads at the pick (read_at_pick)",
    "lead_pick_reads": "transfer holds (transfer_holds), and ctx stages that read their part of a held pick before "
                       "their own pick, into their pages of the tier rows stage 0 took for it (READY lead_pick)",
    "hold_read_plan": "holds of what a pick reads (transfer_holds) with readvice, and a ctx engine whose pick's ADMIT "
                      "echoes the v of the ADVICE or READVICE it bound",
    "tier_sid_words": "reads at the pick (read_at_pick), and chain-tier ctx engines whose tier pages carry SID words",
    "secondary_held": "secondary copies (copies)",
    "evict_hint": "LRU (kind lru) and the workload's idle cap (max_idle_s, idle_margin_s, cap_seen_frac)",
    "evict_value": "evict_hint (idle without it)", "evict_session": "LRU (kind lru), host_pool_order value",
    "evict_global": "a location with several demotion targets (a decode rank that writes to several host arenas)",
    "one_pool": "the host pool (host_pool, evict_global, kind lru), and decode ranks that write any host arena of the "
                "pool (their own over C2C, the others over the NIC: READY writes_peers)",
    "one_pool_lru": "one_pool (idle without it)", "evict_session_cost": "evict_session (idle without it)",
    "flip_at_finish": "secondary copies (copies) and gen_finish stay",
    "flip_anywhere": "secondary copies (copies) on hosts that are not the gen's demotion targets",
    "gen_demote_targets": "the demotion targets of a layout other than the default's (host arenas on nodes without "
                          "GPUs: host_nogpu; on ctx nodes: host_ctx)",
    "lost_main_handover": "an engine that loses a running request's pages on its own (it retracts the request) while "
                          "they are the main copy of a shared prefix (handoff_main gen on a readable gen, or with copies)",
    "ctx_private_copies": "a ctx engine whose cache is its own (its service sets it from the ctx ranks' "
                          "declaration, never by name)",
}

#: the workload priors each feature reads: values fitted on a workload's trace (or chosen with it), unset (None, ())
#: in code so that no workload inherits another's. A workload profile sets them by name, as any PolicyConfig field;
#: a feature on with one of them unset raises (require_priors)
PRIORS = {
    "ladder": ("hot_window_s", "max_idle_s", "idle_margin_s", "cap_lead_s", "cap_return_p", "dead_factor",
               "cap_seen_frac"),
    "fork_snapshots": ("fork_prior", "fork_prior_weight", "fork_gap_median_s", "fork_gap_p90_s"),
    "evict_hint": ("max_idle_s", "idle_margin_s", "cap_seen_frac"),
}


def unset_priors(pc: "PolicyConfig") -> dict:
    """{feature: [its priors that are unset]} for every feature of PRIORS that ``pc`` turns on and lacks one for."""
    out = {f: [n for n in names if getattr(pc, n) in (None, ())] for f, names in PRIORS.items() if getattr(pc, f)}
    return {f: names for f, names in out.items() if names}


def priors_error(missing: dict) -> str:
    """The refusal for features on with priors unset ({feature: [names]}): what is missing and where it comes from."""
    what = "; ".join(f"{f} is on, but {', '.join(names)} {'is' if len(names) == 1 else 'are'} unset"
                     for f, names in missing.items())
    return (f"{what}: workload priors, which the code leaves unset. They come from the workload's profile "
            f"(facets/workload/<name>.toml in the folder ATRIUM_DEPLOYMENTS names: the service's --profile "
            f"workload=NAME or a key), or by name (--set, a key)")


def require_priors(pc: "PolicyConfig") -> "PolicyConfig":
    """``pc``, or ValueError naming each feature it turns on whose workload priors are unset."""
    missing = unset_priors(pc)
    if missing:
        raise ValueError(priors_error(missing))
    return pc


@dataclass
class PathConfig:
    """Per-direction link bandwidths (bytes/s) and the cost weight of each byte for the busy GPU it crosses.
    Used by the policy to rank demotion targets."""
    c2c_out: float = 194e9  # GPU -> own host
    c2c_in: float = 212e9  # own host -> GPU
    nvl_read: float = 815e9  # a GPU reads another GPU (bytes leave the source's NVLink)
    nvl_write: float = 770e9
    fabric_host_read: float = 211e9  # per remote Grace, over NVLink (EGM)
    fabric_host_write: float = 193e9
    graces_per_node: int = 2
    nic: float = 55e9  # per NIC, RDMA
    nics_per_node: int = 4
    gen_nvl_read_cap: float = 10e9  # rate limit for reading a gen GPU over NVLink
    # NIC reads of gen HBM: a gen GPU's HBM is read (and written) by other nodes over the gen node's NICs (GPUDirect
    # RDMA): no NVLink egress on the gen, only its HBM traffic. Off: gen HBM is read over the rate-capped NVLink path.
    gen_read_via_nic: bool = False
    nic_gpu_read: float = 43e9  # GPUDirect RDMA get, per NIC (measured on GB300: 42.9 GB/s; put 55.5)
    # cost weights per byte (relative): bytes leaving a busy NVLink-bound GPU are expensive (they slow its decode steps)
    w_gen_nvl_out: float = 12.0
    w_gen_c2c: float = 0.1
    w_ctx_nvl_out: float = 0.5
    w_ctx_c2c: float = 0.05
    w_nic: float = 1.0
    w_fabric_host: float = 1.0
    w_gen_hbm: float = 0.1  # a gen GPU's HBM read by its NIC (no NVLink): small HBM tax only
    # host memory of a node whose GPUs are of this role is read over the NICs (not the fabric through GPU0/2)
    host_read_via_nic: tuple = (GEN,)
    # ... and written over the NICs by GPUs of other nodes (a ctx rank demoting into a generation node's host;
    # empty: over the fabric)
    host_write_via_nic: tuple = ()


@dataclass
class CoreConfig:
    tokens_per_block: int
    lifecycles: tuple
    rewind_tokens: int = 1024
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    paths: PathConfig = field(default_factory=PathConfig)

    def __post_init__(self):
        tpb = self.tokens_per_block
        self.fa = tuple(l for l in self.lifecycles if l.window_tokens is None)
        self.win = tuple(l for l in self.lifecycles if l.window_tokens is not None)
        self.rewind_blocks = self.rewind_tokens // tpb
        # blocks covered by a snapshot, per windowed lifecycle
        self.win_blocks = tuple(math.ceil((l.window_tokens + self.rewind_tokens) / tpb) for l in self.win)
        self.fa_block_bytes = sum(l.page_bytes for l in self.fa)

    def snapshot_bytes(self, q, rb=None):
        """{lifecycle name: bytes} of a window snapshot at resume position q (blocks) with a rewind tail of rb blocks
        (None: the configured rewind)."""
        if rb is None or rb == self.rewind_blocks:
            return {l.name: min(q, nb) * l.page_bytes for l, nb in zip(self.win, self.win_blocks)}
        tpb = self.tokens_per_block
        return {l.name: min(q, math.ceil((l.window_tokens + rb * tpb) / tpb)) * l.page_bytes for l in self.win}

    def cost_ms(self, p_blocks, n_blocks):
        """Recompute cost of n blocks after p cached blocks."""
        tpb = self.tokens_per_block
        n, p = n_blocks * tpb, p_blocks * tpb
        return self.policy.a_ms_per_ktok * n / 1e3 + self.policy.b_ms_per_gpair * n * (p + n / 2) / 1e9


def tuple_value(default: tuple, value, kind=None) -> tuple:
    """A tuple field's value as a command line or a profile gives it: comma-separated text, one value or a sequence.
    Each element takes the type of the default's elements (``fork_prior=0.3,0.5,0.6,0.7``: floats;
    ``copies_at=gen,host``: strings), else ``kind`` (the declared element type: ``Tuple[float, ...]``); a field whose
    default is empty and that declares none keeps the elements as given."""
    if isinstance(value, str):
        parts = [x.strip() for x in value.split(",") if x.strip()]
    elif isinstance(value, (tuple, list)):
        parts = list(value)
    else:
        parts = [value]
    kind = type(default[0]) if default else kind
    if kind in (int, float):
        return tuple(kind(float(x)) if kind is int else float(x) for x in parts)
    if kind is str:
        return tuple(str(x) for x in parts)
    return tuple(parts)


_TYPES = {"bool": bool, "int": int, "float": float, "str": str, "tuple": tuple, "Tuple": tuple}


def declared(cls, name: str):
    """(type, element type) that field ``name`` of a config dataclass declares: ``Optional[float]`` gives
    (float, None), ``Tuple[float, ...]`` (tuple, float); None for what is none of bool, int, float, str, tuple."""
    t = str(cls.__dataclass_fields__[name].type).replace("typing.", "")
    if t.startswith("Optional[") and t.endswith("]"):
        t = t[len("Optional["):-1]
    head, _, args = t.partition("[")
    return _TYPES.get(head), (_TYPES.get(args.split(",")[0].strip()) if args else None)


def field_value(obj, name: str, value):
    """``value`` (a command line's or a profile's) as field ``name`` of ``obj`` takes it: the type of the field's
    current value (bool, a tuple's elements, int, float), or while the field is unset (None) the type it declares."""
    cur = getattr(obj, name)
    kind, elem = declared(type(obj), name)
    if isinstance(cur, bool) or (cur is None and kind is bool):
        return bool(value)
    if isinstance(cur, tuple) or (cur is None and kind is tuple):
        return tuple_value(cur or (), value, elem)
    if isinstance(cur, (int, float)):
        return type(cur)(value)
    if cur is None and kind in (int, float):
        return kind(value)
    return value


def set_fields(sets: dict, *objs) -> None:
    """Set fields by name (the service's --set, a profile's values) on the first of ``objs`` (PolicyConfig,
    PathConfig) that has each, converted by field_value; a name none of them has raises ValueError."""
    for k, v in sets.items():
        obj = next((o for o in objs if k in o.__dataclass_fields__), None)
        if obj is None:
            raise ValueError(f"unknown core switch {k!r}")
        setattr(obj, k, field_value(obj, k, v))
