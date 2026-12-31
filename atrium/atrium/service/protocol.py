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
"""Wire format between atrium ranks and the directory service, and the chain keys.

Standalone (numpy and msgpack only): the service imports it without ``tensorrt_llm``.

Messages are msgpack maps ``{"t": <type>, ...}``. Arrays travel as raw little-endian bytes (``pack``/``unpack``), so a
4,200-block slot list is one 34 KB binary field, not 4,200 msgpack integers. Per request the ctx sends its chain keys
once (``admit``); every later message names the request and block positions only.

Chain keys. A block's key identifies the whole token prefix up to the end of that block (prefix-chained), so the
directory can binary-search a request's keys for the longest resident prefix. The keys here are atrium's own (only
atrium participants compare them; the generation side never computes them): 128 bits, two independent 64-bit lanes,
each a polynomial hash over mixed per-block hashes, computed vectorised in numpy (~0.2 ms for 4,200 blocks; the KVCM's
SHA-256 chain costs a Python object per block). Accidental collision probability ~2^-128 per pair.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import msgpack
import numpy as np

from atrium.core.types import gc_untrack
from atrium.service.holdslot import HOLD_CAUSES, hold_fields, hold_value, page_token, page_token_hold  # noqa: F401

__all__ = ["KEY_BYTES", "Reuse", "SlotList", "chain_keys", "decode", "encode", "incarnation", "newer", "pack",
           "route_id", "route_of", "split_global_slot", "global_slot", "unpack"]

KEY_BYTES = 16
#: Host slot ids are global: (arena index << 32) | slot within the arena's layer group.
ARENA_SHIFT = 32
ARENA_MASK = (1 << ARENA_SHIFT) - 1

# message types, ranks -> service
HELLO = "hello"  # register a participant (GPU rank + its host arena; a host daemon: role HOSTD, its arena only);
# "groups": its KV pool's layer groups (window, page bytes, slots, tokens per block); "pool_capacity": the bytes of each
# layer group's GPU pool; "token": its deployment token, when it has one (client.TOKEN_ENV); "capabilities": the facts
# it declares about its engine and its node (the CAP_* names below; any other key is informational);
# "kv_bufs": {buffer key: bytes per page} of an engine whose page
# is one slot in each of several KV buffers, compared by key (REFUSED); "instance": {"name", "member", "members"} of a
# member of a group whose processes each hold a part of every block (attention-TP ranks: head slices; the pipeline
# stages of a ctx server: their layers; atrium.service.instance), with "kv_logical": {layer group: the whole block's
# page bytes} (its "groups" give its part's); "platform": what it read of its node (atrium.platform.topology
# hello_facts): "fabric", the NVLink fabric domain of the node ("<cluster uuid>:<clique id>", "node:<host>" without a
# multi-node fabric), absent when unknown; "host_fabric": False where GPUs of other nodes cannot map the node's host
# memory (its EGM is off: its host location gets a domain of its own, service/domains.py), absent where they can or the
# participant cannot tell; "host_addrs" (prefix streaming, a rank that declares CAP_PREFIX_RELEASE or
# CAP_GEN_PREFIX_LANDING): the node's identities, by which another process may address it, as atrium.platform.topology
# host_addrs reads them (its names and every interface address, in host_key form): an address is matched against them,
# never compared with "host" as a string; "carrying" (a writer that declares CAP_MOVES_SURVIVE, saying hello as a new
# process): [[move id, boot of the process that received it], ...] for the moves of an earlier process of its name whose
# transfers it still runs: their destinations stay kept (its DONE of each, with that boot, gives it back); every other
# destination kept for an earlier process of its name goes back at once. Sent on every such hello, [] when it runs none
# (without the key the hello says nothing of them: they stay kept until their DONE or move_stale_s); "settings" (a rank
# its engine started: adapters/sglang/settings.py snapshot): {variable:
# [value, source]}, the atrium variables in effect in its process, each from the environment or the code's default. No
# engine fact and not in DECLARED: nothing decides on it; a service started with --profile compares it with the
# profile's rank values and reports each difference (service/ranksettings.py)
ADMIT = "admit"  # ctx: lookup + acquire for a request (keys sent once; max_tokens only from a rank recording metrics,
# for the service's metrics recorder alone: never a directory input; "staged": an engine's queued request (land at
# enqueue), no in-flight dedupe source until its ACTIVE).
# "probe" (a ctx told "admit_at_read" by READY): a lookup alone at the request's arrival, with no registration, lease or
# answer; the request's own ADMIT comes shortly before its read, and the service counts what it lost or gained. To a ctx
# told "admit_at_pick" a probe is answered ADVICE. "at_pick": n (a ctx told "admit_at_pick"; its group's leader): the
# request's ADMIT once its engine picked it into a batch, every picked request's, n the blocks [0, n) that pick reads
# (its resume point; 0: none). It registers the request; its lease holds no more than [0, n), and it never waits (no
# park). The PLAN goes to every member of the ctx's group under one "plan_id", and its "q" is what was granted, which
# may be short of n; n 0 is answered no PLAN. Its lease is never renewed (CAP_LONG_QUEUES). With the chain tier
# (ctx_tier_chain): "accepted_own_tier": {"member", "owner", "source_process", "ranges": [[logical start, SID, count],
# ...]}, the own tier ranges its picking stage accepted (its ADVICE "own_tier" entry, cut to what it fixed; "ranges" []
# when none): from this ADMIT on they are its engine's pages, no tier rows of the directory (no Drop is sent for them).
# Its PLAN names each accepted position it reaches as an owned row {"src": the reader's own location, "kind": "fa", "a",
# "b", "slots": packed SIDs, "owned": True} (no payload, nothing leased), never another source there, in chain order
# between the other rows, and is cut at the first own row not accepted; absent or no "ranges": none accepted, never any
ACTIVE = "active"  # ctx: a request admitted "staged" entered the engine's batch: it computes from now on (what it
# holds counts as a request in a batch from now on, not a waiting one: Directory.pool_report "waiting_*")
LANDED = "landed"  # ctx: loads of a request landed (or failed): release the lease. A group member (HELLO "instance")
# reports its own part, with "members": how many members report this plan's landing (default 1; at most the group's
# size); the lease is released once that many members reported, each counted once by the sender's record (its hello's
# member; a "member" field is not read), failed or not (a member reports once its own reads ended), even when the
# request ended before (its CTX_FREE): the other members still read its sources. "plan_id" (a rank that declares
# CAP_PLAN_ID): the PLAN's it reports on; the report is that plan's only, never another plan's of the request.
# From a gen that declares CAP_GEN_PREFIX_LANDING: the end of its landing of a request's prefix (GEN_PLAN), "rung":
# the rung of the ladder that served the request (1 the staged copy, 2 the main copy, 3 the router's retry through a
# ctx with k = 0; 4 nothing did: an error, counted and reported); without "rung", ok False: the landing failed and the
# request is left to the router's retry. The first report that names a rung, or any report of a request its ctx did
# not release early (nothing more will come), settles the request's gen-landing grant; a failed one of a released
# request keeps it open for the retry (its ctx may read the copies) until the retry's report or the grant's deadline.
# Rung 4 "cancelled": the gen let the landing go (its engine may pick the request again, under a new GEN_ADMIT, or end
# it): the grant settles, and the request may still be claimed
# "advised" (a read-at-pick stage told "advised_landed" in READY): its read of its ADVICE or READVICE ended (after
# its post-read check; ok False: failed); no lease is released, the request's transfer hold ends once "members"
# stages reported, or at the first failed one
PREFILL = "prefill"  # ctx: prefill done: FA blocks + window snapshot are resident here ("k": claim_blocks)
# "released" (a ctx told READY "release_at_prefill"): n, its engine freed its pages of blocks [0, n) after the forward;
# the service then registers nothing of the request at the ctx (service/prefixstream.py ``_ps_at_prefill``)
CTX_FREE = "ctx_free"  # ctx: the request's cache was handed to atrium (request ended on the ctx). "released" (a
# ctx that declares CAP_PREFIX_RELEASE): packed slots of blocks [0, n) its engine released before the request ended
# (prefix streaming: at prefill end, or at receive), -1 where another holder there keeps the page: the directory's
# copies of those blocks at that ctx, at those slots, go (service/prefixstream.py)
#: prefix streaming (a ctx that declares CAP_PREFIX_RELEASE, whose engine tells it): {"req", "released"}: CTX_FREE's
#: "released", sent when its engine gave the pages back (at receive, or at prefill end), before the request ends; the
#: service handles it as that field (service/prefixstream.py), and the CTX_FREE names only what it did not
PREFIX_RELEASED = "prefix_released"
REPLANNED = "replanned"  # ctx: the answer to PLAN "replace" {"req", "n", "ok"}: ok, its plan reads the new copy (it had
# not started the read): its lease on the old copy ends; else on the new one. Also the answer to a PLAN void that
# carries "n" (CAP_PLAN_VOID_ACK): ok, the request let go of the plan (it computes) and its lease ends; else no change
CLAIM = "claim"  # gen: the prompt KV of a request arrived here (FA main copy -> this gen)
GEN_DONE = "gen_done"  # gen: decode ended, the prompt FA is held here; without "req" (local reclaim): offered pages
# it dropped on its own ("lost"; a ctx that declares CAP_SNAP_OFFER: offered snapshots' window slots, "lost_win")
#: prefix streaming (service/prefixstream.py; a ctx that declares CAP_PREFIX_RELEASE): {"req", "gen_node", "a", "b",
#: "gen_server"?, "gen_rank"?}: stage blocks [a, b) of the request's prefix (its plan's landed whole blocks) into the
#: host memory of its bound generation node: the node of the generation rank "gen_server" (its server's id) and
#: "gen_rank" (its attention-DP rank) name, as the gens declare them in their hello's "platform" ("server", "adp_rank";
#: with "host" and "numa"), in the arena of that node's host daemon on the rank's NUMA node; where no gen declares them,
#: the node of the gens that declare "gen_server" where they are on one, else the node "gen_node" names (the host of the
#: server's address, an IP literal or a name, matched against each gen's hello "host" and platform "host_addrs"),
#: NUMA node 0 first; else the arena of a process there. One host -> host move per source location, from the main copies that rest on
#: hosts; blocks there already are not moved. Engaged only when every gen participant on that node declares
#: CAP_GEN_PREFIX_LANDING (and none is an attention-TP member), else answered STAGED ok False at once. "ctx_slots" (a
#: ctx that declares CAP_STAGE_CTX_PUSH): the packed slots of blocks [0, b) of the request's pages on its GPU, its
#: working copy, from which a piece no host main copy can be staged from is pushed (ORDERS move "op" "push")
STAGE = "stage"
#: prefix streaming (a ctx that declares CAP_PREFIX_RELEASE): {"req", "k"}: its engine's verdict at prefill end. k > 0:
#: it released blocks [0, k) of the request (release_verdicts_yes): the request's gen-landing grant opens (its lease over
#: both copies of [0, k), the staged copy and the main copy, until the gen's terminal LANDED or the policy's
#: gen_land_deadline_s), and its working copy of them on the ctx goes without an order (its engine holds those pages no
#: more). k = 0: the verdict was no, the request keeps its prefix (release at receive): counted only (release_verdicts_no)
RELEASE = "release"
#: prefix streaming (a gen that declares CAP_GEN_PREFIX_LANDING): {"req", "k", "retry_of"?, "released"?}: the gen admits
#: the request and lands blocks [0, k) of its prefix itself: answered GEN_PLAN. "released": True when the generation
#: request says its ctx released [0, k) at prefill end; the service takes it as the release (its RELEASE may come
#: later: the ctx's working copy of [0, k) goes now and at the gen's CLAIM, the grant is a released one). "retry_of" (the router's retry of a request whose
#: landing failed, the same request id; it asks k = 0): it attaches to that request's open grant, never opens another,
#: and is not answered (it lands nothing)
GEN_ADMIT = "gen_admit"
DONE = "done"  # a move finished (ok) or was given up; also the answer to ORDERS "unoffer" and "pin" (its negative
# id). With the policy move_deadline_s (READY "move_deadline_s"): "hung" = given up while its transfers still run (its
# destination stays reserved), then "ended" = they ended (the destination is free). Both only from the process the
# move was ordered to (its name; "boot", when sent: that process's boot), else counted (done_foreign) and ignored. A
# chain pull's stage 0 that refused it says why: "refused": "value" (its pages all rank above the victim). "stale": the
# source pages of a failed move whose words are not its "src_gens" (ORDERS): the directory forgets the move's copies there
TIER_LANDING = "tier_landing"  # a tier ctx's leader: the landing ORDERS "tier_ask" asked for (CAP_TIER_GRANT)
TIER_FENCED = "tier_fenced"  # a tier ctx's member: its landing takes below "end" are fenced (CAP_TIER_GRANT)
TIER_LABELS = "tier_labels"  # a chain member: refreshed residual pull holds, {labels: [{first, hold}], read_epoch}
TIER_REPARKED = "tier_reparked"  # a chain member, before its prefill report, under READY's gen_land_tier: the pages
# its pick adopted from its tier, parked again at prefill end as landing "key" ({req, key, rows: [[position, SID,
# count]], pages, members, [hold, read_epoch]}); a decode rank lands that prefix from them (service/tierrepark.py)
FREE = "free"  # free bytes per lifecycle of a GPU location; a host daemon's heartbeat (its NUMA node's free memory)
PEER = "peer"  # ask for a peer's GPU pool export
BYE = "bye"
CONFIG = "config"  # an operator's runtime switch (any sender): applied by the service, passed on to every rank
CLOCK = "clock"  # rank -> service {c0: rank monotonic s}; service -> rank {c0, s: service monotonic s}: they
# align the ranks' clocks to the service's (monotonic clocks differ per node; wall clocks may too). "joined":
# True from a rank that believes the directory knows it: a directory that does not (it restarted, or declared the
# rank lost) answers RESET, so the rank learns it from its ping, not only from its next request. "keep" (a degraded
# writer that declares CAP_MOVES_SURVIVE, from its degrade until its hello, a quarter of READY move_stale_s apart):
# [[move id, boot of the process that received it], ...] for the moves of an earlier process of its name whose
# transfers it still runs: each such destination kept since that process was lost stays kept for move_stale_s from
# this ping (hungmoves.renew), as its hello, which would list them in "carrying", has not come yet

#: the role of a host daemon (atrium.hostd): a generation node's host memory in the pool, registered with the NICs, no
#: GPU; it says hello and then sends FREE heartbeats only
HOSTD = "host"

# ------------------------------------------------------------------------------- engine facts (HELLO "capabilities")
# What a participant declares about its engine or its node. The service decides on these, never on an engine's name or
# on which hello fields are present; a name a hello does not declare takes its default, which is the behaviour of a
# participant that declares none of them.
#: (bool, default False) its READY names the process it answers: "boot", its hello's. A rank that has become another
#: process since (it lost the service and let go of what it held) does not take a READY sent to the process it was for
#: the answer to its new hello
CAP_READY_BOOT = "ready_boot"
#: (bool, default False; a ctx) its GPU's copies are working copies of its own requests: no other process reads them
#: and it moves no bytes out of its GPU (an engine whose cache is its own). Lookups do not read its location (a request
#: on it uses what its cache still holds), its occupancy is its FREE report (core Location.uncounted), the core's
#: ctx_private_copies is on (no --set names it) and the ctx GPUs have no demotion targets: what rests there is dropped,
#: never moved. Every ctx of a deployment declares it alike: a ctx that differs from the ctx ranks known is refused
CAP_PRIVATE_COPIES = "private_copies"
#: (bool, default False; a ctx, instead of private_copies) its GPU's copies are its own as with private_copies, and
#: with the core's ctx_victim_tier its HBM is the last tier: it takes pulls of host units (each member answers its own
#: DONE, "members" of them; ORDERS "tier_landed" parks them), drops parked blocks on its own (GEN_DONE "lost") and
#: reads them for its own requests only; with ctx_tier_peers each
#: member's DONE of a pull also carries "read_epoch", "hold" [slot, generation] (moved before any page of the pull is
#: freed) and "pages" (its page ids of the pull), and another tier ctx reads them (PLAN "member_slots"); with the
#: core's ctx_tier_idle a pull carries "at_once": True (one pull at a time into it, paced between pulls by the core:
#: its members copy it at once, slices back to back)
CAP_CTX_TIER = "ctx_tier"
#: (bool, default False; a ctx that declares ctx_tier) with ctx_tier_peers it fetches another ctx's parked pages before
#: a plan reads them (ORDERS move op "fetch": {"id", "req", "n", "parts": [{"src", "a", "b", "members": [{"name",
#: "pages", "epoch"}]}]}, each member reading its own member of the owner and checking that member's word and hold
#: slots, answered one DONE per member, stage 0's with the "slots" of its staging pages; the PLAN then reads them at its
#: own location at those slots, with "fetch": the id), and exports its own pulls' hold slots: its hello's "read_epoch"
#: is relayed in its PEER_EXPORT. A failed fetch is a miss (PLAN q 0) and its staging pages are dropped
CAP_TIER_FETCH = "tier_fetch"
#: (bool, default False; a ctx that declares ctx_tier) with the core's ctx_tier_grant it lands a pull only into pages it
#: granted. ORDERS "tier_ask" [n, ahead] (to its leader) asks for one landing of n pages, and to keep `ahead` pages
#: taken ahead (empty, evictable by its engine) while it is asked ([0, 0]: stop, give those back); the leader answers
#: TIER_LANDING {"r": [[first, count], ...]}: slot ids taken and fenced on every member, in order (none: refused). Each
#: member says TIER_FENCED {"end"} once its takes below slot id `end` are fenced, relayed to its leader (ORDERS
#: "tier_fenced" [[member, end], ...]). A pull into a landing goes to every member at once with "sids" [[first, count],
#: ...], its part of the landing; the part nothing is planned into goes back (ORDERS "tier_return" [[first, count], ...])
CAP_TIER_GRANT = "tier_grant"
#: (bool, default False; a ctx that declares ctx_tier) ctx_tier_chain (with ctx_tier_evict) copies the DRAM victims into
#: its own pool's pages. A pull "chain": True, "value": the victim's priority, goes to its leader alone, which takes the
#: pull's pages at its next pass (free pages first, then its cheapest published copies ranked at or below "value",
#: reported lost; its FREE "tier_taken": the last pull it took) and relays them to the other members; each member
#: answers its own DONE with "pages" and "hold". A DONE "slots" longer than the move's blocks is a cut copy: its head
#: lands ("tier_landed"), the rest drops in the same ORDERS. HELLO capacity excludes the pages kept out at boot.
#: "tier_publish": [{"slots": packed SIDs, "value": priority}] updates a published copy's value. Nothing waits.
CAP_TIER_CHAIN = "tier_chain"
#: (bool, default False) it writes host memory only into its own host arena and into host daemons' arenas, one arena
#: per move: its GPU and its arena are a node of their own in the directory (its "host_same_node" target is its own
#: arena), and so is each host daemon's arena (a host location is room for one move); a move out of its GPU gets the
#: slots of one such arena when one has them, else of several, ordered as one part per arena (ORDERS moves: one arena
#: each), and no host -> host move runs (nobody reads into or writes out of its arena for another)
CAP_OWN_ARENA = "own_arena_only"
#: (bool, default False; a ctx) it handles PLAN {"void": True}: a plan answered earlier whose sources are gone (their
#: rank was lost, or reported those pages lost) is void, and its request computes unless its engine has started the
#: read. Sent only to a rank that declares it (another takes a second PLAN for a request as a stray answer)
CAP_PLAN_VOID = "plan_void"
#: (bool, default False; a ctx that declares CAP_PLAN_VOID) a PLAN void that carries "n" is answered REPLANNED with
#: that "n": ok when its engine had not taken the plan and let it go (the request computes), not ok when it had. The
#: service voids plans whose leases hold a short gen GPU's pages (core void_pinned_s) only for such a ctx, and ends a
#: plan's lease only on an ok answer: an answer that never comes leaves the lease as it was
CAP_PLAN_VOID_ACK = "plan_void_ack"
#: (seconds > 0, default absent; a ctx) its requests may wait in its engine's queue longer than the lease time-out
#: (--lease-timeout-s), at most this long: the lease of every plan the service answered it is renewed on every tick
#: until the request's LANDED, its CTX_FREE, the rank's loss, or that long (then the time-out runs as for any lease).
#: Without it a lease no message ends runs out after the time-out (and its sources may go while a request still waits
#: to read them). Another value is refused
CAP_LONG_QUEUES = "long_queues"
#: (bool, default False; a ctx) once the service's READY says "admit_at_read" (the core switch lease_at_read), its
#: engine sends a queued request's ADMIT only shortly before it reads it (about a pass ahead), so the requests further
#: back in its queue hold no lease, and an ADMIT "probe" at the arrival. Without it, or from a service whose READY does
#: not say so, it admits at the arrival
CAP_ADMIT_AT_READ = "admit_at_read"
#: (bool, default False; a ctx, a ctx group's leader) once the service's READY says "admit_at_pick" (the core switch
#: lease_at_pick), its engine sends an ADMIT "probe" at a request's arrival, answered ADVICE (nothing is held for the
#: request), and the request's ADMIT "at_pick" only once its scheduler picked it into a batch: its lease starts at its
#: read, and every member of its group is answered that PLAN. Without it, or from a service whose READY does not say
#: so, it admits at the arrival
CAP_ADMIT_AT_PICK = "admit_at_pick"
#: (bool, default False; a ctx) every PLAN answered to it carries "plan_id", the service's id of that plan (an integer
#: that grows with every plan the service answers, so a request's later plan has a larger one), and it names that id
#: in every LANDED about the plan (a group member's parts too): the service charges a report to the plan it names, and
#: a report about an earlier plan of a request (its parts still in flight when the request was admitted again) never
#: ends a later plan's lease, nor the reverse. Without it a report names the request alone (a group's member report
#: goes to the oldest plan it has not reported yet). An attention-TP context member declares it
CAP_PLAN_ID = "plan_id"
#: (bool, default False; a gen) it names each landing's claim by a claim id of its own: once the service's READY says
#: "claim_id", its CLAIM and GEN_DONE carry "cid", the service echoes it on the claim ACK (a given-up claim: a zero ACK
#: with it, which gives that landing's pages back), and a landing whose CLAIM carried it takes no ACK without it (#70).
#: Without it, or from a service whose READY does not say so, claims are named by the request alone
CAP_CLAIM_ID = "claim_id"
#: (bool, default False; a ctx) it handles PLAN {"replace"}: blocks of a plan it has not started to read are read from
#: another copy (core move_leased: a gen GPU's copy that only queued plans lease was moved), and it answers REPLANNED.
#: Without it the plan reads the copy it was given, which its lease keeps until the request's LANDED
CAP_PLAN_REPLACE = "plan_replace"
#: (bool, default False; a gen) its engine may free a running request's pages on its own (it retracts a request it
#: decodes): what the core switch lost_main_handover is for, which engages only with such a gen. Unless its reads carry
#: validated export epochs (--validate-export-epoch, CAP_EXPORT_EPOCH), a plan reads its running requests' pages only
#: once it pinned them (core Location.read_pins; ORDERS "pin", answered DONE): it keeps a pinned request's pages
#: through a retract, as a finished request's, until ORDERS "unpin"
CAP_RETRACTS = "retracts"
#: (bool, default False; a gen that declares CAP_RETRACTS) it answers ORDERS "pin" (DONE with its id) and takes
#: "unpin". A gen that declares CAP_RETRACTS without it (an older rank, which ignores the key) is never pinned: unless
#: its reads carry validated export epochs, no plan reads its running requests' pages (core Location.running_unread),
#: or, alone at its location with CAP_EXPORT_EPOCH and CAP_HOLD_SLOTS, each such read is granted under the request's
#: hold and checked by its reader after its data (service/epochs.py, "Counted reads")
CAP_READ_PINS = "read_pins"
#: (bool, default False; a gen) its process holds the pages of the copies the directory lists there away from its
#: engine's allocator (SGLang's decode keeper): they go back only at a drop order, so a secondary copy there is no page
#: its engine can allocate. The build refuses copies with "gen" in copies_at, and gen_flip_ready, beside such a gen
#: (facts._fact_policy). A rank whose engine takes held pages back itself (CAP_D_YIELD) does not declare it
CAP_HOLDS_PAGES = "holds_pages"
#: (bool, default False) it addresses a host arena as one region per KV buffer ("kv_bufs", in that order: a slot of a
#: buffer is at its region's address + slot x that buffer's bytes per page), not as slots per layer group. Its own
#: arena's hello carries its "regions" ({key: [address, bytes per page, slots]}), relayed in READY "arenas"; a host
#: daemon's arena is carved that way, by the buffers of a participant that declares it and holds whole blocks (READY
#: "regions" for the arena's readers, the daemon's own READY "carve" "regions")
CAP_ARENA_REGIONS = "arena_regions"
#: (bool, default False; with CAP_ARENA_REGIONS only) its KV buffers belong to more than one layer group: a buffer's
#: group is the one whose hello "layout" document has a pool with that key, and each key's region holds its group's
#: slots ("regions" {key: [address, bytes per page, num_slots[lg]]}, each address the rank's own allocation). A host
#: daemon's arena carved by such a rank's buffers is carved per group, groups in ascending lg
CAP_GROUPED_REGIONS = "grouped_regions"
#: (bool, default False) it honours a host arena's mirror mapping within each KV buffer region, relayed in READY
#: beside regions; host daemon arenas are mirrored only when every engine rank declares this capability
CAP_HOST_MIRROR = "host_mirror"
#: (bool, default False; a worker with a host arena) its engine hands out pages in ascending order: the service hands
#: out its arena's slots ascending when the arena is not mirrored (a head-sliced ctx group's host domain: when every
#: member's is), so a run of blocks is consecutive the same way on both sides and copies as one range per buffer
#: (atrium.mover.slots.merge_runs). Without it slots go out descending, the order of KVCM v2's GPU slots
CAP_ASCENDING_SLOTS = "ascending_slots"
#: (bool, default False; a host daemon) no GPU of its node serves the deployment: its node has no role in the directory,
#: which makes its host memory a "host_nogpu" demotion target (PolicyConfig.gen_demote_targets, the operator's). Without
#: it the node counts as a generation node whose GPUs run without atrium (its host is read over the NICs)
CAP_NO_GPUS = "no_gpus"
#: (str; a member of a ctx group: hello "instance" with role ctx) how the group's members split every block: "layers"
#: (pipeline stages, each holding its stage's layers: SLICES_LAYERS). Every member of a ctx group declares it, and the
#: same value; a member that does not is refused at its hello. A split this directory does not serve is refused too.
#: "heads" (SLICES_HEADS): the members of an attention-TP context server, each holding head slices of every block:
#: member m of another such group reads member m's slices, so lookups read the group's location; its
#: members' host arenas are its host domain (a gang: slot s on every member's arena), which takes its demotions; it does
#: not rejoin (its members' collectives tie them); a pool with one holds that head partition only. Gen instances
#: (attention-TP generation, head slices) keep their own handling and do not declare it
CAP_SLICES = "slices"
SLICES_LAYERS = "layers"
SLICES_HEADS = "heads"
#: (bool, default False) it reports the moves it runs across its own restart: a move in flight when its process lets go
#: of the service (it degrades and says hello as another process, another "boot") is answered, once its transfers
#: ended, by DONE {"id", "ended": True, "boot": the boot of the process that received the move}, after its new READY.
#: When such a process is lost, the destination of each move it ran stays reserved (its source is released at once)
#: until that "ended" (any DONE of it, with that boot), or, if no process of its name says hello again, for
#: move_stale_s; its next hello's "carrying" lists the moves it still runs (HELLO): the others' destinations go back
#: then; until that hello its pings' "keep" lists them (CLOCK), each restarting their move_stale_s. Without it the
#: destination is given back at the loss, as nobody will report the move
CAP_MOVES_SURVIVE = "moves_survive_degrade"
#: it exports with an export epoch word and checks every read granted under one before first use;
#: value: the protocol version (1). Its hello carries "read_epoch" (source_process,
#: epoch_address, epoch_registration, export_epoch: what a reader needs to read the word), and its FREE, PREFILL, CLAIM
#: and the DONE of a pull {"source_process", "export_epoch"}: an advance, or the value under which it reports bytes.
#: An instance's CLAIM carries "member_epochs" instead, [{member, source_process, export_epoch}]: every member's.
#: Its FREE may carry "epoch_why": what made its last advance (degrade, hello, drop_order, retract, abandon, make_room,
#: win_end_*, ...); the service counts advances and stale refusals by it (epoch_advances_<why>, ..._stale_by_<why>).
#: Served with the service's --validate-export-epoch; without it the service reads it only for a gen read under the
#: post-read counter (CAP_READ_PINS)
CAP_EXPORT_EPOCH = "export_epoch"
#: (bool) a reader that checks the "holds" [[slot, generation], ...] of its grants' epochs after its data read, then
#: the word (adapters/sglang/exportepoch.EpochReader); a read whose grant carries holds goes only to one that declares it
#: (a word-only reader would accept pages a hold's release gave back: the word did not move).
CAP_HOLD_SLOTS = "hold_slots"
#: (bool) read_at_pick: host-slot generations (mover/slotgens.py; ORDERS "dst_gens", loads "gens"; FREE "holds")
CAP_SLOT_GENS = "slot_gens"
CAP_PAGE_TOKENS = "page_tokens"  #: (bool) a reader that checks a gen load's page tokens ("gens": nativechecks.py)
#: (bool, default False) it reads another process's memory only under the boot of that process (service/ownerboots.py):
#: READY names the owner's "boot" on each location, arena and readable instance member, PEER_EXPORT the exporter's
#: ("export_boot"), and every read granted to it (PLAN loads and replace parts, the moves it reads: pull, host read)
#: carries "boots", {owner name: boot} of every process whose bytes it reads. It refuses a read whose owner the grant
#: does not name, or that it would make through a handle (an import, a connection) of another boot than the grant's
CAP_OWNER_BOOT = "owner_boot"
#: (bool, default False; TensorRT-LLM) its engine frees a finished request's cache on its closer
#: (TRTLLM_KV_CLOSE_ASYNC), without kv_hooks.take_over: refused (REFUSED, the worker fails) unless it is a gen member
#: of an instance whose main is ctx (it claims and holds nothing)
CAP_CLOSE_ASYNC = "close_async"
CLOSE_ASYNC_REFUSED = ("unset TRTLLM_KV_CLOSE_ASYNC; its closer skips kv_hooks.take_over, which a ctx, a gen outside an "
                       "attention-TP instance, and a gen member under instance_main gen need")
#: (bool, default False; a ctx) prefix streaming: it stages a request's prefix into its bound generation node's host
#: (STAGE), answers its engine's release verdict at prefill end from the last STAGED, and reports the verdict (RELEASE);
#: its CTX_FREE names the blocks its engine released before the request ended ("released"). The service engages the
#: flow for a request only when its ctx declares this and the generation side declares CAP_GEN_PREFIX_LANDING; without
#: both nothing changes
CAP_PREFIX_RELEASE = "prefix_release"
#: (bool, default False; a gen) prefix streaming: it lands a request's prefix itself at admission (GEN_ADMIT, GEN_PLAN,
#: LANDED with its rung). A gen that does not declare it takes every request's whole prompt in the hand-off
CAP_GEN_PREFIX_LANDING = "gen_prefix_landing"
#: (bool, default False; a ctx that declares CAP_PREFIX_RELEASE) prefix streaming, ctx push: its STAGE carries the
#: slots of the request's pages of [0, b) ("ctx_slots"), and a piece whose main copy no host -> host move can stage (on
#: a GPU, or on a passive host when the target is passive too) is staged from that working copy: an ORDERS move
#: {"op": "push", "req", "reason": "stage", "src_slots", "dst_slots"} its rank writes from its GPU into the target
#: arena (DONE as any move; not ok when its engine gave those pages back before the write ended)
CAP_STAGE_CTX_PUSH = "stage_ctx_push"
#: (bool, default False; a ctx) its landing admission's reclaimable room (core/snapoffer.py): it takes the offer of its
#: superseded window snapshots nothing reads (ORDERS "snap_offer", sent when it changed, at its FREE reports), drops one
#: on its own when a landing it admits needs its pages and reports the drop (GEN_DONE without "req", "lost_win"); a read
#: of an offered snapshot asks it first (ORDERS "unoffer" "win")
CAP_SNAP_OFFER = "snap_offer"
#: (bool; an SGLang gen, ATRIUM_D_YIELD=1) its engine takes resting pages back itself as ORDERS "yield_offer" hints
CAP_D_YIELD, CAP_D_YIELD_READ_END = "d_yield", "d_yield_read_end"  # (and ATRIUM_D_YIELD_READ_END: yieldoffer.py)
#: (bool; an SGLang gen, ATRIUM_D_ROOM_EDGE=1) it sends FREE as its free pages cross below READY "gen_low"
CAP_ROOM_EDGE = "room_edge"
#: (str; a host daemon) its arena is a memfd mapped shared (atrium.hostd --shared, TRTLLM_ATRIUM_HOSTD_SHARED=1), whose
#: read-only descriptor it hands out on the Unix socket named here ("@name": an abstract-namespace address; else a
#: path; atrium.platform.sharedmem): READY gives it, with the daemon's boot, to the GPU ranks of its node that declare
#: CAP_MAPS_HOSTD_SHARED (the arena's entry "shared": {"socket", "boot"}), and the core prices their reads of a node's
#: host location whose every arena is so served as C2C (core Location.shared). Writes into it stay NIC writes
CAP_HOSTD_SHARED = "hostd_shared"
#: (bool, default False; a GPU rank) it maps the arenas its node's host daemons declare CAP_HOSTD_SHARED for (read-only,
#: registered with CUDA) and reads them over C2C; an arena it could not map it reads over the NIC, as without it
CAP_MAPS_HOSTD_SHARED = "maps_hostd_shared"
#: the splits of a ctx group the service serves
CTX_GROUP_SLICES = (SLICES_LAYERS, SLICES_HEADS)
#: (the hello's "layout", {layer group: atrium.blocks layout document}; a whole-head GPU rank) the layout of its pages:
#: its KV buffers, pool by pool, in slot order (a member of an attention-TP instance always sends its head slices').
#: With the main copy on an attention-TP generation instance (--instance-main gen) the build refuses the deployment
#: unless every whole-head rank declares it and it is the instance's whole block (service/instance.py
#: check_gen_instances)
LAYOUT = "layout"
#: everything a participant may declare or send that changes what the service does and that a participant does not
#: send by default, with where it comes: the hello's facts above, and CLOCK "joined"
DECLARED = {"joined": "CLOCK", "keep": "CLOCK", **dict.fromkeys((CAP_READY_BOOT, CAP_PRIVATE_COPIES, CAP_CTX_TIER,
            CAP_OWN_ARENA, CAP_TIER_FETCH, CAP_TIER_GRANT, CAP_TIER_CHAIN, CAP_PLAN_VOID,
            CAP_LONG_QUEUES, CAP_PLAN_REPLACE, CAP_RETRACTS, CAP_READ_PINS, CAP_ARENA_REGIONS, CAP_SLOT_GENS,
            CAP_NO_GPUS, CAP_SLICES, CAP_HOST_MIRROR, CAP_MOVES_SURVIVE, "carrying", CAP_GROUPED_REGIONS,
            CAP_ASCENDING_SLOTS, CAP_PLAN_ID, CAP_CLAIM_ID, CAP_EXPORT_EPOCH, CAP_HOLD_SLOTS, "read_epoch",
            CAP_OWNER_BOOT, CAP_PREFIX_RELEASE, CAP_GEN_PREFIX_LANDING, "server", "adp_rank", CAP_SNAP_OFFER,
            "host_addrs", CAP_HOSTD_SHARED, CAP_MAPS_HOSTD_SHARED, CAP_STAGE_CTX_PUSH, LAYOUT, CAP_PLAN_VOID_ACK,
            CAP_ADMIT_AT_READ, CAP_ADMIT_AT_PICK, CAP_D_YIELD, CAP_D_YIELD_READ_END, CAP_PAGE_TOKENS,
            CAP_HOLDS_PAGES, CAP_ROOM_EDGE), "HELLO")}

# service -> ranks
WELCOME = "welcome"
#: the answer to a HELLO the directory refuses ("why"): its deployment token is not the directory's, its KV layout
#: does not fit the deployment's (its fingerprint differs from a whole-head worker's; a buffer of "kv_bufs" has other
#: bytes per page than the same key elsewhere; a ctx's buffer is missing on a gen), or its declared facts do not
#: (service/facts.py _refuse_facts, and a ctx's private_copies against the ctx ranks known). The worker does not join
#: (and says no hello again): a worker of another deployment must not join this pool, and one whose pages are laid out
#: otherwise cannot read or be read. Facts that do not fit together, which no single hello shows, make the build refuse
#: the deployment: every participant is told REFUSED, and every later hello
REFUSED = "refused"
READY = "ready"  # the directory is built: locations, arenas (a host daemon's: its arena's carving); each location and
# arena with its NVLink fabric domain ("fabric") when every hello declared one (else no key: one domain); an arena
# addressed by KV buffer with its "regions" (CAP_ARENA_REGIONS); "boot": the hello's, for a participant that declares
# CAP_READY_BOOT; "move_stale_s": the policy's, for a participant that declares CAP_MOVES_SURVIVE (its "keep" pings
# come often enough to renew what the service keeps for it); for a participant that declares CAP_OWNER_BOOT, each
# location, arena and readable instance member with its owner's "boot"; for a ctx that declares CAP_PREFIX_RELEASE,
# each location of a gen that declares CAP_GEN_PREFIX_LANDING with "lands_prefix": True, its "host", its "host_addrs"
# and its "server" (its hello's platform "host_addrs" and "server", when it declared them; the ctx sets a request's k
# only toward such a server); "gen_land_deadline_s" (the policy's) and "gen_low" (its
# low watermark) to a gen that declares CAP_GEN_PREFIX_LANDING, and "gen_low" to a gen that declares CAP_ROOM_EDGE;
# "release_at_prefill": True to a ctx that declares CAP_PREFIX_RELEASE while the core switch release_at_prefill is on
# (its PREFILL names "released"); for a rank that declares CAP_MAPS_HOSTD_SHARED, each arena of its node whose host
# daemon declares CAP_HOSTD_SHARED with "shared": {"socket", "boot"} (where to ask for its descriptor, and the boot of
# the daemon a mapping of it is labelled with); "admit_at_pick": True to a ctx that declares CAP_ADMIT_AT_PICK while the
# core switch lease_at_pick is on, else "admit_at_read": True to a ctx that declares CAP_ADMIT_AT_READ while the core
# switch lease_at_read is on; with "read_at_pick", "advised_landed": True while the core switch transfer_holds is on
# (LANDED "advised"), and with it "lead_pick": True while the core switch lead_pick_reads is on (LEAD_PICK);
# "d_yield": True to a gen whose CAP_D_YIELD it took (service/yieldoffer.py). With the chain tier,
# to a tier ctx told "admit_at_pick": each tier ctx location and readable instance member with its tier word's
# "read_epoch" (as PEER_EXPORT), whatever --validate-export-epoch says
#: the answer to an ADMIT "probe" of a ctx told "admit_at_pick": {"req", "q"}, q the blocks [0, q) a plan answered
#: now would resume at (PLAN "q": the matched prefix the request's own ADMIT "at_pick" would find if nothing changed;
#: 0: a miss). Nothing is registered, leased or kept for the request. With the chain tier, "own_tier" (only when the
#: plan reads the ctx's own landed tier pages): per member of its group, in member order, {"member": index, "owner":
#: name, "source_process": the member's tier word process (bytes), "ranges": [[logical start, SID, count], ...]}:
#: logical tier SIDs, never page ids; nothing is held, mapped or reserved for them, and they may be reclaimed before
#: the pick
ADVICE = "advice"
#: (the core switch readvice) a later ADVICE of a request still queued at a ctx told "admit_at_pick": {"req", "q"}, its
#: resume point now; it replaces the ADVICE. Nothing is held for it. read_at_pick: both carry "loads", read at the pick
#: with no PLAN (READY "read_at_pick"); hold_read_plan: both carry "v" (1, 2, ...), which its ADMIT "at_pick" echoes
READVICE = "readvice"
LEAD_PICK = "lead_pick"  # (lead_pick_reads) {"req", "n", "lead"} to ctx members 1..: read [0, n) of its advice now,
# into its pages of the tier rows [[SID, count, owner], ...] its stage 0's ADMIT "at_pick" named "lead" (tierpick.py)
PLAN = "plan"  # answer to ADMIT. "replace" (only to a rank that declares CAP_PLAN_REPLACE): {"n", "parts": [{"src",
# "a", "b", "slots"}]}, blocks [a, b) of the plan answered earlier are read from location src at those slots instead;
# answered REPLANNED with its "n". "void": True (only to a rank that declares CAP_PLAN_VOID): the plan answered for this
# request earlier is void, its sources are gone, or (with "n", only to a rank that declares CAP_PLAN_VOID_ACK) its
# leases hold the pages of a gen GPU that is short of room; answered REPLANNED with its "n". A load or replace part
# another process's bytes are read for carries "boots" ({owner name: boot}) to a rank that declares CAP_OWNER_BOOT, as
# the moves it reads do (ORDERS). A load of another tier ctx's parked pages (ctx_tier_peers) carries "member_slots": per
# member of that ctx, in member order, its page ids of those blocks. "plan_id" (only to a rank that declares
# CAP_PLAN_ID): the plan's id, which its LANDED reports name. The answer to an ADMIT "at_pick" of a ctx group's leader
# goes to every member, each its own message: the same "plan_id" (also without CAP_PLAN_ID), "q" and blocks, its own
# grants ("epochs") and "boots"; so does a void or replace of it, with that "plan_id" (each member answers REPLANNED)
#: prefix streaming: the answer to STAGE, {"req", "ok", "k"}, once every staging move of the request ended and its
#: copies are recorded at their target with their slots, or at once when the flow does not engage. k: blocks [a, k)
#: are held in the bound generation node's host (staged, or there already) under the request's grant; ok: no staging
#: move failed and k > a. The ctx's engine answers its release verdict at prefill end from the last one (no RPC)
STAGED = "staged"
#: prefix streaming: the answer to GEN_ADMIT (but a retry's), {"req", "k", "sources"}: k, the blocks [0, k) the gen lands (0: none,
#: the whole prompt comes in the hand-off); "sources" in rung order, each {"rung", "loads"} covering [0, k): rung 1 the
#: copy in the host of the node the request was staged into (only to a gen on that node), rung 2 the main copies (left
#: out when they are rung 1's). Each load as a PLAN's ({"src", "kind", "a", "b", "slots"}), with "epochs" and "boots"
#: where those grants are on (a source whose read is not granted leaves its rung out). The reads stay leased under the
#: request's gen-landing grant until the gen's terminal LANDED or the grant's deadline. Sent at once, exactly one per
#: such GEN_ADMIT, in their order: a gen matches each plan to its oldest GEN_ADMIT of the request still unanswered
GEN_PLAN = "gen_plan"
ACK = "ack"  # answer to PREFILL and to CLAIM ("claim": True): which reported pages the directory recorded
ORDERS = "orders"  # moves to execute (out of a gen with page words, with "src_gens": its source blocks' page tokens),
# drops to apply, release_req; offer / unoffer (local reclaim; snap_offer and an
# unoffer's "win": offered snapshots, CAP_SNAP_OFFER); to a gen that declares CAP_READ_PINS, "pin" {"id", "slots"}: a
# plan will read these pages of running requests (answered DONE with the id, ok: each is a live landing's, kept
# through a retract from now on, or a hold's) and "unpin" [id, ...]: those plans' leases ended; to a ctx that declares
# CAP_CTX_TIER, "tier_landed" [id, ...]: those pulls ended well on every member, their pages are parked; to one that
# declares CAP_TIER_GRANT, "tier_ask", "tier_return" and "tier_fenced" (there)
PEER_EXPORT = "peer_export"  # answer to PEER: a GPU location's export, NIC registration and owner's name; to a rank
# that declares CAP_OWNER_BOOT, with "export_boot": the boot of the process whose memory they map
#: the directory does not know this process (the service restarted, or it declared the rank lost): the rank lets go of
#: everything it holds for the pool and says hello again
RESET = "reset"


# A worker's routing id (its DEALER socket's ZMQ identity; service/client.py, #64): its name and the incarnation of the
# socket. A socket is replaced when its connection broke, so the service tells a frame of an old connection from a new
# one by the id the ROUTER already puts in front of it: an older incarnation's frame is dropped, whatever the order the
# ROUTER reads its pipes in. Incarnation: (host boot id, CLOCK_MONOTONIC and wall clock at the process's first socket,
# sockets replaced since). Two of one boot are ordered by the monotonic clock, which never steps back within a boot;
# of two boots (the host restarted) by the wall clock; within a process, by the count.
ROUTE_SEP = "\x1f"


def incarnation(boot_id: str, mono_ns: int, wall_ns: int, n: int) -> tuple:
    return (str(boot_id), int(mono_ns), int(wall_ns), int(n))


def route_id(name: str, inc: tuple) -> str:
    return ROUTE_SEP.join((name, *map(str, inc)))


def route_of(ident: str):
    """(name, incarnation), or (ident, None) for a bare name (a worker of the parent version: service._reroute)."""
    parts = ident.split(ROUTE_SEP)
    if len(parts) != 5:
        return ident, None
    return parts[0], incarnation(*parts[1:])


def newer(a: tuple, b: tuple) -> bool:
    """Incarnation ``a`` came after ``b``."""
    if a[0] == b[0]:
        return (a[1], a[3]) > (b[1], b[3])
    return (a[2], a[3]) > (b[2], b[3])


def encode(msg: dict) -> bytes:
    return msgpack.packb(msg, use_bin_type=True)


def decode(raw: bytes) -> dict:
    return msgpack.unpackb(raw, raw=False, strict_map_key=False)


def pack(arr, dtype=np.int64) -> bytes:
    """Little-endian raw bytes of an integer array."""
    return np.ascontiguousarray(np.asarray(arr, dtype=dtype)).astype(np.dtype(dtype).newbyteorder("<"),
                                                                       copy=False).tobytes()


def unpack(raw: Optional[bytes], dtype=np.int64) -> np.ndarray:
    if raw is None:
        return np.empty(0, dtype)
    return np.frombuffer(raw, dtype=np.dtype(dtype).newbyteorder("<")).astype(dtype, copy=False)


def global_slot(arena: int, slot) -> np.ndarray:
    return (np.int64(arena) << ARENA_SHIFT) | np.asarray(slot, np.int64)


def split_global_slot(g) -> tuple:
    g = np.asarray(g, np.int64)
    return g >> ARENA_SHIFT, g & ARENA_MASK


# --------------------------------------------------------------------------------------------- chain keys
_M64 = (1 << 64) - 1


def _inv64(a: int) -> int:
    """Inverse of an odd number modulo 2^64 (Newton)."""
    x = a
    for _ in range(6):
        x = (x * (2 - a * x)) & _M64
    assert (a * x) & _M64 == 1
    return x


def _mix(x: np.ndarray) -> np.ndarray:
    """splitmix64 finaliser: a bijection on uint64 with full avalanche."""
    x = x.copy()
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return x


class _Lane:
    def __init__(self, seed: int, tpb: int):
        rng = np.random.Generator(np.random.PCG64(seed))
        self.m = (rng.integers(0, 2**63, size=tpb, dtype=np.uint64) << np.uint64(1)) | np.uint64(1)
        r = int(rng.integers(0, 2**62)) * 2 + 1
        self.r = np.uint64(r)
        self.rinv = np.uint64(_inv64(r))
        self.c = np.uint64(int(rng.integers(0, 2**63)) | 1)
        self._pow = np.empty(0, np.uint64)
        self._ipow = np.empty(0, np.uint64)

    def powers(self, n: int):
        if self._pow.size < n:
            m = max(n, 2 * self._pow.size, 1024)
            with np.errstate(over="ignore"):
                self._pow = np.cumprod(np.full(m, self.r, np.uint64)) * self.rinv  # r^0 .. r^(m-1)
                self._ipow = np.cumprod(np.full(m, self.rinv, np.uint64)) * self.r
        return self._pow[:n], self._ipow[:n]


_LANES: Dict[int, tuple] = {}


def _lanes(tpb: int):
    lanes = _LANES.get(tpb)
    if lanes is None:
        lanes = (_Lane(0xA7121A0 + tpb, tpb), _Lane(0x5EED0F1 + 7 * tpb, tpb))
        _LANES[tpb] = lanes
    return lanes


def _salt64(salt: Optional[bytes], lane: int) -> np.uint64:
    if not salt:
        return np.uint64(0x9E3779B97F4A7C15 + lane)
    import hashlib

    return np.uint64(int.from_bytes(hashlib.blake2b(salt, digest_size=8, person=b"atrium%d" % lane).digest(), "little"))


@dataclass(frozen=True)
class Reuse:
    """A request's reuse identity besides its token ids, where it has more than a salt: what an adapter passes as
    ``chain_keys``'s ``salt`` then. ``salt``: the reuse scope (LoRA id, cache salt), as a plain salt. ``extra``: the
    engine's extra keys, the prompt's spans whose token ids do not say what they hold (multimodal placeholders), each
    ``(start, length, digest, offset)``: prompt tokens [start, start + length) stand for tokens [offset, offset +
    length) of the item whose content hash is ``digest`` (bytes). An item split by text is several spans."""
    salt: Optional[bytes] = None
    extra: tuple = ()


_EXTRA_TAG = np.uint64(1 << 63)  # (set on every extra-key token: a token id never has it)


def _with_extra(flat: np.ndarray, extra) -> None:
    """Each token of ``flat`` (uint64 token ids) inside a span of ``extra`` becomes an identity of (the item's digest,
    its position in the item), tagged so that it equals no token id."""
    import hashlib

    with np.errstate(over="ignore"):
        for start, length, digest, offset in extra:
            a, b = max(0, int(start)), min(flat.size, int(start) + int(length))
            if a >= b:
                continue
            d = int.from_bytes(hashlib.blake2b(bytes(digest), digest_size=8, person=b"atrium-xk").digest(), "little")
            pos = np.arange(int(offset) + a - int(start), int(offset) + b - int(start), dtype=np.uint64)
            flat[a:b] = _mix(pos * np.uint64(0x9E3779B97F4A7C15) ^ np.uint64(d)) | _EXTRA_TAG


def claim_blocks(prompt_len: int, tpb: int) -> int:
    return prompt_len // tpb  # (a prompt's blocks its gen claims, its PREFILL "k"; 0: none, it ends at CTX_FREE)


def chain_keys(tokens: Sequence[int], tokens_per_block: int, num_blocks: int, salt=None) -> bytes:
    """Keys of blocks [0, num_blocks) of ``tokens`` as one bytes blob of ``num_blocks * KEY_BYTES``.

    Key i depends on exactly tokens [0, (i + 1) * tokens_per_block) and ``salt`` (reuse scope: LoRA id, cache salt).
    ``salt`` may be a ``Reuse``: its extra keys replace the identity of the tokens their spans cover, so two prompts
    whose token ids are equal but whose items differ part at the first block an item touches (the blocks before it
    stay shared). Without extra keys the keys are those of the token ids alone.
    """
    extra = ()
    if isinstance(salt, Reuse):
        salt, extra = salt.salt, salt.extra
    tpb = int(tokens_per_block)
    n = int(num_blocks)
    if n <= 0:
        return b""
    t = np.asarray(tokens[: n * tpb], dtype=np.int64)
    if t.size < n * tpb:
        raise ValueError(f"{t.size} tokens cannot make {n} blocks of {tpb}")
    blocks = t.reshape(n, tpb).astype(np.uint64)
    if extra:
        _with_extra(blocks.reshape(-1), extra)
    out = np.empty((n, 2), np.uint64)
    pos = np.arange(n, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for li, lane in enumerate(_lanes(tpb)):
            g = _mix((blocks * lane.m[None, :]).sum(axis=1, dtype=np.uint64) ^ (lane.c * np.uint64(li + 1)))
            pw, ipw = lane.powers(n)
            # P_i = salt * r^(i+1) + sum_{j<=i} g_j r^(i-j)  (mod 2^64), as r^i * cumsum(g_j r^-j)
            acc = np.cumsum(g * ipw, dtype=np.uint64) * pw + _salt64(salt, li) * pw * lane.r
            out[:, li] = _mix(acc ^ (pos * lane.c))
    return out.astype("<u8", copy=False).tobytes()


def key_list(blob: bytes) -> list:
    """The keys of a blob as a list of bytes objects (the directory's dict keys). numpy's fixed-width bytes drop
    trailing NUL bytes, which keeps distinct keys distinct (all keys have the same width); every key of the
    deployment goes through this function, so the form is the same everywhere. Untracked (core.types.gc_untrack): a
    request's ~2,000 keys were otherwise walked by each young collection they lived through, most of every pause."""
    keys = np.frombuffer(blob, dtype=f"S{KEY_BYTES}").tolist()
    gc_untrack(keys)
    return keys


class SlotList:
    """A per-block slot list backed by an int64 array: what the directory keeps on a copy. The core only slices and
    concatenates slot lists (``slots[i:j]``, ``x + y``), so an array-backed list keeps every call O(1) in Python
    operations instead of O(blocks); -1 marks a block whose page is not known yet.

    ``e``: per block, the service's label of the export epoch its bytes were reported under (``service.epochs``; -1:
    none), or None (no block has one: validated reads off, or an owner that does not export with an epoch). It
    follows the slots through every slice and concatenation; equality compares the slots only."""

    __slots__ = ("a", "e")

    def __init__(self, a, e=None):
        self.a = np.asarray(a, np.int64)
        self.e = None if e is None else np.asarray(e, np.int64)

    def __getitem__(self, k):
        r = self.a[k]
        if isinstance(k, slice):
            return SlotList(r, None if self.e is None else self.e[k])
        return int(r)

    def __add__(self, other):
        o = other.a if isinstance(other, SlotList) else np.asarray(other, np.int64)
        oe = other.e if isinstance(other, SlotList) else None
        if self.e is None and oe is None:
            return SlotList(np.concatenate([self.a, o]))
        return SlotList(np.concatenate([self.a, o]),
                        np.concatenate([self.e if self.e is not None else np.full(self.a.size, -1, np.int64),
                                        oe if oe is not None else np.full(o.size, -1, np.int64)]))

    def __len__(self):
        return int(self.a.size)

    def __iter__(self):
        return iter(self.a.tolist())

    def __array__(self, dtype=None, copy=None):
        return self.a if dtype is None else self.a.astype(dtype)

    def __eq__(self, other):
        return np.array_equal(self.a, np.asarray(other, np.int64))

    def __hash__(self):
        return id(self)

    def __repr__(self):
        return f"SlotList({self.a.tolist()[:8]}{'...' if self.a.size > 8 else ''})"


def trace_pick(keys: bytes, every: int) -> bool:
    """Key tracing (TRTLLM_ATRIUM_TRACE_KEYS on the ranks, ATRIUM_TRACE_KEYS on the service): one conversation in
    ``every``, picked by the key of block min(n - 1, 64) (past a shared system prompt, stable across the conversation's
    turns), the same choice in every process."""
    n = len(keys) // KEY_BYTES
    if not every or n <= 0:
        return False
    j = min(n - 1, 64)
    return keys[j * KEY_BYTES] % int(every) == 0


def trace_keys(keys: bytes) -> str:
    """First 4 block keys and the pick key, short hex (key tracing)."""
    n = len(keys) // KEY_BYTES
    head = " ".join(keys[i * KEY_BYTES:(i * KEY_BYTES) + 4].hex() for i in range(min(4, n)))
    j = min(n - 1, 64)
    return f"k {n} [{head}] k{j} {keys[j * KEY_BYTES:j * KEY_BYTES + 4].hex() if n else '-'}"
