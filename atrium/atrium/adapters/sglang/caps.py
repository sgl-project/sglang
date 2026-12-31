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
"""What an SGLang worker may depend on about its server, read from the engine at start-up; the engine facts its hello
declares; which of the adapter's opt-in switches engage on it.

The capability record is where behaviour forks by class: code asks it, never a layout's or a deployment's name. The
engine's parallel configuration (SGLang's ``get_parallel()``: ``pp_rank``, ``pp_size``, ``attn_dp_rank``,
``attn_dp_size``) is read here and nowhere else in the adapter. An opt-in switch
engages only where the capabilities it needs hold (``SWITCHES``); elsewhere it stays idle or explicitly refuses
startup, as export epochs do on pipeline servers without the landing thread. Atrium assumes a correctly configured
engine and launcher; nothing here guards against a wrong configuration.
"""

import dataclasses
from typing import Callable, List, Mapping, Optional, Tuple

from atrium.service import protocol as P

from .settings import (ConnectorSettings, DecodeSettings, DemotionSettings, ExecutorSettings, MoverSettings,
                       PrefillSettings, RankSettings)

__all__ = ["CAP_GROUPED_REGIONS", "CLASSES", "CLASS_TITLES", "Capabilities", "FACTS", "LONG_QUEUE_S", "Place", "SLICES", "Switch", "SWITCHES",
           "HeadPartition", "decides_alone", "engaged", "facts", "hello_capabilities", "loader_heads", "pipeline",
           "read", "require_epoch_reader", "require_owner_reader", "require_native_post", "require_tier_pick", "summary", "context_group",
           "tier_on"]


@dataclasses.dataclass(frozen=True)
class Capabilities:
    #: ctx | gen: the engine's server kind (a PD prefill or decode server)
    role: str
    #: instance: every process of the server runs every request (the pipeline stages of a prefill server); fetch:
    #: attention DP, the engine picks the decode rank when it takes the request; arrival: one GPU per server
    binding: str
    #: stage: each process holds its pipeline stage's layers, a part of every block (a group of the service's instance
    #: machinery); all: each process holds every layer
    layers: str
    #: the GPUs of this process's server
    server_gpus: int
    #: the pipeline stages of the server (1: none)
    stages: int = 1

    @property
    def group(self) -> bool:
        """A member of a group whose processes each hold a part of every block: its hello names the group
        (``instance``) and the whole block's bytes (``kv_logical``); only member 0 admits, reports prefills and frees,
        and every member reports its own landings."""
        return self.layers == "stage" and self.stages > 1

    @property
    def head_slices(self) -> bool:
        """Attention-TP members (context or decode); their controller is separate from a pipeline group."""
        return self.layers == "heads"

    @property
    def gen_instance(self) -> bool:
        """An attention-TP decode member: the members hold one whole KV together, so only member 0 (the instance
        leader) sends CLAIM, GEN_DONE and FREE for it."""
        return self.role == "gen" and self.layers == "heads"

    def record(self) -> dict:
        """The fields, for the start-up log and the hello (informational keys of its ``capabilities``)."""
        return {"role": self.role, "binding": self.binding, "layers": self.layers, "server_gpus": self.server_gpus,
                "stages": self.stages}


@dataclasses.dataclass(frozen=True)
class Place:
    """Where this process sits in its server (not part of the class: every process of a class has its own)."""

    #: its pipeline stage (0: the leader, the directory's location of the server)
    stage: int
    #: its index for its name: the stage (ctx), the attention-DP rank or the GPU (gen)
    index: int


@dataclasses.dataclass(frozen=True)
class HeadPartition:
    """The KV loader's retained group and partition, not a split inferred from the model's head count."""

    rank: int
    members: int
    heads: int
    replicas: int

    @property
    def interval(self) -> Tuple[int, int]:
        first = self.rank // self.replicas * self.heads
        return first, first + self.heads


def loader_heads(projection) -> HeadPartition:
    """QKV loaders retain either a separate KV group or their linear group, plus local heads and replicas."""
    if hasattr(projection, "kv_tp_group"):
        group = projection.kv_tp_group
    elif hasattr(projection, "tp_group"):
        group = projection.tp_group
    else:
        raise ValueError("the KV loader does not expose its retained group")
    rank, members = (0, 1) if group is None else (int(group.rank_in_group), int(group.world_size))
    heads, replicas = int(projection.num_kv_heads), int(projection.num_kv_head_replicas)
    if not (0 <= rank < members and heads > 0 and 0 < replicas <= members and members % replicas == 0):
        raise ValueError("the KV loader's head partition is invalid")
    return HeadPartition(rank, members, heads, replicas)


def context_group(par):
    """The engine's retained attention group, for the opt-in member control channel."""
    return par.attn_tp_group


#: the record of each class this adapter serves, as the reference deployments' processes report it: S1 a PP4 prefill
#: server (one GPU per stage), S2 an attention-DP decode server of 16 ranks, S3 attention-TP context members, S4
#: attention-TP decode members (one instance of 8, ``ATRIUM_SGL_TP_GEN``).
CLASSES = {
    "S1": Capabilities("ctx", "instance", "stage", 4, 4),
    "S2": Capabilities("gen", "fetch", "all", 16),
    "S3": Capabilities("ctx", "instance", "heads", 8),
    "S4": Capabilities("gen", "instance", "heads", 8),
}
#: each class's name in the coverage matrix and the docs
CLASS_TITLES = {"S1": "SGLang PP4 ctx", "S2": "SGLang DEP16 gen", "S3": "SGLang TP8 ctx members",
                "S4": "SGLang TP8 gen members"}


executor_requested = ConnectorSettings.executor_requested


def executor_replay(replay) -> bool:
    """Only the executor's active replay sends decisions before each follower schedules."""
    return bool(getattr(replay, "ex", False) and getattr(replay, "replay", False))


def decides_alone(cache) -> bool:
    """No other rank shares the decisions of this prefill process's radix cache (``cache``: SGLang's tree cache):
    its attention TP and CP groups are of one rank and its TP world too, so the reductions of SGLang's
    ``_all_reduce_attn_groups`` are no-ops and the restorable prefix needs no agreement (S1: attention TP 1 per
    stage). Read here, as every other part of the parallel configuration."""
    for group in (cache.attn_cp_group, cache.attn_tp_group):
        if group is not None:
            import torch

            if torch.distributed.get_world_size(group=group) > 1:
                return False
    return cache.tp_world_size <= 1


def pipeline(par) -> Tuple[int, int]:
    """(stage, stages) of the process whose parallel context is ``par`` (SGLang's ``get_parallel()``)."""
    return int(getattr(par, "pp_rank", 0) or 0), max(1, int(getattr(par, "pp_size", 1) or 1))


def read(par, role: str, device: int) -> Tuple[Capabilities, Place]:
    """The capabilities of the server a process of ``role`` (ctx | gen) runs in, and its place there, from its parallel
    context ``par`` and its GPU (``device``, the CUDA ordinal: a decode rank's name without attention DP)."""
    stage, stages = pipeline(par)
    dp = max(1, int(getattr(par, "attn_dp_size", 1) or 1))
    if role == "ctx":
        if PrefillSettings.read("tp_ctx"):
            members = max(1, int(getattr(par, "attn_tp_size", 1) or 1))
            if members > 1:
                if stages != 1 or dp != 1 or int(getattr(par, "attn_cp_size", 1) or 1) != 1:
                    raise ValueError("attention-TP context members require one pipeline, data and context partition")
                return Capabilities("ctx", "instance", "heads", members), Place(0, int(par.attn_tp_rank))
        caps = Capabilities("ctx", "instance" if stages > 1 else "arrival", "stage" if stages > 1 else "all", stages,
                            stages)
        return caps, Place(stage, stage)
    if ConnectorSettings.read("tp_gen"):
        members = max(1, int(getattr(par, "attn_tp_size", 1) or 1))
        if members > 1:
            if stages != 1 or dp != 1 or int(getattr(par, "attn_cp_size", 1) or 1) != 1:
                raise ValueError("attention-TP decode members require one pipeline, data and context partition")
            return Capabilities("gen", "instance", "heads", members), Place(0, int(par.attn_tp_rank))
    rank = int(getattr(par, "attn_dp_rank", 0) or 0)
    return Capabilities("gen", "fetch" if dp > 1 else "arrival", "all", dp), Place(0, rank if dp > 1 else int(device))


#: the longest a prefill request waits in SGLang's queue for the service (seconds; the fact long_queues): the leases of
#: its plan's sources are renewed until its LANDED, its CTX_FREE, the rank's loss, or this long. Every request ends with
#: one of those messages (an abort included) and a lost rank ends them all, so the bound only ends a lease that no
#: message would: generous, an hour, against queues of minutes under overload
LONG_QUEUE_S = 3600.0
#: the engine facts each role's hello declares (atrium.service.protocol CAP_*):
#: - a prefill server: its GPU's copies are its own requests' working copies (it exports no pool, and what it keeps
#:   of finished prompts sits in its own radix tree: private_copies; the service's ctx_private_copies follows it); it
#:   handles PLAN void and PLAN replace before stage 0 takes the plan (plan_void, plan_replace), and answers whether
#:   it let a voided plan go (plan_void_ack); its requests wait in
#:   SGLang's queue for as long as the queue is, longer than the lease time-out under load (long_queues, in seconds);
#:   with ``ATRIUM_SGL_P_GRANT_AT_PICK`` a whole-head one without a window group admits a request only once its
#:   scheduler picked it into a batch (admit_at_pick: under any schedule policy, its ADVICE ordering the queue);
#: - a decode rank writes its own host arena with its copy engine and a host daemon's over its NIC, one arena per
#:   demotion, and reads or writes no other rank's arena (own_arena_only); SGLang retracts a running request when the
#:   decode pool runs out, freeing its pages on its own (retracts), except those a plan reads under a pin it answers
#:   (ORDERS pin: read_pins; with export epochs none: such a read is checked after it, under the request's hold);
#: - both: their movers address a host arena as one region per KV buffer (arena_regions), and a rank that degraded
#:   comes back as another process, which ignores a READY meant for the one it was (ready_boot) and reports the moves
#:   the one it was ran (moves_survive_degrade: DONE "ended" with that process's boot once their transfers ended; a
#:   prefill server runs none); their movers honour READY's mirrored host-daemon buffer regions (host_mirror);
#: - a decode rank names each landing's claim by a claim id of its own (claim_id, #70); its keeper holds the pages of
#:   the copies the directory lists there away from SGLang's allocator until a drop order (holds_pages), unless
#:   ``ATRIUM_D_YIELD`` is engaged (its allocator takes them back itself).
FACTS = {
    "ctx": {P.CAP_PRIVATE_COPIES: True, P.CAP_PLAN_VOID: True, P.CAP_PLAN_VOID_ACK: True, P.CAP_PLAN_REPLACE: True,
            P.CAP_LONG_QUEUES: LONG_QUEUE_S, P.CAP_READY_BOOT: True, P.CAP_ARENA_REGIONS: True,
            P.CAP_MOVES_SURVIVE: True, P.CAP_HOST_MIRROR: True},
    "gen": {P.CAP_OWN_ARENA: True, P.CAP_RETRACTS: True, P.CAP_READ_PINS: True, P.CAP_ARENA_REGIONS: True,
            P.CAP_READY_BOOT: True, P.CAP_MOVES_SURVIVE: True, P.CAP_HOST_MIRROR: True, P.CAP_CLAIM_ID: True,
            P.CAP_HOLDS_PAGES: True},
}
#: the rank's KV buffers belong to two layer groups, full attention and a sliding window, each with its own page ids,
#: page bytes and slots; declared with ``ATRIUM_SGL_GROUPED_REGIONS`` on and a window pool,
#: only beside CAP_ARENA_REGIONS (a decode rank, a whole-head prefill rank; never a head-sliced ctx member)
CAP_GROUPED_REGIONS = P.CAP_GROUPED_REGIONS
#: what a member of a group holds of every block (the engine fact CAP_SLICES): a pipeline stage holds the layers of
#: its stage (SLICES_LAYERS), the same declaration on every stage of the server
SLICES = (P.CAP_SLICES, P.SLICES_LAYERS)


def facts(caps: Capabilities) -> dict:
    """The engine facts a process of these capabilities declares: {CAP_* name: its value} (FACTS), and a group
    member's slices."""
    out = dict(FACTS[caps.role])
    if caps.head_slices and caps.role == "ctx":
        out[P.CAP_SLICES] = P.SLICES_HEADS
        out.pop(P.CAP_ARENA_REGIONS)
        out.pop(P.CAP_HOST_MIRROR)
    elif caps.group:
        out[SLICES[0]] = SLICES[1]
    return out


def require_epoch_reader(stages: int, env: Optional[Mapping[str, str]] = None) -> None:
    """A pipeline stage checks its reads under export epochs per request, on its own and with no wait (the landing
    thread's groups: ``exportepoch.ReadChecks``); a batch's verdict waited for at its finish is a server's without
    stages only. ``env``: the environment read (default the process's)."""
    if stages != 1 and not PrefillSettings.read("land_thread", env):
        raise ValueError(f"{ConnectorSettings.variable('export_epoch')} requires a server without pipeline stages "
                         "(SGLang has no consistent pipeline load-failure verdict for a batch), or "
                         f"{PrefillSettings.variable('land_thread')} on its stages (each checks its own requests' "
                         "reads)")


def require_owner_reader(stages: int) -> None:
    if stages != 1:
        raise ValueError(f"{RankSettings.variable('owner_boot')} requires a server without pipeline stages: "
                         "SGLang has no consistent pipeline load-failure verdict")


def require_native_post(tier: bool, *, chain=False, pick=False) -> None:
    if tier and not (chain and pick):
        raise ValueError(f"{PrefillSettings.variable('tier')}=1 with {PrefillSettings.variable('native_post')}=1: "
                         "requires the chain tier and GRANT_AT_PICK=1")


def require_tier_pick(tier: bool, *, chain=False, native=False) -> None:
    if tier and not (chain and native):
        raise ValueError(f"{PrefillSettings.variable('tier')}=1 with {PrefillSettings.variable('grant_at_pick')}=1: "
                         "requires the chain tier and NATIVE_POST=1 (no Python-posted tier pick)")


def hello_capabilities(caps: Capabilities, *, export_epoch: bool = False, owner_boot: bool = False,
                       grouped: bool = False, ascending: bool = False, at_pick: bool = False, tier: bool = False,
                       tier_fetch: bool = False, tier_grant: bool = False, tier_chain: bool = False,
                       hit_prefix: bool = False, slot_gens: bool = False, d_yield: bool = False) -> dict:
    """The hello's ``capabilities``: the engine facts, and the record (informational keys, none of them a fact);
    ``grouped``: a rank whose KV buffers belong to two layer groups (CAP_GROUPED_REGIONS); ``ascending``
    (``ATRIUM_SGL_ASCENDING_SLOTS``): a head-sliced ctx member, whose own arena is not mirrored, asks for its host slots
    in SGLang's page order (CAP_ASCENDING_SLOTS); ``tier`` (``tier_on``): CAP_CTX_TIER instead of CAP_PRIVATE_COPIES;
    ``tier_fetch`` (``ATRIUM_SGL_P_TIER_PEERS`` with the tier): CAP_TIER_FETCH; ``tier_grant``
    (``ATRIUM_SGL_P_TIER_GRANT`` with the tier): CAP_TIER_GRANT; ``at_pick``
    (``ATRIUM_SGL_P_GRANT_AT_PICK``, its rank's word): CAP_ADMIT_AT_PICK; ``hit_prefix`` (``ATRIUM_SGL_HIT_PREFIX``,
    its rank's word): a whole-head ctx rank frees a request's hit pages after its forward (CAP_PREFIX_RELEASE), a
    decode rank of its own location lands them from their source (CAP_GEN_PREFIX_LANDING); ``slot_gens``
    (``ATRIUM_SGL_READ_AT_PICK``, its rank's word): CAP_SLOT_GENS, and CAP_PAGE_TOKENS on a ctx rank and, with
    ``ATRIUM_D_LAND_ADOPT``, on a decode rank; ``d_yield`` (``ATRIUM_D_YIELD`` engaged, its rank's word): no
    CAP_HOLDS_PAGES (its allocator takes held pages back itself)."""
    out = {**caps.record(), **facts(caps)}
    if d_yield:
        out.pop(P.CAP_HOLDS_PAGES, None)
    if hit_prefix and HIT_PREFIX[0](caps) and not grouped:
        out[HIT_PREFIX[1][caps.role]] = True
    if tier and _ctx(caps):
        del out[P.CAP_PRIVATE_COPIES]
        out[P.CAP_CTX_TIER] = True
        if tier_fetch:
            out[P.CAP_TIER_FETCH] = True
        if tier_grant or tier_chain:
            out[P.CAP_TIER_GRANT] = True
        if tier_chain:
            out[P.CAP_TIER_CHAIN] = True
    if at_pick and caps.role == "ctx" and not caps.head_slices and not grouped:
        out[P.CAP_ADMIT_AT_PICK] = True
    if grouped and P.CAP_ARENA_REGIONS in out:  # (regions by KV buffer: a head-sliced ctx member declares neither)
        out[CAP_GROUPED_REGIONS] = True
    if ascending and caps.head_slices and caps.role == "ctx":
        out[P.CAP_ASCENDING_SLOTS] = True
    if slot_gens:
        out[P.CAP_SLOT_GENS] = True
    if caps.role == "gen" and not caps.gen_instance and DecodeSettings.read("room_edge"):  # (its READY: gen_low)
        out[P.CAP_ROOM_EDGE] = True
    if slot_gens and (caps.role == "ctx" or DecodeSettings.read("land_adopt")):
        # (a ctx's native check reads a gen load's page words, nativechecks.gen_words; with ATRIUM_D_LAND_ADOPT a
        # decode rank's landing check does, genland._epochs_hold: a take-over moves hold slots, no page's bytes)
        out[P.CAP_PAGE_TOKENS] = True
    if owner_boot:
        require_owner_reader(caps.stages)
        out[P.CAP_OWNER_BOOT] = True
    if export_epoch and (caps.stages == 1 or PrefillSettings.read("land_thread")):
        out[P.CAP_EXPORT_EPOCH] = 1
        out[P.CAP_HOLD_SLOTS] = 1  # (its reader checks granted hold slots: exportepoch.EpochReader, ReadChecks)
        if caps.role == "gen" and not caps.gen_instance and not ConnectorSettings.read("d_read_pins"):
            out.pop(P.CAP_READ_PINS)  # (its running requests' pages are read under their holds, checked after the read)
    return out


@dataclasses.dataclass(frozen=True)
class Switch:
    #: the variable, as an operator writes it
    name: str
    #: whether the consumer's settings parser turns it on
    on: Callable[[Mapping[str, str]], bool]
    #: whether it engages on a server with these capabilities
    engages: Callable[[Capabilities], bool]
    #: what it needs, for the log line of a server it stays idle on
    needs: str
    #: what else it needs of the same environment (None: nothing)
    also: Optional[Callable[[Capabilities, Mapping[str, str]], bool]] = None


def _ctx(c: Capabilities) -> bool:
    return c.role == "ctx" and not c.head_slices


def _gen(c: Capabilities) -> bool:
    return c.role == "gen"


#: who takes part in the hit prefix from its source (``ATRIUM_SGL_HIT_PREFIX``), and what each role declares
HIT_PREFIX = (lambda c: _ctx(c) or _gen(c) and not c.gen_instance,
              {"ctx": P.CAP_PREFIX_RELEASE, "gen": P.CAP_GEN_PREFIX_LANDING})


def _land_adopt_also(c: Capabilities, env: Mapping[str, str]) -> bool:
    """What ATRIUM_D_LAND_ADOPT (and so ATRIUM_D_LAND_LEND) needs of the environment."""
    return (DecodeSettings.read("local_room", env) and ConnectorSettings.read("export_epoch", env)
            and RankSettings.read("read_at_pick", env) and RankSettings.read("hit_prefix", env)
            and not DecodeSettings.read("yield", env))


#: what ATRIUM_SGL_RANK_READY_REMATCH needs; the record does not hold the parenthesised parts, so the executor's
#: replay hook reads them and leaves the switch idle there too (ppreplay.after_init)
RANK_READY_NEEDS = ("the pipeline prefill executor with grants at pick (no window group) and stage-local fast prefix "
                    "matching (one attention rank per stage), without the prefill-HBM tier")


def require_chain_reads(par) -> None:
    """The chain retry consensus currently covers whole-head pipeline members only."""
    if any(int(getattr(par, name, 1) or 1) != 1 for name in ("attn_tp_size", "attn_cp_size")):
        raise ValueError(f"{PrefillSettings.variable('tier_chain')} requires whole-head stages (attention TP=1, CP=1)")


def tier_on(c: Capabilities, env=None) -> bool:
    """``ATRIUM_SGL_P_TIER`` engages here: its HBM is the last tier of the host blocks it pulls (ptier.py)."""
    return _ctx(c) and PrefillSettings.read("tier", env)


def chain_tier(c: Capabilities, env=None) -> bool:
    """``tier_on`` with ``ATRIUM_SGL_P_TIER_CHAIN``: pulls land in the stage's own pages (ptierchain.py)."""
    return tier_on(c, env) and PrefillSettings.read("tier_chain", env)


#: every opt-in switch of the adapter (each off by default). A launcher sets one
#: environment for every process: unsupported pipeline epoch readers refuse startup; other switches stay idle.
SWITCHES = (
    Switch(RankSettings.variable("owner_boot"), on=lambda env: RankSettings.read("owner_boot", env),
           engages=lambda c: c.stages == 1, needs="a server without pipeline stages"),
    Switch(ConnectorSettings.variable("export_epoch"), on=lambda env: ConnectorSettings.read("export_epoch", env),
           engages=lambda c: not c.head_slices,
           also=lambda c, env: c.stages == 1 or PrefillSettings.read("land_thread", env),
           needs="a server without pipeline stages (or its stages with ATRIUM_SGL_P_LAND_THREAD) or head-sliced "
                 "context members"),
    Switch(PrefillSettings.variable("tp_ctx"), on=lambda env: PrefillSettings.read("tp_ctx", env),
           engages=lambda c: c.head_slices, needs="attention-TP context members"),
    Switch(PrefillSettings.variable("ascending_slots"), on=lambda env: PrefillSettings.read("ascending_slots", env),
           engages=lambda c: c.head_slices and c.role == "ctx",
           needs="attention-TP context members (their own host arenas are not mirrored)"),
    Switch(RankSettings.variable("hit_prefix"), on=lambda env: RankSettings.read("hit_prefix", env),
           engages=HIT_PREFIX[0],
           needs="a prefill server of whole-head ranks or a decode rank of its own location, each with SGLang's "
                 "SGLANG_DISAGG_HIT_PREFIX_FROM_SOURCE and a pool of one layer group (a decode rank declares only "
                 "once SGLang took its lander)"),
    Switch(ConnectorSettings.variable("tp_gen"), on=lambda env: ConnectorSettings.read("tp_gen", env),
           engages=lambda c: c.gen_instance, needs="attention-TP decode members"),
    Switch(ConnectorSettings.variable("d_read_pins"), on=lambda env: ConnectorSettings.read("d_read_pins", env),
           engages=lambda c: _gen(c) and not c.gen_instance,
           needs="a decode rank of its own location (under export epochs it still answers read pins: the A/B arm)"),
    Switch(DecodeSettings.variable("yield"), on=lambda env: DecodeSettings.read("yield", env),
           engages=lambda c: _gen(c) and not c.gen_instance,
           also=lambda c, env: ConnectorSettings.read("export_epoch", env),
           needs="a decode rank of its own location under ATRIUM_SGL_EXPORT_EPOCH=1 (and an SGLang allocator that "
                 "takes the cache: SGLANG_ENABLE_DISAGG_DECODE_YIELD=1)"),
    Switch(DecodeSettings.variable("yield_admit_wait"), on=lambda env: DecodeSettings.read("yield_admit_wait", env),
           engages=lambda c: _gen(c) and not c.gen_instance,
           also=lambda c, env: DecodeSettings.read("yield", env) and ConnectorSettings.read("export_epoch", env),
           needs="a decode rank of its own location with ATRIUM_D_YIELD on (and an SGLang whose admission reclaims with "
                 "admission=True)"),
    Switch(DecodeSettings.variable("yield_read_end"), on=lambda env: DecodeSettings.read("yield_read_end", env),
           engages=lambda c: _gen(c) and not c.gen_instance,
           also=lambda c, env: (DecodeSettings.read("yield", env) and DecodeSettings.read("yield_admit_wait", env)
                                and ConnectorSettings.read("export_epoch", env)),
           needs="a decode rank of its own location with ATRIUM_D_YIELD and ATRIUM_D_YIELD_ADMIT_WAIT on"),
    Switch(DecodeSettings.variable("local_room"), on=lambda env: DecodeSettings.read("local_room", env),
           engages=lambda c: _gen(c) and not c.gen_instance,
           also=lambda c, env: ConnectorSettings.read("export_epoch", env) and not DecodeSettings.read("yield", env),
           needs="a decode rank of its own location under ATRIUM_SGL_EXPORT_EPOCH=1 with ATRIUM_D_YIELD off (and the "
                 "service's gen_flip_ready, which offers its secondary copies)"),
    Switch(DecodeSettings.variable("land_adopt"), on=lambda env: DecodeSettings.read("land_adopt", env),
           engages=lambda c: _gen(c) and not c.gen_instance,
           also=_land_adopt_also,
           needs="a decode rank of its own location that lands hit prefixes (ATRIUM_SGL_HIT_PREFIX) with "
                 "ATRIUM_D_LOCAL_ROOM on (export epochs, ATRIUM_D_YIELD off) and page words (ATRIUM_SGL_READ_AT_PICK)"),
    Switch(DecodeSettings.variable("land_lend"), on=lambda env: DecodeSettings.read("land_lend", env),
           engages=lambda c: _gen(c) and not c.gen_instance,
           also=lambda c, env: DecodeSettings.read("land_adopt", env) and _land_adopt_also(c, env),
           needs="an engaged ATRIUM_D_LAND_ADOPT (a decode rank of its own location with what that needs)"),
    Switch(DecodeSettings.variable("room_edge"), on=lambda env: DecodeSettings.read("room_edge", env),
           engages=lambda c: _gen(c) and not c.gen_instance,
           needs="a decode rank of its own location (it reports its own pool's free pages)"),
    Switch(ConnectorSettings.variable("grouped_regions"), on=lambda env: ConnectorSettings.read("grouped_regions", env),
           engages=lambda c: _gen(c) or _ctx(c),
           needs="a decode rank or a prefill server of whole-head ranks (its full-attention and window pools join as "
                 "two layer groups; a prefill server reads window snapshots back with their FA tail)"),
    Switch(PrefillSettings.variable("retain"), on=lambda env: PrefillSettings.read("retain", env),
           engages=_ctx, needs="a prefill server"),
    Switch(PrefillSettings.variable("land_thread"), on=lambda env: PrefillSettings.read("land_thread", env),
           engages=_ctx, also=lambda c, env: not PrefillSettings.read("retain", env),
           needs="a prefill server of whole-head ranks (its linker's loads) without ATRIUM_SGL_P_RETAIN"),
    Switch(PrefillSettings.variable("native_post"), on=lambda env: PrefillSettings.read("native_post", env),
           engages=_ctx, needs="a prefill server with the native notify poller and ATRIUM_SGL_P_LAND_THREAD=1"),
    Switch(PrefillSettings.variable("grant_early"), on=lambda env: PrefillSettings.read("grant_early", env),
           engages=_ctx,
           also=lambda c, env: PrefillSettings.read("native_post", env) and PrefillSettings.read("grant_at_pick", env),
           needs="native posting with grants at pick"),
    Switch(PrefillSettings.variable("read_ahead"), on=lambda env: PrefillSettings.read("read_ahead", env),
           engages=lambda c: _ctx(c) and c.stages > 1,
           needs="a prefill server with pipeline stages and an SGLang that picks the next micro-batch at the current "
                 "one's launch (pp_pick_ahead)"),
    Switch(
        PrefillSettings.variable("lead_pick_read"), on=lambda env: PrefillSettings.read("lead_pick_read", env),
        engages=lambda c: _ctx(c) and c.stages > 1,
        also=lambda c, env: (chain_tier(c, env) and RankSettings.read("read_at_pick", env)
                             and PrefillSettings.read("native_post", env) and PrefillSettings.read("grant_at_pick", env)
                             and PrefillSettings.read("land_thread", env) and PrefillSettings.read("void_recompute", env)),
        needs="a prefill server with pipeline stages, the chain tier, native posting with grants and reads at the pick "
              "(ATRIUM_SGL_READ_AT_PICK), ATRIUM_SGL_P_LAND_THREAD and ATRIUM_SGL_P_VOID_RECOMPUTE (the service's "
              "lead_pick_reads)"),
    Switch(PrefillSettings.variable("lead_claim_shortfall"),
           on=lambda env: PrefillSettings.read("lead_claim_shortfall", env),
           engages=lambda c: _ctx(c) and c.stages > 1, also=lambda c, env: lead_claim(c, env),
           needs="the lead claim engaged (ATRIUM_SGL_P_LEAD_PICK_READ): stage 0's claim takes only the pages its free "
                 "ones lack"),
    Switch(PrefillSettings.variable("grant_trace"), on=lambda env: PrefillSettings.read("grant_trace", env),
           engages=_ctx,
           also=lambda c, env: PrefillSettings.read("native_post", env) and PrefillSettings.read("grant_at_pick", env),
           needs="native posting with grants at pick"),
    Switch(ExecutorSettings.variable("rank_ready_rematch"),
           on=lambda env: ExecutorSettings.read("rank_ready_rematch", env),
           engages=lambda c: _ctx(c) and c.stages > 1,
           also=lambda c, env: (executor_requested(env) and PrefillSettings.read("fast_match", env)
                                and PrefillSettings.read("grant_at_pick", env)
                                and not PrefillSettings.read("tier", env)),
           needs=RANK_READY_NEEDS),
    Switch(PrefillSettings.variable("tier"), on=lambda env: PrefillSettings.read("tier", env), engages=_ctx,
           needs="a prefill server of whole-head ranks (its HBM parks the host blocks it pulls)"),
    Switch(PrefillSettings.variable("tier_peers"), on=lambda env: PrefillSettings.read("tier_peers", env),
           engages=_ctx, needs="a prefill server of whole-head ranks with the tier (it fetches what others park)"),
    Switch(PrefillSettings.variable("tier_grant"), on=lambda env: PrefillSettings.read("tier_grant", env),
           engages=_ctx, needs="a prefill server of whole-head ranks with the tier (it grants the landings of its pulls)"),
    Switch(PrefillSettings.variable("tier_chain"), on=lambda env: PrefillSettings.read("tier_chain", env),
           engages=_ctx, needs="a prefill server with the tier and landing thread (pulls into its own pages)"),
    Switch(PrefillSettings.variable("tier_sid_words"), on=lambda env: PrefillSettings.read("tier_sid_words", env),
           engages=_ctx,
           also=lambda c, env: (chain_tier(c, env) and PrefillSettings.read("tier_peers", env)
                                and RankSettings.read("read_at_pick", env)
                                and PrefillSettings.read("native_post", env)),
           needs="a prefill server with the chain tier, its export word (ATRIUM_SGL_P_TIER_PEERS) and reads at the "
                 "pick with native posting (each tier page's word holds its SID; the service's tier_sid_words)"),
    Switch(PrefillSettings.variable("tier_host_map"),
           on=lambda env: PrefillSettings.read("tier_host_map", env) != "all", engages=_ctx,
           also=lambda c, env: PrefillSettings.read("tier", env) and PrefillSettings.read("tier_chain", env),
           needs="a prefill server with the chain tier (it maps its node's host daemon arenas)"),
    Switch(PrefillSettings.variable("staged_admit"), on=lambda env: PrefillSettings.read("staged_admit", env),
           engages=_ctx, needs="a prefill server of whole-head ranks (its stage 0 admits)"),
    Switch(PrefillSettings.variable("grant_at_pick"), on=lambda env: PrefillSettings.read("grant_at_pick", env),
           engages=_ctx, needs="a prefill server of whole-head ranks (it admits at its pick; the service's "
                                "lease_at_pick turns it on)"),
    Switch(RankSettings.variable("read_at_pick"), on=lambda env: RankSettings.read("read_at_pick", env),
           engages=lambda c: (_gen(c) and not c.gen_instance) or _ctx(c),
           also=lambda c, env: _gen(c) or (PrefillSettings.read("native_post", env)
                                           and PrefillSettings.read("grant_at_pick", env)
                                           and (not PrefillSettings.read("grant_early", env) or chain_tier(c, env))),
           needs="a decode rank of its own location (it writes host-slot generations), or a prefill server of "
                 "whole-head ranks with native posting and grants at pick, without early grants unless with the "
                 "chain tier (it checks them and reads at its pick what its ADVICE named; the service's "
                 "read_at_pick)"),
    Switch(PrefillSettings.variable("void_recompute"), on=lambda env: PrefillSettings.read("void_recompute", env),
           engages=_ctx,
           also=lambda c, env: PrefillSettings.read("land_thread", env) and not PrefillSettings.read("retain", env),
           needs="a prefill server of whole-head ranks with ATRIUM_SGL_P_LAND_THREAD and without ATRIUM_SGL_P_RETAIN"),
    Switch(PrefillSettings.variable("load_watchdog"), on=lambda env: PrefillSettings.read("load_watchdog", env),
           engages=_ctx, also=lambda c, env: PrefillSettings.read("land_thread", env),
           needs="a prefill server of whole-head ranks with ATRIUM_SGL_P_LAND_THREAD (and an SGLang that keeps a failed "
                 "load's slots until its reads are quiet)"),
    Switch(PrefillSettings.variable("gate_wait_ms"), on=lambda env: PrefillSettings.read("gate_wait_ms", env) > 0,
           engages=_ctx, needs="a prefill server"),
    Switch(PrefillSettings.variable("checksum"), on=lambda env: PrefillSettings.read("checksum", env) > 0,
           engages=_ctx, needs="a prefill server (it reads the KV back)"),
    Switch(MoverSettings.variable("nic_posters"), on=lambda env: MoverSettings.read("nic_posters", env) > 1,
           engages=_ctx, needs="a prefill server (it posts the reads)"),
    Switch(MoverSettings.variable("gather"), on=lambda env: MoverSettings.read("gather", env),
           engages=_gen, needs="a decode rank (it demotes into its own host arena)"),
    Switch(MoverSettings.variable("arena_alloc"), on=lambda env: MoverSettings.read("arena_alloc", env) == "mmap",
           engages=_gen, needs="a decode rank (its own host arena)"),
    Switch(MoverSettings.variable("nic_rails"), on=lambda env: MoverSettings.read("nic_rails", env) >= 2,
           engages=_gen, needs="a decode rank (its pool and arena are read over a second rail)"),
    Switch(MoverSettings.variable("nic_write_agent"), on=lambda env: MoverSettings.read("nic_write_agent", env),
           engages=_gen, needs="a decode rank (it writes host daemons' arenas over the NIC)"),
    Switch(DemotionSettings.variable("nic_demote_overlap"),
           on=lambda env: DemotionSettings.read("nic_demote_overlap", env), engages=_gen,
           needs="a decode rank (it demotes into host daemons' arenas over the NIC)"),
)


def engaged(caps: Capabilities, env: Mapping[str, str], switches=SWITCHES) -> Tuple[List[str], List[str]]:
    """(engaged, idle): the switches that are on and engage on this server, and those that are on but stay idle here
    (each with what it needs). An enabled export epoch refuses a pipeline server without the landing thread. Every
    row is parsed before its role is checked; malformed settings name their variable."""
    on, idle = [], []
    for sw in switches:
        if not sw.on(env):
            continue
        if sw.name == RankSettings.variable("owner_boot"):
            require_owner_reader(caps.stages)
        if sw.name == ConnectorSettings.variable("export_epoch"):
            require_epoch_reader(caps.stages, env)
        if sw.name == PrefillSettings.variable("native_post"):
            require_native_post(PrefillSettings.read("tier", env), chain=PrefillSettings.read("tier_chain", env),
                                pick=PrefillSettings.read("grant_at_pick", env))
        if sw.name == PrefillSettings.variable("grant_at_pick"):
            require_tier_pick(PrefillSettings.read("tier", env), chain=PrefillSettings.read("tier_chain", env),
                              native=PrefillSettings.read("native_post", env))
        if sw.engages(caps) and (sw.also is None or sw.also(caps, env)):
            on.append(sw.name)
        else:
            idle.append(f"{sw.name} (needs {sw.needs})")
    return on, idle


def summary(caps: Capabilities, env: Mapping[str, str]) -> str:
    """One log line: the record, the facts it declares, and the switches on that engage here and that stay idle."""
    on, idle = engaged(caps, env)
    said = ",".join(k if v is True else f"{k}={v}" for k, v in sorted(facts(caps).items()))
    out = (f"role {caps.role}, binding {caps.binding}, layers {caps.layers}, {caps.server_gpus} GPU(s) per server, "
           f"{caps.stages} stage(s); facts {said}")
    if on:
        out += f"; engaged: {', '.join(on)}"
    if idle:
        out += f"; idle here: {', '.join(idle)}"
    return out


def tier_sid_words(c: Capabilities, env=None) -> bool:
    """The SID-words switch engaged with all it needs: the tier's pages carry SID words (ptierchain.py)."""
    sw = next(s for s in SWITCHES if s.name == PrefillSettings.variable("tier_sid_words"))
    return bool(sw.on(env) and sw.engages(c) and sw.also(c, env))


def lead_claim(c: Capabilities, env=None) -> bool:
    """The lead-pick switch engaged with all it needs: every stage's chain core claims at stage 0's (leadclaim.py)."""
    sw = next(s for s in SWITCHES if s.name == PrefillSettings.variable("lead_pick_read"))
    return bool(sw.on(env) and sw.engages(c) and sw.also(c, env))


def lead_claim_shortfall(c: Capabilities, env=None) -> bool:
    """The shortfall switch engaged: stage 0's lead claim takes only the pages its free ones lack (leadclaim.py)."""
    sw = next(s for s in SWITCHES if s.name == PrefillSettings.variable("lead_claim_shortfall"))
    return bool(sw.on(env) and sw.engages(c) and sw.also(c, env))
