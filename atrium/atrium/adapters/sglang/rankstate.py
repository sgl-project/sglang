# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The records of an SGLang rank (``rank.SglRank``): its configuration, a plan and its sources, a drop order, a decode
request's claimed pages, and the id a request has on both sides of the hand-off."""

import dataclasses
import time
from typing import Dict, List, Optional

import numpy as np

from atrium.service import protocol as P

from . import caps as C
from .settings import RankSettings

__all__ = ["AtriumPlan", "DropOrder", "GenRequest", "LOG", "MISS", "PENDING", "READY", "RankConfig", "Source",
           "UNKNOWN", "mask_of", "now", "put_plan", "request_ref", "reuse_salt", "take_plan"]

#: An owner's identity in READY locations and connected memory descriptions.
OWNER_BOOT_FIELD = "boot"
PENDING, READY, MISS, UNKNOWN = 0, 1, 2, 3
LOG = "[ATRIUM_SGL]"


def now() -> float:
    return time.monotonic()


def request_ref(req) -> str:
    """The id a request has on both its prefill server and its decode rank: its bootstrap room. (Each SGLang server
    makes its own ``rid`` unless the client sent one.) Without a room (not a PD request): the rid."""
    room = getattr(req, "bootstrap_room", None)
    return req.rid if room is None else f"room-{room}"


def reuse_salt(cache_salt) -> Optional[bytes]:
    """A request's ``cache_salt`` as ``protocol.chain_keys``'s salt, in the same form as the other engine's (without
    a LoRA id): one salt is one key space on both engines, as SGLang's own tree keeps
    one per salt. No salt (None or empty): None, the keys of the token ids alone."""
    return b"salt:" + str(cache_salt).encode() if cache_salt else None


def take_plan(cells, rid) -> Optional["AtriumPlan"]:
    """The plan the request's one-element cell holds, emptying it; None once taken. One list operation: whichever of the
    scheduler thread's take and the pool thread's void comes first wins, without a lock."""
    try:
        return cells[rid].pop()
    except (KeyError, IndexError):
        return None


def put_plan(cell, plan: "AtriumPlan") -> bool:
    """The pool thread's new sources for a plan still in ``cell``; False once the scheduler took it (one list op)."""
    try:
        cell[0] = plan
        return True
    except IndexError:
        return False


@dataclasses.dataclass
class Source:
    kind: str  # "gpu" (a decode rank's HBM) | "host" (a host arena; src_pages are global slots: arena << 32 | slot)
    loc: int  # directory location id
    peer: Optional[str]  # the participant name owning it (gpu: the decode rank; host: None, see each slot's arena)
    a: int  # first page of the request's prefix it covers
    b: int  # end (exclusive)
    src_pages: np.ndarray  # one per page in [a, b)
    epochs: Optional[Dict[str, dict]] = None  # physical owner -> the identity and epoch granted for these bytes
    owner_boots: dict[str, str] | None = None  # physical owner grants; None: no owner authorization

    handles: dict | None = None  # accepted handles, private to a single-stage reader
    arena_owners: dict | None = None  # accepted host slot indices -> physical owners
    native_payload: np.ndarray | None = None  # immutable PLAN-time native counter descriptors
    native_check: int = 0  # cached native_payload address, preserved when a source is sliced
    gens: np.ndarray | None = None  # read_at_pick: a host source's slot generations or a gpu source's page tokens
    gens_win: bool = False  # (its pages are the window group's: a "snap" load)

    def __getstate__(self):
        # PP forwards pickled plans: absent identity fields retain the existing state bytes.
        state = vars(self).copy()
        if self.gens is None:
            state.pop("gens", None)
            state.pop("gens_win", None)
        if self.epochs is None:
            state.pop("epochs", None)
        if self.owner_boots is None:
            state.pop("owner_boots", None)
        if self.handles is None:
            state.pop("handles", None)
        if self.arena_owners is None:
            state.pop("arena_owners", None)
        state.pop("native_check", None)
        if self.native_payload is None:
            state.pop("native_payload", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.native_payload is not None:
            self.native_check = self.native_payload.ctypes.data


@dataclasses.dataclass
class AtriumPlan:
    resume_pages: int
    sources: List[Source]
    version: int = 0
    ref: str = ""  # the request's id at the service (stages 1.. report LANDED under it)
    #: PLAN loads of kind "snap": window page ids (lg 1) of the snapshot ending at its "b"; None: the plan has none
    snaps: Optional[List[Source]] = None
    #: read_at_pick: the "v" of the ADVICE or READVICE this plan was made of (the service's hold_read_plan; None: the
    #: message had none), and when this process applied it (time.monotonic())
    advice_v: Optional[int] = None
    advice_t: float = 0.0

    def window(self, q: int, need: int) -> Optional[Source]:
        """The window snapshot of boundary ``q`` (a "snap" load ending at q: another boundary's is not q's window)
        cut to its last ``need`` pages; None when none covers them."""
        for src in self.snaps or ():
            if src.b == q and src.a <= q - need:
                return dataclasses.replace(src, a=q - need, src_pages=src.src_pages[q - need - src.a:])
        return None

    def __getstate__(self):
        # PP forwards pickled plans: a plan without snapshot loads keeps the existing state bytes.
        state = vars(self).copy()
        for name in ("snaps", "advice_v"):
            if state.get(name) is None:
                state.pop(name, None)
        if not self.advice_t:
            state.pop("advice_t", None)
        return state


@dataclasses.dataclass
class DropOrder:
    pages: Optional[np.ndarray]  # page ids to free, or None with rid
    rid: Optional[str]  # None: by pages; a request id: every page still held for it; "*": every held page
    token: int
    invalidate_export: bool = False
    kind: str = "fa"  # the id space of ``pages`` (ORDERS drop "kind" on a grouped rank): "fa" or "snap" (window)
    why: str = "drop"  # ATRIUM_D_WORD_ZERO_STATS' path: "drop" (the service's), "untracked" (the rank's: _settle_gen)
    taken: Optional[np.ndarray] = None  # those of ``pages`` its landing took over (Keeper._taken_lost)


@dataclasses.dataclass
class RankConfig:
    role: str  # "ctx" | "gen"
    name: str
    host: str
    device: int
    address: str = ""  # tcp://host:port or file:<path> (the service's address file)
    #: the deployment token its hello carries (None: none; atrium.service.client.TOKEN_ENV), set with its channel
    token: Optional[str] = None
    rank: int = 0
    stage: int = 0  # this process's pipeline stage (ctx)
    nstages: int = 1  # the stages of its server (ctx)
    group: Optional[str] = None  # the group a pipeline stage is a member of (default "<host>.ctx")
    tpb: int = 64
    page_bytes: int = 0  # this process's bytes of one page (all its buffers): a pipeline stage's part of the block
    kv_logical: int = 0  # the whole block's bytes (every stage's buffers); 0: page_bytes (a process of every layer)
    num_pages: int = 0  # pages of this rank's pool (capacity)
    fingerprint: str = ""
    kv_bufs: Optional[Dict[str, int]] = None  # {buffer key: bytes per page} (SglKvLayout.kv_bufs): compared by key
    layouts: Optional[Dict[str, dict]] = None  # validated physical block documents, keyed by layer group
    #: two layer groups (CAP_GROUPED_REGIONS): the hello's numeric groups, {lg, window, page_bytes, num_slots, tpb,
    #: pools}, full attention first; page_bytes / num_pages / kv_logical above are then the full-attention group's
    groups: Optional[List[dict]] = None
    logical: Optional[Dict[int, int]] = None  # with groups: each group's whole-block bytes (FREE, kv_logical)
    caps: Optional[C.Capabilities] = None  # the server's capability record (default: from role and stages)
    log_path: str = ""  # this rank's own log file (lines also go to stdout)
    admit_timeout_s: float = RankSettings.default("admit_timeout_s")
    service_timeout_s: float = RankSettings.default("service_timeout_s")
    rehello_s: float = 5.0
    # A degraded decode rank's delay before returning holds (0: at once). This is not a transfer bound; validated
    # exports invalidate before their pages return, and local writers keep their sources until completion.
    degrade_grace_s: float = RankSettings.default("degrade_grace_s")
    ping_s: float = 5.0  # CLOCK to the service while idle: its answer is the sign of life the timeout watches
    req_log: bool = RankSettings.default("req_log")  # one "req" line per answered ADMIT
    # a decode rank: one "dreq" line when a request's prompt has landed (its pages) and one when it ended, so that what
    # each rank was running at a moment can be put together from the logs (off by default)
    d_req_log: bool = RankSettings.default("d_req_log")
    free_every_s: float = 1.0
    stats_every_s: float = RankSettings.default("stats_every_s")
    switch_interval_us: int = RankSettings.default("switch_interval_us")
    owner_boot: bool = RankSettings.default("owner_boot")
    #: its hello reports the settings in effect in this process (``settings``: settings.snapshot), which a service with
    #: --profile compares with the profile; set by the connector. Off: no such field (a rank built without the engine)
    report_settings: bool = False
    _settings: Optional[dict] = dataclasses.field(default=None, repr=False)  # (the snapshot, taken at the first hello)

    def hello_settings(self) -> dict:
        """The hello's ``settings`` field, {} when not reported; taken once, at the first hello. A snapshot that fails
        is not reported (the service counts the rank as one without settings): a report never keeps a rank out."""
        if not self.report_settings:
            return {}
        if self._settings is None:
            from .settings import snapshot

            try:
                self._settings = snapshot()
            except Exception:  # noqa: BLE001 - observability only: the hello goes out without it
                self._settings = {}
        return {"settings": self._settings} if self._settings else {}

    def capabilities(self) -> C.Capabilities:
        """The record its hello reports: ``caps``, else what its role and stages make it (tests build ranks without
        an engine)."""
        if self.caps is not None:
            return self.caps
        n = max(1, int(self.nstages))
        if self.role == "ctx":
            return C.Capabilities("ctx", "instance" if n > 1 else "arrival", "stage" if n > 1 else "all", n, n)
        return C.Capabilities("gen", "arrival", "all", 1)

    @property
    def block_bytes(self) -> int:
        """The whole block's bytes: what the directory counts (FREE, a shortfall)."""
        return int(self.kv_logical or self.page_bytes)

    @property
    def group_name(self) -> str:
        return self.group or f"{self.host}.ctx"


def mask_of(m: dict, k: int) -> np.ndarray:
    """The ``tracked`` ranges of an ACK as a mask over k pages."""
    r = P.unpack(m.get("tracked"))
    mask = np.zeros(k, bool)
    end = min(int(m.get("fa_end", 0)), k)
    for a, b in zip(r[0::2], r[1::2]):
        mask[int(a):min(int(b), end)] = True
    return mask


class GenRequest:
    """A decode rank's request from its claim to the end of its hold's set-up."""

    __slots__ = ("pages", "k", "tracked", "acked", "answered", "held", "full", "done", "cut", "cid", "rid", "row",
                 "stamped", "pins", "freeing", "adopted", "lent", "since")

    def __init__(self, pages: np.ndarray, k: int):
        self.pages, self.k = pages, k
        self.tracked: Optional[np.ndarray] = None  # mask over the k claimed pages (ACK, cuts: the pool thread rebinds)
        self.acked = False
        self.answered = 0  # the rank's token as its ACK was read: a drop order of a lower one was sent before its claim
        self.since = 0  # the rank's latest token as it was made: a wildcard order of a higher one was sent after it
        self.held: Optional[np.ndarray] = None  # pages the keeper holds for it (scheduler thread, at adopt)
        self.full = False  # held was taken before the ACK (all k pages): the untracked ones go back at the ACK
        self.done = False  # GEN_DONE sent (pool thread)
        #: a drop marked invalidate_export cut its pages (pool thread writes): its hold's owner (rank._holds) moves the
        #: slot before the pages go back or the keeper's hold takes it
        self.cut = False
        self.cid: Optional[int] = None  # its landing's claim id (CLAIM, GEN_DONE; the service echoes it on the ACK)
        self.rid: Optional[str] = None  # its request (an ACK by claim id for another request is not its own)
        self.row: Optional[int] = None  # its native request's row (req_pool_idx): two of one rid are two landings
        self.stamped = False  # its CLAIM carried cid (the service's READY said claim_id): answers must name it
        #: plans that read its pages under a pin (ORDERS pin; pool thread writes); ``freeing``: its native release
        #: began (scheduler thread writes), each written before the other is read (rank.exec_pinned)
        self.pins, self.freeing = 0, False
        self.adopted: Optional[np.ndarray] = None  # (ATRIUM_D_LAND_ADOPT) positions its landing took held pages over at
        #: (ATRIUM_D_LAND_LEND) positions of pages its row maps that another claim or a hold registered: their word,
        #: live map, drops and lost report are not its own
        self.lent: Optional[np.ndarray] = None

    def mine(self, mask: Optional[np.ndarray] = None) -> np.ndarray:
        """Its pages (those ``mask``, over its k, selects), less those another claim or a hold registered."""
        if self.lent is None:
            return self.pages if mask is None else self.pages[mask]
        m = np.ones(self.k, bool) if mask is None else mask.copy()
        m[self.lent] = False
        return self.pages[m]

    def written(self) -> np.ndarray:
        """Its pages that its landing wrote: ``mine`` less those it took over (``adopted``), whose bytes it did not
        change, so their page words keep the token they carry (exportepoch.PageWords)."""
        if self.adopted is None:
            return self.mine()
        m = np.ones(self.k, bool)
        m[self.adopted] = False
        return self.mine(m)
