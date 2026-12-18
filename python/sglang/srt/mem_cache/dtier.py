"""dtier P1: an evict-only prefill tier on the Mooncake L3 path.

TRTGAP serving/dtier DESIGN §1/§4 with BOE-SHORTFALL §3 fixes 1-5:
1. Copy every host victim in eviction order, cascaded parents included: the
   Rust ``host_eviction_candidates_cascade`` walk is ``drive_host_eviction``'s
   own order, run without freeing.
2. Every eviction writes. A victim whose pages the tier already holds only moves
   them to the tier's newest end; the rest is written. No write-once set.
3. Each written node carries its Mamba state (side states included). The Mamba
   host LRU's next victims are copied ahead too, with the KV a tier read needs to
   restore that state (the node and its stateless ancestors).
4. The tier is P's own index: page hash -> KV / state flags, LRU over a fixed
   byte slice. The storage hit query reads it (no ExistKey round trip) and the
   scheduler's is_backuped gate is off.
5. Hold pages only while they transfer: a copied node is host-locked from issue
   until its put lands (the backup thread's ``dtier_landed``), so eviction
   takes the next victim instead. Every copy counts against the window, so
   the holds stay inside it. Eviction never waits and never comes up short:
   if the holds leave it short, holds are released, not-started copies first
   (newest first; the backup thread skips them), then started ones. A copy
   whose host slots were freed before its put ended is dropped; a victim
   evicted without a finished copy is counted lost (``dtier_lost``).
6. A node the tier's LRU tore (dropped one of its pages while the node is still
   on the host) is copied again at the next walk that reaches it.

Everything runs on the scheduler thread except ``query`` (prefetch thread),
which only reads ``index``.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.mem_cache.unified_cache.components import (
    CacheTransferPhase,
    ComponentType,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)

DTIER_ON = os.environ.get("SGLANG_DTIER", "0") == "1"
KV, STATE = 1, 2
_MAX_NODES = 4096
_RM_GONE = -704  # Mooncake OBJECT_NOT_FOUND: the object is already gone
_LEASE_S = 10.5  # mooncake_master default_kv_lease_ttl (10 s): a read leases its objects


@dataclass
class _Op:
    kv_hashes: list
    kv_slots: Optional[torch.Tensor]
    kv_gen: Optional[torch.Tensor]
    state_hash: Optional[str]
    state_slots: Optional[torch.Tensor]
    state_gen: Optional[torch.Tensor]
    remove_keys: list
    t0: float
    nbytes: int
    nid: object = None
    lock: object = None  # host-lock receipt while the copy runs, None once released
    tok: int = 0  # tokens this copy writes (counted against the window while held)
    ref: object = None  # the StorageOperation (dtier_started / dtier_cancelled)


def _unit_bytes(pool, page_size: int) -> int:
    """Bytes one tier page (KV-indexed pools) or one state (Mamba) moves."""
    from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool

    if isinstance(pool, DeepSeekV4PagedHostPool):
        return pool.layer_num * pool.item_bytes
    if isinstance(pool, MambaPoolHost):
        return pool.size_per_token  # one state slot, side states included
    return pool.size_per_token * page_size


class DTier:
    def __init__(self, cache: UnifiedRadixCache):
        cc = cache.cache_controller
        group = cc.mem_pool_host
        self.cache, self.cc, self.tc = cache, cc, cache.tree_core
        self.ps = cache.page_size
        if cache.tp_world_size > 1:
            raise NotImplementedError("dtier P1 runs TP1 prefill workers only")
        self.cap = int(float(os.environ.get("SGLANG_DTIER_BYTES", "116.3e9")))
        self.ahead_tokens = int(os.environ.get("SGLANG_DTIER_AHEAD_TOKENS", "422000"))
        self.log_s = 30.0
        # Near full, the window is also re-walked at this period, so victims the
        # eviction-driven walks missed (bursts, cascades) get their copy ahead.
        self.walk_s = 1.0

        kv = group.entry_map[PoolName.KV].host_pool
        mamba_entry = group.entry_map.get(PoolName.MAMBA)
        self.mamba = mamba_entry.host_pool if mamba_entry is not None else None
        self.kv_pool = kv
        kv.dtier_gen = torch.zeros(kv.size + kv.page_size, dtype=torch.int32)
        if self.mamba is not None:
            self.mamba.dtier_gen = torch.zeros(
                self.mamba.size + self.mamba.page_size, dtype=torch.int32
            )
        specs = cache.sidecar_pool_specs
        self.kv_side = [s.pool_name for s in specs if s.indices_from_pool == PoolName.KV]
        self.state_side = [
            s.pool_name for s in specs if s.indices_from_pool == PoolName.MAMBA
        ]
        other = [s for s in specs if s.indices_from_pool not in (PoolName.KV, PoolName.MAMBA)]
        if other:
            raise NotImplementedError(f"dtier: sidecar pools {other}")
        self.kv_page_bytes = _unit_bytes(kv, self.ps) + sum(
            _unit_bytes(group.entry_map[n].host_pool, self.ps) for n in self.kv_side
        )
        self.state_bytes = (
            _unit_bytes(self.mamba, 1)
            + sum(_unit_bytes(group.entry_map[n].host_pool, 1) for n in self.state_side)
            if self.mamba is not None
            else 0
        )
        # Mamba host LRU victims copied ahead: 4 % of the Mamba host pool.
        self.state_ahead = (
            max(1, math.ceil(0.04 * self.mamba.size)) if self.mamba is not None else 0
        )

        self.index: OrderedDict[str, int] = OrderedDict()
        self.used = 0
        self.inflight_kv: dict[str, int] = {}
        self.inflight_state: dict[str, int] = {}
        # victims whose copy was in flight at eviction: saved or lost at its ack
        self.pend_kv: set[str] = set()
        self.pend_state: set[str] = set()
        self.ops: dict[int, _Op] = {}
        # Ops whose node is host-locked, in issue order (oldest first).
        self.holds: OrderedDict[int, _Op] = OrderedDict()
        self.held_tok = 0
        # tier page hash -> node id of its copy; a tier drop marks the node torn
        self.page_node: dict[str, object] = {}
        self.torn: set = set()
        self.removes: list[str] = []
        # A remove that fails is tried once more at lease end (a read leases
        # the object for _LEASE_S); a second failure leaves it counted in held.
        self.rm_later: deque = deque()
        self.rm_retried: set = set()
        # The store holds used + writing + held of this P's bytes: issued puts
        # count from issue, and an object whose remove failed stays counted.
        self.writing = 0
        self.held = 0
        self.rm_info: dict[str, tuple] = {}  # queued remove key -> (bytes, hash)
        self.held_keys: set = set()
        self.read_at: dict[str, float] = {}  # hash -> last tier read (diagnostic)
        self.deeper: set = set()  # node ids whose state a deeper node carries (3a)
        self.walked = False
        self.t_walk = 0.0
        self.since_full = 0
        self.since_state = 0
        # hash -> monotonic time a copy of it was found torn (slots freed mid-copy)
        self.dead_at: dict[str, float] = {}
        self.st: Counter = Counter()
        self.t_log = time.monotonic()
        # Diagnostics: the last walks' candidate node ids, and node ids the
        # sub-agent tracker marked host evict-first (they jump the host order).
        self.cand_f: set = set()
        self.cand_m: set = set()
        self.ef: set = set()
        self.pend_ef_h: set = set()  # in-flight pages of evict-first victims
        self.dem: set = set()  # node ids demoted to host-only since the last walk
        # node id -> first page hash of its last copy: the tier drops pages in put
        # order, so a node at the tier's eviction front keeps only its last pages.
        self.first: dict = {}
        subs = cache._residency.subagents if cache._residency is not None else None
        if subs is not None:
            mark = subs._mark

            def mark_and_note(node_ids, _mark=mark):
                if len(self.ef) > 1 << 17:  # ids of nodes freed some other way
                    self.ef.clear()
                self.ef.update(node_ids)
                n = _mark(node_ids)
                if n:  # marked host nodes now lead the host eviction order
                    self.on_order_change()
                return n

            subs._mark = mark_and_note
        cc.dtier_index = self
        cc.dtier_urgent = deque()
        cc.dtier_landed = self.landed = deque()  # backup thread: ids whose put ended
        cc.dtier_wb_seq_kv = torch.zeros(kv.size + kv.page_size, dtype=torch.int64)
        if self.mamba is not None:
            cc.dtier_wb_seq_m = torch.zeros(
                self.mamba.size + self.mamba.page_size, dtype=torch.int64
            )
        cc.dtier_wb_events = {}
        self.tc.set_dtier_evict_log(True)
        logger.info(
            "DTIER_INIT cap=%.2fGB kv_page_bytes=%d state_bytes=%d ahead_tokens=%d "
            "state_ahead=%d (of %d host states) kv_side=%s state_side=%s",
            self.cap / 1e9,
            self.kv_page_bytes,
            self.state_bytes,
            self.ahead_tokens,
            self.state_ahead,
            self.mamba.size if self.mamba is not None else 0,
            [str(n) for n in self.kv_side],
            [str(n) for n in self.state_side],
        )

    # ---- prefetch thread ----

    def query(self, hashes, transfers) -> PoolTransferResult:
        """batch_exists_v2's answer from the index: KV pages are the leading run
        with a KV copy; a trailing-state pool restores at page p when p's hash
        has a state copy; KV-indexed pools are written with their KV page."""
        idx = self.index
        kv = 0
        for h in hashes:
            if idx.get(h, 0) & KV:
                kv += 1
            else:
                break
        hit_count = {PoolName.KV: kv} if kv else {}
        restorable = list(range(1, kv + 1))
        if not restorable:
            return PoolTransferResult(0, hit_count, [])
        for t in transfers or ():
            if t.indices_from_pool == PoolName.KV:
                hit_count[t.name] = kv
                continue
            if t.hit_policy != PoolHitPolicy.TRAILING_PAGES:
                raise NotImplementedError(f"dtier query: pool {t.name} {t.hit_policy}")
            ok = {p for p in restorable if idx.get(hashes[p - 1], 0) & STATE}
            if ok:
                hit_count[t.name] = max(ok)
            restorable = [p for p in restorable if p in ok]
        return PoolTransferResult(restorable[-1] if restorable else 0, hit_count, restorable)

    # ---- scheduler thread: eviction hooks ----

    def tick(self) -> None:
        """Every scheduler pass: re-walk near full, at most once per walk_s."""
        now = time.monotonic()
        if now - self.t_walk >= self.walk_s:
            self.t_walk = now
            if self.kv_pool.available_size() < self.ahead_tokens:
                self._walk_full()
            if self.state_ahead and self.mamba.available_size() < self.state_ahead:
                self._walk_state()
        if now - self.t_log >= self.log_s:
            self.log()

    def on_order_change(self) -> None:
        """An evict-first mark, or the demote of a marked node, put nodes at
        the front of the host order after the last walk: copy the new front
        now, ahead of the queued bulk copies, if the host is near full."""
        self.st["order_changes"] += 1
        if self.kv_pool.available_size() < self.ahead_tokens:
            self._walk_full(urgent=True)
        if self.state_ahead and self.mamba.available_size() < self.state_ahead:
            self._walk_state(urgent=True)

    def on_demote(self, node_ids) -> None:
        self.dem.update(node_ids)
        if self.ef and not self.ef.isdisjoint(node_ids):
            self.on_order_change()

    def before_evict(self) -> None:
        if self.landed:
            self._release_landed()
        if not self.walked:
            self.walked = True
            self._walk_full()
            self._walk_state()

    def after_evict(self, driver=None) -> None:
        idx = self.index
        st = self.st
        tag = "m" if driver == ComponentType.MAMBA else "f"  # which pool's pressure evicted
        lost0, lost_s0, call_tok = st["lost_tok"], st["lost_states"], 0
        cand = self.cand_f | self.cand_m
        now = time.perf_counter()
        for nid, tok, kind, hashes in self.tc.take_dtier_evict_log():
            ef = nid in self.ef
            if ef:
                self.ef.discard(nid)
            if kind != 2:
                call_tok += tok
                if ef:
                    st["victim_ef_tok"] += tok
            if kind != 2:
                # Host leaf: its pages leave the host now. Saved = in the tier.
                self.st["victim_tok"] += tok
                self.since_full += tok
                held = pend = 0
                self.torn.discard(nid)  # off the host: nothing left to re-copy
                for h in hashes:
                    self.page_node.pop(h, None)
                    if idx.get(h, 0) & KV:
                        idx.move_to_end(h)  # evicted again: newest in the tier
                        held += 1
                    elif h in self.inflight_kv:
                        self.pend_kv.add(h)  # its ack decides
                        pend += 1
                        op = self.ops.get(self.inflight_kv[h])
                        age = now - op.t0 if op is not None else -1.0
                        b = "na" if age < 0 else "10ms" if age < 0.01 else "100ms" if age < 0.1 else "1s" if age < 1 else "gt1s"
                        st[f"pend_age_{b}"] += 1
                        if ef:
                            st["pend_ef"] += 1
                            st[f"pend_ef_age_{b}"] += 1
                            self.pend_ef_h.add(h)
                saved = min(tok, held * self.ps)
                self.st["saved_tok"] += saved
                lost = max(0, tok - saved - pend * self.ps)
                self.st["lost_tok"] += lost
                if lost:
                    st["lost_cand_tok" if nid in cand else "lost_jump_tok"] += lost
                    if nid not in cand and nid in self.dem:
                        st["lost_jump_dem_tok"] += lost
                    st["lost_ef_tok"] += lost if ef else 0
                    st["lost_partial_tok"] += lost if held or pend else 0
            if kind != 0 and hashes:
                self.since_state += 1
                self.st["victim_states"] += 1
                h = hashes[-1]
                if idx.get(h, 0) & STATE:
                    idx.move_to_end(h)
                    self.st["saved_states"] += 1
                elif h in self.inflight_state:
                    self.pend_state.add(h)
                elif nid in self.deeper:
                    st["states_deeper"] += 1
                else:
                    self.st["lost_states"] += 1
                    st["lost_states_cand" if nid in cand else "lost_states_jump"] += 1
                    st["lost_states_ef"] += int(ef)
        st[f"evict_calls_{tag}"] += 1
        st[f"victim_tok_{tag}"] += call_tok
        st[f"lost_tok_{tag}"] += st["lost_tok"] - lost0
        st[f"lost_states_{tag}"] += st["lost_states"] - lost_s0
        st["max_call_tok"] = max(st["max_call_tok"], call_tok)
        st["calls_over_w"] += int(call_tok > self.ahead_tokens)
        if self.since_full >= self.ahead_tokens // 8:
            self._walk_full()
        if self.state_ahead and self.since_state >= max(1, self.state_ahead // 8):
            self._walk_state()

    # ---- copy-ahead ----

    def _covered(self, last: str, has_state: bool) -> bool:
        """The node's last page (and its state, if on host) is in the tier or
        on its way; earlier pages went with the same copy."""
        flags = self.index.get(last, 0)
        return (flags & KV or last in self.inflight_kv) and (
            not has_state
            or self.mamba is None
            or flags & STATE
            or last in self.inflight_state
        )

    def _first_ok(self, nid) -> bool:
        h = self.first.get(nid)
        return h is None or bool(self.index.get(h, 0) & KV) or h in self.inflight_kv

    def _walk_full(self, urgent: bool = False) -> None:
        """Copy the next ahead_tokens of Full host victims, parents included.
        Held (in-flight) copies count against the window: the walk covers only
        the rest, so the holds never reach past it."""
        t0 = time.perf_counter()
        budget = self.ahead_tokens - self.held_tok
        if budget <= 0:
            self.st["walk_skip_held"] += 1
            cands = []
        else:
            cands = self.tc.host_eviction_candidates_cascade(budget, _MAX_NODES)
        self.st["walk_rust_us"] += int((time.perf_counter() - t0) * 1e6)
        self.cand_f = {c[0] for c in cands}
        torn = self.torn
        for nid, _tok, has_state, last in cands:
            if not last:
                self.st["skip_nohash"] += 1
            elif nid in torn or not (self._covered(last, has_state) and self._first_ok(nid)):
                self.st["recopy_torn"] += int(nid in torn)
                self._copy(nid, with_state=has_state, urgent=urgent)
            if not has_state:
                self.deeper.add(nid)
        self.dem.clear()
        self.since_full = 0
        self.t_walk = time.monotonic()
        self.st["walks_full"] += 1
        self.st["walk_us"] += int((time.perf_counter() - t0) * 1e6)

    def _walk_state(self, urgent: bool = False) -> None:
        """Copy the Mamba host LRU's next victims with the KV that restores them."""
        if not self.state_ahead:
            return
        t0 = time.perf_counter()
        tc = self.tc
        cands = tc.mamba_host_eviction_candidates(self.state_ahead)
        self.cand_m = {c[0] for c in cands}
        for nid, _tok, leaf, last in cands:
            if not last:
                self.st["skip_nohash"] += 1
                continue
            if not leaf:  # one state per chain: the deepest node carries it
                self.deeper.add(nid)
                self.st["state_skip_deeper"] += 1
                continue
            if nid not in self.torn and self._covered(last, True) and self._first_ok(nid):
                continue
            self._copy(nid, with_state=True, urgent=urgent)
            for anc in tc.dtier_state_kv_chain(nid, 64)[1:]:
                self._copy(anc, with_state=False, urgent=urgent)
        self.since_state = 0
        self.st["walks_state"] += 1
        self.st["walk_us"] += int((time.perf_counter() - t0) * 1e6)

    def _copy(self, nid, with_state: bool, urgent: bool = False) -> None:
        if self.held_tok >= self.ahead_tokens:  # the window is all in flight
            self.st["copy_skip_held"] += 1
            return
        t0 = time.perf_counter()
        self._copy_body(nid, with_state, urgent)
        self.st["copy_us"] += int((time.perf_counter() - t0) * 1e6)

    def _copy_body(self, nid, with_state: bool, urgent: bool) -> None:
        spec = self.tc.build_storage_backup_spec(nid, False)
        if spec is None:
            self.st["skip_nospec"] += 1
            return
        hashes = spec.hash_value or []
        host = spec.host_value
        ps = self.ps
        if not hashes or len(host) != len(hashes) * ps:
            self.st["skip_unaligned"] += 1
            return
        if len(self.first) > 1 << 17:
            self.first.clear()
            self.deeper.clear()
            self.torn.clear()
        self.first[nid] = hashes[0]
        self.torn.discard(nid)
        idx, infl = self.index, self.inflight_kv
        miss = [i for i, h in enumerate(hashes) if not (idx.get(h, 0) & KV) and h not in infl]
        mamba_xfer = None
        if with_state and self.mamba is not None:
            h = hashes[-1]
            if not (idx.get(h, 0) & STATE) and h not in self.inflight_state:
                for xfers in spec.comp_xfers.values():
                    for x in xfers:
                        if x.name == PoolName.MAMBA and x.host_indices is not None:
                            mamba_xfer = x
        if with_state and mamba_xfer is None and self.mamba is not None:
            self.st["state_noxfer"] += int(not (idx.get(hashes[-1], 0) & STATE))
        if not miss and mamba_xfer is None:
            return
        kv_hashes = [hashes[i] for i in miss]
        if miss:
            pages = host.reshape(-1, ps)[torch.tensor(miss, dtype=torch.int64)]
            host_idx = pages.reshape(-1)
            kv_slots = pages[:, 0].clone()
            kv_gen = self.kv_pool.dtier_gen[kv_slots].clone()
        else:
            host_idx = torch.empty(0, dtype=torch.int64)
            kv_slots = kv_gen = None
        kv_xfer = PoolTransfer(name=PoolName.KV, host_indices=host_idx, keys=kv_hashes)
        comp = {} if mamba_xfer is None else {ComponentType.MAMBA: [mamba_xfer]}
        side = self.cache._build_sidecar_transfers(
            CacheTransferPhase.BACKUP_STORAGE, kv_xfer, comp
        )
        if not miss:
            side = [x for x in side if x.indices_from_pool != PoolName.KV]
        transfers = ([mamba_xfer] if mamba_xfer is not None else []) + side
        state_hash = state_slots = state_gen = None
        if mamba_xfer is not None:
            state_hash = hashes[-1]
            state_slots = mamba_xfer.host_indices.clone()
            state_gen = self.mamba.dtier_gen[state_slots].clone()
        nbytes = len(kv_hashes) * self.kv_page_bytes + (
            self.state_bytes if state_hash is not None else 0
        )
        self.writing += nbytes
        self._fit()  # room first: its removes run ahead of these puts
        later, now = self.rm_later, time.monotonic()
        while later and later[0][0] <= now:
            self.removes.append(later.popleft()[1])
        removes, self.removes = self.removes, []
        kvg = self.kv_pool.dtier_gen
        mg = self.mamba.dtier_gen if state_slots is not None else None

        def gen_probe(ks=kv_slots, ss=state_slots):
            return (
                kvg[ks].clone() if ks is not None else None,
                mg[ss].clone() if ss is not None else None,
            )

        op = self.cc.write_storage_dtier(
            host_idx, kv_hashes, transfers or None, removes, gen_probe, urgent,
            (kv_slots, state_slots),
        )
        self.st["issued_urgent_ops"] += int(urgent)
        rec = _Op(
            kv_hashes, kv_slots, kv_gen, state_hash, state_slots, state_gen, removes,
            time.perf_counter(), nbytes, nid,
            self.cache.inc_host_lock_ref(nid).to_dec_params(), len(kv_hashes) * ps, op,
        )
        self.ops[op.id] = rec
        self.holds[op.id] = rec
        self.held_tok += rec.tok
        pn = self.page_node
        for h in kv_hashes:
            infl[h] = op.id
            pn[h] = nid
        if state_hash is not None:
            self.inflight_state[state_hash] = op.id
        self.st["issued_ops"] += 1
        self.st["issued_pages"] += len(kv_hashes)
        self.st["issued_states"] += int(state_hash is not None)

    # ---- scheduler thread: backup acks ----

    def on_ack(self, operation) -> bool:
        """Consume a tier copy's ack; False if it is not a tier op."""
        op = self.ops.pop(operation.id, None)
        if op is None:
            return operation.dtier
        t_ack = time.perf_counter()
        if op.lock is not None:
            self._release(operation.id, op)
        st, idx = self.st, self.index
        self.writing -= op.nbytes
        w = operation.dtier_wb_wait_s
        if w < 0:
            st["wb_unsubmitted"] += 1
        elif w > 0.0005:
            st["wb_waits"] += 1
            st["wb_wait_us"] += int(w * 1e6)
        rcs = operation.dtier_remove_rc
        rcs = list(rcs) + [-1] * (len(op.remove_keys) - len(rcs))
        info, held_keys, now = self.rm_info, self.held_keys, time.monotonic()
        for key, rc in zip(op.remove_keys, rcs):
            if rc == 0 or rc == _RM_GONE:
                st["removed_objs" if rc == 0 else "removed_gone"] += 1
                self.rm_retried.discard(key)
                b = info.pop(key, (0, None))[0]
                if key in held_keys:
                    held_keys.discard(key)
                    self.held -= b
                continue
            st[f"remove_rc{rc}"] += 1
            if key not in held_keys:  # still in the store: counted until gone
                held_keys.add(key)
                self.held += info.get(key, (0, None))[0]
            if st["rm_fail_logged"] < 64:
                st["rm_fail_logged"] += 1
                h = info.get(key, (0, None))[1]
                t = self.read_at.get(h)
                logger.info(
                    "DTIER_RM_FAIL rc=%s retried=%d key=..%s read_age_s=%s",
                    rc, key in self.rm_retried, key[-24:],
                    "never" if t is None else f"{now - t:.2f}",
                )
            if key in self.rm_retried:
                self.rm_retried.discard(key)
                st["remove_failed_objs"] += 1
            else:
                self.rm_retried.add(key)
                self.rm_later.append((now + _LEASE_S, key))
        done = operation.dtier_done_gen or (None, None)
        if op.kv_hashes:
            n = len(op.kv_hashes)
            gen_ok = (done[0] == op.kv_gen).tolist() if done[0] is not None else [False] * n
            dead = []
            for h, put_ok, live in zip(op.kv_hashes, operation.dtier_kv_ok, gen_ok):
                if self.inflight_kv.get(h) == operation.id:
                    del self.inflight_kv[h]
                if h in self.pend_kv:  # evicted while in flight
                    self.pend_kv.discard(h)
                    ef = h in self.pend_ef_h
                    if ef:
                        self.pend_ef_h.discard(h)
                    if put_ok and live:
                        st["saved_tok"] += self.ps
                        st["saved_inflight_tok"] += self.ps
                        st["saved_inflight_ef_tok"] += self.ps if ef else 0
                    else:
                        st["lost_tok"] += self.ps
                        st["lost_inflight_tok"] += self.ps
                        st["lost_inflight_ef_tok"] += self.ps if ef else 0
                if put_ok and live:
                    flags = idx.get(h, 0)
                    if not flags & KV:
                        self.used += self.kv_page_bytes
                    idx[h] = flags | KV
                    idx.move_to_end(h)
                    st["written_pages"] += 1
                elif not live:
                    self.dead_at[h] = time.monotonic()
                    self.page_node.pop(h, None)
                    if put_ok:
                        dead.append(h)
                    st["dropped_pages"] += 1  # host slot freed while copying
                else:
                    st["failed_pages"] += 1
            if dead:
                self._drop(dead, [])
        if op.state_hash is not None:
            h = op.state_hash
            if self.inflight_state.get(h) == operation.id:
                del self.inflight_state[h]
            live = done[1] is not None and bool((done[1] == op.state_gen).all())
            if h in self.pend_state:
                self.pend_state.discard(h)
                ok = operation.dtier_state_ok and live
                st["saved_states" if ok else "lost_states"] += 1
                st["saved_inflight_states" if ok else "lost_inflight_states"] += 1
            if operation.dtier_state_ok and live:
                flags = idx.get(h, 0)
                if not flags & STATE:
                    self.used += self.state_bytes
                idx[h] = flags | STATE
                idx.move_to_end(h)
                st["written_states"] += 1
            elif not live:
                self.dead_at[h] = time.monotonic()
                if operation.dtier_state_ok:
                    self._drop([], [h])
                st["dropped_states"] += 1
            else:
                st["failed_states"] += 1
        st["io_us"] += int(operation.dtier_io_s * 1e6)
        st["acked_ops"] += 1
        self._fit()
        st["ack_us"] += int((time.perf_counter() - t_ack) * 1e6)
        return True

    # ---- holds ----

    def _release(self, op_id, op: _Op) -> None:
        self.cache.dec_host_lock_ref(op.nid, op.lock)
        op.lock = None
        self.holds.pop(op_id, None)
        self.held_tok -= op.tok

    def _release_landed(self) -> None:
        """Release the holds of copies whose put has ended (ack not drained yet)."""
        landed, holds, n = self.landed, self.holds, 0
        while landed:
            i = landed.popleft()
            op = holds.get(i)
            if op is not None:
                self._release(i, op)
                n += 1
        self.st["hold_landed_rel"] += n

    def release_for_room(self, need: int) -> bool:
        """An eviction came up short by ``need``: release holds, newest copies
        not yet started first (the backup thread then skips them, so no write
        is wasted), then started ones (dropped if the eviction takes them).
        False if none."""
        holds = self.holds
        if not holds:
            return False
        order = [x for x in reversed(holds.items()) if not x[1].ref.dtier_started]
        order += [x for x in holds.items() if x[1].ref.dtier_started]
        freed = 0
        for i, op in order:
            if freed >= need:
                break
            if not op.ref.dtier_started:
                op.ref.dtier_cancelled = True
                self.st["forced_cancel_ops"] += 1
            freed += max(op.tok, 1)
            self.st["forced_rel_tok"] += op.tok
            self.st["forced_rel_ops"] += 1
            self._release(i, op)
        return True

    def read_suspect(self, operation) -> bool:
        """Post-read check: a page or state the read may have met while a copy
        of it was in flight, or torn since the prefetch began, voids the read
        (the request recomputes). Content-addressed keys make the rest exact."""
        t0 = operation.start_time
        dead, ikv, ist = self.dead_at, self.inflight_kv, self.inflight_state
        bad = any(h in ikv or h in ist or dead.get(h, 0.0) >= t0 for h in operation.hash_value)
        if bad:
            self.st["read_suspect"] += 1
        if len(dead) > 65536:
            horizon = time.monotonic() - 600
            self.dead_at = {h: t for h, t in dead.items() if t >= horizon}
        return bad

    def _fit(self) -> None:
        """Hold the slice: drop the oldest tier pages and remove their objects."""
        idx = self.index
        while self.used + self.writing + self.held > self.cap and idx:
            h, flags = idx.popitem(last=False)
            if flags & KV:
                self.used -= self.kv_page_bytes
                self.st["tier_evicted_pages"] += 1
                nid = self.page_node.pop(h, None)
                if nid is not None:  # its node, if still on the host, re-copies
                    self.torn.add(nid)
            if flags & STATE:
                self.used -= self.state_bytes
                self.st["tier_evicted_states"] += 1
            self._drop([h] if flags & KV else [], [h] if flags & STATE else [])

    def _drop(self, kv_hashes, state_hashes) -> None:
        """Queue the removes of these tier objects; the next copy runs them
        before its puts. Each key carries its share of the bytes."""
        info = self.rm_info
        for hs, nb, state in ((kv_hashes, self.kv_page_bytes, False), (state_hashes, self.state_bytes, True)):
            for h in hs:
                keys = self._keys([], [h]) if state else self._keys([h], [])
                share = nb // max(1, len(keys))
                for k in keys:
                    info[k] = (share, h)
                self.removes += keys

    def on_read(self, hashes) -> None:
        """A tier read is a use: its pages and state move to the newest end."""
        idx, now = self.index, time.monotonic()
        for h in hashes:
            if h in idx:
                idx.move_to_end(h)
                self.read_at[h] = now
        if len(self.read_at) > 1 << 20:
            self.read_at = {h: t for h, t in self.read_at.items() if now - t < 60}

    def _keys(self, kv_hashes, state_hashes) -> list:
        return self.cc.storage_backend.dtier_object_keys(
            kv_hashes, self.kv_side, state_hashes, [PoolName.MAMBA, *self.state_side]
        )

    def reset(self) -> None:
        """Flush: the host pool is cleared without frees and its copies dropped;
        the tier (index + store) stays, as an L3 does."""
        for op in self.ops.values():
            self._drop(op.kv_hashes, [op.state_hash] if op.state_hash is not None else [])
            self.removes += op.remove_keys  # their results are not seen
        self.ops.clear()
        self.holds.clear()  # the tree (and its locks) was reset with the host pool
        self.landed.clear()
        self.held_tok = 0
        self.page_node.clear()
        self.torn.clear()
        self.writing = 0
        self.inflight_kv.clear()
        self.inflight_state.clear()
        self.st["lost_tok"] += len(self.pend_kv) * self.ps
        self.st["lost_states"] += len(self.pend_state)
        self.pend_kv.clear()
        self.pend_state.clear()
        self.pend_ef_h.clear()
        self.walked = False
        self.since_full = self.since_state = 0
        self.tc.set_dtier_evict_log(True)

    def log(self) -> None:
        self.t_log = time.monotonic()
        st = self.st
        vt = st["victim_tok"]
        logger.info(
            "DTIER used=%.2fGB writing=%.2fGB held=%.2fGB pages=%d inflight_ops=%d victim_tok=%d saved_tok=%d "
            "lost_tok=%d lost_inflight_tok=%d dtier_lost=%.4f victim_states=%d "
            "lost_states=%d issued_pages=%d written_pages=%d dropped_pages=%d "
            "failed_pages=%d issued_states=%d written_states=%d dropped_states=%d "
            "failed_states=%d tier_evicted_pages=%d tier_evicted_states=%d "
            "removed_objs=%d remove_failed_objs=%d pending_removes=%d walks_full=%d "
            "walks_state=%d walk_ms=%.1f io_s=%.1f acked_ops=%d skip_unaligned=%d "
            "saved_states=%d lost_inflight_states=%d read_suspect=%d saved_inflight_tok=%d "
            "saved_inflight_states=%d pend=%d diag=%s",
            self.used / 1e9,
            self.writing / 1e9,
            self.held / 1e9,
            len(self.index),
            len(self.ops),
            vt,
            st["saved_tok"],
            st["lost_tok"],
            st["lost_inflight_tok"],
            st["lost_tok"] / vt if vt else 0.0,
            st["victim_states"],
            st["lost_states"],
            st["issued_pages"],
            st["written_pages"],
            st["dropped_pages"],
            st["failed_pages"],
            st["issued_states"],
            st["written_states"],
            st["dropped_states"],
            st["failed_states"],
            st["tier_evicted_pages"],
            st["tier_evicted_states"],
            st["removed_objs"],
            st["remove_failed_objs"],
            len(self.removes),
            st["walks_full"],
            st["walks_state"],
            st["walk_us"] / 1e3,
            st["io_us"] / 1e6,
            st["acked_ops"],
            st["skip_unaligned"],
            st["saved_states"],
            st["lost_inflight_states"],
            st["read_suspect"],
            st["saved_inflight_tok"],
            st["saved_inflight_states"],
            len(self.pend_kv) + len(self.pend_state),
            ",".join(
                f"{k}:{st[k]}"
                for k in (
                    "evict_calls_f", "evict_calls_m", "victim_tok_f", "victim_tok_m",
                    "lost_tok_f", "lost_tok_m", "lost_states_f", "lost_states_m",
                    "max_call_tok", "calls_over_w", "skip_nohash", "skip_nospec",
                    "state_noxfer", "victim_ef_tok", "lost_ef_tok", "lost_jump_tok",
                    "lost_cand_tok", "lost_partial_tok", "lost_states_jump",
                    "lost_states_cand", "lost_states_ef", "pend_ef", "pend_age_10ms",
                    "pend_age_100ms", "pend_age_1s", "pend_age_gt1s", "pend_age_na",
                    "order_changes", "issued_urgent_ops", "walk_rust_us", "wb_waits",
                    "wb_wait_us", "wb_unsubmitted", "pend_ef_age_10ms", "pend_ef_age_100ms",
                    "pend_ef_age_1s", "pend_ef_age_gt1s", "pend_ef_age_na",
                    "lost_inflight_ef_tok", "saved_inflight_ef_tok", "lost_jump_dem_tok",
                    "copy_us", "ack_us", "removed_gone", "states_deeper",
                    "state_skip_deeper", "hold_landed_rel", "forced_rel_ops",
                    "forced_rel_tok", "walk_skip_held", "recopy_torn", "forced_cancel_ops",
                    "copy_skip_held",
                )
            )
            + f",held_ops:{len(self.holds)},held_tok:{self.held_tok},torn:{len(self.torn)}"
            + "".join(f",{k}:{v}" for k, v in sorted(st.items()) if k.startswith("remove_rc")),
        )
