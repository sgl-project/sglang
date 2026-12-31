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
"""A gen's claim registered when its pages landed (core ``claim_at_landing``), and the ctx's prefill report that comes
after it; and the window snapshots a prefill report carries, which both paths publish.

The hand-off is the store: once the gen's pages hold a request's prompt,
they are its main copy. Off, a claim that comes before its ctx's prefill report waits for that report
(``pending_claim``), and so does a GEN_DONE after it: a ctx that reports its prefill late (a group's lockstep
publication) holds both up. With the switch the claim registers at once over min(gen slots, chain) blocks: the blocks
the directory does not have get their main copy on the gen, then the hand-off moves the rest there
(``Directory.transfer_main``), and the GEN_DONE ends the request as soon as it comes. The late report is only checked
against the claim. The gen's digests stand for the blocks (its bytes are what it received from the ctx); the ctx's are
compared with them where both sampled a block, and a report that disagrees, or whose k differs, is counted. Its window
snapshots are published unless its digests disagree, also when the GEN_DONE ended the request first (a snapshot
holds no reference to a request; one whose chain went is refused). A claimed request whose entry was dropped
(``EARLY_MAX``) or whose ctx was lost takes no report: it is answered with nothing tracked. The ctx's pages are
never registered: as after any hand-off, they are its engine's own."""
import numpy as np

from atrium.service import protocol as P

#: claims registered before their ctx's report that are still waiting for it, at most this many (a report that never
#: comes, its ctx lost: the oldest go first)
EARLY_MAX = 4096


class ClaimLanding:
    """Mixin of AtriumService (``self.claimed_early``: (ctx name, request) -> (record, the gen's claim digests))."""

    def _waiting_lost(self, g, lost, now, out, runs=None) -> None:
        """Gen g let pages ``lost`` go. A claim there that waits for its prefill report may name them (a landing that
        shared another's pages, ATRIUM_D_LAND_LEND): applied later it would list them again, so the request ends here
        and its claim is released. ``runs``: the pages were lost to those chains only (``_drop_lost``), the claim's
        own may be right."""
        if runs is not None or not self._claims_waiting:
            return
        lost = np.fromiter(lost, np.int64)
        for r in list(self._claims_waiting):
            c = r.pending_claim
            if c is not None and c[0] is g and r.pending_cid is not None and np.isin(c[1], lost).any():
                self._finish(r, now, out)

    def _waiting_dropped(self, per, out) -> None:
        """The orders ``per`` ({process: message}, _route) drop pages: a claim there that waits for its prefill report
        and names some of them ends as one whose pages were lost (``_waiting_lost``). Its release goes out before the
        orders."""
        for name in [x for x, m in per.items() if m["drops"]]:
            fa = [P.unpack(d["slots"]) for d in per[name]["drops"] if d["kind"] == "fa"]
            if fa:
                self._waiting_lost(self.parts[name], np.concatenate(fa), self._now, out)
        out.extend(self._claim_releases)
        self._claim_releases.clear()

    def _claim_early(self, r, g, slots, now, out, msg) -> None:
        """Claim of request r by gen g before its ctx's prefill report: registered now (see the module)."""
        core = self.core
        k = min(len(slots), len(r.keys))
        before = core.matched(r.keys, k)
        if k > before:  # (blocks the directory does not have yet: their main copy is the gen's)
            gs = self._claimed_slots(g, msg, slots, before, k)
            self._route(core.publish_fa(r.keys, before, k, g.loc, slots=gs, req=r.core_ref, now=now), out)
        r.k = k
        cdg = r.claim_dg[0] if r.claim_dg is not None else None
        self._claim(r, g, slots, now, out, msg)
        for i, v in (cdg or {}).items():  # (the gen's bytes are the blocks' bytes: its digests stand for them)
            if i < k:
                self._add_digest(r.keys[i], v, (r.ref, "claim", round(now, 1), g.name))
        self.counters["claims_early"] += 1
        self.counters["claim_early_new_blocks"] += k - before
        self._dedupe_release(r.core_ref, now, out, "prefill")
        if len(self.claimed_early) >= EARLY_MAX:
            del self.claimed_early[next(iter(self.claimed_early))]
            self.counters["claim_early_unreported_dropped"] += 1
        self.claimed_early[(r.ctx.name, r.ref)] = (r, cdg)

    def _late_prefill(self, name, msg, now, out) -> bool:
        """A ctx's prefill report of a request its gen claimed first: checked against the claim, its window snapshots
        published, answered. False: no such claim."""
        ent = self.claimed_early.pop((name, msg["req"]), None)
        if ent is None:
            r = self._ctx_req(name, msg["req"])
            if r is None or r.claimed is None:
                return False
            # claimed first, its entry dropped (EARLY_MAX): it takes no report (nothing to check it against)
            self.counters["prefill_after_claim_unchecked"] += 1
            out.append((name, {"t": P.ACK, "req": msg["req"], "fa_end": 0, "tracked": P.pack([]), "snap": False}))
            return True
        r, cdg = ent
        p = self.parts[name]
        k = min(int(msg["k"]), len(r.keys))
        kk = min(k, r.k)
        fa = P.unpack(msg["fa_slots"])[:kk]
        if fa.size < kk:  # (fewer slots than blocks: none is checked or tracked)
            self.counters["prefill_bad_slots"] += 1
            kk, fa = 0, fa[:0]
        self.counters["prefills"] += 1
        self.counters["prefill_after_claim"] += 1
        if k != r.k:
            self.counters["prefill_after_claim_k_differs"] += 1
        dg = msg.get("digests")
        bad = sorted(int(i) for i, v in (dg or {}).items()
                     if int(i) < kk and cdg and cdg.get(int(i)) is not None and cdg[int(i)] != int(v))
        snap_ok, forks_ok = False, []
        if bad:  # (bytes that differ from the main copy's are never registered)
            self.counters["prefill_after_claim_dg_bad"] += 1
            self.counters["prefill_after_claim_dg_bad_blocks"] += len(bad)
            print(f"[atrium-svc] PREFILL AFTER CLAIM DIGEST MISMATCH {r.ref} from {name}: {len(bad)} sampled blocks "
                  f"differ from the gen's claim (k {k}, claimed {r.k}); positions {bad[:6]}", flush=True)
        else:
            snap_ok, forks_ok = self._prefill_snaps(p, msg, r.keys, kk, now, out, r.core_ref)
        r.prefilled = True
        ack = {"t": P.ACK, "req": msg["req"], "fa_end": kk, "tracked": self._ranges(self._tracked(r.keys, kk, p.loc, fa)),
               "snap": snap_ok}
        if forks_ok:
            ack["forks_ok"] = forks_ok
        out.append((name, ack))
        return True

    def _prefill_snaps(self, p, msg, keys, k, now, out, ref):
        """The window snapshots a prefill report of k blocks carries (its end's, its fork points'), published at ctx p.
        Returns (the end snapshot was published, the fork points published)."""
        core = self.core
        snap_ok = False
        sm = msg.get("snap")
        if sm and k > 0 and int(sm["q"]) == k:
            ss = self._labelled(p, msg, P.SlotList(P.unpack(sm["slots"])))
            self._route(core.publish_snapshot(keys, k, p.loc, slots=ss, req=ref, now=now), out)
            snap_ok = core.snap_published(keys, k, p.loc, ss)
            if snap_ok and sm.get("digests") is not None:
                self.snap_digests[(keys[k - 1], k)] = sm["digests"]
            self.counters["snap_published" if snap_ok else "snap_refused"] += 1
        forks_ok = []
        for f in msg.get("forks") or ():
            # the window at a fork point the plan named, taken during this prefill
            mq = int(f["q"])
            if not 0 < mq < k:
                continue
            ss = self._labelled(p, msg, P.SlotList(P.unpack(f["slots"])))
            self._route(core.publish_snapshot(keys, mq, p.loc, slots=ss, req=ref, now=now, kind="fork"), out)
            if core.snap_published(keys, mq, p.loc, ss):
                forks_ok.append(mq)
                if f.get("digests") is not None:
                    self.snap_digests[(keys[mq - 1], mq)] = f["digests"]
                self.counters["fork_snap_published"] += 1
            else:
                self.counters["fork_snap_refused"] += 1
        return snap_ok, forks_ok
