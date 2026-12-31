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
"""A move out of a GPU into a host ordered in parts, one ORDERS entry each (``split_moves``, ``part_of``), the move
ending with its last part (``Orders._part_done``): an attention-TP instance's spill, one part per member, and a spill of
a rank that writes one arena per order (CAP_OWN_ARENA) whose slots lie in several arenas of the node, one part per
arena. A mixin of ``Orders`` (orders.py)."""

import numpy as np

from atrium.service import protocol as P


class SpillParts:
    """GPU -> host moves in parts."""

    def _route_member_parts(self, mv, sp, src_slots, dst_slots, per):
        """A move out of an attention-TP instance (into its host domain): every member copies its own head slice of
        the blocks from its pages (the same slot ids on every member) into its own arena at the gang slots; one part
        per member, the move ends with the last part."""
        ms = self.instances[sp.instance["name"]]
        gens = self._dst_gens(self.fa_lg if mv.kind == "fa" else self.win_lg, dst_slots)  # (every member's)
        self.split_moves[mv.id] = {"mv": mv, "dst": dst_slots, "ok": True, "left": set(), "leader": ms[0].name,
                                   "t0": self._now, "tq": [], "tc": [], "done": []}
        self.counters[f"move_{mv.reason}_sent"] += 1
        self.counters["move_member_parts"] += len(ms)
        # the source pages are marked on every member at one lockstep point (the leader's "moving") before any
        # member copies them: local reclaim does not drop them until every part ended ("moved", _part_done)
        per.setdefault(ms[0].name, {"moves": [], "drops": []}).setdefault("moving", []).append(
            {"id": mv.id, "slots": P.pack(src_slots)})
        for m in ms:
            pid = next(self._part_ids)
            self.part_of[pid] = mv.id
            self.split_moves[mv.id]["left"].add(pid)
            self.moves[pid] = (mv, dst_slots, m)
            msg = per.setdefault(m.name, {"moves": [], "drops": []})
            msg["moves"].append({"id": pid, "mv": mv.id, "kind": mv.kind, "reason": mv.reason, "dst": mv.dst.id,
                                 "src_slots": P.pack(src_slots), "dst_slots": P.pack(dst_slots), **gens})

    def _route_arena_parts(self, mv, sp, lg, src_slots, dst_slots, per):
        """A move out of the GPU of ``sp``, which writes one arena per order (CAP_OWN_ARENA), whose ``dst_slots`` lie in
        several arenas (_alloc_own spread them): one part per destination arena, every part to ``sp``, each with its
        blocks' source and destination slots in the move's order and their slices of the move's generations and page
        tokens; the move ends with its last part, as one move with all its destination slots."""
        arena = P.split_global_slot(dst_slots)[0]
        gens = self._dst_gens(lg, dst_slots)  # (read_at_pick: each part carries its slots')
        tok = self._src_gens(mv, sp)
        tok = P.unpack(tok["src_gens"], np.uint64) if tok else None
        self.split_moves[mv.id] = {"mv": mv, "dst": dst_slots, "ok": True, "left": set()}
        self._reserve_labels(mv.id, dst_slots)
        self.counters[f"move_{mv.reason}_sent"] += 1
        self.counters["move_arena_split"] += 1
        msg = per.setdefault(sp.name, {"moves": [], "drops": []})
        for a in np.unique(arena).tolist():
            m = arena == a
            pid = next(self._part_ids)
            self.part_of[pid] = mv.id
            self.split_moves[mv.id]["left"].add(pid)
            self.moves[pid] = (mv, dst_slots[m], sp)
            self.counters["move_arena_split_parts"] += 1
            msg["moves"].append({"id": pid, "kind": mv.kind, "reason": mv.reason, "dst": mv.dst.id,
                                 "src_slots": P.pack(src_slots[m]), "dst_slots": P.pack(dst_slots[m]),
                                 **({"dst_gens": P.pack(self._gens_of(lg, dst_slots[m]), np.uint64)} if gens else {}),
                                 **({"src_gens": P.pack(tok[m], np.uint64)} if tok is not None else {})})
