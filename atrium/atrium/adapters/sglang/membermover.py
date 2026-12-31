# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A context member's flat, split host arena: its share of the instance's host domain (a gang of the members' arenas).

The service allocates gang slots; each member's slot s is slot s of its own arena. A member copies nothing out of its
own HBM: prefill keeps no cache of its own and does no offload.
"""
from .mover import SglMover


class MemberMover(SglMover):
    def __init__(self, layout, device, **kwargs):
        super().__init__(layout, device, "ctx", **kwargs)
        self.layout = layout

    def open(self, arena_bytes=0):
        if arena_bytes < self.page_bytes:
            raise ValueError("context members need a positive host arena for every group")
        super().open()
        self._open_arena(int(arena_bytes), flat=True)
        self.arena["mirror"] = False  # Instance Layouts address linear slots in every member store.
        return self

    def desc(self):
        out = super().desc()
        # Native pages are private. The instance Layout, not arena_regions, describes each host member's pools.
        out["export"] = None
        if self.arena is not None:
            out["arena"].pop("regions")
            out["arena"]["base"] = self.arena["regions"]["blocks"][0]
            out["arena"]["num_slots"] = {str(g.lg): self.arena["slots"] for g in self.layout.groups}
        return out

    def on_ready(self, msg):
        self.own_arena = msg.get("own_arena")
        self.move_deadline_s = float(msg.get("move_deadline_s", 0) or 0)
        self.arenas = {int(a["idx"]): a["owner"] for a in msg.get("arenas", ())}
        self._arena_desc = {int(a["idx"]): a for a in msg.get("arenas", ())}
