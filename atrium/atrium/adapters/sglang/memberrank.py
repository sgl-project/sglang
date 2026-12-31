# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The service channel of one head-sliced context member; native ownership stays on the scheduler thread.

READY refreshes metadata without replacing the controller. Every queued command carries the generation observed
by this thread, and every member reports its own part through the existing hung/ended and carrying protocol.
A member publishes nothing: prefill keeps no cache of its own.
"""
from atrium.service import protocol as P

from .rank import SglRank


class MemberRank(SglRank):
    def __init__(self, cfg, channel_factory, *, groups, logical, **kwargs):
        super().__init__(cfg, channel_factory, **kwargs)
        self.groups, self.logical = groups, logical
        self.control = None
        self.instance_ready = None
        self.ready_msg = None
        self.go_count = 0
        self.go_boot = None
        self.free_groups = {str(g["lg"]): logical[g["lg"]] * g["num_slots"] for g in groups}
        self.free_fn = lambda: 0  # periodic FREE uses the last scheduler-thread group report

    def _degrade(self, why):
        super()._degrade(why)
        if self.control is not None:
            self.control.wake()

    def hello_msg(self):
        msg = super().hello_msg()
        msg.pop("kv_bufs", None)
        msg.update(groups=self.groups, pool_capacity={str(g["lg"]): g["page_bytes"] * g["num_slots"]
                                                     for g in self.groups},
                   instance={"name": self.cfg.group_name, "member": self.cfg.stage,
                             "members": self.cfg.nstages},
                   kv_logical={str(k): v for k, v in self.logical.items()})
        return msg

    def _m_ready(self, msg):
        if msg.get("boot") is not None and msg["boot"] != self.boot:
            return super()._m_ready(msg)
        super()._m_ready(msg)
        self.instance_ready = dict(msg["instance"])
        self.ready_msg = dict(msg)
        self.ch.send({"t": "tp_ready", "member": self.cfg.stage})
        self.control.wake()

    def _m_refused(self, msg):
        super()._m_refused(msg)
        self.control.wake()

    def _m_tpgo(self, msg):
        if self.ready and not self.degraded and not self.refused:
            self.go_count += 1
            self.go_boot = self.boot
            self.control.wake()

    def _m_plan(self, msg):
        self.control.queue("plan", msg)

    def _m_ack(self, msg):
        self.control.queue("ack", msg)

    def _m_orders(self, msg):
        self.control.queue("orders", {k: v for k, v in msg.items() if k != "moves"})
        for move in msg.get("moves", ()):
            self._start_move(move)

    def _start_move(self, move):
        token = self._token()
        self._moves[token] = (int(move["id"]), self.boot)
        if "mv" not in move:
            t = self._clock()
            self._move_done(token, False, 0, t, t)
            return
        slots = P.unpack(move["dst_slots"])
        if len(slots):
            self._move_dst[token] = int(slots[0]) >> P.ARENA_SHIFT
        self.control.queue("part", {"token": token, "move": dict(move)})

    def enqueue(self, generation, kind, value):
        self._inq.append((kind, generation, value))
        if self.ch is not None:
            self.ch.wake()

    def _do(self, item):
        if item[0] == "member_decline":
            self.ch.send(item[2])
        elif item[0] == "member_result":
            _, _, value = item
            token, ok, why = value
            if why:
                self.say(f"member part not posted: {why}")
            t = self._clock()
            self._move_done(token, ok, 0, t, t)
        else:
            super()._do(item)

    def _send_free(self):
        self.ch.send({"t": P.FREE, "free": dict(self.free_groups)})
        self._last_free = self._clock()
