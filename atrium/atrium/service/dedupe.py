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
"""The in-flight dedupe's parked admits: an admit whose next blocks another registered request is computing waits
for that request's prefill report (or its end, or its own wait running out), then is looked up again. A mixin of
``Orders`` (orders.py)."""


class Dedupe:
    """Admits parked on a request in flight (``dd_parked``: its ref -> [(participant, admit)])."""

    def _dedupe_park(self, name, msg, keys, now) -> bool:
        """In-flight dedupe: True when the admit waits for the registered request computing its next blocks."""
        core = self.core
        pp = core.lookup(keys, now, _observe=False, exclude_roles=self._unread())
        if pp.pending_ref is None or pp.pending_blocks * self.cfg.tokens_per_block < self.dedupe_min_tokens:
            return False
        # the quota counts the rank's active requests that wait (its rank would idle on them); a staged admit (a queued
        # request: ADMIT "staged") neither counts nor is held back by it: its wait is bounded by the rank's staging
        # budget and TTL, and it never takes a place an active request needs (once ACTIVE, it counts)
        staged = bool(msg.get("staged"))
        if not staged and sum(n == name and not m.get("staged") for lst in self.dd_parked.values()
                              for n, m in lst) >= self.dedupe_max_per_rank:
            self.counters["dedupe_rank_full"] += 1  # its rank would idle on waiters: computes
            return False
        if staged:
            self.counters["dedupe_parked_staged"] += 1
        self.counters["dedupe_parked"] += 1
        self.counters["dedupe_parked_blocks"] += int(pp.pending_blocks)
        self.dd_parked.setdefault(pp.pending_ref, []).append(
            (name, dict(msg, _dd_done=True, _dd_t0=now, _dd_until=now + self.dedupe_wait_s,
                        _dd_q0=pp.resume_blocks)))
        return True

    def _dedupe_release(self, ref, now, out, why: str) -> None:
        """Admits waiting for request `ref` (its prefill report came, it ended, or their wait ran out): looked up
        again."""
        lst = self.dd_parked.pop(ref, None)
        if not lst:
            return
        for name, msg in lst:
            self.counters[f"dedupe_released_{why}"] += 1
            self.counters["dedupe_wait_ms"] += int(1e3 * (now - msg["_dd_t0"]))
            before = self.counters["plan_hit_blocks"]
            self._on_admit(name, msg, now, out)
            if why == "prefill":  # the resume point it gained by waiting (its plan's q less the one before the wait)
                q = self.counters["plan_hit_blocks"] - before
                self.counters["dedupe_gained_blocks"] += max(0, q - msg.get("_dd_q0", 0))

    def _dedupe_drop(self, name, req) -> None:
        for ref in list(self.dd_parked):
            keep = [(n, m) for n, m in self.dd_parked[ref] if not (n == name and m["req"] == req)]
            if len(keep) < len(self.dd_parked[ref]):
                self.counters["dedupe_dropped"] += len(self.dd_parked[ref]) - len(keep)
                if keep:
                    self.dd_parked[ref] = keep
                else:
                    del self.dd_parked[ref]

    def _dedupe_expire(self, now, out) -> None:
        for ref in [k for k, lst in self.dd_parked.items() if any(m["_dd_until"] <= now for _, m in lst)]:
            lst = self.dd_parked.pop(ref)
            keep = [(n, m) for n, m in lst if m["_dd_until"] > now]
            if keep:
                self.dd_parked[ref] = keep
            for name, msg in lst:
                if msg["_dd_until"] <= now:
                    self.counters["dedupe_released_timeout"] += 1
                    self.counters["dedupe_wait_ms"] += int(1e3 * (now - msg["_dd_t0"]))
                    self._on_admit(name, msg, now, out)
