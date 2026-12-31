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
"""A plan's class for the service's counters: where a parked admit's cut fell, why a plan reads nothing."""


def park_class(core, plan) -> str:
    """A parked admit's cut, for counters: where in the chain (block 0: a prefix every request may share), the
    location it fell at, and whether the main copy there was a running request's (Directory.cut_running_end)."""
    if plan.cut is None:
        return "nocut"
    full, x, loc, end = plan.cut[0], plan.cut[1], plan.cut[2], core.cut_running_end(plan)
    # (runend: a running request's copy runs through the match's end, as the chain's own previous turn does, or
    # another request whose prompt covers the whole match; runother: it ends before, so the request is another's)
    own = "rest" if end is None else "runend" if end == full else "runother"
    return f"{'b0' if x == 0 else 'tail' if x >= full - 1 else 'mid'}_{loc}_{own}"


def miss_reason(core, plan) -> str:
    """A plan that reads nothing, for counters: no match, a match cut at an excluded location, or a match it could not
    read (no window snapshot, a refused source)."""
    if not plan.matched_blocks and plan.cut is None:
        return "nomatch"
    return f"cut_{park_class(core, plan)}" if plan.cut is not None and plan.resume_blocks == 0 else "matched_unread"
