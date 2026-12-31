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
"""The ranks' settings against the deployment profile (``--profile``).

A rank's hello carries the atrium settings in effect in its process (HELLO ``settings``: {variable: [value, source]};
SGLang: adapters/sglang/settings.py ``snapshot``). With a profile, the service compares every rank of a role with the
profile's ``<role>.rank.*`` values (settings.rank_profile: the texts a launcher's environment holds) and reports each
difference: in its log, once per role and variable, when the directory is built (a rank that comes later, at its
hello), with the profile's value and source, the ranks' values and sources and how many ranks have each; and in its
stats (``rank_settings``). A rank whose hello has no ``settings`` (an older atrium, a rank
built without its engine) is counted and named, not compared. Report only: nothing here changes a message. Without a profile
nothing is compared.

Two values agree when they hold the same items, comma-separated, each the same text or the same number ("45,43" and
"45, 43.0"). A variable a rank does not report (not set, and no module of its process reads it) differs from any value.
"""

import collections
from typing import Dict, List, Optional, Sequence, Tuple

#: a rank's settings entry that names no value: the variable is not set, and no module of its process reads it
ABSENT = "absent"
#: how a source is written in the log
SOURCES = {"env": "the environment", "default": "the code's default",
           "unread": "the environment, read by no module of the rank", "engine": "the engine's TRTLLM_KV_HOOKS=atrium",
           ABSENT: "not set, read by no module of the rank"}


def same(want: str, got: Optional[str]) -> bool:
    """Do a profile's value and a rank's agree (the module's docstring)?"""
    if got is None:
        return False
    a, b = ([x.strip() for x in str(v).split(",")] for v in (want, got))
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        try:
            if float(x) == float(y):
                continue
        except ValueError:
            pass
        return False
    return True


def _show(value, source) -> str:
    v = "unset" if value is None else repr(value) if value == "" else value
    return f"{v} ({SOURCES.get(source, source)})"


class RankSettings:
    """The comparison of one service: ``hello`` records each rank's settings (its latest hello), ``flush`` gives the
    log lines not written yet once the directory is built, ``stats`` the record of the stats lines."""

    def __init__(self, expected: Dict[str, Dict[str, Tuple[str, str]]], profile: Sequence[str] = ()):
        #: role -> variable -> (the profile's value, its file:line)
        self.expected = {role: dict(v) for role, v in expected.items()}
        self.profile = list(profile)
        self.seen: Dict[str, Tuple[str, Optional[dict]]] = {}  # rank name -> (role, its hello's settings or None)
        self.logged: set = set()  # (role, variable) logged; (role, None): its ranks without settings
        self.summary = False  # the line that says what was compared is written
        self._dirty = False

    def hello(self, name: str, msg: dict) -> None:
        role = msg.get("role")
        if role in self.expected:  # (ctx and gen ranks; a host daemon has no profile of its own)
            s = msg.get("settings")
            self.seen[name] = (role, s if isinstance(s, dict) else None)
            self._dirty = True

    def _ranks(self, role: str) -> List[dict]:
        return [s for r, s in self.seen.values() if r == role and s is not None]

    def without(self, role: str) -> List[str]:
        return sorted(n for n, (r, s) in self.seen.items() if r == role and s is None)

    def mismatches(self) -> List[dict]:
        """One record per role and variable whose ranks do not all agree with the profile: the profile's value and
        source, and {value, source, n} of the ranks that differ, of ``of`` ranks compared."""
        out = []
        for role in sorted(self.expected):
            ranks = self._ranks(role)
            for var, (want, src) in sorted(self.expected[role].items()):
                got = collections.Counter()
                for s in ranks:
                    e = s.get(var)
                    value, how = (e[0], e[1]) if isinstance(e, (list, tuple)) and len(e) == 2 else (None, ABSENT)
                    if not same(want, value):
                        got[(value, how)] += 1
                if got:
                    rows = sorted(got.items(), key=lambda kv: (-kv[1], str(kv[0])))
                    out.append({"role": role, "variable": var, "profile": want, "profile_source": src,
                                "ranks": [{"value": v, "source": h, "n": n} for (v, h), n in rows],
                                "of": len(ranks)})
        return out

    def flush(self) -> List[str]:
        """The log lines not written yet (call once the directory is built): what was compared (once), each role's
        ranks without settings (once per role), each difference (once per role and variable)."""
        if not self._dirty and self.summary:
            return []
        self._dirty = False
        found = self.mismatches()
        out = []
        if not self.summary:
            self.summary = True
            seen = ", ".join(f"{len(self._ranks(r))} {r}" for r in sorted(self.expected))
            vals = ", ".join(f"{len(v)} {r}" for r, v in sorted(self.expected.items()))
            out.append(f"rank settings against the profile ({', '.join(self.profile) or '-'}; {vals} values): ranks "
                       f"compared {seen}; {len(found)} role and variable pair(s) differ")
        for role in sorted(self.expected):
            names = self.without(role)
            if names and (role, None) not in self.logged:
                self.logged.add((role, None))
                out.append(f"rank settings: {len(names)} {role} rank(s) said hello without their settings (an older "
                           f"atrium, or another engine's adapter): not compared ({', '.join(names[:4])}"
                           f"{', ...' if len(names) > 4 else ''})")
        for m in found:
            key = (m["role"], m["variable"])
            if key in self.logged:
                continue
            self.logged.add(key)
            ranks = "; ".join(f"{_show(r['value'], r['source'])} on {r['n']}" for r in m["ranks"])
            out.append(f"rank settings differ from the profile: {m['role']} {m['variable']}: profile {m['profile']} "
                       f"({m['profile_source']}); ranks: {ranks} of {m['of']} {m['role']} rank(s)")
        return out

    def stats(self) -> dict:
        """The stats lines' ``rank_settings``: the profile, the values compared and the ranks per role, the ranks
        without settings, every difference (``mismatches``)."""
        roles = sorted(self.expected)
        return {"profile": self.profile, "values": {r: len(self.expected[r]) for r in roles},
                "ranks": {r: len(self._ranks(r)) for r in roles}, "without": {r: len(self.without(r)) for r in roles},
                "mismatches": self.mismatches()}
