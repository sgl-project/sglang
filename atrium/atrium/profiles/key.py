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
"""The key of a deployment: six dimensions, ``engine/model/system/ctx/gen/workload``.

A dimension may be part of the key only if it is known before the deployment starts, constant for its life, and it
changes which code runs or a measured input of its profile (the hardware, the layout's structure, the workload's
statistics). Tuning knobs are values of a profile, never dimensions.
"""

import fnmatch
import re
from dataclasses import dataclass
from typing import Optional, Tuple

DIMENSIONS = ("engine", "model", "system", "ctx", "gen", "workload")
ROLES = ("ctx", "gen")
_VALUE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_PATTERN = re.compile(r"^(\*|[a-z0-9][a-z0-9-]*\*?)$")
_LAYOUT = re.compile(r"^([a-z]+)(\d*)$")


@dataclass(frozen=True)
class Key:
    engine: str
    model: str
    system: str
    ctx: str
    gen: str
    workload: str

    @staticmethod
    def parse(text: str) -> "Key":
        parts = text.strip().strip("/").split("/")
        if len(parts) != len(DIMENSIONS):
            raise ValueError(f"key {text!r}: {len(parts)} parts, want {len(DIMENSIONS)} ({'/'.join(DIMENSIONS)})")
        for d, v in zip(DIMENSIONS, parts):
            if not _VALUE.match(v):
                raise ValueError(f"key {text!r}: {d} {v!r} is not lowercase [a-z0-9-]")
        return Key(*parts)

    def __str__(self) -> str:
        return "/".join(self.values())

    def values(self) -> Tuple[str, ...]:
        return tuple(getattr(self, d) for d in DIMENSIONS)

    def layout(self, role: str) -> Tuple[str, Optional[int]]:
        """The parallel layout of one role's servers: ("dwdp", 16) for ``dwdp16``, ("none", None) for ``none``."""
        m = _LAYOUT.match(getattr(self, role))
        if not m:
            raise ValueError(f"key {self}: {role} layout {getattr(self, role)!r} is not <family><size>")
        return m.group(1), (int(m.group(2)) if m.group(2) else None)


@dataclass(frozen=True)
class Pattern:
    """A key with wildcards, per dimension: an exact value, ``*`` (any), or a family glob such as ``dwdp*``."""
    parts: Tuple[str, ...]

    @staticmethod
    def parse(text: str) -> "Pattern":
        parts = tuple(text.strip().strip("/").split("/"))
        if len(parts) != len(DIMENSIONS):
            raise ValueError(f"pattern {text!r}: {len(parts)} parts, want {len(DIMENSIONS)}")
        for d, v in zip(DIMENSIONS, parts):
            if not _PATTERN.match(v):
                raise ValueError(f"pattern {text!r}: {d} {v!r} is not a value, '*' or '<prefix>*'")
        return Pattern(parts)

    def __str__(self) -> str:
        return "/".join(self.parts)

    def matches(self, key: Key) -> bool:
        return all(fnmatch.fnmatchcase(v, p) for p, v in zip(self.parts, key.values()))

    def fixed(self) -> Tuple[str, ...]:
        """The dimensions this pattern constrains (an exact value or a family glob)."""
        return tuple(d for d, p in zip(DIMENSIONS, self.parts) if p != "*")

    def specificity(self) -> int:
        """2 per exact value, 1 per family glob, 0 per ``*``: a more specific pattern applies later (it wins)."""
        return sum(0 if p == "*" else 1 if p.endswith("*") else 2 for p in self.parts)


# ------------------------------------------------------------------------------------------- one key space: silicon
_REF = re.compile(r"^(?P<key>[a-z0-9-]+(?:/[a-z0-9-]+){3})@(?P<n>[1-9]\d*)$")


def silicon_key(key: Key, role: str, family: str) -> str:
    """``<engine build family>/<model>/<system>/<role>-<layout>``: the key of the step-time profile one role of the
    deployment ``key`` uses. ``family`` is the engine build the profile was measured on (say
    ``trtllm-kvpool``): the deployment key's engine does not tell builds apart, so the index records it per deployment;
    it must be that engine or one of its builds."""
    if role not in ROLES:
        raise ValueError(f"role {role!r}: want one of {ROLES}")
    if not _VALUE.match(family) or not (family == key.engine or family.startswith(key.engine + "-")):
        raise ValueError(f"family {family!r} is not engine {key.engine!r} or one of its builds")
    return f"{family}/{key.model}/{key.system}/{role}-{getattr(key, role)}"


@dataclass(frozen=True)
class ProfileRef:
    """One version of a silicon profile, ``<silicon key>@N`` (N from 1; a version never changes once registered)."""
    key: str
    version: int

    @staticmethod
    def parse(text: str) -> "ProfileRef":
        m = _REF.match(text.strip())
        if not m:
            raise ValueError(f"profile {text!r}: want <family>/<model>/<system>/<role>-<layout>@N")
        role = m.group("key").rsplit("/", 1)[1].split("-", 1)[0]
        if role not in ROLES:
            raise ValueError(f"profile {text!r}: the last part starts with a role ({'/'.join(ROLES)})")
        return ProfileRef(m.group("key"), int(m.group("n")))

    def __str__(self) -> str:
        return f"{self.key}@{self.version}"
