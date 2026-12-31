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
"""A role's rank settings from a profile, as the environment of its worker processes:
the ``<role>.rank.*`` values a key (or one facet) resolves to, one shell line each,

    export NAME="${NAME:-value}"  # deployments/<file>.toml:<line>

which a launcher evaluates before it starts a role's workers (``eval "$(python3 -m atrium.profiles env KEY --role
ctx)"``, or ``source`` of a file of them). A variable the launcher's environment already sets, to anything but the
empty text, keeps its value: the recipe's own environment wins, the profile fills what it leaves unset.

A value is written in the form the rank parses (the reader of each variable): a list as its elements joined by commas
([48, 46] -> "48,46": a per-NUMA-node reserve), true / false as 1 / 0 (the rank's switches turn on at "1"), a whole
number as its digits (4.2e6 -> "4200000", which an int() parse takes), any other number or text as Python writes it.
The service compares what each rank had (its hello's settings) with these same texts
(service/ranksettings.py).

    python3 -m atrium.profiles env KEY|DIMENSION=VALUE --role ctx|gen
"""

from typing import Dict, List, Optional

from . import load
from .key import ROLES
from .resolve import Value


def rank_form(value) -> str:
    """A profile value as the environment holds it for the rank (the module's docstring)."""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (list, tuple)):
        return ",".join(rank_form(x) for x in value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def rank_values(spec: str, role: str, root: Optional[str] = None) -> Dict[str, Value]:
    """{variable: its Value} of a key's (or one facet's, ``DIMENSION=VALUE``) ``<role>.rank.*`` names."""
    if role not in ROLES:
        raise ValueError(f"role {role!r}: one of {', '.join(ROLES)}")
    pre = f"{role}.rank."
    lo = load.load(spec, root, spaces=(f"{role}.rank",))
    return {n[len(pre):]: v for n, v in sorted(lo.values.items())}


def _quoted(text: str) -> str:
    """``text`` as the word of a double-quoted ``${NAME:-word}``: a backslash before each of \\ " $ ` }."""
    return "".join("\\" + c if c in '\\"$`}' else c for c in text)


def env_lines(spec: str, role: str, root: Optional[str] = None) -> List[str]:
    """The shell lines of a role's rank settings (the module's docstring), a header comment first."""
    vals = rank_values(spec, role, root)
    out = [f"# atrium rank settings of {spec.strip()}, role {role}: {len(vals)} values (python3 -m atrium.profiles "
           f"env); a variable already set in the environment keeps its value"]
    for name, v in vals.items():
        out.append(f'export {name}="${{{name}:-{_quoted(rank_form(v.value))}}}"  # {v.source}')
    return out
