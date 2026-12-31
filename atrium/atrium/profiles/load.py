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
"""The one loader of profiles for the processes that apply them: the service (``--profile``).

It reads through the resolver (resolve.py), so the files' format and their checks (ownership, names, value types)
stay one schema. It returns the values a process applies, each with the file:line it came from and what it replaced.
The process applies them first and its own command line wins; each caller prints both.

    load("trtllm/<model>/gb300-nvl72/dep4/dep16/agentx")             a key: its facets, rules and key profiles
    load("workload=agentx")                                          one facet alone, DIMENSION=VALUE (no key needed)
    facet("workload", "agentx")                                      the same

``spaces`` selects the namespaces returned (names.py): by default ``policy``, ``path`` and ``service``, what the
service applies; a role's ``ctx.rank`` or ``gen.engine`` are other processes' names. A spec names a
dimension and a value (or all six, a key), ``spaces`` a section.
"""

import functools
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

from .key import DIMENSIONS, Key
from .resolve import Resolver, Value, _fmt

#: what the service applies: PolicyConfig and PathConfig fields, the service's flags
SPACES = ("policy", "path", "service")
_DIM_SPEC = re.compile(r"^\s*([a-z]+)\s*=\s*([a-z0-9][a-z0-9-]*)\s*$")


@dataclass(frozen=True)
class Loaded:
    spec: str  # what was loaded: a key, or DIMENSION=VALUE
    values: Dict[str, Value]  # dotted name -> its value, source, how it applied and what it replaced
    other: int = 0  # values of the profile outside the selected namespaces (other processes' names)

    def space(self, ns: str) -> Dict[str, Any]:
        """{name within the namespace: value} of one namespace (``policy``: PolicyConfig field names)."""
        pre = ns + "."
        return {n[len(pre):]: v.value for n, v in self.values.items() if n.startswith(pre)}

    def lines(self) -> List[str]:
        """One line per value: its name, the value, the file:line it came from and how it applied."""
        w = max((len(n) for n in self.values), default=0)
        return [f"{n:<{w}}  {_fmt(v.value)}  <- {v.source} [{v.via}]" for n, v in sorted(self.values.items())]


def parse(spec: str) -> Union[Key, Tuple[str, str]]:
    """A spec: a key (``engine/model/system/ctx/gen/workload``), or one facet as ``DIMENSION=VALUE``."""
    m = _DIM_SPEC.match(spec)
    if m:
        if m.group(1) not in DIMENSIONS:
            raise ValueError(f"profile {spec!r}: {m.group(1)!r} is not a dimension ({', '.join(DIMENSIONS)})")
        return m.group(1), m.group(2)
    if "=" in spec:
        raise ValueError(f"profile {spec!r}: want a key ({'/'.join(DIMENSIONS)}) or DIMENSION=VALUE")
    return Key.parse(spec)


@functools.lru_cache(maxsize=4)
def _resolver(root: Optional[str]) -> Resolver:
    return Resolver(root)  # (every facet, rule and key file, read once per process)


def load(spec: str, root: Optional[str] = None, spaces: Optional[Tuple[str, ...]] = SPACES) -> Loaded:
    """The values a key or one facet sets in ``spaces`` (None: every namespace); ``root``: the deployments folder
    (default: ATRIUM_DEPLOYMENTS, else the source tree's; resolve.default_root). A folder that does not load, a missing facet or key, raise ValueError."""
    what = parse(spec)
    r = _resolver(root)
    values = r.resolve(what).values if isinstance(what, Key) else r.facet_values(*what)
    keep = {n: v for n, v in values.items()
            if spaces is None or any(n == s or n.startswith(s + ".") for s in spaces)}
    return Loaded(spec.strip(), keep, len(values) - len(keep))


def facet(dimension: str, value: str, root: Optional[str] = None,
          spaces: Optional[Tuple[str, ...]] = SPACES) -> Loaded:
    """One facet's values alone (a role's layout family facet first): load(f"{dimension}={value}")."""
    return load(f"{dimension}={value}", root, spaces)
