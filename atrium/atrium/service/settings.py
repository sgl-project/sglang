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
"""The service's settings from its command line and a deployment profile (``--profile``, atrium/profiles/load.py).

A profile's values apply first: its ``policy.*`` and ``path.*`` names as ``--set`` sets them, its ``service.*`` names
as their flags. An explicit ``--set`` of the same field, or a flag given on the command line, wins. With a profile,
every value it or ``--set`` gives is printed at start-up with where it came from; a key's names for other processes
(``ctx.*``, ``gen.*``: the ranks' variables, the engines' arguments) are counted, not applied here. Without a profile
nothing is printed and ``--set`` is what it was.

The ranks' values of a profile (``<role>.rank.*``, ``rank_profile``) are what the service compares the ranks' hellos
with (ranksettings.py): it reports every difference and applies nothing."""
import argparse
from typing import Dict, List, Optional, Sequence, Set, Tuple


def parse_set(kv: str):
    """One --set KEY=VALUE: true / false (yes / no, on / off), an int, a float, else the text."""
    k, _, v = kv.partition("=")
    v = v.strip()
    if v.lower() in ("true", "yes", "on"):
        return k.strip(), True
    if v.lower() in ("false", "no", "off"):
        return k.strip(), False
    for cast in (int, float):
        try:
            return k.strip(), cast(v)
        except ValueError:
            pass
    return k.strip(), v


def given(ap: argparse.ArgumentParser, argv: Optional[Sequence[str]]) -> Set[str]:
    """The flags (dest names) the command line gives, whatever their values: a flag given with its default value
    still wins over a profile."""
    saved = [(act, act.default) for act in ap._actions]
    try:
        for act, _ in saved:
            act.default = argparse.SUPPRESS
        ns, _ = ap.parse_known_args(argv)
    finally:
        for act, default in saved:
            act.default = default
    return set(vars(ns))


def resolve(ap: argparse.ArgumentParser, a: argparse.Namespace,
            argv: Optional[Sequence[str]] = None) -> Tuple[dict, List[str]]:
    """(the core switches by field name, the start-up lines). ``a.profile`` (specs, a later one wins) applies first;
    its service.* values become the flags of ``a`` that ``argv`` does not give; ``a.set`` wins over its policy.* and
    path.* values. A value a flag refuses (its type, its choices) raises ValueError."""
    from atrium.core.config import KEY_ALIASES

    sets = {}
    for kv in a.set:
        k, v = parse_set(kv)
        sets[KEY_ALIASES.get(k, k)] = v  # (old key names, as the service's own --set)
    if not a.profile:
        return sets, []
    from atrium.profiles import load

    acts = {act.dest: act for act in ap._actions}
    explicit = given(ap, argv)
    prof, other, lines = {}, 0, []
    for spec in a.profile:
        lo = load.load(spec)
        prof.update(lo.values)
        other += lo.other
        lines.append(f"profile {lo.spec}: {len(lo.values)} values for the service (a later profile, an explicit --set "
                     f"or flag wins)")
    out = {}
    for name, v in sorted(prof.items()):
        ns, _, k = name.partition(".")
        src = f"{v.source} [{v.via}]"
        if ns == "service":
            act = acts.get(k)
            if act is None:
                raise ValueError(f"profile: {name} is not a flag of this service")
            if k in explicit:
                lines.append(f"  {name} = {getattr(a, k)!r} <- the command line (profile: {v.value!r} <- {src})")
                continue
            val = act.type(v.value) if act.type is not None else v.value
            if act.choices is not None and val not in act.choices:
                raise ValueError(f"profile: {name} = {val!r} is not one of {list(act.choices)} ({src})")
            setattr(a, k, val)
        elif k in sets:
            lines.append(f"  {name} = {sets[k]!r} <- --set (profile: {v.value!r} <- {src})")
            continue
        else:
            out[k] = v.value
        lines.append(f"  {name} = {v.value!r} <- {src}")
    lines += [f"  {k} = {v!r} <- --set" for k, v in sets.items() if not {f"policy.{k}", f"path.{k}"} & set(prof)]
    if other:
        lines.append(f"  ({other} values of the profile name other processes (ctx.*, gen.*): not applied here; the "
                     f"ranks' settings are compared with their <role>.rank.* values once the directory is built)")
    return dict(out, **sets), lines


def rank_profile(specs: Sequence[str]) -> Dict[str, Dict[str, Tuple[str, str]]]:
    """{role: {variable: (its value as the rank's environment holds it, the file:line it came from)}} of the profiles'
    ``<role>.rank.*`` values, a later profile winning (atrium/profiles/rankenv.py: the texts ``python3 -m
    atrium.profiles env`` writes). A profile that does not load raises ValueError."""
    from atrium.profiles import rankenv
    from atrium.profiles.key import ROLES

    out: Dict[str, Dict[str, Tuple[str, str]]] = {role: {} for role in ROLES}
    for spec in specs:
        for role in ROLES:
            for var, v in rankenv.rank_values(spec, role).items():
                out[role][var] = (rankenv.rank_form(v.value), v.source)
    return out
