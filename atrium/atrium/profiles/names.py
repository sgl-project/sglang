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
"""Parameter names a profile may set, and the dimension that owns each.

A profile holds atrium's own settings only, and introduces no new parameter: every name is an existing setting, in
one of these namespaces:

    policy.<field>             PolicyConfig (the service's --set)
    path.<field>               PathConfig (the service's --set)
    service.<flag>             a flag of python3 -m atrium.service (its dest name)
    <role>.rank.<VAR>          an atrium variable of that role's worker processes

The engine's configuration (its arguments, its environment, its parallel shape) is the engine's and its launch
recipe's: a profile never sets or restates it. Atrium checks the part it relies on at
start-up, and reads the facts it needs from the ranks' hello.

Ownership: the first row of OWNERS whose pattern matches a name gives its owner. A facet (one dimension value) may set
only the names its dimension owns; a rule (a pattern of several dimensions) only names owned by a dimension it fixes; a
key's own profile any name. A name with no owner is a load error, so a new name needs an explicit decision.
"""

import dataclasses
import fnmatch
import os
import re
from functools import lru_cache
from typing import Optional, Set

#: (name pattern, owning dimension), first match wins: the specific rows before the role-wide ones
OWNERS = (
    # engine: the adapter's switch and its checksum mode; the core switches made for another engine (core/config.py
    # ENGINE_SWITCHES, but ctx_private_copies, a fact: NEVER), which that engine's facet turns on, so that no key of
    # another engine resolves one
    ("*.rank.TRTLLM_ATRIUM", "engine"),
    ("*.rank.TRTLLM_ATRIUM_CHECKSUM", "engine"),
    ("policy.load_moving_source", "engine"),
    ("policy.move_leased", "engine"),
    ("policy.void_pinned_s", "engine"),
    ("policy.lease_at_read", "engine"),
    ("policy.lease_at_pick", "engine"),
    ("policy.readvice", "engine"),
    ("policy.read_at_pick", "engine"),
    ("policy.transfer_holds", "engine"),
    ("policy.lead_pick_reads", "engine"),
    ("policy.hold_read_plan", "engine"),
    ("policy.tier_sid_words", "engine"),
    ("policy.secondary_held", "engine"),
    ("policy.evict_hint", "engine"),
    ("policy.evict_value", "engine"),
    ("policy.evict_session", "engine"),
    ("policy.evict_session_cost", "engine"),
    ("policy.evict_global", "engine"),
    ("policy.one_pool", "engine"),
    ("policy.one_pool_lru", "engine"),
    ("policy.flip_at_finish", "engine"),
    ("policy.flip_anywhere", "engine"),
    ("policy.gen_demote_targets", "engine"),
    ("policy.lost_main_handover", "engine"),
    # model: what the checkpoint's layers fix (the sliding window's rewind tail)
    ("service.rewind_tokens", "model"),
    ("*.rank.TRTLLM_ATRIUM_REWIND_TOKENS", "model"),
    # system: links, host memory, NICs, the kernel's watermark boost
    ("path.*", "system"),
    ("*.rank.TRTLLM_ATRIUM_HOST_*", "system"),
    ("*.rank.TRTLLM_ATRIUM_NIC*", "system"),
    ("*.rank.TRTLLM_ATRIUM_GEN_LAND_GBPS", "system"),  # (a link's budget: the decode slowdown it costs per GB/s)
    # the roles: their processes and pools
    ("policy.ctx_*", "ctx"),
    ("service.ctx_pool", "ctx"),
    ("ctx.*", "ctx"),
    ("policy.gen_*", "gen"),
    ("service.gen_pool", "gen"),
    ("service.gen", "gen"),
    ("service.instance_main", "gen"),
    ("gen.*", "gen"),
    # workload: value, eviction, priors and predictors: shaped by the reuse distribution
    ("service.policy", "workload"),
    ("service.dedupe_*", "workload"),
    ("policy.*", "workload"),
)

#: never set by a profile: switches a running service refuses (atrium.service SIM_ONLY_SETS) and
#: what a launcher sets per run (addresses, files, counts, tokens)
NEVER = {
    "policy.kind": "simulator only",
    "policy.oracle_level": "simulator only",
    "policy.ablate": "simulator only",
    "service.bind": "per run (the launcher)",
    "service.address_file": "per run (the launcher)",
    "service.expect": "per run (derived from the shape)",
    "service.stats_file": "per run (the launcher)",
    "service.stats_detail": "per run (the launcher: observability)",
    "service.pick_grant_trail": "per run (the launcher: observability)",
    "service.control_probe_s": "per run (the launcher: observability)",
    "service.tail_trace_ms": "per run (the launcher: observability)",
    "service.token": "per run (the launcher)",
    "service.set": "a profile sets policy.* / path.* names",
    "policy.ctx_private_copies": "an engine fact: the service sets it from the ctx ranks' hello (private_copies)",
    "service.profile": "a profile does not name a profile",
}

ROLE_SPACES = ("rank",)
#: a role's namespaces of the engine's configuration, which a profile does not hold (the engine's recipe does)
ENGINE_SPACES = ("engine", "engine_env", "shape")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # atrium/


def owner(name: str) -> Optional[str]:
    for pat, dim in OWNERS:
        if fnmatch.fnmatchcase(name, pat):
            return dim
    return None


@lru_cache(maxsize=1)
def _config_fields():
    from atrium.core.config import PathConfig, PolicyConfig

    return ({f.name for f in dataclasses.fields(PolicyConfig)}, {f.name for f in dataclasses.fields(PathConfig)})


def _sources():
    for d, _dirs, files in os.walk(_ROOT):
        for f in files:
            if f.endswith(".py"):
                with open(os.path.join(d, f), encoding="utf-8") as fh:
                    yield fh.read()


@lru_cache(maxsize=1)
def service_flags() -> Set[str]:
    """The service's flags (dest names), read off its argument parser's source."""
    with open(os.path.join(_ROOT, "service", "main.py"), encoding="utf-8") as fh:
        return {m.replace("-", "_") for m in re.findall(r'add_argument\(\s*"--([a-z0-9-]+)"', fh.read())}


@lru_cache(maxsize=1)
def atrium_variables() -> Set[str]:
    """Every TRTLLM_ATRIUM* / ATRIUM_* name the atrium package's source names, in code or in its docstrings (some are
    built from a stem: TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB + "_WORKER"). Its readers are the reference."""
    names = set()
    for text in _sources():
        names.update(re.findall(r"\b(TRTLLM_ATRIUM(?:_[A-Z0-9_]*[A-Z0-9])?|ATRIUM_[A-Z0-9_]*[A-Z0-9])\b", text))
    return names


def check_value(name: str, value) -> Optional[str]:
    """Why ``value`` does not fit the PolicyConfig / PathConfig field ``name`` sets (its declared type; a tuple's
    elements too, where it declares theirs), or None."""
    head, _, rest = name.partition(".")
    if head not in ("policy", "path"):
        return None
    from atrium.core.config import PathConfig, PolicyConfig, declared

    cls = PolicyConfig if head == "policy" else PathConfig
    if rest not in cls.__dataclass_fields__:
        return None
    kind, elem = declared(cls, rest)
    ok = {bool: lambda v: isinstance(v, bool),
          int: lambda v: isinstance(v, int) and not isinstance(v, bool),
          float: lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
          str: lambda v: isinstance(v, str),
          tuple: lambda v: isinstance(v, list)}
    t = str(cls.__dataclass_fields__[rest].type)
    if kind in ok and not ok[kind](value):
        return f"{name}: {value!r} is not a {t}"
    if kind is tuple and elem in ok and not all(ok[elem](x) for x in value):
        return f"{name}: {value!r} is not a {t}"
    return None


def check(name: str) -> Optional[str]:
    """Why ``name`` is not a parameter a profile may set, or None."""
    if name in NEVER:
        return f"{name}: never in a profile ({NEVER[name]})"
    head, _, rest = name.partition(".")
    if not rest:
        return f"{name}: no namespace"
    if head == "policy":
        return None if rest in _config_fields()[0] else f"{name}: not a PolicyConfig field"
    if head == "path":
        return None if rest in _config_fields()[1] else f"{name}: not a PathConfig field"
    if head == "service":
        return None if rest in service_flags() else f"{name}: not a flag of atrium.service"
    if head in ("ctx", "gen"):
        space, _, var = rest.partition(".")
        if space in ENGINE_SPACES:
            return (f"{name}: the engine's configuration belongs to its launch recipe, not to a profile (atrium checks "
                    f"its contract at start-up)")
        if space not in ROLE_SPACES or not var:
            return f"{name}: want {head}.<{'|'.join(ROLE_SPACES)}>.<name>"
        if var not in atrium_variables():
            return f"{name}: {var} is not an atrium variable of this tree"
        return None
    return f"{name}: unknown namespace {head!r}"


# ------------------------------------------------------------------------------------- silicon profiles: the regime
#: what fixes a silicon profile version's step-time function besides its key. The key names the
#: engine build family, the model, the system and the role's layout; the regime records, as data, the exact build and
#: the settings that change the kernels or the steps. Each field: (its types, what it is). None: not recorded when the
#: profile was fitted (a projection that needs it asks for it).
REGIME = {
    "build": ((str,), "the engine's exact build: its image or commit"),
    "kernels": ((dict,), "the attention and MoE backends and the fingerprint of the settings that change kernels"),
    "kv_dtype": ((str,), "the KV cache's dtype"),
    "mtp": ((dict,), "speculative decoding: its method and draft length, and the acceptance mode (with its rate when "
                     "forced)"),
    "cuda_graphs": ((dict,), "the captured CUDA-graph batch sizes per role, and padding"),
    "power_cap_w": ((int, float), "the GPU power cap, in W"),
}


def check_regime(regime) -> list:
    """What is wrong with a silicon profile version's regime: unknown or missing fields, wrong types (None is
    allowed: not recorded)."""
    if not isinstance(regime, dict):
        return [f"regime: a table of {sorted(REGIME)}, not {type(regime).__name__}"]
    out = [f"regime: unknown field {k!r}" for k in sorted(set(regime) - set(REGIME))]
    out += [f"regime: missing field {k!r} ({REGIME[k][1]})" for k in REGIME if k not in regime]
    for k, (types, _) in REGIME.items():
        v = regime.get(k)
        if v is not None and (not isinstance(v, types) or isinstance(v, bool)):
            out.append(f"regime: {k} is {type(v).__name__}, not {'/'.join(t.__name__ for t in types)}")
    return out
