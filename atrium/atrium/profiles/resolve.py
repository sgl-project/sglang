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
"""A key's profile, resolved from the files under ``deployments/``.

    deployments/facets/<dimension>/<value>.toml     one per dimension value: the names its dimension owns, and the
                                                    facts behind them
    deployments/rules/<name>.toml                   match = "<pattern>": an interaction of the dimensions it fixes
    deployments/keys/<key>/profile.toml             one per key that runs: status, inherits, its own values, baseline

The files hold atrium's own settings ([set.*]) and the measured facts behind them ([facts]: evidence a person reads,
which no process reads). The engine's configuration is not here (names.py), nor anything the engine reports at
start-up.

Resolution, later layers win: the code defaults; the six facets of the key (engine, model, system, ctx, gen, workload;
for a role, its layout family's facet first, ``ctx/dwdp.toml`` before ``ctx/dwdp8.toml``, and the family's alone
when the size has no facet of its own); the matching rules, the less specific first; the key's ``inherits`` chain (at
most two links), then the key itself. Every value keeps the file:line it came from and what it replaced. Two rules of
equal specificity that set one name to different values are a load error, as is a facet that sets a name its
dimension does not own, or a table the format does not have.
"""

import dataclasses
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from . import names
from .key import DIMENSIONS, ROLES, Key, Pattern

try:
    import tomllib
except ImportError:  # (Python < 3.11)
    import tomli as tomllib

#: the tables each kind of file may have
TABLES = {"facet": {"set", "facts"}, "rule": {"match", "set", "facts"},
          "key": {"key", "status", "inherits", "set", "baseline", "facts"}}
STATUSES = ("maintained", "experimental")
MAX_INHERITS = 2
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#: the deployments folder by name, for an atrium that runs from its package alone (a payload or an install without the
#: source tree beside it): the folder shipped with it
DEPLOYMENTS_ENV = "ATRIUM_DEPLOYMENTS"
_HEADER = re.compile(r"^\s*\[\[?\s*([^\]]+?)\s*\]\]?\s*(#.*)?$")
_ASSIGN = re.compile(r'^\s*((?:"[^"]*"|[A-Za-z0-9_-]+)(?:\s*\.\s*(?:"[^"]*"|[A-Za-z0-9_-]+))*)\s*=')


@dataclass(frozen=True)
class Value:
    value: Any
    source: str  # file:line, relative to the repository
    via: str  # "facet <dimension>", "rule <pattern>", "key", "inherits <key>"
    replaced: Tuple[Tuple[Any, str], ...] = ()  # (value, source) of what it overrode, the earliest first


@dataclass(frozen=True)
class Profile:
    key: Key
    status: str
    values: Dict[str, Value]
    facts: Dict[str, dict]  # name -> {value, unit, source} with the file it was read from (evidence, read by no process)
    baseline: Optional[dict]
    files: Tuple[str, ...]  # every file the resolution read, in order


@dataclass
class _File:
    path: str  # relative to the repository
    data: dict
    lines: Dict[str, int] = field(default_factory=dict)

    def where(self, name: str) -> str:
        return f"{self.path}:{self.lines.get(name, 1)}"


def _key_text(raw: str) -> str:
    return ".".join(p.strip().strip('"') for p in re.findall(r'"[^"]*"|[^.]+', raw))


def _line_index(text: str) -> Dict[str, int]:
    """Dotted name -> line, for every assignment at the start of a line (headers give the prefix)."""
    out, prefix = {}, ""
    for i, line in enumerate(text.splitlines(), 1):
        h = _HEADER.match(line)
        if h:
            prefix = _key_text(h.group(1))
            out.setdefault(prefix, i)
            continue
        a = _ASSIGN.match(line)
        if a:
            name = _key_text(a.group(1))
            out.setdefault(f"{prefix}.{name}" if prefix else name, i)
    return out


def _flatten(d: dict, prefix: str = "") -> Dict[str, Any]:
    out = {}
    for k, v in d.items():
        name = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten(v, name))
        else:
            out[name] = v
    return out


def _put(values: Dict[str, "Value"], files: List[str], f: _File, via: str) -> None:
    """Apply one file's ``set`` values over ``values`` (a later file wins), keeping what each replaced."""
    files.append(f.path)
    for name, v in _flatten(f.data.get("set", {})).items():
        old = values.get(name)
        replaced = old.replaced + ((old.value, old.source),) if old is not None else ()
        values[name] = Value(v, f.where("set." + name), via, replaced)


def default_root(environ=None) -> str:
    """The deployments folder read when none is given: ``DEPLOYMENTS_ENV`` when set, else the source tree's
    (``deployments/`` beside the package)."""
    environ = os.environ if environ is None else environ
    return environ.get(DEPLOYMENTS_ENV) or os.path.join(REPO, "deployments")


class Resolver:
    """Loads every facet, rule and key under ``root`` (default: ``default_root``) once; ``errors`` holds what failed
    to load, a missing folder first of all."""

    def __init__(self, root: Optional[str] = None):
        self.root = os.path.abspath(root or default_root())
        self.base = os.path.dirname(self.root)
        self.errors: List[str] = []
        self.facets: Dict[Tuple[str, str], _File] = {}
        self.rules: List[Tuple[Pattern, _File]] = []
        self.key_files: Dict[Key, _File] = {}
        self._load()

    # ------------------------------------------------------------------------------------------ loading
    def _read(self, path: str) -> Optional[_File]:
        rel = os.path.relpath(path, self.base)
        try:
            with open(path, "rb") as f:
                raw = f.read()
            data = tomllib.loads(raw.decode("utf-8"))
        except (OSError, ValueError) as exc:
            self.errors.append(f"{rel}: {exc}")
            return None
        return _File(rel, data, _line_index(raw.decode("utf-8")))

    def _load(self) -> None:
        if not os.path.isdir(self.root):
            self.errors.append(f"no deployments folder at {self.root}: an atrium that runs from its package alone reads "
                               f"the one shipped with it, named by {DEPLOYMENTS_ENV}")
            return
        fdir = os.path.join(self.root, "facets")
        for dim in sorted(os.listdir(fdir)) if os.path.isdir(fdir) else []:
            if dim not in DIMENSIONS:
                self.errors.append(f"facets/{dim}: not a dimension ({', '.join(DIMENSIONS)})")
                continue
            for fn in sorted(os.listdir(os.path.join(fdir, dim))):
                if fn.endswith(".toml"):
                    f = self._read(os.path.join(fdir, dim, fn))
                    if f is not None:
                        self.facets[(dim, fn[:-5])] = f
                        self._check_facet(dim, fn[:-5], f)
        rdir = os.path.join(self.root, "rules")
        for fn in sorted(os.listdir(rdir)) if os.path.isdir(rdir) else []:
            if fn.endswith(".toml"):
                f = self._read(os.path.join(rdir, fn))
                if f is None:
                    continue
                try:
                    pat = Pattern.parse(str(f.data.get("match", "")))
                except ValueError as exc:
                    self.errors.append(f"{f.path}: {exc}")
                    continue
                if len(pat.fixed()) < 2:
                    self.errors.append(f"{f.path}: a rule fixes two dimensions or more (one is a facet's job)")
                self._check_tables(f, "rule")
                self.rules.append((pat, f))
                self._check_names(f, allowed=set(pat.fixed()), what=f"rule {pat}")
        kdir = os.path.join(self.root, "keys")
        for d, _dirs, files in os.walk(kdir):
            if "profile.toml" not in files:
                continue
            f = self._read(os.path.join(d, "profile.toml"))
            if f is None:
                continue
            try:
                key = Key.parse(os.path.relpath(d, kdir).replace(os.sep, "/"))
            except ValueError as exc:
                self.errors.append(f"{f.path}: the folder is not a key: {exc}")
                continue
            if f.data.get("key") != str(key):
                self.errors.append(f"{f.path}: key = {f.data.get('key')!r}, its folder says {str(key)!r}")
            if f.data.get("status") not in STATUSES:
                self.errors.append(f"{f.path}: status is one of {STATUSES}")
            self.key_files[key] = f
            self._check_tables(f, "key")
            self._check_names(f, allowed=set(DIMENSIONS), what="key")

    def _check_names(self, f: _File, allowed: Set[str], what: str) -> None:
        for name, value in _flatten(f.data.get("set", {})).items():
            why = names.check(name) or names.check_value(name, value)
            if why:
                self.errors.append(f"{f.where('set.' + name)}: {why}")
                continue
            own = names.owner(name)
            if own is None:
                self.errors.append(f"{f.where('set.' + name)}: {name} has no owner (atrium/profiles/names.py OWNERS)")
            elif own not in allowed:
                self.errors.append(f"{f.where('set.' + name)}: {name} is owned by {own}, which this {what} does "
                                   f"not fix")

    def _check_facet(self, dim: str, value: str, f: _File) -> None:
        self._check_tables(f, "facet")
        self._check_names(f, allowed={dim}, what=f"facet {dim}")

    def _check_tables(self, f: _File, kind: str) -> None:
        """Only the tables of the format: the engine's configuration and what the engine reports at start-up (its
        layout, its modeling target, its parallel shape) are not a profile's."""
        for name in sorted(set(f.data) - TABLES[kind]):
            self.errors.append(f"{f.where(name)}: {name!r} is not a table of a {kind} file ({', '.join(sorted(TABLES[kind]))})")

    # ------------------------------------------------------------------------------------------ resolution
    def keys(self) -> List[Key]:
        return sorted(self.key_files, key=str)

    def _chain(self, key: Key) -> List[Tuple[Key, _File]]:
        chain, k, seen = [], key, set()
        while True:
            if k in seen:
                raise ValueError(f"{key}: inherits cycle through {k}")
            seen.add(k)
            f = self.key_files.get(k)
            if f is None:
                raise ValueError(f"{key}: no profile for {k} (deployments/keys/{k}/profile.toml)")
            chain.append((k, f))
            parent = f.data.get("inherits")
            if not parent:
                break
            if len(chain) > MAX_INHERITS:
                raise ValueError(f"{key}: inherits deeper than {MAX_INHERITS} links")
            k = Key.parse(parent)
        return chain[::-1]

    def resolve(self, key) -> Profile:
        key = key if isinstance(key, Key) else Key.parse(str(key))
        if self.errors:
            raise ValueError("deployments/ does not load:\n  " + "\n  ".join(self.errors))
        values: Dict[str, Value] = {}
        files: List[str] = []

        def put(f: _File, via: str):
            _put(values, files, f, via)

        read = []
        for dim, val in zip(DIMENSIONS, key.values()):
            f = self.facets.get((dim, val))
            fam = None
            if dim in ROLES:  # the layout family's facet first (facets/ctx/dwdp.toml for dwdp4, dwdp8, dwdp16)
                family, size = key.layout(dim)
                fam = self.facets.get((dim, family)) if size is not None else None
                if fam is not None:
                    put(fam, f"facet {dim} {family}*")
                    read.append((dim, fam))
            if f is None and fam is None:
                raise ValueError(f"{key}: no facet deployments/facets/{dim}/{val}.toml")
            if f is not None:
                put(f, f"facet {dim}")
                read.append((dim, f))
        rules = sorted(((p, f) for p, f in self.rules if p.matches(key)), key=lambda x: (x[0].specificity(), x[1].path))
        for i, (p, f) in enumerate(rules):
            for q, g in rules[:i]:
                if q.specificity() == p.specificity():
                    a, b = _flatten(f.data.get("set", {})), _flatten(g.data.get("set", {}))
                    for name in set(a) & set(b):
                        if a[name] != b[name]:
                            raise ValueError(f"{key}: rules {q} and {p} (equal specificity) set {name} to "
                                             f"{b[name]!r} and {a[name]!r}")
            put(f, f"rule {p}")
            read.append((f"rule {p}", f))
        chain = self._chain(key)
        for k, f in chain:
            put(f, "key" if k == key else f"inherits {k}")
            read.append(("key", f))
        own = self.key_files[key].data
        facts = {}
        for where, f in read:
            for n, fact in f.data.get("facts", {}).items():
                fact = fact if isinstance(fact, dict) else {"value": fact}
                facts[n] = dict(fact, file=f.where("facts." + n), scope=where)
        return Profile(key, own.get("status", ""), values, facts, own.get("baseline"), tuple(files))

    def facet_values(self, dim: str, value: str) -> Dict[str, Value]:
        """The values one facet sets alone, each with its source (a role's layout family facet first, as in a key; no
        rule or key profile applies): for a process that applies one dimension."""
        if self.errors:
            raise ValueError("deployments/ does not load:\n  " + "\n  ".join(self.errors))
        if dim not in DIMENSIONS:
            raise ValueError(f"{dim!r} is not a dimension ({', '.join(DIMENSIONS)})")
        f = self.facets.get((dim, value))
        m = re.match(r"^([a-z]+)\d+$", value)
        fam = self.facets.get((dim, m.group(1))) if dim in ROLES and m else None
        if f is None and fam is None:
            raise ValueError(f"no facet deployments/facets/{dim}/{value}.toml")
        values: Dict[str, Value] = {}
        files: List[str] = []
        if fam is not None:
            _put(values, files, fam, f"facet {dim} {m.group(1)}*")
        if f is not None:
            _put(values, files, f, f"facet {dim}")
        return values

    # ------------------------------------------------------------------------------------------ reports
    def explain(self, key) -> List[str]:
        """The provenance table printed at start-up: every value a file sets, where it came from, what it replaced."""
        p = self.resolve(key)
        pol, pat = _defaults()
        out = [f"key {p.key} ({p.status})"]
        w = max((len(n) for n in p.values), default=0)
        for name in sorted(p.values):
            v = p.values[name]
            ns, _, field_ = name.partition(".")
            dflt = pol if ns == "policy" else pat if ns == "path" else {}
            tag = " (= code default)" if field_ in dflt and dflt[field_] == v.value else ""
            line = f"  {name:<{w}}  {_fmt(v.value)}{tag}  <- {v.source} [{v.via}]"
            for old, src in reversed(v.replaced):
                line += f"\n  {'':<{w}}    replaced {_fmt(old)} <- {src}"
            out.append(line)
        if p.facts:
            out.append("facts (the evidence behind these values, read by no process):")
            out += [f"  {n} = {_fmt(x.get('value'))}{' ' + x['unit'] if x.get('unit') else ''}  ({x.get('source', '')}; "
                    f"{x['file']})" for n, x in sorted(p.facts.items())]
        return out

    def affected(self, paths: Iterable[str]) -> Set[Key]:
        """The keys a change to these paths can affect: a key folder, its key and the keys inheriting from it; a
        facet, the keys with that value; a rule, the keys it matches; anything else, every key."""
        out: Set[Key] = set()
        keys = self.keys()
        for path in paths:
            rel = os.path.relpath(os.path.abspath(os.path.join(self.base, path)), self.root).replace(os.sep, "/")
            parts = rel.split("/")
            if parts[0] == "keys" and len(parts) > len(DIMENSIONS):
                try:
                    k = Key.parse("/".join(parts[1:1 + len(DIMENSIONS)]))
                except ValueError:
                    return set(keys)
                out |= {x for x in keys if x == k or k in [c for c, _ in self._chain_safe(x)]}
            elif parts[0] == "facets" and len(parts) == 3 and parts[1] in DIMENSIONS:
                dim, v = parts[1], parts[2].removesuffix(".toml")
                out |= {x for x in keys if getattr(x, dim) == v
                        or (dim in ROLES and x.layout(dim)[0] == v and x.layout(dim)[1] is not None)}
            elif parts[0] == "rules" and len(parts) == 2:
                pats = [p for p, f in self.rules if f.path.endswith("rules/" + parts[1])]
                if not pats:
                    return set(keys)
                out |= {x for x in keys if any(p.matches(x) for p in pats)}
            else:
                return set(keys)
        return out

    def _chain_safe(self, key: Key):
        try:
            return self._chain(key)
        except ValueError:
            return []

    def validate(self) -> List[str]:
        """Every load error, and every key that does not resolve (a missing facet, a cycle, conflicting rules)."""
        errs = list(self.errors)
        if errs:
            return errs
        for k in self.keys():
            try:
                p = self.resolve(k)
            except ValueError as exc:
                errs.append(str(exc))
                continue
            if p.status == "maintained" and not p.baseline:
                errs.append(f"{k}: a maintained key has a baseline")
        return errs


def _defaults():
    from atrium.core.config import PathConfig, PolicyConfig

    return ({f.name: f.default for f in dataclasses.fields(PolicyConfig) if f.default is not dataclasses.MISSING},
            {f.name: f.default for f in dataclasses.fields(PathConfig) if f.default is not dataclasses.MISSING})


def _fmt(v) -> str:
    if isinstance(v, float) and v >= 1e6 and v == int(v):
        return f"{v:.4g}"
    return repr(v) if isinstance(v, str) else str(v)
