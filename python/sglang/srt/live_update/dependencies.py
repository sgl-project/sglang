"""Reverse lookups rooted at changed symbols, in both source revisions."""

from __future__ import annotations

import ast
import re
from collections import Counter, defaultdict
from functools import lru_cache

from sglang.srt.live_update.contracts import (
    HTTP_SCHEMA_ROOTS,
    WORKER_REGIONS,
    Ownership,
    ownership,
)
from sglang.srt.live_update.source_tree import (
    EDIT_CACHE_SIZE,
    NATIVE,
    WEIGHT_PRODUCER_PREFIXES,
    _absolute,
    _imports,
    _module,
    import_bindings,
    native_keys,
)

_WEIGHT = re.compile(
    r"load_weights|weight_loader|post_load_weights|_after_loading|load_model|process_weights|create_weights|"
    r"prepare_weights|pack_weight|params_mapping|shard_offset|_compute_inv_freq|expert_id|"
    r"unquantized_gemm_shapes|^_?load_.*(weight|expert|ckpt|shard)"
)
_TYPE_CHECKING = {"TYPE_CHECKING", "typing.TYPE_CHECKING"}
_REGISTRY = {"EntryClass", "ModelRegistry", "register_model"}
INIT = "<initialization>"
# Only derived schedules can be dropped without retiring a module or GPU owner.
SCHEDULE_CACHES = {
    "kernels/ops/layernorm/norm.py": ("_schedule_rmsnorm", "precompile_rmsnorm"),
}
_PROCESS_TARGETS = {
    "srt/managers/scheduler.py": "run_scheduler_process",
    "srt/managers/data_parallel_controller.py": "run_data_parallel_controller_process",
}


@lru_cache(maxsize=32768)
def producer(path, name="", file_change=False):
    model = path.startswith("srt/models/")
    if name:
        leaf = name.rsplit(".", 1)[-1]
        if model and (
            leaf in _REGISTRY
            or leaf == "prepare_loop"
            or re.search(r"(weight|param)s?_map|packed_modules_mapping", leaf.lower())
        ):
            return True
        return leaf == "GPU_MEMORY_TYPE_WEIGHTS" or bool(_WEIGHT.search(leaf))
    if path.endswith(NATIVE) and (
        "/quantization/" in path or re.search(r"(^|[_/])weights?[_.]", path.lower())
    ):
        return True
    if file_change and model and "/kernels/" not in path:
        return True
    return (
        path.startswith(WEIGHT_PRODUCER_PREFIXES)
        or path.endswith("_weight_loader.py")
        or path == "srt/models/registry.py"
    )


def _runtime(node):
    yield node
    if isinstance(node, ast.If) and _ref(node.test, "") in _TYPE_CHECKING:
        for child in node.orelse:
            yield from _runtime(child)
        return
    process = isinstance(node, ast.Call) and (_ref(node.func, "") or "").endswith(
        "Process"
    )
    for child in ast.iter_child_nodes(node):
        if not (process and isinstance(child, ast.keyword) and child.arg == "target"):
            yield from _runtime(child)


def _ref(n, prefix):
    if isinstance(n, ast.Name):
        return n.id
    if isinstance(n, ast.Attribute):
        if isinstance(n.value, ast.Name) and n.value.id in ("self", "cls"):
            return prefix + n.attr
        base = n.value.func if isinstance(n.value, ast.Call) else n.value
        if r := _ref(base, prefix):
            return r + "." + n.attr
    if (
        isinstance(n, ast.JoinedStr)
        and n.values
        and isinstance(n.values[-1], ast.Constant)
        and n.values[-1].value.endswith(NATIVE)
    ):
        return ast.unparse(n)[2:-1]
    if (
        isinstance(n, ast.Constant)
        and isinstance(n.value, str)
        and n.value.endswith(NATIVE)
    ):
        return n.value


def _references(ref, local):
    head, dot, tail = ref.partition(".")
    return [ref, *(src + dot + tail for src in local.get(head, ()))]


def _forwarded_names(root):
    """Narrow a module __getattr__ only for a direct, finite re-export."""
    groups, lookups = {}, {}
    for node in root.body:
        match node:
            case ast.Assign(
                targets=[ast.Name(id=k)],
                value=ast.Call(
                    func=ast.Name(id="frozenset"),
                    args=[ast.Set(elts=elts)],
                    keywords=[],
                ),
            ) if all(
                isinstance(e, ast.Constant) and isinstance(e.value, str) for e in elts
            ):
                groups[k] = tuple(e.value for e in elts)
            case ast.FunctionDef(name="__getattr__", body=body):
                for stmt in body:
                    match stmt:
                        case ast.If(
                            test=ast.Compare(
                                left=ast.Name(id=n),
                                ops=[ast.In()],
                                comparators=[ast.Name(id=k)],
                            ),
                            body=[
                                ast.ImportFrom() as imp,
                                ast.Return(
                                    value=ast.Call(args=[_, ast.Name(id=v)]) as call
                                ),
                            ],
                        ) if k in groups and n == v:
                            if all(n != bound for bound, _, _ in import_bindings(imp)):
                                lookups[call] = groups[k]
    if lookups:
        stores = Counter(
            n.id
            for n in ast.walk(root)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        )
        if any(stores[k] != 1 for k in groups):
            return {}
    return lookups


def _instance_field(n):
    if isinstance(n, ast.Subscript):
        n = n.value
    if isinstance(n, ast.Attribute) and getattr(n.value, "id", None) in ("self", "cls"):
        return n.attr


def _miss_field(test):
    # An early return on a hit and an initializer guarded by a miss
    # describe the same lazy field. A write on a hit does not.
    match test:
        case ast.Compare(ops=[ast.NotIn()], comparators=[cache]):
            return _instance_field(cache)
        case ast.If(
            test=ast.Compare(ops=[ast.IsNot()]) as check, body=[ast.Return(), *_]
        ) | (ast.Compare(ops=[ast.Is()]) as check):
            a, b = check.left, check.comparators[0]
            if isinstance(a, ast.Constant):
                a, b = b, a
            if isinstance(b, ast.Constant) and b.value is None:
                return _instance_field(a)


class _Facts:
    """Only value flow, calls and import aliases are relevant to resource owners."""

    def __init__(self, source):
        self.imports = []
        self.edges = defaultdict(set)
        self.module_aliases = defaultdict(set)
        self.bindings = set()
        self.classes = set()
        self.layouts = set()
        self.field_users = defaultdict(set)
        self.moe_forwards = set()
        self.local_calls = set()
        self.cache_once = set()
        self.lazy = defaultdict(set)
        self.lazy_inputs = defaultdict(set)
        self.tuples = set()
        try:
            root = ast.parse(source)
        except (ValueError, SyntaxError):
            return
        self.lookups = _forwarded_names(root) if "__getattr__" in source else {}
        self.visit(root.body)
        # Propagate through helpers that carry cache inputs. Resolve cycles
        # independently of function declaration order.
        pending = list(self.lazy)
        while pending:
            method = pending.pop()
            for caller in self.lazy_inputs.get(method, ()):
                if not self.lazy[method] <= self.lazy[caller]:
                    self.lazy[caller].update(self.lazy[method])
                    pending.append(caller)
        del self.lazy_inputs, self.lookups

    def _branch(self, n, prefix):
        if isinstance(n, ast.If):
            if _ref(n.test, "") not in _TYPE_CHECKING:
                self.link([n.test], INIT, prefix)
                self.visit(n.body, prefix)
            self.visit(n.orelse, prefix)
        else:
            for block in [n.body, n.orelse, n.finalbody, *(h.body for h in n.handlers)]:
                self.visit(block, prefix)

    def _function(self, n, prefix):
        # A default callable is a saved alias. Other default expressions run at definition.
        args = n.args
        positional = [*args.posonlyargs, *args.args]
        params = positional[len(positional) - len(args.defaults) :] + args.kwonlyargs
        local, eager = defaultdict(set), list(n.decorator_list)
        for arg, default in zip(params, [*args.defaults, *args.kw_defaults]):
            if isinstance(default, (ast.Name, ast.Attribute)):
                if ref := _ref(default, prefix):
                    local[arg.arg].add(ref)
            elif default:
                eager.append(default)
        self.link(n.body, prefix + n.name, prefix, local)
        for d in n.decorator_list:
            decorator = _ref(getattr(d, "func", d), "") or ""
            leaf = decorator.rsplit(".", 1)[-1]
            if leaf == "cache_once" or any(
                a == leaf and b == "cache_once" for a, _, b in self.imports
            ):
                self.cache_once.add(prefix + n.name)
            # Helpers in a CuTe generator feed a compiled function, even if
            # the cache missed during startup or predates source tracking.
            if leaf in {"cache", "lru_cache", "cached_property"} or decorator in {
                "cute.jit",
                "cute.kernel",
            }:
                self.edges[prefix + n.name].add(INIT)
        return eager

    def visit(self, body, prefix=""):
        for n in body:
            if isinstance(n, (ast.If, ast.Try)):
                self._branch(n, prefix)
                continue
            if isinstance(n, ast.ClassDef):
                self.classes.add(n.name)
                for base in n.bases:
                    if ref := _ref(base, prefix):
                        self.module_aliases[n.name].add(ref)
                if any(_ref(base, "") == "FusedMoEMethodBase" for base in n.bases):
                    self.moe_forwards.add(n.name + ".apply")
                if any(
                    _ref(b, "") in ("NamedTuple", "typing.NamedTuple") for b in n.bases
                ):
                    self.tuples.add(n.name)
                exprs = [*n.decorator_list, *n.keywords, *n.bases]
                header = tuple(map(ast.dump, exprs))
                self.bindings.add((n.name, header))
                # The constructor and positional decoder may be generated.
                # Preserve field order, including a reorder with unchanged names.
                fields = [
                    s for s in n.body if isinstance(s, (ast.AnnAssign, ast.Assign))
                ]
                self.layouts.add((n.name, header + tuple(map(ast.dump, fields))))
                for field in (*n.bases, *fields):
                    for item in _runtime(field):
                        if isinstance(getattr(item, "ctx", None), ast.Load) and (
                            ref := _ref(item, "")
                        ):
                            self.field_users[ref].add(n.name)
                for d in n.decorator_list:
                    if isinstance(d, ast.Call) and _ref(d.func, "") in _REGISTRY:
                        self.bindings.add(("register_model", ast.dump(d)))
                self.visit(n.body, n.name + ".")
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                exprs = self._function(n, prefix)
            else:
                exprs = [n]
                for key, mod, attr in import_bindings(n):
                    self.bindings.add((prefix + key, (mod, attr)))
                if not isinstance(n, (ast.Import, ast.ImportFrom)):
                    value = ast.dump(n)
                    for target in _runtime(n):
                        if isinstance(target, ast.Name) and (
                            isinstance(target.ctx, ast.Store) or target.id in _REGISTRY
                        ):
                            self.bindings.add((prefix + target.id, value))
            self.link(exprs, INIT, prefix)

    def _assignment(self, n, owner, prefix, saved, local):
        value = n.value
        if isinstance(value, (ast.Name, ast.Attribute)):
            saved.add(value)
        for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
            if isinstance(t, ast.Name):
                # Never let local aliases escape into a different function.
                rhs = value.func if isinstance(value, ast.Call) else value
                if (
                    value in saved
                    or getattr(rhs, "attr", getattr(rhs, "id", ""))[:1].isupper()
                ):
                    if ref := _ref(rhs, prefix):
                        local[t.id].update(_references(ref, local))
                if owner != INIT:
                    continue
            if owner == INIT or value in saved and isinstance(t, ast.Attribute):
                if target := _ref(t, prefix):
                    for src in {_ref(arg, prefix) for arg in _runtime(value)} - {None}:
                        for key in _references(src, local):
                            self.edges[key].add(
                                prefix + target if owner == INIT else target
                            )
                            if owner == INIT and not prefix:  # Spans = list[Span]
                                self.field_users[key].add(target)

    def _lookup(self, n, owner, local):
        obj, key = n.args[:2]
        base = _ref(obj.func if isinstance(obj, ast.Call) else obj, "")
        if base in {"self", "cls"} and "." in owner:
            base = owner.rpartition(".")[0]
        if base:
            attr = (
                key.value
                if isinstance(key, ast.Constant) and isinstance(key.value, str)
                else "*"
            )
            for field in self.lookups.get(n, (attr,)):
                self._link_ref(base + "." + field, owner, local)

    def _call(self, n, callee, owner, saved, local):
        if (
            "." in owner
            and callee.startswith(owner.rpartition(".")[0] + ".")
            and (n.args or n.keywords)
        ):
            self.lazy_inputs[callee].add(owner)
        leaf = callee.rsplit(".", 1)[-1]
        if leaf[:1].isupper() and (owner == INIT or _WEIGHT.search(owner)):
            self.edges[callee + ".__init__"].add(owner)
        if callee == "getattr" and len(n.args) >= 2:
            self._lookup(n, owner, local)
        if callee in {"torch.compiler.disable", "functools.partial", "partial"}:
            saved.update(n.args[:1])
        if callee in self.tuples:  # Constructing a dispatch record saves callbacks.
            for arg in [*n.args, *(kw.value for kw in n.keywords)]:
                values = (
                    (arg.body, arg.orelse) if isinstance(arg, ast.IfExp) else (arg,)
                )
                saved.update(
                    v for v in values if isinstance(v, (ast.Name, ast.Attribute))
                )
        if callee in {"isinstance", "issubclass"}:
            for arg in n.args[1:]:
                saved.update(ast.walk(arg))
        if leaf in {"Parameter", "register_parameter"}:
            self.bindings.add(("create_weights", ast.dump(n)))

    def _link_ref(self, ref, owner, local):
        for src in _references(ref, local):
            if src != ref:
                self.local_calls.add((src, owner))
            self.edges[src].add(owner)
            if local is not self.module_aliases and self.module_aliases:
                for original in _references(src, self.module_aliases):
                    self.edges[original].add(owner)

    def _nodes(self, exprs, owner, prefix):
        # Reuse the existing walk. A guarded write alone can just be padding
        # a request. Track getters returning the same field they initialize.
        guarded, written, returned = set(), set(), set()
        for expr in exprs:
            for n in _runtime(expr):
                if isinstance(n, ast.Return):
                    returned.add(_instance_field(n.value))
                elif isinstance(n, (ast.Compare, ast.If)):
                    guarded.add(_miss_field(n))
                elif isinstance(n, (ast.Attribute, ast.Subscript)) and isinstance(
                    n.ctx, ast.Store
                ):
                    written.add(_instance_field(n))
                yield n
        if prefix and owner != INIT and guarded and written:
            for field in (guarded & written & returned) - {None}:
                self.lazy[owner].add(prefix + field)

    def link(self, exprs, owner, prefix, local=None):
        saved = set()
        if local is None:
            local = (
                self.module_aliases
                if owner == INIT and not prefix
                else defaultdict(set)
            )
        for n in self._nodes(exprs, owner, prefix):
            if isinstance(n, (ast.ImportFrom, ast.Import)):
                self.imports.extend(import_bindings(n))
            if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value:
                self._assignment(n, owner, prefix, saved, local)
            if isinstance(n, ast.Call) and (callee := _ref(n.func, prefix)):
                self._call(n, callee, owner, saved, local)
            if owner != INIT and isinstance(n, ast.Name) and n.id in _REGISTRY:
                self.edges[owner].add(n.id)
            if n in saved or isinstance(getattr(n, "ctx", None), (ast.Store, ast.Del)):
                continue
            if ref := _ref(n, prefix):
                self._link_ref(ref, owner, local)
                if owner == INIT and prefix:
                    self.edges[prefix + ref].add(owner)

    def quantization_consumer(self, local):
        # An activation helper used only by MoE.apply is a forward dependency.
        # Still follow all edges: a loader or observed WEIGHTS use always wins.
        cls = "FusedMoEMethodBase"
        binding = (cls, "sglang.srt.layers.quantization.base_config", cls)
        for caller in self.edges.get(local, ()):
            uses = self.edges.get(caller)
            if (local, caller) not in self.local_calls or binding not in self.imports:
                return True
            if not uses or not uses <= self.moe_forwards:
                return True
        return False

    def aliases(self, path, module, seeds):
        for local, src, attr in self.imports:
            src = _absolute(path, src)
            if src == module and attr == "*":
                yield from seeds
            elif src == module and attr:
                for name in seeds:
                    if name == attr or name.startswith(attr + "."):
                        yield local + name[len(attr) :]
            elif (src + "." + attr if attr else src) == module:
                base = module if not attr and local == module.split(".")[0] else local
                for name in seeds:
                    target = base + "." + name
                    if (
                        target in self.edges
                        or target.rpartition(".")[0] + ".*" in self.edges
                    ):
                        yield target


@lru_cache(maxsize=EDIT_CACHE_SIZE)
def _targets(path, source):
    return frozenset(
        _imports(path, source.encode() if isinstance(source, str) else source)
    )


@lru_cache(maxsize=8)
def _launch_only(source, name):
    nodes = list(ast.walk(ast.parse(source)))
    refs = {n for n in nodes if isinstance(n, ast.Name) and n.id == name}
    for n in nodes:
        if isinstance(n, ast.arguments):
            refs.difference_update((*n.defaults, *n.kw_defaults))
        elif isinstance(n, ast.Call):
            callee = _ref(n.func, "") or ""
            if callee.endswith("run_scheduler_process_func"):
                return False
            if callee == "staticmethod":
                refs.difference_update(n.args[:1])
            elif callee.endswith("Process"):
                refs.difference_update(k.value for k in n.keywords if k.arg == "target")
    return not refs


class Dependencies:
    """Reuse only static results for an identical overlay and import index.
    Process evidence and adapter ownership must be evaluated on every plan.
    """

    @classmethod
    def for_patch(cls, tree, changes):
        if not tree:
            return cls(None, changes, {})
        owner = tree._origin or tree
        index = tree.base_importers()
        prev = owner._last_patch
        patch = cls(tree, changes, index)
        if prev and prev.index is index and prev.changes == changes:
            patch.results, patch.parsed = prev.results, prev.parsed
        else:
            owner._last_patch = patch
        return patch

    def __init__(self, tree, changes, index):
        self.tree, self.changes, self.index = tree, changes, index
        self.results = {}
        self.sources = {c.path: (c.old, c.new) for c in changes}
        self.overlay = defaultdict(set)
        self.parsed = {}
        for path, pair in self.sources.items():
            for src in pair:
                if src:
                    for key in _targets(path, src):
                        self.overlay[key].add(path)

    def importers(self, key):
        return self.overlay.get(key, set()) | (
            self.index.get(key, set()) - self.sources.keys()
        )

    def facts(self, p):
        if p not in self.parsed:
            self.parsed[p] = [
                self.tree.dependency_analysis(p, _Facts, s) if self.tree else _Facts(s)
                for s in self.sources.get(p, (None,))
                if s is not None or p not in self.sources
            ]
        return self.parsed[p]

    def state_slots(self, path, symbol):
        for facts in self.facts(path):
            for field in facts.lazy.get(symbol, ()):
                yield f"{path}::{field}"

    def bindings(self, path):
        delta = set()
        for f in self.facts(path):
            delta ^= f.bindings
        return {name for name, _ in delta}

    def affected(self, path, symbols=None):
        if path not in self.results:
            result = (
                self.native_consumers(path)
                if symbols is None
                else self.consumers(path, set(symbols) | self.bindings(path)).items()
            )
            self.results[path] = tuple(
                (p, n, symbols is not None and p == path)
                for p, names in result
                for n in sorted(names)
            )
        return self.results[path]

    def launch_only(self, path, name):
        # Only an unchanged launcher can treat the imported function as a child entry.
        return (
            self.tree
            and path not in self.sources
            and path in ("srt/entrypoints/engine.py", "srt/entrypoints/http_server.py")
            and _launch_only(self.tree.read_bytes(path), name)
        )

    def http_layout(self, path):
        """Follow schema references, not calls or ordinary method changes."""
        changed = set()
        for f in self.facts(path):
            changed ^= f.layouts
        # Type aliases and constants used as field defaults can change separately.
        seeds = {name for name, _ in changed}
        seeds.update(name for name in self.bindings(path) if "." not in name)
        reached = self.consumers(path, seeds, layout=True)
        return any(
            names and p.startswith(HTTP_SCHEMA_ROOTS) for p, names in reached.items()
        )

    def _exports(self, p, seeds, seen, layout):
        work = list(seeds - seen[p])
        if not work:
            return set()
        facts = self.facts(p)
        exports = set()
        while work:
            name = work.pop()
            if name in seen[p]:
                continue
            seen[p].add(name)
            for f in facts:
                edges = f.field_users if layout else f.edges
                work.extend(edges.get(name, ()))
                head = name.partition(".")[0]
                if "." in name and not layout:
                    work.extend(f.edges.get(name.rpartition(".")[0] + ".*", ()))
                method = "." in name and (
                    head in f.classes or any(k == head for k, _, _ in f.imports)
                )
                if name != INIT and ("." not in name or method):
                    exports.add(name)
        return exports

    def consumers(self, path, names, *, layout=False):
        """Follow calls and re-exports. A changed method does not taint its class."""
        seen = defaultdict(set)
        todo = [(path, names)] if path else list(names.items())
        while todo:
            p, seeds = todo.pop()
            exports = self._exports(p, seeds, seen, layout)
            if not exports:
                continue
            module = _module(p)
            keys = {module, module + ".*"} | {
                module + "." + n.partition(".")[0] for n in exports
            }
            for other in set().union(*(self.importers(k) for k in keys)):
                if other != p and other.startswith(
                    ("srt/", "kernels/ops/", "kernels/jit/")
                ):
                    for root in self.facts(other):
                        bound = set(root.aliases(other, module, exports))
                        target = _PROCESS_TARGETS.get(p)
                        if (
                            target in bound
                            and target not in seeds
                            and self.launch_only(other, target)
                        ):
                            bound.remove(target)
                        if bound:
                            todo.append((other, bound))
        # Class code executes on import. Its name alone is not evidence
        # that the importer invoked the changed methods.
        for p, reached in seen.items():
            for f in self.facts(p):
                reached.difference_update(f.classes)
                # A re-export of C carries the qualified name C.f onward,
                # but it is not itself a use of that method.
                imported = {local for local, _, _ in f.imports}
                reached.difference_update(
                    {
                        n
                        for n in reached
                        if "." in n
                        and n.partition(".")[0] in imported
                        and n not in f.edges
                    }
                )
        return seen

    def _native_refs(self, path, keys):
        return {
            n
            for f in self.facts(path)
            for n in f.edges
            if n.endswith(NATIVE) and not keys.isdisjoint(native_keys(path, n))
        }

    def native_consumers(self, path):
        todo, seen, wrappers = [path], set(), defaultdict(set)
        while todo:
            header = todo.pop()
            if header in seen:
                continue
            seen.add(header)
            yield header, {""}
            folder, _, basename = header.rpartition("/")
            keys = {header, "file:" + basename, "dir:" + folder}
            for p in set().union(*(self.importers(k) for k in keys)):
                if p.startswith("kernels/aot/"):
                    continue
                if p.endswith(NATIVE):
                    todo.append(p)
                elif p.endswith(".py"):
                    refs = self._native_refs(p, keys)
                    if refs:
                        if producer(p):
                            yield p, {""}
                        wrappers[p].update(refs)
        wrapper_modules = {_module(w) for w in wrappers}
        for p, names in self.consumers(None, wrappers).items():
            if p.startswith("srt/layers/quantization/") and any(
                local in names
                and f.quantization_consumer(local)
                and _absolute(p, mod) in wrapper_modules
                for f in self.facts(p)
                for local, mod, _ in f.imports
            ):
                names.add("")
            yield p, names

    @staticmethod
    @lru_cache(maxsize=32)
    def _env_fields(change):
        """Removing just the new literal fields must restore the entire old AST."""
        old, new = (ast.parse(s) for s in (change.old, change.new))
        existing = {n.id for n in ast.walk(old) if isinstance(n, ast.Name)}
        added = set()
        for cls in new.body:
            if not isinstance(cls, ast.ClassDef) or cls.name != "Envs":
                continue
            for stmt in cls.body[:]:
                match stmt:
                    case ast.Assign(
                        targets=[ast.Name(id=field)],
                        value=ast.Call(args=[ast.Constant()]) as call,
                    ):
                        if field in existing or field in added or not field.isupper():
                            continue
                        kind = _ref(call.func, "")
                        match call.keywords:
                            case [] if kind in {
                                "EnvBool",
                                "EnvInt",
                                "EnvFloat",
                                "EnvStr",
                            }:
                                pass
                            case [
                                ast.keyword(
                                    arg="deprecated_name",
                                    value=ast.Constant(value=str() as alias),
                                )
                            ]:
                                if kind not in {
                                    "EnvBoolWithAlias",
                                    "EnvIntWithAlias",
                                    "EnvStrWithAlias",
                                }:
                                    continue
                                if not alias.isidentifier() or not alias.isupper():
                                    continue
                            case _:
                                continue
                        added.add(field)
                        cls.body.remove(stmt)
        return added if ast.dump(old) == ast.dump(new) else ()

    def worker_env(self, change):
        added = self._env_fields(change)
        return added and all(
            ownership(p) in (Ownership.WORKER_PRIVATE, Ownership.DEVELOPMENT)
            or p in WORKER_REGIONS
            for name in added
            for p in self.importers("env:" + name)
            if p != change.path
        )
