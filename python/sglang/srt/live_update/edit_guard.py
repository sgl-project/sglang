"""Compare persistent effects and the local definitions feeding them."""

from __future__ import annotations

import ast
import re
from collections import Counter

CONSTRUCTORS = ("__init__", "__new__", "__post_init__")
_unsafe = re.compile(
    r"setattr|delattr|exec|eval|globals|locals|vars|__import__|__dict__|__setattr__|__delattr__|"
    r"Thread|Process|ThreadPoolExecutor|ProcessPoolExecutor|Pool|Task|Timer|start|submit|"
    r"start_new_thread|create_task|ensure_future|run_in_executor|run_coroutine_threadsafe|"
    r"call_at|call_later|call_soon(_threadsafe)?|spawn|fork|Popen|register(_.*)?|"
    r"init_process_group|new_group|destroy_process_group|load_state_dict|load_weights|update_weights.*|__builtins__"
).fullmatch
_mutates = re.compile(
    r"add|append|extend|update|remove|pop|popitem|clear|insert|discard|setdefault|sort|reverse|rotate|"
    r"__setitem__|__delitem__|__iadd__|__isub__|__imul__|__ior__|__iand__|"
    r"appendleft|extendleft|popleft|push|put|put_nowait|write|resize|set|reset|store|free|alloc|.*[^_]_|"
    r"(set|reset|update|clear|resize|write|free)_.*(max_|capacity|cache|pool|registry).*"
).fullmatch
_ARRAY_MODULES = {"torch", "tl", "np", "cute"}


def unsafe_aliases(tree):
    return {
        a.asname
        for a in ast.walk(tree)
        if isinstance(a, ast.alias)
        and a.asname
        and (_unsafe(a.name) or a.name.endswith("_") and not a.name.startswith("_"))
    }


def _nodes(fn, types):
    if not fn:
        return []
    return [n for stmt in fn.body for n in ast.walk(stmt) if isinstance(n, types)]


# Calls can return their input, including a no-op conversion or a new view.
# Only known allocations prove that a later in-place write is local.
_FRESH = frozenset(
    """
    empty empty_like zeros zeros_like ones ones_like full full_like cumsum
    rand randn rand_like randn_like arange tensor softmax log_softmax
""".split()
)
_PAYLOADS = (
    "req.",
    "forward_batch.",
    "insert_params.",
    "logits_output.",
    "sampling_info.",
)


def _stores(node):
    return {
        n.id
        for n in ast.walk(node)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }


class _Effects:
    """Track owners and callable aliases, without walking any live Python objects."""

    def __init__(self, fn, imported, kernel):
        self.fn = fn
        self.kernel = kernel
        self.calls = {n.func for n in _nodes(fn, ast.Call)}
        self.unsafe = set(imported)
        self.indices = set()
        self.local = {n.arg for n in ast.walk(fn.args) if isinstance(n, ast.arg)}
        # Device kernel operands and explicit request outputs are writable.
        # A view of an arbitrary caller argument retains its external owner.
        self.borrowed = (
            set() if kernel else self.local - {"out", "output", "probs_sort"}
        )
        if fn.name == "get_top_logprobs_chunk":
            # Per-response accumulators passed separately from the logits.
            self.borrowed.difference_update({"top_logprobs_val", "top_logprobs_idx"})
        aliases = list(self.assignments())
        # A reassigned index might be a slice again.
        if self.indices:
            stores = Counter(
                n.id for n in _nodes(fn, ast.Name) if isinstance(n.ctx, ast.Store)
            )
            self.indices = {n for n in self.indices - self.borrowed if stores[n] == 1}
        self.local.difference_update({"self", "cls"})
        self.local -= {
            n for n in self.borrowed if re.search(r"(?:^|_)(?:pool|registry|cache)$", n)
        }
        args = fn.args
        defaults = zip(
            reversed([*args.posonlyargs, *args.args]), reversed(args.defaults)
        )
        for arg, default in (*defaults, *zip(args.kwonlyargs, args.kw_defaults)):
            if default and not isinstance(default, ast.Constant):
                self.local.discard(arg.arg)
        self.propagate(aliases)

    def assignments(self):
        for stmt in _nodes(self.fn, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            for target in (
                stmt.targets if isinstance(stmt, ast.Assign) else (stmt.target,)
            ):
                names, value = _stores(target), stmt.value
                self.local.update(names)
                if (
                    isinstance(value, ast.Call)
                    and ast.unparse(value.func).endswith(".to")
                    and any(
                        ast.unparse(a) in ("torch.long", "torch.int64")
                        for a in value.args
                    )
                ):
                    self.indices.update(names)
                yield names, value

    def propagate(self, aliases):
        called = {n.id for n in self.calls if isinstance(n, ast.Name)}
        previous = None
        while previous != (len(self.local), len(self.unsafe), len(self.borrowed)):
            previous = len(self.local), len(self.unsafe), len(self.borrowed)
            for names, value in aliases:
                if self.external(value):
                    self.local -= names
                if isinstance(value, ast.Name) and value.id in self.borrowed:
                    self.borrowed.update(names)
                target = value.func if isinstance(value, ast.Call) else value
                dynamic = getattr(target, "id", None) == "getattr" or _unsafe(
                    getattr(value, "attr", "")
                )
                if self.effect(value) or (names & called and dynamic):
                    self.unsafe.update(names)

    def owned_field(self, value):
        ref = ast.unparse(value)
        if ref.startswith("self."):
            return self.fn.name == "prepare_mlp_sync_batch" and value.attr in {
                "use_pin_memory",
                "out_cache_loc",
            }
        return (
            ref.partition(".")[0] in self.local
            and ref.startswith(_PAYLOADS)
            and not re.search(
                r"pool|registry|capacity|max_|(?<!out_)cache(?!_loc)", ref
            )
        )

    def external(self, value):
        match value:
            case ast.Name(id=name):
                return name not in self.local
            case ast.Subscript(value=base, slice=index):
                if isinstance(index, ast.Tuple) and any(
                    getattr(i, "id", None) in self.indices for i in index.elts
                ):
                    return False  # advanced tensor indexing materializes fresh storage
                return self.mutation(base)
            case ast.Attribute(value=base, attr="T" | "data"):
                return self.mutation(base)
            case ast.Attribute():
                return not self.owned_field(value)
            case ast.Call(func=fn):
                name = getattr(fn, "attr", getattr(fn, "id", ""))
                if self.kernel:
                    return bool(
                        re.search(
                            r"(?:getattr|\.get|cache|pool|registry)$", ast.unparse(fn)
                        )
                    )
                if isinstance(fn, ast.Name):
                    return not (
                        name == "sum" and len(value.args) == 1 and not value.keywords
                    )
                if name == "copy" and isinstance(getattr(fn, "value", None), ast.Call):
                    return getattr(fn.value.func, "attr", None) != "numpy"
                if name in {
                    "clone",
                    "new_empty",
                    "new_zeros",
                    "new_ones",
                    "new_full",
                    "new_empty_strided",
                }:
                    return False
                return name not in _FRESH or ast.unparse(
                    fn.value
                ) not in _ARRAY_MODULES | {"torch.nn.functional"}
            case ast.ListComp() | ast.DictComp() | ast.SetComp() | ast.GeneratorExp():
                return True
            case (
                ast.IfExp()
                | ast.BoolOp()
                | ast.Tuple()
                | ast.List()
                | ast.Dict()
                | ast.Set()
                | ast.Starred()
            ):
                return any(self.mutation(c) for c in ast.iter_child_nodes(value))
        return False

    def mutation(self, node):
        return (
            self.external(node)
            or isinstance(node, ast.Name)
            and node.id in self.borrowed
        )

    def _inplace(self, call):
        # A functional torch operation writes its first input, a method its receiver.
        fn = call.func
        op = fn.id if isinstance(fn, ast.Name) else ""
        if isinstance(fn, ast.Attribute) and getattr(fn.value, "id", None) == "torch":
            op = fn.attr
        enabled = any(
            k.arg == "inplace" and getattr(k.value, "value", None) is not False
            for k in call.keywords
        )
        if isinstance(fn, ast.Attribute) and getattr(fn.value, "id", "") == "np":
            enabled |= fn.attr in {"copyto", "put", "putmask", "place", "fill_diagonal"}
        if isinstance(fn, ast.Attribute) and fn.attr == "set_":
            return True  # Rebinds storage even on a newly allocated tensor.
        at = {"relu": 1, "relu6": 1, "silu": 1, "leaky_relu": 2, "dropout": 3}.get(
            getattr(fn, "attr", op)
        )
        if at and len(call.args) > at:
            enabled |= getattr(call.args[at], "value", None) is not False
        if enabled or op.endswith("_") and not op.startswith("_"):
            return (
                self.mutation(call.args[0])
                if call.args
                else any(self.mutation(k.value) for k in call.keywords)
            )
        return False

    def effect(self, n):
        match n:
            case ast.Name(id=name):
                return name in self.unsafe or name not in self.local and _unsafe(name)
            case ast.Attribute(ctx=ast.Store() | ast.Del()):
                return self.external(n)
            case ast.Attribute(value=base, attr=name):
                if _unsafe(name) and (n in self.calls or name == "__dict__"):
                    return True
                return (
                    _mutates(name)
                    and (
                        getattr(base, "id", None) not in _ARRAY_MODULES
                        or n not in self.calls
                    )
                    and self.mutation(base)
                )
            case ast.Call(
                func=ast.Name(id="getattr"), args=[_, ast.Constant(value=str(attr)), *_]
            ):
                return bool(_mutates(attr) or _unsafe(attr))
            case ast.Call(func=ast.Call(func=fn)):
                return ast.unparse(fn).endswith("getattr")
            case ast.Call():
                return self._inplace(n)
            case ast.Subscript(value=base, ctx=ast.Store() | ast.Del()):
                return self.mutation(base) or isinstance(base, ast.Call)
            case ast.AugAssign(target=target):
                return self.mutation(target)
            case ast.keyword(arg="out", value=value):
                return self.mutation(value)
        return False


def _effects(fn, imported, kernel=False):
    if not fn:
        return []
    effects = _Effects(fn, imported, kernel)
    effect = effects.effect
    # Compare individual writes with their controlling branches and upstream
    # inputs. An unrelated sibling in the same block need not remain identical.
    protected, needed = [], set()

    def visit(body, controls=(), loop_start=0):
        for s in reversed(body):
            if isinstance(s, (ast.If, ast.For, ast.While)):
                if isinstance(s, ast.For):
                    test, branch = s.iter, ast.dump(s.target)
                else:
                    test, branch = s.test, type(s).__name__
                for field in ("body", "orelse"):
                    visit(
                        getattr(s, field, ()),
                        controls + (((branch, field), test),),
                        loop_start if isinstance(s, ast.If) else len(protected),
                    )
                if not any(map(effect, ast.walk(test))):
                    continue
            nodes = list(ast.walk(s))
            if (
                any(map(effect, nodes))
                or protected
                and isinstance(s, (ast.Return, ast.Raise))
                or len(protected) > loop_start
                and isinstance(s, (ast.Break, ast.Continue))
                or any(
                    isinstance(n, ast.Name)
                    and n.id in needed
                    and isinstance(n.ctx, ast.Store)
                    for n in nodes
                )
            ):
                protected.append(
                    (ast.dump(s), tuple((k, ast.dump(c)) for k, c in controls))
                )
                for _, c in controls:
                    nodes.extend(ast.walk(c))
                needed.update(n.id for n in nodes if isinstance(n, ast.Name))
                # Include earlier in-place preparation of data that escapes through this write.
                effects.borrowed.update(needed)

    visit(fn.body)
    return protected


def check_body(old, new, kernel=False, *, imported=(), contextmanager=False):
    if isinstance(new, ast.AsyncFunctionDef) or (
        (kernel or not contextmanager)
        and any(_nodes(fn, (ast.Yield, ast.YieldFrom)) for fn in (old, new))
    ):
        yield "LU_OPAQUE_TARGET"
    closures = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
    if list(map(ast.dump, _nodes(old, closures))) != list(
        map(ast.dump, _nodes(new, closures))
    ):
        yield "LU_NEW_CLOSURE"
    if (
        new.name in CONSTRUCTORS
        or any(_nodes(fn, (ast.Global, ast.Nonlocal)) for fn in (old, new))
        or _effects(old, imported, kernel) != _effects(new, imported, kernel)
    ):
        yield "LU_PERSISTENT_EFFECT"
