"""Gate 0: Static AST effect and determinism scanner for scheduler and cache policies."""

from __future__ import annotations

import ast
import inspect
import textwrap
from pathlib import Path
from typing import Callable, List, Sequence, Union

import msgspec

# Calls that diverge across TP/PP ranks without explicit collective broadcast.
_NONDETERMINISTIC_CALLS = frozenset(
    {
        "time.time",
        "time.time_ns",
        "time.monotonic",
        "time.monotonic_ns",
        "time.perf_counter",
        "time.perf_counter_ns",
        "time.process_time",
        "os.urandom",
        "uuid.uuid4",
        "random.random",
        "random.randint",
        "random.randrange",
        "random.choice",
        "random.choices",
        "random.shuffle",
        "random.uniform",
        "torch.rand",
        "torch.randint",
        "torch.randn",
        "torch.cuda.synchronize",
    }
)

_NONDETERMINISTIC_METHODS = frozenset(
    {
        "query",  # torch.cuda.Event.query() polls physical completion state
    }
)

# Calls that tamper with the evaluation harness, global environment, or proof obligations.
_TAMPERING_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "globals",
        "setattr",
        "delattr",
        "os.putenv",
        "os.unsetenv",
        "kani.assume",
    }
)

# Shared-memory scalar availability estimates forbidden inside @capacity_decision.
_OBSERVE_ONLY_METHODS = frozenset(
    {
        "available_size",
        "evictable_size",
    }
)


class AstEffectViolation(msgspec.Struct, frozen=True):
    lineno: int
    col: int
    rule: str
    detail: str


def _dotted_name(node: ast.AST) -> str:
    parts: List[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def _has_capacity_decision_decorator(
    fn_node: Union[ast.FunctionDef, ast.AsyncFunctionDef],
) -> bool:
    for dec in fn_node.decorator_list:
        name = _dotted_name(dec)
        if name == "capacity_decision" or name.endswith(".capacity_decision"):
            return True
    return False


class _PolicyAstScanner(ast.NodeVisitor):
    def __init__(self, *, in_capacity_decision: bool = False) -> None:
        self.violations: List[AstEffectViolation] = []
        self._capacity_depth = 1 if in_capacity_decision else 0
        self._set_vars: set[str] = set()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        is_cap = _has_capacity_decision_decorator(node)
        if is_cap:
            self._capacity_depth += 1
        saved_sets = set(self._set_vars)
        try:
            self.generic_visit(node)
        finally:
            self._set_vars = saved_sets
            if is_cap:
                self._capacity_depth -= 1

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Assign(self, node: ast.Assign) -> None:
        is_set_expr = isinstance(node.value, (ast.Set, ast.SetComp)) or (
            isinstance(node.value, ast.Call) and _dotted_name(node.value.func) == "set"
        )
        if is_set_expr:
            for target in node.targets:
                if isinstance(target, ast.Name):
                    self._set_vars.add(target.id)
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        val_name = _dotted_name(node.value)
        if val_name in ("os.environ", "environ"):
            self.violations.append(
                AstEffectViolation(
                    node.lineno,
                    node.col_offset,
                    "harness_tampering",
                    f"direct environment access via {val_name}",
                )
            )
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        if isinstance(node.iter, (ast.Set, ast.SetComp)) or (
            isinstance(node.iter, ast.Name) and node.iter.id in self._set_vars
        ):
            self.violations.append(
                AstEffectViolation(
                    node.lineno,
                    node.col_offset,
                    "unordered_set_iteration",
                    "iterating over an unsorted set causes hash-seed order divergence",
                )
            )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        qual = _dotted_name(node.func)
        if qual in _NONDETERMINISTIC_CALLS:
            self.violations.append(
                AstEffectViolation(
                    node.lineno,
                    node.col_offset,
                    "nondeterministic_call",
                    f"{qual}() diverges across TP/PP ranks",
                )
            )
        elif qual == "id":
            self.violations.append(
                AstEffectViolation(
                    node.lineno,
                    node.col_offset,
                    "pointer_identity_dependency",
                    "id() depends on process memory layout and breaks rank determinism",
                )
            )
        elif (
            qual in _TAMPERING_CALLS
            or qual.startswith("envs.")
            and qual.endswith((".override", ".set", ".clear"))
        ):
            self.violations.append(
                AstEffectViolation(
                    node.lineno,
                    node.col_offset,
                    "harness_tampering",
                    f"forbidden dynamic or environment primitive: {qual}()",
                )
            )

        if isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr in _NONDETERMINISTIC_METHODS:
                self.violations.append(
                    AstEffectViolation(
                        node.lineno,
                        node.col_offset,
                        "async_event_poll",
                        f".{attr}() reads asynchronous device completion on host",
                    )
                )
            if self._capacity_depth > 0 and attr in _OBSERVE_ONLY_METHODS:
                self.violations.append(
                    AstEffectViolation(
                        node.lineno,
                        node.col_offset,
                        "observe_only_in_capacity_decision",
                        f".{attr}() called inside @capacity_decision; query concrete KVDemand instead",
                    )
                )

        self.generic_visit(node)


def scan_policy_source_determinism(
    target: Union[str, Path, Callable[..., object]],
    *,
    in_capacity_decision: bool = False,
) -> List[AstEffectViolation]:
    """Scan Python source, file path, or callable for static RSI safety violations."""
    if callable(target):
        source = textwrap.dedent(inspect.getsource(target))
    elif isinstance(target, Path):
        source = target.read_text(encoding="utf-8")
    else:
        source = textwrap.dedent(target)

    tree = ast.parse(source)
    scanner = _PolicyAstScanner(in_capacity_decision=in_capacity_decision)
    scanner.visit(tree)
    return scanner.violations


def scan_policy_functions_in_file(
    path: Path, function_names: Sequence[str]
) -> List[AstEffectViolation]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    wanted = set(function_names)
    violations: List[AstEffectViolation] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            node.name in wanted
        ):
            scanner = _PolicyAstScanner()
            scanner.visit(node)
            violations.extend(scanner.violations)
    return violations


_COLLECTIVE_SYNC_METHODS = frozenset(
    {
        "all_reduce",
        "all_gather",
        "all_gather_into_tensor",
        "reduce_scatter",
        "reduce_scatter_tensor",
        "broadcast",
        "barrier",
        "monitored_barrier",
        "_all_reduce",
        "_all_reduce_attn_groups",
        "_all_reduce_storage_drain",
        "_sync_hicache_ready_counts",
        "loading_check",
        "drain_before_retraction",
    }
)


def _expr_has_event_query(expr: ast.AST) -> bool:
    for sub in ast.walk(expr):
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == "query"
        ):
            return True
    return False


def _stmt_list_terminates(stmts: Sequence[ast.stmt]) -> bool:
    if not stmts:
        return False
    last = stmts[-1]
    return isinstance(last, (ast.Return, ast.Raise, ast.Break, ast.Continue))


def _find_collective_calls(
    nodes: Sequence[ast.stmt], allowed_methods: frozenset[str]
) -> List[tuple[ast.Call, str]]:
    hits: List[tuple[ast.Call, str]] = []
    for stmt in nodes:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Call):
                if isinstance(sub.func, ast.Attribute) and (
                    sub.func.attr in allowed_methods
                ):
                    hits.append((sub, sub.func.attr))
                elif isinstance(sub.func, ast.Name) and sub.func.id in allowed_methods:
                    hits.append((sub, sub.func.id))
    return hits


def scan_rank_local_event_collectives(
    target: Union[str, Path, Callable[..., object]],
    *,
    extra_collective_methods: Sequence[str] = (),
) -> List[AstEffectViolation]:
    """Detect rank-local CUDA event .query() guards gating collective-bearing calls."""
    if callable(target):
        source = textwrap.dedent(inspect.getsource(target))
    elif isinstance(target, Path):
        source = target.read_text(encoding="utf-8")
    else:
        source = textwrap.dedent(target)

    methods = (
        _COLLECTIVE_SYNC_METHODS | frozenset(extra_collective_methods)
        if extra_collective_methods
        else _COLLECTIVE_SYNC_METHODS
    )
    tree = ast.parse(source)
    violations: List[AstEffectViolation] = []
    seen_locs: set[tuple[int, int]] = set()

    def _record(call_node: ast.Call, method_name: str, guard_lineno: int) -> None:
        loc = (call_node.lineno, call_node.col_offset)
        if loc in seen_locs:
            return
        seen_locs.add(loc)
        violations.append(
            AstEffectViolation(
                call_node.lineno,
                call_node.col_offset,
                "rank_local_event_collective",
                f"collective/rank-sync call '{method_name}()' gated by rank-local "
                f".query() at line {guard_lineno} causes multi-rank deadlock",
            )
        )

    def _scan_block(stmts: Sequence[ast.stmt]) -> None:
        query_guard_line: int | None = None
        for stmt in stmts:
            if query_guard_line is not None:
                for call_node, m_name in _find_collective_calls([stmt], methods):
                    _record(call_node, m_name, query_guard_line)
            if isinstance(stmt, ast.If):
                if _expr_has_event_query(stmt.test):
                    for call_node, m_name in _find_collective_calls(stmt.body, methods):
                        _record(call_node, m_name, stmt.lineno)
                    for call_node, m_name in _find_collective_calls(
                        stmt.orelse, methods
                    ):
                        _record(call_node, m_name, stmt.lineno)
                    if not stmt.orelse and _stmt_list_terminates(stmt.body):
                        query_guard_line = stmt.lineno
                _scan_block(stmt.body)
                _scan_block(stmt.orelse)
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                if isinstance(stmt, ast.While) and _expr_has_event_query(stmt.test):
                    for call_node, m_name in _find_collective_calls(stmt.body, methods):
                        _record(call_node, m_name, stmt.lineno)
                _scan_block(stmt.body)
                _scan_block(stmt.orelse)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                _scan_block(stmt.body)
            elif isinstance(stmt, ast.Try):
                _scan_block(stmt.body)
                for handler in stmt.handlers:
                    _scan_block(handler.body)
                _scan_block(stmt.orelse)
                _scan_block(stmt.finalbody)
            elif isinstance(
                stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                _scan_block(stmt.body)

    _scan_block(tree.body)
    return violations
