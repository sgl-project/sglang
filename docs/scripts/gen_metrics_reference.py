#!/usr/bin/env python3
"""Generate the metric table in production_metrics.mdx from metrics_collector.py.

    python3 docs/scripts/gen_metrics_reference.py           # rewrite, exit 1 if it changed
    python3 docs/scripts/gen_metrics_reference.py --check   # report only

The generate-metrics-reference pre-commit hook runs it; never edit the table by hand.
The source is parsed, never imported, so this needs neither a GPU nor any dependency.
A definition it cannot read is an error, so a metric is never silently left out.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path
from typing import Dict, Iterator, List, NamedTuple, Tuple

REPO = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = REPO / "python"
SOURCE = PACKAGE_ROOT / "sglang/srt/observability/metrics_collector.py"
PAGE = REPO / "docs/docs/references/production_metrics.mdx"
BEGIN = "{/* BEGIN GENERATED: metrics-reference */}"
END = "{/* END GENERATED: metrics-reference */}"

# Metric class -> the type /metrics reports. GaugeHistogram wraps a Gauge.
METRIC_TYPES = {
    ("prometheus_client", "Counter"): "counter",
    ("prometheus_client", "Gauge"): "gauge",
    ("prometheus_client", "Histogram"): "histogram",
    ("prometheus_client", "Summary"): "summary",
    ("sglang.srt.utils.gauge_histogram", "GaugeHistogram"): "gauge",
}
METRIC_ARGS = ("name", "documentation")
MDX_ESCAPES = str.maketrans(
    {"<": "&lt;", "{": "&#123;", "}": "&#125;", "|": r"\|", "*": r"\*"}
)


class Metric(NamedTuple):
    name: str
    type: str
    help: str


class UnresolvedError(Exception):
    pass


def main() -> None:
    metrics, failures = collect_metrics()
    if failures:
        print(f"metrics reference: FAIL ({len(failures)})", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        sys.exit(1)

    page = PAGE.read_text(encoding="utf-8")
    before, rest = page.split(BEGIN)
    _, after = rest.split(END)
    updated = f"{before}{BEGIN}\n\n{render_table(metrics)}\n\n{END}{after}"
    if updated == page:
        print(f"metrics reference: {len(metrics)} metrics, up to date")
        return
    where = PAGE.relative_to(REPO)
    if "--check" in sys.argv:
        sys.exit(f"{where} out of date; run python3 docs/scripts/{Path(__file__).name}")
    PAGE.write_text(updated, encoding="utf-8")
    print(f"metrics reference: updated {where} ({len(metrics)} metrics)")
    sys.exit(1)


def collect_metrics() -> Tuple[List[Metric], List[str]]:
    tree = parse(SOURCE)
    metrics, failures, seen = set(), [], set()
    for call, metric_type in metric_calls(tree, {}):
        try:
            name = resolve(argument(call, "name"), SOURCE)
            seen.add(name)
            documentation = resolve(argument(call, "documentation"), SOURCE)
        except UnresolvedError as error:
            failures.append(f"{location(call)}: {error}")
            continue
        if metric_type == "counter":
            # prometheus_client exposes every counter with exactly one _total.
            name = name.removesuffix("_total") + "_total"
        metrics.add(Metric(name, metric_type, documentation))

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and re.fullmatch(r"sglang:\w+", node.value)
            and node.value not in seen
        ):
            failures.append(
                f"{location(node)}: {node.value} is not in a metric definition this script reads"
            )
    return sorted(metrics), failures


def metric_calls(
    node: ast.AST, bound: Dict[str, str]
) -> Iterator[Tuple[ast.Call, str]]:
    """Yield (call, metric type) for each definition; `bound` maps names in scope to types."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.ImportFrom):
            for alias in child.names:
                # An unrelated import shadows the name, e.g. collections.Counter.
                bound.pop(alias.asname or alias.name, None)
                metric_type = METRIC_TYPES.get((child.module, alias.name))
                if metric_type:
                    bound[alias.asname or alias.name] = metric_type
        elif isinstance(child, ast.Assign) and isinstance(child.value, ast.BoolOp):
            # Counter = self._counter_cls or _PromCounter
            default = child.value.values[-1]
            if isinstance(default, ast.Name) and default.id in bound:
                bound[child.targets[0].id] = bound[default.id]
        elif isinstance(child, ast.FunctionDef):
            metric_type = helper_type(child, bound)
            if metric_type:
                bound[child.name] = metric_type
            else:
                yield from metric_calls(child, dict(bound))
            continue
        elif (
            isinstance(child, ast.Call)
            and isinstance(child.func, ast.Name)
            and child.func.id in bound
        ):
            yield child, bound[child.func.id]
        yield from metric_calls(child, bound)


def helper_type(function: ast.FunctionDef, bound: Dict[str, str]) -> str | None:
    """Type of a `def helper(name, documentation): return Gauge(name=name, ...)`."""
    statement = function.body[0]
    if (
        tuple(arg.arg for arg in function.args.args) != METRIC_ARGS
        or not isinstance(statement, ast.Return)
        or not isinstance(statement.value, ast.Call)
        or not isinstance(statement.value.func, ast.Name)
    ):
        return None
    passed = {keyword.arg: keyword.value for keyword in statement.value.keywords}
    for arg in METRIC_ARGS:
        if not isinstance(passed.get(arg), ast.Name) or passed[arg].id != arg:
            return None
    return bound.get(statement.value.func.id)


def argument(call: ast.Call, arg: str) -> ast.expr:
    for keyword in call.keywords:
        if keyword.arg == arg:
            return keyword.value
    index = METRIC_ARGS.index(arg)
    if index < len(call.args):
        return call.args[index]
    raise UnresolvedError(f"no {arg} argument")


def resolve(node: ast.expr, path: Path) -> str:
    """Evaluate a string expression found in the module at `path`."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(resolve(value, path) for value in node.values)
    if (
        isinstance(node, ast.FormattedValue)
        and node.conversion == -1
        and node.format_spec is None
    ):
        return resolve(node.value, path)
    if isinstance(node, ast.Name):
        return resolve(*module_constant(node.id, path))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Name)
    ):
        items, items_path = module_constant(node.args[0].id, path)
        if isinstance(items, (ast.Tuple, ast.List)):
            separator = resolve(node.func.value, path)
            return separator.join(resolve(item, items_path) for item in items.elts)
    raise UnresolvedError(f"cannot resolve `{ast.unparse(node)}` statically")


def module_constant(name: str, path: Path) -> Tuple[ast.expr, Path]:
    """The value assigned to a module-level `name`, following sglang imports."""
    for node in parse(path).body:
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
                return node.value, path
        elif isinstance(node, ast.ImportFrom) and node.module.startswith("sglang."):
            for alias in node.names:
                if (alias.asname or alias.name) == name:
                    module = PACKAGE_ROOT / (node.module.replace(".", "/") + ".py")
                    return module_constant(alias.name, module)
    raise UnresolvedError(f"cannot resolve `{name}` statically")


def parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def location(node: ast.expr) -> str:
    return f"{SOURCE.relative_to(REPO)}:{node.lineno}"


def render_table(metrics: List[Metric]) -> str:
    rows = [
        f"| `{metric.name}` | {metric.type} | {to_mdx(metric.help)} |"
        for metric in metrics
    ]
    return "\n".join(["| Metric | Type | Description |", "|---|---|---|", *rows])


def to_mdx(text: str) -> str:
    # Code spans keep --flags from turning into dashes on the rendered page.
    text = re.sub(r"(?<![\w`-])--[a-z][\w-]*", r"`\g<0>`", " ".join(text.split()))
    parts = re.split(r"(`[^`]*`)", text)
    return "".join(
        part.replace("|", r"\|")
        if part.startswith("`")
        else part.translate(MDX_ESCAPES)
        for part in parts
    )


if __name__ == "__main__":
    main()
