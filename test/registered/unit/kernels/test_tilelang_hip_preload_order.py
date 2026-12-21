"""Every TileLang import in SGLang runs after sglang.kernels.tilelang_hip_preload.

TileLang's HIP stub otherwise takes over hipGetDeviceProperties for the AITER
modules loaded after it (see the preload module). isort moves a plain import
below `import tilelang`, so the order is checked on the source.
"""

import ast
import unittest
from pathlib import Path

import sglang
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = Path(sglang.__file__).resolve().parent  # python/sglang
PRELOAD = "sglang.kernels.tilelang_hip_preload"


def _imported_modules(node: ast.AST) -> list:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        return [node.module]
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "import_module"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ):
        return [node.args[0].value]
    return []


def _is_tilelang(module: str) -> bool:
    return module == "tilelang" or module.startswith("tilelang.")


def _misordered(source: str) -> list:
    """Line numbers of TileLang imports with no earlier preload import at module
    level or in the same function."""
    tree = ast.parse(source)
    scope_of = {}

    def visit(node, scope):
        for child in ast.iter_child_nodes(node):
            scope_of[child] = scope
            is_func = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            visit(child, child if is_func else scope)

    visit(tree, tree)
    preloads, tilelang = [], []
    for node, scope in scope_of.items():
        modules = _imported_modules(node)
        if PRELOAD in modules:
            preloads.append((node.lineno, scope))
        elif any(_is_tilelang(m) for m in modules):
            tilelang.append((node.lineno, scope))
    return [
        line
        for line, scope in tilelang
        if not any(
            p_line < line and p_scope in (tree, scope) for p_line, p_scope in preloads
        )
    ]


class TestTilelangHipPreloadOrder(CustomTestCase):
    def test_every_tilelang_import_follows_the_preload(self):
        checked, bad = [], []
        for path in sorted(ROOT.rglob("*.py")):
            source = path.read_text()
            if "tilelang" not in source:
                continue
            checked.append(path)
            bad += [f"{path.relative_to(ROOT)}:{line}" for line in _misordered(source)]
        self.assertGreater(len(checked), 0)
        self.assertEqual(bad, [], f"import {PRELOAD} before TileLang")

    def test_flags_a_lazy_import_without_the_preload(self):
        source = (
            "import importlib\n"
            "def load():\n"
            "    return importlib.import_module('tilelang')\n"
            "def load_ok():\n"
            f"    import {PRELOAD}\n"
            "    import tilelang\n"
        )
        self.assertEqual(_misordered(source), [3])


if __name__ == "__main__":
    unittest.main()
