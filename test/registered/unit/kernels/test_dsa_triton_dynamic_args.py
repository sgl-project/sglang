# SPDX-License-Identifier: Apache-2.0
"""Regression tests for dynamic runtime arguments in DSA Triton kernels.

Verifies that runtime-varying scalar parameters (`page_table_row_stride` in DSA
decode page-table transforms and `tokens` in the DSA CP q-sequence split kernel)
are not annotated as `tl.constexpr` and are listed in `do_not_specialize`.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_REPO_ROOT = Path(__file__).resolve().parents[4]
_HAS_TORCH_AND_TRITON = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("triton") is not None
)

_DYNAMIC_KERNEL_ARGS = (
    (
        "python/sglang/kernels/ops/attention/dsa/transform_index.py",
        "sglang.kernels.ops.attention.dsa.transform_index",
        "transform_index_page_table_decode_kernel",
        "page_table_row_stride",
    ),
    (
        "python/sglang/kernels/ops/attention/dsa/transform_index.py",
        "sglang.kernels.ops.attention.dsa.transform_index",
        "transform_index_page_table_decode_tiled_kernel",
        "page_table_row_stride",
    ),
    (
        "python/sglang/kernels/ops/attention/dsa/transform_index.py",
        "sglang.kernels.ops.attention.dsa.transform_index",
        "transform_index_page_table_prefill_kernel",
        "page_table_stride_0",
    ),
    (
        "python/sglang/kernels/ops/attention/dsa/cp_split.py",
        "sglang.kernels.ops.attention.dsa.cp_split",
        "_dsa_cp_interleave_q_seqs_kernel",
        "tokens",
    ),
)


def _find_kernel_ast(rel_path: str, func_name: str) -> ast.FunctionDef:
    src = (_REPO_ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return node
    raise AssertionError(f"Kernel {func_name} not found in {rel_path}")


class TestDSATritonDynamicArgs(unittest.TestCase):
    def test_ast_dynamic_args_not_constexpr_and_do_not_specialize(self) -> None:
        for rel_path, _, func_name, param_name in _DYNAMIC_KERNEL_ARGS:
            with self.subTest(kernel=func_name, param=param_name):
                fn = _find_kernel_ast(rel_path, func_name)
                arg = next((a for a in fn.args.args if a.arg == param_name), None)
                self.assertIsNotNone(arg, f"{param_name} missing in {func_name}")
                if arg.annotation is not None:
                    self.assertNotIn(
                        "constexpr",
                        ast.unparse(arg.annotation),
                        f"{rel_path}:{func_name} {param_name} must not be tl.constexpr",
                    )

                dns_values = set()
                for dec in fn.decorator_list:
                    if isinstance(dec, ast.Call):
                        for kw in dec.keywords:
                            if kw.arg == "do_not_specialize" and isinstance(
                                kw.value, (ast.List, ast.Tuple)
                            ):
                                for elt in kw.value.elts:
                                    if isinstance(elt, ast.Constant) and isinstance(
                                        elt.value, str
                                    ):
                                        dns_values.add(elt.value)
                self.assertIn(
                    param_name,
                    dns_values,
                    f"{rel_path}:{func_name} must list {param_name!r} in "
                    f"do_not_specialize; got {sorted(dns_values)}",
                )

    @unittest.skipUnless(
        _HAS_TORCH_AND_TRITON, "torch and triton are required for JITFunction check"
    )
    def test_triton_jit_params_not_specialized(self) -> None:
        for _, module_name, func_name, param_name in _DYNAMIC_KERNEL_ARGS:
            with self.subTest(kernel=func_name, param=param_name):
                module = importlib.import_module(module_name)
                kernel = getattr(module, func_name)
                param = next(
                    (p for p in kernel.params if p.name == param_name),
                    None,
                )
                self.assertIsNotNone(param, f"{param_name} missing on {func_name}")
                self.assertFalse(param.is_constexpr)
                self.assertTrue(param.do_not_specialize)


if __name__ == "__main__":
    unittest.main()
