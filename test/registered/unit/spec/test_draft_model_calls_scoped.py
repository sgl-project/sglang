"""Code outside the draft runner's forward that calls into a speculative draft
model runs in the draft's model scope, so it reads the draft's per-model values
(MoE choices, shared-expert layout, linear-attention kernels) rather than the
target's."""

import ast
import pathlib
import unittest

import sglang.srt.speculative.spec_info as _spec_info
from sglang.srt.configs.model_execution import (
    ModelExecutionConfig,
    ModelRole,
    build_moe_backends,
    in_draft_model_scope,
    model_role_scope,
)
from sglang.srt.layers.moe.utils import current_moe_backends, initialize_moe_config
from sglang.srt.runtime_context import get_context, install_model_execution_configs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

# sglang.srt.speculative is a namespace package; locate it through a module in it.
_SPECULATIVE = pathlib.Path(_spec_info.__file__).parent

# Every speculative worker names the draft model it holds ``draft_model`` (an
# attribute, a local or a parameter). A call through that name runs draft code.
_DRAFT_MODEL = "draft_model"
_SCOPE_CONTEXT = "draft_model_scope"
_SCOPE_DECORATOR = "in_draft_model_scope"
# nn.Module introspection walks the module tree without running model code.
_INTROSPECTION = {
    "buffers",
    "children",
    "modules",
    "named_buffers",
    "named_children",
    "named_modules",
    "named_parameters",
    "parameters",
}


def _chain(node):
    """Names along a call or attribute chain, outermost first."""
    names = []
    while True:
        if isinstance(node, ast.Call):
            node = node.func
        elif isinstance(node, ast.Attribute):
            names.append(node.attr)
            node = node.value
        elif isinstance(node, ast.Subscript):
            node = node.value
        else:
            break
    if isinstance(node, ast.Name):
        names.append(node.id)
    return names


def _name(node):
    node = node.func if isinstance(node, ast.Call) else node
    if isinstance(node, ast.Attribute):
        return node.attr
    return getattr(node, "id", None)


def _unscoped_draft_calls(source: str):
    """(function, line) of each call into the draft model that is neither in a
    ``with draft_model_scope()`` block nor in a function decorated with
    ``in_draft_model_scope``."""
    found = []

    def visit(node, function, scoped):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name
            scoped = any(_name(d) == _SCOPE_DECORATOR for d in node.decorator_list)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            if any(_name(item.context_expr) == _SCOPE_CONTEXT for item in node.items):
                scoped = True
        elif isinstance(node, ast.Call) and not scoped:
            chain = _chain(node.func)
            if _DRAFT_MODEL in chain and chain[0] not in _INTROSPECTION:
                found.append((function, node.lineno))
        for child in ast.iter_child_nodes(node):
            visit(child, function, scoped)

    visit(ast.parse(source), "<module>", False)
    return found


class TestDraftModelCallsAreScoped(CustomTestCase):
    def test_every_draft_model_call_enters_the_draft_scope(self):
        unscoped = [
            f"{path.relative_to(_SPECULATIVE)}:{line} ({function})"
            for path in sorted(_SPECULATIVE.rglob("*.py"))
            for function, line in _unscoped_draft_calls(path.read_text())
        ]
        self.assertEqual(
            unscoped,
            [],
            "Calls into the draft model outside its scope; wrap them in "
            "`with draft_model_scope():` or decorate the function with "
            "`@in_draft_model_scope`",
        )

    def test_the_check_sees_direct_and_hooked_calls(self):
        source = (
            "def hook(module, args):\n"
            "    ctx.draft_model.project(args)\n"
            "@in_draft_model_scope\n"
            "def scoped():\n"
            "    self.draft_model.store()\n"
            "def mixed():\n"
            "    target.forward()\n"
            "    with draft_model_scope():\n"
            "        self.draft_model.write()\n"
            "    for m in draft_model.modules():\n"
            "        pass\n"
        )
        self.assertEqual(_unscoped_draft_calls(source), [("hook", 2)])


class TestInDraftModelScope(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args(
            moe_a2a_backend="deepep",
            moe_runner_backend="triton",
            speculative_moe_runner_backend="deep_gemm",
            speculative_moe_a2a_backend="none",
            speculative_algorithm="EAGLE",
        )
        override.install()
        self.addCleanup(override.restore)
        initialize_moe_config()
        install_model_execution_configs(
            {
                role: ModelExecutionConfig(moe_backends=build_moe_backends(role))
                for role in (ModelRole.TARGET, ModelRole.DRAFT)
            }
        )
        # As the scheduler does: its own work describes the served model.
        self.enterContext(model_role_scope(ModelRole.TARGET))

    def test_selects_the_draft_entry_and_restores_including_on_error(self):
        outside = current_moe_backends()
        draft = build_moe_backends(ModelRole.DRAFT)
        self.assertNotEqual(outside, draft)

        @in_draft_model_scope
        def read():
            return current_moe_backends()

        @in_draft_model_scope
        def fail():
            raise RuntimeError("draft step failed")

        self.assertEqual(read(), draft)
        self.assertEqual(current_moe_backends(), outside)
        with self.assertRaisesRegex(RuntimeError, "draft step failed"):
            fail()
        self.assertEqual(current_moe_backends(), outside)


if __name__ == "__main__":
    unittest.main()
