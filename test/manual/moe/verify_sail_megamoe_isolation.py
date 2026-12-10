"""Check the uncommitted SAIL extraction without importing torch or GPU libraries.

Usage: python test/manual/moe/verify_sail_megamoe_isolation.py --base <upstream-base>

This checks CUDA function/class ASTs after folding only the SAIL platform gate,
exact helper relocation ASTs, and preservation of test inventory/registrations.
It is not a byte-reproduction certificate for a pure relocation commit and does
not prove vendor kernel numerics or performance.
"""

from __future__ import annotations

import argparse
import ast
import copy
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRT = "python/sglang/srt/"
SAIL = SRT + "hardware_backend/sail/moe/"


def git_source(ref: str, path: str) -> str:
    return subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=ROOT).decode(
        "utf-8"
    )


def working_source(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


class CudaProjection(ast.NodeTransformer):
    """Substitute only SAIL detection with False; do not evaluate CUDA predicates."""

    def visit_Name(self, node):
        return ast.Constant(False) if node.id == "_is_sail" else node

    def visit_Attribute(self, node):
        if ast.unparse(node) in ("platform.is_sail", "get_platform().is_sail"):
            return ast.Constant(False)
        return self.generic_visit(node)

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id == "is_sail":
            assert not node.args and not node.keywords
            return ast.Constant(False)
        return self.generic_visit(node)

    def visit_UnaryOp(self, node):
        node = self.generic_visit(node)
        if isinstance(node.op, ast.Not) and isinstance(node.operand, ast.Constant):
            if isinstance(node.operand.value, bool):
                return ast.Constant(not node.operand.value)
        return node

    def visit_BoolOp(self, node):
        node = self.generic_visit(node)
        values = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, bool):
                if isinstance(node.op, ast.And) and not value.value:
                    values.append(value)
                    break
                if isinstance(node.op, ast.Or) and value.value:
                    values.append(value)
                    break
                continue
            values.append(value)
        if not values:
            return ast.Constant(isinstance(node.op, ast.And))
        if len(values) == 1:
            return values[0]
        node.values = values
        return node

    def visit_If(self, node):
        node = self.generic_visit(node)
        if isinstance(node.test, ast.Constant) and isinstance(node.test.value, bool):
            return node.body if node.test.value else node.orelse
        return node

    def visit_IfExp(self, node):
        node = self.generic_visit(node)
        if isinstance(node.test, ast.Constant) and isinstance(node.test.value, bool):
            return node.body if node.test.value else node.orelse
        return node


def dump(node):
    return ast.dump(node, include_attributes=False)


def definitions(source):
    return {
        node.name: node
        for node in ast.parse(source).body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }


class RemoveNoopFallback(ast.NodeTransformer):
    def visit_Expr(self, node):
        if isinstance(node.value, ast.Call):
            call = node.value
            if (
                isinstance(call.func, ast.Name)
                and call.func.id == "_log_platform_fallback"
            ):
                assert not call.args and not call.keywords
                return None
        return self.generic_visit(node)


def check_cuda(base):
    total = 0
    for path in (
        SRT + "layers/moe/mega_moe.py",
        SRT + "layers/moe/mega_gate.py",
        SRT + "models/kimi_k3.py",
        SRT + "arg_groups/mega_moe_hook.py",
    ):
        before = definitions(git_source(base, path))
        after = definitions(working_source(path))
        if "_log_platform_fallback" in after:
            noop = CudaProjection().visit(
                copy.deepcopy(after["_log_platform_fallback"])
            )
            assert not noop.body, "Fallback logger is no longer a CUDA no-op"
        for name, original in before.items():
            assert name in after, f"Removed definition: {path}:{name}"
            expected = CudaProjection().visit(copy.deepcopy(original))
            actual = CudaProjection().visit(copy.deepcopy(after[name]))
            actual = RemoveNoopFallback().visit(actual)
            assert dump(expected) == dump(actual), f"CUDA AST residual: {path}:{name}"
            total += 1
    print(f"PASS: {total} pre-existing function/class CUDA ASTs match {base}")


def check_relocations(ported):
    for source, target, name in (
        (
            SRT + "layers/moe/mega_moe.py",
            SAIL + "mega_moe.py",
            "_ppu_mega_moe_mma_type",
        ),
        (SRT + "layers/moe/mega_moe.py", SAIL + "mega_moe.py", "_mega_moe_hit_state"),
        (
            SRT + "layers/moe/mega_gate.py",
            SAIL + "mega_gate.py",
            "_sail_mega_gate_available",
        ),
        (
            SRT + "arg_groups/mega_moe_hook.py",
            SAIL + "mega_moe.py",
            "_require_ppu_mega_moe_deep_gemm_apis",
        ),
    ):
        before = definitions(git_source(ported, source))[name]
        after = definitions(working_source(target))[name]
        assert dump(before) == dump(after), f"Moved helper AST residual: {name}"
    print("PASS: four relocated helper ASTs are unchanged")


def test_inventory(source):
    tree = ast.parse(source)
    inventory = {}
    for owner in tree.body:
        if not isinstance(owner, ast.ClassDef):
            continue
        for method in owner.body:
            if isinstance(method, ast.FunctionDef) and method.name.startswith("test_"):
                count = sum(
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and (
                        node.func.attr.startswith("assert")
                        or node.func.attr == "subTest"
                    )
                    for node in ast.walk(method)
                )
                inventory[(owner.name, method.name)] = count
    registrations = [
        dump(node.value)
        for node in tree.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id.startswith("register_")
    ]
    return inventory, registrations


def check_tests(ported, extra_paths=()):
    for path in (
        "test/registered/unit/layers/moe/test_mega_moe_deepgemm_api.py",
        "test/registered/unit/server_args/test_server_args.py",
        "test/registered/unit/layers/attention/test_pla_kda_dispatch.py",
    ) + extra_paths:
        before, old_reg = test_inventory(git_source(ported, path))
        after, new_reg = test_inventory(working_source(path))
        assert before.keys() <= after.keys(), f"Lost test methods: {path}"
        assert old_reg == new_reg, f"Changed CI registrations: {path}"
        for name, count in before.items():
            assert after[name] >= count, f"Lost assertion/subTest: {path}:{name}"
    print(
        "PASS: existing test methods, assertion counts and CI registrations preserved"
    )


class MigrationProjection(CudaProjection):
    """Check non-SAIL wiring, removing only verified inert state and default arguments."""

    inert = {
        "sail": False,
        "sm80_int8": False,
        "channelwise_fp8": False,
        "sail_budget": False,
        "strict_eager": False,
        "eager_and_graph_budget": False,
        "defer_sail_expert_layout": False,
        "valid_rows": None,
        "int8_validator": None,
        "self.use_ppu_mega_moe": False,
        "self.use_sail_mega_moe": False,
    }
    optional = {
        "validate_mega_moe_token_budget": {
            "require_eager_decode_bound": False,
            "ppu_channelwise_fp8": False,
        },
        "_run_mega_routed": {"valid_rows": None},
        "run_mega_routed_experts": {"activation_alpha": None},
        "allocate_mega_moe_buffers": {"forward_stream": None},
    }
    remote = ast.parse(
        "parse_connector_type(cfg.model_path) == ConnectorType.INSTANCE", mode="eval"
    ).body

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load):
            if node.id in self.inert:
                return ast.Constant(self.inert[node.id])
            if node.id == "remote_instance":
                return copy.deepcopy(self.remote)
        return super().visit_Name(node)

    def visit_Attribute(self, node):
        name = ast.unparse(node)
        if isinstance(node.ctx, ast.Load) and name in self.inert:
            return ast.Constant(self.inert[name])
        return super().visit_Attribute(node)

    def visit_Assign(self, node):
        names = [ast.unparse(target) for target in node.targets]
        node.value = self.visit(node.value)
        if all(name in self.inert for name in names):
            assert isinstance(node.value, ast.Constant), names
            assert all(node.value.value is self.inert[name] for name in names), names
            return None
        if names == ["remote_instance"]:
            assert dump(node.value) == dump(self.remote)
            return None
        return node

    def visit_Compare(self, node):
        node = self.generic_visit(node)
        if (
            isinstance(node.left, ast.Constant)
            and len(node.ops) == 1
            and isinstance(node.comparators[0], ast.Constant)
            and isinstance(node.ops[0], (ast.Is, ast.IsNot))
        ):
            same = node.left.value is node.comparators[0].value
            return ast.Constant(same if isinstance(node.ops[0], ast.Is) else not same)
        return node

    def visit_UnaryOp(self, node):
        node = super().visit_UnaryOp(node)
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.Not)
            and isinstance(node.operand, ast.Compare)
            and len(node.operand.ops) == 1
            and isinstance(node.operand.ops[0], ast.Eq)
            and ast.unparse(node.operand.left) == "_device_sm // 10"
            and ast.unparse(node.operand.comparators[0]) == "10"
        ):
            node.operand.ops = [ast.NotEq()]
            return node.operand
        return node

    def visit_Call(self, node):
        node = super().visit_Call(node)
        if not isinstance(node, ast.Call):
            return node
        allowed = self.optional.get(ast.unparse(node.func), {})
        keywords = []
        for keyword in node.keywords:
            if keyword.arg in allowed:
                assert isinstance(keyword.value, ast.Constant)
                assert keyword.value.value is allowed[keyword.arg]
            elif keyword.arg is None and isinstance(keyword.value, ast.Dict):
                assert not keyword.value.keys, "Non-SAIL path has SAIL-only kwargs"
            else:
                keywords.append(keyword)
        node.keywords = keywords
        return node

    def visit_FunctionDef(self, node):
        node = self.generic_visit(node)
        allowed = self.optional.get(node.name, {})
        kept = []
        for argument, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
            if argument.arg in allowed:
                assert isinstance(default, ast.Constant)
                assert default.value is allowed[argument.arg]
            else:
                kept.append((argument, default))
        node.args.kwonlyargs = [argument for argument, _ in kept]
        node.args.kw_defaults = [default for _, default in kept]
        # valid_rows is the new trailing positional parameter with a default.
        if node.name == "_run_mega_routed" and node.args.args[-1].arg == "valid_rows":
            assert isinstance(node.args.defaults[-1], ast.Constant)
            assert node.args.defaults[-1].value is None
            node.args.args.pop()
            node.args.defaults.pop()
        used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        body = []
        for statement in node.body:
            if (
                node.name == "apply_weights"
                and isinstance(statement, ast.Assign)
                and [ast.unparse(target) for target in statement.targets] == ["x"]
                and ast.unparse(statement.value) == "dispatch_output.hidden_states"
                and not any(
                    isinstance(n, ast.Name)
                    and n.id == "x"
                    and isinstance(n.ctx, ast.Load)
                    for n in ast.walk(node)
                )
            ):
                # Normalize the removed F841 assignment only when x is unused.
                continue
            if (
                isinstance(statement, ast.ImportFrom)
                and statement.module == "sglang.srt.utils"
            ):
                if all(
                    alias.name in {"is_sail", "get_device_sm"}
                    for alias in statement.names
                ):
                    statement.names = [
                        alias for alias in statement.names if alias.name in used
                    ]
                    if not statement.names:
                        continue
            body.append(statement)
        if node.name == "validate_mega_moe_token_budget":
            merged = []
            for statement in body:
                if (
                    merged
                    and isinstance(statement, ast.If)
                    and isinstance(merged[-1], ast.If)
                    and ast.unparse(statement.test) == "kimi"
                    and dump(statement.test) == dump(merged[-1].test)
                    and not statement.orelse
                    and not merged[-1].orelse
                ):
                    assert not any(
                        isinstance(n, ast.Name)
                        and n.id == "kimi"
                        and isinstance(n.ctx, ast.Store)
                        for previous in merged[-1].body
                        for n in ast.walk(previous)
                    )
                    merged[-1].body.extend(statement.body)
                else:
                    merged.append(statement)
            body = merged
        node.body = body
        if node.name == "forward_mega_moe" and len(body) >= 2:
            assignment, returned = body[-2:]
            if (
                isinstance(assignment, ast.Assign)
                and [ast.unparse(t) for t in assignment.targets] == ["output"]
                and isinstance(assignment.value, ast.Call)
                and ast.unparse(assignment.value.func) == "self._add_shared"
                and isinstance(returned, ast.Return)
                and isinstance(returned.value, ast.Name)
                and returned.value.id == "output"
            ):
                node.body[-2:] = [ast.Return(assignment.value)]
        return node


class ExpandSharedHelpers(ast.NodeTransformer):
    """Inline only known shared helpers; compare their actual bodies with upstream."""

    def __init__(self, source):
        self.helpers = definitions(source)

    def body(self, call):
        name = ast.unparse(call.func)
        helper = copy.deepcopy(self.helpers[name])
        params = [arg.arg for arg in helper.args.args]
        assert not helper.args.vararg and not helper.args.kwarg
        assert len(call.args) <= len(params)
        values = dict(zip(params, call.args))
        defaults = dict(zip(params[-len(helper.args.defaults) :], helper.args.defaults))
        defaults.update(
            zip(
                (arg.arg for arg in helper.args.kwonlyargs),
                helper.args.kw_defaults,
            )
        )
        allowed = set(params) | {arg.arg for arg in helper.args.kwonlyargs}
        for keyword in call.keywords:
            assert keyword.arg in allowed and keyword.arg not in values
            values[keyword.arg] = keyword.value
        for param in allowed - values.keys():
            assert param in defaults and defaults[param] is not None
            values[param] = defaults[param]

        class Substitute(ast.NodeTransformer):
            def visit_Name(self, node):
                if isinstance(node.ctx, ast.Load) and node.id in values:
                    return copy.deepcopy(values[node.id])
                return node

        helper = Substitute().visit(helper)
        helper = MigrationProjection().visit(CudaProjection().visit(helper))
        return [
            node
            for node in helper.body
            if not (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            )
        ]

    def visit_Expr(self, node):
        if (
            isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "validate_mega_moe_prefill_token_budget"
        ):
            return self.body(node.value)
        return self.generic_visit(node)

    def visit_Assign(self, node):
        if (
            isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "_collect_mega_moe_buffers"
        ):
            body = self.body(node.value)
            assert [ast.unparse(t) for t in node.targets] == ["buffers"]
            assert isinstance(body[-1], ast.Return)
            assert ast.unparse(body[-1].value) == "buffers"
            return body[:-1]
        return self.generic_visit(node)

    def visit_Return(self, node):
        if (
            isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "_forward_mega_moe"
        ):
            return self.body(node.value)
        return self.generic_visit(node)

    def visit_Call(self, node):
        if ast.unparse(node.func) == "_mega_gate_platform_supported":
            body = self.body(node)
            assert len(body) == 1 and isinstance(body[0], ast.Return)
            return body[0].value
        return self.generic_visit(node)


def migration_ast(node, source):
    node = MigrationProjection().visit(CudaProjection().visit(copy.deepcopy(node)))
    node = ExpandSharedHelpers(source).visit(node)
    helpers = definitions(source)
    if "_log_platform_fallback" in helpers:
        noop = CudaProjection().visit(copy.deepcopy(helpers["_log_platform_fallback"]))
        assert not noop.body, "Fallback logger is no longer a CUDA no-op"
        node = RemoveNoopFallback().visit(node)
    return MigrationProjection().visit(node)


def normalize_legacy_compressed_fp8_tail(node):
    """Allow only the exact PLA tail that is unreachable after SAIL dispatch."""
    assert isinstance(node, ast.ClassDef) and node.name == "CompressedTensorsW8A8Fp8MoE"
    methods = [
        method
        for method in node.body
        if isinstance(method, ast.FunctionDef) and method.name == "apply_weights"
    ]
    assert len(methods) == 1
    dispatch = methods[0].body[-1]
    assert isinstance(dispatch, ast.If)
    assert ast.unparse(dispatch.test) == "self.runner.runner_backend.is_aiter()"
    assert len(dispatch.orelse) == 1 and isinstance(dispatch.orelse[0], ast.If)
    block_dispatch = dispatch.orelse[0]
    assert (
        ast.unparse(block_dispatch.test)
        == "self.weight_quant.strategy == QuantizationStrategy.BLOCK"
    )
    legacy = ast.parse(
        """if self.runner.runner_backend.is_deep_gemm():
    from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmMoeQuantInfo
    quant_info = DeepGemmMoeQuantInfo(
        w13_weight=layer.w13_weight,
        w2_weight=layer.w2_weight,
        use_fp8=True,
        per_channel_quant=self.weight_quant.strategy == QuantizationStrategy.CHANNEL,
        w13_scale=layer.w13_weight_scale,
        w2_scale=layer.w2_weight_scale,
        block_shape=None,
    )
else:
    quant_info = self.get_triton_quant_info(layer)
return self.runner.run(dispatch_output, quant_info)
"""
    ).body
    assert [dump(statement) for statement in block_dispatch.orelse] == [
        dump(statement) for statement in legacy
    ], "Unexpected PLA compressed-tensors FP8 tail; do not mask its changes"
    block_dispatch.orelse = copy.deepcopy(legacy[0].orelse + legacy[1:])
    return node


def check_migration(base):
    """Compare pre-existing shared definitions, not vendor kernel numerics or performance."""
    total = 0
    for relative in (
        "arg_groups/mega_moe_hook.py",
        "configs/model_config.py",
        "layers/moe/mega_moe.py",
        "layers/moe/mega_gate.py",
        "layers/quantization/fp8.py",
        "layers/quantization/mxfp4.py",
        "layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_fp8_moe.py",
        "layers/quantization/w8a8_int8.py",
        "lora/layers.py",
        "models/deepseek_v4.py",
        "models/kimi_k3.py",
        "models/minimax_m3.py",
    ):
        path = SRT + relative
        before_source = git_source(base, path)
        after_source = working_source(path)
        before = definitions(before_source)
        after = definitions(after_source)
        for name, original in before.items():
            assert name in after, f"Removed definition: {path}:{name}"
            if relative == "models/kimi_k3.py":
                # Kimi has real non-SAIL locals named valid_rows; do not fold them.
                expected = CudaProjection().visit(copy.deepcopy(original))
                actual = CudaProjection().visit(copy.deepcopy(after[name]))
            else:
                expected = migration_ast(original, before_source)
                actual = migration_ast(after[name], after_source)
                if (
                    relative
                    == "layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_fp8_moe.py"
                    and name == "CompressedTensorsW8A8Fp8MoE"
                ):
                    # Normalize the baseline only: reintroducing the tail must fail.
                    expected = normalize_legacy_compressed_fp8_tail(expected)
            if isinstance(actual, ast.ClassDef):
                old_methods = {
                    n.name for n in expected.body if isinstance(n, ast.FunctionDef)
                }
                kept = []
                for method in actual.body:
                    if (
                        isinstance(method, ast.FunctionDef)
                        and method.name not in old_methods
                    ):
                        assert (
                            method.name == "restore_weights_before_loading"
                            and not method.body
                        )
                    else:
                        kept.append(method)
                actual.body = kept
            if dump(expected) != dump(actual):
                import difflib

                print(
                    "".join(
                        difflib.unified_diff(
                            ast.unparse(ast.fix_missing_locations(expected)).splitlines(
                                True
                            ),
                            ast.unparse(ast.fix_missing_locations(actual)).splitlines(
                                True
                            ),
                            fromfile=f"{base}:{path}:{name}",
                            tofile=f"working:{path}:{name}",
                        )
                    )
                )
                raise AssertionError(f"Non-SAIL AST residual: {path}:{name}")
            total += 1
    print(
        f"PASS: {total} pre-existing shared definition non-SAIL ASTs match {base} "
        "after checked normalizations (including the exact unreachable FP8 tail)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument(
        "--ported", help="Pre-extraction ref for helper and test preservation checks"
    )
    parser.add_argument(
        "--migration",
        action="store_true",
        help="Verify non-SAIL isolation after the INT8/FP8 extraction",
    )
    args = parser.parse_args()
    if args.migration:
        check_migration(args.base)
        check_tests(
            args.ported or "HEAD",
            extra_paths=("test/registered/ppu/test_sail_mega_moe_quantization.py",),
        )
    else:
        ported = args.ported or "12139ac8e79f2693a8e35654d61598696821cf53"
        check_cuda(args.base)
        check_relocations(ported)
        check_tests(ported)
