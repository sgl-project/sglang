"""Check the uncommitted SAIL extraction without importing torch or GPU libraries.

Usage: python test/manual/moe/verify_sail_megamoe_isolation.py --base <upstream-base>
For a stacked merge, use --migration --base <new-pla> --ported <old-megamoe>.

This checks CUDA function/class ASTs after folding only the SAIL platform gate,
exact helper relocation ASTs, and preservation of test inventory/registrations.
It is not a byte-reproduction certificate for a pure relocation commit and does
not prove vendor kernel numerics or performance.
"""

from __future__ import annotations

import argparse
import ast
import copy
import runpy
import subprocess
from functools import lru_cache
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
            if isinstance(value, ast.BoolOp) and type(node.op) is type(value.op):
                values.extend(value.values)
                continue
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


@lru_cache(maxsize=2)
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
    ):
        before = definitions(git_source(ported, source))[name]
        after = definitions(working_source(target))[name]
        assert dump(before) == dump(after), f"Moved helper AST residual: {name}"
    print("PASS: three relocated helper ASTs are unchanged")


def check_precision_apis(ported):
    """Check the selected-precision probe and the APIs common to every launch."""
    path = SAIL + "mega_moe.py"

    def probe(source):
        tree = ast.parse(source)
        (common,) = (
            node.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and ast.unparse(node.targets[0]) == "_PPU_MEGA_MOE_DEEP_GEMM_APIS"
        )
        return dump(common), dump(definitions(source)["require_precision_apis"])

    assert probe(git_source(ported, path)) == probe(working_source(path)), (
        "SAIL MegaMoE precision API contract changed"
    )
    print("PASS: SAIL MegaMoE precision API contract preserved")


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
                name = method.name
                # The shared FP8 tail was restored. Its replacement test must
                # retain at least as many assertions as the old exception test.
                if (
                    name
                    == "test_isolation_allows_only_exact_legacy_compressed_fp8_tail_removal"
                ):
                    name = "test_isolation_rejects_compressed_fp8_tail_changes"
                name = {
                    "test_model_config_initialization_defers_only_sail_sm80_layout": "test_model_config_resolves_quantization_before_dsv4_layout",
                    "test_deepseek_loader_validates_before_cast_and_before_post_load": "test_deepseek_loader_validates_before_cast_and_before_packing",
                    "test_lora_checks_the_expert_layout_before_and_after_packing": "test_lora_uses_preloaded_adapter_union_and_explicit_pool",
                }.get(name, name)
                assert (owner.name, name) not in inventory, (
                    f"Duplicate test: {owner.name}.{name}"
                )
                inventory[(owner.name, name)] = count
    registrations = [
        dump(node.value)
        for node in tree.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id.startswith("register_")
    ]
    return inventory, registrations


API_TEST = "test/registered/unit/layers/moe/test_mega_moe_deepgemm_api.py"
ARGS_TEST = "test/registered/unit/server_args/test_server_args.py"


def check_test_counts(path, before, after):
    missing = before.keys() - after.keys()
    assert not missing, f"Lost test methods: {path}: {sorted(missing)}"
    for name, count in before.items():
        assert after[name] >= count, f"Lost assertion/subTest: {path}:{name}"


def hardware_tests(ported, path, owner, backend, suite):
    collect_tests = runpy.run_path(str(ROOT / "python/sglang/test/ci/ci_register.py"))[
        "collect_tests"
    ]
    (entry,) = collect_tests([str(ROOT / path)])
    assert (entry.backend.name, entry.effective_suite) == (backend, suite), path
    assert entry.est_time > 0 and not entry.nightly and entry.disabled is None, path
    tests, registrations = test_inventory(working_source(path))
    moved = {name: count for (cls, name), count in tests.items() if cls == owner}
    assert moved, f"Missing hardware tests: {path}:{owner}"
    if subprocess.check_output(["git", "ls-tree", ported, "--", path], cwd=ROOT):
        # A post-split reference must retain coverage in each suite independently.
        old, old_reg = test_inventory(git_source(ported, path))
        assert registrations == old_reg, f"Changed CI registrations: {path}"
        check_test_counts(path, old, tests)
        return {}
    return moved


def fold_split(tests, original, controls, other):
    assert tests.get(original) and controls.get(other), (
        f"Lost split test or its assertions: {original}, {other}"
    )
    tests[original] += controls.pop(other)


def include_moved_tests(path, after, ported):
    ppu = "PPU", "extra-test-1-gpu-ppu"
    if path == ARGS_TEST:
        args = hardware_tests(
            ported,
            "test/registered/ppu/test_sail_mega_moe_server_args.py",
            "TestSailMegaMoEServerArgs",
            *ppu,
        )
        if args:
            sm = "test_megamoe_requires_sail_sm89_or_newer"
            cp = "test_glm_interleave_pd_prefill_megamoe_ep"
            fold_split(args, cp, args, "test_glm_interleave_pd_prefill_other_platforms")
            for key in (
                ("TestPrepareServerArgs", sm),
                ("TestContextParallelServerArgs", cp),
            ):
                assert key not in after, f"Duplicate CPU and PPU case: {key}"
                after[key] = args[key[1]]
    if path != API_TEST:
        return
    sail = hardware_tests(
        ported,
        "test/registered/ppu/test_sail_mega_moe_api.py",
        "TestSailMegaMoEApi",
        *ppu,
    )
    cuda = hardware_tests(
        ported,
        "test/registered/moe/test_mega_moe_deepgemm_dispatch.py",
        "TestMegaMoEDispatch",
        "CUDA",
        "base-b-test-1-gpu-small",
    )
    if not sail and not cuda:
        return
    owner = "TestDeepGemmMegaMoeApi"
    # Each split retains its original name on PPU and a second, required control.
    for original, control in {
        "test_ppu_mma_type_follows_transformed_weights": "test_mma_type_ignores_platform_specific_override",
        "test_shape_check_preserves_relu2_and_sail_fp8_contracts": "test_shape_check_preserves_relu2_contract",
    }.items():
        fold_split(sail, original, after, (owner, control))
    for original, control in {
        "test_sail_buffer_collection_owns_stream_scope_and_deduplicates": "test_buffer_collection_avoids_stream_switch",
        "test_compressed_fp8_deepgemm_stays_in_sail_dispatch": "test_compressed_fp8_rejects_deepgemm_and_keeps_triton",
        "test_ppu_sm89_and_newer_use_physical_sm_budget": "test_max_num_sms_without_override",
        "test_kimi_mega_moe_keeps_routed_norm_separate_on_sail": "test_kimi_mega_moe_fuses_routed_norm",
        "test_kimi_k3_situ_selects_ppu_mma_api_without_changing_cuda_path": "test_kimi_k3_situ_uses_cuda_dispatch",
    }.items():
        fold_split(sail, original, cuda, control)
    assert sail.keys().isdisjoint(cuda), "Duplicate API tests across hardware suites"
    for name, count in (sail | cuda).items():
        assert (owner, name) not in after, f"Duplicate CPU and hardware case: {name}"
        after[owner, name] = count


def check_tests(ported, extra_paths=(), *, base=None):
    if base:
        ancestor = subprocess.check_output(
            ["git", "merge-base", base, ported], cwd=ROOT, text=True
        ).strip()
    for path in (
        API_TEST,
        ARGS_TEST,
        "test/registered/unit/layers/attention/test_pla_kda_dispatch.py",
    ) + extra_paths:
        before, old_reg = test_inventory(git_source(ported, path))
        after, new_reg = test_inventory(working_source(path))
        if base and path not in extra_paths:
            # Keep all tests from the new PLA parent plus MegaMoE additions.
            # Tests changed only upstream must follow the new parent.
            shared, shared_reg = test_inventory(git_source(ancestor, path))
            upstream, upstream_reg = test_inventory(git_source(base, path))
            # Follow an upstream suite move only when the PR left registration alone.
            assert old_reg in (shared_reg, upstream_reg), (
                f"Changed PR registrations: {path}"
            )
            assert upstream_reg == new_reg, f"Changed upstream registrations: {path}"
            check_test_counts(path, upstream, after)
            for name, count in before.items():
                if count != shared.get(name):
                    upstream[name] = max(count, upstream.get(name, 0))
            before = upstream
        else:
            assert old_reg == new_reg, f"Changed CI registrations: {path}"
        include_moved_tests(path, after, ported)
        check_test_counts(path, before, after)
    print(
        "PASS: existing test methods, assertion counts and CI registrations preserved"
    )


class MigrationProjection(CudaProjection):
    """Check non-SAIL wiring, removing only verified inert state and default arguments."""

    inert = {
        "_sail_backend": None,
        "defer_sail_expert_layout": False,
        "valid_rows": None,
        "int8_validator": None,
        "use_sail_deepgemm_for_a2a": False,
        "use_sail_deepgemm_for_auto": False,
        "check_eager": False,
        "require_eager_bound": False,
        "include_prefill_max_tokens": False,
        "num_experts_to_check": None,
        "self.use_ppu_mega_moe": False,
    }
    optional = {
        "validate_mega_moe_token_budget": {
            "ppu_channelwise_fp8": False,
            "limits": None,
            "check_eager": False,
            "require_eager_bound": False,
            "include_prefill_max_tokens": False,
        },
        "_get_moe_scheme_dict": {"num_experts_to_check": None},
        "_run_mega_routed": {"valid_rows": None},
        "allocate_mega_moe_buffers": {"forward_stream": None},
        "validate_mega_moe_token_budget_for_model": {"draft_runner": None},
        "forward_mega_moe": {"mask_routes": None},
    }

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load) and node.id in self.inert:
            return ast.Constant(self.inert[node.id])
        return super().visit_Name(node)

    def visit_Assign(self, node):
        names = [ast.unparse(target) for target in node.targets]
        node.value = self.visit(node.value)
        if all(name in self.inert for name in names):
            assert isinstance(node.value, ast.Constant), names
            assert all(node.value.value is self.inert[name] for name in names), names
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
        if (
            ast.unparse(node.func) == "allocate_mega_moe_buffers"
            and ast.unparse(node)
            == "allocate_mega_moe_buffers(self.model, forward_stream=self.forward_stream)"
        ):
            # ModelRunner already owns this stream. The non-SAIL allocator
            # projects to nullcontext(), checked independently in visit_With.
            node.keywords.clear()
        if ast.unparse(node.func) == "validate_mega_moe_token_budget_for_model":
            # Verify the draft call together with its caller in ExpandSharedHelpers.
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

    def visit_With(self, node):
        node = self.generic_visit(node)
        if (
            len(node.items) == 2
            and ast.unparse(node.items[0].context_expr) == "torch.inference_mode()"
            and ast.unparse(node.items[1].context_expr) == "nullcontext()"
            and node.items[1].optional_vars is None
        ):
            node.items.pop()
        if (
            len(node.items) == 1
            and node.items[0].optional_vars is None
            and ast.unparse(node.items[0].context_expr) == "nullcontext()"
            and len(node.body) == 1
            and ast.unparse(node.body[0])
            == "buffers = _collect_mega_moe_buffers(model)"
        ):
            return node.body
        return node

    def visit_ClassDef(self, node):
        node = self.generic_visit(node)
        if node.name == "W8A8Int8Config":
            # On other platforms these overrides have the inherited return values.
            for method in list(node.body):
                if not isinstance(method, ast.FunctionDef):
                    continue
                if method.name == "can_fuse_shared_expert":
                    assert ast.unparse(method.args) == "self"
                    assert ast.unparse(method.body[0]) == "return True"
                    node.body.remove(method)
                elif method.name == "apply_weight_name_mapper":
                    assert ast.unparse(method.args) == "self, hf_to_sglang_mapper"
                    assert not method.body
                    node.body.remove(method)
        if node.name == "MiniMaxM3MoE":
            for stmt in list(node.body):
                if ast.unparse(stmt) == "_shared_overlap_reserved_sms = 16":
                    node.body.remove(stmt)

                    class DefaultSMS(ast.NodeTransformer):
                        def visit_Attribute(self, attr):
                            if ast.unparse(attr) == "self._shared_overlap_reserved_sms":
                                return ast.Name(
                                    id="_SHARED_OVERLAP_RESERVED_SMS", ctx=ast.Load()
                                )
                            return self.generic_visit(attr)

                    DefaultSMS().visit(node)
        return node

    def visit_FunctionDef(self, node):
        original = self.inert
        if node.name == "validate_mega_moe_token_budget_for_model":
            self.inert = {**self.inert, "draft_runner": None}
        if node.name == "forward_mega_moe":
            self.inert = {**self.inert, "mask_routes": None}
        node = self.generic_visit(node)
        self.inert = original
        if node.name in {"_get_moe_scheme_dict", "get_scheme_dict"}:
            for arg in node.args.args:
                if (
                    arg.arg == "layer"
                    and arg.annotation is not None
                    and ast.unparse(arg.annotation)
                    == "torch.nn.Module | type[torch.nn.Module]"
                ):
                    arg.annotation = arg.annotation.left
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
        if node.args.args and node.args.args[-1].arg in allowed:
            argument = node.args.args.pop()
            default = node.args.defaults.pop()
            assert isinstance(default, ast.Constant)
            assert default.value is allowed[argument.arg]
        used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        body = []
        for statement in node.body:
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
        if node.name == "_step5_overrides":
            for i, stmt in enumerate(body):
                if (
                    ast.unparse(stmt)
                    == "overrides['moe_runner_backend'] = _moe_runner_backend(cfg)"
                ):
                    previous = body[i - 1]
                    assert i > 0 and isinstance(previous, ast.Assign)
                    assert [ast.unparse(t) for t in previous.targets] == ["overrides"]
                    assert isinstance(previous.value, ast.Dict)
                    previous.value.keys.append(stmt.targets[0].slice)
                    previous.value.values.append(stmt.value)
                    body.pop(i)
                    break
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
        return node


class ExpandSharedHelpers(ast.NodeTransformer):
    """Inline only known shared helpers; compare their actual bodies with upstream."""

    def __init__(self, helpers):
        self.helpers = helpers

    def visit_FunctionDef(self, node):
        if node.name == "__init__":
            for i, stmt in enumerate(node.body):
                if ast.unparse(stmt).startswith("infer_dsv4_layout = "):
                    # Intentional cross-platform change: skip INT8 and move the
                    # otherwise identical probe behind quantization resolution.
                    gate = node.body[i + 1]
                    assert ast.unparse(gate.test) == "infer_dsv4_layout"
                    (pos,) = [
                        j
                        for j, other in enumerate(node.body)
                        if ast.unparse(other)
                        == "self._apply_load_format_quantization(load_format)"
                    ]
                    assert (
                        pos > i
                        and ast.unparse(node.body[pos - 1])
                        == "self._verify_quantization()"
                    )
                    dtype, probe = node.body[pos + 1 : pos + 3]
                    assert (
                        ast.unparse(dtype)
                        == "expert_dtype = str(quantization_config.get('expert_dtype') or '').lower()"
                    )
                    assert (
                        ast.unparse(probe.test)
                        == "infer_dsv4_layout and (not (expert_dtype == 'int8' or (not expert_dtype and self.quantization == 'w8a8_int8')))"
                    )
                    assert not probe.orelse
                    gate.test = stmt.value
                    helper = node.body[i - 1]
                    assert helper.name == "probe_dsv4_expert_layout"
                    assert not helper.decorator_list and not ast.unparse(helper.args)
                    assert [ast.unparse(n) for n in probe.body] == [
                        "probe_dsv4_expert_layout()"
                    ]
                    gate.body[:0] = helper.body
                    del node.body[pos + 1 : pos + 3]
                    del node.body[i - 1 : i + 1]
                    break
                if (
                    isinstance(stmt, ast.If)
                    and ast.unparse(stmt.test) == "self.is_draft_worker"
                    and any(
                        "validate_mega_moe_token_budget_for_model" in ast.unparse(n)
                        for n in stmt.body
                    )
                ):
                    assert not stmt.orelse and [ast.unparse(n) for n in stmt.body] == [
                        "from sglang.srt.arg_groups.mega_moe_hook import validate_mega_moe_token_budget_for_model",
                        "validate_mega_moe_token_budget_for_model(server_args, draft_runner=self)",
                    ]
                    # The non-SAIL draft hook must immediately return.
                    target = definitions(
                        working_source(SRT + "arg_groups/mega_moe_hook.py")
                    )["validate_mega_moe_token_budget_for_model"]
                    guard = CudaProjection().visit(copy.deepcopy(target)).body[0]
                    assert (
                        ast.unparse(guard) == "if draft_runner is not None:\n    return"
                    )
                    del node.body[i]
                    break
        return self.generic_visit(node)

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
        if isinstance(node.value, ast.Call) and ast.unparse(node.value.func) in {
            "validate_mega_moe_prefill_token_budget",
            "_resolve_dsv4_expert_layout",
            "probe_dsv4_expert_layout",
        }:
            return self.body(node.value)
        return self.generic_visit(node)

    def visit_Assign(self, node):
        if (
            isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "_select_mega_moe_routes"
        ):
            body = self.body(node.value)
            assert len(node.targets) == 1 and isinstance(body[-1], ast.Return)
            assert ast.unparse(node.targets[0]) == ast.unparse(body[-1].value)
            return body[:-1]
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
            and ast.unparse(node.value.func) == "mega_moe_symm_buffer"
        ):
            # The public allocator supplies the same capacity and default activation.
            imports, cap, result = self.body(node.value)
            assert ast.unparse(cap.targets[0]) == "num_max_tokens_per_rank"
            args = result.value.keywords
            assert ast.unparse(args[-1]) == "activation='swiglu'"
            args.pop()
            for arg in args:
                if arg.arg == "num_max_tokens_per_rank":
                    assert ast.unparse(arg.value) == "None"
                    arg.value = cap.value
                elif arg.arg == "mma_type":
                    assert isinstance(arg.value.op, ast.Or)
                    first, arg.value = arg.value.values
                    assert ast.unparse(first) == "None"
            return [imports, result]
        if (
            isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "_forward_mega_moe"
        ):
            return self.body(node.value)
        return self.generic_visit(node)

    def visit_Call(self, node):
        name = ast.unparse(node.func)
        if name in (
            "_mega_gate_platform_supported",
            "_get_kimi_k3_moe_cls",
            "_mega_gate_batch_supported",
        ):
            body = self.body(node)
            assert len(body) == 1 and isinstance(body[0], ast.Return)
            return body[0].value
        if name == "_get_minimax_m3_moe_cls":
            # Keep both sides of the existing ROCm selection.
            guard, default = self.body(node)
            assert isinstance(guard, ast.If) and not guard.orelse
            assert len(guard.body) == 1 and isinstance(guard.body[0], ast.Return)
            assert isinstance(default, ast.Return)
            return ast.IfExp(guard.test, guard.body[0].value, default.value)
        return self.generic_visit(node)


def migration_ast(node, source):
    helpers = definitions(source)
    node = copy.deepcopy(node)
    if (
        isinstance(node, ast.FunctionDef)
        and node.decorator_list
        and ast.unparse(node.decorator_list[0]) == "_backend_op"
    ):
        # Only erase the binding when a non-SAIL import returns the original function.
        check_backend_binding(source)
        expected = ast.parse(
            "def _backend_op(default):\n"
            "    if _sail_backend is None: return default\n"
            "    return getattr(_sail_backend, default.__name__)"
        ).body[0]
        selector = copy.deepcopy(helpers["_backend_op"])
        if ast.get_docstring(selector) is not None:
            selector.body.pop(0)
        assert dump(selector) == dump(expected), "Unexpected MegaMoE operation binding"
        node.decorator_list.pop(0)
    node = MigrationProjection().visit(CudaProjection().visit(node))
    node = ExpandSharedHelpers(helpers).visit(node)
    if "_log_platform_fallback" in helpers:
        noop = MigrationProjection().visit(
            copy.deepcopy(helpers["_log_platform_fallback"])
        )
        assert not noop.body, "Fallback logger is no longer a CUDA no-op"
        node = RemoveNoopFallback().visit(node)
        if node.name == "should_use_mega_gate":
            # Both guards short-circuit before the mode and capacity reads.
            first, second, mode, rows, allowed, result, tail = node.body
            assert (
                ast.unparse(first)
                == "if not envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.get():\n    return False"
            )
            assert ast.unparse(second) == "if forward_batch is None:\n    return False"
            first.test = ast.BoolOp(ast.Or(), [first.test, second.test])
            assert (
                ast.unparse(allowed)
                == "mode_supported = mode.is_decode() or mode.is_extend()"
            )
            assert isinstance(result, ast.Assign)
            assert [ast.unparse(t) for t in result.targets] == ["supported"]
            assert isinstance(result.value, ast.BoolOp) and isinstance(
                result.value.op, ast.And
            )
            assert ast.unparse(result.value.values[0]) == "mode_supported"
            assert ast.unparse(tail) == "return supported"
            result.value.values[0] = allowed.value
            node.body = [first, mode, rows, ast.Return(result.value)]
    return MigrationProjection().visit(node)


def check_backend_binding(source):
    """Only project a module-level backend that is absent off SAIL."""
    projected = CudaProjection().visit(ast.parse(source))
    bindings = [
        ast.unparse(stmt)
        for stmt in projected.body
        if not isinstance(stmt, (ast.FunctionDef, ast.ClassDef))
        and "_sail_backend" in ast.unparse(stmt)
    ]
    assert bindings == ["_sail_backend = None"], bindings


def project_model_wiring(relative, source):
    """Fold only the checked Step5/Qwen defaults. Keep all other module statements."""
    tree = ast.parse(source)

    def definition(scope, name):
        (node,) = [s for s in scope.body if getattr(s, "name", None) == name]
        return node

    def select(scope, condition, taken):
        # Only a single occurrence of the exact guard can be projected.
        (guard,) = [
            s
            for s in scope.body
            if isinstance(s, ast.If) and ast.unparse(s.test) == condition
        ]
        index = scope.body.index(guard)
        scope.body[index : index + 1] = guard.body if taken else guard.orelse

    def inline(scope, assignment, value):
        (stmt,) = [
            s
            for s in scope.body
            if isinstance(s, ast.Assign) and ast.unparse(s) == assignment
        ]
        (target,) = stmt.targets
        index = scope.body.index(stmt)
        scope.body.pop(index)

        class Inline(ast.NodeTransformer):
            def visit_Name(self, node):
                if isinstance(node.ctx, ast.Load) and node.id == target.id:
                    return ast.parse(value, mode="eval").body
                return node

        for following in scope.body[index:]:
            Inline().visit(following)

    if relative == "models/step5.py":
        imports = {
            ("sglang.srt.layers.moe.utils", "get_moe_a2a_backend"),
            ("sglang.srt.runtime_context", "get_platform"),
        }
        guard = "(local := _local_mega_moe())"
        for name, result in (
            ("_local_mega_moe", "None"),
            ("_expert_params_mapping", "_EXPERT_PARAMS_MAPPING"),
        ):
            helper = definition(tree, name)
            tree.body.remove(helper)
            if name == "_local_mega_moe":
                helper = CudaProjection().visit(helper)
            else:
                select(helper, guard, False)
            assert dump(helper) == dump(
                ast.parse(f"def {name}(): return {result}").body[0]
            ), name
        init = definition(definition(tree, "Step5MoE"), "__init__")
        select(init, guard, False)
        inline(init, "experts_cls = FusedMoE", "FusedMoE")
        inline(
            definition(tree, "_step5_stage_facts"),
            "sparse_layers = () if _local_mega_moe() else config.moe_layer_list",
            "config.moe_layer_list",
        )

        class Mapping(ast.NodeTransformer):
            def visit_Call(self, node):
                if ast.unparse(node.func) == "_expert_params_mapping":
                    assert not node.args and not node.keywords
                    return ast.Name(id="_EXPERT_PARAMS_MAPPING", ctx=ast.Load())
                return self.generic_visit(node)

        Mapping().visit(tree)
    else:
        assert relative == "models/qwen2_moe.py"
        imports = {("sglang.srt.utils", "is_sail")}
        block = definition(tree, "Qwen2MoeSparseMoeBlock")
        assert ast.unparse(block.body.pop(0)) == "_mega_moe_front = None"
        init = definition(block, "__init__")
        select(init, "self._use_mega_moe and is_sail()", False)
        inline(init, "router_cls = ReplicatedLinear", "ReplicatedLinear")
        (flag,) = [
            s
            for s in init.body
            if ast.unparse(s)
            == "self._use_mega_moe = get_moe_a2a_backend().is_megamoe()"
        ]
        init.body.remove(flag)
        (idx,) = [
            i
            for i, s in enumerate(init.body)
            if ast.unparse(s) == "self.is_nextn = is_nextn"
        ]
        init.body.insert(idx + 1, flag)
        forward = definition(block, "_forward_mega_moe")
        (init,) = [
            s
            for s in forward.body
            if isinstance(s, ast.Assign)
            and ast.unparse(s) == "shared_output = finalize_shared = None"
        ]
        init.targets.pop()
        for stmt in forward.body:
            if isinstance(stmt, ast.If) and ast.unparse(stmt.test) == "num_tokens > 0":
                select(stmt, "self._mega_moe_front is None", True)
            if (
                isinstance(stmt, ast.If)
                and ast.unparse(stmt.test) == "shared_output is not None"
            ):
                (tail,) = stmt.orelse
                assert (
                    isinstance(tail, ast.If)
                    and ast.unparse(tail.test) == "finalize_shared is not None"
                )
                stmt.orelse = tail.orelse

    for stmt in tree.body.copy():
        if isinstance(stmt, ast.ImportFrom) and not stmt.level:
            for alias in stmt.names.copy():
                key = (stmt.module, alias.name)
                if key in imports and alias.asname is None:
                    imports.remove(key)
                    stmt.names.remove(alias)
            if not stmt.names:
                tree.body.remove(stmt)
    assert not imports, imports
    return tree


def check_migration(base):
    """Compare pre-existing shared definitions, not vendor kernel numerics or performance."""
    total = 0
    for relative in (
        "arg_groups/cp_tp_group_sharing_hook.py",
        "arg_groups/mega_moe_hook.py",
        "arg_groups/model_overrides/step5.py",
        "configs/model_config.py",
        "layers/deep_gemm_wrapper/compile_utils.py",
        "layers/moe/fused_moe_triton/layer.py",
        "layers/moe/mega_moe.py",
        "layers/moe/mega_gate.py",
        "layers/quantization/fp8.py",
        "layers/quantization/mxfp4.py",
        "layers/quantization/compressed_tensors/compressed_tensors.py",
        "layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_fp8_moe.py",
        "layers/quantization/w8a8_int8.py",
        "lora/layers.py",
        "layers/moe/utils.py",
        "model_executor/forward_batch_info.py",
        "model_executor/model_runner.py",
        "model_loader/loader.py",
        "models/deepseek_v4.py",
        "models/glm4_moe.py",
        "models/glm5_next.py",
        "models/kimi_k3.py",
        "models/minimax_m3.py",
        "models/minimax_m3_vl.py",
        "models/qwen2_moe.py",
        "models/step5.py",
    ):
        path = SRT + relative
        before_source = git_source(base, path)
        after_source = working_source(path)
        if "_sail_backend" in after_source:
            check_backend_binding(after_source)
        before = definitions(before_source)
        if relative in ("models/qwen2_moe.py", "models/step5.py"):
            actual = project_model_wiring(relative, after_source)
            assert dump(ast.parse(before_source)) == dump(actual), (
                f"Non-SAIL AST residual: {path}"
            )
            total += len(before)
            continue
        after = definitions(after_source)
        for name, original in before.items():
            assert name in after, f"Removed definition: {path}:{name}"
            if relative == "models/kimi_k3.py":
                # Kimi has real non-SAIL locals named valid_rows; do not fold them.
                expected = CudaProjection().visit(copy.deepcopy(original))
                actual = CudaProjection().visit(copy.deepcopy(after[name]))
                actual = ExpandSharedHelpers(after).visit(actual)
            else:
                expected = migration_ast(original, before_source)
                actual = migration_ast(after[name], after_source)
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
        "after checked normalizations"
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
        check_precision_apis(args.ported or "HEAD")
        check_tests(
            args.ported or "HEAD",
            extra_paths=("test/registered/ppu/test_sail_mega_moe_quantization.py",),
            base=args.base,
        )
    else:
        ported = args.ported or "12139ac8e79f2693a8e35654d61598696821cf53"
        check_cuda(args.base)
        check_relocations(ported)
        check_tests(ported)
