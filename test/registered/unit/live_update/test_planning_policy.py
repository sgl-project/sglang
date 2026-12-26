"""Live Update planning regressions use synthetic records and real source bodies."""

import ast
import json
import sys
from pathlib import Path

import msgspec
import pytest

from sglang.srt.live_update import recorder
from sglang.srt.live_update.capabilities import build_capabilities
from sglang.srt.live_update.contracts import Ownership, ownership
from sglang.srt.live_update.differ import diff_source
from sglang.srt.live_update.plan import (
    FileChange,
    Level,
    Plan,
    evaluate_apply_policy,
    plan,
    undo_covered,
)
from sglang.srt.live_update.recorder import LiveEntry, ProcessRole, Stage, StageRecord
from sglang.srt.live_update.source_tree import SourceTree
from sglang.srt.live_update.stage_checks import _collect_qualnames
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

PKG = Path(recorder.__file__).parents[2]
SAMPLER = "srt/layers/sampler.py"
TOPK = "srt/layers/moe/topk.py"
GETTER = "TopKConfig.num_shared_topk_slots"
ENTRY = SAMPLER + "::Sampler.forward"
MODEL = "srt/models/example.py"
LAYER = "srt/layers/example.py"
FLAGS = {"backend_certified": True, "allow_live_runtime": True}
BODY = "class Sampler:\n    def forward(self, x):\n        return x + 1\n"


def edit(path=SAMPLER, old=BODY, new=None):
    return FileChange(
        path=path, old=old, new=new if new is not None else old.replace("+ 1", "+ 2")
    )


def insert(path, name, line="delta = 1"):
    source = (PKG / path).read_text()
    node = _collect_qualnames(ast.parse(source))[name]
    lines = source.splitlines(keepends=True)
    lines.insert(node.end_lineno, " " * (node.col_offset + 4) + line + "\n")
    return edit(path, source, "".join(lines))


def rank(key=ENTRY, stages=(Stage.SERVE,), rank=0, **kwargs):
    return StageRecord(
        role=ProcessRole.RANK,
        pid=rank + 1,
        rank=rank,
        coverage_complete=True,
        functions={key: dict.fromkeys(stages, ())} if stages else {},
        **kwargs,
    )


def parent(*paths, **kwargs):
    return StageRecord(
        role=ProcessRole.HTTP,
        pid=100,
        coverage_complete=True,
        loaded_files=paths,
        **kwargs,
    )


def codes(result):
    return {d.code for d in result.diagnostics}


@pytest.mark.parametrize(
    "architecture,stages,expected",
    [
        ("qwen3-dense", (), Level.WARM_RESTART),
        ("qwen3-moe", (Stage.CONSTRUCT, Stage.WEIGHTS), Level.WEIGHT),
        ("deepseek-mla-moe", (Stage.GRAPHS,), Level.MODEL_FORWARD),
        ("qwen3.5-gdn", (), Level.WARM_RESTART),
    ],
)
def test_topk_observations_across_architectures(architecture, stages, expected):
    key = f"{TOPK}::{GETTER}"
    recs = [rank(key, stages, loaded_files=(TOPK,)), parent(TOPK)]
    result = plan([insert(TOPK, GETTER)], recs, **FLAGS)
    assert result.level == expected, architecture
    assert result.reload_weights == (expected == Level.WEIGHT)
    caps = build_capabilities(recs, **FLAGS)
    assert (
        bool(caps.live_entries)
        == result.live_eligible
        == (expected == Level.MODEL_FORWARD)
    )
    if caps.live_entries:
        assert caps.live_entries[0].expected_level == result.level


@pytest.mark.parametrize(
    "name",
    [
        "prepare_for_caching_req",
        "_select_finished_checkpoint",
        "cleanup_after_caching_req",
    ],
)
def test_mamba_serve_grant_survives_partial_warmup(name):
    """A loaded serving entry need not execute on every pipeline stage."""
    path = "srt/mem_cache/unified_cache/components/mamba.py"
    symbol = "MambaComponent." + name
    key = path + "::" + symbol
    change = insert(path, symbol)
    recs = [rank(key), parent(path)]
    assert plan([change], recs, **FLAGS).level == Level.RUNTIME
    second = rank(key, (), 1, loaded_files=(path,))
    assert plan([change], recs + [second], **FLAGS).level == Level.RUNTIME
    assert symbol in {
        e.symbol for e in build_capabilities([second], **FLAGS).live_entries
    }
    assert not plan([change], [rank(stages=())], **FLAGS).live_eligible


def test_build_capabilities_is_json_safe_and_rechecks_epoch(tmp_path):
    tree = SourceTree(str(tmp_path))
    tree.write({SAMPLER: BODY})
    recs = [rank(), parent(SAMPLER)]
    data = msgspec.to_builtins(build_capabilities(recs, tree, **FLAGS))
    info = json.loads(json.dumps(data))
    assert info["tree_digest"] == tree.digest()
    assert info["rules_summary"]["allow_fallback_default"] is False
    assert set(info["restart_policy"]) == {o.value for o in Ownership}
    assert info["refusal_codes"]["LU_NEW_HELPER"]["category"] == "REWRITE"
    entry = next(e for e in info["live_entries"] if e["symbol"] == "Sampler.forward")
    assert entry["expected_level"] == Level.RUNTIME and entry["owner"] == "rank"
    assert entry["rewrite_hints"] and entry["symbol"] == "Sampler.forward"
    epoch = info["capability_epoch"]
    args = dict(base_digest=tree.digest(), capability_epoch=epoch, **FLAGS)
    result = plan([edit()], recs, tree, **args)
    assert evaluate_apply_policy(result).action == "live"
    for changed in (
        rank(generation=1),
        rank(resource_epoch=1),
        rank(stages=(Stage.WEIGHTS,)),
    ):
        refreshed = plan([edit()], [changed, recs[1]], tree, **args)
        assert "LU_STALE_CAPABILITY" in codes(refreshed)
        assert not evaluate_apply_policy(refreshed, True).allowed
    assert plan(
        [edit()], [rank(), rank(stages=(Stage.WEIGHTS,), rank=1)], tree, **FLAGS
    ).reload_weights


@pytest.mark.parametrize(
    "value",
    [
        "CACHE[x] = 1",
        "self.cache = {}",
        "self.state.flag = 1",
        "self.max_running_requests = 10",
        "self.capacity += 1",
        "setattr(self, 'capacity', 1)",
        "CACHE.update(x)",
        "buf = CACHE\n        buf.append(x)",
        "global last\n        last = x",
        "self.data.copy_(x)",
        "Thread(target=f).start()",
        "del self.max_total_tokens",
        "self.__dict__['x'] = 1",
        "exec('pass')",
        "globals()['x'] = x",
        "self._registry.setdefault(x, 2)",
        "self.req_to_token_pool[0] = x",
        "self.token_to_kv_pool.resize_(x)",
        "self.max_total_num_tokens -= 1",
        "delattr(self, 'cache')",
        "eval(x)",
        "asyncio.create_task(work())",
        "ProcessPoolExecutor().submit(work)",
        "p.start()",
        "Sampler.history.append(x)",
        "out = self.cache\n        out[0] = x",
        "torch.add(x, x, out=self.weight)",
        "self.weight.data.zero_()",
        "CACHE += [x]",
        "self.get_cache().clear()",
        "self.token_to_kv_pool.free(x)",
        "self.registry.reset()",
        "self.set_max_running_requests(100)",
        "getattr(CACHE, 'clear')()",
        "self.load_state_dict(x)",
    ],
)
def test_unregistered_effects_are_not_live(value):
    new = BODY.replace("return", value + "\n        return")
    result = plan([edit(new=new)], [rank()], **FLAGS)
    assert result.level == Level.WARM_RESTART and not result.live_eligible
    assert "LU_PERSISTENT_EFFECT" in codes(result)


def test_real_forward_branch_and_call_argument_edit():
    path = "srt/layers/activation.py"
    source = (PKG / path).read_text()
    original = "return F.gelu(x[..., :d], approximate=self.approximate) * x[..., d:]"
    replacement = """if d > 0:
            return F.gelu(x[..., :d], approximate="tanh") * x[..., d:]
        return torch.clamp(x, min=1)"""
    change = edit(path, source, source.replace(original, replacement, 1))
    rec = rank(path + "::GeluAndMul.forward_native", (Stage.GRAPHS,))
    p = plan([change], [rec], **FLAGS)
    assert p.live_eligible and p.level == Level.MODEL_FORWARD
    assert p.functions[0].function.endswith("::GeluAndMul.forward_native")


def test_existing_alias_cannot_hide_new_mutation():
    old = "from builtins import setattr as assign\n" + BODY.replace(
        "return", "push = CACHE.append\n        return"
    )
    for call in ("assign(self, 'capacity', x)", "push(x)"):
        new = old.replace("return", call + "\n        return")
        assert "LU_PERSISTENT_EFFECT" in codes(
            plan([edit(old=old, new=new)], [rank()], **FLAGS)
        )


def test_local_mutation_and_control_flow_do_not_mask_external_aliases():
    source = "history = []\n" + BODY
    new = source.replace(
        "return x + 1",
        """buf = []
        start = 0
        x = x + 1
        for i in range(start, len(x)):
            if x[i] > 0:
                buf.append(torch.add(max(x[i], 1), 2))
        total = sum(buf)
        while total < 0:
            total += 1
        return {f"v{total}": [i + 1 for i in buf[:2]]}""",
    )
    assert plan([edit(old=source, new=new)], [rank()], **FLAGS).live_eligible
    for alias in ("history", "self.cache", "Sampler.history"):
        unsafe = new.replace("buf = []", f"buf = {alias}")
        assert "LU_PERSISTENT_EFFECT" in codes(
            plan([edit(old=source, new=unsafe)], [rank()], **FLAGS)
        )


@pytest.mark.parametrize("constructor", ["__init__", "__new__", "__post_init__"])
def test_constructor_and_derived_instance_state_cannot_be_swapped(constructor):
    old = BODY + f"    def {constructor}(self): self.n = self.forward(0)\n"
    for new in (old.replace("+ 1", "+ 2"), old.replace("forward(0)", "forward(1)")):
        p = plan([edit(old=old, new=new)], [rank()], **FLAGS)
        assert "LU_DERIVED_STATE" in codes(p) and not p.live_eligible


def test_candidate_cannot_change_policy_or_activate_a_nonentry():
    for new in (
        "@live_entry(owner='rank', mode='serve')\ndef f(x): return x+1",
        "from sglang.srt.live_update.recorder import live_entry\n@live_entry(owner='rank', mode='serve')\ndef f(x): return x+1",
    ):
        result = plan(
            [edit(LAYER, "def f(x): return x", new)], [rank(LAYER + "::f")], **FLAGS
        )
        assert "LU_POLICY_CHANGED" in codes(result)
        assert result.level == Level.FULL_RESTART
        assert not evaluate_apply_policy(result, True).allowed
    result = plan([edit()], [rank(live_entries={})], **FLAGS)
    assert "LU_NOT_ALLOWLISTED" in codes(result)
    assert not result.live_eligible
    stripped = edit(
        LAYER, "@record_stage(Stage.WEIGHTS)\ndef f(): pass", "def f(): pass"
    )
    assert "LU_POLICY_CHANGED" in codes(plan([stripped], [rank()], **FLAGS))


@pytest.mark.parametrize(
    "path,owner,level",
    [
        (LAYER, Ownership.WORKER_PRIVATE, Level.WARM_RESTART),
        (
            "srt/managers/detokenizer_manager.py",
            Ownership.DETOK_PRIVATE,
            Level.WARM_RESTART,
        ),
        ("srt/model_loader/new.py", Ownership.WORKER_PRIVATE, Level.WEIGHT),
        ("srt/entrypoints/new.py", Ownership.PARENT_OWNED, Level.FULL_RESTART),
        ("srt/new_unknown.py", Ownership.UNKNOWN, Level.FULL_RESTART),
        (SAMPLER, Ownership.SHARED_MODULE, Level.FULL_RESTART),
    ],
)
@pytest.mark.parametrize("adding", [True, False])
def test_add_delete_and_fallback_policy(path, owner, level, adding):
    source = "def helper(x): return x+1"
    change = FileChange(
        path=path, old=None if adding else source, new=source if adding else None
    )
    result = plan([change], [rank(), parent(path)], **FLAGS)
    assert ownership(path) == owner
    assert result.fallback_level == result.level == level
    assert "LU_FILE_ADDED_DELETED" in codes(result)
    assert not result.live_eligible
    assert not evaluate_apply_policy(result).allowed
    allowed = evaluate_apply_policy(result, allow_fallback=True)
    assert allowed.allowed == (level != Level.FULL_RESTART)
    assert allowed.action == ("restart" if allowed.allowed else "external_cold_start")
    assert result.diagnostics == allowed.diagnostics
    assert all(
        d.fallback == level and d.reason and d.risk and d.rewrite
        for d in allowed.diagnostics
    )
    assert msgspec.json.decode(msgspec.json.encode(result), type=Plan) == result


def test_structural_and_body_refusals_accumulate_without_weight_penalty():
    old = "@triton.jit\ndef k(x): return x\n"
    new = "import math\ndef _helper(): pass\n@triton.jit\ndef k(x, n:tl.constexpr=False): return x\n"
    p = plan([edit(LAYER, old, new)], [rank(), parent(LAYER)], **FLAGS)
    assert p.level == Level.WARM_RESTART
    assert not p.reload_weights
    assert {"LU_TOP_IMPORT", "LU_NEW_HELPER", "LU_KERNEL_SIGNATURE_CHANGED"} <= codes(p)
    assert all(d.rewrite_allowed == (d.category == "REWRITE") for d in p.diagnostics)
    assert not evaluate_apply_policy(p, "false").allowed
    assert not evaluate_apply_policy(p).allowed
    assert evaluate_apply_policy(p, True).allowed


@pytest.mark.parametrize(
    "new", ["return 1", "def broken(", "# coding: latin-1\nx=1", "break", "x = '\x00'"]
)
def test_invalid_candidates_never_fall_back(new):
    result = plan([edit(LAYER, "pass", new)], [rank()], **FLAGS)
    assert "LU_INVALID_SOURCE" in codes(result)
    assert result.fallback_level is None
    assert evaluate_apply_policy(result, True).action == "fix_source"


@pytest.mark.parametrize(
    "old,new,code",
    [
        ("def f(x): pass", "def f(x=1): pass", "LU_SIGNATURE_CHANGED"),
        ("def f(): pass", "def f(): return lambda: 1", "LU_NEW_CLOSURE"),
        ("def f(): pass", "def f(): import os", "LU_IMPORT_NOT_READY"),
        (
            "@cached\ndef f(): return 1",
            "@cached\ndef f(): return 2",
            "LU_OPAQUE_TARGET",
        ),
        ("def f(): pass\nx=1", "x=1\ndef f(): pass", "LU_LAYOUT_CHANGED"),
    ],
)
def test_differ_preserves_specific_rewrite_reasons(old, new, code):
    diff = diff_source(old, new)
    assert code in {k for k, _ in diff.issues}
    assert diff.refused and not diff.changed


def test_51581_same_file_weight_helper():
    change = insert(
        "srt/models/mllama4.py",
        "Llama4ForConditionalGeneration._handle_expert_weight_params",
    )
    result = plan([change], [rank(), parent(change.path)], **FLAGS)
    assert result.level == Level.WEIGHT and result.reload_weights
    assert any(d.symbol.endswith(".load_weights") for d in result.diagnostics)


def test_55787_real_import_and_quantization_boundary(tmp_path):
    change = insert(
        "srt/layers/moe/utils.py", "should_use_flashinfer_cutlass_moe_fp4_allgather"
    )
    quant = "srt/layers/quantization/modelopt_quant.py"
    tree = SourceTree(str(tmp_path))
    tree.write({change.path: change.old, quant: (PKG / quant).read_text()})
    result = plan([change], [rank(), parent(change.path)], tree, **FLAGS)
    assert result.reload_weights
    assert any(
        d.path == quant and d.symbol.endswith("process_weights_after_loading")
        for d in result.diagnostics
    )


def test_52696_reexported_derived_constant(tmp_path):
    p = "srt/layers/options.py"
    old = "FLAG = 1\nDEFAULT = FLAG + 1\n"
    tree = SourceTree(str(tmp_path))
    tree.write(
        {
            p: old,
            "srt/layers/__init__.py": "from .options import DEFAULT as EXPORTED",
            "srt/entrypoints/http_server.py": "from sglang.srt.layers import EXPORTED",
        }
    )
    result = plan(
        [edit(p, old, "FLAG = 2\nDEFAULT = FLAG + 1\n")],
        [rank(), parent(p)],
        tree,
        **FLAGS,
    )
    assert result.level == Level.FULL_RESTART
    assert any(d.path.endswith("http_server.py") for d in result.diagnostics)


@pytest.mark.parametrize(
    "path,symbol",
    [
        ("kernels/ops/attention/fla/utils.py", "tensor_cache"),
        ("kernels/jit/utils/common.py", "cache_once"),
    ],
)
def test_53610_55420_parent_execution_overrides_worker_boundary(path, symbol):
    change = insert(path, symbol)
    for evidence in (
        {"functions": {path + "::" + symbol: {Stage.BOOT: ()}}},
        {"registered": (path + "::" + symbol,)},
        {"functions": {path + "::" + symbol + ".<locals>.wrapped": {Stage.BOOT: ()}}},
    ):
        result = plan([change], [rank(), parent(**evidence)], **FLAGS)
        assert result.level == Level.FULL_RESTART
        assert "LU_PARENT_CONSUMER" in codes(result)


def test_42688_kernel_and_scheduler_consumption():
    path = "kernels/ops/attention/table_qk_norm_rope.py"
    name = "_table_qk_norm_rope_kernel"
    change = insert(path, name)

    class Adapter:
        family = "triton.jit"

        def owns(self, p):
            return p == path

    recs = [rank(f"{path}::{name}", (Stage.GRAPHS,)), parent(path)]
    result = plan([change], recs, kernels=[Adapter()], **FLAGS)
    assert result.kernel_paths == (path,) and result.level == Level.MODEL_FORWARD
    assert result.reenter_event_loop and result.invalidate_graph_archive
    assert not plan([change], recs, **FLAGS).live_eligible
    assert not plan(
        [change], recs, kernels=[Adapter()], backend_certified=True
    ).live_eligible


def test_default_evaluated_during_module_or_class_construction():
    key = LAYER + "::f"
    rec = rank(key, live_entries={key: LiveEntry("rank", "serve", "request_local")})
    for tail in (
        "DEFAULT = f()",
        "class A:\n    DEFAULT = f()",
        "def g(n=f()): pass",
        "def g(): return f()\nDEFAULT = g()",
    ):
        src = f"def f(): return 2 + 1\n{tail}\n"
        p = plan([edit(LAYER, src)], [rec], **FLAGS)
        assert p.level == Level.WARM_RESTART and "LU_DERIVED_STATE" in codes(p)


def test_default_built_by_static_method_in_class_scope():
    old = "class A:\n    @staticmethod\n    def f(): return 2 + 1\n    DEFAULT = f()"
    p = plan([edit(LAYER, old)], [rank(LAYER + "::A.f", (Stage.GRAPHS,))], **FLAGS)
    assert "LU_DERIVED_STATE" in codes(p) and not p.live_eligible
    assert not p.refused


def test_unchanged_capacity_write_cannot_be_skipped_by_new_control_flow():
    old = BODY.replace("return x + 1", "self.capacity = x")
    new = old.replace("self.capacity", "if x < 0: return\n        self.capacity")
    result = plan([edit(old=old, new=new)], [rank()], **FLAGS)
    assert "LU_PERSISTENT_EFFECT" in codes(result)
    assert result.refused


def test_stage_union_survives_full_restart_and_disabled_backends():
    rec = rank(stages=(Stage.SERVE, Stage.BACKENDS))
    p = plan([edit()], [rec], **FLAGS)
    assert p.level == Level.MODEL_FORWARD and p.rerun == (Stage.BACKENDS, Stage.GRAPHS)
    assert p.reenter_event_loop and p.rebuild_backends and p.rebuild_graphs
    assert plan([edit()], [rec], allow_live_runtime=True).level == Level.WARM_RESTART
    result = plan(
        [
            edit(),
            edit("srt/server_args.py", "x=1", "x=2"),
            edit("srt/model_loader/t.py", "Y=0", "Y=1"),
        ],
        [rec],
        **FLAGS,
    )
    assert result.level == Level.FULL_RESTART
    assert result.full_restart and result.worker_restart and result.reload_weights
    assert (
        result.reenter_event_loop
        and result.rebuild_graphs
        and result.rebuild_backends
        and result.invalidate_graph_archive
    )
    assert not evaluate_apply_policy(result, True).allowed


def test_code_as_data_even_if_only_comments_and_process_roster_gaps():
    change = edit(new=BODY + "# comment")
    assert plan([change], [rank()], **FLAGS).level == Level.SWAP_ONLY
    assert plan([change], [rank(code_as_data=(ENTRY,))], **FLAGS).reload_weights
    assert (
        plan([change], [parent(code_as_data=(SAMPLER,))], **FLAGS).level
        == Level.FULL_RESTART
    )
    stale = plan(
        [edit()],
        [rank()],
        expected_processes=[(ProcessRole.HTTP, 0), (ProcessRole.RANK, 0, 11, 7)],
        **FLAGS,
    )
    assert stale.stale and stale.reload_weights and stale.full_restart


def test_ipc_requires_matching_daemon_generation_and_production():
    ipc = rank(
        "srt/weight_cache/ipc_loader.py::Loader.load_model",
        (Stage.WEIGHTS,),
        weight_manifest_version="v1",
    )
    daemon = StageRecord(
        pid=2,
        role=ProcessRole.WEIGHT_DAEMON,
        coverage_complete=True,
        weight_manifest_version="v1",
        functions={"srt/model_loader/x.py::load": {Stage.WEIGHTS: ()}},
    )
    change = edit(LAYER, "def f(x):return x + 1")
    assert not plan([change], [ipc, daemon], **FLAGS).reload_weights
    for recs in (
        [ipc],
        [ipc, msgspec.structs.replace(daemon, generation=2)],
        [ipc, msgspec.structs.replace(daemon, weight_manifest_version="v2")],
        [ipc, msgspec.structs.replace(daemon, functions={})],
    ):
        result = plan([change], recs, **FLAGS)
        assert result.reload_weights and "LU_PROVENANCE_GAP" in codes(result)


def test_moving_a_grant_or_using_an_alias_requires_a_trusted_baseline():
    marker = "@allow(owner='rank',mode='serve')\n"
    header = "from sglang.srt.live_update.recorder import live_entry as allow\n"
    first, second = "def f(): pass\n", "def g(): pass\n"
    before = header + marker + first + second
    for after in (
        header + first + marker + second,
        header + marker + first + marker + second,
    ):
        p = plan([edit(LAYER, before, after)], [rank()], **FLAGS)
        assert "LU_POLICY_CHANGED" in codes(p)
        assert not evaluate_apply_policy(p, True).allowed


def test_static_and_observed_production_survive_signature_refusal():
    key = LAYER + "::helper"
    p = plan(
        [edit(LAYER, "def helper(x): return x", "def helper(x=1): return x")],
        [rank(key, (Stage.WEIGHTS, Stage.SERVE)), parent(registered=(key,))],
        **FLAGS,
    )
    assert p.full_restart and p.reload_weights and p.reenter_event_loop
    assert {
        "LU_PARENT_CONSUMER",
        "LU_WEIGHT_DEPENDENCY",
        "LU_SIGNATURE_CHANGED",
    } <= codes(p)
    assert all(not d.rewrite_allowed for d in p.diagnostics if d.category == "RESTART")


def test_class_method_consumed_by_a_loader(tmp_path):
    old = "class Converter:\n    def convert(x): return x + 1"
    tree = SourceTree(str(tmp_path))
    tree.write(
        {
            LAYER: old,
            "srt/layers/bridge.py": "from .example import Converter as C\ndef load_weights(x): return C.convert(x)",
        }
    )
    assert plan([edit(LAYER, old)], [rank()], tree, **FLAGS).level == Level.WEIGHT


def test_documented_actions_match_the_wire_protocol():
    text = (Path(recorder.__file__).parent / "LIVE_UPDATE_AGENT_RULES.md").read_text()
    wire = msgspec.to_builtins(build_capabilities([rank()]))
    rows = [r.split("|") for r in text.splitlines() if r.startswith("| LU_")]
    assert {r[1].strip(): r[2].strip() for r in rows} == {
        code: spec["category"] for code, spec in wire["refusal_codes"].items()
    }
    assert [r[2:4] for r in text.splitlines() if r.startswith("| 0")] == [
        f"{n:02d}" for n in range(1, 9)
    ]


@pytest.mark.parametrize(
    "path,expected",
    [
        ("srt/layers/example.py", Level.WARM_RESTART),
        ("srt/mem_cache/cache.py", Level.WARM_RESTART),
        ("srt/managers/schedule_policies/example.py", Level.WARM_RESTART),
        ("kernels/ops/example.py", Level.WARM_RESTART),
        ("srt/layers/quantization/pack.py", Level.WEIGHT),
        ("srt/model_loader/weights.py", Level.WEIGHT),
        (MODEL, Level.WARM_RESTART),
    ],
)
def test_http_import_overlap_is_not_execution_even_for_refused_edits(path, expected):
    old = "class Worker:\n    def step(self): return 1"
    change = edit(path, old, "import math\n" + old)
    imports = {
        path + "::<module>": {Stage.BOOT: ()},
        path + "::Worker": {Stage.BOOT: ()},
    }
    records = [rank(loaded_files=(path,)), parent(path, functions=imports)]
    assert plan([change], records, **FLAGS).level == expected
    held = parent(path, functions=imports, registered=(path + "::Worker.step",))
    assert plan([change], [rank(), held], **FLAGS).level == Level.FULL_RESTART


def test_private_area_of_shared_module_can_restart_without_live_permission():
    src = BODY.replace("forward", "_worker_only")
    result = plan([edit(SAMPLER, src)], [rank(), parent(SAMPLER)], **FLAGS)
    assert result.level == Level.WARM_RESTART
    assert "LU_NOT_ALLOWLISTED" in codes(result)
    outside = src.replace("Sampler", "SharedType")
    assert plan(
        [edit(SAMPLER, outside)], [rank(), parent(SAMPLER)], **FLAGS
    ).full_restart


@pytest.mark.parametrize(
    "path",
    ["srt/managers/pending_abort_table.py", "srt/observability/request_logger.py"],
)
def test_http_retained_modules_cover_unobserved_and_imported_inputs(tmp_path, path):
    tree = SourceTree(str(tmp_path))
    src = "def policy(x): return x + 1"
    owner = (
        "from sglang.srt.layers.example import policy\n"
        "class Retained:\n    def handle(self, x): return policy(x) + 1"
    )
    tree.write({LAYER: src, path: owner})
    for change in (edit(path, owner), edit(LAYER, src)):
        p = plan([change], [rank(), parent(path)], tree, **FLAGS)
        assert p.full_restart and "LU_PARENT_CONSUMER" in codes(p)
        assert (
            evaluate_apply_policy(p, allow_fallback=True).action
            == "external_cold_start"
        )


@pytest.mark.parametrize(
    "path,old,new",
    [
        (
            "srt/observability/req_time_stats.py",
            "    queue_time: float = 0.0",
            "    sampling_wait: Optional[float] = None\n    queue_time: float = 0.0",
        ),
        ("srt/beam_search/types.py", "    tokens: List[int]", "    tokens: List[str]"),
        (
            "srt/utils/weight_versions.py",
            "    start: int\n    end: int",
            "    end: int\n    start: int",
        ),
        (
            "srt/model_executor/cuda_graph_config.py",
            "max_bs: Optional[int] = None",
            "max_bs: Optional[int] = 4",
        ),
    ],
)
def test_http_schema_survives_worker_replacement(tmp_path, path, old, new):
    # Neither msgspec nor a generated dataclass initializer needs to have
    # appeared in the HTTP trace. Use the actual IPC and startup imports.
    owner = (
        "srt/arg_groups/fields/exec_.py"
        if path.endswith("cuda_graph_config.py")
        else "srt/managers/io_struct.py"
    )
    tree = SourceTree(str(tmp_path))
    src = (PKG / path).read_text()
    tree.write({path: src, owner: (PKG / owner).read_text()})
    after = src.replace(old, new, 1)
    assert after != src
    result = plan(
        [edit(path, src, after)], [rank(), parent(owner, path)], tree, **FLAGS
    )
    assert result.full_restart and "LU_PARENT_CONSUMER" in codes(result)
    assert (
        evaluate_apply_policy(result, allow_fallback=True).action
        == "external_cold_start"
    )


def test_nested_ipc_fields_do_not_promote_worker_methods(tmp_path):
    tree = SourceTree(str(tmp_path))
    src = "class Base:\n    size: int = 1\n" + BODY.replace(
        "Sampler:", "Sampler(Base):"
    )
    ipc = "srt/managers/io_struct.py"
    tree.write(
        {
            SAMPLER: src,
            LAYER: "from sglang.srt.layers.sampler import Sampler as S\nclass Box:\n    item: S",
            ipc: "from sglang.srt.layers.example import Box\nclass Message:\n    payload: Box",
        }
    )
    records = [rank(), parent(ipc, SAMPLER)]
    field = edit(SAMPLER, src, src.replace("size: int = 1", "size: int = 2"))
    assert plan([field], records, tree, **FLAGS).full_restart
    method = plan([edit(SAMPLER, src)], records, tree, **FLAGS)
    assert method.live_eligible and method.level == Level.RUNTIME


def test_http_layout_follows_defaults_and_aliases_but_not_unrelated_classes(tmp_path):
    tree = SourceTree(str(tmp_path))
    owner = "srt/managers/req_types.py"
    src = (
        "LIMIT = 8\nclass Config:\n    size: int = LIMIT\nConfigs = list[Config]\n"
        "class Worker:\n    size: int = 32"
    )
    tree.write({LAYER: src, owner: "from sglang.srt.layers.example import Configs"})
    records = [rank(), parent(owner, LAYER)]
    for after in (src.replace("8", "4"), src.replace("list[Config]", "Config")):
        assert plan([edit(LAYER, src, after)], records, tree, **FLAGS).full_restart
    private = edit(LAYER, src, src.replace("32", "16"))
    assert plan([private], records, tree, **FLAGS).level == Level.WARM_RESTART


def test_instance_constructed_in_parent_protects_unobserved_methods(tmp_path):
    tree = SourceTree(str(tmp_path))
    src = "def policy(x): return x + 1"
    owner = (
        "from sglang.srt.layers.example import policy\n"
        "class Held:\n    def __init__(self): pass\n"
        "    def handle(self, x): return policy(x) + 1\n"
        "class Other:\n    def handle(self, x): return x + 1"
    )
    tree.write({MODEL: owner, LAYER: src})
    http = parent(MODEL, functions={MODEL + "::Held.__init__": {Stage.BOOT: ()}})
    rec = rank(MODEL + "::Held.handle", (Stage.FWD,))
    assert not build_capabilities([rec, http], **FLAGS).live_entries
    for change in (
        edit(LAYER, src),
        edit(MODEL, owner, owner.replace("policy(x) + 1", "policy(x) + 2")),
    ):
        assert plan([change], [rec, http], tree, **FLAGS).full_restart
    other = rank(MODEL + "::Other.handle", (Stage.FWD,))
    change = edit(MODEL, owner, owner.replace("return x + 1", "return x + 2"))
    assert plan([change], [other, http], tree, **FLAGS).live_eligible


@pytest.mark.parametrize("path", [LAYER, SAMPLER])
@pytest.mark.parametrize("stage", [Stage.BACKENDS, Stage.GRAPHS, Stage.FWD])
def test_observed_compute_entry_and_conflicts(path, stage):
    change = edit(path, BODY.replace("forward", "helper"))
    key = path + "::Sampler.helper"
    grant = (
        {key: LiveEntry("rank", "observed", "tensor_compute")}
        if path == SAMPLER
        else {}
    )
    rec = rank(key, (stage,), live_entries=grant)
    if grant:
        assert not plan(
            [change], [rank(key, (stage,), live_entries={})], **FLAGS
        ).live_eligible
    recs = [rec, parent(path)]
    p = plan([change], recs, **FLAGS)
    assert p.level == Level.MODEL_FORWARD and p.live_eligible
    assert p.rebuild_backends == (stage == Stage.BACKENDS)
    (entry,) = build_capabilities(recs, **FLAGS).live_entries
    assert entry.mode == "observed" and entry.symbol == "Sampler.helper"
    mixed = plan(
        [change], [rec, rank(key, (Stage.SERVE,), rank=1, live_entries=grant)], **FLAGS
    )
    assert mixed.level == Level.MODEL_FORWARD and mixed.reenter_event_loop
    for other in (
        rank(key, (Stage.WEIGHTS,), rank=1),
        rank(key, (Stage.BOOT,), rank=1),
        parent(registered=(key,)),
        msgspec.structs.replace(
            parent(registered=(key,)), role=ProcessRole.DETOKENIZER
        ),
    ):
        assert not plan([change], [rec, other], **FLAGS).live_eligible
        assert not build_capabilities([rec, other], **FLAGS).live_entries


def test_missing_or_inconsistent_declaration_cannot_use_inferred_grant():
    rec = rank(stages=(Stage.GRAPHS,))
    for table in ({}, {ENTRY: LiveEntry("rank", "serve", "different")}):
        other = rank(stages=(), rank=1, loaded_files=(SAMPLER,), live_entries=table)
        assert not plan([edit()], [rec, other], **FLAGS).live_eligible
        assert not build_capabilities([rec, other], **FLAGS).live_entries


@pytest.mark.parametrize(
    "path",
    [
        "srt/utils/auth_levels.json",
        "srt/layers/joint_schema_head.py",
        "srt/sampling/custom_logit_processor.py",
        "srt/mem_cache/hicache_storage.py",
        "srt/managers/multi_tokenizer_mixin.py",
        "srt/utils/auth.py",
    ],
)
def test_http_consumers_always_restart_parent(path):
    p = plan([edit(path)], [rank()], **FLAGS)
    assert p.full_restart and "LU_PARENT_CONSUMER" in codes(p) and not p.reload_weights


@pytest.mark.parametrize(
    "path,shared",
    [
        ("srt/utils/common.py", True),
        ("srt/compilation/backend.py", False),
        ("srt/disaggregation/decode.py", False),
        ("srt/operations/a.py", False),
        ("srt/batch_overlap/a.py", False),
        ("srt/platforms/cuda.py", True),
        ("srt/constants.py", True),
    ],
)
def test_new_ownership_boundaries_respect_parent_imports(path, shared):
    change = edit(path)
    assert plan([change], [rank()], **FLAGS).level == Level.WARM_RESTART
    p = plan([change], [rank(), parent(path)], **FLAGS)
    assert p.full_restart == shared and not p.reload_weights


def test_real_qwen_forward_layout_does_not_inherit_unrelated_load_evidence():
    path = "srt/models/qwen3.py"
    src = (PKG / path).read_text()
    rec = rank(path + "::Qwen3ForCausalLM.load_weights", (Stage.WEIGHTS,))
    for new in (
        src.replace(
            "    def forward(", "    def _helper(self): pass\n\n    def forward(", 1
        ),
        src.replace("get_embedding: bool = False", "get_embedding: bool = True"),
    ):
        p = plan([edit(path, src, new)], [rec], **FLAGS)
        assert p.level == Level.WARM_RESTART and not p.reload_weights
    assert plan(
        [
            edit(
                path,
                src,
                src.replace("EntryClass = Qwen3ForCausalLM", "EntryClass = []"),
            )
        ],
        [rank()],
        **FLAGS,
    ).reload_weights


@pytest.mark.parametrize(
    "old,new",
    [
        (
            "class M:\n    def load_weights(self): pass",
            "class M:\n    def load_weights(self,x): pass",
        ),
        (
            "class M:\n    def __post_init__(self): pass",
            "class M:\n    def __post_init__(self): self.weight = nn.Parameter(x)",
        ),
        ("EntryClass = [M]", "EntryClass = [N]"),
        ("ModelRegistry.register(A)", "ModelRegistry.register(B)"),
        ("@register_model('a')\nclass A: pass", "@register_model('b')\nclass A: pass"),
        (
            "def setup(): ModelRegistry.register(A)",
            "def setup(): ModelRegistry.register(B)",
        ),
        (None, "class M: pass"),
        ("class M: pass", None),
    ],
)
def test_model_production_survives_structure_changes(old, new):
    p = plan([FileChange(path=MODEL, old=old, new=new)], [rank()], **FLAGS)
    assert p.reload_weights and p.level == Level.WEIGHT
    assert plan([edit("srt/models/registry.py")], [rank()], **FLAGS).reload_weights


def test_docstrings_and_known_decorators_preserve_layout():
    for decorator in (
        "torch.no_grad()",
        "torch.inference_mode()",
        "override",
        "typing.override",
        "abc.abstractmethod",
        "contextlib.contextmanager",
        "functools.wraps(f)",
        "capacity_decision",
    ):
        old = f'"doc"\nclass A:\n    "doc"\n    @{decorator}\n    def f(self): return 1'
        new = old.replace("doc", "new")
        assert not diff_source(old, new).issues
        assert diff_source(old, new.replace("return 1", "return 2")).changed == ("A.f",)
    source = "def resource(x): yield x + 1"
    assert not diff_source(source, source.replace("1", "2")).changed
    source = "@contextmanager\n" + source
    assert diff_source(source, source.replace("1", "2")).changed == ("resource",)


@pytest.mark.parametrize(
    "decorators,family",
    [
        (
            "@vendor.triton.autotune([])\n@vendor.triton.heuristics({})\n@vendor.triton.jit",
            "triton.jit",
        ),
        ("@flyc.kernel", "flydsl.kernel"),
        ("@flydsl.compiler.jit", "flydsl.jit"),
    ],
)
def test_kernel_decorators_require_canonical_adapter(decorators, family):
    src = f"{decorators}\ndef k(x): return x + 1"
    change = edit(LAYER, src)
    assert diff_source(src, change.new).kernel_functions == (("k", family),)
    p = plan([change], [rank(LAYER + "::k", (Stage.GRAPHS,))], **FLAGS)
    assert "LU_KERNEL_UNCERTIFIED" in codes(p) and not p.live_eligible


def test_multihop_weight_dependencies_in_both_revisions(tmp_path):
    tree = SourceTree(str(tmp_path))
    old = "def compute(x): return x + 1"
    bridge = "srt/layers/bridge.py"
    importer = (
        "from .example import compute as calculate\ndef pack(x): return calculate(x)"
    )
    plain = "def pack(x): return x"
    loader = (
        "from sglang.srt.layers.bridge import pack\ndef load_weights(x): return pack(x)"
    )
    tree.write({LAYER: old, bridge: importer, "srt/layers/post.py": loader})
    for before, after in ((importer, plain), (plain, importer)):
        tree.write({bridge: before})
        changes = [edit(LAYER, old), edit(bridge, before, after)]
        view = tree.stage_for_plan(
            {c.path: c.new.encode() for c in changes}, tree.digest()
        )
        result = plan(changes, [rank()], view, **FLAGS)
        assert result.level == Level.WEIGHT
        assert any(d.symbol == "load_weights" for d in result.diagnostics)
    tree.write({bridge: importer})
    assert plan([edit(LAYER, old)], [rank()], tree, **FLAGS).reload_weights


@pytest.mark.parametrize(
    "path,symbol",
    [
        ("srt/model_executor/runner/base_runner.py", "BaseRunner._warmup"),
        ("srt/model_executor/runner/eager_runner.py", "EagerRunner._autotune_buffers"),
        (
            "srt/distributed/device_communicators/triton_symm_mem_ag.py",
            "MultimemAllGatherer._build",
        ),
    ],
)
def test_worker_builders_are_not_replayed_by_recapture(path, symbol):
    # Old recordings may have observed the builder only in the graph scope.
    rec = rank(f"{path}::{symbol}", (Stage.GRAPHS,))
    assert not build_capabilities([rec], **FLAGS).live_entries
    result = plan([insert(path, symbol)], [rec], **FLAGS)
    assert result.level == Level.WARM_RESTART and not result.reload_weights
    assert "LU_DERIVED_STATE" in codes(result)
    assert not evaluate_apply_policy(result).allowed
    assert evaluate_apply_policy(result, allow_fallback=True).action == "restart"


def test_compile_inputs_union_across_ranks_and_recheck_on_undo(tmp_path):
    path = "kernels/ops/attention/generated/desc.py"
    key = path + "::descriptor"
    before = "def descriptor(x): return x + 1"
    recs = [rank(key, (Stage.GRAPHS,), rank=i) for i in range(2)]
    impact = set()
    change = edit(path, before)
    previous = plan([change], recs, **FLAGS, _impact=impact)
    assert previous.live_eligible and previous.level == Level.MODEL_FORWARD
    for source in (path, "kernels/ops/attention/generated/"):
        active = [recs[0], msgspec.structs.replace(recs[1], worker_sources=(source,))]
        assert not build_capabilities(active, **FLAGS).live_entries
        assert plan([change], active, **FLAGS).level == Level.WARM_RESTART
        assert not undo_covered(previous, {path: before}, impact, active, ())
    sibling = path.replace("generated/", "generated_extra/")
    assert plan(
        [edit(sibling, before)],
        [rank(sibling + "::descriptor", (Stage.FWD,), worker_sources=(source,))],
        **FLAGS,
    ).live_eligible


def test_ordinary_helper_feeding_compiled_or_worker_state(tmp_path):
    tree = SourceTree(str(tmp_path))
    helper = "def compute(x): return x + 1"
    rec = rank(LAYER + "::compute", (Stage.FWD,))
    for path, consumer in (
        ("kernels/ops/example.py", "@cute.jit\ndef generate(x): return compute(x)"),
        (
            "srt/model_executor/runner/base_runner.py",
            "class BaseRunner:\n    def _warmup(self): return compute(4)",
        ),
    ):
        src = "from sglang.srt.layers.example import compute\n" + consumer
        tree.write({LAYER: helper, path: src})
        result = plan([edit(LAYER, helper)], [rec], tree, **FLAGS)
        assert result.level == Level.WARM_RESTART and not result.reload_weights
        assert "LU_DERIVED_STATE" in codes(result)
        tree.write({path: None})


def test_unregistered_state_cannot_be_mutated_through_existing_assignments():
    old = BODY.replace(
        "return x + 1",
        "n = x + 1\n        m = n\n        self.max_running_requests = m",
    )
    result = plan([edit(old=old)], [rank()], **FLAGS)
    assert "LU_PERSISTENT_EFFECT" in codes(result)
    assert not result.live_eligible


def test_only_reviewed_tuning_files_can_skip_native_rebuild():
    recs = [rank()]
    path = "kernels/ops/gemm/configs/tuning.json"
    assert plan([edit(path, "{}", '{"t": 32}')], recs).level == Level.WARM_RESTART
    assert not evaluate_apply_policy(plan([edit(path, "{}", "{")], recs), True).allowed
    assert (
        plan([edit("kernels/jit/include/header.cuh", "{}", "[]")], recs).level
        == Level.WARM_RESTART
    )
    assert (
        plan([edit("srt/layers/quantization/weights.json", "{}", "[]")], recs).level
        == Level.WEIGHT
    )


class CudaAdapter:
    family = "sglang.jit"

    def owns(self, path):
        return True  # A permissive adapter must not override policy.


ARGMAX = "kernels/jit/csrc/sampling/argmax.cuh"
NATIVE = dict(kernels=[CudaAdapter()], **FLAGS)


@pytest.mark.parametrize(
    "path",
    [ARGMAX, "kernels/jit/csrc/elementwise/activation.cuh", "kernels/jit/csrc/foo.cu"],
)
def test_owned_cuda_source_requests_graph_replay(tmp_path, path):
    tree = SourceTree(str(tmp_path))
    old = (PKG / path).read_text() if (PKG / path).is_file() else "int v = 0;"
    tree.write({path: old})
    change = edit(path, old, old + "\n// update")
    view = tree.stage_for_plan({path: change.new.encode()}, tree.digest())
    p = plan([change], [rank()], view, **NATIVE)
    assert p.kernel_paths == (path,) and p.kernel_families == ((path, "sglang.jit"),)
    assert p.live_eligible and p.level == Level.MODEL_FORWARD
    assert p.rebuild_graphs and p.reenter_event_loop and p.invalidate_graph_archive
    assert not p.reload_weights and p.rerun == (Stage.GRAPHS,)
    for records, source in (
        ([], tree),
        ([rank()], None),
        ([rank()], SourceTree(str(tmp_path / "empty"))),
    ):
        assert not plan([change], records, source, **NATIVE).live_eligible
    assert not plan([change], [rank()], tree, **FLAGS).live_eligible


@pytest.mark.parametrize(
    "path",
    [
        "kernels/aot/csrc/activation.cu",
        "kernels/jit/lib.cubin",
        "kernels/ops/mm/encode.cuh",
        "kernels/ops/quantization/x.cu",
        "kernels/jit/csrc/quantization/x.cuh",
        "kernels/jit/csrc/pack_weights.cuh",
    ],
)
def test_native_policy_precedes_adapter(tmp_path, path):
    tree = SourceTree(str(tmp_path))
    tree.write({path: "old"})
    p = plan([edit(path, "old", "new")], [rank()], tree, **NATIVE)
    assert not p.live_eligible and not p.kernel_paths
    if "quantization" in path or "weights" in path:
        assert p.reload_weights
    else:
        assert p.full_restart


def test_native_obligations_are_independent_of_file_order(tmp_path):
    tree = SourceTree(str(tmp_path))
    tree.write({ARGMAX: "old"})
    safe = edit(ARGMAX, "old", "new")
    unsafe = edit("srt/model_loader/a.py", "X=1", "X=2")
    for changes in ([safe, unsafe], [unsafe, safe]):
        p = plan(changes, [rank()], tree, **NATIVE)
        assert p.level == Level.WEIGHT and p.reload_weights
        assert p.reenter_event_loop and p.rebuild_graphs


def test_native_launch_consumption_ignores_dormant_imports_but_not_weights(tmp_path):
    tree = SourceTree(str(tmp_path))
    wrapper = "kernels/ops/sampling/argmax_jit.py"
    unused_model = "srt/models/dormant.py"
    tree.write(
        {
            ARGMAX: "old",
            wrapper: (PKG / wrapper).read_text(),
            unused_model: "from sglang.kernels.ops.sampling.argmax_jit import argmax\nclass M:\n    def __init__(self): self.op = argmax",
        }
    )
    change = edit(ARGMAX, "old", "new")
    p = plan([change], [rank(), parent(wrapper)], tree, **NATIVE)
    assert p.live_eligible and p.level == Level.MODEL_FORWARD
    rec = rank(wrapper + "::_jit_argmax_module", (Stage.WEIGHTS,))
    assert plan([change], [rec], tree, **NATIVE).reload_weights


def test_cuda_source_requires_existing_file_and_safe_wrappers(tmp_path):
    tree = SourceTree(str(tmp_path))
    wrapper = "kernels/ops/sampling/wrapper.py"
    tree.write(
        {
            ARGMAX: "old",
            wrapper: 'def compile_it(): return load_jit(cuda_files=["sampling/argmax.cuh"])',
        }
    )
    for old, new in ((None, "new"), ("old", None)):
        p = plan([FileChange(path=ARGMAX, old=old, new=new)], [rank()], tree, **NATIVE)
        assert "LU_FILE_ADDED_DELETED" in codes(p) and not p.kernel_paths
    change = edit(ARGMAX, "old", "new")
    # A common filename fragment is insufficient evidence of ownership.
    unrelated = "kernels/ops/sampling/argmax_jit.py::_jit_argmax_module"
    assert plan(
        [change], [rank(unrelated, (Stage.WEIGHTS,))], tree, **NATIVE
    ).live_eligible
    for key in (wrapper + "::compile_it",):
        p = plan([change], [rank(key, (Stage.WEIGHTS,))], tree, **NATIVE)
        assert p.reload_weights and not p.kernel_paths
        parent_use = parent(functions={key: {Stage.BOOT: ()}})
        p = plan([change], [rank(), parent_use], tree, **NATIVE)
        assert p.full_restart and not p.kernel_paths
    tree.write({ARGMAX: None})
    assert not plan([change], [rank()], tree, **NATIVE).live_eligible


def test_epoch_is_sensitive_to_grants_gaps_and_inventory():
    base = build_capabilities([rank()], **FLAGS)
    for rec in (
        rank(coverage_gap=True),
        rank(loaded_kernels=("k",)),
        rank(live_entries={}),
    ):
        caps = build_capabilities([rec], **FLAGS)
        assert caps.capability_epoch != base.capability_epoch
    assert not build_capabilities([rank(coverage_gap=True)], **FLAGS).ready
    caps = build_capabilities([rank(), parent(registered=(ENTRY,))], **FLAGS)
    assert "Sampler.forward" not in {e.symbol for e in caps.live_entries}


@pytest.mark.parametrize(
    "path",
    [
        "srt/hardware_backend/npu/attention.py",
        "srt/kernel_plugins/nvidia/binding.py",
        "srt/beam_search/scorer.py",
        "srt/rocm_muse_spark/op.py",
        "srt/managers/prefill_delayer.py",
        "srt/disaggregation/utils.py",
        "srt/models/mixed.py",
    ],
)
def test_observed_worker_is_distinct_from_serve_only(path):
    change = edit(path, "def step(x): return x + 1")
    assert plan([change], [rank(path + "::step")], **FLAGS).level == Level.WARM_RESTART
    rec = rank(path + "::step", (Stage.FWD, Stage.SERVE))
    result = plan([change], [rec], **FLAGS)
    assert result.level == Level.MODEL_FORWARD and result.reenter_event_loop


@pytest.mark.parametrize(
    "path",
    [
        "multimodal_gen/model.py",
        "cli/args.py",
        "srt/rust_server/server.py",
        "rust_server/worker.py",
        "kernels/aot/kernel.cu",
        "kernels/jit/plugin.pyd",
        "kernels/jit/plugin.so",
        "kernels/jit/x.cubin",
    ],
)
def test_independent_and_native_restart_does_not_imply_reload(path):
    change = edit(path, "def load_weights(x): return x + 1")
    result = plan([change], [rank()], **FLAGS)
    assert result.full_restart and not result.reload_weights
    mixed = plan([edit("srt/layers/modelopt_utils.py"), change], [rank()], **FLAGS)
    assert mixed.full_restart and mixed.reload_weights


@pytest.mark.parametrize(
    "path", ["srt/models/README.md", "kernels/jit/LICENSE", "AUTHORS"]
)
def test_only_unconsumed_documentation_skips_artifact_invalidation(path):
    change = edit(path, "old", "new")
    result = plan([change], [rank()], **FLAGS)
    assert result.level == Level.WARM_RESTART and not result.reload_weights
    assert plan([change], [rank(), parent(code_as_data=(path,))], **FLAGS).full_restart


def test_f42d1c8ff2_keep_alive_and_worker_only_env(tmp_path):
    path = "srt/environ.py"
    http = "srt/entrypoints/http_server.py"
    old = "class Envs:\n    SGLANG_TIMEOUT_KEEP_ALIVE = EnvInt(5)\n"
    worker = "    SGLANG_NEW_FLAG = EnvBool(True)\n"
    tree = SourceTree(str(tmp_path))
    tree.write(
        {
            path: old,
            LAYER: "x = envs.SGLANG_NEW_FLAG.get()",
            http: "x = envs.SGLANG_TIMEOUT_KEEP_ALIVE.get()",
        }
    )

    def check(src):
        return plan([edit(path, old, src)], [rank(), parent(path, http)], tree, **FLAGS)

    alias = worker.replace(
        "EnvBool(True)", 'EnvBoolWithAlias(True, deprecated_name="OLD")'
    )
    assert check(old + alias).level == Level.WARM_RESTART
    assert check(old + alias.replace('"OLD"', "lookup()")).full_restart
    allowed = check(old + worker)
    assert allowed.level == Level.WARM_RESTART and not allowed.reload_weights
    for src in (
        old.replace("(5)", "(75)"),
        old.replace("KEEP_ALIVE", "NEW"),
        "class Envs: pass",
        old + worker.replace("True", "read_flag()"),
        old + worker + worker,
        old + worker + "    X = SGLANG_NEW_FLAG\n",
    ):
        assert check(src).full_restart
    tree.write({http: "x = envs.SGLANG_NEW_FLAG.get()"})
    assert check(old + worker).full_restart


def test_a1fa4f141b_sequence_does_not_reseed_unchanged_imports(tmp_path):
    path = "srt/layers/logits_processor.py"
    old = (
        "from typing import Optional, Tuple\n"
        "class Processor:\n"
        "    def load_weights(self): return Optional[int], Tuple[int]\n"
        "    def forward(self, x): return x\n"
    )
    new = old.replace("Optional, Tuple", "Optional, Sequence, Tuple").replace(
        "x):", "x: Sequence[int]):"
    )
    tree = SourceTree(str(tmp_path))
    tree.write(
        {
            path: old,
            "srt/entrypoints/http_server.py": "from sglang.srt.layers.logits_processor import Optional",
        }
    )
    rec = rank(path + "::Processor.load_weights", (Stage.WEIGHTS,))
    p = plan([edit(path, old, new)], [rec, parent(path)], tree, **FLAGS)
    assert p.level == Level.WARM_RESTART and not p.reload_weights
    assert plan(
        [edit(path, old, old.replace("Optional,", "Other as Optional,"))],
        [rec],
        tree,
        **FLAGS,
    ).reload_weights


def test_15e7c1d91c_exact_transitive_native_include(tmp_path):
    tree = SourceTree(str(tmp_path))
    header = "kernels/jit/include/sgl_kernel/utils.cuh"
    other = "kernels/jit/include/unrelated/utils.cuh"
    wrapper = "kernels/ops/dispatch.py"
    tree.write(
        {
            header: "old",
            other: "old",
            "kernels/jit/include/sgl_kernel/bridge.cuh": '#include "utils.cuh"',
            "kernels/jit/csrc/foo/entry.cu": "#include <sgl_kernel/bridge.cuh>",
            wrapper: 'def build(): return load_jit(cuda_files=["foo/entry.cu"])',
        }
    )
    rec = rank(wrapper + "::build", (Stage.WEIGHTS,))
    p = plan([edit(header, "old", "new")], [rec], tree, **NATIVE)
    assert p.level == Level.WEIGHT and p.reload_weights
    wrong = plan([edit(other, "old", "new")], [rec], tree, **NATIVE)
    assert wrong.level == Level.MODEL_FORWARD and not wrong.reload_weights
    tree.write({"kernels/jit/csrc/foo/entry.cu": '#include "new.cuh"'})
    assert plan([edit(header, "old", "new")], [rec], tree, **NATIVE).live_eligible


@pytest.mark.parametrize(
    "statement",
    [
        "DEFAULT = f()",
        "DEFAULT = C()",
        "DEFAULT = C().go()",
        "class D:\n    x = f()",
    ],
)
def test_initialization_invokes_functions_but_storing_identity_does_not(statement):
    old = (
        "def f(): return 1\nclass C:\n    def __init__(self): self.fn = f\n"
        "    def go(self): return self.fn()\n"
    )
    if statement == "DEFAULT = C()":
        old = old.replace("self.fn = f", "self.fn = f()")
    rec = rank(LAYER + "::f", (Stage.BACKENDS,))
    if statement != "DEFAULT = C()":
        assert plan(
            [edit(LAYER, old, old.replace("1", "2"))], [rec], **FLAGS
        ).live_eligible
    old += statement
    assert (
        plan([edit(LAYER, old, old.replace("1", "2"))], [rec], **FLAGS).level
        == Level.WARM_RESTART
    )


def test_private_helper_must_be_single_hop_and_owned_by_changed_callers():
    old = "def step(x): return x\n"
    new = "def _twice(x): return x * 2\ndef step(x): return _twice(x)\n"
    rec = rank(LAYER + "::step", (Stage.GRAPHS,))
    result = plan([edit(LAYER, old, new)], [rec], **FLAGS)
    assert result.level == Level.MODEL_FORWARD
    assert diff_source(old, new).added[0].callers == ("step",)
    for src in (
        new + "leak = _twice\n",
        new.replace("x * 2", "_twice(x)"),
        "@decorator\n" + new,
        new.replace("x * 2", "_more(x)") + "def _more(x): return x\n",
        new.replace("x * 2", "CACHE.clear()"),
        new.replace("_twice", "twice"),
    ):
        assert not plan([edit(LAYER, old, src)], [rec], **FLAGS).live_eligible
    model = plan(
        [edit(MODEL, old, new)], [rank(MODEL + "::step", (Stage.GRAPHS,))], **FLAGS
    )
    assert model.level == Level.WARM_RESTART and not model.reload_weights


@pytest.mark.parametrize("local", [False, True])
def test_import_requires_a_new_binding_and_every_rank_loaded(local):
    mod = "srt/runtime_context.py"
    imp = "from sglang.srt.runtime_context import get_exec"
    old = "def run(x):\n    return x"
    new = old.replace("return x", "return get_exec(x)")
    new = new.replace("return", imp + "\n    return") if local else imp + "\n" + new
    rec = rank(LAYER + "::run", (Stage.GRAPHS,), loaded_files=(mod,))
    change = edit(LAYER, old, new)
    assert plan([change], [rec], **FLAGS).live_eligible
    other = msgspec.structs.replace(rec, pid=44, rank=1, loaded_files=())
    assert not plan([change], [rec, other], **FLAGS).live_eligible
    assert diff_source(old, new).imports[0].local == local
    old = (
        old.replace("return", "get_exec = other\n    return")
        if local
        else "get_exec = other\n" + old
    )
    assert not plan([edit(LAYER, old, new)], [rec], **FLAGS).live_eligible


def test_reexport_weight_callback_and_type_checking(tmp_path):
    tree = SourceTree(str(tmp_path))
    old = "def transform(x): return x + 1"
    tree.write(
        {
            LAYER: old,
            "srt/layers/bridge.py": "from .example import transform as convert",
            "srt/layers/__init__.py": "from .bridge import convert as fn",
            "srt/entrypoints/http_server.py": "if TYPE_CHECKING:\n    from sglang.srt.layers import fn",
        }
    )
    rec = rank(LAYER + "::transform", (Stage.GRAPHS,))
    change = edit(LAYER, old)
    assert plan([change], [rec], tree, **FLAGS).live_eligible
    tree.write(
        {
            MODEL: "from sglang.srt.layers import fn\ndef load_weights(xs): return map(fn, xs)"
        }
    )
    assert plan([change], [rec], tree, **FLAGS).level == Level.WEIGHT


def test_fallback_requires_consistency_and_exact_opt_in():
    result = plan([edit(LAYER)], [rank()], **FLAGS)
    assert evaluate_apply_policy(result, True).allowed
    for opt in (1, "true", [], None, False):
        assert not evaluate_apply_policy(result, opt).allowed
    for bad in (
        msgspec.structs.replace(result, full_restart=True),
        msgspec.structs.replace(result, reload_weights=True),
        msgspec.structs.replace(result, stale=("generation",)),
        plan([FileChange(path=LAYER, old=None, new=None)], [rank()], **FLAGS),
        plan([edit()], [rank(monitoring_gap=True)], **FLAGS),
    ):
        assert not evaluate_apply_policy(bad, True).allowed


def test_public_capabilities_and_cached_edits_follow_current_evidence(tmp_path):
    from sglang.srt.live_update import capabilities

    old = "def step(x): return x + 1"
    change = edit(LAYER, old)
    tree = SourceTree(str(tmp_path))
    tree.write({LAYER: old})
    key = LAYER + "::step"
    records = [rank(key, (Stage.GRAPHS,))]
    cap = capabilities(records, tree, **FLAGS)
    assert [e.symbol for e in cap.live_entries] == ["step"]
    first = plan([change], records, tree, **FLAGS)
    assert first.live_eligible
    assert plan([change], records, tree, **FLAGS) == first
    assert plan([change], [rank(key, (Stage.WEIGHTS,))], tree, **FLAGS).reload_weights
    assert plan(
        [change], records + [parent(registered=(key,))], tree, **FLAGS
    ).full_restart
    tree.write(
        {
            MODEL: "from sglang.srt.layers.example import step\ndef load_weights(): return step(0)"
        }
    )
    after = plan([change], records, tree, **FLAGS)
    assert after.reload_weights and after.level == Level.WEIGHT
    assert plan([change], records, tree, base_digest=cap.tree_digest, **FLAGS).stale


def test_real_pool_input_is_protected_but_local_loop_can_skip_work():
    text = "class Sampler:\n    def forward(self, x):\n        n = f(x)\n        bound = n\n        self.max_running_requests = bound\n"
    result = plan(
        [edit(old=text, new=text.replace("f(x)", "changed(x)"))], [rank()], **FLAGS
    )
    assert result.level == Level.WARM_RESTART
    assert not all(d.rewrite_allowed for d in result.diagnostics)
    local = "def fill_from(x, forward_batch):\n    for row in x:\n        forward_batch.out_cache_loc[row] = 0\n"
    updated = local.replace(
        "        forward_batch",
        "        if row < 0:\n            continue\n        forward_batch",
    )
    rec = rank(LAYER + "::fill_from", (Stage.FWD,))
    assert (
        plan([edit(LAYER, local, updated)], [rec], **FLAGS).level == Level.MODEL_FORWARD
    )
    for payload in ("self.token_pool", "self.cache", "GLOBAL_REGISTRY"):
        unsafe = updated.replace("forward_batch.out_cache_loc", payload)
        assert not plan([edit(LAYER, local, unsafe)], [rec], **FLAGS).live_eligible


def test_callback_storage_and_executed_default_at_process_boundary(tmp_path):
    old = "def decode(x): return x + 1"
    change = edit(LAYER, old)
    tree = SourceTree(str(tmp_path))
    tree.write({LAYER: old})
    rec = rank(LAYER + "::decode", (Stage.FWD,))
    bridge = "srt/layers/worker.py"
    header = "from .example import decode\n"
    tree.write(
        {bridge: header + "class C:\n    def __init__(self): self.fn = decode\n"}
    )
    assert plan([change], [rec], tree, **FLAGS).level == Level.MODEL_FORWARD
    tree.write({bridge: header + "class C:\n    DEFAULT = decode(1)\n"})
    assert plan([change], [rec], tree, **FLAGS).level == Level.WARM_RESTART
    tree.write({bridge: header + "def launch(): mp.Process(target=decode)\n"})
    parent_use = parent(functions={bridge + "::launch": {Stage.BOOT: ()}})
    assert plan([change], [rec, parent_use], tree, **FLAGS).live_eligible
    tree.write({bridge: header + "def launch(): return decode(1)\n"})
    assert plan([change], [rec, parent_use], tree, **FLAGS).full_restart


def test_invalid_path_does_not_mask_other_obligations():
    edits = [
        edit("../escape.py"),
        edit("srt/server_args.py"),
        edit("srt/weight_cache/daemon.py"),
    ]
    for changes in (edits, list(reversed(edits))):
        result = plan(changes, [rank()], **FLAGS)
        assert result.full_restart and result.reload_weights
        assert evaluate_apply_policy(result, True).action == "fix_source"


def test_adapter_and_weight_guards_survive_a_cached_native_plan(tmp_path):
    tree = SourceTree(str(tmp_path))
    tree.write({ARGMAX: "old"})
    change = edit(ARGMAX, "old", "new")
    assert plan([change], [rank()], tree, **NATIVE).level == Level.MODEL_FORWARD
    assert plan([change], [rank()], tree, **FLAGS).level == Level.WARM_RESTART
    assert plan([change], [rank()], tree, weight_changed=True, **NATIVE).reload_weights
    broken = plan([change], [rank(coverage_gap=True)], tree, **NATIVE)
    assert not evaluate_apply_policy(broken, True).allowed


def test_kernel_abi_change_is_not_authorized_by_owns():
    class Adapter:
        family = "triton.jit"

        def owns(self, path):
            return True

    old = "@triton.jit\ndef run(x): return x + 1"
    change = edit(LAYER, old, old.replace("(x)", "(x, flag: tl.constexpr=False)"))
    result = plan(
        [change], [rank(LAYER + "::run", (Stage.FWD,))], kernels=[Adapter()], **FLAGS
    )
    assert result.level == Level.WARM_RESTART and not result.kernel_families
    assert "LU_KERNEL_SIGNATURE_CHANGED" in codes(result)


def test_shared_launcher_blocks_both_headers_in_any_order(tmp_path):
    """Deduplicating a launcher must not grant the second header an adapter."""
    tree = SourceTree(str(tmp_path))
    wrapper = "kernels/ops/gemm/wrapper.py"
    headers = ["kernels/jit/csrc/gemm/" + name for name in ("a.cuh", "b.cuh")]
    tree.write(
        {
            wrapper: 'def build(): return load_jit(cuda_files=["gemm/a.cuh", "gemm/b.cuh"])',
            **dict.fromkeys(headers, "old"),
        }
    )
    changes = [edit(h, "old", "new") for h in headers]
    key = wrapper + "::build"
    for patch in (changes, changes[::-1]):
        blocked = plan(patch, [rank(key, (Stage.WEIGHTS,))], tree, **NATIVE)
        assert blocked.level == Level.WEIGHT and not blocked.kernel_paths
        observed = plan(patch, [rank(key, (Stage.GRAPHS,))], tree, **NATIVE)
        assert observed.level == Level.MODEL_FORWARD and observed.kernel_paths == tuple(
            headers
        )


@pytest.mark.parametrize("literal", ['"repack.cuh"', 'f"gemm/tiny_gemm/{name}.cuh"'])
def test_jit_literal_and_directory_prefix_propagate_to_weight_caller(tmp_path, literal):
    tree = SourceTree(str(tmp_path))
    wrapper = "kernels/ops/example.py"
    header = "kernels/jit/csrc/gemm/tiny_gemm/repack.cuh"
    tree.write(
        {
            header: "old",
            wrapper: f"def build(name): return load_jit(cuda_files=[{literal}])",
        }
    )
    rec = rank(wrapper + "::build", (Stage.WEIGHTS,))
    assert plan([edit(header, "old", "new")], [rec], tree, **NATIVE).reload_weights


def test_platform_branch_is_not_module_execution(tmp_path):
    tree = SourceTree(str(tmp_path))
    header = "kernels/jit/csrc/elementwise/activation.cuh"
    path = "srt/layers/activation.py"
    tree.write(
        {
            header: "old",
            path: 'if _is_cuda:\n    def silu_and_mul(): return load_jit(cuda_files=["elementwise/activation.cuh"])',
        }
    )
    rec = rank(path + "::silu_and_mul", (Stage.FWD,))
    p = plan([edit(header, "old", "new")], [rec], tree, **NATIVE)
    assert p.level == Level.MODEL_FORWARD and p.live_eligible and not p.reload_weights


def test_per_request_logprobs_outputs_are_distinct_from_persistent_cache():
    old = "def get_top_logprobs_chunk(top_logprobs_val, x):\n    top_logprobs_val.append(x)\n"
    for name, protected in [
        ("top_logprobs_val", False),
        ("top_logprobs_idx", False),
        ("logprobs_cache", True),
    ]:
        src = old.replace("top_logprobs_val", name)
        result = diff_source(src, src.replace("append(x)", "append(x+1)"))
        assert bool(result.refused) is protected


@pytest.mark.parametrize(
    "consumer,required",
    [
        ("tokenizer", Level.FULL_RESTART),
        ("weights", Level.WEIGHT),
        ("unused", Level.MODEL_FORWARD),
    ],
)
def test_helper_reached_through_class_method(tmp_path, consumer, required):
    tree = SourceTree(str(tmp_path))
    layer = "srt/layers/helper.py"
    bridge = "srt/layers/transform.py"
    host = "srt/managers/tokenizer_manager.py"
    model = "srt/models/toy.py"
    src = "def helper(x): return x+1\n"
    use = "from sglang.srt.layers.transform import Transform\n"
    tree.write(
        {
            layer: src,
            bridge: "from sglang.srt.layers.helper import helper\nclass Transform:\n    @staticmethod\n    def transform(x): return helper(x)\n",
            model if consumer == "weights" else host: use
            + {
                "weights": "def load_weights(x): return Transform.transform(x)\n",
                "tokenizer": "def parse_input(x): return Transform.transform(x)\n",
                "unused": "def parse_input(x): return x\n",
            }[consumer],
        }
    )
    worker = rank(layer + "::helper", (Stage.FWD,), loaded_files=(layer, bridge))
    http = StageRecord(
        role=ProcessRole.HTTP, pid=110, coverage_complete=True, loaded_files=(host,)
    )
    result = plan(
        [edit(layer, src, src.replace("+1", "+2"))], [worker, http], tree, **FLAGS
    )
    assert result.level == required
    assert result.reload_weights == (consumer == "weights")


@pytest.mark.parametrize(
    "write",
    [
        "x[0].zero_()",
        "b=x[1:]\nb.add_(1)",
        "x[1:][0] = 0",
        "torch.relu_(x)",
        "relu_(x)",
        "F.relu(x, inplace=True)",
        "torch.relu_(input=x)",
        "x += 1",
        "a = x.view_as(x)\na.add_(1)",
        "b = x if flag else y\nb.zero_()",
    ],
)
def test_borrowed_slice_or_alias_requires_restart(write):
    old = "def fn(x): return x + 1\n"
    new = "def fn(x):\n    " + write.replace("\n", "\n    ") + "\n    return x+1\n"
    p = plan([edit(LAYER, old, new)], [rank(LAYER + "::fn", (Stage.FWD,))], **FLAGS)
    assert not p.live_eligible and "LU_PERSISTENT_EFFECT" in codes(p)


@pytest.mark.parametrize(
    "expr",
    [
        "K = Layer\nreturn K.compute(x)",
        "obj = Layer()\nreturn obj.compute(x)",
        "return getattr(Layer, 'compute')(x)",
        "return getattr(Layer, method)(x)",
        "f = Layer.compute\nreturn f(x)",
        "K = Layer\nf = K.compute\nreturn f(x)",
    ],
)
def test_class_reference_retains_real_owner(tmp_path, expr):
    src = "class Layer:\n    @staticmethod\n    def compute(x): return x + 1\n"
    tree = SourceTree(str(tmp_path))
    worker = rank(LAYER + "::Layer.compute", (Stage.FWD,))
    use = "from sglang.srt.layers.example import Layer\ndef load_weights(x):\n    "
    tree.write({LAYER: src, MODEL: use + expr.replace("\n", "\n    ")})
    assert plan([edit(LAYER, src)], [worker], tree, **FLAGS).reload_weights
    tree.write({MODEL: use + "return x\n"})
    assert plan([edit(LAYER, src)], [worker], tree, **FLAGS).live_eligible


def test_unobserved_processor_only_on_explicit_text_server(tmp_path):
    src = "def process(x): return x + 1\n"
    path = "srt/multimodal/processors/optional_model.py"
    init = "srt/managers/tokenizer_manager.py::TokenizerManager.init_tokenizer_and_processor"
    tree = SourceTree(str(tmp_path))
    tree.write({path: src})
    http = parent(init.partition("::")[0], functions={init: {Stage.BOOT: ()}})
    worker = rank(loaded_files=(SAMPLER,))

    def check(rec=worker, **flags):
        return plan([edit(path, src)], [rec, http], tree, **FLAGS, **flags)

    assert check().full_restart and check(text_only=1).full_restart
    assert check(text_only=True).level == Level.WARM_RESTART
    assert check(text_only=True, weight_changed=True).level == Level.WEIGHT
    key = path + "::process"
    for kw in (
        dict(loaded_files=(path,)),
        dict(registered=(key,)),
        dict(code_as_data=(path,)),
        dict(functions={key: {Stage.BOOT: ()}}),
        dict(functions={ENTRY: {Stage.BOOT: (key,)}}),
        dict(coverage_gap=True),
        dict(loaded_files=()),
    ):
        assert check(msgspec.structs.replace(worker, **kw), text_only=True).full_restart
    tree.write(
        {
            "srt/disaggregation/encoder/preprocessor.py": "from sglang.srt.multimodal.processors.optional_model import process\n"
        }
    )
    assert check(text_only=True).full_restart


def test_worker_launcher_is_a_boundary_only_for_passive_parent_references(tmp_path):
    source = "srt/managers/scheduler.py"
    host = "srt/entrypoints/engine.py"
    code = (
        "class Scheduler:\n"
        "    def _coalesce_pending_tokens(self): return 2 + 1\n"
        "def run_scheduler_process():\n"
        "    scheduler = Scheduler()\n"
        "    return scheduler._coalesce_pending_tokens()\n"
    )
    use = (
        "from sglang.srt.managers.scheduler import run_scheduler_process\n"
        "class Engine:\n    run_scheduler_process_func = staticmethod(run_scheduler_process)\n"
    )
    tree = SourceTree(str(tmp_path))
    tree.write({source: code, host: use})
    key = source + "::Scheduler._coalesce_pending_tokens"
    worker = rank(key, (Stage.GRAPHS,), loaded_files=(source,))

    def check(patch, http=parent(host)):
        return plan([patch], [worker, http], tree, **FLAGS)

    change = edit(source, code)
    assert check(change).live_eligible
    assert check(
        change, parent(host, registered=(source + "::run_scheduler_process",))
    ).full_restart
    changed_entry = edit(
        source, code, code.replace("return scheduler.", "return 1 + scheduler.")
    )
    assert check(changed_entry).full_restart
    for actual in (
        "run_scheduler_process()",
        "callback = run_scheduler_process",
        "Engine.run_scheduler_process_func()",
    ):
        tree.write({host: use + actual + "\n"})
        assert check(change).full_restart


def test_aliases_do_not_taint_unrelated_local_names(tmp_path):
    src = "class Layer:\n    @staticmethod\n    def compute(x): return x + 1\n"
    use = "from sglang.srt.layers.example import Layer\n"
    other = "def load_weights(x): return K.compute(x)\n"
    tree = SourceTree(str(tmp_path))
    worker = rank(LAYER + "::Layer.compute", (Stage.FWD,))
    tree.write({LAYER: src, MODEL: use + "def first():\n    K = Layer\n" + other})
    patch = [edit(LAYER, src)]
    assert plan(patch, [worker], tree, **FLAGS).live_eligible
    tree.write({MODEL: use + "K = Layer\n" + other})
    assert plan(patch, [worker], tree, **FLAGS).reload_weights


def test_indirect_text_processor_import_still_checks_for_live_evidence(tmp_path):
    path = "srt/multimodal/processors/cold.py"
    peer = "srt/multimodal/processors/consumer.py"
    src = "def process(x): return x + 1\n"
    tree = SourceTree(str(tmp_path))
    tree.write(
        {path: src, peer: "from sglang.srt.multimodal.processors.cold import process\n"}
    )
    init = "srt/managers/tokenizer_manager.py::TokenizerManager.init_tokenizer_and_processor"
    worker = rank(loaded_files=(SAMPLER,))

    def check(*loaded):
        http = parent(
            init.partition("::")[0], *loaded, functions={init: {Stage.BOOT: ()}}
        )
        return plan([edit(path, src)], [worker, http], tree, text_only=True, **FLAGS)

    assert check().level == Level.WARM_RESTART
    assert check(peer).full_restart
    assert check().level == Level.WARM_RESTART


@pytest.mark.parametrize(
    "expr",
    [
        "x.t()",
        "x.to(x.dtype)",
        "x.type_as(x)",
        "x.unfold(0, 1, 1)",
        "x.chunk(1)[0]",
        "x.transpose(0, 1)",
        "x.movedim(0, 1)",
        "x.swapaxes(0, 1)",
        "x.split(1)[0]",
        "x.unbind()[0]",
        "x.diagonal()",
        "x.ravel()",
        "x.adjoint()",
        "x.conj()",
        "torch.reshape(x, (-1,))",
    ],
)
def test_tensor_views_do_not_hide_input_mutation(expr):
    old = "def fn(x): return x\n"
    updated = f"def fn(x):\n    tmp = {expr}\n    tmp.zero_()\n    return x\n"
    worker = rank(LAYER + "::fn", (Stage.FWD,))
    rejected = plan([edit(LAYER, old, updated)], [worker], **FLAGS)
    assert not rejected.live_eligible and "LU_PERSISTENT_EFFECT" in codes(rejected)
    copied = updated.replace(expr, expr + ".clone()")
    assert plan([edit(LAYER, old, copied)], [worker], **FLAGS).live_eligible


def test_renamed_tensor_mutator_cannot_write_a_borrowed_argument():
    old = "from torch import relu_ as activate\ndef fn(x): return x\n"
    change = edit(LAYER, old, old.replace("return x", "return activate(x)"))
    assert "LU_PERSISTENT_EFFECT" in codes(
        plan([change], [rank(LAYER + "::fn", (Stage.FWD,))], **FLAGS)
    )


def test_moe_activation_alias_does_not_mask_a_weight_consumer(tmp_path):
    path = "srt/layers/quantization/example.py"
    wrapper = "kernels/ops/sampling/wrap_activation.py"
    src = (
        "from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase\n"
        "from sglang.kernels.ops.sampling.wrap_activation import activate\n"
        "def compute(x):\n    kernel = activate\n    return kernel(x)\n"
        "class Method(FusedMoEMethodBase):\n    def apply(self, x): return compute(x)\n"
    )
    tree = SourceTree(str(tmp_path))
    tree.write(
        {
            ARGMAX: "old",
            wrapper: 'def activate(x): return load_jit("argmax.cuh")(x)',
            path: src,
        }
    )
    patch = [edit(ARGMAX, "old", "new")]
    assert plan(patch, [rank()], tree, **NATIVE).level == Level.MODEL_FORWARD
    observed = rank(path + "::compute", (Stage.WEIGHTS,))
    assert plan(patch, [observed], tree, **NATIVE).reload_weights
    tree.write({path: src.replace("base_config", "custom_config")})
    assert plan(patch, [rank()], tree, **NATIVE).reload_weights
    for other in ("load_weights", "prepare_unknown"):
        tree.write({path: src + f"def {other}(x): return compute(x)\n"})
        assert plan(patch, [rank()], tree, **NATIVE).reload_weights


@pytest.mark.parametrize(
    "body",
    [
        "tmp = torch.as_tensor(x); tmp.zero_()",
        "tmp = x.numpy(); tmp[0] = 0",
        "np.copyto(x.numpy(), values)",
        "tmp = [v for v in x]; tmp[0].zero_()",
        "tmp = maybe_view(x); tmp.add_(1)",
        "tmp = {'buf': x}; tmp['buf'].fill_(0)",
        "tmp = [x]; tmp[0].zero_()",
        "tmp = x.clone(); tmp.set_(x); tmp.zero_()",
        "mutate = torch.relu_; mutate(x)",
        "mutate = getattr(x, name); mutate()",
        "F.dropout(x, 0.5, True, True)",
        "index = x.to(torch.long); index = slice(None); y = x[:, index]; y.zero_()",
    ],
)
def test_caller_storage_write_requires_restart(body):
    old = "def fn(x): return x + 1\n"
    rec = rank(LAYER + "::fn", (Stage.FWD,))
    new = old.replace("return", body + "; return")
    assert "LU_PERSISTENT_EFFECT" in codes(
        plan([edit(LAYER, old, new)], [rec], **FLAGS)
    )
    safe = old.replace("return", "tmp = maybe_view(x).clone(); tmp.add_(1); return")
    assert plan([edit(LAYER, old, safe)], [rec], **FLAGS).live_eligible


@pytest.mark.parametrize(
    "old,new",
    [
        (
            "buf = x.clone(); buf.add_(1); x.copy_(buf)",
            "buf = x.clone(); buf.add_(2); x.copy_(buf)",
        ),
        ("if x.ready: x.write(1)", "while x.ready: x.write(1)"),
        ("for a, b in x: x.write(a)", "for b, a in x: x.write(a)"),
    ],
)
def test_same_write_different_input_or_control_flow(old, new):
    before, after = ("def fn(x):\n    " + body + "\n" for body in (old, new))
    result = plan(
        [edit(LAYER, before, after)], [rank(LAYER + "::fn", (Stage.FWD,))], **FLAGS
    )
    assert not result.live_eligible and "LU_PERSISTENT_EFFECT" in codes(result)


@pytest.mark.parametrize(
    "consumer",
    [
        "def load_weights(x, *, f=Layer.compute): return f(x)",
        "def load_weights(x): obj = lib.Layer(); return obj.compute(x)",
        "def load_weights(x): return getattr(lib.Layer, name)(x)",
        "class Sub(Layer):\n    def load_weights(self, x): return self.compute(x)",
    ],
)
def test_weight_inputs_follow_defaults_modules_and_inheritance(tmp_path, consumer):
    src = "class Layer:\n    @staticmethod\n    def compute(x): return x + 1\n"
    head = "import sglang.srt.layers.example as lib\nfrom sglang.srt.layers.example import Layer\n"
    tree = SourceTree(str(tmp_path))
    tree.write({LAYER: src, MODEL: head + consumer})
    rec = rank(LAYER + "::Layer.compute", (Stage.FWD,))
    assert plan([edit(LAYER, src)], [rec], tree, **FLAGS).reload_weights
    tree.write({MODEL: head + "def load_weights(x, f=Layer.compute): return x\n"})
    assert plan([edit(LAYER, src)], [rec], tree, **FLAGS).live_eligible


@pytest.mark.parametrize("stage", [Stage.POOLS, Stage.CONSTRUCT, Stage.POST_CAPTURE])
def test_cross_module_consumer_keeps_its_observed_stage(tmp_path, stage):
    tree = SourceTree(str(tmp_path))
    src = "def size(x): return x + 1\n"
    user = (
        "from sglang.srt.layers.example import size\ndef configure(x): return size(x)\n"
    )
    tree.write({LAYER: src, MODEL: user})
    rec = rank(LAYER + "::size", (Stage.FWD,))
    rec.functions[MODEL + "::configure"] = {stage: ()}
    assert plan([edit(LAYER, src)], [rec], tree, **FLAGS).level == Level.WARM_RESTART


def test_memoized_consumer_not_refreshed_by_code_swap(tmp_path):
    tree = SourceTree(str(tmp_path))
    src = "def size(x): return x + 1\n"
    user = "from sglang.srt.layers.example import size\n@functools.lru_cache()\ndef configure(x): return size(x)\n"
    tree.write({LAYER: src, MODEL: user})
    assert not plan(
        [edit(LAYER, src)], [rank(LAYER + "::size", (Stage.FWD,))], tree, **FLAGS
    ).live_eligible


def test_dynamic_module_forwarding_respects_literal_guard_only(tmp_path):
    src = "def size(x): return x + 1\n"
    user = """NAMES = frozenset({'other'})
def __getattr__(name):
    if name in NAMES:
        from sglang.srt.layers import example
        return getattr(example, name)
    raise AttributeError(name)
"""
    tree = SourceTree(str(tmp_path))
    path = "srt/managers/tokenizer_manager.py"
    rr = [rank(LAYER + "::size", (Stage.FWD,)), parent(path)]
    tree.write({LAYER: src, path: user})
    assert plan([edit(LAYER, src)], rr, tree, **FLAGS).live_eligible
    for changed in (
        user.replace("other", "size"),
        user.replace("frozenset({'other'})", "names()"),
        user + "NAMES = names()\n",
    ):
        tree.write({path: changed})
        assert plan([edit(LAYER, src)], rr, tree, **FLAGS).full_restart


def test_real_sampler_new_scores_and_write_through_alias():
    src = (PKG / SAMPLER).read_text()
    anchor = "        logits = logits_output.next_token_logits\n"
    assert src.count(anchor) == 1
    for expr, expected in [
        ("torch.zeros_like(logits)", True),
        ("torch.as_tensor(logits).clone()", True),
        ("torch.as_tensor(logits)", False),
    ]:
        patch = anchor + f"        logits = {expr}\n        logits[:, 12] = 10000.0\n"
        result = plan(
            [edit(SAMPLER, src, src.replace(anchor, patch))], [rank()], **FLAGS
        )
        assert result.live_eligible == expected
        if expected:
            assert result.level == Level.RUNTIME


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))


def test_repeated_qualname_does_not_become_unique_again():
    old = "def f(): return 1\ndef f(): return 2\ndef f(): return 3\n"
    change = diff_source(old, old.replace("return 3", "return 4"))
    assert change.structural and change.refused
    assert not change.changed


@pytest.mark.parametrize("decorator", ["cache_once", "jit.cache_once", "memo"])
def test_unmanaged_cache_once_blocks_python_helper_edit(tmp_path, decorator):
    tree = SourceTree(str(tmp_path))
    src = "def size(x): return x + 1\n"
    user = (
        "from sglang.kernels.jit.utils import cache_once as memo\n"
        "from sglang.srt.layers.example import size\n"
        f"@{decorator}\ndef configure(x): return size(x)\n"
    )
    tree.write({LAYER: src, MODEL: user})
    p = plan([edit(LAYER, src)], [rank(LAYER + "::size", (Stage.FWD,))], tree, **FLAGS)
    assert not p.live_eligible and any(
        d.code == "LU_DERIVED_STATE" for d in p.diagnostics
    )
