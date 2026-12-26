"""Native edits must reach graph verification without skipping real owners."""

from pathlib import Path
from types import SimpleNamespace

import msgspec
import pytest

from sglang.srt.live_update import cuda_jit_adapter as cuda
from sglang.srt.live_update import graph_bridge, recorder
from sglang.srt.live_update.cuda_graph import driver, registry
from sglang.srt.live_update.cuda_graph.spec import GraphAction, GraphUpdateRefused
from sglang.srt.live_update.manager import LiveUpdateManager, RankUpdater
from sglang.srt.live_update.plan import FileChange, Level, Plan, plan, undo_covered
from sglang.srt.live_update.recorder import ProcessRole, Stage, StageRecord
from sglang.srt.live_update.source_tree import SourceTree
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

ARGMAX = "kernels/jit/csrc/sampling/argmax.cuh"
ACT = "kernels/jit/csrc/elementwise/activation.cuh"
RPC = "srt/live_update/cuda_graph/rpc.py"
POLICY = "srt/live_update/graph_op_policies.py"


@pytest.fixture
def sources(tmp_path):
    pkg = Path(recorder.__file__).parents[2]
    tree = SourceTree(str(tmp_path))
    paths = (
        ARGMAX,
        ACT,
        POLICY,
        RPC,
        "srt/live_update/bootstrap.py",
        "srt/live_update/cuda_jit_adapter.py",
        "srt/live_update/graph_bridge.py",
        "srt/live_update/cuda_graph/registry.py",
        "srt/live_update/worker.py",
        "srt/live_update/cuda_graph/kernel_swap.py",
        "kernels/ops/activation/activation.py",
        "kernels/ops/sampling/argmax_jit.py",
    )
    tree.write({p: (pkg / p).read_text() for p in paths})
    return tree


def records(**extra):
    r = StageRecord(
        role=ProcessRole.RANK,
        rank=0,
        pid=10,
        coverage_complete=True,
        loaded_files=("srt/managers/scheduler.py", POLICY),
    )
    parent = StageRecord(
        role=ProcessRole.HTTP,
        pid=9,
        coverage_complete=True,
        loaded_files=("srt/entrypoints/http_server.py",),
    )
    return [parent, r, msgspec.structs.replace(r, rank=1, pid=11, **extra)]


def preview(tree, path, recs, impact=None):
    old = tree.read(path)
    edit = FileChange(path=path, old=old, new=old + "\n// edit\n")
    return plan(
        [edit],
        recs,
        tree,
        kernels=[cuda.CudaJitKernelAdapter()],
        backend_certified=True,
        allow_live_runtime=True,
        _impact=impact,
    )


@pytest.mark.parametrize("path", [ARGMAX, ACT])
def test_native_policy_is_not_an_import_time_build(sources, path):
    p = preview(sources, path, records())
    assert p.level == Level.MODEL_FORWARD and p.live_eligible
    assert p.kernel_families == ((path, "cuda_jit"),)
    assert p.rerun == (Stage.GRAPHS,) and p.reenter_event_loop
    assert p.invalidate_graph_archive and not p.reload_weights


@pytest.mark.parametrize(
    "evidence",
    [
        {"loaded_files": (RPC,)},
        {"loaded_files": ()},
        {"coverage_gap": True},
        {"registered": (RPC + "::_swap",)},
        {"code_as_data": (RPC,)},
        {"functions": {RPC + "::handle": {Stage.SERVE: ()}}},
        {"functions": {"srt/test.py::f": {Stage.SERVE: (RPC + "::_swap",)}}},
    ],
)
def test_rpc_evidence_on_one_rank_invalidates_plan_and_undo(sources, evidence):
    impact = set()
    p = preview(sources, ACT, records(), impact)
    roster = [(r.role, r.rank, r.pid, r.generation) for r in records()]
    assert undo_covered(p, {ACT: ""}, impact, records(), roster)
    observed = records(**evidence)
    assert not preview(sources, ACT, observed).live_eligible
    assert not undo_covered(p, {ACT: ""}, impact, observed, roster)


@pytest.mark.parametrize("module", ["bootstrap", "cuda_jit_adapter"])
def test_importing_a_policy_is_distinct_from_caching_its_result(sources, module):
    path = f"srt/live_update/{module}.py"
    imported = (
        sources.read(path)
        + "\nfrom sglang.srt.live_update.graph_op_policies import classify_cuda_jit_communication\n"
    )
    sources.write({path: imported})
    assert preview(sources, ACT, records()).live_eligible
    sources.write({path: imported + "cached = classify_cuda_jit_communication(None)\n"})
    assert not preview(sources, ACT, records()).live_eligible


def test_real_owners_not_hidden(sources):
    assert not preview(sources, ACT, records()[1:]).live_eligible
    assert preview(sources, RPC, records()).full_restart
    sources.write({"srt/layers/example.py": f"op = load_jit(cuda_files=['{ARGMAX}'])"})
    assert preview(sources, ARGMAX, records()).level == Level.WARM_RESTART
    sources.write({"srt/layers/quantization/example.py": f"source = '{ARGMAX}'"})
    assert preview(sources, ARGMAX, records()).level == Level.WEIGHT


@pytest.fixture
def eager(monkeypatch):
    """Use real planning, coverage and receipts with a stubbed CUDA driver."""
    graph = object()
    runner = SimpleNamespace(
        eager_runner=None,
        decode_cuda_graph_runner=SimpleNamespace(
            backend=SimpleNamespace(_graphs={1: graph})
        ),
    )
    active = SimpleNamespace(
        graph=lambda: graph,
        template=[],
        stale="",
        sites=[],
        record_errors={},
        tag="decode",
    )
    reg = SimpleNamespace(armed=True, _capture_errors=[], entries=lambda: [active])
    monkeypatch.setattr(registry, "get_registry", lambda: reg)
    monkeypatch.setattr(driver, "nodes", list)
    monkeypatch.setattr(driver, "node_kind", lambda node: "kernel")
    monkeypatch.setattr(
        driver, "kernel_node_at", lambda node: SimpleNamespace(func=node, name="op")
    )
    monkeypatch.setattr(
        driver, "kernel_nodes", lambda nodes: [driver.kernel_node_at(n) for n in nodes]
    )
    monkeypatch.setattr(driver, "func_module", lambda fn: fn // 10)
    monkeypatch.setattr("torch.cuda.synchronize", lambda: None)

    def binding(digest):
        manifest = cuda.JitManifest(
            spec_id="sid",
            spec_json="{}",
            deps=((ARGMAX, digest),),
            digest=digest,
            so_path=f"/tmp/{digest}.so",
            binary_sha256=digest,
            exports=("argmax",),
        )
        return SimpleNamespace(
            build=manifest.build(digest == "old"),
            manifest=manifest,
            module=SimpleNamespace(_lu_query_module_function=lambda: 71),
        )

    state = cuda._Bindings()
    old, new = binding("old"), binding("new")
    state.active["sid"] = old
    state.resident = {("sid", b.build.digest): b for b in (old, new)}
    monkeypatch.setattr(cuda, "_RUNTIME", state)
    sc = SimpleNamespace(
        runner=runner,
        graph_step=None,
        updater=SimpleNamespace(adapters={"cuda_jit": cuda.CudaJitKernelAdapter()}),
    )
    p = Plan(
        level=Level.MODEL_FORWARD,
        rerun=(Stage.GRAPHS,),
        kernel_paths=(ARGMAX,),
        kernel_families=((ARGMAX, "cuda_jit"),),
        rebuild_graphs=True,
    )

    def prepare():
        return graph_bridge.prepare(sc, p, {ARGMAX: "a"}, {ARGMAX: "b"}, [new.build])

    return prepare, old, active, runner


def test_prove_keep_apply_and_undo(eager):
    prepare, _, entry, runner = eager
    entry.template.append(89)  # A different CUmodule.
    edit = prepare()
    assert (
        edit.decision.action == GraphAction.KEEP
        and edit.decision.source_modules == (7,)
    )
    edit.apply(runner)
    assert edit.step.pending == 1
    edit.undo(runner)
    assert edit.step.pending == 0


def test_same_module_sibling_and_late_launch_block_keep(eager):
    prepare, _, entry, runner = eager
    edit = prepare()
    entry.template.append(79)  # Different function, same CUmodule as the anchor.
    with pytest.raises(GraphUpdateRefused):
        edit.apply(runner)
    assert edit.step.pending == 0 and prepare() is None


def test_unknown_and_incomplete_coverage_never_vote_keep(eager):
    prepare, old, entry, runner = eager
    entry.record_errors["cuda_jit/sid/argmax"] = "missed site"
    assert prepare() is None
    entry.record_errors.clear()
    entry.sites = [SimpleNamespace(op="cuda_jit/sid/argmax", nodes=())]
    assert prepare() is None
    entry.sites.clear()
    old.module._lu_query_module_function = None
    assert prepare() is None
    old.module._lu_query_module_function = lambda: 0
    assert prepare() is None
    old.module._lu_query_module_function = lambda: 71
    runner.decode_cuda_graph_runner.backend._graphs[2] = object()
    assert prepare() is None


def test_no_sites_does_not_override_a_policy_refusal(eager, monkeypatch):
    from sglang.srt.live_update import graph_op_policies

    prepare, _, _, _ = eager
    monkeypatch.setattr(
        graph_op_policies, "build_cuda_jit_graph_swaps", lambda **kw: (None, {})
    )
    assert prepare() is None


@pytest.mark.parametrize(
    "header, export",
    [
        (ACT, "run_activation"),
        ("kernels/jit/csrc/elementwise/rmsnorm.cuh", "rmsnorm"),
    ],
)
def test_recorded_jit_rechecks_candidate_before_local_probe(
    monkeypatch, header, export
):
    from sglang.srt.live_update import graph_op_policies as policies

    def binding(deps):
        manifest = SimpleNamespace(exports=(export,), deps=deps, spec_json="{}")
        return SimpleNamespace(manifest=manifest, module=object())

    old = binding(((header, "old"),))
    new = binding(
        ((header, "new"), ("kernels/jit/include/sgl_kernel/all_reduce.cuh", "v2"))
    )
    adapter = SimpleNamespace(graph_bindings=lambda build: (old, new))
    builds = [SimpleNamespace(name="cuda_jit:test")]
    site = SimpleNamespace(op=f"cuda_jit/test/{export}", nodes=(1,))
    entry = SimpleNamespace(sites=[site], record_errors={})
    monkeypatch.setattr(driver, "is_kernel_node", lambda n: True)
    monkeypatch.setattr(driver, "kernel_node_at", lambda n: SimpleNamespace(func=71))
    monkeypatch.setattr(driver, "func_module", lambda f: 7)

    def unexpected(**kwargs):
        pytest.fail("entered a local probe with an uncertified candidate")

    monkeypatch.setattr(policies, "build_cuda_jit_graph_swaps", unexpected)
    with pytest.raises(GraphUpdateRefused, match="uncertified JIT candidate"):
        graph_bridge._native(adapter, builds, [entry])


def test_unverified_specialization_blocks_keep(eager):
    prepare, _, _, _ = eager
    new = cuda._RUNTIME.resident["sid", "new"]
    new.manifest = msgspec.structs.replace(
        new.manifest, refusal="incomplete dependencies"
    )
    assert prepare() is None


@pytest.mark.parametrize(
    "peer, expected", [("keep", "keep"), ("patch", ""), ("recapture", ""), ("", "")]
)
def test_keep_requires_all_ranks(peer, expected):
    plan = Plan(level=Level.MODEL_FORWARD, kernel_paths=(ARGMAX,))
    update = SimpleNamespace(
        plan=plan, kernel_builds=[SimpleNamespace(family="cuda_jit")]
    )
    change = SimpleNamespace(prepared=update, restart=False, undo_id="", old={}, new={})

    def reply(action):
        return SimpleNamespace(graph_action=action)

    mgr = SimpleNamespace(_step=lambda *a, **kw: [reply("keep"), reply(peer)])
    assert (
        LiveUpdateManager._graph_vote(mgr, change, [reply("ready")] * 2, 1) == expected
    )


def test_keep_changes_eager_binding_and_preserves_undo(sources, eager, monkeypatch):
    _, old, _, runner = eager
    new = cuda._RUNTIME.resident["sid", "new"]
    adapter = cuda.CudaJitKernelAdapter()
    monkeypatch.setattr(adapter, "prepare", lambda *args, **kwargs: [new.build])
    monkeypatch.setattr(cuda, "_publish", cuda._RUNTIME.active.update)
    calls = []
    sc = SimpleNamespace(
        runner=runner,
        graph_step=None,
        graph_reuse_enabled=lambda: True,
        is_fully_idle=lambda: True,
        set_live_update_gate=lambda closed: None,
        matching_graph_epoch=lambda signature: "",
        capture_model_signature=lambda: b"unchanged",
        verify_model_signature=lambda signature: None,
        invalidate_cuda_graph_archive=lambda: None,
        request_event_loop_reentry=lambda: calls.append("reenter"),
        flush_cache=lambda: calls.append("flush") or True,
    )
    parent, rank = records()[:2]
    sc.updater = RankUpdater(0, sc, [adapter], pid=rank.pid, snapshot_fn=lambda: rank)
    host = SimpleNamespace(
        expected_processes=lambda: [(r.role, r.rank, r.pid, 0) for r in (parent, rank)],
        collect_records=lambda deadline_s: [parent, rank],
        collect_observers=lambda deadline_s: [parent],
        run_rank_step=lambda deadline_s, **kw: [sc.updater.handle_step(**kw)],
    )
    mgr = LiveUpdateManager(
        sources, host, [adapter], backend_certified=True, allow_live_runtime=True
    )
    initial = sources.digest()
    prep = mgr.prepare({ARGMAX: sources.read(ARGMAX) + "\n// candidate"}, initial)
    assert prep.success and cuda._RUNTIME.active["sid"] is old
    reply = mgr.commit(initial, tx_id=prep.tx_id)
    assert reply.success and reply.graph_action == "keep", reply
    assert cuda._RUNTIME.active["sid"] is new and sources.digest() != initial
    assert mgr.rollback().graph_action == "undo"
    assert cuda._RUNTIME.active["sid"] is old and sources.digest() == initial
    assert calls == ["flush", "reenter"] * 2


def test_record_only_ineligible_uses_and_recheck_new_bindings(monkeypatch):
    reg = registry.GraphRegistry()
    reg._tags.append("decode")
    monkeypatch.setattr(registry, "enabled", lambda: True)
    monkeypatch.setattr(registry, "get_registry", lambda: reg)
    monkeypatch.setattr(
        registry.torch.cuda, "is_current_stream_capturing", lambda: True
    )
    monkeypatch.setattr(
        registry.torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=1)
    )
    monkeypatch.setattr(driver, "capturing_graph", lambda stream: 42)
    snapshots = []
    monkeypatch.setattr(driver, "node_snapshot", lambda raw: snapshots.append(raw))
    monkeypatch.setattr(driver, "added_nodes", lambda *a, **kw: [9])
    monkeypatch.setattr(driver, "node_kind", lambda n: "kernel")

    def bind(file, fn):
        mf = SimpleNamespace(
            deps=((file, "hash"),), exports=("run",), spec_json="{}", refusal=""
        )
        b = SimpleNamespace(module=SimpleNamespace(run=fn), manifest=mf)
        monkeypatch.setitem(cuda._RUNTIME.active, "sid", b)

    monkeypatch.setattr(cuda._RUNTIME, "active", {})
    bind("kernels/jit/csrc/unsupported.cuh", lambda x: x + 1)
    launch = cuda._LiveJitModuleProxy("sid").run
    with graph_bridge.recapture_policy():
        assert launch(2) == 3
        assert not snapshots and "cuda_jit/sid/run" in reg._pending_errors[42]
        assert not reg.recording(42).stale
        # Preserve node ownership for nested regions.
        reg._record_depth += 1
        assert launch(5) == 6 and snapshots == [42]
        reg._record_depth -= 1
    assert launch(6) == 7 and snapshots == [42, 42]
    bind(ACT, lambda x: x - 1)
    with graph_bridge.recapture_policy():
        assert launch(7) == 6 and snapshots == [42, 42, 42]
        assert reg._pending_sites[42][-1].nodes == (9,)


def test_new_module_or_scope_exit_restores_full_recording(monkeypatch):
    monkeypatch.setattr(cuda._RUNTIME, "active", {})
    with (
        pytest.raises(ValueError, match="test failure"),
        graph_bridge.recapture_policy(),
    ):
        assert not registry._USE_ONLY.get()
        with registry.use_only(frozenset({"cuda_jit/sid/run"})):
            raise ValueError("test failure")
    assert not registry._USE_ONLY.get()


def test_rejected_outer_launch_cannot_expose_a_nested_site():
    reg = registry.GraphRegistry()

    def nested():
        reg._pending_sites[7].append(registry.OpSite("inner", (2,), (), {}))

    assert reg._standalone(7)
    reg._record_use(7, "unavailable", nested, (), {})
    assert reg.recording(7).stale
    reg.recording(8).calls.append(object())
    assert not reg._standalone(8)
    reg._unary_starts["active"] = True
    assert not reg._standalone(9)


def test_rmsnorm_checks_every_site_before_sharing_layout_samples(monkeypatch):
    import torch

    from sglang.srt.live_update import graph_op_policies as policies
    from sglang.srt.live_update.cuda_graph import op_swap
    from sglang.srt.live_update.cuda_graph.recording import OpSite, TensorMeta
    from sglang.srt.live_update.cuda_graph.spec import KernelCommunication

    def tensor(ptr):
        return TensorMeta(ptr, (2, 2), (2, 1), torch.float32, 0)

    def call(node, ptr):
        args = (tensor(ptr), tensor(ptr + 16), tensor(ptr + 32), None, None, 1e-6)
        return OpSite("cuda_jit/s/rmsnorm", (node,), args, {})

    sites = [call(1, 128), call(2, 256)]
    nodes = [SimpleNamespace(node=i) for i in (1, 2)]
    monkeypatch.setattr(policies, "_inventory", lambda *a: (nodes, sites))
    monkeypatch.setattr(policies, "_make_nonzero_scratch_leaf", lambda leaf: leaf)
    module = SimpleNamespace(rmsnorm=lambda *a: None)
    tested = []

    def verify(swap, old, new, samples, **kw):
        ((args, kwargs, output),) = samples
        assert output(args, kwargs, None) is args[2]
        tested.append(swap.op)
        return msgspec.structs.replace(swap, canary_verified=True)

    def build():
        return policies.build_rmsnorm_swaps(
            sid="s",
            old_module=module,
            new_module=module,
            old_modules={1},
            active_entries=(),
            communication=KernelCommunication.LOCAL,
        )

    monkeypatch.setattr(op_swap, "verify_op_swap", verify)
    assert build()[1] == {sites[0].op: module.rmsnorm}
    good = sites[1].args
    for args in (
        (good[0], tensor(260), *good[2:]),
        (*good[:3], tensor(320), *good[4:]),
    ):
        sites[1].args = args
        assert build() == (None, {})
    sites.pop()
    assert build() == (None, {})
    assert tested == ["cuda_jit/s/rmsnorm"]


def test_triton_helper_keeps_integer_and_failed_probes_out(monkeypatch):
    import torch

    from sglang.srt.live_update import graph_op_policies as policies
    from sglang.srt.live_update.cuda_graph import op_swap
    from sglang.srt.live_update.cuda_graph.recording import OpSite

    site = OpSite("stage", (1,), (torch.ones(1, dtype=torch.int32),), {})
    entry = SimpleNamespace(sites=[site])
    tested = []

    def verify(swap, old, new, samples):
        tested.append(swap.op)
        return msgspec.structs.replace(swap, canary_verified=True, mismatches=("bad",))

    def build():
        return policies.build_triton_stage_swap(
            op_id=site.op,
            old_fn=abs,
            new_fn=abs,
            active_entries=[entry],
            covered_kernel_paths=("test",),
        )

    monkeypatch.setattr(op_swap, "verify_stage_swap", verify)
    assert build() == (None, {})
    site.args = (0.5,)
    assert build() == (None, {})
    assert tested == ["stage"]


def test_activation_policy_keeps_its_callers_in_the_undo_check(sources):
    impact = set()
    assert preview(sources, ACT, records(), impact).live_eligible
    # A qualified name can disappear behind an instance call even if the
    # current rank vote still selects the same level.
    assert (POLICY, "build_dense_activation_swaps", False) in impact
    assert (POLICY, "_dense_swaps", False) in impact
