"""Keep developer rewrites cheap and route stale objects to their real owner."""

import asyncio
import inspect
import types

import pytest
from sglang_live_update import recorder, stages, swap
from sglang_live_update.capabilities import capabilities
from sglang_live_update.plan import FileChange, Level, plan, undo_covered
from sglang_live_update.recorder import ProcessRole as Role
from sglang_live_update.recorder import Stage, StageRecord

PATH = "srt/layers/shared.py"
RANK = StageRecord(
    role=Role.RANK, pid=333, coverage_complete=True, loaded_files=(PATH,)
)


def edit(old, new, path=PATH):
    return FileChange(path=path, old=old, new=new)


def check(change, *extra, records=(RANK,)):
    return plan(
        [change, *extra], records, backend_certified=True, allow_live_runtime=True
    )


def state(tmp_path, monkeypatch, role=Role.HTTP):
    (tmp_path / PATH).parent.mkdir(parents=True, exist_ok=True)
    st = recorder._RecorderState("", tmp_path)
    st.role = role
    st.serving = st.sealed = True
    monkeypatch.setattr(recorder, "_STATE", st)
    return st


def test_active_coroutine_and_its_callee(tmp_path, monkeypatch):
    st = state(tmp_path, monkeypatch)
    old = (
        "async def listen(queue):\n    while True:\n        handle(await queue.get())\n"
        "def handle(x):\n    return x + 1\n"
    )
    env = {}
    exec(compile(old, str(tmp_path / PATH), "exec"), env)
    st.functions = {PATH + "::" + k: {Stage.SERVE: ()} for k in ("listen", "handle")}

    async def loop():
        async def wrapper():
            await env["listen"](asyncio.Queue())

        task = asyncio.create_task(wrapper())
        await asyncio.sleep(0)
        try:
            return recorder.serving_snapshot()
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    busy = asyncio.run(loop())
    change = edit(old, old.replace("handle(await", "print(await"))
    assert check(change, records=(RANK, busy)).full_restart
    assert check(
        edit(old, old.replace("+ 1", "+ 2")), records=(RANK, busy)
    ).live_eligible
    free = recorder.serving_snapshot()
    p = check(change, records=(RANK, free))
    assert p.live_eligible
    assert not undo_covered(p, {PATH: old}, [RANK, busy], ())
    caps = capabilities([RANK, busy], allow_live_runtime=True)
    assert PATH + "::listen" not in caps.live_entries
    assert PATH + "::handle" in caps.live_entries


def test_reflection_does_not_pin_callables(tmp_path, monkeypatch):
    st = state(tmp_path, monkeypatch)
    text = "def x(): return 1\ndef y(): return 2\ndef z(): return 3\n"
    f = tmp_path / PATH
    f.write_text(text)
    env = {}
    exec(compile(text, str(f), "exec"), env)
    st.monitor(True)
    try:
        inspect.signature(env["x"])
        assert inspect.getfile(env["y"]) == str(f)
        assert inspect.unwrap(env["z"]) is env["z"]
    finally:
        st.monitor(False)
    assert not st.snapshot().pinned


@pytest.mark.parametrize("body", ["self.cache = v", "global value\n    value = v"])
def test_function_body_effects_belong_to_caller(body):
    old = "def f(self,v):\n    " + body + "\n    return v\n"
    p = check(edit(old, old.replace("= v", "= v + 1")))
    assert p.live_eligible and not p.rewrite_limit
    assert check(edit(old, old.replace("return v", "return v + 1"))).live_eligible


def test_request_local_result_and_bounded_rewrite():
    old = "def f(result, x):\n    result.value = x\n"
    assert check(edit(old, old.replace("= x", "= x + 1"))).live_eligible
    arg = edit(old, old.replace("x):", "x, y):"))
    assert check(arg).rewrite_limit == 2
    assert (
        check(
            arg, edit("def g(): pass", "def g(): return 1", "srt/server_args.py")
        ).rewrite_limit
        == 0
    )


def test_same_local_import_in_two_functions(tmp_path, monkeypatch):
    import math

    from sglang_live_update.contracts import STAGE_DEFAULTS

    monkeypatch.setitem(STAGE_DEFAULTS, PATH, Stage.SERVE)
    old = "def f(x): return x\ndef g(x): return x\n"
    new = old.replace(
        " return x", "\n    from math import sqrt as root\n    return root(x)"
    )
    module = types.ModuleType("shared")
    module.__file__ = str(tmp_path / PATH)
    exec(compile(old, module.__file__, "exec", dont_inherit=True), vars(module))
    f, g = module.f, module.g
    bad = new.replace("sqrt", "missing", 1)
    assert not check(edit(old, bad)).live_eligible
    with pytest.raises(swap.Refused, match="Missing math.missing"):
        swap.apply(module, old, bad)
    assert f(9) == g(9) == 9
    assert check(edit(old, new)).level == Level.RUNTIME
    report = swap.apply(module, old, new)
    assert f(9) == g(9) == math.sqrt(9)
    assert "root" not in vars(module)
    swap.rollback(report)
    assert f(9) == g(9) == 9 and "root" not in vars(module)


def test_local_import_can_move_but_cannot_escape_scope():
    old = "def f(): return 0\ndef g(): return 0\n"
    first = old.replace("return 0", "import math; return math.pi", 1)
    last = old.replace("g(): return 0", "g(): import math; return math.pi")
    assert check(edit(first, last)).live_eligible
    assert not check(
        edit(old, first.replace("import", "global math; import"))
    ).live_eligible


def test_new_helper_is_installed_before_caller_and_removed_by_undo(
    tmp_path, monkeypatch
):
    import sys

    from sglang_live_update.contracts import STAGE_DEFAULTS

    import sglang.srt

    monkeypatch.setitem(STAGE_DEFAULTS, PATH, Stage.SERVE)
    helper = "srt/_trial_norm.py"
    monkeypatch.setitem(STAGE_DEFAULTS, helper, Stage.SERVE)
    old = "def f(x): return x + 1"
    new = "from sglang.srt._trial_norm import norm\ndef f(x): return norm(x)"
    module = types.ModuleType("caller")
    module.__file__ = str(tmp_path / PATH)
    exec(compile(old, module.__file__, "exec"), vars(module))
    bound = module.f
    for bias in (20, 30):
        src = f"def norm(x): return x + {bias}"
        update = check(edit(old, new), edit(None, src, helper))
        assert update.level == Level.RUNTIME and update.live_eligible
        batch = swap.apply_files(
            update.role_files[Role.RANK],
            {PATH: old, helper: None},
            {PATH: new, helper: src},
            {PATH: module}.get,
        )
        try:
            assert bound(6) == 6 + bias
        finally:
            swap.revert(batch)
        assert bound(6) == 7
        assert "sglang.srt._trial_norm" not in sys.modules
        assert "_trial_norm" not in vars(sglang.srt)


def test_unmapped_server_local_import_requires_real_new_file_and_restart(tmp_path):
    old = "def f():\n    return 1\n"
    new = "def f():\n    from sglang.srt._fresh import foo\n    return foo()\n"
    module = types.ModuleType("shared")
    module.__file__ = str(tmp_path / PATH)
    exec(compile(old, module.__file__, "exec", dont_inherit=True), vars(module))
    records = (
        RANK,
        StageRecord(
            role=Role.HTTP, pid=4, coverage_complete=True, loaded_files=(PATH,)
        ),
    )
    change = edit(old, new)
    assert check(change, records=records).full_restart
    helper = edit(None, "def foo(): return 1\n", "srt/_fresh.py")
    p = check(change, helper, records=records)
    assert p.level == Level.WARM_RESTART and not p.live_eligible
    report = swap.apply(module, old, new)
    swap.rollback(report)
    assert module.f() == 1
    assert check(
        change, edit(None, "def broken(:", "srt/_fresh.py"), records=records
    ).diagnostics
    assert check(
        change, edit(None, "def bar(): pass", "srt/_fresh.py"), records=records
    ).full_restart


def test_producer_execution_does_not_become_rank_startup_evidence():
    name = PATH + "::partition"
    owner = StageRecord(
        role=Role.WEIGHT_DAEMON,
        pid=111,
        coverage_complete=True,
        loaded_files=(PATH,),
        functions={name: {Stage.WEIGHTS: ()}},
        pinned=(name,),
    )
    worker = StageRecord(
        role=Role.RANK,
        pid=222,
        coverage_complete=True,
        loaded_files=(PATH,),
        functions={name: {Stage.GRAPHS: ()}},
    )
    records = [owner, worker]
    change = edit("def partition(w): return w[0]", "def partition(w): return w[1]")
    p = check(change, records=records)
    assert p.level == Level.MODEL_FORWARD and not p.reload_weights
    assert p.target_roles == (Role.RANK,)
    assert capabilities(records).live_entries[name] == [Role.RANK.value]


@pytest.mark.parametrize("strict", [False, True])
def test_byte_check_is_explicit(monkeypatch, strict):
    from sglang.srt.environ import envs

    monkeypatch.setattr(
        envs.SGLANG_LIVE_UPDATE_VERIFY_WEIGHT_BYTES, "get", lambda: strict
    )
    import torch

    model = torch.nn.Linear(4, 2)
    before = stages.capture_module_tree_signature(model)
    model.weight.data[0, 0] += 1
    if strict:
        with pytest.raises(stages.WeightCorruptedError):
            stages.verify_module_tree_signature(model, before)
    else:
        stages.verify_module_tree_signature(model, before)
    model.weight.data = model.weight.data.clone()
    with pytest.raises(stages.WeightCorruptedError):
        stages.verify_module_tree_signature(model, before)


def test_recomputed_field_keeps_forward_path():
    text = "def batch(self, dev):\n    self.use_pin = True\n    return copy(pin=self.use_pin)\n"
    rewritten = text.replace("= True", "= supported(dev)")
    assert check(edit(text, rewritten)).live_eligible
    conditional = text.replace("self.use_pin = True", "if dev: self.use_pin = True")
    assert check(edit(text, conditional)).live_eligible


def test_opt_in_byte_signature_edge_cases(monkeypatch):
    monkeypatch.setattr(stages, "_verify_weight_bytes_enabled", lambda: True)
    import torch

    model = torch.nn.Sequential(
        torch.nn.Linear(4, 2, dtype=torch.bfloat16),
    )
    # Empty strided, singleton strided, and non-contiguous transposed tensors.
    model.register_buffer("empty_strided", torch.empty(4, dtype=torch.bfloat16)[:0:2])
    model.register_buffer("single_strided", torch.arange(4, dtype=torch.bfloat16)[:1:2])
    base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    model.register_buffer("transposed", base.t())

    sig = stages.capture_module_tree_signature(model)
    stages.verify_module_tree_signature(model, sig)
    model[0].weight.data[0, 0] += 1
    with pytest.raises(stages.WeightCorruptedError):
        stages.verify_module_tree_signature(model, sig)


def test_local_state_is_caller_owned_but_constructor_changes_still_restart():
    old = "class Foo:\n    def f(self, a, b):\n        self.x, self.y = a, b\n        return a\n"
    assert check(edit(old, old.replace("= a, b", "= b, a"))).live_eligible
    ctor_old = "class Foo:\n    def __init__(self, x):\n        self.x = x\n"
    ctor_new = ctor_old.replace("= x", "= x + 1")
    ctor_plan = check(edit(ctor_old, ctor_new))
    assert not ctor_plan.live_eligible
    assert {d.code for d in ctor_plan.diagnostics} == {"LU_STARTUP_ONLY"}


def test_inspecting_a_cached_callable_has_no_runtime_hook(tmp_path, monkeypatch):
    import functools

    st = state(tmp_path, monkeypatch)
    text = (
        "import functools\n"
        "@functools.lru_cache(maxsize=4)\n"
        "def cached_fn(x):\n    return x + 1\n"
    )
    f = tmp_path / PATH
    f.write_text(text)
    env = {"functools": functools}
    exec(compile(text, str(f), "exec"), env)
    st.monitor(True)
    try:
        assert tuple(inspect.signature(env["cached_fn"]).parameters) == ("x",)
    finally:
        st.monitor(False)
    assert not st.snapshot().pinned


def test_asymmetric_failure_marker_fails_closed_for_writable_weights(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    import msgspec
    from sglang_live_update.host import HttpWorkerSupervisor

    monkeypatch.setattr(recorder, "get_out_dir", lambda: str(tmp_path))
    alive = SimpleNamespace(is_alive=lambda: True, pid=100)
    alive1 = SimpleNamespace(is_alive=lambda: True, pid=101)
    handles = SimpleNamespace(
        generation=0,
        scheduler_result=SimpleNamespace(
            scheduler_procs=[alive, alive1], detokenizer_procs=[]
        ),
    )
    # Only rank 0 writes a corrupt=False marker; rank 1 never reported.
    marker = tmp_path / "fail-tx1-rank0.json"
    marker.write_bytes(
        msgspec.json.encode(
            {"tx_id": "tx1", "rank": 0, "error": "OOM", "corrupt": False}
        )
    )
    writable_host = HttpWorkerSupervisor(None, handles, [], weights_read_only=False)
    with pytest.raises(RuntimeError, match="OOM") as exc_w:
        writable_host._check_rank_failure_markers("tx1")
    assert exc_w.value.corrupt is True

    # With hardware read-only VMM weights, single-rank OOM stays non-corrupt.
    marker.write_bytes(
        msgspec.json.encode(
            {"tx_id": "tx1", "rank": 0, "error": "OOM", "corrupt": False}
        )
    )
    ro_host = HttpWorkerSupervisor(None, handles, [], weights_read_only=True)
    with pytest.raises(RuntimeError, match="OOM") as exc_ro:
        ro_host._check_rank_failure_markers("tx1")
    assert exc_ro.value.corrupt is False


def test_failed_warm_restart_marks_writable_shared_weights_corrupt():
    from types import SimpleNamespace

    from sglang_live_update.warm_restart import (
        WarmRestartCoordinator,
        WarmRestartHandles,
    )

    group = SimpleNamespace(
        scheduler_procs=[],
        detokenizer_procs=[],
        all_child_pids=[],
        wait_for_ready=lambda **kw: None,
    )
    handles = WarmRestartHandles(
        server_args=SimpleNamespace(),
        init_tokenizer_manager_fn=lambda *a: (None, None),
        run_scheduler_process_fn=None,
        run_detokenizer_process_fn=None,
        scheduler_result=group,
        watchdog=None,
        weight_cache_enabled=True,
    )
    coord = WarmRestartCoordinator(
        handles,
        port_args_factory=lambda _: None,
        launch_schedulers_fn=lambda *a, **kw: (_ for _ in ()).throw(
            TimeoutError("stuck")
        ),
        launch_detokenizers_fn=lambda **kw: [],
        watchdog_factory=lambda *a: None,
        set_global_state_fn=lambda *a: None,
        server_up_status=None,
        refresh_weight_daemon_fn=lambda: None,
        read_only_weights=False,
    )
    with pytest.raises(TimeoutError) as exc_info:
        coord.warm_restart(
            tree_digest="t1",
            forward_digest="f0",
            reload_weights=False,
            invalidate_graph_archive=True,
        )
    assert getattr(exc_info.value, "corrupt", False) is True
    assert not handles.weight_cache_available


def test_daemon_peer_mismatch_still_blocks_updates():
    import msgspec

    worker = msgspec.structs.replace(RANK, weight_manifest_version="daemon:0:111")
    owner = StageRecord(
        role=Role.WEIGHT_DAEMON,
        pid=111,
        coverage_complete=True,
        functions={PATH + "::load": {Stage.WEIGHTS: ()}},
        weight_manifest_version="daemon:0:111",
    )
    expected = [(r.role, r.rank, r.pid, r.generation) for r in (worker, owner)]
    assert capabilities([worker, owner], expected_processes=expected).ready
    wrong = msgspec.structs.replace(worker, weight_manifest_version="daemon:0:222")
    assert not capabilities([wrong, owner], expected_processes=expected).ready


def test_frontend_failure_after_rank_verify_preserves_clean_weights(tmp_path):
    from sglang_live_update.manager import (
        LiveUpdateManager,
        PreparedUpdate,
        _Change,
        _Failure,
    )
    from sglang_live_update.plan import Plan
    from sglang_live_update.source_tree import SourceTree

    tree = SourceTree(str(tmp_path))
    tree.write({PATH: "def f(): return 1\n"})
    d0 = tree.digest()
    restarts = []

    class Host:
        def warm_restart(self, **kw):
            restarts.append(kw)

        def run_rank_step(self, **kw):
            return ()

        def expected_processes(self):
            return ()

    mgr = LiveUpdateManager(
        tree, Host(), backend_certified=True, allow_live_runtime=True
    )
    mgr.seconds = {}
    p = Plan(
        level=Level.MODEL_FORWARD,
        target_roles=(Role.RANK, Role.HTTP),
        role_files={Role.RANK: (PATH,), Role.HTTP: (PATH,)},
        live_eligible=True,
    )
    prep = PreparedUpdate(
        tx_id="tx-fe",
        base_digest=d0,
        candidate_digest=d0,
        forward_digest=mgr.forward,
        plan=p,
    )
    chg = _Change(
        prep,
        {PATH: "def f(): return 1\n"},
        {PATH: "def f(): return 2\n"},
        (),
        [],
        ranks_verified=True,
    )
    with pytest.raises(_Failure) as ei:
        mgr._recover(chg, swap.Refused("http binding mismatch"))
    assert ei.value.code == "recovered_via_warm_restart"
    assert restarts[-1]["reload_weights"] is False


def test_stale_rebuild_marker_drained_before_fast_undo(tmp_path):
    from sglang_live_update.manager import (
        LiveUpdateManager,
        PreparedUpdate,
        RankStep,
        RankStepReply,
        _Change,
        _Failure,
    )
    from sglang_live_update.plan import Plan
    from sglang_live_update.source_tree import SourceTree

    tree = SourceTree(str(tmp_path))
    tree.write({PATH: "def f(): return 1\n"})
    d0 = tree.digest()
    drained = []

    class Host:
        def expected_processes(self):
            return [(Role.RANK, 0, 10, 0)]

        def run_rank_step(self, tx_id, step, **kw):
            return [
                RankStepReply(
                    rank=0,
                    pid=10,
                    generation=0,
                    tx_id=tx_id,
                    step=step,
                    ok=False,
                    error="rebuild rejected",
                    weights_corrupted=False,
                )
            ]

        def drain_failure_corruption(self, tx_id):
            drained.append(tx_id)
            return False

    mgr = LiveUpdateManager(
        tree, Host(), backend_certified=True, allow_live_runtime=True
    )
    mgr.seconds = {}
    p = Plan(
        level=Level.MODEL_FORWARD,
        target_roles=(Role.RANK,),
        role_files={Role.RANK: (PATH,)},
    )
    prep = PreparedUpdate(
        tx_id="tx-drain",
        base_digest=d0,
        candidate_digest=d0,
        forward_digest=mgr.forward,
        plan=p,
    )
    chg = _Change(prep, {}, {}, ((Role.RANK, 0, 10, 0),), [])
    with pytest.raises(_Failure) as ei:
        mgr._step(chg, RankStep.REBUILD_AND_VERIFY, 1e18)
    assert ei.value.code == "swap_failed" and not ei.value.corrupt
    assert drained == ["tx-drain"]


def test_warm_restart_rollback_rejects_freshly_pinned_http_coroutine(tmp_path):
    from sglang_live_update.manager import (
        LiveUpdateManager,
        PreparedUpdate,
        RankStep,
        RankStepReply,
        _Change,
        _Failure,
    )
    from sglang_live_update.plan import Plan
    from sglang_live_update.source_tree import SourceTree

    tree = SourceTree(str(tmp_path))
    old_src = "async def serve():\n    return 1\n"
    new_src = "def _helper():\n    return 2\nasync def serve():\n    return _helper()\n"
    tree.write({PATH: new_src})
    d1 = tree.digest()
    http_pinned = StageRecord(
        role=Role.HTTP,
        pid=1,
        coverage_complete=True,
        loaded_files=(PATH,),
        pinned=(PATH + "::serve",),
    )
    rank_rec = StageRecord(
        role=Role.RANK, pid=2, rank=0, coverage_complete=True, loaded_files=(PATH,)
    )
    roster = ((Role.HTTP, 0, 1, 0), (Role.RANK, 0, 2, 0))

    class Host:
        def expected_processes(self):
            return list(roster)

    mgr = LiveUpdateManager(
        tree, Host(), backend_certified=True, allow_live_runtime=True
    )
    p = Plan(
        level=Level.WARM_RESTART,
        target_roles=(Role.HTTP, Role.RANK),
        role_files={Role.HTTP: (PATH,), Role.RANK: (PATH,)},
        semantic_files=(PATH,),
    )
    prep = PreparedUpdate(
        tx_id="tx-rb",
        base_digest=d1,
        candidate_digest=d1,
        forward_digest=mgr.forward,
        plan=p,
    )
    report = swap.SwapReport(functions=("serve",))
    chg = _Change(
        prep,
        {PATH: new_src},
        {PATH: old_src},
        roster,
        [http_pinned, rank_rec],
        restart=True,
        undo_id="prev-tx",
        http_swaps=[(PATH, report)],
        baseline_loaded={PATH: frozenset({Role.HTTP, Role.RANK})},
    )
    vote = RankStepReply(
        rank=0,
        pid=2,
        generation=0,
        tx_id="tx-rb",
        step=RankStep.QUIESCE,
        ok=True,
        record=rank_rec,
    )
    with pytest.raises(_Failure) as ei:
        mgr._recheck(chg, [vote], 1e18)
    assert ei.value.code == "stale_history"


def test_pre_restart_http_drift_and_vmm_timeout_do_not_force_reload(tmp_path):
    from sglang_live_update.manager import (
        LiveUpdateManager,
        PreparedUpdate,
        _Change,
        _Failure,
    )
    from sglang_live_update.plan import Plan
    from sglang_live_update.source_tree import SourceTree

    tree = SourceTree(str(tmp_path))
    tree.write({PATH: "def f(): return 1\n"})
    d0 = tree.digest()
    restarts = []

    class Host:
        weights_read_only = True

        def warm_restart(self, **kw):
            restarts.append(kw)

        def run_rank_step(self, **kw):
            return ()

        def expected_processes(self):
            return ()

    mgr = LiveUpdateManager(
        tree, Host(), backend_certified=True, allow_live_runtime=True
    )
    mgr.seconds = {}
    p = Plan(
        level=Level.WARM_RESTART,
        target_roles=(Role.HTTP, Role.RANK),
        role_files={Role.HTTP: (PATH,), Role.RANK: (PATH,)},
    )
    prep = PreparedUpdate(
        tx_id="tx-pre",
        base_digest=d0,
        candidate_digest=d0,
        forward_digest=mgr.forward,
        plan=p,
    )
    # Pre-restart HTTP swap failure before _restart ran -> reload_weights=False.
    chg = _Change(
        prep,
        {PATH: "def f(): return 1\n"},
        {PATH: "def f(): return 2\n"},
        (),
        [],
        restart=True,
        restart_started=False,
    )
    with pytest.raises(_Failure) as ei:
        mgr._recover(chg, swap.Refused("binding drift"))
    assert ei.value.code == "recovered_via_warm_restart"
    assert restarts[-1]["reload_weights"] is False

    # Read-only VMM timeout on live rank mutation -> reload_weights=False.
    p_live = Plan(
        level=Level.MODEL_FORWARD,
        target_roles=(Role.RANK,),
        role_files={Role.RANK: (PATH,)},
    )
    prep_live = PreparedUpdate(
        tx_id="tx-ro-to",
        base_digest=d0,
        candidate_digest=d0,
        forward_digest=mgr.forward,
        plan=p_live,
    )
    chg_live = _Change(
        prep_live, {PATH: "def f(): return 1\n"}, {PATH: "def f(): return 2\n"}, (), []
    )
    with pytest.raises(_Failure) as ei2:
        mgr._recover(chg_live, TimeoutError("rank timeout"))
    assert ei2.value.code == "recovered_via_warm_restart"
    assert restarts[-1]["reload_weights"] is False


def test_byte_check_handles_conjugated_buffers(monkeypatch):
    import torch

    monkeypatch.setattr(stages, "_verify_weight_bytes_enabled", lambda: True)
    model = torch.nn.Module()
    model.register_buffer("buf", (torch.ones(8, 8) + 1j * torch.ones(8, 8)).mH)
    before = stages.capture_module_tree_signature(model)
    model.buf[1, 2] += 1
    with pytest.raises(stages.WeightCorruptedError):
        stages.verify_module_tree_signature(model, before)


@pytest.mark.parametrize(
    "write",
    [
        "buf = self.buf; buf[0] = 1",
        "buf = self.buf; buf.fill_(1)",
    ],
)
def test_planner_does_not_infer_buffer_lifetime_from_aliases(write):
    src = "def update(self, indices): return indices"
    p = check(edit(src, src.replace("return indices", write + "; return indices")))
    assert p.live_eligible and not p.rewrite_limit


@pytest.mark.parametrize(
    "write", ["self.buf[0] = 1", "self.buf.index_fill_(0, indices, 0)"]
)
def test_direct_change_of_buffer_destination_requires_restart(write):
    old = "def update(self, indices): return indices"
    p = check(edit(old, old.replace("return indices", write + "; return indices")))
    assert p.worker_restart and not p.rewrite_limit
    assert "LU_BUFFER_TARGET" in {d.code for d in p.diagnostics}


def test_same_destination_can_change_implementation():
    old = "def clear(self, indices): self.cache.temporal[:, indices] = 0"
    new = old.replace("[:, indices] = 0", ".index_fill_(1, indices, 0)")
    assert check(edit(old, new)).live_eligible
    changed = new.replace(".temporal", ".other")
    assert check(edit(old, changed)).worker_restart


def test_new_batch_output_and_private_copy_remain_eligible():
    old = "def prepare(self, batch): return batch.positions"
    for write in (
        "batch.mrope[:, :] = batch.positions",
        "tmp = self.buf.clone(); tmp.zero_()",
    ):
        new = old.replace("return batch", write + "; return batch")
        assert check(edit(old, new)).live_eligible


def test_config_boundaries_and_plan_consistency():
    import msgspec
    from sglang_live_update.plan import evaluate_apply_policy

    auth = check(edit("{}", '{"route": 1}', "srt/utils/auth_levels.json"))
    assert auth.full_restart
    quant = check(edit("{}", '{"scale": 1}', "srt/layers/quantization/scale.json"))
    assert quant.level == Level.WARM_RESTART and not quant.reload_weights
    original = "def f(): return 1"
    live = check(edit(original, original.replace("1", "2")))
    assert evaluate_apply_policy(live).action == "live"
    for field in ("reload_weights", "worker_restart", "rebuild_graphs"):
        invalid = msgspec.structs.replace(live, **{field: not getattr(live, field)})
        assert evaluate_apply_policy(invalid, allow_fallback=True).action == "reject"


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
