"""Exercise commit, inverse publication and recovery with two independent interpreters' namespaces."""

import asyncio
import hashlib
import sys
from types import ModuleType, SimpleNamespace

import msgspec
import pytest
import torch

from sglang.srt.live_update import cuda_jit_adapter as cuda
from sglang.srt.live_update import recorder, stages, swap
from sglang.srt.live_update.host import Admission, LiveUpdateMiddleware
from sglang.srt.live_update.kernels import KernelBuild, TritonKernelAdapter
from sglang.srt.live_update.manager import (
    LiveUpdateManager,
    Phase,
    RankStep,
    RankUpdater,
    decode_rank_step_replies,
    format_live_update_reply,
)
from sglang.srt.live_update.recorder import ProcessRole, Stage, StageRecord
from sglang.srt.live_update.source_tree import SourceTree
from sglang.srt.managers.io_struct import parse_live_update_http_json
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

MODEL = "srt/models/example.py"
SAMPLER = "srt/layers/sampler.py"
OLD = "class Model:\n    def forward(self, x): return x+1\n"
SAMPLE = OLD.replace("Model", "Sampler")
FLAGS = {"allow_live_runtime": True, "backend_certified": True}


def _module(name, src, file):
    mod = ModuleType(name)
    mod.__file__ = str(file)
    exec(compile(src, mod.__file__, "exec", dont_inherit=True), vars(mod))  # noqa: S102 - fixed fixture
    return mod


class Rank:
    def __init__(self, tree, rank):
        self.record = StageRecord(
            role=ProcessRole.RANK,
            rank=rank,
            pid=rank + 100,
            coverage_complete=True,
            functions={
                MODEL + "::Model.forward": {Stage.GRAPHS: ()},
                SAMPLER + "::Sampler.forward": {Stage.SERVE: ()},
            },
            loaded_files=(MODEL, SAMPLER),
        )
        self.modules = {
            path: _module(path, tree.read(path), tree.root + "/" + path)
            for path in (MODEL, SAMPLER)
        }
        self.updater = RankUpdater(
            rank,
            self,
            pid=self.record.pid,
            module_resolver=self.modules.get,
            snapshot_fn=lambda: self.record,
        )
        self.model = torch.nn.Linear(3, 4)
        self.epoch = self.stashed_graph_epoch = ""
        self.closed = self.fail = self.damage = self.busy = False
        self.captures = self.flushes = self.reentries = 0

    def is_fully_idle(self):
        return not self.busy

    def set_live_update_gate(self, closed):
        self.closed = closed

    def request_event_loop_reentry(self):
        self.reentries += 1

    def flush_cache(self):
        self.flushes += 1
        return True

    def matching_graph_epoch(self, signature):
        return (
            self.stashed_graph_epoch
            if self.stashed_graph_epoch and self.sig == signature
            else ""
        )

    def evict_stashed_cuda_graphs(self):
        self.evictions = getattr(self, "evictions", 0) + 1
        self.stashed_graph_epoch = ""

    def can_stash_cuda_graphs(self):
        return True

    def stash_cuda_graphs(self, epoch, baseline):
        self.stashed_graph_epoch = epoch
        self.sig = baseline

    def restore_stashed_cuda_graphs(self, epoch):
        assert epoch and epoch == self.stashed_graph_epoch
        self.stashed_graph_epoch = ""
        return self.sig

    def release_cuda_graphs(self, evict_stash=True):
        if evict_stash:
            self.stashed_graph_epoch = ""

    def capture_model_signature(self):
        return stages.capture_module_tree_signature(self.model)

    def verify_model_signature(self, sig):
        stages.verify_module_tree_signature(self.model, sig)

    def invalidate_cuda_graph_archive(self):
        pass

    def init_all_cuda_graphs(self):
        self.captures += 1
        if self.damage:
            self.model.weight.data[1, 2] += 1
        if self.fail:
            raise RuntimeError("capture failed")


class Group:
    def __init__(self, tree):
        self.ranks = [Rank(tree, i) for i in range(2)]
        self.steps = []
        self.restarts = []
        self.abort_error = False

    def expected_processes(self):
        return [(ProcessRole.RANK, i, 100 + i, 0) for i in range(2)]

    def collect_records(self, deadline_s):
        return [r.record for r in self.ranks]

    def run_rank_step(self, tx_id, step, deadline_s, **kw):
        self.steps.append(step)
        if self.abort_error and step == RankStep.ABORT:
            raise TimeoutError()
        replies = [r.updater.handle_step(tx_id, step, **kw) for r in self.ranks]
        wire = msgspec.json.decode(msgspec.json.encode(replies))
        return decode_rank_step_replies([SimpleNamespace(replies=wire)])

    def warm_restart(self, **payload):
        self.restarts.append(payload)


@pytest.fixture
def engine(tmp_path):
    tree = SourceTree(str(tmp_path))
    tree.write({MODEL: OLD, SAMPLER: SAMPLE})
    group = Group(tree)
    return tree, group, LiveUpdateManager(tree, group, **FLAGS)


@pytest.mark.parametrize("evict", [True, False])
def test_fast_undo_votes_before_any_rank_rebuilds(engine, evict, monkeypatch):
    tree, group, mgr = engine
    digest = tree.digest()
    bound = [r.modules[MODEL].Model().forward for r in group.ranks]
    prep = mgr.prepare({MODEL: OLD.replace("+1", "*3")}, digest)
    assert prep.success and [f(3) for f in bound] == [4, 4]
    commit = mgr.commit(digest, tx_id=prep.tx_id)
    assert commit.success and commit.graph_action == "recapture"
    assert [f(3) for f in bound] == [9, 9]
    if evict:
        group.ranks[1].stashed_graph_epoch = ""
    group.steps.clear()
    monkeypatch.setattr(
        "sglang.srt.live_update.manager.make_plan",
        lambda *a, **k: pytest.fail("replanned"),
    )
    undo = mgr.rollback()
    assert undo.success and undo.tree_digest == digest
    assert undo.graph_action == ("recapture" if evict else "restore")
    assert [f(3) for f in bound] == [4, 4]
    assert [r.captures for r in group.ranks] == [1 + evict] * 2
    assert group.steps.count(RankStep.UNDO) == 1
    assert (RankStep.REBUILD_AND_VERIFY in group.steps) == evict
    assert mgr.rollback().error_code == "no_rollback_history"


def test_noop_and_runtime_inverse_preserve_identity(engine, monkeypatch):
    tree, group, mgr = engine
    d = tree.digest()
    assert mgr.commit(d, files={MODEL: OLD + "# comment"}).success
    assert mgr.rollback().graph_action == "noop"
    monkeypatch.setattr(
        stages,
        "clear_sglang_lru_caches",
        lambda: pytest.fail("dropped graph references"),
    )
    new = "import math\ndef _twice(x): return math.floor(x)*2\n" + SAMPLE.replace(
        "x+1", "_twice(x)"
    )
    old = group.ranks[0].modules[SAMPLER].Sampler().forward
    assert mgr.commit(d, files={SAMPLER: new}).success
    assert old(3.1) == 6
    assert mgr.rollback().graph_action == "undo"
    assert old(3) == 4 and not hasattr(group.ranks[0].modules[SAMPLER], "_twice")
    assert all(
        r.flushes == 2 and r.reentries == 2 and r.captures == 0 for r in group.ranks
    )


@pytest.mark.parametrize("damage", [False, True])
def test_post_capture_failure_verifies_weights_before_reuse(engine, damage):
    tree, group, mgr = engine
    group.ranks[1].damage = damage
    group.ranks[1].fail = True
    result = mgr.commit(tree.digest(), files={MODEL: OLD.replace("1", "3")})
    assert result.error_code == "recovered_via_warm_restart"
    assert tree.read(MODEL) == OLD
    assert group.restarts[-1]["reload_weights"] is damage


def test_strict_control_plane_and_failed_abort(engine):
    tree, group, mgr = engine
    d = tree.digest()
    assert mgr.execute(Phase.CAPABILITIES).capabilities["ready"]
    helper = "def _h(x):return x*2\n" + OLD.replace("x+1", "_h(x)")
    refused = mgr.commit(d, files={MODEL: helper})
    assert not refused.success and format_live_update_reply(refused).diagnostics
    assert (
        mgr.commit(d, files={MODEL: "def broken("}, allow_fallback=True).error_code
        == "fix_source"
    )
    assert (
        mgr.restart(d, files={"srt/server_args.py": "x=3"}).error_code
        == "external_cold_start"
    )
    assert not group.steps and not group.restarts
    group.abort_error = group.ranks[0].busy = True
    assert not mgr.commit(d, files={MODEL: helper}, allow_fallback=True).success
    assert mgr.is_unhealthy and not mgr.status().ready and not group.restarts


def test_swap_checks_live_identity_and_local_and_dotted_imports():
    import xml.etree.ElementTree

    src = "def run(): return None"
    for imp, expected in (
        ("import xml.etree.ElementTree", xml),
        ("import xml.etree.ElementTree as xml", xml.etree.ElementTree),
    ):
        m = _module("m", src, "m.py")
        updated = imp + "\ndef run(): return xml"
        report = swap.apply(m, src, updated)
        assert m.run() is expected
        swap.rollback(report)
        assert m.run() is None and not hasattr(m, "xml")
    bad = "def run():\n    from math import absent_binding\n    return absent_binding"
    with pytest.raises(swap.Refused):
        swap.apply(m, src, bad)
    m.run.__code__ = compile("def run(): return 55", "m.py", "exec").co_consts[0]
    with pytest.raises(swap.Refused, match="fingerprint"):
        swap.apply(m, src, "def run(): return 2")


def test_content_and_real_graph_key_checks():
    model = torch.nn.Module()
    model.register_buffer("buf", torch.arange(20000).view(100, 200).t())
    sig = stages.capture_module_tree_signature(model)
    model.buf[91, 27] += 1
    with pytest.raises(stages.WeightCorruptedError):
        stages.verify_module_tree_signature(model, sig)
    sig = stages.capture_module_tree_signature(model)
    model.buf = model.buf.clone()
    with pytest.raises(stages.WeightCorruptedError):
        stages.verify_module_tree_signature(model, sig)
    graph = SimpleNamespace(
        capture_bs=[1, 4, 8], backend=SimpleNamespace(_graphs={1: 1, 4: 1, 8: 1})
    )
    runner = SimpleNamespace(
        decode_cuda_graph_runner=graph,
        prefill_cuda_graph_runner=None,
        req_to_token_pool=SimpleNamespace(req_to_token=torch.zeros(1)),
        token_to_kv_pool=None,
        token_to_kv_pool_allocator=object(),
    )
    sched = SimpleNamespace(tp_worker=SimpleNamespace(model_runner=runner))
    before = stages.capture_scheduler_invariants(sched)
    del graph.backend._graphs[4]
    with pytest.raises(RuntimeError, match="coverage"):
        stages.verify_scheduler_invariants(
            before, stages.capture_scheduler_invariants(sched), graph_changed=True
        )
    graph.backend._graphs[4] = 1
    runner.req_to_token_pool.req_to_token = torch.ones(1)
    with pytest.raises(RuntimeError, match="pool"):
        stages.verify_scheduler_invariants(
            before, stages.capture_scheduler_invariants(sched), graph_changed=False
        )


def test_triton_does_not_execute_module_and_activation_is_atomic(tmp_path, monkeypatch):
    class JITFunction:
        def __init__(self, fn):
            self.fn = fn
            self.cache = {}

    tree = SourceTree(str(tmp_path))
    files = {f"srt/layers/k{i}.py": "@jit\ndef op(x): return x+1\n" for i in range(2)}
    tree.write(files)
    modules = []
    for path, src in files.items():
        name = "sglang." + path[:-3].replace("/", ".")
        mod = ModuleType(name)
        mod.__file__ = str(tmp_path / path)
        mod.jit = JITFunction
        exec(compile(src, mod.__file__, "exec", dont_inherit=True), vars(mod))  # noqa: S102 - fixed fixture
        modules.append(mod)
        monkeypatch.setitem(sys.modules, name, mod)
    files = {
        k: v.replace("+1", "+9") + "raise AssertionError('do not execute')\n"
        for k, v in files.items()
    }
    tree.write(files)
    adapter = TritonKernelAdapter()
    builds = [
        KernelBuild(
            name=k,
            path=k,
            digest=hashlib.sha256(v.encode()).hexdigest(),
            family=adapter.family,
            symbols=("op",),
        )
        for k, v in files.items()
    ]
    with pytest.raises(RuntimeError):
        adapter.activate([builds[0], msgspec.structs.replace(builds[1], digest="bad")])
    assert modules[0].op.fn(2) == 3
    undo = adapter.activate(builds)
    assert modules[0].op.fn(2) == 11
    adapter.activate(undo)
    assert modules[0].op.fn(2) == 3


def test_cached_cuda_export_follows_verified_binding_and_manifest(
    tmp_path, monkeypatch
):
    runtime = cuda._Bindings()
    monkeypatch.setattr(cuda, "_RUNTIME", runtime)
    history = []
    monkeypatch.setattr(
        recorder, "replace_cuda_jit_spec", lambda sid, token: history.append(token)
    )

    def build(i):
        f = tmp_path / f"kernel{i}.so"
        f.write_bytes(bytes([i]))
        sha = hashlib.sha256(f.read_bytes()).hexdigest()
        return cuda.JitManifest(
            spec_id="k",
            spec_json="{}",
            deps=(("test.cuh", "s"),),
            digest=f"build:deps:{sha}",
            so_path=str(f),
            binary_sha256=sha,
            exports=("run",),
        )

    old, new = build(1), build(2)
    previous = cuda._write_manifest(tmp_path / "original.json", old)
    b = cuda._ActiveBinding(
        build=old.build(True),
        manifest=old,
        manifest_path=str(previous),
        module=SimpleNamespace(run=lambda: 1),
    )
    runtime.active["k"] = runtime.resident["k", old.digest] = b
    adapter = cuda.CudaJitKernelAdapter(
        module_loader=lambda _: SimpleNamespace(run=lambda: 2)
    )
    fn = cuda._LiveJitModuleProxy("k").run
    sidecar = cuda._sidecar_path(tmp_path / "kernel2.so")
    cuda._write_manifest(
        sidecar, msgspec.structs.replace(new, binary_sha256="tampered")
    )
    with pytest.raises(RuntimeError):
        adapter.activate([new.build()])
    assert fn() == 1
    cuda._write_manifest(sidecar, new)
    undo = adapter.activate([new.build()])
    assert fn() == 2
    adapter.activate(undo)
    assert fn() == 1 and history[-1] == cuda.make_manifest_token("k", previous)


def test_http_object_and_websocket_root_path():
    assert (
        parse_live_update_http_json(
            b'{"phase":"commit","allow_fallback":true}'
        ).allow_fallback
        is True
    )
    for body in (
        b"[]",
        b'{"allow_fallback":1}',
        b'{"allow_fallback":"yes"}',
        b'{"unknown":true}',
    ):
        with pytest.raises((ValueError, msgspec.DecodeError)):
            parse_live_update_http_json(body)

    async def run():
        sent = []

        async def send(msg):
            sent.append(msg)

        async def app(scope, receive, send):
            await send("passed")

        tm = SimpleNamespace(live_update_manager=SimpleNamespace(is_unhealthy=True))
        middleware = LiveUpdateMiddleware(app, Admission(tm))
        await middleware({"type": "websocket", "path": "/ws"}, None, send)
        await middleware(
            {"type": "http", "root_path": "/metrics", "path": "/metrics/live_update"},
            None,
            send,
        )
        assert sent == [{"type": "websocket.close", "code": 1013}, "passed"]

    asyncio.run(run())


def test_prepare_rechecks_the_plan_and_undo_does_not_snapshot(engine, monkeypatch):
    tree, group, mgr = engine
    base = tree.digest()
    prep = mgr.prepare({MODEL: OLD.replace("1", "2")}, base)
    assert prep.success
    group.ranks[1].record = msgspec.structs.replace(
        group.ranks[1].record,
        functions={MODEL + "::Model.forward": {Stage.WEIGHTS: ()}},
    )
    failed = mgr.commit(base, tx_id=prep.tx_id)
    assert not failed.success and tree.digest() == base
    assert all(not r.closed for r in group.ranks)
    assert mgr.commit(base, files={SAMPLER: SAMPLE.replace("+1", "+9")}).success
    monkeypatch.setattr(
        group,
        "collect_records",
        lambda **kw: pytest.fail("FAST_UNDO took a second snapshot"),
    )
    assert mgr.rollback().success


def test_explicit_weight_fallback_rechecks_identical_obligations(engine):
    tree, group, mgr = engine
    updated = OLD + "    def load_weights(self): return 1\n"
    result = mgr.commit(tree.digest(), files={MODEL: updated}, allow_fallback=True)
    assert (
        result.success
        and result.plan.reload_weights
        and group.restarts[-1]["reload_weights"]
    )
    assert group.steps == [RankStep.QUIESCE]


@pytest.mark.parametrize("root", ["/ready", "/metrics-ns", "/health"])
def test_actual_asgi_route_and_admin_enforcement(engine, monkeypatch, root):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from sglang.srt.entrypoints import http_server
    from sglang.srt.managers import tokenizer_control_mixin as mixin
    from sglang.srt.utils.auth import add_api_key_middleware

    tree, _, mgr = engine
    tm = mixin.TokenizerControlMixin()
    tm.rid_to_state = {}
    tm.auto_create_handle_loop = lambda: None
    tm.live_update_manager = mgr
    tm.live_update_admission = Admission(tm)
    monkeypatch.setattr(
        http_server, "_global_state", SimpleNamespace(tokenizer_manager=tm)
    )
    monkeypatch.setattr(
        mixin,
        "get_exec",
        lambda: SimpleNamespace(features=SimpleNamespace(enable_live_update=True)),
    )
    app = FastAPI()
    monkeypatch.setattr(
        http_server, "get_serving", lambda: SimpleNamespace(admin_api_key="secret")
    )
    app.post("/live_update")(http_server.live_update)
    app.add_middleware(LiveUpdateMiddleware, admission=tm.live_update_admission)
    add_api_key_middleware(app, get_keys=lambda: ("user", "secret"))
    with TestClient(app, root_path=root) as client:
        url = root + "/live_update"
        assert client.post(url, json={"phase": "status"}).status_code == 401
        client.headers["authorization"] = "Bearer user"
        assert client.post(url, json={"phase": "commit"}).status_code == 401
        client.headers["authorization"] = "Bearer secret"
        assert (
            client.post(
                url, json={"phase": "commit", "allow_fallback": "yes"}
            ).status_code
            == 400
        )
        info = client.post(url, json={"phase": "capabilities"}).json()
        assert "supported_kernel_families" in info["capabilities"]
        result = client.post(
            url,
            json={
                "phase": "commit",
                "base_digest": tree.digest(),
                "files": {SAMPLER: SAMPLE.replace("+1", "+4")},
            },
        ).json()
        assert result["success"] and result["level"] == "Runtime"
        assert (
            client.post(url, json={"phase": "rollback"}).json()["graph_action"]
            == "undo"
        )


def test_request_id_isolates_late_rank_replies():
    from sglang.srt.live_update.host import HttpWorkerSupervisor

    async def run():
        async def send(req):
            host.receive(SimpleNamespace(rid="stale"))
            host.receive(SimpleNamespace(rid=req.rid))

        tm = SimpleNamespace(_async_dispatch_to_scheduler=send)
        host = HttpWorkerSupervisor(tm, None, [])
        assert (await host._exchange(SimpleNamespace(rid="fresh"))).rid == "fresh"
        assert not host.waiters

    asyncio.run(run())


def test_replacement_exit_cancels_pending_warmup_and_does_not_reject_slow_worker():
    from sglang.srt.live_update.host import HttpWorkerSupervisor

    async def run():
        alive = True
        child = SimpleNamespace(pid=5, is_alive=lambda: alive)
        group = SimpleNamespace(scheduler_procs=[child], detokenizer_procs=[])
        tm = SimpleNamespace(
            event_loop=asyncio.get_running_loop(), _live_update_teardown_active=True
        )
        host = HttpWorkerSupervisor(
            tm, SimpleNamespace(scheduler_result=group, generation=2), []
        )
        started = asyncio.Event()

        async def hang():
            started.set()
            return await host._exchange(SimpleNamespace(rid="probe"))

        async def send(_):
            pass

        tm._async_dispatch_to_scheduler = send
        await asyncio.to_thread(host._on_loop, asyncio.sleep(0.15), 5)
        waiting = asyncio.create_task(asyncio.to_thread(host._on_loop, hang(), 5))
        await started.wait()
        alive = False
        with pytest.raises(RuntimeError, match="exited"):
            await asyncio.wait_for(waiting, 2)
        assert not host.waiters

    asyncio.run(run())


def test_replacement_peer_exit_during_scheduler_load():
    from sglang.srt.entrypoints.engine import _wait_for_scheduler_ready

    polls = []

    def check_alive():
        if polls:
            raise RuntimeError("detokenizer exited")

    pipe = SimpleNamespace(poll=lambda timeout: polls.append(timeout))
    with pytest.raises(RuntimeError, match="detokenizer exited"):
        _wait_for_scheduler_ready(
            [pipe], [SimpleNamespace(is_alive=lambda: True)], check_alive=check_alive
        )
    assert len(polls) == 1


def test_every_rank_must_echo_the_confirmed_version_before_publication():
    from sglang.srt.live_update.warm_restart import (
        WarmRestartCoordinator,
        WarmRestartHandles,
    )

    ranks = [SimpleNamespace(pid=1), SimpleNamespace(pid=2)]
    group = SimpleNamespace(
        scheduler_infos=[
            {"live_weight_source": ("model", "auto", version), "max_req_input_len": 9}
            for version in ("new", "old")
        ],
        all_child_pids=[],
        wait_for_ready=lambda: None,
    )
    h = WarmRestartHandles(
        None, lambda *_: (None, None), None, None, group, weight_version="new"
    )
    coordinator = WarmRestartCoordinator(
        h,
        port_args_factory=lambda _: None,
        launch_schedulers_fn=lambda *_: (group, ranks),
        launch_detokenizers_fn=lambda **_: ([], []),
        watchdog_factory=None,
        set_global_state_fn=None,
        server_up_status=None,
    )
    with pytest.raises(RuntimeError, match="weight source and version"):
        coordinator._spawn(None)


def test_acknowledged_settings_and_intake_are_rebased_on_each_generation():
    from sglang.srt.live_update.host import HttpWorkerSupervisor
    from sglang.srt.managers.load_snapshot import PushedToRanks
    from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin

    async def run():
        calls = []
        accepted = True
        state = {"max_running_requests_cap": 1}

        async def apply(req):
            calls.append(dict(req.server_args))
            return [SimpleNamespace(updated=accepted)]

        async def read():
            return [dict(state)]

        tm = SimpleNamespace(
            auto_create_handle_loop=lambda: None,
            server_args=SimpleNamespace(max_running_requests_cap=None),
            is_generation=False,
            get_internal_state=read,
            set_internal_state_communicator=apply,
        )
        tm.set_internal_state = TokenizerControlMixin.set_internal_state.__get__(tm)
        host = tm.live_update_transport = HttpWorkerSupervisor(tm, None, [])
        req = SimpleNamespace(
            server_args={"max_running_requests_cap": 1, "one_shot": 1}
        )
        assert await tm.set_internal_state(req) == [True]
        accepted = False
        req.server_args = {"max_running_requests_cap": 6}
        assert await tm.set_internal_state(req) == [False]
        assert host.scheduler_settings == state
        tm.pushed_to_ranks = tm.all_pushed_to_ranks = PushedToRanks(1)
        accepted = True
        for _ in range(2):
            old = tm.pushed_to_ranks
            await host._warm()
            assert calls[-1] == state
            assert tm.pushed_to_ranks is tm.all_pushed_to_ranks
            assert tm.pushed_to_ranks is not old and tm.pushed_to_ranks.get(0) == (0, 0)
        state["max_running_requests_cap"] = 2
        with pytest.raises(RuntimeError, match="did not restore"):
            await host._warm()
        state["max_running_requests_cap"] = None
        await tm.set_internal_state(SimpleNamespace(server_args=dict(state)))
        await host._warm()
        assert calls[-1] == state

    asyncio.run(run())


def test_cached_plans_and_geometry_reset_across_generations(monkeypatch):
    import weakref

    class Vision(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cache = {}

        def clear_geometry_cache(self):
            self.cache.clear()

    owner = Vision()
    plans, late, copies = {}, {}, {}
    comm = SimpleNamespace(_eager_plan_cache=plans)
    scheduler = SimpleNamespace(
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(model=torch.nn.ModuleList([owner]))
        ),
        tp_group=SimpleNamespace(ca_comm=comm),
    )
    resets = stages.ResetRegistry()
    stages.register_builtin_resets(resets, scheduler)
    module = SimpleNamespace(_PLANS=copies)
    monkeypatch.setitem(
        sys.modules, "sglang.kernels.ops.memory.small_field_copy", module
    )
    group = torch.nn.Module()
    group.ca_comm = SimpleNamespace(_eager_plan_cache=late)
    parallel = SimpleNamespace(_groups={"new": weakref.ref(group)})
    monkeypatch.setitem(sys.modules, "sglang.srt.distributed.parallel_state", parallel)
    for value in ("before", "candidate", "rollback"):
        for cache in (plans, late, copies, owner.cache):
            cache[1] = value
        generation = resets.run_resets(graph=True)
        resets.verify(generation)
        assert not any((plans, late, copies, owner.cache))


def test_repeated_recapture_without_spare_replaces_backend_once(monkeypatch):
    from sglang.srt.live_update import worker

    runner = SimpleNamespace(
        attn_backend=object(), eager_runner=None, decode_cuda_graph_runner=None
    )
    owners = [runner.attn_backend]

    def create():
        runner.attn_backend = object()
        owners.append(runner.attn_backend)

    def capture():
        assert runner.attn_backend is owners[-1]

    adapter = worker.SchedulerAdapter(
        SimpleNamespace(
            tp_worker=SimpleNamespace(model_runner=runner),
            init_all_attention_backends=create,
            init_all_cuda_graphs=capture,
        )
    )
    monkeypatch.setattr(worker.pool, "_teardown_borrow_pool", lambda: None)
    monkeypatch.setattr(worker, "_bind_pool", lambda _: None)
    monkeypatch.setattr(adapter, "_prewarm", lambda: None)
    for i in range(1, 5):
        adapter._detach()
        assert runner.attn_backend is None
        if i % 2 == 0:
            adapter.init_all_attention_backends()
        adapter.init_all_cuda_graphs()
        assert len(owners) == i + 1 and owners[-1] is not owners[-2]


def test_metadata_capture_receives_key_and_reset_recovers(monkeypatch):
    from sglang.srt.model_executor.runner.metadata_glue_graph import MetadataGlueGraph

    glue = MetadataGlueGraph("cpu")
    glue.disabled = True
    glue.reset()
    assert glue.disabled
    from sglang.srt.live_update.worker import _reset_glue

    _reset_glue(SimpleNamespace(_metadata_glue=glue))
    assert not glue.disabled
    keys = []
    monkeypatch.setattr(
        glue, "_capture", lambda backend, batch, state, key: keys.append(key)
    )
    backend = SimpleNamespace(
        attn_backend_list=None, requires_eager_metadata_for=lambda mode: False
    )
    glue._states["key"] = {"graph": None, "warmups": glue.NUM_WARMUP}
    glue.run(backend, SimpleNamespace(forward_mode=None), "key")
    assert keys == ["key"]


def test_peer_pointer_rows_and_managers_recycle(monkeypatch):
    from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as ar

    class Handle:
        def __init__(self, **kw):
            self.closed = False

        def close(self):
            assert not self.closed
            self.closed = True

        destroy = close

    monkeypatch.setattr(ar, "IPCManager", Handle)
    monkeypatch.setattr(ar, "VmmGraphInputManager", Handle)
    monkeypatch.setattr(ar, "_MAX_GRAPH_INPUTS", 8)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    from sglang.srt.live_update.all_reduce import LiveUpdateAllReduce

    comm = object.__new__(LiveUpdateAllReduce)
    comm.disabled = False
    comm._supports_graph_inputs = True
    comm._in_capture = False
    comm._saved_inputs = None
    comm._pending_graph_inputs = []
    comm.rank, comm.world_size, comm.group, comm.device = 0, 2, None, "cpu"
    comm._peer_ptr_table = torch.zeros((8, 2), dtype=torch.uint64)
    comm._all_graph_rows = comm._peer_ptr_table
    comm._init_graph_inputs()
    try:
        data = torch.zeros(4)
        row = comm._allocate_graph_row(data, 16)
        comm.register_peer_mapped_inputs([[11, 12]])
        baseline = comm._ipc_manager
        for i in range(5):
            comm.stash_graph_inputs()
            assert comm._peer_ptr_table.data_ptr() == comm._all_graph_rows[4].data_ptr()
            tmp = comm._allocate_graph_row(data, 16)
            assert tmp.data_ptr() != row.data_ptr()
            comm.register_peer_mapped_inputs([[33, 34]])
            candidate = comm._ipc_manager
            comm.reset_graph_inputs()
            assert candidate.closed and not baseline.closed
            comm.restore_stashed_graph_inputs()
            assert (
                comm._peer_ptr_table.data_ptr() == row.data_ptr()
                and comm._num_registered_rows == 1
            )
            assert row.tolist() == [11, 12]
        comm.stash_graph_inputs()
        comm.evict_stashed_graph_inputs()
        assert baseline.closed
    finally:
        comm.disabled = True


@pytest.mark.parametrize("slot", [None, 0])
def test_stash_round_trip_keeps_stream_pool_buffers_and_pins(monkeypatch, slot):
    from sglang.srt.live_update import worker

    events = []
    old_pool = object()
    old_stream = SimpleNamespace(device="cuda", cuda_stream=7)
    registry = SimpleNamespace(
        graph_memory_pool=old_pool,
        graph_pool_borrow=None,
        stream=old_stream,
        graph_tms_slot=slot,
    )
    graph = SimpleNamespace(
        backend=SimpleNamespace(cleanup=lambda: events.append("baseline freed"))
    )
    runner = SimpleNamespace(
        model=torch.nn.Linear(3, 2),
        decode_cuda_graph_runner=graph,
        prefill_cuda_graph_runner=None,
        eager_runner=object(),
        attn_backend=object(),
        graph_shared_output=object(),
    )
    saver = SimpleNamespace(
        pause=lambda tag: events.append(("pause", tag)),
        resume=lambda tag: events.append(("resume", tag)),
    )
    adapter = worker.SchedulerAdapter(
        SimpleNamespace(
            tp_worker=SimpleNamespace(model_runner=runner), memory_saver_adapter=saver
        )
    )
    tables = {0: torch.ones(2)}
    old_table = tables[0]
    compiled = object()
    monkeypatch.setattr(worker, "snapshot_triton_compiled_kernels", lambda: [compiled])
    monkeypatch.setattr(worker, "_drain", lambda: None)
    monkeypatch.setattr(worker, "get_resources", lambda: registry)
    monkeypatch.setattr(worker, "get_stream", lambda name: registry.stream)
    monkeypatch.setattr(
        worker, "set_stream", lambda name, v: setattr(registry, "stream", v)
    )
    monkeypatch.setattr(
        worker,
        "_bind_pool",
        lambda value, borrow=None: setattr(registry, "graph_memory_pool", value),
    )
    monkeypatch.setattr(worker.pool, "get_resources", lambda: registry)
    monkeypatch.setattr(worker.pool, "_teardown_borrow_pool", lambda: None)
    monkeypatch.setattr(worker.pool, "graph_pool_borrow_enabled", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        torch.cuda, "Stream", lambda **kw: SimpleNamespace(cuda_stream=9)
    )
    monkeypatch.setattr(stages, "named_buffers_signature", lambda: {"buf": (8, 4)})
    monkeypatch.setattr(stages, "rounding_tables", lambda: tables)
    monkeypatch.setattr(stages, "clear_sglang_lru_caches", lambda **kw: None)
    sig = adapter.capture_model_signature()
    adapter.stash_cuda_graphs("old", sig)
    assert adapter.matching_graph_epoch(sig) == "old"
    assert not adapter.matching_graph_epoch(b"changed")
    assert (
        registry.stream is not old_stream
        and not tables
        and registry.graph_memory_pool is None
    )
    assert registry.graph_tms_slot == (None if slot is None else 1)
    runner.decode_cuda_graph_runner = SimpleNamespace(
        backend=SimpleNamespace(cleanup=lambda: events.append("candidate freed"))
    )
    adapter.release_cuda_graphs(evict_stash=False)
    assert adapter.restore_stashed_cuda_graphs("old") == sig
    assert tables[0] is old_table and compiled in adapter._pins
    assert registry.stream is old_stream and registry.graph_memory_pool is old_pool
    assert runner.decode_cuda_graph_runner is graph and not adapter.stashed_graph_epoch
    assert "candidate freed" in events and "baseline freed" not in events
    if slot is not None:
        assert events == [
            ("pause", "cuda_graph_slot_0"),
            "candidate freed",
            ("resume", "cuda_graph_slot_0"),
        ]


def test_stash_vote_and_serving_headroom_include_real_reserves(monkeypatch):
    from sglang.srt.environ import envs
    from sglang.srt.live_update import worker
    from sglang.srt.mem_cache import host_memory

    mib = 1 << 20
    runner = SimpleNamespace(
        sampling_prewarm_result=SimpleNamespace(sampling_headroom_bytes=60 * mib),
        post_capture_transient_bytes=20 * mib,
        eager_runner=None,
        decode_cuda_graph_runner=object(),
    )
    scheduler = SimpleNamespace(
        tp_worker=SimpleNamespace(model_runner=runner),
        tp_group=SimpleNamespace(world_size=2),
        memory_saver_adapter=SimpleNamespace(enabled=True),
    )
    adapter = worker.SchedulerAdapter(scheduler)
    res = SimpleNamespace(
        graph_tms_slot=None,
        graph_memory_pool=object(),
        graph_memory_pool_holders=None,
    )
    monkeypatch.setattr(worker, "get_resources", lambda: res)
    monkeypatch.setattr(worker.pool, "get_resources", lambda: res)
    monkeypatch.setattr(worker.pool, "estimate_graph_pool_bytes", lambda _: 100 * mib)
    monkeypatch.setattr(worker.pool, "graph_pool_borrow_enabled", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (50 * mib, 1000 * mib))
    with (
        envs.SGLANG_LIVE_UPDATE_CAPTURE_MIB.override(80),
        envs.SGLANG_LIVE_UPDATE_MIN_FREE_MIB.override(10),
    ):
        assert not adapter.can_stash_cuda_graphs()
        with pytest.raises(RuntimeError, match="headroom"):
            stages.verify_serving_headroom(scheduler)
        with monkeypatch.context() as check:
            check.setattr(torch.cuda, "mem_get_info", lambda: (100 * mib, 1000 * mib))
            assert stages.verify_serving_headroom(scheduler)[0] == 100 * mib
            with pytest.raises(RuntimeError, match="capture headroom"):
                stages.verify_serving_headroom(scheduler, before_capture=True)
            check.setattr(torch.cuda, "mem_get_info", lambda: (140 * mib, 1000 * mib))
            assert (
                stages.verify_serving_headroom(scheduler, before_capture=True)[0]
                == 140 * mib
            )
        res.graph_tms_slot = 1
        monkeypatch.setattr(host_memory, "host_memory_headroom_bytes", lambda: 10 << 30)
        assert adapter.can_stash_cuda_graphs()
        monkeypatch.setattr(host_memory, "host_memory_headroom_bytes", lambda: 1)
        assert not adapter.can_stash_cuda_graphs()
        monkeypatch.setattr(worker.pool, "graph_pool_borrow_enabled", lambda: True)
        assert stages.serving_reserve(runner) == 20 * mib
        with envs.SGLANG_LIVE_UPDATE_MIN_FREE_MIB.override(100):
            assert stages.serving_reserve(runner) == 100 * mib


@pytest.mark.parametrize("enabled", [False, True])
def test_worker_generation_reuses_only_verified_daemon(enabled):
    from sglang.srt.environ import envs
    from sglang.srt.live_update.warm_restart import (
        WarmRestartCoordinator,
        WarmRestartHandles,
        WeightCacheGenerationTracker,
    )

    events = []
    tm = SimpleNamespace()

    def spawn(*args):
        group = SimpleNamespace(
            scheduler_procs=[],
            all_child_pids=[1, 2],
            scheduler_infos=[{"max_req_input_len": 500}],
            wait_for_ready=lambda: events.append("ready"),
        )
        return group, []

    handles = WarmRestartHandles(
        None,
        lambda *_: (tm, None),
        None,
        None,
        spawn()[0],
        weight_tracker=WeightCacheGenerationTracker("weights", enabled=enabled),
    )
    host = WarmRestartCoordinator(
        handles,
        port_args_factory=lambda _: None,
        launch_schedulers_fn=spawn,
        launch_detokenizers_fn=lambda **kw: ([], []),
        watchdog_factory=lambda *a: SimpleNamespace(
            start=lambda: None, stop=lambda: None
        ),
        set_global_state_fn=lambda *a: None,
        server_up_status="up",
        refresh_weight_daemon_fn=lambda key, gen: events.append((key, gen)),
        on_teardown_state_fn=lambda active: events.append(active),
        kill_fn=lambda pid, sig: events.append(("kill", pid)),
        reap_fn=lambda pid: events.append(("join", pid)),
    )

    def restart(weights, reload):
        return host.warm_restart(
            tree_digest="new",
            weight_digest=weights,
            forward_digest="f",
            reload_weights=reload,
            invalidate_graph_archive=True,
            ready=lambda: events.append("verified"),
        )

    with (
        envs.SGLANG_LIVE_UPDATE_GEN.override(0),
        envs.SGLANG_LIVE_UPDATE_WEIGHT_GEN.override(""),
    ):
        assert restart("weights", False)["reused_weight_cache"] is enabled
        assert events == [
            True,
            ("kill", 1),
            ("kill", 2),
            ("join", 1),
            ("join", 2),
            "ready",
            "verified",
            False,
        ]
        assert not restart("new", False)["reused_weight_cache"]
        assert not restart("new", True)["reused_weight_cache"]
        assert envs.SGLANG_LIVE_UPDATE_GEN.get() == 3
        assert envs.SGLANG_LIVE_UPDATE_WEIGHT_GEN.get() == (
            "daemon:2" if enabled else ""
        )
        assert (("new", 1) in events and ("new", 2) in events) is enabled


def test_locked_status_and_unhealthy_read_never_wait_for_writer(engine):
    _, _, manager = engine
    admission = Admission(SimpleNamespace(live_update_manager=manager))
    with manager.lock:
        assert not admission.closed
        assert manager.execute("status").status.ready
        assert manager.execute("prepare").error_code == "busy"


def test_admin_startup_exclusions_are_validated_at_launch(monkeypatch):
    from collections import defaultdict

    from sglang.srt.arg_groups import validation_hook as vh
    from sglang.srt.environ import envs
    from sglang.srt.server_args import ServerArgs

    class Config(defaultdict):
        def __getattr__(self, name):
            # Do not hide a renamed flag behind the fixture's default value.
            if name not in ServerArgs.__struct_fields__:
                raise AttributeError(name)
            return self[name]

    cfg = Config(
        lambda: None,
        enable_live_update=True,
        device="cuda",
        admin_api_key="admin",
        disaggregation_mode="null",
        nnodes=1,
        pp_size=1,
        dcp_size=1,
        dp_size=1,
        tokenizer_worker_num=1,
        detokenizer_worker_num=1,
    )
    monkeypatch.setattr(vh, "resolving_view", lambda raw: raw)
    monkeypatch.setattr(
        vh, "get_platform", lambda: SimpleNamespace(is_cuda=True, is_hip=False)
    )
    monkeypatch.setattr(vh, "attn_dp_enabled_of", lambda raw: False)
    with envs.SGLANG_RUST_SERVER.override(False):
        for mode in ("daemon", "off"):
            cfg["weight_cache_mode"] = mode
            vh.validate_live_update(cfg)
        for key, value in {
            "weight_cache_mode": "client",
            "enable_pd_role_switch": True,
            "enable_megakernel": True,
            "skip_tokenizer_init": True,
            "cuda_graph_persistence": "save",
            "cuda_graph_persistence_config": {},
        }.items():
            before = cfg[key]
            cfg[key] = value
            with pytest.raises(ValueError, match="enable-live-update"):
                vh.validate_live_update(cfg)
            cfg[key] = before
    with (
        envs.SGLANG_RUST_SERVER.override(True),
        pytest.raises(ValueError, match="RUST_SERVER"),
    ):
        vh.validate_live_update(cfg)


def test_rank_wire_rejects_missing_outcome_and_out_of_order_finalize(engine):
    from sglang.srt.live_update.manager import handle_scheduler_live_update_step
    from sglang.srt.managers.io_struct import LiveUpdateWorkerReqInput

    _, group, _ = engine
    updater = group.ranks[0].updater

    def rpc(step, tx="tx"):
        request = LiveUpdateWorkerReqInput(rid="rid", tx_id=tx, step=step.value)
        return handle_scheduler_live_update_step(updater, request)

    output = rpc(RankStep.QUIESCE)
    assert decode_rank_step_replies([output])[0].ok
    del output.replies[0]["ok"]
    with pytest.raises(RuntimeError):
        decode_rank_step_replies([output])
    assert not decode_rank_step_replies([rpc(RankStep.FINALIZE)])[0].ok
    assert not decode_rank_step_replies([rpc(RankStep.ABORT, "stale")])[0].ok
    assert group.ranks[0].closed
    assert decode_rank_step_replies([rpc(RankStep.ABORT)])[0].ok
    assert not group.ranks[0].closed


def test_late_parent_reference_rejects_stale_prepare(tmp_path):
    class Host(Group):
        late = False

        def expected_processes(self):
            return [*super().expected_processes(), (ProcessRole.HTTP, 0, 99, 0)]

        def collect_records(self, deadline_s):
            http = StageRecord(
                role=ProcessRole.HTTP,
                pid=99,
                rank=0,
                coverage_complete=True,
                registered=(SAMPLER + "::Sampler.forward",) if self.late else (),
                loaded_files=(SAMPLER,),
            )
            return [*super().collect_records(deadline_s), http]

    tree = SourceTree(str(tmp_path))
    tree.write({MODEL: OLD, SAMPLER: SAMPLE})
    host = Host(tree)
    mgr = LiveUpdateManager(tree, host, **FLAGS)
    original = tree.digest()
    files = {SAMPLER: SAMPLE.replace("+1", "+2")}
    prep = mgr.prepare(files, original)
    assert prep.success
    host.late = True
    assert mgr.check(files).plan.full_restart
    reply = mgr.commit(original, tx_id=prep.tx_id)
    assert not reply.success and reply.error_code == "stale_prepare"
    assert tree.digest() == original
    assert all(r.modules[SAMPLER].Sampler().forward(1) == 2 for r in host.ranks)
    assert not any(r.closed for r in host.ranks)


@pytest.mark.parametrize("runtime", [True, False])
@pytest.mark.parametrize("missing", [True, False])
def test_superseded_graph_evicted_only_after_success(engine, runtime, missing):
    tree, group, mgr = engine
    graph = {MODEL: OLD.replace("+1", "+7")}
    assert mgr.commit(tree.digest(), files=graph).success
    d = tree.digest()
    change = (
        {SAMPLER: SAMPLE.replace("+1", "+3")}
        if runtime
        else {MODEL: graph[MODEL] + "# noop\n"}
    )
    # A failed quiesce must keep the original undo path on all the ranks.
    group.ranks[1].busy = True
    assert not mgr.commit(d, files=change).success
    assert all(r.stashed_graph_epoch and not r.closed for r in group.ranks)
    group.ranks[1].busy = False
    if missing:
        group.ranks[1].stashed_graph_epoch = ""
    assert mgr.commit(d, files=change).success
    assert all(r.evictions == 1 and not r.stashed_graph_epoch for r in group.ranks)
    assert mgr.rollback().success and tree.digest() == d
    assert mgr.status().rollback_depth == 0
    assert mgr.rollback().error_code == "no_rollback_history"
    assert all(
        r.evictions == 1 and r.captures == 1 and not r.closed for r in group.ranks
    )


def test_runtime_failure_preserves_previous_graph(engine, monkeypatch):
    tree, group, mgr = engine
    assert mgr.commit(tree.digest(), files={MODEL: OLD.replace("+1", "+2")}).success
    with monkeypatch.context() as m:
        # The original flush fails once. A successful abort must flush every
        # rank again before the previous graph can safely be restored.
        transient = iter((False, True))
        m.setattr(group.ranks[0], "flush_cache", lambda: next(transient))
        assert not mgr.commit(
            tree.digest(), files={SAMPLER: SAMPLE.replace("+1", "+2")}
        ).success
    assert all(r.stashed_graph_epoch for r in group.ranks)
    assert mgr.rollback().graph_action == "restore"


def test_prepared_commit_observer_refresh_and_rank_vote(engine, monkeypatch):
    tree, group, mgr = engine
    d = tree.digest()
    changes = {SAMPLER: SAMPLE.replace("+1", "+2")}
    prep = mgr.prepare(changes, d)
    assert prep.success
    calls = []
    monkeypatch.setattr(
        group, "collect_records", lambda **kw: pytest.fail("redundant rank snapshot")
    )
    monkeypatch.setattr(
        group, "collect_observers", lambda **kw: calls.append(1) or [], raising=False
    )
    assert mgr.commit(d, tx_id=prep.tx_id).success
    assert calls == [1]
    assert mgr.rollback().success


def test_failed_retirement_requires_group_recovery(engine, monkeypatch):
    tree, group, mgr = engine
    assert mgr.commit(tree.digest(), files={MODEL: OLD.replace("+1", "+2")}).success
    d = tree.digest()

    def fail():
        raise RuntimeError("eviction failed")

    monkeypatch.setattr(group.ranks[1], "evict_stashed_cuda_graphs", fail)
    r = mgr.commit(d, files={MODEL: tree.read(MODEL) + "# new\n"})
    assert not r.success and r.error_code == "recovered_via_warm_restart"
    assert group.restarts and tree.digest() == d


def test_preview_hash_cache_is_not_an_evidence_cache(engine, monkeypatch):
    tree, group, mgr = engine
    files = {SAMPLER: SAMPLE.replace("+1", "+9")}
    assert mgr.check(files).plan.level.value == "Runtime"
    first = mgr._preview_digests
    group.ranks[1].record = msgspec.structs.replace(
        group.ranks[1].record, coverage_gap=True
    )
    assert not mgr.check(files).success
    assert mgr._preview_digests is first
    assert not mgr.check({SAMPLER: SAMPLE.replace("+1", "+3")}).success
    assert mgr._preview_digests is not first
    tree.write({MODEL: OLD + "# changed outside transaction\n"})
    assert mgr.check(files).error_code == "stale_base_digest"


@pytest.mark.parametrize("stage", [Stage.GRAPHS, Stage.BACKENDS, Stage.WEIGHTS])
def test_undo_refuses_a_new_dependency_before_publication(engine, stage):
    tree, group, mgr = engine
    result = mgr.commit(tree.digest(), files={SAMPLER: SAMPLE.replace("+1", "+4")})
    assert result.success
    group.steps.clear()
    r = group.ranks[1]
    r.record.functions[SAMPLER + "::Sampler.forward"][stage] = ()
    assert mgr.rollback().error_code == "stale_history"
    assert tree.digest() == result.tree_digest and mgr.status().rollback_depth == 1
    assert group.steps == [RankStep.QUIESCE, RankStep.ABORT]
    assert all(
        not p.closed and p.modules[SAMPLER].Sampler().forward(1) == 5
        for p in group.ranks
    )


@pytest.mark.parametrize("mode", ["replace", "code", "mixed", "helper"])
def test_undo_cannot_claim_success_over_a_rebound_worker(engine, mode):
    tree, group, mgr = engine
    new = SAMPLE.replace("+1", "+4")
    if mode == "helper":
        new = "def _f(x): return x+4\n" + SAMPLE.replace("x+1", "_f(x)")
    result = mgr.commit(tree.digest(), files={SAMPLER: new})
    assert result.success
    group.steps.clear()
    mod = group.ranks[1].modules[SAMPLER]
    if mode == "code":
        mod.Sampler.forward.__code__ = (lambda self, x: x + 99).__code__
    elif mode == "helper":
        mod._f = lambda x: x + 99
    else:
        mod.Sampler.forward = lambda self, x: x + 99
    group.ranks[0].busy = mode == "mixed"
    assert not mgr.rollback().success
    assert mgr.is_unhealthy and not mgr.status().ready
    assert tree.digest() == result.tree_digest and group.steps == [
        RankStep.QUIESCE,
        RankStep.ABORT,
    ]


def test_undo_rechecks_observers_and_keeps_unrelated_changes_cheap(engine, monkeypatch):
    tree, group, mgr = engine
    obs = StageRecord(role=ProcessRole.HTTP, rank=0, pid=99, coverage_complete=True)
    roster = group.expected_processes() + [(ProcessRole.HTTP, 0, 99, 0)]
    monkeypatch.setattr(group, "expected_processes", lambda: roster)
    monkeypatch.setattr(
        group, "collect_records", lambda **kw: [obs, *(r.record for r in group.ranks)]
    )
    result = mgr.commit(tree.digest(), files={SAMPLER: SAMPLE.replace("+1", "+4")})
    assert result.success
    late = msgspec.structs.replace(obs, registered=(SAMPLER + "::Sampler.forward",))
    monkeypatch.setattr(group, "collect_observers", lambda **kw: [late], raising=False)
    assert mgr.rollback().error_code == "stale_history"
    assert tree.digest() == result.tree_digest
    monkeypatch.setattr(group, "collect_observers", lambda **kw: [obs], raising=False)
    group.ranks[0].record.functions[MODEL + "::Model.other"] = {Stage.POOLS: ()}
    group.steps.clear()
    assert mgr.rollback().success and RankStep.SNAPSHOT not in group.steps


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))


@pytest.mark.parametrize("graph", [False, True])
def test_derived_generation_on_commit_and_inverse(engine, graph):
    tree, group, mgr = engine
    reg = group.ranks[0].updater.resets
    checks, graph_resets = [], []
    reg.register_derived_check(
        "budget",
        lambda: reg.generation,
        lambda: checks.append(reg.generation) or reg.generation,
    )
    reg.register_reset(
        "graphs", lambda: graph_resets.append(reg.generation), graph_only=True
    )
    original = reg.derived("budget", object)
    path, text = (MODEL, OLD) if graph else (SAMPLER, SAMPLE)
    assert mgr.commit(tree.digest(), files={path: text + "# cosmetic\n"}).success
    assert reg.derived("budget", object) is original
    assert mgr.commit(tree.digest(), files={path: text.replace("+1", "*3")}).success
    second = reg.derived("budget", object)
    assert second is not original
    assert mgr.rollback().graph_action == ("restore" if graph else "undo")
    assert reg.derived("budget", object) not in (original, second)
    assert checks == [1, 2]
    assert graph_resets == ([1, 2] if graph else [])


def test_stale_ticket_and_late_registration():
    reg = stages.ResetRegistry()
    first = reg.run_resets()
    reg.verify(first)
    reg.run_resets()
    with pytest.raises(RuntimeError):
        reg.require_verified(first)
    with pytest.raises(ValueError):
        reg.register_reset("late", lambda: None)
    with pytest.raises(RuntimeError):
        reg.derived("raced", lambda: reg.run_resets())


def test_failed_resource_check_aborts_all_ranks(engine):
    tree, group, mgr = engine
    digest = tree.digest()
    bad = group.ranks[1].updater.resets
    bad.register_derived_check("stale", lambda: 0, lambda: int(bad.generation == 1))
    assert not mgr.commit(digest, files={SAMPLER: SAMPLE.replace("+1", "*3")}).success
    assert tree.digest() == digest
    for rank in group.ranks:
        assert rank.modules[SAMPLER].Sampler().forward(2) == 3
        assert rank.updater.resets.generation == 2 and not rank.closed


@pytest.mark.parametrize("owner", ["runner", "config"])
def test_post_capture_limits_are_checked_per_owner(owner):
    config = SimpleNamespace(unified_memory_pool_bytes=4096)
    runner = SimpleNamespace(
        req_to_token_pool=None,
        token_to_kv_pool=None,
        token_to_kv_pool_allocator=None,
        memory_pool_config=config,
        decode_cuda_graph_runner=None,
        prefill_cuda_graph_runner=None,
        max_total_num_tokens=100,
    )
    sched = SimpleNamespace(tp_worker=SimpleNamespace(model_runner=runner))
    sig = stages.capture_scheduler_invariants(sched)
    if owner == "runner":
        runner.max_total_num_tokens -= 1
    else:
        config.unified_memory_pool_bytes -= 64
    with pytest.raises(RuntimeError, match="capacity"):
        stages.verify_scheduler_invariants(
            sig, stages.capture_scheduler_invariants(sched), graph_changed=True
        )


# An existing getter can hide a state dependency even when an edit only
# changes an argument. Use production planning, two rank replies and undo.
_LAZY = """class Sampler:
    def __init__(self):
        self.ready = None
    def forward(self, x):
        return x * self._via(2)
    def _via(self, source):
        return self._scale(source)
    def _scale(self, source):
        if self.ready is None:
            self.ready = source
        return self.ready
"""
_SLOT = SAMPLER + "::Sampler.ready"


def _lazy_setup(tmp_path, registered):
    tree = SourceTree(str(tmp_path))
    tree.write({MODEL: OLD, SAMPLER: _LAZY})
    group = Group(tree)
    for rank in group.ranks:
        rank.owner = rank.modules[SAMPLER].Sampler()
        assert rank.owner.forward(7) == 14
        if rank.record.rank < registered:
            rank.updater.resets.register_lazy(
                _SLOT, [rank.owner], lambda owner: type(owner)().forward(1)
            )
    group.collect_records = lambda deadline_s: [
        rank.updater.handle_step("snapshot", RankStep.SNAPSHOT).record
        for rank in group.ranks
    ]
    return tree, group, LiveUpdateManager(tree, group, **FLAGS)


@pytest.mark.parametrize("registered", [0, 1])
def test_previous_cache_and_partial_rank_coverage_force_restart(tmp_path, registered):
    tree, group, mgr = _lazy_setup(tmp_path, registered)
    initial = tree.digest()
    edit = {SAMPLER: _LAZY.replace("_via(2)", "_via(3)")}
    reply = mgr.commit(initial, files=edit)
    assert not reply.success and reply.plan.worker_restart
    assert any(
        d.code == "LU_DERIVED_STATE" and d.symbol == "Sampler.ready"
        for d in reply.plan.diagnostics
    )
    assert tree.digest() == initial and not group.steps
    assert [r.owner.forward(7) for r in group.ranks] == [14, 14]


def test_declared_cache_matches_new_owner_and_undo(tmp_path):
    tree, group, mgr = _lazy_setup(tmp_path, 2)
    digest = tree.digest()
    src = _LAZY.replace("_via(2)", "_via(3)")
    fresh = _module("reference", src, "reference.py").Sampler()
    for _ in range(2):
        result = mgr.commit(digest, files={SAMPLER: src})
        assert result.success and result.plan.reset_slots == (_SLOT,)
        assert result.graph_action == "keep"
        for rank in group.ranks:
            assert rank.owner.ready is None
            for x in (1, 7, 19, 1):
                assert rank.owner.forward(x) == fresh.forward(x)
        assert mgr.rollback().graph_action == "undo"
        assert tree.digest() == digest
        for rank in group.ranks:
            assert rank.owner.ready is None and rank.owner.forward(7) == 14


def test_cache_evidence_rechecked_on_prepare_and_undo(tmp_path):
    tree, group, mgr = _lazy_setup(tmp_path, 2)
    digest = tree.digest()
    edit = {SAMPLER: _LAZY.replace("_via(2)", "_via(3)")}
    prepared = mgr.prepare(edit, digest)
    assert prepared.success
    other = group.ranks[1].owner
    other.ready = torch.ones(1)
    assert mgr.commit(digest, tx_id=prepared.tx_id).error_code == "stale_prepare"
    assert tree.digest() == digest
    other.ready = 2
    assert mgr.commit(digest, files=edit).success
    other.ready = []
    assert mgr.rollback().error_code == "stale_history"
    assert other.ready == []
    assert not any(r.closed for r in group.ranks)


def test_cache_abort_clears_candidate_values_on_all_ranks(tmp_path):
    tree, group, mgr = _lazy_setup(tmp_path, 2)
    digest = tree.digest()
    bad = group.ranks[1]

    def flush():
        if bad.updater.resets.generation == 1:
            bad.owner.ready = 42
        return True

    bad.flush_cache = flush
    result = mgr.commit(digest, files={SAMPLER: _LAZY.replace("_via(2)", "_via(3)")})
    assert not result.success and "Derived state drifted" in result.message
    assert tree.digest() == digest
    for rank in group.ranks:
        assert not rank.closed and rank.owner.ready is None
        assert rank.owner.forward(7) == 14


def test_slot_isolation_and_scalar_bounds():
    reg = stages.ResetRegistry()
    a, b = SimpleNamespace(ready=1), SimpleNamespace(ready=2)
    reg.register_lazy("a.py::A.ready", [a, b], lambda obj: 9)
    reg.run_resets()
    assert (a.ready, b.ready) == (1, 2)
    n = reg.run_resets(slots=["a.py::A.ready"])
    assert a.ready is b.ready is None
    a.ready, b.ready = 9, 8
    with pytest.raises(RuntimeError, match="drifted"):
        reg.verify(n)
    b.ready = 9
    reg.verify(n)
    b.ready = torch.ones(1)
    with pytest.raises(RuntimeError, match="Missing lazy"):
        reg.run_resets(slots=["a.py::A.ready"])
    assert a.ready == 9 and isinstance(b.ready, torch.Tensor)


@pytest.mark.parametrize("cached", [False, True])
def test_guard_out_of_order_and_unrelated_padding(cached):
    from sglang.srt.live_update.dependencies import _Facts

    if cached:
        src = _LAZY.replace(
            "if self.ready is None:\n            self.ready = source",
            "if self.ready is not None:\n            return self.ready\n        self.ready = source",
        )
    else:
        src = _LAZY.replace("if self.ready is None:", "if self.ready is not None:")
    facts = _Facts(src)
    assert ("Sampler.ready" in facts.lazy.get("Sampler.forward", ())) == cached


def test_lazy_map_write_under_membership_guard():
    from sglang.srt.live_update.dependencies import _Facts

    facts = _Facts("""class Router:
    def choice(self, key, value):
        if key not in self.table:
            self.table[key] = value
        return self.table[key]
    def forward(self):
        return self.choice('precision', 7)
""")
    assert facts.lazy["Router.forward"] == {"Router.table"}


def test_materialized_value_is_checked_before_publication(engine):
    tree, group, mgr = engine
    rank = group.ranks[0]
    calls = []
    rank.updater.resets.register_derived_check(
        "order", lambda: True, lambda: calls.append("check") or True
    )
    verify = rank.verify_model_signature

    def checked(sig):
        calls.append("signature")
        return verify(sig)

    rank.verify_model_signature = checked
    assert mgr.commit(tree.digest(), files={MODEL: OLD.replace("+1", "+2")}).success
    assert calls[-2:] == ["check", "signature"]


def test_real_deepseek_layer_recomputes_and_recovers(tmp_path, monkeypatch):
    """Real decision methods on CPU without invoking any unsupported FP8 kernel."""
    from pathlib import Path

    from sglang.srt.environ import envs
    from sglang.srt.models import deepseek_v2 as ds

    path = "srt/models/deepseek_v2.py"
    src = Path(ds.__file__).read_text()
    new = src.replace('return False, "env off"', 'return True, "test flag"')
    assert src != new
    monkeypatch.setattr(envs.SGLANG_OPT_MOE_QUANT_ONCE, "get", lambda: False)
    fn = ds.DeepseekV2MoE._compute_moe_quant_once_enabled
    monkeypatch.setattr(fn, "__code__", fn.__code__)

    def layer():
        obj = ds.DeepseekV2MoE.__new__(ds.DeepseekV2MoE)
        torch.nn.Module.__init__(obj)
        obj._moe_quant_once = None
        return obj

    tree = SourceTree(str(tmp_path))
    tree.write({MODEL: OLD, SAMPLER: SAMPLE, path: src})
    group = Group(tree)
    group.ranks = group.ranks[:1]
    rank = group.ranks[0]
    rank.record = StageRecord(
        role=ProcessRole.RANK,
        pid=100,
        coverage_complete=True,
        loaded_files=(path,),
        functions={
            path + "::DeepseekV2MoE." + name: {Stage.GRAPHS: ()}
            for name in ["_compute_moe_quant_once_enabled", "_moe_quant_once_enabled"]
        },
    )
    rank.modules[path] = ds
    group.expected_processes = lambda: [(ProcessRole.RANK, 0, 100, 0)]
    group.collect_records = lambda deadline_s: [
        rank.updater.handle_step("snapshot", RankStep.SNAPSHOT).record
    ]
    layers = torch.nn.ModuleList([layer(), layer()])
    scheduler = SimpleNamespace(
        tp_worker=SimpleNamespace(model_runner=SimpleNamespace(model=layers))
    )
    stages.register_builtin_resets(rank.updater.resets, scheduler)
    cached = lambda: [m._moe_quant_once_enabled() for m in layers]
    assert cached() == [False, False]
    rank.init_all_cuda_graphs = cached
    manager = LiveUpdateManager(tree, group, **FLAGS)
    assert manager.commit(tree.digest(), files={path: new}).graph_action == "recapture"
    assert cached() == [layer()._moe_quant_once_enabled()] * 2 == [True, True]
    assert manager.rollback().graph_action == "restore"
    assert cached() == [layer()._moe_quant_once_enabled()] * 2 == [False, False]
    rank.record = msgspec.structs.replace(rank.record, code_as_data=(path,))
    assert manager.check({path: new}).plan.reload_weights


@pytest.fixture
def graph_votes(engine, monkeypatch):
    from sglang.srt.live_update import graph_bridge

    tree, group, mgr = engine
    events = []

    class Proposal:
        def __init__(self, rank):
            self.rank = rank
            self.decision = SimpleNamespace(action=SimpleNamespace(value=rank.vote))
            self.step = SimpleNamespace(
                stage_rerun=lambda plan: (),
                retire=lambda **kw: events.append(("retire", rank.record.rank)),
            )

        def current(self, runner):
            return self.rank.valid

        def apply(self, runner):
            events.append(("apply", self.rank.record.rank))
            if self.rank.fail:
                raise RuntimeError("injected patch failure")

        def undo(self, runner):
            events.append(("undo", self.rank.record.rank))

    def prepare(rank, plan, old, files, builds):
        events.append(("plan", rank.record.rank))
        return Proposal(rank) if rank.vote else None

    monkeypatch.setattr(graph_bridge, "prepare", prepare)
    for rank in group.ranks:
        rank.runner, rank.valid, rank.vote = object(), True, "patch"
        rank.graph_reuse_enabled = lambda: True
    return tree, group, mgr, events


@pytest.mark.parametrize("second", ["patch", "reinstantiate", ""])
def test_graph_votes_precede_mutation_and_undo(graph_votes, second):
    tree, group, mgr, events = graph_votes
    initial = tree.digest()
    group.ranks[1].vote = second
    result = mgr.commit(initial, files={MODEL: OLD.replace("+1", "*3")})
    assert result.success and result.graph_action == (second or "recapture")
    assert events[:2] == [("plan", 0), ("plan", 1)]
    assert [r.modules[MODEL].Model().forward(3) for r in group.ranks] == [9, 9]
    if second:
        assert events[2:] == [("apply", 0), ("apply", 1)]
        assert "graph_apply" in result.seconds
    else:
        assert len(events) == 2
    inverse = mgr.rollback()
    assert inverse.success and inverse.tree_digest == initial
    assert inverse.graph_action == ("undo" if second else "restore")
    assert [r.modules[MODEL].Model().forward(3) for r in group.ranks] == [4, 4]
    assert all(r.flushes == 2 and r.captures == int(not second) for r in group.ranks)
    if second:
        assert events[-2:] == [("undo", 0), ("undo", 1)]


def test_stale_graph_receipt_forces_group_recapture(graph_votes):
    tree, group, mgr, events = graph_votes
    assert mgr.commit(tree.digest(), files={MODEL: OLD.replace("+1", "*3")}).success
    group.ranks[1].valid = False
    assert mgr.rollback().graph_action == "recapture"
    assert all(r.captures == 1 for r in group.ranks)
    assert not any(kind == "undo" for kind, _ in events)


def test_failing_patch_never_commits_a_mixed_group(graph_votes):
    tree, group, mgr, events = graph_votes
    initial = tree.digest()
    group.ranks[1].fail = True
    result = mgr.commit(initial, files={MODEL: OLD.replace("+1", "*3")})
    assert result.error_code == "recovered_via_warm_restart"
    assert tree.digest() == initial and len(group.restarts) == 1


def test_patch_retires_previous_stash_on_all_ranks(graph_votes):
    tree, group, mgr, events = graph_votes
    group.ranks[1].vote = ""
    first = mgr.commit(tree.digest(), files={MODEL: OLD.replace("+1", "*3")})
    assert first.graph_action == "recapture"
    group.ranks[1].vote = "patch"
    assert mgr.commit(tree.digest(), files={MODEL: OLD}).graph_action == "patch"
    assert all(not r.stashed_graph_epoch and r.evictions == 1 for r in group.ranks)
    assert mgr.commit(tree.digest(), files={MODEL: OLD.replace("+1", "*4")}).success
    assert events[-2:] == [("retire", 0), ("retire", 1)]


def test_graph_view_excludes_stashed_and_unrecognized_graphs():
    from sglang.srt.live_update.graph_bridge import serving_ids

    def wrap(graph):
        return SimpleNamespace(backend=SimpleNamespace(_graphs={0: graph}))

    a, b, c = object(), object(), object()
    runner = SimpleNamespace(
        eager_runner=None,
        decode_cuda_graph_runner=wrap(a),
        prefill_cuda_graph_runner=wrap(SimpleNamespace(_segments=[b, c])),
    )
    assert serving_ids(runner) == {id(a), id(b), id(c)}
    runner.prefill_cuda_graph_runner = object()
    assert not serving_ids(runner)


def test_only_one_live_update_control_plane(monkeypatch):
    from sglang.srt.managers import scheduler

    calls = []
    updater = SimpleNamespace(live_update_cuda_graph=calls.append)
    sc = SimpleNamespace(weight_updater=updater, live_update_adapter=object())
    req = SimpleNamespace(method="live_update_cuda_graph", parameters={"op": "status"})
    monkeypatch.setattr(
        scheduler, "control_request_all_gather_object", lambda error: [error]
    )
    dispatch = scheduler.Scheduler.handle_rpc_request
    assert not dispatch(sc, req).success and not calls
    sc.live_update_adapter = None
    assert dispatch(sc, req).success and calls == [req.parameters]


def test_native_reuse_requires_verified_sites(monkeypatch):
    from sglang.srt.live_update import graph_bridge, graph_op_policies
    from sglang.srt.live_update.cuda_graph import driver, route_warp
    from sglang.srt.live_update.cuda_graph.spec import (
        GraphUpdateRefused,
        KernelRef,
        KernelSwap,
    )

    binding = SimpleNamespace(manifest=object(), module=object())
    adapter = SimpleNamespace(graph_bindings=lambda build: (binding, binding))
    entry = SimpleNamespace(sites=[], record_errors={})
    builds = [SimpleNamespace(name="cuda_jit:test")]
    ref = KernelRef(name="activation", func=1)
    swap = KernelSwap(
        old=ref, new=KernelRef(name="activation", func=2), canary_verified=True
    )
    monkeypatch.setattr(driver, "is_kernel_node", lambda n: True)
    monkeypatch.setattr(driver, "kernel_node_at", lambda n: ref)
    monkeypatch.setattr(driver, "func_module", lambda f: 7)
    monkeypatch.setattr(route_warp, "is_local_route_warp", lambda mf: False)
    monkeypatch.setattr(
        graph_op_policies, "build_cuda_jit_graph_swaps", lambda **kw: ([swap], {})
    )
    with pytest.raises(GraphUpdateRefused):
        graph_bridge._native(adapter, builds, [entry])
    binding.manifest = SimpleNamespace(
        exports=("run_activation",),
        deps=(("kernels/jit/csrc/elementwise/activation.cuh", "old"),),
    )
    entry.sites = [SimpleNamespace(op="cuda_jit/test/run_activation", nodes=(1,))]
    swaps, _, _ = graph_bridge._native(adapter, builds, [entry])
    assert swaps[0].source_modules == (7,)
    swap = msgspec.structs.replace(swap, canary_verified=False)
    with pytest.raises(GraphUpdateRefused):
        graph_bridge._native(adapter, builds, [entry])


def test_library_retirement_requires_all_graphs_and_no_inverse(monkeypatch):
    from collections import Counter

    from sglang.kernels.jit.utils.compile import loader
    from sglang.srt.live_update.cuda_graph import driver
    from sglang.srt.live_update.cuda_graph.step import GraphStep

    runtime = cuda._Bindings()
    monkeypatch.setattr(cuda, "_RUNTIME", runtime)
    released = []
    monkeypatch.setattr(
        loader, "unload_jit", lambda module: released.append(module.index)
    )
    monkeypatch.setattr(driver, "func_module", lambda handle: handle)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    def binding(i):
        b = KernelBuild(
            name="cuda_jit:example",
            family="cuda_jit",
            path=f"/test/a2-module-{i}.so",
            digest=str(i),
            is_baseline=i == 1,
        )
        module = SimpleNamespace(index=i, _lu_query_module_function=lambda: i)
        return SimpleNamespace(module=module, build=b)

    base, old, new = map(binding, [1, 2, 3])
    runtime.active["example"] = new
    runtime.resident = {
        ("example", item.build.digest): item for item in (base, old, new)
    }
    runtime.extra_loads = 2
    active, stashed = object(), object()
    view = SimpleNamespace(
        all_live_entries=lambda: [active, stashed],
        entries=lambda: [active],
        unpatchable=lambda: (),
    )
    refs = Counter()
    step = GraphStep(SimpleNamespace(registry=view, references=lambda receipts: refs))
    cuda.retire_libraries(step, ())
    assert not released
    view.all_live_entries = view.entries
    cuda.retire_libraries(step, [(cuda.CudaJitKernelAdapter, [old.build], [new.build])])
    assert not released
    refs[2] = 1
    cuda.retire_libraries(step, ())
    assert not released
    refs.clear()
    query = new.module._lu_query_module_function
    new.module._lu_query_module_function = None
    cuda.retire_libraries(step, ())
    assert not released
    new.module._lu_query_module_function = query
    cuda.retire_libraries(step, ())
    cuda.retire_libraries(step, ())
    assert released == [2] and runtime.extra_loads == 1
    assert set(runtime.resident) == {("example", "1"), ("example", "3")}


@pytest.mark.parametrize("target", ["x.neg()", "x.tanh()"])
def test_unproven_tensor_ownership_still_restarts(tmp_path, monkeypatch, target):
    monkeypatch.setenv("SGLANG_LIVE_UPDATE_CUDA_GRAPH", "1")
    body = "class Model:\n    def forward(self, x):\n        y = x.neg()\n        return y\n"
    stmt = "y.add_(3)" if target == "x.neg()" else "y.neg_()"
    candidate = body.replace("x.neg()", target).replace(
        "return y", stmt + "\n        return y"
    )
    tree = SourceTree(str(tmp_path))
    tree.write({MODEL: body, SAMPLER: SAMPLE})
    mgr = LiveUpdateManager(tree, Group(tree), **FLAGS)
    result = mgr.prepare({MODEL: candidate}, tree.digest())
    assert any("LU_PERSISTENT_EFFECT" in r for r in result.plan.refused)
    assert not result.success and tree.read(MODEL) == body


def test_post_logits_needs_every_graph_vote_before_publication(tmp_path, monkeypatch):
    from pathlib import Path

    from sglang.srt.live_update import differ, graph_bridge
    from sglang.srt.live_update.cuda_graph import forward

    path = forward.LOGITS_PATH
    old = (Path(forward.__file__).parents[3] / path).read_text()
    producer = "                logits = self._get_logits(pruned_states, lm_head, logits_metadata)"
    assert old.count(producer) == 1
    new = old.replace(producer, producer + "\n                logits.mul_(-1.0)")
    diff = differ.diff_source(old, new)
    monkeypatch.setenv("SGLANG_LIVE_UPDATE_CUDA_GRAPH", "0")
    assert differ.graph_output_diff(path, old, new, diff) is diff
    monkeypatch.setenv("SGLANG_LIVE_UPDATE_CUDA_GRAPH", "1")
    assert differ.graph_output_diff(MODEL, old, new, diff) is diff
    assert differ.graph_output_diff(path, old, new, diff).changed == (
        "LogitsProcessor.forward",
    )
    for bad in (
        new.replace("logits.mul_(-1.0)", "self.pool.clear()"),
        new + "\nother_global = 1\n",
        new.replace("logits.mul_(-1.0)", "logits.mul_(self.scale)"),
    ):
        rejected = differ.diff_source(old, bad)
        assert differ.graph_output_diff(path, old, bad, rejected) is rejected

    tree = SourceTree(str(tmp_path))
    tree.write({MODEL: OLD, SAMPLER: SAMPLE, path: old})
    group = Group(tree)
    for rank in group.ranks:
        rank.record = msgspec.structs.replace(
            rank.record,
            loaded_files=(path,),
            functions={forward.FORWARD: {Stage.GRAPHS: ()}},
        )
        rank.graph_reuse_enabled = lambda: True
    monkeypatch.setattr(graph_bridge, "prepare", lambda *args: None)
    mgr = LiveUpdateManager(tree, group, **FLAGS)
    initial = tree.digest()
    result = mgr.commit(initial, files={path: new})
    assert result.error_code == "reject" and result.plan.requires_graph_mapping
    assert group.steps[-2:] == [RankStep.GRAPH_PLAN, RankStep.ABORT]
    assert not group.restarts and not any(rank.closed for rank in group.ranks)
    assert tree.digest() == initial and tree.read(path) == old


def _replace_workers(group, tree, monkeypatch):
    """A restarted worker has new evidence and no in-process undo journal."""

    def spawn(**payload):
        group.restarts.append(payload)
        group.ranks = [Rank(tree, i) for i in range(2)]
        for rank in group.ranks:
            rank.updater._generation = len(group.restarts)
            rank.record = msgspec.structs.replace(
                rank.record, generation=len(group.restarts)
            )

    monkeypatch.setattr(group, "warm_restart", spawn)
    monkeypatch.setattr(
        group,
        "expected_processes",
        lambda: [(ProcessRole.RANK, i, 100 + i, len(group.restarts)) for i in range(2)],
    )


@pytest.mark.parametrize("reload", [False, True])
def test_restarted_inverse_rebuilds_unmanaged_state(tmp_path, monkeypatch, reload):
    tree, group, mgr = _lazy_setup(tmp_path, 0)
    _replace_workers(group, tree, monkeypatch)
    before = tree.digest()
    files = {SAMPLER: _LAZY.replace("_via(2)", "_via(3)")}
    result = mgr.restart(before, files=files, force_reload_weights=reload)
    assert result.success and result.plan.reset_slots == (_SLOT,)
    assert group.ranks[0].modules[SAMPLER].Sampler().forward(7) == 21
    group.steps.clear()
    undo = mgr.rollback(base_digest=result.tree_digest)
    assert (
        undo.success and undo.tree_digest == before and undo.graph_action == "restart"
    )
    assert [r["reload_weights"] for r in group.restarts] == [reload, reload]
    assert all(r.modules[SAMPLER].Sampler().forward(7) == 14 for r in group.ranks)
    assert group.steps == [RankStep.QUIESCE]
    assert mgr.status().updates == mgr.status().rollback_depth == 0


def test_forced_restart_of_live_edit_has_no_rank_journal(engine, monkeypatch):
    tree, group, mgr = engine
    _replace_workers(group, tree, monkeypatch)
    base = tree.digest()
    assert mgr.commit(base, files={MODEL: OLD.replace("+1", "+3")}).success
    prior = tree.digest()
    assert mgr.restart(prior, files={MODEL: OLD.replace("+1", "+5")}).success
    assert mgr.rollback().success and tree.digest() == prior
    assert all(r.modules[MODEL].Model().forward(7) == 10 for r in group.ranks)


@pytest.mark.parametrize("reason", ["parent", "weight", "source", "evidence"])
def test_restart_undo_rechecks_fresh_limits(engine, monkeypatch, reason):
    tree, group, mgr = engine
    _replace_workers(group, tree, monkeypatch)
    assert mgr.restart(tree.digest(), files={MODEL: OLD.replace("+1", "+5")}).success
    current = tree.digest()
    if reason == "parent":
        parent = StageRecord(
            role=ProcessRole.HTTP,
            rank=0,
            pid=99,
            coverage_complete=True,
            registered=(MODEL + "::Model.forward",),
        )
        roster = group.expected_processes()
        monkeypatch.setattr(
            group, "expected_processes", lambda: roster + [(ProcessRole.HTTP, 0, 99, 0)]
        )
        monkeypatch.setattr(
            group, "collect_observers", lambda **kw: [parent], raising=False
        )
    elif reason == "weight":
        group.ranks[1].record.functions[MODEL + "::Model.forward"][Stage.WEIGHTS] = ()
    elif reason == "source":
        mgr.previous[0].old[MODEL] = OLD.replace("+1", "+8")
    else:
        group.ranks[1].record = msgspec.structs.replace(
            group.ranks[1].record, coverage_complete=False
        )
    reply = mgr.rollback()
    assert reply.error_code == ("refresh" if reason == "evidence" else "stale_history")
    assert tree.digest() == current and len(group.restarts) == 1
    assert mgr.status().rollback_depth == 1 and all(not r.closed for r in group.ranks)


def _reject_verified(monkeypatch, rank):
    verify = rank.updater._verified

    def reject(tx):
        result = verify(tx)
        if not tx.reversing:
            raise RuntimeError("post-verification rejection")
        return result

    monkeypatch.setattr(rank.updater, "_verified", reject)


def test_rejected_recapture_uses_current_journal_and_restores_all_ranks(
    engine, monkeypatch
):
    tree, group, mgr = engine
    # A -> B was committed. Rejection of C must return to B, never to A.
    assert mgr.commit(tree.digest(), files={MODEL: OLD.replace("+1", "+2")}).success
    assert RankStep.RECOVERY_VOTE not in group.steps
    base = tree.digest()
    _reject_verified(monkeypatch, group.ranks[1])
    prep = mgr.prepare({MODEL: OLD.replace("+1", "+3")}, base)
    rejected = mgr.commit(base, tx_id=prep.tx_id)
    assert not rejected.success and rejected.error_code == "recovered_via_fast_undo"
    assert rejected.graph_action == "fast_undo" and "fast_undo" in rejected.seconds
    assert group.steps[-3:] == [
        RankStep.RECOVERY_VOTE,
        RankStep.FAST_UNDO,
        RankStep.FINALIZE,
    ]
    assert not group.restarts and mgr.status().ready
    assert mgr.status().updates == 1 and mgr.status().rollback_depth == 0
    assert rejected.tree_digest == tree.digest() == base
    assert mgr.commit(base, tx_id=prep.tx_id).error_code == "unknown_tx_id"
    for rank in group.ranks:
        assert rank.modules[MODEL].Model().forward(7) == 9
        assert rank.captures == 2 and rank.flushes == 3
        assert not rank.closed and not rank.stashed_graph_epoch
        assert rank.updater._tx is rank.updater._last is None
    monkeypatch.undo()
    assert mgr.commit(base, files={MODEL: OLD}).success
    assert mgr.rollback().success and tree.digest() == base


@pytest.mark.parametrize(
    "fault", ["missing", "epoch", "capture", "weight", "quorum", "restore", "finalize"]
)
def test_rejected_recapture_never_serves_a_partial_restore(engine, monkeypatch, fault):
    tree, group, mgr = engine
    base = tree.digest()
    first, other = group.ranks
    _reject_verified(monkeypatch, other)
    if fault in ("missing", "epoch"):
        monkeypatch.setattr(
            first,
            "matching_graph_epoch",
            lambda sig: "" if fault == "missing" else "stale",
        )
    if fault == "capture":
        first.fail = True
    if fault == "weight":
        first.damage = True
    if fault == "restore":
        monkeypatch.setattr(
            first, "restore_stashed_cuda_graphs", lambda epoch: b"wrong"
        )
    if fault == "finalize":

        def fail_open(closed):
            if not closed:
                raise RuntimeError("cannot reopen gate")

        monkeypatch.setattr(first, "set_live_update_gate", fail_open)
    if fault == "quorum":
        run = group.run_rank_step

        def lose_vote(**kwargs):
            replies = run(**kwargs)
            return replies[:1] if kwargs["step"] == RankStep.RECOVERY_VOTE else replies

        monkeypatch.setattr(group, "run_rank_step", lose_vote)
    prepared = mgr.prepare({MODEL: OLD.replace("+1", "+2")}, base)
    result = mgr.commit(base, tx_id=prepared.tx_id)
    assert result.error_code == "recovered_via_warm_restart"
    assert tree.digest() == base and len(group.restarts) == 1
    assert mgr.commit(base, tx_id=prepared.tx_id).error_code == "unknown_tx_id"
    assert group.restarts[0]["reload_weights"] is (
        fault in ("weight", "quorum", "restore", "finalize")
    )
    assert (RankStep.FAST_UNDO in group.steps) is (fault in ("restore", "finalize"))
    if fault == "weight":
        assert RankStep.RECOVERY_VOTE not in group.steps
    if fault != "finalize":
        assert RankStep.FINALIZE not in group.steps


@pytest.mark.parametrize(
    "limit, latency, reject, outcome",
    [
        (None, 261.64, False, ""),
        (None, 261.64, True, "recovered_via_fast_undo"),
        (120, 118, True, "recovered_via_fast_undo"),
        (120, 261.64, False, "recovered_via_warm_restart"),
        (120, 261.64, True, "recovered_via_warm_restart"),
    ],
)
def test_update_deadline_does_not_consume_recovery_time(
    engine, monkeypatch, limit, latency, reject, outcome
):
    from sglang.srt.live_update import manager

    tree, group, mgr = engine
    base = tree.digest()
    if reject:
        _reject_verified(monkeypatch, group.ranks[1])
    clock = [0.0]
    monkeypatch.setattr(manager, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    send = group.run_rank_step

    def timed(step, deadline_s, **kwargs):
        result = send(step=step, deadline_s=deadline_s, **kwargs)
        cost = {RankStep.REBUILD_AND_VERIFY: latency, RankStep.FAST_UNDO: 3.23}.get(
            step, 0
        )
        clock[0] += min(cost, deadline_s)
        if cost > deadline_s:
            raise TimeoutError("late rank reply")
        return result

    monkeypatch.setattr(group, "run_rank_step", timed)
    prepared = mgr.prepare({MODEL: OLD.replace("+1", "+9")}, base)
    kwargs = {} if limit is None else {"deadline_s": limit}
    result = mgr.commit(base, tx_id=prepared.tx_id, **kwargs)
    assert result.success == (not outcome)
    assert result.error_code == outcome and result.status.ready
    assert (tree.digest() == base) == bool(outcome)
    if group.restarts:
        assert outcome == "recovered_via_warm_restart"
        assert (
            group.restarts[0]["reload_weights"]
            and group.restarts[0]["deadline_s"] > 1000
        )
    if latency == 118:
        assert clock[0] > limit and not group.restarts


def test_quiesce_timeout_has_a_separate_abort_budget(engine, monkeypatch):
    from sglang.srt.live_update import manager

    tree, group, mgr = engine
    base = tree.digest()
    clock = [0.0]
    monkeypatch.setattr(manager, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    send = group.run_rank_step

    def slow(step, deadline_s, **kwargs):
        result = send(step=step, deadline_s=deadline_s, **kwargs)
        if step == RankStep.QUIESCE:
            clock[0] += deadline_s
            raise TimeoutError("quiesce timed out")
        assert step == RankStep.ABORT and deadline_s > 0
        return result

    monkeypatch.setattr(group, "run_rank_step", slow)
    result = mgr.commit(base, files={MODEL: OLD.replace("+1", "+9")}, deadline_s=1)
    assert not result.success and result.status.ready and tree.digest() == base
    assert all(not r.closed for r in group.ranks) and not group.restarts


def test_http_auto_deadline_and_explicit_restart_bound(engine, monkeypatch):
    from sglang.srt.live_update import manager

    tree, group, mgr = engine
    assert parse_live_update_http_json(b'{"phase":"commit"}').deadline_s is None
    assert (
        parse_live_update_http_json(b'{"phase":"commit","deadline_s":120}').deadline_s
        == 120
    )
    for bad in (True, False, -1, 0, float("inf"), float("nan")):
        assert mgr.restart(deadline_s=bad).error_code == "bad_request"
    clock = [0.0]
    monkeypatch.setattr(manager, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    budgets = []

    def timeout(**kw):
        budgets.append(kw["deadline_s"])
        clock[0] += kw["deadline_s"]
        raise TimeoutError("restart exhausted")

    monkeypatch.setattr(group, "warm_restart", timeout)
    result = mgr.restart(deadline_s=5)
    assert budgets[0] == 5 and budgets[1] > 1000
    assert result.error_code == "unhealthy" and not mgr.status().ready
    assert mgr.prepare({MODEL: OLD}, tree.digest()).error_code == "unhealthy"
    monkeypatch.setattr(
        group, "warm_restart", lambda **kw: budgets.append(kw["deadline_s"])
    )
    assert mgr.restart().success and mgr.status().ready and budgets[-1] > 1000


def test_jit_manifest_publish_failure_keeps_existing_file(tmp_path, monkeypatch):
    target = tmp_path / "specialization.json"
    target.write_bytes(b"original")

    def failed_replace(src, dst):
        assert dst == target
        raise OSError("publication failed")

    monkeypatch.setattr(cuda.os, "replace", failed_replace)
    with pytest.raises(OSError, match="publication failed"):
        cuda._write_manifest(target, {"version": 2})
    assert target.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [target]


def test_python_swap_rechecks_the_live_binding_without_recompiling(monkeypatch):
    old = "def run(): return 1"
    new = "def run(): return 2"
    module = _module("example", old, "example.py")
    compiled = []
    codes, live = swap._codes, swap._live

    def record(m, source):
        compiled.append(source)
        return codes(m, source)

    monkeypatch.setattr(swap, "_codes", record)
    report = swap.apply(module, old, new)
    assert module.run() == 2 and compiled == [old, new]
    swap.rollback(report)
    assert module.run() == 1

    # Lookup can drift between validating the baseline and publishing the replacement.
    other = _module("other", "def run(): return 3", "other.py")
    lookups = iter((module, other))
    monkeypatch.setattr(swap, "_live", lambda m, name: live(next(lookups), name))
    with pytest.raises(swap.Refused, match="Verification failed"):
        swap.apply(module, old, new)
    assert module.run() == 1


def test_runtime_abort_requires_every_rank_to_flush(engine, monkeypatch):
    tree, group, mgr = engine
    original = mgr.digest
    patch = {SAMPLER: SAMPLE.replace("+1", "+7")}
    first, last = group.ranks

    def missing(*args):
        raise swap.Refused("only rank 1 lacks a binding")

    monkeypatch.setattr(last.updater, "_swap", missing)
    assert mgr.commit(original, files=patch).error_code == "swap_failed"
    assert (first.flushes, last.flushes) == (2, 1)
    assert mgr.status().ready and tree.digest() == original
    monkeypatch.setattr(last, "flush_cache", lambda: False)
    assert mgr.commit(original, files=patch).error_code == "unhealthy"
    assert not mgr.status().ready and tree.digest() == original


def test_corrupt_graph_plan_keeps_gates_closed(graph_votes, monkeypatch):
    from sglang.srt.live_update import graph_bridge

    tree, group, mgr, _ = graph_votes
    initial = mgr.digest

    def bad_probe(*args):
        raise stages.WeightCorruptedError("probe damaged model")

    monkeypatch.setattr(graph_bridge, "prepare", bad_probe)
    resp = mgr.commit(initial, files={MODEL: OLD.replace("+1", "+2")})
    assert resp.error_code == "unhealthy" and not mgr.status().ready
    assert tree.digest() == initial and all(r.closed for r in group.ranks)
    assert mgr.restart().success and group.restarts[-1]["reload_weights"]


def test_lost_observation_cannot_finalize_or_use_stash(engine, monkeypatch):
    tree, group, mgr = engine
    initial = mgr.digest
    hit = False

    def lose_coverage():
        nonlocal hit
        hit = True

    monkeypatch.setattr(recorder, "coverage_lost", lambda: hit)
    monkeypatch.setattr(group.ranks[-1], "init_all_cuda_graphs", lose_coverage)
    resp = mgr.commit(initial, files={MODEL: OLD.replace("+1", "+2")})
    assert not resp.success and resp.error_code == "recovered_via_warm_restart"
    assert tree.digest() == initial and group.restarts[-1]["reload_weights"]
    assert RankStep.FAST_UNDO not in group.steps


def test_publication_verification_failure_restores_disk(engine, monkeypatch):
    tree, group, mgr = engine
    base = mgr.digest
    index = tree._index

    def fail_after_write():
        if tree.read(SAMPLER) != SAMPLE:
            raise OSError("index unavailable after publication")
        return index()

    monkeypatch.setattr(tree, "_index", fail_after_write)
    result = mgr.commit(base, files={SAMPLER: SAMPLE.replace("+1", "+4")})
    assert not result.success and tree.read(SAMPLER) == SAMPLE
    assert tree.active_digest() == mgr.digest == base and mgr.status().ready
    assert mgr.restart().success


def test_paused_generation_does_not_block_resume_and_warmup_cleanup():
    from sglang.srt.live_update.host import HttpWorkerSupervisor

    async def run():
        tm = SimpleNamespace(
            is_pause=True,
            rid_to_state={},
            is_generation=True,
            server_args=SimpleNamespace(skip_server_warmup=False),
        )
        admission = Admission(tm)
        assert (await admission.execute(Phase.RESTART, None)).error_code == "busy"
        assert admission.writer is None
        tm.is_pause = False

        async def warm(request):
            request.rid = "warm"
            tm.rid_to_state[request.rid] = object()
            raise asyncio.CancelledError()
            yield

        tm.generate_request = warm
        tm.rid_to_state["other"] = object()
        with pytest.raises(asyncio.CancelledError):
            await HttpWorkerSupervisor(tm, None, [])._warm()
        assert set(tm.rid_to_state) == {"other"}

    asyncio.run(run())


def test_disk_reload_replaces_resolved_worker_source_only():
    from sglang.srt.arg_groups.overrides import resolution_result
    from sglang.srt.live_update.host import HttpWorkerSupervisor

    args = SimpleNamespace(_resolved_overrides=[("start", {"model_path": "A"})])
    tm = SimpleNamespace(
        server_args=args, served_model_name="B", config_value=lambda _: "version-B"
    )
    handles = SimpleNamespace(server_args=args)
    host = HttpWorkerSupervisor(tm, handles, [])
    host.coordinator = SimpleNamespace(warm_restart=lambda **kw: None)
    host.disk_source = ("B", "safetensors")
    host.warm_restart(deadline_s=1)
    assert resolution_result(args, "model_path") == "A"
    assert resolution_result(handles.server_args, "model_path") == "B"
    assert handles.disk_source == ("B", "safetensors", "version-B")


def test_late_jit_undo_builds_only_new_dependent_variants(tmp_path, monkeypatch):
    path = "kernels/jit/csrc/example.cuh"
    tree = SourceTree(str(tmp_path / "pkg"))
    tree.write({path: "new"})
    view = tree.stage_for_plan({path: b"old"}, tree.digest())
    adapter = cuda.CudaJitKernelAdapter()

    def token(sid, dep):
        m = cuda.JitManifest(
            spec_id=sid,
            spec_json="{}",
            deps=((dep, "new"),),
            digest="new",
            so_path="",
            binary_sha256="",
            exports=("run",),
        )
        return cuda.make_manifest_token(sid, cuda._write_manifest(tmp_path / sid, m))

    original = (cuda.CUDA_JIT_INVENTORY_TOKEN, token("early", path))
    unrelated = (*original, token("other", "kernels/jit/csrc/other.cuh"))
    assert adapter.prepare(view, [path], unrelated, undo_inventory=original) == []

    def compile_late(live, staged, artifacts, jobs, deadline_s):
        assert [job.spec_id for job in jobs] == ["late"]
        assert (staged / "csrc/example.cuh").read_bytes() == b"old"
        raise RuntimeError("stop before native compilation")

    monkeypatch.setattr(adapter, "_compile_batch", compile_late)
    with pytest.raises(RuntimeError, match="stop before native compilation"):
        adapter.prepare(
            view,
            [path],
            (*unrelated, token("late", path)),
            undo_inventory=original,
        )
    with pytest.raises(RuntimeError, match="Incomplete CUDA JIT undo"):
        adapter.prepare(view, [path], (), undo_inventory=original)


def test_rmsnorm_rebuild_clears_derived_dispatch_only(monkeypatch):
    from sglang.kernels.jit.utils.common import cache_once

    value = [128]

    @cache_once
    def schedule():
        return value[0]

    @cache_once
    def dispatch():
        return schedule()

    @cache_once
    def unrelated():
        return value[0]

    module = ModuleType("sglang.kernels.ops.layernorm.norm")
    module._schedule_rmsnorm = schedule
    module.precompile_rmsnorm = dispatch
    module._jit_rmsnorm_module = unrelated
    monkeypatch.setitem(sys.modules, module.__name__, module)
    assert dispatch() == unrelated() == 128
    for threads in (160, 128):
        value[0] = threads
        stages.clear_sglang_lru_caches()
        assert dispatch() == threads
        assert unrelated() == 128
