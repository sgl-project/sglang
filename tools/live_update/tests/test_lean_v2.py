"""Comprehensive unit & real-tree tests for Lean Live Update v2."""

from __future__ import annotations

import asyncio
import sys
import types

import pytest
from sglang_live_update import (
    differ,
    package_root,
    plan,
    recorder,
    stages,
    swap,
)
from sglang_live_update.kernels import TritonKernelAdapter
from sglang_live_update.manager import (
    LiveUpdateManager,
    RankStep,
    RankUpdater,
)
from sglang_live_update.plan import FileChange, Level
from sglang_live_update.recorder import ProcessRole, Stage, StageRecord
from sglang_live_update.source_tree import SourceTree
from sglang_live_update.warm_restart import (
    WarmRestartCoordinator,
    WarmRestartHandles,
)
from sglang_live_update.worker import handle_detokenizer_live_update


def test_hardlink_copy_never_mutates_origin(tmp_path):
    src = tmp_path / "origin"
    src.mkdir()
    (src / "mod.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    dst = tmp_path / "copy"
    tree = SourceTree.copy_from(src, dst)
    base = tree.digest()
    # In-place edit of origin must NOT leak into the isolated engine SourceTree!
    (src / "mod.py").write_text("def f():\n    return 999\n", encoding="utf-8")
    assert tree.read("mod.py") == "def f():\n    return 1\n"
    tree.write({"mod.py": "def f():\n    return 2\n"}, base)
    assert (src / "mod.py").read_bytes() == b"def f():\n    return 999\n"
    assert tree.read("mod.py") == "def f():\n    return 2\n"


def test_fastapi_async_route_hot_swap_and_rollback(tmp_path):
    from fastapi.testclient import TestClient

    old_src = (
        "from fastapi import FastAPI, Request\n"
        "from fastapi.responses import JSONResponse\n"
        "app = FastAPI()\n"
        "@app.api_route('/generate', methods=['POST'])\n"
        "async def generate_request(request: Request):\n"
        "    return JSONResponse({'v': 1})\n"
    )
    new_src = (
        "from fastapi import FastAPI, Request\n"
        "from fastapi.responses import JSONResponse\n"
        "app = FastAPI()\n"
        "@app.api_route('/generate', methods=['POST'])\n"
        "async def generate_request(request: Request):\n"
        "    if request.headers.get('x-validate-only') == '1':\n"
        "        return JSONResponse({'checked': True})\n"
        "    return JSONResponse({'v': 2})\n"
    )
    f = tmp_path / "http_srv.py"
    f.write_text(old_src, encoding="utf-8")
    mod = types.ModuleType("http_srv_live_test")
    mod.__file__ = str(f)
    exec(compile(old_src, str(f), "exec", dont_inherit=True), vars(mod))
    client = TestClient(mod.app)
    assert client.post("/generate").json() == {"v": 1}

    report = swap.apply(mod, old_src, new_src)
    assert client.post("/generate").json() == {"v": 2}
    assert client.post("/generate", headers={"x-validate-only": "1"}).json() == {
        "checked": True
    }

    swap.rollback(report)
    assert client.post("/generate").json() == {"v": 1}


def test_swap_async_def_nested_lambda_global_and_lru_cache(tmp_path):
    old_src = (
        "import functools\n"
        "G = 10\n"
        "def route(fn):\n"
        "    return fn\n"
        "@route\n"
        "async def endpoint(x):\n"
        "    return x + 1\n"
        "def outer(items):\n"
        "    global G\n"
        "    def inner(v):\n"
        "        return v + G\n"
        "    items.sort(key=lambda z: z)\n"
        "    return [inner(v) for v in items]\n"
        "@functools.lru_cache(maxsize=8)\n"
        "def cached(n):\n"
        "    return n * 2\n"
    )
    new_src = (
        "import functools\n"
        "G = 10\n"
        "def route(fn):\n"
        "    return fn\n"
        "@route\n"
        "async def endpoint(x):\n"
        "    return x + 100\n"
        "def outer(items):\n"
        "    global G\n"
        "    def inner(v):\n"
        "        return v + G + 5\n"
        "    items.sort(key=lambda z: -z)\n"
        "    return [inner(v) for v in items]\n"
        "@functools.lru_cache(maxsize=8)\n"
        "def cached(n):\n"
        "    return n * 3\n"
    )
    mod_file = tmp_path / "sample_mod.py"
    mod_file.write_text(old_src, encoding="utf-8")
    mod = types.ModuleType("sample_mod_test_lean_v2")
    mod.__file__ = str(mod_file)
    exec(compile(old_src, str(mod_file), "exec", dont_inherit=True), vars(mod))

    # Capture direct reference (just like FastAPI APIRoute / TypeBasedDispatcher).
    route_ref = mod.endpoint
    assert asyncio.run(route_ref(5)) == 6
    assert mod.outer([3, 1, 2]) == [11, 12, 13]
    assert mod.cached(4) == 8

    report = swap.apply(mod, old_src, new_src)
    assert asyncio.run(route_ref(5)) == 105
    assert mod.outer([3, 1, 2]) == [18, 17, 16]
    # lru_cache must have been invalidated automatically.
    assert mod.cached(4) == 12

    swap.rollback(report)
    assert asyncio.run(route_ref(5)) == 6
    assert mod.outer([3, 1, 2]) == [11, 12, 13]
    assert mod.cached(4) == 8


def test_differ_rejects_signature_async_kind_and_syntax_errors():
    old_fn = "def f(a):\n    return a\n"
    assert any(
        c == "LU_SIGNATURE_CHANGED"
        for c, _ in differ.diff_source(
            old_fn, "def f(a, b):\n    return a + b\n"
        ).issues
    )
    assert any(
        c == "LU_SIGNATURE_CHANGED"
        for c, _ in differ.diff_source(old_fn, "async def f(a):\n    return a\n").issues
    )
    assert any(
        c == "LU_SIGNATURE_CHANGED"
        for c, _ in differ.diff_source(old_fn, "def f(a):\n    yield a\n").issues
    )
    assert any(
        c == "LU_INVALID_SOURCE"
        for c, _ in differ.diff_source(old_fn, "def f(a:\n").issues
    )
    assert any(
        c == "LU_LAYOUT_CHANGED"
        for c, _ in differ.diff_source(
            "X = 1\ndef f():\n    return X\n",
            "X = make_layout()\ndef f():\n    return X\n",
        ).issues
    )


def test_recorder_disable_and_stage_transitions(tmp_path):
    pkg = tmp_path / "pkg"
    (pkg / "srt").mkdir(parents=True)
    mod_path = pkg / "srt" / "dummy_rec.py"
    mod_path.write_text(
        "def boot_fn():\n    return 1\n"
        "def graph_fn():\n    return 2\n"
        "def serve_fn():\n    return 3\n",
        encoding="utf-8",
    )
    ns = {}
    exec(compile(mod_path.read_text(), str(mod_path), "exec"), ns)

    old_state = recorder._STATE
    try:
        recorder._STATE = None
        state = recorder._RecorderState(str(tmp_path / "records"), pkg)
        recorder._STATE = state
        state.startup = True
        state.monitor(True)
        recorder.bind_process(ProcessRole.RANK, 0)

        ns["boot_fn"]()
        with recorder.capture_scope(Stage.GRAPHS):
            for _ in range(50):
                ns["graph_fn"]()
        for req_stage in (
            Stage.LOAD_OTHER,
            Stage.WEIGHTS,
            Stage.POOLS,
            Stage.BACKENDS,
            Stage.POST_CAPTURE,
            Stage.SCHED_INIT,
        ):
            with recorder.capture_scope(req_stage):
                pass
        ns["serve_fn"]()
        complete = recorder.finish_warmup()
        assert complete is True
        assert state.tool_id is None  # Zero serving monitoring overhead.

        rec = state.snapshot()
        assert Stage.BOOT in rec.functions["srt/dummy_rec.py::boot_fn"]
        assert Stage.GRAPHS in rec.functions["srt/dummy_rec.py::graph_fn"]
        assert Stage.SERVE in rec.functions["srt/dummy_rec.py::serve_fn"]
    finally:
        if recorder._STATE and recorder._STATE.tool_id is not None:
            recorder._STATE.monitor(False)
        recorder._STATE = old_state


def _make_records(
    *,
    http_loaded=(),
    http_funcs=None,
    detok_loaded=(),
    detok_funcs=None,
    rank_loaded=(),
    rank_funcs=None,
    with_daemon=False,
):
    recs = [
        StageRecord(
            pid=100,
            role=ProcessRole.HTTP,
            rank=0,
            generation=0,
            coverage_complete=True,
            functions=http_funcs or {},
            loaded_files=tuple(sorted(http_loaded)),
        ),
        StageRecord(
            pid=101,
            role=ProcessRole.DETOKENIZER,
            rank=0,
            generation=0,
            coverage_complete=True,
            functions=detok_funcs or {},
            loaded_files=tuple(sorted(detok_loaded)),
        ),
        StageRecord(
            pid=102,
            role=ProcessRole.RANK,
            rank=0,
            generation=0,
            coverage_complete=True,
            functions=rank_funcs or {},
            loaded_files=tuple(sorted(rank_loaded)),
        ),
    ]
    if with_daemon:
        recs.append(
            StageRecord(
                pid=103,
                role=ProcessRole.WEIGHT_DAEMON,
                rank=0,
                generation=0,
                coverage_complete=True,
                functions={
                    "srt/weight_cache/daemon.py::WeightCacheDaemon.load": {
                        Stage.WEIGHTS: ()
                    }
                },
                loaded_files=("srt/weight_cache/daemon.py",),
            )
        )
    roster = tuple((r.role, r.rank, r.pid, r.generation) for r in recs)
    return recs, roster


def test_planner_multi_role_and_general_routing(tmp_path):
    pkg = tmp_path / "sglang"
    for rel, body in {
        "srt/entrypoints/http_server.py": "async def generate_request(req):\n    return req\n",
        "srt/managers/tokenizer_manager.py": "class TM:\n    def _convert(self, x):\n        return x\n    def __init__(self):\n        pass\n",
        "srt/managers/detokenizer_manager.py": "class DM:\n    def handle(self, x):\n        return x\n",
        "srt/layers/logprob_processor.py": "class LP:\n    def compute(self, res, x):\n        res.val = x\n        return res\n",
        "srt/layers/layernorm.py": "class RMS:\n    def forward_cuda(self, x):\n        return x\n",
        "srt/model_loader/loader.py": "class L:\n    def load_weights(self, w):\n        return w\n",
        "srt/arg_groups/validation_hook.py": "def validate(cfg):\n    return cfg\n",
        "srt/models/unused_model.py": "def forward(x):\n    return x\n",
    }.items():
        p = pkg / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")

    tree = SourceTree(str(pkg))
    recs, roster = _make_records(
        http_loaded=(
            "srt/entrypoints/http_server.py",
            "srt/managers/tokenizer_manager.py",
        ),
        http_funcs={
            "srt/entrypoints/http_server.py::generate_request": {Stage.SERVE: ()},
            "srt/managers/tokenizer_manager.py::TM.__init__": {Stage.BOOT: ()},
        },
        detok_loaded=("srt/managers/detokenizer_manager.py",),
        detok_funcs={
            "srt/managers/detokenizer_manager.py::DM.handle": {Stage.SERVE: ()}
        },
        rank_loaded=(
            "srt/layers/logprob_processor.py",
            "srt/layers/layernorm.py",
            "srt/model_loader/loader.py",
        ),
        rank_funcs={
            "srt/layers/layernorm.py::RMS.forward_cuda": {Stage.GRAPHS: ()},
            "srt/model_loader/loader.py::L.load_weights": {Stage.WEIGHTS: ()},
        },
    )

    def check_edit(rel, new_src):
        old_src = tree.read(rel)
        return plan.plan(
            [FileChange(path=rel, old=old_src, new=new_src)],
            recs,
            tree,
            (TritonKernelAdapter(),),
            roster,
            backend_certified=True,
            allow_live_runtime=True,
        )

    # 1. HTTP async endpoint -> live RUNTIME on HTTP only!
    p_http = check_edit(
        "srt/entrypoints/http_server.py",
        "async def generate_request(req):\n    return req + 1\n",
    )
    assert p_http.live_eligible and p_http.level == Level.RUNTIME
    assert p_http.target_roles == (ProcessRole.HTTP,)

    # 2. TokenizerManager method -> live RUNTIME on HTTP only!
    p_tok = check_edit(
        "srt/managers/tokenizer_manager.py",
        "class TM:\n    def _convert(self, x):\n        return x + 1\n    def __init__(self):\n        pass\n",
    )
    assert p_tok.live_eligible and p_tok.level == Level.RUNTIME
    assert p_tok.target_roles == (ProcessRole.HTTP,)

    # 3. TokenizerManager __init__ -> FULL_RESTART!
    p_tok_init = check_edit(
        "srt/managers/tokenizer_manager.py",
        "class TM:\n    def _convert(self, x):\n        return x\n    def __init__(self):\n        self.x = 1\n",
    )
    assert not p_tok_init.live_eligible and p_tok_init.level == Level.FULL_RESTART
    assert p_tok_init.reload_weights is False

    # 4. Detokenizer method -> live RUNTIME on DETOKENIZER only!
    p_det = check_edit(
        "srt/managers/detokenizer_manager.py",
        "class DM:\n    def handle(self, x):\n        return x + 1\n",
    )
    assert p_det.live_eligible and p_det.level == Level.RUNTIME
    assert p_det.target_roles == (ProcessRole.DETOKENIZER,)

    # An unobserved scoring method inherits FWD. Its warmup evidence takes priority.
    rel = "srt/layers/logprob_processor.py"
    new = "class LP:\n    def compute(self, res, x):\n        res.val = x + 1\n        return res\n"
    unobserved = check_edit(rel, new)
    assert unobserved.live_eligible and unobserved.level == Level.MODEL_FORWARD
    assert unobserved.rerun == (Stage.GRAPHS,)
    rank = next(r for r in recs if r.role == ProcessRole.RANK)
    rank.functions[rel + "::LP.compute"] = {Stage.SERVE: ()}
    p_lp = check_edit(rel, new)
    assert p_lp.live_eligible and p_lp.level == Level.RUNTIME
    assert p_lp.target_roles == (ProcessRole.RANK,)

    # 6. Graph-captured layer (RMSNorm) -> live MODEL_FORWARD on RANK!
    p_rms = check_edit(
        "srt/layers/layernorm.py",
        "class RMS:\n    def forward_cuda(self, x):\n        return x * 2\n",
    )
    assert p_rms.live_eligible and p_rms.level == Level.MODEL_FORWARD
    assert p_rms.rerun == (Stage.GRAPHS,)

    # 7. An executed startup loader needs a new worker.
    p_w = check_edit(
        "srt/model_loader/loader.py",
        "class L:\n    def load_weights(self, w):\n        return list(w)\n",
    )
    assert not p_w.live_eligible and p_w.level == Level.WARM_RESTART
    assert not p_w.reload_weights

    # 8. Startup arg validation -> FULL_RESTART with reload_weights=False!
    p_arg = check_edit(
        "srt/arg_groups/validation_hook.py",
        "def validate(cfg):\n    assert cfg\n    return cfg\n",
    )
    assert not p_arg.live_eligible and p_arg.level == Level.FULL_RESTART
    assert p_arg.reload_weights is False

    # 9. Unloaded model file -> SWAP_ONLY!
    p_unused = check_edit(
        "srt/models/unused_model.py",
        "def forward(x):\n    return x + 1\n",
    )
    assert p_unused.live_eligible and p_unused.level == Level.SWAP_ONLY


class _DummyScheduler:
    def __init__(self):
        self.gate = False
        self.flushed = 0
        self.reentered = 0

    def is_fully_idle(self):
        return True

    def set_live_update_gate(self, closed):
        self.gate = closed

    def flush_cache(self):
        self.flushed += 1
        return True

    def capture_model_signature(self):
        return b"sig"

    def verify_model_signature(self, baseline):
        assert baseline == b"sig"

    def request_event_loop_reentry(self):
        self.reentered += 1


class _FakeSupervisor:
    def __init__(self, rank_updater, records, roster, detok_modules):
        self.updater = rank_updater
        self.records = records
        self.roster = roster
        self.detok_modules = detok_modules
        self.detok_swaps = 0
        self.detok_undos = 0
        self.rank_steps = []

    def expected_processes(self):
        return self.roster

    def collect_records(self, deadline_s=30.0):
        return self.records

    def collect_observers(self, deadline_s=30.0):
        return [r for r in self.records if not r.is_rank]

    def run_rank_step(
        self, tx_id, step, deadline_s=120.0, plan=None, kernel_builds=(), **kwargs
    ):
        self.rank_steps.append(step)
        reply = self.updater.handle_step(
            tx_id,
            step,
            kwargs.get("old_files"),
            kwargs.get("files"),
            plan,
            kernel_builds,
            kwargs.get("stash_epoch", ""),
            kwargs.get("min_free_bytes", 0),
        )
        return [reply]

    def run_detokenizer_step(
        self,
        tx_id,
        step,
        deadline_s=30.0,
        old_files=None,
        files=None,
        stash_epoch="",
    ):
        from sglang.srt.managers.io_struct import LiveUpdateWorkerReqInput

        req = LiveUpdateWorkerReqInput(
            rid="r",
            tx_id=tx_id,
            step=step,
            old_files=old_files or {},
            files=files or {},
            stash_epoch=stash_epoch,
        )
        saved = {}
        try:
            for p, m in self.detok_modules.items():
                mod_name = "sglang." + p[:-3].replace("/", ".")
                saved[mod_name] = sys.modules.get(mod_name)
                sys.modules[mod_name] = m
            out = handle_detokenizer_live_update(req)
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
        for row in out.replies:
            if not row.get("ok"):
                raise RuntimeError(row.get("error"))
        if step == "detokenizer_swap":
            self.detok_swaps += 1
        elif step == "detokenizer_undo":
            self.detok_undos += 1
        return out

    def warm_restart(self, **kwargs):
        raise AssertionError("warm_restart should not be called for live swaps")


def test_manager_http_and_detokenizer_live_swap_and_rollback(tmp_path):
    pkg = tmp_path / "sglang"
    http_rel = "srt/entrypoints/http_demo.py"
    detok_rel = "srt/managers/detok_demo.py"
    http_v1 = "async def handle(x):\n    return x + 1\n"
    http_v2 = "async def handle(x):\n    return x + 10\n"
    detok_v1 = "def decode(x):\n    return f'v1:{x}'\n"
    detok_v2 = "def decode(x):\n    return f'v2:{x}'\n"

    for rel, src in ((http_rel, http_v1), (detok_rel, detok_v1)):
        p = pkg / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src, encoding="utf-8")

    http_mod = types.ModuleType("sglang.srt.entrypoints.http_demo")
    http_mod.__file__ = str(pkg / http_rel)
    exec(compile(http_v1, http_mod.__file__, "exec", dont_inherit=True), vars(http_mod))

    detok_mod = types.ModuleType("sglang.srt.managers.detok_demo")
    detok_mod.__file__ = str(pkg / detok_rel)
    exec(
        compile(detok_v1, detok_mod.__file__, "exec", dont_inherit=True),
        vars(detok_mod),
    )

    recs, roster = _make_records(
        http_loaded=(http_rel,),
        http_funcs={f"{http_rel}::handle": {Stage.SERVE: ()}},
        detok_loaded=(detok_rel,),
        detok_funcs={f"{detok_rel}::decode": {Stage.SERVE: ()}},
        rank_loaded=(),
    )
    rank_rec = next(r for r in recs if r.is_rank)
    sched = _DummyScheduler()
    updater = RankUpdater(0, sched, pid=102, snapshot_fn=lambda: rank_rec)
    sup = _FakeSupervisor(updater, recs, roster, {detok_rel: detok_mod})
    tree = SourceTree(str(pkg))
    mgr = LiveUpdateManager(
        tree,
        sup,
        backend_certified=True,
        allow_live_runtime=True,
        http_module_resolver=lambda p: http_mod if p == http_rel else None,
    )

    # 1. HTTP-only commit & rollback: ZERO rank SWAP_AND_FLUSH or KV cache flush!
    base = mgr.digest
    r1 = mgr.commit(base, files={http_rel: http_v2})
    assert r1.success, r1.message
    assert asyncio.run(http_mod.handle(5)) == 15
    assert sched.flushed == 0
    assert RankStep.SWAP_AND_FLUSH not in sup.rank_steps

    u1 = mgr.rollback()
    assert u1.success, u1.message
    assert asyncio.run(http_mod.handle(5)) == 6

    # 2. Detokenizer-only commit & rollback: ZERO rank SWAP_AND_FLUSH or KV cache flush!
    r2 = mgr.commit(mgr.digest, files={detok_rel: detok_v2})
    assert r2.success, r2.message
    assert detok_mod.decode("ok") == "v2:ok"
    assert sup.detok_swaps == 1
    assert sched.flushed == 0

    u2 = mgr.rollback()
    assert u2.success, u2.message
    assert detok_mod.decode("ok") == "v1:ok"
    assert sup.detok_undos == 1


def test_external_refresh_is_refused_before_teardown():
    events = []
    handles = WarmRestartHandles(
        server_args=None,
        init_tokenizer_manager_fn=None,
        run_scheduler_process_fn=None,
        run_detokenizer_process_fn=None,
        scheduler_result=types.SimpleNamespace(
            all_child_pids=[], scheduler_procs=[], detokenizer_procs=[]
        ),
        weight_cache_enabled=True,
    )
    coord = WarmRestartCoordinator(
        handles,
        port_args_factory=lambda _: None,
        launch_schedulers_fn=None,
        launch_detokenizers_fn=None,
        watchdog_factory=None,
        set_global_state_fn=None,
        server_up_status="UP",
        refresh_weight_daemon_fn=None,
        on_teardown_state_fn=events.append,
    )
    with pytest.raises(
        RuntimeError, match="refresh the external WeightCacheDaemon"
    ) as ei:
        coord.warm_restart(
            tree_digest="t",
            forward_digest="f",
            reload_weights=True,
            invalidate_graph_archive=True,
        )
    assert getattr(ei.value, "preflight_only", False) is True
    assert not events and handles.generation == 0


def test_p0_6_real_sglang_files_with_duplicate_defs_hot_swap():
    """Real http_server.py, tokenizer_manager.py, and model_runner.py must diff cleanly."""
    pkg = package_root()

    # 1. http_server.py (has duplicate validation_exception_handler)
    http_src = SourceTree(str(pkg)).read("srt/entrypoints/http_server.py")
    anchor = "    contract_error = generate_contract_error(await request.json())"
    assert anchor in http_src
    http_new = http_src.replace(
        anchor,
        '    if request.headers.get("x-validate-only") == "1":\n        return ORJSONResponse(content={"checked": True})\n'
        + anchor,
        1,
    )
    d_http = differ.diff_source(http_src, http_new)
    assert (
        d_http.changed == ("generate_request",)
        and not d_http.refused
        and not d_http.issues
    )

    # 2. tokenizer_manager.py (has 3 @property getter/setter pairs)
    tok_src = SourceTree(str(pkg)).read("srt/managers/tokenizer_manager.py")
    tok_anchor = (
        "        # TODO: The current implementation only batches the detokenization"
    )
    assert tok_anchor in tok_src
    tok_new = tok_src.replace(
        tok_anchor, "        _probe = len(token_logprobs_val)\n" + tok_anchor, 1
    )
    d_tok = differ.diff_source(tok_src, tok_new)
    assert d_tok.changed and not d_tok.refused and not d_tok.issues

    # 3. model_runner.py (has observer @property getter/setter pairs)
    mr_src = SourceTree(str(pkg)).read("srt/model_executor/model_runner.py")
    mr_anchor = "        if self.is_draft_worker:"
    if mr_anchor in mr_src:
        mr_new = mr_src.replace(mr_anchor, "        _mr_probe = 1\n" + mr_anchor, 1)
        d_mr = differ.diff_source(mr_src, mr_new)
        assert d_mr.changed and not d_mr.refused and not d_mr.issues


def test_real_loader_and_forward_edits_follow_worker_lifetimes():
    """A worker that ran a loader must restart even without a daemon."""
    pkg = package_root()
    recs, roster = _make_records(
        rank_loaded=(
            "srt/layers/moe/fused_moe_triton/layer.py",
            "srt/models/qwen3.py",
            "srt/layers/quantization/unquant.py",
        ),
        rank_funcs={
            "srt/layers/moe/fused_moe_triton/layer.py::FusedMoE._load_w13": {
                Stage.WEIGHTS: ()
            },
            "srt/models/qwen3.py::Qwen3ForCausalLM.load_weights": {Stage.WEIGHTS: ()},
            "srt/layers/quantization/unquant.py::UnquantizedLinearMethod.apply": {
                Stage.GRAPHS: ()
            },
        },
    )

    # 1. An observed MoE load helper ran during worker startup.
    moe_rel = "srt/layers/moe/fused_moe_triton/layer.py"
    moe_src = SourceTree(str(pkg)).read(moe_rel)
    moe_anchor = "    def _load_w13("
    assert moe_anchor in moe_src
    idx = moe_src.index(":\n", moe_src.index(moe_anchor)) + 2
    moe_new = moe_src[:idx] + "        _w13_probe = 1\n" + moe_src[idx:]
    p_moe = plan.plan(
        [FileChange(path=moe_rel, old=moe_src, new=moe_new)],
        recs,
        expected_processes=roster,
        backend_certified=True,
        allow_live_runtime=True,
    )
    assert p_moe.level == Level.WARM_RESTART and not p_moe.reload_weights
    assert not p_moe.functions[0].swappable

    # 2. The signature change still blocks an in-process update.
    q3_rel = "srt/models/qwen3.py"
    q3_src = SourceTree(str(pkg)).read(q3_rel)
    q3_anchor = (
        "    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):"
    )
    assert q3_anchor in q3_src
    q3_new = q3_src.replace(
        q3_anchor,
        "    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]], strict: bool = True):",
        1,
    )
    p_q3 = plan.plan(
        [FileChange(path=q3_rel, old=q3_src, new=q3_new)],
        recs,
        expected_processes=roster,
        backend_certified=True,
        allow_live_runtime=True,
    )
    assert p_q3.level == Level.WARM_RESTART and not p_q3.reload_weights

    # 3. UnquantizedLinearMethod.apply -> live MODEL_FORWARD, reload_weights=False!
    uq_rel = "srt/layers/quantization/unquant.py"
    uq_src = SourceTree(str(pkg)).read(uq_rel)
    uq_anchor = "    def apply(\n"
    assert uq_anchor in uq_src
    uq_body = uq_src.index(") -> torch.Tensor:\n", uq_src.index(uq_anchor)) + len(
        ") -> torch.Tensor:\n"
    )
    uq_new = uq_src[:uq_body] + "        _uq_probe = 1\n" + uq_src[uq_body:]
    p_uq = plan.plan(
        [FileChange(path=uq_rel, old=uq_src, new=uq_new)],
        recs,
        expected_processes=roster,
        backend_certified=True,
        allow_live_runtime=True,
    )
    assert (
        p_uq.live_eligible
        and p_uq.level == Level.MODEL_FORWARD
        and not p_uq.reload_weights
    )

    # 4. Comment-only edit in unquant.py -> SWAP_ONLY, reload_weights=False!
    p_cmt = plan.plan(
        [FileChange(path=uq_rel, old=uq_src, new="# comment\n" + uq_src)],
        recs,
        expected_processes=roster,
        backend_certified=True,
        allow_live_runtime=True,
    )
    assert (
        p_cmt.live_eligible
        and p_cmt.level == Level.SWAP_ONLY
        and not p_cmt.reload_weights
    )


def test_p1_1_nested_recorder_scopes_preserve_both_stages(tmp_path):
    pkg = tmp_path / "pkg"
    (pkg / "srt").mkdir(parents=True)
    mod_path = pkg / "srt" / "nested_rec.py"
    mod_path.write_text("def add_prefix(s):\n    return s\n", encoding="utf-8")
    ns = {}
    exec(compile(mod_path.read_text(), str(mod_path), "exec", dont_inherit=True), ns)

    old_state = recorder._STATE
    try:
        recorder._STATE = None
        state = recorder._RecorderState(str(tmp_path / "records"), pkg)
        recorder._STATE = state
        state.startup = True
        state.monitor(True)
        recorder.bind_process(ProcessRole.RANK, 0)
        with recorder.capture_scope(Stage.LOAD_OTHER):
            with recorder.capture_scope(Stage.CONSTRUCT):
                ns["add_prefix"]("a")
            # Exiting nested CONSTRUCT must re-enable events for WEIGHTS/LOAD_OTHER!
            with recorder.capture_scope(Stage.WEIGHTS):
                ns["add_prefix"]("b")
        rec = state.snapshot()
        stages_seen = set(rec.functions["srt/nested_rec.py::add_prefix"])
        assert Stage.CONSTRUCT in stages_seen and Stage.WEIGHTS in stages_seen
    finally:
        if recorder._STATE and recorder._STATE.tool_id is not None:
            recorder._STATE.monitor(False)
        recorder._STATE = old_state


def test_p1_2_p1_3_p1_4_p1_5_p1_6_regressions(tmp_path):
    # P1-3: new private helper with literal defaults preserves defaults!
    old_h = "def f(x):\n    return x\n"
    new_h = "def _scale(x, gain=3, *, bias=1):\n    return x * gain + bias\ndef f(x):\n    return _scale(x)\n"
    hf = tmp_path / "helper_def.py"
    hf.write_text(old_h, encoding="utf-8")
    hmod = types.ModuleType("helper_def_mod")
    hmod.__file__ = str(hf)
    exec(compile(old_h, str(hf), "exec", dont_inherit=True), vars(hmod))
    rep = swap.apply(hmod, old_h, new_h)
    assert hmod.f(4) == 13
    swap.rollback(rep)
    assert hmod.f(4) == 4

    # P1-4: _sglang_cache_clear (cache_once) invalidated on swap & rollback!
    old_c = (
        "from sglang.kernels.jit.utils.common import cache_once\n"
        "@cache_once\n"
        "def sched(n):\n"
        "    return 128 if n < 128 else 256\n"
    )
    new_c = (
        "from sglang.kernels.jit.utils.common import cache_once\n"
        "@cache_once\n"
        "def sched(n):\n"
        "    return 256 if n < 256 else 512\n"
    )
    cf = tmp_path / "cache_once_mod.py"
    cf.write_text(old_c, encoding="utf-8")
    cmod = types.ModuleType("cache_once_test_mod")
    cmod.__file__ = str(cf)
    exec(compile(old_c, str(cf), "exec", dont_inherit=True), vars(cmod))
    assert cmod.sched(64) == 128
    rep_c = swap.apply(cmod, old_c, new_c)
    assert cmod.sched(64) == 256
    swap.rollback(rep_c)
    assert cmod.sched(64) == 128

    # P1-5: native .cuh edit with backend_certified=False must escalate to WARM_RESTART!
    pkg = tmp_path / "sglang_p15"
    cuh = pkg / "kernels/jit/csrc/elementwise/rmsnorm.cuh"
    cuh.parent.mkdir(parents=True)
    cuh.write_text("// v1\n", encoding="utf-8")
    tree = SourceTree(str(pkg))
    recs, roster = _make_records(rank_loaded=("srt/layers/layernorm.py",))
    from sglang_live_update.cuda_jit_adapter import CudaJitKernelAdapter

    p_uncert = plan.plan(
        [
            FileChange(
                path="kernels/jit/csrc/elementwise/rmsnorm.cuh",
                old="// v1\n",
                new="// v2\n",
            )
        ],
        recs,
        tree,
        (CudaJitKernelAdapter(),),
        roster,
        backend_certified=False,
        allow_live_runtime=True,
    )
    assert not p_uncert.live_eligible and p_uncert.level == Level.WARM_RESTART

    # P1-6: loaded multimodal processor escalates to FULL_RESTART!
    mm_recs, mm_roster = _make_records(
        http_loaded=("srt/multimodal/processors/llava.py",)
    )
    p_mm = plan.plan(
        [
            FileChange(
                path="srt/multimodal/processors/llava.py",
                old="def f():\n    return 1\n",
                new="def f():\n    return 2\n",
            )
        ],
        mm_recs,
        expected_processes=mm_roster,
        backend_certified=True,
        allow_live_runtime=True,
    )
    assert not p_mm.live_eligible and p_mm.level == Level.FULL_RESTART

    # P1-2: undo_covered rejects if previously unloaded file became loaded!
    prev_plan = plan.plan(
        [
            FileChange(
                path="srt/layers/lazy_mod.py",
                old="def f():\n    return 1\n",
                new="def f():\n    return 2\n",
            )
        ],
        recs,
        expected_processes=roster,
        backend_certified=True,
        allow_live_runtime=True,
    )
    assert prev_plan.level == Level.SWAP_ONLY
    recs_after, roster_after = _make_records(
        rank_loaded=("srt/layers/layernorm.py", "srt/layers/lazy_mod.py")
    )
    assert (
        plan.undo_covered(
            prev_plan,
            {"srt/layers/lazy_mod.py": "def f():\n    return 2\n"},
            recs_after,
            roster_after,
        )
        is False
    )


def test_p0_1_p0_2_p0_3_p0_7_transaction_consistency(tmp_path):
    pkg = tmp_path / "sglang_tx"
    http_rel = "srt/entrypoints/http_tx.py"
    detok_rel = "srt/managers/detok_tx.py"
    rank_rel = "srt/layers/rank_tx.py"
    http_v1 = "async def h(x):\n    return x + 1\n"
    http_v2 = "async def h(x):\n    return x + 2\n"
    detok_v1 = "def d(x):\n    return x + 1\n"
    detok_v2 = "def d(x):\n    return x + 2\n"
    rank_v1 = "class R:\n    def __init__(self):\n        self.a = 1\n"
    rank_v2 = "class R:\n    def __init__(self):\n        self.a = 2\n"

    for rel, src in ((http_rel, http_v1), (detok_rel, detok_v1), (rank_rel, rank_v1)):
        p = pkg / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src, encoding="utf-8")

    http_mod = types.ModuleType("sglang.srt.entrypoints.http_tx")
    http_mod.__file__ = str(pkg / http_rel)
    exec(compile(http_v1, http_mod.__file__, "exec", dont_inherit=True), vars(http_mod))

    detok_mod = types.ModuleType("sglang.srt.managers.detok_tx")
    detok_mod.__file__ = str(pkg / detok_rel)
    exec(
        compile(detok_v1, detok_mod.__file__, "exec", dont_inherit=True),
        vars(detok_mod),
    )

    recs, roster = _make_records(
        http_loaded=(http_rel,),
        http_funcs={f"{http_rel}::h": {Stage.SERVE: ()}},
        detok_loaded=(detok_rel,),
        detok_funcs={f"{detok_rel}::d": {Stage.SERVE: ()}},
        rank_loaded=(rank_rel,),
    )
    rank_rec = next(r for r in recs if r.is_rank)
    sched = _DummyScheduler()
    updater = RankUpdater(0, sched, pid=102, snapshot_fn=lambda: rank_rec)

    class _TxSup(_FakeSupervisor):
        def __init__(self):
            super().__init__(updater, recs, roster, {detok_rel: detok_mod})
            self.restarts = []
            self.fail_step = None

        def run_rank_step(
            self, tx_id, step, deadline_s=120.0, plan=None, kernel_builds=(), **kwargs
        ):
            if self.fail_step == step:
                self.fail_step = None
                raise TimeoutError("injected finalize timeout")
            return super().run_rank_step(
                tx_id, step, deadline_s, plan, kernel_builds, **kwargs
            )

        def warm_restart(self, **kwargs):
            self.restarts.append(kwargs)
            # Simulate replacing the old worker process with a fresh RankUpdater.
            self.updater = RankUpdater(
                0, _DummyScheduler(), pid=102, snapshot_fn=lambda: rank_rec
            )

    sup = _TxSup()
    tree = SourceTree(str(pkg))
    mgr = LiveUpdateManager(
        tree,
        sup,
        backend_certified=True,
        allow_live_runtime=True,
        http_module_resolver=lambda p: http_mod if p == http_rel else None,
    )

    # P0-1: Mixed HTTP + rank constructor warm restart MUST swap HTTP too!
    r_mix = mgr.commit(
        mgr.digest,
        files={http_rel: http_v2, rank_rel: rank_v2},
        allow_fallback=True,
    )
    assert r_mix.success and r_mix.graph_action == "restart"
    assert asyncio.run(http_mod.h(1)) == 3
    assert len(sup.restarts) == 1

    # Roll back that mixed warm restart -> HTTP reverts back to v1!
    u_mix = mgr.rollback()
    assert u_mix.success and asyncio.run(http_mod.h(1)) == 2

    # P0-2: Live commit HTTP v1->v2, then inject FINALIZE timeout during rollback ->
    # recovery MUST restore HTTP back to v2 to match restarted workers!
    r_live = mgr.commit(mgr.digest, files={http_rel: http_v2})
    assert r_live.success and asyncio.run(http_mod.h(1)) == 3
    sup.fail_step = RankStep.FINALIZE
    u_fail = mgr.rollback()
    assert not u_fail.success and u_fail.error_code == "recovered_via_warm_restart"
    assert asyncio.run(http_mod.h(1)) == 3  # HTTP restored to v2, NEVER mixed with v1!
    assert tree.read(http_rel) == http_v2
    # P0-7: Non-corrupt timeout recovery did NOT force reload_weights!
    assert sup.restarts[-1]["reload_weights"] is False

    # P0-3: Commit detokenizer v1->v2, then fail a second tx during HTTP swap ->
    # detokenizer pending swap aborts cleanly while tx1 committed undo journal survives!
    r_det1 = mgr.commit(mgr.digest, files={detok_rel: detok_v2})
    assert r_det1.success and detok_mod.d(1) == 3

    detok_v3 = "def d(x):\n    return x + 99\n"
    orig_resolver = mgr._resolve_http
    mgr._resolve_http = lambda p: (
        None
    )  # Force HTTP swap failure after detokenizer swap!
    r_det2_fail = mgr.commit(mgr.digest, files={detok_rel: detok_v3, http_rel: http_v1})
    mgr._resolve_http = orig_resolver
    assert not r_det2_fail.success
    assert detok_mod.d(1) == 3  # Detokenizer cleanly reverted from v3 back to v2!
    # And rolling back tx1 (v2->v1) STILL succeeds because _DETOK_COMMITTED survived!
    u_det1 = mgr.rollback()
    assert u_det1.success, u_det1.message
    assert detok_mod.d(1) == 2


def test_r2_audit_regressions(tmp_path):
    """Regression coverage for every Round-2 GPT-6.3 P0/P1 finding."""
    pkg = package_root()

    # An unobserved edit can require a restart without refreshing the snapshot.
    recs, roster = _make_records(
        rank_loaded=(
            "srt/layers/quantization/fp8_utils.py",
            "srt/layers/linear.py",
        ),
        with_daemon=True,
    )
    recs_daemon = list(recs)
    recs_daemon[-1] = StageRecord(
        pid=103,
        role=ProcessRole.WEIGHT_DAEMON,
        rank=0,
        generation=0,
        coverage_complete=True,
        functions={
            "srt/weight_cache/daemon.py::WeightCacheDaemon.load": {Stage.WEIGHTS: ()}
        },
        loaded_files=("srt/weight_cache/daemon.py", "srt/layers/daemon_only_helper.py"),
    )
    for rel, fn_name in (
        (
            "srt/layers/quantization/fp8_utils.py",
            "def requant_block_scale_ue8m0_for_deepgemm(",
        ),
        ("srt/layers/quantization/fp8_utils.py", "def quant_weight_ue8m0("),
        ("srt/layers/linear.py", "def _get_shard_size_mapping("),
    ):
        src = SourceTree(str(pkg)).read(rel)
        assert fn_name in src
        idx = src.index(":\n", src.index(fn_name)) + 2
        indent = " " * (
            len(src[idx:].splitlines()[0]) - len(src[idx:].splitlines()[0].lstrip())
        )
        new_src = src[:idx] + f"{indent}_probe_r2 = 1\n" + src[idx:]
        p = plan.plan(
            [FileChange(path=rel, old=src, new=new_src)],
            recs_daemon,
            expected_processes=roster,
            backend_certified=True,
            allow_live_runtime=True,
        )
        expected = (
            Level.WARM_RESTART
            if rel.startswith("srt/layers/quantization/")
            else Level.MODEL_FORWARD
        )
        assert p.level == expected and not p.reload_weights, (rel, fn_name, p)

    p_daemon_only = plan.plan(
        [
            FileChange(
                path="srt/layers/daemon_only_helper.py",
                old="def h():\n    return 1\n",
                new="def h():\n    return 2\n",
            )
        ],
        recs_daemon,
        expected_processes=roster,
        backend_certified=True,
        allow_live_runtime=True,
    )
    assert p_daemon_only.level == Level.SWAP_ONLY and not p_daemon_only.reload_weights

    # Worker startup rebuilds the ranks. Surviving HTTP still needs the swap.
    shared_recs, shared_roster = _make_records(
        http_loaded=("srt/configs/shared_cfg.py",),
        rank_loaded=("srt/configs/shared_cfg.py",),
        rank_funcs={"srt/configs/shared_cfg.py::validate": {Stage.WEIGHTS: ()}},
    )
    p_shared = plan.plan(
        [
            FileChange(
                path="srt/configs/shared_cfg.py",
                old="def validate(x):\n    return x > 0\n",
                new="def validate(x):\n    return x >= 0\n",
            )
        ],
        shared_recs,
        expected_processes=shared_roster,
        backend_certified=True,
        allow_live_runtime=True,
    )
    assert p_shared.level == Level.WARM_RESTART and not p_shared.reload_weights
    assert "srt/configs/shared_cfg.py" in p_shared.role_files.get(ProcessRole.HTTP, ())

    # R2-P1-1: comment-only and Triton-only edits roll back cleanly with baseline_loaded!
    triton_recs, triton_roster = _make_records(
        http_loaded=("kernels/ops/attention/position.py",),
        rank_loaded=("kernels/ops/attention/position.py",),
    )
    p_cmt = plan.plan(
        [
            FileChange(
                path="kernels/ops/attention/position.py",
                old="def f():\n    return 1\n",
                new="# note\ndef f():\n    return 1\n",
            )
        ],
        triton_recs,
        expected_processes=triton_roster,
        backend_certified=True,
        allow_live_runtime=True,
    )
    assert (
        plan.undo_covered(
            p_cmt,
            {"kernels/ops/attention/position.py": "# note\ndef f():\n    return 1\n"},
            triton_recs,
            triton_roster,
            baseline_loaded={
                "kernels/ops/attention/position.py": frozenset(
                    {ProcessRole.HTTP, ProcessRole.RANK}
                )
            },
        )
        is True
    )

    # R2-P1-4: multimodal mm_utils escalates to FULL_RESTART when loaded!
    mm_recs, mm_roster = _make_records(http_loaded=("srt/multimodal/mm_utils.py",))
    p_mm = plan.plan(
        [
            FileChange(
                path="srt/multimodal/mm_utils.py",
                old="def f(x):\n    return x\n",
                new="def f(x):\n    return x + 1\n",
            )
        ],
        mm_recs,
        expected_processes=mm_roster,
        backend_certified=True,
        allow_live_runtime=True,
    )
    assert p_mm.level == Level.FULL_RESTART

    # R2-P0-2: sticky _unhealthy_corrupt survives client-mode recovery error!
    tpkg = tmp_path / "sticky_pkg"
    (tpkg / "srt/layers").mkdir(parents=True)
    (tpkg / "srt/layers/m.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    tree = SourceTree(str(tpkg))
    r_recs, r_roster = _make_records(rank_loaded=("srt/layers/m.py",))
    r_rec = next(r for r in r_recs if r.is_rank)
    up = RankUpdater(0, _DummyScheduler(), pid=102, snapshot_fn=lambda: r_rec)

    class _ClientFailSup(_FakeSupervisor):
        def __init__(self):
            super().__init__(up, r_recs, r_roster, {})
            self.calls = []

        def warm_restart(self, **kwargs):
            self.calls.append(kwargs)
            if kwargs["reload_weights"]:
                raise RuntimeError("No WeightCacheDaemon refresh callback")

    csup = _ClientFailSup()
    cmgr = LiveUpdateManager(
        tree, csup, backend_certified=True, allow_live_runtime=True
    )
    # Simulate confirmed corruption -> _unhealthy -> subsequent ordinary restart must STILL demand reload=True!
    try:
        cmgr._unhealthy(types.SimpleNamespace(corrupt=True))
    except Exception:
        pass
    assert cmgr._unhealthy_corrupt is True
    rep = cmgr.restart(force_reload_weights=False)
    assert not rep.success
    assert csup.calls[-1]["reload_weights"] is True
    assert cmgr._unhealthy_corrupt is True  # Still sticky!

    # R2-P1-3: lazy proxy with exploding __getattr__ must NOT trigger in clear_sglang_lru_caches!
    class _ExplodingProxy:
        def __getattr__(self, name):
            raise ModuleNotFoundError("flashinfer")

    proxy_mod = types.ModuleType("sglang.srt._test_exploding_proxy_mod")
    proxy_mod.bad = _ExplodingProxy()
    sys.modules[proxy_mod.__name__] = proxy_mod
    try:
        stages.clear_sglang_lru_caches()
    finally:
        sys.modules.pop(proxy_mod.__name__, None)

    # R3-P1-1: Shared model/layer imported by WeightCacheDaemon still hot-swaps forward!
    daemon_shared_recs = list(recs_daemon)
    daemon_shared_recs[-1] = StageRecord(
        pid=103,
        role=ProcessRole.WEIGHT_DAEMON,
        rank=0,
        generation=0,
        coverage_complete=True,
        functions={
            "srt/models/qwen3.py::Qwen3ForCausalLM.load_weights": {Stage.WEIGHTS: ()}
        },
        loaded_files=(
            "srt/weight_cache/daemon.py",
            "srt/models/qwen3.py",
            "srt/layers/layernorm.py",
        ),
    )
    daemon_shared_recs[2] = StageRecord(
        pid=102,
        role=ProcessRole.RANK,
        rank=0,
        generation=0,
        coverage_complete=True,
        functions={"srt/layers/layernorm.py::RMSNorm.forward_cuda": {Stage.GRAPHS: ()}},
        loaded_files=("srt/models/qwen3.py", "srt/layers/layernorm.py"),
    )
    ln_src = SourceTree(str(pkg)).read("srt/layers/layernorm.py")
    ln_new = ln_src.replace(
        "        if x.numel() == 0:",
        "        if x.ndim == 0:\n            raise ValueError('bad')\n        if x.numel() == 0:",
        1,
    )
    p_ln = plan.plan(
        [FileChange(path="srt/layers/layernorm.py", old=ln_src, new=ln_new)],
        daemon_shared_recs,
        expected_processes=roster,
        backend_certified=True,
        allow_live_runtime=True,
    )
    assert (
        p_ln.live_eligible
        and p_ln.level == Level.MODEL_FORWARD
        and not p_ln.reload_weights
    )

    # Unobserved FP8 helpers require a fresh worker unless they are compute entries.
    fp8_src = SourceTree(str(pkg)).read("srt/layers/quantization/fp8_utils.py")
    idx = fp8_src.index(":\n", fp8_src.index("def per_block_cast_to_fp8(")) + 2
    fp8_new = fp8_src[:idx] + "    _p_r3 = 1\n" + fp8_src[idx:]
    p_fp8 = plan.plan(
        [
            FileChange(
                path="srt/layers/quantization/fp8_utils.py", old=fp8_src, new=fp8_new
            )
        ],
        recs_daemon,
        expected_processes=roster,
        backend_certified=True,
        allow_live_runtime=True,
    )
    assert p_fp8.level == Level.WARM_RESTART and not p_fp8.reload_weights

    # R3-P0-1: Unloaded semantic edit lazily imported later fails undo_covered!
    p_unloaded = plan.plan(
        [
            FileChange(
                path="srt/layers/logsumexp.py",
                old="def f():\n    return 1\n",
                new="def f():\n    return 2\n",
            )
        ],
        recs,
        expected_processes=roster,
        backend_certified=True,
        allow_live_runtime=True,
    )
    assert (
        p_unloaded.level == Level.SWAP_ONLY
        and "srt/layers/logsumexp.py" in p_unloaded.semantic_files
    )
    recs_loaded, roster_loaded = _make_records(rank_loaded=("srt/layers/logsumexp.py",))
    assert (
        plan.undo_covered(
            p_unloaded,
            {"srt/layers/logsumexp.py": "def f():\n    return 2\n"},
            recs_loaded,
            roster_loaded,
            baseline_loaded={"srt/layers/logsumexp.py": frozenset()},
        )
        is False
    )

    # Observed startup and graph helpers require different worker actions.
    r4_recs, r4_roster = _make_records(
        rank_loaded=(
            "srt/layers/moe/fused_moe_triton/layer.py",
            "srt/models/qwen3_5.py",
            "srt/layers/quantization/unquant.py",
            "srt/layers/quantization/fp8_utils.py",
        ),
        rank_funcs={
            "srt/layers/moe/fused_moe_triton/layer.py::FusedMoE._load_stacked": {
                Stage.WEIGHTS: ()
            },
            "srt/models/qwen3_5.py::_make_expert_mappings": {Stage.CONSTRUCT: ()},
            "srt/layers/quantization/unquant.py::UnquantizedLinearMethod.apply_into": {
                Stage.GRAPHS: ()
            },
            "srt/layers/quantization/fp8_utils.py::deepgemm_w8a8_block_fp8_linear_with_fallback": {
                Stage.GRAPHS: ()
            },
        },
    )
    for rel, fn_pat, startup in (
        ("srt/layers/moe/fused_moe_triton/layer.py", "def _load_stacked(", True),
        ("srt/models/qwen3_5.py", "def _make_expert_mappings(", True),
        ("srt/layers/quantization/unquant.py", "def apply_into(", False),
        (
            "srt/layers/quantization/fp8_utils.py",
            "def deepgemm_w8a8_block_fp8_linear_with_fallback(",
            False,
        ),
    ):
        src = SourceTree(str(pkg)).read(rel)
        assert fn_pat in src
        idx = src.index(":\n", src.index(fn_pat)) + 2
        next_line = next(ln for ln in src[idx:].splitlines() if ln.strip())
        indent = " " * (len(next_line) - len(next_line.lstrip()))
        new_src = src[:idx] + f"{indent}_p_r4 = 1\n" + src[idx:]
        p4 = plan.plan(
            [FileChange(path=rel, old=src, new=new_src)],
            r4_recs,
            expected_processes=r4_roster,
            backend_certified=True,
            allow_live_runtime=True,
        )
        if startup:
            assert p4.level == Level.WARM_RESTART and not p4.reload_weights, (
                rel,
                fn_pat,
                p4,
            )
        else:
            assert (
                p4.live_eligible
                and p4.level == Level.MODEL_FORWARD
                and not p4.reload_weights
            ), (rel, fn_pat, p4)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
