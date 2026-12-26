"""Real CPython events. Keep the producer blocked until after the scope exits."""

import _thread
import ast
import asyncio
import inspect
import sys
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from multiprocessing import Process
from pathlib import Path
from types import MethodType
from unittest.mock import MagicMock, PropertyMock, patch

import pytest

from sglang.srt.live_update import recorder
from sglang.srt.live_update.capabilities import build_capabilities
from sglang.srt.live_update.contracts import LEGACY_ENTRIES, frozen_entries
from sglang.srt.live_update.plan import FileChange, plan
from sglang.srt.live_update.recorder import (
    ProcessRole,
    Stage,
    capture_scope,
    live_entry,
    record_stage,
)
from sglang.srt.live_update.stage_checks import check_stage_markers
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

PATH = "srt/layers/test_layer.py"
KEY = PATH + "::step"
SOURCE = """
@live_entry(owner='rank', mode='serve')
def step(x): return x + 1
def ignored(): pass
@record_stage(Stage.GRAPHS)
def graph(): return step(1)
@record_stage(Stage.WEIGHTS)
def load(): return graph()
"""


@pytest.fixture
def armed(tmp_path, monkeypatch):
    if not hasattr(sys, "monitoring"):
        pytest.skip("sys.monitoring needs Python 3.12")
    monkeypatch.setattr(recorder, "_STATE", None)
    monkeypatch.setenv("SGLANG_LIVE_UPDATE_PKG_ROOT", str(tmp_path))
    recorder.arm(str(tmp_path / "records"))
    try:
        env = {"live_entry": live_entry, "record_stage": record_stage, "Stage": Stage}
        exec(compile(SOURCE, str(tmp_path / PATH), "exec"), env)  # noqa: S102 - fixed fixture
        yield env
    finally:
        recorder.disarm()
        assert recorder._STATE.tool_id is None


def seal_rank():
    recorder.bind_process(ProcessRole.RANK)
    for stage in (
        Stage.SCHED_INIT,
        Stage.POST_CAPTURE,
        Stage.LOAD_OTHER,
        Stage.POOLS,
        Stage.WEIGHTS,
        Stage.BACKENDS,
        Stage.GRAPHS,
    ):
        with capture_scope(stage):
            assert not recorder.snapshot().coverage_complete
    assert recorder.finish_warmup()


def test_worker_state_respects_nested_forward_and_source_boundaries(armed, tmp_path):
    folder = tmp_path / "ops"
    folder.mkdir()

    @record_stage(Stage.WORKER_STATE)
    def initialize(*, source_paths):
        armed["ignored"]()
        armed["graph"]()

    with capture_scope(Stage.GRAPHS):
        initialize(source_paths=(folder, tmp_path / "desc.py", tmp_path.parent))
    seal_rank()
    rec = recorder.snapshot()
    assert rec.worker_sources == ("desc.py", "ops/")
    assert Stage.WORKER_STATE in rec.functions[PATH + "::ignored"]
    assert set(rec.functions[KEY]) == {Stage.GRAPHS}
    caps = build_capabilities([rec], backend_certified=True, allow_live_runtime=True)
    assert {item.symbol for item in caps.live_entries} == {"step", "graph"}


def test_scopes_activate_without_wrapper_and_restart_recording(armed, tmp_path):
    seal_rank()
    assert sys.monitoring.get_events(recorder._STATE.tool_id) == 0
    assert inspect.unwrap(armed["step"]) is armed["step"]
    assert (
        build_capabilities([recorder.snapshot()], allow_live_runtime=True)
        .live_entries[0]
        .symbol
        == "step"
    )
    assert armed["step"](1) == 2
    assert (
        sys.monitoring.get_local_events(recorder._STATE.tool_id, armed["step"].__code__)
        == 0
    )
    armed["ignored"]()
    rec = recorder.snapshot()
    assert PATH + "::ignored" not in rec.functions
    assert set(rec.functions[KEY]) == {Stage.SERVE}
    assert (
        build_capabilities([rec], allow_live_runtime=True).live_entries[0].symbol
        == "step"
    )
    assert armed["load"]() == 2
    rec = recorder.serving_snapshot()
    assert set(rec.functions[KEY]) == {Stage.SERVE, Stage.WEIGHTS, Stage.GRAPHS}
    assert rec.coverage_complete and not rec.coverage_gap
    assert recorder._STATE.tool_id is None
    assert recorder.load_records([tmp_path / "records"]) == [rec]
    assert not build_capabilities([rec], allow_live_runtime=True).live_entries


def test_startup_snapshot_is_frozen_even_if_new_code_is_imported(armed, tmp_path):
    seal_rank()
    before = frozen_entries([recorder.snapshot()])
    exec(compile(SOURCE.replace("step", "rogue"), str(tmp_path / PATH), "exec"), armed)  # noqa: S102 - fixed fixture
    with capture_scope(Stage.SERVE):
        armed["rogue"](1)
    after = frozen_entries([recorder.snapshot()])
    assert before == after and PATH + "::rogue" not in after
    with pytest.raises(TypeError):
        before["rogue"] = before[KEY]
    result = plan(
        [
            FileChange(
                path=PATH, old="def rogue(x): return x", new="def rogue(x): return x+1"
            )
        ],
        [recorder.snapshot()],
        allow_live_runtime=True,
    )
    assert not result.live_eligible


@pytest.mark.parametrize(
    "kind", ["thread", "existing_pool", "asyncio", "direct_task", "callback"]
)
def test_escaped_weights_work_latches_gap(armed, kind):
    recorder.bind_process(ProcessRole.WEIGHT_DAEMON)
    gate = threading.Event()

    def late():
        assert gate.wait(10)
        return armed["step"](1)

    async def schedule():
        async def job():
            await asyncio.sleep(0)
            return armed["step"](1)

        with capture_scope(Stage.WEIGHTS):
            if kind == "callback":
                asyncio.get_running_loop().call_soon(armed["step"], 1)
            else:
                task = (
                    asyncio.Task(job())
                    if kind == "direct_task"
                    else asyncio.create_task(job())
                )
        if kind != "callback":
            await task

    if kind not in ("thread", "existing_pool"):
        asyncio.run(schedule())
    else:
        with ThreadPoolExecutor(1) as pool:
            pool.submit(lambda: None).result()
            try:
                with capture_scope(Stage.WEIGHTS):
                    if kind == "thread":
                        thread = threading.Thread(target=late)
                        thread.start()
                    else:
                        result = pool.submit(late)
            finally:
                gate.set()
            if kind == "thread":
                thread.join()
            else:
                assert result.result() == 2
    assert not recorder.finish_warmup()
    snapshot = recorder.snapshot()
    assert snapshot.coverage_gap and snapshot.monitoring_gap
    assert plan([], [snapshot]).reload_weights


def test_joined_async_work_is_charged_to_the_resource(armed):
    recorder.bind_process(ProcessRole.WEIGHT_DAEMON)

    async def run():
        async def delayed():
            await asyncio.sleep(0)
            return armed["step"](1)

        with capture_scope(Stage.WEIGHTS):
            assert await asyncio.create_task(delayed()) == 2

    asyncio.run(run())
    assert recorder.finish_warmup()
    assert Stage.WEIGHTS in recorder.snapshot().functions[KEY]


def test_unrelated_loop_task_does_not_poison_build(armed):
    """Another request submits work during a builder's await on the same loop."""
    recorder.bind_process(ProcessRole.WEIGHT_DAEMON)

    async def run():
        gate = asyncio.Event()

        async def other_request():
            return asyncio.create_task(gate.wait())

        unrelated = asyncio.create_task(other_request())
        with capture_scope(Stage.WEIGHTS):
            pending = await unrelated
            assert not pending.done()
        gate.set()
        await pending

    asyncio.run(run())
    assert recorder.finish_warmup()


def test_direct_task_can_escape_after_its_first_step(armed):
    recorder.bind_process(ProcessRole.WEIGHT_DAEMON)

    async def run():
        gate = asyncio.Event()
        with capture_scope(Stage.WEIGHTS):
            task = asyncio.Task(gate.wait())
            await asyncio.sleep(0)
        gate.set()
        await task

    asyncio.run(run())
    assert recorder.snapshot().coverage_gap


def test_rescheduling_builder_and_finishing_a_sibling_are_not_escapes(armed):
    """Two overlapping builds of the same stage own separate submissions."""
    recorder.bind_process(ProcessRole.WEIGHT_DAEMON)

    async def run():
        gate, ready = asyncio.Event(), asyncio.Event()

        async def slow_builder():
            with capture_scope(Stage.WEIGHTS):
                waiting = asyncio.create_task(gate.wait())
                ready.set()
                await waiting

        sibling = asyncio.create_task(slow_builder())
        await ready.wait()
        with capture_scope(Stage.WEIGHTS):
            await asyncio.sleep(0)
        gate.set()
        await sibling

    asyncio.run(run())
    assert recorder.finish_warmup()


def test_same_stage_escape_is_checked_at_submitting_scope_exit(armed):
    recorder.bind_process(ProcessRole.WEIGHT_DAEMON)

    async def run():
        with capture_scope(Stage.WEIGHTS):
            with capture_scope(Stage.WEIGHTS):
                pending = asyncio.create_task(asyncio.sleep(0))
            await pending

    asyncio.run(run())
    assert recorder.snapshot().coverage_gap


@pytest.mark.parametrize("pool", [True, False])
def test_unfinished_process_submission_latches_gap(armed, monkeypatch, pool):
    """Exercise the real stdlib submission hooks without starting child processes."""
    recorder.bind_process(ProcessRole.WEIGHT_DAEMON)
    child = Process()
    popen = MagicMock()
    popen.poll.return_value = None
    monkeypatch.setattr(child, "_Popen", lambda _: popen)
    executor = MagicMock(_broken=False, _shutdown_thread=False)
    try:
        with capture_scope(Stage.WEIGHTS):
            if pool:
                future = ProcessPoolExecutor.submit(executor, int)
                assert not future.done()
            else:
                child.start()
        assert recorder.snapshot().coverage_gap
    finally:
        popen.poll.return_value = 0
        child.close()


def test_rank_helpers_switch_from_boot_to_serving_after_init(armed):
    recorder.bind_process(ProcessRole.RANK)
    armed["ignored"]()
    with capture_scope(Stage.SCHED_INIT), capture_scope(Stage.POST_CAPTURE):
        pass
    armed["ignored"]()
    assert set(recorder.snapshot().functions[PATH + "::ignored"]) == {
        Stage.BOOT,
        Stage.SERVE,
    }


def test_warmup_nested_helper_keeps_forward_evidence(armed, tmp_path):
    recorder.bind_process(ProcessRole.RANK)
    source = "@live_entry(owner='rank', mode='forward')\ndef run(): ignored()"
    exec(compile(source, str(tmp_path / PATH), "exec"), armed)  # noqa: S102
    with capture_scope(Stage.SCHED_INIT):
        pass
    armed["run"]()
    assert set(recorder.snapshot().functions[PATH + "::ignored"]) == {Stage.FWD}


def test_raw_thread_has_no_join_evidence(armed):
    recorder.bind_process(ProcessRole.WEIGHT_DAEMON)
    gate, finished = threading.Event(), threading.Event()

    def worker():
        gate.wait(5)
        armed["step"](1)
        finished.set()

    with capture_scope(Stage.WEIGHTS):
        _thread.start_new_thread(worker, ())
    gate.set()
    assert finished.wait(5)
    assert recorder.snapshot().coverage_gap


def test_joined_pool_has_weight_evidence_without_gap(armed):
    recorder.bind_process(ProcessRole.WEIGHT_DAEMON)
    with ThreadPoolExecutor(1) as pool:
        submit = pool.submit
        submit(lambda: 0).result()
        with capture_scope(Stage.WEIGHTS):
            assert submit(armed["graph"]).result(timeout=5) == 2
        assert recorder.finish_warmup()
    assert set(recorder.snapshot().functions[KEY]) == {Stage.WEIGHTS, Stage.GRAPHS}


def test_unwind_is_sticky_and_deferred_builder_is_rejected(armed):
    recorder.bind_process(ProcessRole.WEIGHT_DAEMON)
    with pytest.raises(TypeError):
        record_stage(Stage.WEIGHTS)(lambda: (yield 1))
    with pytest.raises(RuntimeError), capture_scope(Stage.WEIGHTS):
        raise RuntimeError()
    armed["load"]()
    assert not recorder.finish_warmup()
    assert recorder.snapshot().coverage_gap


def test_cached_method_reflection_keeps_the_underlying_veto(armed):
    cached = MethodType(lru_cache()(armed["step"]), object())
    assert KEY not in recorder.snapshot().code_as_data
    assert not inspect.signature(cached).parameters
    assert KEY in recorder.snapshot().code_as_data


def test_native_method_reflection_does_not_require_python_code(armed):
    assert not inspect.signature(MethodType(len, [])).parameters
    assert KEY not in recorder.snapshot().code_as_data


def test_http_startup_and_code_as_data(armed):
    recorder.bind_process(ProcessRole.HTTP)
    armed["step"](0)
    inspect.signature(armed["step"])
    assert recorder.finish_warmup()
    rec = recorder.snapshot()
    assert Stage.BOOT in rec.functions[KEY]
    assert KEY in rec.code_as_data


class JITFunction:
    def __init__(self, fn):
        self.fn = fn

    def run(self):
        pass


def test_jit_launch_records_device_helpers_without_installing_a_wrapper(
    armed, tmp_path
):
    recorder.bind_process(ProcessRole.WEIGHT_DAEMON)
    src = "def nested(x): return x\ndef kernel(x): return nested(x)"
    exec(compile(src, str(tmp_path / PATH), "exec"), armed)  # noqa: S102 - fixed fixture
    # Triton does not execute the underlying Python body on the CPU.
    armed["nested"] = JITFunction(armed["nested"])
    kernel = JITFunction(armed["kernel"])
    with capture_scope(Stage.WEIGHTS):
        kernel.run()
    rec = recorder.serving_snapshot()
    assert set(rec.loaded_kernels) == {PATH + "::nested", PATH + "::kernel"}
    assert Stage.WEIGHTS in rec.functions[PATH + "::nested"]


def test_markers_and_trusted_legacy_contracts(tmp_path):
    assert check_stage_markers() == ()
    (tmp_path / "a.py").write_text("@record_stage(Stage.SERVE)\ndef f(): pass")
    assert any(
        "@record_stage(Stage.GRAPHS)" in error
        for error in check_stage_markers(tmp_path, {("a.py", "f"): Stage.GRAPHS}, ())
    )
    root = Path(recorder.__file__).parents[2]
    for path in {key.split("::")[0] for key in LEGACY_ENTRIES}:
        from sglang.srt.live_update.bindings import bind

        nodes = bind(ast.parse((root / path).read_text()), path)
        for key, contract in LEGACY_ENTRIES.items():
            if key.startswith(path + "::"):
                node = nodes[key.split("::")[1]]
                decorator = node.decorator_list[-1]
                assert ast.unparse(decorator.func) == "live_entry"
                assert {
                    k.arg: ast.literal_eval(k.value) for k in decorator.keywords
                } == {
                    "owner": contract.owner,
                    "mode": contract.mode,
                    "profile": contract.profile,
                }


@pytest.mark.parametrize(
    "library",
    [
        "tqdm._monitor",
        "torch._inductor.workers",
        "triton.compiler",
        "flashinfer.jit",
        "zmq.asyncio",
    ],
)
def test_daemon_exemption_is_scoped_to_infrastructure(armed, library):
    done = threading.Event()

    class Monitor(threading.Thread):
        __module__ = library

    worker = Monitor(target=done.wait, daemon=True)
    try:
        with capture_scope(Stage.WEIGHTS):
            worker.start()
        seal_rank()
        assert recorder.snapshot().coverage_complete
    finally:
        done.set()
        worker.join()


def test_real_watchdog_caller_may_outlive_scheduler_init(armed, tmp_path):
    done = threading.Event()
    source = "class WatchdogRaw:\n    def __init__(self, thread): thread.start()"
    exec(compile(source, str(tmp_path / "srt/utils/watchdog.py"), "exec"), armed)  # noqa: S102 - fixed fixture
    worker = threading.Thread(target=done.wait, daemon=True)
    try:
        with capture_scope(Stage.SCHED_INIT):
            armed["WatchdogRaw"](worker)
        seal_rank()
        assert recorder.snapshot().coverage_complete
    finally:
        done.set()
        worker.join()


def test_native_loop_callbacks_cannot_escape(armed):
    uvloop = pytest.importorskip("uvloop")

    async def capture():
        with capture_scope(Stage.WEIGHTS):
            asyncio.get_running_loop().call_soon(armed["step"], 1)

    asyncio.run(capture(), loop_factory=uvloop.new_event_loop)
    assert recorder.snapshot().coverage_gap


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))


def test_isolated_loader_rejects_missing_entry():
    from sglang.srt.live_update.bindings import bind

    with pytest.raises(ImportError):
        bind(ast.parse("class Sampler: pass"), "srt/layers/sampler.py")


@pytest.fixture(params=[False, True], ids=["python", "native"])
def capture_probe(request):
    if not request.param:
        return None
    from sglang.srt.live_update.cuda_graph.native import load_boundary

    probe = load_boundary()
    if probe is None:
        pytest.skip("CUDA host extension unavailable")
    return probe


def test_filtered_capture_keeps_non_package_observations(armed, capture_probe):
    class JITFunction:
        fn = staticmethod(armed["ignored"])

        def run(self):
            pass

    # A nested class normally has a qualified name specific to this test.
    JITFunction.run.__code__ = JITFunction.run.__code__.replace(
        co_qualname="JITFunction.run"
    )
    with (
        capture_scope(),
        recorder.observe_returns(lambda *_: False, None, probe=capture_probe) as active,
    ):
        assert active
        inspect.signature(armed["step"])
        JITFunction().run()
        assert not recorder._STATE.gap
        done = threading.Event()
        _thread.start_new_thread(done.set, ())
        assert done.wait(timeout=5)
    assert KEY in recorder._STATE.code_as_data
    assert PATH + "::ignored" in recorder._STATE.kernels
    assert recorder.snapshot().coverage_gap


def test_capture_keeps_native_loop_checks(armed, capture_probe):
    uvloop = pytest.importorskip("uvloop")

    async def capture():
        with (
            capture_scope(),
            recorder.observe_returns(lambda *_: False, None, probe=capture_probe),
        ):
            asyncio.get_running_loop().call_soon(armed["step"], 1)

    asyncio.run(capture(), loop_factory=uvloop.new_event_loop)
    assert recorder.snapshot().coverage_gap


@pytest.mark.parametrize(
    "field, event, extra",
    [("graph_start", "on_start", ()), ("graph_return", "submitted", (42,))],
)
def test_observer_detaches_after_first_lookup(tmp_path, field, event, extra):
    state = recorder._RecorderState(None, tmp_path)
    code = (lambda: None).__code__.replace(co_filename=str(tmp_path / PATH))
    callback = MagicMock(return_value=True)
    # Model a concurrent scope exit between the presence check and invocation.
    lookup = PropertyMock(side_effect=(callback, None))
    with patch.object(type(state), field, lookup, create=True):
        getattr(state, event)(code, 0, *extra)
    lookup.assert_called_once()
    callback.assert_called_once_with(code, *extra)


def test_late_graph_return_is_not_pending_work(armed):
    step = armed["step"]
    values = []
    with capture_scope():
        with recorder.observe_returns(
            lambda key, code: code is step.__code__,
            lambda key, value: values.append(value),
        ) as active:
            assert active and step(2) == 3
        # Another thread was already returning from this code during teardown.
        recorder._STATE.submitted(step.__code__, 0, -99)
    assert values == [3]
    assert not recorder._STATE.gap


def test_capture_service_only_caches_selection(armed, tmp_path, capture_probe):
    source = """def make(x):
    return x + 1
def forward(x):
    return make(x)
def ignored(x):
    return x
"""
    env = {}
    filename = str(tmp_path / PATH)
    exec(compile(source, filename, "exec"), env)  # noqa: S102 - fixed fixture
    first = env["forward"]
    counts, outputs, args, produced = [], [], [], []

    def select(key, code):
        if code.co_name != "<module>":
            counts.append(code)
        return key.endswith("::forward")

    def calls(key, code):
        import dis

        return {
            ins.offset: lambda fn, arg: args.append(arg)
            for ins in dis.get_instructions(code)
            if ins.opname == "CALL"
        }

    def prepared(key, code, offset, value):
        produced.append((code, value))

    with (
        capture_scope(),
        recorder.observe_returns(
            select,
            lambda key, value: outputs.append(value),
            producers={PATH + "::make": prepared},
            calls=calls,
            probe=capture_probe,
        ) as active,
    ):
        assert active
        for i in range(3):
            env["ignored"](i)
            first(i)
        # Equal bytecode, distinct code identity. A hot swap must select it again.
        exec(compile(source, filename, "exec"), env)  # noqa: S102 - fixed fixture
        env["forward"](8)
        assert len(counts) == 3
        assert counts[1] is first.__code__ and counts[2] is env["forward"].__code__
        with recorder.observe_returns(select, None) as nested:
            assert not nested
    assert sys.monitoring.get_local_events(recorder._STATE.tool_id, first.__code__) == 0
    first(9)
    assert outputs == [1, 2, 3, 9] and args == [0, 1, 2, 8]
    assert [v for _, v in produced] == outputs
    assert (
        produced[0][0] is first.__code__ and produced[3][0] is env["forward"].__code__
    )
    assert Stage.GRAPHS in recorder._STATE.functions[PATH + "::ignored"]


def test_capture_service_filters_threads_and_cleans_up_on_error(
    armed, tmp_path, capture_probe
):
    events = []
    step = armed["step"]
    with (
        pytest.raises(ValueError, match="capture failed"),
        capture_scope(),
        recorder.observe_returns(
            lambda key, code: key == KEY,
            lambda key, value: events.append(value),
            probe=capture_probe,
        ) as active,
    ):
        assert active and step(1) == 2
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(step, 2).result() == 3
        raise ValueError("capture failed")
    assert not recorder._STATE.graph_calls
    assert recorder._STATE.graph_start is recorder._STATE.graph_return is None
    with (
        capture_scope(),
        recorder.observe_returns(
            lambda key, code: key == KEY, lambda key, value: events.append(value)
        ),
    ):
        step(3)
    assert events == [2, 4]


def test_capture_keeps_stages_and_callbacks_after_cache_hits(armed, capture_probe):
    step = armed["step"]
    hits = []
    with (
        capture_scope(),
        recorder.observe_returns(
            lambda key, code: key == KEY,
            lambda key, value: hits.append(value),
            probe=capture_probe,
        ),
    ):
        assert step(1) == 2 and step(2) == 3
        with capture_scope(Stage.WEIGHTS):
            assert step(3) == 4
        assert step(4) == 5
    assert hits == [2, 3, 4, 5]
    assert set(recorder._STATE.functions[KEY]) == {Stage.GRAPHS, Stage.WEIGHTS}


def test_new_observer_reselects_seen_stage_code(armed, capture_probe):
    hits = []
    step = armed["step"]
    with capture_scope():
        step(0)
        for i in range(2):
            with recorder.observe_returns(
                lambda key, code: key == KEY,
                lambda key, value: hits.append(value),
                probe=capture_probe,
            ):
                step(i)
    assert hits == [1, 2]
