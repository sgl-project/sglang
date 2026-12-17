# SPDX-License-Identifier: Apache-2.0
"""Standard-launch boundary tests. No model, network, or GPU required."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sglang.srt.live_update import bootstrap, recorder
from sglang.srt.live_update.host import (
    Admission,
    HttpWorkerSupervisor,
    LiveUpdateMiddleware,
)
from sglang.srt.live_update.manager import (
    EngineState,
    LiveUpdateManager,
    Phase,
    RankUpdater,
    handle_scheduler_live_update_step,
)
from sglang.srt.live_update.recorder import ProcessRole, Stage, StageRecord
from sglang.srt.live_update.scheduler import LiveUpdateLoopReentry
from sglang.srt.live_update.source_tree import SourceTree
from sglang.srt.live_update.worker import (
    SchedulerAdapter,
    detokenizer_snapshot,
    run_loop,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.mark.skipif(
    sys.version_info < (3, 12), reason="sys.monitoring requires Python 3.12"
)
def test_private_launch_before_srt_import(tmp_path, monkeypatch):
    """Use a tiny package so re-exec tests the real early import without torch."""
    src = Path(bootstrap.__file__).resolve().parents[2]
    pkg = tmp_path / "python" / "sglang"
    target = pkg / "srt" / "live_update"
    target.mkdir(parents=True)
    for name in ("bootstrap.py", "source_tree.py", "recorder.py", "__init__.py"):
        (target / name).write_bytes((src / "srt" / "live_update" / name).read_bytes())
    init = (src / "__init__.py").read_text().split("from sglang.srt.debug_utils")[0]
    (pkg / "__init__.py").write_text(init)
    (pkg / "launch_server.py").write_text(
        "from sglang.srt.live_update import recorder\n"
        "import sys,os\n"
        "from pathlib import Path\n"
        "recorder.bind_process(recorder.ProcessRole.HTTP)\n"
        "assert not recorder._STATE.armed_late\n"
        "assert recorder.finish_warmup()\n"
        "assert sys.argv[1:] == ['--enable-live-update']\n"
        "p=Path(__file__).resolve().parent\n"
        "assert str(p)==os.environ['SGLANG_LIVE_UPDATE_PKG_ROOT']\n"
        "(p/'marker').write_text('copy')\n"
        "print(p)\n"
    )
    (pkg / "marker").write_text("original")
    for name in ("SGLANG_LIVE_UPDATE_PKG_ROOT", "SGLANG_LIVE_UPDATE_RECORD_DIR"):
        monkeypatch.delenv(name, raising=False)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from sglang.srt.live_update.bootstrap import launch_from_copy; launch_from_copy(['--enable-live-update'])",
        ],
        cwd=pkg.parent,
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert not Path(result.stdout.strip()).exists()
    assert (pkg / "marker").read_text() == "original"


def test_http_admission_tracks_streams_and_disconnected_writer():
    async def run():
        gate = Admission(SimpleNamespace(live_update_manager=None, rid_to_state={}))
        running = asyncio.Event()
        release = asyncio.Event()

        async def app(*args):
            running.set()
            await release.wait()

        middleware = LiveUpdateMiddleware(app, gate)
        stream = asyncio.create_task(
            middleware({"type": "http", "path": "/generate"}, None, None)
        )
        await running.wait()
        call = AsyncMock()
        assert (await gate.execute(Phase.COMMIT, call)).error_code == "busy"
        call.assert_not_called()
        release.set()
        await stream
        running.clear()
        release.clear()
        writer = asyncio.create_task(gate.execute(Phase.RESTART, app))
        await running.wait()
        writer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await writer
        assert gate.closed
        response = AsyncMock()
        await middleware({"type": "http", "path": "/generate"}, None, response)
        assert response.await_args_list[0].args[0]["status"] == 503
        release.set()
        await gate.writer
        await asyncio.sleep(0)
        assert not gate.closed
        gate.tokenizer.live_update_manager = SimpleNamespace(
            status=lambda: SimpleNamespace(state=EngineState.UNHEALTHY)
        )
        assert gate.closed
        await middleware({"type": "http", "path": "/live_update"}, None, None)

    asyncio.run(run())


def test_rank_gate_and_loop_reentry():
    from sglang.srt.managers.io_struct import LiveUpdateWorkerReqInput

    adapter = SchedulerAdapter(None)
    command = LiveUpdateWorkerReqInput(tx_id="a", step="quiesce")
    stream = adapter.filter_requests([command, 1, 2, command])
    assert next(stream) is command
    adapter.set_live_update_gate(True)
    assert list(stream) == [command] and adapter.held == [1, 2]
    adapter.set_live_update_gate(False)
    calls = []

    def dispatch(sched):
        calls.append(sched)
        if len(calls) == 1:
            raise LiveUpdateLoopReentry()
        return 42

    assert run_loop(adapter, dispatch) == 42
    assert calls == [adapter, adapter]


def test_transport_round_trip_two_ranks(tmp_path, monkeypatch):
    """Exercise the actual manager, worker dispatcher, msgpack and event loop bridge."""
    import importlib.util

    import msgspec
    from sglang.srt.live_update.plan import Level
    from sglang.srt.managers.io_struct import msgpack_decode, msgpack_encode

    def rec(role, rank, pid, **kw):
        return StageRecord(role=role, rank=rank, pid=pid, coverage_complete=True, **kw)

    parent = rec(ProcessRole.HTTP, 0, os.getpid())
    detok = rec(ProcessRole.DETOKENIZER, 0, 404)
    monkeypatch.setattr(recorder, "serving_snapshot", lambda: parent)
    rel = "srt/layers/sampler.py"
    root = tmp_path / "sglang"
    (root / "srt/layers").mkdir(parents=True)
    old = "def sample(x): return x + 1\n"
    new = old.replace("+ 1", "+ 2")
    (root / rel).write_text(old)
    tree = SourceTree(str(root))
    ranks = []
    aliases = []
    messages = []

    def child(pid):
        return SimpleNamespace(pid=pid, is_alive=lambda: True)

    group = SimpleNamespace(
        scheduler_procs=[child(301), child(302)], detokenizer_procs=[child(404)]
    )
    for rank in range(2):
        pid = 301 + rank
        record = rec(
            ProcessRole.RANK, rank, pid, functions={rel + "::sample": {Stage.SERVE: ()}}
        )
        spec = importlib.util.spec_from_file_location(
            "sglang.srt.layers.sampler", root / rel
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        aliases.append(module.sample)
        scheduler = SimpleNamespace(
            is_fully_idle=lambda: True,
            set_live_update_gate=lambda _: None,
            capture_model_signature=lambda: b"ok",
            verify_model_signature=lambda _: None,
            invalidate_cuda_graph_archive=lambda: None,
            flush_cache=lambda: True,
            request_event_loop_reentry=lambda: None,
        )
        ranks.append(
            RankUpdater(
                rank=rank,
                pid=pid,
                scheduler=scheduler,
                snapshot_fn=lambda r=record: r,
                module_lookup_fn=lambda _, m=module: m,
            )
        )

    def roundtrip(obj):
        return msgpack_decode(msgpack_encode(obj))

    async def communicate(req):
        assert asyncio.get_running_loop() is tokenizer.event_loop
        req = roundtrip(req)
        messages.append(req.step)
        if req.step == "detokenizer_snapshot":
            with monkeypatch.context() as patch:
                patch.setattr(recorder, "serving_snapshot", lambda: detok)
                output = detokenizer_snapshot(req)
        else:
            outputs = [
                handle_scheduler_live_update_step(u, req, tp_rank=i)
                for i, u in enumerate(ranks)
            ]
            output = msgspec.structs.replace(
                outputs[0], replies=[r for o in outputs for r in o.replies]
            )
        return [roundtrip(output)]

    tokenizer = SimpleNamespace(live_update_worker_communicator=communicate)
    supervisor = HttpWorkerSupervisor(
        tokenizer, SimpleNamespace(scheduler_result=group, generation=0), [], None
    )
    manager = LiveUpdateManager(
        source_tree=tree, supervisor=supervisor, allow_live_runtime=True
    )

    async def test():
        tokenizer.event_loop = asyncio.get_running_loop()
        await asyncio.to_thread(supervisor.check_workers, 5)
        base = tree.digest()
        p = await asyncio.to_thread(manager.prepare, base_digest=base, files={rel: new})
        assert p.success and p.tx_id and p.plan.level == Level.RUNTIME, p
        assert [fn(0) for fn in aliases] == [1, 1]
        commit = await asyncio.to_thread(
            manager.commit, tx_id=p.tx_id, base_digest=base
        )
        assert commit.success, commit
        assert [fn(0) for fn in aliases] == [2, 2]
        assert messages[-3:] == ["swap_and_flush", "rebuild_and_verify", "finalize"]
        back = await asyncio.to_thread(manager.rollback, base_digest=commit.tree_digest)
        assert back.success and back.tree_digest == base, back
        assert [fn(0) for fn in aliases] == [1, 1]
        group.scheduler_procs[0] = child(888)
        with pytest.raises(RuntimeError, match="readiness mismatch"):
            await asyncio.to_thread(supervisor.check_workers, 5)

    asyncio.run(test())


def test_parse_cache_is_content_checked_and_candidate_local(tmp_path, monkeypatch):
    from sglang.srt.live_update.plan import _get_tree_index, _TreeIndex

    pkg = tmp_path / "sglang"
    pkg.mkdir()
    (pkg / "a.py").write_text("def first(): return 1\n")
    (pkg / "b.py").write_text("def other(): return 2\n")
    (pkg / "call.py").write_text("from sglang.a import first\n")
    tree = SourceTree(str(pkg))
    base = tree.digest()
    parsed = []
    parse = _TreeIndex._parse_file

    def count(rel, raw):
        parsed.append(rel)
        return parse(rel, raw)

    monkeypatch.setattr(_TreeIndex, "_parse_file", staticmethod(count))
    for target in ("a", "b", "a"):
        name = "first" if target == "a" else "other"
        candidate = tree.stage(
            {"call.py": f"from sglang.{target} import {name}\n"}, base_digest=base
        )
        try:
            index = _get_tree_index(candidate)
            assert index.any_importers[target] == {"call.py"}
            assert not index.any_importers.get("a" if target == "b" else "b")
            assert index.explicit_symbol_importers[(target, name)] == {"call.py"}
            assert tree.digest() == base
        finally:
            candidate.discard_staged()
    assert parsed.count("a.py") == parsed.count("b.py") == 1
    assert parsed.count("call.py") == 3


def test_restart_rejects_broken_module_before_teardown(tmp_path):
    from unittest.mock import Mock

    tree = SourceTree(str(tmp_path))
    base = tree.digest()
    supervisor = Mock()
    manager = LiveUpdateManager(source_tree=tree, supervisor=supervisor)
    reply = manager.restart(
        base_digest=base, files={"srt/layers/bad.py": "def invalid(:\n    return\n"}
    )
    assert not reply.success
    assert manager.status().state == EngineState.SERVING
    assert tree.digest() == base
    supervisor.warm_restart.assert_not_called()


def test_restart_cli_propagates_force_reload():
    from sglang.srt.live_update.__main__ import _build_client_payload, _build_parser

    args = _build_parser().parse_args(
        ["restart", "--target-digest", "current", "--force-reload-weights"]
    )
    assert _build_client_payload(args)["force_reload_weights"] is True


def test_forced_reload_reports_effective_flags(tmp_path):
    from unittest.mock import Mock

    tree = SourceTree(str(tmp_path))
    base = tree.digest()
    supervisor = Mock()
    supervisor.expected_processes.return_value = [(ProcessRole.RANK, 0, 301, 0)]
    supervisor.collect_records.return_value = [
        StageRecord(pid=301, role=ProcessRole.RANK, coverage_complete=True)
    ]
    manager = LiveUpdateManager(source_tree=tree, supervisor=supervisor)
    result = manager.restart(target_digest=base, force_reload_weights=True)
    assert result.success, result
    assert supervisor.warm_restart.call_args.kwargs["reload_weights"] is True
    assert result.plan.reload_weights and result.plan.invalidate_graph_archive


def test_scheduler_event_loops_skip_scheduling_while_live_update_gate_closed():
    """Both normal and overlap loops must skip scheduling and on_idle while live_update_adapter.closed is True."""
    import ast
    from pathlib import Path

    sched_src = (
        Path(__file__).resolve().parents[4]
        / "python/sglang/srt/managers/scheduler.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(sched_src)
    methods = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Scheduler":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in (
                    "event_loop_normal",
                    "event_loop_overlap",
                ):
                    methods[item.name] = item
    assert set(methods) == {"event_loop_normal", "event_loop_overlap"}
    for name, fn in methods.items():
        loops = [n for n in ast.walk(fn) if isinstance(n, ast.While)]
        assert loops, f"{name} missing while loop"
        body_src = [ast.unparse(stmt) for stmt in loops[0].body]
        gated_continues = [
            s
            for s in body_src
            if "lu_adapter.closed" in s and "continue" in s
        ]
        assert len(gated_continues) >= 2, (
            f"{name} must guard both top-of-loop and post-ingest scheduling when gated"
        )


def test_bootstrap_avoids_network_tmpdir_for_isolated_copy(tmp_path, monkeypatch):
    nfs_dir = tmp_path / "nfs_tmp"
    local_dir = tmp_path / "local_tmp"
    nfs_dir.mkdir()
    local_dir.mkdir()
    mounts = tmp_path / "proc_mounts"
    mounts.write_text(
        f"overlay / overlay rw 0 0\n"
        f"10.0.0.1:/export {nfs_dir.resolve()} nfs4 rw 0 0\n"
        f"/dev/nvme0n1 {local_dir.resolve()} ext4 rw 0 0\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TMPDIR", str(nfs_dir))
    monkeypatch.setattr(bootstrap.tempfile, "tempdir", None)
    monkeypatch.setattr(bootstrap, "_LOCAL_FALLBACKS", (str(local_dir),))
    chosen = bootstrap._select_work_parent(mounts_path=str(mounts))
    assert chosen == local_dir.resolve()
    assert os.environ["TMPDIR"] == str(nfs_dir)

    # Local TMPDIR stays unchanged.
    monkeypatch.setenv("TMPDIR", str(local_dir))
    monkeypatch.setattr(bootstrap.tempfile, "tempdir", None)
    assert bootstrap._select_work_parent(mounts_path=str(mounts)) == local_dir.resolve()

    # noexec fallback must be rejected so CUDA JIT .so artifacts can be loaded.
    st_noexec = getattr(os, "ST_NOEXEC", 0)
    if st_noexec:
        monkeypatch.setenv("TMPDIR", str(nfs_dir))
        monkeypatch.setattr(bootstrap.tempfile, "tempdir", None)
        monkeypatch.setattr(
            bootstrap.os, "statvfs", lambda _p: SimpleNamespace(f_flag=st_noexec)
        )
        assert bootstrap._select_work_parent(mounts_path=str(mounts)) == nfs_dir.resolve()


def test_validate_isolated_env_stays_stable_when_disk_space_drops(tmp_path, monkeypatch):
    nfs_dir = tmp_path / "nfs_tmp"
    local_dir = tmp_path / "local_tmp"
    nfs_dir.mkdir()
    local_dir.mkdir()
    work = local_dir / "sglang-live-test"
    work.mkdir(mode=0o700)
    root = work / "sglang"
    root.mkdir()
    records = work / "records"
    records.mkdir()
    monkeypatch.setenv("TMPDIR", str(nfs_dir))
    monkeypatch.setattr(bootstrap.tempfile, "tempdir", None)
    monkeypatch.setattr(bootstrap, "_LOCAL_FALLBACKS", (str(local_dir),))
    monkeypatch.setenv(bootstrap._ROOT, str(root.resolve()))
    monkeypatch.setenv(bootstrap._RECORDS, str(records.resolve()))
    # Even if free space drops to 0 after copying sglang, validation must still succeed.
    monkeypatch.setattr(
        bootstrap.shutil, "disk_usage", lambda _p: SimpleNamespace(free=0)
    )
    assert bootstrap._validate_isolated_env(root.resolve()) == work.resolve()


def test_sigquit_ignored_only_during_live_update_teardown(monkeypatch):
    from sglang.srt.managers import tokenizer_manager as tm_mod

    killed: list[int] = []
    dumped: list[bool] = []
    fake_tm = SimpleNamespace(
        _live_update_teardown_active=True,
        _subprocess_watchdog=None,
        dump_requests_before_crash=lambda: dumped.append(True),
    )
    monkeypatch.setattr(tm_mod, "kill_process_tree", lambda pid: killed.append(pid))
    handler = tm_mod.SignalHandler(fake_tm)
    handler.running_phase_sigquit_handler()
    assert not killed and not dumped
    fake_tm._live_update_teardown_active = False
    handler.running_phase_sigquit_handler()
    assert len(killed) == 1 and dumped == [True]


def test_sigquit_queued_on_event_loop_drained_before_clearing_guard(monkeypatch):
    import signal
    import threading
    from sglang.srt.managers import tokenizer_manager as tm_mod

    killed: list[int] = []
    dumped: list[bool] = []
    monkeypatch.setattr(tm_mod, "kill_process_tree", lambda pid: killed.append(pid))

    async def _run():
        loop = asyncio.get_running_loop()
        fake_tm = SimpleNamespace(
            event_loop=loop,
            _live_update_teardown_active=False,
            _subprocess_watchdog=None,
            dump_requests_before_crash=lambda: dumped.append(True),
        )
        handler = tm_mod.SignalHandler(fake_tm)
        loop.add_signal_handler(signal.SIGQUIT, handler.running_phase_sigquit_handler)
        try:
            def _worker_teardown():
                fake_tm._live_update_teardown_active = True
                os.kill(os.getpid(), signal.SIGQUIT)
                async def _drain():
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                asyncio.run_coroutine_threadsafe(_drain(), loop).result(timeout=2.0)
                fake_tm._live_update_teardown_active = False

            t = threading.Thread(target=_worker_teardown)
            t.start()
            await asyncio.to_thread(t.join)
            await asyncio.sleep(0)
            assert not killed and not dumped
            assert fake_tm._live_update_teardown_active is False
        finally:
            loop.remove_signal_handler(signal.SIGQUIT)

    asyncio.run(_run())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
