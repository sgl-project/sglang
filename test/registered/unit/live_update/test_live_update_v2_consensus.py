from __future__ import annotations

import concurrent.futures
import functools
from pathlib import Path
import sys
import tempfile
import types

import pytest

from sglang.srt.live_update import differ, kernels, plan, recorder, stages, swap
from sglang.srt.live_update.plan import FileChange, Level
from sglang.srt.live_update.recorder import ProcessRole, Stage, StageRecord
from sglang.srt.live_update.source_tree import SourceTree
from sglang.srt.live_update.warm_restart import (
    WarmRestartCoordinator,
    WarmRestartHandles,
    WeightCacheGenerationTracker,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def test_differ_refuses_dict_cache_writer_only() -> None:
    s1 = (
        "_TABLE_CACHE = {}\n"
        "def _build_entry(k):\n"
        "    return k + 1\n"
        "def get_entry(k):\n"
        "    if k not in _TABLE_CACHE:\n"
        "        _TABLE_CACHE[k] = _build_entry(k)\n"
        "    return _TABLE_CACHE[k]\n"
        "def unrelated_fwd(x):\n"
        "    return x * 2\n"
    )
    # Editing `_build_entry` (called by cache writer `get_entry`) MUST be refused!
    s2_cache = s1.replace("return k + 1", "return k + 2")
    fd_c = differ.diff_source(s1, s2_cache)
    assert any("writes_dict_cache" in r for r in fd_c.refused), fd_c

    # Editing `unrelated_fwd` in the same file MUST stay swappable!
    s2_ok = s1.replace("return x * 2", "return x * 3")
    fd_ok = differ.diff_source(s1, s2_ok)
    assert not fd_ok.refused and fd_ok.changed == ("unrelated_fwd",), fd_ok


def test_swap_nested_class_and_zero_match_refusal() -> None:
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "nested_m.py"
        s1 = (
            "class MambaPool:\n"
            "    class State:\n"
            "        def at_layer_idx(self, i):\n"
            "            return i + 1\n"
        )
        s2 = s1.replace("return i + 1", "return i + 10")
        m = types.ModuleType("nested_m")
        m.__file__ = str(fp)
        sys.modules["nested_m"] = m
        exec(compile(s1, str(fp), "exec", dont_inherit=True), m.__dict__)
        st = m.MambaPool.State()
        assert st.at_layer_idx(2) == 3

        rep = swap.apply(module=m, old_src=s1, new_src=s2)
        assert st.at_layer_idx(2) == 12
        swap.verify(module=m, expected_src=s2)
        swap.rollback(rep)
        assert st.at_layer_idx(2) == 3

        # If nested class attribute is deleted so 0 live matches exist, apply() MUST refuse!
        delattr(m.MambaPool, "State")
        with pytest.raises(swap.Refused, match="zero live matches"):
            swap.apply(module=m, old_src=s1, new_src=s2)
        sys.modules.pop("nested_m", None)


def test_stages_clear_sglang_lru_caches() -> None:
    mod_name = "sglang.srt._ut_lru_cache_probe"
    m = types.ModuleType(mod_name)
    calls = [0]

    @functools.lru_cache(maxsize=16)
    def get_cfg(k: int) -> int:
        calls[0] += 1
        return k * 10

    m.get_cfg = get_cfg  # type: ignore[attr-defined]
    sys.modules[mod_name] = m
    try:
        assert m.get_cfg(3) == 30 and calls[0] == 1
        assert m.get_cfg(3) == 30 and calls[0] == 1
        cleared = stages.clear_sglang_lru_caches()
        assert cleared >= 1
        assert m.get_cfg(3) == 30 and calls[0] == 2
    finally:
        sys.modules.pop(mod_name, None)


def test_plan_strict_observed_only_and_guards() -> None:
    with tempfile.TemporaryDirectory() as td:
        pkg = Path(td) / "sglang"
        (pkg / "srt" / "layers").mkdir(parents=True)
        (pkg / "srt" / "sampling").mkdir(parents=True)
        (pkg / "srt" / "dllm" / "algorithm").mkdir(parents=True)
        (pkg / "srt" / "entrypoints").mkdir(parents=True)
        (pkg / "kernels" / "ops" / "quantization").mkdir(parents=True)
        (pkg / "srt" / "layers" / "sampler.py").write_text(
            "def sample(x): return x + 1\n"
        )
        (pkg / "srt" / "sampling" / "stop_regex.py").write_text(
            "def _check_cost(s): return len(s)\n"
        )
        (pkg / "srt" / "entrypoints" / "http_server.py").write_text(
            'def route():\n    """v1"""\n    return 1\n'
        )
        (pkg / "kernels" / "ops" / "quantization" / "fp8_kernel.py").write_text(
            "import triton\n@triton.jit\ndef _block_quant_fp8_kernel(x): return x + 1\n"
        )
        st = SourceTree(str(pkg))
        rank_rec = StageRecord(
            pid=2,
            role=ProcessRole.RANK,
            rank=0,
            coverage_complete=True,
            functions={
                "srt/model_loader/loader.py::DefaultModelLoader.load_model": {
                    Stage.WEIGHTS: ()
                },
                "srt/layers/sampler.py::sample": {Stage.SERVE: ()},
            },
            loaded_files=("srt/layers/sampler.py", "srt/sampling/stop_regex.py"),
        )
        http_rec = StageRecord(
            pid=1,
            role=ProcessRole.HTTP,
            rank=0,
            coverage_complete=True,
            loaded_files=(
                "srt/layers/sampler.py",
                "srt/sampling/stop_regex.py",
                "srt/entrypoints/http_server.py",
            ),
        )
        recs = [http_rec, rank_rec]

        # 1. Observed SERVE function -> RUNTIME (Stage B)
        p_rt = plan.plan(
            changes=[
                FileChange(
                    path="srt/layers/sampler.py",
                    old="def sample(x): return x + 1\n",
                    new="def sample(x): return x + 2\n",
                )
            ],
            records=recs,
            source_tree=st,
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert p_rt.level == Level.RUNTIME and not p_rt.reload_weights

        # 2. Unobserved cold function in shared HTTP module `stop_regex.py` -> FULL_RESTART
        p_http = plan.plan(
            changes=[
                FileChange(
                    path="srt/sampling/stop_regex.py",
                    old="def _check_cost(s): return len(s)\n",
                    new="def _check_cost(s): return len(s) + 1\n",
                )
            ],
            records=recs,
            source_tree=st,
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert p_http.level == Level.FULL_RESTART

        # 3. Route docstring in entrypoints -> FULL_RESTART (OpenAPI metadata)
        p_doc = plan.plan(
            changes=[
                FileChange(
                    path="srt/entrypoints/http_server.py",
                    old='def route():\n    """v1"""\n    return 1\n',
                    new='def route():\n    """v2"""\n    return 1\n',
                )
            ],
            records=recs,
            source_tree=st,
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert p_doc.level == Level.FULL_RESTART

        # 4. Quantization Triton kernel -> WEIGHT (reload_weights=True)
        p_q = plan.plan(
            changes=[
                FileChange(
                    path="kernels/ops/quantization/fp8_kernel.py",
                    old="import triton\n@triton.jit\ndef _block_quant_fp8_kernel(x): return x + 1\n",
                    new="import triton\n@triton.jit\ndef _block_quant_fp8_kernel(x): return x + 2\n",
                )
            ],
            records=recs,
            source_tree=st,
            kernels=(kernels.TritonKernelAdapter(),),
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert p_q.level == Level.WEIGHT and p_q.reload_weights is True

        # 5. Newly added worker .py file -> WARM_RESTART (never SWAP_ONLY!)
        p_nf = plan.plan(
            changes=[
                FileChange(
                    path="srt/dllm/algorithm/new_algo.py",
                    old=None,
                    new="class NewAlgo:\n    pass\n",
                )
            ],
            records=recs,
            source_tree=st,
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert p_nf.level == Level.WARM_RESTART


def test_warm_restart_refreshes_daemon_rebuilds_handlers_and_bumps_gen_before_spawn() -> (
    None
):
    events: list[tuple[str, object]] = []
    from types import SimpleNamespace

    class FakeWD:
        def start(self) -> None:
            events.append(("wd_start", True))

        def stop(self) -> None:
            events.append(("wd_stop", True))

    handles = WarmRestartHandles(
        server_args=SimpleNamespace(tp_size=1),
        init_tokenizer_manager_fn=lambda s, p: (
            SimpleNamespace(server_status="Starting", max_req_input_len=0),
            SimpleNamespace(),
        ),
        run_scheduler_process_fn=lambda *a: None,
        run_detokenizer_process_fn=lambda *a: None,
        scheduler_result=SimpleNamespace(all_child_pids=[111], scheduler_procs=[]),
        watchdog=FakeWD(),
        weight_tracker=WeightCacheGenerationTracker(active_weight_digest="w1"),
    )

    def _launch_sched(s, p, fn):
        events.append(("spawn_gen_env", os.environ.get("SGLANG_LIVE_UPDATE_GEN")))
        return SimpleNamespace(
            all_child_pids=[222],
            scheduler_infos=[{"max_req_input_len": 4096}],
            wait_for_ready=lambda: None,
        ), [SimpleNamespace(pid=222)]

    import os

    coord = WarmRestartCoordinator(
        handles,
        port_args_factory=lambda s: SimpleNamespace(),
        launch_schedulers_fn=_launch_sched,
        launch_detokenizers_fn=lambda **kw: ([], []),
        watchdog_factory=lambda p, n: FakeWD(),
        set_global_state_fn=lambda tm, tpl, info: events.append(
            ("set_global_state", tm.server_status)
        ),
        server_up_status="Up",
        refresh_weight_daemon_fn=lambda wd, wg: events.append(
            ("refresh_daemon", (wd, wg))
        ),
        rebuild_http_handlers_fn=lambda tm, tpl: events.append(
            ("rebuild_http_handlers", tm.server_status)
        ),
        kill_fn=lambda pid, sig: None,
    )
    res = coord.warm_restart(
        tree_digest="t2",
        weight_digest="w2",
        forward_digest="f2",
        reload_weights=True,
        invalidate_graph_archive=True,
    )
    assert res["generation"] == 1
    assert res["reused_weight_cache"] is False
    assert ("refresh_daemon", ("w2", 1)) in events
    assert ("spawn_gen_env", "1") in events
    idx_rebuild = next(
        i for i, e in enumerate(events) if e[0] == "rebuild_http_handlers"
    )
    idx_publish = next(i for i, e in enumerate(events) if e[0] == "set_global_state")
    assert idx_rebuild < idx_publish


def test_recorder_finish_warmup_nested_stage_and_threadpool_propagation() -> None:
    prev_state = recorder._STATE
    try:
        recorder._STATE = None
        with tempfile.TemporaryDirectory() as td:
            recorder.arm(td)
            st = recorder._STATE
            assert st is not None and st.general_armed is True
            # Simulate nested WEIGHTS -> CONSTRUCT and ThreadPoolExecutor task submission
            st.thread_stack().append(Stage.WEIGHTS)
            st.thread_stack().append(Stage.CONSTRUCT)
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(lambda: list(st.thread_stack()))
                child_stack = fut.result()
            assert Stage.WEIGHTS in child_stack and Stage.CONSTRUCT in child_stack
            st.thread_stack().pop()
            st.thread_stack().pop()
            # finish_warmup seals coverage_complete without disarming!
            st.armed_late = False
            st.role = ProcessRole.HTTP
            ok = recorder.finish_warmup()
            assert ok is True and st.general_armed is True and st.tool_id is not None
            # Explicit disarm & resume preserves same state object!
            recorder.disarm()
            assert st.general_armed is False and st.tool_id is None
            recorder.arm(td)
            assert (
                recorder._STATE is st
                and st.general_armed is True
                and st.tool_id is not None
            )
            recorder.disarm()
    finally:
        recorder._STATE = prev_state


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
