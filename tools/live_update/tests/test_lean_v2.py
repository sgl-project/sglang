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
    swap,
)
from sglang_live_update.kernels import TritonKernelAdapter
from sglang_live_update.plan import FileChange, Level
from sglang_live_update.recorder import ProcessRole, Stage, StageRecord
from sglang_live_update.source_tree import SourceTree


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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
