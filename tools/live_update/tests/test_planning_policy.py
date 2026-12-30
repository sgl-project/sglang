"""Live Update planning policy tests for multi-role routing and safety boundaries."""

import sys

import pytest
from sglang_live_update.plan import (
    FileChange,
    Level,
    evaluate_apply_policy,
    plan,
)
from sglang_live_update.recorder import ProcessRole, Stage, StageRecord

SAMPLER = "srt/layers/sampler.py"
HTTP_MOD = "srt/managers/tokenizer_manager.py"
DETOK_MOD = "srt/managers/detokenizer_manager.py"
MODEL_MOD = "srt/models/example.py"
FLAGS = {"backend_certified": True, "allow_live_runtime": True}
BODY = "class Sampler:\n    def forward(self, x):\n        return x + 1\n"


def _rec(role, path, stages=None, pid=1, rank=0, **kw):
    return StageRecord(
        role=role,
        pid=pid,
        rank=rank,
        coverage_complete=True,
        loaded_files=(path,),
        functions={
            path + "::" + k: dict.fromkeys(v, ()) for k, v in (stages or {}).items()
        },
        **kw,
    )


def test_role_isolation_routes_http_detokenizer_and_rank_independently():
    http_src = "def handle(x):\n    return x + 1\n"
    http_rec = _rec(ProcessRole.HTTP, HTTP_MOD, {"handle": (Stage.SERVE,)}, pid=10)
    rank_rec = _rec(
        ProcessRole.RANK, SAMPLER, {"Sampler.forward": (Stage.SERVE,)}, pid=20
    )
    p = plan(
        [FileChange(path=HTTP_MOD, old=http_src, new=http_src.replace("+ 1", "+ 2"))],
        [http_rec, rank_rec],
        **FLAGS,
    )
    assert p.live_eligible and p.level == Level.RUNTIME
    assert p.target_roles == (ProcessRole.HTTP,)
    assert ProcessRole.RANK not in p.role_files

    detok_rec = _rec(
        ProcessRole.DETOKENIZER, DETOK_MOD, {"handle": (Stage.SERVE,)}, pid=30
    )
    p2 = plan(
        [FileChange(path=DETOK_MOD, old=http_src, new=http_src.replace("+ 1", "+ 2"))],
        [http_rec, detok_rec, rank_rec],
        **FLAGS,
    )
    assert p2.live_eligible and p2.target_roles == (ProcessRole.DETOKENIZER,)


def test_graph_stage_requires_model_forward_and_backend_certification():
    rank_rec = _rec(
        ProcessRole.RANK, MODEL_MOD, {"Model.forward": (Stage.GRAPHS,)}, pid=20
    )
    old = "class Model:\n    def forward(self, x):\n        return x + 1\n"
    chg = [FileChange(path=MODEL_MOD, old=old, new=old.replace("+ 1", "+ 2"))]
    certified = plan(chg, [rank_rec], backend_certified=True, allow_live_runtime=True)
    assert certified.live_eligible and certified.level == Level.MODEL_FORWARD
    assert certified.rebuild_graphs and Stage.GRAPHS in certified.rerun

    uncertified = plan(
        chg, [rank_rec], backend_certified=False, allow_live_runtime=True
    )
    assert not uncertified.live_eligible and uncertified.worker_restart


def test_worker_load_stage_blocks_swap_without_requesting_snapshot_refresh():
    rank_rec = _rec(
        ProcessRole.RANK, MODEL_MOD, {"Model.load_weights": (Stage.WEIGHTS,)}, pid=20
    )
    old = "class Model:\n    def load_weights(self, w):\n        return w\n"
    p = plan(
        [
            FileChange(
                path=MODEL_MOD, old=old, new=old.replace("return w", "return w * 2")
            )
        ],
        [rank_rec],
        **FLAGS,
    )
    assert p.level == Level.WARM_RESTART and not p.reload_weights
    assert not p.live_eligible and not p.functions[0].swappable
    assert {d.code for d in p.diagnostics} == {"LU_STARTUP_ONLY"}
    assert p.rewrite_limit == 0
    assert evaluate_apply_policy(p, allow_fallback=True).action == "restart"


@pytest.mark.parametrize("refresh", [False, True])
def test_startup_only_and_framework_self_force_external_restart(refresh):
    rank_rec = _rec(ProcessRole.RANK, "srt/server_args.py", pid=20)
    old = "def parse():\n    return 1\n"
    p = plan(
        [FileChange(path="srt/server_args.py", old=old, new=old.replace("1", "2"))],
        [rank_rec],
        weight_changed=refresh,
        **FLAGS,
    )
    assert p.full_restart and not p.live_eligible and p.reload_weights is refresh
    assert evaluate_apply_policy(p, allow_fallback=True).action == "external_cold_start"


def test_comments_only_change_is_swap_only():
    rank_rec = _rec(
        ProcessRole.RANK, SAMPLER, {"Sampler.forward": (Stage.SERVE,)}, pid=20
    )
    p = plan(
        [FileChange(path=SAMPLER, old=BODY, new="# comment\n" + BODY)],
        [rank_rec],
        **FLAGS,
    )
    assert p.live_eligible and p.level == Level.SWAP_ONLY


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))


@pytest.mark.parametrize("text_only", [False, None, True])
def test_processor_pool_guard_is_separate_from_python_safety(text_only):
    path = "srt/multimodal/processors/example.py"
    old = "def prepare(x):\n    return x\n"
    records = [
        _rec(ProcessRole.HTTP, path),
        _rec(ProcessRole.RANK, path, {"prepare": (Stage.SERVE,)}, pid=2),
    ]

    def check(new, recs=records):
        change = FileChange(path=path, old=old, new=new)
        return plan([change], recs, text_only=text_only, **FLAGS)

    body = old.replace("return x", "return x + 1")
    update = check(body)
    if text_only:
        assert update.live_eligible and update.level == Level.RUNTIME
        assert set(update.target_roles) == {ProcessRole.HTTP, ProcessRole.RANK}
    else:
        assert update.full_restart
    assert check(old.replace("(x)", "(x, y)")).full_restart
    boot = _rec(ProcessRole.HTTP, path, {"prepare": (Stage.BOOT,)})
    assert check(body, [boot, records[1]]).full_restart
    gap = StageRecord(role=ProcessRole.HTTP, pid=1, loaded_files=(path,))
    assert check(body, [gap, records[1]]).full_restart


@pytest.mark.parametrize(
    "path", ["srt/managers/mm_utils.py", "srt/multimodal/transport/common.py"]
)
def test_text_only_keeps_shared_multimodal_boundaries(path):
    old = "def copy_data(buf):\n    return buf\n"
    result = plan(
        [
            FileChange(
                path=path, old=old, new=old.replace("return buf", "return buf[:]")
            )
        ],
        [_rec(ProcessRole.RANK, path)],
        text_only=True,
        **FLAGS,
    )
    assert result.full_restart


def test_worker_changes_follow_loaded_roles_even_after_late_import():
    path = "srt/managers/scheduler_components/example.py"
    change = FileChange(
        path=path, old=BODY, new=BODY.replace("(self, x)", "(self, x, y)")
    )
    rank = _rec(ProcessRole.RANK, path, pid=2)
    worker_only = plan([change], [rank, _rec(ProcessRole.HTTP, HTTP_MOD)], **FLAGS)
    assert worker_only.level == Level.WARM_RESTART
    assert plan([change], [rank, _rec(ProcessRole.HTTP, path)], **FLAGS).full_restart


def test_stage_precedence_for_new_and_unobserved_helpers(monkeypatch):
    from sglang_live_update.contracts import STAGE_DEFAULTS

    path = "srt/models/trial/_scores.py"
    body = "def scores(x): return x + 1"
    new = FileChange(path=path, old=None, new=body)
    records = [_rec(ProcessRole.RANK, MODEL_MOD)]
    assert plan([new], records, **FLAGS).level == Level.MODEL_FORWARD
    monkeypatch.setitem(STAGE_DEFAULTS, "srt/models/trial/", Stage.SERVE)
    assert plan([new], records, **FLAGS).level == Level.RUNTIME
    monkeypatch.setitem(STAGE_DEFAULTS, path, Stage.BACKENDS)
    assert plan([new], records, **FLAGS).rerun == (Stage.BACKENDS, Stage.GRAPHS)
    change = FileChange(path=path, old=body, new=body.replace("1", "2"))
    seen = _rec(ProcessRole.RANK, path, {"scores": (Stage.SERVE,)})
    p = plan([change], [seen], **FLAGS)
    assert p.level == Level.RUNTIME and p.functions[0].inferred_stage is None
    setup = _rec(ProcessRole.RANK, path, {"scores": (Stage.CONSTRUCT,)})
    assert plan([change], [setup], **FLAGS).worker_restart
