"""Check the authorization boundary between preview and graph recapture."""

import msgspec
import pytest
from sglang_live_update.plan import FileChange, plan
from sglang_live_update.records import StageRecord
from sglang_live_update.stage_defaults import default_stage, unobserved_stage

from sglang.srt.live_update.lifecycle import API_VERSION, Level, ProcessRole, Stage

PATH = "srt/models/example.py"
KEY = f"{PATH}::Model.forward"
OLD = "class Model:\n    def forward(self, x):\n        return x + 1\n"
EDIT = FileChange(path=PATH, old=OLD, new=OLD.replace("+ 1", "+ 2"))
RANK = ProcessRole.RANK
RECORD = StageRecord(
    role=RANK,
    pid=123,
    base_digest="base",
    capability_epoch="epoch",
    api_version=API_VERSION,
    coverage_complete=True,
    loaded_files=(PATH,),
    functions={KEY: {Stage.FWD: ("run",), Stage.GRAPHS: ("capture",)}},
)
ROSTER = [(RANK, 0, 123, 0)]


def preview(changes=(EDIT,), records=(RECORD,), **options):
    options.setdefault("expected_processes", ROSTER)
    options.setdefault("backend_certified", True)
    options.setdefault("base_digest", "base")
    options.setdefault("capability_epoch", "epoch")
    return plan(changes, records, **options)


def assert_refused(result):
    assert not result.live_eligible
    assert result.refused and result.diagnostics
    assert not result.rerun and not result.target_roles and not result.role_files
    assert not result.worker_restart and not result.full_restart
    assert not result.reload_weights and not result.reenter_event_loop
    assert not result.rebuild_graphs and not result.rebuild_backends
    assert result.fallback_level is None


@pytest.mark.parametrize(
    "stages", [{Stage.FWD: ()}, {Stage.GRAPHS: ()}, RECORD.functions[KEY]]
)
def test_rank_body_edit_recaptures_graphs(stages):
    record = msgspec.structs.replace(RECORD, functions={KEY: stages})
    result = preview(records=[record])
    assert result.live_eligible and not result.refused
    assert result.level == Level.MODEL_FORWARD
    assert result.rerun == (Stage.GRAPHS,)
    assert result.rebuild_graphs and result.invalidate_graph_archive
    assert not result.rebuild_backends and not result.reenter_event_loop
    assert result.target_roles == (RANK,)
    assert result.role_files == {RANK: (PATH,)}
    assert result.semantic_files == (PATH,)
    (function,) = result.functions
    assert function.function == KEY and function.stages == stages
    assert function.swappable and function.inferred_stage is None


@pytest.mark.parametrize(
    "stage", [Stage.CONSTRUCT, Stage.WEIGHTS, Stage.BACKENDS, Stage.SERVE]
)
def test_mixed_use_cannot_be_authorized_by_runtime_permission(stage):
    record = msgspec.structs.replace(
        RECORD, functions={KEY: {stage: (), Stage.FWD: ()}}
    )
    result = preview(records=[record], allow_live_runtime=True)
    assert_refused(result)
    assert not result.functions[0].swappable


def test_nested_startup_use_blocks_replacement_of_the_enclosing_body():
    functions = {**RECORD.functions, f"{KEY}.<locals>.helper": {Stage.BOOT: ()}}
    assert_refused(
        preview(records=[msgspec.structs.replace(RECORD, functions=functions)])
    )


def test_defaults_explain_unobserved_edits_without_authorizing_them():
    path = "srt/layers/quantization/example.py"
    assert default_stage("srt/layers/sampler.py") == Stage.SERVE
    assert default_stage(path) == Stage.WEIGHTS
    assert unobserved_stage(path, "Quant.apply") == Stage.FWD
    assert unobserved_stage(PATH, "Model.__init__") == Stage.BOOT
    assert default_stage("unclassified.py") is None
    result = preview(
        records=[msgspec.structs.replace(RECORD, functions={})], infer_dormant=True
    )
    assert_refused(result)
    assert result.functions[0].inferred_stage == Stage.FWD
    assert not result.functions[0].stages


@pytest.mark.parametrize(
    "fields",
    [
        {"base_digest": "other"},
        {"capability_epoch": "previous"},
        {"api_version": API_VERSION - 1},
        {"coverage_complete": False},
        {"coverage_gap": True},
        {"monitoring_gap": True},
        {"missing": (Stage.GRAPHS,)},
        {"pid": 456},
        {"generation": 1},
        {"role": ProcessRole.HTTP},
        {"rank": 1},
    ],
)
def test_only_current_complete_process_evidence_is_usable(fields):
    result = preview(records=[msgspec.structs.replace(RECORD, **fields)])
    assert_refused(result)
    assert result.stale


def test_missing_duplicate_and_extra_processes():
    http = msgspec.structs.replace(RECORD, role=ProcessRole.HTTP, pid=456)
    for records in ([], [RECORD, RECORD], [RECORD, http]):
        assert_refused(preview(records=records))
    assert_refused(preview(expected_processes=ROSTER * 2))


@pytest.mark.parametrize("field", ["registered", "code_as_data", "pinned"])
def test_retained_binding_blocks_swap(field):
    record = msgspec.structs.replace(RECORD, **{field: (KEY,)})
    assert_refused(preview(records=[record]))


@pytest.mark.parametrize(
    "new",
    [
        "import math\n" + EDIT.new,
        "SCALE = 2\n" + EDIT.new,
        EDIT.new + "\ndef helper(): return 1\n",
        EDIT.new.replace("self, x", "self, x=2"),
        "invalid !",
        None,
    ],
)
def test_body_change_cannot_hide_unsupported_bindings(new):
    assert_refused(preview([FileChange(path=PATH, old=OLD, new=new)]))


def test_batch_never_releases_partial_or_broader_actions():
    unseen = msgspec.structs.replace(EDIT, path="srt/models/other.py")
    assert_refused(preview([EDIT, unseen]))
    assert_refused(preview([EDIT, EDIT]))
    assert_refused(preview(backend_certified=False))
    assert_refused(preview(weight_changed=True))
    assert preview(base_digest=None).stale
    assert preview(capability_epoch=None).stale
    assert preview(base_digest="unverified").stale
    assert preview(capability_epoch="outdated").stale


def test_triton_requires_matching_owner_and_observation():
    path = "kernels/ops/example.py"
    old = "import triton\n@triton.jit\ndef add(x):\n    return x + 1\n"
    edit = FileChange(path=path, old=old, new=old.replace("+ 1", "+ 2"))
    record = msgspec.structs.replace(
        RECORD, loaded_files=(path,), functions={f"{path}::add": {Stage.GRAPHS: ()}}
    )

    class Triton:
        family = "triton.jit"

        def owns(self, candidate):
            return candidate == path

    assert_refused(preview([edit], [record]))
    unseen = msgspec.structs.replace(record, functions={}, loaded_kernels=("add",))
    assert_refused(preview([edit], [unseen], kernels=[Triton()]))
    wrong_path = msgspec.structs.replace(edit, path=PATH)
    observed = msgspec.structs.replace(
        RECORD, functions={f"{PATH}::add": {Stage.FWD: ()}}
    )
    assert_refused(preview([wrong_path], [observed], kernels=[Triton()]))
    result = preview([edit], [record], kernels=[Triton()])
    assert result.live_eligible and result.rebuild_graphs
    assert result.kernel_paths == (path,)
    assert result.kernel_targets == (f"{path}::add",)
    assert result.kernel_families == ((path, "triton.jit"),)
    assert result.role_files == {RANK: (path,)}
    assert not result.functions
