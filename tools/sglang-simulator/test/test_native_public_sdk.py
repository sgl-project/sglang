"""Frozen CPU source contracts and synthetic leaves, never timing admission."""

import copy
import functools
import gzip
import hashlib
import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from msgspec.structs import replace
from sglang_simulator.simulation.sglang.dspark import (
    CommittedHistory,
    DSparkGroup,
    DSparkRequest,
    DSparkSession,
    DSparkStep,
    DSparkTopology,
)
from sglang_simulator.simulation.sglang.dspark_reference import ReferenceCPUView
from sglang_simulator.time_predictor.base import PredictorError
from sglang_simulator.time_predictor.simopus_native import SimOpusNativeCostAdapter


@functools.cache
def names_run():
    """Transitional: whether the installed SimOpus has a case name the run of its set-up.

    Such a case carries the runtime document of that run. Removed with that path, by the
    next push to this pull request. Asked once, before the fixture replaces the loader.
    """
    from simopus import sdk

    return (
        "native_segment_profile_id"
        in inspect.signature(sdk.load_native_segment_assets).parameters
    )


@pytest.fixture(params=[2, 4])
def public_adapter(request, monkeypatch):
    require_sdk = os.getenv("SGLANG_SIMULATOR_REQUIRE_SIMOPUS_SDK", "0")
    if require_sdk not in ("0", "1"):
        pytest.fail("SGLANG_SIMULATOR_REQUIRE_SIMOPUS_SDK must be 0 or 1")
    if require_sdk == "1":
        # Integration validation must fail, rather than skip, without its SDK.
        from importlib import import_module

        import_module("simopus.sdk")
    else:
        pytest.importorskip(
            "simopus.sdk",
            reason="install the current SimOpus SDK for native public integration controls",
        )
    from simopus import sdk
    from simopus.sdk import DatabaseMode, DatabaseProvenance, DecodeExecutionProfile

    if not names_run():
        # The callers below still name a run; this SDK takes the TP size in its place.
        load = sdk.load_native_segment_assets
        monkeypatch.setattr(
            sdk,
            "load_native_segment_assets",
            lambda database, *, native_segment_profile_id=None, tp_size=request.param, **options: (
                load(database, tp_size=tp_size, **options)
            ),
        )
    root = (
        Path(__file__).parent / "fixtures/simopus-native-source" / f"tp{request.param}"
    )
    fixture = json.loads((root / "fixture.json").read_text())
    database = NS(
        system="mi355x",
        system_spec=NS(gpu_sku="mi355x"),
        default_mode=DatabaseMode.SILICON,
        stack_meta=fixture["stack_meta"],
        cache_key=lambda: ("CPU-source-fixture", request.param),
    )
    monkeypatch.setattr(
        DatabaseProvenance,
        "from_database",
        lambda db: DatabaseProvenance(
            "mi355x",
            "framework",
            "sglang",
            "0.5.22",
            "SILICON",
            None,
            "CPU-only",
            None,
            "0" * 64,
        ),
    )
    options = {
        "execution_profile": DecodeExecutionProfile.from_dict(
            fixture["capture_profile"]
        ),
        "native_segment_profile_id": Path(fixture["profile"]["path"]).stem.rsplit(
            "-", 1
        )[-1],
        "source_binding": dict(
            root=str(root.resolve()),
            **{k: fixture[k] for k in ("profile", "cohort", "stack")},
        ),
    }
    adapter = SimOpusNativeCostAdapter.from_sdk(
        database, "deepseek-ai/DeepSeek-V4.1-Flash", **options
    )
    return adapter, database, options


def step_for(adapter, mode="DECODE", batch=2):
    from simopus.sdk import SAMPLING_FIELDS

    recipe = dict.fromkeys(SAMPLING_FIELDS)
    recipe.update(
        is_normalized=True,
        max_new_tokens=20,
        ignore_eos=True,
        temperature=1.0,
        top_k=1073741824,
    )
    requests = tuple(
        DSparkRequest(
            str(i),
            8192 + i if mode == "DECODE" else 7680 + i,
            6 if mode == "DECODE" else 512,
            8064 if mode == "DECODE" else 7680 + i,
            8192 + i if mode == "DECODE" else 7680 + i,
            1 if mode == "DECODE" else 0,
            20,
            json.dumps(recipe, sort_keys=True, separators=(",", ":")),
        )
        for i in range(batch)
    )
    group = DSparkGroup(
        0,
        "TARGET_VERIFY" if mode == "DECODE" else "EXTEND",
        requests,
        '{"pending":true}',
    )
    native = NS(
        device="cpu",
        forward_mode=NS(name=mode),
        reqs=[
            NS(
                rid=r.rid,
                origin_input_ids=[0] * (8192 + i),
                sampling_params=NS(**recipe),
                to_finish=None,
                input_embeds=None,
                multimodal_inputs=None,
            )
            for i, r in enumerate(requests)
        ],
        seq_lens_cpu=None if mode == "DECODE" else [8192 + i for i in range(batch)],
        spec_info=NS(nxt_kv_lens_cpu=[8448] * batch) if mode == "DECODE" else None,
    )
    view = (
        ReferenceCPUView(None, tuple([8448] * batch))
        if mode == "DECODE"
        else ReferenceCPUView(tuple(8192 + i for i in range(batch)), None)
    )
    runtime_profile_json = getattr(adapter.assets, "runtime_profile_json", None)
    execution = adapter.execution_for(
        group=group,
        runtime_profile_json=runtime_profile_json,
        native_batch=native,
        reference_view=view,
        buffer_capacity=8,
        buffer_device_matches=True,
    )
    group = replace(
        group,
        execution_json=json.dumps(execution, sort_keys=True, separators=(",", ":")),
    )
    return DSparkStep(
        0,
        DSparkTopology(adapter.native_source_policy.tp_size, 1),
        (group,),
        runtime_profile_json,
    )


@pytest.fixture
def leaves(monkeypatch):
    from simopus.sdk import PerformanceResult
    from simopus.sdk.estimator.operations.compute.segment.cost import DSV41DSparkSegment

    calls = []

    def query(op, database):
        calls.append(dict(op.identity))
        return op._record_query(
            PerformanceResult(1.25, source="silicon"),
            component="dsv41_dspark_segment_module",
            requested_key=op.identity,
            resolved_key=op.identity,
            kernel_source="sglang",
            exec_mode=op.identity["exec_mode"],
            resolution="exact",
        )

    monkeypatch.setattr(DSV41DSparkSegment, "_query_measured", query)
    return calls


@pytest.mark.parametrize("mode", ["EXTEND", "DECODE"])
def test_compressed_evidence_preserves_original_rows_and_digest(
    public_adapter, leaves, mode, tmp_path
):
    adapter, _, _ = public_adapter
    step = step_for(adapter, mode)
    paths = [tmp_path / "plain.jsonl", tmp_path / "compressed.jsonl.gz"]
    producers = [
        SimOpusNativeCostAdapter(adapter.model, adapter.assets, cost_evidence_path=path)
        for path in paths
    ]
    timings = [producer.predict_step(step) for producer in producers]
    for producer in producers:
        producer.close()
    assert timings[0] == timings[1]
    raw = paths[0].read_bytes()
    assert gzip.decompress(paths[1].read_bytes()) == raw
    evidence = producers[1].get_cost_metrics()["evaluated_evidence"]
    assert evidence["sha256"] == hashlib.sha256(raw).hexdigest()
    assert evidence["bytes"] == len(raw)
    assert evidence["compression"] == "gzip"
    assert evidence["digest_scope"] == "uncompressed_jsonl"


@pytest.mark.parametrize("mode", ["EXTEND", "DECODE"])
def test_zstd_evaluated_frames_preserve_costs_full_rows_and_digest(
    public_adapter, leaves, mode, tmp_path
):
    zstd = pytest.importorskip("zstandard")
    adapter, _, _ = public_adapter
    step = step_for(adapter, mode)
    plain = tmp_path / "original.jsonl"
    zipped = tmp_path / "original.jsonl.zst"
    producers = [
        SimOpusNativeCostAdapter(adapter.model, adapter.assets, cost_evidence_path=p)
        for p in [plain, zipped]
    ]
    results = [p.predict_step(step) for p in producers]
    for p in producers:
        p.close()
    assert results[0] == results[1]
    with zipped.open("rb") as source:
        with zstd.ZstdDecompressor().stream_reader(source) as stream:
            assert stream.read() == plain.read_bytes()
    evidence = producers[1].get_cost_metrics()["evaluated_evidence"]
    assert evidence["compression"] == "zstd"
    assert evidence["digest_scope"] == "uncompressed_jsonl"
    assert evidence["sha256"] == hashlib.sha256(plain.read_bytes()).hexdigest()


@pytest.mark.parametrize("mode", ["EXTEND", "DECODE"])
def test_metrics_policy_omits_cost_file_without_changing_results_or_evidence_ids(
    public_adapter, leaves, mode, tmp_path, monkeypatch
):
    adapter, _, _ = public_adapter
    step = step_for(adapter, mode)
    full = SimOpusNativeCostAdapter(adapter.model, adapter.assets)
    expected = full.predict_step(step)
    monkeypatch.setenv("SGLANG_SIMULATOR_EVIDENCE_LEVEL", "metrics")
    path = tmp_path / "omitted.jsonl.zst"
    small = SimOpusNativeCostAdapter(
        adapter.model, adapter.assets, cost_evidence_path=path
    )
    assert small.predict_step(step) == expected
    assert small.evaluated_evidence_for(step) == full.evaluated_evidence_for(step)
    evidence = small.get_cost_metrics()["evaluated_evidence"]
    assert evidence["omitted_by_policy"] is True
    assert evidence["persisted"] is False and evidence["path"] is None
    assert evidence["sha256"] == full.get_cost_metrics()["evaluated_evidence"]["sha256"]
    small.close()
    assert not path.exists()


@pytest.mark.parametrize("mode", ["EXTEND", "DECODE"])
def test_public_nine_stages_keep_ordered_work_and_full_evidence(
    public_adapter, leaves, mode
):
    adapter, _, _ = public_adapter
    step = step_for(adapter, mode)
    result = adapter.predict_step(step)
    assert result.seconds == pytest.approx(len(step.required_phases) * 0.00125)
    assert len(leaves) == len(step.required_phases)
    for phase, record in zip(
        step.required_phases, adapter.last_evaluations, strict=True
    ):
        prediction = record["prediction"]
        assert (
            prediction["runtime_resolved"]["work_scope"]["complete_dspark_worker_phase"]
            == phase
        )
        assert (
            prediction["runtime_resolved"]["work_scope"]["token_progress_modeled"]
            is False
        )
        assert prediction["runtime_input"]["requests"] == [
            {"prefix_len": r.target_prefix_len, "extend_len": r.extend_len}
            for r in step.requests
        ]
        assert (
            prediction["nodes"][0]["queries"][0]["requested_key"]
            == prediction["nodes"][0]["queries"][0]["resolved_key"]
        )
        assert record["committed_event"] is False


def test_late_missing_cost_retains_evaluation_without_progress_or_commit(
    public_adapter, leaves, monkeypatch
):
    from simopus.sdk import PerfDataNotAvailableError

    adapter, _, _ = public_adapter
    step = step_for(adapter)
    original = adapter.model.estimate_prepared_forward_result

    def estimate(**kwargs):
        if kwargs["runtime"]["native_segment_stage"]["phase"] == "target_verify":
            raise PerfDataNotAvailableError("CPU missing-cost control")
        return original(**kwargs)

    monkeypatch.setattr(adapter.model, "estimate_prepared_forward_result", estimate)
    draws = []
    session = DSparkSession(
        adapter, NS(predict_progress=lambda before: draws.append(before))
    )
    for r in step.requests:
        session.record_history(
            r.rid,
            CommittedHistory(r.target_prefix_len, r.draft_valid_from, r.draft_valid_to),
        )
    history = copy.deepcopy(session._history)
    with pytest.raises(PredictorError) as error:
        session.execute(step)
    assert error.value.code == "data_unavailable"
    assert (
        draws == [] and session._history == history and session._last_forward_id == -1
    )
    assert len(adapter.last_evaluations) == 2


def test_public_source_policy_cannot_be_enabled_without_golden_originals(
    public_adapter,
):
    _adapter, database, options = public_adapter
    SOURCE_WORK_POLICY = "native_region_golden351_decode_work_v1"

    with pytest.raises(PredictorError):
        SimOpusNativeCostAdapter.from_sdk(
            database,
            "deepseek-ai/DeepSeek-V4.1-Flash",
            **options,
            source_work_policy=SOURCE_WORK_POLICY,
        )
