"""Predict forward latency directly from batches for each simulator predictor."""

import json
import math
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import joblib
import numpy as np
import pytest
from sglang_simulator.simulation.manager.config import ConfigManager
from sglang_simulator.simulation.types import SchedulerConfig
from sglang_simulator.spec import DataType, ModelInfo
from sglang_simulator.time_predictor import MLTimePredictor, ReplayTimePredictor
from sglang_simulator.time_predictor.base import ScheduleBatch, ScheduleRequest
from sglang_simulator.time_predictor.ml_features import (
    ML_FEATURE_NAMES,
    STEP_FEATURE_NAMES,
)
from sglang_simulator.tools.collect_baseline import hooks
from sklearn.dummy import DummyRegressor
from sklearn.tree import DecisionTreeRegressor

ASSETS = Path(__file__).parent / "assets"
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _aisimulate_predictor(database_mode="SOL", *, server_info=None, **options):
    path = EXAMPLES / "sim_configs" / f"aisimulate_{database_mode.lower()}.json"
    config = json.loads(path.read_text())
    config["predictor"].update(options)
    with patch.object(ConfigManager, "_raw_config", config):
        return ConfigManager.get_inference_time_predictor(
            ModelInfo(model_path=str(ASSETS / "qwen3-8b")),
            ConfigManager.get_accelerator_info(),
            SchedulerConfig(
                server_info=server_info,
                data_type=DataType.BF16,
                kv_cache_data_type=DataType.BF16,
                **config["scheduler"],
            ),
        )


@pytest.mark.parametrize("database_mode", ["SOL", "SILICON"])
def test_real_sdk_prefill_decode_and_prefix_cache(database_mode):
    predictor = _aisimulate_predictor(database_mode)
    cold = ScheduleBatch([ScheduleRequest(extend_length=1024)])
    cached = ScheduleBatch([ScheduleRequest(extend_length=128, past_kv_length=896)])
    decode = ScheduleBatch([ScheduleRequest(extend_length=1, past_kv_length=1024)])

    cold_latency = predictor.predict_infer_time(cold)
    cached_latency = predictor.predict_infer_time(cached)
    decode_latency = predictor.predict_infer_time(decode)

    assert 0 < cached_latency < cold_latency
    assert 0 < decode_latency < cold_latency


@pytest.mark.parametrize("database_mode", ["SOL", "SILICON"])
def test_aisimulate_attention_dp_step(database_mode):
    predictor = _aisimulate_predictor(
        database_mode, server_info=NS(tp_size=2, attn_dp_size=2)
    )
    idle = ScheduleBatch()
    decode = ScheduleBatch([ScheduleRequest(extend_length=1, past_kv_length=128)])
    short = ScheduleBatch([ScheduleRequest(extend_length=1024)])
    long = ScheduleBatch([ScheduleRequest(extend_length=2048)])

    assert predictor.predict_step((idle, idle)) == 0
    decode_latency = predictor.predict_step((idle, decode))
    balanced = predictor.predict_step((short, short))
    concentrated = predictor.predict_step((long, idle))
    assert 0 < decode_latency < balanced < concentrated
    mixed = predictor.predict_step((long, decode))
    assert mixed > decode_latency
    assert predictor.predict_step((decode, long)) == pytest.approx(mixed)


def test_replay_selects_longest_rank_batch(tmp_path):
    table = tmp_path / "replay.json"
    table.write_text(json.dumps({"[[4, 0]]": 0.005, "[[1, 3]]": 0.001}))
    predictor = ReplayTimePredictor(None, None, None, str(table))
    prefill = ScheduleBatch([ScheduleRequest(extend_length=4)])
    decode = ScheduleBatch([ScheduleRequest(extend_length=1, past_kv_length=3)])
    assert predictor.predict_infer_time(prefill) == 0.005
    assert predictor.predict_infer_time(decode) == 0.001
    assert predictor.predict_step((decode, ScheduleBatch(), prefill)) == 0.005
    assert predictor.predict_step((ScheduleBatch(), ScheduleBatch())) == 0


@pytest.mark.parametrize("grouped", [False, True], ids=["rank-local", "synchronized"])
def test_ml_prefill_and_decode_batches(tmp_path, grouped):
    features = STEP_FEATURE_NAMES if grouped else ML_FEATURE_NAMES
    sample = [[0.0] * len(features)]
    prefill_model = DummyRegressor(strategy="constant", constant=0.05).fit(sample, [0])
    decode_model = DummyRegressor(strategy="constant", constant=0.125).fit(sample, [0])
    path = tmp_path / "latency.pkl"
    joblib.dump(
        {"features": features, "model": prefill_model, "decode_model": decode_model},
        path,
    )
    predictor = MLTimePredictor(None, None, None, str(path))

    prefill = ScheduleBatch([ScheduleRequest(extend_length=8)])
    decode = ScheduleBatch([ScheduleRequest(extend_length=1, past_kv_length=8)])
    assert predictor.predict_infer_time(prefill) == 0.05
    assert predictor.predict_infer_time(decode) == 0.125
    # Grouped models see a mixed step; legacy models take the slower rank.
    assert predictor.predict_step((prefill, decode)) == (0.05 if grouped else 0.125)


def test_ml_attention_dp_uses_busiest_rank(tmp_path):
    # Train on just the busiest rank's token count. Both steps below have the
    # same requests and total tokens, so pooling requests would lose the signal.
    samples = [[0.0] * len(STEP_FEATURE_NAMES) for _ in range(2)]
    column = STEP_FEATURE_NAMES.index("max_rank_tokens")
    samples[0][column], samples[1][column] = 8, 16
    model = DecisionTreeRegressor(max_depth=1, random_state=0).fit(
        samples, [0.01, 0.02]
    )
    path = tmp_path / "dp-latency.pkl"
    joblib.dump({"features": STEP_FEATURE_NAMES, "model": model}, path)
    predictor = MLTimePredictor(None, None, None, str(path))

    req = ScheduleRequest(extend_length=8)
    local = ScheduleBatch([req])
    busy = ScheduleBatch([req, req])
    idle = ScheduleBatch()
    assert predictor.predict_step((local, local)) == pytest.approx(0.01)
    assert predictor.predict_step((idle, busy)) == pytest.approx(0.02)
    assert predictor.predict_step((busy, idle)) == pytest.approx(0.02)
    assert predictor.predict_step((idle, idle)) == 0


@pytest.fixture
def engine():
    from sglang_simulator.time_predictor import aisimulate as ais

    with patch.object(ais.RustForwardPassPerfModel, "best_available") as make:
        sdk = make.return_value
        sdk.diagnostics.return_value = {
            "provenance": {
                "selected_estimation_mode": "op_level",
                "config": {"estimator_config": {"correction": None}},
            }
        }
        sdk.estimate_forward_pass_time_ms.return_value = 100
        sdk.static_phase_diagnostics.return_value = [
            dict(name="context_attention", latency_ms=40),
            dict(name="context_p2p", latency_ms=9),
        ]
        yield make


@pytest.mark.parametrize("dcp", [1, 4])
def test_folded_dcp_reaches_ais_estimators(engine, dcp):
    from sglang_simulator.time_predictor import aisimulate as ais

    deployment = NS(
        tp_size=8, ep_size=8, pp_size=1, attn_dp_size=1, attn_cp_size=1, dcp_size=dcp
    )
    pred = _aisimulate_predictor(
        server_info=NS(tp_size=1, dcp_size=1, _simulator_parallel=deployment)
    )
    expected = dcp if dcp > 1 else None
    assert engine.call_args.args[0].get("dcp") == expected
    with (
        patch.object(ais, "ModelConfig") as config,
        patch.object(ais.models, "get_model"),
    ):
        ais.get_perf_model(pred.config, pred.model)
        assert config.call_args.kwargs["dcp_size"] == expected


@pytest.mark.parametrize(
    "dp, floor, override, compute, hop",
    [
        (1, 0, None, 182, 6),
        (1, 210, None, 210, 6),
        (1, 210, 0, 210, 0),
        (2, 0, None, 200, 0),
    ],
)
def test_pp_compute_and_hops(engine, dp, floor, override, compute, hop):
    pred = _aisimulate_predictor(
        server_info=NS(pp_size=4, tp_size=dp, attn_dp_size=dp),
        prefill_scale_factor=2,
        prefill_min_latency=floor,
        pp_comm_ms=override,
        stage_weights=[1, 2, 3, 4],
    )
    batch = ScheduleBatch([ScheduleRequest(128)])
    ranks = (batch,) + (ScheduleBatch(),) * (dp - 1)
    stages = [pred.predict_stage_step(ranks, pp_rank=i, pp_size=4) for i in range(4)]
    assert stages == pytest.approx([compute * i / 10000 for i in range(1, 5)])
    assert pred.predict_pp_comm_time(batch, 0, 1, pp_size=4) == pytest.approx(
        hop / 1000
    )
    assert engine.return_value.static_phase_diagnostics.call_count == (
        1 if dp == 1 else 0
    )
    assert sum(stages) + 3 * hop / 1000 == pytest.approx(pred.predict_step(ranks))
    engine.return_value.estimate_forward_pass_time_ms.return_value = 1
    if dp == 1:
        assert pred.predict_stage_step(ranks, pp_size=4) == 0
    engine.return_value.estimate_forward_pass_time_ms.return_value = None
    with pytest.raises(RuntimeError, match="calibration"):
        pred.predict_step(ranks)


@pytest.mark.parametrize(
    "mode,corrected,expected",
    [
        ("op_level", False, 110),
        ("op_level", True, 100),
        ("fpm_interpolation", False, 100),
    ],
)
def test_uneven_prefill_uses_only_prefill_rows(engine, mode, corrected, expected):
    provenance = engine.return_value.diagnostics.return_value["provenance"]
    provenance["selected_estimation_mode"] = mode
    provenance["config"]["estimator_config"]["correction"] = {"enabled": corrected}
    pred = _aisimulate_predictor(estimation_mode="auto")
    # Prefill work ratio is 1.25 even with a multi-token decode row.
    batch = ScheduleBatch(
        [ScheduleRequest(1), ScheduleRequest(3), ScheduleRequest(4, 100)],
        prefill_count=2,
    )
    assert pred.predict_infer_time(batch) == pytest.approx(expected / 1000)


def test_ais_config_paths(engine, tmp_path, monkeypatch):
    monkeypatch.delenv("SGLANG_SIMULATOR_CONFIG_PATH", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    _aisimulate_predictor(systems_paths=[str(tmp_path), "~/profiles"])
    assert engine.call_args.args[0]["systems_paths"] == [
        str(tmp_path),
        str(tmp_path / "profiles"),
    ]
    for key, value in (
        ("systems_paths", {}),
        ("systems_paths", [None]),
        ("tune_observations", " "),
        ("database_path", 42),
    ):
        with pytest.raises(ValueError, match=key):
            _aisimulate_predictor(**{key: value})

    path = tmp_path / "sim.json"
    path.write_text("{}")
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(path))
    _aisimulate_predictor(database_path="profiles")
    assert engine.call_args.args[0]["systems_paths"] == [str(tmp_path / "profiles")]


def test_ais_uses_sdk_roots_by_default(engine, tmp_path, monkeypatch):
    from sglang_simulator.time_predictor import aisimulate as ais

    sdk_roots = ais.get_systems_paths()
    monkeypatch.setenv("AISIM_SYSTEMS_PATH", str(tmp_path / "env"))
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(tmp_path / "legacy"))
    _aisimulate_predictor()
    assert engine.call_args.args[0]["systems_paths"] == list(sdk_roots)


def test_ais_database_path_lookup_order(engine, tmp_path, monkeypatch):
    cwd = tmp_path / "launch"
    config_dir = tmp_path / "configs"
    cwd.mkdir()
    config_dir.mkdir()
    config = config_dir / "sim.json"
    config.write_text("{}")
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(config))

    # Add matching roots in increasing priority for the legacy database_path.
    for base in (tmp_path, config_dir, cwd):
        root = base / "profiles"
        root.mkdir()
        _aisimulate_predictor(database_path="profiles")
        assert engine.call_args.args[0]["systems_paths"] == [str(root)]

    _aisimulate_predictor(systems_paths=["profiles"])
    assert engine.call_args.args[0]["systems_paths"] == [str(config_dir / "profiles")]


def test_null_scheduler_preserves_ais_validation(tmp_path, monkeypatch):
    from sglang_simulator.simulation.sglang.utils import resolve_scheduler_config

    path = tmp_path / "sim.json"
    path.write_text(
        json.dumps({"predictor": {"name": "aisimulate"}, "scheduler": None})
    )
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(path))
    monkeypatch.setattr(ConfigManager, "_raw_config", None)
    overrides = ConfigManager._get_raw_config()["scheduler"]
    with pytest.raises(ValueError, match="moe_quant_mode_override"):
        resolve_scheduler_config(NS(), NS(quantization="fp8"), ais_overrides=overrides)
    with pytest.raises(ValueError, match="text-only"):
        resolve_scheduler_config(NS(), NS(is_multimodal=True), ais_overrides=overrides)


@pytest.fixture
def collector(tmp_path, monkeypatch):
    from sglang.srt import runtime_context

    monkeypatch.setenv(hooks.COLLECTION_OUTPUT_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(hooks.COLLECTION_EXPORT_AIS_OBSERVATIONS_ENV, "1")
    monkeypatch.setattr(hooks, "_rank_prefix", lambda: "TP0")
    monkeypatch.setattr(hooks, "_synchronize_device", lambda: None)
    monkeypatch.setattr(hooks, "COLLECTION_STATE", hooks.CollectionState())
    parallel = NS(attn_dp_enabled=False, pp_size=1)
    # Give the regression reproducible, positive step times.
    ticks = iter(t for i in range(1, 20) for t in (i, i + i / 1000))
    monkeypatch.setattr(
        hooks, "time", NS(time=hooks.time.time, perf_counter=ticks.__next__)
    )

    class Scheduler:
        def run_batch(self, batch):
            batch.reqs.clear()  # The hook must capture work before forward.
            return "done"

        process_input_requests = process_batch_result = init_profiler = run_batch

    hooks.SchedulerCollectionHook.hook(Scheduler)
    hooks.COLLECTION_STATE.start()
    with runtime_context.use_context(NS(parallel=parallel)):
        yield Scheduler(), hooks.COLLECTION_STATE


def _batch(mode, n=128):
    from sglang.srt.model_executor.forward_mode import ForwardMode

    prefill = [NS(rid="p", output_ids=[])] if mode != "DECODE" else []
    decode = [NS(rid="d", output_ids=[])] if mode != "EXTEND" else []
    prefix = n // 2 if decode else 0
    return NS(
        forward_mode=ForwardMode[mode],
        reqs=prefill + decode,
        decoding_reqs=decode or None,
        seq_lens_cpu=np.array([n + prefix] * len(prefill) + [n + 1] * len(decode)),
        extend_lens=[n] * len(prefill) + [1] * len(decode),
        prefix_lens=[prefix] * len(prefill) + [n] * len(decode),
    )


@pytest.mark.parametrize("mode", ["fpm_regression", "op_level"])
def test_collector_to_sdk(collector, tmp_path, monkeypatch, mode):
    scheduler, state = collector
    # Six distinct samples per SDK workload bucket.
    for n in (64, 128, 256, 384, 512, 1024):
        for phase in ("EXTEND", "DECODE", "MIXED"):
            scheduler.run_batch(_batch(phase, n))
    state.stop_and_export()
    path = tmp_path / "TP0.ais_observations.json"
    trace = (tmp_path / "TP0.schedule_batch.jsonl").read_text().splitlines()
    assert [row[0]["wall_time"] for row in json.loads(path.read_text())] == [
        json.loads(line)["iter_latency"] for line in trace
    ]
    config = tmp_path / "sim.json"
    config.write_text("{}")
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(config))
    pred = _aisimulate_predictor(
        estimation_mode=mode,
        tune_observations=path.name,
        estimator_config={"correction": {"enabled": mode == "op_level"}},
    )
    try:
        metrics = pred.get_metrics()
        assert metrics["provenance"]["selected_estimation_mode"] == mode
        assert metrics["retained_observations"] > 0
        if mode == "op_level":
            assert metrics["correction_ready_buckets"] > 0
        prefill, decode = ScheduleRequest(256, 128), ScheduleRequest(1, 256)
        for reqs in ([prefill], [decode], [prefill, decode]):
            latency = pred.predict_infer_time(
                ScheduleBatch(reqs, prefill_count=int(prefill in reqs))
            )
            assert 0 < latency < math.inf
    finally:
        pred.close()


def test_collector_row_layouts(collector):
    from sglang.srt import runtime_context

    scheduler, state = collector
    parallel = runtime_context.get_parallel()
    parallel.dcp_size = 2
    with pytest.raises(RuntimeError, match="dcp_size"):
        hooks._validate_ais_export_request()
    parallel.dcp_size = 1
    converted = _batch("EXTEND")
    converted.decoding_reqs = converted.reqs
    converted.seq_lens_cpu = np.array([129])
    scheduler.run_batch(converted)
    beam = _batch("DECODE")
    beam.beam_tail = NS()
    beam.seq_lens_cpu = np.array([129, 129])
    scheduler.run_batch(beam)
    converted, beam = [obs[0]["scheduled_requests"] for obs in state.ais_observations]
    assert converted["num_decode_requests"] == 1 and converted["past_kv_lengths"] == [
        128
    ]
    assert beam["num_decode_requests"] == 2 and beam["past_kv_lengths"] == [128, 128]
    assert len(state.schedule_batches[1]["request_infos"]) == 1


def test_invalid_lengths_fail_export_without_interrupting_forward(collector, tmp_path):
    scheduler, state = collector
    for key in ("extend_lens", "prefix_lens"):
        broken = _batch("MIXED")
        setattr(broken, key, [1])
        with pytest.raises(ValueError, match=key):
            hooks.capture_batch_metrics(broken)
        assert scheduler.run_batch(broken) == "done"
    state.record_ais_observation({}, float("nan"))
    with pytest.raises(RuntimeError, match="extend_lens"):
        state.stop_and_export()
    assert not list(tmp_path.iterdir())


def test_native_runner_mixed_and_warm_prefix(tmp_path, monkeypatch):
    from sglang_simulator.dataset import GenericRequest, SimpleDataset
    from sglang_simulator.simulation.benchmark import BenchmarkConfig

    monkeypatch.setenv(
        "SGLANG_SIMULATOR_CONFIG_PATH",
        str(EXAMPLES / "sim_configs/aisimulate_sol.json"),
    )
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    from benchmark.simulator.bench_runner import SGLangBenchmarkRunner
    from sglang.srt.server_args import ServerArgs

    runner = SGLangBenchmarkRunner(
        server_args=ServerArgs(
            model_path=str(ASSETS / "qwen3-8b"),
            load_format="dummy",
            device="cpu",
            skip_tokenizer_init=True,
            max_total_tokens=4096,
            page_size=1,
            chunked_prefill_size=128,
            enable_mixed_chunk=True,
        )
    )
    dataset = SimpleDataset(
        reqs=[
            GenericRequest(
                token_ids=[1000 + i] * 129,
                input_length=129,
                output_length=16,
                custom_params={"created_time": t},
            )
            for i, t in enumerate([0, 0.001, 0.02, 0.022])
        ]
    )
    config = BenchmarkConfig(request_rate=10, ignore_request_timestamp=False)
    try:
        cold = runner.benchmark(config, dataset=dataset)
        cold_steps = runner.get_iteration_stats()
        warm = runner.benchmark(config, dataset=dataset)
        warm_steps = runner.get_iteration_stats()
    finally:
        runner.shutdown()
    assert cold["completed"] == warm["completed"] == 4
    assert cold["total_output"] == warm["total_output"] == 64
    assert warm["kv_cache_device_hit_ratio"] > 0.95
    assert any(step["forward_mode"] == "mixed" for step in cold_steps)
    assert any(
        step["forward_mode"] == "extend" and [1, 128] in step["requests"]
        for step in warm_steps
    )
