"""Predict forward latency directly from batches for each simulator predictor."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import joblib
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
from sklearn.dummy import DummyRegressor
from sklearn.tree import DecisionTreeRegressor

ASSETS = Path(__file__).parent / "assets"
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _aisimulate_predictor(database_mode, *, server_info=None):
    from sglang_simulator.time_predictor import AISimulateTimePredictor

    path = EXAMPLES / "sim_configs" / f"aisimulate_{database_mode.lower()}.json"
    config = json.loads(path.read_text())
    with patch.object(ConfigManager, "_raw_config", config):
        hw = ConfigManager.get_accelerator_info()
    return AISimulateTimePredictor(
        model=ModelInfo(model_path=str(ASSETS / "qwen3-8b")),
        hw=hw,
        config=SchedulerConfig(
            server_info=server_info,
            data_type=DataType.BF16,
            kv_cache_data_type=DataType.BF16,
            **config["scheduler"],
        ),
        database_mode=config["predictor"]["database_mode"],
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
        database_mode, server_info=SimpleNamespace(tp_size=2, attn_dp_size=2)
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


@pytest.mark.parametrize("dcp", [1, 4, 8])
def test_folded_dcp_reaches_ais_estimators(dcp):
    from sglang_simulator.time_predictor import aisimulate as ais

    deployment = SimpleNamespace(
        tp_size=8, ep_size=8, pp_size=1, attn_dp_size=1, attn_cp_size=1, dcp_size=dcp
    )
    cfg = SchedulerConfig(
        server_info=SimpleNamespace(
            tp_size=1, dcp_size=1, _simulator_parallel=deployment
        ),
        data_type=DataType.BF16,
        kv_cache_data_type=DataType.BF16,
    )
    model = ModelInfo(model_path=str(ASSETS / "qwen3-8b"))
    with (
        patch.object(ais, "ModelConfig") as config,
        patch.object(ais.models, "get_model"),
    ):
        ais.get_perf_model(cfg, model)
        assert config.call_args.kwargs["dcp_size"] == dcp
    with patch.object(ais, "RustForwardPassPerfModel") as perf:
        ais.AISimulateTimePredictor(
            model=model,
            hw=SimpleNamespace(name="test_system"),
            config=cfg,
            estimation_mode="op_level",
            systems_paths=[],
        )
        assert perf.best_available.call_args.args[0].get("dcp", 1) == dcp


@pytest.mark.parametrize("dp", [1, 2])
def test_unified_fpm_conserves_pp_forward_with_idle_rank(dp):
    from sglang_simulator.time_predictor import aisimulate as ais

    config = SchedulerConfig(
        data_type=DataType.BF16,
        kv_cache_data_type=DataType.BF16,
        server_info=SimpleNamespace(pp_size=2, tp_size=dp, attn_dp_size=dp),
    )
    with patch.object(ais, "RustForwardPassPerfModel") as perf:
        engine = perf.best_available.return_value
        engine.estimate_forward_pass_time_ms.return_value = 100.0
        pred = ais.AISimulateTimePredictor(
            model=ModelInfo(model_path="stub", num_hidden_layers=12),
            hw=SimpleNamespace(name="test_system"),
            config=config,
            estimation_mode="op_level",
            systems_paths=[],
            stage_weights=[0.25, 0.75],
        )
        batch = ScheduleBatch([ScheduleRequest(128, 0)])
        ranks = (batch,) + (ScheduleBatch(),) * (dp - 1)
        assert [
            pred.predict_stage_step(ranks, pp_rank=i, pp_size=2) for i in range(2)
        ] == pytest.approx([0.025, 0.075])
        assert pred.predict_pp_comm_time(batch, 0, 1, pp_size=2) == 0.0
        if dp > 1:
            assert len(engine.estimate_forward_pass_time_ms.call_args.args[0]) == dp
