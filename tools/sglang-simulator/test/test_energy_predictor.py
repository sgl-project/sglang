import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import pytest
from sglang_simulator.simulation.manager.config import ConfigManager
from sglang_simulator.simulation.sglang.forward_timing import (
    compute_pipelined_step_timing,
)
from sglang_simulator.simulation.types import SchedulerConfig
from sglang_simulator.simulation.utils import calc_energy_per_token_metrics
from sglang_simulator.time_predictor import (
    InferTimePredictor,
    ReplayTimePredictor,
    ScheduleBatch,
    ScheduleRequest,
)
from sglang_simulator.time_predictor.energy import EnergyCalibration, EnergyPredictor

CALIBRATION = {
    "format_version": 1,
    "idle_power_w": 50.0,
    "power_limit_w": 400.0,
    "prefill": {"intercept_w": 300.0, "coefficients_w": {"log1p_sum_extend": 10.0}},
    "decode": {"intercept_w": -100.0, "coefficients_w": {"log1p_batch_size": 200.0}},
    "provenance": {"device": "test fixture"},
}


class FixedLatencyPredictor(InferTimePredictor):
    def __init__(self, latencies: dict[int, float]):
        super().__init__(None, None, None)
        self.latencies = latencies
        self.resets = 0

    def predict_infer_time(self, batch: ScheduleBatch) -> float:
        return self.latencies[batch.batch_size]

    def get_metrics(self) -> dict:
        return {"inner_resets": self.resets}

    def reset_metrics(self) -> None:
        self.resets += 1


def _batch(
    batch_size: int, *, extend: int = 1, past: int = 16, prefill: bool | None = None
) -> ScheduleBatch:
    return ScheduleBatch(
        reqs=[
            ScheduleRequest(extend_length=extend, past_kv_length=past)
            for _ in range(batch_size)
        ],
        prefill=prefill,
    )


def _write(tmp_path: Path, name: str, data: dict) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _make_predictor(tmp_path, latencies=None, calibration=CALIBRATION):
    inner = FixedLatencyPredictor(latencies or {})
    predictor = EnergyPredictor(
        inner=inner,
        calibration=EnergyCalibration.from_file(
            str(_write(tmp_path, "calibration.json", calibration))
        ),
    )
    return predictor, inner


def test_steps_are_charged_at_clipped_power_and_gaps_at_idle(tmp_path):
    predictor, _ = _make_predictor(tmp_path)

    predictor.record_step((_batch(2, extend=1024, past=0),), start=0.0, end=0.5)
    # 38.6 W before clipping to idle.
    predictor.record_step((_batch(1),), start=1.0, end=1.1)
    # 734.9 W before clipping to the limit.
    predictor.record_step((_batch(64),), start=1.1, end=1.2)
    predictor.record_step((_batch(1),), start=1.2, end=1.3)

    prefill_w = 300.0 + 10.0 * math.log1p(2 * 1024)
    metrics = predictor.get_metrics()
    assert metrics["inner_resets"] == 0
    assert metrics["energy_prefill_j"] == pytest.approx(prefill_w * 0.5)
    assert metrics["energy_decode_j"] == pytest.approx(50.0 * 0.2 + 400.0 * 0.1)
    assert metrics["energy_busy_s"] == pytest.approx(0.8)
    assert metrics["energy_idle_s"] == pytest.approx(0.5)
    assert metrics["energy_total_j"] == pytest.approx(prefill_w * 0.5 + 50.0 + 25.0)
    assert metrics["energy_avg_power_w"] == pytest.approx(
        metrics["energy_total_j"] / 1.3
    )


@pytest.mark.parametrize(
    "extend, prefill, phase, power_w",
    [(4, False, "decode", 220.0), (1, True, "prefill", 130.0)],
)
def test_phase_follows_the_batch_flag(tmp_path, extend, prefill, phase, power_w):
    """A speculative verify step feeds several tokens per request but is decode."""
    calibration = {
        **CALIBRATION,
        "prefill": {"intercept_w": 100.0, "coefficients_w": {"is_prefill": 30.0}},
        "decode": {"intercept_w": 200.0, "coefficients_w": {"is_decode": 20.0}},
    }
    predictor, _ = _make_predictor(tmp_path, calibration=calibration)
    predictor.record_step((_batch(1, extend=extend, prefill=prefill),), start=0, end=1)

    metrics = predictor.get_metrics()
    assert metrics[f"energy_{phase}_j"] == pytest.approx(power_w)
    assert metrics["energy_busy_j"] == pytest.approx(power_w)


def test_predict_step_uses_the_inner_predictor(tmp_path):
    """Some predictors override predict_step, so the wrapper must not rebuild it."""

    class StepLatencyPredictor(FixedLatencyPredictor):
        def predict_step(self, batches):
            return 0.2

    calibration = _write(tmp_path, "calibration.json", CALIBRATION)
    predictor = EnergyPredictor(
        inner=StepLatencyPredictor({1: 0.1}),
        calibration=EnergyCalibration.from_file(str(calibration)),
    )
    assert predictor.predict_step((_batch(1),)) == 0.2


def test_active_gap_charges_the_start_of_each_gap(tmp_path):
    calibration = {**CALIBRATION, "active_gap": {"power_w": 100.0, "max_s": 0.2}}
    predictor, _ = _make_predictor(tmp_path, calibration=calibration)

    predictor.record_step((_batch(1),), start=0.0, end=0.1)
    # 0.1 s gap, all of it active.
    predictor.record_step((_batch(1),), start=0.2, end=0.3)
    # 0.7 s gap: 0.2 s active, 0.5 s idle.
    predictor.record_step((_batch(1),), start=1.0, end=1.1)

    metrics = predictor.get_metrics()
    assert metrics["energy_active_gap_s"] == pytest.approx(0.3)
    assert metrics["energy_idle_s"] == pytest.approx(0.5)
    assert metrics["energy_active_gap_j"] == pytest.approx(30.0)
    assert metrics["energy_idle_j"] == pytest.approx(25.0)
    assert metrics["energy_total_j"] == pytest.approx(3 * 0.1 * 50.0 + 30.0 + 25.0)


def test_reset_starts_a_new_interval(tmp_path):
    """Time before a profile restart must not be charged as idle to the next interval."""
    predictor, inner = _make_predictor(tmp_path)
    predictor.record_step((_batch(1),), start=0.0, end=0.1)

    predictor.reset_metrics()
    predictor.record_step((_batch(1),), start=100.0, end=100.1)

    metrics = predictor.get_metrics()
    assert metrics["energy_idle_s"] == 0.0
    assert metrics["energy_busy_s"] == pytest.approx(0.1)
    assert inner.resets == 1


@pytest.mark.parametrize(
    "name, value",
    [
        ("max_past", 4096.0),
        ("log1p_max_past", math.log1p(4096)),
        # Already an ML feature, so log1p is not applied again.
        ("log1p_sum_past", math.log1p(4103)),
    ],
)
def test_coefficients_apply_to_ml_features(tmp_path, name, value):
    calibration = {
        **CALIBRATION,
        "idle_power_w": 0.0,
        "power_limit_w": None,
        "decode": {"intercept_w": 1.0, "coefficients_w": {name: 1.0}},
    }
    batch = ScheduleBatch(
        reqs=[
            ScheduleRequest(extend_length=1, past_kv_length=past)
            for past in (0, 7, 4096)
        ]
    )
    predictor, _ = _make_predictor(tmp_path, calibration=calibration)
    predictor.record_step((batch,), start=0.0, end=2.0)

    assert predictor.get_metrics()["energy_decode_j"] == pytest.approx(2 * (1 + value))


def _launch(predictor, batch, *, now, prev_ready_at, load=0.0, load_layers=1):
    """Place a step the way the simulated model runner does."""
    duration = predictor.predict_step((batch,))
    ready_at, _ = compute_pipelined_step_timing(
        now=now,
        prev_ready_at=prev_ready_at,
        upstream_ready_at=0.0,
        stage_duration=duration,
        load_duration=load,
        load_layers=load_layers,
    )
    predictor.record_step((batch,), start=ready_at - duration, end=ready_at)
    return ready_at


def test_overlapped_and_loading_steps_are_charged_back_to_back(tmp_path):
    """The overlap loop launches a step before the previous one ends."""
    predictor, _ = _make_predictor(tmp_path, {2: 0.5, 1: 0.1})

    ready_at = _launch(predictor, _batch(2), now=0.0, prev_ready_at=0.0)  # 0 to 0.5
    # Launched at 0, runs from 0.5 to 0.6.
    ready_at = _launch(predictor, _batch(1), now=0.0, prev_ready_at=ready_at)
    # Waits for a 0.2 s KV load, then runs from 1.2 to 1.3.
    ready_at = _launch(predictor, _batch(1), now=1.0, prev_ready_at=ready_at, load=0.2)
    # A layer-wise 0.4 s load ends the step at 2.425, so it runs from 2.325.
    _launch(
        predictor, _batch(1), now=2.0, prev_ready_at=ready_at, load=0.4, load_layers=4
    )

    metrics = predictor.get_metrics()
    assert metrics["energy_busy_s"] == pytest.approx(0.8)
    assert metrics["energy_idle_s"] == pytest.approx(0.6 + 1.025)


def _configured_predictor(tmp_path, *, energy=None, pp_size=1, mode=None, **predictor):
    """Build the predictor that a simulator config with this predictor block gives."""
    if not predictor:
        table = _write(tmp_path, "replay.json", {"[[1, 0]]": 0.125})
        predictor = {"name": "replay", "database_path": str(table)}
    if energy is not None:
        predictor["energy"] = energy
    parallel = SimpleNamespace(pp_size=pp_size, dp_size=1, attn_dp_size=1)
    sched_config = SchedulerConfig(
        server_info=SimpleNamespace(_simulator_parallel=parallel)
    )
    with patch.object(ConfigManager, "_raw_config", {"predictor": predictor}):
        return ConfigManager.get_inference_time_predictor(
            None, None, sched_config, disaggregation_mode=mode
        )


def _energy_block(tmp_path):
    path = _write(tmp_path, "calibration.json", CALIBRATION)
    return {"calibration_path": str(path)}


def test_energy_is_opt_in(tmp_path):
    assert type(_configured_predictor(tmp_path)) is ReplayTimePredictor

    wrapped = _configured_predictor(tmp_path, energy=_energy_block(tmp_path))
    assert isinstance(wrapped, EnergyPredictor)
    assert wrapped.predict_infer_time(_batch(1, past=0)) == 0.125


def test_wrapped_predictor_gets_the_disaggregation_mode(tmp_path):
    """A PD prefill instance loads its own ML database, chosen by this mode."""
    with pytest.raises(FileNotFoundError, match="prefill.pkl"):
        _configured_predictor(
            tmp_path,
            energy=_energy_block(tmp_path),
            mode="prefill",
            name="ml",
            database_path=str(tmp_path / "decode.pkl"),
            prefill_database_path=str(tmp_path / "prefill.pkl"),
        )


def test_calibration_path_expands_variables_and_is_relative_to_the_config(
    tmp_path, monkeypatch
):
    _write(tmp_path, "calibration.json", CALIBRATION)
    config = _write(tmp_path, "config.json", {})
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(config))
    monkeypatch.setenv("ENERGY_CALIBRATION_DIR", str(tmp_path))
    for path in ("calibration.json", "${ENERGY_CALIBRATION_DIR}/calibration.json"):
        wrapped = _configured_predictor(tmp_path, energy={"calibration_path": path})
        assert isinstance(wrapped, EnergyPredictor)


@pytest.mark.parametrize(
    "energy", [{}, {"calibration_path": "x.json", "idle_power_w": 1.0}, "x.json"]
)
def test_energy_block_takes_only_calibration_path(tmp_path, energy):
    with pytest.raises(ValueError, match="calibration_path"):
        _configured_predictor(tmp_path, energy=energy)


def test_energy_requires_offline_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")
    with pytest.raises(ValueError, match="OFFLINE"):
        _configured_predictor(tmp_path, energy=_energy_block(tmp_path))


def test_energy_rejects_pipeline_parallelism(tmp_path):
    with pytest.raises(ValueError, match="pp_size=1, got 2"):
        _configured_predictor(tmp_path, energy=_energy_block(tmp_path), pp_size=2)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"format_version": 2}, "format_version"),
        ({"idle_power": 50.0}, "idle_power"),
        ({"idle_power_w": -1.0}, "idle_power_w"),
        ({"power_limit_w": 10.0}, "power_limit_w"),
        (
            {"decode": {"intercept_w": 1.0, "coefficients_w": {"batchsize": 1.0}}},
            "batchsize",
        ),
        ({"active_gap": {"power_w": 500.0, "max_s": 0.1}}, "active_gap.power_w"),
        ({"active_gap": {"power_w": 10.0, "max_s": 0.1}}, "active_gap.power_w"),
        ({"active_gap": {"power_w": 100.0, "max_s": -1.0}}, "max_s"),
    ],
)
def test_calibration_rejects_invalid_files(tmp_path, change, message):
    path = _write(tmp_path, "bad.json", {**CALIBRATION, **change})
    with pytest.raises(msgspec.ValidationError, match=message):
        EnergyCalibration.from_file(str(path))


def test_energy_per_token_needs_energy_and_output_tokens():
    assert calc_energy_per_token_metrics({"total_output": 4}) == {}
    assert (
        calc_energy_per_token_metrics({"energy_total_j": 8.0, "total_output": 0}) == {}
    )
    assert calc_energy_per_token_metrics(
        {"energy_total_j": 8.0, "total_output": 4}
    ) == {"energy_j_per_output_token": 2.0}
