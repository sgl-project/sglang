from types import SimpleNamespace

import pytest
from sglang_simulator.simulation.manager import ConfigManager
from sglang_simulator.simulation.types import SchedulerConfig
from sglang_simulator.spec import AcceleratorInfo, ModelInfo
from sglang_simulator.time_predictor.base import ScheduleBatch, ScheduleRequest


def _make_predictor(monkeypatch, **options):
    monkeypatch.delenv("SGLANG_PP_LAYER_PARTITION", raising=False)
    monkeypatch.setattr(
        ConfigManager,
        "_raw_config",
        {"predictor": {"name": "linear", "base_ms": 20.0, **options}},
    )
    monkeypatch.setattr(ConfigManager, "_ignore_cpu_overhead", None)
    model = ModelInfo(model_path="stub", num_hidden_layers=32, hidden_size=1024)
    hw = AcceleratorInfo(
        name="stub", vendor="stub", hbm_capacity_gb=80, hbm_bandwidth_gb=2000
    )
    return ConfigManager.get_inference_time_predictor(
        model, hw, SchedulerConfig(server_info=SimpleNamespace(pp_size=2))
    )


@pytest.mark.parametrize(
    ("options", "stage_ms", "hop_ms"),
    [
        ({}, [10, 10], [0, 0]),
        ({"pp_comm_ms": 8}, [10, 10], [8, 8]),
        (
            {"stage_weights": [1, 3], "pp_comm_ms": 8, "decode_pp_comm_ms": 1},
            [5, 15],
            [8, 1],
        ),
    ],
)
def test_linear_factory_respects_pipeline_settings(
    monkeypatch, options, stage_ms, hop_ms
):
    predictor = _make_predictor(monkeypatch, **options)
    prefill = ScheduleBatch([ScheduleRequest(2, 0)], prefill=True)
    decode = ScheduleBatch([ScheduleRequest(1, 512)], prefill=False)
    assert [
        predictor.predict_stage_time(prefill, r, 2) * 1000 for r in range(2)
    ] == pytest.approx(stage_ms)
    assert [
        predictor.predict_pp_comm_time(batch, 0, 1, 2) * 1000
        for batch in (prefill, decode)
    ] == pytest.approx(hop_ms)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pp_comm_ms", -1.0),
        ("decode_pp_comm_ms", float("nan")),
        ("stage_weights", [1.0]),
        ("stage_weights", [0.0, 0.0]),
    ],
)
def test_linear_factory_validates_pipeline_settings(monkeypatch, field, value):
    with pytest.raises(ValueError, match=field):
        _make_predictor(monkeypatch, **{field: value})
