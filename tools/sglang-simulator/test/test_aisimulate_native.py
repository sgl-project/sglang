"""Exercise the simulator's AIS adapter with the actual collector format."""

import json
import math
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
from sglang_simulator.simulation.manager.config import ConfigManager
from sglang_simulator.simulation.types import SchedulerConfig
from sglang_simulator.spec import DataType, ModelInfo
from sglang_simulator.time_predictor import aisimulate as ais
from sglang_simulator.time_predictor.base import ScheduleBatch, ScheduleRequest
from test_baseline_collection_export import (
    _decode_batch,
    _mixed_batch,
    _prefill_batch,
    install_collector,
)
from test_simulation_sglang_serving import ASSETS, EXAMPLES


def _predictor(tmp_path, monkeypatch, **options):
    cfg = json.loads((EXAMPLES / "sim_configs/aisimulate_sol.json").read_text())
    cfg["predictor"] = dict(name="aisimulate", database_mode="SOL", **options)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    monkeypatch.setattr(ConfigManager, "_raw_config", None)
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(tmp_path / "config.json"))
    return ConfigManager.get_inference_time_predictor(
        ModelInfo(model_path=str(ASSETS / "qwen3-8b")),
        ConfigManager.get_accelerator_info(),
        SchedulerConfig(
            data_type=DataType.BF16,
            kv_cache_data_type=DataType.BF16,
            **cfg["scheduler"],
        ),
    )


@pytest.mark.parametrize("mode", ["fpm_regression", "op_level"])
def test_export_tunes_predictor_without_conversion(tmp_path, monkeypatch, mode):
    out = tmp_path / "calibration"
    out.mkdir()
    scheduler, state = install_collector(out, monkeypatch)
    # Supply six distinct samples per SDK workload bucket.
    for n in (64, 128, 256, 384, 512, 1024):
        scheduler.run_batch(_prefill_batch(n))
        scheduler.run_batch(_decode_batch([n + 1]))
        scheduler.run_batch(_mixed_batch(n, n // 2, [n + 1]))
    state.stop_and_export()
    samples = json.loads((out / "TP0.ais_observations.json").read_text())
    trace = (out / "TP0.schedule_batch.jsonl").read_text().splitlines()
    assert [row[0]["wall_time"] for row in samples] == [
        json.loads(line)["iter_latency"] for line in trace
    ]
    predictor = _predictor(
        tmp_path,
        monkeypatch,
        estimation_mode=mode,
        estimator_config={"correction": {"enabled": mode == "op_level"}},
        tune_observations="calibration/TP0.ais_observations.json",
    )
    try:
        metrics = predictor.get_metrics()
        assert metrics["provenance"]["selected_estimation_mode"] == mode
        assert metrics["retained_observations"] > 0
        if mode == "op_level":
            assert metrics["correction_ready_buckets"] > 0
        prefill = ScheduleRequest(256, 128)
        decode = ScheduleRequest(1, 256)
        for batch in (
            ScheduleBatch([prefill], prefill_count=1),
            ScheduleBatch([decode], prefill_count=0),
            ScheduleBatch([prefill, decode], prefill_count=1),
        ):
            latency = predictor.predict_infer_time(batch)
            assert math.isfinite(latency) and latency > 0
    finally:
        predictor._fpm.close()


@pytest.mark.parametrize(
    "requested,selected,corrected,expected_ms",
    [
        ("op_level", "op_level", False, 22),
        ("op_level", "op_level", True, 21),
        ("auto", "fpm_interpolation", False, 21),
    ],
)
def test_only_uncorrected_op_level_adjusts_uneven_prefill(
    tmp_path, monkeypatch, requested, selected, corrected, expected_ms
):
    with patch.object(ais.RustForwardPassPerfModel, "best_available") as make:
        engine = make.return_value
        config = {"correction": {"enabled": corrected}}
        engine.diagnostics.return_value = {
            "provenance": {
                "selected_estimation_mode": selected,
                "config": {"estimator_config": config},
            }
        }
        engine.estimate_forward_pass_time_ms.return_value = 10
        engine.static_phase_diagnostics.return_value = [
            dict(name="context_attention", latency_ms=4),
            dict(name="gemm", latency_ms=6),
        ]
        pred = _predictor(
            tmp_path,
            monkeypatch,
            estimation_mode=requested,
            estimator_config=config,
            systems_paths=["profiles"],
            prefill_scale_factor=2,
            prefill_min_latency=21,
        )
        sent = make.call_args.args[0]
        assert sent["estimation_mode"] == requested
        assert sent["systems_paths"] == [str(tmp_path / "profiles")]
        # Attention work ratio is 1.25. Only the uncorrected estimate becomes
        # (6 + 4 * 1.25) * 2 ms, above the 21 ms floor.
        uneven = ScheduleBatch(
            [ScheduleRequest(1, 0), ScheduleRequest(3, 0)], prefill_count=2
        )
        assert pred.predict_infer_time(uneven) == pytest.approx(expected_ms / 1000)


def test_ais_quantized_deployment_needs_explicit_recipe():
    from sglang_simulator.simulation.sglang.utils import resolve_scheduler_config

    with pytest.raises(ValueError, match="quantized deployment"):
        resolve_scheduler_config(NS(), NS(quantization="fp8"), ais_overrides={})
    with pytest.raises(ValueError, match="text-only"):
        resolve_scheduler_config(NS(), NS(is_multimodal=True), ais_overrides={})
