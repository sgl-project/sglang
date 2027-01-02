"""Independent Prefill and Decode calibration, CLI and prediction contracts."""

import json
import subprocess
import sys

import joblib
import pytest

from sglang_simulator.simulation.manager import ConfigManager
from sglang_simulator.time_predictor.base import ScheduleBatch, ScheduleRequest
from sglang_simulator.time_predictor.ml import MLTimePredictor
from sglang_simulator.tools.train_ml_time_predictor import calibrate


def write_run(root, mode, *, ranks=1, steps=6, advance=2):
    root.mkdir()
    paths = []
    for rank in range(ranks):
        path = root / f"TP{rank * 2}-ADP{rank}.schedule_batch.jsonl"
        paths.append(path)
        with path.open("w") as stream:
            for i in range(steps):
                req = {
                    "prefix_indices_len": 10 + i * advance,
                    "rid": str(rank),
                    "extend_input_len": i + 1 if mode == 1 else 1,
                }
                if mode != 1:
                    req["decode_batch_idx"] = i + 1
                idle = rank > 0 and i % 2 == 0
                row = {
                    "step_id": i,
                    "attn_dp_rank": rank,
                    "attn_dp_size": ranks,
                    "start_timestamp": 100 + i,
                    "iter_latency": (10 + rank + i) / 1000,
                    "forward_mode": 4 if idle else mode,
                    "request_infos": [] if idle else [req],
                }
                print(json.dumps(row), file=stream)
    return paths


def test_calibrate_both_roles_and_load_in_simulator(tmp_path):
    output = tmp_path / "out"
    for phase, mode in [("prefill", 1), ("decode", 2)]:
        root = tmp_path / phase
        write_run(root, mode, ranks=2)
        (root / "TP1.schedule_batch.jsonl").write_text("ignored TP peer")
        subprocess.run(
            [
                sys.executable,
                "-m",
                calibrate.__name__,
                "--phase",
                phase,
                "--data-root",
                str(root),
                "--out-dir",
                str(output),
                "--window",
                "0",
                "5",
                f"--cuda-graph-bs-{phase}",
                "4",
                "2",
                "4",
            ],
            check=True,
        )
    predictor = {}
    for phase in ("prefill", "decode"):
        summary = json.loads((output / f"{phase}_summary.json").read_text())
        assert summary["final_fit_rows"] == 4
        assert summary["train_rows"] == summary["test_rows"] == 2
        assert set(summary["metrics"]) == {"MAE_ms", "MAPE_pct"}
        assert summary[f"cuda_graph_bs_{phase}"] == [2, 4]
        config = json.loads((output / f"{phase}.json").read_text())
        assert set(config) == {"predictor"}
        predictor.update(config["predictor"])
    for phase in ("prefill", "decode"):
        path = ConfigManager.select_ml_database_path(predictor, phase)
        assert path == str(output / f"{phase}.pkl")
        assert tuple(joblib.load(path)["model"].cuda_graph_bs) == (2, 4)
        model = MLTimePredictor(None, None, None, path)
        batch = ScheduleBatch([ScheduleRequest(3, 14)], prefill=phase == "prefill")
        assert model.predict_step((batch, ScheduleBatch([]))) > 0


def test_independent_runs_reset_requests_and_exclude_evaluation(tmp_path):
    args = ["--phase", "decode", "--out-dir", str(tmp_path), "--verify-width", "3"]
    for name in ("a", "b", "test"):
        root = tmp_path / name
        write_run(root, 2, steps=4, advance=3 if name == "test" else 2)
        args.extend(
            ["--test-data-root" if name == "test" else "--data-root", str(root)]
        )
    calibrate.main([*args, "--window", "0", "4"])
    report = json.loads((tmp_path / "decode_summary.json").read_text())
    assert report["split"] == "independent"
    assert report["train_rows"] == report["final_fit_rows"] == 6
    assert report["test_rows"] == 4
    config = json.loads((tmp_path / "decode.json").read_text())
    assert config["spec_correct_drafts_histogram"] == [0, 4, 0]
    with pytest.raises(ValueError, match="overlapping"):
        calibrate.main([*args, "--test-data-root", str(tmp_path / "a")])
