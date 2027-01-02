"""Unit tests for training ML latency models (v1, v2 mixed-batch, and per-stage PP)."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from sglang_simulator.simulation.types import SchedulerConfig
from sglang_simulator.spec import AcceleratorInfo, ModelInfo
from sglang_simulator.time_predictor.base import ScheduleBatch, ScheduleRequest
from sglang_simulator.time_predictor.ml import MLTimePredictor
from sglang_simulator.time_predictor.ml_features import ML_FEATURE_NAMES_V2
from sglang_simulator.tools.collect_baseline.hooks import _batch_prefill_count
from sglang_simulator.tools.train_ml_time_predictor import train as trainer


def test_train_and_predict(tmp_path):
    example = Path(trainer.__file__).with_name("example_steps.jsonl")
    output = tmp_path / "models"
    trainer.main(["--data-root", str(example), "--out-dir", str(output)])

    summary = json.loads((output / "summary.json").read_text())
    assert summary["train_rows"] > 0 and summary["test_rows"] > 0
    assert summary["train_rows"] + summary["test_rows"] == summary["final_fit_rows"]
    assert summary["feature_schema"] == "v1"
    assert set(summary["metrics"]) == {"l2", "p50"}

    batch = ScheduleBatch(
        [
            ScheduleRequest(extend_length=4, past_kv_length=12),
            ScheduleRequest(extend_length=8, past_kv_length=0),
        ]
    )
    for loss in ("l2", "p50"):
        model = output / f"latency_model_hgbmono_{loss}.pkl"
        predictor = MLTimePredictor(None, None, None, str(model))
        latency = predictor.predict_infer_time(batch)
        assert math.isfinite(latency) and latency > 0

        scaled = MLTimePredictor(
            None, None, None, str(model), prefill_scale_factor=2, decode_scale_factor=3
        )
        verify = ScheduleBatch([ScheduleRequest(4, 12)], prefill=False)
        cached_prefill = ScheduleBatch([ScheduleRequest(1, 12)], prefill=True)
        for step, factor in ((verify, 3), (cached_prefill, 2)):
            assert scaled.predict_infer_time(
                step
            ) == factor * predictor.predict_infer_time(step)


def _write_stage_steps(path: Path, *, pp_rank: int, pp_size: int, base_s: float):
    rows = []
    # Mix of pure EXTEND (including 1-token tail), DECODE, and MIXED batches.
    for i in range(6):
        ext = 1 if i == 0 else 64 * (i + 1)
        past = 512 if i == 0 else 128 * i
        rows.append(
            {
                "forward_mode": 1,
                "prefill_count": 1,
                "pp_rank": pp_rank,
                "pp_size": pp_size,
                "request_infos": [
                    {
                        "rid": f"e{i}",
                        "extend_input_len": ext,
                        "prefix_indices_len": past,
                    }
                ],
                "iter_latency": base_s + 0.002 * (i + 1),
            }
        )
    for i in range(6):
        rows.append(
            {
                "forward_mode": 2,
                "prefill_count": 0,
                "pp_rank": pp_rank,
                "pp_size": pp_size,
                "request_infos": [
                    {
                        "rid": f"d{i}_0",
                        "extend_input_len": 1,
                        "prefix_indices_len": 256 * (i + 1),
                    },
                    {
                        "rid": f"d{i}_1",
                        "extend_input_len": 1,
                        "prefix_indices_len": 128 * (i + 1),
                    },
                ],
                "iter_latency": base_s * 0.4 + 0.0005 * (i + 1),
            }
        )
    for i in range(4):
        rows.append(
            {
                "forward_mode": 3,
                "prefill_count": 1,
                "pp_rank": pp_rank,
                "pp_size": pp_size,
                "request_infos": [
                    {
                        "rid": f"m{i}_p",
                        "extend_input_len": 1,
                        "prefix_indices_len": 1024,
                    },
                    {
                        "rid": f"m{i}_d",
                        "extend_input_len": 1,
                        "prefix_indices_len": 512,
                    },
                ],
                "iter_latency": base_s * 0.8 + 0.001 * (i + 1),
            }
        )
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_train_v2_and_per_stage_pp_bundles(tmp_path):
    collect_dir = tmp_path / "baseline_pp2"
    collect_dir.mkdir()
    _write_stage_steps(
        collect_dir / "TP0-PP0.schedule_batch.jsonl",
        pp_rank=0,
        pp_size=2,
        base_s=0.020,
    )
    _write_stage_steps(
        collect_dir / "TP0-PP1.schedule_batch.jsonl",
        pp_rank=1,
        pp_size=2,
        base_s=0.060,
    )

    # Omitting --pp-rank on a multi-stage directory fails fast instead of mixing stages.
    with pytest.raises(ValueError, match="Multiple pipeline stages detected"):
        trainer.main(
            [
                "--data-root",
                str(collect_dir),
                "--forward-modes",
                "1",
                "2",
                "3",
                "--feature-schema",
                "v2",
                "--loss",
                "l2",
                "--out-dir",
                str(tmp_path / "mixed_fail"),
            ]
        )

    stage_models = []
    for rank in (0, 1):
        out_dir = tmp_path / f"pp{rank}_model"
        trainer.main(
            [
                "--data-root",
                str(collect_dir),
                "--pp-rank",
                str(rank),
                "--forward-modes",
                "1",
                "2",
                "3",
                "--feature-schema",
                "v2",
                "--fit",
                "phase-log",
                "--loss",
                "l2",
                "--out-dir",
                str(out_dir),
            ]
        )
        summary = json.loads((out_dir / "summary.json").read_text())
        assert summary["feature_schema"] == "v2"
        assert summary["pp_rank"] == rank
        assert summary["final_fit_rows"] == 16
        model_path = out_dir / "latency_model_hgbmono_l2.pkl"
        stage_models.append(str(model_path))

    # Load both v2 stage bundles into MLTimePredictor and verify distinct stage estimates.
    import joblib

    assert joblib.load(stage_models[0])["features"] == list(ML_FEATURE_NAMES_V2)
    pred = MLTimePredictor(
        ModelInfo(model_path="stub", num_hidden_layers=60, hidden_size=4096),
        AcceleratorInfo(
            name="stub_hw", vendor="stub", hbm_capacity_gb=80, hbm_bandwidth_gb=2000
        ),
        SchedulerConfig(server_info=SimpleNamespace(pp_size=2)),
        stage_database_paths=stage_models,
        pp_comm_ms=3.0,
    )
    extend_one = ScheduleBatch([ScheduleRequest(1, 512)], prefill=True, prefill_count=1)
    decode_batch = ScheduleBatch(
        [ScheduleRequest(1, 512), ScheduleRequest(1, 256)],
        prefill=False,
        prefill_count=0,
    )
    mixed_batch = ScheduleBatch(
        [ScheduleRequest(1, 1024), ScheduleRequest(1, 512)],
        prefill=True,
        prefill_count=1,
    )
    for batch in (extend_one, decode_batch, mixed_batch):
        s0 = pred.predict_stage_time(batch, pp_rank=0, pp_size=2)
        s1 = pred.predict_stage_time(batch, pp_rank=1, pp_size=2)
        assert math.isfinite(s0) and math.isfinite(s1)
        assert s1 > s0 > 0


def test_collect_baseline_batch_prefill_count():
    ext_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_mixed=lambda: False,
            is_extend_without_speculative=lambda: True,
        ),
        decoding_reqs=None,
    )
    assert _batch_prefill_count(ext_batch, 3) == 3

    dec_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_mixed=lambda: False,
            is_extend_without_speculative=lambda: False,
        ),
        decoding_reqs=None,
    )
    assert _batch_prefill_count(dec_batch, 4) == 0

    mixed_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_mixed=lambda: True,
            is_extend_without_speculative=lambda: False,
        ),
        mix_running_indices_cpu=[1, 2],
    )
    assert _batch_prefill_count(mixed_batch, 3) == 1


def test_pp_rank_filter_excludes_untagged_files_and_rows(tmp_path):
    mixed_dir = tmp_path / "mixed"
    mixed_dir.mkdir()
    untagged_row = {
        "forward_mode": 1,
        "prefill_count": 1,
        "request_infos": [
            {"rid": "u0", "extend_input_len": 128, "prefix_indices_len": 0}
        ],
        "iter_latency": 0.100,
    }
    pp1_row = {
        "forward_mode": 1,
        "prefill_count": 1,
        "pp_rank": 1,
        "pp_size": 2,
        "request_infos": [
            {"rid": "p0", "extend_input_len": 128, "prefix_indices_len": 0}
        ],
        "iter_latency": 0.010,
    }
    (mixed_dir / "TP0.schedule_batch.jsonl").write_text(
        json.dumps(untagged_row) + "\n", encoding="utf-8"
    )
    (mixed_dir / "TP0-PP1.schedule_batch.jsonl").write_text(
        json.dumps(pp1_row) + "\n", encoding="utf-8"
    )

    rows, skipped = trainer.load_rows(
        [str(mixed_dir)], [1], 30.0, feature_schema="v2", pp_rank=1
    )
    assert [r[2] for r in rows] == pytest.approx([0.010])
    assert skipped.get("pp_rank") == 1

    # Pure legacy (untagged) directory with --pp-rank must reject rather than load untagged rows.
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    (legacy_dir / "TP0.schedule_batch.jsonl").write_text(
        json.dumps(untagged_row) + "\n", encoding="utf-8"
    )
    rows_none, skipped_none = trainer.load_rows(
        [str(legacy_dir)], [1], 30.0, feature_schema="v2", pp_rank=1
    )
    assert rows_none == []
    assert skipped_none.get("pp_rank") == 1
    with pytest.raises(ValueError, match="no usable training rows"):
        trainer.main(
            [
                "--data-root",
                str(legacy_dir),
                "--pp-rank",
                "1",
                "--out-dir",
                str(tmp_path / "legacy_fail"),
            ]
        )

    # Without --pp-rank, legacy untagged directory continues to load normally.
    rows_legacy, _ = trainer.load_rows([str(legacy_dir)], [1], 30.0)
    assert [r[2] for r in rows_legacy] == pytest.approx([0.100])


class _PhaseConstReg:
    last_rows: list[list[float]] = []

    def __init__(self, val: float):
        self.val = val

    def predict(self, rows):
        _PhaseConstReg.last_rows = [list(r) for r in rows]
        return [self.val for _ in rows]


def test_v1_and_v2_align_single_token_extend_phase_between_train_and_inference(
    tmp_path,
):
    import joblib

    step_file = tmp_path / "TP0.schedule_batch.jsonl"
    row = {
        "forward_mode": 1,
        "prefill_count": 1,
        "request_infos": [
            {"rid": "e1", "extend_input_len": 1, "prefix_indices_len": 1023}
        ],
        "iter_latency": 0.080,
    }
    step_file.write_text(json.dumps(row) + "\n", encoding="utf-8")
    batch = ScheduleBatch([ScheduleRequest(1, 1023)], prefill=True, prefill_count=1)

    for schema_name in ("v1", "v2"):
        rows, _ = trainer.load_rows(
            [str(step_file)], [1, 2], 30.0, feature_schema=schema_name
        )
        assert len(rows) == 1
        train_feats = rows[0][1]
        # Both v1 and v2 mark a 1-token EXTEND as prefill (is_decode=0, is_prefill=1).
        assert train_feats[16:18] == [0, 1]

        feature_names = trainer._resolve_feature_names(rows, schema_name)
        bundle = {
            "features": list(feature_names),
            "model": _PhaseConstReg(0.080),
            "decode_model": _PhaseConstReg(0.005),
        }
        bundle_path = tmp_path / f"phase_{schema_name}.pkl"
        joblib.dump(bundle, bundle_path)

        # Training-side phase-log predictor selects prefill model (0.080), not decode (0.005).
        train_pred = trainer.predict_bundle(bundle, trainer.as_arrays(rows)[0])
        assert train_pred[0] == pytest.approx(0.080)

        # Inference-side MLTimePredictor produces identical features and selects prefill model.
        ml_pred = MLTimePredictor(None, None, None, str(bundle_path))
        _PhaseConstReg.last_rows = []
        assert ml_pred.predict_infer_time(batch) == pytest.approx(0.080)
        assert _PhaseConstReg.last_rows == [train_feats]


def test_pp_rank_filter_aligns_latency_training_and_draft_profile(tmp_path):
    # Single untagged filename mixing PP0 (16 steps) and PP1 (16 steps) with distinct RIDs.
    mixed = tmp_path / "mixed_pp"
    mixed.mkdir()
    lines = []
    for i in range(16):
        lines.append(
            json.dumps(
                {
                    "forward_mode": 2,
                    "pp_rank": 0,
                    "pp_size": 2,
                    "verify_width": 4,
                    "request_infos": [
                        {
                            "rid": f"pp0-{i}",
                            "extend_input_len": 4,
                            "prefix_indices_len": 128 + i,
                        }
                    ],
                    "iter_latency": 0.010,
                    "committed": [4],
                    "verify_ct": [1],
                }
            )
        )
        lines.append(
            json.dumps(
                {
                    "forward_mode": 2,
                    "pp_rank": 1,
                    "pp_size": 2,
                    "verify_width": 6,
                    "request_infos": [
                        {
                            "rid": f"pp1-{i}",
                            "extend_input_len": 4,
                            "prefix_indices_len": 128 + i,
                        }
                    ],
                    "iter_latency": 0.020,
                    "committed": [2],
                    "verify_ct": [1],
                }
            )
        )
    (mixed / "TP0.schedule_batch.jsonl").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    out_dir = tmp_path / "out_pp0"
    trainer.main(
        [
            "--data-root",
            str(mixed),
            "--out-dir",
            str(out_dir),
            "--forward-modes",
            "2",
            "--pp-rank",
            "0",
        ]
    )
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["final_fit_rows"] == 16
    assert summary["draft_profile"]["num_steps"] == 16
    assert summary["draft_profile"]["spec_correct_drafts_histogram"] == [0, 0, 0, 16]


def test_mixed_verify_widths_rejected_before_training(tmp_path):
    paths = []
    for width in (4, 6):
        path = tmp_path / f"width-{width}.jsonl"
        path.write_text(
            json.dumps(
                {
                    "forward_mode": 2,
                    "verify_width": width,
                    "request_infos": [{"rid": f"r-{width}"}],
                    "committed": [width],
                    "verify_ct": [1],
                }
            )
        )
        paths.append(str(path))

    example = Path(trainer.__file__).with_name("example_steps.jsonl")
    output = tmp_path / "out"
    with pytest.raises(ValueError, match=r"verify_width.*4.*6"):
        trainer.main(
            [
                "--data-root",
                str(example),
                "--out-dir",
                str(output),
                "--draft-profile-data-root",
                *paths,
            ]
        )
    assert not list(output.glob("*"))
