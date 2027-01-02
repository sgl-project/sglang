import gc
import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

import sglang.multimodal_gen.runtime.managers.gpu_worker as gpu_worker_module
import sglang.multimodal_gen.runtime.managers.memory_managers.component_manager as component_manager_module
import sglang.multimodal_gen.runtime.observability.perf_logger as perf_logger_module
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.disaggregation.orchestrator import (
    _deserialize_request_metrics,
)
from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
    HostPinBudget,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    WarmupPhasePeak,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.planner import (
    current_placement_reserve_shortfall_bytes,
    plan_auto_residency,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    COMPONENT_OFFLOAD,
    LAYERWISE_OFFLOAD,
    RESIDENT,
    SNAPSHOT_OFFLOAD,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.strategies import (
    ComponentResidencyStrategy,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
    DEFAULT_H2D_BANDWIDTH,
    GIB_BYTES,
    DefaultWorkload,
    H2DBandwidth,
    WarmupMemoryRecord,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.workload import (
    estimate_allocator_headroom_bytes,
    estimate_default_workload_timing,
)
from sglang.multimodal_gen.runtime.observability.perf_logger import (
    MemorySnapshot,
    PerformanceLogger,
    RequestMetrics,
    RequestPerfRecord,
    StageProfiler,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import DenoisingStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2.denoising_av import (
    LTX2RefinementStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.denoising import (
    MiniMaxH3DenoisingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.text_encoding import (
    TextEncodingStage,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.test.server.conftest import _write_results_json
from sglang.multimodal_gen.test.server.test_server_utils import PerformanceValidator
from sglang.multimodal_gen.test.server.testcase_configs import (
    BaselineConfig,
    PerformanceSummary,
    ScenarioConfig,
    ToleranceConfig,
)
from sglang.multimodal_gen.test.test_utils import read_perf_logs


@pytest.fixture(autouse=True)
def _isolate_global_component_residency_manager(monkeypatch):
    # Worker paths exercised here create the process-global residency manager
    # for their fake pipeline; leaving it behind hands its modules to later
    # tests (the worker prefers the global manager's placement modules).
    monkeypatch.setattr(
        component_manager_module, "_GLOBAL_COMPONENT_RESIDENCY_MANAGER", None
    )


def _perf_record(memory_snapshots: dict[str, dict]) -> RequestPerfRecord:
    return RequestPerfRecord(
        request_id="request",
        commit_hash="commit",
        tag="test",
        stages=[],
        steps=[],
        total_duration_ms=1.0,
        memory_snapshots=memory_snapshots,
    )


@pytest.mark.parametrize("replica_size", [1, 2])
@pytest.mark.parametrize("propagate", [False, True])
def test_forward_oom_cannot_reuse_a_multi_rank_replica(
    replica_size, propagate, monkeypatch
):
    worker = GPUWorker.__new__(GPUWorker)
    worker.is_output_rank = True
    worker._realtime_sessions = SimpleNamespace(attach=Mock())
    worker._release_warmup_pool = Mock()
    worker._record_output_peak_memory = Mock()
    monkeypatch.setattr(current_platform, "is_cpu", lambda: True)
    monkeypatch.setattr(
        gpu_worker_module,
        "get_replica_group",
        lambda: SimpleNamespace(world_size=replica_size),
    )
    req = SimpleNamespace(is_warmup=False, extra={})
    oom = torch.OutOfMemoryError("allocator OOM")

    def fail_forward():
        assert not gc.isenabled()
        raise oom

    def run():
        return worker._execute_forward_common(
            req,
            forward_fn=fail_forward,
            log_reqs=[],
            return_req=False,
            save_output_paths=Mock(),
            error_context="test",
            propagate_forward_errors=propagate,
        )

    gc_enabled = gc.isenabled()
    if replica_size > 1:
        # Must escape the scheduler's request-level `except Exception` handlers.
        with pytest.raises(SystemExit, match="restart"):
            run()
        worker._record_output_peak_memory.assert_not_called()
    elif propagate:
        with pytest.raises(torch.OutOfMemoryError):
            run()
    else:
        assert "allocator OOM" in run().error
    assert gc.isenabled() == gc_enabled


@pytest.mark.parametrize("is_output_rank", [False, True])
@pytest.mark.parametrize("is_warmup", [False, True])
def test_worker_perf_dump_has_one_writer_per_replica(
    is_output_rank, is_warmup, monkeypatch, tmp_path
):
    worker = GPUWorker.__new__(GPUWorker)
    worker.is_output_rank = is_output_rank
    worker.server_args = SimpleNamespace(model_path="test-model")
    worker._realtime_sessions = SimpleNamespace(attach=Mock())
    worker._release_warmup_pool = Mock()
    worker._materialize_output_transport = Mock()
    worker._record_output_peak_memory = Mock()
    worker._record_replica_peak_memory = Mock()
    monkeypatch.setattr(current_platform, "is_cpu", lambda: True)
    monkeypatch.setattr(perf_logger_module, "get_git_commit_hash", lambda: "test")
    monkeypatch.setattr(PerformanceLogger, "log_request_summary", Mock())

    path = tmp_path / "perf.json"
    path.write_text('{"writer": "output-rank"}')
    metrics = RequestMetrics("request")
    output = OutputBatch(metrics=metrics)
    req = SimpleNamespace(
        request_id="request",
        is_warmup=is_warmup,
        extra={},
        suppress_logs=True,
        perf_dump_path=str(path),
    )
    result = worker._execute_forward_common(
        req,
        forward_fn=lambda: output,
        log_reqs=[],
        return_req=False,
        save_output_paths=Mock(),
        error_context="test",
    )

    assert result is output
    assert result.error is None
    report = json.loads(path.read_text())
    if is_output_rank and not is_warmup:
        assert report["request_id"] == "request"
        assert report["tag"] == "server_perf_dump"
        assert report["meta"] == {"model": "test-model"}
    else:
        assert report == {"writer": "output-rank"}
    # non-output ranks must still participate in the replica's memory reduction
    if is_warmup:
        worker._record_replica_peak_memory.assert_not_called()
    else:
        worker._record_replica_peak_memory.assert_called_once_with([metrics])


@pytest.mark.parametrize("roundtrip", [False, True])
@pytest.mark.parametrize(
    "stage_class,profile_name,is_denoising",
    [
        (DenoisingStage, "DenoisingStage", True),
        (MiniMaxH3DenoisingStage, "MiniMaxH3DenoisingStage", True),
        (LTX2RefinementStage, "LTX2RefinementStage", True),
        (LTX2RefinementStage, "custom_refinement", True),
        (DenoisingStage, "BeforeDenoisingStage", True),
        (TextEncodingStage, "BeforeDenoisingStage", False),
        (TextEncodingStage, "TextEncodingStage", False),
    ],
)
def test_stage_role_reaches_performance_guard(
    stage_class, profile_name, is_denoising, roundtrip, monkeypatch, tmp_path
):
    # skip model construction and kernels, retaining the real stage role,
    # call boundary, profiler, log writer/reader and threshold validator
    stage = stage_class.__new__(stage_class)
    stage.server_args = SimpleNamespace(
        enable_layerwise_nvtx_marker=False, comfyui_mode=False
    )
    stage.set_profile_stage_name(profile_name)
    monkeypatch.setattr(stage, "forward", lambda batch, args: batch)
    monkeypatch.setattr(
        stage, "verify_input", PipelineStage.verify_input.__get__(stage)
    )
    monkeypatch.setattr(
        stage, "verify_output", PipelineStage.verify_output.__get__(stage)
    )
    monkeypatch.setattr(current_platform, "get_available_gpu_memory", lambda **_: 100)
    monkeypatch.setattr(current_platform, "is_hip", lambda: False)
    monkeypatch.setenv("SGLANG_PERF_LOG_DIR", str(tmp_path))
    monkeypatch.setattr(perf_logger_module, "get_is_main_process", lambda: True)
    monkeypatch.setattr(perf_logger_module, "get_git_commit_hash", lambda: "test")
    metrics = RequestMetrics("stage-role")
    batch = SimpleNamespace(is_warmup=False, metrics=metrics, perf_dump_path="metrics")
    with patch.object(perf_logger_module.time, "perf_counter", side_effect=[10, 11.5]):
        assert stage(batch, stage.server_args) is batch
    metrics.total_duration_ms = 1500
    if roundtrip:
        metrics = _deserialize_request_metrics(
            json.loads(json.dumps(metrics.to_dict()))
        )
    PerformanceLogger.log_request_summary(metrics)
    (record,) = read_perf_logs(tmp_path / "performance.log")
    assert record.stages == [
        {
            "name": profile_name,
            "execution_time_ms": 1500.0,
            "is_denoising": is_denoising,
        }
    ]
    validator = PerformanceValidator(
        ScenarioConfig({profile_name: 1000}, {}, 1500, 1, 1),
        ToleranceConfig(0.25, 0.25, 0.8, 0.3, 0.2),
        (),
    )
    summary = validator.collect_metrics(record)
    if is_denoising:
        with pytest.raises(AssertionError, match="Stage '"):
            validator._validate_stages(summary)
    else:
        validator._validate_stages(summary)


def test_empty_perf_log_dir_disables_the_performance_log(monkeypatch, capsys):
    """SGLANG_PERF_LOG_DIR="" turns the performance log off; the writer must not
    try to create "" and warn on stderr for every request."""
    monkeypatch.setenv("SGLANG_PERF_LOG_DIR", "")
    monkeypatch.setattr(perf_logger_module, "get_is_main_process", lambda: True)
    monkeypatch.setattr(perf_logger_module, "get_git_commit_hash", lambda: "test")

    PerformanceLogger.log_request_summary(RequestMetrics("no-log"))

    assert capsys.readouterr().err == ""


def test_performance_summary_separates_load_and_runtime_peaks():
    summary = PerformanceSummary.from_req_perf_record(
        _perf_record(
            {
                "after_forward": {"peak_reserved_mb": 1024.0},
                "load_peak": {"peak_reserved_mb": 4096.0, "peak_allocated_mb": 3900.0},
                "runtime_peak": {
                    "peak_reserved_mb": 3072.0,
                    "peak_allocated_mb": 2900.0,
                },
            }
        ),
        step_fractions=(),
    )

    assert summary.load_peak_vram_mb == 4096.0
    assert summary.runtime_peak_vram_mb == 3072.0
    assert summary.load_peak_allocated_mb == 3900.0
    assert summary.runtime_peak_allocated_mb == 2900.0


def test_worker_records_replica_load_and_runtime_peaks():
    worker = GPUWorker.__new__(GPUWorker)
    worker.local_rank = 0
    worker.is_output_rank = True
    worker._load_peak_reserved_mb = 4096.0
    worker._runtime_peak_reserved_mb = 0.0
    worker._warmup_peak_reserved_mb = 0.0
    worker._load_peak_allocated_mb = 3000.0
    worker._runtime_peak_allocated_mb = 0.0
    output = OutputBatch()
    metrics = RequestMetrics("request")
    replica_group = SimpleNamespace(world_size=2, cpu_group=object())
    reduced = []

    def all_reduce(tensor, op, group):
        # five host counters over the gloo group, never a device collective
        assert tensor.device.type == "cpu"
        assert op == torch.distributed.ReduceOp.MAX
        assert group is replica_group.cpu_group
        reduced.append(tensor.tolist())
        tensor.copy_(
            torch.tensor([5120.0, 3584.0, 6144.0, 3500.0, 2560.0], dtype=torch.float64)
        )

    snapshots = [
        MemorySnapshot(0.0, 0.0, 2048.0, 3072.0),
        MemorySnapshot(0.0, 0.0, 2048.0, 3072.0),
    ]

    with (
        patch.object(current_platform, "is_cpu", return_value=False),
        patch.object(current_platform, "is_cuda", return_value=True),
        patch.object(current_platform, "get_device", return_value=torch.device("cpu")),
        patch.object(
            gpu_worker_module, "capture_memory_snapshot", side_effect=snapshots
        ),
        patch.object(
            gpu_worker_module, "get_replica_group", return_value=replica_group
        ),
        patch.object(
            gpu_worker_module.torch.distributed, "all_reduce", side_effect=all_reduce
        ),
    ):
        worker._record_output_peak_memory(output)
        worker._record_replica_peak_memory([metrics])

    assert output.peak_memory_mb == 3072.0
    assert worker._load_peak_reserved_mb == 4096.0
    assert worker._runtime_peak_reserved_mb == 3072.0
    assert worker._runtime_peak_allocated_mb == 2048.0
    assert metrics.memory_snapshots["load_peak"].peak_reserved_mb == 5120.0
    assert metrics.memory_snapshots["runtime_peak"].peak_reserved_mb == 3584.0
    assert metrics.memory_snapshots["load_peak"].peak_allocated_mb == 3500.0
    assert metrics.memory_snapshots["runtime_peak"].peak_allocated_mb == 2560.0
    assert metrics.memory_snapshots["warmup_peak"].peak_reserved_mb == 6144.0
    assert reduced == [[4096.0, 3072.0, 0.0, 3000.0, 2048.0]]


def test_server_warmup_preserves_peak_after_managed_stage_timeline():
    worker = GPUWorker.__new__(GPUWorker)
    worker._auto_residency_warmup_records = []
    worker.pipeline = None
    residency_manager = Mock()
    residency_manager.take_warmup_phase_peaks.return_value = {
        "0:denoise:use:transformer": WarmupPhasePeak(
            ("transformer",), 8, reserved_bytes=24
        )
    }
    residency_manager.current_device_components.return_value = ("vae",)
    device_module = Mock()
    device_module.max_memory_allocated.return_value = 9
    device_module.max_memory_reserved.return_value = 12
    with (
        patch.object(torch, "get_device_module", return_value=device_module),
        patch.object(
            gpu_worker_module,
            "peek_global_component_residency_manager",
            return_value=residency_manager,
        ),
    ):
        worker._record_server_warmup_memory(
            req=SimpleNamespace(metrics=None),
            workload=(128, 96, 9, 4),
            baseline_allocated_bytes=3,
            baseline_reserved_bytes=3,
            succeeded=True,
        )

    record = worker._auto_residency_warmup_records[0]
    assert record.peak_allocated_bytes == 9
    assert record.peak_reserved_bytes == 24
    assert (record.width, record.height, record.num_frames) == (128, 96, 9)
    assert record.num_inference_steps == 4
    assert record.phase_peak_allocated_bytes == {
        "0:denoise:use:transformer": 8,
        "request:untracked": 9,
    }
    assert record.phase_active_components["request:untracked"] == ("vae",)


def test_server_warmup_does_not_treat_allocator_cache_as_untracked_live_memory():
    worker = GPUWorker.__new__(GPUWorker)
    worker._auto_residency_warmup_records = []
    worker.pipeline = None
    residency_manager = Mock()
    residency_manager.take_warmup_phase_peaks.return_value = {
        "0:denoise:use:transformer": WarmupPhasePeak(("transformer",), 8)
    }
    device_module = Mock()
    device_module.max_memory_allocated.return_value = 8
    device_module.max_memory_reserved.return_value = 12
    with (
        patch.object(torch, "get_device_module", return_value=device_module),
        patch.object(
            gpu_worker_module,
            "peek_global_component_residency_manager",
            return_value=residency_manager,
        ),
    ):
        worker._record_server_warmup_memory(
            req=SimpleNamespace(metrics=None),
            workload=(64, 64, 1, 1),
            baseline_allocated_bytes=3,
            baseline_reserved_bytes=12,
            succeeded=True,
        )

    record = worker._auto_residency_warmup_records[0]
    assert record.peak_allocated_bytes == 8
    assert "request:untracked" not in record.phase_peak_allocated_bytes


def test_server_warmup_preserves_earlier_phase_reserved_peak():
    worker = GPUWorker.__new__(GPUWorker)
    worker._auto_residency_warmup_records = []
    worker.pipeline = None
    residency_manager = Mock()
    residency_manager.take_warmup_phase_peaks.return_value = {
        "0:denoise:use:transformer": WarmupPhasePeak(
            ("transformer",),
            20,
            used_components=("transformer",),
            reserved_bytes=24,
        ),
        "1:decode:use:vae": WarmupPhasePeak(
            ("vae",),
            10,
            used_components=("vae",),
            reserved_bytes=12,
        ),
    }
    device_module = Mock()
    device_module.max_memory_allocated.return_value = 10
    device_module.max_memory_reserved.return_value = 12
    with (
        patch.object(torch, "get_device_module", return_value=device_module),
        patch.object(
            gpu_worker_module,
            "peek_global_component_residency_manager",
            return_value=residency_manager,
        ),
    ):
        worker._record_server_warmup_memory(
            req=SimpleNamespace(metrics=None),
            workload=(128, 128, 1, 4),
            baseline_allocated_bytes=3,
            baseline_reserved_bytes=4,
            succeeded=True,
        )

    (record,) = worker._auto_residency_warmup_records
    assert record.peak_allocated_bytes == 20
    assert record.peak_reserved_bytes == 24
    assert estimate_allocator_headroom_bytes(records=[record], target_units=None) == 4


def test_baseline_config_loads_per_scenario_peak_vram(tmp_path):
    path = tmp_path / "baseline.json"
    path.write_text(
        json.dumps(
            {
                "tolerances": {
                    "pr_test": {
                        "e2e": 0.25,
                        "denoise_stage": 0.25,
                        "non_denoise_stage": 0.8,
                        "denoise_step": 0.3,
                        "denoise_agg": 0.2,
                        "load_peak_vram": 0.01,
                        "runtime_peak_vram": 0.02,
                    }
                },
                "sampling": {"step_fractions": [0.0, 1.0]},
                "scenarios": {
                    "case": {
                        "stages_ms": {},
                        "denoise_step_ms": {},
                        "expected_e2e_ms": 1.0,
                        "expected_avg_denoise_ms": 1.0,
                        "expected_median_denoise_ms": 1.0,
                        "load_peak_vram_mb": 1234.5,
                        "runtime_peak_vram_mb": 2345.6,
                        "runtime_peak_allocated_mb": 2000.5,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    config = BaselineConfig.load(path)

    scenario = config.scenarios["case"]
    assert scenario.load_peak_vram_mb == 1234.5
    assert scenario.runtime_peak_vram_mb == 2345.6
    assert scenario.load_peak_allocated_mb is None
    assert scenario.runtime_peak_allocated_mb == 2000.5
    assert config.tolerances.load_peak_vram == 0.01
    assert config.tolerances.runtime_peak_vram == 0.02
    assert config.tolerances.load is None


def test_peak_vram_validation_uses_independent_tolerances():
    validator = PerformanceValidator(
        scenario=ScenarioConfig({}, {}, 0.0, 0.0, 0.0),
        tolerances=ToleranceConfig(
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            load_peak_vram=0.01,
            runtime_peak_vram=0.02,
        ),
        step_fractions=(),
    )
    load_regression = PerformanceSummary(
        0.0,
        0.0,
        0.0,
        {},
        [],
        {},
        {},
        load_peak_vram_mb=10_129.0,
        runtime_peak_vram_mb=10_000.0,
    )
    runtime_regression = PerformanceSummary(
        0.0,
        0.0,
        0.0,
        {},
        [],
        {},
        {},
        load_peak_vram_mb=10_000.0,
        runtime_peak_vram_mb=10_201.0,
    )

    with patch.object(current_platform, "is_hip", return_value=False):
        with pytest.raises(AssertionError, match="Load Peak VRAM"):
            validator.validate_peak_vram(load_regression, 10_000.0, 10_000.0)
        with pytest.raises(AssertionError, match="Runtime Peak VRAM"):
            validator.validate_peak_vram(runtime_regression, 10_000.0, 10_000.0)


@pytest.mark.parametrize("phase", ["load", "warmup", "serving"])
def test_auto_placement_requires_device_headroom_in_each_phase(phase):
    floors = {"load": 8192, "warmup": 6144, "serving": 4096}
    scenario = ScenarioConfig({}, {}, 0, 0, 0, min_free_vram_mb=floors)
    validator = PerformanceValidator(scenario, ToleranceConfig(0, 0, 0, 0, 0), ())
    summary = PerformanceSummary(0, 0, 0, {}, [], {}, {}, 14000, 22000)
    summary.load_peak_allocated_mb = 14000
    summary.min_free_vram_by_gpu_mb = {
        p: [floor, floor + 100] for p, floor in floors.items()
    }
    # loading above the old allocated peak is safe when every device has room
    validator.validate_peak_vram(
        summary, 1000, 22000, expected_load_peak_allocated_mb=900
    )
    summary.min_free_vram_by_gpu_mb[phase][1] = floors[phase] - 1
    with pytest.raises(AssertionError, match=f"{phase} minimum free VRAM"):
        validator.validate_peak_vram(summary, 1000, 22000)
    del summary.min_free_vram_by_gpu_mb[phase]
    with pytest.raises(AssertionError, match=f"Missing {phase} GPU headroom"):
        validator.validate_peak_vram(summary, 1000, 22000)


def test_peak_vram_validation_enforces_allocated_when_baselined():
    validator = PerformanceValidator(
        scenario=ScenarioConfig({}, {}, 0.0, 0.0, 0.0),
        tolerances=ToleranceConfig(
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            load_peak_vram=0.01,
            runtime_peak_vram=0.02,
        ),
        step_fractions=(),
    )
    # reserved drifts with allocator pool history: +5% is not a regression
    # once the allocated peak is baselined and unchanged
    reserved_drift = PerformanceSummary(
        0.0,
        0.0,
        0.0,
        {},
        [],
        {},
        {},
        load_peak_vram_mb=10_000.0,
        runtime_peak_vram_mb=10_500.0,
        load_peak_allocated_mb=8_000.0,
        runtime_peak_allocated_mb=8_000.0,
    )
    allocated_regression = PerformanceSummary(
        0.0,
        0.0,
        0.0,
        {},
        [],
        {},
        {},
        load_peak_vram_mb=10_000.0,
        runtime_peak_vram_mb=10_000.0,
        load_peak_allocated_mb=8_000.0,
        runtime_peak_allocated_mb=8_300.0,
    )

    with patch.object(current_platform, "is_hip", return_value=False):
        validator.validate_peak_vram(
            reserved_drift,
            10_000.0,
            10_000.0,
            expected_runtime_peak_allocated_mb=8_000.0,
        )
        with pytest.raises(AssertionError, match=r"Runtime Peak VRAM \(allocated\)"):
            validator.validate_peak_vram(
                allocated_regression,
                10_000.0,
                10_000.0,
                expected_runtime_peak_allocated_mb=8_000.0,
            )
        # without an allocated baseline the reserved figure is still enforced
        with pytest.raises(AssertionError, match="Runtime Peak VRAM"):
            validator.validate_peak_vram(reserved_drift, 10_000.0, 10_000.0)

        reserved_drift.warmup_peak_vram_mb = 12_000.0
        with pytest.raises(AssertionError, match="Warmup Peak VRAM"):
            validator.validate_peak_vram(
                reserved_drift,
                10_000.0,
                10_000.0,
                expected_warmup_peak_vram_mb=10_000.0,
                expected_runtime_peak_allocated_mb=8_000.0,
            )


@pytest.mark.parametrize(
    ("load_peak_vram_mb", "runtime_peak_vram_mb", "message"),
    [
        (0.0, 10_000.0, "Load peak VRAM metric missing"),
        (10_000.0, 0.0, "Runtime peak VRAM metric missing"),
    ],
)
def test_peak_vram_validation_rejects_missing_metrics(
    load_peak_vram_mb, runtime_peak_vram_mb, message
):
    validator = PerformanceValidator(
        scenario=ScenarioConfig({}, {}, 0.0, 0.0, 0.0),
        tolerances=ToleranceConfig(0.0, 0.0, 0.0, 0.0, 0.0),
        step_fractions=(),
    )
    summary = PerformanceSummary(
        0.0,
        0.0,
        0.0,
        {},
        [],
        {},
        {},
        load_peak_vram_mb=load_peak_vram_mb,
        runtime_peak_vram_mb=runtime_peak_vram_mb,
    )

    with pytest.raises(AssertionError, match=message):
        validator.validate_peak_vram(summary, 10_000.0, 10_000.0)


def test_results_json_merges_retry_sessions(tmp_path):
    path = tmp_path / "diffusion-results.json"
    _write_results_json(
        [
            {
                "class_name": "Suite",
                "test_name": "first",
                "load_peak_vram_mb": 1.0,
                "runtime_peak_vram_mb": 2.0,
            }
        ],
        str(path),
    )
    _write_results_json(
        [
            {
                "class_name": "Suite",
                "test_name": "second",
                "load_peak_vram_mb": 3.0,
                "runtime_peak_vram_mb": 4.0,
            }
        ],
        str(path),
    )

    results = json.loads(path.read_text(encoding="utf-8"))
    assert {item["test_name"] for item in results} == {"first", "second"}


def test_warmup_peak_stays_out_of_the_runtime_peak():
    from unittest import mock

    worker = gpu_worker_module.GPUWorker.__new__(gpu_worker_module.GPUWorker)
    worker._runtime_peak_reserved_mb = 0.0
    worker._runtime_peak_allocated_mb = 0.0
    worker._warmup_peak_reserved_mb = 0.0
    worker.is_output_rank = False
    with (
        mock.patch.object(
            gpu_worker_module.current_platform, "is_cpu", return_value=False
        ),
        mock.patch.object(
            gpu_worker_module,
            "capture_memory_snapshot",
            side_effect=[
                MemorySnapshot(0.0, 0.0, 35000.0, 40000.0),
                MemorySnapshot(0.0, 0.0, 15000.0, 20000.0),
            ],
        ),
    ):
        worker._record_output_peak_memory(SimpleNamespace(), is_warmup=True)
        worker._record_output_peak_memory(SimpleNamespace(), is_warmup=False)
    assert worker._warmup_peak_reserved_mb == 40000.0
    assert worker._runtime_peak_reserved_mb == 20000.0
    assert worker._runtime_peak_allocated_mb == 15000.0


def _warmup_req(*, probe: bool = False) -> SimpleNamespace:
    extra = {"auto_residency_full_shape_probe": True} if probe else {}
    return SimpleNamespace(is_warmup=True, extra=extra)


def test_worker_releases_the_probe_pool_before_the_next_request(monkeypatch):
    import sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a as ipc_a2a_module

    calls = []
    fake_device = SimpleNamespace(
        empty_cache=lambda: calls.append("empty_cache"),
        is_available=lambda: False,
    )
    monkeypatch.setattr(
        gpu_worker_module.torch, "get_device_module", lambda: fake_device
    )
    monkeypatch.setattr(type(current_platform), "is_cpu", lambda self: False)
    monkeypatch.setattr(type(current_platform), "is_mps", lambda self: False)
    monkeypatch.setattr(
        ipc_a2a_module.IPC_A2A, "drop_staging", lambda: calls.append("drop_staging")
    )
    worker = GPUWorker.__new__(GPUWorker)
    worker._release_warmup_pool_before_serving = False

    worker._release_warmup_pool(_warmup_req())
    worker._release_warmup_pool(_warmup_req(probe=True))
    assert calls == []

    # the bounded re-warm after the probe regrows the pool from empty, and the
    # IPC staging buffers sized for the probe's messages go with it
    worker._release_warmup_pool(_warmup_req())
    assert calls == ["drop_staging", "empty_cache"]

    worker._release_warmup_pool(SimpleNamespace(is_warmup=False, extra={}))
    assert calls == ["drop_staging", "empty_cache"]


def test_worker_keeps_the_pool_when_no_probe_ran(monkeypatch):
    calls = []
    fake_device = SimpleNamespace(
        empty_cache=lambda: calls.append("empty_cache"),
        is_available=lambda: False,
    )
    monkeypatch.setattr(
        gpu_worker_module.torch, "get_device_module", lambda: fake_device
    )
    worker = GPUWorker.__new__(GPUWorker)
    worker._release_warmup_pool_before_serving = False

    worker._release_warmup_pool(_warmup_req())
    worker._release_warmup_pool(SimpleNamespace(is_warmup=False, extra={}))
    assert calls == []


def _timing_validator(timing_tolerance: float | None) -> PerformanceValidator:
    return PerformanceValidator(
        scenario=ScenarioConfig(
            stages_ms={"DenoisingStage": 1000.0},
            denoise_step_ms={1: 100.0},
            expected_e2e_ms=1000.0,
            expected_avg_denoise_ms=100.0,
            expected_median_denoise_ms=100.0,
            timing_tolerance=timing_tolerance,
        ),
        tolerances=ToleranceConfig(0.25, 0.25, 0.25, 0.3, 0.2),
        step_fractions=(),
    )


def _validate_scaled(validator: PerformanceValidator, scale: float) -> None:
    summary = PerformanceSummary(
        1000.0 * scale,
        100.0 * scale,
        100.0 * scale,
        {"DenoisingStage": 1000.0 * scale},
        [],
        {1: 100.0 * scale},
        {1: 100.0 * scale},
    )
    validator.collect_metrics = lambda _record: summary
    validator.validate(None)


def test_timing_tolerance_override_widens_wall_clock_checks_only():
    with patch.object(current_platform, "is_hip", return_value=False):
        # 1.7x the baseline fails at the profile's 25% e2e tolerance
        with pytest.raises(AssertionError, match="E2E Latency"):
            _validate_scaled(_timing_validator(None), 1.7)

        # the same run passes for a case that declares a 90% timing tolerance
        _validate_scaled(_timing_validator(0.9), 1.7)

        # the override is a ceiling, not a blank cheque
        with pytest.raises(AssertionError, match="E2E Latency"):
            _validate_scaled(_timing_validator(0.9), 2.5)


def test_timing_tolerance_override_leaves_memory_guards_alone():
    validator = _timing_validator(0.9)
    regression = PerformanceSummary(
        0.0,
        0.0,
        0.0,
        {},
        [],
        {},
        {},
        load_peak_vram_mb=10_000.0,
        runtime_peak_vram_mb=10_201.0,
    )

    with patch.object(current_platform, "is_hip", return_value=False):
        with pytest.raises(AssertionError, match="Runtime Peak VRAM"):
            validator.validate_peak_vram(regression, 10_000.0, 10_000.0)


def test_request_metrics_compare_by_identity():
    """Distinct RequestMetrics instances must not compare equal."""
    assert perf_logger_module.RequestMetrics("a") != perf_logger_module.RequestMetrics(
        "b"
    )


def test_log_request_summary_records_requested_tag(monkeypatch, tmp_path):
    """log_request_summary must record the tag it is given."""
    monkeypatch.setattr(perf_logger_module, "get_git_commit_hash", lambda: "test")
    monkeypatch.setattr(perf_logger_module, "get_is_main_process", lambda: True)
    monkeypatch.setattr(
        perf_logger_module, "get_diffusion_perf_log_dir", lambda: str(tmp_path)
    )

    perf_logger_module.PerformanceLogger.log_request_summary(
        perf_logger_module.RequestMetrics("r1"), tag="custom_tag"
    )

    assert "custom_tag" in (tmp_path / "performance.log").read_text()


def test_request_metrics_attribute_steps_to_the_active_stage():
    metrics = RequestMetrics("request")
    metrics.record_step(0.125)
    metrics.active_stage_name = "ShapeStage"
    metrics.record_step(0.25)
    metrics.active_stage_name = "PaintStage"
    metrics.record_step(0.5)

    assert metrics.steps == [125.0, 250.0, 500.0]
    assert metrics.steps_by_stage == {"ShapeStage": [250.0], "PaintStage": [500.0]}


@pytest.mark.parametrize(
    "is_warmup,suppressed",
    [(False, False), (True, True), (True, False)],
    ids=["serving", "default-warmup", "residency-warmup"],
)
def test_stage_call_attributes_warmup_steps_to_the_profiled_stage(
    is_warmup, suppressed, monkeypatch
):
    req = Req(
        sampling_params=SamplingParams(num_inference_steps=2, perf_dump_path="metrics"),
        is_warmup=is_warmup,
    )
    metrics = req.metrics
    metrics.suppress_stage_breakdown = suppressed
    stage = DenoisingStage.__new__(DenoisingStage)
    stage.server_args = SimpleNamespace(
        enable_layerwise_nvtx_marker=False, comfyui_mode=False
    )
    stage.set_registered_stage_name("denoise")
    stage.set_profile_stage_name("custom_denoise")
    monkeypatch.setattr(
        stage, "verify_input", PipelineStage.verify_input.__get__(stage)
    )
    monkeypatch.setattr(
        stage, "verify_output", PipelineStage.verify_output.__get__(stage)
    )
    active_during_forward = []

    def forward(batch, args):
        active_during_forward.append(batch.metrics.active_stage_name)
        for _ in range(2):
            batch.metrics.record_step(0.001)
        return batch

    monkeypatch.setattr(stage, "forward", forward)
    assert stage(req, stage.server_args) is req

    assert active_during_forward == ["custom_denoise" if is_warmup else None]
    assert metrics.active_stage_name is None
    assert metrics.steps == ([] if suppressed else [1.0, 1.0])
    if suppressed or not is_warmup:
        assert metrics.steps_by_stage == {}
        return
    assert "custom_denoise" in metrics.stages
    assert metrics.steps_by_stage == {"custom_denoise": [1.0, 1.0]}


def test_server_warmup_record_keys_stage_metrics_by_registered_name():
    worker = GPUWorker.__new__(GPUWorker)
    worker._auto_residency_warmup_records = []
    stage = Mock()
    stage._active_profile_stage_name.return_value = "RefinerStage"
    stage._component_stage_name.return_value = "refiner"
    worker.pipeline = SimpleNamespace(stages=[stage])
    residency_manager = Mock()
    residency_manager.take_warmup_phase_peaks.return_value = {
        "0:refiner:use:transformer_2": WarmupPhasePeak(
            ("transformer_2",), 8, used_components=("transformer_2",)
        )
    }
    device_module = Mock()
    device_module.max_memory_allocated.return_value = 8
    device_module.max_memory_reserved.return_value = 8
    metrics = RequestMetrics("warmup")
    metrics.total_duration_ms = 12.0
    metrics.stages = {"RefinerStage": 10.0}
    metrics.steps_by_stage = {"RefinerStage": [4.0, 4.0]}
    uses_by_stage = {"RefinerStage": {"transformer_2": {"blocks": (2,)}}}

    with (
        patch.object(torch, "get_device_module", return_value=device_module),
        patch.object(
            gpu_worker_module,
            "peek_global_component_residency_manager",
            return_value=residency_manager,
        ),
    ):
        worker._record_server_warmup_memory(
            req=SimpleNamespace(metrics=metrics),
            workload=(64, 64, 1, 2),
            baseline_allocated_bytes=3,
            baseline_reserved_bytes=3,
            succeeded=True,
            layerwise_layer_uses={"transformer_2": {"blocks": (2,)}},
            layerwise_layer_uses_by_stage=uses_by_stage,
        )

    (record,) = worker._auto_residency_warmup_records
    assert record.stage_duration_ms == {"refiner": 10.0}
    assert record.step_duration_ms_by_stage == {"refiner": (4.0, 4.0)}
    assert record.layerwise_layer_uses_by_stage == {
        "refiner": {"transformer_2": {"blocks": (2,)}}
    }
    # the estimator joins stage timings with the phase timeline by stage name
    _, _, component_stages = estimate_default_workload_timing(
        records=[record], target_units=None, target_num_inference_steps=2
    )
    assert component_stages == {"transformer_2": ("refiner",)}


class _TinyTransformer(torch.nn.Module, LayerwiseOffloadableModuleMixin):
    layer_names = ["blocks"]

    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2)])


@pytest.mark.parametrize("calibration", [True, False])
def test_calibration_warmup_measurements_reach_the_record(calibration, monkeypatch):
    device_module = SimpleNamespace(
        is_available=lambda: False,
        max_memory_allocated=lambda: 8,
        max_memory_reserved=lambda: 9,
    )
    monkeypatch.setattr(torch, "get_device_module", lambda: device_module)
    req = Req(sampling_params=SamplingParams(num_inference_steps=8))
    req.set_as_warmup(2)
    if calibration:
        req.metrics.suppress_stage_breakdown = False
        req.metrics.auto_residency_calibration = True
    model = _TinyTransformer()
    stage = DenoisingStage.__new__(DenoisingStage)
    stage.server_args = SimpleNamespace(
        enable_layerwise_nvtx_marker=False, comfyui_mode=False
    )
    stage.set_registered_stage_name("denoise")
    stage.set_profile_stage_name("custom_denoise")
    monkeypatch.setattr(
        stage, "verify_input", PipelineStage.verify_input.__get__(stage)
    )
    monkeypatch.setattr(
        stage, "verify_output", PipelineStage.verify_output.__get__(stage)
    )

    def forward(batch, args):
        for _ in range(2):
            model.blocks[0](torch.ones(1, 2))
            batch.metrics.record_step(0.001)
        return batch

    monkeypatch.setattr(stage, "forward", forward)
    worker = GPUWorker.__new__(GPUWorker)
    worker._auto_residency_warmup_records = []
    worker.pipeline = SimpleNamespace(modules={"transformer": model}, stages=[stage])

    tracker = worker._layerwise_usage_tracker(req)
    if not calibration:
        # the global hook stays off for warmups that do not calibrate residency
        assert tracker is None
        assert stage(req, stage.server_args) is req
        assert req.metrics.stages == {}
        return
    try:
        assert stage(req, stage.server_args) is req
    finally:
        uses, uses_by_stage = tracker.finish_with_stages()
    with patch.object(
        gpu_worker_module, "peek_global_component_residency_manager", return_value=None
    ):
        worker._record_server_warmup_memory(
            req=req,
            workload=(64, 64, 1, req.num_inference_steps),
            baseline_allocated_bytes=3,
            baseline_reserved_bytes=3,
            succeeded=True,
            layerwise_layer_uses=uses,
            layerwise_layer_uses_by_stage=uses_by_stage,
        )

    (record,) = worker._auto_residency_warmup_records
    assert record.num_inference_steps == 2
    # stage timing is on without perf_dump_path or stage logging
    assert record.stage_duration_ms.keys() == {"denoise"}
    assert record.step_duration_ms_by_stage == {"denoise": (1.0, 1.0)}
    assert record.layerwise_layer_uses == {"transformer": {"blocks": (2,)}}
    assert record.layerwise_layer_uses_by_stage == {
        "denoise": {"transformer": {"blocks": (2,)}}
    }


@pytest.mark.parametrize("calibration", [True, False])
def test_stage_profiler_times_and_syncs_calibration_warmups(calibration, monkeypatch):
    synchronize = Mock()
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda: SimpleNamespace(is_available=lambda: True, synchronize=synchronize),
    )
    monkeypatch.setattr(perf_logger_module, "get_metrics", lambda: None)
    metrics = RequestMetrics("warmup")
    metrics.auto_residency_calibration = calibration

    with StageProfiler("encode", perf_logger_module.logger, metrics):
        pass

    assert ("encode" in metrics.stages) is calibration
    assert synchronize.call_count == (2 if calibration else 0)


def _residency_report_worker(
    *,
    modules: dict[str, object] | None = None,
    residency_mode=None,
    explicit_residency_mode=None,
    strategies: dict[str, object] | None = None,
    h2d_bandwidth: H2DBandwidth | None = None,
    node_local_gpu_worker_count: int = 1,
) -> GPUWorker:
    worker = GPUWorker.__new__(GPUWorker)
    worker.rank = 0
    worker.is_output_rank = True
    worker._auto_residency_reference_request_duration_ns = None
    worker._auto_residency_reference_probe_duration_ns = None
    worker._auto_residency_last_round_records = []
    worker._auto_residency_reference_stage_duration_ns = {}
    worker._auto_residency_reference_component_stages = {}
    worker._auto_residency_repeated_components = set()
    worker._auto_residency_h2d_bandwidth = h2d_bandwidth
    worker._cached_default_workload = None
    worker._cached_default_workload_failed = False
    worker.pipeline = SimpleNamespace(
        modules={} if modules is None else modules,
        stages=[],
        _stage_name_mapping={},
        component_residency_strategies={} if strategies is None else strategies,
    )
    mode_fn = (lambda _name: RESIDENT) if residency_mode is None else residency_mode
    explicit_fn = (
        (lambda _name: None)
        if explicit_residency_mode is None
        else explicit_residency_mode
    )
    host_pin_budget = HostPinBudget(available_bytes=0, reserve_bytes=0)
    worker.server_args = SimpleNamespace(
        num_gpus=node_local_gpu_worker_count,
        nnodes=1,
        node_local_gpu_worker_count=node_local_gpu_worker_count,
        node_rank=0,
        residency_mode=mode_fn,
        configured_residency_mode=mode_fn,
        explicit_residency_mode=explicit_fn,
        component_residency_requirement=lambda _name: None,
        auto_residency_mode=lambda _name: None,
        ltx2_two_stage_device_mode=None,
        layerwise_tuning_for=lambda _name, *, dit_group: (
            0.0,
            0.0,
            "leading",
            "forward",
        ),
        is_layerwise_residency_policy_explicit=lambda _name, *, dit_group: False,
        pin_cpu_memory=True,
        host_pin_budget=lambda: host_pin_budget,
        component_quantizations=(),
        quantization=None,
        direct_gpu_weight_loading=False,
        nunchaku_config=None,
    )
    return worker


def _mock_device_module(
    *, free_bytes: int, total_bytes: int, reserved: int, alloc: int
):
    device_module = Mock()
    device_module.mem_get_info.return_value = (free_bytes, total_bytes)
    device_module.memory_reserved.return_value = reserved
    device_module.memory_allocated.return_value = alloc
    return device_module


def test_loaded_prequantized_checkpoint_can_use_auto_residency():
    quantized_module = torch.nn.Module()
    quantized_module.register_parameter(
        "weight",
        torch.nn.Parameter(torch.ones(1, dtype=torch.int8), requires_grad=False),
    )
    worker = _residency_report_worker(modules={"transformer": quantized_module})
    device_module = _mock_device_module(
        free_bytes=100, total_bytes=100, reserved=0, alloc=1
    )

    with patch.object(torch, "get_device_module", return_value=device_module):
        report = worker._build_auto_residency_report(
            workload=DefaultWorkload(
                width=64, height=64, num_frames=1, num_inference_steps=1
            ),
            records=[
                WarmupMemoryRecord(
                    width=64,
                    height=64,
                    num_frames=1,
                    baseline_allocated_bytes=1,
                    peak_allocated_bytes=2,
                    succeeded=True,
                )
            ],
        )

    assert report.skip_reason is None
    assert any(c.component_name == "transformer" for c in report.candidates)


def test_auto_residency_budget_respects_test_device_memory_cap(monkeypatch):
    worker = _residency_report_worker(modules={"transformer": torch.nn.Linear(1, 1)})
    device_module = _mock_device_module(
        free_bytes=100 * GIB_BYTES,
        total_bytes=140 * GIB_BYTES,
        reserved=2 * GIB_BYTES,
        alloc=60 * GIB_BYTES,
    )
    monkeypatch.setattr(
        gpu_worker_module.envs,
        "SGLANG_DIFFUSION_TEST_CAP_DEVICE_MEMORY_GIB",
        80,
    )
    workload = DefaultWorkload(width=64, height=64, num_frames=1, num_inference_steps=1)

    with patch.object(torch, "get_device_module", return_value=device_module):
        report = worker._build_auto_residency_report(
            workload=workload,
            records=[
                WarmupMemoryRecord(
                    width=64,
                    height=64,
                    num_frames=1,
                    baseline_allocated_bytes=1,
                    peak_allocated_bytes=60 * GIB_BYTES,
                    peak_reserved_bytes=62 * GIB_BYTES,
                    phase_peak_allocated_bytes={
                        "encode": 60 * GIB_BYTES,
                        "denoise": 20 * GIB_BYTES,
                    },
                    succeeded=True,
                )
            ],
        )

    assert report.budget_bytes == 80 * GIB_BYTES
    assert report.planning_headroom_correction_bytes == 2 * GIB_BYTES
    assert report.device_transition_allocated_bytes == 60 * GIB_BYTES
    assert report.peak_allocation_limit_bytes is None
    assert report.phase_allocation_limit_bytes == {}

    # Validation enforces the capped 80 GiB card budget and its 5% (4 GiB)
    # target-measured reserve rather than freezing the initial 60 GiB peak.
    for peak, reserved, shortfall in [(69, 70, 0), (77, 77, 1), (70, 79, 3)]:
        with patch.object(torch, "get_device_module", return_value=device_module):
            validation = worker._build_auto_residency_report(
                workload=workload,
                records=[
                    WarmupMemoryRecord(
                        width=64,
                        height=64,
                        num_frames=1,
                        baseline_allocated_bytes=1,
                        peak_allocated_bytes=peak * GIB_BYTES,
                        peak_reserved_bytes=reserved * GIB_BYTES,
                        phase_peak_allocated_bytes={
                            "encode": peak * GIB_BYTES,
                            "denoise:layout:0": 25 * GIB_BYTES,
                        },
                        succeeded=True,
                    )
                ],
                include_candidates=False,
            )

        assert validation.candidates == []
        assert validation.estimated_peak_bytes == peak * GIB_BYTES
        assert validation.peak_allocation_limit_bytes is None
        assert validation.phase_allocation_limit_bytes == {}
        assert (
            current_placement_reserve_shortfall_bytes([validation])
            == shortfall * GIB_BYTES
        )


def test_worker_report_allows_promotions_into_available_vram_headroom():
    from sglang.multimodal_gen.runtime.managers.memory_managers.residency.planner import (
        plan_auto_residency,
    )

    encoder = torch.nn.Linear(256, 256, bias=False)
    worker = _residency_report_worker(
        modules={"text_encoder": encoder},
        residency_mode=lambda _name: COMPONENT_OFFLOAD,
    )
    device_module = _mock_device_module(
        free_bytes=78 * GIB_BYTES,
        total_bytes=80 * GIB_BYTES,
        reserved=2 * GIB_BYTES,
        alloc=20 * GIB_BYTES,
    )
    workload = DefaultWorkload(width=64, height=64, num_frames=1, num_inference_steps=4)
    record = WarmupMemoryRecord(
        width=64,
        height=64,
        num_frames=1,
        baseline_allocated_bytes=1 * GIB_BYTES,
        peak_allocated_bytes=20 * GIB_BYTES,
        peak_reserved_bytes=21 * GIB_BYTES,
        phase_peak_allocated_bytes={
            "encode": 20 * GIB_BYTES,
            "denoise": 15 * GIB_BYTES,
        },
        phase_active_components={"encode": ("text_encoder",), "denoise": ()},
        phase_used_components={"encode": ("text_encoder",), "denoise": ()},
        succeeded=True,
    )

    with patch.object(torch, "get_device_module", return_value=device_module):
        report = worker._build_auto_residency_report(
            workload=workload, records=[record]
        )

    plan = plan_auto_residency(reports=[report])
    assert any(
        c.component_name == "text_encoder" and c.target_mode() == RESIDENT
        for c in plan.changes
    )


def test_rewarm_probe_fit_anchors_prior_two_point_growth():
    worker = _residency_report_worker()
    worker._auto_residency_last_round_records = [
        WarmupMemoryRecord(
            width=832,
            height=480,
            num_frames=17,
            baseline_allocated_bytes=1 * GIB_BYTES,
            peak_allocated_bytes=9 * GIB_BYTES,
            succeeded=True,
        ),
        WarmupMemoryRecord(
            width=1280,
            height=720,
            num_frames=81,
            baseline_allocated_bytes=1 * GIB_BYTES,
            peak_allocated_bytes=20 * GIB_BYTES,
            succeeded=True,
        ),
    ]
    rewarm_req = Req(width=1280, height=720, num_frames=81)
    rewarm_req.extra["server_warmup_rewarm"] = True
    anchor = WarmupMemoryRecord(
        width=832,
        height=480,
        num_frames=17,
        baseline_allocated_bytes=11 * GIB_BYTES,
        peak_allocated_bytes=42 * GIB_BYTES,
        succeeded=True,
    )
    shifted = worker._rewarm_probe_fit_records(rewarm_req, [anchor])
    assert len(shifted) == 2
    full_shape = next(r for r in shifted if r.num_frames == 81)
    # 42 GiB anchor + (20 - 9) * 1.2 = 55.2 GiB, avoiding single-point x13 blowup.
    assert full_shape.peak_allocated_bytes == int(42 * GIB_BYTES + 11 * GIB_BYTES * 1.2)
    initial_req = Req(width=1280, height=720, num_frames=81)
    assert worker._rewarm_probe_fit_records(initial_req, [anchor]) == [anchor]


@pytest.mark.parametrize(
    "has_pipeline,records,workload,expected_reason",
    [
        (
            False,
            [WarmupMemoryRecord(64, 64, 1, 1, 2, True)],
            DefaultWorkload(64, 64, 1, 1),
            "pipeline not initialized",
        ),
        (
            True,
            [],
            DefaultWorkload(64, 64, 1, 1),
            "no server warmup measurements",
        ),
        (
            True,
            [WarmupMemoryRecord(64, 64, 1, 1, 2, True)],
            DefaultWorkload(None, None, 1, 1),
            "default workload resolution unknown",
        ),
    ],
)
def test_worker_report_skip_reasons(has_pipeline, records, workload, expected_reason):
    worker = _residency_report_worker()
    if not has_pipeline:
        worker.pipeline = None

    report = worker._build_auto_residency_report(workload=workload, records=records)

    assert report.skip_reason == expected_reason
    assert report.estimated_peak_bytes is None
    assert report.candidates == []


def test_worker_skips_only_fixed_custom_residency_strategies():
    class AutoCompatibleStrategy(ComponentResidencyStrategy):
        def supports_auto_residency(self) -> bool:
            return True

    worker = _residency_report_worker(
        modules={"transformer": torch.nn.Linear(1, 1)},
        strategies={
            "fixed": ComponentResidencyStrategy(),
            "dynamic": AutoCompatibleStrategy(),
        },
    )
    assert worker._fixed_custom_residency_strategy_names() == {"fixed"}

    worker.server_args.quantization = "fp8"
    assert worker._fixed_custom_residency_strategy_names() == {"fixed", "transformer"}


def test_worker_report_uses_two_point_fit_and_measured_h2d_bandwidth():
    refiner = _TinyTransformer()
    encoder = torch.nn.Linear(128, 128)
    modes = {"refiner": COMPONENT_OFFLOAD, "text_encoder": COMPONENT_OFFLOAD}
    slow_bw = H2DBandwidth(
        pinned_bytes_per_second=DEFAULT_H2D_BANDWIDTH.pinned_bytes_per_second / 2,
        pageable_bytes_per_second=DEFAULT_H2D_BANDWIDTH.pinned_bytes_per_second / 8,
    )
    worker = _residency_report_worker(
        modules={"refiner": refiner, "text_encoder": encoder},
        residency_mode=modes.__getitem__,
        h2d_bandwidth=slow_bw,
    )
    records = [
        WarmupMemoryRecord(
            width=64,
            height=64,
            num_frames=1,
            baseline_allocated_bytes=100,
            peak_allocated_bytes=500,
            succeeded=True,
            phase_peak_allocated_bytes={
                "0:encode:use:text_encoder": 300,
                "1:refine:use:refiner": 500,
            },
            phase_active_components={
                "0:encode:use:text_encoder": ("text_encoder",),
                "1:refine:use:refiner": ("refiner",),
            },
            phase_used_components={
                "0:encode:use:text_encoder": ("text_encoder",),
                "1:refine:use:refiner": ("refiner",),
            },
            layerwise_layer_uses={
                "refiner": {"blocks": (steps,)},
                "text_encoder": {"blocks": (2,)},
            },
            num_inference_steps=steps,
            total_duration_ms=20.0 + 50.0 * steps,
            stage_duration_ms={"encode": 10.0, "refine": 10.0 + 50.0 * steps},
        )
        for steps in (2, 4)
    ]
    workload = DefaultWorkload(
        width=64, height=64, num_frames=1, num_inference_steps=10
    )
    device_module = _mock_device_module(
        free_bytes=10 * GIB_BYTES, total_bytes=10 * GIB_BYTES, reserved=0, alloc=100
    )

    with patch.object(torch, "get_device_module", return_value=device_module):
        report_slow = worker._build_auto_residency_report(
            workload=workload, records=records
        )
        report_default = worker._build_auto_residency_report(
            workload=workload, records=records, h2d_bandwidth=DEFAULT_H2D_BANDWIDTH
        )

    # Affine fit at N=10: encode=10ms + refine=510ms = 520ms.
    assert report_slow.estimated_request_duration_ns == 520_000_000
    assert worker._auto_residency_repeated_components == {"refiner"}
    key = "text_encoder:resident"
    assert (
        report_slow.candidate_latency_savings_ns[key]
        > (report_default.candidate_latency_savings_ns[key])
    )


def test_worker_report_oom_keeps_failed_peaks_without_freezing_reference():
    worker = _residency_report_worker(
        modules={"transformer": torch.nn.Linear(4, 4)},
        residency_mode=lambda _name: RESIDENT,
    )
    device_module = _mock_device_module(
        free_bytes=8 * GIB_BYTES, total_bytes=8 * GIB_BYTES, reserved=0, alloc=100
    )
    oom_record = WarmupMemoryRecord(
        width=64,
        height=64,
        num_frames=1,
        baseline_allocated_bytes=100,
        peak_allocated_bytes=9 * GIB_BYTES,
        succeeded=False,
        phase_peak_allocated_bytes={"0:denoise:use:transformer": 9 * GIB_BYTES},
        phase_active_components={"0:denoise:use:transformer": ("transformer",)},
        phase_used_components={"0:denoise:use:transformer": ("transformer",)},
    )
    workload = DefaultWorkload(width=64, height=64, num_frames=1, num_inference_steps=4)

    with patch.object(torch, "get_device_module", return_value=device_module):
        report = worker._build_auto_residency_report(
            workload=workload, records=[oom_record]
        )

    assert report.warmup_oom is True
    assert report.estimated_peak_bytes == 9 * GIB_BYTES
    assert report.peak_allocation_limit_bytes is None
    assert report.phase_allocation_limit_bytes == {}
    assert worker._auto_residency_reference_request_duration_ns is None


def test_worker_report_warns_on_incomplete_phase_peaks():
    worker = _residency_report_worker(
        modules={"transformer": torch.nn.Linear(4, 4)},
        residency_mode=lambda _name: RESIDENT,
    )
    device_module = _mock_device_module(
        free_bytes=10 * GIB_BYTES, total_bytes=10 * GIB_BYTES, reserved=0, alloc=100
    )
    workload = DefaultWorkload(width=64, height=64, num_frames=1, num_inference_steps=4)
    incomplete_oom = WarmupMemoryRecord(
        width=64,
        height=64,
        num_frames=1,
        baseline_allocated_bytes=100,
        peak_allocated_bytes=9 * GIB_BYTES,
        succeeded=False,
        phase_peak_allocated_bytes={"0:encode:use:text_encoder": 6 * GIB_BYTES},
        phase_active_components={"0:encode:use:text_encoder": ("text_encoder",)},
        phase_used_components={"0:encode:use:text_encoder": ("text_encoder",)},
    )
    complete_oom = WarmupMemoryRecord(
        width=64,
        height=64,
        num_frames=1,
        baseline_allocated_bytes=100,
        peak_allocated_bytes=9 * GIB_BYTES,
        succeeded=False,
        phase_peak_allocated_bytes={"0:denoise:use:transformer": 9 * GIB_BYTES},
        phase_active_components={"0:denoise:use:transformer": ("transformer",)},
        phase_used_components={"0:denoise:use:transformer": ("transformer",)},
    )

    with (
        patch.object(torch, "get_device_module", return_value=device_module),
        patch.object(gpu_worker_module.logger, "warning") as warn,
    ):
        worker._build_auto_residency_report(workload=workload, records=[complete_oom])
        warn.assert_not_called()

        worker._build_auto_residency_report(workload=workload, records=[incomplete_oom])
        warn.assert_called_once()
        assert "incomplete phase peaks" in warn.call_args[0][0]


@pytest.mark.parametrize(
    "include_unmatched,expected_changes",
    [(False, ["transformer:resident"]), (True, [])],
)
def test_worker_report_unmatched_phase_layout_blocks_promotion(
    include_unmatched, expected_changes
):
    worker = _residency_report_worker(
        modules={"transformer": torch.nn.Linear(1024, 512, bias=False)},
        residency_mode=lambda _name: COMPONENT_OFFLOAD,
    )
    device_module = _mock_device_module(
        free_bytes=10 * GIB_BYTES, total_bytes=10 * GIB_BYTES, reserved=0, alloc=0
    )
    phase_peaks = {"0:denoise:use:transformer": 4 * GIB_BYTES}
    phase_active = {"0:denoise:use:transformer": ("transformer",)}
    phase_used = {"0:denoise:use:transformer": ("transformer",)}
    if include_unmatched:
        phase_peaks["1:post:use:unmanaged"] = 9 * GIB_BYTES
        phase_active["1:post:use:unmanaged"] = ("unmanaged",)
        phase_used["1:post:use:unmanaged"] = ("unmanaged",)
    record = WarmupMemoryRecord(
        width=64,
        height=64,
        num_frames=1,
        baseline_allocated_bytes=0,
        peak_allocated_bytes=(9 if include_unmatched else 4) * GIB_BYTES,
        succeeded=True,
        phase_peak_allocated_bytes=phase_peaks,
        phase_active_components=phase_active,
        phase_used_components=phase_used,
    )
    workload = DefaultWorkload(width=64, height=64, num_frames=1, num_inference_steps=4)

    with patch.object(torch, "get_device_module", return_value=device_module):
        report = worker._build_auto_residency_report(
            workload=workload, records=[record]
        )

    plan = plan_auto_residency(reports=[report])
    assert [c.option_key() for c in plan.changes] == expected_changes
    if include_unmatched:
        assert report.estimated_peak_bytes_by_phase["1:post:use:unmanaged"] == (
            9 * GIB_BYTES
        )
        assert "gpu:rank0:1:post:use:unmanaged" in plan.resource_budget_bytes


def test_worker_report_oom_unmatched_phase_layout_is_infeasible():
    mib = 1024**2
    oom_peak = 7 * GIB_BYTES + mib
    worker = _residency_report_worker(
        modules={"transformer": torch.nn.Linear(1024, 512, bias=False)},
        residency_mode=lambda _name: COMPONENT_OFFLOAD,
    )
    device_module = _mock_device_module(
        free_bytes=10 * GIB_BYTES, total_bytes=10 * GIB_BYTES, reserved=0, alloc=0
    )
    record = WarmupMemoryRecord(
        width=64,
        height=64,
        num_frames=1,
        baseline_allocated_bytes=0,
        peak_allocated_bytes=oom_peak,
        succeeded=False,
        phase_peak_allocated_bytes={"0:post:use:unmanaged": oom_peak},
        phase_active_components={"0:post:use:unmanaged": ("unmanaged",)},
        phase_used_components={"0:post:use:unmanaged": ("unmanaged",)},
    )
    workload = DefaultWorkload(width=64, height=64, num_frames=1, num_inference_steps=4)

    with patch.object(torch, "get_device_module", return_value=device_module):
        report = worker._build_auto_residency_report(
            workload=workload, records=[record]
        )

    plan = plan_auto_residency(reports=[report])
    assert report.estimated_peak_bytes_by_phase == {"0:post:use:unmanaged": oom_peak}
    assert plan.skip_reason is not None
    assert plan.changes == []


def test_worker_report_oom_empty_untracked_phase_constrains_synthetic_phase():
    class _MultiBlockTransformer(torch.nn.Module, LayerwiseOffloadableModuleMixin):
        layer_names = ["blocks"]

        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList(
                [torch.nn.Linear(512, 512, bias=False) for _ in range(8)]
            )

    mib = 1024**2
    untracked_peak = 7 * GIB_BYTES - 3 * mib
    worker = _residency_report_worker(
        modules={"transformer": _MultiBlockTransformer()},
        residency_mode=lambda _name: COMPONENT_OFFLOAD,
    )
    device_module = _mock_device_module(
        free_bytes=10 * GIB_BYTES, total_bytes=10 * GIB_BYTES, reserved=0, alloc=0
    )
    record = WarmupMemoryRecord(
        width=64,
        height=64,
        num_frames=1,
        baseline_allocated_bytes=0,
        peak_allocated_bytes=untracked_peak,
        succeeded=False,
        phase_peak_allocated_bytes={
            "0:encode:use:text_encoder": GIB_BYTES,
            "request:untracked": untracked_peak,
        },
        phase_active_components={
            "0:encode:use:text_encoder": ("text_encoder",),
            "request:untracked": (),
        },
        phase_used_components={
            "0:encode:use:text_encoder": ("text_encoder",),
            "request:untracked": (),
        },
    )
    workload = DefaultWorkload(width=64, height=64, num_frames=1, num_inference_steps=4)

    with patch.object(torch, "get_device_module", return_value=device_module):
        report = worker._build_auto_residency_report(
            workload=workload, records=[record]
        )

    plan = plan_auto_residency(reports=[report])
    assert report.estimated_peak_bytes_by_phase["request:untracked"] == untracked_peak
    assert plan.skip_reason is None
    assert "gpu:rank0:unobserved:transformer" in plan.resource_budget_bytes
    assert "gpu:rank0:request:untracked" not in plan.resource_budget_bytes
    assert len(plan.changes) == 1
    assert plan.changes[0].component_name == "transformer"
    assert plan.changes[0].target_mode() == LAYERWISE_OFFLOAD


class _StubLayerwiseHintManager:
    """Minimal read-only layerwise manager stub for hint candidate accounting."""

    def __init__(
        self,
        layer_tensors: dict[str, torch.Tensor],
        *,
        resident_layers: int = 0,
        layers_attr_str: str = "blocks",
    ) -> None:
        self.enabled = True
        self.layers_attr_str = layers_attr_str
        self._tensors = layer_tensors
        self.num_layers = len(layer_tensors)
        self.prefetch_size = 1
        self.resident_layers = resident_layers
        self.residency_policy = "leading"
        self.pin_budget = HostPinBudget(available_bytes=0, reserve_bytes=0)

    def iter_cpu_weights(self):
        yield from self._tensors.items()

    def layer_weight_bytes(self) -> dict[int, int]:
        return {
            idx: tensor.numel() * tensor.element_size()
            for idx, tensor in enumerate(self._tensors.values())
        }

    def layer_host_store_bytes(self) -> dict[int, int]:
        return self.layer_weight_bytes()

    def pinned_layer_indices(self) -> tuple[int, ...]:
        return ()

    def pinnable_layer_indices(self) -> tuple[int, ...]:
        return ()

    def pinned_host_weight_bytes(self) -> int:
        return 0

    def resident_weight_bytes(
        self, resident_layers: int | None = None, residency_policy: str | None = None
    ) -> int:
        del residency_policy
        count = self.resident_layers if resident_layers is None else resident_layers
        weights = self.layer_weight_bytes()
        return sum(weights[idx] for idx in range(min(count, self.num_layers)))

    def peak_managed_device_weight_bytes(
        self, resident_layers: int | None = None, residency_policy: str | None = None
    ) -> int:
        del residency_policy
        count = self.resident_layers if resident_layers is None else resident_layers
        weights = self.layer_weight_bytes()
        streamed_window = (
            max(weights.values(), default=0) if count < self.num_layers else 0
        )
        return self.resident_weight_bytes(count) + streamed_window


class _LayerwiseHintModule(torch.nn.Module, LayerwiseOffloadableModuleMixin):
    layer_names = ["blocks"]

    def __init__(
        self,
        *,
        num_layers: int,
        layer_shape: tuple[int, int],
        resident_layers: int = 0,
        host_table_shape: tuple[int, int] | None = None,
    ) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList(
            [torch.nn.Linear(1, 1, bias=False) for _ in range(num_layers)]
        )
        layer_tensors: dict[str, torch.Tensor] = {}
        for idx, block in enumerate(self.blocks):
            layer_tensors[f"blocks.{idx}.weight"] = torch.empty(
                layer_shape, dtype=torch.float32
            )
            # Mimic layerwise offload replacing managed parameters with (1,) stubs.
            block.weight = torch.nn.Parameter(
                torch.empty(1, dtype=torch.float32), requires_grad=False
            )
        if host_table_shape is not None:
            self.host_resident_table_names = ["shared"]
            self.shared = torch.nn.Embedding(*host_table_shape)
        self.layerwise_offload_managers = [
            _StubLayerwiseHintManager(layer_tensors, resident_layers=resident_layers)
        ]


_ONE_MIB_GB = (1024**2) / GIB_BYTES


@contextmanager
def _residency_manager_stubs():
    with (
        patch.object(
            gpu_worker_module,
            "get_global_component_residency_manager",
            return_value=SimpleNamespace(
                component_use_dtypes=lambda *_args: {},
            ),
        ),
        patch.object(
            gpu_worker_module,
            "peek_global_component_residency_manager",
            return_value=None,
        ),
    ):
        yield


def _run_residency_hint(
    worker: GPUWorker,
    headrooms_gb: list[float],
    *,
    num_inference_steps: int = 10,
) -> tuple[list[list[str]], Mock]:
    workload = DefaultWorkload(
        width=64, height=64, num_frames=1, num_inference_steps=num_inference_steps
    )
    with (
        patch.object(
            gpu_worker_module, "resolve_default_workload", return_value=workload
        ) as resolve_wl,
        _residency_manager_stubs(),
    ):
        results = [
            worker.get_can_stay_resident_components(headroom_gb)
            for headroom_gb in headrooms_gb
        ]
    return results, resolve_wl


def test_worker_residency_helpers(monkeypatch):
    worker = _residency_report_worker(
        modules={"transformer": torch.nn.Linear(2, 2)},
        node_local_gpu_worker_count=4,
    )

    manager = Mock()
    manager.placement_modules.return_value = {"lazy": torch.nn.Linear(1, 1)}
    with patch.object(
        gpu_worker_module,
        "peek_global_component_residency_manager",
        return_value=manager,
    ):
        assert set(worker._auto_residency_modules()) == {"lazy"}

    with patch.object(
        gpu_worker_module, "peek_global_component_residency_manager", return_value=None
    ):
        assert set(worker._auto_residency_modules()) == {"transformer"}

    monkeypatch.setattr(
        gpu_worker_module,
        "host_memory_available_bytes",
        lambda: gpu_worker_module.HOST_COPY_RESERVE_BYTES + 16 * GIB_BYTES,
    )
    assert worker._host_transition_headroom_bytes() == 4 * GIB_BYTES


@pytest.mark.parametrize(
    "budget_side_effect,total_bytes,expected_headroom_gb",
    [
        (12 * GIB_BYTES, 80 * GIB_BYTES, 1.0),
        (8 * GIB_BYTES, 80 * GIB_BYTES, 0.0),
        (RuntimeError("no mem_get_info"), 16 * GIB_BYTES, 5.0),
    ],
)
def test_residency_hint_uses_effective_device_budget(
    budget_side_effect, total_bytes, expected_headroom_gb
):
    worker = _residency_report_worker()
    if isinstance(budget_side_effect, Exception):
        worker._auto_residency_budget_bytes = Mock(side_effect=budget_side_effect)
    else:
        worker._auto_residency_budget_bytes = Mock(return_value=budget_side_effect)
    worker.get_can_stay_resident_components = Mock(return_value=[])
    output = SimpleNamespace(metrics=None)
    snapshot = SimpleNamespace(
        peak_reserved_mb=11 * 1024,
        peak_allocated_mb=10 * 1024,
    )

    with (
        patch.object(
            gpu_worker_module, "capture_memory_snapshot", return_value=snapshot
        ),
        patch.object(
            current_platform, "get_device_total_memory", return_value=total_bytes
        ),
    ):
        worker.do_mem_analysis(output)

    worker.get_can_stay_resident_components.assert_called_once_with(
        expected_headroom_gb
    )
    assert output.peak_memory_mb == 11 * 1024


def test_get_can_stay_resident_components_ranks_offloaded_by_h2d_savings():
    # fp32 Linear(512, 512) = 1 MiB; Linear(1024, 512) = 2 MiB.
    modules = {
        "vae": torch.nn.Linear(1024, 512, bias=False),
        "text_encoder": torch.nn.Linear(512, 512, bias=False),
        "text_encoder_2": torch.nn.Linear(768, 512, bias=False),
        "transformer": torch.nn.Linear(1024, 512, bias=False),
        "fixed_comp": torch.nn.Linear(1024, 512, bias=False),
    }
    modes = {
        "vae": RESIDENT,
        "text_encoder": COMPONENT_OFFLOAD,
        "text_encoder_2": SNAPSHOT_OFFLOAD,
        "transformer": COMPONENT_OFFLOAD,
        "fixed_comp": COMPONENT_OFFLOAD,
    }
    worker = _residency_report_worker(
        modules=modules,
        residency_mode=modes.__getitem__,
        explicit_residency_mode=lambda name: (
            modes[name] if name in ("transformer", "text_encoder_2") else None
        ),
        strategies={"fixed_comp": ComponentResidencyStrategy()},
    )
    results, resolve_wl = _run_residency_hint(
        worker,
        [_ONE_MIB_GB * 2.5, _ONE_MIB_GB * 4.0, _ONE_MIB_GB * 5.0],
    )
    # Fits 2.5 MiB: higher-H2D transformer (2 MiB, even when explicitly
    # offloaded) beats text_encoder_2 (1.5 MiB snapshot-offload) and
    # text_encoder (1 MiB); resident vae and fixed_comp are excluded.
    assert results[0] == ["transformer"]
    # Fits 4.0 MiB: transformer (2 MiB) + snapshot-offloaded text_encoder_2 (1.5 MiB).
    assert results[1] == ["transformer", "text_encoder_2"]
    # Fits all three offloaded components in H2D-savings order.
    assert results[2] == ["transformer", "text_encoder_2", "text_encoder"]
    assert resolve_wl.call_count == 1

    # Automatic planning still excludes snapshot-offloaded components.
    workload = DefaultWorkload(
        width=64, height=64, num_frames=1, num_inference_steps=10
    )
    with _residency_manager_stubs():
        planner_targets = worker._collect_auto_residency_targets(workload)
    assert all(t.component_name != "text_encoder_2" for t in planner_targets)

    # Failed default-workload resolution is cached so repeated hints stay cheap.
    failing_worker = _residency_report_worker()
    with patch.object(
        gpu_worker_module,
        "resolve_default_workload",
        side_effect=RuntimeError("unknown"),
    ) as resolve_fail:
        assert failing_worker._default_workload_for_hint() is None
        assert failing_worker._default_workload_for_hint() is None
        assert resolve_fail.call_count == 1


def test_residency_hint_ranks_layerwise_promotions_by_incremental_h2d_savings():
    # Two equal-size 4-layer DiTs (4 x 1 MiB = 4 MiB each): `transformer`
    # already retains 3 layers across denoising steps while `transformer_2`
    # streams every layer. With room for one promotion, `transformer_2` yields
    # greater incremental H2D savings despite sorting after `transformer` by name.
    modules = {
        "transformer": _LayerwiseHintModule(
            num_layers=4, layer_shape=(512, 512), resident_layers=3
        ),
        "transformer_2": _LayerwiseHintModule(
            num_layers=4, layer_shape=(512, 512), resident_layers=0
        ),
    }
    worker = _residency_report_worker(
        modules=modules,
        residency_mode=lambda _name: LAYERWISE_OFFLOAD,
    )
    results, _ = _run_residency_hint(
        worker, [_ONE_MIB_GB * 5.0, _ONE_MIB_GB * 9.0], num_inference_steps=10
    )
    assert results[0] == ["transformer_2"]
    assert results[1] == ["transformer_2", "transformer"]


def test_residency_hint_charges_host_resident_tables_for_layerwise_components():
    # Managed blocks = 4 x 0.5 MiB = 2 MiB; host-resident `shared` embedding
    # table = 1024 x 512 fp32 = 2 MiB; total resident footprint = 4 MiB.
    modules = {
        "text_encoder": _LayerwiseHintModule(
            num_layers=4,
            layer_shape=(512, 256),
            resident_layers=0,
            host_table_shape=(1024, 512),
        )
    }
    worker = _residency_report_worker(
        modules=modules,
        residency_mode=lambda _name: LAYERWISE_OFFLOAD,
    )

    # 3 MiB fits the 2 MiB managed blocks alone, but not blocks + 2 MiB table.
    results, _ = _run_residency_hint(
        worker, [_ONE_MIB_GB * 3.0, _ONE_MIB_GB * 4.5], num_inference_steps=4
    )
    assert results[0] == []
    assert results[1] == ["text_encoder"]
