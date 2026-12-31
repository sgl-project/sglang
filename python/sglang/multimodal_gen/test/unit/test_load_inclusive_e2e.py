import io
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.runtime.entrypoints import launch_server as launcher
from sglang.multimodal_gen.runtime.observability.perf_logger import RequestPerfRecord
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.test.scripts import gen_perf_baselines
from sglang.multimodal_gen.test.server import test_server_common as server
from sglang.multimodal_gen.test.server import test_server_utils as utils
from sglang.multimodal_gen.test.server.test_server_utils import PerformanceValidator
from sglang.multimodal_gen.test.server.testcase_configs import (
    DiffusionSamplingParams,
    DiffusionServerArgs,
    DiffusionTestCase,
    PerformanceSummary,
    ScenarioConfig,
    ToleranceConfig,
)


def test_ci_load_slots_limit_only_single_h100(monkeypatch, tmp_path):
    monkeypatch.setenv("SGLANG_DIFFUSION_CACHE_ROOT", str(tmp_path))
    monkeypatch.setenv("SUITE", "base-b-diffusion-test-1-gpu-large")
    with ExitStack() as held:
        for _ in range(3):
            held.enter_context(server._server_start_slot())
        clock = Mock()
        monkeypatch.setattr(server, "time", clock)
        with monkeypatch.context() as other:
            other.setenv("SUITE", "base-b-diffusion-test-2-gpu-large")
            with server._server_start_slot():
                clock.monotonic.assert_not_called()

        # A stuck runner must not block another job indefinitely.
        clock.monotonic.side_effect = [0, 121]
        with server._server_start_slot():
            clock.sleep.assert_not_called()

        clock.monotonic.side_effect = [0, 0, 0.25]
        clock.sleep.side_effect = lambda delay: held.close()
        with server._server_start_slot():
            clock.sleep.assert_called_once()


@pytest.fixture
def validator(monkeypatch):
    monkeypatch.setenv("SGLANG_GEN_BASELINE", "0")
    monkeypatch.setattr(utils.current_platform, "is_hip", lambda: False)
    scenario = ScenarioConfig.from_dict(
        {
            "stages_ms": {},
            "denoise_step_ms": {},
            "expected_e2e_ms": 1000,
            "expected_avg_denoise_ms": 0,
            "expected_median_denoise_ms": 0,
            "expected_load_ms": 4000,
        }
    )
    return PerformanceValidator(scenario, ToleranceConfig(0.25, 0, 0, 0, 0), [])


def test_slow_loading_fails_even_when_inference_passes(validator):
    summary = PerformanceSummary(1000, 0, 0, {}, [], {}, {}, load_time_ms=6000)
    validator.validate_e2e(summary)
    with pytest.raises(AssertionError, match="Load Latency"):
        validator.validate_load(summary)


def test_fast_loading_cannot_hide_inference_regression(validator):
    summary = PerformanceSummary(2000, 0, 0, {}, [], {}, {}, load_time_ms=1000)
    validator.validate_load(summary)
    with pytest.raises(AssertionError, match="E2E Latency"):
        validator.validate_e2e(summary)


def test_load_tolerance_widens_only_the_load_check(validator):
    """A profile's load tolerance widens the load check alone; without one, load
    stays on the E2E tolerance."""
    summary = PerformanceSummary(1300, 0, 0, {}, [], {}, {}, load_time_ms=5500)
    with pytest.raises(AssertionError, match="Load Latency"):
        validator.validate_load(summary)

    validator.tolerances = ToleranceConfig(0.25, 0, 0, 0, 0, load=0.4)
    validator.validate_load(summary)
    with pytest.raises(AssertionError, match="E2E Latency"):
        validator.validate_e2e(summary)


@pytest.mark.parametrize("load_time_ms", [None, 0, float("nan"), 1234.5])
def test_baseline_script_preserves_required_load_measurement(monkeypatch, load_time_ms):
    case = DiffusionTestCase(
        "load-baseline",
        DiffusionServerArgs("test", modality="image"),
        DiffusionSamplingParams(prompt="test"),
    )
    context = SimpleNamespace(
        port=1234, load_time_ms=load_time_ms, perf_log_path="unused", cleanup=Mock()
    )
    monkeypatch.setattr(
        gen_perf_baselines,
        "ServerManager",
        Mock(return_value=Mock(start=lambda: context)),
    )
    monkeypatch.setattr(gen_perf_baselines, "get_dynamic_server_port", lambda: 1234)
    monkeypatch.setattr(gen_perf_baselines, "_build_server_extra_args", lambda case: "")
    monkeypatch.setattr(gen_perf_baselines, "_openai_client", Mock())
    monkeypatch.setattr(
        gen_perf_baselines,
        "get_generate_fn",
        lambda **kwargs: lambda *args: ("request", b"output"),
    )
    monkeypatch.setattr(gen_perf_baselines.current_platform, "is_cuda", lambda: False)
    record = RequestPerfRecord(
        request_id="request",
        commit_hash="test",
        tag="test",
        stages=[],
        steps=[],
        total_duration_ms=1000,
    )
    monkeypatch.setattr(
        gen_perf_baselines, "wait_for_req_perf_record", lambda *args, **kwargs: record
    )
    if load_time_ms == 1234.5:
        scenario = ScenarioConfig.from_dict(gen_perf_baselines._run_case(case))
        assert scenario.expected_load_ms == 1234.5
        assert scenario.expected_e2e_ms == 1000
    else:
        with pytest.raises(ValueError, match="load duration missing or invalid"):
            gen_perf_baselines._run_case(case)
    context.cleanup.assert_called_once()


@pytest.mark.parametrize("duration", [None, 0, -1, float("nan"), float("inf")])
def test_missing_or_invalid_load_duration_fails(validator, duration):
    summary = PerformanceSummary(1000, 0, 0, {}, [], {}, {}, load_time_ms=duration)
    with pytest.raises(AssertionError, match="Load duration missing or invalid"):
        validator.validate_load(summary)


@pytest.mark.parametrize("duration", [None, 0, -1, float("nan"), float("inf")])
def test_missing_or_invalid_load_baseline_fails(validator, duration):
    validator.scenario.expected_load_ms = duration
    summary = PerformanceSummary(1000, 0, 0, {}, [], {}, {}, load_time_ms=4000)
    with pytest.raises(AssertionError, match="Load baseline missing or invalid"):
        validator.validate_load(summary)


def test_fast_inference_cannot_hide_loading_regression(validator):
    summary = PerformanceSummary(1, 0, 0, {}, [], {}, {}, load_time_ms=5500)
    validator.validate_e2e(summary)
    with pytest.raises(AssertionError, match="Load Latency"):
        validator.validate_load(summary)


def test_repeated_requests_use_same_load_measurement(validator):
    for inference_ms in (1000, 900, 950):
        summary = PerformanceSummary(
            inference_ms, 0, 0, {}, [], {}, {}, load_time_ms=4000
        )
        validator.validate_e2e(summary)
        validator.validate_load(summary)


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("warmup_seconds", [0, 120])
def test_server_load_clock_excludes_warmup(
    monkeypatch, tmp_path, workers, warmup_seconds, validator
):
    clock = [1_000_000_000]
    output = io.StringIO()
    monkeypatch.setattr(utils.time, "monotonic_ns", lambda: clock[0])
    monkeypatch.setattr(utils.current_platform, "is_hip", lambda: False)
    monkeypatch.setattr(utils.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(
        utils, "prepare_perf_log", lambda: (tmp_path, tmp_path / "perf.jsonl")
    )
    monkeypatch.setattr(launcher, "configure_logger", Mock())
    monkeypatch.setattr(launcher, "logger", Mock())
    launcher.logger.info.side_effect = lambda message, *args: output.write(
        (message % args) + "\n"
    )

    def ready(
        payload, ranks, name_prefix, ulysses_peer_devices, numa_node=None, preload=None
    ):
        assert ulysses_peer_devices == {}
        assert numa_node is None
        # The HTTP stack loads beside the workers.
        assert preload is not None
        restored_args = payload.materialize()
        assert isinstance(restored_args, ServerArgs)
        assert restored_args.num_gpus == workers
        assert ranks == [(i, i) for i in range(workers)]
        clock[0] += workers * 1_000_000_000
        return [Mock() for _ in ranks]

    monkeypatch.setattr(launcher, "_start_scheduler_processes", ready)
    monkeypatch.setattr(launcher, "shutdown_scheduler_processes", Mock())

    def warmup(args, *, worker_pids):
        assert len(worker_pids) == workers
        clock[0] += warmup_seconds * 1_000_000_000

    monkeypatch.setattr(launcher, "launch_http_server_only", warmup)
    monkeypatch.setattr(ServerArgs, "__post_init__", lambda self: None)
    args = ServerArgs(
        model_path="test",
        num_gpus=workers,
        nnodes=1,
        node_rank=0,
        master_port=1234,
        webui=False,
        pipeline_config=PipelineConfig(),
    )

    def spawn(*unused_args, **unused_kwargs):
        launcher.launch_server(args)
        return SimpleNamespace(pid=1234, stdout=io.StringIO(output.getvalue()))

    monkeypatch.setattr(utils.subprocess, "Popen", spawn)
    manager = utils.ServerManager("test", 1234)
    monkeypatch.setattr(manager, "_wait_for_ready", Mock())
    context = manager.start()
    context._log_thread.join(timeout=5)
    assert not context._log_thread.is_alive()
    assert context.load_time_ms == workers * 1000
    summary = PerformanceSummary(
        1000, 0, 0, {}, [], {}, {}, load_time_ms=context.load_time_ms
    )
    validator.validate_e2e(summary)
    validator.validate_load(summary)
