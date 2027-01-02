import json

import pytest
from sglang_simulator.simulation.types import RequestStats
from sglang_simulator.simulation.utils import calc_metrics
from test_simulation_sglang_serving import (
    REPLAY_CONFIG,
    SGLangServingRunner,
    assert_decode_metrics,
)

REQUEST_RATE = 1
SEED = 123
ARRIVAL_TOLERANCE_S = 0.05
DURATION_TOLERANCE = 0.05
LATENCY_TOLERANCE = 0.25
RELATIVE_TOLERANCES = {
    "duration": DURATION_TOLERANCE,
    "request_throughput": DURATION_TOLERANCE,
    "input_throughput": DURATION_TOLERANCE,
    "output_throughput": DURATION_TOLERANCE,
    "mean_e2e_latency_ms": LATENCY_TOLERANCE,
    "mean_ttft_ms": LATENCY_TOLERANCE,
    "mean_tpot_ms": LATENCY_TOLERANCE,
    "mean_itl_ms": LATENCY_TOLERANCE,
}


def _run_mode(mode, tmp_path, config_path):
    case_dir = tmp_path / mode
    case_dir.mkdir()
    runner = SGLangServingRunner(config_path, case_dir, mode=mode)
    try:
        metrics = runner.benchmark(
            case_dir / "benchmark.json",
            workload="random",
            request_rate=REQUEST_RATE,
            seed=SEED,
        )
        arrivals = []
        if mode == "offline":
            with (runner.output_dir / "request.jsonl").open() as requests:
                arrivals = sorted(
                    req["created_time"] for req in map(json.loads, requests)
                )
            trace_metrics = runner.benchmark(
                case_dir / "benchmark-trace.json", workload="timestamp_trace"
            )
            assert_decode_metrics(trace_metrics)
            with (runner.output_dir / "request.jsonl").open() as requests:
                trace_arrivals = sorted(
                    req["created_time"] for req in map(json.loads, requests)
                )
            assert trace_arrivals == pytest.approx([0, 0.075, 0.250])
    finally:
        runner.shutdown()
    return metrics, arrivals


def test_request_rate_offline_matches_blocking(tmp_path):
    # Give both clocks the same batch latencies. Requests should overlap, with
    # enough time per token to measure scheduling independently of HTTP overhead.
    table_path = tmp_path / "replay-table.json"
    table_path.write_text(json.dumps({"[[4096, 0]]": 0.25, "[[1, 4096]]": 0.012}))
    config = json.loads(REPLAY_CONFIG.read_text())
    config["predictor"]["database_path"] = str(table_path)
    config_path = tmp_path / "sim-config.json"
    config_path.write_text(json.dumps(config))

    offline_metrics, offline_arrivals = _run_mode("offline", tmp_path, config_path)
    blocking_metrics, _ = _run_mode("blocking", tmp_path, config_path)

    for metrics in (offline_metrics, blocking_metrics):
        assert_decode_metrics(metrics, total_output_tokens=3 * 32)

    assert len(offline_arrivals) == 3
    assert offline_arrivals[1] > 0.5
    assert offline_metrics["max_concurrent_requests"] == 2
    # The native client paces the same seeded workload on the wall clock.
    assert blocking_metrics["duration"] >= offline_arrivals[-1] - ARRIVAL_TOLERANCE_S
    assert (
        offline_metrics["total_input"]
        == blocking_metrics["total_input_tokens"]
        == 3 * 4096
    )
    for key, tolerance in RELATIVE_TOLERANCES.items():
        expected = pytest.approx(blocking_metrics[key], rel=tolerance)
        assert offline_metrics[key] == expected, key


def test_offline_metrics_without_first_token():
    """A profile with no generated tokens still reports submitted requests."""
    metrics = calc_metrics([RequestStats(rid="rejected", created_time=0)])
    assert metrics["num_requests"] == 1
    assert metrics["completed"] == 0
    assert metrics["mean_ttft_ms"] == 0
    assert metrics["max_output_tokens_per_s"] == 0


def test_offline_metrics_skip_rejected_request():
    """An earlier rejection must not shift the output rate buckets."""
    rejected = RequestStats(rid="rejected", created_time=0, output_length=32)
    served = RequestStats(
        rid="served",
        created_time=0.75,
        queue_start=0.75,
        queue_end=0.75,
        last_event_time=1.125,
        output_length=2,
        gen_token_latencies=[0.125, 0.25],
    )
    metrics = calc_metrics([rejected, served])
    assert metrics["num_requests"] == 2
    assert metrics["completed"] == 1
    assert metrics["total_input"] == 1
    assert metrics["total_output"] == 2
    assert metrics["mean_ttft_ms"] == 125
    assert metrics["max_output_tokens_per_s"] == 2


@pytest.mark.parametrize("mode", ["OFFLINE", "BLOCKING"])
@pytest.mark.parametrize("ignore", [False, True])
def test_ignore_cpu_overhead_requires_offline(monkeypatch, mode, ignore):
    from sglang_simulator.simulation.manager import ConfigManager

    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", mode)
    monkeypatch.setattr(
        ConfigManager,
        "_get_raw_config",
        classmethod(lambda cls: {"scheduler": {"ignore_cpu_overhead": ignore}}),
    )
    monkeypatch.setattr(ConfigManager, "_ignore_cpu_overhead", None)
    if ignore and mode == "BLOCKING":
        with pytest.raises(ValueError, match="OFFLINE"):
            ConfigManager.ignore_cpu_overhead()
        # Initialization fails before loading any predictor or model assets.
        with pytest.raises(ValueError, match="OFFLINE"):
            ConfigManager.get_inference_time_predictor(None, None, None)
    else:
        assert ConfigManager.ignore_cpu_overhead() is ignore


@pytest.mark.parametrize("ignore_cpu_overhead", [False, True])
@pytest.mark.parametrize("host_work", [0.020, 0.200])
@pytest.mark.parametrize(
    "previous_token_time,last_real_time",
    [(0.1, 100.0), (0.99, 100.0), (0.0, 0.0)],
)
def test_offline_idle_host_work_is_counted_once(
    monkeypatch, previous_token_time, last_real_time, host_work, ignore_cpu_overhead
):
    """Idle host work only delays the next token when it overruns its arrival."""
    from types import SimpleNamespace

    from sglang_simulator.simulation.manager import StateManager
    from sglang_simulator.simulation.sglang import scheduler as scheduler_hooks
    from sglang_simulator.simulation.sglang.req_stats_manager import RequestStatsManager
    from sglang_simulator.simulation.types import SimulationMode

    class Clock:
        now = 100.0

        def time(self):
            return self.now

        def perf_counter(self):
            return self.now

    class Scheduler:
        server_args = SimpleNamespace(disaggregation_mode="null")
        sim_draft_distribution = SimpleNamespace(enabled=False)
        disagg_decode_prealloc_queue = None
        disagg_decode_transfer_queue = None

        def __init__(self):
            pass

        def _create_generation_req(self, *args, **kwargs):
            raise AssertionError("The idle clock test does not submit requests")

        def init_req_max_new_tokens(self, req):
            raise AssertionError("The idle clock test does not initialize requests")

        def _prefetch_kvcache(self):
            pass

        def get_new_batch_prefill(self):
            return None

        def get_new_prebuilt_batch(self):
            return None

        def run_batch(self, batch):
            pass

        def process_batch_result(self, batch, result):
            clock.now += 0.003

        def event_loop_normal(self):
            pass

        def init_request_dispatcher(self):
            pass

    clock = Clock()
    stats_manager = RequestStatsManager()
    monkeypatch.setattr(scheduler_hooks, "time", clock)
    monkeypatch.setattr(scheduler_hooks, "request_stats_manager", stats_manager)
    monkeypatch.setattr(
        scheduler_hooks.ConfigManager,
        "ignore_cpu_overhead",
        lambda: ignore_cpu_overhead,
    )
    hook = scheduler_hooks.C_SchedulerHook
    monkeypatch.setattr(hook, "SIM_MODE", SimulationMode.OFFLINE)
    monkeypatch.setattr(hook, "ITERATION_STATS", [])
    monkeypatch.setattr(
        hook,
        "REQ_DISPATCHER",
        SimpleNamespace(has_next=lambda: True, next_req_from_future_ts=lambda: 1.0),
    )
    hook.hook(Scheduler)
    scheduler = object.__new__(Scheduler)
    scheduler.running_batch = SimpleNamespace(reqs=[])
    scheduler.waiting_queue = []
    batch_type = type(
        "ScheduleBatch", (), {"__module__": "sglang.srt.managers.schedule_batch"}
    )
    batch = batch_type()
    batch.reqs = [SimpleNamespace(rid="next", output_ids=[1])]
    stats = stats_manager.get_req_stats("next")
    stats.created_time = stats.last_event_time = 1.0

    StateManager.reset()
    try:
        StateManager.set_global_clock(previous_token_time)
        StateManager.set_last_real_time_ts(last_real_time)
        clock.now += host_work
        scheduler.get_new_batch_prefill()
        clock.now += 0.002
        StateManager.set_current_inference_dur(0.010)
        scheduler.process_batch_result(batch, None)
        assert hook.ITERATION_STATS[-1]["requests"] == []
        if ignore_cpu_overhead:
            expected_latency = 0.010001
        else:
            arrival_clock = max(
                previous_token_time + (host_work if last_real_time else 0.0), 1.000001
            )
            expected_latency = arrival_clock + 0.015 - 1.0
        assert stats.gen_token_latencies == pytest.approx([expected_latency])
        assert StateManager.get_last_real_time_ts() == clock.now

        before = StateManager.get_global_clock()
        clock.now += 0.004
        scheduler.process_batch_result(None, None)
        assert StateManager.get_global_clock() - before == pytest.approx(
            0.0 if ignore_cpu_overhead else 0.007
        )
        assert StateManager.get_last_real_time_ts() == clock.now
    finally:
        StateManager.reset()
