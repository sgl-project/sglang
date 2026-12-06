import json

import pytest
from test_simulation_sglang_serving import (
    SIM_CONFIGS,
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


def _relative_error(actual, expected):
    return abs(actual - expected) / abs(expected)


def _run_mode(mode, tmp_path):
    case_dir = tmp_path / mode
    case_dir.mkdir()
    runner = SGLangServingRunner(SIM_CONFIGS["aisimulate_sol"], case_dir, mode=mode)
    try:
        metrics = runner.benchmark(
            case_dir / "benchmark.json", request_rate=REQUEST_RATE, seed=SEED
        )
    finally:
        runner.shutdown()

    requests = [
        json.loads(line)
        for line in (runner.output_dir / "request.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    requests.sort(key=lambda request: request["created_time"])
    return metrics, requests


def test_request_rate_offline_matches_blocking(tmp_path):
    offline_metrics, offline_requests = _run_mode("offline", tmp_path)
    blocking_metrics, blocking_requests = _run_mode("blocking", tmp_path)

    for metrics in (offline_metrics, blocking_metrics):
        assert_decode_metrics(metrics)

    assert len(offline_requests) == len(blocking_requests) == 3

    offline_arrivals = [request["created_time"] for request in offline_requests]
    blocking_arrivals = [request["created_time"] for request in blocking_requests]
    assert offline_arrivals[1] > 0.5
    assert blocking_arrivals[1] > 0.5
    assert offline_arrivals == pytest.approx(blocking_arrivals, abs=ARRIVAL_TOLERANCE_S)
    assert (
        offline_metrics["max_concurrent_requests"]
        == blocking_metrics["max_concurrent_requests"]
        == 1
    )

    for key in ("completed", "total_input", "total_output"):
        assert offline_metrics[key] == blocking_metrics[key]

    for key, tolerance in RELATIVE_TOLERANCES.items():
        error = _relative_error(offline_metrics[key], blocking_metrics[key])
        assert error <= tolerance, (
            key,
            offline_metrics[key],
            blocking_metrics[key],
            error,
            tolerance,
        )


@pytest.mark.parametrize(
    "previous_token_time,last_real_time,expected_latency",
    [(0.1, 100.0, 0.015001), (0.99, 100.0, 0.025), (0.0, 0.0, 0.015001)],
)
def test_offline_idle_host_work_is_counted_once(
    monkeypatch, previous_token_time, last_real_time, expected_latency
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
        def __init__(self):
            pass

        def _prefetch_kvcache(self):
            pass

        def get_new_batch_prefill(self):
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
    hook = scheduler_hooks.C_SchedulerHook
    monkeypatch.setattr(hook, "SIM_MODE", SimulationMode.OFFLINE)
    monkeypatch.setattr(hook, "ITERATION_STATS", [])
    monkeypatch.setattr(
        hook,
        "REQ_DISPATCHER",
        SimpleNamespace(has_next=lambda: True, next_req_from_future_ts=lambda: 1.0),
    )
    monkeypatch.setattr(
        hook, "SIMULATION_BATCH", SimpleNamespace(request_info=lambda: [[8, 0]])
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
        clock.now += 0.020
        scheduler.get_new_batch_prefill()
        clock.now += 0.002
        StateManager.set_current_inference_dur(0.010)
        scheduler.process_batch_result(batch, None)
        assert stats.gen_token_latencies == pytest.approx([expected_latency])
    finally:
        StateManager.reset()


def test_profile_metrics_skip_unregistered_warmup_request():
    """A warm-up request the dispatcher skipped must not reach profile metrics.

    In BLOCKING mode its first latency is a wall-clock timestamp, which once sized
    the throughput buckets to ~1.8e9 entries and crashed the scheduler.
    """
    from sglang_simulator.simulation.sglang.req_stats_manager import RequestStatsManager
    from sglang_simulator.simulation.sglang.scheduler import (
        select_profiled_request_stats,
    )
    from sglang_simulator.simulation.utils import calc_metrics

    stats_manager = RequestStatsManager()
    # Batch hooks create stats on first sight; the warm-up keeps the defaults.
    warmup = stats_manager.get_req_stats("warmup")
    warmup.gen_token_latencies.append(1.8e9)
    warmup.last_event_time = 1.8e9
    registered = stats_manager.get_req_stats("registered")
    registered.input_length = 8
    registered.output_length = 1
    registered.created_time = registered.queue_start = registered.queue_end = 0.5
    registered.gen_token_latencies.append(0.02)
    registered.last_event_time = 0.52

    stats = select_profiled_request_stats(stats_manager.get_all_req_stats())

    assert [item.rid for item in stats] == ["registered"]
    assert calc_metrics(stats)["completed"] == 1
