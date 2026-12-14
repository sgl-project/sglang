import json

import pytest
import requests
from test_simulation_sglang_serving import (
    ADMIN_API_KEY,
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


def _finished_output(runner, stream):
    payload = {
        "input_ids": [3, 4, 5, 6],
        "sampling_params": {"max_new_tokens": 3, "ignore_eos": True},
        "stream": stream,
    }
    with requests.post(
        runner.base_url + "/generate", json=payload, stream=stream, timeout=30
    ) as response:
        response.raise_for_status()
        if stream:
            frames = [
                json.loads(line[6:])["meta_info"]
                for line in response.iter_lines()
                if line.startswith(b"data: ") and line != b"data: [DONE]"
            ]
            assert not any(frame.get("output") for frame in frames[:-1])
            meta = frames[-1]
        else:
            meta = response.json()["meta_info"]
    assert meta["finish_reason"]
    row = meta["output"][-1]
    assert row["rid"] == meta["id"]
    assert row["input_length"] == meta["prompt_tokens"] == 4
    assert row["output_length"] == meta["completion_tokens"] == 3
    assert (
        row["created_time"]
        <= row["queue_start"]
        <= row["queue_end"]
        <= row["last_event_time"]
    )
    gaps = row["gen_token_latencies"]
    assert len(gaps) == 3 and all(gap > 0 for gap in gaps)
    assert sum(gaps) == pytest.approx(row["last_event_time"] - row["created_time"])
    return row


def _run_mode(mode, tmp_path, config_path):
    case_dir = tmp_path / mode
    case_dir.mkdir()
    runner = SGLangServingRunner(
        config_path,
        case_dir,
        mode=mode,
        engine_args=("--disable-overlap-schedule", "--incremental-streaming-output"),
    )
    try:
        metrics = runner.benchmark(
            case_dir / "benchmark.json",
            workload="random",
            request_rate=REQUEST_RATE,
            seed=SEED,
        )
        arrivals = []
        if mode == "offline":
            arrivals = sorted(req["created_time"] for req in metrics["request_outputs"])
            assert not runner.output_dir.exists()
            trace_metrics = runner.benchmark(
                case_dir / "benchmark-trace.json",
                workload="timestamp_trace",
                profile=True,
            )
            assert_decode_metrics(trace_metrics)
            trace_arrivals = sorted(
                req["created_time"] for req in trace_metrics["request_outputs"]
            )
            assert trace_arrivals == pytest.approx([0, 0.075, 0.250])
            (profile_file,) = runner.output_dir.glob("*/iteration.jsonl")
            assert profile_file.stat().st_size > 0

        outputs = [_finished_output(runner, stream=False)]
        manual_dir = case_dir / "manual-profile"
        headers = {"Authorization": f"Bearer {ADMIN_API_KEY}"}
        requests.post(
            runner.base_url + "/start_profile",
            json={
                "output_dir": str(manual_dir),
                "profile_prefix": "test",
                "profile_id": "123",
            },
            headers=headers,
            timeout=30,
        ).raise_for_status()
        outputs.append(_finished_output(runner, stream=True))
        requests.post(
            runner.base_url + "/stop_profile", headers=headers, timeout=30
        ).raise_for_status()
        filename = (
            "test-123-TP-0.iteration.jsonl" if mode == "blocking" else "iteration.jsonl"
        )
        rows = [
            json.loads(line)
            for line in (manual_dir / filename).read_text().splitlines()
        ]
        assert len(rows) == 3
        assert all(row["requests"] and row["forward_latency"] > 0 for row in rows)
        if mode == "blocking":
            assert any(row["blocking_wall_latency"] > 0 for row in rows)
            assert all(row["postprocess_latency"] >= 0 for row in rows)
    finally:
        runner.shutdown()
    return metrics, arrivals, outputs


def test_request_rate_offline_matches_blocking(tmp_path):
    # Give both clocks the same batch latencies. Requests should overlap, with
    # enough time per token to measure scheduling independently of HTTP overhead.
    table_path = tmp_path / "replay-table.json"
    table_path.write_text(json.dumps({"[[4096, 0]]": 0.25, "[[1, 4096]]": 0.012}))
    config = json.loads(REPLAY_CONFIG.read_text())
    config["predictor"]["database_path"] = str(table_path)
    config_path = tmp_path / "sim-config.json"
    config_path.write_text(json.dumps(config))

    offline_metrics, offline_arrivals, offline_outputs = _run_mode(
        "offline", tmp_path, config_path
    )
    blocking_metrics, _, blocking_outputs = _run_mode("blocking", tmp_path, config_path)

    for offline, blocking in zip(offline_outputs, blocking_outputs, strict=True):
        assert offline.keys() == blocking.keys()
        assert offline["final_device_hit_len"] == blocking["final_device_hit_len"]
    assert blocking_outputs[1]["final_device_hit_len"] > 0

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
    batch.reqs = [SimpleNamespace(rid="next", output_ids=[1], spec_verify_ct=0)]
    stats = stats_manager.start("next")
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
        assert hook.ITERATION_STATS == []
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
