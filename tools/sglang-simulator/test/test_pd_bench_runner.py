"""PD multi-round load feedback regressions on synthetic stats; no engine starts."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sglang_simulator.dataset import GenericRequest, SimpleDataset
from sglang_simulator.simulation.benchmark import BenchmarkConfig
from sglang_simulator.simulation.types import RequestStats


@pytest.mark.parametrize("ignore_cpu_overhead", [False, True])
def test_pd_blocking_is_rejected_before_starting_instances(
    monkeypatch, ignore_cpu_overhead
):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    from benchmark.simulator import pd_bench_runner

    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")
    monkeypatch.setattr(
        pd_bench_runner.ConfigManager,
        "ignore_cpu_overhead",
        lambda: ignore_cpu_overhead,
    )
    router_factory = Mock(side_effect=AssertionError("router must not be built"))
    engine_factory = Mock(side_effect=AssertionError("engine must not start"))
    monkeypatch.setattr(pd_bench_runner, "PDRouter", router_factory)
    monkeypatch.setattr(pd_bench_runner, "SGLangBenchmarkRunner", engine_factory)
    with pytest.raises(ValueError, match="PD simulation requires OFFLINE"):
        pd_bench_runner.PDDisaggBenchmarkRunner(object(), object())
    router_factory.assert_not_called()
    engine_factory.assert_not_called()


@pytest.mark.parametrize("origin", [0.0, 100.0, 1_700_000_000.0])
@pytest.mark.parametrize("reverse", [False, True])
def test_pd_metrics_are_time_translation_invariant(monkeypatch, origin, reverse):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    from benchmark.simulator.pd_bench_runner import PDDisaggBenchmarkRunner

    stats = [
        RequestStats(
            rid=f"r-{i}",
            created_time=origin + i,
            queue_start=origin + i,
            queue_end=origin + i + 0.25,
            last_event_time=origin + i + 2,
            input_length=4,
            output_length=2,
            gen_token_latencies=[1.0, 1.0],
            kv_prefill_chunks=[{"t": origin + i + 1, "extend_end": 4}],
        )
        for i in range(2)
    ]
    if reverse:
        stats.reverse()
    before = [asdict(stat) for stat in stats]
    runner = object.__new__(PDDisaggBenchmarkRunner)
    runner.prefill_runners = runner.decode_runners = [object()]
    runner._run_pass = Mock(return_value=([{}], {}))
    runner.annotate_kv_transfers = Mock(return_value=2)
    runner.carry_prefill_end_to_decode = Mock(return_value=2)
    runner.build_combined_request_stats = Mock(return_value=stats)
    dataset = SimpleDataset(
        reqs=[GenericRequest(token_ids=[1], input_length=1, output_length=2)] * 2
    )

    metrics = runner._simulate(BenchmarkConfig(), dataset)
    assert metrics["duration"] == pytest.approx(3.0)
    assert metrics["request_throughput"] == pytest.approx(2 / 3)
    assert metrics["input_throughput"] == pytest.approx(8 / 3)
    assert metrics["output_throughput"] == pytest.approx(4 / 3)
    assert metrics["concurrency"] == pytest.approx(4 / 3)
    assert metrics["max_concurrent_requests"] == 2
    assert metrics["mean_ttft_ms"] == pytest.approx(1000)
    assert metrics["mean_tpot_ms"] == pytest.approx(1000)
    assert [asdict(stat) for stat in runner.request_stats] == before


def test_pd_empty_workload_runs_both_passes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    from benchmark.simulator.pd_bench_runner import PDDisaggBenchmarkRunner

    runner = object.__new__(PDDisaggBenchmarkRunner)
    # Engines are never touched: an empty pass must return before using them.
    runner.prefill_runners = runner.decode_runners = [object()]
    runner.routes = runner.transfers = {}
    runner.annotate_kv_transfers = Mock(return_value=None)
    metrics = runner._simulate(BenchmarkConfig(), SimpleDataset(reqs=[]))
    assert metrics["completed"] == 0
    assert metrics["request_throughput"] == 0
    assert metrics["prefill"] == metrics["decode"] == [None]
    assert runner.request_stats == []


@pytest.mark.parametrize(
    ("decode_last_event", "expected_completion"),
    [(1.0, 1.2), (1.8, 1.8)],
    ids=["single-token-transfer-wait", "multi-token-decode"],
)
def test_routing_feedback_keeps_decode_load_until_admission(
    monkeypatch, decode_last_event, expected_completion
):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    from benchmark.simulator.pd_bench_runner import (
        PDDisaggBenchmarkRunner,
        _InstancePool,
    )

    runner = object.__new__(PDDisaggBenchmarkRunner)
    runner.router = SimpleNamespace(end_times=None)
    runner.routing_rounds = 2
    runner.routes = {"r": (0, 0)}
    runner.prefill_stats = {"r": {"last_event_time": 1.0}}
    runner.decode_stats = {
        "r": {"last_event_time": decode_last_event, "queue_end": 1.2}
    }
    runner.route_requests = Mock()
    runner.flush_cache = Mock()
    runner._simulate = Mock(return_value={"completed": 1})
    dataset = SimpleDataset(
        reqs=[
            GenericRequest(
                token_ids=[1, 2, 3, 4],
                input_length=4,
                output_length=1 if decode_last_event == 1.0 else 2,
                custom_params={"created_time": 0.0},
                extra_args={"rid": "r"},
            )
        ]
    )

    result = runner._benchmark_rounds(
        BenchmarkConfig(ignore_request_timestamp=False), dataset
    )

    assert result == {"completed": 1}
    assert runner.route_requests.call_count == 2
    assert runner.route_requests.call_args_list[0].args[1] is None
    feedback = runner.route_requests.call_args_list[1].args[1]["r"]
    assert feedback == {"prefill": 1.0, "decode": expected_completion}
    runner.flush_cache.assert_called_once_with()

    prefill, decode = _InstancePool(["prefill"]), _InstancePool(["decode"])
    prefill.dispatched(0, 0.0, feedback["prefill"])
    decode.dispatched(0, 0.0, feedback["decode"])
    assert prefill.snapshot(1.1) == [("prefill", 0)]
    assert decode.snapshot(1.1) == [("decode", 1)]
    assert decode.snapshot(expected_completion) == [("decode", 0)]


@pytest.mark.parametrize("host", [None, "caller-provided-host"])
def test_bootstrap_endpoints_identify_pd_and_preserve_existing_values(
    monkeypatch, host
):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    from benchmark.simulator.pd_bench_runner import PDDisaggBenchmarkRunner

    runner = object.__new__(PDDisaggBenchmarkRunner)
    runner._rng = Mock()
    runner._rng.randint.return_value = 42
    extra = (
        {}
        if host is None
        else {"bootstrap_host": host, "bootstrap_port": 9000, "bootstrap_room": 7}
    )
    req = GenericRequest(
        token_ids=[1], input_length=1, output_length=2, extra_args=extra
    )
    dataset = SimpleDataset(reqs=[req])
    runner.assign_bootstrap_endpoints(dataset)
    assert req.extra_args["bootstrap_host"] == (host or "127.0.0.1")
    assert req.extra_args["bootstrap_room"] == (7 if host else 42)
    if host:
        assert req.extra_args["bootstrap_port"] == 9000
    endpoints = dict(req.extra_args)
    runner.assign_bootstrap_endpoints(dataset)
    assert req.extra_args == endpoints


@pytest.mark.parametrize("decode_latencies", [(), (0.2,)])
def test_single_token_handoff_is_not_counted_twice(monkeypatch, decode_latencies):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    from benchmark.simulator.pd_bench_runner import PDDisaggBenchmarkRunner

    prefill = {"gen_token_latencies": [1.0]}
    decode = {
        "output_length": 1,
        "created_time": 1.0,
        "queue_end": 1.2,
        "gen_token_latencies": list(decode_latencies),
    }
    latencies, wait = PDDisaggBenchmarkRunner._merge_gen_token_latencies(
        prefill, decode
    )
    assert latencies == pytest.approx([1.2])
    assert wait == pytest.approx(0.2)
    assert decode["gen_token_latencies"] == list(decode_latencies)
