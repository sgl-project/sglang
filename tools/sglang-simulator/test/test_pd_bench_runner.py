"""PD 多轮负载反馈回归：使用合成统计，不启动模型引擎。"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sglang_simulator.dataset import GenericRequest, SimpleDataset
from sglang_simulator.simulation.benchmark import BenchmarkConfig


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
