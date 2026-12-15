import json

import pytest
from sglang_simulator.dataset import GenericRequest, SimpleDataset
from sglang_simulator.simulation.benchmark import BenchmarkConfig
from test_simulation_sglang_serving import (
    ASSETS,
    EXAMPLES,
    REPLAY_CONFIG,
    SGLANG_ROOT,
    assert_decode_metrics,
)


def test_repeated_sharegpt_cache_hits(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SGLANG_ROOT))
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(REPLAY_CONFIG))
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "OFFLINE")
    from benchmark.simulator.bench_runner import SGLangBenchmarkRunner
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils.network import get_free_port_below_ephemeral

    conversations = json.loads(
        (EXAMPLES / "workloads/sharegpt-example.json").read_text()
    )
    dataset = SimpleDataset(
        reqs=[
            GenericRequest(prompt=row["conversations"][0]["value"], output_length=4)
            for row in conversations
        ]
    )
    runner = SGLangBenchmarkRunner(
        ServerArgs(
            model_path=str(ASSETS / "qwen3-8b"),
            tokenizer_path=str(EXAMPLES / "assets/tokenizer"),
            port=get_free_port_below_ephemeral(),
            device="cpu",
            load_format="dummy",
            page_size=1,
            max_total_tokens=8192,
            max_running_requests=8,
            disable_overlap_schedule=True,
        ),
        output_dir=str(tmp_path / "output"),
    )
    config = BenchmarkConfig()
    try:
        first_metrics = runner.benchmark(config, dataset)
        second_metrics = runner.benchmark(config, dataset)
        requests = runner.get_request_stats()
    finally:
        runner.shutdown()

    assert_decode_metrics(first_metrics)
    assert_decode_metrics(second_metrics)
    assert second_metrics["total_input"] == 24
    assert second_metrics["total_new_input"] == 3
    assert second_metrics["prefix_cache_reused_ratio"] == pytest.approx(0.875)
    assert second_metrics["kv_cache_device_hit_ratio"] == pytest.approx(0.875)
    assert second_metrics["kv_cache_host_hit_ratio"] == 0
    assert second_metrics["kv_cache_storage_hit_ratio"] == 0

    assert len(requests) == 3
    assert all(request["input_length"] == 8 for request in requests)
    assert all(request["final_device_hit_len"] == 7 for request in requests)
